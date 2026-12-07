//! Pure-Rust PLINK1 `.bed`/`.bim`/`.fam` zero-`mmap` reader (4 KiB-aligned `O_DIRECT` /
//! parallel `pread` + 256-entry LUT), allele reconciliation against `RefPanel`, and
//! `.bed`/`.bim`/`.fam` + `.dr2.tsv` writer.

use crate::io::bgzip::AsyncStreamWriter;
use crate::io::bref3::find_overlap_start_pos;
use crate::io::{
    DirectBufWriter, DirectPositionalReader, ExcludeFilters, ImputedSiteSummary, ImputedWriter,
    IoOptions, MarkerMeta, PreencodedChunk, SharedChromIds, TargetRecord, TargetRecordIter,
    TargetReader, build_target_gt, intern_chrom, new_shared_chrom_ids,
};
use anyhow::{Context, Result, bail};
use crate::core::{
    BedMultiallelic, BitArray, ChromIds, GeneticMap, MarkerTable, Pedigree, PlinkGenMap, RefPanel,
    SampleTable, TargetGT, profiler,
};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const BED_MAGIC: [u8; 3] = [0x6c, 0x1b, 0x01];
const BED_INDIV_MAJOR_MAGIC: [u8; 3] = [0x6c, 0x1b, 0x00];

/// 256-entry LUT decoding 1 BED byte (4 samples, LSB-first) into `(a1, a2)` pairs
/// assuming PLINK `A2 = REF (0)` and `A1 = ALT (1)`.
/// - `0b00`: `A1/A1` -> `(1, 1)`
/// - `0b01`: missing -> `(-1, -1)`
/// - `0b10`: `A1/A2` -> `(0, 1)`
/// - `0b11`: `A2/A2` -> `(0, 0)`
pub static BED_LUT: [[(i16, i16); 4]; 256] = build_bed_lut(false);

/// 256-entry LUT for swapped alleles (`A1 = REF (0)` and `A2 = ALT (1)`).
/// Flips `0 <-> 2` while keeping `1` and missing unchanged.
pub static BED_SWAPPED_LUT: [[(i16, i16); 4]; 256] = build_bed_lut(true);

/// 256-entry LUT flipping alleles (`0<->2` in 2-bit BED codes: `0b00 <-> 0b11`) for all 4 samples in a byte.
pub static BED_FLIP_LUT: [u8; 256] = build_bed_flip_lut();

const fn build_bed_flip_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut out = 0u8;
        let mut s = 0usize;
        while s < 4 {
            let shift = s * 2;
            let code = (byte >> shift) & 0b11;
            let flipped = match code {
                0b00 => 0b11,
                0b11 => 0b00,
                other => other,
            };
            out |= (flipped as u8) << shift;
            s += 1;
        }
        lut[byte] = out;
        byte += 1;
    }
    lut
}

const fn build_bed_lut(swapped: bool) -> [[(i16, i16); 4]; 256] {
    let mut lut = [[(0i16, 0i16); 4]; 256];
    let mut byte = 0usize;
    while byte < 256 {
        let mut s = 0usize;
        while s < 4 {
            let code = (byte >> (s * 2)) & 0b11;
            lut[byte][s] = match code {
                0b00 => {
                    if swapped {
                        (0, 0)
                    } else {
                        (1, 1)
                    }
                }
                0b01 => (-1, -1),
                0b10 => (0, 1),
                0b11 => {
                    if swapped {
                        (1, 1)
                    } else {
                        (0, 0)
                    }
                }
                _ => unreachable!(),
            };
            s += 1;
        }
        byte += 1;
    }
    lut
}

/// Resolves `(bed_path, bim_path, fam_path)` from either a PLINK prefix or `.bed` path.
pub fn resolve_plink_input_paths(prefix_or_bed: &Path) -> (PathBuf, PathBuf, PathBuf) {
    if prefix_or_bed
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bed"))
        && (prefix_or_bed.exists() || prefix_or_bed.with_extension("bim").exists())
    {
        return (
            prefix_or_bed.to_path_buf(),
            prefix_or_bed.with_extension("bim"),
            prefix_or_bed.with_extension("fam"),
        );
    }
    let s = prefix_or_bed.as_os_str();
    let mut bed = s.to_os_string();
    bed.push(".bed");
    let mut bim = s.to_os_string();
    bim.push(".bim");
    let mut fam = s.to_os_string();
    fam.push(".fam");
    (PathBuf::from(bed), PathBuf::from(bim), PathBuf::from(fam))
}

/// Resolves `(bed_path, bim_path, fam_path, dr2_tsv_path)` for PLINK output.
pub fn resolve_plink_output_paths(out_prefix: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let base = if out_prefix
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bed"))
    {
        out_prefix.with_extension("")
    } else {
        out_prefix.to_path_buf()
    };
    let s = base.as_os_str();
    let mut bed = s.to_os_string();
    bed.push(".bed");
    let mut bim = s.to_os_string();
    bim.push(".bim");
    let mut fam = s.to_os_string();
    fam.push(".fam");
    let mut dr2 = s.to_os_string();
    dr2.push(".dr2.tsv");
    (
        PathBuf::from(bed),
        PathBuf::from(bim),
        PathBuf::from(fam),
        PathBuf::from(dr2),
    )
}

/// Outcome of reconciling a PLINK biallelic `.bim` marker `(A1, A2)` against reference `(REF, ALT)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlleleMatch {
    /// `A1 == ALT && A2 == REF` (keep alleles as-is).
    Exact,
    /// `A1 == REF && A2 == ALT` (flip dosage `0 <-> 2`; `1` unchanged).
    Swapped,
    /// Complemented unambiguous SNP matches `Exact`.
    StrandFlipExact,
    /// Complemented unambiguous SNP matches `Swapped` (flip dosage `0 <-> 2`).
    StrandFlipSwapped,
    /// Strand-ambiguous `A/T` or `C/G` SNP dropped when `--allow-strand-flip` is active.
    DropAmbiguous,
    /// Alleles do not match reference alleles.
    DropMismatch,
}

impl AlleleMatch {
    #[inline]
    pub fn is_kept(self) -> bool {
        matches!(
            self,
            Self::Exact | Self::Swapped | Self::StrandFlipExact | Self::StrandFlipSwapped
        )
    }

    #[inline]
    pub fn needs_dosage_flip(self) -> bool {
        matches!(self, Self::Swapped | Self::StrandFlipSwapped)
    }
}

/// Summary counts from PLINK allele reconciliation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReconcileStats {
    pub exact: usize,
    pub swapped: usize,
    pub strand_flipped: usize,
    pub strand_flipped_swapped: usize,
    pub dropped_ambiguous: usize,
    pub dropped_mismatch: usize,
    pub dropped_not_in_ref: usize,
}

impl ReconcileStats {
    #[inline]
    pub fn total_kept(&self) -> usize {
        self.exact + self.swapped + self.strand_flipped + self.strand_flipped_swapped
    }

    #[inline]
    pub fn total_dropped(&self) -> usize {
        self.dropped_ambiguous + self.dropped_mismatch + self.dropped_not_in_ref
    }

    pub fn record(&mut self, m: AlleleMatch) {
        match m {
            AlleleMatch::Exact => self.exact += 1,
            AlleleMatch::Swapped => self.swapped += 1,
            AlleleMatch::StrandFlipExact => self.strand_flipped += 1,
            AlleleMatch::StrandFlipSwapped => self.strand_flipped_swapped += 1,
            AlleleMatch::DropAmbiguous => self.dropped_ambiguous += 1,
            AlleleMatch::DropMismatch => self.dropped_mismatch += 1,
        }
    }

    pub fn log_summary(&self) {
        log::info!(
            "PLINK allele reconciliation: kept={} (exact={}, swapped={}, strand_flip={}, strand_flip_swapped={}), dropped={} (ambiguous={}, mismatch={}, not_in_ref={})",
            self.total_kept(),
            self.exact,
            self.swapped,
            self.strand_flipped,
            self.strand_flipped_swapped,
            self.total_dropped(),
            self.dropped_ambiguous,
            self.dropped_mismatch,
            self.dropped_not_in_ref
        );
    }
}

#[inline]
fn complement_snv_base(s: &str) -> Option<&'static str> {
    if s.len() != 1 {
        return None;
    }
    match s.as_bytes()[0].to_ascii_uppercase() {
        b'A' => Some("T"),
        b'T' => Some("A"),
        b'C' => Some("G"),
        b'G' => Some("C"),
        _ => None,
    }
}

/// Returns `true` if `(a1, a2)` is a strand-ambiguous `A/T` or `C/G` SNP.
#[inline]
pub fn is_strand_ambiguous_snp(a1: &str, a2: &str) -> bool {
    if a1.len() != 1 || a2.len() != 1 {
        return false;
    }
    matches!(
        (
            a1.as_bytes()[0].to_ascii_uppercase(),
            a2.as_bytes()[0].to_ascii_uppercase()
        ),
        (b'A', b'T') | (b'T', b'A') | (b'C', b'G') | (b'G', b'C')
    )
}

/// Reconciles PLINK `.bim` alleles `(a1, a2)` against reference `(ref_al, alt_al)`.
///
/// When `allow_strand_flip` is `true`, strand-ambiguous `A/T` and `C/G` SNPs return
/// `AlleleMatch::DropAmbiguous`, while unambiguous SNPs can complement via `A<->T`/`C<->G`.
pub fn reconcile_biallelic_alleles(
    a1: &str,
    a2: &str,
    ref_al: &str,
    alt_al: &str,
    allow_strand_flip: bool,
) -> AlleleMatch {
    if allow_strand_flip && is_strand_ambiguous_snp(a1, a2) {
        return AlleleMatch::DropAmbiguous;
    }
    if a1.eq_ignore_ascii_case(alt_al) && a2.eq_ignore_ascii_case(ref_al) {
        return AlleleMatch::Exact;
    }
    if a1.eq_ignore_ascii_case(ref_al) && a2.eq_ignore_ascii_case(alt_al) {
        return AlleleMatch::Swapped;
    }
    if allow_strand_flip
        && let (Some(ca1), Some(ca2)) = (complement_snv_base(a1), complement_snv_base(a2))
    {
        if ca1.eq_ignore_ascii_case(alt_al) && ca2.eq_ignore_ascii_case(ref_al) {
            return AlleleMatch::StrandFlipExact;
        }
        if ca1.eq_ignore_ascii_case(ref_al) && ca2.eq_ignore_ascii_case(alt_al) {
            return AlleleMatch::StrandFlipSwapped;
        }
    }
    AlleleMatch::DropMismatch
}

/// Reconciles a `TargetGT` (loaded from PLINK `.bed`/`.bim`, where `REF=A2`, `ALT=A1`)
/// against a reference `MarkerTable`, returning `(reconciled_target, matched_ref_indices, stats)`.
pub fn reconcile_target_gt(
    tgt: &TargetGT,
    ref_markers: &MarkerTable,
    allow_strand_flip: bool,
) -> Result<(TargetGT, Vec<usize>, ReconcileStats)> {
    let n_samples = tgt.n_samples();
    let n_haps = tgt.n_haps();
    let mut stats = ReconcileStats::default();
    let mut out_markers = MarkerTable::new();
    let mut out_alleles = Vec::new();
    let mut matched_ref_indices = Vec::new();

    let tm = tgt.markers();
    for m in 0..tgt.n_markers() {
        let chrom_idx = tm.chrom_idx(m);
        let pos = tm.pos(m);
        let a2_ref = tm.ref_allele(m); // .bim A2
        let a1_alt = tm.alt_raw(m); // .bim A1

        let range = ref_markers.find_pos_range(chrom_idx, pos);
        if range.is_empty() {
            stats.dropped_not_in_ref += 1;
            continue;
        }

        let mut chosen: Option<(usize, AlleleMatch)> = None;
        let mut saw_ambig = false;
        for rm in range {
            if ref_markers.n_alleles(rm) != 2 {
                continue;
            }
            let r_ref = ref_markers.ref_allele(rm);
            let r_alt = ref_markers.alt_raw(rm);
            let match_res =
                reconcile_biallelic_alleles(a1_alt, a2_ref, r_ref, r_alt, allow_strand_flip);
            if match_res.is_kept() {
                chosen = Some((rm, match_res));
                break;
            }
            if match_res == AlleleMatch::DropAmbiguous {
                saw_ambig = true;
            }
        }

        let Some((rm, match_res)) = chosen else {
            if saw_ambig {
                stats.dropped_ambiguous += 1;
            } else {
                stats.dropped_mismatch += 1;
            }
            continue;
        };

        stats.record(match_res);
        matched_ref_indices.push(rm);
        out_markers.push_raw_alleles(
            chrom_idx,
            pos,
            ref_markers.end_pos(rm),
            ref_markers.id(rm),
            ref_markers.alleles_raw(rm),
            2,
            ref_markers.meta_raw(rm),
        )?;

        let flip = match_res.needs_dosage_flip();
        for h in 0..n_haps {
            let a = tgt.allele(m, h);
            let adj = if a < 0 {
                -1
            } else if flip {
                1 - a
            } else {
                a
            };
            out_alleles.push(adj);
        }
    }

    let out_m = out_markers.len();
    let mut phased = BitArray::new(out_m * n_samples);
    // Preserve phase if all markers happened to be phased (though PLINK .bed is unphased).
    for (new_m, _) in matched_ref_indices.iter().enumerate() {
        // Keep unphased for PLINK.
        let _ = (new_m, &mut phased);
    }
    let reconciled = TargetGT::new(
        Arc::new(out_markers),
        tgt.samples_arc().clone(),
        out_alleles,
        phased,
    )?;
    stats.log_summary();
    Ok((reconciled, matched_ref_indices, stats))
}

#[derive(Debug, Clone)]
struct BimEntry {
    chrom: String,
    chrom_idx: u16,
    id: String,
    cm: f64,
    pos: u32,
    a1: String,
    a2: String,
    raw_snp_idx: usize,
}

/// Zero-`mmap` PLINK1 `.bed`/`.bim`/`.fam` target genotype reader using 4 KiB-aligned
/// buffered/parallel `pread` I/O (with optional Linux `O_DIRECT` / macOS `F_NOCACHE`).
pub struct PlinkBedReader {
    bed_reader: DirectPositionalReader,
    raw_row_buf: Vec<u8>,
    samples: Arc<SampleTable>,
    pedigree: Pedigree,
    chrom_ids: SharedChromIds,
    bytes_per_snp: usize,
    included_samples: Vec<usize>,
    all_samples_included: bool,
    entries: Vec<BimEntry>,
    cursor: usize,
    gap_limit_bytes: u64,
    run_end_cursor: usize,
    run_hint_end: u64,
    gen_map_fallback: GeneticMap,
    // State for `TargetReader::read_next_window`
    window_overlap: Vec<TargetRecord>,
    window_next: Option<TargetRecord>,
    window_started: bool,
}

impl PlinkBedReader {
    /// Opens a PLINK1 `.bed`/`.bim`/`.fam` dataset from a prefix or `.bed` path.
    pub fn open(prefix_or_bed: &Path) -> Result<Self> {
        Self::open_with(
            prefix_or_bed,
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
        )
    }

    /// Opens a PLINK1 `.bed`/`.bim`/`.fam` dataset with shared `ChromIds` and exclusion filters.
    pub fn open_with(
        prefix_or_bed: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
    ) -> Result<Self> {
        Self::open_with_io(prefix_or_bed, chrom_ids, filters, IoOptions::default())
    }

    /// Opens a PLINK1 `.bed`/`.bim`/`.fam` dataset with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        prefix_or_bed: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let (bed_path, bim_path, fam_path) = resolve_plink_input_paths(prefix_or_bed);

        // 1. Parse .fam
        let fam_bytes = std::fs::read(&fam_path)
            .with_context(|| format!("failed to read .fam file: {}", fam_path.display()))?;
        let mut unfiltered_n_samples = 0usize;
        let mut filtered_ids = Vec::new();
        let mut included_samples = Vec::new();

        for (line_no, line_res) in Cursor::new(&fam_bytes).lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = trimmed.split_whitespace().collect();
            if fields.len() < 4 {
                bail!(
                    "invalid .fam line {} (expected >= 4 fields): {}",
                    line_no + 1,
                    trimmed
                );
            }
            let iid = fields[1];
            if filters.accept_sample(iid) {
                included_samples.push(unfiltered_n_samples);
                filtered_ids.push(iid.to_owned());
            }
            unfiltered_n_samples += 1;
        }
        if filtered_ids.is_empty() {
            bail!("no samples remaining in .fam file {}", fam_path.display());
        }
        let all_samples_included = included_samples.len() == unfiltered_n_samples;
        let samples = Arc::new(SampleTable::all_diploid(filtered_ids)?);
        let pedigree = Pedigree::from_reader(&samples, Cursor::new(&fam_bytes))?;

        // 2. Parse .bim (reused line buffer; skip non-target chroms before interning/parsing)
        let target_chrom = if let Some(ci) = filters.chrom_int {
            let ids = chrom_ids
                .read()
                .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
            Some(ids.id(ci.chrom_idx).to_owned())
        } else {
            None
        };
        let bim_file = File::open(&bim_path)
            .with_context(|| format!("failed to open .bim file: {}", bim_path.display()))?;
        crate::io::direct_io::advise_sequential(&bim_file);
        let mut bim_reader = BufReader::with_capacity(1024 * 1024, bim_file);
        let mut entries = Vec::new();
        let mut total_bim_snps = 0usize;
        let mut line = String::new();
        let mut line_no = 0usize;

        loop {
            line.clear();
            if bim_reader.read_line(&mut line)? == 0 {
                break;
            }
            line_no += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut it = trimmed.split_whitespace();
            let (Some(chrom), Some(id), Some(cm_str), Some(pos_str), Some(a1), Some(a2)) =
                (it.next(), it.next(), it.next(), it.next(), it.next(), it.next())
            else {
                bail!("invalid .bim line {line_no} (expected 6 fields): {trimmed}");
            };
            if it.next().is_some() {
                bail!("invalid .bim line {line_no} (expected 6 fields): {trimmed}");
            }
            let raw_snp_idx = total_bim_snps;
            total_bim_snps += 1;

            if let Some(ref tc) = target_chrom
                && chrom != tc.as_str()
            {
                continue;
            }

            let cm: f64 = cm_str
                .parse()
                .with_context(|| format!("invalid cM on .bim line {line_no}: {cm_str}"))?;
            let pos_i64: i64 = pos_str
                .parse()
                .with_context(|| format!("invalid BP on .bim line {line_no}: {pos_str}"))?;
            if pos_i64 < 0 || pos_i64 > u32::MAX as i64 {
                bail!("BP out of u32 range on .bim line {line_no}: {pos_i64}");
            }
            let pos = pos_i64 as u32;
            let chrom_idx = intern_chrom(&chrom_ids, chrom)?;

            if let Some(ci) = filters.chrom_int
                && !ci.contains(chrom_idx, pos)
            {
                continue;
            }

            if !filters.accept_marker(chrom, chrom_idx, pos, id) {
                continue;
            }

            entries.push(BimEntry {
                chrom: chrom.to_owned(),
                chrom_idx,
                id: id.to_owned(),
                cm,
                pos,
                a1: a1.to_owned(),
                a2: a2.to_owned(),
                raw_snp_idx,
            });
        }

        // 3. Open positional reader & validate .bed (zero-mmap)
        let mut bed_reader = DirectPositionalReader::open(&bed_path, io_opts)
            .with_context(|| format!("failed to open .bed file: {}", bed_path.display()))?;
        if bed_reader.file_len() < 3 {
            bail!("truncated .bed file (< 3 bytes): {}", bed_path.display());
        }
        let mut magic = [0u8; 3];
        bed_reader.read_exact_at(0, &mut magic, 3)?;
        if magic == BED_INDIV_MAJOR_MAGIC {
            bail!(
                "individual-major .bed format (0x6C 0x1B 0x00) is not supported in {}; convert to SNP-major mode",
                bed_path.display()
            );
        }
        if magic != BED_MAGIC {
            bail!(
                "invalid PLINK .bed magic bytes {:02X?} in {}",
                magic,
                bed_path.display()
            );
        }
        let bytes_per_snp = unfiltered_n_samples.div_ceil(4);
        let expected_len = 3u64
            .checked_add(
                (total_bim_snps as u64)
                    .checked_mul(bytes_per_snp as u64)
                    .context(".bed size overflow")?,
            )
            .context(".bed size overflow")?;
        if bed_reader.file_len() != expected_len {
            bail!(
                "PLINK .bed byte size mismatch: expected {expected_len} (3 + {total_bim_snps} * {bytes_per_snp}), got {}",
                bed_reader.file_len()
            );
        }

        let gen_map_fallback = build_bim_genetic_map(&entries, &chrom_ids)?;
        if entries.is_empty() {
            log::debug!(
                "Opened PLINK .bed {}: {} samples ({} total), 0 / {} SNPs selected",
                bed_path.display(),
                samples.len(),
                unfiltered_n_samples,
                total_bim_snps
            );
        } else {
            let first_off = 3u64 + (entries[0].raw_snp_idx as u64) * (bytes_per_snp as u64);
            let last_end =
                3u64 + (entries.last().unwrap().raw_snp_idx as u64 + 1) * (bytes_per_snp as u64);
            log::debug!(
                "Opened PLINK .bed {}: {} samples ({} total), {}/{} SNPs selected (byte span {}..{} of {})",
                bed_path.display(),
                samples.len(),
                unfiltered_n_samples,
                entries.len(),
                total_bim_snps,
                first_off,
                last_end,
                bed_reader.file_len()
            );
        }

        let gap_limit_bytes = io_opts.buffer_bytes.max(64 * 1024) as u64;
        Ok(Self {
            bed_reader,
            raw_row_buf: Vec::new(),
            samples,
            pedigree,
            chrom_ids,
            bytes_per_snp,
            included_samples,
            all_samples_included,
            entries,
            cursor: 0,
            gap_limit_bytes,
            run_end_cursor: 0,
            run_hint_end: 3,
            gen_map_fallback,
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
        })
    }

    /// Returns the pedigree parsed from `.fam` columns 3–4 (`PAT`, `MAT`).
    pub fn pedigree(&self) -> &Pedigree {
        &self.pedigree
    }

    /// Returns the fallback `GeneticMap` constructed from `.bim` column 3 (`cM`),
    /// or `PositionMap(1e-6)` if all `.bim` `cM` values are zero/constant.
    pub fn bim_genetic_map(&self) -> &GeneticMap {
        &self.gen_map_fallback
    }

    /// Returns the total number of filtered markers in the `.bim`.
    pub fn n_markers(&self) -> usize {
        self.entries.len()
    }

    /// Reads all remaining markers into a single `TargetGT` (with `A2 = REF, A1 = ALT`).
    pub fn read_all(&mut self) -> Result<TargetGT> {
        let mut recs = Vec::with_capacity(self.entries.len().saturating_sub(self.cursor));
        while let Some(rec) = TargetRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no markers found in PLINK dataset");
        }
        build_target_gt(&recs, Arc::clone(&self.samples))
    }

    /// Convenience helper: reads all markers and reconciles them against `ref_panel`.
    pub fn read_all_reconciled(
        &mut self,
        ref_panel: &RefPanel,
        allow_strand_flip: bool,
    ) -> Result<(TargetGT, Vec<usize>, ReconcileStats)> {
        let raw_gt = self.read_all()?;
        reconcile_target_gt(&raw_gt, ref_panel.markers(), allow_strand_flip)
    }

    fn compute_run_hint_end(&mut self) -> u64 {
        if self.cursor < self.run_end_cursor {
            return self.run_hint_end;
        }
        let row_bytes = self.bytes_per_snp as u64;
        let start_entry = &self.entries[self.cursor];
        let mut prev_end = 3u64 + (start_entry.raw_snp_idx as u64 + 1) * row_bytes;
        let mut end_idx = self.cursor + 1;
        while end_idx < self.entries.len() {
            let next_start = 3u64 + (self.entries[end_idx].raw_snp_idx as u64) * row_bytes;
            if next_start >= prev_end && next_start - prev_end <= self.gap_limit_bytes {
                prev_end = next_start + row_bytes;
                end_idx += 1;
            } else {
                break;
            }
        }
        self.run_end_cursor = end_idx;
        self.run_hint_end = prev_end;
        prev_end
    }

    fn encode_packed_row(&mut self, raw_snp_idx: usize, hint_end: u64) -> Result<Vec<u8>> {
        let start = 3u64 + (raw_snp_idx as u64) * (self.bytes_per_snp as u64);
        let n_out = self.samples.len();

        if self.all_samples_included {
            let mut packed = vec![0u8; self.bytes_per_snp];
            self.bed_reader.read_exact_at(start, &mut packed, hint_end)?;
            let rem = n_out & 3;
            if rem > 0 && !packed.is_empty() {
                let last_idx = packed.len() - 1;
                packed[last_idx] &= (1u8 << (rem << 1)) - 1;
            }
            return Ok(packed);
        }

        if self.raw_row_buf.len() != self.bytes_per_snp {
            self.raw_row_buf.resize(self.bytes_per_snp, 0);
        }
        self.bed_reader
            .read_exact_at(start, &mut self.raw_row_buf, hint_end)?;
        let mut packed = vec![0u8; n_out.div_ceil(4)];
        for (out_s, &orig_s) in self.included_samples.iter().enumerate() {
            let code = (self.raw_row_buf[orig_s >> 2] >> ((orig_s & 3) << 1)) & 0b11;
            packed[out_s >> 2] |= code << ((out_s & 3) << 1);
        }
        Ok(packed)
    }
}

fn build_bim_genetic_map(entries: &[BimEntry], chrom_ids: &SharedChromIds) -> Result<GeneticMap> {
    if entries.len() < 2 {
        return Ok(GeneticMap::default());
    }
    let has_nonzero_cm = entries.iter().any(|e| e.cm != 0.0);
    if !has_nonzero_cm {
        return Ok(GeneticMap::default());
    }

    // Check per-chrom distinct positions and monotonic non-constant cM.
    let mut buf = String::with_capacity(entries.len() * 32);
    let mut prev_chrom: Option<u16> = None;
    let mut prev_bp: Option<u32> = None;
    let mut prev_cm = f64::NEG_INFINITY;
    let mut chrom_first_cm: Option<f64> = None;
    let mut chrom_last_cm = 0.0f64;
    let mut chrom_pts = 0usize;
    let mut any_valid_chrom = false;
    let mut chrom_buf = String::new();

    let flush_chrom = |out: &mut String,
                       cbuf: &mut String,
                       pts: usize,
                       first_cm: Option<f64>,
                       last_cm: f64,
                       any_valid: &mut bool| {
        if pts >= 2
            && let Some(fc) = first_cm
            && last_cm > fc
        {
            out.push_str(cbuf);
            *any_valid = true;
        }
        cbuf.clear();
    };

    for e in entries {
        if prev_chrom != Some(e.chrom_idx) {
            flush_chrom(
                &mut buf,
                &mut chrom_buf,
                chrom_pts,
                chrom_first_cm,
                chrom_last_cm,
                &mut any_valid_chrom,
            );
            prev_chrom = Some(e.chrom_idx);
            prev_bp = None;
            prev_cm = f64::NEG_INFINITY;
            chrom_first_cm = None;
            chrom_pts = 0;
        }
        if prev_bp == Some(e.pos) {
            continue;
        }
        if let Some(pb) = prev_bp
            && (e.pos < pb || e.cm < prev_cm)
        {
            return Ok(GeneticMap::default());
        }
        if chrom_first_cm.is_none() {
            chrom_first_cm = Some(e.cm);
        }
        chrom_last_cm = e.cm;
        prev_bp = Some(e.pos);
        prev_cm = e.cm;
        chrom_pts += 1;
        use std::fmt::Write as _;
        let _ = writeln!(chrom_buf, "{}\t{}\t{}\t{}", e.chrom, e.id, e.cm, e.pos);
    }
    flush_chrom(
        &mut buf,
        &mut chrom_buf,
        chrom_pts,
        chrom_first_cm,
        chrom_last_cm,
        &mut any_valid_chrom,
    );

    if !any_valid_chrom {
        return Ok(GeneticMap::default());
    }

    let mut ids_guard = chrom_ids
        .write()
        .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
    match PlinkGenMap::from_reader(Cursor::new(buf.as_bytes()), &mut ids_guard, None) {
        Ok(pm) => Ok(GeneticMap::Plink(pm)),
        Err(_) => Ok(GeneticMap::default()),
    }
}

impl TargetRecordIter for PlinkBedReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        Some(&self.pedigree)
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.chrom_ids
    }

    fn is_plink_bed(&self) -> bool {
        true
    }

    fn genetic_map_fallback(&self) -> Option<GeneticMap> {
        Some(self.gen_map_fallback.clone())
    }

    fn next_record(&mut self) -> Result<Option<TargetRecord>> {
        if self.cursor >= self.entries.len() {
            return Ok(None);
        }
        let hint_end = self.compute_run_hint_end();
        let (raw_snp_idx, chrom_idx, pos, id, alleles_str) = {
            let e = &self.entries[self.cursor];
            (
                e.raw_snp_idx,
                e.chrom_idx,
                e.pos,
                e.id.clone(),
                format!("{}\t{}", e.a2, e.a1),
            )
        };
        self.cursor += 1;
        let packed = self.encode_packed_row(raw_snp_idx, hint_end)?;
        let marker = MarkerMeta {
            chrom_idx,
            pos,
            end_pos: -1,
            id,
            alleles: alleles_str,
            n_alleles: 2,
            meta: None,
        };
        Ok(Some(TargetRecord {
            marker,
            row: Arc::new(crate::core::TargetRow::PackedBed(packed.into_boxed_slice())),
        }))
    }
}

impl TargetReader for PlinkBedReader {
    fn samples(&self) -> &SampleTable {
        &self.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        Some(&self.pedigree)
    }

    fn read_next_window(
        &mut self,
        gen_map: &GeneticMap,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Option<TargetGT>> {
        if !self.window_started {
            self.window_started = true;
            self.window_next = TargetRecordIter::next_record(self)?;
        }
        let Some(first) = self.window_next.clone() else {
            return Ok(None);
        };
        let chrom_idx = first.marker.chrom_idx;
        let first_cm = gen_map.gen_pos(chrom_idx, first.marker.pos)?;
        let end_cm = if self.window_overlap.is_empty() {
            first_cm + window_cm as f64
        } else {
            first_cm + (window_cm - overlap_cm) as f64
        };
        let end_pos = gen_map.base_pos(chrom_idx, end_cm)? as i64;

        let mut recs = std::mem::take(&mut self.window_overlap);
        while let Some(ref cur) = self.window_next {
            if cur.marker.chrom_idx != chrom_idx
                || (cur.marker.pos as i64) >= end_pos
                || recs.len() >= window_markers
            {
                break;
            }
            recs.push(self.window_next.take().unwrap());
            self.window_next = TargetRecordIter::next_record(self)?;
        }

        let chrom_end = self
            .window_next
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        if !chrom_end && !recs.is_empty() {
            let overlap_markers = window_markers >> 2;
            let last_pos = recs.last().unwrap().marker.pos;
            let last_cm = gen_map.gen_pos(chrom_idx, last_pos)?;
            let start_cm = last_cm - overlap_cm as f64;
            let key = gen_map.base_pos(chrom_idx, start_cm)? as i64;
            let ov_start =
                find_overlap_start_pos(&recs, |r| r.marker.pos, key, overlap_markers);
            self.window_overlap = recs[ov_start..].to_vec();
        }
        let tgt = build_target_gt(&recs, Arc::clone(&self.samples))?;
        Ok(Some(tgt))
    }
}

/// Streaming PLINK1 `.bed`/`.bim`/`.fam` writer + `<out>.dr2.tsv` sidecar.
pub struct PlinkBedWriter {
    bed_path: PathBuf,
    bim_path: PathBuf,
    fam_path: PathBuf,
    dr2_path: PathBuf,
    bed_out: Option<AsyncStreamWriter>,
    bim_out: Option<BufWriter<File>>,
    dr2_out: Option<BufWriter<File>>,
    n_samples: usize,
    bytes_per_snp: usize,
    hardcall_thresh: f32,
    bed_multiallelic: BedMultiallelic,
    min_dr2: f32,
    min_maf: f32,
    pedigree: Option<Pedigree>,
    gen_map: Option<Arc<GeneticMap>>,
    io_opts: IoOptions,
    row_buf: Vec<u8>,
    written_sites: usize,
    skipped_multiallelic: usize,
    skipped_qc: usize,
    finished: bool,
}

/// Reusable thread-local scratch buffer for [`BedFusedEncoder`].
pub struct BedWorkerBufs {
    row_buf: Vec<u8>,
}

/// Shareable PLINK1 `.bed`/`.bim`/`.dr2.tsv` encoder for zero-barrier fused emission.
#[derive(Clone)]
pub struct BedFusedEncoder {
    n_samples: usize,
    bytes_per_snp: usize,
    hardcall_thresh: f32,
    bed_multiallelic: BedMultiallelic,
    min_dr2: f32,
    min_maf: f32,
    gen_map: Option<Arc<GeneticMap>>,
}

impl BedFusedEncoder {
    pub fn new_worker_bufs(&self) -> BedWorkerBufs {
        BedWorkerBufs {
            row_buf: vec![0u8; self.bytes_per_snp],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_biallelic_record(
        &self,
        chrom_idx: u16,
        chrom: &str,
        pos: u32,
        id: &str,
        ref_allele: &str,
        alt_str: &str,
        af_val: f32,
        dr2_val: f32,
        imputed: bool,
        bed_row: &[u8],
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        chunk.primary.extend_from_slice(bed_row);
        let cm = match &self.gen_map {
            Some(gm) => gm.gen_pos(chrom_idx, pos).unwrap_or(0.0),
            None => 0.0,
        };
        let id_str = if id.is_empty() { "." } else { id };
        let mut s_bim = String::with_capacity(64);
        writeln!(s_bim, "{chrom}\t{id_str}\t{cm:.6}\t{pos}\t{alt_str}\t{ref_allele}")?;
        chunk.sidecar_primary.extend_from_slice(s_bim.as_bytes());

        let mut s_dr2 = String::with_capacity(64);
        writeln!(
            s_dr2,
            "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\t{af_val:.4}\t{dr2_val:.2}\t{}",
            u8::from(imputed)
        )?;
        chunk.sidecar_secondary.extend_from_slice(s_dr2.as_bytes());

        chunk.written_sites += 1;
        chunk.uncomp_bytes += bed_row.len() as u64;
        Ok(())
    }

    pub fn encode_raw_site(
        &self,
        meta: &crate::io::RawSiteMeta<'_>,
        hap_alleles: &[u8],
        bufs: &mut BedWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        if hap_alleles.len() != 2 * self.n_samples {
            bail!(
                "BED expected {} hap alleles at {}:{}, got {}",
                2 * self.n_samples,
                meta.chrom,
                meta.pos,
                hap_alleles.len()
            );
        }
        if meta.dr2 < self.min_dr2 {
            chunk.skipped_qc += 1;
            return Ok(());
        }

        bufs.row_buf.resize(self.bytes_per_snp, 0);
        if meta.n_alleles <= 1 || meta.alt_raw == "." {
            if self.min_maf > 0.0 {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            encode_bed_row_biallelic_fast(hap_alleles, self.n_samples, &mut bufs.row_buf);
            let dr2_val = meta.dr2;
            return self.push_biallelic_record(
                meta.chrom_idx,
                meta.chrom,
                meta.pos,
                meta.id,
                meta.ref_allele,
                ".",
                0.0,
                dr2_val,
                meta.imputed,
                &bufs.row_buf,
                chunk,
            );
        }

        if meta.n_alleles == 2 {
            let af = meta.af.first().copied().unwrap_or(0.0);
            if af.min(1.0 - af) < self.min_maf {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            let dr2_val = meta.allele_dr2.first().copied().unwrap_or(meta.dr2);
            encode_bed_row_biallelic_fast(hap_alleles, self.n_samples, &mut bufs.row_buf);
            return self.push_biallelic_record(
                meta.chrom_idx,
                meta.chrom,
                meta.pos,
                meta.id,
                meta.ref_allele,
                meta.alt_raw,
                af,
                dr2_val,
                meta.imputed,
                &bufs.row_buf,
                chunk,
            );
        }

        match self.bed_multiallelic {
            BedMultiallelic::Skip => {
                chunk.skipped_multiallelic += 1;
                Ok(())
            }
            BedMultiallelic::Split => {
                for (k, alt) in meta.alt_raw.split(',').enumerate() {
                    let af = meta.af.get(k).copied().unwrap_or(0.0);
                    if af.min(1.0 - af) < self.min_maf {
                        chunk.skipped_qc += 1;
                        continue;
                    }
                    let dr2_val = meta.allele_dr2.get(k).copied().unwrap_or(meta.dr2);
                    encode_bed_row_multiallelic_alt(
                        hap_alleles,
                        self.n_samples,
                        k + 1,
                        &mut bufs.row_buf,
                    );
                    self.push_biallelic_record(
                        meta.chrom_idx,
                        meta.chrom,
                        meta.pos,
                        meta.id,
                        meta.ref_allele,
                        alt,
                        af,
                        dr2_val,
                        meta.imputed,
                        &bufs.row_buf,
                        chunk,
                    )?;
                }
                Ok(())
            }
        }
    }

    pub fn encode_site_summary(
        &self,
        site: &ImputedSiteSummary,
        bufs: &mut BedWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        if site.hap_alleles.len() != 2 * self.n_samples {
            bail!(
                "site {}:{}: expected {} hap alleles, got {}",
                site.chrom,
                site.pos,
                2 * self.n_samples,
                site.hap_alleles.len()
            );
        }
        if site.dr2 < self.min_dr2 {
            chunk.skipped_qc += 1;
            return Ok(());
        }

        bufs.row_buf.resize(self.bytes_per_snp, 0);
        if site.alt_alleles.is_empty() {
            if self.min_maf > 0.0 {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            PlinkBedWriter::encode_biallelic_row(
                site,
                self.n_samples,
                1,
                self.hardcall_thresh,
                &mut bufs.row_buf,
            );
            return self.push_biallelic_record(
                site.chrom_idx,
                &site.chrom,
                site.pos,
                &site.id,
                &site.ref_allele,
                ".",
                0.0,
                site.dr2,
                site.imputed,
                &bufs.row_buf,
                chunk,
            );
        }

        if site.alt_alleles.len() == 1 {
            let af = site.af.first().copied().unwrap_or(0.0);
            if af.min(1.0 - af) < self.min_maf {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            let dr2_val = site.allele_dr2.first().copied().unwrap_or(site.dr2);
            PlinkBedWriter::encode_biallelic_row(
                site,
                self.n_samples,
                1,
                self.hardcall_thresh,
                &mut bufs.row_buf,
            );
            return self.push_biallelic_record(
                site.chrom_idx,
                &site.chrom,
                site.pos,
                &site.id,
                &site.ref_allele,
                &site.alt_alleles[0],
                af,
                dr2_val,
                site.imputed,
                &bufs.row_buf,
                chunk,
            );
        }

        match self.bed_multiallelic {
            BedMultiallelic::Skip => {
                chunk.skipped_multiallelic += 1;
                Ok(())
            }
            BedMultiallelic::Split => {
                for (k, alt) in site.alt_alleles.iter().enumerate() {
                    let af = site.af.get(k).copied().unwrap_or(0.0);
                    if af.min(1.0 - af) < self.min_maf {
                        chunk.skipped_qc += 1;
                        continue;
                    }
                    let dr2_val = site.allele_dr2.get(k).copied().unwrap_or(site.dr2);
                    PlinkBedWriter::encode_biallelic_row(
                        site,
                        self.n_samples,
                        k + 1,
                        self.hardcall_thresh,
                        &mut bufs.row_buf,
                    );
                    self.push_biallelic_record(
                        site.chrom_idx,
                        &site.chrom,
                        site.pos,
                        &site.id,
                        &site.ref_allele,
                        alt,
                        af,
                        dr2_val,
                        site.imputed,
                        &bufs.row_buf,
                        chunk,
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl PlinkBedWriter {
    /// Creates a `PlinkBedWriter` for `out_prefix` with default options.
    pub fn new(out_prefix: &Path) -> Self {
        Self::with_options(out_prefix, 0.0, BedMultiallelic::Skip, 0.0, 0.0)
    }

    /// Creates a `PlinkBedWriter` with explicit hardcall threshold, multiallelic policy, and QC filters.
    pub fn with_options(
        out_prefix: &Path,
        hardcall_thresh: f32,
        bed_multiallelic: BedMultiallelic,
        min_dr2: f32,
        min_maf: f32,
    ) -> Self {
        let (bed_path, bim_path, fam_path, dr2_path) = resolve_plink_output_paths(out_prefix);
        Self {
            bed_path,
            bim_path,
            fam_path,
            dr2_path,
            bed_out: None,
            bim_out: None,
            dr2_out: None,
            n_samples: 0,
            bytes_per_snp: 0,
            hardcall_thresh,
            bed_multiallelic,
            min_dr2,
            min_maf,
            pedigree: None,
            gen_map: None,
            io_opts: IoOptions::default(),
            row_buf: Vec::new(),
            written_sites: 0,
            skipped_multiallelic: 0,
            skipped_qc: 0,
            finished: false,
        }
    }

    /// Attaches a `Pedigree` so `.fam` preserves `PAT` and `MAT` columns.
    pub fn with_pedigree(mut self, pedigree: Pedigree) -> Self {
        self.pedigree = Some(pedigree);
        self
    }

    /// Attaches a `GeneticMap` so `.bim` column 3 (`cM`) is populated accurately.
    pub fn with_genetic_map(mut self, gen_map: GeneticMap) -> Self {
        self.gen_map = Some(Arc::new(gen_map));
        self
    }

    /// Configures Lustre-aware buffer sizing and Linux `O_DIRECT` / macOS `F_NOCACHE` I/O.
    pub fn with_io_options(mut self, io_opts: IoOptions) -> Self {
        self.io_opts = io_opts;
        self
    }

    pub fn written_sites(&self) -> usize {
        self.written_sites
    }

    pub fn skipped_multiallelic(&self) -> usize {
        self.skipped_multiallelic
    }

    pub fn skipped_qc(&self) -> usize {
        self.skipped_qc
    }

    /// Convenience helper: writes an entire `TargetGT` (useful for `VCF -> BED` round-trip).
    pub fn write_target_gt(&mut self, gt: &TargetGT, chrom_ids: &ChromIds) -> Result<()> {
        self.write_header(gt.samples(), chrom_ids)?;
        let n_samples = gt.n_samples();
        let n_haps = gt.n_haps();
        for m in 0..gt.n_markers() {
            let mt = gt.markers();
            let chrom_idx = mt.chrom_idx(m);
            let chrom = chrom_ids.id(chrom_idx).to_owned();
            let pos = mt.pos(m);
            let id = mt.id(m).to_owned();
            let ref_allele = mt.ref_allele(m).to_owned();
            let alt_raw = mt.alt_raw(m);
            let alt_alleles: Vec<String> = if alt_raw == "." {
                Vec::new()
            } else {
                alt_raw.split(',').map(str::to_owned).collect()
            };
            let n_al = 1 + alt_alleles.len();
            let mut counts = vec![0usize; n_al];
            let mut total_called = 0usize;
            let mut hap_alleles = Vec::with_capacity(n_haps);
            for h in 0..n_haps {
                let a = gt.allele(m, h);
                if a < 0 {
                    hap_alleles.push(u8::MAX);
                } else {
                    let au = a as usize;
                    if au < n_al {
                        counts[au] += 1;
                    }
                    total_called += 1;
                    hap_alleles.push(a as u8);
                }
            }
            let af = if total_called == 0 {
                vec![0.0; alt_alleles.len()]
            } else {
                (1..n_al)
                    .map(|al| counts[al] as f32 / total_called as f32)
                    .collect()
            };
            let site = ImputedSiteSummary {
                chrom_idx,
                chrom,
                pos,
                end_pos: mt.end_pos(m),
                id,
                ref_allele,
                alt_alleles: alt_alleles.clone(),
                af,
                dr2: 1.0,
                allele_dr2: vec![1.0; alt_alleles.len()],
                imputed: false,
                hap_alleles,
                dosages: None,
                hap_allele_probs: None,
                genotype_probs: None,
            };
            self.write_site(&site)?;
        }
        let _ = n_samples;
        self.finish()
    }

    /// Writes a prebuilt biallelic `.bed` row alongside its `.bim` and `.dr2.tsv` entries
    /// (used by `--sample-chunk` bit-aligned assembly).
    #[allow(clippy::too_many_arguments)]
    pub fn write_prebuilt_biallelic_row(
        &mut self,
        chrom_idx: u16,
        chrom: &str,
        pos: u32,
        id: &str,
        ref_allele: &str,
        alt_str: &str,
        af_val: f32,
        dr2: f32,
        imputed: bool,
        bed_row: &[u8],
    ) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if bed_row.len() != self.bytes_per_snp {
            bail!(
                "BED row byte length mismatch: expected {}, got {}",
                self.bytes_per_snp,
                bed_row.len()
            );
        }
        let cm = match &self.gen_map {
            Some(gm) => gm.gen_pos(chrom_idx, pos).unwrap_or(0.0),
            None => 0.0,
        };
        let bim = self
            .bim_out
            .as_mut()
            .context("PlinkBedWriter::write_header must be called before write_site")?;
        let id_str = if id.is_empty() { "." } else { id };
        writeln!(
            bim,
            "{chrom}\t{id_str}\t{cm:.6}\t{pos}\t{alt_str}\t{ref_allele}"
        )?;

        let bed = self.bed_out.as_mut().unwrap();
        profiler::add_uncompressed_bytes_out(bed_row.len() as u64);
        bed.send_chunks(vec![bed_row.to_vec()])?;

        let dr2_out = self.dr2_out.as_mut().unwrap();
        writeln!(
            dr2_out,
            "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\t{af_val:.4}\t{dr2:.2}\t{}",
            u8::from(imputed)
        )?;
        self.written_sites += 1;
        Ok(())
    }

    /// Encodes a biallelic 2-bit BED row directly from `hap_alleles` (no `AP`/`GP`/threshold).
    pub fn encode_raw_biallelic_row_from_haps(
        hap_alleles: &[u8],
        n_samples: usize,
        alt_idx: usize,
        n_alleles: usize,
        out_row: &mut [u8],
    ) {
        if n_alleles == 2 && alt_idx == 1 {
            encode_bed_row_biallelic_fast(hap_alleles, n_samples, out_row);
        } else {
            encode_bed_row_multiallelic_alt(hap_alleles, n_samples, alt_idx, out_row);
        }
    }

    /// Encodes a biallelic 2-bit BED row for `site` (at allele `alt_idx`) into `out_row`.
    pub fn encode_biallelic_row(
        site: &ImputedSiteSummary,
        n_samples: usize,
        alt_idx: usize,
        hardcall_thresh: f32,
        out_row: &mut [u8],
    ) {
        let n_al = 1 + site.alt_alleles.len();
        if site.hap_allele_probs.is_none()
            && site.genotype_probs.is_none()
            && n_al == 2
            && alt_idx == 1
        {
            encode_bed_row_biallelic_fast(&site.hap_alleles, n_samples, out_row);
            return;
        }
        out_row.fill(0);
        for s in 0..n_samples {
            let code = sample_bed_code_with(site, s, alt_idx, n_al, hardcall_thresh);
            let byte_idx = s >> 2;
            let shift = (s & 3) << 1;
            out_row[byte_idx] |= code << shift;
        }
    }

    fn write_biallelic_record(
        &mut self,
        site: &ImputedSiteSummary,
        alt_idx: usize,
        alt_str: &str,
        af_val: f32,
        dr2_val: f32,
    ) -> Result<()> {
        let mut row = std::mem::take(&mut self.row_buf);
        Self::encode_biallelic_row(site, self.n_samples, alt_idx, self.hardcall_thresh, &mut row);
        let res = self.write_prebuilt_biallelic_row(
            site.chrom_idx,
            &site.chrom,
            site.pos,
            &site.id,
            &site.ref_allele,
            alt_str,
            af_val,
            dr2_val,
            site.imputed,
            &row,
        );
        self.row_buf = row;
        res
    }

    #[inline]
    #[allow(dead_code)]
    fn sample_bed_code(
        &self,
        site: &ImputedSiteSummary,
        sample: usize,
        alt_idx: usize,
        n_al: usize,
    ) -> u8 {
        sample_bed_code_with(site, sample, alt_idx, n_al, self.hardcall_thresh)
    }
}

#[inline(always)]
fn bed_code_biallelic(a1: u8, a2: u8) -> u8 {
    if a1 == u8::MAX || a2 == u8::MAX {
        return 0b01;
    }
    const CODES: [u8; 3] = [0b11, 0b10, 0b00];
    let idx = usize::from(a1 == 1) + usize::from(a2 == 1);
    CODES[idx]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn encode_bed_row_biallelic_neon(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    use std::arch::aarch64::*;
    let one = vdupq_n_u8(1);
    let three = vdupq_n_u8(3);
    let ff = vdupq_n_u8(u8::MAX);
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s + 16 <= n_samples {
        let pair = unsafe { vld2q_u8(hap_alleles.as_ptr().add(s * 2)) };
        let miss = vorrq_u8(vceqq_u8(pair.0, ff), vceqq_u8(pair.1, ff));
        let is1_0 = vandq_u8(vceqq_u8(pair.0, one), one);
        let is1_1 = vandq_u8(vceqq_u8(pair.1, one), one);
        let sum = vaddq_u8(is1_0, is1_1);
        let non_miss = vsubq_u8(vsubq_u8(three, sum), vshrq_n_u8::<1>(sum));
        let code = vbslq_u8(miss, one, non_miss);
        let even = vuzp1q_u8(code, code);
        let odd = vuzp2q_u8(code, code);
        let pairs = vorrq_u8(even, vshlq_n_u8::<2>(odd));
        let ep = vuzp1q_u8(pairs, pairs);
        let op = vuzp2q_u8(pairs, pairs);
        let packed = vorrq_u8(ep, vshlq_n_u8::<4>(op));
        let word = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(packed));
        out_row[out_idx..out_idx + 4].copy_from_slice(&word.to_le_bytes());
        s += 16;
        out_idx += 4;
    }
    encode_bed_row_biallelic_scalar_from(hap_alleles, n_samples, out_row, s);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn encode_bed_row_biallelic_avx512(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    use std::arch::x86_64::*;
    const EVEN_MASK: u64 = 0x5555_5555_5555_5555;
    let one = _mm512_set1_epi8(1);
    let ff = _mm512_set1_epi8(-1);
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s + 32 <= n_samples {
        let v = unsafe { _mm512_loadu_si512(hap_alleles.as_ptr().add(s * 2) as *const __m512i) };
        let eq1 = _mm512_cmpeq_epi8_mask(v, one);
        let miss_b = _mm512_cmpeq_epi8_mask(v, ff);
        let miss = (miss_b | (miss_b >> 1)) & EVEN_MASK;
        let b0 = eq1 & EVEN_MASK;
        let b1 = (eq1 >> 1) & EVEN_MASK;
        let lo_bits = (!(b0 | b1) & EVEN_MASK) | miss;
        let hi_bits = (!(b0 & b1) & !miss) & EVEN_MASK;
        let packed = lo_bits | (hi_bits << 1);
        out_row[out_idx..out_idx + 8].copy_from_slice(&packed.to_le_bytes());
        s += 32;
        out_idx += 8;
    }
    if s < n_samples {
        encode_bed_row_biallelic_scalar_from(hap_alleles, n_samples, out_row, s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_bed_row_biallelic_avx2_from(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    mut s: usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let ff = _mm256_set1_epi8(-1);
    let one16 = _mm256_set1_epi16(1);
    let three16 = _mm256_set1_epi16(3);
    let mul_pairs = _mm_set1_epi16(0x0401);
    let mul_quads = _mm_set1_epi32(0x0010_0001);
    let pack_shuf = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0);

    let mut out_idx = s >> 2;
    while s + 16 <= n_samples {
        let v = unsafe { _mm256_loadu_si256(hap_alleles.as_ptr().add(s * 2) as *const __m256i) };
        let is_one = _mm256_and_si256(_mm256_cmpeq_epi8(v, one), one);
        let sum16 = _mm256_maddubs_epi16(is_one, one);
        let is_ff = _mm256_cmpeq_epi8(v, ff);
        let non_miss_mask = _mm256_cmpeq_epi16(is_ff, zero);
        let non_miss16 = _mm256_sub_epi16(_mm256_sub_epi16(three16, sum16), _mm256_srli_epi16::<1>(sum16));
        let code16 = _mm256_blendv_epi8(one16, non_miss16, non_miss_mask);
        let lo = _mm256_castsi256_si128(code16);
        let hi = _mm256_extracti128_si256::<1>(code16);
        let codes_u8 = _mm_packus_epi16(lo, hi);
        let pair16 = _mm_maddubs_epi16(codes_u8, mul_pairs);
        let quad32 = _mm_madd_epi16(pair16, mul_quads);
        let packed = _mm_shuffle_epi8(quad32, pack_shuf);
        let word = _mm_cvtsi128_si32(packed) as u32;
        out_row[out_idx..out_idx + 4].copy_from_slice(&word.to_le_bytes());
        s += 16;
        out_idx += 4;
    }
    encode_bed_row_biallelic_scalar_from(hap_alleles, n_samples, out_row, s);
}

fn encode_bed_row_biallelic_scalar_from(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    start_sample: usize,
) {
    let mut s = start_sample;
    let mut out_idx = start_sample >> 2;
    let full_end = n_samples & !3;
    while s < full_end {
        let h = s * 2;
        let c0 = bed_code_biallelic(hap_alleles[h], hap_alleles[h + 1]);
        let c1 = bed_code_biallelic(hap_alleles[h + 2], hap_alleles[h + 3]);
        let c2 = bed_code_biallelic(hap_alleles[h + 4], hap_alleles[h + 5]);
        let c3 = bed_code_biallelic(hap_alleles[h + 6], hap_alleles[h + 7]);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = bed_code_biallelic(hap_alleles[h], hap_alleles[h + 1]);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
}

fn encode_bed_row_biallelic_fast(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            unsafe { encode_bed_row_biallelic_avx512(hap_alleles, n_samples, out_row) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe { encode_bed_row_biallelic_avx2_from(hap_alleles, n_samples, out_row, 0) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { encode_bed_row_biallelic_neon(hap_alleles, n_samples, out_row) };
        return;
    }
    #[allow(unreachable_code)]
    encode_bed_row_biallelic_scalar_from(hap_alleles, n_samples, out_row, 0);
}

fn encode_bed_row_multiallelic_alt(
    hap_alleles: &[u8],
    n_samples: usize,
    alt_idx: usize,
    out_row: &mut [u8],
) {
    #[inline(always)]
    fn code_for(a1: u8, a2: u8, alt_idx: usize) -> u8 {
        if a1 == u8::MAX || a2 == u8::MAX {
            return 0b01;
        }
        const CODES: [u8; 3] = [0b11, 0b10, 0b00];
        let idx = usize::from(a1 as usize == alt_idx) + usize::from(a2 as usize == alt_idx);
        CODES[idx]
    }
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    let full_end = n_samples & !3;
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s < full_end {
        let h = s * 2;
        let c0 = code_for(hap_alleles[h], hap_alleles[h + 1], alt_idx);
        let c1 = code_for(hap_alleles[h + 2], hap_alleles[h + 3], alt_idx);
        let c2 = code_for(hap_alleles[h + 4], hap_alleles[h + 5], alt_idx);
        let c3 = code_for(hap_alleles[h + 6], hap_alleles[h + 7], alt_idx);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = code_for(hap_alleles[h], hap_alleles[h + 1], alt_idx);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
}

#[inline]
fn sample_bed_code_with(
    site: &ImputedSiteSummary,
    sample: usize,
    alt_idx: usize,
    n_al: usize,
    hardcall_thresh: f32,
) -> u8 {
    let h1 = sample << 1;
    let h2 = h1 | 1;

    // 1. Prefer haplotype allele probabilities if available
    if let Some(ref ap) = site.hap_allele_probs {
        let base1 = h1 * n_al;
        let base2 = h2 * n_al;
        if alt_idx == 1 && n_al == 2 {
            let a1_0 = ap[base1];
            let a1_1 = ap[base1 + 1];
            let a2_0 = ap[base2];
            let a2_1 = ap[base2 + 1];
            let p00 = a1_0 * a2_0; // A2/A2 (REF/REF) -> 0b11
            let p01 = a1_0 * a2_1 + a1_1 * a2_0; // A1/A2 -> 0b10
            let p11 = a1_1 * a2_1; // A1/A1 (ALT/ALT) -> 0b00
            return probs_to_bed_code(p00, p01, p11, hardcall_thresh);
        } else {
            let p1 = ap[base1 + alt_idx];
            let p2 = ap[base2 + alt_idx];
            let q1 = 1.0 - p1;
            let q2 = 1.0 - p2;
            let p00 = q1 * q2;
            let p01 = q1 * p2 + p1 * q2;
            let p11 = p1 * p2;
            return probs_to_bed_code(p00, p01, p11, hardcall_thresh);
        }
    }

    // 2. Else use genotype_probs if available (biallelic)
    if let Some(ref gp) = site.genotype_probs
        && n_al == 2
        && alt_idx == 1
    {
        let base = sample * 3;
        return probs_to_bed_code(gp[base], gp[base + 1], gp[base + 2], hardcall_thresh);
    }

    // 3. Fall back to hard-called hap_alleles
    let a1 = site.hap_alleles[h1];
    let a2 = site.hap_alleles[h2];
    if a1 == u8::MAX || a2 == u8::MAX {
        return 0b01;
    }
    let d1 = u8::from(a1 as usize == alt_idx);
    let d2 = u8::from(a2 as usize == alt_idx);
    match d1 + d2 {
        0 => 0b11, // REF/REF = A2/A2
        1 => 0b10, // REF/ALT = A1/A2
        2 => 0b00, // ALT/ALT = A1/A1
        _ => 0b01,
    }
}

/// Concatenates per-chunk 2-bit variant rows (`shard_rows[c]` with `chunk_sample_counts[c]` samples)
/// into a single bit-aligned output row `out_row` (length `ceil(sum(chunk_sample_counts) / 4)`).
///
/// Handles non-multiple-of-4 chunk boundaries cleanly for both PLINK1 `.bed` and PLINK2 `.pgen`.
pub fn bit_interleave_2bit_rows(
    shard_rows: &[&[u8]],
    chunk_sample_counts: &[usize],
    out_row: &mut [u8],
) {
    out_row.fill(0);
    let mut bit_offset = 0usize;
    for (&row_c, &n_c) in shard_rows.iter().zip(chunk_sample_counts.iter()) {
        if n_c == 0 {
            continue;
        }
        let byte_idx = bit_offset >> 3;
        let bit_shift = bit_offset & 7;
        let full_bytes = n_c >> 2;
        let rem_samples = n_c & 3;

        if bit_shift == 0 {
            let n_bytes = n_c.div_ceil(4);
            out_row[byte_idx..byte_idx + n_bytes].copy_from_slice(&row_c[..n_bytes]);
            if rem_samples > 0 {
                let mask = (1u8 << (rem_samples << 1)) - 1;
                out_row[byte_idx + full_bytes] &= mask;
            }
        } else {
            let rshift = 8 - bit_shift;
            for b in 0..full_bytes {
                let v = row_c[b];
                out_row[byte_idx + b] |= v << bit_shift;
                out_row[byte_idx + b + 1] |= v >> rshift;
            }
            if rem_samples > 0 {
                let rem_bits = rem_samples << 1;
                let mask = (1u8 << rem_bits) - 1;
                let v = row_c[full_bytes] & mask;
                out_row[byte_idx + full_bytes] |= v << bit_shift;
                if bit_shift + rem_bits > 8 {
                    out_row[byte_idx + full_bytes + 1] |= v >> rshift;
                }
            }
        }
        bit_offset += n_c << 1;
    }
}

#[inline]
fn probs_to_bed_code(p00: f32, p01: f32, p11: f32, hardcall_thresh: f32) -> u8 {
    let max_p = p00.max(p01).max(p11);
    if !max_p.is_finite() || max_p < hardcall_thresh {
        return 0b01; // missing
    }
    if p11 >= p00 && p11 >= p01 {
        0b00 // A1/A1 (ALT/ALT)
    } else if p01 >= p00 {
        0b10 // A1/A2 (het)
    } else {
        0b11 // A2/A2 (REF/REF)
    }
}

impl ImputedWriter for PlinkBedWriter {
    fn write_header(&mut self, samples: &SampleTable, _chrom_ids: &ChromIds) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if let Some(parent) = self.bed_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        self.n_samples = samples.len();
        self.bytes_per_snp = self.n_samples.div_ceil(4);
        self.row_buf = vec![0u8; self.bytes_per_snp];

        // Write .fam
        {
            let fam_file = File::create(&self.fam_path)?;
            let mut fam = BufWriter::with_capacity(1024 * 1024, fam_file);
            for (s, id) in samples.ids().iter().enumerate() {
                let pat = self
                    .pedigree
                    .as_ref()
                    .and_then(|p| p.father(s))
                    .map_or("0", |f| samples.id(f));
                let mat = self
                    .pedigree
                    .as_ref()
                    .and_then(|p| p.mother(s))
                    .map_or("0", |m| samples.id(m));
                writeln!(fam, "{id}\t{id}\t{pat}\t{mat}\t0\t-9")?;
            }
            fam.flush()?;
        }

        // Open .bed and write 3-byte magic, then hand over to AsyncStreamWriter
        let mut bed = DirectBufWriter::create(&self.bed_path, self.io_opts)?;
        bed.write_all(&BED_MAGIC)?;
        profiler::add_disk_bytes_out(BED_MAGIC.len() as u64);
        self.bed_out = Some(AsyncStreamWriter::create(bed, false)?);

        let sidecar_cap = self.io_opts.buffer_bytes.clamp(1024 * 1024, 4 * 1024 * 1024);

        // Open .bim
        let bim = BufWriter::with_capacity(sidecar_cap, File::create(&self.bim_path)?);
        self.bim_out = Some(bim);

        // Open .dr2.tsv and write header
        let mut dr2 = BufWriter::with_capacity(sidecar_cap, File::create(&self.dr2_path)?);
        writeln!(dr2, "CHROM\tPOS\tID\tREF\tALT\tAF\tDR2\tIMP")?;
        self.dr2_out = Some(dr2);

        Ok(())
    }

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if site.hap_alleles.len() != 2 * self.n_samples {
            bail!(
                "site {}:{}: expected {} hap alleles, got {}",
                site.chrom,
                site.pos,
                2 * self.n_samples,
                site.hap_alleles.len()
            );
        }

        if site.dr2 < self.min_dr2 {
            self.skipped_qc += 1;
            return Ok(());
        }

        if site.alt_alleles.is_empty() {
            if self.min_maf > 0.0 {
                self.skipped_qc += 1;
                return Ok(());
            }
            return self.write_biallelic_record(site, 1, ".", 0.0, site.dr2);
        }

        if site.alt_alleles.len() == 1 {
            let af = site.af.first().copied().unwrap_or(0.0);
            let maf = af.min(1.0 - af);
            if maf < self.min_maf {
                self.skipped_qc += 1;
                return Ok(());
            }
            let dr2_val = site.allele_dr2.first().copied().unwrap_or(site.dr2);
            return self.write_biallelic_record(site, 1, &site.alt_alleles[0], af, dr2_val);
        }

        // Multiallelic site
        match self.bed_multiallelic {
            BedMultiallelic::Skip => {
                self.skipped_multiallelic += 1;
                Ok(())
            }
            BedMultiallelic::Split => {
                for (k, alt) in site.alt_alleles.iter().enumerate() {
                    let af = site.af.get(k).copied().unwrap_or(0.0);
                    let maf = af.min(1.0 - af);
                    if maf < self.min_maf {
                        self.skipped_qc += 1;
                        continue;
                    }
                    let dr2_val = site.allele_dr2.get(k).copied().unwrap_or(site.dr2);
                    self.write_biallelic_record(site, k + 1, alt, af, dr2_val)?;
                }
                Ok(())
            }
        }
    }

    fn write_sites_batch(&mut self, sites: &[ImputedSiteSummary]) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if sites.len() <= 1 {
            for site in sites {
                self.write_site(site)?;
            }
            return Ok(());
        }

        let mut items: Vec<(&ImputedSiteSummary, usize, &str, f32, f32)> =
            Vec::with_capacity(sites.len());
        for site in sites {
            if site.hap_alleles.len() != 2 * self.n_samples {
                bail!(
                    "site {}:{}: expected {} hap alleles, got {}",
                    site.chrom,
                    site.pos,
                    2 * self.n_samples,
                    site.hap_alleles.len()
                );
            }
            if site.dr2 < self.min_dr2 {
                self.skipped_qc += 1;
                continue;
            }
            if site.alt_alleles.is_empty() {
                if self.min_maf > 0.0 {
                    self.skipped_qc += 1;
                    continue;
                }
                items.push((site, 1, ".", 0.0, site.dr2));
            } else if site.alt_alleles.len() == 1 {
                let af = site.af.first().copied().unwrap_or(0.0);
                if af.min(1.0 - af) < self.min_maf {
                    self.skipped_qc += 1;
                    continue;
                }
                let dr2_val = site.allele_dr2.first().copied().unwrap_or(site.dr2);
                items.push((site, 1, &site.alt_alleles[0], af, dr2_val));
            } else {
                match self.bed_multiallelic {
                    BedMultiallelic::Skip => {
                        self.skipped_multiallelic += 1;
                    }
                    BedMultiallelic::Split => {
                        for (k, alt) in site.alt_alleles.iter().enumerate() {
                            let af = site.af.get(k).copied().unwrap_or(0.0);
                            if af.min(1.0 - af) < self.min_maf {
                                self.skipped_qc += 1;
                                continue;
                            }
                            let dr2_val = site.allele_dr2.get(k).copied().unwrap_or(site.dr2);
                            items.push((site, k + 1, alt.as_str(), af, dr2_val));
                        }
                    }
                }
            }
        }

        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (site, alt_idx, alt_str, af_val, dr2_val) = items[0];
            return self.write_biallelic_record(site, alt_idx, alt_str, af_val, dr2_val);
        }

        if self.bim_out.is_none() || self.bed_out.is_none() || self.dr2_out.is_none() {
            bail!("PlinkBedWriter::write_header must be called before write_site");
        }

        let n_samples = self.n_samples;
        let bytes_per_snp = self.bytes_per_snp;
        let hardcall_thresh = self.hardcall_thresh;
        let gen_map = self.gen_map.as_ref();

        let encoded: Vec<(Vec<u8>, String, String)> = items
            .par_iter()
            .map(|&(site, alt_idx, alt_str, af_val, dr2_val)| {
                let mut bed_row = vec![0u8; bytes_per_snp];
                Self::encode_biallelic_row(site, n_samples, alt_idx, hardcall_thresh, &mut bed_row);

                let cm = match gen_map {
                    Some(gm) => gm.gen_pos(site.chrom_idx, site.pos).unwrap_or(0.0),
                    None => 0.0,
                };
                let id_str = if site.id.is_empty() { "." } else { &site.id };

                let mut bim_line = String::with_capacity(64);
                let _ = writeln!(
                    bim_line,
                    "{}\t{id_str}\t{cm:.6}\t{}\t{alt_str}\t{}",
                    site.chrom, site.pos, site.ref_allele
                );

                let mut dr2_line = String::with_capacity(64);
                let _ = writeln!(
                    dr2_line,
                    "{}\t{}\t{id_str}\t{}\t{alt_str}\t{af_val:.4}\t{dr2_val:.2}\t{}",
                    site.chrom,
                    site.pos,
                    site.ref_allele,
                    u8::from(site.imputed)
                );
                (bed_row, bim_line, dr2_line)
            })
            .collect();

        let bim = self.bim_out.as_mut().unwrap();
        let bed = self.bed_out.as_mut().unwrap();
        let dr2 = self.dr2_out.as_mut().unwrap();
        let n_encoded = encoded.len();
        let mut bed_chunks = Vec::with_capacity(n_encoded);
        let mut uncomp_bytes = 0u64;
        for (bed_row, bim_line, dr2_line) in encoded {
            bim.write_all(bim_line.as_bytes())?;
            dr2.write_all(dr2_line.as_bytes())?;
            uncomp_bytes += bed_row.len() as u64;
            bed_chunks.push(bed_row);
        }
        profiler::add_uncompressed_bytes_out(uncomp_bytes);
        bed.send_chunks(bed_chunks)?;
        self.written_sites += n_encoded;
        Ok(())
    }

    fn fused_encoder(&self) -> Option<crate::io::FusedEncoder> {
        self.bed_out.as_ref()?;
        Some(crate::io::FusedEncoder::Bed(BedFusedEncoder {
            n_samples: self.n_samples,
            bytes_per_snp: self.bytes_per_snp,
            hardcall_thresh: self.hardcall_thresh,
            bed_multiallelic: self.bed_multiallelic,
            min_dr2: self.min_dr2,
            min_maf: self.min_maf,
            gen_map: self.gen_map.clone(),
        }))
    }

    fn write_preencoded_chunk(&mut self, chunk: PreencodedChunk) -> Result<()> {
        self.written_sites += chunk.written_sites;
        self.skipped_qc += chunk.skipped_qc;
        self.skipped_multiallelic += chunk.skipped_multiallelic;
        if chunk.uncomp_bytes > 0 {
            profiler::add_uncompressed_bytes_out(chunk.uncomp_bytes);
        }
        if !chunk.sidecar_primary.is_empty() {
            let bim = self
                .bim_out
                .as_mut()
                .context("PlinkBedWriter::write_header must be called before writing chunks")?;
            bim.write_all(&chunk.sidecar_primary)?;
        }
        if !chunk.sidecar_secondary.is_empty() {
            let dr2 = self
                .dr2_out
                .as_mut()
                .context("PlinkBedWriter::write_header must be called before writing chunks")?;
            dr2.write_all(&chunk.sidecar_secondary)?;
        }
        if !chunk.primary.is_empty() {
            let bed = self
                .bed_out
                .as_mut()
                .context("PlinkBedWriter::write_header must be called before writing chunks")?;
            bed.send_chunks(vec![chunk.primary])?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if self.finished {
            return Ok(());
        }
        if let Some(bed) = self.bed_out.take() {
            bed.finish()?;
        }
        if let Some(ref mut bim) = self.bim_out {
            bim.flush()?;
        }
        if let Some(ref mut dr2) = self.dr2_out {
            dr2.flush()?;
        }
        self.finished = true;
        if self.skipped_multiallelic > 0 || self.skipped_qc > 0 {
            log::info!(
                "PlinkBedWriter finished: written={}, skipped_multiallelic={}, skipped_qc={}",
                self.written_sites,
                self.skipped_multiallelic,
                self.skipped_qc
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn bed_lut_roundtrip_all_genotypes() {
        // S0: 0/0 (11), S1: 0/1 (10), S2: 1/1 (00), S3: ./. (01)
        let byte = 0b01_00_10_11u8;
        let decoded = BED_LUT[byte as usize];
        assert_eq!(decoded, [(0, 0), (0, 1), (1, 1), (-1, -1)]);

        // Wait: LSB sample 0 is bits 0..1 = 0b11 -> (0,0)
        // Sample 1 is bits 2..3 = 0b10 -> (0,1)
        // Sample 2 is bits 4..5 = 0b00 -> (1,1)
        // Sample 3 is bits 6..7 = 0b01 -> (-1,-1)
        let swapped = BED_SWAPPED_LUT[byte as usize];
        assert_eq!(swapped, [(1, 1), (0, 1), (0, 0), (-1, -1)]);
    }

    #[test]
    fn rejects_individual_major_bed() {
        let dir = tempdir().unwrap();
        let prefix = dir.path().join("indiv");
        std::fs::write(prefix.with_extension("fam"), "S1 S1 0 0 1 -9\n").unwrap();
        std::fs::write(prefix.with_extension("bim"), "22 rs1 0 100 G A\n").unwrap();
        std::fs::write(prefix.with_extension("bed"), [0x6c, 0x1b, 0x00, 0x00]).unwrap();
        let err = PlinkBedReader::open(&prefix).err().unwrap();
        assert!(err.to_string().contains("individual-major"));
    }

    #[test]
    fn allele_reconciliation_cases() {
        assert_eq!(
            reconcile_biallelic_alleles("G", "A", "A", "G", false),
            AlleleMatch::Exact
        );
        assert_eq!(
            reconcile_biallelic_alleles("A", "G", "A", "G", false),
            AlleleMatch::Swapped
        );
        assert_eq!(
            reconcile_biallelic_alleles("C", "T", "A", "G", false),
            AlleleMatch::DropMismatch
        );
        assert_eq!(
            reconcile_biallelic_alleles("C", "T", "A", "G", true),
            AlleleMatch::StrandFlipExact
        );
        assert_eq!(
            reconcile_biallelic_alleles("T", "C", "A", "G", true),
            AlleleMatch::StrandFlipSwapped
        );
        assert_eq!(
            reconcile_biallelic_alleles("T", "A", "A", "T", true),
            AlleleMatch::DropAmbiguous
        );
        assert_eq!(
            reconcile_biallelic_alleles("C", "G", "C", "G", true),
            AlleleMatch::DropAmbiguous
        );
    }

    #[test]
    fn writer_hardcall_thresh_and_multiallelic_split() {
        let dir = tempdir().unwrap();
        let prefix = dir.path().join("out");
        let samples = SampleTable::all_diploid(vec!["S1".into(), "S2".into()]).unwrap();
        let chrom_ids = ChromIds::new();

        let mut writer =
            PlinkBedWriter::with_options(&prefix, 0.9, BedMultiallelic::Split, 0.0, 0.0);
        writer.write_header(&samples, &chrom_ids).unwrap();

        // Triallelic site: S1 has confident (0, 2) (prob 0.95*0.95 = 0.9025 >= 0.9),
        // S2 has uncertain (0.5, 0.5) -> missing on both split alleles!
        let site = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 1000,
            end_pos: -1,
            id: "rs_multi".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["C".into(), "G".into()],
            af: vec![0.1, 0.4],
            dr2: 0.88,
            allele_dr2: vec![0.88, 0.88],
            imputed: true,
            hap_alleles: vec![0, 2, 0, 1],
            dosages: Some(vec![0.04, 0.98, 0.9, 0.1]),
            hap_allele_probs: Some(vec![
                0.96, 0.02, 0.02, // S1 h1: REF=0.96
                0.02, 0.02, 0.96, // S1 h2: ALT2=0.96
                0.50, 0.45, 0.05, // S2 h1: uncertain between REF and C
                0.50, 0.45, 0.05, // S2 h2: uncertain between REF and C
            ]),
            genotype_probs: None,
        };
        writer.write_site(&site).unwrap();
        writer.finish().unwrap();
        assert_eq!(writer.written_sites(), 2);

        let mut reader = PlinkBedReader::open(&prefix).unwrap();
        let gt = reader.read_all().unwrap();
        assert_eq!(gt.n_markers(), 2);
        // Split 1 (A vs C): S1 is REF/REF (0,0), S2 is missing (-1,-1) because max prob 0.495 < 0.9
        assert_eq!((gt.allele(0, 0), gt.allele(0, 1)), (0, 0));
        assert_eq!((gt.allele(0, 2), gt.allele(0, 3)), (-1, -1));
        // Split 2 (A vs G): S1 is REF/G (0,1), S2 is confident non-G (0,0) because 0.95^2 = 0.9025 >= 0.9
        assert_eq!((gt.allele(1, 0), gt.allele(1, 1)), (0, 1));
        assert_eq!((gt.allele(1, 2), gt.allele(1, 3)), (0, 0));

        let dr2_text = std::fs::read_to_string(prefix.with_extension("dr2.tsv")).unwrap();
        assert!(dr2_text.contains("CHROM\tPOS\tID\tREF\tALT\tAF\tDR2\tIMP"));
        assert!(dr2_text.contains("22\t1000\trs_multi\tA\tG\t0.4000\t0.88\t1"));
    }

    #[test]
    fn bit_interleave_handles_non_multiple_of_4_chunks() {
        let codes: Vec<u8> = (0..37).map(|i| ((i * 3 + 1) % 4) as u8).collect();
        let mut expected = vec![0u8; codes.len().div_ceil(4)];
        for (s, &c) in codes.iter().enumerate() {
            expected[s >> 2] |= c << ((s & 3) << 1);
        }

        for &chunk_size in &[1usize, 2, 3, 4, 5, 7, 15, 16, 17] {
            let mut shard_storage = Vec::new();
            let mut counts = Vec::new();
            for chunk in codes.chunks(chunk_size) {
                let mut row = vec![0u8; chunk.len().div_ceil(4)];
                for (i, &c) in chunk.iter().enumerate() {
                    row[i >> 2] |= c << ((i & 3) << 1);
                }
                shard_storage.push(row);
                counts.push(chunk.len());
            }
            let shard_refs: Vec<&[u8]> = shard_storage.iter().map(Vec::as_slice).collect();
            let mut merged = vec![0u8; expected.len()];
            bit_interleave_2bit_rows(&shard_refs, &counts, &mut merged);
            assert_eq!(merged, expected, "chunk_size={chunk_size}");
        }
    }

    #[test]
    fn bed_write_sites_batch_matches_serial_write_site() {
        let dir = tempdir().unwrap();
        for &n_samples in &[1usize, 5, 13] {
            let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
            let samples = SampleTable::all_diploid(ids).unwrap();
            let chrom_ids = ChromIds::new();

            let sites: Vec<ImputedSiteSummary> = (0..4)
                .map(|m| {
                    let hap_alleles: Vec<u8> = (0..n_samples * 2)
                        .map(|h| {
                            if (h + m) % 11 == 0 {
                                u8::MAX
                            } else {
                                ((h * 3 + m) % 2) as u8
                            }
                        })
                        .collect();
                    ImputedSiteSummary {
                        chrom_idx: 0,
                        chrom: "22".into(),
                        pos: 1000 + (m as u32) * 100,
                        end_pos: -1,
                        id: format!("rs{m}"),
                        ref_allele: "A".into(),
                        alt_alleles: vec!["G".into()],
                        af: vec![0.25],
                        dr2: 0.9,
                        allele_dr2: vec![0.9],
                        imputed: m % 2 == 0,
                        hap_alleles,
                        dosages: None,
                        hap_allele_probs: None,
                        genotype_probs: None,
                    }
                })
                .collect();

            let p_serial = dir.path().join(format!("serial_{n_samples}"));
            let mut w_serial = PlinkBedWriter::new(&p_serial);
            w_serial.write_header(&samples, &chrom_ids).unwrap();
            for s in &sites {
                w_serial.write_site(s).unwrap();
            }
            w_serial.finish().unwrap();

            let p_batch = dir.path().join(format!("batch_{n_samples}"));
            let mut w_batch = PlinkBedWriter::new(&p_batch);
            w_batch.write_header(&samples, &chrom_ids).unwrap();
            w_batch.write_sites_batch(&sites).unwrap();
            w_batch.finish().unwrap();

            assert_eq!(
                std::fs::read(p_serial.with_extension("bed")).unwrap(),
                std::fs::read(p_batch.with_extension("bed")).unwrap()
            );
            assert_eq!(
                std::fs::read(p_serial.with_extension("bim")).unwrap(),
                std::fs::read(p_batch.with_extension("bim")).unwrap()
            );
            assert_eq!(
                std::fs::read(p_serial.with_extension("dr2.tsv")).unwrap(),
                std::fs::read(p_batch.with_extension("dr2.tsv")).unwrap()
            );
        }
    }

    #[test]
    fn bed_seeking_chrom_interval_and_excluded_gap_runs() {
        let dir = tempdir().unwrap();
        let prefix = dir.path().join("multi_chrom");
        // 8 samples -> 2 bytes/SNP
        let mut fam = String::new();
        for s in 0..8 {
            fam.push_str(&format!("S{s} S{s} 0 0 1 -9\n"));
        }
        std::fs::write(prefix.with_extension("fam"), fam).unwrap();

        let mut bim = String::new();
        let mut bed = Vec::from(BED_MAGIC);
        // Chroms 1, 2, 3 (5 SNPs each = 15 SNPs total). Each row gets distinct bytes [m, m+1].
        let mut raw_idx = 0u8;
        for chrom in ["1", "2", "3"] {
            for k in 0..5u32 {
                let pos = (k + 1) * 100;
                bim.push_str(&format!("{chrom}\trs_{chrom}_{pos}\t0\t{pos}\tG\tA\n"));
                bed.push(raw_idx);
                bed.push(raw_idx.wrapping_add(100));
                raw_idx += 1;
            }
        }
        std::fs::write(prefix.with_extension("bim"), bim).unwrap();
        std::fs::write(prefix.with_extension("bed"), &bed).unwrap();

        // (a) Seek strictly to chrom 2:200-400 (raw_snp_idx 6, 7, 8)
        let chrom_ids = new_shared_chrom_ids();
        let ci = crate::core::ChromInterval::parse(
            "2:200-400",
            &mut chrom_ids.write().unwrap(),
        )
        .unwrap();
        let filters = ExcludeFilters::from_paths(None, None, Some(ci)).unwrap();
        let mut r = PlinkBedReader::open_with_io(
            &prefix,
            Arc::clone(&chrom_ids),
            filters,
            IoOptions::new(false, 64 * 1024),
        )
        .unwrap();
        assert_eq!(r.n_markers(), 3);
        let mut got = Vec::new();
        while let Some(rec) = TargetRecordIter::next_record(&mut r).unwrap() {
            got.push((rec.marker.pos, rec.row.packed_bed_bytes().unwrap().to_vec()));
        }
        assert_eq!(
            got,
            vec![
                (200, vec![6, 106]),
                (300, vec![7, 107]),
                (400, vec![8, 108]),
            ]
        );

        // (b) Gap-split test: force tiny gap_limit_bytes=0 on reader after excluding middle SNPs
        let mut ex_filters = ExcludeFilters::default();
        for pos in [300, 400] {
            ex_filters.exclude_markers.insert(format!("rs_1_{pos}"));
        }
        let ci1 = crate::core::ChromInterval::parse(
            "1",
            &mut chrom_ids.write().unwrap(),
        )
        .unwrap();
        ex_filters.chrom_int = Some(ci1);
        let mut r_gap = PlinkBedReader::open_with_io(
            &prefix,
            chrom_ids,
            ex_filters,
            IoOptions::new(false, 64 * 1024),
        )
        .unwrap();
        r_gap.gap_limit_bytes = 0; // force exact split on any skipped row
        assert_eq!(r_gap.n_markers(), 3); // pos 100 (idx 0), 200 (idx 1), 500 (idx 4)
        let h0 = r_gap.compute_run_hint_end();
        assert_eq!(h0, 3 + 2 * 2); // run covers only idx 0..=1
        let rec0 = TargetRecordIter::next_record(&mut r_gap).unwrap().unwrap();
        let rec1 = TargetRecordIter::next_record(&mut r_gap).unwrap().unwrap();
        let h2 = r_gap.compute_run_hint_end();
        assert_eq!(h2, 3 + 5 * 2); // second run covers idx 4
        let rec2 = TargetRecordIter::next_record(&mut r_gap).unwrap().unwrap();
        assert_eq!(rec0.row.packed_bed_bytes().unwrap(), &[0, 100]);
        assert_eq!(rec1.row.packed_bed_bytes().unwrap(), &[1, 101]);
        assert_eq!(rec2.row.packed_bed_bytes().unwrap(), &[4, 104]);
        assert!(TargetRecordIter::next_record(&mut r_gap).unwrap().is_none());
    }

    #[test]
    fn bed_simd_encoding_matches_scalar_across_all_lengths() {
        for n_samples in 0usize..=131 {
            let hap_alleles: Vec<u8> = (0..n_samples * 2)
                .map(|i| match (i * 7 + n_samples) % 11 {
                    0 => u8::MAX,
                    1 | 4 | 7 => 1,
                    _ => 0,
                })
                .collect();
            let n_bytes = n_samples.div_ceil(4);
            let mut fast_row = vec![0xffu8; n_bytes + 3];
            let mut scalar_row = vec![0xffu8; n_bytes + 3];
            encode_bed_row_biallelic_fast(&hap_alleles, n_samples, &mut fast_row);
            scalar_row[n_bytes..].fill(0);
            encode_bed_row_biallelic_scalar_from(&hap_alleles, n_samples, &mut scalar_row, 0);
            assert_eq!(fast_row, scalar_row, "mismatch at n_samples={n_samples}");
        }
    }

    #[test]
    fn bed_fused_encoder_matches_write_site_byte_for_byte() {
        let dir = tempdir().unwrap();
        let n_samples = 37usize;
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let mut chrom_ids = ChromIds::new();
        let cidx = chrom_ids.get_or_insert("22").unwrap();

        let sites = vec![
            ImputedSiteSummary {
                chrom_idx: cidx,
                chrom: "22".into(),
                pos: 100,
                end_pos: -1,
                id: "rs_bi".into(),
                ref_allele: "A".into(),
                alt_alleles: vec!["G".into()],
                af: vec![0.25],
                dr2: 0.95,
                allele_dr2: vec![0.95],
                imputed: true,
                hap_alleles: (0..n_samples * 2)
                    .map(|i| if i % 13 == 0 { u8::MAX } else { (i % 3 == 0) as u8 })
                    .collect(),
                dosages: Some(vec![0.1; n_samples]),
                hap_allele_probs: None,
                genotype_probs: None,
            },
            ImputedSiteSummary {
                chrom_idx: cidx,
                chrom: "22".into(),
                pos: 200,
                end_pos: -1,
                id: ".".into(),
                ref_allele: "C".into(),
                alt_alleles: vec!["T".into(), "A".into()],
                af: vec![0.15, 0.05],
                dr2: 0.88,
                allele_dr2: vec![0.88, 0.72],
                imputed: false,
                hap_alleles: (0..n_samples * 2).map(|i| (i % 3) as u8).collect(),
                dosages: None,
                hap_allele_probs: None,
                genotype_probs: None,
            },
            ImputedSiteSummary {
                chrom_idx: cidx,
                chrom: "22".into(),
                pos: 300,
                end_pos: -1,
                id: "rs_low_dr2".into(),
                ref_allele: "G".into(),
                alt_alleles: vec!["A".into()],
                af: vec![0.4],
                dr2: 0.1,
                allele_dr2: vec![0.1],
                imputed: true,
                hap_alleles: vec![0; n_samples * 2],
                dosages: None,
                hap_allele_probs: None,
                genotype_probs: None,
            },
        ];

        for policy in [BedMultiallelic::Skip, BedMultiallelic::Split] {
            let tag = match policy {
                BedMultiallelic::Skip => "skip",
                BedMultiallelic::Split => "split",
            };
            let p_serial = dir.path().join(format!("serial_{tag}"));
            let mut w_serial =
                PlinkBedWriter::with_options(&p_serial, 0.0, policy, 0.5, 0.02);
            w_serial.write_header(&samples, &chrom_ids).unwrap();
            for s in &sites {
                w_serial.write_site(s).unwrap();
            }
            w_serial.finish().unwrap();

            let p_fused = dir.path().join(format!("fused_{tag}"));
            let mut w_fused =
                PlinkBedWriter::with_options(&p_fused, 0.0, policy, 0.5, 0.02);
            w_fused.write_header(&samples, &chrom_ids).unwrap();
            let enc = match w_fused.fused_encoder().unwrap() {
                crate::io::FusedEncoder::Bed(b) => b,
                _ => unreachable!(),
            };
            let mut bufs = enc.new_worker_bufs();
            let mut chunk = PreencodedChunk::default();
            for s in &sites {
                let alt_raw = if s.alt_alleles.is_empty() {
                    ".".to_owned()
                } else {
                    s.alt_alleles.join(",")
                };
                let meta = crate::io::RawSiteMeta {
                    chrom_idx: s.chrom_idx,
                    chrom: &s.chrom,
                    pos: s.pos,
                    end_pos: s.end_pos,
                    id: &s.id,
                    ref_allele: &s.ref_allele,
                    alt_raw: &alt_raw,
                    n_alleles: 1 + s.alt_alleles.len(),
                    af: &s.af,
                    dr2: s.dr2,
                    allele_dr2: &s.allele_dr2,
                    imputed: s.imputed,
                };
                enc.encode_raw_site(&meta, &s.hap_alleles, &mut bufs, &mut chunk)
                    .unwrap();
            }
            w_fused.write_preencoded_chunk(chunk).unwrap();
            w_fused.finish().unwrap();

            for ext in ["bed", "bim", "fam", "dr2.tsv"] {
                assert_eq!(
                    std::fs::read(p_serial.with_extension(ext)).unwrap(),
                    std::fs::read(p_fused.with_extension(ext)).unwrap(),
                    "mismatch for {tag}.{ext}"
                );
            }
        }
    }
}
