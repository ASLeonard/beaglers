//! Pure-Rust uncompressed PLINK2 `.pgen` / `.pvar` / `.psam` writer
//! supporting PGEN storage mode `0x02` (hard-call 2-bit genotypes) and
//! mode `0x10` (2-bit `GT` + 16-bit little-endian `DS` dosage track).

use crate::io::{DirectBufWriter, ImputedSiteSummary, ImputedWriter, IoOptions};
use anyhow::{Context, Result, bail};
use crate::core::{BedMultiallelic, ChromIds, GeneticMap, Pedigree, SampleTable, profiler};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;
use wide::f32x8;

/// PGEN 2-byte file magic (`0x6c, 0x1b`).
pub const PGEN_MAGIC: [u8; 2] = [0x6c, 0x1b];
/// Fixed-width uncompressed 2-bit hard-call PGEN mode (`0x02`).
pub const PGEN_MODE_HARDCALL: u8 = 0x02;
/// Variable-width PGEN mode (`0x10`) supporting 2-bit `GT` + 16-bit `DS` dosage track.
pub const PGEN_MODE_VAR_WIDTH: u8 = 0x10;
/// `format_byte` (`0x07`) for mode `0x10`: 8-bit `vrtype` (`0x04`) + 4-byte `vrec_len` (`0x03`).
pub const PGEN_FMT_8BIT_VRTYPE_4BYTE_LEN: u8 = 0x07;
/// `vrtype` for uncompressed 2-bit hard-calls only.
pub const PGEN_VRTYPE_2BIT_GT: u8 = 0x00;
/// `vrtype` for uncompressed 2-bit hard-calls + dense 16-bit LE dosage track.
pub const PGEN_VRTYPE_2BIT_GT_DOSAGE16: u8 = 0x20;
/// PGEN dosage scale factor (`1.0 == 16384`, `2.0 == 32768`, `0xffff == missing`).
pub const PGEN_DOSAGE_SCALE: f32 = 16384.0;
/// PGEN missing 16-bit dosage sentinel.
pub const PGEN_DOSAGE_MISSING: u16 = 0xffff;

const PGEN_BLOCK_VARIANTS: usize = 65536;

/// Output mode selector for `PlinkPgenWriter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgenWriteMode {
    /// Automatically choose mode `0x10` if any site has dosage, otherwise `0x02`.
    Auto,
    /// Force mode `0x02` (uncompressed 2-bit hard-call genotypes only).
    HardcallOnly,
    /// Force mode `0x10` (2-bit `GT` + 16-bit LE `DS` dosage track).
    HardcallAndDosage,
}

/// Resolves `(pgen, pvar, psam)` output paths from an output prefix (or `.pgen` path).
pub fn resolve_pgen_output_paths(out_prefix: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let base = if out_prefix
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("pgen"))
    {
        out_prefix.with_extension("")
    } else {
        out_prefix.to_path_buf()
    };
    let mut pgen = base.as_os_str().to_os_string();
    pgen.push(".pgen");
    let mut pvar = base.as_os_str().to_os_string();
    pvar.push(".pvar");
    let mut psam = base.as_os_str().to_os_string();
    psam.push(".psam");
    (PathBuf::from(pgen), PathBuf::from(pvar), PathBuf::from(psam))
}

/// Quantizes a diploid dosage `ds` in `[0.0, 2.0]` to PLINK2 16-bit unsigned fixed-point
/// (`round(ds * 16384)`, `0xffff` if missing/non-finite).
#[inline]
pub fn quantize_pgen_dosage(ds: f32) -> u16 {
    if !ds.is_finite() || ds < 0.0 {
        return PGEN_DOSAGE_MISSING;
    }
    let q = (ds.clamp(0.0, 2.0) * PGEN_DOSAGE_SCALE).round() as u32;
    q.min(32768) as u16
}

/// Vectorized `wide::f32x8` quantization of diploid dosages to 16-bit little-endian PGEN bytes.
pub fn quantize_pgen_dosage_slice(dosages: &[f32], out_le_bytes: &mut Vec<u8>) {
    out_le_bytes.clear();
    out_le_bytes.reserve(dosages.len() * 2);

    let zero = f32x8::ZERO;
    let two = f32x8::splat(2.0_f32);
    let scale = f32x8::splat(PGEN_DOSAGE_SCALE);
    let max_qf = f32x8::splat(32768.0_f32);
    let missing_qf = f32x8::splat(PGEN_DOSAGE_MISSING as f32);

    let (chunks, tail) = dosages.as_chunks::<8>();
    for &c in chunks {
        let v = f32x8::new(c);
        let valid = v.is_finite() & v.simd_ge(zero);
        let clamped = v.max(zero).min(two);
        let q_f = (clamped * scale).round().min(max_qf);
        let sel_f = valid.select(q_f, missing_qf);
        let arr = sel_f.trunc_int().to_array();
        let mut bytes = [0u8; 16];
        for (k, &q) in arr.iter().enumerate() {
            let le = (q as u16).to_le_bytes();
            bytes[2 * k] = le[0];
            bytes[2 * k + 1] = le[1];
        }
        out_le_bytes.extend_from_slice(&bytes);
    }
    for &ds in tail {
        out_le_bytes.extend_from_slice(&quantize_pgen_dosage(ds).to_le_bytes());
    }
}

#[inline(always)]
fn pgen_code_biallelic(a1: u8, a2: u8) -> u8 {
    if a1 == u8::MAX || a2 == u8::MAX {
        0b11
    } else {
        u8::from(a1 == 1) + u8::from(a2 == 1)
    }
}

fn encode_pgen_gt_row_fast(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    let (full_chunks, rem) = hap_alleles[..n_samples * 2].as_chunks::<8>();
    for (byte_slot, c) in out_row[..full_chunks.len()]
        .iter_mut()
        .zip(full_chunks.iter())
    {
        let c0 = pgen_code_biallelic(c[0], c[1]);
        let c1 = pgen_code_biallelic(c[2], c[3]);
        let c2 = pgen_code_biallelic(c[4], c[5]);
        let c3 = pgen_code_biallelic(c[6], c[7]);
        *byte_slot = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
    }
    let rem_samples = rem.len() >> 1;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let code = pgen_code_biallelic(rem[2 * i], rem[2 * i + 1]);
            last_byte |= code << (i << 1);
        }
        out_row[full_chunks.len()] = last_byte;
    }
}

fn encode_pgen_ds_from_hap_alleles(
    hap_alleles: &[u8],
    n_samples: usize,
    out_le_bytes: &mut Vec<u8>,
) {
    out_le_bytes.clear();
    out_le_bytes.reserve(n_samples * 2);
    let (pairs, _) = hap_alleles[..n_samples * 2].as_chunks::<2>();
    for &[a1, a2] in pairs {
        let q = if a1 == u8::MAX || a2 == u8::MAX {
            PGEN_DOSAGE_MISSING
        } else {
            (u16::from(a1 == 1) + u16::from(a2 == 1)) * 16384
        };
        out_le_bytes.extend_from_slice(&q.to_le_bytes());
    }
}

/// Encodes a biallelic PGEN 2-bit GT row (and optional 16-bit LE dosage track) for `site` at `alt_idx`.
pub fn encode_pgen_biallelic_row(
    site: &ImputedSiteSummary,
    n_samples: usize,
    alt_idx: usize,
    hardcall_thresh: f32,
    has_ds: bool,
    gt_row_buf: &mut [u8],
    ds_row_buf: &mut Vec<u8>,
) {
    let n_al = 1 + site.alt_alleles.len();
    if site.hap_allele_probs.is_none()
        && site.genotype_probs.is_none()
        && n_al == 2
        && alt_idx == 1
    {
        encode_pgen_gt_row_fast(&site.hap_alleles, n_samples, gt_row_buf);
        if has_ds {
            if let Some(ref ds) = site.dosages {
                quantize_pgen_dosage_slice(&ds[..n_samples], ds_row_buf);
            } else {
                encode_pgen_ds_from_hap_alleles(&site.hap_alleles, n_samples, ds_row_buf);
            }
        }
        return;
    }

    gt_row_buf.fill(0);
    if has_ds {
        ds_row_buf.clear();
        ds_row_buf.reserve(n_samples * 2);
    }
    for s in 0..n_samples {
        let (code, ds_opt) = sample_pgen_gt_and_dosage(site, s, alt_idx, n_al, hardcall_thresh);
        let byte_idx = s >> 2;
        let shift = (s & 3) << 1;
        gt_row_buf[byte_idx] |= code << shift;

        if has_ds {
            let q = match ds_opt {
                Some(ds) => quantize_pgen_dosage(ds),
                None => {
                    if code == 0b11 {
                        PGEN_DOSAGE_MISSING
                    } else {
                        quantize_pgen_dosage(code as f32)
                    }
                }
            };
            ds_row_buf.extend_from_slice(&q.to_le_bytes());
        }
    }
}

/// Encodes hard-call probabilities `(p00, p01, p11)` to PLINK2 2-bit genotype code:
/// `0b00` = `0/0`, `0b01` = `0/1`, `0b10` = `1/1`, `0b11` = missing.
#[inline]
pub fn probs_to_pgen_code(p00: f32, p01: f32, p11: f32, hardcall_thresh: f32) -> u8 {
    let max_p = p00.max(p01).max(p11);
    if !max_p.is_finite() || max_p < hardcall_thresh {
        return 0b11;
    }
    if p11 >= p00 && p11 >= p01 {
        0b10
    } else if p01 >= p00 {
        0b01
    } else {
        0b00
    }
}

/// Computes `(pgen_gt_code, optional_dosage_f32)` for a single sample and biallelic `alt_idx`.
#[inline]
pub fn sample_pgen_gt_and_dosage(
    site: &ImputedSiteSummary,
    sample: usize,
    alt_idx: usize,
    n_al: usize,
    hardcall_thresh: f32,
) -> (u8, Option<f32>) {
    let h1 = sample << 1;
    let h2 = h1 | 1;

    let n_alt = n_al.saturating_sub(1);
    let ds_val = if n_alt >= 1 && alt_idx >= 1 && alt_idx <= n_alt {
        site.dosages
            .as_ref()
            .map(|v| v[sample * n_alt + (alt_idx - 1)])
    } else {
        None
    };

    if let Some(ref ap) = site.hap_allele_probs {
        let base1 = h1 * n_al;
        let base2 = h2 * n_al;
        let p1 = ap[base1 + alt_idx];
        let p2 = ap[base2 + alt_idx];
        let (p00, p01, p11) = if alt_idx == 1 && n_al == 2 {
            let a1_0 = ap[base1];
            let a2_0 = ap[base2];
            (a1_0 * a2_0, a1_0 * p2 + p1 * a2_0, p1 * p2)
        } else {
            let q1 = 1.0 - p1;
            let q2 = 1.0 - p2;
            (q1 * q2, q1 * p2 + p1 * q2, p1 * p2)
        };
        let gt = probs_to_pgen_code(p00, p01, p11, hardcall_thresh);
        let ds = ds_val.or(Some(p1 + p2));
        return (gt, ds);
    }

    if let Some(ref gp) = site.genotype_probs
        && n_al == 2
        && alt_idx == 1
    {
        let base = sample * 3;
        let p00 = gp[base];
        let p01 = gp[base + 1];
        let p11 = gp[base + 2];
        let gt = probs_to_pgen_code(p00, p01, p11, hardcall_thresh);
        let ds = ds_val.or(Some(p01 + 2.0 * p11));
        return (gt, ds);
    }

    let a1 = site.hap_alleles[h1];
    let a2 = site.hap_alleles[h2];
    let gt = if a1 == u8::MAX || a2 == u8::MAX {
        0b11
    } else {
        let d1 = u8::from(a1 as usize == alt_idx);
        let d2 = u8::from(a2 as usize == alt_idx);
        d1 + d2
    };
    let ds = ds_val.or_else(|| {
        if site.dosages.is_some() {
            if gt == 0b11 {
                Some(f32::NAN)
            } else {
                Some(gt as f32)
            }
        } else {
            None
        }
    });
    (gt, ds)
}

/// Streaming pure-Rust uncompressed PLINK2 `.pgen` / `.pvar` / `.psam` writer.
pub struct PlinkPgenWriter {
    pgen_path: PathBuf,
    pvar_path: PathBuf,
    psam_path: PathBuf,
    mode: PgenWriteMode,
    hardcall_thresh: f32,
    multiallelic: BedMultiallelic,
    min_dr2: f32,
    min_maf: f32,
    pedigree: Option<Pedigree>,
    gen_map: Option<GeneticMap>,
    tmp_dir: Option<PathBuf>,
    io_opts: IoOptions,
    n_samples: usize,
    bytes_per_gt_row: usize,
    pvar_out: Option<BufWriter<File>>,
    direct_pgen_out: Option<DirectBufWriter>,
    body_tmp: Option<BufWriter<NamedTempFile>>,
    vrtypes: Vec<u8>,
    vrec_lens: Vec<u32>,
    any_dosage: bool,
    gt_row_buf: Vec<u8>,
    ds_row_buf: Vec<u8>,
    written_sites: usize,
    skipped_multiallelic: usize,
    skipped_qc: usize,
    finished: bool,
}

impl PlinkPgenWriter {
    /// Creates a `PlinkPgenWriter` with `PgenWriteMode::Auto`.
    pub fn new(out_prefix: &Path) -> Self {
        Self::with_options(
            out_prefix,
            PgenWriteMode::Auto,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        )
    }

    /// Creates a `PlinkPgenWriter` with explicit mode, hardcall threshold, multiallelic, and QC options.
    pub fn with_options(
        out_prefix: &Path,
        mode: PgenWriteMode,
        hardcall_thresh: f32,
        multiallelic: BedMultiallelic,
        min_dr2: f32,
        min_maf: f32,
    ) -> Self {
        let (pgen_path, pvar_path, psam_path) = resolve_pgen_output_paths(out_prefix);
        Self {
            pgen_path,
            pvar_path,
            psam_path,
            mode,
            hardcall_thresh,
            multiallelic,
            min_dr2,
            min_maf,
            pedigree: None,
            gen_map: None,
            tmp_dir: None,
            io_opts: IoOptions::default(),
            n_samples: 0,
            bytes_per_gt_row: 0,
            pvar_out: None,
            direct_pgen_out: None,
            body_tmp: None,
            vrtypes: Vec::new(),
            vrec_lens: Vec::new(),
            any_dosage: false,
            gt_row_buf: Vec::new(),
            ds_row_buf: Vec::new(),
            written_sites: 0,
            skipped_multiallelic: 0,
            skipped_qc: 0,
            finished: false,
        }
    }

    /// Attaches a `Pedigree` so `.psam` preserves `PAT` and `MAT` columns.
    pub fn with_pedigree(mut self, pedigree: Pedigree) -> Self {
        self.pedigree = Some(pedigree);
        self
    }

    /// Attaches a `GeneticMap` (kept for API symmetry with `PlinkBedWriter`).
    pub fn with_genetic_map(mut self, gen_map: GeneticMap) -> Self {
        self.gen_map = Some(gen_map);
        self
    }

    /// Sets an optional node-local scratch directory (e.g. `$TMPDIR`) for temporary body staging.
    pub fn with_tmp_dir(mut self, tmp_dir: Option<PathBuf>) -> Self {
        self.tmp_dir = tmp_dir;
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

    /// Writes a prebuilt biallelic variant row (`gt_2bit_row` + optional `ds_u16_le_bytes`)
    /// directly to `.pgen` and `.pvar` (used by `--sample-chunk` assembly).
    #[allow(clippy::too_many_arguments)]
    pub fn write_prebuilt_biallelic_row(
        &mut self,
        chrom: &str,
        pos: u32,
        id: &str,
        ref_allele: &str,
        alt_allele: &str,
        af_val: f32,
        dr2: f32,
        imputed: bool,
        gt_2bit_row: &[u8],
        ds_u16_le_bytes: Option<&[u8]>,
    ) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if gt_2bit_row.len() != self.bytes_per_gt_row {
            bail!(
                "PGEN GT row byte length mismatch: expected {}, got {}",
                self.bytes_per_gt_row,
                gt_2bit_row.len()
            );
        }
        let want_ds = self.mode != PgenWriteMode::HardcallOnly && ds_u16_le_bytes.is_some();
        if let Some(ds_bytes) = ds_u16_le_bytes
            && want_ds
            && ds_bytes.len() != self.n_samples * 2
        {
            bail!(
                "PGEN DS row byte length mismatch: expected {}, got {}",
                self.n_samples * 2,
                ds_bytes.len()
            );
        }

        let pvar = self
            .pvar_out
            .as_mut()
            .context("PlinkPgenWriter::write_header must be called before write_site")?;
        let id_str = if id.is_empty() { "." } else { id };
        if imputed {
            writeln!(
                pvar,
                "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_allele}\tDR2={dr2:.2};AF={af_val:.4};IMP"
            )?;
        } else {
            writeln!(
                pvar,
                "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_allele}\tDR2={dr2:.2};AF={af_val:.4}"
            )?;
        }

        if let Some(ref mut direct) = self.direct_pgen_out {
            direct.write_all(gt_2bit_row)?;
            self.written_sites += 1;
            return Ok(());
        }

        let body = self
            .body_tmp
            .as_mut()
            .context("PlinkPgenWriter::write_header must be called before write_site")?;
        body.write_all(gt_2bit_row)?;

        if want_ds {
            let ds_bytes = ds_u16_le_bytes.unwrap();
            body.write_all(ds_bytes)?;
            self.any_dosage = true;
            self.vrtypes.push(PGEN_VRTYPE_2BIT_GT_DOSAGE16);
            self.vrec_lens
                .push(u32::try_from(gt_2bit_row.len() + ds_bytes.len())?);
        } else {
            self.vrtypes.push(PGEN_VRTYPE_2BIT_GT);
            self.vrec_lens.push(u32::try_from(gt_2bit_row.len())?);
        }
        self.written_sites += 1;
        Ok(())
    }

    fn write_biallelic_record(
        &mut self,
        site: &ImputedSiteSummary,
        alt_idx: usize,
        alt_str: &str,
        af_val: f32,
    ) -> Result<()> {
        let n_al = 1 + site.alt_alleles.len();
        let allow_ds = self.mode != PgenWriteMode::HardcallOnly;
        let has_ds = allow_ds
            && (site.dosages.is_some()
                || site.hap_allele_probs.is_some()
                || (site.genotype_probs.is_some() && n_al == 2 && alt_idx == 1)
                || self.mode == PgenWriteMode::HardcallAndDosage);

        let mut gt_bytes = std::mem::take(&mut self.gt_row_buf);
        let mut ds_bytes = std::mem::take(&mut self.ds_row_buf);
        encode_pgen_biallelic_row(
            site,
            self.n_samples,
            alt_idx,
            self.hardcall_thresh,
            has_ds,
            &mut gt_bytes,
            &mut ds_bytes,
        );
        let ds_slice = if has_ds {
            Some(ds_bytes.as_slice())
        } else {
            None
        };
        let dr2_val = if alt_idx >= 1 {
            site.allele_dr2
                .get(alt_idx - 1)
                .copied()
                .unwrap_or(site.dr2)
        } else {
            site.dr2
        };
        let res = self.write_prebuilt_biallelic_row(
            &site.chrom,
            site.pos,
            &site.id,
            &site.ref_allele,
            alt_str,
            af_val,
            dr2_val,
            site.imputed,
            &gt_bytes,
            ds_slice,
        );
        self.gt_row_buf = gt_bytes;
        self.ds_row_buf = ds_bytes;
        res
    }
}

impl ImputedWriter for PlinkPgenWriter {
    fn write_header(&mut self, samples: &SampleTable, _chrom_ids: &ChromIds) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if let Some(parent) = self.pgen_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        self.n_samples = samples.len();
        self.bytes_per_gt_row = self.n_samples.div_ceil(4);
        self.gt_row_buf = vec![0u8; self.bytes_per_gt_row];
        self.ds_row_buf = Vec::with_capacity(self.n_samples * 2);

        // 1. Write .psam
        {
            let psam_file = File::create(&self.psam_path)?;
            let mut psam = BufWriter::with_capacity(1024 * 1024, psam_file);
            writeln!(psam, "#FID\tIID\tPAT\tMAT\tSEX")?;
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
                writeln!(psam, "{id}\t{id}\t{pat}\t{mat}\t0")?;
            }
            psam.flush()?;
        }

        // 2. Open .pvar and write metadata header
        {
            let sidecar_cap = self.io_opts.buffer_bytes.clamp(1024 * 1024, 4 * 1024 * 1024);
            let mut pvar = BufWriter::with_capacity(sidecar_cap, File::create(&self.pvar_path)?);
            writeln!(pvar, "##fileformat=PVARv4.2")?;
            writeln!(
                pvar,
                "##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Dosage R-Squared: estimated squared correlation between estimated allele dose and true allele dose\">"
            )?;
            writeln!(
                pvar,
                "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Estimated Allele Frequency\">"
            )?;
            writeln!(
                pvar,
                "##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed marker\">"
            )?;
            writeln!(pvar, "#CHROM\tPOS\tID\tREF\tALT\tINFO")?;
            self.pvar_out = Some(pvar);
        }

        // 3. Open direct .pgen (for mode 0x02) or temporary body file (for Auto / mode 0x10)
        if self.mode == PgenWriteMode::HardcallOnly {
            let mut pgen = DirectBufWriter::create(&self.pgen_path, self.io_opts)?;
            pgen.write_all(&[0u8; 12])?;
            self.direct_pgen_out = Some(pgen);
        } else {
            let scratch_dir = if let Some(ref d) = self.tmp_dir {
                std::fs::create_dir_all(d).with_context(|| {
                    format!("failed to create PGEN scratch directory: {}", d.display())
                })?;
                d.as_path()
            } else {
                self.pgen_path
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."))
            };
            let tmp = NamedTempFile::new_in(scratch_dir)
                .context("failed to create temporary PGEN body file")?;
            let tmp_cap = self
                .io_opts
                .buffer_bytes
                .clamp(1024 * 1024, 16 * 1024 * 1024);
            self.body_tmp = Some(BufWriter::with_capacity(tmp_cap, tmp));
        }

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
            return self.write_biallelic_record(site, 1, ".", 0.0);
        }

        if site.alt_alleles.len() == 1 {
            let af = site.af.first().copied().unwrap_or(0.0);
            let maf = af.min(1.0 - af);
            if maf < self.min_maf {
                self.skipped_qc += 1;
                return Ok(());
            }
            return self.write_biallelic_record(site, 1, &site.alt_alleles[0], af);
        }

        match self.multiallelic {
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
                    self.write_biallelic_record(site, k + 1, alt, af)?;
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

        let mut items: Vec<(&ImputedSiteSummary, usize, &str, f32)> =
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
                items.push((site, 1, ".", 0.0));
            } else if site.alt_alleles.len() == 1 {
                let af = site.af.first().copied().unwrap_or(0.0);
                if af.min(1.0 - af) < self.min_maf {
                    self.skipped_qc += 1;
                    continue;
                }
                items.push((site, 1, &site.alt_alleles[0], af));
            } else {
                match self.multiallelic {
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
                            items.push((site, k + 1, alt.as_str(), af));
                        }
                    }
                }
            }
        }

        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let (site, alt_idx, alt_str, af_val) = items[0];
            return self.write_biallelic_record(site, alt_idx, alt_str, af_val);
        }

        if self.pvar_out.is_none()
            || (self.direct_pgen_out.is_none() && self.body_tmp.is_none())
        {
            bail!("PlinkPgenWriter::write_header must be called before write_site");
        }

        let n_samples = self.n_samples;
        let bytes_per_gt_row = self.bytes_per_gt_row;
        let hardcall_thresh = self.hardcall_thresh;
        let mode = self.mode;
        let allow_ds = mode != PgenWriteMode::HardcallOnly;

        let encoded: Vec<(Vec<u8>, Option<Vec<u8>>, String)> = items
            .par_iter()
            .map(|&(site, alt_idx, alt_str, af_val)| {
                let n_al = 1 + site.alt_alleles.len();
                let has_ds = allow_ds
                    && (site.dosages.is_some()
                        || site.hap_allele_probs.is_some()
                        || (site.genotype_probs.is_some() && n_al == 2 && alt_idx == 1)
                        || mode == PgenWriteMode::HardcallAndDosage);
                let mut gt_bytes = vec![0u8; bytes_per_gt_row];
                let mut ds_bytes = Vec::new();
                encode_pgen_biallelic_row(
                    site,
                    n_samples,
                    alt_idx,
                    hardcall_thresh,
                    has_ds,
                    &mut gt_bytes,
                    &mut ds_bytes,
                );

                let dr2_val = if alt_idx >= 1 {
                    site.allele_dr2
                        .get(alt_idx - 1)
                        .copied()
                        .unwrap_or(site.dr2)
                } else {
                    site.dr2
                };
                let id_str = if site.id.is_empty() { "." } else { &site.id };
                let mut pvar_line = String::with_capacity(64);
                if site.imputed {
                    let _ = writeln!(
                        pvar_line,
                        "{}\t{}\t{id_str}\t{}\t{alt_str}\tDR2={dr2_val:.2};AF={af_val:.4};IMP",
                        site.chrom, site.pos, site.ref_allele
                    );
                } else {
                    let _ = writeln!(
                        pvar_line,
                        "{}\t{}\t{id_str}\t{}\t{alt_str}\tDR2={dr2_val:.2};AF={af_val:.4}",
                        site.chrom, site.pos, site.ref_allele
                    );
                }
                (gt_bytes, if has_ds { Some(ds_bytes) } else { None }, pvar_line)
            })
            .collect();

        let pvar = self.pvar_out.as_mut().unwrap();
        for (_, _, pvar_line) in &encoded {
            pvar.write_all(pvar_line.as_bytes())?;
        }

        if let Some(ref mut direct) = self.direct_pgen_out {
            for (gt_bytes, _, _) in &encoded {
                direct.write_all(gt_bytes)?;
            }
            self.written_sites += encoded.len();
            return Ok(());
        }

        let body = self.body_tmp.as_mut().unwrap();
        for (gt_bytes, ds_opt, _) in &encoded {
            body.write_all(gt_bytes)?;
            if let Some(ds_bytes) = ds_opt {
                body.write_all(ds_bytes)?;
                self.any_dosage = true;
                self.vrtypes.push(PGEN_VRTYPE_2BIT_GT_DOSAGE16);
                self.vrec_lens
                    .push(u32::try_from(gt_bytes.len() + ds_bytes.len())?);
            } else {
                self.vrtypes.push(PGEN_VRTYPE_2BIT_GT);
                self.vrec_lens.push(u32::try_from(gt_bytes.len())?);
            }
        }
        self.written_sites += encoded.len();
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if self.finished {
            return Ok(());
        }
        if let Some(ref mut pvar) = self.pvar_out {
            pvar.flush()?;
        }

        let variant_ct = u32::try_from(self.written_sites)
            .context("PGEN variant count exceeds u32::MAX")?;
        let sample_ct = u32::try_from(self.n_samples)
            .context("PGEN sample count exceeds u32::MAX")?;

        if let Some(direct) = self.direct_pgen_out.take() {
            let mut file = direct.finish_into_file()?;
            file.seek(SeekFrom::Start(0))?;
            let header = build_pgen_header(PGEN_MODE_HARDCALL, variant_ct, sample_ct, 0x00);
            file.write_all(&header)?;
            file.flush()?;
        } else if let Some(body_writer) = self.body_tmp.take() {
            let mut tmp_file = body_writer.into_inner().map_err(|e| e.into_error())?;
            tmp_file.flush()?;
            tmp_file.seek(SeekFrom::Start(0))?;

            let use_mode_02 = self.mode == PgenWriteMode::Auto && !self.any_dosage;
            let mut pgen = DirectBufWriter::create(&self.pgen_path, self.io_opts)?;

            if use_mode_02 {
                let header = build_pgen_header(PGEN_MODE_HARDCALL, variant_ct, sample_ct, 0x00);
                pgen.write_all(&header)?;
            } else {
                let header = build_pgen_header(
                    PGEN_MODE_VAR_WIDTH,
                    variant_ct,
                    sample_ct,
                    PGEN_FMT_8BIT_VRTYPE_4BYTE_LEN,
                );
                pgen.write_all(&header)?;

                let m = self.written_sites;
                let n_blocks = m.div_ceil(PGEN_BLOCK_VARIANTS);
                let header_bytes = 12usize + n_blocks * 8 + m + m * 4;
                let mut cur_off = header_bytes as u64;
                for b in 0..n_blocks {
                    pgen.write_all(&cur_off.to_le_bytes())?;
                    let b_start = b * PGEN_BLOCK_VARIANTS;
                    let b_end = (b_start + PGEN_BLOCK_VARIANTS).min(m);
                    for &len in &self.vrec_lens[b_start..b_end] {
                        cur_off += len as u64;
                    }
                }
                for b in 0..n_blocks {
                    let b_start = b * PGEN_BLOCK_VARIANTS;
                    let b_end = (b_start + PGEN_BLOCK_VARIANTS).min(m);
                    pgen.write_all(&self.vrtypes[b_start..b_end])?;
                    for &len in &self.vrec_lens[b_start..b_end] {
                        pgen.write_all(&len.to_le_bytes())?;
                    }
                }
            }

            crate::io::direct_io::advise_sequential(tmp_file.as_file());
            let copy_cap = self
                .io_opts
                .buffer_bytes
                .clamp(1024 * 1024, 16 * 1024 * 1024);
            let mut copy_buf = vec![0u8; copy_cap];
            let mut src_file = tmp_file.as_file();
            let mut off = 0u64;
            loop {
                let n = match src_file.read(&mut copy_buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                };
                pgen.write_all(&copy_buf[..n])?;
                crate::io::direct_io::advise_dontneed(src_file, off, n);
                off += n as u64;
            }
            pgen.finish()?;
            drop(tmp_file);
        }

        self.finished = true;
        Ok(())
    }
}

#[inline]
fn build_pgen_header(mode: u8, variant_ct: u32, sample_ct: u32, flags: u8) -> [u8; 12] {
    let mut hdr = [0u8; 12];
    hdr[0] = PGEN_MAGIC[0];
    hdr[1] = PGEN_MAGIC[1];
    hdr[2] = mode;
    hdr[3..7].copy_from_slice(&variant_ct.to_le_bytes());
    hdr[7..11].copy_from_slice(&sample_ct.to_le_bytes());
    hdr[11] = flags;
    hdr
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn pgen_mode_02_hardcall_byte_layout() {
        let dir = tempdir().unwrap();
        let prefix = dir.path().join("hc");
        let samples = SampleTable::all_diploid(vec![
            "S0".into(),
            "S1".into(),
            "S2".into(),
            "S3".into(),
            "S4".into(),
        ])
        .unwrap();
        let chrom_ids = ChromIds::new();

        let mut writer = PlinkPgenWriter::with_options(
            &prefix,
            PgenWriteMode::HardcallOnly,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        writer.write_header(&samples, &chrom_ids).unwrap();

        // Site 0: S0=0/0 (00), S1=0/1 (01), S2=1/1 (10), S3=./. (11), S4=0/1 (01)
        let site0 = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 100,
            end_pos: -1,
            id: "rs1".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.5],
            dr2: 1.0,
            allele_dr2: vec![1.0],
            imputed: false,
            hap_alleles: vec![0, 0, 0, 1, 1, 1, u8::MAX, u8::MAX, 1, 0],
            dosages: None,
            hap_allele_probs: None,
            genotype_probs: None,
        };
        writer.write_site(&site0).unwrap();
        writer.finish().unwrap();

        let bytes = std::fs::read(dir.path().join("hc.pgen")).unwrap();
        // 12-byte header + ceil(5/4)=2 bytes per variant = 14 bytes
        assert_eq!(bytes.len(), 14);
        assert_eq!(&bytes[0..3], &[0x6c, 0x1b, 0x02]);
        assert_eq!(u32::from_le_bytes(bytes[3..7].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[7..11].try_into().unwrap()), 5);
        assert_eq!(bytes[11], 0x00);
        // Byte 12: S3(11) S2(10) S1(01) S0(00) = 0b11_10_01_00 = 0xE4
        assert_eq!(bytes[12], 0b11_10_01_00);
        // Byte 13: S4(01) in low 2 bits = 0x01
        assert_eq!(bytes[13], 0x01);

        let pvar = std::fs::read_to_string(dir.path().join("hc.pvar")).unwrap();
        assert!(pvar.contains("#CHROM\tPOS\tID\tREF\tALT\tINFO"));
        assert!(pvar.contains("22\t100\trs1\tA\tG\tDR2=1.00;AF=0.5000"));
        let psam = std::fs::read_to_string(dir.path().join("hc.psam")).unwrap();
        assert!(psam.contains("#FID\tIID\tPAT\tMAT\tSEX"));
        assert!(psam.contains("S4\tS4\t0\t0\t0"));
    }

    #[test]
    fn pgen_mode_10_dosage_byte_layout_and_missing() {
        let dir = tempdir().unwrap();
        let prefix = dir.path().join("ds");
        let samples = SampleTable::all_diploid(vec![
            "S0".into(),
            "S1".into(),
            "S2".into(),
            "S3".into(),
            "S4".into(),
        ])
        .unwrap();
        let chrom_ids = ChromIds::new();

        let mut writer = PlinkPgenWriter::with_options(
            &prefix,
            PgenWriteMode::Auto,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        writer.write_header(&samples, &chrom_ids).unwrap();

        let site = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 200,
            end_pos: -1,
            id: "rs2".into(),
            ref_allele: "C".into(),
            alt_alleles: vec!["T".into()],
            af: vec![0.35],
            dr2: 0.92,
            allele_dr2: vec![0.92],
            imputed: true,
            hap_alleles: vec![0, 0, 0, 1, 1, 1, 0, 0, u8::MAX, u8::MAX],
            dosages: Some(vec![0.0, 1.0, 2.0, 0.25, f32::NAN]),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        writer.write_site(&site).unwrap();
        writer.finish().unwrap();

        let bytes = std::fs::read(dir.path().join("ds.pgen")).unwrap();
        // Header (12) + block_offset (8) + vrtype (1) + vrec_len (4) = 25 header table bytes
        // Variant record: ceil(5/4)=2 GT bytes + 5*2=10 DS bytes = 12 bytes -> total 37 bytes
        assert_eq!(bytes.len(), 37);
        assert_eq!(&bytes[0..3], &[0x6c, 0x1b, 0x10]);
        assert_eq!(u32::from_le_bytes(bytes[3..7].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[7..11].try_into().unwrap()), 5);
        assert_eq!(bytes[11], 0x07);
        assert_eq!(u64::from_le_bytes(bytes[12..20].try_into().unwrap()), 25);
        assert_eq!(bytes[20], 0x20); // vrtype: 2-bit GT + 16-bit DS
        assert_eq!(u32::from_le_bytes(bytes[21..25].try_into().unwrap()), 12);
        // GT bytes at 25..27: S0=00, S1=01, S2=10, S3=00 -> 0b00_10_01_00 = 0x24; S4=11 -> 0x03
        assert_eq!(bytes[25], 0b00_10_01_00);
        assert_eq!(bytes[26], 0x03);
        // DS u16 LE at 27..37
        assert_eq!(u16::from_le_bytes(bytes[27..29].try_into().unwrap()), 0);
        assert_eq!(u16::from_le_bytes(bytes[29..31].try_into().unwrap()), 16384);
        assert_eq!(u16::from_le_bytes(bytes[31..33].try_into().unwrap()), 32768);
        assert_eq!(u16::from_le_bytes(bytes[33..35].try_into().unwrap()), 4096);
        assert_eq!(
            u16::from_le_bytes(bytes[35..37].try_into().unwrap()),
            0xffff
        );

        let pvar = std::fs::read_to_string(dir.path().join("ds.pvar")).unwrap();
        assert!(pvar.contains("22\t200\trs2\tC\tT\tDR2=0.92;AF=0.3500;IMP"));
    }

    #[test]
    fn pgen_simd_quantize_and_write_sites_batch_match_scalar() {
        let mut test_vals = vec![
            0.0_f32,
            0.25,
            0.5,
            1.0,
            1.5,
            2.0,
            -0.5,
            2.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.5 / PGEN_DOSAGE_SCALE,
            1.5 / PGEN_DOSAGE_SCALE,
            1.99999,
        ];
        for i in 0..17 {
            test_vals.push((i as f32) * 0.117);
        }
        for len in 1..=test_vals.len() {
            let slice = &test_vals[..len];
            let mut simd_bytes = Vec::new();
            quantize_pgen_dosage_slice(slice, &mut simd_bytes);
            let mut scalar_bytes = Vec::with_capacity(len * 2);
            for &d in slice {
                scalar_bytes.extend_from_slice(&quantize_pgen_dosage(d).to_le_bytes());
            }
            assert_eq!(simd_bytes, scalar_bytes, "mismatch at len={len}");
        }

        let dir = tempdir().unwrap();
        let n_samples = 13usize;
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let chrom_ids = ChromIds::new();
        let sites: Vec<ImputedSiteSummary> = (0..3)
            .map(|m| {
                let hap_alleles: Vec<u8> = (0..n_samples * 2)
                    .map(|h| if (h + m) % 9 == 0 { u8::MAX } else { ((h + m) % 2) as u8 })
                    .collect();
                let dosages: Vec<f32> = (0..n_samples)
                    .map(|s| if s == 5 { f32::NAN } else { ((s % 5) as f32) * 0.45 })
                    .collect();
                ImputedSiteSummary {
                    chrom_idx: 0,
                    chrom: "22".into(),
                    pos: 500 + (m as u32) * 50,
                    end_pos: -1,
                    id: format!("rs_p{m}"),
                    ref_allele: "C".into(),
                    alt_alleles: vec!["T".into()],
                    af: vec![0.4],
                    dr2: 0.91,
                    allele_dr2: vec![0.91],
                    imputed: true,
                    hap_alleles,
                    dosages: Some(dosages),
                    hap_allele_probs: None,
                    genotype_probs: None,
                }
            })
            .collect();

        let p_serial = dir.path().join("p_serial");
        let mut w_serial = PlinkPgenWriter::new(&p_serial);
        w_serial.write_header(&samples, &chrom_ids).unwrap();
        for s in &sites {
            w_serial.write_site(s).unwrap();
        }
        w_serial.finish().unwrap();

        let p_batch = dir.path().join("p_batch");
        let mut w_batch = PlinkPgenWriter::new(&p_batch);
        w_batch.write_header(&samples, &chrom_ids).unwrap();
        w_batch.write_sites_batch(&sites).unwrap();
        w_batch.finish().unwrap();

        assert_eq!(
            std::fs::read(p_serial.with_extension("pgen")).unwrap(),
            std::fs::read(p_batch.with_extension("pgen")).unwrap()
        );
        assert_eq!(
            std::fs::read(p_serial.with_extension("pvar")).unwrap(),
            std::fs::read(p_batch.with_extension("pvar")).unwrap()
        );
    }
}
