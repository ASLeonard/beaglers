//! Format-agnostic I/O traits and readers/writers for `beaglers`
//! (`.bed`/`.bim`/`.fam`, `.bref3`, `.vcf`/`.vcf.gz`, BGZIP, and sliding windows).

pub mod bcf;
pub mod bgzip;
pub mod bref3;
pub mod direct_io;
pub mod index;
pub mod plink_bed;
pub mod plink_common;
pub mod plink_pgen;
pub(crate) mod seq_coder;
pub mod sliding_window;
pub mod vcf;
pub mod vcf_meta;

use anyhow::{Context, Result, bail};
use crate::core::{
    BitArray, ChromIds, ChromInterval, GeneticMap, GlMatrix, MarkerTable, Pedigree, RefPanel,
    RefRecord, SampleTable, TargetGT, TargetRow,
};
use rustc_hash::FxHashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::{Arc, RwLock};

const SEQ_COMPRESS_FREQ_THRESHOLD: f64 = 0.995;

pub use bcf::{
    BcfFusedEncoder, BcfGlReader, BcfImputedWriter, BcfRefReader, BcfTargetReader, BcfWorkerBufs,
    is_bcf_path,
};
pub use bref3::Bref3Reader;
pub use direct_io::{
    DirectBufReader, DirectBufWriter, DirectPositionalReader, IoOptions, advise_dontneed,
    advise_sequential, direct_align,
};
pub use index::{
    BatchSiteIndex, IndexFormat, IndexedStreamSink, SiteIndexRecord, StreamingIndexBuilder,
    reg2bin_depth6,
};
pub use plink_bed::{
    AlleleMatch, BedFusedEncoder, BedWorkerBufs, PlinkBedReader, PlinkBedWriter, ReconcileStats,
    bit_interleave_2bit_rows, reconcile_biallelic_alleles, reconcile_target_gt,
};
pub use plink_pgen::{
    PGEN_DOSAGE_MISSING, PgenFusedEncoder, PgenWriteMode, PgenWorkerBufs, PlinkPgenWriter,
    encode_pgen_biallelic_row, encode_raw_pgen_biallelic_row, quantize_pgen_dosage,
    quantize_pgen_dosage_slice, resolve_pgen_output_paths, sample_pgen_gt_and_dosage,
};
pub use sliding_window::{
    GlSlidingWindow, RefGlSlidingWindow, RefTargSlidingWindow, TargSlidingWindow,
};
pub use vcf::{
    RawSiteMeta, VcfFusedEncoder, VcfGlReader, VcfImputedWriter, VcfRefReader, VcfTargetReader,
    VcfWorkerBufs, format_raw_vcf_prefix, format_raw_vcf_sample_cells, format_vcf_record_prefix,
    format_vcf_sample_cells, site_rlen,
};
pub use vcf_meta::{VcfFilterDef, VcfHeaderMeta, VcfInfoDef, VcfInfoType};

/// Thread-safe shared chromosome interner across readers, genetic maps, and writers.
pub type SharedChromIds = Arc<RwLock<ChromIds>>;

/// Creates a new `SharedChromIds`.
pub fn new_shared_chrom_ids() -> SharedChromIds {
    Arc::new(RwLock::new(ChromIds::new()))
}

/// Summary and per-sample posterior/genotype payload for a single output site.
#[derive(Debug, Clone)]
pub struct ImputedSiteSummary {
    pub chrom_idx: u16,
    pub chrom: String,
    pub pos: u32,
    /// Reference marker END coordinate (`>= 0` if `END=` present in INFO, `-1` otherwise).
    pub end_pos: i32,
    pub id: String,
    pub ref_allele: String,
    pub alt_alleles: Vec<String>,
    /// Alternate allele frequencies (`len == alt_alleles.len()`).
    pub af: Vec<f32>,
    /// Maximum Beagle dosage R^2 (`DR2`) across ALT alleles for site filtering.
    pub dr2: f32,
    /// Per-ALT-allele Beagle dosage R^2 (`len == alt_alleles.len()`).
    pub allele_dr2: Vec<f32>,
    /// `true` if site was imputed from reference panel (`IMP`), `false` if genotyped.
    pub imputed: bool,
    /// Per-haplotype called alleles (`len == 2 * n_samples`, `0` = REF, `1..` = ALT, `u8::MAX` = missing).
    pub hap_alleles: Vec<u8>,
    /// Optional per-sample diploid dosages (`DS`) for all ALT alleles, row-major `[s * n_alt + (a - 1)]`.
    pub dosages: Option<Vec<f32>>,
    /// Optional per-haplotype allele probabilities flattened `(hap * n_alleles + al)`.
    pub hap_allele_probs: Option<Vec<f32>>,
    /// Optional per-sample posterior genotype probabilities (`GP`), flattened `(sample * n_gt + gt)`.
    pub genotype_probs: Option<Vec<f32>>,
    /// Optional propagated `QUAL\tFILTER\tINFO` string when `--keep-info` is enabled.
    pub raw_meta: Option<String>,
}

/// Pre-encoded worker output chunk drained in task order by [`ImputedWriter::write_preencoded_chunk`].
#[derive(Default)]
pub struct PreencodedChunk {
    pub primary: Vec<u8>,
    pub sidecar_primary: Vec<u8>,
    pub sidecar_secondary: Vec<u8>,
    pub index_records: Vec<SiteIndexRecord>,
    pub pgen_vrtypes: Vec<u8>,
    pub pgen_vrec_lens: Vec<u32>,
    pub pgen_any_dosage: bool,
    pub written_sites: usize,
    pub skipped_qc: usize,
    pub skipped_multiallelic: usize,
    pub uncomp_bytes: u64,
}

impl PreencodedChunk {
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.primary.len() + self.sidecar_primary.len() + self.sidecar_secondary.len()
    }
}

/// Thread-local worker formatting/compression buffers for fused streaming writers.
pub enum FusedWorkerBufs {
    Vcf(VcfWorkerBufs),
    Bcf(BcfWorkerBufs),
    Bed(BedWorkerBufs),
    Pgen(PgenWorkerBufs),
}

/// Shareable format/QC/encoding encoder used by worker threads in the zero-barrier fused emitter.
#[derive(Clone)]
pub enum FusedEncoder {
    Vcf(VcfFusedEncoder),
    Bcf(BcfFusedEncoder),
    Bed(BedFusedEncoder),
    Pgen(PgenFusedEncoder),
}

impl FusedEncoder {
    pub fn new_worker_bufs(&self) -> FusedWorkerBufs {
        match self {
            Self::Vcf(e) => FusedWorkerBufs::Vcf(e.new_worker_bufs()),
            Self::Bcf(e) => FusedWorkerBufs::Bcf(e.new_worker_bufs()),
            Self::Bed(e) => FusedWorkerBufs::Bed(e.new_worker_bufs()),
            Self::Pgen(e) => FusedWorkerBufs::Pgen(e.new_worker_bufs()),
        }
    }

    pub fn encode_raw_site(
        &self,
        meta: &RawSiteMeta<'_>,
        hap_alleles: &[u8],
        dosages: Option<&[f32]>,
        bufs: &mut FusedWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        match (self, bufs) {
            (Self::Vcf(e), FusedWorkerBufs::Vcf(b)) => {
                match e.encode_raw_site(meta, hap_alleles, dosages, b, &mut chunk.primary)? {
                    Some((u, rec)) => {
                        chunk.written_sites += 1;
                        chunk.uncomp_bytes += u;
                        chunk.index_records.push(rec);
                    }
                    None => chunk.skipped_qc += 1,
                }
                Ok(())
            }
            (Self::Bcf(e), FusedWorkerBufs::Bcf(b)) => {
                match e.encode_raw_site(meta, hap_alleles, dosages, b, &mut chunk.primary)? {
                    Some((u, rec)) => {
                        chunk.written_sites += 1;
                        chunk.uncomp_bytes += u;
                        chunk.index_records.push(rec);
                    }
                    None => chunk.skipped_qc += 1,
                }
                Ok(())
            }
            (Self::Bed(e), FusedWorkerBufs::Bed(b)) => e.encode_raw_site(meta, hap_alleles, b, chunk),
            (Self::Pgen(e), FusedWorkerBufs::Pgen(b)) => {
                e.encode_raw_site(meta, hap_alleles, dosages, b, chunk)
            }
            _ => bail!("mismatched FusedEncoder and FusedWorkerBufs"),
        }
    }

    pub fn encode_site_summary(
        &self,
        site: &ImputedSiteSummary,
        bufs: &mut FusedWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        match (self, bufs) {
            (Self::Vcf(e), FusedWorkerBufs::Vcf(b)) => {
                match e.encode_site_summary(site, b, &mut chunk.primary)? {
                    Some((u, rec)) => {
                        chunk.written_sites += 1;
                        chunk.uncomp_bytes += u;
                        chunk.index_records.push(rec);
                    }
                    None => chunk.skipped_qc += 1,
                }
                Ok(())
            }
            (Self::Bcf(e), FusedWorkerBufs::Bcf(b)) => {
                match e.encode_site_summary(site, b, &mut chunk.primary)? {
                    Some((u, rec)) => {
                        chunk.written_sites += 1;
                        chunk.uncomp_bytes += u;
                        chunk.index_records.push(rec);
                    }
                    None => chunk.skipped_qc += 1,
                }
                Ok(())
            }
            (Self::Bed(e), FusedWorkerBufs::Bed(b)) => e.encode_site_summary(site, b, chunk),
            (Self::Pgen(e), FusedWorkerBufs::Pgen(b)) => e.encode_site_summary(site, b, chunk),
            _ => bail!("mismatched FusedEncoder and FusedWorkerBufs"),
        }
    }

    pub fn finish_chunk(
        &self,
        bufs: &mut FusedWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        match (self, bufs) {
            (Self::Vcf(e), FusedWorkerBufs::Vcf(b)) => e.finish_chunk(b, &mut chunk.primary),
            (Self::Bcf(e), FusedWorkerBufs::Bcf(b)) => e.finish_chunk(b, &mut chunk.primary),
            (Self::Bed(_), FusedWorkerBufs::Bed(_)) => Ok(()),
            (Self::Pgen(_), FusedWorkerBufs::Pgen(_)) => Ok(()),
            _ => bail!("mismatched FusedEncoder and FusedWorkerBufs"),
        }
    }
}

/// Format-agnostic streaming writer for phased/imputed output (`.bed`, `.vcf.gz`, `.bcf`, `.pgen`).
pub trait ImputedWriter: Send {
    fn write_header(&mut self, samples: &SampleTable, chrom_ids: &ChromIds) -> Result<()>;

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()>;

    fn write_sites_batch(&mut self, sites: &[ImputedSiteSummary]) -> Result<()> {
        for site in sites {
            self.write_site(site)?;
        }
        Ok(())
    }

    /// Returns a shareable fused encoder if this writer supports zero-barrier
    /// pre-encoded chunk streaming.
    fn fused_encoder(&self) -> Option<FusedEncoder> {
        None
    }

    /// Writes a pre-formatted / pre-encoded chunk produced by [`Self::fused_encoder`].
    fn write_preencoded_chunk(&mut self, _chunk: PreencodedChunk) -> Result<()> {
        bail!("write_preencoded_chunk is not supported by this ImputedWriter")
    }

    fn finish(&mut self) -> Result<()>;
}

/// Marker metadata extracted by a streaming reader before inserting into `MarkerTable`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerMeta {
    pub chrom_idx: u16,
    pub pos: u32,
    pub end_pos: i32,
    pub id: String,
    /// Tab-separated `REF\tALT1,ALT2` (or `REF\t.`).
    pub alleles: String,
    pub n_alleles: u16,
    /// Optional `QUAL\tFILTER\tINFO`.
    pub meta: Option<String>,
}

impl MarkerMeta {
    /// Returns the REF allele slice.
    #[inline]
    pub fn ref_allele(&self) -> &str {
        match self.alleles.find('\t') {
            Some(i) => &self.alleles[..i],
            None => &self.alleles,
        }
    }

    /// Returns the ALT field (`ALT1,ALT2` or `.`).
    #[inline]
    pub fn alt_raw(&self) -> &str {
        match self.alleles.find('\t') {
            Some(i) => &self.alleles[i + 1..],
            None => ".",
        }
    }

    /// Returns `true` if `self` and `other` have identical `(chrom_idx, pos, alleles)` and
    /// compatible `end_pos` (exact equality for symbolic `<...>` alleles, or allowing one side
    /// to omit `INFO/END` for sequence-resolved alleles).
    #[inline]
    pub fn same_marker(&self, other: &Self) -> bool {
        self.chrom_idx == other.chrom_idx
            && self.pos == other.pos
            && self.alleles == other.alleles
            && (self.end_pos == other.end_pos
                || (!self.alleles.contains('<') && (self.end_pos < 0 || other.end_pos < 0)))
    }
}

/// A single parsed target genotype record backed by shared compact per-marker [`TargetRow`].
#[derive(Debug, Clone)]
pub struct TargetRecord {
    pub marker: MarkerMeta,
    pub row: Arc<TargetRow>,
}

/// A single parsed reference panel marker record.
#[derive(Debug, Clone)]
pub struct RefMarkerRecord {
    pub marker: MarkerMeta,
    pub record: RefRecord,
    /// Optional bitmask of reference samples with missing (`./.`) calls on MSY (`female_absent`) sites.
    pub missing_samples: Option<Arc<BitArray>>,
    /// Optional bitmask of reference samples encoded with 1-allele haploid `GT` (`0`/`1`) on haploid sites.
    pub haploid_gt_samples: Option<Arc<BitArray>>,
}

/// A single parsed genotype-likelihood marker record.
#[derive(Debug, Clone)]
pub struct GlMarkerRecord {
    pub marker: MarkerMeta,
    /// Quantized PL bytes (`n_samples * n_genotypes`).
    pub pls: Vec<u8>,
}

/// Streaming record-level iterator for target genotype datasets.
pub trait TargetRecordIter: Send {
    fn samples(&self) -> &Arc<SampleTable>;

    fn samples_mut(&mut self) -> &mut Arc<SampleTable>;

    fn pedigree(&self) -> Option<&Pedigree> {
        None
    }

    fn chrom_ids(&self) -> &SharedChromIds;

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        None
    }

    fn is_plink_bed(&self) -> bool {
        false
    }

    fn genetic_map_fallback(&self) -> Option<GeneticMap> {
        None
    }

    fn next_record(&mut self) -> Result<Option<TargetRecord>>;
}

/// Streaming record-level iterator for phased reference panels.
pub trait RefRecordIter: Send {
    fn samples(&self) -> &Arc<SampleTable>;

    fn samples_mut(&mut self) -> &mut Arc<SampleTable>;

    fn set_haploid_regions(&mut self, _regions: crate::core::HaploidRegions) {}

    fn chrom_ids(&self) -> &SharedChromIds;

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        None
    }

    fn next_record(&mut self) -> Result<Option<RefMarkerRecord>>;
}

/// Streaming record-level iterator for genotype likelihood datasets.
pub trait GlRecordIter: Send {
    fn samples(&self) -> &Arc<SampleTable>;

    fn samples_mut(&mut self) -> &mut Arc<SampleTable>;

    fn pedigree(&self) -> Option<&Pedigree> {
        None
    }

    fn chrom_ids(&self) -> &SharedChromIds;

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        None
    }

    fn next_record(&mut self) -> Result<Option<GlMarkerRecord>>;
}

/// Sample and marker exclusion filters matching Beagle `FilterUtil.java`.
#[derive(Debug, Clone, Default)]
pub struct ExcludeFilters {
    pub exclude_samples: FxHashSet<String>,
    pub exclude_markers: FxHashSet<String>,
    pub chrom_int: Option<ChromInterval>,
    pub keep_info: bool,
}

impl ExcludeFilters {
    pub fn from_paths(
        exclude_samples_path: Option<&Path>,
        exclude_markers_path: Option<&Path>,
        chrom_int: Option<ChromInterval>,
    ) -> Result<Self> {
        let exclude_samples = match exclude_samples_path {
            Some(p) => read_id_set(p)?,
            None => FxHashSet::default(),
        };
        let exclude_markers = match exclude_markers_path {
            Some(p) => read_id_set(p)?,
            None => FxHashSet::default(),
        };
        Ok(Self {
            exclude_samples,
            exclude_markers,
            chrom_int,
            keep_info: false,
        })
    }

    #[inline]
    pub fn accept_sample(&self, id: &str) -> bool {
        !self.exclude_samples.contains(id)
    }

    #[inline]
    pub fn accept_marker(&self, chrom: &str, chrom_idx: u16, pos: u32, id: &str) -> bool {
        if let Some(ci) = self.chrom_int
            && !ci.contains(chrom_idx, pos)
        {
            return false;
        }
        if !self.exclude_markers.is_empty() {
            for sub_id in id.split(';') {
                if !sub_id.is_empty() && self.exclude_markers.contains(sub_id) {
                    return false;
                }
            }
            let coord = format!("{chrom}:{pos}");
            if self.exclude_markers.contains(&coord) {
                return false;
            }
        }
        true
    }
}

/// Reads whitespace-free identifiers (one per non-empty line) from `path`.
pub fn read_id_set(path: &Path) -> Result<FxHashSet<String>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut set = FxHashSet::default();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().any(char::is_whitespace) {
            bail!(
                "invalid whitespace in exclusion file {} line {}: {:?}",
                path.display(),
                idx + 1,
                trimmed
            );
        }
        set.insert(trimmed.to_owned());
    }
    Ok(set)
}

/// Builds a `TargetGT` from a slice of `TargetRecord`s by sharing their `Arc<TargetRow>`s.
pub fn build_target_gt(records: &[TargetRecord], samples: Arc<SampleTable>) -> Result<TargetGT> {
    let n_markers = records.len();
    let mut mt = MarkerTable::with_capacity(n_markers);
    let mut rows = Vec::with_capacity(n_markers);
    for rec in records {
        let mm = &rec.marker;
        mt.push_raw_alleles(
            mm.chrom_idx,
            mm.pos,
            mm.end_pos,
            &mm.id,
            &mm.alleles,
            mm.n_alleles,
            mm.meta.as_deref(),
        )?;
        rows.push(Arc::clone(&rec.row));
    }
    TargetGT::from_rows(Arc::new(mt), samples, rows)
}

/// Builds a `RefPanel` from a slice of `RefMarkerRecord`s.
pub fn build_ref_panel(records: &[RefMarkerRecord], samples: Arc<SampleTable>) -> Result<RefPanel> {
    let mut mt = MarkerTable::with_capacity(records.len());
    let mut ref_recs = Vec::with_capacity(records.len());
    let mut msy_missing: Option<BitArray> = None;
    let mut haploid_gt: Option<BitArray> = None;
    let n_samples = samples.len();
    for rec in records {
        let mm = &rec.marker;
        mt.push_raw_alleles(
            mm.chrom_idx,
            mm.pos,
            mm.end_pos,
            &mm.id,
            &mm.alleles,
            mm.n_alleles,
            mm.meta.as_deref(),
        )?;
        ref_recs.push(rec.record.clone());
        if let Some(ref mask) = rec.missing_samples {
            let dst = msy_missing.get_or_insert_with(|| BitArray::new(n_samples));
            dst.or_assign(mask);
        }
        if let Some(ref mask) = rec.haploid_gt_samples {
            let dst = haploid_gt.get_or_insert_with(|| BitArray::new(n_samples));
            dst.or_assign(mask);
        }
    }
    let mut panel = RefPanel::new(Arc::new(mt), samples, ref_recs)?;
    if let Some(mask) = msy_missing {
        panel.set_msy_missing_samples(Arc::new(mask));
    }
    if let Some(mask) = haploid_gt {
        panel.set_haploid_gt_samples(Arc::new(mask));
    }
    Ok(panel)
}

/// Builds a `GlMatrix` from a slice of `GlMarkerRecord`s.
pub fn build_gl_matrix(
    records: &[GlMarkerRecord],
    samples: Arc<SampleTable>,
) -> Result<GlMatrix> {
    let mut mt = MarkerTable::with_capacity(records.len());
    let mut biallelic_bytes = 0usize;
    let mut sidecar_bytes = 0usize;
    for rec in records {
        let mm = &rec.marker;
        mt.push_raw_alleles(
            mm.chrom_idx,
            mm.pos,
            mm.end_pos,
            &mm.id,
            &mm.alleles,
            mm.n_alleles,
            mm.meta.as_deref(),
        )?;
        if mm.n_alleles == 2 {
            biallelic_bytes += rec.pls.len();
        } else {
            sidecar_bytes += rec.pls.len();
        }
    }
    let mut builder = GlMatrix::builder(Arc::new(mt), samples);
    builder.reserve_pls(biallelic_bytes, sidecar_bytes);
    for rec in records {
        builder.push_marker_pls(&rec.pls)?;
    }
    builder.build()
}

/// Helper to intern or look up a chromosome name via `SharedChromIds`.
#[inline]
pub(crate) fn intern_chrom(chrom_ids: &SharedChromIds, chrom: &str) -> Result<u16> {
    {
        let r = chrom_ids.read().map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        if let Some(idx) = r.get(chrom) {
            return Ok(idx);
        }
    }
    let mut w = chrom_ids
        .write()
        .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
    w.get_or_insert(chrom)
}

#[inline]
pub(crate) fn passes_site_qc(
    dr2: f32,
    min_dr2: f32,
    has_alt: bool,
    af: &[f32],
    min_maf: f32,
) -> bool {
    if dr2 < min_dr2 {
        return false;
    }
    if min_maf > 0.0 {
        if !has_alt {
            return false;
        }
        let max_maf = af
            .iter()
            .map(|&f| f.min(1.0 - f))
            .fold(0.0f32, f32::max);
        if max_maf < min_maf {
            return false;
        }
    }
    true
}

#[cfg(target_endian = "little")]
#[inline]
pub(crate) fn f32_as_le_bytes(vals: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding bytes and little-endian in-memory layout matches LE wire bytes.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

#[inline]
pub(crate) fn push_f32_le_slice(dst: &mut Vec<u8>, vals: &[f32]) {
    #[cfg(target_endian = "little")]
    {
        dst.extend_from_slice(f32_as_le_bytes(vals));
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(vals.len() * 4);
        for &v in vals {
            dst.extend_from_slice(&v.to_le_bytes());
        }
    }
}

pub(crate) fn load_optional_pedigree(
    ped_path: Option<&Path>,
    samples: &mut Arc<SampleTable>,
) -> Result<Option<Pedigree>> {
    let Some(p) = ped_path else {
        return Ok(None);
    };
    let ped_file =
        File::open(p).with_context(|| format!("failed to open pedigree file: {}", p.display()))?;
    Ok(Some(Pedigree::from_reader_updating_sex(
        Arc::make_mut(samples),
        BufReader::new(ped_file),
    )?))
}

pub(crate) struct IncludedSamples {
    pub mask: Vec<bool>,
    pub orig_indices: Vec<usize>,
    pub ids: Vec<String>,
    pub all_included: bool,
}

pub(crate) fn filter_included_samples<'a>(
    unfiltered_ids: impl ExactSizeIterator<Item = &'a str>,
    filters: &ExcludeFilters,
    fmt_label: &str,
) -> Result<IncludedSamples> {
    let n_raw = unfiltered_ids.len();
    let mut mask = vec![false; n_raw];
    let mut ids = Vec::with_capacity(n_raw);
    let mut orig_indices = Vec::with_capacity(n_raw);
    for (i, id) in unfiltered_ids.enumerate() {
        if filters.accept_sample(id) {
            mask[i] = true;
            orig_indices.push(i);
            ids.push(id.to_owned());
        }
    }
    if ids.is_empty() {
        bail!("all samples in {fmt_label} file were excluded");
    }
    let all_included = ids.len() == n_raw;
    Ok(IncludedSamples {
        mask,
        orig_indices,
        ids,
        all_included,
    })
}

pub(crate) fn build_ref_record_from_haps(
    n_alleles: usize,
    counts: &[usize],
    haps: &[u8],
) -> RefRecord {
    let mut major_allele = 0usize;
    for a in 1..n_alleles {
        if counts[a] > counts[major_allele] {
            major_allele = a;
        }
    }
    let major_cnt = counts[major_allele];
    let use_allele_coded =
        (major_cnt as f64) > (haps.len() as f64) * SEQ_COMPRESS_FREQ_THRESHOLD - 1.0;

    if use_allele_coded {
        let mut minor_haps: Vec<Vec<u32>> = (0..n_alleles)
            .map(|a| {
                if a == major_allele {
                    Vec::new()
                } else {
                    Vec::with_capacity(counts[a])
                }
            })
            .collect();
        for (h, &al) in haps.iter().enumerate() {
            let a = al as usize;
            if a != major_allele {
                minor_haps[a].push(h as u32);
            }
        }
        RefRecord::AlleleCoded {
            major_allele: major_allele as u8,
            minor_haps: minor_haps.into_iter().map(Vec::into_boxed_slice).collect(),
        }
    } else {
        RefRecord::dense_from_alleles(n_alleles as u16, haps)
    }
}
