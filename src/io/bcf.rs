//! Binary BCF input readers (`TargetGT`, `RefPanel`, `GlMatrix`)
//! powered by `noodles-bcf`.

use crate::io::bgzip::{
    BGZF_MAX_BLOCK_SIZE, BgzfCompressor, BgzfLevel, append_slice_as_bgzf, bgzf_level,
    flush_stage_as_bgzf, new_bgzf_compressor,
};
use crate::io::index::{BatchSiteIndex, IndexFormat, IndexedStreamSink, SiteIndexRecord};
use crate::io::seq_coder::RefSeqCoder;
use crate::io::vcf::{RawSiteMeta, site_rlen};
use crate::io::{
    DirectBufReader, ExcludeFilters, FusedEncoder, GlMarkerRecord, GlRecordIter,
    ImputedSiteSummary, ImputedWriter, IncludedSamples, IoOptions, MarkerMeta, RefMarkerRecord,
    RefRecordIter, SharedChromIds, TargetRecord, TargetRecordIter, VcfFilterDef, VcfHeaderMeta,
    VcfInfoDef, VcfInfoType, build_gl_matrix, build_ref_panel, build_target_gt,
    filter_included_samples, intern_chrom, load_optional_pedigree, new_shared_chrom_ids,
    passes_site_qc, push_f32_le_slice,
};
use anyhow::{Context, Result, bail};
use crate::core::gl::PlQuantizer;
use crate::core::{ChromIds, GlMatrix, Pedigree, RefPanel, SampleTable, TargetGT, n_genotypes, profiler};
use noodles_bcf as bcf;
use noodles_vcf as vcf;
use noodles_vcf::variant::record::info::field::Value as InfoValue;
use noodles_vcf::variant::record::samples::Series as _;
use noodles_vcf::variant::record::samples::series::Value as SampleValue;
use noodles_vcf::variant::record::samples::series::value::Array as SampleArray;
use noodles_vcf::variant::record::samples::series::value::genotype::Phasing;
use noodles_vcf::variant::record::{AlternateBases as _, Ids as _};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Returns `true` if `path` has a `.bcf` extension or starts with raw `BCF` magic bytes.
pub fn is_bcf_path(path: &Path) -> bool {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("bcf")) {
        return true;
    }
    let mut magic = [0u8; 3];
    if let Ok(mut f) = File::open(path)
        && f.read_exact(&mut magic).is_ok()
    {
        if &magic == b"BCF" {
            return true;
        }
        if magic[0] == 0x1f
            && magic[1] == 0x8b
            && f.seek(SeekFrom::Start(0)).is_ok()
        {
            let mut bgzf = crate::io::bgzip::MultiGzReader::new(f);
            let mut inner = [0u8; 3];
            return bgzf.read_exact(&mut inner).is_ok() && &inner == b"BCF";
        }
    }
    false
}

enum BcfReaderInner {
    Bgzf(Box<bcf::io::Reader<crate::io::bgzip::ParallelBgzfReader<DirectBufReader>>>),
    Plain(bcf::io::Reader<DirectBufReader>),
}

impl BcfReaderInner {
    fn open(path: &Path, io_opts: IoOptions) -> Result<Self> {
        let mut reader = DirectBufReader::open(path, io_opts)
            .with_context(|| format!("failed to open BCF file: {}", path.display()))?;
        let prefix = reader.fill_buf()?;
        if prefix.len() >= 2 && prefix[0..2] == [0x1f, 0x8b] {
            Ok(Self::Bgzf(Box::new(bcf::io::Reader::from(
                crate::io::bgzip::ParallelBgzfReader::new(reader, io_opts.io_threads),
            ))))
        } else {
            Ok(Self::Plain(bcf::io::Reader::from(reader)))
        }
    }

    fn read_header(&mut self) -> std::io::Result<vcf::Header> {
        match self {
            Self::Bgzf(r) => r.read_header(),
            Self::Plain(r) => r.read_header(),
        }
    }

    fn read_record(&mut self, record: &mut bcf::Record) -> std::io::Result<usize> {
        match self {
            Self::Bgzf(r) => r.read_record(record),
            Self::Plain(r) => r.read_record(record),
        }
    }
}

struct BcfStream {
    reader: BcfReaderInner,
    header: vcf::Header,
    header_meta: VcfHeaderMeta,
    record_buf: bcf::Record,
    pending_first_record: Option<bcf::Record>,
    samples: Arc<SampleTable>,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    included_sample_mask: Vec<bool>,
    all_samples_included: bool,
    entered_interval: bool,
    eof: bool,
}

impl BcfStream {
    fn open(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        detect_ploidy_from_gt: bool,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let mut reader = BcfReaderInner::open(path, io_opts)?;
        let header = reader
            .read_header()
            .with_context(|| format!("failed to read BCF header from {}", path.display()))?;
        for contig_name in header.contigs().keys() {
            intern_chrom(&chrom_ids, contig_name.as_ref())?;
        }

        let unfiltered_n_samples = header.sample_names().len();
        if unfiltered_n_samples == 0 {
            bail!("BCF header has 0 samples: {}", path.display());
        }

        let IncludedSamples {
            mask: included_sample_mask,
            orig_indices: included_orig_indices,
            ids: filtered_ids,
            all_included: all_samples_included,
        } = filter_included_samples(
            header.sample_names().iter().map(String::as_str),
            &filters,
            "BCF",
        )?;

        let mut first_rec = bcf::Record::default();
        let first_len = reader.read_record(&mut first_rec)?;
        let pending_first_record = if first_len > 0 { Some(first_rec) } else { None };

        let is_diploid = if let Some(ref rec) = pending_first_record
            && detect_ploidy_from_gt
        {
            detect_diploid_flags_bcf(rec, &header, unfiltered_n_samples, &included_orig_indices)?
        } else {
            vec![true; filtered_ids.len()]
        };

        let samples = Arc::new(SampleTable::new(filtered_ids, is_diploid)?);
        let header_meta = if filters.keep_info {
            extract_bcf_header_meta(&header)
        } else {
            VcfHeaderMeta::default()
        };
        Ok(Self {
            reader,
            header,
            header_meta,
            record_buf: bcf::Record::default(),
            pending_first_record,
            samples,
            chrom_ids,
            filters,
            included_sample_mask,
            all_samples_included,
            entered_interval: false,
            eof: false,
        })
    }

    fn next_accepted_record(&mut self) -> Result<Option<MarkerMeta>> {
        loop {
            if self.eof {
                return Ok(None);
            }
            if let Some(first) = self.pending_first_record.take() {
                self.record_buf = first;
            } else if self.reader.read_record(&mut self.record_buf)? == 0 {
                self.eof = true;
                return Ok(None);
            }

            let chrom = self
                .record_buf
                .reference_sequence_name(self.header.string_maps())?
                .to_owned();
            let Some(start_res) = self.record_buf.variant_start() else {
                bail!("BCF record on {chrom} missing POS");
            };
            let pos = u32::try_from(usize::from(start_res?))
                .context("BCF variant position exceeds u32")?;
            let chrom_idx = intern_chrom(&self.chrom_ids, &chrom)?;

            let mut id = String::new();
            for (i, id_part) in self.record_buf.ids().iter().enumerate() {
                if i > 0 {
                    id.push(';');
                }
                id.push_str(id_part);
            }
            if id.is_empty() {
                id.push('.');
            }

            if let Some(ci) = self.filters.chrom_int {
                if ci.contains(chrom_idx, pos) {
                    self.entered_interval = true;
                } else {
                    if self.entered_interval {
                        self.eof = true;
                        return Ok(None);
                    }
                    continue;
                }
            }

            if !self.filters.accept_marker(&chrom, chrom_idx, pos, &id) {
                continue;
            }

            let ref_bases = self.record_buf.reference_bases();
            let ref_s = std::str::from_utf8(ref_bases.as_ref())
                .context("non-UTF8 BCF REF bases")?;
            let alt_bases = self.record_buf.alternate_bases();
            let mut alleles_str = String::with_capacity(ref_s.len() + 8);
            alleles_str.push_str(ref_s);
            alleles_str.push('\t');
            let mut alt_count = 0usize;
            for (i, alt_res) in alt_bases.iter().enumerate() {
                let alt = alt_res?;
                if i > 0 {
                    alleles_str.push(',');
                }
                alleles_str.push_str(alt);
                alt_count += 1;
            }
            if alt_count == 0 {
                alleles_str.push('.');
            }
            let n_alleles = u16::try_from(1 + alt_count)
                .map_err(|_| anyhow::anyhow!("too many alleles in BCF record"))?;

            let (end_pos, meta) = if self.filters.keep_info {
                extract_bcf_record_meta(&self.record_buf, &self.header)?
            } else {
                let end_pos = match self.record_buf.info().get(&self.header, "END") {
                    Some(res) => match res? {
                        Some(InfoValue::Integer(end_val)) => end_val,
                        _ => -1,
                    },
                    None => -1,
                };
                (end_pos, None)
            };

            return Ok(Some(MarkerMeta {
                chrom_idx,
                pos,
                end_pos,
                id,
                alleles: alleles_str,
                n_alleles,
                meta,
            }));
        }
    }
}

fn detect_diploid_flags_bcf(
    rec: &bcf::Record,
    header: &vcf::Header,
    unfiltered_n_samples: usize,
    included_orig_indices: &[usize],
) -> Result<Vec<bool>> {
    let samples = rec.samples()?;
    let Some(gt_series_res) = samples.select(header, "GT") else {
        return Ok(vec![true; included_orig_indices.len()]);
    };
    let gt_series = gt_series_res?;
    let mut raw_diploid: Vec<Option<bool>> = Vec::with_capacity(unfiltered_n_samples);
    for val_res in gt_series.iter(header) {
        let is_dip = match val_res? {
            Some(SampleValue::Genotype(gt)) => {
                let mut count = 0usize;
                let mut first_allele = None;
                for item in gt.iter() {
                    let (a_opt, _) = item?;
                    if count == 0 {
                        first_allele = a_opt;
                    }
                    count += 1;
                }
                if count == 0 || (count == 1 && first_allele.is_none()) {
                    None
                } else {
                    Some(count != 1)
                }
            }
            _ => None,
        };
        raw_diploid.push(is_dip);
    }
    if raw_diploid.len() != unfiltered_n_samples {
        return Ok(vec![true; included_orig_indices.len()]);
    }
    let default_dip = raw_diploid.contains(&Some(true))
        || !raw_diploid.contains(&Some(false));
    Ok(included_orig_indices
        .iter()
        .map(|&idx| raw_diploid[idx].unwrap_or(default_dip))
        .collect())
}

fn decode_bcf_sample_gt(
    val_opt: Option<SampleValue<'_>>,
    n_alleles: u16,
    is_diploid: bool,
) -> Result<(i16, i16, bool)> {
    let Some(val) = val_opt else {
        return Ok((-1, -1, false));
    };
    let SampleValue::Genotype(gt) = val else {
        bail!("BCF GT field has unexpected non-genotype value type");
    };

    let mut alleles = [None::<usize>; 2];
    let mut phasings = [Phasing::Unphased; 2];
    let mut count = 0usize;
    for entry_res in gt.iter() {
        let (pos_opt, phasing) = entry_res?;
        if count >= 2 {
            bail!("polyploid genotype (> 2 alleles) in BCF is not supported");
        }
        if let Some(a) = pos_opt
            && a >= n_alleles as usize
        {
            bail!("BCF allele index {a} >= n_alleles {n_alleles}");
        }
        alleles[count] = pos_opt;
        phasings[count] = phasing;
        count += 1;
    }

    if is_diploid {
        if count == 0 {
            return Ok((-1, -1, false));
        }
        if count == 1 {
            let a1 = alleles[0].map_or(-1i16, |a| a as i16);
            return Ok((a1, a1, a1 >= 0));
        }
        let mut a1 = alleles[0].map_or(-1i16, |a| a as i16);
        let mut a2 = alleles[1].map_or(-1i16, |a| a as i16);
        if (a1 == -1) ^ (a2 == -1) {
            a1 = -1;
            a2 = -1;
        }
        let phased = phasings[1] == Phasing::Phased && a1 >= 0 && a2 >= 0;
        Ok((a1, a2, phased))
    } else {
        if count > 1 {
            bail!("haploid sample has diploid BCF genotype");
        }
        let a1 = if count == 0 {
            -1
        } else {
            alleles[0].map_or(-1i16, |a| a as i16)
        };
        Ok((a1, a1, a1 >= 0))
    }
}

/// Binary `.bcf` reader for target hard-called genotypes (`GT`).
pub struct BcfTargetReader {
    stream: BcfStream,
    pedigree: Option<Pedigree>,
}

impl BcfTargetReader {
    /// Opens a target `.bcf` file with default filters.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, new_shared_chrom_ids(), ExcludeFilters::default(), None)
    }

    /// Opens a target `.bcf` file with shared `ChromIds`, filters, and optional `.ped` file.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
    ) -> Result<Self> {
        Self::open_with_io(path, chrom_ids, filters, ped_path, IoOptions::default())
    }

    /// Opens a target `.bcf` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let mut stream = BcfStream::open(path, chrom_ids, filters, true, io_opts)?;
        let pedigree = load_optional_pedigree(ped_path, &mut stream.samples)?;
        Ok(Self {
            stream,
            pedigree,
        })
    }

    /// Reads all remaining BCF records into a single `TargetGT`.
    pub fn read_all(&mut self) -> Result<TargetGT> {
        let mut recs = Vec::new();
        while let Some(rec) = TargetRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no target BCF records found");
        }
        build_target_gt(&recs, Arc::clone(&self.stream.samples))
    }
}

impl TargetRecordIter for BcfTargetReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn samples_mut(&mut self) -> &mut Arc<SampleTable> {
        &mut self.stream.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        Some(&self.stream.header_meta)
    }

    fn next_record(&mut self) -> Result<Option<TargetRecord>> {
        let Some(marker) = self.stream.next_accepted_record()? else {
            return Ok(None);
        };
        let samples = self.stream.record_buf.samples()?;
        let gt_series = samples
            .select(&self.stream.header, "GT")
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "BCF record at {}:{} lacks GT FORMAT field",
                    marker.chrom_idx,
                    marker.pos
                )
            })??;

        let n_out = self.stream.samples.len();
        let mut out_s = 0usize;
        let row = if marker.n_alleles <= 2 {
            let mut builder = crate::core::BiallelicRowBuilder::new(n_out);
            for (orig_s, val_res) in gt_series.iter(&self.stream.header).enumerate() {
                let val_opt = val_res?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
                builder.push(out_s, a1, a2, is_p);
                out_s += 1;
            }
            Arc::new(builder.finish())
        } else {
            let mut alleles = Vec::with_capacity(n_out * 2);
            let mut phased = crate::core::BitArray::new(n_out);
            for (orig_s, val_res) in gt_series.iter(&self.stream.header).enumerate() {
                let val_opt = val_res?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
                alleles.push(a1);
                alleles.push(a2);
                if is_p {
                    phased.set(out_s);
                }
                out_s += 1;
            }
            Arc::new(crate::core::TargetRow::dense(alleles, phased))
        };
        if out_s != n_out {
            bail!(
                "BCF GT sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }

        Ok(Some(TargetRecord { marker, row }))
    }
}

/// Binary `.bcf` reader for phased reference panels (`RefPanel`).
pub struct BcfRefReader {
    stream: BcfStream,
    hap_scratch: Vec<u8>,
    counts_scratch: Vec<usize>,
    seq_coder: RefSeqCoder,
    haploid_regions: crate::core::HaploidRegions,
    resolved_haploid_chrom_len: usize,
    resolved_haploid: crate::core::HaploidRegions,
    warned_ref_het: bool,
    eof: bool,
    pending_err: Option<anyhow::Error>,
}

impl BcfRefReader {
    /// Opens a reference `.bcf` file with default filters.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, new_shared_chrom_ids(), ExcludeFilters::default())
    }

    /// Opens a reference `.bcf` file with shared `ChromIds` and exclusion filters.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
    ) -> Result<Self> {
        Self::open_with_io(path, chrom_ids, filters, IoOptions::default())
    }

    /// Opens a reference `.bcf` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let stream = BcfStream::open(path, chrom_ids, filters, true, io_opts)?;
        let n_samples = stream.samples.len();
        let n_haps = n_samples * 2;
        Ok(Self {
            stream,
            hap_scratch: Vec::with_capacity(n_haps),
            counts_scratch: Vec::with_capacity(8),
            seq_coder: RefSeqCoder::new(n_samples),
            haploid_regions: crate::core::HaploidRegions::default(),
            resolved_haploid_chrom_len: 0,
            resolved_haploid: crate::core::HaploidRegions::default(),
            warned_ref_het: false,
            eof: false,
            pending_err: None,
        })
    }

    fn marker_haploid_props(&mut self, chrom_idx: u16, pos: u32) -> Option<crate::core::HaploidRegionProps> {
        if !self.haploid_regions.has_any_configured() {
            return None;
        }
        let ids = self
            .stream
            .chrom_ids
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if ids.len() != self.resolved_haploid_chrom_len {
            self.resolved_haploid = self.haploid_regions.resolve_with_chrom_ids(&ids);
            self.resolved_haploid_chrom_len = ids.len();
        }
        self.resolved_haploid.props_at(chrom_idx, pos)
    }

    /// Reads all remaining reference BCF records into a single `RefPanel`.
    pub fn read_all(&mut self) -> Result<RefPanel> {
        let mut recs = Vec::new();
        while let Some(rec) = RefRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no reference BCF records found");
        }
        build_ref_panel(&recs, Arc::clone(&self.stream.samples))
    }

    fn read_next_into_coder(&mut self) -> Result<bool> {
        let Some(marker) = self.stream.next_accepted_record()? else {
            return Ok(false);
        };
        let hap_props = self.marker_haploid_props(marker.chrom_idx, marker.pos);
        let is_haploid = hap_props.is_some();
        let is_female_absent = hap_props.is_some_and(|p| p.is_female_absent());
        let is_all_1n = hap_props.is_some_and(|p| p.is_all_1n());
        let samples = self.stream.record_buf.samples()?;
        let gt_series = samples
            .select(&self.stream.header, "GT")
            .ok_or_else(|| {
                anyhow::anyhow!("reference BCF record at pos {} lacks GT field", marker.pos)
            })??;

        let n_out = self.stream.samples.len();
        let n_alleles = marker.n_alleles as usize;
        self.hap_scratch.clear();
        self.counts_scratch.clear();
        self.counts_scratch.resize(n_alleles, 0);
        let mut missing_mask: Option<crate::core::BitArray> = None;
        let mut haploid_gt_mask: Option<crate::core::BitArray> = None;

        let mut out_s = 0usize;
        for (orig_s, val_res) in gt_series.iter(&self.stream.header).enumerate() {
            let val_opt = val_res?;
            if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                continue;
            }
            let is_single_allele_gt = matches!(
                &val_opt,
                Some(SampleValue::Genotype(gt)) if gt.iter().count() == 1
            );
            let is_dip = self.stream.samples.is_diploid(out_s)
                || self.haploid_regions.has_any_configured();
            let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
            if is_haploid && a1 >= 0 && is_single_allele_gt {
                haploid_gt_mask
                    .get_or_insert_with(|| crate::core::BitArray::new(n_out))
                    .set(out_s);
            }
            if a1 < 0 || a2 < 0 {
                if is_female_absent && !self.stream.samples.is_hemizygous(out_s) {
                    missing_mask
                        .get_or_insert_with(|| crate::core::BitArray::new(n_out))
                        .set(out_s);
                    self.hap_scratch.push(0);
                    self.hap_scratch.push(0);
                    self.counts_scratch[0] += 2;
                    out_s += 1;
                    continue;
                }
                bail!(
                    "reference BCF record at pos {} contains missing genotype for sample {}",
                    marker.pos,
                    self.stream.samples.id(out_s)
                );
            }
            let u1 = a1 as u8;
            let mut u2 = a2 as u8;
            if is_haploid
                && (is_all_1n
                    || self.stream.samples.is_hemizygous(out_s)
                    || (is_female_absent && !self.stream.samples.is_female(out_s)))
                && u1 != u2
            {
                if !self.warned_ref_het {
                    self.warned_ref_het = true;
                    log::warn!(
                        "Sanitizing heterozygous genotype in hemizygous reference sample {} at pos {} (keeping first allele)",
                        self.stream.samples.id(out_s),
                        marker.pos
                    );
                }
                u2 = u1;
            } else if !is_p && u1 != u2 {
                bail!(
                    "reference BCF record at pos {} contains unphased heterozygous genotype for sample {}",
                    marker.pos,
                    self.stream.samples.id(out_s)
                );
            }
            self.hap_scratch.push(u1);
            self.hap_scratch.push(u2);
            self.counts_scratch[u1 as usize] += 1;
            self.counts_scratch[u2 as usize] += 1;
            out_s += 1;
        }
        if out_s != n_out {
            bail!(
                "reference BCF GT sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }

        self.seq_coder.push_marker_with_flags(
            marker,
            &self.counts_scratch,
            &self.hap_scratch,
            missing_mask.map(Arc::new),
            haploid_gt_mask.map(Arc::new),
        );
        Ok(true)
    }
}

impl RefRecordIter for BcfRefReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn samples_mut(&mut self) -> &mut Arc<SampleTable> {
        &mut self.stream.samples
    }

    fn set_haploid_regions(&mut self, regions: crate::core::HaploidRegions) {
        self.haploid_regions = regions;
        self.resolved_haploid_chrom_len = 0;
        self.resolved_haploid = crate::core::HaploidRegions::default();
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        Some(&self.stream.header_meta)
    }

    fn next_record(&mut self) -> Result<Option<RefMarkerRecord>> {
        loop {
            if let Some(rec) = self.seq_coder.pop_ready() {
                return Ok(Some(rec));
            }
            if let Some(err) = self.pending_err.take() {
                return Err(err);
            }
            if self.eof {
                return Ok(None);
            }
            match self.read_next_into_coder() {
                Ok(true) => {}
                Ok(false) => {
                    self.eof = true;
                    self.seq_coder.finish();
                }
                Err(e) => {
                    self.eof = true;
                    self.seq_coder.finish();
                    self.pending_err = Some(e);
                }
            }
        }
    }
}

/// Binary `.bcf` reader for genotype likelihoods (`GL`/`PL`).
pub struct BcfGlReader {
    stream: BcfStream,
    pedigree: Option<Pedigree>,
    quantizer: PlQuantizer,
    decoded_queue: VecDeque<GlMarkerRecord>,
    raw_batch: Vec<(MarkerMeta, bcf::Record)>,
    rec_pool: Vec<bcf::Record>,
}

#[derive(Default)]
struct BcfGlDecodeScratch {
    gl_vals: Vec<Option<f64>>,
    pl_vals: Vec<Option<i32>>,
}

impl BcfGlReader {
    /// Opens a `GL`/`PL` `.bcf` file (`gl=` mode).
    pub fn open_gl(path: &Path, maxlr: f32) -> Result<Self> {
        Self::open_with(
            path,
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
            None,
            maxlr,
        )
    }

    /// Opens a `GL`/`PL` `.bcf` file with full options.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        maxlr: f32,
    ) -> Result<Self> {
        Self::open_with_io(
            path,
            chrom_ids,
            filters,
            ped_path,
            maxlr,
            IoOptions::default(),
        )
    }

    /// Opens a `GL`/`PL` `.bcf` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        maxlr: f32,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let mut stream = BcfStream::open(path, chrom_ids, filters, false, io_opts)?;
        let pedigree = load_optional_pedigree(ped_path, &mut stream.samples)?;
        Ok(Self {
            stream,
            pedigree,
            quantizer: PlQuantizer::new(maxlr),
            decoded_queue: VecDeque::with_capacity(256),
            raw_batch: Vec::with_capacity(256),
            rec_pool: Vec::new(),
        })
    }

    /// Reads all remaining BCF records into a single `GlMatrix`.
    pub fn read_all(&mut self) -> Result<GlMatrix> {
        let mut recs = Vec::new();
        while let Some(rec) = GlRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no GL/PL BCF records found");
        }
        build_gl_matrix(&recs, Arc::clone(&self.stream.samples))
    }

    fn fill_decoded_queue(&mut self) -> Result<()> {
        let batch_cap = ((32 * 1024 * 1024) / (self.stream.samples.len().max(1) * 16)).clamp(8, 256);

        self.raw_batch.clear();
        while self.raw_batch.len() < batch_cap {
            let Some(marker) = self.stream.next_accepted_record()? else {
                break;
            };
            let rec = std::mem::replace(
                &mut self.stream.record_buf,
                self.rec_pool.pop().unwrap_or_default(),
            );
            self.raw_batch.push((marker, rec));
        }

        if self.raw_batch.is_empty() {
            return Ok(());
        }

        let header = &self.stream.header;
        let samples_tbl = &self.stream.samples;
        let all_samples_included = self.stream.all_samples_included;
        let included_sample_mask = &self.stream.included_sample_mask;
        let quantizer = &self.quantizer;

        let decoded: Vec<Result<GlMarkerRecord>> =
            if self.raw_batch.len() > 1 && rayon::current_num_threads() > 1 {
                self.raw_batch
                    .par_iter()
                    .map_init(BcfGlDecodeScratch::default, |scratch, (marker, rec)| {
                        decode_bcf_gl_record(
                            marker,
                            rec,
                            header,
                            samples_tbl,
                            all_samples_included,
                            included_sample_mask,
                            quantizer,
                            scratch,
                        )
                    })
                    .collect()
            } else {
                let mut scratch = BcfGlDecodeScratch::default();
                self.raw_batch
                    .iter()
                    .map(|(marker, rec)| {
                        decode_bcf_gl_record(
                            marker,
                            rec,
                            header,
                            samples_tbl,
                            all_samples_included,
                            included_sample_mask,
                            quantizer,
                            &mut scratch,
                        )
                    })
                    .collect()
            };

        for (_, rec) in self.raw_batch.drain(..) {
            self.rec_pool.push(rec);
        }

        for rec in decoded {
            self.decoded_queue.push_back(rec?);
        }
        Ok(())
    }
}

impl GlRecordIter for BcfGlReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn samples_mut(&mut self) -> &mut Arc<SampleTable> {
        &mut self.stream.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        Some(&self.stream.header_meta)
    }

    fn next_record(&mut self) -> Result<Option<GlMarkerRecord>> {
        if self.decoded_queue.is_empty() {
            self.fill_decoded_queue()?;
        }
        Ok(self.decoded_queue.pop_front())
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_bcf_gl_record(
    marker: &MarkerMeta,
    bcf_rec: &bcf::Record,
    header: &vcf::Header,
    samples_tbl: &SampleTable,
    all_samples_included: bool,
    included_sample_mask: &[bool],
    quantizer: &PlQuantizer,
    scratch: &mut BcfGlDecodeScratch,
) -> Result<GlMarkerRecord> {
    let samples = bcf_rec.samples()?;
    let gl_series = samples.select(header, "GL").transpose()?;
    let pl_series = if gl_series.is_none() {
        samples.select(header, "PL").transpose()?
    } else {
        None
    };

    if gl_series.is_none() && pl_series.is_none() {
        bail!(
            "BCF record at pos {} lacks required GL/PL FORMAT field",
            marker.pos
        );
    }

    let n_out = samples_tbl.len();
    let n_alleles = marker.n_alleles as usize;
    let n_gt = n_genotypes(marker.n_alleles) as usize;
    let mut pls = vec![0u8; n_out * n_gt];

    if scratch.gl_vals.len() < n_gt {
        scratch.gl_vals.resize(n_gt, None);
    }
    if scratch.pl_vals.len() < n_gt {
        scratch.pl_vals.resize(n_gt, None);
    }

    if let Some(gl_ser) = gl_series {
        let mut out_s = 0usize;
        for (orig_s, val_res) in gl_ser.iter(header).enumerate() {
            let val_opt = val_res?;
            if orig_s >= included_sample_mask.len() {
                bail!("too many samples in BCF GL record at pos {}", marker.pos);
            }
            if !all_samples_included && !included_sample_mask[orig_s] {
                continue;
            }
            if out_s >= n_out {
                bail!("BCF GL/PL sample count mismatch at pos {}: exceeded {n_out}", marker.pos);
            }
            let dst = &mut pls[out_s * n_gt..(out_s + 1) * n_gt];
            match val_opt {
                None => dst.fill(0),
                Some(SampleValue::Array(SampleArray::Float(vals))) => {
                    let mut k = 0usize;
                    for f_res in vals.iter() {
                        if k >= n_gt {
                            bail!("too many BCF GL subfields at pos {} (expected {n_gt})", marker.pos);
                        }
                        scratch.gl_vals[k] = f_res?.map(|g| g as f64);
                        k += 1;
                    }
                    if k == 0 {
                        dst.fill(0);
                    } else if k != n_gt && !(n_alleles >= 2 && k == n_alleles) {
                        bail!(
                            "unexpected number of BCF GL subfields at pos {}: got {k}, expected {n_gt}",
                            marker.pos
                        );
                    } else {
                        quantizer.quantize_opt_gls(&scratch.gl_vals[..k], n_alleles, dst);
                    }
                }
                Some(_) => bail!("BCF GL field has unexpected non-float-array type"),
            }
            out_s += 1;
        }
        if out_s != n_out {
            bail!(
                "BCF GL/PL sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }
    } else if let Some(pl_ser) = pl_series {
        let mut out_s = 0usize;
        for (orig_s, val_res) in pl_ser.iter(header).enumerate() {
            let val_opt = val_res?;
            if orig_s >= included_sample_mask.len() {
                bail!("too many samples in BCF PL record at pos {}", marker.pos);
            }
            if !all_samples_included && !included_sample_mask[orig_s] {
                continue;
            }
            if out_s >= n_out {
                bail!("BCF GL/PL sample count mismatch at pos {}: exceeded {n_out}", marker.pos);
            }
            let dst = &mut pls[out_s * n_gt..(out_s + 1) * n_gt];
            match val_opt {
                None => dst.fill(0),
                Some(SampleValue::Array(SampleArray::Integer(vals))) => {
                    let mut k = 0usize;
                    for p_res in vals.iter() {
                        if k >= n_gt {
                            bail!("too many BCF PL subfields at pos {} (expected {n_gt})", marker.pos);
                        }
                        scratch.pl_vals[k] = p_res?;
                        k += 1;
                    }
                    if k == 0 {
                        dst.fill(0);
                    } else if k != n_gt && !(n_alleles >= 2 && k == n_alleles) {
                        bail!(
                            "unexpected number of BCF PL subfields at pos {}: got {k}, expected {n_gt}",
                            marker.pos
                        );
                    } else {
                        quantizer.quantize_opt_pls(&scratch.pl_vals[..k], n_alleles, dst);
                    }
                }
                Some(_) => bail!("BCF PL field has unexpected non-int-array type"),
            }
            out_s += 1;
        }
        if out_s != n_out {
            bail!(
                "BCF GL/PL sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }
    }

    Ok(GlMarkerRecord {
        marker: marker.clone(),
        pls,
    })
}

const BCF_MISSING_FLOAT_BITS: u32 = 0x7f80_0001;
const BCF_INT8_VECTOR_END: u8 = 0x81;
const BCF_TYPE_INT8: u8 = 1;
const BCF_TYPE_INT16: u8 = 2;
const BCF_TYPE_FLOAT: u8 = 5;
const BCF_TYPE_CHAR: u8 = 7;

#[derive(Debug, Clone, Copy)]
struct BcfHeaderDict {
    idx_pass: u8,
    idx_end: u8,
    idx_af: u8,
    idx_dr2: u8,
    idx_imp: u8,
    idx_gt: u8,
    idx_ds: u8,
    idx_ap1: u8,
    idx_ap2: u8,
    idx_gp: u8,
    next_free_idx: u8,
}

impl BcfHeaderDict {
    fn new(write_ds: bool, write_ap: bool, write_gp: bool) -> Self {
        let mut next_idx = 4u8; // 0=PASS, 1=END, 2=IMP, 3=GT
        let (idx_af, idx_dr2, idx_ds) = if write_ds {
            let af = next_idx;
            let dr2 = next_idx + 1;
            let ds = next_idx + 2;
            next_idx += 3;
            (af, dr2, ds)
        } else {
            (0, 0, 0)
        };
        let (idx_ap1, idx_ap2) = if write_ap {
            let a1 = next_idx;
            let a2 = next_idx + 1;
            next_idx += 2;
            (a1, a2)
        } else {
            (0, 0)
        };
        let idx_gp = if write_gp {
            let g = next_idx;
            next_idx += 1;
            g
        } else {
            0
        };
        Self {
            idx_pass: 0,
            idx_end: 1,
            idx_af,
            idx_dr2,
            idx_imp: 2,
            idx_gt: 3,
            idx_ds,
            idx_ap1,
            idx_ap2,
            idx_gp,
            next_free_idx: next_idx,
        }
    }
}

#[derive(Debug)]
struct BcfExtraDict {
    filter_idx: rustc_hash::FxHashMap<String, i32>,
    info_map: rustc_hash::FxHashMap<String, (i32, VcfInfoType)>,
    header_lines: String,
}

impl BcfExtraDict {
    fn build(core: BcfHeaderDict, meta: &VcfHeaderMeta) -> Self {
        let mut filter_idx = rustc_hash::FxHashMap::default();
        let mut info_map = rustc_hash::FxHashMap::default();
        let mut header_lines = String::new();
        let mut next_idx = i32::from(core.next_free_idx);

        filter_idx.insert("PASS".to_owned(), i32::from(core.idx_pass));
        for f in &meta.filters {
            if filter_idx.contains_key(&f.id) {
                continue;
            }
            let idx = next_idx;
            next_idx += 1;
            filter_idx.insert(f.id.clone(), idx);
            header_lines.push_str(&f.format_vcf_line(Some(idx)));
        }
        for info in &meta.infos {
            if matches!(info.id.as_str(), "END" | "IMP" | "AF" | "DR2")
                || info_map.contains_key(&info.id)
            {
                continue;
            }
            let idx = next_idx;
            next_idx += 1;
            info_map.insert(info.id.clone(), (idx, info.ty));
            header_lines.push_str(&info.format_vcf_line(Some(idx)));
        }
        Self {
            filter_idx,
            info_map,
            header_lines,
        }
    }
}

fn extract_bcf_header_meta(header: &vcf::Header) -> VcfHeaderMeta {
    use noodles_vcf::header::record::value::map::info::Number;

    let mut out = VcfHeaderMeta::default();
    for (id, f) in header.filters() {
        out.filters.push(VcfFilterDef {
            id: id.clone(),
            description: f.description().to_owned(),
        });
    }
    for (id, info) in header.infos() {
        let number = match info.number() {
            Number::Count(n) => n.to_string(),
            Number::AlternateBases => "A".to_owned(),
            Number::ReferenceAlternateBases => "R".to_owned(),
            Number::Samples => "G".to_owned(),
            Number::Unknown => ".".to_owned(),
        };
        if let Some(ty) = VcfInfoType::from_vcf_type_str(info.ty().as_ref()) {
            out.infos.push(VcfInfoDef {
                id: id.clone(),
                number,
                ty,
                description: info.description().to_owned(),
            });
        }
    }
    out
}

fn format_bcf_info_array_val(arr: noodles_vcf::variant::record::info::field::value::Array<'_>) -> Result<String> {
    use noodles_vcf::variant::record::info::field::value::Array;
    let mut s = String::new();
    match arr {
        Array::Integer(vals) => {
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                match v? {
                    Some(n) => s.push_str(&n.to_string()),
                    None => s.push('.'),
                }
            }
        }
        Array::Float(vals) => {
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                match v? {
                    Some(f) if f.is_finite() => s.push_str(&f.to_string()),
                    _ => s.push('.'),
                }
            }
        }
        Array::Character(vals) => {
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                match v? {
                    Some(c) => s.push(c),
                    None => s.push('.'),
                }
            }
        }
        Array::String(vals) => {
            for (i, v) in vals.iter().enumerate() {
                if i > 0 {
                    s.push(',');
                }
                match v? {
                    Some(st) => s.push_str(&st),
                    None => s.push('.'),
                }
            }
        }
    }
    Ok(s)
}

fn extract_bcf_record_meta(
    rec: &bcf::Record,
    header: &vcf::Header,
) -> Result<(i32, Option<String>)> {
    use noodles_vcf::variant::record::{Filters as _, Info as _};
    let qual_s = match rec.quality_score()? {
        Some(q) if q.is_finite() => q.to_string(),
        _ => ".".to_owned(),
    };
    let mut filter_s = String::new();
    for (i, f_res) in rec.filters().iter(header).enumerate() {
        if i > 0 {
            filter_s.push(';');
        }
        filter_s.push_str(f_res?);
    }
    if filter_s.is_empty() {
        filter_s.push('.');
    }

    let mut end_pos = -1i32;
    let mut info_s = String::new();
    for entry_res in rec.info().iter(header) {
        let (k, val_opt) = entry_res?;
        if k == "END" {
            if let Some(InfoValue::Integer(ev)) = val_opt {
                end_pos = ev;
            }
            continue;
        }
        if !info_s.is_empty() {
            info_s.push(';');
        }
        match val_opt {
            Some(InfoValue::Flag) => info_s.push_str(k),
            Some(InfoValue::Integer(n)) => {
                info_s.push_str(k);
                info_s.push('=');
                info_s.push_str(&n.to_string());
            }
            Some(InfoValue::Float(f)) => {
                info_s.push_str(k);
                info_s.push('=');
                if f.is_finite() {
                    info_s.push_str(&f.to_string());
                } else {
                    info_s.push('.');
                }
            }
            Some(InfoValue::Character(c)) => {
                info_s.push_str(k);
                info_s.push('=');
                info_s.push(c);
            }
            Some(InfoValue::String(st)) => {
                info_s.push_str(k);
                info_s.push('=');
                info_s.push_str(&st);
            }
            Some(InfoValue::Array(arr)) => {
                info_s.push_str(k);
                info_s.push('=');
                info_s.push_str(&format_bcf_info_array_val(arr)?);
            }
            None => {
                info_s.push_str(k);
                info_s.push_str("=.");
            }
        }
    }
    Ok((
        end_pos,
        Some(crate::io::vcf_meta::format_raw_meta_triple(
            &qual_s, &filter_s, &info_s,
        )),
    ))
}

fn push_bcf_int_vec(vals: &[Option<i32>], out: &mut Vec<u8>) {
    if vals.is_empty() {
        out.push(BCF_TYPE_INT8);
        return;
    }
    let all_i8 = vals.iter().all(|v| match v {
        None => true,
        Some(n) => (-120..=127).contains(n),
    });
    if all_i8 {
        push_bcf_type_len(BCF_TYPE_INT8, vals.len(), out);
        for v in vals {
            out.push(v.map_or(0x80u8, |n| n as i8 as u8));
        }
        return;
    }
    let all_i16 = vals.iter().all(|v| match v {
        None => true,
        Some(n) => (-32760..=32767).contains(n),
    });
    if all_i16 {
        push_bcf_type_len(BCF_TYPE_INT16, vals.len(), out);
        for v in vals {
            let enc = v.map_or(i16::MIN, |n| n as i16);
            out.extend_from_slice(&enc.to_le_bytes());
        }
        return;
    }
    push_bcf_type_len(3, vals.len(), out); // BCF_TYPE_INT32
    for v in vals {
        let enc = v.unwrap_or(i32::MIN);
        out.extend_from_slice(&enc.to_le_bytes());
    }
}

fn encode_extra_info_fields(
    extra_info: &str,
    dict: &BcfExtraDict,
    out: &mut Vec<u8>,
) -> u16 {
    let mut count = 0u16;
    let mut int_vals: Vec<Option<i32>> = Vec::new();
    let mut flt_vals: Vec<Option<f32>> = Vec::new();
    for (k, val_opt) in crate::io::vcf_meta::iter_info_entries(extra_info) {
        let Some(&(idx, ty)) = dict.info_map.get(k) else {
            continue;
        };
        match ty {
            VcfInfoType::Flag => {
                push_bcf_int_scalar(idx, out);
                out.push(0x00);
                count += 1;
            }
            VcfInfoType::String | VcfInfoType::Character => {
                push_bcf_int_scalar(idx, out);
                match val_opt {
                    None | Some(".") | Some("") => out.push(BCF_TYPE_CHAR),
                    Some(s) => push_bcf_str(s.as_bytes(), out),
                }
                count += 1;
            }
            VcfInfoType::Integer => {
                int_vals.clear();
                let mut ok = true;
                if let Some(s) = val_opt {
                    for tok in s.split(',') {
                        if tok.is_empty() || tok == "." {
                            int_vals.push(None);
                        } else if let Ok(n) = tok.parse::<i32>() {
                            int_vals.push(Some(n));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    ok = false;
                }
                if ok && !int_vals.is_empty() {
                    push_bcf_int_scalar(idx, out);
                    push_bcf_int_vec(&int_vals, out);
                    count += 1;
                }
            }
            VcfInfoType::Float => {
                flt_vals.clear();
                let mut ok = true;
                if let Some(s) = val_opt {
                    for tok in s.split(',') {
                        if tok.is_empty() || tok == "." {
                            flt_vals.push(None);
                        } else if let Ok(f) = tok.parse::<f32>() {
                            flt_vals.push(f.is_finite().then_some(f));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                } else {
                    ok = false;
                }
                if ok && !flt_vals.is_empty() {
                    push_bcf_int_scalar(idx, out);
                    push_bcf_type_len(BCF_TYPE_FLOAT, flt_vals.len(), out);
                    for v in &flt_vals {
                        match v {
                            Some(f) => out.extend_from_slice(&f.to_le_bytes()),
                            None => out.extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes()),
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    count
}

#[inline]
fn push_bcf_type_len(type_code: u8, len: usize, out: &mut Vec<u8>) {
    if len < 15 {
        out.push(((len as u8) << 4) | (type_code & 0x0f));
    } else {
        out.push(0xf0 | (type_code & 0x0f));
        if len <= i8::MAX as usize {
            out.push(0x11);
            out.push(len as u8);
        } else if len <= i16::MAX as usize {
            out.push(0x12);
            out.extend_from_slice(&(len as i16).to_le_bytes());
        } else {
            out.push(0x13);
            out.extend_from_slice(&(len as i32).to_le_bytes());
        }
    }
}

#[inline]
fn push_bcf_key(idx: u8, out: &mut Vec<u8>) {
    out.push(0x11);
    out.push(idx);
}

#[inline]
fn push_bcf_str(bytes: &[u8], out: &mut Vec<u8>) {
    push_bcf_type_len(BCF_TYPE_CHAR, bytes.len(), out);
    out.extend_from_slice(bytes);
}

#[inline]
fn push_bcf_int_scalar(val: i32, out: &mut Vec<u8>) {
    if (-120..=127).contains(&val) {
        out.push(0x11);
        out.push(val as i8 as u8);
    } else if (-32760..=32767).contains(&val) {
        out.push(0x12);
        out.extend_from_slice(&(val as i16).to_le_bytes());
    } else {
        out.push(0x13);
        out.extend_from_slice(&val.to_le_bytes());
    }
}

#[inline]
fn encode_bcf_diploid_gt_int8_scalar_range(
    haps: &[u8],
    dst: &mut [u8],
    s_start: usize,
    s_end: usize,
) {
    for s in s_start..s_end {
        let i = s << 1;
        let a1 = haps[i];
        let a2 = haps[i + 1];
        if a1 == u8::MAX || a2 == u8::MAX {
            dst[i] = 0;
            dst[i + 1] = 0;
        } else {
            dst[i] = (a1 << 1) + 3;
            dst[i + 1] = (a2 << 1) + 3;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn encode_bcf_diploid_gt_int8_avx512(haps: &[u8], dst: &mut [u8], n_samples: usize) {
    use std::arch::x86_64::*;
    let max_al_v = _mm512_set1_epi8(61);
    let three_v = _mm512_set1_epi8(3);
    let total_bytes = 2 * n_samples;
    let mut i = 0usize;
    while i + 64 <= total_bytes {
        let v = unsafe { _mm512_loadu_si512(haps.as_ptr().add(i) as *const __m512i) };
        if _mm512_cmpgt_epu8_mask(v, max_al_v) == 0 {
            let enc = _mm512_add_epi8(_mm512_add_epi8(v, v), three_v);
            unsafe { _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut __m512i, enc) };
        } else {
            let s0 = i >> 1;
            encode_bcf_diploid_gt_int8_scalar_range(haps, dst, s0, s0 + 32);
        }
        i += 64;
    }
    encode_bcf_diploid_gt_int8_scalar_range(haps, dst, i >> 1, n_samples);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_bcf_diploid_gt_int8_avx2(haps: &[u8], dst: &mut [u8], n_samples: usize) {
    use std::arch::x86_64::*;
    let max_al_v = _mm256_set1_epi8(61);
    let three_v = _mm256_set1_epi8(3);
    let total_bytes = 2 * n_samples;
    let mut i = 0usize;
    while i + 32 <= total_bytes {
        let v = unsafe { _mm256_loadu_si256(haps.as_ptr().add(i) as *const __m256i) };
        let over = _mm256_subs_epu8(v, max_al_v);
        if _mm256_testz_si256(over, over) != 0 {
            let enc = _mm256_add_epi8(_mm256_add_epi8(v, v), three_v);
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, enc) };
        } else {
            let s0 = i >> 1;
            encode_bcf_diploid_gt_int8_scalar_range(haps, dst, s0, s0 + 16);
        }
        i += 32;
    }
    encode_bcf_diploid_gt_int8_scalar_range(haps, dst, i >> 1, n_samples);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn encode_bcf_diploid_gt_int8_neon(haps: &[u8], dst: &mut [u8], n_samples: usize) {
    use std::arch::aarch64::*;
    let three_v = vdupq_n_u8(3);
    let total_bytes = 2 * n_samples;
    let mut i = 0usize;
    while i + 32 <= total_bytes {
        let v0 = unsafe { vld1q_u8(haps.as_ptr().add(i)) };
        let v1 = unsafe { vld1q_u8(haps.as_ptr().add(i + 16)) };
        if vmaxvq_u8(vorrq_u8(v0, v1)) <= 61 {
            let e0 = vaddq_u8(vaddq_u8(v0, v0), three_v);
            let e1 = vaddq_u8(vaddq_u8(v1, v1), three_v);
            unsafe {
                vst1q_u8(dst.as_mut_ptr().add(i), e0);
                vst1q_u8(dst.as_mut_ptr().add(i + 16), e1);
            }
        } else {
            let s0 = i >> 1;
            encode_bcf_diploid_gt_int8_scalar_range(haps, dst, s0, s0 + 16);
        }
        i += 32;
    }
    encode_bcf_diploid_gt_int8_scalar_range(haps, dst, i >> 1, n_samples);
}

#[inline]
fn encode_bcf_diploid_gt_int8(haps: &[u8], n_samples: usize, out: &mut Vec<u8>) {
    let base = out.len();
    out.resize(base + 2 * n_samples, 0);
    let dst = &mut out[base..];
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            // SAFETY: runtime AVX-512 feature checks + exact slice lengths verified above.
            unsafe { encode_bcf_diploid_gt_int8_avx512(haps, dst, n_samples) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 feature check + exact slice lengths verified above.
            unsafe { encode_bcf_diploid_gt_int8_avx2(haps, dst, n_samples) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and slice lengths verified above.
        unsafe { encode_bcf_diploid_gt_int8_neon(haps, dst, n_samples) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    encode_bcf_diploid_gt_int8_scalar_range(haps, dst, 0, n_samples);
}

/// Thread-local reusable buffers for fused binary BCF encoding + BGZF compression.
pub struct BcfWorkerBufs {
    shared_buf: Vec<u8>,
    extra_info_buf: Vec<u8>,
    filter_ids_buf: Vec<Option<i32>>,
    indiv_buf: Vec<u8>,
    ds_hdr_buf: Vec<u8>,
    stage: Vec<u8>,
    comp: BgzfCompressor,
}

impl BcfWorkerBufs {
    fn new(level: BgzfLevel, n_samples: usize) -> Self {
        Self {
            shared_buf: Vec::with_capacity(256),
            extra_info_buf: Vec::new(),
            filter_ids_buf: Vec::new(),
            indiv_buf: Vec::with_capacity(n_samples.saturating_mul(2).saturating_add(32)),
            ds_hdr_buf: Vec::with_capacity(16),
            stage: Vec::with_capacity(BGZF_MAX_BLOCK_SIZE),
            comp: new_bgzf_compressor(level),
        }
    }
}

/// Shareable binary BCF encoder used by worker threads in the fused pipeline.
#[derive(Clone)]
pub struct BcfFusedEncoder {
    samples: Arc<SampleTable>,
    n_header_contigs: usize,
    dict: BcfHeaderDict,
    extra_dict: Option<Arc<BcfExtraDict>>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    level: BgzfLevel,
}

impl BcfFusedEncoder {
    /// Allocates reusable BCF formatting and BGZF staging buffers sized for one worker thread.
    pub fn new_worker_bufs(&self) -> BcfWorkerBufs {
        BcfWorkerBufs::new(self.level, self.samples.len())
    }

    #[inline]
    pub fn passes_raw_qc(&self, has_alt: bool, dr2: f32, af: &[f32]) -> bool {
        passes_site_qc(dr2, self.min_dr2, has_alt, af, self.min_maf)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shared_header(
        &self,
        meta: &RawSiteMeta<'_>,
        has_alt: bool,
        emit_ds: bool,
        n_fmt: usize,
        shared_buf: &mut Vec<u8>,
        extra_info_buf: &mut Vec<u8>,
        filter_ids_buf: &mut Vec<Option<i32>>,
    ) -> Result<()> {
        if (meta.chrom_idx as usize) >= self.n_header_contigs {
            bail!(
                "chromosome '{}' (idx={}) missing from BCF header contigs ({})",
                meta.chrom,
                meta.chrom_idx,
                self.n_header_contigs
            );
        }
        let n_samples = self.samples.len();
        if n_samples >= (1 << 24) {
            bail!("BCF supports at most 16,777,215 samples, got {n_samples}");
        }
        let n_alt = meta.n_alleles.saturating_sub(1);
        let default_pass = self.write_ds && (emit_ds || (!has_alt && meta.imputed));

        let (qual_bits, raw_flt, extra_n_info) = match (meta.raw_meta, self.extra_dict.as_deref()) {
            (Some(raw), Some(ed)) => {
                let (q, f, extra_s) = crate::io::vcf_meta::split_raw_meta_triple(raw);
                let qb = if q != "." {
                    q.parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite())
                        .map_or(BCF_MISSING_FLOAT_BITS, f32::to_bits)
                } else {
                    BCF_MISSING_FLOAT_BITS
                };
                extra_info_buf.clear();
                let n_ex = if !extra_s.is_empty() && extra_s != "." {
                    encode_extra_info_fields(extra_s, ed, extra_info_buf)
                } else {
                    0
                };
                (qb, Some(f), n_ex)
            }
            _ => (BCF_MISSING_FLOAT_BITS, None, 0),
        };

        let mut n_info = extra_n_info;
        if meta.end_pos >= 0 {
            n_info += 1;
        }
        if self.write_ds && has_alt && emit_ds {
            n_info += 2; // DR2 + AF
        }
        if meta.imputed {
            n_info += 1;
        }

        let rid = i32::from(meta.chrom_idx);
        let pos0 = meta.pos.saturating_sub(1) as i32;
        let rlen = site_rlen(meta.pos, meta.end_pos, meta.ref_allele.len()) as i32;
        let n_allele_out = if has_alt { meta.n_alleles } else { 1 };
        let n_fmt_sample = ((n_fmt as u32) << 24) | (n_samples as u32);

        shared_buf.clear();
        shared_buf.extend_from_slice(&rid.to_le_bytes());
        shared_buf.extend_from_slice(&pos0.to_le_bytes());
        shared_buf.extend_from_slice(&rlen.to_le_bytes());
        shared_buf.extend_from_slice(&qual_bits.to_le_bytes());
        shared_buf.extend_from_slice(&n_info.to_le_bytes());
        shared_buf.extend_from_slice(&(u16::try_from(n_allele_out)?).to_le_bytes());
        shared_buf.extend_from_slice(&n_fmt_sample.to_le_bytes());

        // ID
        if meta.id.is_empty() || meta.id == "." {
            shared_buf.push(BCF_TYPE_CHAR); // len 0
        } else {
            push_bcf_str(meta.id.as_bytes(), shared_buf);
        }
        // REF + ALT(s)
        push_bcf_str(meta.ref_allele.as_bytes(), shared_buf);
        if has_alt {
            for alt in meta.alt_raw.split(',') {
                push_bcf_str(alt.as_bytes(), shared_buf);
            }
        }
        // FILTER
        match (raw_flt, self.extra_dict.as_deref()) {
            (Some(f), Some(ed)) if f != "." => {
                filter_ids_buf.clear();
                for tok in f.split(';') {
                    if !tok.is_empty()
                        && let Some(&idx) = ed.filter_idx.get(tok)
                    {
                        filter_ids_buf.push(Some(idx));
                    }
                }
                if filter_ids_buf.is_empty() {
                    if default_pass {
                        push_bcf_key(self.dict.idx_pass, shared_buf);
                    } else {
                        shared_buf.push(0x00);
                    }
                } else {
                    push_bcf_int_vec(filter_ids_buf, shared_buf);
                }
            }
            _ => {
                if default_pass {
                    push_bcf_key(self.dict.idx_pass, shared_buf);
                } else {
                    shared_buf.push(0x00);
                }
            }
        }
        // INFO
        if self.write_ds && has_alt && emit_ds {
            push_bcf_key(self.dict.idx_dr2, shared_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, shared_buf);
            for a in 0..n_alt {
                let d = meta.allele_dr2.get(a).copied().unwrap_or(meta.dr2);
                shared_buf.extend_from_slice(&d.clamp(0.0, 1.0).to_le_bytes());
            }
            push_bcf_key(self.dict.idx_af, shared_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, shared_buf);
            for a in 0..n_alt {
                let af = meta.af.get(a).copied().unwrap_or(0.0);
                shared_buf.extend_from_slice(&af.max(0.0).to_le_bytes());
            }
        }
        if meta.end_pos >= 0 {
            push_bcf_key(self.dict.idx_end, shared_buf);
            push_bcf_int_scalar(meta.end_pos, shared_buf);
        }
        if meta.imputed {
            push_bcf_key(self.dict.idx_imp, shared_buf);
            shared_buf.push(0x00);
        }
        if extra_n_info > 0 {
            shared_buf.extend_from_slice(extra_info_buf);
        }
        Ok(())
    }

    fn encode_gt_into(&self, hap_alleles: &[u8], n_alleles: usize, out: &mut Vec<u8>) -> Result<()> {
        let n_samples = self.samples.len();
        if hap_alleles.len() != 2 * n_samples {
            bail!(
                "BCF expected {} hap alleles, got {}",
                2 * n_samples,
                hap_alleles.len()
            );
        }
        push_bcf_key(self.dict.idx_gt, out);

        if self.samples.is_all_diploid() {
            if n_alleles <= 62 {
                push_bcf_type_len(BCF_TYPE_INT8, 2, out);
                encode_bcf_diploid_gt_int8(hap_alleles, n_samples, out);
            } else {
                push_bcf_type_len(BCF_TYPE_INT16, 2, out);
                for s in 0..n_samples {
                    let a1 = hap_alleles[2 * s];
                    let a2 = hap_alleles[2 * s + 1];
                    if a1 == u8::MAX || a2 == u8::MAX {
                        out.extend_from_slice(&0i16.to_le_bytes());
                        out.extend_from_slice(&0i16.to_le_bytes());
                    } else {
                        let e1 = ((i16::from(a1) + 1) << 1) | 1;
                        let e2 = ((i16::from(a2) + 1) << 1) | 1;
                        out.extend_from_slice(&e1.to_le_bytes());
                        out.extend_from_slice(&e2.to_le_bytes());
                    }
                }
            }
            return Ok(());
        }

        let any_diploid = (0..n_samples).any(|s| self.samples.is_diploid(s));
        let max_ploidy = if any_diploid { 2 } else { 1 };
        if n_alleles <= 62 {
            push_bcf_type_len(BCF_TYPE_INT8, max_ploidy, out);
            for s in 0..n_samples {
                let a1 = hap_alleles[2 * s];
                if self.samples.is_diploid(s) {
                    let a2 = hap_alleles[2 * s + 1];
                    if a1 == u8::MAX || a2 == u8::MAX {
                        out.push(0);
                        out.push(0);
                    } else {
                        out.push((a1 << 1) + 3);
                        out.push((a2 << 1) + 3);
                    }
                } else {
                    out.push(if a1 == u8::MAX { 0 } else { (a1 << 1) + 3 });
                    if max_ploidy == 2 {
                        out.push(BCF_INT8_VECTOR_END);
                    }
                }
            }
        } else {
            push_bcf_type_len(BCF_TYPE_INT16, max_ploidy, out);
            for s in 0..n_samples {
                let a1 = hap_alleles[2 * s];
                if self.samples.is_diploid(s) {
                    let a2 = hap_alleles[2 * s + 1];
                    if a1 == u8::MAX || a2 == u8::MAX {
                        out.extend_from_slice(&0i16.to_le_bytes());
                        out.extend_from_slice(&0i16.to_le_bytes());
                    } else {
                        out.extend_from_slice(&(((i16::from(a1) + 1) << 1) | 1).to_le_bytes());
                        out.extend_from_slice(&(((i16::from(a2) + 1) << 1) | 1).to_le_bytes());
                    }
                } else {
                    let e1 = if a1 == u8::MAX {
                        0i16
                    } else {
                        ((i16::from(a1) + 1) << 1) | 1
                    };
                    out.extend_from_slice(&e1.to_le_bytes());
                    if max_ploidy == 2 {
                        out.extend_from_slice(&(-32767i16).to_le_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    /// Encodes and BGZF-compresses a raw emitted site from flat worker slabs.
    pub fn encode_raw_site(
        &self,
        meta: &RawSiteMeta<'_>,
        hap_alleles: &[u8],
        dosages: Option<&[f32]>,
        bufs: &mut BcfWorkerBufs,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u64, SiteIndexRecord)>> {
        let has_alt = meta.n_alleles > 1 && meta.alt_raw != ".";
        if !self.passes_raw_qc(has_alt, meta.dr2, meta.af) {
            return Ok(None);
        }
        let n_samples = self.samples.len();
        let n_alt = meta.n_alleles.saturating_sub(1);
        let ds_slice = dosages.filter(|_| self.write_ds && has_alt);
        let n_fmt = 1 + usize::from(ds_slice.is_some());

        self.encode_shared_header(
            meta,
            has_alt,
            ds_slice.is_some(),
            n_fmt,
            &mut bufs.shared_buf,
            &mut bufs.extra_info_buf,
            &mut bufs.filter_ids_buf,
        )?;
        bufs.indiv_buf.clear();
        self.encode_gt_into(hap_alleles, meta.n_alleles, &mut bufs.indiv_buf)?;

        let idx_rec = SiteIndexRecord {
            chrom_idx: meta.chrom_idx,
            pos: meta.pos,
            rlen: site_rlen(meta.pos, meta.end_pos, meta.ref_allele.len()),
            rel_coffset: out.len() as u64,
            uoffset: bufs.stage.len() as u16,
        };

        let l_shared = u32::try_from(bufs.shared_buf.len())?;
        let mut l_indiv = bufs.indiv_buf.len();

        #[cfg(target_endian = "little")]
        if let Some(ds) = ds_slice {
            if ds.len() != n_samples * n_alt {
                bail!(
                    "BCF DS len mismatch at {}:{}: expected {}, got {}",
                    meta.chrom,
                    meta.pos,
                    n_samples * n_alt,
                    ds.len()
                );
            }
            bufs.ds_hdr_buf.clear();
            push_bcf_key(self.dict.idx_ds, &mut bufs.ds_hdr_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.ds_hdr_buf);
            let ds_byte_len = std::mem::size_of_val(ds);
            l_indiv += bufs.ds_hdr_buf.len() + ds_byte_len;
            let bytes = emit_bcf_record_slices(
                l_shared,
                l_indiv,
                &[
                    &bufs.shared_buf,
                    &bufs.indiv_buf,
                    &bufs.ds_hdr_buf,
                    crate::io::f32_as_le_bytes(ds),
                ],
                &mut bufs.stage,
                &mut bufs.comp,
                out,
            )?;
            return Ok(Some((bytes, idx_rec)));
        }

        if let Some(ds) = ds_slice {
            if ds.len() != n_samples * n_alt {
                bail!(
                    "BCF DS len mismatch at {}:{}: expected {}, got {}",
                    meta.chrom,
                    meta.pos,
                    n_samples * n_alt,
                    ds.len()
                );
            }
            push_bcf_key(self.dict.idx_ds, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            push_f32_le_slice(&mut bufs.indiv_buf, ds);
            l_indiv = bufs.indiv_buf.len();
        }

        let bytes = emit_bcf_record_slices(
            l_shared,
            l_indiv,
            &[&bufs.shared_buf, &bufs.indiv_buf],
            &mut bufs.stage,
            &mut bufs.comp,
            out,
        )?;
        Ok(Some((bytes, idx_rec)))
    }

    /// Encodes and BGZF-compresses a general `ImputedSiteSummary` (supporting `DS`, `AP1`, `AP2`, `GP`, and mixed ploidy).
    pub fn encode_site_summary(
        &self,
        site: &ImputedSiteSummary,
        bufs: &mut BcfWorkerBufs,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u64, SiteIndexRecord)>> {
        self.encode_site_summary_with_chrom(site, site.chrom_idx, bufs, out)
    }

    /// Variant of [`Self::encode_site_summary`] overriding `site.chrom_idx` without cloning `site`.
    pub fn encode_site_summary_with_chrom(
        &self,
        site: &ImputedSiteSummary,
        chrom_idx: u16,
        bufs: &mut BcfWorkerBufs,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u64, SiteIndexRecord)>> {
        let has_alt = !site.alt_alleles.is_empty();
        if !self.passes_raw_qc(has_alt, site.dr2, &site.af) {
            return Ok(None);
        }
        let alt_joined = if has_alt {
            site.alt_alleles.join(",")
        } else {
            ".".to_owned()
        };
        let n_al = 1 + site.alt_alleles.len();
        let n_alt = site.alt_alleles.len();
        let n_samples = self.samples.len();

        let has_dosage_payload = site.dosages.is_some() || site.hap_allele_probs.is_some();
        let emit_ds = self.write_ds && has_dosage_payload && has_alt;
        let emit_ap = emit_ds && self.write_ap && site.hap_allele_probs.is_some();
        let emit_gp = emit_ds
            && self.write_gp
            && (site.genotype_probs.is_some() || site.hap_allele_probs.is_some());
        let n_fmt = 1 + usize::from(emit_ds) + 2 * usize::from(emit_ap) + usize::from(emit_gp);

        let meta = RawSiteMeta {
            chrom_idx,
            chrom: &site.chrom,
            pos: site.pos,
            end_pos: site.end_pos,
            id: &site.id,
            ref_allele: &site.ref_allele,
            alt_raw: &alt_joined,
            n_alleles: n_al,
            af: &site.af,
            dr2: site.dr2,
            allele_dr2: &site.allele_dr2,
            imputed: site.imputed,
            raw_meta: site.raw_meta.as_deref(),
        };
        self.encode_shared_header(
            &meta,
            has_alt,
            emit_ds,
            n_fmt,
            &mut bufs.shared_buf,
            &mut bufs.extra_info_buf,
            &mut bufs.filter_ids_buf,
        )?;
        bufs.indiv_buf.clear();
        self.encode_gt_into(&site.hap_alleles, n_al, &mut bufs.indiv_buf)?;

        if emit_ds {
            push_bcf_key(self.dict.idx_ds, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            if let Some(ref ap) = site.hap_allele_probs {
                for s in 0..n_samples {
                    let h1 = s << 1;
                    let h2 = h1 | 1;
                    let is_dip = self.samples.is_diploid(s);
                    let is_miss = site.hap_alleles[h1] == u8::MAX
                        || (is_dip && site.hap_alleles[h2] == u8::MAX);
                    if is_miss {
                        for _ in 0..n_alt {
                            bufs.indiv_buf
                                .extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
                        }
                        continue;
                    }
                    for al in 1..n_al {
                        let d = if is_dip {
                            ap[h1 * n_al + al] + ap[h2 * n_al + al]
                        } else {
                            ap[h1 * n_al + al]
                        };
                        let bits = if d.is_finite() {
                            d.to_bits()
                        } else {
                            BCF_MISSING_FLOAT_BITS
                        };
                        bufs.indiv_buf.extend_from_slice(&bits.to_le_bytes());
                    }
                }
            } else if let Some(ref ds) = site.dosages {
                push_f32_le_slice(&mut bufs.indiv_buf, ds);
            }
        }

        if emit_ap && let Some(ref ap) = site.hap_allele_probs {
            push_bcf_key(self.dict.idx_ap1, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            for s in 0..n_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                let is_dip = self.samples.is_diploid(s);
                let is_miss = site.hap_alleles[h1] == u8::MAX
                    || (is_dip && site.hap_alleles[h2] == u8::MAX);
                if is_miss {
                    for _ in 0..n_alt {
                        bufs.indiv_buf
                            .extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
                    }
                    continue;
                }
                for al in 1..n_al {
                    let v = ap[h1 * n_al + al];
                    let bits = if v.is_finite() {
                        v.to_bits()
                    } else {
                        BCF_MISSING_FLOAT_BITS
                    };
                    bufs.indiv_buf.extend_from_slice(&bits.to_le_bytes());
                }
            }
            push_bcf_key(self.dict.idx_ap2, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            for s in 0..n_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if self.samples.is_diploid(s)
                    && site.hap_alleles[h1] != u8::MAX
                    && site.hap_alleles[h2] != u8::MAX
                {
                    for al in 1..n_al {
                        let v = ap[h2 * n_al + al];
                        let bits = if v.is_finite() {
                            v.to_bits()
                        } else {
                            BCF_MISSING_FLOAT_BITS
                        };
                        bufs.indiv_buf.extend_from_slice(&bits.to_le_bytes());
                    }
                } else {
                    for _ in 0..n_alt {
                        bufs.indiv_buf
                            .extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
                    }
                }
            }
        }

        if emit_gp {
            let n_gt = (n_al * (n_al + 1)) >> 1;
            push_bcf_key(self.dict.idx_gp, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_gt, &mut bufs.indiv_buf);
            for s in 0..n_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if !self.samples.is_diploid(s)
                    || site.hap_alleles[h1] == u8::MAX
                    || site.hap_alleles[h2] == u8::MAX
                {
                    for _ in 0..n_gt {
                        bufs.indiv_buf
                            .extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
                    }
                    continue;
                }
                if let Some(ref gp) = site.genotype_probs {
                    let base = s * n_gt;
                    for &v in &gp[base..base + n_gt] {
                        let bits = if v.is_finite() {
                            v.to_bits()
                        } else {
                            BCF_MISSING_FLOAT_BITS
                        };
                        bufs.indiv_buf.extend_from_slice(&bits.to_le_bytes());
                    }
                } else if let Some(ref ap) = site.hap_allele_probs {
                    for i2 in 0..n_al {
                        for i1 in 0..=i2 {
                            let mut p = ap[h1 * n_al + i1] * ap[h2 * n_al + i2];
                            if i1 != i2 {
                                p += ap[h1 * n_al + i2] * ap[h2 * n_al + i1];
                            }
                            let bits = if p.is_finite() {
                                p.to_bits()
                            } else {
                                BCF_MISSING_FLOAT_BITS
                            };
                            bufs.indiv_buf.extend_from_slice(&bits.to_le_bytes());
                        }
                    }
                }
            }
        }

        let idx_rec = SiteIndexRecord {
            chrom_idx,
            pos: site.pos,
            rlen: site_rlen(site.pos, site.end_pos, site.ref_allele.len()),
            rel_coffset: out.len() as u64,
            uoffset: bufs.stage.len() as u16,
        };
        let l_shared = u32::try_from(bufs.shared_buf.len())?;
        let bytes = emit_bcf_record_slices(
            l_shared,
            bufs.indiv_buf.len(),
            &[&bufs.shared_buf, &bufs.indiv_buf],
            &mut bufs.stage,
            &mut bufs.comp,
            out,
        )?;
        Ok(Some((bytes, idx_rec)))
    }

    /// Flushes any partial trailing BGZF block from `bufs.stage` into `out`.
    pub fn finish_chunk(&self, bufs: &mut BcfWorkerBufs, out: &mut Vec<u8>) -> Result<()> {
        flush_stage_as_bgzf(&mut bufs.stage, &mut bufs.comp, out)
    }
}

fn emit_bcf_record_slices(
    l_shared: u32,
    l_indiv: usize,
    slices: &[&[u8]],
    stage: &mut Vec<u8>,
    comp: &mut BgzfCompressor,
    out: &mut Vec<u8>,
) -> Result<u64> {
    let l_indiv_u32 = u32::try_from(l_indiv)?;
    let mut prefix = [0u8; 8];
    prefix[..4].copy_from_slice(&l_shared.to_le_bytes());
    prefix[4..8].copy_from_slice(&l_indiv_u32.to_le_bytes());
    append_slice_as_bgzf(&prefix, stage, comp, out)?;
    for s in slices {
        append_slice_as_bgzf(s, stage, comp, out)?;
    }
    Ok(8 + u64::from(l_shared) + u64::from(l_indiv_u32))
}

/// Streaming BGZF-compressed binary BCF v2.2 writer with optional on-the-fly `.csi` indexing.
pub struct BcfImputedWriter {
    sink: Option<IndexedStreamSink>,
    out_path: PathBuf,
    samples: Option<Arc<SampleTable>>,
    chrom_ids: ChromIds,
    dict: BcfHeaderDict,
    header_meta: Option<Arc<VcfHeaderMeta>>,
    extra_dict: Option<Arc<BcfExtraDict>>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    n_threads: usize,
    bgzf_level: u8,
    write_index: bool,
    io_opts: IoOptions,
    source: String,
    single_bufs: BcfWorkerBufs,
    single_out: Vec<u8>,
    single_recs: Vec<SiteIndexRecord>,
    single_uncomp: u64,
    written_sites: usize,
    skipped_qc: usize,
    finished: bool,
}

impl BcfImputedWriter {
    /// Opens a `.bcf` output writer at `out_path`.
    pub fn new(out_path: &Path) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::with_options(out_path, true, false, false, 0.0, 0.0, n_threads)
    }

    /// Creates a `BcfImputedWriter` with explicit formatting, QC, and thread options.
    pub fn with_options(
        out_path: &Path,
        write_ds: bool,
        write_ap: bool,
        write_gp: bool,
        min_dr2: f32,
        min_maf: f32,
        n_threads: usize,
    ) -> Self {
        let dict = BcfHeaderDict::new(write_ds, write_ap, write_gp);
        let level = bgzf_level(4);
        Self {
            sink: None,
            out_path: out_path.to_path_buf(),
            samples: None,
            chrom_ids: ChromIds::new(),
            dict,
            header_meta: None,
            extra_dict: None,
            write_ds,
            write_ap,
            write_gp,
            min_dr2,
            min_maf,
            n_threads: n_threads.max(1),
            bgzf_level: 4,
            write_index: true,
            io_opts: IoOptions::default(),
            source: "beaglers".to_owned(),
            single_bufs: BcfWorkerBufs::new(level, 0),
            single_out: Vec::new(),
            single_recs: Vec::new(),
            single_uncomp: 0,
            written_sites: 0,
            skipped_qc: 0,
            finished: false,
        }
    }

    /// Configures BGZF compression level (`1..=9`, defaults to `4`).
    pub fn with_bgzf_level(mut self, level: u8) -> Self {
        self.bgzf_level = level;
        self
    }

    /// Configures on-the-fly `.bcf.csi` index generation (`write_index = true` by default).
    pub fn with_indexing(mut self, write_index: bool) -> Self {
        self.write_index = write_index;
        self
    }

    /// Configures Lustre-aware buffer sizing and Linux `O_DIRECT` / macOS `F_NOCACHE` I/O.
    pub fn with_io_options(mut self, io_opts: IoOptions) -> Self {
        self.io_opts = io_opts;
        self
    }

    /// Configures propagated `##FILTER` / `##INFO` header definitions (`--keep-info`).
    pub fn with_header_meta(mut self, header_meta: Option<Arc<VcfHeaderMeta>>) -> Self {
        self.header_meta = header_meta;
        self
    }

    pub fn written_sites(&self) -> usize {
        self.written_sites
    }

    pub fn skipped_qc(&self) -> usize {
        self.skipped_qc
    }

    fn resolve_site_chrom_idx(&self, site: &ImputedSiteSummary) -> Result<u16> {
        let n_hdr = self.chrom_ids.len();
        if let Some(idx) = self.chrom_ids.get(&site.chrom) {
            return Ok(idx);
        }
        if (site.chrom_idx as usize) < n_hdr && self.chrom_ids.id(site.chrom_idx) == site.chrom {
            return Ok(site.chrom_idx);
        }
        bail!(
            "chromosome '{}' was not declared in BCF header ({} contigs); add ##contig headers or genetic map",
            site.chrom,
            n_hdr
        )
    }

    #[inline]
    fn make_fused_encoder(&self) -> Result<BcfFusedEncoder> {
        let samples = self
            .samples
            .as_ref()
            .context("BcfImputedWriter::write_header must be called before encoding")?
            .clone();
        let sink = self
            .sink
            .as_ref()
            .context("BcfImputedWriter::write_header must be called before encoding")?;
        Ok(BcfFusedEncoder {
            samples,
            n_header_contigs: self.chrom_ids.len(),
            dict: self.dict,
            extra_dict: self.extra_dict.clone(),
            write_ds: self.write_ds,
            write_ap: self.write_ap,
            write_gp: self.write_gp,
            min_dr2: self.min_dr2,
            min_maf: self.min_maf,
            level: sink.compression_level(),
        })
    }

    fn flush_single_pending(&mut self) -> Result<()> {
        if self.single_bufs.stage.is_empty()
            && self.single_out.is_empty()
            && self.single_recs.is_empty()
        {
            return Ok(());
        }
        let encoder = self.make_fused_encoder()?;
        encoder.finish_chunk(&mut self.single_bufs, &mut self.single_out)?;
        let uncomp = std::mem::take(&mut self.single_uncomp);
        if uncomp > 0 {
            profiler::add_uncompressed_bytes_out(uncomp);
        }
        let chunk = std::mem::take(&mut self.single_out);
        let recs = std::mem::take(&mut self.single_recs);
        self.sink
            .as_mut()
            .unwrap()
            .send_preencoded_chunk(chunk, &recs)?;
        Ok(())
    }
}

impl ImputedWriter for BcfImputedWriter {
    fn write_header(&mut self, samples: &SampleTable, chrom_ids: &ChromIds) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if samples.len() >= (1 << 24) {
            bail!(
                "BCF format supports at most 16,777,215 samples, got {}",
                samples.len()
            );
        }
        if let Some(parent) = self.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let index_cfg = self
            .write_index
            .then_some((IndexFormat::BcfCsi, chrom_ids.len()));
        let mut sink = IndexedStreamSink::create(
            &self.out_path,
            self.io_opts,
            true,
            self.bgzf_level,
            index_cfg,
            chrom_ids.clone(),
        )?;

        let mut text = String::with_capacity(1024 + chrom_ids.len() * 48 + samples.len() * 12);
        text.push_str("##fileformat=VCFv4.2\n");
        text.push_str(&format!("##source=\"{}\"\n", self.source));
        text.push_str(&format!(
            "##FILTER=<ID=PASS,Description=\"All filters passed\",IDX={}>\n",
            self.dict.idx_pass
        ));
        for cidx in 0..chrom_ids.len() {
            text.push_str(&format!(
                "##contig=<ID={},IDX={cidx}>\n",
                chrom_ids.id(cidx as u16)
            ));
        }
        text.push_str(&format!(
            "##INFO=<ID=END,Number=1,Type=Integer,Description=\"End position of the variant described in this record\",IDX={}>\n",
            self.dict.idx_end
        ));
        text.push_str(&format!(
            "##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed marker\",IDX={}>\n",
            self.dict.idx_imp
        ));
        if self.write_ds {
            text.push_str(&format!(
                "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Estimated ALT Allele Frequencies\",IDX={}>\n",
                self.dict.idx_af
            ));
            text.push_str(&format!(
                "##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Dosage R-Squared\",IDX={}>\n",
                self.dict.idx_dr2
            ));
        }
        text.push_str(&format!(
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\",IDX={}>\n",
            self.dict.idx_gt
        ));
        if self.write_ds {
            text.push_str(&format!(
                "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"estimated ALT dose [P(RA) + 2*P(AA)]\",IDX={}>\n",
                self.dict.idx_ds
            ));
        }
        if self.write_ap {
            text.push_str(&format!(
                "##FORMAT=<ID=AP1,Number=A,Type=Float,Description=\"estimated ALT dose on first haplotype\",IDX={}>\n",
                self.dict.idx_ap1
            ));
            text.push_str(&format!(
                "##FORMAT=<ID=AP2,Number=A,Type=Float,Description=\"estimated ALT dose on second haplotype\",IDX={}>\n",
                self.dict.idx_ap2
            ));
        }
        if self.write_gp {
            text.push_str(&format!(
                "##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Estimated Genotype Probability\",IDX={}>\n",
                self.dict.idx_gp
            ));
        }
        if let Some(ref hm) = self.header_meta {
            let extra = BcfExtraDict::build(self.dict, hm);
            text.push_str(&extra.header_lines);
            self.extra_dict = Some(Arc::new(extra));
        } else {
            self.extra_dict = None;
        }
        text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for id in samples.ids() {
            text.push('\t');
            text.push_str(id);
        }
        text.push('\n');
        text.push('\0');

        let text_bytes = text.as_bytes();
        let l_text = u32::try_from(text_bytes.len()).context("BCF header exceeds u32")?;
        let mut hdr = Vec::with_capacity(9 + text_bytes.len());
        hdr.extend_from_slice(b"BCF\x02\x02");
        hdr.extend_from_slice(&l_text.to_le_bytes());
        hdr.extend_from_slice(text_bytes);

        profiler::add_uncompressed_bytes_out(hdr.len() as u64);
        sink.write_header_bytes(&hdr)?;
        let level = sink.compression_level();
        self.sink = Some(sink);
        self.samples = Some(Arc::new(samples.clone()));
        self.chrom_ids = chrom_ids.clone();
        self.single_bufs = BcfWorkerBufs::new(level, samples.len());
        Ok(())
    }

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()> {
        let _prof = profiler::guard_output_write();
        let encoder = self.make_fused_encoder()?;
        let chrom_idx = self.resolve_site_chrom_idx(site)?;

        let Some((uncomp, rec)) = encoder.encode_site_summary_with_chrom(
            site,
            chrom_idx,
            &mut self.single_bufs,
            &mut self.single_out,
        )?
        else {
            self.skipped_qc += 1;
            return Ok(());
        };
        self.single_recs.push(rec);
        self.single_uncomp += uncomp;
        self.written_sites += 1;
        if self.single_out.len() >= 256 * 1024 {
            self.flush_single_pending()?;
        }
        Ok(())
    }

    fn write_sites_batch(&mut self, sites: &[ImputedSiteSummary]) -> Result<()> {
        let _prof = profiler::guard_output_write();
        self.flush_single_pending()?;
        if sites.is_empty() {
            return Ok(());
        }
        let encoder = self.make_fused_encoder()?;
        let resolved: Vec<(usize, u16)> = sites
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let has_alt = !s.alt_alleles.is_empty();
                if encoder.passes_raw_qc(has_alt, s.dr2, &s.af) {
                    Some((i, s))
                } else {
                    None
                }
            })
            .map(|(i, s)| Ok((i, self.resolve_site_chrom_idx(s)?)))
            .collect::<Result<Vec<_>>>()?;

        self.skipped_qc += sites.len() - resolved.len();
        if resolved.is_empty() {
            return Ok(());
        }

        let n_samples = self.samples.as_ref().map_or(1, |s| s.len().max(1));
        let per_sample_bytes = 2
            + usize::from(self.write_ds) * 4
            + usize::from(self.write_ap) * 8
            + usize::from(self.write_gp) * 12;
        let est_bytes_per_site = (n_samples * per_sample_bytes).max(64);
        let chunk_len = if resolved.len() <= 1 || self.n_threads <= 1 {
            resolved.len().max(1)
        } else {
            (262_144 / est_bytes_per_site).clamp(1, 64)
        };

        type EncodedBcfChunks = Vec<(u64, Vec<u8>, Vec<BatchSiteIndex>)>;
        let parts: Result<EncodedBcfChunks> = {
            let _fmt_prof = profiler::guard_vcf_fmt_bgzf();
            resolved
                .par_chunks(chunk_len)
                .map_init(
                    || encoder.new_worker_bufs(),
                    |bufs, slice| {
                        let mut uncomp = 0u64;
                        let mut out = Vec::with_capacity(slice.len() * 64 + 65_536);
                        let mut recs = Vec::with_capacity(slice.len());
                        for &(site_idx, cidx) in slice {
                            if let Some((u, idx_rec)) = encoder.encode_site_summary_with_chrom(
                                &sites[site_idx],
                                cidx,
                                bufs,
                                &mut out,
                            )? {
                                uncomp += u;
                                recs.push(BatchSiteIndex {
                                    chrom_idx: idx_rec.chrom_idx,
                                    chrom_name: None,
                                    pos: idx_rec.pos,
                                    rlen: idx_rec.rlen,
                                    rel_coffset: idx_rec.rel_coffset,
                                    uoffset: idx_rec.uoffset,
                                });
                            }
                        }
                        encoder.finish_chunk(bufs, &mut out)?;
                        Ok((uncomp, out, recs))
                    },
                )
                .collect()
        };

        let mut total_uncomp = 0u64;
        let mut chunks = Vec::new();
        for (u, buf, recs) in parts? {
            total_uncomp += u;
            if !buf.is_empty() || !recs.is_empty() {
                chunks.push((buf, recs));
            }
        }
        profiler::add_uncompressed_bytes_out(total_uncomp);
        self.sink
            .as_mut()
            .unwrap()
            .send_parallel_chunks_indexed(chunks)?;
        self.written_sites += resolved.len();
        Ok(())
    }

    fn fused_encoder(&self) -> Option<FusedEncoder> {
        self.make_fused_encoder().ok().map(FusedEncoder::Bcf)
    }

    fn write_preencoded_chunk(&mut self, chunk: crate::io::PreencodedChunk) -> Result<()> {
        self.flush_single_pending()?;
        self.skipped_qc += chunk.skipped_qc;
        self.written_sites += chunk.written_sites;
        if chunk.uncomp_bytes > 0 {
            profiler::add_uncompressed_bytes_out(chunk.uncomp_bytes);
        }
        let sink = self
            .sink
            .as_mut()
            .context("BcfImputedWriter::write_header must be called before writing chunks")?;
        sink.send_preencoded_chunk(chunk.primary, &chunk.index_records)
    }

    fn finish(&mut self) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if self.finished {
            return Ok(());
        }
        self.flush_single_pending()?;
        if let Some(sink) = self.sink.take() {
            let _ = sink.finish()?;
        }
        self.finished = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noodles_vcf::header::record::value::Map;
    use noodles_vcf::header::record::value::map::{Contig, Format, Info};
    use noodles_vcf::variant::io::Write as VcfWrite;
    use noodles_vcf::variant::record::samples::keys::key;
    use noodles_vcf::variant::record_buf::samples::sample::Value as BufSampleValue;
    use noodles_vcf::variant::record_buf::samples::sample::value::genotype::Allele as BufAllele;
    use noodles_vcf::variant::record_buf::{RecordBuf, Samples as BufSamples};
    use tempfile::tempdir;

    fn write_synthetic_bcf(path: &Path, header: &vcf::Header, records: &[RecordBuf]) {
        let f = File::create(path).unwrap();
        let mut writer = bcf::io::Writer::new(f);
        writer.write_header(header).unwrap();
        for rec in records {
            writer.write_variant_record(header, rec).unwrap();
        }
        writer.try_finish().unwrap();
    }

    #[test]
    fn bcf_roundtrip_target_ref_and_gl() {
        let dir = tempdir().unwrap();

        // 1. Target + Ref BCF (phased, unphased, missing, multiallelic)
        let gt_header = vcf::Header::builder()
            .add_contig("22", Map::<Contig>::new())
            .add_format(key::GENOTYPE, Map::<Format>::from(key::GENOTYPE))
            .add_info("END", Map::<Info>::from("END"))
            .add_sample_name("S0")
            .add_sample_name("S1")
            .add_sample_name("S2")
            .build();

        let gt_keys = vec![key::GENOTYPE.to_owned()].into_iter().collect();
        let rec1 = RecordBuf::builder()
            .set_reference_sequence_name("22")
            .set_variant_start("100".parse().unwrap())
            .set_ids(["rs1"].into_iter().map(str::to_owned).collect())
            .set_reference_bases("A")
            .set_alternate_bases(["G"].into_iter().map(str::to_owned).collect())
            .set_samples(BufSamples::new(
                gt_keys,
                vec![
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(Some(0), Phasing::Phased),
                            BufAllele::new(Some(1), Phasing::Phased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(Some(1), Phasing::Unphased),
                            BufAllele::new(Some(1), Phasing::Unphased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(None, Phasing::Unphased),
                            BufAllele::new(None, Phasing::Unphased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                ],
            ))
            .build();

        let targ_bcf = dir.path().join("targ.bcf");
        write_synthetic_bcf(&targ_bcf, &gt_header, &[rec1]);

        let mut targ_reader = BcfTargetReader::open(&targ_bcf).unwrap();
        let tgt = targ_reader.read_all().unwrap();
        assert_eq!(tgt.n_markers(), 1);
        assert_eq!(tgt.n_samples(), 3);
        assert_eq!(tgt.allele(0, 0), 0);
        assert_eq!(tgt.allele(0, 1), 1);
        assert!(tgt.is_phased(0, 0));
        assert_eq!(tgt.allele(0, 2), 1);
        assert_eq!(tgt.allele(0, 3), 1);
        assert!(!tgt.is_phased(0, 1));
        assert_eq!(tgt.allele(0, 4), -1);
        assert_eq!(tgt.allele(0, 5), -1);

        // 2. Reference BCF (all phased, non-missing, 3 alleles)
        let ref_keys = vec![key::GENOTYPE.to_owned()].into_iter().collect();
        let ref_rec = RecordBuf::builder()
            .set_reference_sequence_name("22")
            .set_variant_start("200".parse().unwrap())
            .set_ids(["rs2"].into_iter().map(str::to_owned).collect())
            .set_reference_bases("C")
            .set_alternate_bases(
                ["T", "G"]
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
            )
            .set_samples(BufSamples::new(
                ref_keys,
                vec![
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(Some(0), Phasing::Phased),
                            BufAllele::new(Some(0), Phasing::Phased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(Some(1), Phasing::Phased),
                            BufAllele::new(Some(2), Phasing::Phased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                    vec![Some(BufSampleValue::Genotype(
                        [
                            BufAllele::new(Some(0), Phasing::Phased),
                            BufAllele::new(Some(1), Phasing::Phased),
                        ]
                        .into_iter()
                        .collect(),
                    ))],
                ],
            ))
            .build();
        let ref_bcf = dir.path().join("ref.bcf");
        write_synthetic_bcf(&ref_bcf, &gt_header, &[ref_rec]);
        let mut ref_reader = BcfRefReader::open(&ref_bcf).unwrap();
        let ref_panel = ref_reader.read_all().unwrap();
        assert_eq!(ref_panel.n_markers(), 1);
        assert_eq!(ref_panel.n_samples(), 3);
        assert_eq!(ref_panel.allele(0, 0), 0);
        assert_eq!(ref_panel.allele(0, 2), 1);
        assert_eq!(ref_panel.allele(0, 3), 2);
        assert_eq!(ref_panel.allele(0, 5), 1);

        // 3. GL/PL BCF
        let gl_header = vcf::Header::builder()
            .add_contig("22", Map::<Contig>::new())
            .add_format(key::GENOTYPE, Map::<Format>::from(key::GENOTYPE))
            .add_format(
                key::ROUNDED_GENOTYPE_LIKELIHOODS,
                Map::<Format>::from(key::ROUNDED_GENOTYPE_LIKELIHOODS),
            )
            .add_format(
                key::GENOTYPE_LIKELIHOODS,
                Map::<Format>::from(key::GENOTYPE_LIKELIHOODS),
            )
            .add_sample_name("S0")
            .add_sample_name("S1")
            .build();

        let pl_keys = vec![
            key::GENOTYPE.to_owned(),
            key::ROUNDED_GENOTYPE_LIKELIHOODS.to_owned(),
        ]
        .into_iter()
        .collect();
        let pl_rec = RecordBuf::builder()
            .set_reference_sequence_name("22")
            .set_variant_start("300".parse().unwrap())
            .set_ids(["rs3"].into_iter().map(str::to_owned).collect())
            .set_reference_bases("G")
            .set_alternate_bases(["A"].into_iter().map(str::to_owned).collect())
            .set_samples(BufSamples::new(
                pl_keys,
                vec![
                    vec![
                        Some(BufSampleValue::Genotype(
                            [
                                BufAllele::new(Some(0), Phasing::Unphased),
                                BufAllele::new(Some(1), Phasing::Unphased),
                            ]
                            .into_iter()
                            .collect(),
                        )),
                        Some(BufSampleValue::Array(
                            noodles_vcf::variant::record_buf::samples::sample::value::Array::Integer(
                                vec![Some(30), Some(0), Some(40)],
                            ),
                        )),
                    ],
                    vec![
                        Some(BufSampleValue::Genotype(
                            [
                                BufAllele::new(Some(0), Phasing::Unphased),
                                BufAllele::new(Some(0), Phasing::Unphased),
                            ]
                            .into_iter()
                            .collect(),
                        )),
                        Some(BufSampleValue::Array(
                            noodles_vcf::variant::record_buf::samples::sample::value::Array::Integer(
                                vec![Some(0), Some(20), Some(50)],
                            ),
                        )),
                    ],
                ],
            ))
            .build();
        let gl_bcf = dir.path().join("gl.bcf");
        write_synthetic_bcf(&gl_bcf, &gl_header, &[pl_rec]);

        let mut gl_reader = BcfGlReader::open_gl(&gl_bcf, 5000.0).unwrap();
        let gl_mat = gl_reader.read_all().unwrap();
        assert_eq!(gl_mat.n_markers(), 1);
        assert_eq!(gl_mat.n_samples(), 2);
        // S0 het PL=(30,0,40) -> gl(0,1) == 1.0, gl(0,0) < 0.01
        assert!((gl_mat.gl(0, 0, 0, 1) - 1.0).abs() < 1e-4);
        assert!(gl_mat.gl(0, 0, 0, 0) < 0.01);
        // S1 hom-ref PL=(0,20,50) -> gl(0,0) == 1.0
        assert!((gl_mat.gl(0, 1, 0, 0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn bcf_writer_roundtrips_gt_ds_ap_gp_monomorphic_and_simd_gt() {
        let dir = tempdir().unwrap();
        let out_bcf = dir.path().join("out.bcf");
        let n_samples = 73usize; // > 64 samples to exercise SIMD 32-sample loop + tail
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("chr1").unwrap();
        let c1 = chrom_ids.get_or_insert("chr2").unwrap();

        let mut h1 = vec![0u8; 2 * n_samples];
        let mut ds1 = vec![0.0_f32; n_samples];
        for s in 0..n_samples {
            if s == 67 {
                h1[2 * s] = u8::MAX;
                h1[2 * s + 1] = u8::MAX;
            } else if s % 5 == 0 {
                h1[2 * s] = 0;
                h1[2 * s + 1] = 1;
                ds1[s] = 1.02;
            } else if s % 11 == 0 {
                h1[2 * s] = 1;
                h1[2 * s + 1] = 1;
                ds1[s] = 1.98;
            }
        }
        let s1 = ImputedSiteSummary {
            chrom_idx: c0,
            chrom: "chr1".into(),
            pos: 100,
            end_pos: -1,
            id: "rs1".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.2],
            dr2: 0.92,
            allele_dr2: vec![0.92],
            imputed: true,
            hap_alleles: h1.clone(),
            dosages: Some(ds1.clone()),
            hap_allele_probs: None,
            genotype_probs: None,
            raw_meta: None,
        };
        let s2 = ImputedSiteSummary {
            chrom_idx: c1,
            chrom: "chr2".into(),
            pos: 500,
            end_pos: 510,
            id: ".".into(),
            ref_allele: "C".into(),
            alt_alleles: vec![], // monomorphic
            af: vec![],
            dr2: 1.0,
            allele_dr2: vec![],
            imputed: false,
            hap_alleles: vec![0u8; 2 * n_samples],
            dosages: None,
            hap_allele_probs: None,
            genotype_probs: None,
            raw_meta: None,
        };

        let mut writer = BcfImputedWriter::with_options(&out_bcf, true, false, false, 0.0, 0.0, 2);
        writer.write_header(&samples, &chrom_ids).unwrap();
        writer.write_sites_batch(&[s1.clone(), s2.clone()]).unwrap();
        writer.finish().unwrap();

        assert!(out_bcf.exists());
        assert!(dir.path().join("out.bcf.csi").exists());

        let mut reader = BcfTargetReader::open(&out_bcf).unwrap();
        let rec1 = TargetRecordIter::next_record(&mut reader).unwrap().unwrap();
        assert_eq!(rec1.marker.pos, 100);
        assert_eq!(rec1.marker.id, "rs1");
        for s in 0..n_samples {
            if s == 67 {
                assert_eq!(rec1.row.allele(2 * s), -1);
                assert_eq!(rec1.row.allele(2 * s + 1), -1);
            } else {
                assert_eq!(rec1.row.allele(2 * s), h1[2 * s] as i16);
                assert_eq!(rec1.row.allele(2 * s + 1), h1[2 * s + 1] as i16);
                assert!(rec1.row.is_phased(s));
            }
        }
        let rec2 = TargetRecordIter::next_record(&mut reader).unwrap().unwrap();
        assert_eq!(rec2.marker.pos, 500);
        assert_eq!(rec2.marker.end_pos, 510);
        assert_eq!(rec2.marker.alt_raw(), ".");
    }

    #[test]
    fn bcf_writer_write_site_buffers_multi_record_bgzf_blocks() {
        let dir = tempdir().unwrap();
        let out_bcf = dir.path().join("buffered.bcf");
        let n_samples = 16usize;
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("22").unwrap();

        let n_sites = 500usize;
        let mut writer = BcfImputedWriter::with_options(&out_bcf, true, false, false, 0.0, 0.0, 2);
        writer.write_header(&samples, &chrom_ids).unwrap();
        for m in 0..n_sites {
            let mut haps = vec![0u8; 2 * n_samples];
            let mut ds = vec![0.0f32; n_samples];
            for s in 0..n_samples {
                if (s + m) % 3 == 0 {
                    haps[2 * s] = 0;
                    haps[2 * s + 1] = 1;
                    ds[s] = 1.0;
                }
            }
            let site = ImputedSiteSummary {
                chrom_idx: c0,
                chrom: "22".into(),
                pos: ((m + 1) * 100) as u32,
                end_pos: -1,
                id: format!("rs{m}"),
                ref_allele: "A".into(),
                alt_alleles: vec!["G".into()],
                af: vec![0.15],
                dr2: 0.95,
                allele_dr2: vec![0.95],
                imputed: true,
                hap_alleles: haps,
                dosages: Some(ds),
                hap_allele_probs: None,
                genotype_probs: None,
                raw_meta: None,
            };
            writer.write_site(&site).unwrap();
        }
        writer.finish().unwrap();

        let bcf_bytes = std::fs::read(&out_bcf).unwrap();
        assert!(dir.path().join("buffered.bcf.csi").exists());
        // Count BGZF blocks: must be packed far below 500 separate per-site blocks.
        let mut n_blocks = 0usize;
        let mut pos = 0usize;
        while pos + 18 <= bcf_bytes.len() {
            assert_eq!(&bcf_bytes[pos..pos + 4], &[0x1f, 0x8b, 0x08, 0x04]);
            let xlen = u16::from_le_bytes([bcf_bytes[pos + 10], bcf_bytes[pos + 11]]) as usize;
            let bsize =
                u16::from_le_bytes([bcf_bytes[pos + 12 + xlen - 2], bcf_bytes[pos + 12 + xlen - 1]])
                    as usize
                    + 1;
            n_blocks += 1;
            pos += bsize;
        }
        assert_eq!(pos, bcf_bytes.len());
        assert!(
            n_blocks < 50,
            "expected multi-record BGZF packing across {n_sites} write_site calls, got {n_blocks} blocks"
        );

        let mut reader = BcfTargetReader::open(&out_bcf).unwrap();
        let mut read_count = 0usize;
        while let Some(rec) = TargetRecordIter::next_record(&mut reader).unwrap() {
            assert_eq!(rec.marker.pos, ((read_count + 1) * 100) as u32);
            read_count += 1;
        }
        assert_eq!(read_count, n_sites);
    }
}
