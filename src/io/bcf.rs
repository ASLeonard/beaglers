//! Binary BCF input readers (`TargetGT`, `RefPanel`, `GlMatrix` / `gtgl=`)
//! powered by `noodles-bcf`.

use crate::io::bgzip::{
    BGZF_MAX_BLOCK_SIZE, append_slice_as_bgzf, flush_stage_as_bgzf,
};
use crate::io::bref3::find_overlap_start_pos;
use crate::io::index::{BatchSiteIndex, IndexFormat, IndexedStreamSink, SiteIndexRecord};
use crate::io::vcf::{RawSiteMeta, site_rlen};
use crate::io::{
    DirectBufReader, ExcludeFilters, FusedEncoder, GlMarkerRecord, GlRecordIter, GlReader,
    ImputedSiteSummary, ImputedWriter, IoOptions, MarkerMeta, RefMarkerRecord, RefRecordIter,
    RefReader, SharedChromIds, TargetReader, TargetRecord, TargetRecordIter, build_gl_matrix,
    build_ref_panel, build_target_gt, intern_chrom, new_shared_chrom_ids,
};
use anyhow::{Context, Result, bail};
use crate::core::gl::quantize_likelihoods;
use crate::core::{
    ChromIds, GeneticMap, GlMatrix, Pedigree, RefPanel, RefRecord, SampleTable, TargetGT,
    n_genotypes, profiler,
};
use libdeflater::{CompressionLvl, Compressor};
use noodles_bcf as bcf;
use noodles_bgzf as bgzf;
use noodles_vcf as vcf;
use noodles_vcf::variant::record::info::field::Value as InfoValue;
use noodles_vcf::variant::record::samples::Series as _;
use noodles_vcf::variant::record::samples::series::Value as SampleValue;
use noodles_vcf::variant::record::samples::series::value::Array as SampleArray;
use noodles_vcf::variant::record::samples::series::value::genotype::Phasing;
use noodles_vcf::variant::record::{AlternateBases as _, Ids as _};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const SEQ_COMPRESS_FREQ_THRESHOLD: f64 = 0.995;

/// Returns `true` if `path` has a `.bcf` extension or starts with raw `BCF` magic bytes.
pub fn is_bcf_path(path: &Path) -> bool {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bcf"))
    {
        return true;
    }
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 3];
        if f.read_exact(&mut magic).is_ok() {
            if &magic == b"BCF" {
                return true;
            }
            if magic[0] == 0x1f && magic[1] == 0x8b {
                // Check decompressed first 3 bytes inside BGZF stream
                if f.seek(SeekFrom::Start(0)).is_ok() {
                    let mut bgzf = bgzf::io::Reader::new(f);
                    let mut inner = [0u8; 3];
                    if bgzf.read_exact(&mut inner).is_ok() && &inner == b"BCF" {
                        return true;
                    }
                }
            }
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

        let mut included_sample_mask = vec![false; unfiltered_n_samples];
        let mut filtered_ids = Vec::with_capacity(unfiltered_n_samples);
        let mut included_orig_indices = Vec::with_capacity(unfiltered_n_samples);

        for (i, id) in header.sample_names().iter().enumerate() {
            if filters.accept_sample(id) {
                included_sample_mask[i] = true;
                included_orig_indices.push(i);
                filtered_ids.push(id.clone());
            }
        }
        if filtered_ids.is_empty() {
            bail!("all samples in BCF file were excluded: {}", path.display());
        }
        let all_samples_included = filtered_ids.len() == unfiltered_n_samples;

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
        Ok(Self {
            reader,
            header,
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

            let end_pos = match self.record_buf.info().get(&self.header, "END") {
                Some(res) => match res? {
                    Some(InfoValue::Integer(end_val)) => end_val,
                    _ => -1,
                },
                None => -1,
            };
            let meta = if end_pos >= 0 {
                Some(format!(".\t.\tEND={end_pos}"))
            } else {
                None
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
    let mut raw_diploid = Vec::with_capacity(unfiltered_n_samples);
    for val_res in gt_series.iter(header) {
        let is_dip = match val_res? {
            Some(SampleValue::Genotype(gt)) => {
                let mut count = 0usize;
                for item in gt.iter() {
                    let _ = item?;
                    count += 1;
                }
                count != 1
            }
            _ => true,
        };
        raw_diploid.push(is_dip);
    }
    if raw_diploid.len() != unfiltered_n_samples {
        return Ok(vec![true; included_orig_indices.len()]);
    }
    Ok(included_orig_indices
        .iter()
        .map(|&idx| raw_diploid[idx])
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
            bail!("diploid sample has haploid BCF genotype");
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
    window_overlap: Vec<TargetRecord>,
    window_next: Option<TargetRecord>,
    window_started: bool,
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
        let stream = BcfStream::open(path, chrom_ids, filters, true, io_opts)?;
        let pedigree = match ped_path {
            Some(p) => {
                let ped_file = File::open(p)
                    .with_context(|| format!("failed to open pedigree file: {}", p.display()))?;
                Some(Pedigree::from_reader(
                    &stream.samples,
                    BufReader::new(ped_file),
                )?)
            }
            None => None,
        };
        Ok(Self {
            stream,
            pedigree,
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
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

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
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

impl TargetReader for BcfTargetReader {
    fn samples(&self) -> &SampleTable {
        &self.stream.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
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
        let tgt = build_target_gt(&recs, Arc::clone(&self.stream.samples))?;
        Ok(Some(tgt))
    }
}

/// Binary `.bcf` reader for phased, non-missing reference panels (`RefPanel`).
pub struct BcfRefReader {
    stream: BcfStream,
    hap_scratch: Vec<u8>,
    window_overlap: Vec<RefMarkerRecord>,
    window_next: Option<RefMarkerRecord>,
    window_started: bool,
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
        let n_haps = stream.samples.len() * 2;
        Ok(Self {
            stream,
            hap_scratch: Vec::with_capacity(n_haps),
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
        })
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
}

impl RefRecordIter for BcfRefReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn next_record(&mut self) -> Result<Option<RefMarkerRecord>> {
        let Some(marker) = self.stream.next_accepted_record()? else {
            return Ok(None);
        };
        let samples = self.stream.record_buf.samples()?;
        let gt_series = samples
            .select(&self.stream.header, "GT")
            .ok_or_else(|| {
                anyhow::anyhow!("reference BCF record at pos {} lacks GT field", marker.pos)
            })??;

        let n_out = self.stream.samples.len();
        let n_haps = n_out * 2;
        let n_alleles = marker.n_alleles as usize;
        self.hap_scratch.clear();
        let mut counts = vec![0usize; n_alleles];

        let mut out_s = 0usize;
        for (orig_s, val_res) in gt_series.iter(&self.stream.header).enumerate() {
            let val_opt = val_res?;
            if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                continue;
            }
            let is_dip = self.stream.samples.is_diploid(out_s);
            let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
            if !is_p || a1 < 0 || a2 < 0 {
                bail!(
                    "reference BCF record at pos {} contains unphased or missing genotype for sample {}",
                    marker.pos,
                    self.stream.samples.id(out_s)
                );
            }
            let u1 = a1 as u8;
            let u2 = a2 as u8;
            self.hap_scratch.push(u1);
            self.hap_scratch.push(u2);
            counts[u1 as usize] += 1;
            counts[u2 as usize] += 1;
            out_s += 1;
        }
        if out_s != n_out {
            bail!(
                "reference BCF GT sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }

        let mut major_allele = 0usize;
        for a in 1..n_alleles {
            if counts[a] > counts[major_allele] {
                major_allele = a;
            }
        }
        let major_cnt = counts[major_allele];
        let use_allele_coded =
            (major_cnt as f64) > (n_haps as f64) * SEQ_COMPRESS_FREQ_THRESHOLD - 1.0;

        let record = if use_allele_coded {
            let mut minor_haps: Vec<Vec<u32>> = (0..n_alleles)
                .map(|a| {
                    if a == major_allele {
                        Vec::new()
                    } else {
                        Vec::with_capacity(counts[a])
                    }
                })
                .collect();
            for (h, &al) in self.hap_scratch.iter().enumerate() {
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
            RefRecord::dense_from_alleles(marker.n_alleles, &self.hap_scratch)
        };

        Ok(Some(RefMarkerRecord { marker, record }))
    }
}

impl RefReader for BcfRefReader {
    fn samples(&self) -> &SampleTable {
        &self.stream.samples
    }

    fn read_next_window(
        &mut self,
        gen_map: &GeneticMap,
        window_cm: f32,
        window_markers: usize,
        overlap_cm: f32,
    ) -> Result<Option<RefPanel>> {
        if !self.window_started {
            self.window_started = true;
            self.window_next = RefRecordIter::next_record(self)?;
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
            self.window_next = RefRecordIter::next_record(self)?;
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
        let panel = build_ref_panel(&recs, Arc::clone(&self.stream.samples))?;
        Ok(Some(panel))
    }
}

/// Binary `.bcf` reader for genotype likelihoods (`GL`/`PL` and `gtgl=` mode).
pub struct BcfGlReader {
    stream: BcfStream,
    pedigree: Option<Pedigree>,
    use_gt: bool,
    use_gl: bool,
    maxlr: f32,
    likes_scratch: Vec<f64>,
    window_overlap: Vec<GlMarkerRecord>,
    window_next: Option<GlMarkerRecord>,
    window_started: bool,
}

impl BcfGlReader {
    /// Opens a `GL`/`PL` `.bcf` file (`gl=` mode).
    pub fn open_gl(path: &Path, maxlr: f32) -> Result<Self> {
        Self::open_with(
            path,
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
            None,
            false,
            true,
            maxlr,
        )
    }

    /// Opens a `gtgl=` `.bcf` file (`use_gt = true`, `use_gl = true`).
    pub fn open_gtgl(path: &Path, maxlr: f32) -> Result<Self> {
        Self::open_with(
            path,
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
            None,
            true,
            true,
            maxlr,
        )
    }

    /// Opens a GL/PL/`gtgl=` `.bcf` file with full options.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        use_gt: bool,
        use_gl: bool,
        maxlr: f32,
    ) -> Result<Self> {
        Self::open_with_io(
            path,
            chrom_ids,
            filters,
            ped_path,
            use_gt,
            use_gl,
            maxlr,
            IoOptions::default(),
        )
    }

    /// Opens a GL/PL/`gtgl=` `.bcf` file with explicit `IoOptions` (supporting `O_DIRECT`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        use_gt: bool,
        use_gl: bool,
        maxlr: f32,
        io_opts: IoOptions,
    ) -> Result<Self> {
        if !use_gt && !use_gl {
            bail!("BcfGlReader requires at least one of use_gt or use_gl");
        }
        let stream = BcfStream::open(path, chrom_ids, filters, use_gt, io_opts)?;
        let pedigree = match ped_path {
            Some(p) => {
                let ped_file = File::open(p)
                    .with_context(|| format!("failed to open pedigree file: {}", p.display()))?;
                Some(Pedigree::from_reader(
                    &stream.samples,
                    BufReader::new(ped_file),
                )?)
            }
            None => None,
        };
        Ok(Self {
            stream,
            pedigree,
            use_gt,
            use_gl,
            maxlr,
            likes_scratch: Vec::with_capacity(16),
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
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
        build_gl_matrix(&recs, Arc::clone(&self.stream.samples), self.use_gt)
    }
}

impl GlRecordIter for BcfGlReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn has_gt(&self) -> bool {
        self.use_gt
    }

    fn next_record(&mut self) -> Result<Option<GlMarkerRecord>> {
        let Some(marker) = self.stream.next_accepted_record()? else {
            return Ok(None);
        };
        let samples = self.stream.record_buf.samples()?;
        let gt_series = if self.use_gt {
            samples
                .select(&self.stream.header, "GT")
                .transpose()?
        } else {
            None
        };
        let gl_series = if self.use_gl {
            samples
                .select(&self.stream.header, "GL")
                .transpose()?
        } else {
            None
        };
        let pl_series = if self.use_gl && gl_series.is_none() {
            samples
                .select(&self.stream.header, "PL")
                .transpose()?
        } else {
            None
        };

        let store_gt = gt_series.is_some();
        let store_gl = gl_series.is_some() || pl_series.is_some();
        if !store_gt && !store_gl {
            bail!(
                "BCF record at pos {} lacks required GT/GL/PL FORMAT field",
                marker.pos
            );
        }

        let n_out = self.stream.samples.len();
        let n_gt = n_genotypes(marker.n_alleles) as usize;

        let mut pls = if store_gl {
            Some(vec![0u8; n_out * n_gt])
        } else {
            None
        };
        let mut gt_alleles = if self.use_gt {
            Some(vec![(-1i16, -1i16); n_out])
        } else {
            None
        };
        let mut gt_phased = if self.use_gt {
            Some(vec![false; n_out])
        } else {
            None
        };

        if self.likes_scratch.len() < n_gt {
            self.likes_scratch.resize(n_gt, 0.0);
        }

        if let Some(gt_ser) = gt_series {
            let mut out_s = 0usize;
            for (orig_s, val_res) in gt_ser.iter(&self.stream.header).enumerate() {
                let val_opt = val_res?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
                gt_alleles.as_mut().unwrap()[out_s] = (a1, a2);
                gt_phased.as_mut().unwrap()[out_s] = is_p;
                out_s += 1;
            }
        }

        if let Some(gl_ser) = gl_series {
            let pls_vec = pls.as_mut().unwrap();
            let mut out_s = 0usize;
            for (orig_s, val_res) in gl_ser.iter(&self.stream.header).enumerate() {
                let val_opt = val_res?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let dst = &mut pls_vec[out_s * n_gt..(out_s + 1) * n_gt];
                match val_opt {
                    None => dst.fill(0),
                    Some(SampleValue::Array(SampleArray::Float(vals))) => {
                        let mut k = 0usize;
                        for f_res in vals.iter() {
                            let Some(g) = f_res? else {
                                bail!("missing subfield inside BCF GL tuple at pos {}", marker.pos);
                            };
                            if k >= n_gt {
                                bail!("too many BCF GL subfields (expected {n_gt})");
                            }
                            self.likes_scratch[k] = 10.0_f64.powf(g as f64);
                            k += 1;
                        }
                        if k != n_gt {
                            bail!("unexpected number of BCF GL subfields: got {k}, expected {n_gt}");
                        }
                        quantize_likelihoods(&self.likes_scratch[..n_gt], self.maxlr, dst);
                    }
                    Some(_) => bail!("BCF GL field has unexpected non-float-array type"),
                }
                out_s += 1;
            }
        } else if let Some(pl_ser) = pl_series {
            let pls_vec = pls.as_mut().unwrap();
            let mut out_s = 0usize;
            for (orig_s, val_res) in pl_ser.iter(&self.stream.header).enumerate() {
                let val_opt = val_res?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let dst = &mut pls_vec[out_s * n_gt..(out_s + 1) * n_gt];
                match val_opt {
                    None => dst.fill(0),
                    Some(SampleValue::Array(SampleArray::Integer(vals))) => {
                        let mut k = 0usize;
                        for p_res in vals.iter() {
                            let Some(p) = p_res? else {
                                bail!("missing subfield inside BCF PL tuple at pos {}", marker.pos);
                            };
                            if k >= n_gt {
                                bail!("too many BCF PL subfields (expected {n_gt})");
                            }
                            self.likes_scratch[k] = 10.0_f64.powf(-(p as f64) / 10.0);
                            k += 1;
                        }
                        if k != n_gt {
                            bail!("unexpected number of BCF PL subfields: got {k}, expected {n_gt}");
                        }
                        quantize_likelihoods(&self.likes_scratch[..n_gt], self.maxlr, dst);
                    }
                    Some(_) => bail!("BCF PL field has unexpected non-int-array type"),
                }
                out_s += 1;
            }
        }

        Ok(Some(GlMarkerRecord {
            marker,
            pls,
            gt_alleles,
            gt_phased,
        }))
    }
}

impl GlReader for BcfGlReader {
    fn samples(&self) -> &SampleTable {
        &self.stream.samples
    }

    fn pedigree(&self) -> Option<&Pedigree> {
        self.pedigree.as_ref()
    }

    fn read_next_window(
        &mut self,
        max_markers: usize,
        overlap_markers: usize,
    ) -> Result<Option<GlMatrix>> {
        if max_markers == 0 || overlap_markers >= max_markers {
            bail!(
                "invalid GlReader window sizes: max_markers={max_markers}, overlap_markers={overlap_markers}"
            );
        }
        if !self.window_started {
            self.window_started = true;
            self.window_next = GlRecordIter::next_record(self)?;
        }
        if self.window_next.is_none() {
            return Ok(None);
        }

        let mut recs = std::mem::take(&mut self.window_overlap);
        let chrom_idx = if let Some(first) = recs.first() {
            first.marker.chrom_idx
        } else {
            self.window_next.as_ref().unwrap().marker.chrom_idx
        };

        while let Some(ref cur) = self.window_next {
            if recs.len() >= max_markers || cur.marker.chrom_idx != chrom_idx {
                break;
            }
            recs.push(self.window_next.take().unwrap());
            self.window_next = GlRecordIter::next_record(self)?;
        }
        if let Some(last) = recs.last() {
            let last_pos = last.marker.pos;
            while let Some(ref cur) = self.window_next {
                if cur.marker.chrom_idx == chrom_idx && cur.marker.pos == last_pos {
                    recs.push(self.window_next.take().unwrap());
                    self.window_next = GlRecordIter::next_record(self)?;
                } else {
                    break;
                }
            }
        }

        let chrom_end = self
            .window_next
            .as_ref()
            .is_none_or(|n| n.marker.chrom_idx != chrom_idx);
        if !chrom_end && overlap_markers > 0 {
            let keep = overlap_markers.min(recs.len());
            self.window_overlap = recs[recs.len() - keep..].to_vec();
        }
        let mat = build_gl_matrix(&recs, Arc::clone(&self.stream.samples), self.use_gt)?;
        Ok(Some(mat))
    }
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
        let idx_gp = if write_gp { next_idx } else { 0 };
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
        }
    }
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
unsafe fn encode_bcf_diploid_gt_int8_neon(haps: &[u8], dst: &mut [u8], n_samples: usize) {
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
    indiv_buf: Vec<u8>,
    ds_hdr_buf: Vec<u8>,
    stage: Vec<u8>,
    comp: Compressor,
}

impl BcfWorkerBufs {
    fn new(level: CompressionLvl, n_samples: usize) -> Self {
        Self {
            shared_buf: Vec::with_capacity(256),
            indiv_buf: Vec::with_capacity(n_samples.saturating_mul(2).saturating_add(32)),
            ds_hdr_buf: Vec::with_capacity(16),
            stage: Vec::with_capacity(BGZF_MAX_BLOCK_SIZE),
            comp: Compressor::new(level),
        }
    }
}

/// Shareable binary BCF encoder used by worker threads in the fused pipeline.
#[derive(Clone)]
pub struct BcfFusedEncoder {
    samples: Arc<SampleTable>,
    n_header_contigs: usize,
    dict: BcfHeaderDict,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    level: CompressionLvl,
}

impl BcfFusedEncoder {
    /// Allocates reusable BCF formatting and BGZF staging buffers sized for one worker thread.
    pub fn new_worker_bufs(&self) -> BcfWorkerBufs {
        BcfWorkerBufs::new(self.level, self.samples.len())
    }

    #[inline]
    pub fn passes_raw_qc(&self, has_alt: bool, dr2: f32, af: &[f32]) -> bool {
        if dr2 < self.min_dr2 {
            return false;
        }
        if self.min_maf > 0.0 {
            if !has_alt {
                return false;
            }
            let max_maf = af
                .iter()
                .map(|&f| f.min(1.0 - f))
                .fold(0.0f32, f32::max);
            if max_maf < self.min_maf {
                return false;
            }
        }
        true
    }

    fn encode_shared_header(
        &self,
        meta: &RawSiteMeta<'_>,
        has_alt: bool,
        emit_ds: bool,
        n_fmt: usize,
        shared_buf: &mut Vec<u8>,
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
        let has_dosage_payload = emit_ds || (self.write_ds && !has_alt && meta.imputed);

        let mut n_info = 0u16;
        if meta.end_pos >= 0 {
            n_info += 1;
        }
        if self.write_ds && has_alt && emit_ds {
            n_info += 2; // DR2 + AF
        }
        if meta.imputed {
            n_info += 1;
        }
        let _ = has_dosage_payload;

        let rid = i32::from(meta.chrom_idx);
        let pos0 = meta.pos.saturating_sub(1) as i32;
        let rlen = site_rlen(meta.pos, meta.end_pos, meta.ref_allele.len()) as i32;
        let n_allele_out = if has_alt { meta.n_alleles } else { 1 };
        let n_fmt_sample = ((n_fmt as u32) << 24) | (n_samples as u32);

        shared_buf.clear();
        shared_buf.extend_from_slice(&rid.to_le_bytes());
        shared_buf.extend_from_slice(&pos0.to_le_bytes());
        shared_buf.extend_from_slice(&rlen.to_le_bytes());
        shared_buf.extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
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
        if self.write_ds && (emit_ds || (!has_alt && meta.imputed)) {
            push_bcf_key(self.dict.idx_pass, shared_buf);
        } else {
            shared_buf.push(0x00);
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

        self.encode_shared_header(meta, has_alt, ds_slice.is_some(), n_fmt, &mut bufs.shared_buf)?;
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
            let l_indiv_u32 = u32::try_from(l_indiv)?;
            let mut prefix = [0u8; 8];
            prefix[..4].copy_from_slice(&l_shared.to_le_bytes());
            prefix[4..8].copy_from_slice(&l_indiv_u32.to_le_bytes());

            // SAFETY: little-endian IEEE-754 `f32` matches BCF binary `FLOAT` byte layout.
            let ds_bytes = unsafe {
                std::slice::from_raw_parts(ds.as_ptr() as *const u8, ds_byte_len)
            };
            append_slice_as_bgzf(&prefix, &mut bufs.stage, &mut bufs.comp, out)?;
            append_slice_as_bgzf(&bufs.shared_buf, &mut bufs.stage, &mut bufs.comp, out)?;
            append_slice_as_bgzf(&bufs.indiv_buf, &mut bufs.stage, &mut bufs.comp, out)?;
            append_slice_as_bgzf(&bufs.ds_hdr_buf, &mut bufs.stage, &mut bufs.comp, out)?;
            append_slice_as_bgzf(ds_bytes, &mut bufs.stage, &mut bufs.comp, out)?;
            return Ok(Some((8 + u64::from(l_shared) + u64::from(l_indiv_u32), idx_rec)));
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
            for &v in ds {
                bufs.indiv_buf.extend_from_slice(&v.to_le_bytes());
            }
            l_indiv = bufs.indiv_buf.len();
        }

        let l_indiv_u32 = u32::try_from(l_indiv)?;
        let mut prefix = [0u8; 8];
        prefix[..4].copy_from_slice(&l_shared.to_le_bytes());
        prefix[4..8].copy_from_slice(&l_indiv_u32.to_le_bytes());
        append_slice_as_bgzf(&prefix, &mut bufs.stage, &mut bufs.comp, out)?;
        append_slice_as_bgzf(&bufs.shared_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        append_slice_as_bgzf(&bufs.indiv_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        Ok(Some((8 + u64::from(l_shared) + u64::from(l_indiv_u32), idx_rec)))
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
        };
        self.encode_shared_header(&meta, has_alt, emit_ds, n_fmt, &mut bufs.shared_buf)?;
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
                    for al in 1..n_al {
                        let d = if is_dip {
                            ap[h1 * n_al + al] + ap[h2 * n_al + al]
                        } else {
                            ap[h1 * n_al + al]
                        };
                        bufs.indiv_buf.extend_from_slice(&d.to_le_bytes());
                    }
                }
            } else if let Some(ref ds) = site.dosages {
                for &v in ds {
                    bufs.indiv_buf.extend_from_slice(&v.to_le_bytes());
                }
            }
        }

        if emit_ap && let Some(ref ap) = site.hap_allele_probs {
            push_bcf_key(self.dict.idx_ap1, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            for s in 0..n_samples {
                let h1 = s << 1;
                for al in 1..n_al {
                    bufs.indiv_buf
                        .extend_from_slice(&ap[h1 * n_al + al].to_le_bytes());
                }
            }
            push_bcf_key(self.dict.idx_ap2, &mut bufs.indiv_buf);
            push_bcf_type_len(BCF_TYPE_FLOAT, n_alt, &mut bufs.indiv_buf);
            for s in 0..n_samples {
                let h2 = (s << 1) | 1;
                if self.samples.is_diploid(s) {
                    for al in 1..n_al {
                        bufs.indiv_buf
                            .extend_from_slice(&ap[h2 * n_al + al].to_le_bytes());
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
                if !self.samples.is_diploid(s) {
                    for _ in 0..n_gt {
                        bufs.indiv_buf
                            .extend_from_slice(&BCF_MISSING_FLOAT_BITS.to_le_bytes());
                    }
                    continue;
                }
                if let Some(ref gp) = site.genotype_probs {
                    let base = s * n_gt;
                    for &p in &gp[base..base + n_gt] {
                        bufs.indiv_buf.extend_from_slice(&p.to_le_bytes());
                    }
                } else if let Some(ref ap) = site.hap_allele_probs {
                    let h1 = s << 1;
                    let h2 = h1 | 1;
                    for i2 in 0..n_al {
                        for i1 in 0..=i2 {
                            let mut p = ap[h1 * n_al + i1] * ap[h2 * n_al + i2];
                            if i1 != i2 {
                                p += ap[h1 * n_al + i2] * ap[h2 * n_al + i1];
                            }
                            bufs.indiv_buf.extend_from_slice(&p.to_le_bytes());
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
        let l_indiv = u32::try_from(bufs.indiv_buf.len())?;
        let mut prefix = [0u8; 8];
        prefix[..4].copy_from_slice(&l_shared.to_le_bytes());
        prefix[4..8].copy_from_slice(&l_indiv.to_le_bytes());
        append_slice_as_bgzf(&prefix, &mut bufs.stage, &mut bufs.comp, out)?;
        append_slice_as_bgzf(&bufs.shared_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        append_slice_as_bgzf(&bufs.indiv_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        Ok(Some((8 + u64::from(l_shared) + u64::from(l_indiv), idx_rec)))
    }

    /// Flushes any partial trailing BGZF block from `bufs.stage` into `out`.
    pub fn finish_chunk(&self, bufs: &mut BcfWorkerBufs, out: &mut Vec<u8>) -> Result<()> {
        flush_stage_as_bgzf(&mut bufs.stage, &mut bufs.comp, out)
    }
}

/// Streaming BGZF-compressed binary BCF v2.2 writer with optional on-the-fly `.csi` indexing.
pub struct BcfImputedWriter {
    sink: Option<IndexedStreamSink>,
    out_path: PathBuf,
    samples: Option<Arc<SampleTable>>,
    chrom_ids: ChromIds,
    dict: BcfHeaderDict,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    n_threads: usize,
    bgzf_level: i32,
    write_index: bool,
    io_opts: IoOptions,
    source: String,
    single_bufs: BcfWorkerBufs,
    single_out: Vec<u8>,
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
        let level = CompressionLvl::new(3).unwrap_or_default();
        Self {
            sink: None,
            out_path: out_path.to_path_buf(),
            samples: None,
            chrom_ids: ChromIds::new(),
            dict,
            write_ds,
            write_ap,
            write_gp,
            min_dr2,
            min_maf,
            n_threads: n_threads.max(1),
            bgzf_level: 3,
            write_index: true,
            io_opts: IoOptions::default(),
            source: "beaglers".to_owned(),
            single_bufs: BcfWorkerBufs::new(level, 0),
            single_out: Vec::new(),
            written_sites: 0,
            skipped_qc: 0,
            finished: false,
        }
    }

    /// Configures BGZF compression level (`1..=12`, defaults to `3`).
    pub fn with_bgzf_level(mut self, level: u8) -> Self {
        self.bgzf_level = i32::from(level).clamp(1, 12);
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
            write_ds: self.write_ds,
            write_ap: self.write_ap,
            write_gp: self.write_gp,
            min_dr2: self.min_dr2,
            min_maf: self.min_maf,
            level: sink.compression_level(),
        })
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

        self.single_out.clear();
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
        encoder.finish_chunk(&mut self.single_bufs, &mut self.single_out)?;
        profiler::add_uncompressed_bytes_out(uncomp);
        let chunk = std::mem::take(&mut self.single_out);
        self.sink
            .as_mut()
            .unwrap()
            .send_preencoded_chunk(chunk, &[rec])?;
        self.written_sites += 1;
        Ok(())
    }

    fn write_sites_batch(&mut self, sites: &[ImputedSiteSummary]) -> Result<()> {
        let _prof = profiler::guard_output_write();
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

        let worker_count = if resolved.len() <= 1 || self.n_threads <= 1 {
            1
        } else {
            (self.n_threads * 2).min(resolved.len())
        };
        let chunk_len = resolved.len().div_ceil(worker_count).max(1);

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

        // 3. GL/PL + gtgl= BCF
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

        let mut gtgl_reader = BcfGlReader::open_gtgl(&gl_bcf, 5000.0).unwrap();
        let gtgl_mat = gtgl_reader.read_all().unwrap();
        assert_eq!(gtgl_mat.allele1(0, 0), 0);
        assert_eq!(gtgl_mat.allele2(0, 0), 1);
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
}
