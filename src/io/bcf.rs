//! Binary BCF input readers (`TargetGT`, `RefPanel`, `GlMatrix` / `gtgl=`)
//! powered by `noodles-bcf`.

use crate::io::bref3::find_overlap_start_pos;
use crate::io::{
    DirectBufReader, ExcludeFilters, GlMarkerRecord, GlReader, GlRecordIter, IoOptions, MarkerMeta,
    RefMarkerRecord, RefReader, RefRecordIter, SharedChromIds, TargetReader, TargetRecord,
    TargetRecordIter, build_gl_matrix, build_ref_panel, build_target_gt, intern_chrom,
    new_shared_chrom_ids,
};
use anyhow::{Context, Result, bail};
use crate::core::gl::quantize_likelihoods;
use crate::core::{
    GeneticMap, GlMatrix, Pedigree, RefPanel, RefRecord, SampleTable, TargetGT, n_genotypes,
};
use noodles_bcf as bcf;
use noodles_bgzf as bgzf;
use noodles_vcf as vcf;
use noodles_vcf::variant::record::info::field::Value as InfoValue;
use noodles_vcf::variant::record::samples::Series as _;
use noodles_vcf::variant::record::samples::series::Value as SampleValue;
use noodles_vcf::variant::record::samples::series::value::Array as SampleArray;
use noodles_vcf::variant::record::samples::series::value::genotype::Phasing;
use noodles_vcf::variant::record::{AlternateBases as _, Ids as _};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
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
    Bgzf(bcf::io::Reader<bgzf::io::Reader<DirectBufReader>>),
    Plain(bcf::io::Reader<DirectBufReader>),
}

impl BcfReaderInner {
    fn open(path: &Path, io_opts: IoOptions) -> Result<Self> {
        let mut reader = DirectBufReader::open(path, io_opts)
            .with_context(|| format!("failed to open BCF file: {}", path.display()))?;
        let prefix = reader.fill_buf()?;
        if prefix.len() >= 2 && prefix[0..2] == [0x1f, 0x8b] {
            Ok(Self::Bgzf(bcf::io::Reader::new(reader)))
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
        let mut alleles = Vec::with_capacity(n_out * 2);
        let mut phased = Vec::with_capacity(n_out);

        let mut out_s = 0usize;
        for (orig_s, val_res) in gt_series.iter(&self.stream.header).enumerate() {
            let val_opt = val_res?;
            if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                continue;
            }
            let is_dip = self.stream.samples.is_diploid(out_s);
            let (a1, a2, is_p) = decode_bcf_sample_gt(val_opt, marker.n_alleles, is_dip)?;
            alleles.push(a1);
            alleles.push(a2);
            phased.push(is_p);
            out_s += 1;
        }
        if out_s != n_out {
            bail!(
                "BCF GT sample count mismatch at pos {}: expected {n_out}, got {out_s}",
                marker.pos
            );
        }

        Ok(Some(TargetRecord {
            marker,
            alleles,
            phased,
            packed_bed: None,
        }))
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
}
