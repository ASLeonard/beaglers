//! Zero-copy `&[u8]` VCF / `.vcf.gz` readers (`GT`, `GL`/`PL`, `gtgl=`, `RefPanel`)
//! and parallel `libdeflater` BGZIP imputed VCF writer.

use crate::bgzip::{BGZF_MAX_BLOCK_SIZE, BgzipWriter, open_maybe_gzip_with_io};
use crate::bref3::find_overlap_start_pos;
use crate::{
    DirectBufWriter, ExcludeFilters, GlMarkerRecord, GlRecordIter, GlReader, ImputedSiteSummary,
    ImputedWriter, IoOptions, MarkerMeta, RefMarkerRecord, RefRecordIter, RefReader,
    SharedChromIds, TargetRecord, TargetRecordIter, TargetReader, build_gl_matrix, build_ref_panel,
    build_target_gt, intern_chrom, new_shared_chrom_ids,
};
use anyhow::{Context, Result, bail};
use beaglers_core::gl::quantize_likelihoods;
use beaglers_core::{
    ChromIds, GeneticMap, GlMatrix, Pedigree, RefPanel, RefRecord, SampleTable, TargetGT, profiler,
};
use memchr::memchr;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};

const SEQ_COMPRESS_FREQ_THRESHOLD: f64 = 0.995;

/// Reads a single line (without trailing `\n` or `\r\n`) into `buf`.
/// Returns `Ok(false)` at EOF.
#[inline]
fn read_line_bytes(reader: &mut dyn BufRead, buf: &mut Vec<u8>) -> Result<bool> {
    buf.clear();
    let n = reader.read_until(b'\n', buf)?;
    if n == 0 {
        return Ok(false);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    }
    Ok(true)
}

#[inline]
fn next_tab_slice<'a>(line: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    if *pos > line.len() {
        bail!("unexpected end of VCF line while reading tab fields");
    }
    let rest = &line[*pos..];
    match memchr(b'\t', rest) {
        Some(rel) => {
            let field = &rest[..rel];
            *pos += rel + 1;
            Ok(field)
        }
        None => {
            let field = rest;
            *pos = line.len() + 1;
            Ok(field)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FormatIndices {
    gt: Option<usize>,
    gl: Option<usize>,
    pl: Option<usize>,
}

fn parse_format_indices(fmt: &[u8]) -> Result<FormatIndices> {
    if fmt.is_empty() || fmt == b"." {
        bail!("missing VCF FORMAT field");
    }
    let mut gt = None;
    let mut gl = None;
    let mut pl = None;
    let mut idx = 0usize;
    let mut start = 0usize;
    while start <= fmt.len() {
        let end = match memchr(b':', &fmt[start..]) {
            Some(rel) => start + rel,
            None => fmt.len(),
        };
        let tag = &fmt[start..end];
        if tag.is_empty() {
            bail!("empty subfield in VCF FORMAT: {:?}", std::str::from_utf8(fmt));
        }
        match tag {
            b"GT" => gt = Some(idx),
            b"GL" => gl = Some(idx),
            b"PL" => pl = Some(idx),
            _ => {}
        }
        idx += 1;
        if end == fmt.len() {
            break;
        }
        start = end + 1;
    }
    Ok(FormatIndices { gt, gl, pl })
}

#[inline]
fn extract_colon_subfield(cell: &[u8], target_idx: usize) -> &[u8] {
    let mut cur_idx = 0usize;
    let mut start = 0usize;
    while start <= cell.len() {
        let end = match memchr(b':', &cell[start..]) {
            Some(rel) => start + rel,
            None => cell.len(),
        };
        if cur_idx == target_idx {
            return &cell[start..end];
        }
        cur_idx += 1;
        if end == cell.len() {
            break;
        }
        start = end + 1;
    }
    b"."
}

#[inline]
fn parse_allele_bytes(tok: &[u8], n_alleles: u16) -> Result<i16> {
    if tok.is_empty() {
        bail!("empty VCF allele token");
    }
    if tok.len() == 1 {
        let b = tok[0];
        if b == b'.' {
            return Ok(-1);
        }
        if b.is_ascii_digit() {
            let al = (b - b'0') as i16;
            if al >= n_alleles as i16 {
                bail!("VCF allele index {al} >= n_alleles {n_alleles}");
            }
            return Ok(al);
        }
        bail!("invalid VCF allele byte {:?}", b as char);
    }
    let al: i16 = lexical_core::parse(tok)
        .map_err(|_| anyhow::anyhow!("invalid VCF allele {:?}", std::str::from_utf8(tok)))?;
    if al < 0 || al >= n_alleles as i16 {
        bail!("VCF allele index {al} out of bounds [0, {n_alleles})");
    }
    Ok(al)
}

#[inline(always)]
fn try_scan_biallelic_diploid_gt0(line: &[u8], cur: &mut usize) -> Option<(i16, i16, bool)> {
    let pos = *cur;
    let rem = line.get(pos..)?;
    if rem.len() < 3 {
        return None;
    }
    let res = match (rem[0], rem[1], rem[2]) {
        (b'0', b'|', b'0') => (0, 0, true),
        (b'0', b'|', b'1') => (0, 1, true),
        (b'1', b'|', b'0') => (1, 0, true),
        (b'1', b'|', b'1') => (1, 1, true),
        (b'0', b'/', b'0') => (0, 0, false),
        (b'0', b'/', b'1') => (0, 1, false),
        (b'1', b'/', b'0') => (1, 0, false),
        (b'1', b'/', b'1') => (1, 1, false),
        (b'.', b'/', b'.') | (b'.', b'|', b'.') => (-1, -1, false),
        _ => return None,
    };
    if rem.len() == 3 {
        *cur = line.len() + 1;
        return Some(res);
    }
    match rem[3] {
        b'\t' => {
            *cur = pos + 4;
            Some(res)
        }
        b':' => {
            match memchr(b'\t', &rem[4..]) {
                Some(rel) => *cur = pos + 4 + rel + 1,
                None => *cur = line.len() + 1,
            }
            Some(res)
        }
        _ => None,
    }
}

#[inline]
fn parse_gt_subfield(gt: &[u8], n_alleles: u16, is_diploid: bool) -> Result<(i16, i16, bool)> {
    if is_diploid {
        let mut sep_pos = None;
        let mut sep_char = b'/';
        for (i, &b) in gt.iter().enumerate() {
            if b == b'|' || b == b'/' {
                sep_pos = Some(i);
                sep_char = b;
                break;
            }
        }
        let Some(sp) = sep_pos else {
            bail!(
                "diploid sample missing genotype separator in {:?}",
                std::str::from_utf8(gt)
            );
        };
        let mut a1 = parse_allele_bytes(&gt[..sp], n_alleles)?;
        let mut a2 = parse_allele_bytes(&gt[sp + 1..], n_alleles)?;
        if (a1 == -1) ^ (a2 == -1) {
            a1 = -1;
            a2 = -1;
        }
        let phased = sep_char == b'|' && a1 >= 0 && a2 >= 0;
        Ok((a1, a2, phased))
    } else {
        if gt.contains(&b'|') || gt.contains(&b'/') {
            bail!(
                "haploid sample contains diploid separator in {:?}",
                std::str::from_utf8(gt)
            );
        }
        let a1 = parse_allele_bytes(gt, n_alleles)?;
        Ok((a1, a1, a1 >= 0))
    }
}

fn extract_end_from_info(info: &[u8]) -> Result<i32> {
    if info == b"." || info.is_empty() {
        return Ok(-1);
    }
    let mut start = 0usize;
    while start < info.len() {
        let end = match memchr(b';', &info[start..]) {
            Some(rel) => start + rel,
            None => info.len(),
        };
        let field = &info[start..end];
        if let Some(val_bytes) = field.strip_prefix(b"END=") {
            let end_val: i32 = lexical_core::parse(val_bytes).map_err(|_| {
                anyhow::anyhow!(
                    "invalid INFO/END value: {:?}",
                    std::str::from_utf8(val_bytes)
                )
            })?;
            return Ok(end_val);
        }
        start = end + 1;
    }
    Ok(-1)
}

fn count_alleles(alt: &[u8]) -> Result<u16> {
    if alt.is_empty() {
        bail!("missing VCF ALT field");
    }
    if alt == b"." {
        return Ok(1);
    }
    let commas = alt.iter().filter(|&&b| b == b',').count();
    u16::try_from(2 + commas).map_err(|_| anyhow::anyhow!("too many alleles in VCF record"))
}

struct VcfLineStream {
    reader: Box<dyn BufRead + Send>,
    samples: Arc<SampleTable>,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    unfiltered_n_samples: usize,
    included_sample_mask: Vec<bool>,
    all_samples_included: bool,
    pending_first_line: Option<Vec<u8>>,
    line_buf: Vec<u8>,
    entered_interval: bool,
    eof: bool,
}

impl VcfLineStream {
    fn open(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        detect_ploidy_from_gt: bool,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let reader = open_maybe_gzip_with_io(path, io_opts)
            .with_context(|| format!("failed to open VCF file: {}", path.display()))?;
        Self::from_buf_read(reader, chrom_ids, filters, detect_ploidy_from_gt)
    }

    fn from_buf_read(
        mut reader: Box<dyn BufRead + Send>,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        detect_ploidy_from_gt: bool,
    ) -> Result<Self> {
        let mut line_buf = Vec::with_capacity(64 * 1024);
        let mut header_line: Option<Vec<u8>> = None;

        while read_line_bytes(&mut *reader, &mut line_buf)? {
            if line_buf.starts_with(b"##") {
                continue;
            }
            if line_buf.starts_with(b"#CHROM") {
                header_line = Some(line_buf.clone());
                break;
            }
            if line_buf.is_empty() {
                continue;
            }
            bail!("VCF data encountered before #CHROM header line");
        }

        let header_bytes = header_line
            .ok_or_else(|| anyhow::anyhow!("missing #CHROM header line in VCF"))?;
        let header_str = std::str::from_utf8(&header_bytes)
            .context("non-UTF8 characters in VCF #CHROM header")?;
        let header_cols: Vec<&str> = header_str.split('\t').collect();
        if header_cols.len() < 10 || header_cols[8] != "FORMAT" {
            bail!("VCF header must contain >= 10 tab-delimited columns with FORMAT and >= 1 sample");
        }

        let unfiltered_ids = &header_cols[9..];
        let unfiltered_n_samples = unfiltered_ids.len();
        let mut included_sample_mask = vec![false; unfiltered_n_samples];
        let mut filtered_ids = Vec::with_capacity(unfiltered_n_samples);
        let mut included_orig_indices = Vec::with_capacity(unfiltered_n_samples);

        for (i, &id) in unfiltered_ids.iter().enumerate() {
            if filters.accept_sample(id) {
                included_sample_mask[i] = true;
                included_orig_indices.push(i);
                filtered_ids.push(id.to_owned());
            }
        }
        if filtered_ids.is_empty() {
            bail!("all samples in VCF file were excluded");
        }
        let all_samples_included = filtered_ids.len() == unfiltered_n_samples;

        // Peek first data line to determine per-sample ploidy if GT is present.
        let mut pending_first_line = None;
        while read_line_bytes(&mut *reader, &mut line_buf)? {
            if !line_buf.is_empty() {
                pending_first_line = Some(line_buf.clone());
                break;
            }
        }

        let is_diploid = if let Some(ref first_line) = pending_first_line
            && detect_ploidy_from_gt
        {
            detect_diploid_flags(first_line, unfiltered_n_samples, &included_orig_indices)?
        } else {
            vec![true; filtered_ids.len()]
        };

        let samples = Arc::new(SampleTable::new(filtered_ids, is_diploid)?);
        Ok(Self {
            reader,
            samples,
            chrom_ids,
            filters,
            unfiltered_n_samples,
            included_sample_mask,
            all_samples_included,
            pending_first_line,
            line_buf,
            entered_interval: false,
            eof: false,
        })
    }

    fn next_accepted_line(&mut self) -> Result<Option<(MarkerMeta, FormatIndices, usize)>> {
        loop {
            if self.eof {
                return Ok(None);
            }
            if let Some(first) = self.pending_first_line.take() {
                self.line_buf = first;
            } else if !read_line_bytes(&mut *self.reader, &mut self.line_buf)? {
                self.eof = true;
                return Ok(None);
            }
            if self.line_buf.is_empty() {
                continue;
            }

            let line = &self.line_buf;
            let mut cur = 0usize;
            let chrom_b = next_tab_slice(line, &mut cur)?;
            let pos_b = next_tab_slice(line, &mut cur)?;
            let id_b = next_tab_slice(line, &mut cur)?;
            let ref_b = next_tab_slice(line, &mut cur)?;
            let alt_b = next_tab_slice(line, &mut cur)?;
            let _qual_b = next_tab_slice(line, &mut cur)?;
            let _filter_b = next_tab_slice(line, &mut cur)?;
            let info_b = next_tab_slice(line, &mut cur)?;
            let fmt_b = next_tab_slice(line, &mut cur)?;

            let chrom = std::str::from_utf8(chrom_b)?;
            let pos: u32 = lexical_core::parse(pos_b).map_err(|_| {
                anyhow::anyhow!("invalid VCF POS: {:?}", std::str::from_utf8(pos_b))
            })?;
            let chrom_idx = intern_chrom(&self.chrom_ids, chrom)?;
            let id = std::str::from_utf8(id_b)?;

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

            if !self.filters.accept_marker(chrom, chrom_idx, pos, id) {
                continue;
            }

            let n_alleles = count_alleles(alt_b)?;
            let ref_s = std::str::from_utf8(ref_b)?;
            let alt_s = std::str::from_utf8(alt_b)?;
            let end_pos = extract_end_from_info(info_b)?;
            let fmt = parse_format_indices(fmt_b)?;

            let mut alleles_str = String::with_capacity(ref_s.len() + 1 + alt_s.len());
            alleles_str.push_str(ref_s);
            alleles_str.push('\t');
            alleles_str.push_str(alt_s);

            let meta = if end_pos >= 0 {
                Some(format!(".\t.\tEND={end_pos}"))
            } else {
                None
            };

            let marker = MarkerMeta {
                chrom_idx,
                pos,
                end_pos,
                id: if id.is_empty() {
                    ".".to_owned()
                } else {
                    id.to_owned()
                },
                alleles: alleles_str,
                n_alleles,
                meta,
            };
            return Ok(Some((marker, fmt, cur)));
        }
    }
}

fn detect_diploid_flags(
    line: &[u8],
    unfiltered_n_samples: usize,
    included_orig_indices: &[usize],
) -> Result<Vec<bool>> {
    let mut cur = 0usize;
    for _ in 0..8 {
        let _ = next_tab_slice(line, &mut cur)?;
    }
    let fmt_b = next_tab_slice(line, &mut cur)?;
    let fmt = parse_format_indices(fmt_b)?;
    let Some(gt_idx) = fmt.gt else {
        return Ok(vec![true; included_orig_indices.len()]);
    };

    let mut raw_diploid = Vec::with_capacity(unfiltered_n_samples);
    for _ in 0..unfiltered_n_samples {
        let cell = next_tab_slice(line, &mut cur)?;
        let gt = extract_colon_subfield(cell, gt_idx);
        let has_sep = gt.iter().any(|&b| b == b'|' || b == b'/');
        raw_diploid.push(has_sep);
    }
    Ok(included_orig_indices
        .iter()
        .map(|&idx| raw_diploid[idx])
        .collect())
}

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for target hard-called genotypes (`GT`).
pub struct VcfTargetReader {
    stream: VcfLineStream,
    pedigree: Option<Pedigree>,
    window_overlap: Vec<TargetRecord>,
    window_next: Option<TargetRecord>,
    window_started: bool,
}

impl VcfTargetReader {
    /// Opens a target VCF or `.vcf.gz` file with default filters.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, new_shared_chrom_ids(), ExcludeFilters::default(), None)
    }

    /// Opens a target VCF or `.vcf.gz` file with shared `ChromIds`, filters, and optional `.ped` file.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
    ) -> Result<Self> {
        Self::open_with_io(path, chrom_ids, filters, ped_path, IoOptions::default())
    }

    /// Opens a target VCF or `.vcf.gz` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let stream = VcfLineStream::open(path, chrom_ids, filters, true, io_opts)?;
        let pedigree = match ped_path {
            Some(p) => {
                let ped_file = File::open(p)
                    .with_context(|| format!("failed to open pedigree file: {}", p.display()))?;
                Some(Pedigree::from_reader(
                    &stream.samples,
                    std::io::BufReader::new(ped_file),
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

    /// Reads all remaining VCF records into a single `TargetGT`.
    pub fn read_all(&mut self) -> Result<TargetGT> {
        let mut recs = Vec::new();
        while let Some(rec) = TargetRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no target VCF records found");
        }
        build_target_gt(&recs, Arc::clone(&self.stream.samples))
    }
}

impl TargetRecordIter for VcfTargetReader {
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
        let Some((marker, fmt, mut cur)) = self.stream.next_accepted_line()? else {
            return Ok(None);
        };
        let gt_idx = fmt
            .gt
            .ok_or_else(|| anyhow::anyhow!("VCF record at {}:{} lacks GT FORMAT field", marker.chrom_idx, marker.pos))?;
        let n_out = self.stream.samples.len();
        let mut alleles = Vec::with_capacity(n_out * 2);
        let mut phased = Vec::with_capacity(n_out);
        let line = &self.stream.line_buf;

        let fast_gt0 = self.stream.all_samples_included
            && marker.n_alleles == 2
            && gt_idx == 0
            && self.stream.samples.is_all_diploid();

        if fast_gt0 {
            for _ in 0..n_out {
                let (a1, a2, is_p) = match try_scan_biallelic_diploid_gt0(line, &mut cur) {
                    Some(v) => v,
                    None => {
                        let cell = next_tab_slice(line, &mut cur)?;
                        let gt = extract_colon_subfield(cell, 0);
                        parse_gt_subfield(gt, 2, true)?
                    }
                };
                alleles.push(a1);
                alleles.push(a2);
                phased.push(is_p);
            }
        } else {
            let mut out_s = 0usize;
            for orig_s in 0..self.stream.unfiltered_n_samples {
                let cell = next_tab_slice(line, &mut cur)?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let gt = extract_colon_subfield(cell, gt_idx);
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = parse_gt_subfield(gt, marker.n_alleles, is_dip)?;
                alleles.push(a1);
                alleles.push(a2);
                phased.push(is_p);
                out_s += 1;
            }
        }
        if cur <= line.len() {
            bail!("too many sample columns in VCF record at pos {}", marker.pos);
        }

        Ok(Some(TargetRecord {
            marker,
            alleles,
            phased,
            packed_bed: None,
        }))
    }
}

impl TargetReader for VcfTargetReader {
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

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for phased, non-missing reference panels (`RefPanel`).
pub struct VcfRefReader {
    stream: VcfLineStream,
    hap_scratch: Vec<u8>,
    window_overlap: Vec<RefMarkerRecord>,
    window_next: Option<RefMarkerRecord>,
    window_started: bool,
}

impl VcfRefReader {
    /// Opens a reference VCF or `.vcf.gz` file with default filters.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with(path, new_shared_chrom_ids(), ExcludeFilters::default())
    }

    /// Opens a reference VCF or `.vcf.gz` file with shared `ChromIds` and exclusion filters.
    pub fn open_with(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
    ) -> Result<Self> {
        Self::open_with_io(path, chrom_ids, filters, IoOptions::default())
    }

    /// Opens a reference VCF or `.vcf.gz` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let stream = VcfLineStream::open(path, chrom_ids, filters, true, io_opts)?;
        let n_haps = stream.samples.len() * 2;
        Ok(Self {
            stream,
            hap_scratch: Vec::with_capacity(n_haps),
            window_overlap: Vec::new(),
            window_next: None,
            window_started: false,
        })
    }

    /// Reads all remaining reference records into a single `RefPanel`.
    pub fn read_all(&mut self) -> Result<RefPanel> {
        let mut recs = Vec::new();
        while let Some(rec) = RefRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no reference VCF records found");
        }
        build_ref_panel(&recs, Arc::clone(&self.stream.samples))
    }
}

impl RefRecordIter for VcfRefReader {
    fn samples(&self) -> &Arc<SampleTable> {
        &self.stream.samples
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        &self.stream.chrom_ids
    }

    fn next_record(&mut self) -> Result<Option<RefMarkerRecord>> {
        let Some((marker, fmt, mut cur)) = self.stream.next_accepted_line()? else {
            return Ok(None);
        };
        let gt_idx = fmt
            .gt
            .ok_or_else(|| anyhow::anyhow!("reference VCF record at pos {} lacks GT field", marker.pos))?;
        let n_out = self.stream.samples.len();
        let n_haps = n_out * 2;
        let n_alleles = marker.n_alleles as usize;
        self.hap_scratch.clear();
        let mut counts = vec![0usize; n_alleles];
        let line = &self.stream.line_buf;

        let fast_gt0 = self.stream.all_samples_included
            && marker.n_alleles == 2
            && gt_idx == 0
            && self.stream.samples.is_all_diploid();

        if fast_gt0 {
            for out_s in 0..n_out {
                let (a1, a2, is_p) = match try_scan_biallelic_diploid_gt0(line, &mut cur) {
                    Some(v) => v,
                    None => {
                        let cell = next_tab_slice(line, &mut cur)?;
                        let gt = extract_colon_subfield(cell, 0);
                        parse_gt_subfield(gt, 2, true)?
                    }
                };
                if !is_p || a1 < 0 || a2 < 0 {
                    bail!(
                        "reference VCF record at pos {} contains unphased or missing genotype for sample {}",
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
            }
        } else {
            let mut out_s = 0usize;
            for orig_s in 0..self.stream.unfiltered_n_samples {
                let cell = next_tab_slice(line, &mut cur)?;
                if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                    continue;
                }
                let gt = extract_colon_subfield(cell, gt_idx);
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = parse_gt_subfield(gt, marker.n_alleles, is_dip)?;
                if !is_p || a1 < 0 || a2 < 0 {
                    bail!(
                        "reference VCF record at pos {} contains unphased or missing genotype for sample {}",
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
        }
        if cur <= line.len() {
            bail!("too many sample columns in reference VCF record at pos {}", marker.pos);
        }

        // Determine major allele (smallest index on tie)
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

impl RefReader for VcfRefReader {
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

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for genotype likelihoods (`GL`/`PL` and `gtgl=` mode).
pub struct VcfGlReader {
    stream: VcfLineStream,
    pedigree: Option<Pedigree>,
    use_gt: bool,
    use_gl: bool,
    maxlr: f32,
    likes_scratch: Vec<f64>,
    window_overlap: Vec<GlMarkerRecord>,
    window_next: Option<GlMarkerRecord>,
    window_started: bool,
}

impl VcfGlReader {
    /// Opens a `GL`/`PL` VCF or `.vcf.gz` file (`gl=` mode, default `maxlr = 5000.0`).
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

    /// Opens a `gtgl=` VCF or `.vcf.gz` file (`use_gt = true`, `use_gl = true`).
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

    /// Opens a GL/PL/`gtgl=` VCF or `.vcf.gz` file with full options.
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

    /// Opens a GL/PL/`gtgl=` VCF or `.vcf.gz` file with explicit `IoOptions` (supporting `O_DIRECT`).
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
            bail!("VcfGlReader requires at least one of use_gt or use_gl");
        }
        let stream = VcfLineStream::open(path, chrom_ids, filters, use_gt, io_opts)?;
        let pedigree = match ped_path {
            Some(p) => {
                let ped_file = File::open(p)
                    .with_context(|| format!("failed to open pedigree file: {}", p.display()))?;
                Some(Pedigree::from_reader(
                    &stream.samples,
                    std::io::BufReader::new(ped_file),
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

    /// Reads all remaining records into a single `GlMatrix`.
    pub fn read_all(&mut self) -> Result<GlMatrix> {
        let mut recs = Vec::new();
        while let Some(rec) = GlRecordIter::next_record(self)? {
            recs.push(rec);
        }
        if recs.is_empty() {
            bail!("no GL/PL VCF records found");
        }
        build_gl_matrix(&recs, Arc::clone(&self.stream.samples), self.use_gt)
    }
}

impl GlRecordIter for VcfGlReader {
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
        let Some((marker, fmt, mut cur)) = self.stream.next_accepted_line()? else {
            return Ok(None);
        };
        let store_gt = self.use_gt && fmt.gt.is_some();
        let store_gl = self.use_gl && (fmt.gl.is_some() || fmt.pl.is_some());
        if !store_gt && !store_gl {
            bail!(
                "VCF record at pos {} lacks required GT/GL/PL FORMAT field",
                marker.pos
            );
        }

        let n_out = self.stream.samples.len();
        let n_gt = beaglers_core::n_genotypes(marker.n_alleles) as usize;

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

        let line = &self.stream.line_buf;
        let mut out_s = 0usize;
        for orig_s in 0..self.stream.unfiltered_n_samples {
            let cell = next_tab_slice(line, &mut cur)?;
            if !self.stream.all_samples_included && !self.stream.included_sample_mask[orig_s] {
                continue;
            }

            if let Some(gt_idx) = fmt.gt
                && store_gt
            {
                let gt_tok = extract_colon_subfield(cell, gt_idx);
                let is_dip = self.stream.samples.is_diploid(out_s);
                let (a1, a2, is_p) = parse_gt_subfield(gt_tok, marker.n_alleles, is_dip)?;
                gt_alleles.as_mut().unwrap()[out_s] = (a1, a2);
                gt_phased.as_mut().unwrap()[out_s] = is_p;
            }

            if let Some(ref mut pls_vec) = pls {
                let dst = &mut pls_vec[out_s * n_gt..(out_s + 1) * n_gt];
                // Prefer GL over PL when both are present, matching beagle4/vcf/VcfRecord.java:300
                if let Some(gl_idx) = fmt.gl {
                    let gl_tok = extract_colon_subfield(cell, gl_idx);
                    parse_gl_tokens(
                        gl_tok,
                        n_gt,
                        self.maxlr,
                        &mut self.likes_scratch[..n_gt],
                        dst,
                    )?;
                } else if let Some(pl_idx) = fmt.pl {
                    let pl_tok = extract_colon_subfield(cell, pl_idx);
                    parse_pl_tokens(
                        pl_tok,
                        n_gt,
                        self.maxlr,
                        &mut self.likes_scratch[..n_gt],
                        dst,
                    )?;
                }
            }
            out_s += 1;
        }
        if cur <= line.len() {
            bail!("too many sample columns in GL VCF record at pos {}", marker.pos);
        }

        Ok(Some(GlMarkerRecord {
            marker,
            pls,
            gt_alleles,
            gt_phased,
        }))
    }
}

impl GlReader for VcfGlReader {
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
            bail!("invalid GlReader window sizes: max_markers={max_markers}, overlap_markers={overlap_markers}");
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
        // Include any additional markers at the exact same position as the last marker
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

#[inline]
fn parse_gl_tokens(
    tok: &[u8],
    n_gt: usize,
    maxlr: f32,
    likes_scratch: &mut [f64],
    out_pls: &mut [u8],
) -> Result<()> {
    if tok.is_empty() || tok == b"." {
        out_pls.fill(0);
        return Ok(());
    }
    let mut k = 0usize;
    let mut start = 0usize;
    while start <= tok.len() {
        let end = match memchr(b',', &tok[start..]) {
            Some(rel) => start + rel,
            None => tok.len(),
        };
        if k >= n_gt {
            bail!("too many GL subfields (expected {n_gt})");
        }
        let sub = &tok[start..end];
        if sub == b"." {
            bail!("missing subfield inside GL tuple");
        }
        let g: f64 = lexical_core::parse(sub).map_err(|_| {
            anyhow::anyhow!("invalid GL float {:?}", std::str::from_utf8(sub))
        })?;
        likes_scratch[k] = 10.0_f64.powf(g);
        k += 1;
        if end == tok.len() {
            break;
        }
        start = end + 1;
    }
    if k != n_gt {
        bail!("unexpected number of GL subfields: got {k}, expected {n_gt}");
    }
    quantize_likelihoods(likes_scratch, maxlr, out_pls);
    Ok(())
}

#[inline]
fn parse_pl_tokens(
    tok: &[u8],
    n_gt: usize,
    maxlr: f32,
    likes_scratch: &mut [f64],
    out_pls: &mut [u8],
) -> Result<()> {
    if tok.is_empty() || tok == b"." {
        out_pls.fill(0);
        return Ok(());
    }
    let mut k = 0usize;
    let mut start = 0usize;
    while start <= tok.len() {
        let end = match memchr(b',', &tok[start..]) {
            Some(rel) => start + rel,
            None => tok.len(),
        };
        if k >= n_gt {
            bail!("too many PL subfields (expected {n_gt})");
        }
        let sub = &tok[start..end];
        if sub == b"." {
            bail!("missing subfield inside PL tuple");
        }
        let p: i32 = lexical_core::parse(sub).map_err(|_| {
            anyhow::anyhow!("invalid PL integer {:?}", std::str::from_utf8(sub))
        })?;
        likes_scratch[k] = 10.0_f64.powf(-(p as f64) / 10.0);
        k += 1;
        if end == tok.len() {
            break;
        }
        start = end + 1;
    }
    if k != n_gt {
        bail!("unexpected number of PL subfields: got {k}, expected {n_gt}");
    }
    quantize_likelihoods(likes_scratch, maxlr, out_pls);
    Ok(())
}

/// Lookup table `0..=200` formatted like Beagle `DecimalFormat("#.##")` (`"0"`, `"0.01"`, `"0.1"`, `"1"`, `"2"`).
fn ds_lut() -> &'static [String; 201] {
    static LUT: OnceLock<[String; 201]> = OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let whole = i / 100;
            let frac = i % 100;
            if frac == 0 {
                format!("{whole}")
            } else if frac % 10 == 0 {
                format!("{whole}.{}", frac / 10)
            } else {
                format!("{whole}.{frac:02}")
            }
        })
    })
}

/// Precomputed 804-entry byte-token LUT for biallelic diploid `GT:DS` cells:
/// `gt_code = (a1 << 1) | a2` in `0..4` (`"0|0:"`, `"0|1:"`, `"1|0:"`, `"1|1:"`),
/// `ds_idx` in `0..=200`, stored as `([u8; 8], len)`.
fn diploid_biallelic_ds_lut() -> &'static [([u8; 8], u8); 804] {
    static LUT: OnceLock<[([u8; 8], u8); 804]> = OnceLock::new();
    LUT.get_or_init(|| {
        let ds_vals = ds_lut();
        let prefixes: [&[u8; 4]; 4] = [b"0|0:", b"0|1:", b"1|0:", b"1|1:"];
        std::array::from_fn(|idx| {
            let gt_code = idx / 201;
            let ds_idx = idx % 201;
            let ds_bytes = ds_vals[ds_idx].as_bytes();
            let mut buf = [0u8; 8];
            buf[..4].copy_from_slice(prefixes[gt_code]);
            buf[4..4 + ds_bytes.len()].copy_from_slice(ds_bytes);
            (buf, (4 + ds_bytes.len()) as u8)
        })
    })
}

/// Lookup table `0..=100` formatted like Beagle `R2_VALS` (`"0.00"`..`"1.00"`).
fn r2_lut() -> &'static [String; 101] {
    static LUT: OnceLock<[String; 101]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| format!("{:.2}", (i as f64) / 100.0)))
}

enum VcfSink {
    Bgzip(BgzipWriter<DirectBufWriter>),
    Plain(DirectBufWriter),
}

impl VcfSink {
    fn write_all(&mut self, data: &[u8]) -> Result<()> {
        match self {
            Self::Bgzip(b) => Ok(b.write_all(data)?),
            Self::Plain(p) => Ok(p.write_all(data)?),
        }
    }

    fn write_parallel_chunks(&mut self, chunks: &[&[u8]]) -> Result<()> {
        match self {
            Self::Bgzip(b) => b.write_parallel_chunks(chunks),
            Self::Plain(p) => {
                for &c in chunks {
                    p.write_all(c)?;
                }
                Ok(())
            }
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Self::Bgzip(b) => {
                let direct = b.finish()?;
                direct.finish()
            }
            Self::Plain(p) => p.finish(),
        }
    }
}

/// Streaming BGZIP-compressed (or plain `.vcf`) imputed/phased VCF 4.2 writer.
pub struct VcfImputedWriter {
    sink: Option<VcfSink>,
    out_path: std::path::PathBuf,
    samples: Option<SampleTable>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    n_threads: usize,
    io_opts: IoOptions,
    source: String,
    line_buf: Vec<u8>,
    written_sites: usize,
    skipped_qc: usize,
    finished: bool,
}

impl VcfImputedWriter {
    /// Opens a `.vcf.gz` (or `.vcf`) output writer at `out_path`.
    pub fn new(out_path: &Path) -> Self {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self::with_options(out_path, true, false, false, 0.0, 0.0, n_threads)
    }

    /// Creates a `VcfImputedWriter` at `<out_prefix>.vcf.gz`.
    pub fn from_prefix(out_prefix: &Path) -> Self {
        let mut os = out_prefix.as_os_str().to_os_string();
        os.push(".vcf.gz");
        Self::new(Path::new(&os))
    }

    /// Creates a `VcfImputedWriter` with explicit formatting, QC, and thread options.
    pub fn with_options(
        out_path: &Path,
        write_ds: bool,
        write_ap: bool,
        write_gp: bool,
        min_dr2: f32,
        min_maf: f32,
        n_threads: usize,
    ) -> Self {
        Self {
            sink: None,
            out_path: out_path.to_path_buf(),
            samples: None,
            write_ds,
            write_ap,
            write_gp,
            min_dr2,
            min_maf,
            n_threads: n_threads.max(1),
            io_opts: IoOptions::default(),
            source: "beaglers".to_owned(),
            line_buf: Vec::with_capacity(64 * 1024),
            written_sites: 0,
            skipped_qc: 0,
            finished: false,
        }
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

    /// Writes already-formatted VCF lines (each ending with `\n`) in parallel BGZF chunks.
    pub fn write_raw_lines_batch(&mut self, lines: &[&[u8]]) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if lines.is_empty() {
            return Ok(());
        }
        let _ = self
            .sink
            .as_ref()
            .context("VcfImputedWriter::write_header must be called before write_raw_lines_batch")?;

        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut cur = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
        for &row in lines {
            if row.len() > BGZF_MAX_BLOCK_SIZE {
                if !cur.is_empty() {
                    chunks.push(std::mem::take(&mut cur));
                }
                for sub in row.chunks(BGZF_MAX_BLOCK_SIZE) {
                    chunks.push(sub.to_vec());
                }
                continue;
            }
            if cur.len() + row.len() > BGZF_MAX_BLOCK_SIZE {
                chunks.push(std::mem::take(&mut cur));
            }
            cur.extend_from_slice(row);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let chunk_refs: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
        self.sink
            .as_mut()
            .unwrap()
            .write_parallel_chunks(&chunk_refs)?;
        self.written_sites += lines.len();
        Ok(())
    }

    /// Convenience helper: writes an entire `TargetGT` (useful for `BED -> VCF.GZ` round-trip).
    pub fn write_target_gt(&mut self, gt: &TargetGT, chrom_ids: &ChromIds) -> Result<()> {
        self.write_header(gt.samples(), chrom_ids)?;
        let n_haps = gt.n_haps();
        let mut batch = Vec::with_capacity(gt.n_markers());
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
            let mut called = 0usize;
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
                    called += 1;
                    hap_alleles.push(a as u8);
                }
            }
            let af = if called == 0 {
                vec![0.0; alt_alleles.len()]
            } else {
                (1..n_al)
                    .map(|a| counts[a] as f32 / called as f32)
                    .collect()
            };
            batch.push(ImputedSiteSummary {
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
            });
        }
        self.write_sites_batch(&batch)?;
        self.finish()
    }

    #[inline]
    fn passes_qc(&self, site: &ImputedSiteSummary) -> bool {
        if site.dr2 < self.min_dr2 {
            return false;
        }
        if self.min_maf > 0.0 {
            if site.alt_alleles.is_empty() {
                return false;
            }
            let max_maf = site
                .af
                .iter()
                .map(|&f| f.min(1.0 - f))
                .fold(0.0f32, f32::max);
            if max_maf < self.min_maf {
                return false;
            }
        }
        true
    }
}

impl ImputedWriter for VcfImputedWriter {
    fn write_header(&mut self, samples: &SampleTable, _chrom_ids: &ChromIds) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if let Some(parent) = self.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let bw = DirectBufWriter::create(&self.out_path, self.io_opts)?;
        let is_gz = self
            .out_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));
        let mut sink = if is_gz {
            VcfSink::Bgzip(BgzipWriter::with_options(bw, 6, self.n_threads))
        } else {
            VcfSink::Plain(bw)
        };

        let mut hdr = String::with_capacity(1024 + samples.len() * 12);
        hdr.push_str("##fileformat=VCFv4.2\n");
        hdr.push_str(&format!("##source=\"{}\"\n", self.source));
        if self.write_ds {
            hdr.push_str(
                "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Estimated ALT Allele Frequencies\">\n",
            );
            hdr.push_str(
                "##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Dosage R-Squared: estimated squared correlation between estimated REF dose [P(RA) + 2*P(RR)] and true REF dose\">\n",
            );
            hdr.push_str("##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed marker\">\n");
        }
        hdr.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        if self.write_ds {
            hdr.push_str(
                "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"estimated ALT dose [P(RA) + 2*P(AA)]\">\n",
            );
        }
        if self.write_ap {
            hdr.push_str(
                "##FORMAT=<ID=AP1,Number=A,Type=Float,Description=\"estimated ALT dose on first haplotype\">\n",
            );
            hdr.push_str(
                "##FORMAT=<ID=AP2,Number=A,Type=Float,Description=\"estimated ALT dose on second haplotype\">\n",
            );
        }
        if self.write_gp {
            hdr.push_str(
                "##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Estimated Genotype Probability\">\n",
            );
        }
        hdr.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for id in samples.ids() {
            hdr.push('\t');
            hdr.push_str(id);
        }
        hdr.push('\n');

        sink.write_all(hdr.as_bytes())?;
        self.sink = Some(sink);
        self.samples = Some(samples.clone());
        Ok(())
    }

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()> {
        let _prof = profiler::guard_output_write();
        let samples = self
            .samples
            .as_ref()
            .context("VcfImputedWriter::write_header must be called before write_site")?;
        if !self.passes_qc(site) {
            self.skipped_qc += 1;
            return Ok(());
        }
        self.line_buf.clear();
        format_vcf_record(
            site,
            samples,
            self.write_ds,
            self.write_ap,
            self.write_gp,
            &mut self.line_buf,
        )?;
        self.sink.as_mut().unwrap().write_all(&self.line_buf)?;
        self.written_sites += 1;
        Ok(())
    }

    fn write_sites_batch(&mut self, sites: &[ImputedSiteSummary]) -> Result<()> {
        let _prof = profiler::guard_output_write();
        let samples = self
            .samples
            .as_ref()
            .context("VcfImputedWriter::write_header must be called before write_sites_batch")?;
        let filtered: Vec<&ImputedSiteSummary> = sites
            .iter()
            .filter(|s| self.passes_qc(s))
            .collect();
        self.skipped_qc += sites.len() - filtered.len();
        if filtered.is_empty() {
            return Ok(());
        }

        let formatted: Result<Vec<Vec<u8>>> = if filtered.len() > 1 && self.n_threads > 1 {
            filtered
                .par_iter()
                .map(|&site| {
                    let mut buf = Vec::with_capacity(128 + samples.len() * 12);
                    format_vcf_record(
                        site,
                        samples,
                        self.write_ds,
                        self.write_ap,
                        self.write_gp,
                        &mut buf,
                    )?;
                    Ok(buf)
                })
                .collect()
        } else {
            filtered
                .iter()
                .map(|&site| {
                    let mut buf = Vec::with_capacity(128 + samples.len() * 12);
                    format_vcf_record(
                        site,
                        samples,
                        self.write_ds,
                        self.write_ap,
                        self.write_gp,
                        &mut buf,
                    )?;
                    Ok(buf)
                })
                .collect()
        };
        let rows = formatted?;

        // Coalesce formatted rows into <= BGZF_MAX_BLOCK_SIZE chunks for parallel BGZF compression.
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut cur = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
        for row in rows {
            if row.len() > BGZF_MAX_BLOCK_SIZE {
                if !cur.is_empty() {
                    chunks.push(std::mem::take(&mut cur));
                }
                for sub in row.chunks(BGZF_MAX_BLOCK_SIZE) {
                    chunks.push(sub.to_vec());
                }
                continue;
            }
            if cur.len() + row.len() > BGZF_MAX_BLOCK_SIZE {
                chunks.push(std::mem::take(&mut cur));
            }
            cur.extend_from_slice(&row);
        }
        if !cur.is_empty() {
            chunks.push(cur);
        }

        let chunk_refs: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
        self.sink
            .as_mut()
            .unwrap()
            .write_parallel_chunks(&chunk_refs)?;
        self.written_sites += filtered.len();
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if self.finished {
            return Ok(());
        }
        if let Some(sink) = self.sink.take() {
            sink.finish()?;
        }
        self.finished = true;
        Ok(())
    }
}

/// Formats the fixed + INFO + FORMAT columns (`CHROM..FORMAT`, without trailing `\t` or `\n`)
/// for a VCF site record.
pub fn format_vcf_record_prefix(
    site: &ImputedSiteSummary,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    out: &mut Vec<u8>,
) {
    let mut ibuf = itoa::Buffer::new();

    out.extend_from_slice(site.chrom.as_bytes());
    out.push(b'\t');
    out.extend_from_slice(ibuf.format(site.pos).as_bytes());
    out.push(b'\t');
    if site.id.is_empty() {
        out.push(b'.');
    } else {
        out.extend_from_slice(site.id.as_bytes());
    }
    out.push(b'\t');
    out.extend_from_slice(site.ref_allele.as_bytes());
    out.push(b'\t');
    if site.alt_alleles.is_empty() {
        out.push(b'.');
    } else {
        for (i, alt) in site.alt_alleles.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            out.extend_from_slice(alt.as_bytes());
        }
    }
    // INFO & FILTER fields
    let has_dosage = write_ds && (site.dosages.is_some() || site.hap_allele_probs.is_some());
    if has_dosage {
        out.extend_from_slice(b"\t.\tPASS\t");
    } else {
        out.extend_from_slice(b"\t.\t.\t");
    }
    if site.alt_alleles.is_empty() {
        if site.imputed {
            out.extend_from_slice(b"IMP");
        } else if site.end_pos >= 0 {
            out.extend_from_slice(b"END=");
            out.extend_from_slice(ibuf.format(site.end_pos).as_bytes());
        } else {
            out.push(b'.');
        }
    } else if has_dosage {
        let r2_vals = r2_lut();
        for a in 0..site.alt_alleles.len() {
            let d = site.allele_dr2.get(a).copied().unwrap_or(site.dr2);
            let dr2_pct = (d.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
            out.extend_from_slice(if a == 0 { b"DR2=" } else { b"," });
            out.extend_from_slice(r2_vals[dr2_pct.min(100)].as_bytes());
        }
        for a in 0..site.alt_alleles.len() {
            let af_val = site.af.get(a).copied().unwrap_or(0.0);
            let af_f64 = if af_val <= 0.0 { 0.0_f64 } else { af_val as f64 };
            out.extend_from_slice(if a == 0 { b";AF=" } else { b"," });
            out.extend_from_slice(format!("{af_f64:.4}").as_bytes());
        }
        if site.end_pos >= 0 {
            out.extend_from_slice(b";END=");
            out.extend_from_slice(ibuf.format(site.end_pos).as_bytes());
        }
        if site.imputed {
            out.extend_from_slice(b";IMP");
        }
    } else if site.end_pos >= 0 {
        out.extend_from_slice(b"END=");
        out.extend_from_slice(ibuf.format(site.end_pos).as_bytes());
        if site.imputed {
            out.extend_from_slice(b";IMP");
        }
    } else if site.imputed {
        out.extend_from_slice(b"IMP");
    } else {
        out.push(b'.');
    }

    // FORMAT field
    let emit_ds = has_dosage && !site.alt_alleles.is_empty();
    let emit_ap = emit_ds && write_ap && site.hap_allele_probs.is_some();
    let emit_gp =
        emit_ds && write_gp && (site.genotype_probs.is_some() || site.hap_allele_probs.is_some());

    out.extend_from_slice(b"\tGT");
    if emit_ds {
        out.extend_from_slice(b":DS");
    }
    if emit_ap {
        out.extend_from_slice(b":AP1:AP2");
    }
    if emit_gp {
        out.extend_from_slice(b":GP");
    }
}

/// Formats only the `\t<sample_0>...\t<sample_{n-1}>` sample columns (no trailing `\n`) for a VCF site.
pub fn format_vcf_sample_cells(
    site: &ImputedSiteSummary,
    samples: &SampleTable,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    let n_samples = samples.len();
    if site.hap_alleles.len() != 2 * n_samples {
        bail!(
            "site {}:{}: expected {} hap alleles, got {}",
            site.chrom,
            site.pos,
            2 * n_samples,
            site.hap_alleles.len()
        );
    }

    let mut ibuf = itoa::Buffer::new();
    let ds_vals = ds_lut();
    let has_dosage = write_ds && (site.dosages.is_some() || site.hap_allele_probs.is_some());
    let emit_ds = has_dosage && !site.alt_alleles.is_empty();
    let emit_ap = emit_ds && write_ap && site.hap_allele_probs.is_some();
    let emit_gp =
        emit_ds && write_gp && (site.genotype_probs.is_some() || site.hap_allele_probs.is_some());

    let n_al = 1 + site.alt_alleles.len();
    let n_gt = (n_al * (n_al + 1)) >> 1;

    if n_al == 2
        && samples.is_all_diploid()
        && emit_ds
        && !emit_ap
        && !emit_gp
        && site.hap_allele_probs.is_none()
    {
        let lut = diploid_biallelic_ds_lut();
        out.reserve(n_samples * 9);
        let (hap_pairs, _) = site.hap_alleles.as_chunks::<2>();
        if let Some(ref ds) = site.dosages {
            for (&[a1, a2], &dose) in hap_pairs.iter().zip(ds[..n_samples].iter()) {
                let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                out.push(b'\t');
                if a1 <= 1 && a2 <= 1 {
                    let gt_code = ((a1 as usize) << 1) | (a2 as usize);
                    let (bytes, len) = lut[gt_code * 201 + ds_idx];
                    out.extend_from_slice(&bytes[..len as usize]);
                } else {
                    if a1 == u8::MAX || a2 == u8::MAX {
                        out.extend_from_slice(b"./.:");
                    } else {
                        out.extend_from_slice(ibuf.format(a1).as_bytes());
                        out.push(b'|');
                        out.extend_from_slice(ibuf.format(a2).as_bytes());
                        out.push(b':');
                    }
                    out.extend_from_slice(ds_vals[ds_idx].as_bytes());
                }
            }
        } else {
            for &[a1, a2] in hap_pairs {
                let dose = f32::from(u8::from(a1 == 1)) + f32::from(u8::from(a2 == 1));
                let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                out.push(b'\t');
                if a1 <= 1 && a2 <= 1 {
                    let gt_code = ((a1 as usize) << 1) | (a2 as usize);
                    let (bytes, len) = lut[gt_code * 201 + ds_idx];
                    out.extend_from_slice(&bytes[..len as usize]);
                } else {
                    if a1 == u8::MAX || a2 == u8::MAX {
                        out.extend_from_slice(b"./.:");
                    } else {
                        out.extend_from_slice(ibuf.format(a1).as_bytes());
                        out.push(b'|');
                        out.extend_from_slice(ibuf.format(a2).as_bytes());
                        out.push(b':');
                    }
                    out.extend_from_slice(ds_vals[ds_idx].as_bytes());
                }
            }
        }
        return Ok(());
    }

    for s in 0..n_samples {
        out.push(b'\t');
        let h1 = s << 1;
        let h2 = h1 | 1;
        let a1 = site.hap_alleles[h1];
        let a2 = site.hap_alleles[h2];
        let is_dip = samples.is_diploid(s);

        if is_dip {
            if a1 == u8::MAX || a2 == u8::MAX {
                out.extend_from_slice(b"./.");
            } else {
                out.extend_from_slice(ibuf.format(a1).as_bytes());
                out.push(b'|');
                out.extend_from_slice(ibuf.format(a2).as_bytes());
            }
        } else if a1 == u8::MAX {
            out.push(b'.');
        } else {
            out.extend_from_slice(ibuf.format(a1).as_bytes());
        }

        if emit_ds {
            let n_alt = n_al - 1;
            for al in 1..n_al {
                out.push(if al == 1 { b':' } else { b',' });
                let dose = if let Some(ref ap) = site.hap_allele_probs {
                    if is_dip {
                        ap[h1 * n_al + al] + ap[h2 * n_al + al]
                    } else {
                        ap[h1 * n_al + al]
                    }
                } else if let Some(ref ds) = site.dosages {
                    ds[s * n_alt + (al - 1)]
                } else if is_dip {
                    f32::from(u8::from(a1 as usize == al)) + f32::from(u8::from(a2 as usize == al))
                } else {
                    f32::from(u8::from(a1 as usize == al))
                };
                let idx = (dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize;
                out.extend_from_slice(ds_vals[idx.min(200)].as_bytes());
            }
        }

        if emit_ap
            && let Some(ref ap) = site.hap_allele_probs
        {
            for al in 1..n_al {
                out.push(if al == 1 { b':' } else { b',' });
                let idx = (ap[h1 * n_al + al].clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
            }
            if is_dip {
                for al in 1..n_al {
                    out.push(if al == 1 { b':' } else { b',' });
                    let idx =
                        (ap[h2 * n_al + al].clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                    out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                }
            }
        }

        if emit_gp && is_dip {
            if let Some(ref gp) = site.genotype_probs {
                let base = s * n_gt;
                for g in 0..n_gt {
                    out.push(if g == 0 { b':' } else { b',' });
                    let idx = (gp[base + g].clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                    out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                }
            } else if let Some(ref ap) = site.hap_allele_probs {
                let mut first = true;
                for i2 in 0..n_al {
                    for i1 in 0..=i2 {
                        out.push(if first { b':' } else { b',' });
                        first = false;
                        let mut p = ap[h1 * n_al + i1] * ap[h2 * n_al + i2];
                        if i1 != i2 {
                            p += ap[h1 * n_al + i2] * ap[h2 * n_al + i1];
                        }
                        let idx = (p.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                        out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                    }
                }
            }
        }
    }

    Ok(())
}

fn format_vcf_record(
    site: &ImputedSiteSummary,
    samples: &SampleTable,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    format_vcf_record_prefix(site, write_ds, write_ap, write_gp, out);
    format_vcf_sample_cells(site, samples, write_ds, write_ap, write_gp, out)?;
    out.push(b'\n');
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn vcf_imputed_writer_and_reader_roundtrip() {
        let dir = tempdir().unwrap();
        let vcf_path = dir.path().join("test.vcf.gz");
        let samples = SampleTable::all_diploid(vec!["S1".into(), "S2".into()]).unwrap();
        let chrom_ids = ChromIds::new();

        let mut writer = VcfImputedWriter::with_options(&vcf_path, true, true, true, 0.0, 0.0, 2);
        writer.write_header(&samples, &chrom_ids).unwrap();
        let site = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 16000000,
            end_pos: -1,
            id: "rs1".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.35],
            dr2: 0.92,
            allele_dr2: vec![0.92],
            imputed: true,
            hap_alleles: vec![0, 1, 1, 1],
            dosages: Some(vec![1.0, 1.9]),
            hap_allele_probs: Some(vec![0.95, 0.05, 0.05, 0.95, 0.1, 0.9, 0.0, 1.0]),
            genotype_probs: None,
        };
        writer.write_sites_batch(&[site]).unwrap();
        writer.finish().unwrap();

        let mut ref_reader = VcfRefReader::open(&vcf_path).unwrap();
        let panel = ref_reader.read_all().unwrap();
        assert_eq!(panel.n_markers(), 1);
        assert_eq!(panel.n_samples(), 2);
        assert_eq!(panel.allele(0, 0), 0);
        assert_eq!(panel.allele(0, 1), 1);
        assert_eq!(panel.allele(0, 2), 1);
        assert_eq!(panel.allele(0, 3), 1);
    }

    #[test]
    fn vcf_byte_lut_matches_general_formatter_byte_for_byte() {
        let samples = SampleTable::all_diploid(vec![
            "S0".into(),
            "S1".into(),
            "S2".into(),
            "S3".into(),
            "S4".into(),
            "S5".into(),
        ])
        .unwrap();
        // Test all 4 diploid phased GT pairs, missing ./., and boundary rounding dosages
        let mut dosages = vec![0.0_f32, 0.004, 0.005, 0.015, 0.995, 2.0];
        let mut hap_alleles = vec![0u8, 0, 0, 1, 1, 0, 1, 1, u8::MAX, u8::MAX, 1, 0];
        // Also test an expanded batch covering 0..=200
        for idx in 0..=200usize {
            let d = (idx as f32) / 100.0;
            let a1 = (idx % 2) as u8;
            let a2 = ((idx / 2) % 2) as u8;
            dosages.push(d);
            hap_alleles.push(a1);
            hap_alleles.push(a2);
        }
        let n_all = dosages.len();
        let ids: Vec<String> = (0..n_all).map(|i| format!("S{i}")).collect();
        let samples_big = SampleTable::all_diploid(ids).unwrap();
        let site = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 100,
            end_pos: -1,
            id: "rs_lut".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.5],
            dr2: 0.95,
            allele_dr2: vec![0.95],
            imputed: true,
            hap_alleles,
            dosages: Some(dosages),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        let _ = samples;

        let mut fast_out = Vec::new();
        format_vcf_sample_cells(&site, &samples_big, true, false, false, &mut fast_out).unwrap();

        // Compare against general path by constructing a non-all-diploid SampleTable with an extra trailing haploid
        // Wait: instead compare each sample against ds_lut + itoa formatting directly!
        let mut expected = Vec::new();
        let mut ibuf = itoa::Buffer::new();
        let ds_vals = ds_lut();
        let ds = site.dosages.as_ref().unwrap();
        for s in 0..n_all {
            expected.push(b'\t');
            let a1 = site.hap_alleles[2 * s];
            let a2 = site.hap_alleles[2 * s + 1];
            if a1 == u8::MAX || a2 == u8::MAX {
                expected.extend_from_slice(b"./.");
            } else {
                expected.extend_from_slice(ibuf.format(a1).as_bytes());
                expected.push(b'|');
                expected.extend_from_slice(ibuf.format(a2).as_bytes());
            }
            expected.push(b':');
            let idx = (ds[s].clamp(0.0, 2.0) * 100.0).round_ties_even() as usize;
            expected.extend_from_slice(ds_vals[idx.min(200)].as_bytes());
        }
        assert_eq!(fast_out, expected);
    }

    #[test]
    fn fast_vcf_gt_scanner_handles_tokens_suffixes_and_fallbacks() {
        let dir = tempdir().unwrap();
        let targ_vcf = dir.path().join("fast_targ.vcf");
        // Line 1: gt_idx == 0, all 10 fast tokens + :suffix + fallback ./1 on last sample
        // Line 2: gt_idx == 1 (forces slow path), identical genotypes for comparison
        let content = concat!(
            "##fileformat=VCFv4.2\n",
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n",
            "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"DP\">\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3\tS4\tS5\tS6\tS7\tS8\tS9\tS10\n",
            "22\t100\trs1\tA\tG\t.\tPASS\t.\tGT:DP\t0|0:10\t0|1\t1|0:20\t1|1\t0/0:5\t0/1\t1/0:.\t1/1\t./.\t.|.:99\t./1\n",
            "22\t200\trs2\tA\tG\t.\tPASS\t.\tDP:GT\t10:0|0\t5:0|1\t20:1|0\t1:1|1\t5:0/0\t2:0/1\t3:1/0\t4:1/1\t6:./.\t99:.|.\t8:./1\n",
        );
        std::fs::write(&targ_vcf, content).unwrap();
        let mut reader = VcfTargetReader::open(&targ_vcf).unwrap();
        let r1 = TargetRecordIter::next_record(&mut reader).unwrap().unwrap();
        let r2 = TargetRecordIter::next_record(&mut reader).unwrap().unwrap();
        assert_eq!(r1.alleles, r2.alleles);
        assert_eq!(r1.phased, r2.phased);
        assert!(TargetRecordIter::next_record(&mut reader).unwrap().is_none());

        // Reference VCF fast scanner + unphased fallback rejection
        let ref_vcf = dir.path().join("fast_ref.vcf");
        let ref_ok = concat!(
            "##fileformat=VCFv4.2\n",
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n",
            "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"DP\">\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tR0\tR1\tR2\tR3\n",
            "22\t100\trs1\tA\tG\t.\tPASS\t.\tGT:DP\t0|0:10\t0|1\t1|0:3\t1|1\n",
            "22\t200\trs2\tA\tG\t.\tPASS\t.\tGT\t0|0\t0/1\t1|0\t1|1\n",
        );
        std::fs::write(&ref_vcf, ref_ok).unwrap();
        let mut ref_r = VcfRefReader::open(&ref_vcf).unwrap();
        let rr1 = RefRecordIter::next_record(&mut ref_r).unwrap().unwrap();
        assert_eq!(rr1.record.allele(0), 0);
        assert_eq!(rr1.record.allele(3), 1);
        assert_eq!(rr1.record.allele(4), 1);
        assert_eq!(rr1.record.allele(7), 1);
        // Line 2 has unphased 0/1 -> must bail cleanly
        assert!(RefRecordIter::next_record(&mut ref_r).is_err());
    }
}
