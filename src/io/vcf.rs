//! Zero-copy `&[u8]` VCF / `.vcf.gz` readers (`GT`, `GL`/`PL`, `RefPanel`)
//! and parallel `sirocco` BGZIP imputed VCF writer.

use crate::io::bgzip::{
    BGZF_MAX_BLOCK_SIZE, BgzfCompressor, BgzfLevel, append_slice_as_bgzf, flush_stage_as_bgzf,
    new_bgzf_compressor, open_maybe_gzip_with_io,
};
use crate::io::index::{BatchSiteIndex, IndexFormat, IndexedStreamSink, SiteIndexRecord};
use crate::io::seq_coder::RefSeqCoder;
use crate::io::{
    ExcludeFilters, GlMarkerRecord, GlRecordIter, ImputedSiteSummary, ImputedWriter, IoOptions,
    MarkerMeta, RefMarkerRecord, RefRecordIter, SharedChromIds, TargetRecord, TargetRecordIter,
    VcfHeaderMeta, build_gl_matrix, build_ref_panel, build_target_gt, filter_included_samples,
    intern_chrom, load_optional_pedigree, new_shared_chrom_ids, passes_site_qc, IncludedSamples,
};
use anyhow::{Context, Result, bail};
use crate::core::gl::PlQuantizer;
use crate::core::{ChromIds, GlMatrix, Pedigree, RefPanel, SampleTable, TargetGT, profiler};
use memchr::memchr;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::io::{BufRead, Cursor, Write};
use std::path::Path;
use std::sync::{Arc, LazyLock};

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

#[inline(always)]
fn try_scan_biallelic_haploid_gt0(line: &[u8], cur: &mut usize) -> Option<(i16, i16, bool, bool)> {
    let pos = *cur;
    let rem = line.get(pos..)?;
    if rem.is_empty() {
        return None;
    }
    let res = match rem[0] {
        b'0' => (0, 0, true, true),
        b'1' => (1, 1, true, true),
        b'.' => (-1, -1, false, false),
        _ => return None,
    };
    if rem.len() == 1 {
        *cur = line.len() + 1;
        return Some(res);
    }
    match rem[1] {
        b'\t' => {
            *cur = pos + 2;
            Some(res)
        }
        b':' => {
            match memchr(b'\t', &rem[2..]) {
                Some(rel) => *cur = pos + 2 + rel + 1,
                None => *cur = line.len() + 1,
            }
            Some(res)
        }
        _ => None,
    }
}

#[inline(always)]
fn try_scan_biallelic_any_gt0(
    line: &[u8],
    cur: &mut usize,
    is_diploid: bool,
) -> Option<(i16, i16, bool, bool)> {
    if is_diploid
        && let Some((a1, a2, is_p)) = try_scan_biallelic_diploid_gt0(line, cur)
    {
        return Some((a1, a2, is_p, false));
    }
    try_scan_biallelic_haploid_gt0(line, cur)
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
            let a1 = parse_allele_bytes(gt, n_alleles)?;
            return Ok((a1, a1, a1 >= 0));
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
    header_meta: VcfHeaderMeta,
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
        let mut header_meta = VcfHeaderMeta::default();

        while read_line_bytes(&mut *reader, &mut line_buf)? {
            if line_buf.starts_with(b"##") {
                if filters.keep_info {
                    header_meta.parse_vcf_header_line(&line_buf);
                }
                if let Some(rest) = line_buf.strip_prefix(b"##contig=<") {
                    let body = rest.strip_suffix(b">").unwrap_or(rest);
                    for part in body.split(|&b| b == b',') {
                        if let Some((k, v)) = part.split_once(|&b| b == b'=')
                            && k.trim_ascii() == b"ID"
                        {
                            if let Ok(id) = std::str::from_utf8(v.trim_ascii())
                                && !id.is_empty()
                            {
                                let _ = intern_chrom(&chrom_ids, id);
                            }
                            break;
                        }
                    }
                }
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
        let IncludedSamples {
            mask: included_sample_mask,
            orig_indices: included_orig_indices,
            ids: filtered_ids,
            all_included: all_samples_included,
        } = filter_included_samples(unfiltered_ids.iter().copied(), &filters, "VCF")?;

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
            header_meta,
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
            let qual_b = next_tab_slice(line, &mut cur)?;
            let filter_b = next_tab_slice(line, &mut cur)?;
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

            let meta = if self.filters.keep_info {
                let qual_s = std::str::from_utf8(qual_b)?;
                let filter_s = std::str::from_utf8(filter_b)?;
                let info_s = std::str::from_utf8(info_b)?;
                Some(crate::io::vcf_meta::format_raw_meta_triple(
                    qual_s, filter_s, info_s,
                ))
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

    let mut raw_diploid: Vec<Option<bool>> = Vec::with_capacity(unfiltered_n_samples);
    for _ in 0..unfiltered_n_samples {
        let cell = next_tab_slice(line, &mut cur)?;
        let gt = extract_colon_subfield(cell, gt_idx);
        let flag = if gt.is_empty() || gt == b"." {
            None
        } else {
            Some(gt.iter().any(|&b| b == b'|' || b == b'/'))
        };
        raw_diploid.push(flag);
    }
    let default_dip = raw_diploid.contains(&Some(true))
        || !raw_diploid.contains(&Some(false));
    Ok(included_orig_indices
        .iter()
        .map(|&idx| raw_diploid[idx].unwrap_or(default_dip))
        .collect())
}

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for target hard-called genotypes (`GT`).
pub struct VcfTargetReader {
    stream: VcfLineStream,
    pedigree: Option<Pedigree>,
    decoded_queue: VecDeque<TargetRecord>,
    raw_batch: Vec<(MarkerMeta, FormatIndices, usize, Vec<u8>)>,
    line_pool: Vec<Vec<u8>>,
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
        let mut stream = VcfLineStream::open(path, chrom_ids, filters, true, io_opts)?;
        let pedigree = load_optional_pedigree(ped_path, &mut stream.samples)?;
        Ok(Self {
            stream,
            pedigree,
            decoded_queue: VecDeque::with_capacity(256),
            raw_batch: Vec::with_capacity(256),
            line_pool: Vec::new(),
        })
    }

    fn fill_decoded_queue(&mut self) -> Result<()> {
        const MAX_BATCH_RECS: usize = 256;
        const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;

        self.raw_batch.clear();
        let mut batch_bytes = 0usize;
        while self.raw_batch.len() < MAX_BATCH_RECS && batch_bytes < MAX_BATCH_BYTES {
            let Some((marker, fmt, cur)) = self.stream.next_accepted_line()? else {
                break;
            };
            let line = std::mem::replace(
                &mut self.stream.line_buf,
                self.line_pool.pop().unwrap_or_default(),
            );
            batch_bytes += line.len();
            self.raw_batch.push((marker, fmt, cur, line));
        }
        if self.raw_batch.is_empty() {
            return Ok(());
        }

        let samples_tbl = &self.stream.samples;
        let unfiltered_n_samples = self.stream.unfiltered_n_samples;
        let all_samples_included = self.stream.all_samples_included;
        let included_sample_mask = &self.stream.included_sample_mask;

        let decoded: Vec<Result<TargetRecord>> =
            if self.raw_batch.len() > 1 && rayon::current_num_threads() > 1 {
                self.raw_batch
                    .par_iter()
                    .map(|(marker, fmt, cur, line)| {
                        decode_vcf_target_record(
                            marker,
                            *fmt,
                            *cur,
                            line,
                            samples_tbl,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                        )
                    })
                    .collect()
            } else {
                self.raw_batch
                    .iter()
                    .map(|(marker, fmt, cur, line)| {
                        decode_vcf_target_record(
                            marker,
                            *fmt,
                            *cur,
                            line,
                            samples_tbl,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                        )
                    })
                    .collect()
            };

        for (_, _, _, mut line) in self.raw_batch.drain(..) {
            line.clear();
            self.line_pool.push(line);
        }
        for rec in decoded {
            self.decoded_queue.push_back(rec?);
        }
        Ok(())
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

#[allow(clippy::too_many_arguments)]
fn decode_vcf_target_record(
    marker: &MarkerMeta,
    fmt: FormatIndices,
    mut cur: usize,
    line: &[u8],
    samples_tbl: &SampleTable,
    unfiltered_n_samples: usize,
    all_samples_included: bool,
    included_sample_mask: &[bool],
) -> Result<TargetRecord> {
    let gt_idx = fmt.gt.ok_or_else(|| {
        anyhow::anyhow!(
            "VCF record at {}:{} lacks GT FORMAT field",
            marker.chrom_idx,
            marker.pos
        )
    })?;
    let n_out = samples_tbl.len();
    let all_dip = samples_tbl.is_all_diploid();
    let fast_gt0 = all_samples_included && marker.n_alleles == 2 && gt_idx == 0;

    let row = if marker.n_alleles <= 2 {
        let mut builder = crate::core::BiallelicRowBuilder::new(n_out);
        if fast_gt0 && all_dip {
            for s in 0..n_out {
                let (a1, a2, is_p) = match try_scan_biallelic_diploid_gt0(line, &mut cur) {
                    Some(v) => v,
                    None => {
                        let cell = next_tab_slice(line, &mut cur)?;
                        let gt = extract_colon_subfield(cell, 0);
                        parse_gt_subfield(gt, marker.n_alleles, true)?
                    }
                };
                builder.push(s, a1, a2, is_p);
            }
        } else if fast_gt0 {
            for s in 0..n_out {
                let is_dip = samples_tbl.is_diploid(s);
                let (a1, a2, is_p) = match try_scan_biallelic_any_gt0(line, &mut cur, is_dip) {
                    Some((a1, a2, is_p, _)) => (a1, a2, is_p),
                    None => {
                        let cell = next_tab_slice(line, &mut cur)?;
                        let gt = extract_colon_subfield(cell, 0);
                        parse_gt_subfield(gt, marker.n_alleles, is_dip)?
                    }
                };
                builder.push(s, a1, a2, is_p);
            }
        } else {
            let mut out_s = 0usize;
            for &included in included_sample_mask.iter().take(unfiltered_n_samples) {
                let cell = next_tab_slice(line, &mut cur)?;
                if !all_samples_included && !included {
                    continue;
                }
                let gt = extract_colon_subfield(cell, gt_idx);
                let is_dip = samples_tbl.is_diploid(out_s);
                let (a1, a2, is_p) = parse_gt_subfield(gt, marker.n_alleles, is_dip)?;
                builder.push(out_s, a1, a2, is_p);
                out_s += 1;
            }
        }
        Arc::new(builder.finish())
    } else {
        let mut alleles = Vec::with_capacity(n_out * 2);
        let mut phased = crate::core::BitArray::new(n_out);
        let mut out_s = 0usize;
        for &included in included_sample_mask.iter().take(unfiltered_n_samples) {
            let cell = next_tab_slice(line, &mut cur)?;
            if !all_samples_included && !included {
                continue;
            }
            let gt = extract_colon_subfield(cell, gt_idx);
            let is_dip = samples_tbl.is_diploid(out_s);
            let (a1, a2, is_p) = parse_gt_subfield(gt, marker.n_alleles, is_dip)?;
            alleles.push(a1);
            alleles.push(a2);
            if is_p {
                phased.set(out_s);
            }
            out_s += 1;
        }
        Arc::new(crate::core::TargetRow::dense(alleles, phased))
    };
    if cur <= line.len() {
        bail!("too many sample columns in VCF record at pos {}", marker.pos);
    }

    Ok(TargetRecord {
        marker: marker.clone(),
        row,
    })
}

impl TargetRecordIter for VcfTargetReader {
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
        if self.decoded_queue.is_empty() {
            self.fill_decoded_queue()?;
        }
        Ok(self.decoded_queue.pop_front())
    }
}

type VcfRefRawItem = (
    MarkerMeta,
    FormatIndices,
    usize,
    Option<crate::core::HaploidRegionProps>,
    Vec<u8>,
);

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for phased reference panels (`RefPanel`).
pub struct VcfRefReader {
    stream: VcfLineStream,
    seq_coder: RefSeqCoder,
    haploid_regions: crate::core::HaploidRegions,
    resolved_haploid_chrom_len: usize,
    resolved_haploid: crate::core::HaploidRegions,
    raw_batch: Vec<VcfRefRawItem>,
    line_pool: Vec<Vec<u8>>,
    warned_ref_het: bool,
    eof: bool,
    pending_err: Option<anyhow::Error>,
}

struct VcfRefDecoded {
    marker: MarkerMeta,
    haps: Vec<u8>,
    counts: Vec<usize>,
    missing_mask: Option<Arc<crate::core::BitArray>>,
    haploid_gt_mask: Option<Arc<crate::core::BitArray>>,
    first_het_warn: Option<(usize, u32)>,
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
        let n_samples = stream.samples.len();
        Ok(Self {
            stream,
            seq_coder: RefSeqCoder::new(n_samples),
            haploid_regions: crate::core::HaploidRegions::default(),
            resolved_haploid_chrom_len: 0,
            resolved_haploid: crate::core::HaploidRegions::default(),
            raw_batch: Vec::with_capacity(256),
            line_pool: Vec::new(),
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

    fn fill_coder_batch(&mut self) -> Result<bool> {
        const MAX_BATCH_RECS: usize = 256;
        const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;

        self.raw_batch.clear();
        let mut batch_bytes = 0usize;
        while self.raw_batch.len() < MAX_BATCH_RECS && batch_bytes < MAX_BATCH_BYTES {
            let Some((marker, fmt, cur)) = self.stream.next_accepted_line()? else {
                break;
            };
            let hap_props = self.marker_haploid_props(marker.chrom_idx, marker.pos);
            let line = std::mem::replace(
                &mut self.stream.line_buf,
                self.line_pool.pop().unwrap_or_default(),
            );
            batch_bytes += line.len();
            self.raw_batch.push((marker, fmt, cur, hap_props, line));
        }
        if self.raw_batch.is_empty() {
            return Ok(false);
        }

        let samples_tbl = &self.stream.samples;
        let unfiltered_n_samples = self.stream.unfiltered_n_samples;
        let all_samples_included = self.stream.all_samples_included;
        let included_sample_mask = &self.stream.included_sample_mask;
        let has_haploid_cfg = self.haploid_regions.has_any_configured();

        let decoded: Vec<Result<VcfRefDecoded>> =
            if self.raw_batch.len() > 1 && rayon::current_num_threads() > 1 {
                self.raw_batch
                    .par_iter()
                    .map(|(marker, fmt, cur, hap_props, line)| {
                        decode_vcf_ref_record(
                            marker,
                            *fmt,
                            *cur,
                            *hap_props,
                            line,
                            samples_tbl,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                            has_haploid_cfg,
                        )
                    })
                    .collect()
            } else {
                self.raw_batch
                    .iter()
                    .map(|(marker, fmt, cur, hap_props, line)| {
                        decode_vcf_ref_record(
                            marker,
                            *fmt,
                            *cur,
                            *hap_props,
                            line,
                            samples_tbl,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                            has_haploid_cfg,
                        )
                    })
                    .collect()
            };

        for (_, _, _, _, mut line) in self.raw_batch.drain(..) {
            line.clear();
            self.line_pool.push(line);
        }
        for item in decoded {
            let dec = item?;
            if let Some((out_s, pos)) = dec.first_het_warn
                && !self.warned_ref_het
            {
                self.warned_ref_het = true;
                log::warn!(
                    "Sanitizing heterozygous genotype in hemizygous reference sample {} at pos {} (keeping first allele)",
                    self.stream.samples.id(out_s),
                    pos
                );
            }
            self.seq_coder.push_marker_with_flags(
                dec.marker,
                &dec.counts,
                &dec.haps,
                dec.missing_mask,
                dec.haploid_gt_mask,
            );
        }
        Ok(true)
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_vcf_ref_record(
    marker: &MarkerMeta,
    fmt: FormatIndices,
    mut cur: usize,
    hap_props: Option<crate::core::HaploidRegionProps>,
    line: &[u8],
    samples_tbl: &SampleTable,
    unfiltered_n_samples: usize,
    all_samples_included: bool,
    included_sample_mask: &[bool],
    has_haploid_cfg: bool,
) -> Result<VcfRefDecoded> {
    let gt_idx = fmt.gt.ok_or_else(|| {
        anyhow::anyhow!("reference VCF record at pos {} lacks GT field", marker.pos)
    })?;
    let n_out = samples_tbl.len();
    let n_alleles = marker.n_alleles as usize;
    let is_haploid = hap_props.is_some();
    let is_female_absent = hap_props.is_some_and(|p| p.is_female_absent());
    let is_all_1n = hap_props.is_some_and(|p| p.is_all_1n());
    let mut haps = Vec::with_capacity(n_out * 2);
    let mut counts = vec![0usize; n_alleles];
    let mut missing_mask: Option<crate::core::BitArray> = None;
    let mut haploid_gt_mask: Option<crate::core::BitArray> = None;
    let mut first_het_warn: Option<(usize, u32)> = None;

    let fast_gt0 = all_samples_included && marker.n_alleles == 2 && gt_idx == 0;
    if fast_gt0 && samples_tbl.is_all_diploid() && !is_haploid {
        for out_s in 0..n_out {
            let (a1, a2, is_p) = match try_scan_biallelic_diploid_gt0(line, &mut cur) {
                Some(v) => v,
                None => {
                    let cell = next_tab_slice(line, &mut cur)?;
                    let gt = extract_colon_subfield(cell, 0);
                    parse_gt_subfield(gt, 2, true)?
                }
            };
            if a1 < 0 || a2 < 0 || (!is_p && a1 != a2) {
                bail!(
                    "reference VCF record at pos {} contains unphased het or missing genotype for sample {}",
                    marker.pos,
                    samples_tbl.id(out_s)
                );
            }
            let u1 = a1 as u8;
            let u2 = a2 as u8;
            haps.push(u1);
            haps.push(u2);
            counts[u1 as usize] += 1;
            counts[u2 as usize] += 1;
        }
    } else {
        let mut out_s = 0usize;
        for &included in included_sample_mask.iter().take(unfiltered_n_samples) {
            if !all_samples_included && !included {
                let _ = next_tab_slice(line, &mut cur)?;
                continue;
            }
            let is_dip = samples_tbl.is_diploid(out_s) || has_haploid_cfg;
            let (a1, a2, is_p, is_single_allele_gt) = if fast_gt0
                && let Some(v) = try_scan_biallelic_any_gt0(line, &mut cur, is_dip)
            {
                v
            } else {
                let cell = next_tab_slice(line, &mut cur)?;
                let gt = extract_colon_subfield(cell, gt_idx);
                let (a1, a2, is_p) = parse_gt_subfield(gt, marker.n_alleles, is_dip)?;
                let single = a1 >= 0 && !gt.contains(&b'|') && !gt.contains(&b'/');
                (a1, a2, is_p, single)
            };
            if is_haploid && is_single_allele_gt {
                haploid_gt_mask
                    .get_or_insert_with(|| crate::core::BitArray::new(n_out))
                    .set(out_s);
            }
            if a1 < 0 || a2 < 0 {
                if is_female_absent && !samples_tbl.is_hemizygous(out_s) {
                    missing_mask
                        .get_or_insert_with(|| crate::core::BitArray::new(n_out))
                        .set(out_s);
                    haps.push(0);
                    haps.push(0);
                    counts[0] += 2;
                    out_s += 1;
                    continue;
                }
                bail!(
                    "reference VCF record at pos {} contains missing genotype for sample {}",
                    marker.pos,
                    samples_tbl.id(out_s)
                );
            }
            let u1 = a1 as u8;
            let mut u2 = a2 as u8;
            if is_haploid
                && (is_all_1n
                    || samples_tbl.is_hemizygous(out_s)
                    || (is_female_absent && !samples_tbl.is_female(out_s)))
                && u1 != u2
            {
                if first_het_warn.is_none() {
                    first_het_warn = Some((out_s, marker.pos));
                }
                u2 = u1;
            } else if !is_p && u1 != u2 {
                bail!(
                    "reference VCF record at pos {} contains unphased heterozygous genotype for sample {}",
                    marker.pos,
                    samples_tbl.id(out_s)
                );
            }
            haps.push(u1);
            haps.push(u2);
            counts[u1 as usize] += 1;
            counts[u2 as usize] += 1;
            out_s += 1;
        }
    }
    if cur <= line.len() {
        bail!(
            "too many sample columns in reference VCF record at pos {}",
            marker.pos
        );
    }

    Ok(VcfRefDecoded {
        marker: marker.clone(),
        haps,
        counts,
        missing_mask: missing_mask.map(Arc::new),
        haploid_gt_mask: haploid_gt_mask.map(Arc::new),
        first_het_warn,
    })
}

impl RefRecordIter for VcfRefReader {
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
            match self.fill_coder_batch() {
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

/// Zero-copy `&[u8]` VCF / `.vcf.gz` reader for genotype likelihoods (`GL`/`PL`).
pub struct VcfGlReader {
    stream: VcfLineStream,
    pedigree: Option<Pedigree>,
    quantizer: PlQuantizer,
    decoded_queue: VecDeque<GlMarkerRecord>,
    raw_batch: Vec<(MarkerMeta, FormatIndices, usize, Vec<u8>)>,
    line_pool: Vec<Vec<u8>>,
}

#[derive(Default)]
struct VcfGlDecodeScratch {
    gl_vals: Vec<Option<f64>>,
    pl_vals: Vec<Option<i32>>,
}

impl VcfGlReader {
    /// Opens a `GL`/`PL` VCF or `.vcf.gz` file (`gl=` mode).
    pub fn open_gl(path: &Path, maxlr: f32) -> Result<Self> {
        Self::open_with(
            path,
            new_shared_chrom_ids(),
            ExcludeFilters::default(),
            None,
            maxlr,
        )
    }

    /// Opens a `GL`/`PL` VCF or `.vcf.gz` file with full options.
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

    /// Opens a `GL`/`PL` VCF or `.vcf.gz` file with explicit `IoOptions` (supporting `O_DIRECT`).
    pub fn open_with_io(
        path: &Path,
        chrom_ids: SharedChromIds,
        filters: ExcludeFilters,
        ped_path: Option<&Path>,
        maxlr: f32,
        io_opts: IoOptions,
    ) -> Result<Self> {
        let mut stream = VcfLineStream::open(path, chrom_ids, filters, false, io_opts)?;
        let pedigree = load_optional_pedigree(ped_path, &mut stream.samples)?;
        Ok(Self {
            stream,
            pedigree,
            quantizer: PlQuantizer::new(maxlr),
            decoded_queue: VecDeque::with_capacity(256),
            raw_batch: Vec::with_capacity(256),
            line_pool: Vec::new(),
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
        build_gl_matrix(&recs, Arc::clone(&self.stream.samples))
    }

    fn fill_decoded_queue(&mut self) -> Result<()> {
        const MAX_BATCH_RECS: usize = 256;
        const MAX_BATCH_BYTES: usize = 32 * 1024 * 1024;

        self.raw_batch.clear();
        let mut batch_bytes = 0usize;
        while self.raw_batch.len() < MAX_BATCH_RECS && batch_bytes < MAX_BATCH_BYTES {
            let Some((marker, fmt, cur)) = self.stream.next_accepted_line()? else {
                break;
            };
            let line = std::mem::replace(
                &mut self.stream.line_buf,
                self.line_pool.pop().unwrap_or_default(),
            );
            batch_bytes += line.len();
            self.raw_batch.push((marker, fmt, cur, line));
        }

        if self.raw_batch.is_empty() {
            return Ok(());
        }

        let n_out = self.stream.samples.len();
        let unfiltered_n_samples = self.stream.unfiltered_n_samples;
        let all_samples_included = self.stream.all_samples_included;
        let included_sample_mask = &self.stream.included_sample_mask;
        let quantizer = &self.quantizer;

        let decoded: Vec<Result<GlMarkerRecord>> =
            if self.raw_batch.len() > 1 && rayon::current_num_threads() > 1 {
                self.raw_batch
                    .par_iter()
                    .map_init(VcfGlDecodeScratch::default, |scratch, (marker, fmt, cur, line)| {
                        decode_vcf_gl_record(
                            marker,
                            *fmt,
                            *cur,
                            line,
                            n_out,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                            quantizer,
                            scratch,
                        )
                    })
                    .collect()
            } else {
                let mut scratch = VcfGlDecodeScratch::default();
                self.raw_batch
                    .iter()
                    .map(|(marker, fmt, cur, line)| {
                        decode_vcf_gl_record(
                            marker,
                            *fmt,
                            *cur,
                            line,
                            n_out,
                            unfiltered_n_samples,
                            all_samples_included,
                            included_sample_mask,
                            quantizer,
                            &mut scratch,
                        )
                    })
                    .collect()
            };

        for (_, _, _, mut line) in self.raw_batch.drain(..) {
            line.clear();
            self.line_pool.push(line);
        }

        for rec in decoded {
            self.decoded_queue.push_back(rec?);
        }
        Ok(())
    }
}

impl GlRecordIter for VcfGlReader {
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
fn decode_vcf_gl_record(
    marker: &MarkerMeta,
    fmt: FormatIndices,
    mut cur: usize,
    line: &[u8],
    n_out: usize,
    unfiltered_n_samples: usize,
    all_samples_included: bool,
    included_sample_mask: &[bool],
    quantizer: &PlQuantizer,
    scratch: &mut VcfGlDecodeScratch,
) -> Result<GlMarkerRecord> {
    if fmt.gl.is_none() && fmt.pl.is_none() {
        bail!(
            "VCF record at pos {} lacks required GL/PL FORMAT field",
            marker.pos
        );
    }

    let n_alleles = marker.n_alleles as usize;
    let n_gt = crate::core::n_genotypes(marker.n_alleles) as usize;
    let mut pls = vec![0u8; n_out * n_gt];

    if scratch.gl_vals.len() < n_gt {
        scratch.gl_vals.resize(n_gt, None);
    }
    if scratch.pl_vals.len() < n_gt {
        scratch.pl_vals.resize(n_gt, None);
    }

    let mut out_s = 0usize;
    for &included in included_sample_mask.iter().take(unfiltered_n_samples) {
        let cell = next_tab_slice(line, &mut cur)?;
        if !all_samples_included && !included {
            continue;
        }

        let dst = &mut pls[out_s * n_gt..(out_s + 1) * n_gt];
        // Prefer GL over PL when both are present, matching beagle4/vcf/VcfRecord.java:300
        if let Some(gl_idx) = fmt.gl {
            let gl_tok = extract_colon_subfield(cell, gl_idx);
            parse_gl_tokens(
                gl_tok,
                marker.pos,
                n_alleles,
                n_gt,
                quantizer,
                &mut scratch.gl_vals[..n_gt],
                dst,
            )?;
        } else if let Some(pl_idx) = fmt.pl {
            let pl_tok = extract_colon_subfield(cell, pl_idx);
            parse_pl_tokens(
                pl_tok,
                marker.pos,
                n_alleles,
                n_gt,
                quantizer,
                &mut scratch.pl_vals[..n_gt],
                dst,
            )?;
        }
        out_s += 1;
    }
    if cur <= line.len() {
        bail!("too many sample columns in GL VCF record at pos {}", marker.pos);
    }

    Ok(GlMarkerRecord {
        marker: marker.clone(),
        pls,
    })
}

#[inline]
fn parse_ascii_i32(sub: &[u8]) -> Option<i32> {
    if sub.is_empty() {
        return None;
    }
    let (neg, digits) = if sub[0] == b'-' {
        (true, &sub[1..])
    } else {
        (false, sub)
    };
    if digits.is_empty() || digits.len() > 9 {
        return None;
    }
    let mut val = 0i32;
    for &b in digits {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        val = val * 10 + i32::from(d);
    }
    Some(if neg { -val } else { val })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn parse_likelihood_tokens<T: Copy>(
    kind: &str,
    pos: u32,
    tok: &[u8],
    n_alleles: usize,
    n_gt: usize,
    vals_scratch: &mut [Option<T>],
    out_pls: &mut [u8],
    parse_val: impl Fn(&[u8]) -> Result<T>,
    quantize: impl FnOnce(&[Option<T>], usize, &mut [u8]),
) -> Result<()> {
    if tok.is_empty() || tok == b"." {
        out_pls.fill(0);
        return Ok(());
    }
    let mut k = 0usize;
    let mut start = 0usize;
    while start <= tok.len() {
        let end = memchr(b',', &tok[start..]).map_or(tok.len(), |rel| start + rel);
        if k >= n_gt {
            bail!("too many {kind} subfields at pos {pos} (expected {n_gt})");
        }
        let sub = &tok[start..end];
        vals_scratch[k] = if sub.is_empty() || sub == b"." {
            None
        } else {
            Some(parse_val(sub)?)
        };
        k += 1;
        if end == tok.len() {
            break;
        }
        start = end + 1;
    }
    if k == 0 {
        out_pls.fill(0);
        return Ok(());
    }
    if k != n_gt && !(n_alleles >= 2 && k == n_alleles) {
        bail!("unexpected number of {kind} subfields at pos {pos}: got {k}, expected {n_gt}");
    }
    quantize(&vals_scratch[..k], n_alleles, out_pls);
    Ok(())
}

#[inline]
fn parse_gl_tokens(
    tok: &[u8],
    pos: u32,
    n_alleles: usize,
    n_gt: usize,
    quantizer: &PlQuantizer,
    gl_scratch: &mut [Option<f64>],
    out_pls: &mut [u8],
) -> Result<()> {
    parse_likelihood_tokens(
        "GL",
        pos,
        tok,
        n_alleles,
        n_gt,
        gl_scratch,
        out_pls,
        |sub| {
            lexical_core::parse(sub)
                .map_err(|_| anyhow::anyhow!("invalid GL float {:?}", std::str::from_utf8(sub)))
        },
        |gls, na, out| quantizer.quantize_opt_gls(gls, na, out),
    )
}

#[inline]
fn parse_pl_tokens(
    tok: &[u8],
    pos: u32,
    n_alleles: usize,
    n_gt: usize,
    quantizer: &PlQuantizer,
    pl_scratch: &mut [Option<i32>],
    out_pls: &mut [u8],
) -> Result<()> {
    parse_likelihood_tokens(
        "PL",
        pos,
        tok,
        n_alleles,
        n_gt,
        pl_scratch,
        out_pls,
        |sub| {
            if let Some(v) = parse_ascii_i32(sub) {
                Ok(v)
            } else {
                lexical_core::parse(sub)
                    .map_err(|_| anyhow::anyhow!("invalid PL integer {:?}", std::str::from_utf8(sub)))
            }
        },
        |pls, na, out| quantizer.quantize_opt_pls(pls, na, out),
    )
}

/// Lookup table `0..=200` formatted like Beagle `DecimalFormat("#.##")` (`"0"`, `"0.01"`, `"0.1"`, `"1"`, `"2"`).
fn ds_lut() -> &'static [String; 201] {
    static LUT: LazyLock<[String; 201]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            let whole = i / 100;
            let frac = i % 100;
            if frac == 0 {
                format!("{whole}")
            } else if frac.is_multiple_of(10) {
                format!("{whole}.{}", frac / 10)
            } else {
                format!("{whole}.{frac:02}")
            }
        })
    });
    &LUT
}

/// Precomputed 804-entry byte-token LUT for biallelic diploid `\tGT:DS` cells:
/// `gt_code = (a1 << 1) | a2` in `0..4` (`"\t0|0:"`, `"\t0|1:"`, `"\t1|0:"`, `"\t1|1:"`),
/// `ds_idx` in `0..=200`, stored as zero-padded `([u8; 16], len)`.
fn diploid_biallelic_ds_lut() -> &'static [([u8; 16], u8); 804] {
    static LUT: LazyLock<[([u8; 16], u8); 804]> = LazyLock::new(|| {
        let ds_vals = ds_lut();
        let prefixes: [&[u8; 5]; 4] = [b"\t0|0:", b"\t0|1:", b"\t1|0:", b"\t1|1:"];
        std::array::from_fn(|idx| {
            let gt_code = idx / 201;
            let ds_idx = idx % 201;
            let ds_bytes = ds_vals[ds_idx].as_bytes();
            let mut buf = [0u8; 16];
            buf[..5].copy_from_slice(prefixes[gt_code]);
            buf[5..5 + ds_bytes.len()].copy_from_slice(ds_bytes);
            (buf, (5 + ds_bytes.len()) as u8)
        })
    });
    &LUT
}

/// Computes VCF/BCF reference span `rlen` (`>= 1`) from `POS`, optional `END`, and `REF` length.
#[inline]
pub fn site_rlen(pos: u32, end_pos: i32, ref_len: usize) -> u32 {
    if end_pos >= pos as i32 {
        (end_pos - pos as i32 + 1) as u32
    } else {
        ref_len.max(1) as u32
    }
}

/// Metadata slice for zero-allocation VCF/BCF formatting in the fused emitter/writer pipeline.
#[derive(Debug, Clone, Copy)]
pub struct RawSiteMeta<'a> {
    pub chrom_idx: u16,
    pub chrom: &'a str,
    pub pos: u32,
    pub end_pos: i32,
    pub id: &'a str,
    pub ref_allele: &'a str,
    pub alt_raw: &'a str,
    pub n_alleles: usize,
    pub af: &'a [f32],
    pub dr2: f32,
    pub allele_dr2: &'a [f32],
    pub imputed: bool,
    pub raw_meta: Option<&'a str>,
}

/// Thread-local reusable buffers for fused VCF formatting + BGZF compression.
pub struct VcfWorkerBufs {
    line_buf: Vec<u8>,
    sample_scratch: Vec<u8>,
    stage: Vec<u8>,
    comp: BgzfCompressor,
}

impl VcfWorkerBufs {
    fn new(is_bgzip: bool, level: BgzfLevel, n_samples: usize) -> Self {
        let stage_cap = if is_bgzip { BGZF_MAX_BLOCK_SIZE } else { 0 };
        let scratch_len = n_samples.saturating_mul(10).saturating_add(64);
        Self {
            line_buf: Vec::with_capacity(128 + n_samples.min(4096) * 10),
            sample_scratch: vec![0u8; scratch_len],
            stage: Vec::with_capacity(stage_cap),
            comp: new_bgzf_compressor(level),
        }
    }
}

/// Shareable VCF formatting, QC, and BGZF compression descriptor used by worker threads
/// in the fused `emit -> format -> BGZF compress` pipeline.
#[derive(Clone)]
pub struct VcfFusedEncoder {
    samples: Arc<SampleTable>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    is_bgzip: bool,
    level: BgzfLevel,
}

impl VcfFusedEncoder {
    /// Allocates reusable formatting and BGZF staging buffers sized for one worker thread.
    pub fn new_worker_bufs(&self) -> VcfWorkerBufs {
        VcfWorkerBufs::new(self.is_bgzip, self.level, self.samples.len())
    }

    #[inline]
    pub fn passes_raw_qc(&self, has_alt: bool, dr2: f32, af: &[f32]) -> bool {
        passes_site_qc(dr2, self.min_dr2, has_alt, af, self.min_maf)
    }

    /// Formats and BGZF-compresses (or appends plain) a raw emitted site from flat worker slabs.
    /// Returns `Some((uncompressed_bytes, site_index_record))` if written, or `None` if filtered by QC.
    pub fn encode_raw_site(
        &self,
        meta: &RawSiteMeta<'_>,
        hap_alleles: &[u8],
        dosages: Option<&[f32]>,
        bufs: &mut VcfWorkerBufs,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u64, SiteIndexRecord)>> {
        let has_alt = meta.n_alleles > 1 && meta.alt_raw != ".";
        if !self.passes_raw_qc(has_alt, meta.dr2, meta.af) {
            return Ok(None);
        }

        let n_samples = self.samples.len();
        if hap_alleles.len() != 2 * n_samples {
            bail!(
                "site {}:{}: expected {} hap alleles, got {}",
                meta.chrom,
                meta.pos,
                2 * n_samples,
                hap_alleles.len()
            );
        }

        let idx_rec = SiteIndexRecord {
            chrom_idx: meta.chrom_idx,
            pos: meta.pos,
            rlen: site_rlen(meta.pos, meta.end_pos, meta.ref_allele.len()),
            rel_coffset: out.len() as u64,
            uoffset: bufs.stage.len() as u16,
        };

        bufs.line_buf.clear();
        format_raw_vcf_prefix(
            meta,
            self.write_ds,
            self.write_ap,
            self.write_gp,
            dosages.is_some(),
            false,
            false,
            &mut bufs.line_buf,
        );

        let emit_ds = self.write_ds && dosages.is_some() && has_alt;
        if meta.n_alleles == 2
            && has_alt
            && self.samples.is_all_diploid()
            && emit_ds
            && !self.write_ap
            && !self.write_gp
            && memchr(u8::MAX, hap_alleles).is_none()
        {
            let sample_len = format_biallelic_diploid_ds_into_scratch(
                hap_alleles,
                dosages,
                n_samples,
                &mut bufs.sample_scratch,
            );
            let uncomp = (bufs.line_buf.len() + sample_len) as u64;
            if self.is_bgzip {
                append_slice_as_bgzf(&bufs.line_buf, &mut bufs.stage, &mut bufs.comp, out)?;
                append_slice_as_bgzf(
                    &bufs.sample_scratch[..sample_len],
                    &mut bufs.stage,
                    &mut bufs.comp,
                    out,
                )?;
            } else {
                out.extend_from_slice(&bufs.line_buf);
                out.extend_from_slice(&bufs.sample_scratch[..sample_len]);
            }
            return Ok(Some((uncomp, idx_rec)));
        }

        format_raw_sample_cells(
            meta.chrom,
            meta.pos,
            meta.n_alleles,
            has_alt,
            &self.samples,
            hap_alleles,
            dosages,
            None,
            None,
            self.write_ds,
            self.write_ap,
            self.write_gp,
            &mut bufs.line_buf,
        )?;
        bufs.line_buf.push(b'\n');
        let uncomp = bufs.line_buf.len() as u64;
        if self.is_bgzip {
            append_slice_as_bgzf(&bufs.line_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        } else {
            out.extend_from_slice(&bufs.line_buf);
        }
        Ok(Some((uncomp, idx_rec)))
    }

    /// Formats and compresses a general `ImputedSiteSummary` (used for `exact`, `AP`, `GP`, or haploid cohorts).
    pub fn encode_site_summary(
        &self,
        site: &ImputedSiteSummary,
        bufs: &mut VcfWorkerBufs,
        out: &mut Vec<u8>,
    ) -> Result<Option<(u64, SiteIndexRecord)>> {
        let has_alt = !site.alt_alleles.is_empty();
        if !self.passes_raw_qc(has_alt, site.dr2, &site.af) {
            return Ok(None);
        }
        let idx_rec = SiteIndexRecord {
            chrom_idx: site.chrom_idx,
            pos: site.pos,
            rlen: site_rlen(site.pos, site.end_pos, site.ref_allele.len()),
            rel_coffset: out.len() as u64,
            uoffset: bufs.stage.len() as u16,
        };
        bufs.line_buf.clear();
        format_vcf_record(
            site,
            &self.samples,
            self.write_ds,
            self.write_ap,
            self.write_gp,
            &mut bufs.line_buf,
        )?;
        let uncomp = bufs.line_buf.len() as u64;
        if self.is_bgzip {
            append_slice_as_bgzf(&bufs.line_buf, &mut bufs.stage, &mut bufs.comp, out)?;
        } else {
            out.extend_from_slice(&bufs.line_buf);
        }
        Ok(Some((uncomp, idx_rec)))
    }

    /// Flushes any partial trailing BGZF block from `bufs.stage` into `out`.
    pub fn finish_chunk(&self, bufs: &mut VcfWorkerBufs, out: &mut Vec<u8>) -> Result<()> {
        if self.is_bgzip {
            flush_stage_as_bgzf(&mut bufs.stage, &mut bufs.comp, out)?;
        }
        Ok(())
    }
}

/// Lookup table `0..=100` formatted like Beagle `R2_VALS` (`"0.00"`..`"1.00"`).
fn r2_lut() -> &'static [String; 101] {
    static LUT: LazyLock<[String; 101]> =
        LazyLock::new(|| std::array::from_fn(|i| format!("{:.2}", (i as f64) / 100.0)));
    &LUT
}

/// Streaming BGZIP-compressed (or plain `.vcf`) imputed/phased VCF 4.2 writer.
pub struct VcfImputedWriter {
    sink: Option<IndexedStreamSink>,
    out_path: std::path::PathBuf,
    samples: Option<Arc<SampleTable>>,
    chrom_ids: ChromIds,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    min_dr2: f32,
    min_maf: f32,
    n_threads: usize,
    bgzf_level: u8,
    write_index: bool,
    csi_index: bool,
    io_opts: IoOptions,
    source: String,
    header_meta: Option<Arc<VcfHeaderMeta>>,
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
            chrom_ids: ChromIds::new(),
            write_ds,
            write_ap,
            write_gp,
            min_dr2,
            min_maf,
            n_threads: n_threads.max(1),
            bgzf_level: 4,
            write_index: true,
            csi_index: false,
            io_opts: IoOptions::default(),
            source: "beaglers".to_owned(),
            header_meta: None,
            line_buf: Vec::with_capacity(64 * 1024),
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

    /// Configures on-the-fly `.tbi` / `.csi` index generation (`write_index = true` by default).
    pub fn with_indexing(mut self, write_index: bool, csi_index: bool) -> Self {
        self.write_index = write_index;
        self.csi_index = csi_index;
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

    /// Writes already-formatted VCF lines (each ending with `\n`) in fused parallel BGZF chunks.
    pub fn write_raw_lines_batch(&mut self, lines: &[&[u8]]) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if lines.is_empty() {
            return Ok(());
        }
        let sink = self
            .sink
            .as_mut()
            .context("VcfImputedWriter::write_header must be called before write_raw_lines_batch")?;

        let is_bgzip = sink.is_bgzip();
        let level = sink.compression_level();
        let est_total: usize = lines.iter().map(|r| r.len()).sum();
        let est_row = est_total.div_ceil(lines.len().max(1)).max(128);

        let (chunks, uncomp_bytes) = {
            let _fmt_prof = profiler::guard_vcf_fmt_bgzf();
            encode_parallel_vcf_chunks(
                lines,
                self.n_threads,
                is_bgzip,
                level,
                est_row,
                est_total,
                |&row, buf| {
                    buf.extend_from_slice(row);
                    Ok(())
                },
                |&row| parse_vcf_line_coords(row),
            )?
        };

        profiler::add_uncompressed_bytes_out(uncomp_bytes);
        sink.send_parallel_chunks_indexed(chunks)?;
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
                raw_meta: mt.meta_raw(m).map(str::to_owned),
            });
        }
        self.write_sites_batch(&batch)?;
        self.finish()
    }

    #[inline]
    fn passes_qc(&self, site: &ImputedSiteSummary) -> bool {
        passes_site_qc(
            site.dr2,
            self.min_dr2,
            !site.alt_alleles.is_empty(),
            &site.af,
            self.min_maf,
        )
    }
}

impl ImputedWriter for VcfImputedWriter {
    fn write_header(&mut self, samples: &SampleTable, chrom_ids: &ChromIds) -> Result<()> {
        let _prof = profiler::guard_output_write();
        if let Some(parent) = self.out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let is_gz = self
            .out_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gz") || e.eq_ignore_ascii_case("bgz"));
        let index_cfg = (is_gz && self.write_index).then_some((
            if self.csi_index {
                IndexFormat::VcfCsi
            } else {
                IndexFormat::Tbi
            },
            0,
        ));
        let mut sink = IndexedStreamSink::create(
            &self.out_path,
            self.io_opts,
            is_gz,
            self.bgzf_level,
            index_cfg,
            chrom_ids.clone(),
        )?;

        let mut hdr = String::with_capacity(1024 + chrom_ids.len() * 32 + samples.len() * 12);
        hdr.push_str("##fileformat=VCFv4.2\n");
        hdr.push_str(&format!("##source=\"{}\"\n", self.source));
        for cidx in 0..chrom_ids.len() {
            hdr.push_str(&format!("##contig=<ID={}>\n", chrom_ids.id(cidx as u16)));
        }
        if let Some(ref hm) = self.header_meta {
            hdr.push_str("##FILTER=<ID=PASS,Description=\"All filters passed\">\n");
            for f in &hm.filters {
                hdr.push_str(&f.format_vcf_line(None));
            }
            hdr.push_str("##INFO=<ID=END,Number=1,Type=Integer,Description=\"End position of the variant described in this record\">\n");
        }
        if self.write_ds {
            hdr.push_str(
                "##INFO=<ID=AF,Number=A,Type=Float,Description=\"Estimated ALT Allele Frequencies\">\n",
            );
            hdr.push_str(
                "##INFO=<ID=DR2,Number=A,Type=Float,Description=\"Dosage R-Squared: estimated squared correlation between estimated REF dose [P(RA) + 2*P(RR)] and true REF dose\">\n",
            );
            hdr.push_str("##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed marker\">\n");
        }
        if let Some(ref hm) = self.header_meta {
            for info in &hm.infos {
                hdr.push_str(&info.format_vcf_line(None));
            }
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

        profiler::add_uncompressed_bytes_out(hdr.len() as u64);
        sink.write_header_bytes(hdr.as_bytes())?;
        self.sink = Some(sink);
        self.samples = Some(Arc::new(samples.clone()));
        self.chrom_ids = chrom_ids.clone();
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
        profiler::add_uncompressed_bytes_out(self.line_buf.len() as u64);
        let cidx = self.chrom_ids.get_or_insert(&site.chrom)?;
        let rlen = site_rlen(site.pos, site.end_pos, site.ref_allele.len());
        self.sink.as_mut().unwrap().write_single_record(
            &self.line_buf,
            cidx,
            &site.chrom,
            site.pos,
            rlen,
        )?;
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

        let sink = self.sink.as_mut().unwrap();
        let is_bgzip = sink.is_bgzip();
        let level = sink.compression_level();
        let write_ds = self.write_ds;
        let write_ap = self.write_ap;
        let write_gp = self.write_gp;
        let est_row = 128 + samples.len() * 10;
        let est_total = filtered.len().saturating_mul(est_row);

        let (chunks, uncomp_bytes) = {
            let _fmt_prof = profiler::guard_vcf_fmt_bgzf();
            encode_parallel_vcf_chunks(
                &filtered,
                self.n_threads,
                is_bgzip,
                level,
                est_row,
                est_total,
                |&site, buf| format_vcf_record(site, samples, write_ds, write_ap, write_gp, buf),
                |&site| {
                    (
                        site.chrom_idx,
                        Some(site.chrom.clone()),
                        site.pos,
                        site_rlen(site.pos, site.end_pos, site.ref_allele.len()),
                    )
                },
            )?
        };

        profiler::add_uncompressed_bytes_out(uncomp_bytes);
        sink.send_parallel_chunks_indexed(chunks)?;
        self.written_sites += filtered.len();
        Ok(())
    }

    fn fused_encoder(&self) -> Option<crate::io::FusedEncoder> {
        let samples = self.samples.as_ref()?.clone();
        let sink = self.sink.as_ref()?;
        Some(crate::io::FusedEncoder::Vcf(VcfFusedEncoder {
            samples,
            write_ds: self.write_ds,
            write_ap: self.write_ap,
            write_gp: self.write_gp,
            min_dr2: self.min_dr2,
            min_maf: self.min_maf,
            is_bgzip: sink.is_bgzip(),
            level: sink.compression_level(),
        }))
    }

    fn write_preencoded_chunk(&mut self, chunk: crate::io::PreencodedChunk) -> Result<()> {
        // Wall-clock emission + formatting time is apportioned once per fused window via
        // `profiler::record_fused_window_timings`; `send_preencoded_chunk` tracks `io_wait_s`.
        self.skipped_qc += chunk.skipped_qc;
        self.written_sites += chunk.written_sites;
        if chunk.uncomp_bytes > 0 {
            profiler::add_uncompressed_bytes_out(chunk.uncomp_bytes);
        }
        let sink = self
            .sink
            .as_mut()
            .context("VcfImputedWriter::write_header must be called before writing chunks")?;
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn format_vcf_info_and_format(
    has_alt: bool,
    n_alt: usize,
    end_pos: i32,
    imputed: bool,
    af: &[f32],
    dr2: f32,
    allele_dr2: &[f32],
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    has_dosage_payload: bool,
    has_ap: bool,
    has_gp: bool,
    raw_meta: Option<&str>,
    ibuf: &mut itoa::Buffer,
    out: &mut Vec<u8>,
) {
    let has_dosage = write_ds && has_dosage_payload;
    let extra_info = match raw_meta {
        None => {
            if has_dosage {
                out.extend_from_slice(b"\t.\tPASS\t");
            } else {
                out.extend_from_slice(b"\t.\t.\t");
            }
            None
        }
        Some(raw) => {
            let (q, f, extra) = crate::io::vcf_meta::split_raw_meta_triple(raw);
            let eff_flt = if f != "." {
                f
            } else if has_dosage {
                "PASS"
            } else {
                "."
            };
            out.push(b'\t');
            out.extend_from_slice(q.as_bytes());
            out.push(b'\t');
            out.extend_from_slice(eff_flt.as_bytes());
            out.push(b'\t');
            (!extra.is_empty() && extra != ".").then_some(extra)
        }
    };
    let mut wrote_any = false;
    if !has_alt {
        if end_pos >= 0 {
            out.extend_from_slice(b"END=");
            out.extend_from_slice(ibuf.format(end_pos).as_bytes());
            wrote_any = true;
        }
        if imputed {
            if wrote_any {
                out.push(b';');
            }
            out.extend_from_slice(b"IMP");
            wrote_any = true;
        }
    } else if has_dosage {
        let r2_vals = r2_lut();
        for a in 0..n_alt {
            let d = allele_dr2.get(a).copied().unwrap_or(dr2);
            let dr2_pct = (d.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
            out.extend_from_slice(if a == 0 { b"DR2=" } else { b"," });
            out.extend_from_slice(r2_vals[dr2_pct.min(100)].as_bytes());
        }
        for a in 0..n_alt {
            let af_val = af.get(a).copied().unwrap_or(0.0);
            let af_f64 = if af_val <= 0.0 { 0.0_f64 } else { af_val as f64 };
            out.extend_from_slice(if a == 0 { b";AF=" } else { b"," });
            write_fixed_4dp(out, af_f64);
        }
        if end_pos >= 0 {
            out.extend_from_slice(b";END=");
            out.extend_from_slice(ibuf.format(end_pos).as_bytes());
        }
        if imputed {
            out.extend_from_slice(b";IMP");
        }
        wrote_any = true;
    } else {
        if end_pos >= 0 {
            out.extend_from_slice(b"END=");
            out.extend_from_slice(ibuf.format(end_pos).as_bytes());
            wrote_any = true;
        }
        if imputed {
            if wrote_any {
                out.push(b';');
            }
            out.extend_from_slice(b"IMP");
            wrote_any = true;
        }
    }
    if let Some(extra) = extra_info {
        if wrote_any {
            out.push(b';');
        }
        out.extend_from_slice(extra.as_bytes());
    } else if !wrote_any {
        out.push(b'.');
    }

    let emit_ds = has_dosage && has_alt;
    let emit_ap = emit_ds && write_ap && has_ap;
    let emit_gp = emit_ds && write_gp && has_gp;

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

/// Zero-allocation prefix formatter for raw marker metadata (`CHROM..FORMAT`, without trailing `\t` or `\n`).
#[allow(clippy::too_many_arguments)]
pub fn format_raw_vcf_prefix(
    meta: &RawSiteMeta<'_>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    has_dosage_payload: bool,
    has_ap: bool,
    has_gp: bool,
    out: &mut Vec<u8>,
) {
    let mut ibuf = itoa::Buffer::new();
    out.extend_from_slice(meta.chrom.as_bytes());
    out.push(b'\t');
    out.extend_from_slice(ibuf.format(meta.pos).as_bytes());
    out.push(b'\t');
    if meta.id.is_empty() {
        out.push(b'.');
    } else {
        out.extend_from_slice(meta.id.as_bytes());
    }
    out.push(b'\t');
    out.extend_from_slice(meta.ref_allele.as_bytes());
    out.push(b'\t');
    let has_alt = meta.n_alleles > 1 && meta.alt_raw != ".";
    if !has_alt {
        out.push(b'.');
    } else {
        out.extend_from_slice(meta.alt_raw.as_bytes());
    }
    format_vcf_info_and_format(
        has_alt,
        meta.n_alleles.saturating_sub(1),
        meta.end_pos,
        meta.imputed,
        meta.af,
        meta.dr2,
        meta.allele_dr2,
        write_ds,
        write_ap,
        write_gp,
        has_dosage_payload,
        has_ap,
        has_gp,
        meta.raw_meta,
        &mut ibuf,
        out,
    );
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
    let has_alt = !site.alt_alleles.is_empty();
    let has_dosage_payload = site.dosages.is_some() || site.hap_allele_probs.is_some();
    let has_ap = site.hap_allele_probs.is_some();
    let has_gp = site.genotype_probs.is_some() || site.hap_allele_probs.is_some();
    format_vcf_info_and_format(
        has_alt,
        site.alt_alleles.len(),
        site.end_pos,
        site.imputed,
        &site.af,
        site.dr2,
        &site.allele_dr2,
        write_ds,
        write_ap,
        write_gp,
        has_dosage_payload,
        has_ap,
        has_gp,
        site.raw_meta.as_deref(),
        &mut ibuf,
        out,
    );
}

fn parse_vcf_line_coords(row: &[u8]) -> (u16, Option<String>, u32, u32) {
    let mut cur = 0usize;
    let Ok(chrom_b) = next_tab_slice(row, &mut cur) else {
        return (0, None, 1, 1);
    };
    let Ok(pos_b) = next_tab_slice(row, &mut cur) else {
        return (0, None, 1, 1);
    };
    let Ok(_id_b) = next_tab_slice(row, &mut cur) else {
        return (0, None, 1, 1);
    };
    let Ok(ref_b) = next_tab_slice(row, &mut cur) else {
        return (0, None, 1, 1);
    };
    let chrom = std::str::from_utf8(chrom_b).unwrap_or("").to_owned();
    let pos: u32 = lexical_core::parse(pos_b).unwrap_or(1);
    let mut rlen = ref_b.len().max(1) as u32;
    if next_tab_slice(row, &mut cur).is_ok()
        && next_tab_slice(row, &mut cur).is_ok()
        && next_tab_slice(row, &mut cur).is_ok()
        && let Ok(info_b) = next_tab_slice(row, &mut cur)
        && let Ok(end_pos) = extract_end_from_info(info_b)
        && end_pos >= pos as i32
    {
        rlen = (end_pos - pos as i32 + 1) as u32;
    }
    (0, Some(chrom), pos, rlen)
}

/// Formats and optionally BGZF-compresses `items` into bounded worker-owned output chunks.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn encode_parallel_vcf_chunks<T: Sync, F, M>(
    items: &[T],
    n_threads: usize,
    is_bgzip: bool,
    level: BgzfLevel,
    est_row: usize,
    est_total_cap: usize,
    append_item: F,
    meta_item: M,
) -> Result<(Vec<(Vec<u8>, Vec<BatchSiteIndex>)>, u64)>
where
    F: Fn(&T, &mut Vec<u8>) -> Result<()> + Sync,
    M: Fn(&T) -> (u16, Option<String>, u32, u32) + Sync,
{
    let single_worker = items.len() <= 1 || n_threads <= 1;
    let chunk_len = (262_144 / est_row.max(64)).clamp(1, 64);

    if single_worker {
        let mut total_uncomp = 0u64;
        let mut recs = Vec::with_capacity(if is_bgzip { items.len() } else { 0 });
        let out = if is_bgzip {
            let mut line_buf = Vec::with_capacity(est_row);
            let mut stage = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
            let mut comp = new_bgzf_compressor(level);
            let mut out = Vec::with_capacity((est_total_cap / 3).max(65_536));
            for item in items {
                let (chrom_idx, chrom_name, pos, rlen) = meta_item(item);
                recs.push(BatchSiteIndex {
                    chrom_idx,
                    chrom_name,
                    pos,
                    rlen,
                    rel_coffset: out.len() as u64,
                    uoffset: stage.len() as u16,
                });
                line_buf.clear();
                append_item(item, &mut line_buf)?;
                total_uncomp += line_buf.len() as u64;
                append_slice_as_bgzf(&line_buf, &mut stage, &mut comp, &mut out)?;
            }
            flush_stage_as_bgzf(&mut stage, &mut comp, &mut out)?;
            out
        } else {
            let mut out = Vec::with_capacity(est_total_cap);
            for item in items {
                let before = out.len();
                append_item(item, &mut out)?;
                total_uncomp += (out.len() - before) as u64;
            }
            out
        };
        return Ok((vec![(out, recs)], total_uncomp));
    }

    let parts: Result<Vec<(u64, Vec<u8>, Vec<BatchSiteIndex>)>> = items
        .par_chunks(chunk_len)
        .map(|slice| {
            let mut uncomp = 0u64;
            let mut recs = Vec::with_capacity(if is_bgzip { slice.len() } else { 0 });
            let slice_est = est_total_cap
                .saturating_mul(slice.len())
                .div_ceil(items.len().max(1));
            if is_bgzip {
                let mut line_buf = Vec::with_capacity(est_row);
                let mut stage = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
                let mut comp = new_bgzf_compressor(level);
                let mut out = Vec::with_capacity((slice_est / 3).max(65_536));
                for item in slice {
                    let (chrom_idx, chrom_name, pos, rlen) = meta_item(item);
                    recs.push(BatchSiteIndex {
                        chrom_idx,
                        chrom_name,
                        pos,
                        rlen,
                        rel_coffset: out.len() as u64,
                        uoffset: stage.len() as u16,
                    });
                    line_buf.clear();
                    append_item(item, &mut line_buf)?;
                    uncomp += line_buf.len() as u64;
                    append_slice_as_bgzf(&line_buf, &mut stage, &mut comp, &mut out)?;
                }
                flush_stage_as_bgzf(&mut stage, &mut comp, &mut out)?;
                Ok((uncomp, out, recs))
            } else {
                let mut out = Vec::with_capacity(slice_est);
                for item in slice {
                    let before = out.len();
                    append_item(item, &mut out)?;
                    uncomp += (out.len() - before) as u64;
                }
                Ok((uncomp, out, recs))
            }
        })
        .collect();

    let mut total_uncomp = 0u64;
    let mut chunks = Vec::new();
    for (u, buf, recs) in parts? {
        total_uncomp += u;
        if !buf.is_empty() || !recs.is_empty() {
            chunks.push((buf, recs));
        }
    }
    Ok((chunks, total_uncomp))
}

#[inline]
fn write_fixed_4dp(out: &mut Vec<u8>, v: f64) {
    let mut buf = [0u8; 32];
    let mut cur = Cursor::new(&mut buf[..]);
    let _ = write!(cur, "{v:.4}");
    let len = cur.position() as usize;
    out.extend_from_slice(&buf[..len]);
}
const SIXTEEN_ZERO_CELLS: [u8; 96] = *b"\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0\t0|0:0";
const SIXTEEN_TWO_CELLS: [u8; 96] = *b"\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2\t1|1:2";

#[inline]
#[allow(clippy::too_many_arguments)]
fn format_biallelic_diploid_ds_scalar_range(
    hap_alleles: &[u8],
    ds: &[f32],
    s_start: usize,
    s_end: usize,
    n_samples: usize,
    mut pos: usize,
    lut: &[([u8; 16], u8); 804],
    ds_vals: &[String; 201],
    ibuf: &mut itoa::Buffer,
    scratch: &mut Vec<u8>,
) -> usize {
    for s in s_start..s_end {
        let a1 = hap_alleles[2 * s];
        let a2 = hap_alleles[2 * s + 1];
        let dose = ds[s];
        if a1 == 0 && a2 == 0 && dose <= 0.0 {
            scratch[pos..pos + 6].copy_from_slice(b"\t0|0:0");
            pos += 6;
            continue;
        }
        if a1 == 1 && a2 == 1 && dose >= 2.0 {
            scratch[pos..pos + 6].copy_from_slice(b"\t1|1:2");
            pos += 6;
            continue;
        }
        if a1 <= 1 && a2 <= 1 && dose.is_finite() {
            let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
            let gt_code = ((a1 as usize) << 1) | (a2 as usize);
            let (bytes16, len) = lut[gt_code * 201 + ds_idx];
            scratch[pos..pos + 16].copy_from_slice(&bytes16);
            pos += len as usize;
        } else {
            let rem_min = (n_samples - s).saturating_mul(10).saturating_add(64);
            if pos + rem_min > scratch.len() {
                scratch.resize(pos + rem_min, 0);
            }
            scratch[pos] = b'\t';
            pos += 1;
            if a1 == u8::MAX || a2 == u8::MAX {
                scratch[pos..pos + 4].copy_from_slice(b"./.:");
                pos += 4;
                if dose.is_finite() {
                    let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                    let db = ds_vals[ds_idx].as_bytes();
                    scratch[pos..pos + db.len()].copy_from_slice(db);
                    pos += db.len();
                } else {
                    scratch[pos] = b'.';
                    pos += 1;
                }
            } else {
                let s1 = ibuf.format(a1).as_bytes();
                scratch[pos..pos + s1.len()].copy_from_slice(s1);
                pos += s1.len();
                scratch[pos] = b'|';
                pos += 1;
                let s2 = ibuf.format(a2).as_bytes();
                scratch[pos..pos + s2.len()].copy_from_slice(s2);
                pos += s2.len();
                scratch[pos] = b':';
                pos += 1;
                if dose.is_finite() {
                    let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                    let db = ds_vals[ds_idx].as_bytes();
                    scratch[pos..pos + db.len()].copy_from_slice(db);
                    pos += db.len();
                } else {
                    scratch[pos] = b'.';
                    pos += 1;
                }
            }
        }
    }
    pos
}

#[inline(always)]
fn stamp_16_biallelic_lut(
    hap_32: &[u8],
    ds_idx: &[i32; 16],
    lut: &[([u8; 16], u8); 804],
    scratch: &mut [u8],
    mut pos: usize,
) -> usize {
    for k in 0..16 {
        let a1 = hap_32[2 * k] as usize;
        let a2 = hap_32[2 * k + 1] as usize;
        let gt_code = (a1 << 1) | a2;
        let (bytes16, len) = lut[gt_code * 201 + (ds_idx[k] as usize)];
        scratch[pos..pos + 16].copy_from_slice(&bytes16);
        pos += len as usize;
    }
    pos
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn format_biallelic_ds_avx512(
    hap_alleles: &[u8],
    ds: &[f32],
    n_samples: usize,
    lut: &[([u8; 16], u8); 804],
    ds_vals: &[String; 201],
    ibuf: &mut itoa::Buffer,
    scratch: &mut Vec<u8>,
) -> usize {
    use std::arch::x86_64::*;
    let mut pos = 0usize;
    let mut s = 0usize;
    let ones_u8 = _mm256_set1_epi8(1);
    let mask_gt1 = _mm256_set1_epi8(0xFEu8 as i8);
    let zero_f = _mm512_setzero_ps();
    let two_f = _mm512_set1_ps(2.0_f32);
    let scale_f = _mm512_set1_ps(100.0_f32);
    let thr_zero = _mm512_set1_ps(0.0049_f32);
    let thr_two = _mm512_set1_ps(1.9951_f32);
    let zero_i = _mm512_setzero_si512();
    let max_i = _mm512_set1_epi32(200);

    while s + 16 <= n_samples {
        let h = unsafe { _mm256_loadu_si256(hap_alleles.as_ptr().add(2 * s) as *const __m256i) };
        let d = unsafe { _mm512_loadu_ps(ds.as_ptr().add(s)) };
        if _mm256_testz_si256(h, h) != 0
            && _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d, thr_zero) == 0xFFFF
        {
            scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_ZERO_CELLS);
            pos += 96;
            s += 16;
            continue;
        }
        let xor1 = _mm256_xor_si256(h, ones_u8);
        if _mm256_testz_si256(xor1, xor1) != 0
            && _mm512_cmp_ps_mask::<_CMP_GE_OQ>(d, thr_two) == 0xFFFF
        {
            scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_TWO_CELLS);
            pos += 96;
            s += 16;
            continue;
        }
        if _mm256_testz_si256(h, mask_gt1) != 0 {
            let c = _mm512_max_ps(_mm512_min_ps(d, two_f), zero_f);
            let scaled = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(c, scale_f));
            let idx_v = _mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(scaled), zero_i), max_i);
            let mut ds_idx = [0i32; 16];
            unsafe { _mm512_storeu_si512(ds_idx.as_mut_ptr() as *mut __m512i, idx_v) };
            pos = stamp_16_biallelic_lut(&hap_alleles[2 * s..2 * s + 32], &ds_idx, lut, scratch, pos);
        } else {
            pos = format_biallelic_diploid_ds_scalar_range(
                hap_alleles,
                ds,
                s,
                s + 16,
                n_samples,
                pos,
                lut,
                ds_vals,
                ibuf,
                scratch,
            );
        }
        s += 16;
    }

    format_biallelic_diploid_ds_scalar_range(
        hap_alleles,
        ds,
        s,
        n_samples,
        n_samples,
        pos,
        lut,
        ds_vals,
        ibuf,
        scratch,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn format_biallelic_ds_avx2(
    hap_alleles: &[u8],
    ds: &[f32],
    n_samples: usize,
    lut: &[([u8; 16], u8); 804],
    ds_vals: &[String; 201],
    ibuf: &mut itoa::Buffer,
    scratch: &mut Vec<u8>,
) -> usize {
    use std::arch::x86_64::*;
    let mut pos = 0usize;
    let mut s = 0usize;
    let ones_u8 = _mm256_set1_epi8(1);
    let mask_gt1 = _mm256_set1_epi8(0xFEu8 as i8);
    let zero_f = _mm256_setzero_ps();
    let two_f = _mm256_set1_ps(2.0_f32);
    let scale_f = _mm256_set1_ps(100.0_f32);
    let thr_zero = _mm256_set1_ps(0.0049_f32);
    let thr_two = _mm256_set1_ps(1.9951_f32);
    let zero_i = _mm256_setzero_si256();
    let max_i = _mm256_set1_epi32(200);

    while s + 16 <= n_samples {
        let h = unsafe { _mm256_loadu_si256(hap_alleles.as_ptr().add(2 * s) as *const __m256i) };
        let d0 = unsafe { _mm256_loadu_ps(ds.as_ptr().add(s)) };
        let d1 = unsafe { _mm256_loadu_ps(ds.as_ptr().add(s + 8)) };
        if _mm256_testz_si256(h, h) != 0
            && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d0, thr_zero)) == 0xFF
            && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(d1, thr_zero)) == 0xFF
        {
            scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_ZERO_CELLS);
            pos += 96;
            s += 16;
            continue;
        }
        let xor1 = _mm256_xor_si256(h, ones_u8);
        if _mm256_testz_si256(xor1, xor1) != 0
            && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(d0, thr_two)) == 0xFF
            && _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(d1, thr_two)) == 0xFF
        {
            scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_TWO_CELLS);
            pos += 96;
            s += 16;
            continue;
        }
        if _mm256_testz_si256(h, mask_gt1) != 0 {
            let c0 = _mm256_max_ps(_mm256_min_ps(d0, two_f), zero_f);
            let c1 = _mm256_max_ps(_mm256_min_ps(d1, two_f), zero_f);
            let r0 = _mm256_round_ps::<0x08>(_mm256_mul_ps(c0, scale_f));
            let r1 = _mm256_round_ps::<0x08>(_mm256_mul_ps(c1, scale_f));
            let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r0), zero_i), max_i);
            let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r1), zero_i), max_i);
            let mut ds_idx = [0i32; 16];
            unsafe {
                _mm256_storeu_si256(ds_idx.as_mut_ptr() as *mut __m256i, i0);
                _mm256_storeu_si256(ds_idx.as_mut_ptr().add(8) as *mut __m256i, i1);
            }
            pos = stamp_16_biallelic_lut(&hap_alleles[2 * s..2 * s + 32], &ds_idx, lut, scratch, pos);
        } else {
            pos = format_biallelic_diploid_ds_scalar_range(
                hap_alleles,
                ds,
                s,
                s + 16,
                n_samples,
                pos,
                lut,
                ds_vals,
                ibuf,
                scratch,
            );
        }
        s += 16;
    }

    format_biallelic_diploid_ds_scalar_range(
        hap_alleles,
        ds,
        s,
        n_samples,
        n_samples,
        pos,
        lut,
        ds_vals,
        ibuf,
        scratch,
    )
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn format_biallelic_ds_neon(
    hap_alleles: &[u8],
    ds: &[f32],
    n_samples: usize,
    lut: &[([u8; 16], u8); 804],
    ds_vals: &[String; 201],
    ibuf: &mut itoa::Buffer,
    scratch: &mut Vec<u8>,
) -> usize {
    use std::arch::aarch64::*;
    let mut pos = 0usize;
    let mut s = 0usize;
    let ones_u8 = vdupq_n_u8(1);
    let mask_gt1 = vdupq_n_u8(0xFE);
    let zero_f = vdupq_n_f32(0.0_f32);
    let two_f = vdupq_n_f32(2.0_f32);
    let scale_f = vdupq_n_f32(100.0_f32);
    let thr_zero = vdupq_n_f32(0.0049_f32);
    let thr_two = vdupq_n_f32(1.9951_f32);
    let zero_i = vdupq_n_s32(0);
    let max_i = vdupq_n_s32(200);

    while s + 16 <= n_samples {
        let h0 = unsafe { vld1q_u8(hap_alleles.as_ptr().add(2 * s)) };
        let h1 = unsafe { vld1q_u8(hap_alleles.as_ptr().add(2 * s + 16)) };
        let h_or = vorrq_u8(h0, h1);
        let d0 = unsafe { vld1q_f32(ds.as_ptr().add(s)) };
        let d1 = unsafe { vld1q_f32(ds.as_ptr().add(s + 4)) };
        let d2 = unsafe { vld1q_f32(ds.as_ptr().add(s + 8)) };
        let d3 = unsafe { vld1q_f32(ds.as_ptr().add(s + 12)) };

        if vmaxvq_u8(h_or) == 0 {
            let m0 = vcleq_f32(d0, thr_zero);
            let m1 = vcleq_f32(d1, thr_zero);
            let m2 = vcleq_f32(d2, thr_zero);
            let m3 = vcleq_f32(d3, thr_zero);
            if vminvq_u32(vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3))) == u32::MAX {
                scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_ZERO_CELLS);
                pos += 96;
                s += 16;
                continue;
            }
        }
        let xor1 = vorrq_u8(veorq_u8(h0, ones_u8), veorq_u8(h1, ones_u8));
        if vmaxvq_u8(xor1) == 0 {
            let m0 = vcgeq_f32(d0, thr_two);
            let m1 = vcgeq_f32(d1, thr_two);
            let m2 = vcgeq_f32(d2, thr_two);
            let m3 = vcgeq_f32(d3, thr_two);
            if vminvq_u32(vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3))) == u32::MAX {
                scratch[pos..pos + 96].copy_from_slice(&SIXTEEN_TWO_CELLS);
                pos += 96;
                s += 16;
                continue;
            }
        }
        if vmaxvq_u8(vandq_u8(h_or, mask_gt1)) == 0 {
            let i0 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vmaxnmq_f32(vminnmq_f32(d0, two_f), zero_f), scale_f)),
                    zero_i,
                ),
                max_i,
            );
            let i1 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vmaxnmq_f32(vminnmq_f32(d1, two_f), zero_f), scale_f)),
                    zero_i,
                ),
                max_i,
            );
            let i2 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vmaxnmq_f32(vminnmq_f32(d2, two_f), zero_f), scale_f)),
                    zero_i,
                ),
                max_i,
            );
            let i3 = vminq_s32(
                vmaxq_s32(
                    vcvtnq_s32_f32(vmulq_f32(vmaxnmq_f32(vminnmq_f32(d3, two_f), zero_f), scale_f)),
                    zero_i,
                ),
                max_i,
            );
            let mut ds_idx = [0i32; 16];
            unsafe {
                vst1q_s32(ds_idx.as_mut_ptr(), i0);
                vst1q_s32(ds_idx.as_mut_ptr().add(4), i1);
                vst1q_s32(ds_idx.as_mut_ptr().add(8), i2);
                vst1q_s32(ds_idx.as_mut_ptr().add(12), i3);
            }
            pos = stamp_16_biallelic_lut(&hap_alleles[2 * s..2 * s + 32], &ds_idx, lut, scratch, pos);
        } else {
            pos = format_biallelic_diploid_ds_scalar_range(
                hap_alleles,
                ds,
                s,
                s + 16,
                n_samples,
                pos,
                lut,
                ds_vals,
                ibuf,
                scratch,
            );
        }
        s += 16;
    }

    format_biallelic_diploid_ds_scalar_range(
        hap_alleles,
        ds,
        s,
        n_samples,
        n_samples,
        pos,
        lut,
        ds_vals,
        ibuf,
        scratch,
    )
}

/// Formats biallelic diploid `\tGT:DS` cells plus trailing `\n` directly into preallocated `scratch`
/// using multi-ISA runtime SIMD + fixed-width safe slice writes (zero per-sample capacity checks).
/// Returns written byte length.
fn format_biallelic_diploid_ds_into_scratch(
    hap_alleles: &[u8],
    dosages: Option<&[f32]>,
    n_samples: usize,
    scratch: &mut Vec<u8>,
) -> usize {
    let min_len = n_samples.saturating_mul(10).saturating_add(64);
    if scratch.len() < min_len {
        scratch.resize(min_len, 0);
    }

    let lut = diploid_biallelic_ds_lut();
    let ds_vals = ds_lut();
    let mut ibuf = itoa::Buffer::new();
    let mut pos = 0usize;
    let hap_slice = &hap_alleles[..2 * n_samples];

    if let Some(ds_full) = dosages {
        let ds = &ds_full[..n_samples];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
            {
                // SAFETY: runtime AVX-512 feature checks + slice lengths verified above.
                pos = unsafe {
                    format_biallelic_ds_avx512(
                        hap_slice,
                        ds,
                        n_samples,
                        lut,
                        ds_vals,
                        &mut ibuf,
                        scratch,
                    )
                };
                scratch[pos] = b'\n';
                return pos + 1;
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 feature check + slice lengths verified above.
                pos = unsafe {
                    format_biallelic_ds_avx2(
                        hap_slice,
                        ds,
                        n_samples,
                        lut,
                        ds_vals,
                        &mut ibuf,
                        scratch,
                    )
                };
                scratch[pos] = b'\n';
                return pos + 1;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64 and slice lengths verified above.
            pos = unsafe {
                format_biallelic_ds_neon(
                    hap_slice,
                    ds,
                    n_samples,
                    lut,
                    ds_vals,
                    &mut ibuf,
                    scratch,
                )
            };
            scratch[pos] = b'\n';
            return pos + 1;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            pos = format_biallelic_diploid_ds_scalar_range(
                hap_slice,
                ds,
                0,
                n_samples,
                n_samples,
                0,
                lut,
                ds_vals,
                &mut ibuf,
                scratch,
            );
        }
    } else {
        let (hap_pairs, _) = hap_slice.as_chunks::<2>();
        for (s, &[a1, a2]) in hap_pairs.iter().enumerate() {
            if a1 == 0 && a2 == 0 {
                scratch[pos..pos + 6].copy_from_slice(b"\t0|0:0");
                pos += 6;
                continue;
            }
            if a1 == 1 && a2 == 1 {
                scratch[pos..pos + 6].copy_from_slice(b"\t1|1:2");
                pos += 6;
                continue;
            }
            if a1 == u8::MAX || a2 == u8::MAX {
                let rem_min = (n_samples - s).saturating_mul(10).saturating_add(64);
                if pos + rem_min > scratch.len() {
                    scratch.resize(pos + rem_min, 0);
                }
                scratch[pos..pos + 6].copy_from_slice(b"\t./.:.");
                pos += 6;
                continue;
            }
            let dose = f32::from(u8::from(a1 == 1)) + f32::from(u8::from(a2 == 1));
            let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
            if a1 <= 1 && a2 <= 1 {
                let gt_code = ((a1 as usize) << 1) | (a2 as usize);
                let (bytes16, len) = lut[gt_code * 201 + ds_idx];
                scratch[pos..pos + 16].copy_from_slice(&bytes16);
                pos += len as usize;
            } else {
                let rem_min = (n_samples - s).saturating_mul(10).saturating_add(64);
                if pos + rem_min > scratch.len() {
                    scratch.resize(pos + rem_min, 0);
                }
                scratch[pos] = b'\t';
                pos += 1;
                let s1 = ibuf.format(a1).as_bytes();
                scratch[pos..pos + s1.len()].copy_from_slice(s1);
                pos += s1.len();
                scratch[pos] = b'|';
                pos += 1;
                let s2 = ibuf.format(a2).as_bytes();
                scratch[pos..pos + s2.len()].copy_from_slice(s2);
                pos += s2.len();
                scratch[pos] = b':';
                pos += 1;
                let db = ds_vals[ds_idx].as_bytes();
                scratch[pos..pos + db.len()].copy_from_slice(db);
                pos += db.len();
            }
        }
    }

    scratch[pos] = b'\n';
    pos + 1
}

#[allow(clippy::too_many_arguments)]
fn format_raw_sample_cells(
    chrom: &str,
    pos: u32,
    n_al: usize,
    has_alt: bool,
    samples: &SampleTable,
    hap_alleles: &[u8],
    dosages: Option<&[f32]>,
    hap_allele_probs: Option<&[f32]>,
    genotype_probs: Option<&[f32]>,
    write_ds: bool,
    write_ap: bool,
    write_gp: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    let n_samples = samples.len();
    if hap_alleles.len() != 2 * n_samples {
        bail!(
            "site {chrom}:{pos}: expected {} hap alleles, got {}",
            2 * n_samples,
            hap_alleles.len()
        );
    }

    let mut ibuf = itoa::Buffer::new();
    let ds_vals = ds_lut();
    let has_dosage = write_ds && (dosages.is_some() || hap_allele_probs.is_some());
    let emit_ds = has_dosage && has_alt;
    let emit_ap = emit_ds && write_ap && hap_allele_probs.is_some();
    let emit_gp = emit_ds && write_gp && (genotype_probs.is_some() || hap_allele_probs.is_some());

    let n_gt = (n_al * (n_al + 1)) >> 1;

    if n_al == 2
        && samples.is_all_diploid()
        && emit_ds
        && !emit_ap
        && !emit_gp
        && hap_allele_probs.is_none()
    {
        let lut = diploid_biallelic_ds_lut();
        out.reserve(n_samples * 9);
        let (hap_pairs, _) = hap_alleles.as_chunks::<2>();
        if let Some(ds) = dosages {
            for (&[a1, a2], &dose) in hap_pairs.iter().zip(ds[..n_samples].iter()) {
                if a1 == 0 && a2 == 0 && dose <= 0.0 {
                    out.extend_from_slice(b"\t0|0:0");
                    continue;
                }
                if a1 == 1 && a2 == 1 && dose >= 2.0 {
                    out.extend_from_slice(b"\t1|1:2");
                    continue;
                }
                if a1 == u8::MAX || a2 == u8::MAX {
                    out.extend_from_slice(b"\t./.:.");
                    continue;
                }
                if a1 <= 1 && a2 <= 1 && dose.is_finite() {
                    let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                    let gt_code = ((a1 as usize) << 1) | (a2 as usize);
                    let (bytes, len) = lut[gt_code * 201 + ds_idx];
                    out.extend_from_slice(&bytes[..len as usize]);
                } else {
                    out.push(b'\t');
                    out.extend_from_slice(ibuf.format(a1).as_bytes());
                    out.push(b'|');
                    out.extend_from_slice(ibuf.format(a2).as_bytes());
                    out.push(b':');
                    if dose.is_finite() {
                        let ds_idx =
                            ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                        out.extend_from_slice(ds_vals[ds_idx].as_bytes());
                    } else {
                        out.push(b'.');
                    }
                }
            }
        } else {
            for &[a1, a2] in hap_pairs {
                if a1 == u8::MAX || a2 == u8::MAX {
                    out.extend_from_slice(b"\t./.:.");
                    continue;
                }
                let dose = f32::from(u8::from(a1 == 1)) + f32::from(u8::from(a2 == 1));
                let ds_idx = ((dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize).min(200);
                if a1 <= 1 && a2 <= 1 {
                    let gt_code = ((a1 as usize) << 1) | (a2 as usize);
                    let (bytes, len) = lut[gt_code * 201 + ds_idx];
                    out.extend_from_slice(&bytes[..len as usize]);
                } else {
                    out.push(b'\t');
                    out.extend_from_slice(ibuf.format(a1).as_bytes());
                    out.push(b'|');
                    out.extend_from_slice(ibuf.format(a2).as_bytes());
                    out.push(b':');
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
        let a1 = hap_alleles[h1];
        let a2 = hap_alleles[h2];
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

        let is_missing_sample = if is_dip {
            a1 == u8::MAX || a2 == u8::MAX
        } else {
            a1 == u8::MAX
        };
        if emit_ds {
            let n_alt = n_al - 1;
            for al in 1..n_al {
                out.push(if al == 1 { b':' } else { b',' });
                if is_missing_sample {
                    out.push(b'.');
                    continue;
                }
                let dose = if let Some(ap) = hap_allele_probs {
                    if is_dip {
                        ap[h1 * n_al + al] + ap[h2 * n_al + al]
                    } else {
                        ap[h1 * n_al + al]
                    }
                } else if let Some(ds) = dosages {
                    ds[s * n_alt + (al - 1)]
                } else if is_dip {
                    f32::from(u8::from(a1 as usize == al)) + f32::from(u8::from(a2 as usize == al))
                } else {
                    f32::from(u8::from(a1 as usize == al))
                };
                if dose.is_finite() {
                    let idx = (dose.clamp(0.0, 2.0) * 100.0).round_ties_even() as usize;
                    out.extend_from_slice(ds_vals[idx.min(200)].as_bytes());
                } else {
                    out.push(b'.');
                }
            }
        }

        if emit_ap
            && let Some(ap) = hap_allele_probs
        {
            for al in 1..n_al {
                out.push(if al == 1 { b':' } else { b',' });
                let v = ap[h1 * n_al + al];
                if !is_missing_sample && v.is_finite() {
                    let idx = (v.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                    out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                } else {
                    out.push(b'.');
                }
            }
            if is_dip {
                for al in 1..n_al {
                    out.push(if al == 1 { b':' } else { b',' });
                    let v = ap[h2 * n_al + al];
                    if !is_missing_sample && v.is_finite() {
                        let idx = (v.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                        out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                    } else {
                        out.push(b'.');
                    }
                }
            }
        }

        if emit_gp && is_dip {
            if is_missing_sample {
                for g in 0..n_gt {
                    out.push(if g == 0 { b':' } else { b',' });
                    out.push(b'.');
                }
            } else if let Some(gp) = genotype_probs {
                let base = s * n_gt;
                for g in 0..n_gt {
                    out.push(if g == 0 { b':' } else { b',' });
                    let v = gp[base + g];
                    if v.is_finite() {
                        let idx = (v.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                        out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                    } else {
                        out.push(b'.');
                    }
                }
            } else if let Some(ap) = hap_allele_probs {
                let mut first = true;
                for i2 in 0..n_al {
                    for i1 in 0..=i2 {
                        out.push(if first { b':' } else { b',' });
                        first = false;
                        let mut p = ap[h1 * n_al + i1] * ap[h2 * n_al + i2];
                        if i1 != i2 {
                            p += ap[h1 * n_al + i2] * ap[h2 * n_al + i1];
                        }
                        if p.is_finite() {
                            let idx = (p.clamp(0.0, 1.0) * 100.0).round_ties_even() as usize;
                            out.extend_from_slice(ds_vals[idx.min(100)].as_bytes());
                        } else {
                            out.push(b'.');
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Formats only the `\t<sample_0>...\t<sample_{n-1}>` sample columns (no trailing `\n`)
/// directly from raw slices, using the SIMD diploid biallelic DS fast path when applicable.
#[allow(clippy::too_many_arguments)]
pub fn format_raw_vcf_sample_cells(
    chrom: &str,
    pos: u32,
    n_al: usize,
    has_alt: bool,
    samples: &SampleTable,
    hap_alleles: &[u8],
    dosages: Option<&[f32]>,
    write_ds: bool,
    sample_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let n_samples = samples.len();
    if hap_alleles.len() != 2 * n_samples {
        bail!(
            "site {chrom}:{pos}: expected {} hap alleles, got {}",
            2 * n_samples,
            hap_alleles.len()
        );
    }
    if n_al == 2
        && has_alt
        && samples.is_all_diploid()
        && write_ds
        && dosages.is_some()
        && memchr(u8::MAX, hap_alleles).is_none()
    {
        let len =
            format_biallelic_diploid_ds_into_scratch(hap_alleles, dosages, n_samples, sample_scratch);
        out.extend_from_slice(&sample_scratch[..len.saturating_sub(1)]);
        return Ok(());
    }
    format_raw_sample_cells(
        chrom,
        pos,
        n_al,
        has_alt,
        samples,
        hap_alleles,
        dosages,
        None,
        None,
        write_ds,
        false,
        false,
        out,
    )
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
    format_raw_sample_cells(
        &site.chrom,
        site.pos,
        1 + site.alt_alleles.len(),
        !site.alt_alleles.is_empty(),
        samples,
        &site.hap_alleles,
        site.dosages.as_deref(),
        site.hap_allele_probs.as_deref(),
        site.genotype_probs.as_deref(),
        write_ds,
        write_ap,
        write_gp,
        out,
    )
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
            raw_meta: None,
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
            raw_meta: None,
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
                expected.extend_from_slice(b"./.:.");
            } else {
                expected.extend_from_slice(ibuf.format(a1).as_bytes());
                expected.push(b'|');
                expected.extend_from_slice(ibuf.format(a2).as_bytes());
                expected.push(b':');
                if ds[s].is_finite() {
                    let idx = (ds[s].clamp(0.0, 2.0) * 100.0).round_ties_even() as usize;
                    expected.extend_from_slice(ds_vals[idx.min(200)].as_bytes());
                } else {
                    expected.push(b'.');
                }
            }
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
        assert_eq!(r1.row, r2.row);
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

        // Mixed biallelic-phased, biallelic-unphased/missing, and multiallelic TargetRow packing
        let mix_vcf = dir.path().join("mix_targ.vcf");
        let mix_txt = concat!(
            "##fileformat=VCFv4.2\n",
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n",
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3\n",
            "22\t100\tm_ph\tA\tG\t.\tPASS\t.\tGT\t0|0\t0|1\t1|0\t1|1\n",
            "22\t200\tm_un\tA\tG\t.\tPASS\t.\tGT\t0|0\t0/1\t./.\t1|1\n",
            "22\t300\tm_mu\tA\tG,T\t.\tPASS\t.\tGT\t0|0\t0|2\t1/2\t./.\n",
        );
        std::fs::write(&mix_vcf, mix_txt).unwrap();
        let mut mr = VcfTargetReader::open(&mix_vcf).unwrap();
        let tr0 = TargetRecordIter::next_record(&mut mr).unwrap().unwrap();
        let tr1 = TargetRecordIter::next_record(&mut mr).unwrap().unwrap();
        let tr2 = TargetRecordIter::next_record(&mut mr).unwrap().unwrap();
        assert!(matches!(*tr0.row, crate::core::TargetRow::PhasedBiallelic(_)));
        assert!(matches!(*tr1.row, crate::core::TargetRow::Biallelic4Bit { .. }));
        assert!(matches!(*tr2.row, crate::core::TargetRow::Dense { .. }));
        assert_eq!(tr2.row.allele(3), 2);
        assert_eq!(tr2.row.allele(6), -1);
    }

    #[test]
    fn vcf_parallel_batch_wide_and_short_rows_roundtrip_across_levels_and_plain() {
        let dir = tempdir().unwrap();
        let n_samples = 10_000usize;
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let chrom_ids = ChromIds::new();

        // Build 3 wide sites (~65 KB+ per line -> crosses BGZF_MAX_BLOCK_SIZE)
        let mut wide_sites = Vec::new();
        for m in 0..3usize {
            let mut haps = vec![0u8; 2 * n_samples];
            let mut ds = vec![0.0_f32; n_samples];
            for s in 0..n_samples {
                if (s + m) % 7 == 0 {
                    haps[2 * s + 1] = 1;
                    ds[s] = 1.05;
                } else if (s + m) % 29 == 0 {
                    haps[2 * s] = 1;
                    haps[2 * s + 1] = 1;
                    ds[s] = 2.0;
                }
            }
            wide_sites.push(ImputedSiteSummary {
                chrom_idx: 0,
                chrom: "1".into(),
                pos: (1000 + m * 100) as u32,
                end_pos: -1,
                id: format!("rs{m}"),
                ref_allele: "A".into(),
                alt_alleles: vec!["G".into()],
                af: vec![0.1234],
                dr2: 0.91,
                allele_dr2: vec![0.91],
                imputed: true,
                hap_alleles: haps,
                dosages: Some(ds),
                hap_allele_probs: None,
                genotype_probs: None,
                raw_meta: None,
            });
        }

        // Exact expected uncompressed output using single-site formatting
        let mut expected_body = Vec::new();
        for site in &wide_sites {
            format_vcf_record(site, &samples, true, false, false, &mut expected_body).unwrap();
        }
        assert!(expected_body.len() > BGZF_MAX_BLOCK_SIZE * 2);

        for ext_and_lvl in [("out_l1.vcf.gz", 1u8), ("out_l3.vcf.gz", 3u8), ("out_l6.vcf.gz", 6u8), ("out_plain.vcf", 3u8)] {
            let path = dir.path().join(ext_and_lvl.0);
            let mut writer = VcfImputedWriter::with_options(&path, true, false, false, 0.0, 0.0, 4)
                .with_bgzf_level(ext_and_lvl.1);
            writer.write_header(&samples, &chrom_ids).unwrap();
            // Mix single write_site + batch write_sites_batch to test stage flush ordering
            writer.write_site(&wide_sites[0]).unwrap();
            writer.write_sites_batch(&wide_sites[1..]).unwrap();
            writer.finish().unwrap();

            let mut reader = VcfRefReader::open(&path).unwrap();
            let panel = reader.read_all().unwrap();
            assert_eq!(panel.n_markers(), 3, "failed for {}", ext_and_lvl.0);
            assert_eq!(panel.n_samples(), n_samples);
            for (m, site) in wide_sites.iter().enumerate() {
                for (h, &expected_al) in site.hap_alleles.iter().enumerate() {
                    assert_eq!(panel.allele(m, h), expected_al);
                }
            }
        }

        // Verify write_raw_lines_batch with short and wide raw lines preserves exact decompressed payload
        let raw_path = dir.path().join("raw.vcf.gz");
        let mut raw_writer = VcfImputedWriter::with_options(&raw_path, true, false, false, 0.0, 0.0, 4)
            .with_bgzf_level(3);
        raw_writer.write_header(&samples, &chrom_ids).unwrap();
        let mut row0 = Vec::new();
        let mut row1 = Vec::new();
        format_vcf_record(&wide_sites[0], &samples, true, false, false, &mut row0).unwrap();
        format_vcf_record(&wide_sites[1], &samples, true, false, false, &mut row1).unwrap();
        raw_writer.write_raw_lines_batch(&[&row0, &row1]).unwrap();
        raw_writer.finish().unwrap();

        let mut raw_text = String::new();
        let mut r = open_maybe_gzip_with_io(&raw_path, IoOptions::default()).unwrap();
        r.read_to_string(&mut raw_text).unwrap();
        let body_start = raw_text.find("1\t1000\t").unwrap();
        let mut expected_two = Vec::new();
        expected_two.extend_from_slice(&row0);
        expected_two.extend_from_slice(&row1);
        assert_eq!(&raw_text.as_bytes()[body_start..], &expected_two[..]);
    }

    #[test]
    fn simd_biallelic_diploid_ds_matches_scalar_including_ties_and_runs() {
        let lut = diploid_biallelic_ds_lut();
        let ds_vals = ds_lut();
        for &n_samples in &[1usize, 15, 16, 17, 64, 620] {
            let mut haps = vec![0u8; 2 * n_samples];
            let mut ds = vec![0.0_f32; n_samples];
            for s in 0..n_samples {
                if s < 16 {
                    // Pure 0|0:0 block when n_samples >= 16
                    haps[2 * s] = 0;
                    haps[2 * s + 1] = 0;
                    ds[s] = 0.0;
                } else if (16..32).contains(&s) {
                    // Pure 1|1:2 block
                    haps[2 * s] = 1;
                    haps[2 * s + 1] = 1;
                    ds[s] = 2.0;
                } else if (32..48).contains(&s) {
                    // Half-way rounding ties + negatives + > 2.0 clamps
                    const TIES: [f32; 8] = [-0.1, 0.005, 0.015, 0.025, 0.995, 1.005, 1.995, 2.5];
                    haps[2 * s] = (s & 1) as u8;
                    haps[2 * s + 1] = ((s >> 1) & 1) as u8;
                    ds[s] = TIES[s % 8];
                } else if s % 41 == 0 {
                    // Missing allele forcing fallback inside a 16-sample chunk
                    haps[2 * s] = u8::MAX;
                    haps[2 * s + 1] = 0;
                    ds[s] = 0.12;
                } else {
                    haps[2 * s] = (s % 3 == 1) as u8;
                    haps[2 * s + 1] = (s % 5 == 2) as u8;
                    ds[s] = ((s * 7) % 201) as f32 / 100.0;
                }
            }

            let mut simd_scratch = Vec::new();
            let simd_len = format_biallelic_diploid_ds_into_scratch(
                &haps,
                Some(&ds),
                n_samples,
                &mut simd_scratch,
            );

            let mut scalar_scratch = vec![0u8; n_samples * 10 + 64];
            let mut ibuf = itoa::Buffer::new();
            let scalar_pos = format_biallelic_diploid_ds_scalar_range(
                &haps,
                &ds,
                0,
                n_samples,
                n_samples,
                0,
                lut,
                ds_vals,
                &mut ibuf,
                &mut scalar_scratch,
            );
            scalar_scratch[scalar_pos] = b'\n';

            assert_eq!(
                &simd_scratch[..simd_len],
                &scalar_scratch[..scalar_pos + 1],
                "SIMD vs scalar mismatch at n_samples={n_samples}"
            );
        }
    }
}
