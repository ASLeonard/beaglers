//! Fast parallel Rust parity checker for VCF/VCF.GZ and PLINK1 `.bed`/`.bim`/`.fam` outputs.
//!
//! Computes identical metrics to `scripts/compare_parity.py` using parallel BGZF decompression
//! (`sirocco` + `rayon`), zero-copy `&[u8]` VCF parsing, and `memmap2` PLINK `.bed` access.

use anyhow::{Context, Result, bail};
use beaglers::io::bgzip::{decompress_bgzf_batch, index_bgzf_blocks, open_maybe_gzip};
use beaglers::io::plink_bed::{BED_LUT, resolve_plink_input_paths};
use memchr::{memchr, memchr_iter};
use memmap2::Mmap;
use mimalloc::MiMalloc;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const BGZF_BATCH_BLOCKS: usize = 512;
const PLAIN_CHUNK_BYTES: usize = 16 * 1024 * 1024;
const BED_MAGIC: [u8; 3] = [0x6c, 0x1b, 0x01];

#[derive(Debug, Clone)]
struct CliOpts {
    input_a: PathBuf,
    input_b: PathBuf,
    dr2_a: Option<PathBuf>,
    dr2_b: Option<PathBuf>,
    json: bool,
    min_concordance: Option<f64>,
    min_dosage_r2: Option<f64>,
    max_switch_error: Option<f64>,
    min_dr2_r: Option<f64>,
}

fn parse_cli() -> Result<CliOpts> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: fast_parity [--json] [--dr2-a PATH] [--dr2-b PATH] [--min-concordance F] [--min-dosage-r2 F] [--max-switch-error F] [--min-dr2-r F] <cand.vcf.gz|cand.bed> <ref.vcf.gz|ref.bed>"
        );
        std::process::exit(0);
    }

    let mut pos_args: Vec<PathBuf> = Vec::new();
    let mut dr2_a = None;
    let mut dr2_b = None;
    let mut json = false;
    let mut min_concordance = None;
    let mut min_dosage_r2 = None;
    let mut max_switch_error = None;
    let mut min_dr2_r = None;

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "--json" => json = true,
            "--dr2-a" => {
                i += 1;
                dr2_a = Some(PathBuf::from(args.get(i).context("missing value for --dr2-a")?));
            }
            "--dr2-b" => {
                i += 1;
                dr2_b = Some(PathBuf::from(args.get(i).context("missing value for --dr2-b")?));
            }
            "--min-concordance" => {
                i += 1;
                min_concordance = Some(
                    args.get(i)
                        .context("missing value for --min-concordance")?
                        .parse()?,
                );
            }
            "--min-dosage-r2" => {
                i += 1;
                min_dosage_r2 = Some(
                    args.get(i)
                        .context("missing value for --min-dosage-r2")?
                        .parse()?,
                );
            }
            "--max-switch-error" => {
                i += 1;
                max_switch_error = Some(
                    args.get(i)
                        .context("missing value for --max-switch-error")?
                        .parse()?,
                );
            }
            "--min-dr2-r" => {
                i += 1;
                min_dr2_r = Some(
                    args.get(i)
                        .context("missing value for --min-dr2-r")?
                        .parse()?,
                );
            }
            s if s.starts_with('-') => bail!("unknown option: {s}"),
            _ => pos_args.push(PathBuf::from(a)),
        }
        i += 1;
    }

    if pos_args.len() != 2 {
        bail!(
            "expected exactly 2 positional arguments (<input_a> <input_b>), got {}",
            pos_args.len()
        );
    }

    Ok(CliOpts {
        input_a: pos_args[0].clone(),
        input_b: pos_args[1].clone(),
        dr2_a,
        dr2_b,
        json,
        min_concordance,
        min_dosage_r2,
        max_switch_error,
        min_dr2_r,
    })
}

fn is_bed_input(path: &Path) -> bool {
    let has_bed_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bed"));
    has_bed_ext || (!path.exists() && path.with_extension("bed").exists())
}

/// Parallel numerically stable online Pearson covariance accumulator (Chan/Pébay 2008).
#[derive(Debug, Clone, Copy, Default)]
struct OnlineCov {
    n: u64,
    mean_x: f64,
    mean_y: f64,
    c_xx: f64,
    c_yy: f64,
    c_xy: f64,
}

impl OnlineCov {
    #[inline]
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        let nf = self.n as f64;
        let dx = x - self.mean_x;
        let dy = y - self.mean_y;
        self.mean_x += dx / nf;
        self.mean_y += dy / nf;
        self.c_xx += dx * (x - self.mean_x);
        self.c_yy += dy * (y - self.mean_y);
        self.c_xy += dx * (y - self.mean_y);
    }

    fn merge(&mut self, other: &Self) {
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            *self = *other;
            return;
        }
        let n_a = self.n as f64;
        let n_b = other.n as f64;
        let n_tot = n_a + n_b;
        let dx = other.mean_x - self.mean_x;
        let dy = other.mean_y - self.mean_y;
        let factor = (n_a * n_b) / n_tot;
        self.n += other.n;
        self.mean_x += dx * (n_b / n_tot);
        self.mean_y += dy * (n_b / n_tot);
        self.c_xx += other.c_xx + dx * dx * factor;
        self.c_yy += other.c_yy + dy * dy * factor;
        self.c_xy += other.c_xy + dx * dy * factor;
    }

    fn pearson(&self) -> (Option<f64>, Option<f64>) {
        if self.n < 2 || self.c_xx <= 0.0 || self.c_yy <= 0.0 {
            return (None, None);
        }
        let r = (self.c_xy / (self.c_xx * self.c_yy).sqrt()).clamp(-1.0, 1.0);
        (Some(r), Some(r * r))
    }
}

#[derive(Debug, Clone)]
struct SwitchEntry {
    chrom: String,
    pos: u32,
    order_idx: usize,
    /// 2 bits per shared sample: 0 = skip, 1 = same phase, 2 = flipped phase.
    codes: Vec<u8>,
}

#[derive(Debug, Default)]
struct AccumStats {
    matched_markers: u64,
    gt_total: u64,
    gt_concordant: u64,
    gt_nonref_total: u64,
    gt_nonref_concordant: u64,
    gt_cov: OnlineCov,
    ds_cov: OnlineCov,
    dr2_cov: OnlineCov,
    dr2_abs_err_sum: f64,
    switch_entries: Vec<SwitchEntry>,
}

impl AccumStats {
    fn merge(&mut self, mut other: Self) {
        self.matched_markers += other.matched_markers;
        self.gt_total += other.gt_total;
        self.gt_concordant += other.gt_concordant;
        self.gt_nonref_total += other.gt_nonref_total;
        self.gt_nonref_concordant += other.gt_nonref_concordant;
        self.gt_cov.merge(&other.gt_cov);
        self.ds_cov.merge(&other.ds_cov);
        self.dr2_cov.merge(&other.dr2_cov);
        self.dr2_abs_err_sum += other.dr2_abs_err_sum;
        self.switch_entries.append(&mut other.switch_entries);
    }
}

/// Compact genotype representation for one marker across `n_samples`.
#[derive(Debug, Clone)]
enum GtVec {
    /// For `n_alleles <= 8`: `0xFF` = missing, else `(phased << 7) | (a1 << 3) | a2`.
    U8(Vec<u8>),
    /// General fallback: `(-1, -1, false)` = missing.
    General(Vec<(i16, i16, bool)>),
}

impl GtVec {
    #[inline]
    fn get(&self, s: usize) -> Option<(i16, i16, bool)> {
        match self {
            Self::U8(v) => {
                let b = v[s];
                if b == 0xFF {
                    None
                } else {
                    Some(((b & 7) as i16, ((b >> 3) & 7) as i16, (b & 0x80) != 0))
                }
            }
            Self::General(v) => {
                let (a1, a2, p) = v[s];
                if a1 < 0 || a2 < 0 {
                    None
                } else {
                    Some((a1, a2, p))
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct VcfMarker {
    chrom: String,
    pos: u32,
    ref_allele: String,
    alts: Vec<String>,
    dr2: Option<Vec<f32>>,
    gts: GtVec,
    /// Flattened `[s * n_alts + al_pos]`, `f32::NAN` if missing.
    ds: Option<Vec<f32>>,
    has_phased: bool,
}

type Dr2Table = FxHashMap<(String, u32, String, String), f32>;

fn load_dr2_tsv(path: &Path) -> Result<Dr2Table> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = std::io::BufReader::with_capacity(256 * 1024, file);
    let mut table = Dr2Table::default();
    let mut line = String::new();
    let mut chrom_col = None;
    let mut pos_col = None;
    let mut ref_col = None;
    let mut alt_col = None;
    let mut dr2_col = None;
    let mut header_seen = false;

    while reader.read_line(&mut line)? > 0 {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            line.clear();
            continue;
        }
        if !header_seen {
            header_seen = true;
            for (idx, col) in trimmed.split('\t').enumerate() {
                match col.to_ascii_uppercase().as_str() {
                    "CHROM" => chrom_col = Some(idx),
                    "POS" => pos_col = Some(idx),
                    "REF" => ref_col = Some(idx),
                    "ALT" => alt_col = Some(idx),
                    "DR2" => dr2_col = Some(idx),
                    _ => {}
                }
            }
            line.clear();
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        let Some(cc) = chrom_col.and_then(|i| cols.get(i)) else {
            line.clear();
            continue;
        };
        let Some(pc) = pos_col.and_then(|i| cols.get(i)) else {
            line.clear();
            continue;
        };
        let Some(dc) = dr2_col.and_then(|i| cols.get(i)) else {
            line.clear();
            continue;
        };
        if let (Ok(pos), Ok(val)) = (pc.parse::<u32>(), dc.parse::<f32>())
            && val.is_finite()
        {
            let r = ref_col.and_then(|i| cols.get(i)).copied().unwrap_or("*");
            let a = alt_col.and_then(|i| cols.get(i)).copied().unwrap_or("*");
            table.insert(((*cc).to_owned(), pos, r.to_owned(), a.to_owned()), val);
        }
        line.clear();
    }
    Ok(table)
}

#[derive(Debug)]
struct BedDataset {
    samples: Vec<String>,
    /// `(chrom, pos, a1, a2, dr2)`
    markers: Vec<(String, u32, String, String, Option<f32>)>,
    bed_mmap: Mmap,
    bytes_per_snp: usize,
}

fn load_bed_dataset(path: &Path, dr2_override: Option<&Path>) -> Result<BedDataset> {
    let (bed_path, bim_path, fam_path) = resolve_plink_input_paths(path);
    let prefix = if bed_path.extension().and_then(|e| e.to_str()) == Some("bed") {
        bed_path.with_extension("")
    } else {
        bed_path.clone()
    };
    let default_dr2 = PathBuf::from(format!("{}.dr2.tsv", prefix.display()));
    let dr2_path = dr2_override.unwrap_or(&default_dr2);

    let mut samples = Vec::new();
    {
        let fam_file =
            File::open(&fam_path).with_context(|| format!("failed to open {}", fam_path.display()))?;
        let mut r = std::io::BufReader::new(fam_file);
        let mut line = String::new();
        while r.read_line(&mut line)? > 0 {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                samples.push(parts[1].to_owned());
            }
            line.clear();
        }
    }

    let dr2_table = if dr2_path.exists() {
        load_dr2_tsv(dr2_path)?
    } else {
        Dr2Table::default()
    };

    let mut markers = Vec::new();
    {
        let bim_file =
            File::open(&bim_path).with_context(|| format!("failed to open {}", bim_path.display()))?;
        let mut r = std::io::BufReader::with_capacity(256 * 1024, bim_file);
        let mut line = String::new();
        while r.read_line(&mut line)? > 0 {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 6 {
                let chrom = parts[0].to_owned();
                let pos: u32 = parts[3].parse().context("invalid .bim POS")?;
                let a1 = parts[4].to_owned();
                let a2 = parts[5].to_owned();
                let dr2 = dr2_table
                    .get(&(chrom.clone(), pos, a2.clone(), a1.clone()))
                    .copied()
                    .or_else(|| dr2_table.get(&(chrom.clone(), pos, a1.clone(), a2.clone())).copied());
                markers.push((chrom, pos, a1, a2, dr2));
            }
            line.clear();
        }
    }

    let n_samples = samples.len();
    let bytes_per_snp = n_samples.div_ceil(4);
    let bed_file =
        File::open(&bed_path).with_context(|| format!("failed to open {}", bed_path.display()))?;
    let bed_mmap = unsafe { Mmap::map(&bed_file)? };
    if bed_mmap.len() < 3 || bed_mmap[0..3] != BED_MAGIC {
        bail!("invalid SNP-major PLINK1 .bed magic in {}", bed_path.display());
    }
    let expected = 3 + markers.len() * bytes_per_snp;
    if bed_mmap.len() != expected {
        bail!(
            "{} byte length {} != expected {expected}",
            bed_path.display(),
            bed_mmap.len()
        );
    }

    Ok(BedDataset {
        samples,
        markers,
        bed_mmap,
        bytes_per_snp,
    })
}

enum VcfSource {
    Bgzf {
        mmap: Mmap,
        spans: Vec<beaglers::io::bgzip::BgzfBlockSpan>,
        cursor: usize,
        leftover: Vec<u8>,
    },
    Plain {
        reader: Box<dyn BufRead + Send>,
        leftover: Vec<u8>,
        eof: bool,
    },
}

impl VcfSource {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let meta = file.metadata()?;
        if meta.len() >= 18 {
            let mmap = unsafe { Mmap::map(&file)? };
            if let Some(spans) = index_bgzf_blocks(&mmap) {
                return Ok(Self::Bgzf {
                    mmap,
                    spans,
                    cursor: 0,
                    leftover: Vec::new(),
                });
            }
        }
        let reader = open_maybe_gzip(path)?;
        Ok(Self::Plain {
            reader,
            leftover: Vec::new(),
            eof: false,
        })
    }

    /// Reads the next batch of complete `\n`-terminated lines as a contiguous buffer.
    fn next_line_buffer(&mut self) -> Result<Option<Vec<u8>>> {
        match self {
            Self::Bgzf {
                mmap,
                spans,
                cursor,
                leftover,
            } => {
                while *cursor < spans.len() {
                    let end = (*cursor + BGZF_BATCH_BLOCKS).min(spans.len());
                    let batch_spans = &spans[*cursor..end];
                    *cursor = end;
                    let mut buf = decompress_bgzf_batch(mmap, batch_spans, leftover)?;
                    leftover.clear();
                    if let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') {
                        leftover.extend_from_slice(&buf[last_nl + 1..]);
                        buf.truncate(last_nl + 1);
                        if !buf.is_empty() {
                            return Ok(Some(buf));
                        }
                    } else {
                        *leftover = buf;
                    }
                }
                if !leftover.is_empty() {
                    return Ok(Some(std::mem::take(leftover)));
                }
                Ok(None)
            }
            Self::Plain {
                reader,
                leftover,
                eof,
            } => {
                if *eof {
                    return Ok(None);
                }
                let mut buf = std::mem::take(leftover);
                let start_len = buf.len();
                buf.resize(start_len + PLAIN_CHUNK_BYTES, 0);
                let mut filled = start_len;
                while filled < buf.len() {
                    let n = reader.read(&mut buf[filled..])?;
                    if n == 0 {
                        *eof = true;
                        break;
                    }
                    filled += n;
                }
                buf.truncate(filled);
                if buf.is_empty() {
                    return Ok(None);
                }
                if !*eof {
                    if let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') {
                        leftover.extend_from_slice(&buf[last_nl + 1..]);
                        buf.truncate(last_nl + 1);
                    } else {
                        *leftover = buf;
                        return self.next_line_buffer();
                    }
                }
                Ok(Some(buf))
            }
        }
    }
}

fn read_vcf_header_and_first_records(
    src: &mut VcfSource,
) -> Result<(Vec<String>, Option<Vec<u8>>, usize)> {
    let mut samples = Vec::new();
    while let Some(buf) = src.next_line_buffer()? {
        let mut line_start = 0usize;
        for nl in memchr_iter(b'\n', &buf) {
            let mut line = &buf[line_start..nl];
            if line.ends_with(b"\r") {
                line = &line[..line.len() - 1];
            }
            line_start = nl + 1;
            if line.starts_with(b"##") {
                continue;
            }
            if line.starts_with(b"#CHROM") {
                let line_str = std::str::from_utf8(line)?;
                let cols: Vec<&str> = line_str.split('\t').collect();
                if cols.len() >= 10 {
                    samples = cols[9..].iter().map(|s| (*s).to_owned()).collect();
                }
                return Ok((samples, Some(buf), line_start));
            }
        }
    }
    bail!("VCF missing #CHROM header line");
}

#[inline]
fn next_tab<'a>(line: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    if *pos > line.len() {
        return None;
    }
    let rest = &line[*pos..];
    match memchr(b'\t', rest) {
        Some(rel) => {
            let f = &rest[..rel];
            *pos += rel + 1;
            Some(f)
        }
        None => {
            *pos = line.len() + 1;
            Some(rest)
        }
    }
}

#[inline]
fn parse_fast_f32(bytes: &[u8]) -> Option<f32> {
    if bytes.is_empty() || bytes == b"." {
        return None;
    }
    // Fast path for non-negative decimal with <= 2 integer digits and <= 4 fraction digits (e.g. "0.00", "1.25", "2")
    let n = bytes.len();
    if n <= 7 && bytes[0].is_ascii_digit() {
        let mut i = 0usize;
        let mut int_part: u32 = 0;
        while i < n && bytes[i].is_ascii_digit() {
            int_part = int_part * 10 + (bytes[i] - b'0') as u32;
            i += 1;
        }
        if i == n {
            return Some(int_part as f32);
        }
        if bytes[i] == b'.' && i + 1 < n {
            i += 1;
            let mut frac: u32 = 0;
            let mut scale: f64 = 1.0;
            let mut ok = true;
            while i < n {
                let b = bytes[i];
                if !b.is_ascii_digit() {
                    ok = false;
                    break;
                }
                frac = frac * 10 + (b - b'0') as u32;
                scale *= 10.0;
                i += 1;
            }
            if ok {
                return Some((int_part as f64 + (frac as f64) / scale) as f32);
            }
        }
    }
    lexical_core::parse::<f32>(bytes)
        .ok()
        .filter(|v| v.is_finite())
}

#[inline]
fn parse_info_dr2_bytes(info: &[u8], n_alts: usize) -> Option<Vec<f32>> {
    if info == b"." || info.is_empty() {
        return None;
    }
    let mut dr2_slice: Option<&[u8]> = None;
    let mut ar2_slice: Option<&[u8]> = None;
    let mut start = 0usize;
    while start <= info.len() {
        let end = memchr(b';', &info[start..]).map_or(info.len(), |r| start + r);
        let item = &info[start..end];
        if let Some(rest) = item.strip_prefix(b"DR2=") {
            dr2_slice = Some(rest);
        } else if let Some(rest) = item.strip_prefix(b"AR2=") {
            ar2_slice = Some(rest);
        }
        if end == info.len() {
            break;
        }
        start = end + 1;
    }
    let raw = dr2_slice.or(ar2_slice)?;
    let mut out = Vec::with_capacity(n_alts);
    let mut p_start = 0usize;
    while p_start <= raw.len() {
        let p_end = memchr(b',', &raw[p_start..]).map_or(raw.len(), |r| p_start + r);
        let tok = &raw[p_start..p_end];
        let v = parse_fast_f32(tok).unwrap_or(f32::NAN);
        out.push(v);
        if p_end == raw.len() {
            break;
        }
        p_start = p_end + 1;
    }
    if out.len() == 1 && n_alts > 1 {
        let v = out[0];
        out.resize(n_alts, v);
    }
    out.truncate(n_alts);
    Some(out)
}

#[inline]
fn parse_format_gt_ds(fmt: &[u8]) -> (Option<usize>, Option<usize>) {
    if fmt == b"GT" {
        return (Some(0), None);
    }
    if fmt == b"GT:DS" {
        return (Some(0), Some(1));
    }
    let mut gt = None;
    let mut ds = None;
    let mut idx = 0usize;
    let mut start = 0usize;
    while start <= fmt.len() {
        let end = memchr(b':', &fmt[start..]).map_or(fmt.len(), |r| start + r);
        let tag = &fmt[start..end];
        if tag == b"GT" {
            gt = Some(idx);
        } else if tag == b"DS" {
            ds = Some(idx);
        }
        idx += 1;
        if end == fmt.len() {
            break;
        }
        start = end + 1;
    }
    (gt, ds)
}

#[inline]
fn parse_allele_tok(tok: &[u8]) -> Option<i16> {
    if tok.len() == 1 {
        let b = tok[0];
        if b == b'.' {
            return None;
        }
        if b.is_ascii_digit() {
            return Some((b - b'0') as i16);
        }
        return None;
    }
    lexical_core::parse::<i16>(tok).ok()
}

#[inline]
fn parse_gt_bytes(gt: &[u8]) -> Option<(i16, i16, bool)> {
    let n = gt.len();
    if n == 3 {
        let b0 = gt[0];
        let sep = gt[1];
        let b2 = gt[2];
        if (sep == b'|' || sep == b'/') && b0.is_ascii_digit() && b2.is_ascii_digit() {
            return Some(((b0 - b'0') as i16, (b2 - b'0') as i16, sep == b'|'));
        }
        return None;
    }
    if n <= 1 {
        return None;
    }
    for (i, &b) in gt.iter().enumerate() {
        if b == b'|' || b == b'/' {
            let a1 = parse_allele_tok(&gt[..i])?;
            let a2 = parse_allele_tok(&gt[i + 1..])?;
            return Some((a1, a2, b == b'|'));
        }
    }
    None
}

#[inline]
fn extract_gt_ds_from_cell(
    cell: &[u8],
    gt_idx: Option<usize>,
    ds_idx: Option<usize>,
) -> (&[u8], &[u8]) {
    // Fast path for GT at 0 and optional DS at 1
    if gt_idx == Some(0) && (ds_idx.is_none() || ds_idx == Some(1)) {
        if let Some(c1) = memchr(b':', cell) {
            let gt = &cell[..c1];
            if ds_idx == Some(1) {
                let rest = &cell[c1 + 1..];
                let ds = match memchr(b':', rest) {
                    Some(c2) => &rest[..c2],
                    None => rest,
                };
                return (gt, ds);
            }
            return (gt, b"");
        }
        return (cell, b"");
    }

    let mut gt_slice: &[u8] = b"";
    let mut ds_slice: &[u8] = b"";
    let mut idx = 0usize;
    let mut start = 0usize;
    while start <= cell.len() {
        let end = memchr(b':', &cell[start..]).map_or(cell.len(), |r| start + r);
        if gt_idx == Some(idx) {
            gt_slice = &cell[start..end];
        } else if ds_idx == Some(idx) {
            ds_slice = &cell[start..end];
        }
        idx += 1;
        if end == cell.len() {
            break;
        }
        start = end + 1;
    }
    (gt_slice, ds_slice)
}

#[inline]
fn parse_ds_into(ds_bytes: &[u8], n_alts: usize, out: &mut [f32]) -> bool {
    if ds_bytes.is_empty() || ds_bytes == b"." {
        return false;
    }
    if n_alts == 1 {
        if let Some(v) = parse_fast_f32(ds_bytes) {
            out[0] = v;
            return true;
        }
        return false;
    }
    let mut start = 0usize;
    let mut count = 0usize;
    while start <= ds_bytes.len() && count < n_alts {
        let end = memchr(b',', &ds_bytes[start..]).map_or(ds_bytes.len(), |r| start + r);
        let Some(v) = parse_fast_f32(&ds_bytes[start..end]) else {
            return false;
        };
        out[count] = v;
        count += 1;
        if end == ds_bytes.len() {
            break;
        }
        start = end + 1;
    }
    count == n_alts
}

#[derive(Debug)]
struct ParsedVcfHeader<'a> {
    chrom: &'a [u8],
    pos: u32,
    ref_allele: &'a [u8],
    alt_raw: &'a [u8],
    info: &'a [u8],
    gt_idx: Option<usize>,
    ds_idx: Option<usize>,
    samples_start: usize,
}

#[inline]
fn parse_vcf_prefix(line: &[u8]) -> Option<ParsedVcfHeader<'_>> {
    let mut pos_cur = 0usize;
    let chrom = next_tab(line, &mut pos_cur)?;
    let pos_bytes = next_tab(line, &mut pos_cur)?;
    let pos = lexical_core::parse::<u32>(pos_bytes).ok()?;
    let _id = next_tab(line, &mut pos_cur)?;
    let ref_allele = next_tab(line, &mut pos_cur)?;
    let alt_raw = next_tab(line, &mut pos_cur)?;
    let _qual = next_tab(line, &mut pos_cur)?;
    let _filter = next_tab(line, &mut pos_cur)?;
    let info = next_tab(line, &mut pos_cur)?;
    let fmt = next_tab(line, &mut pos_cur)?;
    if pos_cur > line.len() {
        return None;
    }
    let (gt_idx, ds_idx) = parse_format_gt_ds(fmt);
    Some(ParsedVcfHeader {
        chrom,
        pos,
        ref_allele,
        alt_raw,
        info,
        gt_idx,
        ds_idx,
        samples_start: pos_cur,
    })
}

fn split_alts(alt_raw: &[u8]) -> Vec<String> {
    let mut alts = Vec::new();
    let mut start = 0usize;
    while start <= alt_raw.len() {
        let end = memchr(b',', &alt_raw[start..]).map_or(alt_raw.len(), |r| start + r);
        alts.push(String::from_utf8_lossy(&alt_raw[start..end]).into_owned());
        if end == alt_raw.len() {
            break;
        }
        start = end + 1;
    }
    alts
}

#[inline]
fn alts_match_bytes(alts_str: &[String], alt_raw: &[u8]) -> bool {
    if alts_str.len() == 1 {
        return alts_str[0].as_bytes() == alt_raw;
    }
    let mut start = 0usize;
    for a in alts_str {
        if start > alt_raw.len() {
            return false;
        }
        let end = memchr(b',', &alt_raw[start..]).map_or(alt_raw.len(), |r| start + r);
        if a.as_bytes() != &alt_raw[start..end] {
            return false;
        }
        start = end + 1;
    }
    start == alt_raw.len() + 1
}

#[inline]
fn collect_line_ranges(buf: &[u8], first_off: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = first_off;
    if start >= buf.len() {
        return ranges;
    }
    for nl in memchr_iter(b'\n', &buf[first_off..]) {
        let abs_nl = first_off + nl;
        let mut end = abs_nl;
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        if end > start && buf[start] != b'#' {
            ranges.push((start, end));
        }
        start = abs_nl + 1;
    }
    if start < buf.len() {
        let mut end = buf.len();
        if end > start && buf[end - 1] == b'\r' {
            end -= 1;
        }
        if end > start && buf[start] != b'#' {
            ranges.push((start, end));
        }
    }
    ranges
}

fn parse_vcf_marker(
    line: &[u8],
    n_samples: usize,
    dr2_table: &Dr2Table,
) -> Result<Option<VcfMarker>> {
    let Some(hdr) = parse_vcf_prefix(line) else {
        return Ok(None);
    };
    let chrom = String::from_utf8_lossy(hdr.chrom).into_owned();
    let ref_allele = String::from_utf8_lossy(hdr.ref_allele).into_owned();
    let alts = split_alts(hdr.alt_raw);
    let n_alts = alts.len();
    let n_alleles = 1 + n_alts;

    let mut dr2 = parse_info_dr2_bytes(hdr.info, n_alts);
    if dr2.is_none() && !dr2_table.is_empty() {
        let vals: Vec<f32> = alts
            .iter()
            .map(|a| {
                dr2_table
                    .get(&(chrom.clone(), hdr.pos, ref_allele.clone(), a.clone()))
                    .copied()
                    .unwrap_or(f32::NAN)
            })
            .collect();
        if vals.iter().any(|v| v.is_finite()) {
            dr2 = Some(vals);
        }
    }

    let use_u8 = n_alleles <= 8;
    let mut gt_u8 = if use_u8 {
        vec![0xFFu8; n_samples]
    } else {
        Vec::new()
    };
    let mut gt_gen = if !use_u8 {
        vec![(-1i16, -1i16, false); n_samples]
    } else {
        Vec::new()
    };
    let mut ds_vec = if hdr.ds_idx.is_some() {
        vec![f32::NAN; n_samples * n_alts]
    } else {
        Vec::new()
    };
    let mut has_phased = false;
    let mut ds_tmp = vec![0.0f32; n_alts];

    let mut cur = hdr.samples_start;
    for s in 0..n_samples {
        let Some(cell) = next_tab(line, &mut cur) else {
            break;
        };
        let (gt_bytes, ds_bytes) = extract_gt_ds_from_cell(cell, hdr.gt_idx, hdr.ds_idx);
        if let Some((a1, a2, phased)) = parse_gt_bytes(gt_bytes) {
            has_phased |= phased;
            if use_u8 {
                if (a1 as usize) < 8 && (a2 as usize) < 8 {
                    gt_u8[s] = (u8::from(phased) << 7) | ((a2 as u8) << 3) | (a1 as u8);
                } else {
                    // Unlikely overflow of 8 alleles; switch not needed since n_alleles <= 8
                }
            } else {
                gt_gen[s] = (a1, a2, phased);
            }
        }
        if hdr.ds_idx.is_some() && parse_ds_into(ds_bytes, n_alts, &mut ds_tmp) {
            let off = s * n_alts;
            ds_vec[off..off + n_alts].copy_from_slice(&ds_tmp);
        }
    }

    Ok(Some(VcfMarker {
        chrom,
        pos: hdr.pos,
        ref_allele,
        alts,
        dr2,
        gts: if use_u8 {
            GtVec::U8(gt_u8)
        } else {
            GtVec::General(gt_gen)
        },
        ds: if hdr.ds_idx.is_some() {
            Some(ds_vec)
        } else {
            None
        },
        has_phased,
    }))
}

fn load_vcf_dataset(
    path: &Path,
    dr2_override: Option<&Path>,
) -> Result<(Vec<String>, Vec<VcfMarker>, Dr2Table)> {
    let dr2_table = match dr2_override {
        Some(p) if p.exists() => load_dr2_tsv(p)?,
        _ => Dr2Table::default(),
    };
    let mut src = VcfSource::open(path)?;
    let (samples, first_buf, first_off) = read_vcf_header_and_first_records(&mut src)?;
    let n_samples = samples.len();
    let mut markers = Vec::new();

    if let Some(buf) = first_buf {
        let ranges = collect_line_ranges(&buf, first_off);
        let parsed: Vec<Option<VcfMarker>> = ranges
            .par_iter()
            .map(|&(s, e)| parse_vcf_marker(&buf[s..e], n_samples, &dr2_table))
            .collect::<Result<Vec<_>>>()?;
        markers.extend(parsed.into_iter().flatten());
    }

    while let Some(buf) = src.next_line_buffer()? {
        let ranges = collect_line_ranges(&buf, 0);
        let parsed: Vec<Option<VcfMarker>> = ranges
            .par_iter()
            .map(|&(s, e)| parse_vcf_marker(&buf[s..e], n_samples, &dr2_table))
            .collect::<Result<Vec<_>>>()?;
        markers.extend(parsed.into_iter().flatten());
    }

    Ok((samples, markers, dr2_table))
}

#[inline]
fn bed_gt_at(row: &[u8], s: usize) -> Option<(i16, i16)> {
    let pair = BED_LUT[row[s >> 2] as usize][s & 3];
    if pair.0 < 0 { None } else { Some(pair) }
}

#[allow(clippy::too_many_arguments)]
fn compare_bed_and_vcf_line(
    bed: &BedDataset,
    bed_idx: usize,
    bed_is_a: bool,
    hdr: &ParsedVcfHeader<'_>,
    line: &[u8],
    n_vcf_samples: usize,
    shared_samples: &[(usize, usize)],
    identity_samples: bool,
    vcf_dr2_table: &Dr2Table,
    b_swapped: bool,
    stats: &mut AccumStats,
    ds_tmp: &mut Vec<f32>,
) {
    let (ref chrom, pos, ref a1, ref a2, bed_dr2) = bed.markers[bed_idx];
    let n_alts_vcf = 1 + hdr.alt_raw.iter().filter(|&&b| b == b',').count();

    let vcf_dr2_vec = parse_info_dr2_bytes(hdr.info, n_alts_vcf).or_else(|| {
        if vcf_dr2_table.is_empty() {
            return None;
        }
        let alts = split_alts(hdr.alt_raw);
        let ref_s = String::from_utf8_lossy(hdr.ref_allele);
        let mut vals: Vec<f32> = alts
            .iter()
            .map(|a| {
                vcf_dr2_table
                    .get(&(chrom.clone(), pos, ref_s.clone().into_owned(), a.clone()))
                    .copied()
                    .unwrap_or(f32::NAN)
            })
            .collect();
        if vals.iter().all(|v| !v.is_finite()) && b_swapped && alts.len() == 1 {
            vals[0] = vcf_dr2_table
                .get(&(chrom.clone(), pos, alts[0].clone(), ref_s.into_owned()))
                .copied()
                .unwrap_or(f32::NAN);
        }
        if vals.iter().any(|v| v.is_finite()) {
            Some(vals)
        } else {
            None
        }
    });

    if let (Some(b_d), Some(v_ds)) = (bed_dr2, vcf_dr2_vec.as_ref()) {
        let v_d = v_ds[0];
        if b_d.is_finite() && v_d.is_finite() {
            let (xa, yb) = if bed_is_a {
                (b_d as f64, v_d as f64)
            } else {
                (v_d as f64, b_d as f64)
            };
            stats.dr2_cov.push(xa, yb);
            stats.dr2_abs_err_sum += (xa - yb).abs();
        }
    }

    let bed_row = &bed.bed_mmap[3 + bed_idx * bed.bytes_per_snp..3 + (bed_idx + 1) * bed.bytes_per_snp];
    let has_ds = hdr.ds_idx.is_some();
    if has_ds {
        ds_tmp.resize(n_alts_vcf, 0.0);
    }

    if identity_samples {
        let mut cur = hdr.samples_start;
        for s in 0..n_vcf_samples {
            let Some(cell) = next_tab(line, &mut cur) else {
                break;
            };
            let Some((ba1, ba2)) = bed_gt_at(bed_row, s) else {
                continue;
            };
            let (gt_bytes, ds_bytes) = extract_gt_ds_from_cell(cell, hdr.gt_idx, hdr.ds_idx);
            let Some((va1, va2, _)) = parse_gt_bytes(gt_bytes) else {
                continue;
            };

            let (ga0, ga1, gb0, gb1) = if bed_is_a {
                if b_swapped {
                    (ba1, ba2, 1 - va1, 1 - va2)
                } else {
                    (ba1, ba2, va1, va2)
                }
            } else if b_swapped {
                (va1, va2, 1 - ba1, 1 - ba2)
            } else {
                (va1, va2, ba1, ba2)
            };

            stats.gt_total += 1;
            let ua = (ga0.min(ga1), ga0.max(ga1));
            let ub = (gb0.min(gb1), gb0.max(gb1));
            let match_gt = ua == ub;
            if match_gt {
                stats.gt_concordant += 1;
            }
            if !(ua == (0, 0) && ub == (0, 0)) {
                stats.gt_nonref_total += 1;
                if match_gt {
                    stats.gt_nonref_concordant += 1;
                }
            }
            let da = (i16::from(ga0 == 1) + i16::from(ga1 == 1)) as f64;
            let db = (i16::from(gb0 == 1) + i16::from(gb1 == 1)) as f64;
            stats.gt_cov.push(da, db);

            if has_ds && parse_ds_into(ds_bytes, n_alts_vcf, ds_tmp) {
                let dsv = ds_tmp[0] as f64;
                if bed_is_a {
                    let vb = if b_swapped { 2.0 - dsv } else { dsv };
                    stats.ds_cov.push(da, vb);
                } else {
                    stats.ds_cov.push(dsv, db);
                }
            }
        }
    } else {
        // Non-identity sample mapping: parse VCF cells into temporary slice first.
        let mut vcf_gts: Vec<Option<(i16, i16)>> = Vec::with_capacity(n_vcf_samples);
        let mut vcf_ds: Vec<f32> = if has_ds {
            Vec::with_capacity(n_vcf_samples)
        } else {
            Vec::new()
        };
        let mut cur = hdr.samples_start;
        for _ in 0..n_vcf_samples {
            let Some(cell) = next_tab(line, &mut cur) else {
                vcf_gts.push(None);
                if has_ds {
                    vcf_ds.push(f32::NAN);
                }
                continue;
            };
            let (gt_bytes, ds_bytes) = extract_gt_ds_from_cell(cell, hdr.gt_idx, hdr.ds_idx);
            vcf_gts.push(parse_gt_bytes(gt_bytes).map(|(x, y, _)| (x, y)));
            if has_ds {
                if parse_ds_into(ds_bytes, n_alts_vcf, ds_tmp) {
                    vcf_ds.push(ds_tmp[0]);
                } else {
                    vcf_ds.push(f32::NAN);
                }
            }
        }
        for &(ia, ib) in shared_samples {
            let (s_bed, s_vcf) = if bed_is_a { (ia, ib) } else { (ib, ia) };
            let Some((ba1, ba2)) = bed_gt_at(bed_row, s_bed) else {
                continue;
            };
            let Some((va1, va2)) = vcf_gts.get(s_vcf).copied().flatten() else {
                continue;
            };
            let (ga0, ga1, gb0, gb1) = if bed_is_a {
                if b_swapped {
                    (ba1, ba2, 1 - va1, 1 - va2)
                } else {
                    (ba1, ba2, va1, va2)
                }
            } else if b_swapped {
                (va1, va2, 1 - ba1, 1 - ba2)
            } else {
                (va1, va2, ba1, ba2)
            };

            stats.gt_total += 1;
            let ua = (ga0.min(ga1), ga0.max(ga1));
            let ub = (gb0.min(gb1), gb0.max(gb1));
            let match_gt = ua == ub;
            if match_gt {
                stats.gt_concordant += 1;
            }
            if !(ua == (0, 0) && ub == (0, 0)) {
                stats.gt_nonref_total += 1;
                if match_gt {
                    stats.gt_nonref_concordant += 1;
                }
            }
            let da = (i16::from(ga0 == 1) + i16::from(ga1 == 1)) as f64;
            let db = (i16::from(gb0 == 1) + i16::from(gb1 == 1)) as f64;
            stats.gt_cov.push(da, db);

            if has_ds {
                let dsv = vcf_ds[s_vcf];
                if dsv.is_finite() {
                    if bed_is_a {
                        let vb = if b_swapped { 2.0 - (dsv as f64) } else { dsv as f64 };
                        stats.ds_cov.push(da, vb);
                    } else {
                        stats.ds_cov.push(dsv as f64, db);
                    }
                }
            }
        }
    }
    let _ = (a1, a2);
    stats.matched_markers += 1;
}

#[allow(clippy::too_many_arguments)]
fn compare_vcf_markers(
    ma: &VcfMarker,
    ma_idx: usize,
    mb_hdr: &ParsedVcfHeader<'_>,
    mb_line: &[u8],
    n_b_samples: usize,
    shared_samples: &[(usize, usize)],
    identity_samples: bool,
    b_dr2_table: &Dr2Table,
    b_swapped: bool,
    stats: &mut AccumStats,
    ds_tmp: &mut Vec<f32>,
) {
    let n_alts = ma.alts.len();
    let n_alts_b = 1 + mb_hdr.alt_raw.iter().filter(|&&b| b == b',').count();

    // DR2 comparison
    let mut dr2_b = parse_info_dr2_bytes(mb_hdr.info, n_alts_b);
    if dr2_b.is_none() && !b_dr2_table.is_empty() {
        let alts_b = split_alts(mb_hdr.alt_raw);
        let ref_b = String::from_utf8_lossy(mb_hdr.ref_allele);
        let mut vals: Vec<f32> = alts_b
            .iter()
            .map(|a| {
                b_dr2_table
                    .get(&(ma.chrom.clone(), ma.pos, ref_b.clone().into_owned(), a.clone()))
                    .copied()
                    .unwrap_or(f32::NAN)
            })
            .collect();
        if vals.iter().all(|v| !v.is_finite()) && b_swapped && alts_b.len() == 1 {
            vals[0] = b_dr2_table
                .get(&(ma.chrom.clone(), ma.pos, alts_b[0].clone(), ref_b.into_owned()))
                .copied()
                .unwrap_or(f32::NAN);
        }
        if vals.iter().any(|v| v.is_finite()) {
            dr2_b = Some(vals);
        }
    }
    if let (Some(va_list), Some(vb_list)) = (ma.dr2.as_ref(), dr2_b.as_ref()) {
        for (&va, &vb) in va_list.iter().zip(vb_list.iter()) {
            if va.is_finite() && vb.is_finite() {
                let fa = va as f64;
                let fb = vb as f64;
                stats.dr2_cov.push(fa, fb);
                stats.dr2_abs_err_sum += (fa - fb).abs();
            }
        }
    }

    let has_ds_a = ma.ds.is_some();
    let has_ds_b = mb_hdr.ds_idx.is_some();
    if has_ds_b {
        ds_tmp.resize(n_alts_b, 0.0);
    }

    let mut switch_codes = if ma.has_phased {
        vec![0u8; shared_samples.len().div_ceil(4)]
    } else {
        Vec::new()
    };
    let mut any_switch_info = false;

    if identity_samples {
        let mut cur = mb_hdr.samples_start;
        for s in 0..shared_samples.len().min(n_b_samples) {
            let Some(cell) = next_tab(mb_line, &mut cur) else {
                break;
            };
            let Some(ga) = ma.gts.get(s) else {
                continue;
            };
            let (gt_bytes, ds_bytes) = extract_gt_ds_from_cell(cell, mb_hdr.gt_idx, mb_hdr.ds_idx);
            let Some(gb_raw) = parse_gt_bytes(gt_bytes) else {
                continue;
            };
            let gb = if b_swapped {
                (1 - gb_raw.0, 1 - gb_raw.1, gb_raw.2)
            } else {
                gb_raw
            };

            stats.gt_total += 1;
            let ua = (ga.0.min(ga.1), ga.0.max(ga.1));
            let ub = (gb.0.min(gb.1), gb.0.max(gb.1));
            let match_gt = ua == ub;
            if match_gt {
                stats.gt_concordant += 1;
            }
            if !(ua == (0, 0) && ub == (0, 0)) {
                stats.gt_nonref_total += 1;
                if match_gt {
                    stats.gt_nonref_concordant += 1;
                }
            }
            if ma.has_phased && ga.2 && gb.2 && ga.0 != ga.1 && match_gt {
                any_switch_info = true;
                let same = ga.0 == gb.0 && ga.1 == gb.1;
                let code = if same { 1u8 } else { 2u8 };
                switch_codes[s >> 2] |= code << ((s & 3) << 1);
            }

            if n_alts == 1 {
                let da = (i16::from(ga.0 == 1) + i16::from(ga.1 == 1)) as f64;
                let db = (i16::from(gb.0 == 1) + i16::from(gb.1 == 1)) as f64;
                stats.gt_cov.push(da, db);

                if has_ds_a || has_ds_b {
                    let va_opt = ma.ds.as_ref().and_then(|v| {
                        let x = v[s];
                        x.is_finite().then_some(x as f64)
                    });
                    let vb_opt = if has_ds_b && parse_ds_into(ds_bytes, 1, ds_tmp) {
                        let x = ds_tmp[0] as f64;
                        Some(if b_swapped { 2.0 - x } else { x })
                    } else {
                        None
                    };
                    if va_opt.is_some() || vb_opt.is_some() {
                        stats
                            .ds_cov
                            .push(va_opt.unwrap_or(da), vb_opt.unwrap_or(db));
                    }
                }
            } else {
                let b_ds_ok = has_ds_b && parse_ds_into(ds_bytes, n_alts_b, ds_tmp);
                for al_pos in 0..n_alts {
                    let al_idx = (al_pos + 1) as i16;
                    let da = (i16::from(ga.0 == al_idx) + i16::from(ga.1 == al_idx)) as f64;
                    let db = (i16::from(gb.0 == al_idx) + i16::from(gb.1 == al_idx)) as f64;
                    stats.gt_cov.push(da, db);
                    if has_ds_a || has_ds_b {
                        let va_opt = ma.ds.as_ref().and_then(|v| {
                            let x = v[s * n_alts + al_pos];
                            x.is_finite().then_some(x as f64)
                        });
                        let vb_opt = if b_ds_ok && al_pos < n_alts_b {
                            let x = ds_tmp[al_pos] as f64;
                            Some(if b_swapped { 2.0 - x } else { x })
                        } else {
                            None
                        };
                        if va_opt.is_some() || vb_opt.is_some() {
                            stats
                                .ds_cov
                                .push(va_opt.unwrap_or(da), vb_opt.unwrap_or(db));
                        }
                    }
                }
            }
        }
    } else {
        // General sample mapping
        let mut b_gts: Vec<Option<(i16, i16, bool)>> = Vec::with_capacity(n_b_samples);
        let mut b_ds: Vec<f32> = if has_ds_b {
            vec![f32::NAN; n_b_samples * n_alts_b]
        } else {
            Vec::new()
        };
        let mut cur = mb_hdr.samples_start;
        for s in 0..n_b_samples {
            let Some(cell) = next_tab(mb_line, &mut cur) else {
                b_gts.push(None);
                continue;
            };
            let (gt_bytes, ds_bytes) = extract_gt_ds_from_cell(cell, mb_hdr.gt_idx, mb_hdr.ds_idx);
            b_gts.push(parse_gt_bytes(gt_bytes));
            if has_ds_b && parse_ds_into(ds_bytes, n_alts_b, ds_tmp) {
                let off = s * n_alts_b;
                b_ds[off..off + n_alts_b].copy_from_slice(ds_tmp);
            }
        }

        for (s_idx, &(ia, ib)) in shared_samples.iter().enumerate() {
            let Some(ga) = ma.gts.get(ia) else {
                continue;
            };
            let Some(gb_raw) = b_gts.get(ib).copied().flatten() else {
                continue;
            };
            let gb = if b_swapped {
                (1 - gb_raw.0, 1 - gb_raw.1, gb_raw.2)
            } else {
                gb_raw
            };
            stats.gt_total += 1;
            let ua = (ga.0.min(ga.1), ga.0.max(ga.1));
            let ub = (gb.0.min(gb.1), gb.0.max(gb.1));
            let match_gt = ua == ub;
            if match_gt {
                stats.gt_concordant += 1;
            }
            if !(ua == (0, 0) && ub == (0, 0)) {
                stats.gt_nonref_total += 1;
                if match_gt {
                    stats.gt_nonref_concordant += 1;
                }
            }
            if ma.has_phased && ga.2 && gb.2 && ga.0 != ga.1 && match_gt {
                any_switch_info = true;
                let same = ga.0 == gb.0 && ga.1 == gb.1;
                let code = if same { 1u8 } else { 2u8 };
                switch_codes[s_idx >> 2] |= code << ((s_idx & 3) << 1);
            }

            for al_pos in 0..n_alts {
                let al_idx = (al_pos + 1) as i16;
                let da = (i16::from(ga.0 == al_idx) + i16::from(ga.1 == al_idx)) as f64;
                let db = (i16::from(gb.0 == al_idx) + i16::from(gb.1 == al_idx)) as f64;
                stats.gt_cov.push(da, db);
                if has_ds_a || has_ds_b {
                    let va_opt = ma.ds.as_ref().and_then(|v| {
                        let x = v[ia * n_alts + al_pos];
                        x.is_finite().then_some(x as f64)
                    });
                    let vb_opt = if has_ds_b && al_pos < n_alts_b {
                        let x = b_ds[ib * n_alts_b + al_pos];
                        x.is_finite().then(|| {
                            let xf = x as f64;
                            if b_swapped { 2.0 - xf } else { xf }
                        })
                    } else {
                        None
                    };
                    if va_opt.is_some() || vb_opt.is_some() {
                        stats
                            .ds_cov
                            .push(va_opt.unwrap_or(da), vb_opt.unwrap_or(db));
                    }
                }
            }
        }
    }

    if any_switch_info {
        stats.switch_entries.push(SwitchEntry {
            chrom: ma.chrom.clone(),
            pos: ma.pos,
            order_idx: ma_idx,
            codes: switch_codes,
        });
    }
    stats.matched_markers += 1;
}

struct ParityReport {
    shared_samples: usize,
    matched_markers: u64,
    allele_mismatches: u64,
    genotypes_compared: u64,
    genotype_concordance: Option<f64>,
    nonref_genotypes_compared: u64,
    nonref_genotype_concordance: Option<f64>,
    switch_errors: u64,
    switch_opportunities: u64,
    switch_error_rate: Option<f64>,
    gt_dosage_r: Option<f64>,
    gt_dosage_r2: Option<f64>,
    ds_dosage_r: Option<f64>,
    ds_dosage_r2: Option<f64>,
    dr2_markers_compared: u64,
    dr2_r: Option<f64>,
    dr2_r2: Option<f64>,
    dr2_mae: Option<f64>,
}

fn finalize_report(
    n_shared_samples: usize,
    mut stats: AccumStats,
    allele_mismatches: u64,
) -> ParityReport {
    let mut switch_errors = 0u64;
    let mut switch_opportunities = 0u64;
    if !stats.switch_entries.is_empty() && n_shared_samples > 0 {
        stats.switch_entries.sort_by(|a, b| {
            a.chrom
                .cmp(&b.chrom)
                .then_with(|| a.pos.cmp(&b.pos))
                .then_with(|| a.order_idx.cmp(&b.order_idx))
        });
        let mut prev: Vec<u8> = vec![0u8; n_shared_samples];
        for entry in &stats.switch_entries {
            for (s, p_slot) in prev.iter_mut().enumerate() {
                let code = (entry.codes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                if code != 0 {
                    if *p_slot != 0 {
                        switch_opportunities += 1;
                        if code != *p_slot {
                            switch_errors += 1;
                        }
                    }
                    *p_slot = code;
                }
            }
        }
    }

    let (gt_r, gt_r2) = stats.gt_cov.pearson();
    let (ds_r, ds_r2) = stats.ds_cov.pearson();
    let (dr2_r, dr2_r2) = stats.dr2_cov.pearson();
    let dr2_mae = if stats.dr2_cov.n > 0 {
        Some(stats.dr2_abs_err_sum / (stats.dr2_cov.n as f64))
    } else {
        None
    };

    ParityReport {
        shared_samples: n_shared_samples,
        matched_markers: stats.matched_markers,
        allele_mismatches,
        genotypes_compared: stats.gt_total,
        genotype_concordance: (stats.gt_total > 0)
            .then_some(stats.gt_concordant as f64 / stats.gt_total as f64),
        nonref_genotypes_compared: stats.gt_nonref_total,
        nonref_genotype_concordance: (stats.gt_nonref_total > 0)
            .then_some(stats.gt_nonref_concordant as f64 / stats.gt_nonref_total as f64),
        switch_errors,
        switch_opportunities,
        switch_error_rate: (switch_opportunities > 0)
            .then_some(switch_errors as f64 / switch_opportunities as f64),
        gt_dosage_r: gt_r,
        gt_dosage_r2: gt_r2,
        ds_dosage_r: ds_r,
        ds_dosage_r2: ds_r2,
        dr2_markers_compared: stats.dr2_cov.n,
        dr2_r,
        dr2_r2,
        dr2_mae,
    }
}

fn build_shared_samples(samples_a: &[String], samples_b: &[String]) -> (Vec<(usize, usize)>, bool) {
    let mut b_map = FxHashMap::with_capacity_and_hasher(samples_b.len(), Default::default());
    for (i, sid) in samples_b.iter().enumerate() {
        b_map.insert(sid.as_str(), i);
    }
    let shared: Vec<(usize, usize)> = samples_a
        .iter()
        .enumerate()
        .filter_map(|(ia, sid)| b_map.get(sid.as_str()).map(|&ib| (ia, ib)))
        .collect();
    let identity = shared.len() == samples_a.len()
        && shared.len() == samples_b.len()
        && shared
            .iter()
            .enumerate()
            .all(|(k, &(ia, ib))| ia == k && ib == k);
    (shared, identity)
}

fn run_bed_vs_vcf(
    bed_path: &Path,
    bed_dr2: Option<&Path>,
    vcf_path: &Path,
    vcf_dr2: Option<&Path>,
    bed_is_a: bool,
) -> Result<ParityReport> {
    let bed = load_bed_dataset(bed_path, bed_dr2)?;
    let vcf_dr2_table = match vcf_dr2 {
        Some(p) if p.exists() => load_dr2_tsv(p)?,
        _ => Dr2Table::default(),
    };

    let mut vcf_src = VcfSource::open(vcf_path)?;
    let (vcf_samples, first_buf, first_off) = read_vcf_header_and_first_records(&mut vcf_src)?;
    let n_vcf_samples = vcf_samples.len();
    let (shared_samples, identity_samples) = if bed_is_a {
        build_shared_samples(&bed.samples, &vcf_samples)
    } else {
        build_shared_samples(&vcf_samples, &bed.samples)
    };

    // Group BED markers by (chrom, pos)
    let mut key_map: FxHashMap<(&str, u32), usize> =
        FxHashMap::with_capacity_and_hasher(bed.markers.len(), Default::default());
    let mut keys: Vec<(&str, u32, Vec<usize>)> = Vec::with_capacity(bed.markers.len());
    for (idx, (chrom, pos, _, _, _)) in bed.markers.iter().enumerate() {
        if let Some(&kid) = key_map.get(&(chrom.as_str(), *pos)) {
            keys[kid].2.push(idx);
        } else {
            let kid = keys.len();
            key_map.insert((chrom.as_str(), *pos), kid);
            keys.push((chrom.as_str(), *pos, vec![idx]));
        }
    }

    let bed_used: Vec<AtomicBool> = (0..bed.markers.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let key_seen: Vec<AtomicBool> = (0..keys.len()).map(|_| AtomicBool::new(false)).collect();
    let key_matched: Vec<AtomicBool> = (0..keys.len()).map(|_| AtomicBool::new(false)).collect();

    let mut total_stats = AccumStats::default();
    let mut deferred_dup_lines: Vec<(usize, Vec<u8>)> = Vec::new();

    let mut process_batch = |buf: &[u8], off: usize| {
        let ranges = collect_line_ranges(buf, off);
        let (batch_stats, batch_deferred): (AccumStats, Vec<(usize, Vec<u8>)>) = ranges
            .par_iter()
            .fold(
                || (AccumStats::default(), Vec::new(), Vec::new()),
                |(mut st, mut def, mut ds_tmp), &(s, e)| {
                    let line = &buf[s..e];
                    if let Some(hdr) = parse_vcf_prefix(line)
                        && let Ok(chrom_str) = std::str::from_utf8(hdr.chrom)
                        && let Some(&kid) = key_map.get(&(chrom_str, hdr.pos))
                    {
                        key_seen[kid].store(true, Ordering::Relaxed);
                        let bed_indices = &keys[kid].2;
                        if bed_indices.len() == 1 {
                            let bed_idx = bed_indices[0];
                            let (_, _, ref a1, ref a2, _) = bed.markers[bed_idx];
                            let swapped = if hdr.ref_allele == a2.as_bytes()
                                && hdr.alt_raw == a1.as_bytes()
                            {
                                Some(false)
                            } else if hdr.ref_allele == a1.as_bytes()
                                && hdr.alt_raw == a2.as_bytes()
                            {
                                Some(true)
                            } else {
                                None
                            };
                            if let Some(sw) = swapped
                                && !bed_used[bed_idx].swap(true, Ordering::AcqRel)
                            {
                                key_matched[kid].store(true, Ordering::Relaxed);
                                compare_bed_and_vcf_line(
                                    &bed,
                                    bed_idx,
                                    bed_is_a,
                                    &hdr,
                                    line,
                                    n_vcf_samples,
                                    &shared_samples,
                                    identity_samples,
                                    &vcf_dr2_table,
                                    sw,
                                    &mut st,
                                    &mut ds_tmp,
                                );
                            }
                        } else {
                            def.push((kid, line.to_vec()));
                        }
                    }
                    (st, def, ds_tmp)
                },
            )
            .map(|(st, def, _)| (st, def))
            .reduce(
                || (AccumStats::default(), Vec::new()),
                |(mut a, mut da), (b, mut db)| {
                    a.merge(b);
                    da.append(&mut db);
                    (a, da)
                },
            );
        total_stats.merge(batch_stats);
        deferred_dup_lines.extend(batch_deferred);
    };

    if let Some(buf) = first_buf {
        process_batch(&buf, first_off);
    }
    while let Some(buf) = vcf_src.next_line_buffer()? {
        process_batch(&buf, 0);
    }

    // Resolve rare multi-record positions sequentially in file order
    if !deferred_dup_lines.is_empty() {
        let mut by_kid: FxHashMap<usize, Vec<Vec<u8>>> = FxHashMap::default();
        for (kid, line) in deferred_dup_lines {
            by_kid.entry(kid).or_default().push(line);
        }
        let mut ds_tmp = Vec::new();
        for (kid, lines) in by_kid {
            let bed_indices = &keys[kid].2;
            let mut used_b = vec![false; lines.len()];
            for &bed_idx in bed_indices {
                let (_, _, ref a1, ref a2, _) = bed.markers[bed_idx];
                for (bi, line) in lines.iter().enumerate() {
                    if used_b[bi] {
                        continue;
                    }
                    if let Some(hdr) = parse_vcf_prefix(line) {
                        let swapped =
                            if hdr.ref_allele == a2.as_bytes() && hdr.alt_raw == a1.as_bytes() {
                                Some(false)
                            } else if hdr.ref_allele == a1.as_bytes()
                                && hdr.alt_raw == a2.as_bytes()
                            {
                                Some(true)
                            } else {
                                None
                            };
                        if let Some(sw) = swapped {
                            used_b[bi] = true;
                            key_matched[kid].store(true, Ordering::Relaxed);
                            compare_bed_and_vcf_line(
                                &bed,
                                bed_idx,
                                bed_is_a,
                                &hdr,
                                line,
                                n_vcf_samples,
                                &shared_samples,
                                identity_samples,
                                &vcf_dr2_table,
                                sw,
                                &mut total_stats,
                                &mut ds_tmp,
                            );
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut allele_mismatches = 0u64;
    for (seen, matched) in key_seen.iter().zip(key_matched.iter()) {
        if seen.load(Ordering::Relaxed) && !matched.load(Ordering::Relaxed) {
            allele_mismatches += 1;
        }
    }

    Ok(finalize_report(
        shared_samples.len(),
        total_stats,
        allele_mismatches,
    ))
}

fn run_vcf_vs_vcf(
    path_a: &Path,
    dr2_a: Option<&Path>,
    path_b: &Path,
    dr2_b: Option<&Path>,
) -> Result<ParityReport> {
    let (samples_a, markers_a, _dr2_a_table) = load_vcf_dataset(path_a, dr2_a)?;
    let b_dr2_table = match dr2_b {
        Some(p) if p.exists() => load_dr2_tsv(p)?,
        _ => Dr2Table::default(),
    };

    let mut src_b = VcfSource::open(path_b)?;
    let (samples_b, first_buf, first_off) = read_vcf_header_and_first_records(&mut src_b)?;
    let n_b_samples = samples_b.len();
    let (shared_samples, identity_samples) = build_shared_samples(&samples_a, &samples_b);

    let mut key_map: FxHashMap<(&str, u32), usize> =
        FxHashMap::with_capacity_and_hasher(markers_a.len(), Default::default());
    let mut keys: Vec<(&str, u32, Vec<usize>)> = Vec::with_capacity(markers_a.len());
    for (idx, m) in markers_a.iter().enumerate() {
        if let Some(&kid) = key_map.get(&(m.chrom.as_str(), m.pos)) {
            keys[kid].2.push(idx);
        } else {
            let kid = keys.len();
            key_map.insert((m.chrom.as_str(), m.pos), kid);
            keys.push((m.chrom.as_str(), m.pos, vec![idx]));
        }
    }

    let a_used: Vec<AtomicBool> = (0..markers_a.len())
        .map(|_| AtomicBool::new(false))
        .collect();
    let key_seen: Vec<AtomicBool> = (0..keys.len()).map(|_| AtomicBool::new(false)).collect();
    let key_matched: Vec<AtomicBool> = (0..keys.len()).map(|_| AtomicBool::new(false)).collect();

    let mut total_stats = AccumStats::default();
    let mut deferred_dup_lines: Vec<(usize, Vec<u8>)> = Vec::new();

    let mut process_batch = |buf: &[u8], off: usize| {
        let ranges = collect_line_ranges(buf, off);
        let (batch_stats, batch_deferred): (AccumStats, Vec<(usize, Vec<u8>)>) = ranges
            .par_iter()
            .fold(
                || (AccumStats::default(), Vec::new(), Vec::new()),
                |(mut st, mut def, mut ds_tmp), &(s, e)| {
                    let line = &buf[s..e];
                    if let Some(hdr) = parse_vcf_prefix(line)
                        && let Ok(chrom_str) = std::str::from_utf8(hdr.chrom)
                        && let Some(&kid) = key_map.get(&(chrom_str, hdr.pos))
                    {
                        key_seen[kid].store(true, Ordering::Relaxed);
                        let a_indices = &keys[kid].2;
                        if a_indices.len() == 1 {
                            let ma_idx = a_indices[0];
                            let ma = &markers_a[ma_idx];
                            let swapped = if hdr.ref_allele == ma.ref_allele.as_bytes()
                                && alts_match_bytes(&ma.alts, hdr.alt_raw)
                            {
                                Some(false)
                            } else if ma.alts.len() == 1
                                && hdr.ref_allele == ma.alts[0].as_bytes()
                                && hdr.alt_raw == ma.ref_allele.as_bytes()
                            {
                                Some(true)
                            } else {
                                None
                            };
                            if let Some(sw) = swapped
                                && !a_used[ma_idx].swap(true, Ordering::AcqRel)
                            {
                                key_matched[kid].store(true, Ordering::Relaxed);
                                compare_vcf_markers(
                                    ma,
                                    ma_idx,
                                    &hdr,
                                    line,
                                    n_b_samples,
                                    &shared_samples,
                                    identity_samples,
                                    &b_dr2_table,
                                    sw,
                                    &mut st,
                                    &mut ds_tmp,
                                );
                            }
                        } else {
                            def.push((kid, line.to_vec()));
                        }
                    }
                    (st, def, ds_tmp)
                },
            )
            .map(|(st, def, _)| (st, def))
            .reduce(
                || (AccumStats::default(), Vec::new()),
                |(mut a, mut da), (b, mut db)| {
                    a.merge(b);
                    da.append(&mut db);
                    (a, da)
                },
            );
        total_stats.merge(batch_stats);
        deferred_dup_lines.extend(batch_deferred);
    };

    if let Some(buf) = first_buf {
        process_batch(&buf, first_off);
    }
    while let Some(buf) = src_b.next_line_buffer()? {
        process_batch(&buf, 0);
    }

    if !deferred_dup_lines.is_empty() {
        let mut by_kid: FxHashMap<usize, Vec<Vec<u8>>> = FxHashMap::default();
        for (kid, line) in deferred_dup_lines {
            by_kid.entry(kid).or_default().push(line);
        }
        let mut ds_tmp = Vec::new();
        for (kid, lines) in by_kid {
            let a_indices = &keys[kid].2;
            let mut used_b = vec![false; lines.len()];
            for &ma_idx in a_indices {
                let ma = &markers_a[ma_idx];
                for (bi, line) in lines.iter().enumerate() {
                    if used_b[bi] {
                        continue;
                    }
                    if let Some(hdr) = parse_vcf_prefix(line) {
                        let swapped = if hdr.ref_allele == ma.ref_allele.as_bytes()
                            && alts_match_bytes(&ma.alts, hdr.alt_raw)
                        {
                            Some(false)
                        } else if ma.alts.len() == 1
                            && hdr.ref_allele == ma.alts[0].as_bytes()
                            && hdr.alt_raw == ma.ref_allele.as_bytes()
                        {
                            Some(true)
                        } else {
                            None
                        };
                        if let Some(sw) = swapped {
                            used_b[bi] = true;
                            key_matched[kid].store(true, Ordering::Relaxed);
                            compare_vcf_markers(
                                ma,
                                ma_idx,
                                &hdr,
                                line,
                                n_b_samples,
                                &shared_samples,
                                identity_samples,
                                &b_dr2_table,
                                sw,
                                &mut total_stats,
                                &mut ds_tmp,
                            );
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut allele_mismatches = 0u64;
    for (seen, matched) in key_seen.iter().zip(key_matched.iter()) {
        if seen.load(Ordering::Relaxed) && !matched.load(Ordering::Relaxed) {
            allele_mismatches += 1;
        }
    }

    Ok(finalize_report(
        shared_samples.len(),
        total_stats,
        allele_mismatches,
    ))
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.12}"),
        _ => "null".to_owned(),
    }
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.6}"),
        _ => "n/a".to_owned(),
    }
}

fn main() -> Result<()> {
    let opts = parse_cli()?;
    let a_is_bed = is_bed_input(&opts.input_a);
    let b_is_bed = is_bed_input(&opts.input_b);

    let report = match (a_is_bed, b_is_bed) {
        (true, false) => run_bed_vs_vcf(
            &opts.input_a,
            opts.dr2_a.as_deref(),
            &opts.input_b,
            opts.dr2_b.as_deref(),
            true,
        )?,
        (false, true) => run_bed_vs_vcf(
            &opts.input_b,
            opts.dr2_b.as_deref(),
            &opts.input_a,
            opts.dr2_a.as_deref(),
            false,
        )?,
        (false, false) => run_vcf_vs_vcf(
            &opts.input_a,
            opts.dr2_a.as_deref(),
            &opts.input_b,
            opts.dr2_b.as_deref(),
        )?,
        (true, true) => bail!("fast_parity requires at least one VCF/VCF.GZ input"),
    };

    if opts.json {
        println!(
            "{{\n  \"shared_samples\": {},\n  \"matched_markers\": {},\n  \"n_markers\": {},\n  \"allele_mismatches\": {},\n  \"genotypes_compared\": {},\n  \"genotype_concordance\": {},\n  \"nonref_genotypes_compared\": {},\n  \"nonref_genotype_concordance\": {},\n  \"switch_errors\": {},\n  \"switch_opportunities\": {},\n  \"switch_error_rate\": {},\n  \"gt_dosage_r\": {},\n  \"gt_dosage_r2\": {},\n  \"ds_dosage_r\": {},\n  \"ds_dosage_r2\": {},\n  \"dr2_markers_compared\": {},\n  \"dr2_r\": {},\n  \"dr2_r2\": {},\n  \"dr2_mae\": {}\n}}",
            report.shared_samples,
            report.matched_markers,
            report.matched_markers,
            report.allele_mismatches,
            report.genotypes_compared,
            json_opt_f64(report.genotype_concordance),
            report.nonref_genotypes_compared,
            json_opt_f64(report.nonref_genotype_concordance),
            report.switch_errors,
            report.switch_opportunities,
            json_opt_f64(report.switch_error_rate),
            json_opt_f64(report.gt_dosage_r),
            json_opt_f64(report.gt_dosage_r2),
            json_opt_f64(report.ds_dosage_r),
            json_opt_f64(report.ds_dosage_r2),
            report.dr2_markers_compared,
            json_opt_f64(report.dr2_r),
            json_opt_f64(report.dr2_r2),
            json_opt_f64(report.dr2_mae),
        );
    } else {
        println!("Shared samples       : {}", report.shared_samples);
        println!(
            "Matched markers      : {} (allele mismatches: {})",
            report.matched_markers, report.allele_mismatches
        );
        println!("Genotypes compared   : {}", report.genotypes_compared);
        println!(
            "Genotype concordance : {}",
            fmt_opt_f64(report.genotype_concordance)
        );
        println!(
            "Non-ref concordance  : {} (n={})",
            fmt_opt_f64(report.nonref_genotype_concordance),
            report.nonref_genotypes_compared
        );
        println!(
            "Switch error rate    : {} ({}/{})",
            fmt_opt_f64(report.switch_error_rate),
            report.switch_errors,
            report.switch_opportunities
        );
        println!(
            "GT dosage r / r^2    : {} / {}",
            fmt_opt_f64(report.gt_dosage_r),
            fmt_opt_f64(report.gt_dosage_r2)
        );
        println!(
            "DS dosage r / r^2    : {} / {}",
            fmt_opt_f64(report.ds_dosage_r),
            fmt_opt_f64(report.ds_dosage_r2)
        );
        println!(
            "DR2 r / r^2 / MAE    : {} / {} / {} (n={})",
            fmt_opt_f64(report.dr2_r),
            fmt_opt_f64(report.dr2_r2),
            fmt_opt_f64(report.dr2_mae),
            report.dr2_markers_compared
        );
    }

    let mut ok = true;
    if let Some(min_c) = opts.min_concordance
        && report.genotype_concordance.is_none_or(|v| v < min_c)
    {
        ok = false;
    }
    if let Some(min_r2) = opts.min_dosage_r2 {
        let r2 = report.ds_dosage_r2.or(report.gt_dosage_r2);
        if r2.is_none_or(|v| v < min_r2) {
            ok = false;
        }
    }
    if let Some(max_sw) = opts.max_switch_error
        && report.switch_error_rate.is_none_or(|v| v > max_sw)
    {
        ok = false;
    }
    if let Some(min_dr2) = opts.min_dr2_r
        && report.dr2_r.is_none_or(|v| v < min_dr2)
    {
        ok = false;
    }
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}
