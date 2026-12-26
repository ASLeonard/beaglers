//! Zero-copy parsing of VCF record lines: fixed columns, INFO lookups, FORMAT layout and
//! per-sample cell boundaries.

use anyhow::Result;
use memchr::{memchr, memchr_iter};
use rustc_hash::FxHasher;
use std::hash::Hasher;
use std::path::Path;

use crate::genotype::parse_fast_f32;
use crate::input::first_records;

/// The fixed columns of one record, borrowed from the line.
pub struct Record<'a> {
    pub chrom: &'a [u8],
    pub pos: u64,
    pub refa: &'a [u8],
    pub alt: &'a [u8],
    pub info: &'a [u8],
    pub format: &'a [u8],
    /// Byte offset of the first sample column (or `line.len()` if there are none).
    pub samples_at: usize,
}

impl<'a> Record<'a> {
    #[inline]
    pub fn parse(line: &'a [u8]) -> Option<Self> {
        let mut starts = [0usize; 10];
        let mut k = 1usize;
        for tab in memchr_iter(b'\t', line) {
            starts[k] = tab + 1;
            k += 1;
            if k == 10 {
                break;
            }
        }
        if k < 9 {
            return None;
        }
        let field = |i: usize| -> &'a [u8] {
            let end = if i + 1 < k { starts[i + 1] - 1 } else { line.len() };
            &line[starts[i]..end]
        };
        Some(Self {
            chrom: field(0),
            pos: parse_u64(field(1))?,
            refa: field(3),
            alt: field(4),
            info: field(7),
            format: field(8),
            samples_at: if k == 10 { starts[9] } else { line.len() },
        })
    }

    #[inline]
    pub fn is_multiallelic(&self) -> bool {
        memchr(b',', self.alt).is_some()
    }

    #[inline]
    pub fn is_imputed(&self) -> bool {
        self.info.split(|&b| b == b';').any(|t| t == b"IMP")
    }

    #[inline]
    pub fn info_value(&self, key: &str) -> Option<&'a [u8]> {
        let key = key.as_bytes();
        self.info.split(|&b| b == b';').find_map(|t| {
            let (k, v) = t.split_once(|&b| b == b'=')?;
            (k == key).then_some(v)
        })
    }

    /// First value of a numeric INFO field (e.g. `DR2`).
    #[inline]
    pub fn info_first(&self, key: &str) -> Option<f32> {
        let v = self.info_value(key)?;
        let head = v.split_once(|&b| b == b',').map_or(v, |(h, _)| h);
        parse_fast_f32(head)
    }

    /// Sum of a Number=A INFO field (e.g. total ALT frequency from `AF`).
    #[inline]
    pub fn info_sum(&self, key: &str) -> Option<f32> {
        let v = self.info_value(key)?;
        let mut sum = 0.0f32;
        for x in v.split(|&b| b == b',') {
            sum += parse_fast_f32(x)?;
        }
        Some(sum)
    }

    /// Identity of the marker (CHROM, POS, REF, ALT) as a 64-bit hash.
    pub fn key_hash(&self) -> u64 {
        let mut h = FxHasher::default();
        h.write(self.chrom);
        h.write_u8(0);
        h.write_u64(self.pos);
        h.write(self.refa);
        h.write_u8(0);
        h.write(self.alt);
        h.finish()
    }
}

#[inline]
fn parse_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut v = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
    }
    Some(v)
}

/// Positions of the FORMAT subfields this tool understands (-1 = absent).
#[derive(Clone, Copy)]
pub struct Format {
    pub gt: i8,
    pub ds: i8,
    pub gp: i8,
    pub ap1: i8,
    pub ap2: i8,
    /// Highest index needed, so cell parsing can stop early.
    pub last: i8,
}

impl Format {
    #[inline]
    pub fn parse(format: &[u8]) -> Self {
        let mut f = Self {
            gt: -1,
            ds: -1,
            gp: -1,
            ap1: -1,
            ap2: -1,
            last: -1,
        };
        for (i, id) in format.split(|&b| b == b':').enumerate() {
            let i = i8::try_from(i).unwrap_or(i8::MAX);
            let slot = match id {
                b"GT" => &mut f.gt,
                b"DS" => &mut f.ds,
                b"GP" => &mut f.gp,
                b"AP1" => &mut f.ap1,
                b"AP2" => &mut f.ap2,
                _ => continue,
            };
            *slot = i;
            f.last = f.last.max(i);
        }
        f
    }
}

/// Fills `out` with the `[start, end)` byte range of every sample cell.
pub fn cell_ranges(line: &[u8], samples_at: usize, out: &mut Vec<(u32, u32)>) {
    out.clear();
    if samples_at >= line.len() {
        return;
    }
    let mut start = samples_at;
    for tab in memchr_iter(b'\t', &line[samples_at..]) {
        let end = samples_at + tab;
        out.push((start as u32, end as u32));
        start = end + 1;
    }
    out.push((start as u32, line.len() as u32));
}

/// Inspects the first data buffer of `path` and returns `(format_decimals, af_decimals)`:
/// - `format_decimals`: max decimal digits printed in `DS`/`GP`/`AP1`/`AP2`
/// - `af_decimals`: decimal digits printed in `INFO/AF` (evaluated on `AF >= 0.1` when present,
///   so Beagle 4.1 2-sig-fig `MC2` formatting reports `2` rather than `4` from rare sites).
pub fn printed_decimals(path: &Path) -> Result<(Option<u32>, Option<u32>)> {
    const MAX_LINES: usize = 2000;
    const MAX_CELLS: usize = 64;
    let buf = first_records(path)?;
    let mut fmt_best: Option<u32> = None;
    let mut af_common_best: Option<u32> = None;
    let mut af_any_best: Option<u32> = None;
    for line in buf.split(|&b| b == b'\n').take(MAX_LINES) {
        let Some(rec) = Record::parse(line) else { continue };
        if let Some(af_raw) = rec.info_value("AF") {
            for tok in af_raw.split(|&b| b == b',') {
                if let Some((_, frac)) = tok.split_once(|&b| b == b'.') {
                    let d = frac.iter().take_while(|c| c.is_ascii_digit()).count() as u32;
                    if d > 0 {
                        af_any_best = Some(af_any_best.map_or(d, |b| b.max(d)));
                        if let Some(v) = parse_fast_f32(tok)
                            && (0.1..=0.99).contains(&v)
                        {
                            af_common_best = Some(af_common_best.map_or(d, |b| b.max(d)));
                        }
                    }
                }
            }
        }
        let f = Format::parse(rec.format);
        let wanted = [f.ds, f.gp, f.ap1, f.ap2];
        for cell in line[rec.samples_at..].split(|&b| b == b'\t').take(MAX_CELLS) {
            for (i, tok) in cell.split(|&b| b == b':').enumerate() {
                if !wanted.iter().any(|&w| w >= 0 && w as usize == i) {
                    continue;
                }
                for num in tok.split(|&b| b == b',') {
                    if let Some((_, frac)) = num.split_once(|&b| b == b'.') {
                        let d = frac.iter().take_while(|c| c.is_ascii_digit()).count() as u32;
                        if d > 0 {
                            fmt_best = Some(fmt_best.map_or(d, |b| b.max(d)));
                        }
                    }
                }
            }
        }
    }
    Ok((fmt_best, af_common_best.or(af_any_best)))
}
