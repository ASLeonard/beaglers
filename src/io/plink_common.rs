//! Shared 2-bit SIMD/scalar encoders, QC/allele walkers, and sidecar writers for PLINK
//! `.bed` and `.pgen` outputs.

use crate::core::{BedMultiallelic, Pedigree, SampleTable};
use crate::io::ImputedSiteSummary;
use anyhow::Result;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[inline(always)]
fn code_2bit_alt<const IS_BED: bool>(a1: u8, a2: u8, alt_idx: usize) -> u8 {
    if a1 == u8::MAX || a2 == u8::MAX {
        if IS_BED { 0b01 } else { 0b11 }
    } else {
        let idx = usize::from(a1 as usize == alt_idx) + usize::from(a2 as usize == alt_idx);
        if IS_BED {
            const BED_CODES: [u8; 3] = [0b11, 0b10, 0b00];
            BED_CODES[idx]
        } else {
            idx as u8
        }
    }
}

/// Shared scalar 2-bit genotype encoder starting from `start_sample` for allele `alt_idx`.
fn encode_2bit_alt_from<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    alt_idx: usize,
    out_row: &mut [u8],
    start_sample: usize,
) {
    let full_end = n_samples & !3;
    let mut out_idx = start_sample >> 2;
    let (quads, _) = hap_alleles[start_sample * 2..full_end * 2].as_chunks::<8>();
    for q in quads {
        let c0 = code_2bit_alt::<IS_BED>(q[0], q[1], alt_idx);
        let c1 = code_2bit_alt::<IS_BED>(q[2], q[3], alt_idx);
        let c2 = code_2bit_alt::<IS_BED>(q[4], q[5], alt_idx);
        let c3 = code_2bit_alt::<IS_BED>(q[6], q[7], alt_idx);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        out_idx += 1;
    }
    if full_end < n_samples {
        let (tail_pairs, _) = hap_alleles[full_end * 2..n_samples * 2].as_chunks::<2>();
        let mut last_byte = 0u8;
        for (i, &[a1, a2]) in tail_pairs.iter().enumerate() {
            last_byte |= code_2bit_alt::<IS_BED>(a1, a2, alt_idx) << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
}

/// Scalar 2-bit biallelic encoder starting from sample `start_sample`.
///
/// - `IS_BED = true`: `(0,0) -> 0b11`, `het -> 0b10`, `(1,1) -> 0b00`, `missing -> 0b01`.
/// - `IS_BED = false` (PGEN): `(0,0) -> 0b00`, `het -> 0b01`, `(1,1) -> 0b10`, `missing -> 0b11`.
pub(crate) fn encode_2bit_biallelic_scalar_from<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    start_sample: usize,
) {
    encode_2bit_alt_from::<IS_BED>(hap_alleles, n_samples, 1, out_row, start_sample);
}

/// Scalar 2-bit encoder for multiallelic split ALT allele `alt_idx`, packing 4 samples/byte (LSB-first).
///
/// - `IS_BED = true`: `(ref/ref) -> 0b11`, `het -> 0b10`, `(alt/alt) -> 0b00`, `missing -> 0b01`.
/// - `IS_BED = false` (PGEN): dosage of `alt_idx` (`0`, `1`, `2`), `missing -> 0b11`.
pub(crate) fn encode_2bit_multiallelic_alt<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    alt_idx: usize,
    out_row: &mut [u8],
) {
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    encode_2bit_alt_from::<IS_BED>(hap_alleles, n_samples, alt_idx, out_row, 0);
}

/// Computes `(2bit_gt_code, optional_dosage_f32)` for a sample and split allele `alt_idx`.
/// For `IS_BED = true`, dosage calculation is compiled out and `None` is returned.
#[inline]
pub(crate) fn sample_2bit_gt_and_dosage<const IS_BED: bool>(
    site: &ImputedSiteSummary,
    sample: usize,
    alt_idx: usize,
    n_al: usize,
    hardcall_thresh: f32,
) -> (u8, Option<f32>) {
    let h1 = sample << 1;
    let h2 = h1 | 1;
    if site.hap_alleles[h1] == u8::MAX || site.hap_alleles[h2] == u8::MAX {
        return (
            if IS_BED { 0b01 } else { 0b11 },
            (!IS_BED).then_some(crate::core::MISSING_F32),
        );
    }

    let n_alt = n_al.saturating_sub(1);
    let ds_val = if !IS_BED && n_alt >= 1 && alt_idx >= 1 && alt_idx <= n_alt {
        site.dosages
            .as_ref()
            .map(|v| v[sample * n_alt + (alt_idx - 1)])
    } else {
        None
    };

    if let Some(ref gp) = site.genotype_probs {
        let (p00, p01, p11) = if n_al == 2 && alt_idx == 1 {
            let base = sample * 3;
            (gp[base], gp[base + 1], gp[base + 2])
        } else {
            let n_gt = (n_al * (n_al + 1)) >> 1;
            let base = sample * n_gt;
            let mut p00 = 0.0f32;
            let mut p01 = 0.0f32;
            let mut p11 = 0.0f32;
            let mut gt = 0usize;
            for i2 in 0..n_al {
                for i1 in 0..=i2 {
                    let p = gp[base + gt];
                    match usize::from(i1 == alt_idx) + usize::from(i2 == alt_idx) {
                        0 => p00 += p,
                        1 => p01 += p,
                        _ => p11 += p,
                    }
                    gt += 1;
                }
            }
            (p00, p01, p11)
        };
        let gt = probs_to_2bit_code::<IS_BED>(p00, p01, p11, hardcall_thresh);
        let ds = if !IS_BED {
            ds_val.or(Some(p01 + 2.0 * p11))
        } else {
            None
        };
        return (gt, ds);
    }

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
        let gt = probs_to_2bit_code::<IS_BED>(p00, p01, p11, hardcall_thresh);
        let ds = if !IS_BED { ds_val.or(Some(p1 + p2)) } else { None };
        return (gt, ds);
    }

    let gt = code_2bit_alt::<IS_BED>(site.hap_alleles[h1], site.hap_alleles[h2], alt_idx);
    let ds = if !IS_BED {
        ds_val.or_else(|| {
            site.dosages
                .as_ref()
                .map(|_| if gt == 0b11 { f32::NAN } else { gt as f32 })
        })
    } else {
        None
    };
    (gt, ds)
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct PlinkAltOutcome {
    pub skipped_qc: usize,
    pub skipped_multiallelic: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum PlinkAlts<'a> {
    Raw { alt_raw: &'a str, n_alleles: usize },
    Slice(&'a [String]),
}

/// Evaluates QC (`min_dr2`, `min_maf`) and multiallelic splitting policy across biallelic/multiallelic
/// sites, invoking `emit(alt_idx, alt_str, af_val, dr2_val)` for each retained split allele.
#[allow(clippy::too_many_arguments)]
pub(crate) fn for_each_plink_alt<'a>(
    dr2: f32,
    min_dr2: f32,
    min_maf: f32,
    multiallelic: BedMultiallelic,
    af: &[f32],
    allele_dr2: &[f32],
    alts: PlinkAlts<'a>,
    mut emit: impl FnMut(usize, &'a str, f32, f32) -> Result<()>,
) -> Result<PlinkAltOutcome> {
    if dr2 < min_dr2 {
        return Ok(PlinkAltOutcome {
            skipped_qc: 1,
            skipped_multiallelic: 0,
        });
    }
    let n_alt = match alts {
        PlinkAlts::Raw { alt_raw, n_alleles } => {
            if n_alleles <= 1 || alt_raw == "." {
                0
            } else {
                n_alleles - 1
            }
        }
        PlinkAlts::Slice(s) => s.len(),
    };
    if n_alt == 0 {
        if min_maf > 0.0 {
            return Ok(PlinkAltOutcome {
                skipped_qc: 1,
                skipped_multiallelic: 0,
            });
        }
        emit(1, ".", 0.0, dr2)?;
        return Ok(PlinkAltOutcome::default());
    }
    if n_alt > 1 && multiallelic == BedMultiallelic::Skip {
        return Ok(PlinkAltOutcome {
            skipped_qc: 0,
            skipped_multiallelic: 1,
        });
    }

    let mut skipped_qc = 0usize;
    let mut handle = |k: usize, alt: &'a str| -> Result<()> {
        let af_val = af.get(k).copied().unwrap_or(0.0);
        if af_val.min(1.0 - af_val) < min_maf {
            skipped_qc += 1;
            return Ok(());
        }
        let dr2_val = allele_dr2.get(k).copied().unwrap_or(dr2);
        emit(k + 1, alt, af_val, dr2_val)
    };

    match alts {
        PlinkAlts::Raw { alt_raw, .. } if n_alt == 1 => handle(0, alt_raw)?,
        PlinkAlts::Raw { alt_raw, .. } => {
            for (k, alt) in alt_raw.split(',').enumerate() {
                handle(k, alt)?;
            }
        }
        PlinkAlts::Slice(s) => {
            for (k, alt) in s.iter().enumerate() {
                handle(k, alt.as_str())?;
            }
        }
    }
    Ok(PlinkAltOutcome {
        skipped_qc,
        skipped_multiallelic: 0,
    })
}

/// Writes `.fam` (`header = None, suffix = "\t-9"`) or `.psam` (`header = Some(...), suffix = ""`),
/// emitting `samples.sex(s).plink_code()` as column 5 (`SEX`).
pub(crate) fn write_plink_sample_table(
    path: &Path,
    samples: &SampleTable,
    pedigree: Option<&Pedigree>,
    header: Option<&str>,
    suffix: &str,
) -> Result<()> {
    let mut w = BufWriter::with_capacity(1024 * 1024, File::create(path)?);
    if let Some(h) = header {
        writeln!(w, "{h}")?;
    }
    for (s, id) in samples.ids().iter().enumerate() {
        let pat = pedigree
            .and_then(|p| p.father(s))
            .map_or("0", |f| samples.id(f));
        let mat = pedigree
            .and_then(|p| p.mother(s))
            .map_or("0", |m| samples.id(m));
        let sex_code = samples.sex(s).plink_code();
        writeln!(w, "{id}\t{id}\t{pat}\t{mat}\t{sex_code}{suffix}")?;
    }
    w.flush()?;
    Ok(())
}

#[inline]
pub(crate) fn write_bim_record(
    out: &mut impl Write,
    chrom: &str,
    id: &str,
    cm: f64,
    pos: u32,
    ref_allele: &str,
    alt_str: &str,
) -> io::Result<()> {
    let id_str = if id.is_empty() { "." } else { id };
    if chrom.len() + id_str.len() + ref_allele.len() + alt_str.len() <= 180 {
        let mut stack = [0u8; 256];
        let mut cur = io::Cursor::new(&mut stack[..]);
        let mut ib = itoa::Buffer::new();
        cur.write_all(chrom.as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(id_str.as_bytes())?;
        cur.write_all(b"\t")?;
        write!(&mut cur, "{cm:.6}\t")?;
        cur.write_all(ib.format(pos).as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(alt_str.as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(ref_allele.as_bytes())?;
        cur.write_all(b"\n")?;
        let n = cur.position() as usize;
        return out.write_all(&stack[..n]);
    }
    writeln!(out, "{chrom}\t{id_str}\t{cm:.6}\t{pos}\t{alt_str}\t{ref_allele}")
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn write_dr2_record(
    out: &mut impl Write,
    chrom: &str,
    pos: u32,
    id: &str,
    ref_allele: &str,
    alt_str: &str,
    af_val: f32,
    dr2_val: f32,
    imputed: bool,
) -> io::Result<()> {
    let id_str = if id.is_empty() { "." } else { id };
    if chrom.len() + id_str.len() + ref_allele.len() + alt_str.len() <= 180 {
        let mut stack = [0u8; 256];
        let mut cur = io::Cursor::new(&mut stack[..]);
        let mut ib = itoa::Buffer::new();
        cur.write_all(chrom.as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(ib.format(pos).as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(id_str.as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(ref_allele.as_bytes())?;
        cur.write_all(b"\t")?;
        cur.write_all(alt_str.as_bytes())?;
        writeln!(
            &mut cur,
            "\t{af_val:.4}\t{dr2_val:.2}\t{}",
            u8::from(imputed)
        )?;
        let n = cur.position() as usize;
        return out.write_all(&stack[..n]);
    }
    writeln!(
        out,
        "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\t{af_val:.4}\t{dr2_val:.2}\t{}",
        u8::from(imputed)
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn write_pvar_record_with_meta(
    out: &mut impl Write,
    chrom: &str,
    pos: u32,
    id: &str,
    ref_allele: &str,
    alt_str: &str,
    af_val: f32,
    dr2_val: f32,
    end_pos: i32,
    imputed: bool,
    raw_meta: Option<&str>,
) -> io::Result<()> {
    let id_str = if id.is_empty() { "." } else { id };
    let imp_suffix = if imputed { ";IMP" } else { "" };
    match raw_meta {
        None => writeln!(
            out,
            "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\tDR2={dr2_val:.2};AF={af_val:.4}{imp_suffix}"
        ),
        Some(raw) => {
            let (q, f, extra) = crate::io::vcf_meta::split_raw_meta_triple(raw);
            let eff_flt = if f != "." { f } else { "PASS" };
            let end_suffix = if end_pos >= 0 {
                format!(";END={end_pos}")
            } else {
                String::new()
            };
            let extra_suffix = if !extra.is_empty() && extra != "." {
                format!(";{extra}")
            } else {
                String::new()
            };
            writeln!(
                out,
                "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\t{q}\t{eff_flt}\tDR2={dr2_val:.2};AF={af_val:.4}{end_suffix}{imp_suffix}{extra_suffix}"
            )
        }
    }
}

/// Encodes hard-call genotype probabilities `(p00, p01, p11)` to PLINK 2-bit code.
#[inline]
pub(crate) fn probs_to_2bit_code<const IS_BED: bool>(
    p00: f32,
    p01: f32,
    p11: f32,
    hardcall_thresh: f32,
) -> u8 {
    let max_p = p00.max(p01).max(p11);
    if !max_p.is_finite() || max_p < hardcall_thresh {
        return if IS_BED { 0b01 } else { 0b11 };
    }
    if p11 >= p00 && p11 >= p01 {
        if IS_BED { 0b00 } else { 0b10 }
    } else if p01 >= p00 {
        if IS_BED { 0b10 } else { 0b01 }
    } else if IS_BED {
        0b11
    } else {
        0b00
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn encode_2bit_biallelic_neon<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
) {
    use std::arch::aarch64::*;
    debug_assert!(hap_alleles.len() >= n_samples * 2);
    debug_assert!(out_row.len() >= n_samples.div_ceil(4));
    let one = vdupq_n_u8(1);
    let three = vdupq_n_u8(3);
    let ff = vdupq_n_u8(u8::MAX);
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s + 16 <= n_samples {
        // SAFETY: `s + 16 <= n_samples` ensures 32 bytes remain in `hap_alleles` at `s * 2`.
        let pair = unsafe { vld2q_u8(hap_alleles.as_ptr().add(s * 2)) };
        let miss = vorrq_u8(vceqq_u8(pair.0, ff), vceqq_u8(pair.1, ff));
        let is1_0 = vandq_u8(vceqq_u8(pair.0, one), one);
        let is1_1 = vandq_u8(vceqq_u8(pair.1, one), one);
        let sum = vaddq_u8(is1_0, is1_1);
        let code = if IS_BED {
            let non_miss = vsubq_u8(vsubq_u8(three, sum), vshrq_n_u8::<1>(sum));
            vbslq_u8(miss, one, non_miss)
        } else {
            vbslq_u8(miss, three, sum)
        };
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
    encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, s);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
fn encode_2bit_biallelic_avx512<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
) {
    use std::arch::x86_64::*;
    debug_assert!(hap_alleles.len() >= n_samples * 2);
    debug_assert!(out_row.len() >= n_samples.div_ceil(4));
    const EVEN_MASK: u64 = 0x5555_5555_5555_5555;
    let mut s = 0usize;
    let one = _mm512_set1_epi8(1);
    let ff = _mm512_set1_epi8(-1);
    let mut out_idx = 0usize;
    while s + 32 <= n_samples {
        // SAFETY: `s + 32 <= n_samples` bounds 64-byte load (`32 * 2` bytes).
        let v = unsafe { _mm512_loadu_si512(hap_alleles.as_ptr().add(s * 2) as *const __m512i) };
        let eq1 = _mm512_cmpeq_epi8_mask(v, one);
        let miss_b = _mm512_cmpeq_epi8_mask(v, ff);
        let miss = (miss_b | (miss_b >> 1)) & EVEN_MASK;
        let b0 = eq1 & EVEN_MASK;
        let b1 = (eq1 >> 1) & EVEN_MASK;
        let (lo_bits, hi_bits) = if IS_BED {
            ((!(b0 | b1) & EVEN_MASK) | miss, (!(b0 & b1) & !miss) & EVEN_MASK)
        } else {
            ((b0 ^ b1) | miss, (b0 & b1) | miss)
        };
        let packed = lo_bits | (hi_bits << 1);
        out_row[out_idx..out_idx + 8].copy_from_slice(&packed.to_le_bytes());
        s += 32;
        out_idx += 8;
    }
    if s < n_samples {
        encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn encode_2bit_biallelic_avx2_from<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    mut s: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hap_alleles.len() >= n_samples * 2);
    debug_assert!(out_row.len() >= n_samples.div_ceil(4));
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
        // SAFETY: `s + 16 <= n_samples` bounds 32-byte unaligned load (`16 * 2` bytes).
        let v = unsafe { _mm256_loadu_si256(hap_alleles.as_ptr().add(s * 2) as *const __m256i) };
        let is_one = _mm256_and_si256(_mm256_cmpeq_epi8(v, one), one);
        let sum16 = _mm256_maddubs_epi16(is_one, one);
        let is_ff = _mm256_cmpeq_epi8(v, ff);
        let non_miss_mask = _mm256_cmpeq_epi16(is_ff, zero);
        let code16 = if IS_BED {
            let non_miss16 =
                _mm256_sub_epi16(_mm256_sub_epi16(three16, sum16), _mm256_srli_epi16::<1>(sum16));
            _mm256_blendv_epi8(one16, non_miss16, non_miss_mask)
        } else {
            _mm256_blendv_epi8(three16, sum16, non_miss_mask)
        };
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
    encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, s);
}

/// Encodes `n_samples` diploid biallelic haplotypes (`2 * n_samples` alleles) into packed 2-bit bytes.
pub(crate) fn encode_2bit_biallelic_row<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
) {
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            unsafe { encode_2bit_biallelic_avx512::<IS_BED>(hap_alleles, n_samples, out_row) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe { encode_2bit_biallelic_avx2_from::<IS_BED>(hap_alleles, n_samples, out_row, 0) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { encode_2bit_biallelic_neon::<IS_BED>(hap_alleles, n_samples, out_row) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, 0);
}
