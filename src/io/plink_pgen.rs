//! Pure-Rust uncompressed PLINK2 `.pgen` / `.pvar` / `.psam` writer
//! supporting PGEN storage mode `0x02` (hard-call 2-bit genotypes, default) and
//! mode `0x10` (spec-exact sparse/dense 2-bit `GT` + 16-bit `DS` dosage track).

use crate::io::bgzip::AsyncStreamWriter;
use crate::io::{DirectBufWriter, ImputedSiteSummary, ImputedWriter, IoOptions, PreencodedChunk};
use anyhow::{Context, Result, bail};
use crate::core::{BedMultiallelic, ChromIds, GeneticMap, Pedigree, SampleTable, profiler};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use tempfile::{NamedTempFile, TempPath};

/// PGEN 2-byte file magic (`0x6c, 0x1b`).
pub const PGEN_MAGIC: [u8; 2] = [0x6c, 0x1b];
/// Fixed-width uncompressed 2-bit hard-call PGEN mode (`0x02`).
pub const PGEN_MODE_HARDCALL: u8 = 0x02;
/// Variable-width PGEN mode (`0x10`) supporting sparse/dense `GT` + 16-bit `DS` dosage track.
pub const PGEN_MODE_VAR_WIDTH: u8 = 0x10;
/// `format_byte` (`0x07`) for mode `0x10`: 8-bit `vrtype` (`0x04`) + 4-byte `vrec_len` (`0x03`).
pub const PGEN_FMT_8BIT_VRTYPE_4BYTE_LEN: u8 = 0x07;
/// `vrtype` main track: uncompressed 2-bit hard-calls (`0x00`).
pub const PGEN_VRTYPE_2BIT_GT: u8 = 0x00;
/// `vrtype` main track: difflist for non-hom-ref samples (`0x04`).
pub const PGEN_VRTYPE_DIFFLIST_HOMREF: u8 = 0x04;
/// `vrtype` main track: all samples are hom-ref (`0x05`, 0 payload bytes).
pub const PGEN_VRTYPE_ALL_HOMREF: u8 = 0x05;
/// `vrtype` main track: difflist for non-hom-alt samples (`0x06`).
pub const PGEN_VRTYPE_DIFFLIST_HOMALT: u8 = 0x06;
/// `vrtype` main track: difflist for non-missing samples (`0x07`).
pub const PGEN_VRTYPE_DIFFLIST_MISSING: u8 = 0x07;
/// `vrtype` dosage bits (5..6): deltalist-encoded dosage presence (`0x20`).
pub const PGEN_VRTYPE_DOSAGE_DIFFLIST: u8 = 0x20;
/// `vrtype` dosage bits (5..6): unconditional `N * u16` dosage array (`0x40`, `0xffff` = missing).
pub const PGEN_VRTYPE_DOSAGE_DENSE: u8 = 0x40;
/// `vrtype` dosage bits (5..6): `ceil(N/8)` bitarray + packed `u16` dosages (`0x60`).
pub const PGEN_VRTYPE_DOSAGE_BITARR: u8 = 0x60;
/// `vrtype` for uncompressed 2-bit hard-calls + dense 16-bit LE dosage track (`0x40`).
pub const PGEN_VRTYPE_2BIT_GT_DOSAGE16: u8 = PGEN_VRTYPE_DOSAGE_DENSE;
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

/// Multi-ISA runtime-dispatched (`AVX-512F`/`AVX2`/`NEON`) quantization of diploid dosages
/// to 16-bit little-endian PGEN bytes (exact ties-away-from-zero matching `f32::round()`).
pub fn quantize_pgen_dosage_slice(dosages: &[f32], out_le_bytes: &mut Vec<u8>) {
    out_le_bytes.clear();
    out_le_bytes.reserve(dosages.len() * 2);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            unsafe { quantize_pgen_dosage_avx512(dosages, out_le_bytes) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe { quantize_pgen_dosage_avx2_from(dosages, out_le_bytes, 0) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { quantize_pgen_dosage_neon(dosages, out_le_bytes) };
        return;
    }
    #[allow(unreachable_code)]
    quantize_pgen_dosage_scalar_from(dosages, out_le_bytes, 0);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_pgen_dosage_neon(dosages: &[f32], out_le_bytes: &mut Vec<u8>) {
    use std::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let two = vdupq_n_f32(2.0);
    let pos_inf = vdupq_n_f32(f32::INFINITY);
    let scale = vdupq_n_f32(PGEN_DOSAGE_SCALE);
    let max_u = vdupq_n_u32(32768);
    let miss_u = vdupq_n_u32(u32::from(PGEN_DOSAGE_MISSING));

    let n = dosages.len();
    let old_len = out_le_bytes.len();
    let aligned_n = n & !7;
    out_le_bytes.resize(old_len + aligned_n * 2, 0);
    let mut i = 0usize;
    let mut out_off = old_len;
    while i + 8 <= n {
        let v0 = unsafe { vld1q_f32(dosages.as_ptr().add(i)) };
        let v1 = unsafe { vld1q_f32(dosages.as_ptr().add(i + 4)) };
        let ok0 = vandq_u32(vcgeq_f32(v0, zero), vcltq_f32(v0, pos_inf));
        let ok1 = vandq_u32(vcgeq_f32(v1, zero), vcltq_f32(v1, pos_inf));
        let c0 = vminq_f32(vmaxq_f32(v0, zero), two);
        let c1 = vminq_f32(vmaxq_f32(v1, zero), two);
        let r0 = vrndaq_f32(vmulq_f32(c0, scale));
        let r1 = vrndaq_f32(vmulq_f32(c1, scale));
        let q0 = vminq_u32(vcvtq_u32_f32(r0), max_u);
        let q1 = vminq_u32(vcvtq_u32_f32(r1), max_u);
        let s0 = vbslq_u32(ok0, q0, miss_u);
        let s1 = vbslq_u32(ok1, q1, miss_u);
        let packed = vcombine_u16(vqmovn_u32(s0), vqmovn_u32(s1));
        unsafe {
            vst1q_u8(
                out_le_bytes.as_mut_ptr().add(out_off),
                vreinterpretq_u8_u16(packed),
            )
        };
        i += 8;
        out_off += 16;
    }
    quantize_pgen_dosage_scalar_from(dosages, out_le_bytes, i);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn quantize_pgen_dosage_avx512(dosages: &[f32], out_le_bytes: &mut Vec<u8>) {
    use std::arch::x86_64::*;
    let zero_f = _mm512_setzero_ps();
    let half_f = _mm512_set1_ps(0.5);
    let one_f = _mm512_set1_ps(1.0);
    let two_f = _mm512_set1_ps(2.0);
    let inf_f = _mm512_set1_ps(f32::INFINITY);
    let scale_f = _mm512_set1_ps(PGEN_DOSAGE_SCALE);
    let max_i = _mm512_set1_epi32(32768);
    let miss_i = _mm512_set1_epi32(i32::from(PGEN_DOSAGE_MISSING));

    let n = dosages.len();
    let old_len = out_le_bytes.len();
    let aligned16 = n & !15;
    out_le_bytes.resize(old_len + aligned16 * 2, 0);
    let mut i = 0usize;
    let mut out_off = old_len;
    while i + 16 <= n {
        let v = unsafe { _mm512_loadu_ps(dosages.as_ptr().add(i)) };
        let valid = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(v, zero_f)
            & _mm512_cmp_ps_mask::<_CMP_LT_OQ>(v, inf_f);
        let clamped = _mm512_min_ps(_mm512_max_ps(v, zero_f), two_f);
        let scaled = _mm512_mul_ps(clamped, scale_f);
        let fl = _mm512_roundscale_ps::<0x09>(scaled);
        let frac = _mm512_sub_ps(scaled, fl);
        let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(frac, half_f);
        let rounded = _mm512_mask_add_ps(fl, up, fl, one_f);
        let qi32 = _mm512_min_epi32(_mm512_cvttps_epi32(rounded), max_i);
        let sel32 = _mm512_mask_blend_epi32(valid, miss_i, qi32);
        let q16 = _mm512_cvtepi32_epi16(sel32);
        unsafe { _mm256_storeu_si256(out_le_bytes.as_mut_ptr().add(out_off) as *mut __m256i, q16) };
        i += 16;
        out_off += 32;
    }
    quantize_pgen_dosage_scalar_from(dosages, out_le_bytes, i);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_pgen_dosage_avx2_from(
    dosages: &[f32],
    out_le_bytes: &mut Vec<u8>,
    mut i: usize,
) {
    use std::arch::x86_64::*;
    let zero_f = _mm256_setzero_ps();
    let half_f = _mm256_set1_ps(0.5);
    let one_f = _mm256_set1_ps(1.0);
    let two_f = _mm256_set1_ps(2.0);
    let inf_f = _mm256_set1_ps(f32::INFINITY);
    let scale_f = _mm256_set1_ps(PGEN_DOSAGE_SCALE);
    let max_i = _mm256_set1_epi32(32768);
    let miss_i = _mm256_set1_epi32(i32::from(PGEN_DOSAGE_MISSING));

    let n = dosages.len();
    let old_len = out_le_bytes.len();
    let extra = (n - i) & !7;
    out_le_bytes.resize(old_len + extra * 2, 0);
    let mut out_off = old_len;
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(dosages.as_ptr().add(i)) };
        let valid = _mm256_castps_si256(_mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero_f),
            _mm256_cmp_ps::<_CMP_LT_OQ>(v, inf_f),
        ));
        let clamped = _mm256_min_ps(_mm256_max_ps(v, zero_f), two_f);
        let scaled = _mm256_mul_ps(clamped, scale_f);
        let fl = _mm256_floor_ps(scaled);
        let frac = _mm256_sub_ps(scaled, fl);
        let up = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, half_f), one_f);
        let rounded = _mm256_add_ps(fl, up);
        let qi32 = _mm256_min_epi32(_mm256_cvttps_epi32(rounded), max_i);
        let sel32 = _mm256_blendv_epi8(miss_i, qi32, valid);
        let lo = _mm256_castsi256_si128(sel32);
        let hi = _mm256_extracti128_si256::<1>(sel32);
        let q16 = _mm_packus_epi32(lo, hi);
        unsafe { _mm_storeu_si128(out_le_bytes.as_mut_ptr().add(out_off) as *mut __m128i, q16) };
        i += 8;
        out_off += 16;
    }
    quantize_pgen_dosage_scalar_from(dosages, out_le_bytes, i);
}

fn quantize_pgen_dosage_scalar_from(dosages: &[f32], out_le_bytes: &mut Vec<u8>, start: usize) {
    for &ds in &dosages[start..] {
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn encode_pgen_gt_row_neon(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    use std::arch::aarch64::*;
    let one = vdupq_n_u8(1);
    let three = vdupq_n_u8(3);
    let ff = vdupq_n_u8(u8::MAX);
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s + 16 <= n_samples {
        let pair = unsafe { vld2q_u8(hap_alleles.as_ptr().add(s * 2)) };
        let miss = vorrq_u8(vceqq_u8(pair.0, ff), vceqq_u8(pair.1, ff));
        let is1_0 = vandq_u8(vceqq_u8(pair.0, one), one);
        let is1_1 = vandq_u8(vceqq_u8(pair.1, one), one);
        let sum = vaddq_u8(is1_0, is1_1);
        let code = vbslq_u8(miss, three, sum);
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
    encode_pgen_gt_row_scalar_from(hap_alleles, n_samples, out_row, s);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn encode_pgen_gt_row_avx512(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    use std::arch::x86_64::*;
    const EVEN_MASK: u64 = 0x5555_5555_5555_5555;
    let one = _mm512_set1_epi8(1);
    let ff = _mm512_set1_epi8(-1);
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s + 32 <= n_samples {
        let v = unsafe { _mm512_loadu_si512(hap_alleles.as_ptr().add(s * 2) as *const __m512i) };
        let eq1 = _mm512_cmpeq_epi8_mask(v, one);
        let miss_b = _mm512_cmpeq_epi8_mask(v, ff);
        let miss = (miss_b | (miss_b >> 1)) & EVEN_MASK;
        let b0 = eq1 & EVEN_MASK;
        let b1 = (eq1 >> 1) & EVEN_MASK;
        let lo_bits = (b0 ^ b1) | miss;
        let hi_bits = (b0 & b1) | miss;
        let packed = lo_bits | (hi_bits << 1);
        out_row[out_idx..out_idx + 8].copy_from_slice(&packed.to_le_bytes());
        s += 32;
        out_idx += 8;
    }
    encode_pgen_gt_row_scalar_from(hap_alleles, n_samples, out_row, s);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_pgen_gt_row_avx2_from(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    mut s: usize,
) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi8(1);
    let ff = _mm256_set1_epi8(-1);
    let three16 = _mm256_set1_epi16(3);
    let mul_pairs = _mm_set1_epi16(0x0401);
    let mul_quads = _mm_set1_epi32(0x0010_0001);
    let pack_shuf = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0);

    let mut out_idx = s >> 2;
    while s + 16 <= n_samples {
        let v = unsafe { _mm256_loadu_si256(hap_alleles.as_ptr().add(s * 2) as *const __m256i) };
        let is_one = _mm256_and_si256(_mm256_cmpeq_epi8(v, one), one);
        let sum16 = _mm256_maddubs_epi16(is_one, one);
        let is_ff = _mm256_cmpeq_epi8(v, ff);
        let non_miss_mask = _mm256_cmpeq_epi16(is_ff, zero);
        let code16 = _mm256_blendv_epi8(three16, sum16, non_miss_mask);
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
    encode_pgen_gt_row_scalar_from(hap_alleles, n_samples, out_row, s);
}

fn encode_pgen_gt_row_scalar_from(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    start_sample: usize,
) {
    let mut s = start_sample;
    let mut out_idx = start_sample >> 2;
    let full_end = n_samples & !3;
    while s < full_end {
        let h = s * 2;
        let c0 = pgen_code_biallelic(hap_alleles[h], hap_alleles[h + 1]);
        let c1 = pgen_code_biallelic(hap_alleles[h + 2], hap_alleles[h + 3]);
        let c2 = pgen_code_biallelic(hap_alleles[h + 4], hap_alleles[h + 5]);
        let c3 = pgen_code_biallelic(hap_alleles[h + 6], hap_alleles[h + 7]);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = pgen_code_biallelic(hap_alleles[h], hap_alleles[h + 1]);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
}

fn encode_pgen_gt_row_fast(hap_alleles: &[u8], n_samples: usize, out_row: &mut [u8]) {
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
            unsafe { encode_pgen_gt_row_avx512(hap_alleles, n_samples, out_row) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe { encode_pgen_gt_row_avx2_from(hap_alleles, n_samples, out_row, 0) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { encode_pgen_gt_row_neon(hap_alleles, n_samples, out_row) };
        return;
    }
    #[allow(unreachable_code)]
    encode_pgen_gt_row_scalar_from(hap_alleles, n_samples, out_row, 0);
}

fn encode_pgen_gt_row_multiallelic_alt(
    hap_alleles: &[u8],
    n_samples: usize,
    alt_idx: usize,
    out_row: &mut [u8],
) {
    #[inline(always)]
    fn code_for(a1: u8, a2: u8, alt_idx: usize) -> u8 {
        if a1 == u8::MAX || a2 == u8::MAX {
            0b11
        } else {
            u8::from(a1 as usize == alt_idx) + u8::from(a2 as usize == alt_idx)
        }
    }
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    let full_end = n_samples & !3;
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s < full_end {
        let h = s * 2;
        let c0 = code_for(hap_alleles[h], hap_alleles[h + 1], alt_idx);
        let c1 = code_for(hap_alleles[h + 2], hap_alleles[h + 3], alt_idx);
        let c2 = code_for(hap_alleles[h + 4], hap_alleles[h + 5], alt_idx);
        let c3 = code_for(hap_alleles[h + 6], hap_alleles[h + 7], alt_idx);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = code_for(hap_alleles[h], hap_alleles[h + 1], alt_idx);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
}

#[inline(always)]
fn write_varint_u32(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline(always)]
fn sample_id_byte_ct(n_samples: usize) -> usize {
    if n_samples < 256 {
        1
    } else if n_samples < 65_536 {
        2
    } else if n_samples < 16_777_216 {
        3
    } else {
        4
    }
}

fn encode_pgen_difflist(
    n_samples: usize,
    ids: &[u32],
    raregeno: Option<&[u8]>,
    scratch_deltas: &mut Vec<u8>,
    scratch_group_lens: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    out.clear();
    let l = ids.len();
    write_varint_u32(l as u32, out);
    if l == 0 {
        return;
    }
    let g_ct = l.div_ceil(64);
    let id_bytes = sample_id_byte_ct(n_samples);

    for g in 0..g_ct {
        let le = ids[g * 64].to_le_bytes();
        out.extend_from_slice(&le[..id_bytes]);
    }

    scratch_deltas.clear();
    scratch_group_lens.clear();
    for g in 0..g_ct {
        let start = g * 64;
        let end = (start + 64).min(l);
        let d_start = scratch_deltas.len();
        for k in (start + 1)..end {
            write_varint_u32(ids[k] - ids[k - 1], scratch_deltas);
        }
        if g + 1 < g_ct {
            let group_delta_bytes = scratch_deltas.len() - d_start;
            scratch_group_lens.push((group_delta_bytes - 63) as u8);
        }
    }

    out.extend_from_slice(scratch_group_lens);

    if let Some(vals) = raregeno {
        let n_packed = l.div_ceil(4);
        let full = l & !3;
        let mut i = 0usize;
        while i < full {
            let b = (vals[i] & 0b11)
                | ((vals[i + 1] & 0b11) << 2)
                | ((vals[i + 2] & 0b11) << 4)
                | ((vals[i + 3] & 0b11) << 6);
            out.push(b);
            i += 4;
        }
        let rem = l - full;
        if rem > 0 {
            let mut b = 0u8;
            for r in 0..rem {
                b |= (vals[full + r] & 0b11) << (r << 1);
            }
            out.push(b);
        }
        debug_assert_eq!(out.len(), out.len() - n_packed + n_packed);
    }

    out.extend_from_slice(scratch_deltas);
}

/// Reusable scratch buffers for spec-exact sparse/dense mode `0x10` PGEN encoding.
#[derive(Default)]
pub struct PgenCompressScratch {
    gt_buf: Vec<u8>,
    hc_ids: Vec<u32>,
    hc_vals: Vec<u8>,
    ds_ids: Vec<u32>,
    ds_vals: Vec<u16>,
    dl_tmp: Vec<u8>,
    deltas_tmp: Vec<u8>,
    group_lens_tmp: Vec<u8>,
    bitarr_tmp: Vec<u8>,
}

/// Encodes one biallelic variant record into PLINK2 mode `0x10` format, automatically choosing
/// the smallest spec-valid sparse or dense hardcall and dosage representations and enforcing
/// PGEN's hardcall-dosage consistency invariant (`|16384*c - v| <= 8192` or `c == 3`).
pub fn compress_pgen_mode10_record(
    n_samples: usize,
    gt_2bit_row: &[u8],
    ds_u16_le_bytes: Option<&[u8]>,
    scratch: &mut PgenCompressScratch,
    out: &mut Vec<u8>,
) -> Result<(u8, u32, bool)> {
    let raw_gt_bytes = n_samples.div_ceil(4);
    if gt_2bit_row.len() != raw_gt_bytes {
        bail!(
            "PGEN GT row byte length mismatch: expected {raw_gt_bytes}, got {}",
            gt_2bit_row.len()
        );
    }
    if let Some(ds) = ds_u16_le_bytes
        && ds.len() != n_samples * 2
    {
        bail!(
            "PGEN DS row byte length mismatch: expected {}, got {}",
            n_samples * 2,
            ds.len()
        );
    }

    scratch.gt_buf.clear();
    scratch.gt_buf.extend_from_slice(gt_2bit_row);
    if !n_samples.is_multiple_of(4) {
        let mask = (1u8 << ((n_samples & 3) * 2)) - 1;
        scratch.gt_buf[raw_gt_bytes - 1] &= mask;
    }

    let mut cnt = [0usize; 4];
    scratch.ds_ids.clear();
    scratch.ds_vals.clear();
    let mut any_missing_ds = false;

    if let Some(ds_bytes) = ds_u16_le_bytes {
        for s in 0..n_samples {
            let byte_idx = s >> 2;
            let shift = (s & 3) << 1;
            let mut c = (scratch.gt_buf[byte_idx] >> shift) & 0b11;
            let raw_v = u16::from_le_bytes([ds_bytes[s * 2], ds_bytes[s * 2 + 1]]);
            if raw_v == PGEN_DOSAGE_MISSING {
                any_missing_ds = true;
                if c != 3 {
                    scratch.gt_buf[byte_idx] |= 0b11 << shift;
                    c = 3;
                }
            } else {
                let v = raw_v.min(32768);
                if c != 3 && (i32::from(c) * 16384 - i32::from(v)).abs() > 8192 {
                    scratch.gt_buf[byte_idx] |= 0b11 << shift;
                    c = 3;
                }
                if c == 3 || v != u16::from(c) * 16384 {
                    scratch.ds_ids.push(s as u32);
                    scratch.ds_vals.push(v);
                }
            }
            cnt[c as usize] += 1;
        }
    } else {
        for s in 0..n_samples {
            let c = (scratch.gt_buf[s >> 2] >> ((s & 3) << 1)) & 0b11;
            cnt[c as usize] += 1;
        }
    }

    let rec_start = out.len();

    // 1. Main hard-call data track: pick smallest valid encoding among types {5, 4, 6, 7, 0}.
    let hc_vrtype = if cnt[0] == n_samples {
        PGEN_VRTYPE_ALL_HOMREF
    } else {
        let max_dl = n_samples / 8;
        let candidates = [
            (0u8, PGEN_VRTYPE_DIFFLIST_HOMREF),
            (2u8, PGEN_VRTYPE_DIFFLIST_HOMALT),
            (3u8, PGEN_VRTYPE_DIFFLIST_MISSING),
        ];
        let best = candidates
            .iter()
            .filter(|&&(cat, _)| n_samples - cnt[cat as usize] <= max_dl)
            .max_by_key(|&&(cat, _)| cnt[cat as usize])
            .copied();
        if let Some((common_cat, vr)) = best {
            scratch.hc_ids.clear();
            scratch.hc_vals.clear();
            for s in 0..n_samples {
                let c = (scratch.gt_buf[s >> 2] >> ((s & 3) << 1)) & 0b11;
                if c != common_cat {
                    scratch.hc_ids.push(s as u32);
                    scratch.hc_vals.push(c);
                }
            }
            encode_pgen_difflist(
                n_samples,
                &scratch.hc_ids,
                Some(&scratch.hc_vals),
                &mut scratch.deltas_tmp,
                &mut scratch.group_lens_tmp,
                &mut scratch.dl_tmp,
            );
            if scratch.dl_tmp.len() < raw_gt_bytes {
                out.extend_from_slice(&scratch.dl_tmp);
                vr
            } else {
                out.extend_from_slice(&scratch.gt_buf);
                PGEN_VRTYPE_2BIT_GT
            }
        } else {
            out.extend_from_slice(&scratch.gt_buf);
            PGEN_VRTYPE_2BIT_GT
        }
    };

    // 2. Biallelic dosage tracks (#3/#4): pick smallest among {0x00, 0x20, 0x60, 0x40}.
    let ds_vrtype = if let Some(ds_bytes) = ds_u16_le_bytes {
        let d = scratch.ds_ids.len();
        if d == 0 {
            let _ = any_missing_ds;
            0x00
        } else {
            let dense_total = n_samples * 2;
            let bitarr_bytes = n_samples.div_ceil(8);
            let bitarr_total = bitarr_bytes + d * 2;
            let max_dl = n_samples / 8;

            let use_dl = if d <= max_dl {
                encode_pgen_difflist(
                    n_samples,
                    &scratch.ds_ids,
                    None,
                    &mut scratch.deltas_tmp,
                    &mut scratch.group_lens_tmp,
                    &mut scratch.dl_tmp,
                );
                let dl_total = scratch.dl_tmp.len() + d * 2;
                dl_total < bitarr_total && dl_total < dense_total
            } else {
                false
            };

            if use_dl {
                out.extend_from_slice(&scratch.dl_tmp);
                for &v in &scratch.ds_vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                PGEN_VRTYPE_DOSAGE_DIFFLIST
            } else if bitarr_total < dense_total {
                scratch.bitarr_tmp.resize(bitarr_bytes, 0);
                scratch.bitarr_tmp.fill(0);
                for &s in &scratch.ds_ids {
                    let su = s as usize;
                    scratch.bitarr_tmp[su >> 3] |= 1u8 << (su & 7);
                }
                out.extend_from_slice(&scratch.bitarr_tmp);
                for &v in &scratch.ds_vals {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                PGEN_VRTYPE_DOSAGE_BITARR
            } else {
                out.extend_from_slice(ds_bytes);
                PGEN_VRTYPE_DOSAGE_DENSE
            }
        }
    } else {
        0x00
    };

    let vrec_len = u32::try_from(out.len() - rec_start)
        .context("PGEN variant record exceeds u32::MAX bytes")?;
    Ok((hc_vrtype | ds_vrtype, vrec_len, ds_vrtype != 0))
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

/// Encodes a biallelic 2-bit GT row and optional u16 dosages directly from raw `hap_alleles`/`dosages`
/// slices (when `hardcall_thresh <= 0.0` and no `AP`/`GP` payloads are present).
#[allow(clippy::too_many_arguments)]
pub fn encode_raw_pgen_biallelic_row(
    hap_alleles: &[u8],
    dosages: Option<&[f32]>,
    n_samples: usize,
    alt_idx: usize,
    n_al: usize,
    has_ds: bool,
    gt_row_buf: &mut [u8],
    ds_row_buf: &mut Vec<u8>,
) {
    if n_al == 2 && alt_idx == 1 {
        encode_pgen_gt_row_fast(hap_alleles, n_samples, gt_row_buf);
        if has_ds {
            if let Some(ds) = dosages {
                quantize_pgen_dosage_slice(&ds[..n_samples], ds_row_buf);
            } else {
                encode_pgen_ds_from_hap_alleles(hap_alleles, n_samples, ds_row_buf);
            }
        }
        return;
    }

    encode_pgen_gt_row_multiallelic_alt(hap_alleles, n_samples, alt_idx, gt_row_buf);
    if has_ds {
        let n_alt = n_al.saturating_sub(1);
        ds_row_buf.clear();
        ds_row_buf.reserve(n_samples * 2);
        if let Some(ds) = dosages
            && alt_idx >= 1
            && alt_idx <= n_alt
        {
            for s in 0..n_samples {
                let q = quantize_pgen_dosage(ds[s * n_alt + (alt_idx - 1)]);
                ds_row_buf.extend_from_slice(&q.to_le_bytes());
            }
        } else {
            for s in 0..n_samples {
                let h1 = s << 1;
                let a1 = hap_alleles[h1];
                let a2 = hap_alleles[h1 | 1];
                let q = if a1 == u8::MAX || a2 == u8::MAX {
                    PGEN_DOSAGE_MISSING
                } else {
                    let g = u8::from(a1 as usize == alt_idx) + u8::from(a2 as usize == alt_idx);
                    quantize_pgen_dosage(g as f32)
                };
                ds_row_buf.extend_from_slice(&q.to_le_bytes());
            }
        }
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
    direct_pgen_out: Option<AsyncStreamWriter>,
    body_tmp_out: Option<AsyncStreamWriter>,
    body_tmp_path: Option<TempPath>,
    compress_scratch: PgenCompressScratch,
    rec_buf: Vec<u8>,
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

/// Reusable thread-local buffers for [`PgenFusedEncoder`].
pub struct PgenWorkerBufs {
    gt_buf: Vec<u8>,
    ds_buf: Vec<u8>,
    compress: PgenCompressScratch,
}

/// Shareable PLINK2 `.pgen`/`.pvar` encoder for zero-barrier fused emission.
#[derive(Clone)]
pub struct PgenFusedEncoder {
    n_samples: usize,
    bytes_per_gt_row: usize,
    mode: PgenWriteMode,
    hardcall_thresh: f32,
    multiallelic: BedMultiallelic,
    min_dr2: f32,
    min_maf: f32,
}

impl PgenFusedEncoder {
    pub fn new_worker_bufs(&self) -> PgenWorkerBufs {
        PgenWorkerBufs {
            gt_buf: vec![0u8; self.bytes_per_gt_row],
            ds_buf: Vec::with_capacity(self.n_samples * 2),
            compress: PgenCompressScratch::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_biallelic_record(
        &self,
        chrom: &str,
        pos: u32,
        id: &str,
        ref_allele: &str,
        alt_str: &str,
        af_val: f32,
        dr2_val: f32,
        imputed: bool,
        gt_2bit_row: &[u8],
        ds_u16_le_bytes: Option<&[u8]>,
        compress: &mut PgenCompressScratch,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        let id_str = if id.is_empty() { "." } else { id };
        let mut s_pvar = String::with_capacity(64);
        if imputed {
            writeln!(
                s_pvar,
                "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\tDR2={dr2_val:.2};AF={af_val:.4};IMP"
            )?;
        } else {
            writeln!(
                s_pvar,
                "{chrom}\t{pos}\t{id_str}\t{ref_allele}\t{alt_str}\tDR2={dr2_val:.2};AF={af_val:.4}"
            )?;
        }
        chunk.sidecar_primary.extend_from_slice(s_pvar.as_bytes());

        if self.mode == PgenWriteMode::HardcallOnly {
            chunk.primary.extend_from_slice(gt_2bit_row);
            chunk.uncomp_bytes += gt_2bit_row.len() as u64;
        } else {
            let (vrtype, vrec_len, has_ds) = compress_pgen_mode10_record(
                self.n_samples,
                gt_2bit_row,
                ds_u16_le_bytes,
                compress,
                &mut chunk.primary,
            )?;
            chunk.pgen_vrtypes.push(vrtype);
            chunk.pgen_vrec_lens.push(vrec_len);
            chunk.pgen_any_dosage |= has_ds;
            chunk.uncomp_bytes +=
                (gt_2bit_row.len() + ds_u16_le_bytes.map_or(0, <[u8]>::len)) as u64;
        }
        chunk.written_sites += 1;
        Ok(())
    }

    pub fn encode_raw_site(
        &self,
        meta: &crate::io::RawSiteMeta<'_>,
        hap_alleles: &[u8],
        dosages: Option<&[f32]>,
        bufs: &mut PgenWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
        if hap_alleles.len() != 2 * self.n_samples {
            bail!(
                "PGEN expected {} hap alleles at {}:{}, got {}",
                2 * self.n_samples,
                meta.chrom,
                meta.pos,
                hap_alleles.len()
            );
        }
        if meta.dr2 < self.min_dr2 {
            chunk.skipped_qc += 1;
            return Ok(());
        }

        bufs.gt_buf.resize(self.bytes_per_gt_row, 0);
        let allow_ds = self.mode != PgenWriteMode::HardcallOnly;

        if meta.n_alleles <= 1 || meta.alt_raw == "." {
            if self.min_maf > 0.0 {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            encode_pgen_gt_row_fast(hap_alleles, self.n_samples, &mut bufs.gt_buf);
            let ds_slice = if allow_ds && let Some(ds) = dosages {
                quantize_pgen_dosage_slice(&ds[..self.n_samples], &mut bufs.ds_buf);
                Some(bufs.ds_buf.as_slice())
            } else {
                None
            };
            return self.push_biallelic_record(
                meta.chrom,
                meta.pos,
                meta.id,
                meta.ref_allele,
                ".",
                0.0,
                meta.dr2,
                meta.imputed,
                &bufs.gt_buf,
                ds_slice,
                &mut bufs.compress,
                chunk,
            );
        }

        if meta.n_alleles == 2 {
            let af = meta.af.first().copied().unwrap_or(0.0);
            if af.min(1.0 - af) < self.min_maf {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            let dr2_val = meta.allele_dr2.first().copied().unwrap_or(meta.dr2);
            encode_pgen_gt_row_fast(hap_alleles, self.n_samples, &mut bufs.gt_buf);
            let ds_slice = if allow_ds && let Some(ds) = dosages {
                quantize_pgen_dosage_slice(&ds[..self.n_samples], &mut bufs.ds_buf);
                Some(bufs.ds_buf.as_slice())
            } else {
                None
            };
            return self.push_biallelic_record(
                meta.chrom,
                meta.pos,
                meta.id,
                meta.ref_allele,
                meta.alt_raw,
                af,
                dr2_val,
                meta.imputed,
                &bufs.gt_buf,
                ds_slice,
                &mut bufs.compress,
                chunk,
            );
        }

        match self.multiallelic {
            BedMultiallelic::Skip => {
                chunk.skipped_multiallelic += 1;
                Ok(())
            }
            BedMultiallelic::Split => {
                let n_alt = meta.n_alleles - 1;
                for (k, alt) in meta.alt_raw.split(',').enumerate() {
                    let af = meta.af.get(k).copied().unwrap_or(0.0);
                    if af.min(1.0 - af) < self.min_maf {
                        chunk.skipped_qc += 1;
                        continue;
                    }
                    let dr2_val = meta.allele_dr2.get(k).copied().unwrap_or(meta.dr2);
                    encode_pgen_gt_row_multiallelic_alt(
                        hap_alleles,
                        self.n_samples,
                        k + 1,
                        &mut bufs.gt_buf,
                    );
                    let ds_slice = if allow_ds && let Some(ds) = dosages {
                        bufs.ds_buf.clear();
                        bufs.ds_buf.reserve(self.n_samples * 2);
                        for s in 0..self.n_samples {
                            let q = quantize_pgen_dosage(ds[s * n_alt + k]);
                            bufs.ds_buf.extend_from_slice(&q.to_le_bytes());
                        }
                        Some(bufs.ds_buf.as_slice())
                    } else {
                        None
                    };
                    self.push_biallelic_record(
                        meta.chrom,
                        meta.pos,
                        meta.id,
                        meta.ref_allele,
                        alt,
                        af,
                        dr2_val,
                        meta.imputed,
                        &bufs.gt_buf,
                        ds_slice,
                        &mut bufs.compress,
                        chunk,
                    )?;
                }
                Ok(())
            }
        }
    }

    pub fn encode_site_summary(
        &self,
        site: &ImputedSiteSummary,
        bufs: &mut PgenWorkerBufs,
        chunk: &mut PreencodedChunk,
    ) -> Result<()> {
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
            chunk.skipped_qc += 1;
            return Ok(());
        }

        bufs.gt_buf.resize(self.bytes_per_gt_row, 0);
        let allow_ds = self.mode != PgenWriteMode::HardcallOnly;
        let n_al = 1 + site.alt_alleles.len();

        let mut emit_alt = |chunk: &mut PreencodedChunk,
                            alt_idx: usize,
                            alt_str: &str,
                            af_val: f32,
                            dr2_val: f32|
         -> Result<()> {
            let has_ds = allow_ds
                && (site.dosages.is_some()
                    || site.hap_allele_probs.is_some()
                    || (site.genotype_probs.is_some() && n_al == 2 && alt_idx == 1)
                    || self.mode == PgenWriteMode::HardcallAndDosage);
            encode_pgen_biallelic_row(
                site,
                self.n_samples,
                alt_idx,
                self.hardcall_thresh,
                has_ds,
                &mut bufs.gt_buf,
                &mut bufs.ds_buf,
            );
            let ds_slice = has_ds.then_some(bufs.ds_buf.as_slice());
            self.push_biallelic_record(
                &site.chrom,
                site.pos,
                &site.id,
                &site.ref_allele,
                alt_str,
                af_val,
                dr2_val,
                site.imputed,
                &bufs.gt_buf,
                ds_slice,
                &mut bufs.compress,
                chunk,
            )
        };

        if site.alt_alleles.is_empty() {
            if self.min_maf > 0.0 {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            return emit_alt(chunk, 1, ".", 0.0, site.dr2);
        }
        if site.alt_alleles.len() == 1 {
            let af = site.af.first().copied().unwrap_or(0.0);
            if af.min(1.0 - af) < self.min_maf {
                chunk.skipped_qc += 1;
                return Ok(());
            }
            let dr2_val = site.allele_dr2.first().copied().unwrap_or(site.dr2);
            return emit_alt(chunk, 1, &site.alt_alleles[0], af, dr2_val);
        }

        match self.multiallelic {
            BedMultiallelic::Skip => {
                chunk.skipped_multiallelic += 1;
                Ok(())
            }
            BedMultiallelic::Split => {
                for (k, alt) in site.alt_alleles.iter().enumerate() {
                    let af = site.af.get(k).copied().unwrap_or(0.0);
                    if af.min(1.0 - af) < self.min_maf {
                        chunk.skipped_qc += 1;
                        continue;
                    }
                    let dr2_val = site.allele_dr2.get(k).copied().unwrap_or(site.dr2);
                    emit_alt(chunk, k + 1, alt, af, dr2_val)?;
                }
                Ok(())
            }
        }
    }
}

impl PlinkPgenWriter {
    /// Creates a `PlinkPgenWriter` with `PgenWriteMode::HardcallOnly` (default mode `0x02`).
    pub fn new(out_prefix: &Path) -> Self {
        Self::with_options(
            out_prefix,
            PgenWriteMode::HardcallOnly,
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
            body_tmp_out: None,
            body_tmp_path: None,
            compress_scratch: PgenCompressScratch::default(),
            rec_buf: Vec::new(),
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
            profiler::add_uncompressed_bytes_out(gt_2bit_row.len() as u64);
            direct.send_chunks(vec![gt_2bit_row.to_vec()])?;
            self.written_sites += 1;
            return Ok(());
        }

        let body = self
            .body_tmp_out
            .as_mut()
            .context("PlinkPgenWriter::write_header must be called before write_site")?;
        let ds_opt = want_ds.then(|| ds_u16_le_bytes.unwrap());
        self.rec_buf.clear();
        let (vrtype, vrec_len, has_ds) = compress_pgen_mode10_record(
            self.n_samples,
            gt_2bit_row,
            ds_opt,
            &mut self.compress_scratch,
            &mut self.rec_buf,
        )?;
        self.any_dosage |= has_ds;
        self.vrtypes.push(vrtype);
        self.vrec_lens.push(vrec_len);
        profiler::add_uncompressed_bytes_out(
            (gt_2bit_row.len() + ds_opt.map_or(0, <[u8]>::len)) as u64,
        );
        body.send_chunks(vec![std::mem::take(&mut self.rec_buf)])?;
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
            profiler::add_disk_bytes_out(12);
            self.direct_pgen_out = Some(AsyncStreamWriter::create(pgen, false)?);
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
            let temp_path = tmp.into_temp_path();
            let tmp_cap = self
                .io_opts
                .buffer_bytes
                .clamp(1024 * 1024, 16 * 1024 * 1024);
            let body_writer = DirectBufWriter::create(&temp_path, IoOptions::new(false, tmp_cap))?;
            self.body_tmp_out = Some(AsyncStreamWriter::create(body_writer, false)?);
            self.body_tmp_path = Some(temp_path);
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
            || (self.direct_pgen_out.is_none() && self.body_tmp_out.is_none())
        {
            bail!("PlinkPgenWriter::write_header must be called before write_site");
        }

        let n_samples = self.n_samples;
        let bytes_per_gt_row = self.bytes_per_gt_row;
        let hardcall_thresh = self.hardcall_thresh;
        let mode = self.mode;
        let allow_ds = mode != PgenWriteMode::HardcallOnly;

        let encoded: Vec<(Vec<u8>, u8, u32, bool, u64, String)> = items
            .par_iter()
            .map_init(
                || {
                    (
                        vec![0u8; bytes_per_gt_row],
                        Vec::with_capacity(n_samples * 2),
                        PgenCompressScratch::default(),
                    )
                },
                |(gt_bytes, ds_bytes, compress), &(site, alt_idx, alt_str, af_val)| {
                    let n_al = 1 + site.alt_alleles.len();
                    let has_ds = allow_ds
                        && (site.dosages.is_some()
                            || site.hap_allele_probs.is_some()
                            || (site.genotype_probs.is_some() && n_al == 2 && alt_idx == 1)
                            || mode == PgenWriteMode::HardcallAndDosage);
                    gt_bytes.resize(bytes_per_gt_row, 0);
                    encode_pgen_biallelic_row(
                        site,
                        n_samples,
                        alt_idx,
                        hardcall_thresh,
                        has_ds,
                        gt_bytes,
                        ds_bytes,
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

                    if mode == PgenWriteMode::HardcallOnly {
                        let uncomp = gt_bytes.len() as u64;
                        (gt_bytes.clone(), PGEN_VRTYPE_2BIT_GT, 0, false, uncomp, pvar_line)
                    } else {
                        let ds_opt = has_ds.then_some(ds_bytes.as_slice());
                        let mut rec = Vec::new();
                        let (vrtype, vrec_len, row_has_ds) = compress_pgen_mode10_record(
                            n_samples,
                            gt_bytes,
                            ds_opt,
                            compress,
                            &mut rec,
                        )
                        .expect("PGEN record compression");
                        let uncomp = (gt_bytes.len() + ds_opt.map_or(0, <[u8]>::len)) as u64;
                        (rec, vrtype, vrec_len, row_has_ds, uncomp, pvar_line)
                    }
                },
            )
            .collect();

        let pvar = self.pvar_out.as_mut().unwrap();
        let n_encoded = encoded.len();
        let mut chunks = Vec::with_capacity(n_encoded);
        let mut uncomp_bytes = 0u64;
        for (bytes, vrtype, vrec_len, row_has_ds, uncomp, pvar_line) in encoded {
            pvar.write_all(pvar_line.as_bytes())?;
            if self.mode != PgenWriteMode::HardcallOnly {
                self.vrtypes.push(vrtype);
                self.vrec_lens.push(vrec_len);
                self.any_dosage |= row_has_ds;
            }
            uncomp_bytes += uncomp;
            chunks.push(bytes);
        }
        profiler::add_uncompressed_bytes_out(uncomp_bytes);

        if let Some(ref mut direct) = self.direct_pgen_out {
            direct.send_chunks(chunks)?;
        } else {
            self.body_tmp_out.as_mut().unwrap().send_chunks(chunks)?;
        }
        self.written_sites += n_encoded;
        Ok(())
    }

    fn fused_encoder(&self) -> Option<crate::io::FusedEncoder> {
        if self.pvar_out.is_none()
            || (self.direct_pgen_out.is_none() && self.body_tmp_out.is_none())
        {
            return None;
        }
        Some(crate::io::FusedEncoder::Pgen(PgenFusedEncoder {
            n_samples: self.n_samples,
            bytes_per_gt_row: self.bytes_per_gt_row,
            mode: self.mode,
            hardcall_thresh: self.hardcall_thresh,
            multiallelic: self.multiallelic,
            min_dr2: self.min_dr2,
            min_maf: self.min_maf,
        }))
    }

    fn write_preencoded_chunk(&mut self, chunk: PreencodedChunk) -> Result<()> {
        self.written_sites += chunk.written_sites;
        self.skipped_qc += chunk.skipped_qc;
        self.skipped_multiallelic += chunk.skipped_multiallelic;
        if chunk.uncomp_bytes > 0 {
            profiler::add_uncompressed_bytes_out(chunk.uncomp_bytes);
        }
        if !chunk.sidecar_primary.is_empty() {
            let pvar = self
                .pvar_out
                .as_mut()
                .context("PlinkPgenWriter::write_header must be called before writing chunks")?;
            pvar.write_all(&chunk.sidecar_primary)?;
        }
        if self.mode != PgenWriteMode::HardcallOnly {
            self.vrtypes.extend_from_slice(&chunk.pgen_vrtypes);
            self.vrec_lens.extend_from_slice(&chunk.pgen_vrec_lens);
            self.any_dosage |= chunk.pgen_any_dosage;
        }
        if !chunk.primary.is_empty() {
            if let Some(ref mut direct) = self.direct_pgen_out {
                direct.send_chunks(vec![chunk.primary])?;
            } else {
                let body = self
                    .body_tmp_out
                    .as_mut()
                    .context("PlinkPgenWriter::write_header must be called before writing chunks")?;
                body.send_chunks(vec![chunk.primary])?;
            }
        }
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
        } else if let Some(body_writer) = self.body_tmp_out.take() {
            body_writer.finish()?;
            let temp_path = self
                .body_tmp_path
                .take()
                .context("missing PGEN temp body path")?;

            let use_mode_02 = self.mode == PgenWriteMode::Auto
                && !self.any_dosage
                && self.vrtypes.iter().all(|&v| v == PGEN_VRTYPE_2BIT_GT);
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

            let mut src_file = File::open(&temp_path)?;
            crate::io::direct_io::advise_sequential(&src_file);
            let copy_cap = self
                .io_opts
                .buffer_bytes
                .clamp(4 * 1024 * 1024, 16 * 1024 * 1024);
            let mut copy_buf = vec![0u8; copy_cap];
            let mut off = 0u64;
            loop {
                let n = match src_file.read(&mut copy_buf) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e.into()),
                };
                pgen.write_all(&copy_buf[..n])?;
                crate::io::direct_io::advise_dontneed(&src_file, off, n);
                off += n as u64;
            }
            pgen.finish()?;
            drop(src_file);
            drop(temp_path);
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

    fn decode_varint_u32(slice: &[u8], pos: &mut usize) -> u32 {
        let mut out = 0u32;
        let mut shift = 0u32;
        loop {
            assert!(*pos < slice.len(), "truncated varint in PGEN");
            let b = slice[*pos];
            *pos += 1;
            out |= u32::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return out;
            }
            shift += 7;
            assert!(shift < 35, "varint overflow in PGEN");
        }
    }

    fn decode_difflist_ids_and_opt_vals(
        slice: &[u8],
        pos: &mut usize,
        n_samples: usize,
        with_vals: bool,
    ) -> (Vec<u32>, Vec<u8>) {
        let l = decode_varint_u32(slice, pos) as usize;
        assert!(
            l <= n_samples / 8,
            "difflist length {l} exceeds floor(N/8) = {}",
            n_samples / 8
        );
        if l == 0 {
            return (Vec::new(), Vec::new());
        }
        let g_ct = l.div_ceil(64);
        let id_bytes = sample_id_byte_ct(n_samples);
        let mut group_starts = Vec::with_capacity(g_ct);
        for _ in 0..g_ct {
            let mut buf = [0u8; 4];
            buf[..id_bytes].copy_from_slice(&slice[*pos..*pos + id_bytes]);
            *pos += id_bytes;
            group_starts.push(u32::from_le_bytes(buf));
        }
        let mut group_lens = Vec::with_capacity(g_ct.saturating_sub(1));
        for _ in 0..g_ct.saturating_sub(1) {
            group_lens.push(usize::from(slice[*pos]) + 63);
            *pos += 1;
        }
        let mut vals = Vec::with_capacity(if with_vals { l } else { 0 });
        if with_vals {
            let val_bytes = l.div_ceil(4);
            let packed = &slice[*pos..*pos + val_bytes];
            *pos += val_bytes;
            for i in 0..l {
                vals.push((packed[i >> 2] >> ((i & 3) << 1)) & 0b11);
            }
            if !l.is_multiple_of(4) {
                let tail_mask = (1u8 << ((l & 3) * 2)) - 1;
                assert_eq!(
                    packed[val_bytes - 1] & !tail_mask,
                    0,
                    "difflist raregeno unused trailing bits must be zero"
                );
            }
        }
        let mut ids = Vec::with_capacity(l);
        for (g, &start_id) in group_starts.iter().enumerate() {
            let count_in_g = if g + 1 < g_ct { 64 } else { l - g * 64 };
            let mut cur_id = start_id;
            assert!((cur_id as usize) < n_samples, "group start sample ID out of range");
            ids.push(cur_id);
            let d_start = *pos;
            for _ in 1..count_in_g {
                let delta = decode_varint_u32(slice, pos);
                assert!(delta >= 1, "difflist IDs must be strictly increasing");
                cur_id += delta;
                assert!((cur_id as usize) < n_samples, "sample ID out of range");
                ids.push(cur_id);
            }
            if g + 1 < g_ct {
                assert_eq!(
                    *pos - d_start,
                    group_lens[g],
                    "difflist group {g} byte length mismatch"
                );
            }
        }
        for w in ids.windows(2) {
            assert!(w[0] < w[1], "difflist IDs not strictly sorted");
        }
        (ids, vals)
    }

    type DecodedPgenVariant = (u8, Vec<u8>, Option<Vec<u16>>);
    type DecodedPgenFile = (usize, usize, Vec<DecodedPgenVariant>);

    /// Spec-exact PGEN v1 decoder checking header layout, multi-block tables, difflist
    /// invariants, dosage track encoding, and hardcall-dosage consistency.
    fn decode_pgen_file(bytes: &[u8]) -> DecodedPgenFile {
        assert!(bytes.len() >= 12);
        assert_eq!(&bytes[0..2], &PGEN_MAGIC);
        let mode = bytes[2];
        let m = u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(bytes[7..11].try_into().unwrap()) as usize;
        let flags = bytes[11];

        if mode == PGEN_MODE_HARDCALL {
            assert_eq!(flags, 0x00);
            let gt_bytes = n.div_ceil(4);
            assert_eq!(bytes.len(), 12 + m * gt_bytes);
            let mut out = Vec::with_capacity(m);
            for v in 0..m {
                let start = 12 + v * gt_bytes;
                let row = &bytes[start..start + gt_bytes];
                let mut gts = Vec::with_capacity(n);
                for s in 0..n {
                    gts.push((row[s >> 2] >> ((s & 3) << 1)) & 0b11);
                }
                out.push((0x00, gts, None));
            }
            return (m, n, out);
        }

        assert_eq!(mode, PGEN_MODE_VAR_WIDTH);
        assert_eq!(flags, PGEN_FMT_8BIT_VRTYPE_4BYTE_LEN);
        let n_blocks = m.div_ceil(PGEN_BLOCK_VARIANTS);
        let header_bytes = 12 + n_blocks * 8 + m + m * 4;
        assert!(bytes.len() >= header_bytes);

        let mut block_offsets = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let off = 12 + b * 8;
            block_offsets.push(u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize);
        }
        if n_blocks > 0 {
            assert_eq!(block_offsets[0], header_bytes);
        }

        let mut vrtypes = Vec::with_capacity(m);
        let mut vrec_lens = Vec::with_capacity(m);
        let mut h_off = 12 + n_blocks * 8;
        for b in 0..n_blocks {
            let cnt = PGEN_BLOCK_VARIANTS.min(m - b * PGEN_BLOCK_VARIANTS);
            vrtypes.extend_from_slice(&bytes[h_off..h_off + cnt]);
            h_off += cnt;
            for _ in 0..cnt {
                vrec_lens.push(
                    u32::from_le_bytes(bytes[h_off..h_off + 4].try_into().unwrap()) as usize,
                );
                h_off += 4;
            }
        }
        assert_eq!(h_off, header_bytes);

        let mut out = Vec::with_capacity(m);
        let mut cur_off = header_bytes;
        for v in 0..m {
            if v % PGEN_BLOCK_VARIANTS == 0 {
                assert_eq!(cur_off, block_offsets[v / PGEN_BLOCK_VARIANTS]);
            }
            let vrtype = vrtypes[v];
            let vlen = vrec_lens[v];
            let rec = &bytes[cur_off..cur_off + vlen];
            cur_off += vlen;

            let mut pos = 0usize;
            let hc_type = vrtype & 0x07;
            let mut gts = match hc_type {
                0 => {
                    let gt_bytes = n.div_ceil(4);
                    let packed = &rec[pos..pos + gt_bytes];
                    pos += gt_bytes;
                    (0..n)
                        .map(|s| (packed[s >> 2] >> ((s & 3) << 1)) & 0b11)
                        .collect()
                }
                4 | 6 | 7 => {
                    let common = match hc_type {
                        4 => 0u8,
                        6 => 2u8,
                        7 => 3u8,
                        _ => unreachable!(),
                    };
                    let mut arr = vec![common; n];
                    let (ids, vals) = decode_difflist_ids_and_opt_vals(rec, &mut pos, n, true);
                    for (id, val) in ids.into_iter().zip(vals) {
                        assert_ne!(val, common, "difflist entry matches common category");
                        arr[id as usize] = val;
                    }
                    arr
                }
                5 => vec![0u8; n],
                other => panic!("unsupported hardcall vrtype {other}"),
            };

            let ds_type = vrtype & 0x60;
            let ds = match ds_type {
                0x00 => None,
                0x20 => {
                    let (ids, _) = decode_difflist_ids_and_opt_vals(rec, &mut pos, n, false);
                    let mut vals: Vec<u16> = gts
                        .iter()
                        .map(|&c| match c {
                            0 => 0,
                            1 => 16384,
                            2 => 32768,
                            _ => PGEN_DOSAGE_MISSING,
                        })
                        .collect();
                    for id in ids {
                        let v_ds = u16::from_le_bytes([rec[pos], rec[pos + 1]]);
                        pos += 2;
                        assert!(v_ds <= 32768, "0xffff not allowed in 0x20 sparse dosage");
                        vals[id as usize] = v_ds;
                    }
                    Some(vals)
                }
                0x60 => {
                    let b_bytes = n.div_ceil(8);
                    let bitarr = &rec[pos..pos + b_bytes];
                    pos += b_bytes;
                    let mut vals: Vec<u16> = gts
                        .iter()
                        .map(|&c| match c {
                            0 => 0,
                            1 => 16384,
                            2 => 32768,
                            _ => PGEN_DOSAGE_MISSING,
                        })
                        .collect();
                    for s in 0..n {
                        if (bitarr[s >> 3] >> (s & 7)) & 1 != 0 {
                            let v_ds = u16::from_le_bytes([rec[pos], rec[pos + 1]]);
                            pos += 2;
                            assert!(v_ds <= 32768, "0xffff not allowed in 0x60 sparse dosage");
                            vals[s] = v_ds;
                        }
                    }
                    Some(vals)
                }
                0x40 => {
                    let mut vals = Vec::with_capacity(n);
                    for &gt in gts.iter().take(n) {
                        let v_ds = u16::from_le_bytes([rec[pos], rec[pos + 1]]);
                        pos += 2;
                        if v_ds == PGEN_DOSAGE_MISSING {
                            assert_eq!(gt, 3, "missing dosage in 0x40 must have missing GT");
                        } else {
                            assert!(v_ds <= 32768);
                        }
                        vals.push(v_ds);
                    }
                    Some(vals)
                }
                _ => unreachable!(),
            };
            assert_eq!(pos, rec.len(), "record byte length mismatch at variant {v}");

            if let Some(ref ds_vals) = ds {
                for s in 0..n {
                    let c = gts[s];
                    let v_ds = ds_vals[s];
                    if c != 3 {
                        assert_ne!(v_ds, PGEN_DOSAGE_MISSING);
                        assert!(
                            (i32::from(c) * 16384 - i32::from(v_ds)).abs() <= 8192,
                            "hardcall-dosage inconsistency at v={v} s={s}: c={c}, ds={v_ds}"
                        );
                    }
                }
            }
            let _ = &mut gts;
            out.push((vrtype, gts, ds));
        }
        assert_eq!(cur_off, bytes.len(), "trailing bytes in PGEN file");
        (m, n, out)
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

        // Only S3 (0.25) deviates from its hardcall dosage, so N=5 picks bitarray (0x60):
        // Header (12) + block_offset (8) + vrtype (1) + vrec_len (4) = 25 header bytes
        // Record: ceil(5/4)=2 GT bytes + ceil(5/8)=1 bitarr byte + 1*2=2 DS bytes = 5 bytes -> 30 total
        let bytes = std::fs::read(dir.path().join("ds.pgen")).unwrap();
        assert_eq!(bytes.len(), 30);
        assert_eq!(&bytes[0..3], &[0x6c, 0x1b, 0x10]);
        assert_eq!(bytes[11], 0x07);
        assert_eq!(u64::from_le_bytes(bytes[12..20].try_into().unwrap()), 25);
        assert_eq!(bytes[20], PGEN_VRTYPE_DOSAGE_BITARR); // 0x60
        assert_eq!(u32::from_le_bytes(bytes[21..25].try_into().unwrap()), 5);
        assert_eq!(bytes[25], 0b00_10_01_00);
        assert_eq!(bytes[26], 0x03);
        assert_eq!(bytes[27], 0b0000_1000); // bit 3 = S3
        assert_eq!(u16::from_le_bytes(bytes[28..30].try_into().unwrap()), 4096);

        let (m, n, decoded) = decode_pgen_file(&bytes);
        assert_eq!((m, n), (1, 5));
        assert_eq!(decoded[0].1, vec![0, 1, 2, 0, 3]);
        assert_eq!(
            decoded[0].2.as_ref().unwrap(),
            &[0, 16384, 32768, 4096, PGEN_DOSAGE_MISSING]
        );

        let pvar = std::fs::read_to_string(dir.path().join("ds.pvar")).unwrap();
        assert!(pvar.contains("22\t200\trs2\tC\tT\tDR2=0.92;AF=0.3500;IMP"));

        // Dense site (N=9 with 8 fractional + 1 NaN -> bitarr 2+16 == dense 18) selects 0x40 unconditional dense dosage track.
        let dense_samples = SampleTable::all_diploid(
            (0..9).map(|i| format!("D{i}")).collect(),
        )
        .unwrap();
        let dense_prefix = dir.path().join("dense");
        let mut w_dense = PlinkPgenWriter::with_options(
            &dense_prefix,
            PgenWriteMode::HardcallAndDosage,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        w_dense.write_header(&dense_samples, &chrom_ids).unwrap();
        let dense_site = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 250,
            end_pos: -1,
            id: "rs_dense".into(),
            ref_allele: "C".into(),
            alt_alleles: vec!["T".into()],
            af: vec![0.45],
            dr2: 0.90,
            allele_dr2: vec![0.90],
            imputed: true,
            hap_alleles: vec![
                0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, u8::MAX, u8::MAX,
            ],
            dosages: Some(vec![0.1, 0.9, 1.8, 0.25, 0.85, 1.9, 0.15, 1.1, f32::NAN]),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        w_dense.write_site(&dense_site).unwrap();
        w_dense.finish().unwrap();
        let dense_bytes = std::fs::read(dir.path().join("dense.pgen")).unwrap();
        assert_eq!(dense_bytes[20], PGEN_VRTYPE_DOSAGE_DENSE);
        let (_, _, decoded_dense) = decode_pgen_file(&dense_bytes);
        assert_eq!(decoded_dense[0].2.as_ref().unwrap()[8], PGEN_DOSAGE_MISSING);
    }

    #[test]
    fn pgen_difflist_matches_spec_worked_example() {
        let ids: Vec<u32> = (1..=79).map(|k| k * 5000).collect();
        let raregeno = vec![0b00u8; 79];
        let mut deltas = Vec::new();
        let mut group_lens = Vec::new();
        let mut dl = Vec::new();
        encode_pgen_difflist(
            488_377,
            &ids,
            Some(&raregeno),
            &mut deltas,
            &mut group_lens,
            &mut dl,
        );
        // Exact byte checks from pgen_spec.tex lines 441-466
        assert_eq!(dl[0], 0x4f); // L = 79
        assert_eq!(&dl[1..7], &[0x88, 0x13, 0x00, 0x88, 0xf5, 0x04]);
        assert_eq!(dl[7], 0x3f); // 126 - 63
        assert!(dl[8..28].iter().all(|&b| b == 0)); // 20 raregeno bytes
        assert_eq!(dl.len(), 1 + 6 + 1 + 20 + 77 * 2);
        for chunk in dl[28..].as_chunks::<2>().0 {
            assert_eq!(chunk, &[0x88, 0x27]);
        }
    }

    #[test]
    fn pgen_simd_gt_and_quantize_match_scalar_across_all_lengths() {
        for n_samples in 0usize..=131 {
            let hap_alleles: Vec<u8> = (0..n_samples * 2)
                .map(|i| match (i * 5 + n_samples) % 11 {
                    0 => u8::MAX,
                    1 | 3 | 8 => 1,
                    _ => 0,
                })
                .collect();
            let n_bytes = n_samples.div_ceil(4);
            let mut fast_row = vec![0xffu8; n_bytes + 3];
            let mut scalar_row = vec![0xffu8; n_bytes + 3];
            encode_pgen_gt_row_fast(&hap_alleles, n_samples, &mut fast_row);
            scalar_row[n_bytes..].fill(0);
            encode_pgen_gt_row_scalar_from(&hap_alleles, n_samples, &mut scalar_row, 0);
            assert_eq!(fast_row, scalar_row, "GT mismatch at n_samples={n_samples}");
        }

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
        for i in 0..37 {
            test_vals.push((i as f32) * 0.061);
        }
        for len in 1..=test_vals.len() {
            let slice = &test_vals[..len];
            let mut simd_bytes = Vec::new();
            quantize_pgen_dosage_slice(slice, &mut simd_bytes);
            let mut scalar_bytes = Vec::with_capacity(len * 2);
            for &d in slice {
                scalar_bytes.extend_from_slice(&quantize_pgen_dosage(d).to_le_bytes());
            }
            assert_eq!(simd_bytes, scalar_bytes, "DS mismatch at len={len}");
        }
    }

    #[test]
    fn pgen_sparse_modes_consistency_multiblock_and_fused_match() {
        let dir = tempdir().unwrap();

        // 1. All sparse hardcall + dosage vrtypes + hardcall-dosage consistency repair
        let n_sparse = 128usize;
        let ids: Vec<String> = (0..n_sparse).map(|i| format!("I{i}")).collect();
        let samples = SampleTable::all_diploid(ids).unwrap();
        let chrom_ids = ChromIds::new();

        // Site 0: all hom-ref + exact 0 dosages -> 0x05 (all hom-ref, 0 payload bytes!)
        let s0 = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 100,
            end_pos: -1,
            id: "s0".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.0],
            dr2: 1.0,
            allele_dr2: vec![1.0],
            imputed: false,
            hap_alleles: vec![0; n_sparse * 2],
            dosages: Some(vec![0.0; n_sparse]),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        // Site 1: mostly hom-ref (0x04 difflist) + sparse difflist dosages (0x20),
        // including sample 3 where hardcall=0 but ds=0.98 (repaired to missing GT + exact ds).
        let mut h1 = vec![0u8; n_sparse * 2];
        h1[10] = 0;
        h1[11] = 1; // s5 het
        h1[40] = 1;
        h1[41] = 1; // s20 hom-alt
        let mut d1 = vec![0.0f32; n_sparse];
        d1[3] = 0.98; // disagrees with hardcall 0 -> forces c=3
        d1[5] = 0.99;
        d1[20] = 1.99;
        let s1 = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 200,
            end_pos: -1,
            id: "s1".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.02],
            dr2: 0.9,
            allele_dr2: vec![0.9],
            imputed: true,
            hap_alleles: h1,
            dosages: Some(d1),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        // Site 2: mostly hom-alt (0x06) + bitarray dosage (0x60)
        let mut h2 = vec![1u8; n_sparse * 2];
        h2[0] = 0;
        h2[1] = 0;
        let mut d2 = vec![2.0f32; n_sparse];
        for (idx, v) in d2.iter_mut().enumerate().step_by(3) {
            if idx != 0 {
                *v = 1.97;
            }
        }
        d2[0] = 0.02;
        let s2 = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 300,
            end_pos: -1,
            id: "s2".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.98],
            dr2: 0.91,
            allele_dr2: vec![0.91],
            imputed: true,
            hap_alleles: h2,
            dosages: Some(d2),
            hap_allele_probs: None,
            genotype_probs: None,
        };
        // Site 3: mostly missing (0x07) + all missing dosages -> vrtype 0x07
        let mut h3 = vec![u8::MAX; n_sparse * 2];
        h3[14] = 0;
        h3[15] = 1;
        let mut d3 = vec![f32::NAN; n_sparse];
        d3[7] = 1.0;
        let s3 = ImputedSiteSummary {
            chrom_idx: 0,
            chrom: "22".into(),
            pos: 400,
            end_pos: -1,
            id: "s3".into(),
            ref_allele: "A".into(),
            alt_alleles: vec!["G".into()],
            af: vec![0.5],
            dr2: 0.92,
            allele_dr2: vec![0.92],
            imputed: true,
            hap_alleles: h3,
            dosages: Some(d3),
            hap_allele_probs: None,
            genotype_probs: None,
        };

        let sparse_sites = [s0, s1, s2, s3];
        let p_serial = dir.path().join("sp_serial");
        let p_batch = dir.path().join("sp_batch");
        let p_fused = dir.path().join("sp_fused");

        let mut ws = PlinkPgenWriter::with_options(
            &p_serial,
            PgenWriteMode::HardcallAndDosage,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        ws.write_header(&samples, &chrom_ids).unwrap();
        for s in &sparse_sites {
            ws.write_site(s).unwrap();
        }
        ws.finish().unwrap();

        let mut wb = PlinkPgenWriter::with_options(
            &p_batch,
            PgenWriteMode::HardcallAndDosage,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        wb.write_header(&samples, &chrom_ids).unwrap();
        wb.write_sites_batch(&sparse_sites).unwrap();
        wb.finish().unwrap();

        let mut wf = PlinkPgenWriter::with_options(
            &p_fused,
            PgenWriteMode::HardcallAndDosage,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        wf.write_header(&samples, &chrom_ids).unwrap();
        let enc = match wf.fused_encoder().unwrap() {
            crate::io::FusedEncoder::Pgen(e) => e,
            _ => unreachable!(),
        };
        let mut ebufs = enc.new_worker_bufs();
        let mut echunk = PreencodedChunk::default();
        for s in &sparse_sites {
            let meta = crate::io::RawSiteMeta {
                chrom_idx: s.chrom_idx,
                chrom: &s.chrom,
                pos: s.pos,
                end_pos: s.end_pos,
                id: &s.id,
                ref_allele: &s.ref_allele,
                alt_raw: &s.alt_alleles[0],
                n_alleles: 2,
                af: &s.af,
                dr2: s.dr2,
                allele_dr2: &s.allele_dr2,
                imputed: s.imputed,
            };
            enc.encode_raw_site(
                &meta,
                &s.hap_alleles,
                s.dosages.as_deref(),
                &mut ebufs,
                &mut echunk,
            )
            .unwrap();
        }
        wf.write_preencoded_chunk(echunk).unwrap();
        wf.finish().unwrap();

        let serial_bytes = std::fs::read(p_serial.with_extension("pgen")).unwrap();
        assert_eq!(serial_bytes, std::fs::read(p_batch.with_extension("pgen")).unwrap());
        assert_eq!(serial_bytes, std::fs::read(p_fused.with_extension("pgen")).unwrap());

        let (m, n, decoded) = decode_pgen_file(&serial_bytes);
        assert_eq!((m, n), (4, n_sparse));
        assert_eq!(decoded[0].0, PGEN_VRTYPE_ALL_HOMREF);
        assert_eq!(decoded[1].0, PGEN_VRTYPE_DIFFLIST_HOMREF | PGEN_VRTYPE_DOSAGE_DIFFLIST);
        assert_eq!(decoded[1].1[3], 3); // inconsistency repaired to missing
        assert_eq!(decoded[1].2.as_ref().unwrap()[3], quantize_pgen_dosage(0.98));
        assert_eq!(decoded[2].0, PGEN_VRTYPE_DIFFLIST_HOMALT | PGEN_VRTYPE_DOSAGE_BITARR);
        assert_eq!(decoded[3].0, PGEN_VRTYPE_DIFFLIST_MISSING);

        // 2. Multi-block (> 65,536 variants) mode 0x10 round-trip
        let n_mb = 16usize;
        let mb_ids: Vec<String> = (0..n_mb).map(|i| format!("M{i}")).collect();
        let mb_samples = SampleTable::all_diploid(mb_ids).unwrap();
        let p_mb = dir.path().join("multiblock");
        let mut w_mb = PlinkPgenWriter::with_options(
            &p_mb,
            PgenWriteMode::HardcallAndDosage,
            0.0,
            BedMultiallelic::Skip,
            0.0,
            0.0,
        );
        w_mb.write_header(&mb_samples, &chrom_ids).unwrap();
        let gt_zero = [0u8; 4];
        let gt_het = [0x55u8; 4];
        let ds_zero = [0u8; 32];
        let mut ds_het = Vec::with_capacity(32);
        for s in 0..n_mb {
            let v: u16 = if s == 0 { 16100 } else { 16384 };
            ds_het.extend_from_slice(&v.to_le_bytes());
        }
        let m_total = PGEN_BLOCK_VARIANTS + 64;
        for idx in 0..m_total {
            if idx % 2 == 0 {
                w_mb.write_prebuilt_biallelic_row(
                    "1",
                    (idx + 1) as u32,
                    "v",
                    "A",
                    "G",
                    0.0,
                    1.0,
                    true,
                    &gt_zero,
                    Some(&ds_zero),
                )
                .unwrap();
            } else {
                w_mb.write_prebuilt_biallelic_row(
                    "1",
                    (idx + 1) as u32,
                    "v",
                    "A",
                    "G",
                    0.5,
                    0.9,
                    true,
                    &gt_het,
                    Some(&ds_het),
                )
                .unwrap();
            }
        }
        w_mb.finish().unwrap();
        let mb_bytes = std::fs::read(p_mb.with_extension("pgen")).unwrap();
        let (mb_m, mb_n, mb_dec) = decode_pgen_file(&mb_bytes);
        assert_eq!((mb_m, mb_n), (m_total, n_mb));
        assert_eq!(mb_dec[0].0, PGEN_VRTYPE_ALL_HOMREF);
        assert_eq!(mb_dec[PGEN_BLOCK_VARIANTS + 1].2.as_ref().unwrap()[0], 16100);
    }
}
