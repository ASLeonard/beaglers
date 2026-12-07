//! Shared 2-bit SIMD/scalar biallelic genotype row encoders for PLINK `.bed` and `.pgen` writers.

#[inline(always)]
fn code_2bit_biallelic<const IS_BED: bool>(a1: u8, a2: u8) -> u8 {
    if a1 == u8::MAX || a2 == u8::MAX {
        if IS_BED { 0b01 } else { 0b11 }
    } else {
        let idx = usize::from(a1 == 1) + usize::from(a2 == 1);
        if IS_BED {
            const BED_CODES: [u8; 3] = [0b11, 0b10, 0b00];
            BED_CODES[idx]
        } else {
            idx as u8
        }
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
    let mut s = start_sample;
    let mut out_idx = start_sample >> 2;
    let full_end = n_samples & !3;
    while s < full_end {
        let h = s * 2;
        let c0 = code_2bit_biallelic::<IS_BED>(hap_alleles[h], hap_alleles[h + 1]);
        let c1 = code_2bit_biallelic::<IS_BED>(hap_alleles[h + 2], hap_alleles[h + 3]);
        let c2 = code_2bit_biallelic::<IS_BED>(hap_alleles[h + 4], hap_alleles[h + 5]);
        let c3 = code_2bit_biallelic::<IS_BED>(hap_alleles[h + 6], hap_alleles[h + 7]);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = code_2bit_biallelic::<IS_BED>(hap_alleles[h], hap_alleles[h + 1]);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
    }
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
    #[inline(always)]
    fn code_for<const IS_BED: bool>(a1: u8, a2: u8, alt_idx: usize) -> u8 {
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
    let n_bytes = n_samples.div_ceil(4);
    if out_row.len() > n_bytes {
        out_row[n_bytes..].fill(0);
    }
    let full_end = n_samples & !3;
    let mut s = 0usize;
    let mut out_idx = 0usize;
    while s < full_end {
        let h = s * 2;
        let c0 = code_for::<IS_BED>(hap_alleles[h], hap_alleles[h + 1], alt_idx);
        let c1 = code_for::<IS_BED>(hap_alleles[h + 2], hap_alleles[h + 3], alt_idx);
        let c2 = code_for::<IS_BED>(hap_alleles[h + 4], hap_alleles[h + 5], alt_idx);
        let c3 = code_for::<IS_BED>(hap_alleles[h + 6], hap_alleles[h + 7], alt_idx);
        out_row[out_idx] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        s += 4;
        out_idx += 1;
    }
    let rem_samples = n_samples - full_end;
    if rem_samples > 0 {
        let mut last_byte = 0u8;
        for i in 0..rem_samples {
            let h = (full_end + i) * 2;
            let code = code_for::<IS_BED>(hap_alleles[h], hap_alleles[h + 1], alt_idx);
            last_byte |= code << (i << 1);
        }
        out_row[out_idx] = last_byte;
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
unsafe fn encode_2bit_biallelic_neon<const IS_BED: bool>(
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
unsafe fn encode_2bit_biallelic_avx512<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
) {
    use std::arch::x86_64::*;
    debug_assert!(hap_alleles.len() >= n_samples * 2);
    debug_assert!(out_row.len() >= n_samples.div_ceil(4));
    const EVEN_MASK: u64 = 0x5555_5555_5555_5555;
    let mut s = 0usize;
    // SAFETY: Caller verified `avx512f` + `avx512bw`; `s + 32 <= n_samples` bounds 64-byte load.
    unsafe {
        let one = _mm512_set1_epi8(1);
        let ff = _mm512_set1_epi8(-1);
        let mut out_idx = 0usize;
        while s + 32 <= n_samples {
            let v = _mm512_loadu_si512(hap_alleles.as_ptr().add(s * 2) as *const __m512i);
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
    }
    if s < n_samples {
        encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, s);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_2bit_biallelic_avx2_from<const IS_BED: bool>(
    hap_alleles: &[u8],
    n_samples: usize,
    out_row: &mut [u8],
    mut s: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(hap_alleles.len() >= n_samples * 2);
    debug_assert!(out_row.len() >= n_samples.div_ceil(4));
    // SAFETY: Caller verified `avx2`; `s + 16 <= n_samples` bounds 32-byte unaligned load.
    unsafe {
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
            let v = _mm256_loadu_si256(hap_alleles.as_ptr().add(s * 2) as *const __m256i);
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
        unsafe { encode_2bit_biallelic_neon::<IS_BED>(hap_alleles, n_samples, out_row) };
        return;
    }
    #[allow(unreachable_code)]
    encode_2bit_biallelic_scalar_from::<IS_BED>(hap_alleles, n_samples, out_row, 0);
}
