//! Shared multi-ISA `f32` SIMD vector primitives and instantiation/dispatch macros.
//!
//! Each ISA adapter exposes an identical item set (`LANES`, `Vec`, `Mask`, safe value ops via
//! Rust 1.86+ Target Feature 1.1 `#[target_feature]` functions, and minimal `unsafe` pointer/bit
//! primitives), allowing HMM kernels to be written once and instantiated per ISA with full
//! static target-feature inlining.

/// Returns `true` when running on an `x86_64` CPU supporting AVX-512F+BW+VL.
#[inline]
pub fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when running on an `x86_64` CPU supporting AVX2+FMA.
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64"), test))]
pub mod wide_f32x8 {
    use wide::{f32x8, u32x8};

    pub const LANES: usize = 8;
    pub type Vec = f32x8;
    pub type Mask = u32x8;

    #[inline(always)]
    pub fn splat(v: f32) -> Vec {
        f32x8::splat(v)
    }

    #[inline(always)]
    pub fn zero() -> Vec {
        f32x8::ZERO
    }

    #[inline(always)]
    pub fn add(a: Vec, b: Vec) -> Vec {
        a + b
    }

    #[inline(always)]
    pub fn mul(a: Vec, b: Vec) -> Vec {
        a * b
    }

    #[inline(always)]
    pub fn max(a: Vec, b: Vec) -> Vec {
        a.max(b)
    }

    #[inline(always)]
    pub fn fmadd(scale: Vec, x: Vec, shift: Vec) -> Vec {
        scale.mul_add(x, shift)
    }

    #[inline(always)]
    pub fn select(mask: Mask, if_zero: Vec, if_one: Vec) -> Vec {
        mask.select(if_zero, if_one)
    }

    #[inline(always)]
    pub fn gt_bitmask(a: Vec, cut: Vec) -> u32 {
        a.simd_gt(cut).to_bitmask()
    }

    #[inline(always)]
    pub fn store_lanes(v: Vec, out: &mut [f32; 16]) {
        out[..8].copy_from_slice(&v.to_array());
    }

    #[inline(always)]
    pub fn reduce_add(v: Vec) -> f32 {
        v.reduce_add()
    }

    #[inline(always)]
    pub fn load(chunk: &[f32; LANES]) -> Vec {
        f32x8::new(*chunk)
    }

    #[inline(always)]
    pub fn store(chunk: &mut [f32; LANES], v: Vec) {
        *chunk = v.to_array();
    }

    #[inline(always)]
    pub fn mask_from_bits(bits: &[u64], j: usize) -> Mask {
        debug_assert_eq!(j & (LANES - 1), 0);
        let word = bits[j >> 6];
        let byte = ((word >> (j & 63)) & 0xFF) as u32;
        (u32x8::splat(byte) & u32x8::new([1, 2, 4, 8, 16, 32, 64, 128])).simd_eq(u32x8::ZERO)
    }

    #[inline(always)]
    pub fn mask_pair_from_bits(bits: &[u64], j: usize) -> (Mask, Mask) {
        debug_assert_eq!(j & (LANES * 2 - 1), 0);
        let word = bits[j >> 6];
        let w16 = ((word >> (j & 63)) & 0xFFFF) as u32;
        let lane_bits = u32x8::new([1, 2, 4, 8, 16, 32, 64, 128]);
        (
            (u32x8::splat(w16 & 0xFF) & lane_bits).simd_eq(u32x8::ZERO),
            (u32x8::splat(w16 >> 8) & lane_bits).simd_eq(u32x8::ZERO),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::missing_safety_doc)]
pub mod avx512_f32x16 {
    use std::arch::x86_64::*;

    pub const LANES: usize = 16;
    pub type Vec = __m512;
    pub type Mask = __mmask16;

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn splat(v: f32) -> Vec {
        _mm512_set1_ps(v)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn zero() -> Vec {
        _mm512_setzero_ps()
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn add(a: Vec, b: Vec) -> Vec {
        _mm512_add_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn mul(a: Vec, b: Vec) -> Vec {
        _mm512_mul_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn max(a: Vec, b: Vec) -> Vec {
        _mm512_max_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn fmadd(scale: Vec, x: Vec, shift: Vec) -> Vec {
        _mm512_fmadd_ps(scale, x, shift)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn select(mask: Mask, if_zero: Vec, if_one: Vec) -> Vec {
        _mm512_mask_blend_ps(mask, if_zero, if_one)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn gt_bitmask(a: Vec, cut: Vec) -> u32 {
        _mm512_cmp_ps_mask::<_CMP_GT_OQ>(a, cut) as u32
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn store_lanes(v: Vec, out: &mut [f32; 16]) {
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), v) };
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn reduce_add(v: Vec) -> f32 {
        _mm512_reduce_add_ps(v)
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn load(chunk: &[f32; LANES]) -> Vec {
        // SAFETY: `chunk` is a valid reference to `LANES` floats.
        unsafe { _mm512_loadu_ps(chunk.as_ptr()) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn store(chunk: &mut [f32; LANES], v: Vec) {
        // SAFETY: `chunk` is a valid mutable reference to `LANES` floats.
        unsafe { _mm512_storeu_ps(chunk.as_mut_ptr(), v) };
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn mask_from_bits(bits: &[u64], j: usize) -> Mask {
        debug_assert_eq!(j & (LANES - 1), 0);
        let word = bits[j >> 6];
        ((word >> (j & 63)) as u16) as __mmask16
    }

    #[inline(always)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub fn mask_pair_from_bits(bits: &[u64], j: usize) -> (Mask, Mask) {
        debug_assert_eq!(j & (LANES * 2 - 1), 0);
        let w32 = (bits[j >> 6] >> (j & 63)) as u32;
        ((w32 as u16) as __mmask16, ((w32 >> 16) as u16) as __mmask16)
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::missing_safety_doc)]
pub mod avx2_f32x8 {
    use std::arch::x86_64::*;

    pub const LANES: usize = 8;
    pub type Vec = __m256;
    pub type Mask = __m256;

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn splat(v: f32) -> Vec {
        _mm256_set1_ps(v)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn zero() -> Vec {
        _mm256_setzero_ps()
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn add(a: Vec, b: Vec) -> Vec {
        _mm256_add_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn mul(a: Vec, b: Vec) -> Vec {
        _mm256_mul_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn max(a: Vec, b: Vec) -> Vec {
        _mm256_max_ps(a, b)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn fmadd(scale: Vec, x: Vec, shift: Vec) -> Vec {
        _mm256_fmadd_ps(scale, x, shift)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn select(mask: Mask, if_zero: Vec, if_one: Vec) -> Vec {
        _mm256_blendv_ps(if_zero, if_one, mask)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn gt_bitmask(a: Vec, cut: Vec) -> u32 {
        _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(a, cut)) as u32
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn store_lanes(v: Vec, out: &mut [f32; 16]) {
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn reduce_add(v: Vec) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
        _mm_cvtss_f32(s1)
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn load(chunk: &[f32; LANES]) -> Vec {
        // SAFETY: `chunk` is a valid reference to `LANES` floats.
        unsafe { _mm256_loadu_ps(chunk.as_ptr()) }
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn store(chunk: &mut [f32; LANES], v: Vec) {
        // SAFETY: `chunk` is a valid mutable reference to `LANES` floats.
        unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), v) };
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn mask_from_bits(bits: &[u64], j: usize) -> Mask {
        debug_assert_eq!(j & (LANES - 1), 0);
        let word = bits[j >> 6];
        let byte = ((word >> (j & 63)) & 0xFF) as i32;
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(byte), shifts))
    }

    #[inline(always)]
    #[target_feature(enable = "avx2,fma")]
    pub fn mask_pair_from_bits(bits: &[u64], j: usize) -> (Mask, Mask) {
        debug_assert_eq!(j & (LANES * 2 - 1), 0);
        let w16 = ((bits[j >> 6] >> (j & 63)) & 0xFFFF) as i32;
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let m0 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(w16 & 0xFF), shifts));
        let m1 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(w16 >> 8), shifts));
        (m0, m1)
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::missing_safety_doc)]
pub mod neon_f32x8 {
    use std::arch::aarch64::*;

    pub const LANES: usize = 8;
    pub type Vec = (float32x4_t, float32x4_t);
    pub type Mask = (uint32x4_t, uint32x4_t);
    const LO_BITS: [u32; 4] = [1, 2, 4, 8];
    const HI_BITS: [u32; 4] = [16, 32, 64, 128];

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn splat(v: f32) -> Vec {
        let x = vdupq_n_f32(v);
        (x, x)
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn zero() -> Vec {
        let x = vdupq_n_f32(0.0);
        (x, x)
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn add(a: Vec, b: Vec) -> Vec {
        (vaddq_f32(a.0, b.0), vaddq_f32(a.1, b.1))
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn mul(a: Vec, b: Vec) -> Vec {
        (vmulq_f32(a.0, b.0), vmulq_f32(a.1, b.1))
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn max(a: Vec, b: Vec) -> Vec {
        (vmaxq_f32(a.0, b.0), vmaxq_f32(a.1, b.1))
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn fmadd(scale: Vec, x: Vec, shift: Vec) -> Vec {
        (
            vfmaq_f32(shift.0, scale.0, x.0),
            vfmaq_f32(shift.1, scale.1, x.1),
        )
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn select(mask: Mask, if_zero: Vec, if_one: Vec) -> Vec {
        (
            vbslq_f32(mask.0, if_one.0, if_zero.0),
            vbslq_f32(mask.1, if_one.1, if_zero.1),
        )
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn gt_bitmask(a: Vec, cut: Vec) -> u32 {
        // SAFETY: `LO_BITS` is a 4-element `u32` constant array.
        let bit_v: uint32x4_t = unsafe { vld1q_u32(LO_BITS.as_ptr()) };
        let m0 = vaddvq_u32(vandq_u32(vcgtq_f32(a.0, cut.0), bit_v));
        let m1 = vaddvq_u32(vandq_u32(vcgtq_f32(a.1, cut.1), bit_v));
        m0 | (m1 << 4)
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn store_lanes(v: Vec, out: &mut [f32; 16]) {
        // SAFETY: `out` has 16 `f32` elements (>= 8).
        unsafe {
            vst1q_f32(out.as_mut_ptr(), v.0);
            vst1q_f32(out.as_mut_ptr().add(4), v.1);
        }
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn reduce_add(v: Vec) -> f32 {
        vaddvq_f32(vaddq_f32(v.0, v.1))
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn load(chunk: &[f32; LANES]) -> Vec {
        // SAFETY: `chunk` has 8 `f32` elements.
        unsafe { (vld1q_f32(chunk.as_ptr()), vld1q_f32(chunk.as_ptr().add(4))) }
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn store(chunk: &mut [f32; LANES], v: Vec) {
        // SAFETY: `chunk` has 8 mutable `f32` elements.
        unsafe {
            vst1q_f32(chunk.as_mut_ptr(), v.0);
            vst1q_f32(chunk.as_mut_ptr().add(4), v.1);
        }
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn mask_from_bits(bits: &[u64], j: usize) -> Mask {
        debug_assert_eq!(j & (LANES - 1), 0);
        let w8 = ((bits[j >> 6] >> (j & 63)) & 0xFF) as u32;
        let wv = vdupq_n_u32(w8);
        // SAFETY: `LO_BITS` and `HI_BITS` are 4-element `u32` constant arrays.
        let m0: uint32x4_t = unsafe { vld1q_u32(LO_BITS.as_ptr()) };
        let m1: uint32x4_t = unsafe { vld1q_u32(HI_BITS.as_ptr()) };
        (vtstq_u32(wv, m0), vtstq_u32(wv, m1))
    }

    #[inline(always)]
    #[target_feature(enable = "neon")]
    pub fn mask_pair_from_bits(bits: &[u64], j: usize) -> (Mask, Mask) {
        debug_assert_eq!(j & (LANES * 2 - 1), 0);
        let w16 = ((bits[j >> 6] >> (j & 63)) & 0xFFFF) as u32;
        let wv0 = vdupq_n_u32(w16 & 0xFF);
        let wv1 = vdupq_n_u32(w16 >> 8);
        // SAFETY: `LO_BITS` and `HI_BITS` are 4-element `u32` constant arrays.
        let m0: uint32x4_t = unsafe { vld1q_u32(LO_BITS.as_ptr()) };
        let m1: uint32x4_t = unsafe { vld1q_u32(HI_BITS.as_ptr()) };
        (
            (vtstq_u32(wv0, m0), vtstq_u32(wv0, m1)),
            (vtstq_u32(wv1, m0), vtstq_u32(wv1, m1)),
        )
    }
}

macro_rules! instantiate_f32_simd {
    ($impl_macro:ident) => {
        #[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64"), test))]
        $impl_macro!(portable, $crate::core::simd::wide_f32x8);

        #[cfg(target_arch = "x86_64")]
        $impl_macro!(
            avx512,
            $crate::core::simd::avx512_f32x16,
            #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        );

        #[cfg(target_arch = "x86_64")]
        $impl_macro!(
            avx2,
            $crate::core::simd::avx2_f32x8,
            #[target_feature(enable = "avx2,fma")]
        );

        #[cfg(target_arch = "aarch64")]
        $impl_macro!(
            neon,
            $crate::core::simd::neon_f32x8,
            #[target_feature(enable = "neon")]
        );
    };
}
pub(crate) use instantiate_f32_simd;

macro_rules! dispatch_f32_simd {
    ($use_avx512:expr, $fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        #[cfg(target_arch = "x86_64")]
        {
            if $use_avx512 {
                // SAFETY: caller verified AVX-512 support (`$use_avx512`).
                unsafe { avx512::$fn_name($($arg),*) }
            } else if $crate::core::simd::has_avx2_fma() {
                // SAFETY: runtime AVX2+FMA feature check verified.
                unsafe { avx2::$fn_name($($arg),*) }
            } else {
                portable::$fn_name($($arg),*)
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = $use_avx512;
            // SAFETY: NEON is baseline on aarch64.
            unsafe { neon::$fn_name($($arg),*) }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = $use_avx512;
            portable::$fn_name($($arg),*)
        }
    }};
}
pub(crate) use dispatch_f32_simd;

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! impl_simd_smoke {
        ($mod_name:ident, $simd_path:path $(, #[$tf:meta])?) => {
            mod $mod_name {
                use $simd_path as S;

                $(#[$tf])?
                pub fn run_smoke() {
                    let mut out = [0.0f32; 16];
                    let bits = [0xA55Au64, 0x0F0Fu64];
                    let mut xs = [0.0f32; 32];
                    for (i, x) in xs.iter_mut().enumerate() {
                        *x = (i as f32) * 0.25 + 0.5;
                    }
                    let v = S::load(xs[S::LANES..S::LANES * 2].try_into().unwrap());
                    let m = S::mask_from_bits(&bits, S::LANES);
                    let p0 = S::splat(2.0);
                    let p1 = S::splat(-3.0);
                    let sel = S::select(m, p0, p1);
                    let res = S::fmadd(S::splat(0.5), S::add(v, S::splat(1.0)), sel);
                    let mut dst = [0.0f32; 32];
                    S::store((&mut dst[S::LANES..S::LANES * 2]).try_into().unwrap(), res);
                    S::store_lanes(res, &mut out);
                    let gt = S::gt_bitmask(res, S::splat(1.0));
                    let sum = S::reduce_add(res);

                    let mut ref_sum = 0.0f32;
                    let mut ref_gt = 0u32;
                    for lane in 0..S::LANES {
                        let j = S::LANES + lane;
                        let bit = (bits[j >> 6] >> (j & 63)) & 1;
                        let s = if bit == 0 { 2.0 } else { -3.0 };
                        let r = 0.5 * (xs[j] + 1.0) + s;
                        assert!((dst[j] - r).abs() < 1e-6);
                        assert!((out[lane] - r).abs() < 1e-6);
                        if r > 1.0 {
                            ref_gt |= 1u32 << lane;
                        }
                        ref_sum += r;
                    }
                    assert_eq!(gt, ref_gt);
                    assert!((sum - ref_sum).abs() < 1e-5);
                }
            }
        };
    }

    instantiate_f32_simd!(impl_simd_smoke);

    #[test]
    fn f32_simd_adapters_match_scalar_semantics() {
        portable::run_smoke();
        dispatch_f32_simd!(has_avx512(), run_smoke());
    }
}
