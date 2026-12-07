//! Forward and backward haploid Li & Stephens HMM update kernels,
//! matching `beagle5/phase/HmmUpdater.java`, with unified multi-ISA hardware SIMD
//! (`x86_64` runtime AVX-512 + AVX2+FMA baseline, `aarch64` NEON, and portable `wide::f32x8`).

pub use crate::core::simd::has_avx512;
use crate::core::simd::{dispatch_f32_simd, instantiate_f32_simd};
use wide::{f32x8, u32x8};

#[inline(always)]
fn eq_zero_mask(bytes: &[u8; 8]) -> u32x8 {
    u32x8::new([
        bytes[0] as u32,
        bytes[1] as u32,
        bytes[2] as u32,
        bytes[3] as u32,
        bytes[4] as u32,
        bytes[5] as u32,
        bytes[6] as u32,
        bytes[7] as u32,
    ])
    .simd_eq(u32x8::ZERO)
}

#[inline(always)]
fn bit_at(bits: &[u64], j: usize) -> u64 {
    (bits[j >> 6] >> (j & 63)) & 1
}

/// Updates forward HMM probabilities in-place using byte mismatches and returns their sum.
#[inline]
pub fn fwd_update(
    fwd: &mut [f32],
    fwd_sum: f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch: &[u8],
    n_states: usize,
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / fwd_sum;
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];

    let shift_v = f32x8::splat(shift);
    let scale_v = f32x8::splat(scale);
    let pm0_v = f32x8::splat(pm0);
    let pm1_v = f32x8::splat(pm1);

    let (fwd_chunks, fwd_tail) = fwd[..n_states].as_chunks_mut::<8>();
    let (mm_chunks, mm_tail) = mismatch[..n_states].as_chunks::<8>();

    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;

    let mut idx = 0usize;
    while idx + 1 < fwd_chunks.len() {
        let f0 = f32x8::new(fwd_chunks[idx]);
        let f1 = f32x8::new(fwd_chunks[idx + 1]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let m1 = eq_zero_mask(&mm_chunks[idx + 1]);
        let em0 = m0.select(pm0_v, pm1_v);
        let em1 = m1.select(pm0_v, pm1_v);
        let v0 = em0 * scale_v.mul_add(f0, shift_v);
        let v1 = em1 * scale_v.mul_add(f1, shift_v);
        fwd_chunks[idx] = v0.to_array();
        fwd_chunks[idx + 1] = v1.to_array();
        acc0 += v0;
        acc1 += v1;
        idx += 2;
    }
    if idx < fwd_chunks.len() {
        let f0 = f32x8::new(fwd_chunks[idx]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let em0 = m0.select(pm0_v, pm1_v);
        let v0 = em0 * scale_v.mul_add(f0, shift_v);
        fwd_chunks[idx] = v0.to_array();
        acc0 += v0;
    }

    let mut tail_sum = 0.0f32;
    for (f, &mm) in fwd_tail.iter_mut().zip(mm_tail.iter()) {
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = em * scale.mul_add(*f, shift);
        *f = val;
        tail_sum += val;
    }

    (acc0 + acc1).reduce_add() + tail_sum
}

/// Updates backward HMM probabilities in-place using byte mismatches.
#[inline]
pub fn bwd_update(
    bwd: &mut [f32],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch: &[u8],
    n_states: usize,
) {
    if n_states == 0 {
        return;
    }
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];
    let pm0_v = f32x8::splat(pm0);
    let pm1_v = f32x8::splat(pm1);

    let mut acc0 = f32x8::ZERO;
    let mut acc1 = f32x8::ZERO;

    let (bwd_chunks, bwd_tail) = bwd[..n_states].as_chunks_mut::<8>();
    let (mm_chunks, mm_tail) = mismatch[..n_states].as_chunks::<8>();

    let mut idx = 0usize;
    while idx + 1 < bwd_chunks.len() {
        let b0 = f32x8::new(bwd_chunks[idx]);
        let b1 = f32x8::new(bwd_chunks[idx + 1]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let m1 = eq_zero_mask(&mm_chunks[idx + 1]);
        let em0 = m0.select(pm0_v, pm1_v);
        let em1 = m1.select(pm0_v, pm1_v);
        let v0 = b0 * em0;
        let v1 = b1 * em1;
        bwd_chunks[idx] = v0.to_array();
        bwd_chunks[idx + 1] = v1.to_array();
        acc0 += v0;
        acc1 += v1;
        idx += 2;
    }
    if idx < bwd_chunks.len() {
        let b0 = f32x8::new(bwd_chunks[idx]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let em0 = m0.select(pm0_v, pm1_v);
        let v0 = b0 * em0;
        bwd_chunks[idx] = v0.to_array();
        acc0 += v0;
    }

    let mut tail_sum = 0.0f32;
    for (b, &mm) in bwd_tail.iter_mut().zip(mm_tail.iter()) {
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = (*b) * em;
        *b = val;
        tail_sum += val;
    }

    let sum = (acc0 + acc1).reduce_add() + tail_sum;
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / sum;
    let shift_v = f32x8::splat(shift);
    let scale_v = f32x8::splat(scale);

    let (bwd_chunks2, bwd_tail2) = bwd[..n_states].as_chunks_mut::<8>();
    for bc in bwd_chunks2 {
        let b0 = f32x8::new(*bc);
        *bc = scale_v.mul_add(b0, shift_v).to_array();
    }
    for b in bwd_tail2 {
        *b = scale.mul_add(*b, shift);
    }
}

/// Updates forward HMM probabilities in-place using packed `u64` mismatch bitmasks.
#[inline]
pub fn fwd_update_bits(
    fwd: &mut [f32],
    fwd_sum: f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
) -> f32 {
    fwd_update_bits_with_isa(
        fwd,
        fwd_sum,
        p_switch,
        p_mismatch,
        mismatch_bits,
        n_states,
        has_avx512(),
    )
}

/// Updates forward HMM probabilities in-place using packed `u64` mismatch bitmasks
/// and a pre-resolved ISA flag (`use_avx512`).
#[inline]
pub fn fwd_update_bits_with_isa(
    fwd: &mut [f32],
    fwd_sum: f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
    use_avx512: bool,
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    assert!(fwd.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));

    dispatch_f32_simd!(
        use_avx512,
        fwd_update_bits(fwd, fwd_sum, p_switch, p_mismatch, mismatch_bits, n_states)
    )
}

/// Updates backward HMM probabilities in-place using packed `u64` mismatch bitmasks.
#[inline]
pub fn bwd_update_bits(
    bwd: &mut [f32],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
) {
    bwd_update_bits_with_isa(bwd, p_switch, p_mismatch, mismatch_bits, n_states, has_avx512());
}

/// Updates backward HMM probabilities in-place using packed `u64` mismatch bitmasks
/// and a pre-resolved ISA flag (`use_avx512`).
#[inline]
pub fn bwd_update_bits_with_isa(
    bwd: &mut [f32],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    assert!(bwd.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));

    dispatch_f32_simd!(
        use_avx512,
        bwd_update_bits(bwd, p_switch, p_mismatch, mismatch_bits, n_states)
    );
}

/// Materializes lazily scaled backward values (`dst[j] = scale * raw[j] + shift`).
#[inline]
pub fn materialize_bwd_lazy_with_isa(
    raw: &[f32],
    scale: f32,
    shift: f32,
    dst: &mut [f32],
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    assert!(raw.len() >= n_states);
    assert!(dst.len() >= n_states);
    if scale == 1.0 && shift == 0.0 {
        dst[..n_states].copy_from_slice(&raw[..n_states]);
        return;
    }

    dispatch_f32_simd!(
        use_avx512,
        materialize_bwd_lazy(raw, scale, shift, dst, n_states)
    );
}

/// Single-pass lazily scaled backward HMM update for one chain.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn bwd_lazy_update_bits_with_isa(
    raw: &mut [f32],
    scale: &mut f32,
    shift: &mut f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    assert!(raw.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));
    let cur_scale = *scale;
    let cur_shift = *shift;

    let sum = dispatch_f32_simd!(
        use_avx512,
        bwd_lazy_update_bits(raw, cur_scale, cur_shift, p_mismatch, mismatch_bits, n_states)
    );

    if sum > 0.0 {
        *shift = p_switch / (n_states as f32);
        *scale = (1.0f32 - p_switch) / sum;
    } else {
        *shift = 1.0f32 / (n_states as f32);
        *scale = 0.0;
    }
}

/// Fused single-pass lazily scaled backward HMM update for all 3 diploid chains.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn bwd_lazy_update_3chains_bits_with_isa(
    bwd: &mut [Vec<f32>; 3],
    scales: &mut [f32; 3],
    shifts: &mut [f32; 3],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mm0: &[u64],
    mm12: Option<(&[u64], &[u64])>,
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    let n_words = n_states.div_ceil(64);
    assert!(mm0.len() >= n_words);
    if let Some((mm1, mm2)) = mm12 {
        assert!(mm1.len() >= n_words && mm2.len() >= n_words);
    }
    let [b0, b1, b2] = bwd;
    assert!(b0.len() >= n_states && b1.len() >= n_states && b2.len() >= n_states);
    let cur_scales = *scales;
    let cur_shifts = *shifts;

    let sums = dispatch_f32_simd!(
        use_avx512,
        bwd_lazy_update_3chains(
            &mut b0[..n_states],
            &mut b1[..n_states],
            &mut b2[..n_states],
            cur_scales,
            cur_shifts,
            p_mismatch,
            mm0,
            mm12,
            n_states,
        )
    );

    for k in 0..3 {
        if sums[k] > 0.0 {
            shifts[k] = p_switch / (n_states as f32);
            scales[k] = (1.0f32 - p_switch) / sums[k];
        } else {
            shifts[k] = 1.0f32 / (n_states as f32);
            scales[k] = 0.0;
        }
    }
}

/// Fused single-pass forward HMM update for all 3 diploid chains.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fwd_update_3chains_bits_with_isa(
    fwd: &mut [Vec<f32>; 3],
    fwd_sums: &mut [f32; 3],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mm0: &[u64],
    mm12: Option<(&[u64], &[u64])>,
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    let n_words = n_states.div_ceil(64);
    assert!(mm0.len() >= n_words);
    if let Some((mm1, mm2)) = mm12 {
        assert!(mm1.len() >= n_words && mm2.len() >= n_words);
    }
    let [f0, f1, f2] = fwd;
    assert!(f0.len() >= n_states && f1.len() >= n_states && f2.len() >= n_states);

    let shift = p_switch / (n_states as f32);
    let one_m_sw = 1.0f32 - p_switch;
    let scales = [
        one_m_sw / fwd_sums[0],
        one_m_sw / fwd_sums[1],
        one_m_sw / fwd_sums[2],
    ];

    *fwd_sums = dispatch_f32_simd!(
        use_avx512,
        fwd_update_3chains(
            &mut f0[..n_states],
            &mut f1[..n_states],
            &mut f2[..n_states],
            scales,
            shift,
            p_mismatch,
            mm0,
            mm12,
            n_states,
        )
    );
}

/// Computes the 4-way dot product `(f1·b1, f1·b2, f2·b1, f2·b2)` used in `PhaseBaum2::phase_het`.
#[inline]
pub fn dot4(f1: &[f32], f2: &[f32], b1: &[f32], b2: &[f32]) -> (f32, f32, f32, f32) {
    dot4_with_isa(f1, f2, b1, b2, has_avx512())
}

/// Computes the 4-way dot product `(f1·b1, f1·b2, f2·b1, f2·b2)` with pre-resolved ISA flag.
#[inline]
pub fn dot4_with_isa(
    f1: &[f32],
    f2: &[f32],
    b1: &[f32],
    b2: &[f32],
    use_avx512: bool,
) -> (f32, f32, f32, f32) {
    let n = f1.len().min(f2.len()).min(b1.len()).min(b2.len());
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }

    dispatch_f32_simd!(use_avx512, dot4(f1, f2, b1, b2, n))
}

/// Computes one EM forward step (`HmmParamData::fwd_step`) over `n_states` using packed
/// `u64` mismatch bitmasks, returning `(fwd_sum, joint_state_sum, state_sum, mismatch_sum)`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn em_fwd_step_bits_with_isa(
    fwd: &mut [f32],
    bwd_m: &[f32],
    mismatch_bits: &[u64],
    n_states: usize,
    shift: f32,
    scale: f32,
    no_switch_scale: f32,
    p_mismatch: &[f32; 2],
    use_avx512: bool,
) -> (f32, f32, f32, f32) {
    if n_states == 0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    assert!(fwd.len() >= n_states);
    assert!(bwd_m.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));

    dispatch_f32_simd!(
        use_avx512,
        em_fwd_step_bits(
            fwd,
            bwd_m,
            mismatch_bits,
            n_states,
            shift,
            scale,
            no_switch_scale,
            p_mismatch,
        )
    )
}

/// Runs Stage 2 forward pass over `0..n_markers` with multi-ISA SIMD dispatch resolved outside the loop.
#[allow(clippy::too_many_arguments)]
pub fn stage2_run_fwd_bits(
    probs: &mut [f32],
    mismatch_bits: &[u64],
    p_recomb: &[f32],
    p_mismatch: &[f32; 2],
    n_markers: usize,
    n_states: usize,
    val_stride: usize,
    bit_stride: usize,
) {
    if n_markers == 0 || n_states == 0 {
        return;
    }
    assert!(val_stride >= n_states);
    assert!(bit_stride >= n_states.div_ceil(64));
    assert!(probs.len() >= n_markers * val_stride);
    assert!(mismatch_bits.len() >= n_markers * bit_stride);
    assert!(p_recomb.len() >= n_markers);

    dispatch_f32_simd!(
        has_avx512(),
        stage2_run_fwd_bits(
            probs,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        )
    );
}

/// Runs Stage 2 backward + posterior normalization pass over `(0..n_markers - 1).rev()`
/// with multi-ISA SIMD dispatch resolved outside the loop.
#[allow(clippy::too_many_arguments)]
pub fn stage2_run_bwd_bits(
    probs: &mut [f32],
    bwd: &mut [f32],
    mismatch_bits: &[u64],
    p_recomb: &[f32],
    p_mismatch: &[f32; 2],
    n_markers: usize,
    n_states: usize,
    val_stride: usize,
    bit_stride: usize,
) {
    if n_markers <= 1 || n_states == 0 {
        return;
    }
    assert!(val_stride >= n_states);
    assert!(bit_stride >= n_states.div_ceil(64));
    assert!(probs.len() >= n_markers * val_stride);
    assert!(bwd.len() >= n_states);
    assert!(mismatch_bits.len() >= n_markers * bit_stride);
    assert!(p_recomb.len() >= n_markers);

    dispatch_f32_simd!(
        has_avx512(),
        stage2_run_bwd_bits(
            probs,
            bwd,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        )
    );
}

/// Strict IEEE-754 scalar forward HMM update matching `HmmUpdater.java:fwdUpdate`.
#[inline]
pub fn fwd_update_exact(
    fwd: &mut [f32],
    fwd_sum: f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch: &[u8],
    n_states: usize,
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / fwd_sum;
    let mut new_sum = 0.0f32;
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];
    for (f, &mm) in fwd[..n_states].iter_mut().zip(&mismatch[..n_states]) {
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = em * (scale * (*f) + shift);
        *f = val;
        new_sum += val;
    }
    new_sum
}

/// Strict IEEE-754 scalar backward HMM update matching `HmmUpdater.java:bwdUpdate`.
#[inline]
pub fn bwd_update_exact(
    bwd: &mut [f32],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch: &[u8],
    n_states: usize,
) {
    if n_states == 0 {
        return;
    }
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];
    let mut sum = 0.0f32;
    for (b, &mm) in bwd[..n_states].iter_mut().zip(&mismatch[..n_states]) {
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = (*b) * em;
        *b = val;
        sum += val;
    }
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / sum;
    for b in &mut bwd[..n_states] {
        *b = scale * (*b) + shift;
    }
}

/// Strict IEEE-754 scalar 4-way dot product matching `PhaseBaum2.java:327-336`.
#[inline]
pub fn dot4_exact(f1: &[f32], f2: &[f32], b1: &[f32], b2: &[f32]) -> (f32, f32, f32, f32) {
    let n = f1.len().min(f2.len()).min(b1.len()).min(b2.len());
    let mut p11 = 0.0f32;
    let mut p12 = 0.0f32;
    let mut p21 = 0.0f32;
    let mut p22 = 0.0f32;
    for k in 0..n {
        p11 += f1[k] * b1[k];
        p12 += f1[k] * b2[k];
        p21 += f2[k] * b1[k];
        p22 += f2[k] * b2[k];
    }
    (p11, p12, p21, p22)
}

/// Strict IEEE-754 scalar forward HMM update reading packed `u64` mismatch bitmasks.
#[inline]
pub fn fwd_update_bits_exact(
    fwd: &mut [f32],
    fwd_sum: f32,
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / fwd_sum;
    let mut new_sum = 0.0f32;
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];
    for (j, f) in fwd[..n_states].iter_mut().enumerate() {
        let mm = bit_at(mismatch_bits, j);
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = em * (scale * (*f) + shift);
        *f = val;
        new_sum += val;
    }
    new_sum
}

/// Strict IEEE-754 scalar backward HMM update reading packed `u64` mismatch bitmasks.
#[inline]
pub fn bwd_update_bits_exact(
    bwd: &mut [f32],
    p_switch: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
) {
    if n_states == 0 {
        return;
    }
    let pm0 = p_mismatch[0];
    let pm1 = p_mismatch[1];
    let mut sum = 0.0f32;
    for (j, b) in bwd[..n_states].iter_mut().enumerate() {
        let mm = bit_at(mismatch_bits, j);
        let em = if mm == 0 { pm0 } else { pm1 };
        let val = (*b) * em;
        *b = val;
        sum += val;
    }
    let shift = p_switch / (n_states as f32);
    let scale = (1.0f32 - p_switch) / sum;
    for b in &mut bwd[..n_states] {
        *b = scale * (*b) + shift;
    }
}

macro_rules! impl_phase_hmm_isa {
    ($mod_name:ident, $simd_path:path $(, #[$tf:meta])?) => {
        mod $mod_name {
            use super::bit_at;
            use $simd_path as S;

            $(#[$tf])?
            pub unsafe fn fwd_update_bits(
                fwd: &mut [f32],
                fwd_sum: f32,
                p_switch: f32,
                p_mismatch: &[f32; 2],
                mismatch_bits: &[u64],
                n_states: usize,
            ) -> f32 {
                let shift = p_switch / (n_states as f32);
                let scale = (1.0f32 - p_switch) / fwd_sum;
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];

                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();

                let ptr = fwd.as_mut_ptr();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j + S::LANES) },
                        pm0_v,
                        pm1_v,
                    );
                    let (f0, f1) =
                        unsafe { (S::load_ptr(ptr, j), S::load_ptr(ptr, j + S::LANES)) };
                    let v0 = S::mul(em0, S::fmadd(scale_v, f0, shift_v));
                    let v1 = S::mul(em1, S::fmadd(scale_v, f1, shift_v));
                    unsafe {
                        S::store_ptr(ptr, j, v0);
                        S::store_ptr(ptr, j + S::LANES, v1);
                    }
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let f0 = unsafe { S::load_ptr(ptr, j) };
                    let v0 = S::mul(em0, S::fmadd(scale_v, f0, shift_v));
                    unsafe { S::store_ptr(ptr, j, v0) };
                    acc0 = S::add(acc0, v0);
                    j += S::LANES;
                }
                let mut tail_sum = 0.0f32;
                while j < n_states {
                    let em = if bit_at(mismatch_bits, j) == 0 { pm0 } else { pm1 };
                    let val = em * scale.mul_add(fwd[j], shift);
                    fwd[j] = val;
                    tail_sum += val;
                    j += 1;
                }
                S::reduce_add(S::add(acc0, acc1)) + tail_sum
            }

            $(#[$tf])?
            pub unsafe fn bwd_update_bits(
                bwd: &mut [f32],
                p_switch: f32,
                p_mismatch: &[f32; 2],
                mismatch_bits: &[u64],
                n_states: usize,
            ) {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();

                let ptr = bwd.as_mut_ptr();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j + S::LANES) },
                        pm0_v,
                        pm1_v,
                    );
                    let (b0, b1) =
                        unsafe { (S::load_ptr(ptr, j), S::load_ptr(ptr, j + S::LANES)) };
                    let v0 = S::mul(b0, em0);
                    let v1 = S::mul(b1, em1);
                    unsafe {
                        S::store_ptr(ptr, j, v0);
                        S::store_ptr(ptr, j + S::LANES, v1);
                    }
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let b0 = unsafe { S::load_ptr(ptr, j) };
                    let v0 = S::mul(b0, em0);
                    unsafe { S::store_ptr(ptr, j, v0) };
                    acc0 = S::add(acc0, v0);
                    j += S::LANES;
                }
                let mut tail_sum = 0.0f32;
                while j < n_states {
                    let em = if bit_at(mismatch_bits, j) == 0 { pm0 } else { pm1 };
                    let val = bwd[j] * em;
                    bwd[j] = val;
                    tail_sum += val;
                    j += 1;
                }

                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                let shift = p_switch / (n_states as f32);
                let scale = (1.0f32 - p_switch) / sum;
                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);

                let ptr2 = bwd.as_mut_ptr();
                let mut k = 0usize;
                while k + step2 <= n_states {
                    let (b0, b1) =
                        unsafe { (S::load_ptr(ptr2, k), S::load_ptr(ptr2, k + S::LANES)) };
                    let n0 = S::fmadd(scale_v, b0, shift_v);
                    let n1 = S::fmadd(scale_v, b1, shift_v);
                    unsafe {
                        S::store_ptr(ptr2, k, n0);
                        S::store_ptr(ptr2, k + S::LANES, n1);
                    }
                    k += step2;
                }
                while k + S::LANES <= n_states {
                    let b0 = unsafe { S::load_ptr(ptr2, k) };
                    unsafe { S::store_ptr(ptr2, k, S::fmadd(scale_v, b0, shift_v)) };
                    k += S::LANES;
                }
                while k < n_states {
                    bwd[k] = scale.mul_add(bwd[k], shift);
                    k += 1;
                }
            }

            $(#[$tf])?
            pub unsafe fn materialize_bwd_lazy(
                raw: &[f32],
                scale: f32,
                shift: f32,
                dst: &mut [f32],
                n_states: usize,
            ) {
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let ptr_r = raw.as_ptr();
                let ptr_d = dst.as_mut_ptr();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let (r0, r1) =
                        unsafe { (S::load_ptr(ptr_r, j), S::load_ptr(ptr_r, j + S::LANES)) };
                    unsafe {
                        S::store_ptr(ptr_d, j, S::fmadd(scale_v, r0, shift_v));
                        S::store_ptr(ptr_d, j + S::LANES, S::fmadd(scale_v, r1, shift_v));
                    }
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let r0 = unsafe { S::load_ptr(ptr_r, j) };
                    unsafe { S::store_ptr(ptr_d, j, S::fmadd(scale_v, r0, shift_v)) };
                    j += S::LANES;
                }
                while j < n_states {
                    dst[j] = scale.mul_add(raw[j], shift);
                    j += 1;
                }
            }

            $(#[$tf])?
            pub unsafe fn bwd_lazy_update_bits(
                raw: &mut [f32],
                scale: f32,
                shift: f32,
                p_mismatch: &[f32; 2],
                mismatch_bits: &[u64],
                n_states: usize,
            ) -> f32 {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();

                let ptr = raw.as_mut_ptr();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j + S::LANES) },
                        pm0_v,
                        pm1_v,
                    );
                    let (r0, r1) =
                        unsafe { (S::load_ptr(ptr, j), S::load_ptr(ptr, j + S::LANES)) };
                    let v0 = S::mul(S::fmadd(scale_v, r0, shift_v), em0);
                    let v1 = S::mul(S::fmadd(scale_v, r1, shift_v), em1);
                    unsafe {
                        S::store_ptr(ptr, j, v0);
                        S::store_ptr(ptr, j + S::LANES, v1);
                    }
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(mismatch_bits, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let r0 = unsafe { S::load_ptr(ptr, j) };
                    let v0 = S::mul(S::fmadd(scale_v, r0, shift_v), em0);
                    unsafe { S::store_ptr(ptr, j, v0) };
                    acc0 = S::add(acc0, v0);
                    j += S::LANES;
                }
                let mut tail_sum = 0.0f32;
                while j < n_states {
                    let em = if bit_at(mismatch_bits, j) == 0 { pm0 } else { pm1 };
                    let v = scale.mul_add(raw[j], shift) * em;
                    raw[j] = v;
                    tail_sum += v;
                    j += 1;
                }
                S::reduce_add(S::add(acc0, acc1)) + tail_sum
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn bwd_lazy_update_3chains(
                b0: &mut [f32],
                b1: &mut [f32],
                b2: &mut [f32],
                scales: [f32; 3],
                shifts: [f32; 3],
                p_mismatch: &[f32; 2],
                mm0: &[u64],
                mm12: Option<(&[u64], &[u64])>,
                n_states: usize,
            ) -> [f32; 3] {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let sc0 = S::splat(scales[0]);
                let sc1 = S::splat(scales[1]);
                let sc2 = S::splat(scales[2]);
                let sh0 = S::splat(shifts[0]);
                let sh1 = S::splat(shifts[1]);
                let sh2 = S::splat(shifts[2]);
                let mut a0 = S::zero();
                let mut a1 = S::zero();
                let mut a2 = S::zero();
                let p0 = b0.as_mut_ptr();
                let p1 = b1.as_mut_ptr();
                let p2 = b2.as_mut_ptr();
                let mut j = 0usize;

                if let Some((mm1, mm2)) = mm12 {
                    while j + S::LANES <= n_states {
                        let em0 = S::select(
                            unsafe { S::mask_from_bits(mm0, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let em1 = S::select(
                            unsafe { S::mask_from_bits(mm1, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let em2 = S::select(
                            unsafe { S::mask_from_bits(mm2, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let (x0, x1, x2) = unsafe {
                            (S::load_ptr(p0, j), S::load_ptr(p1, j), S::load_ptr(p2, j))
                        };
                        let v0 = S::mul(S::fmadd(sc0, x0, sh0), em0);
                        let v1 = S::mul(S::fmadd(sc1, x1, sh1), em1);
                        let v2 = S::mul(S::fmadd(sc2, x2, sh2), em2);
                        unsafe {
                            S::store_ptr(p0, j, v0);
                            S::store_ptr(p1, j, v1);
                            S::store_ptr(p2, j, v2);
                        }
                        a0 = S::add(a0, v0);
                        a1 = S::add(a1, v1);
                        a2 = S::add(a2, v2);
                        j += S::LANES;
                    }
                    let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                    while j < n_states {
                        let v0 = scales[0].mul_add(b0[j], shifts[0])
                            * if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                        let v1 = scales[1].mul_add(b1[j], shifts[1])
                            * if bit_at(mm1, j) == 0 { pm0 } else { pm1 };
                        let v2 = scales[2].mul_add(b2[j], shifts[2])
                            * if bit_at(mm2, j) == 0 { pm0 } else { pm1 };
                        b0[j] = v0;
                        b1[j] = v1;
                        b2[j] = v2;
                        ts0 += v0;
                        ts1 += v1;
                        ts2 += v2;
                        j += 1;
                    }
                    return [
                        S::reduce_add(a0) + ts0,
                        S::reduce_add(a1) + ts1,
                        S::reduce_add(a2) + ts2,
                    ];
                }

                while j + S::LANES <= n_states {
                    let em = S::select(
                        unsafe { S::mask_from_bits(mm0, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let (x0, x1, x2) = unsafe {
                        (S::load_ptr(p0, j), S::load_ptr(p1, j), S::load_ptr(p2, j))
                    };
                    let v0 = S::mul(S::fmadd(sc0, x0, sh0), em);
                    let v1 = S::mul(S::fmadd(sc1, x1, sh1), em);
                    let v2 = S::mul(S::fmadd(sc2, x2, sh2), em);
                    unsafe {
                        S::store_ptr(p0, j, v0);
                        S::store_ptr(p1, j, v1);
                        S::store_ptr(p2, j, v2);
                    }
                    a0 = S::add(a0, v0);
                    a1 = S::add(a1, v1);
                    a2 = S::add(a2, v2);
                    j += S::LANES;
                }
                let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                while j < n_states {
                    let em = if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                    let v0 = scales[0].mul_add(b0[j], shifts[0]) * em;
                    let v1 = scales[1].mul_add(b1[j], shifts[1]) * em;
                    let v2 = scales[2].mul_add(b2[j], shifts[2]) * em;
                    b0[j] = v0;
                    b1[j] = v1;
                    b2[j] = v2;
                    ts0 += v0;
                    ts1 += v1;
                    ts2 += v2;
                    j += 1;
                }
                [
                    S::reduce_add(a0) + ts0,
                    S::reduce_add(a1) + ts1,
                    S::reduce_add(a2) + ts2,
                ]
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn fwd_update_3chains(
                f0: &mut [f32],
                f1: &mut [f32],
                f2: &mut [f32],
                scales: [f32; 3],
                shift: f32,
                p_mismatch: &[f32; 2],
                mm0: &[u64],
                mm12: Option<(&[u64], &[u64])>,
                n_states: usize,
            ) -> [f32; 3] {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let sh_v = S::splat(shift);
                let sc0 = S::splat(scales[0]);
                let sc1 = S::splat(scales[1]);
                let sc2 = S::splat(scales[2]);
                let mut a0 = S::zero();
                let mut a1 = S::zero();
                let mut a2 = S::zero();
                let p0 = f0.as_mut_ptr();
                let p1 = f1.as_mut_ptr();
                let p2 = f2.as_mut_ptr();
                let mut j = 0usize;

                if let Some((mm1, mm2)) = mm12 {
                    while j + S::LANES <= n_states {
                        let em0 = S::select(
                            unsafe { S::mask_from_bits(mm0, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let em1 = S::select(
                            unsafe { S::mask_from_bits(mm1, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let em2 = S::select(
                            unsafe { S::mask_from_bits(mm2, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let (x0, x1, x2) = unsafe {
                            (S::load_ptr(p0, j), S::load_ptr(p1, j), S::load_ptr(p2, j))
                        };
                        let v0 = S::mul(em0, S::fmadd(sc0, x0, sh_v));
                        let v1 = S::mul(em1, S::fmadd(sc1, x1, sh_v));
                        let v2 = S::mul(em2, S::fmadd(sc2, x2, sh_v));
                        unsafe {
                            S::store_ptr(p0, j, v0);
                            S::store_ptr(p1, j, v1);
                            S::store_ptr(p2, j, v2);
                        }
                        a0 = S::add(a0, v0);
                        a1 = S::add(a1, v1);
                        a2 = S::add(a2, v2);
                        j += S::LANES;
                    }
                    let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                    while j < n_states {
                        let v0 = if bit_at(mm0, j) == 0 { pm0 } else { pm1 }
                            * scales[0].mul_add(f0[j], shift);
                        let v1 = if bit_at(mm1, j) == 0 { pm0 } else { pm1 }
                            * scales[1].mul_add(f1[j], shift);
                        let v2 = if bit_at(mm2, j) == 0 { pm0 } else { pm1 }
                            * scales[2].mul_add(f2[j], shift);
                        f0[j] = v0;
                        f1[j] = v1;
                        f2[j] = v2;
                        ts0 += v0;
                        ts1 += v1;
                        ts2 += v2;
                        j += 1;
                    }
                    return [
                        S::reduce_add(a0) + ts0,
                        S::reduce_add(a1) + ts1,
                        S::reduce_add(a2) + ts2,
                    ];
                }

                while j + S::LANES <= n_states {
                    let em = S::select(
                        unsafe { S::mask_from_bits(mm0, j) },
                        pm0_v,
                        pm1_v,
                    );
                    let (x0, x1, x2) = unsafe {
                        (S::load_ptr(p0, j), S::load_ptr(p1, j), S::load_ptr(p2, j))
                    };
                    let v0 = S::mul(em, S::fmadd(sc0, x0, sh_v));
                    let v1 = S::mul(em, S::fmadd(sc1, x1, sh_v));
                    let v2 = S::mul(em, S::fmadd(sc2, x2, sh_v));
                    unsafe {
                        S::store_ptr(p0, j, v0);
                        S::store_ptr(p1, j, v1);
                        S::store_ptr(p2, j, v2);
                    }
                    a0 = S::add(a0, v0);
                    a1 = S::add(a1, v1);
                    a2 = S::add(a2, v2);
                    j += S::LANES;
                }
                let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                while j < n_states {
                    let em = if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                    let v0 = em * scales[0].mul_add(f0[j], shift);
                    let v1 = em * scales[1].mul_add(f1[j], shift);
                    let v2 = em * scales[2].mul_add(f2[j], shift);
                    f0[j] = v0;
                    f1[j] = v1;
                    f2[j] = v2;
                    ts0 += v0;
                    ts1 += v1;
                    ts2 += v2;
                    j += 1;
                }
                [
                    S::reduce_add(a0) + ts0,
                    S::reduce_add(a1) + ts1,
                    S::reduce_add(a2) + ts2,
                ]
            }

            $(#[$tf])?
            pub unsafe fn dot4(
                f1: &[f32],
                f2: &[f32],
                b1: &[f32],
                b2: &[f32],
                n: usize,
            ) -> (f32, f32, f32, f32) {
                let mut acc11 = S::zero();
                let mut acc12 = S::zero();
                let mut acc21 = S::zero();
                let mut acc22 = S::zero();
                let pf1 = f1.as_ptr();
                let pf2 = f2.as_ptr();
                let pb1 = b1.as_ptr();
                let pb2 = b2.as_ptr();
                let mut j = 0usize;
                while j + S::LANES <= n {
                    let (vf1, vf2, vb1, vb2) = unsafe {
                        (
                            S::load_ptr(pf1, j),
                            S::load_ptr(pf2, j),
                            S::load_ptr(pb1, j),
                            S::load_ptr(pb2, j),
                        )
                    };
                    acc11 = S::fmadd(vf1, vb1, acc11);
                    acc12 = S::fmadd(vf1, vb2, acc12);
                    acc21 = S::fmadd(vf2, vb1, acc21);
                    acc22 = S::fmadd(vf2, vb2, acc22);
                    j += S::LANES;
                }
                let mut p11 = S::reduce_add(acc11);
                let mut p12 = S::reduce_add(acc12);
                let mut p21 = S::reduce_add(acc21);
                let mut p22 = S::reduce_add(acc22);
                while j < n {
                    let vf1 = f1[j];
                    let vf2 = f2[j];
                    let vb1 = b1[j];
                    let vb2 = b2[j];
                    p11 = vf1.mul_add(vb1, p11);
                    p12 = vf1.mul_add(vb2, p12);
                    p21 = vf2.mul_add(vb1, p21);
                    p22 = vf2.mul_add(vb2, p22);
                    j += 1;
                }
                (p11, p12, p21, p22)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn em_fwd_step_bits(
                fwd: &mut [f32],
                bwd_m: &[f32],
                mismatch_bits: &[u64],
                n_states: usize,
                shift: f32,
                scale: f32,
                no_switch_scale: f32,
                p_mismatch: &[f32; 2],
            ) -> (f32, f32, f32, f32) {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);

                let mut fwd_acc = S::zero();
                let mut joint_acc = S::zero();
                let mut state_acc = S::zero();
                let mut mm_acc = S::zero();

                let fptr = fwd.as_mut_ptr();
                let bptr = bwd_m.as_ptr();
                let mut j = 0usize;
                while j + S::LANES <= n_states {
                    let m = unsafe { S::mask_from_bits(mismatch_bits, j) };
                    let em = S::select(m, pm0_v, pm1_v);
                    let (fk, bk) = unsafe { (S::load_ptr(fptr, j), S::load_ptr(bptr, j)) };
                    joint_acc = S::fmadd(S::mul(fk, bk), em, joint_acc);
                    let new_fk = S::mul(em, S::fmadd(scale_v, fk, shift_v));
                    unsafe { S::store_ptr(fptr, j, new_fk) };
                    fwd_acc = S::add(fwd_acc, new_fk);
                    let sp = S::mul(new_fk, bk);
                    state_acc = S::add(state_acc, sp);
                    mm_acc = S::add(mm_acc, S::select(m, S::zero(), sp));
                    j += S::LANES;
                }

                let mut fwd_tail_sum = 0.0f32;
                let mut joint_tail_sum = 0.0f32;
                let mut state_tail_sum = 0.0f32;
                let mut mm_tail_sum = 0.0f32;
                while j < n_states {
                    let mm = bit_at(mismatch_bits, j);
                    let em = if mm == 0 { pm0 } else { pm1 };
                    let fk = fwd[j];
                    let bk = bwd_m[j];
                    joint_tail_sum += fk * bk * em;
                    let new_fk = em * scale.mul_add(fk, shift);
                    fwd[j] = new_fk;
                    fwd_tail_sum += new_fk;
                    let sp = new_fk * bk;
                    state_tail_sum += sp;
                    if mm != 0 {
                        mm_tail_sum += sp;
                    }
                    j += 1;
                }

                let fwd_sum = S::reduce_add(fwd_acc) + fwd_tail_sum;
                let joint_state_sum =
                    (S::reduce_add(joint_acc) + joint_tail_sum) * no_switch_scale;
                let state_sum = S::reduce_add(state_acc) + state_tail_sum;
                let mismatch_sum = S::reduce_add(mm_acc) + mm_tail_sum;
                (fwd_sum, joint_state_sum, state_sum, mismatch_sum)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn stage2_run_fwd_bits(
                probs: &mut [f32],
                mismatch_bits: &[u64],
                p_recomb: &[f32],
                p_mismatch: &[f32; 2],
                n_markers: usize,
                n_states: usize,
                val_stride: usize,
                bit_stride: usize,
            ) {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let step2 = S::LANES * 2;

                let mut last_sum = {
                    let row0 = &mut probs[..n_states];
                    let bits0 = &mismatch_bits[..bit_stride];
                    let p0 = row0.as_mut_ptr();
                    let mut acc0 = S::zero();
                    let mut acc1 = S::zero();
                    let mut j = 0usize;
                    while j + step2 <= n_states {
                        let em0 =
                            S::select(unsafe { S::mask_from_bits(bits0, j) }, pm0_v, pm1_v);
                        let em1 = S::select(
                            unsafe { S::mask_from_bits(bits0, j + S::LANES) },
                            pm0_v,
                            pm1_v,
                        );
                        unsafe {
                            S::store_ptr(p0, j, em0);
                            S::store_ptr(p0, j + S::LANES, em1);
                        }
                        acc0 = S::add(acc0, em0);
                        acc1 = S::add(acc1, em1);
                        j += step2;
                    }
                    if j + S::LANES <= n_states {
                        let em0 =
                            S::select(unsafe { S::mask_from_bits(bits0, j) }, pm0_v, pm1_v);
                        unsafe { S::store_ptr(p0, j, em0) };
                        acc0 = S::add(acc0, em0);
                        j += S::LANES;
                    }
                    let mut ts = 0.0f32;
                    while j < n_states {
                        let v = if bit_at(bits0, j) == 0 { pm0 } else { pm1 };
                        row0[j] = v;
                        ts += v;
                        j += 1;
                    }
                    S::reduce_add(S::add(acc0, acc1)) + ts
                };

                for m in 1..n_markers {
                    let p_rec = p_recomb[m];
                    let shift = p_rec / (n_states as f32);
                    let scale = (1.0f32 - p_rec) / last_sum;
                    let shift_v = S::splat(shift);
                    let scale_v = S::splat(scale);
                    let (prev_all, cur_all) = probs.split_at_mut(m * val_stride);
                    let prev_row = &prev_all[(m - 1) * val_stride..(m - 1) * val_stride + n_states];
                    let cur_row = &mut cur_all[..n_states];
                    let bits_m = &mismatch_bits[m * bit_stride..(m + 1) * bit_stride];

                    let pp = prev_row.as_ptr();
                    let cp = cur_row.as_mut_ptr();
                    let mut acc0 = S::zero();
                    let mut acc1 = S::zero();
                    let mut j = 0usize;
                    while j + step2 <= n_states {
                        let em0 = S::select(
                            unsafe { S::mask_from_bits(bits_m, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let em1 = S::select(
                            unsafe { S::mask_from_bits(bits_m, j + S::LANES) },
                            pm0_v,
                            pm1_v,
                        );
                        let (pr0, pr1) =
                            unsafe { (S::load_ptr(pp, j), S::load_ptr(pp, j + S::LANES)) };
                        let v0 = S::mul(em0, S::fmadd(scale_v, pr0, shift_v));
                        let v1 = S::mul(em1, S::fmadd(scale_v, pr1, shift_v));
                        unsafe {
                            S::store_ptr(cp, j, v0);
                            S::store_ptr(cp, j + S::LANES, v1);
                        }
                        acc0 = S::add(acc0, v0);
                        acc1 = S::add(acc1, v1);
                        j += step2;
                    }
                    if j + S::LANES <= n_states {
                        let em0 = S::select(
                            unsafe { S::mask_from_bits(bits_m, j) },
                            pm0_v,
                            pm1_v,
                        );
                        let pr0 = unsafe { S::load_ptr(pp, j) };
                        let v0 = S::mul(em0, S::fmadd(scale_v, pr0, shift_v));
                        unsafe { S::store_ptr(cp, j, v0) };
                        acc0 = S::add(acc0, v0);
                        j += S::LANES;
                    }
                    let mut ts = 0.0f32;
                    while j < n_states {
                        let em = if bit_at(bits_m, j) == 0 { pm0 } else { pm1 };
                        let v = em * scale.mul_add(prev_row[j], shift);
                        cur_row[j] = v;
                        ts += v;
                        j += 1;
                    }
                    last_sum = S::reduce_add(S::add(acc0, acc1)) + ts;
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn stage2_run_bwd_bits(
                probs: &mut [f32],
                bwd: &mut [f32],
                mismatch_bits: &[u64],
                p_recomb: &[f32],
                p_mismatch: &[f32; 2],
                n_markers: usize,
                n_states: usize,
                val_stride: usize,
                bit_stride: usize,
            ) {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let incl_end = n_markers - 1;
                let step2 = S::LANES * 2;
                bwd[..n_states].fill(1.0f32 / (n_states as f32));

                for m in (0..incl_end).rev() {
                    let m_p1 = m + 1;
                    let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];

                    let sum = {
                        let bp = bwd.as_mut_ptr();
                        let mut acc0 = S::zero();
                        let mut acc1 = S::zero();
                        let mut j = 0usize;
                        while j + step2 <= n_states {
                            let em0 = S::select(
                                unsafe { S::mask_from_bits(bits_p1, j) },
                                pm0_v,
                                pm1_v,
                            );
                            let em1 = S::select(
                                unsafe { S::mask_from_bits(bits_p1, j + S::LANES) },
                                pm0_v,
                                pm1_v,
                            );
                            let (bv0, bv1) =
                                unsafe { (S::load_ptr(bp, j), S::load_ptr(bp, j + S::LANES)) };
                            let v0 = S::mul(bv0, em0);
                            let v1 = S::mul(bv1, em1);
                            unsafe {
                                S::store_ptr(bp, j, v0);
                                S::store_ptr(bp, j + S::LANES, v1);
                            }
                            acc0 = S::add(acc0, v0);
                            acc1 = S::add(acc1, v1);
                            j += step2;
                        }
                        if j + S::LANES <= n_states {
                            let em0 = S::select(
                                unsafe { S::mask_from_bits(bits_p1, j) },
                                pm0_v,
                                pm1_v,
                            );
                            let bv0 = unsafe { S::load_ptr(bp, j) };
                            let v0 = S::mul(bv0, em0);
                            unsafe { S::store_ptr(bp, j, v0) };
                            acc0 = S::add(acc0, v0);
                            j += S::LANES;
                        }
                        let mut ts = 0.0f32;
                        while j < n_states {
                            let em = if bit_at(bits_p1, j) == 0 { pm0 } else { pm1 };
                            let v = bwd[j] * em;
                            bwd[j] = v;
                            ts += v;
                            j += 1;
                        }
                        S::reduce_add(S::add(acc0, acc1)) + ts
                    };

                    let p_rec = p_recomb[m_p1];
                    let scale = (1.0f32 - p_rec) / sum;
                    let shift = p_rec / (n_states as f32);
                    let scale_v = S::splat(scale);
                    let shift_v = S::splat(shift);
                    let cur_row = &mut probs[m * val_stride..m * val_stride + n_states];

                    let state_sum = {
                        let bp = bwd.as_mut_ptr();
                        let cp = cur_row.as_mut_ptr();
                        let mut acc0 = S::zero();
                        let mut acc1 = S::zero();
                        let mut j = 0usize;
                        while j + step2 <= n_states {
                            let (bv0, bv1, pv0, pv1) = unsafe {
                                (
                                    S::load_ptr(bp, j),
                                    S::load_ptr(bp, j + S::LANES),
                                    S::load_ptr(cp, j),
                                    S::load_ptr(cp, j + S::LANES),
                                )
                            };
                            let nb0 = S::fmadd(scale_v, bv0, shift_v);
                            let nb1 = S::fmadd(scale_v, bv1, shift_v);
                            let post0 = S::mul(pv0, nb0);
                            let post1 = S::mul(pv1, nb1);
                            unsafe {
                                S::store_ptr(bp, j, nb0);
                                S::store_ptr(bp, j + S::LANES, nb1);
                                S::store_ptr(cp, j, post0);
                                S::store_ptr(cp, j + S::LANES, post1);
                            }
                            acc0 = S::add(acc0, post0);
                            acc1 = S::add(acc1, post1);
                            j += step2;
                        }
                        if j + S::LANES <= n_states {
                            let (bv0, pv0) = unsafe { (S::load_ptr(bp, j), S::load_ptr(cp, j)) };
                            let nb0 = S::fmadd(scale_v, bv0, shift_v);
                            let post0 = S::mul(pv0, nb0);
                            unsafe {
                                S::store_ptr(bp, j, nb0);
                                S::store_ptr(cp, j, post0);
                            }
                            acc0 = S::add(acc0, post0);
                            j += S::LANES;
                        }
                        let mut ts = 0.0f32;
                        while j < n_states {
                            let nb = scale.mul_add(bwd[j], shift);
                            bwd[j] = nb;
                            let post = cur_row[j] * nb;
                            cur_row[j] = post;
                            ts += post;
                            j += 1;
                        }
                        S::reduce_add(S::add(acc0, acc1)) + ts
                    };

                    let inv_sum = 1.0f32 / state_sum;
                    let inv_v = S::splat(inv_sum);
                    let cp = cur_row.as_mut_ptr();
                    let mut j = 0usize;
                    while j + step2 <= n_states {
                        let (pv0, pv1) =
                            unsafe { (S::load_ptr(cp, j), S::load_ptr(cp, j + S::LANES)) };
                        unsafe {
                            S::store_ptr(cp, j, S::mul(pv0, inv_v));
                            S::store_ptr(cp, j + S::LANES, S::mul(pv1, inv_v));
                        }
                        j += step2;
                    }
                    while j + S::LANES <= n_states {
                        let pv0 = unsafe { S::load_ptr(cp, j) };
                        unsafe { S::store_ptr(cp, j, S::mul(pv0, inv_v)) };
                        j += S::LANES;
                    }
                    while j < n_states {
                        cur_row[j] *= inv_sum;
                        j += 1;
                    }
                }
            }
        }
    };
}

instantiate_f32_simd!(impl_phase_hmm_isa);

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_bits(mm: &[u8]) -> Vec<u64> {
        let mut out = vec![0u64; mm.len().div_ceil(64)];
        for (j, &m) in mm.iter().enumerate() {
            if m != 0 {
                out[j >> 6] |= 1u64 << (j & 63);
            }
        }
        out
    }

    fn scalar_fwd_update(
        fwd: &mut [f32],
        fwd_sum: f32,
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch: &[u8],
        n_states: usize,
    ) -> f32 {
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / fwd_sum;
        let mut new_sum = 0.0f32;
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        for (f, &mm) in fwd[..n_states].iter_mut().zip(&mismatch[..n_states]) {
            let em = if mm == 0 { pm0 } else { pm1 };
            let val = em * (scale * (*f) + shift);
            *f = val;
            new_sum += val;
        }
        new_sum
    }

    fn scalar_bwd_update(
        bwd: &mut [f32],
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch: &[u8],
        n_states: usize,
    ) {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let mut sum = 0.0f32;
        for (b, &mm) in bwd[..n_states].iter_mut().zip(&mismatch[..n_states]) {
            let em = if mm == 0 { pm0 } else { pm1 };
            let val = (*b) * em;
            *b = val;
            sum += val;
        }
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / sum;
        for b in &mut bwd[..n_states] {
            *b = scale * (*b) + shift;
        }
    }

    fn scalar_dot4(f1: &[f32], f2: &[f32], b1: &[f32], b2: &[f32]) -> (f32, f32, f32, f32) {
        let mut p11 = 0.0f32;
        let mut p12 = 0.0f32;
        let mut p21 = 0.0f32;
        let mut p22 = 0.0f32;
        for k in 0..f1.len() {
            p11 += f1[k] * b1[k];
            p12 += f1[k] * b2[k];
            p21 += f2[k] * b1[k];
            p22 += f2[k] * b2[k];
        }
        (p11, p12, p21, p22)
    }

    #[test]
    fn simd_hmm_and_dot4_match_scalar_within_1e5() {
        for &n_states in &[
            1usize, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 280, 283, 1600,
        ] {
            let init: Vec<f32> = (0..n_states)
                .map(|i| (0.1 + ((i * 17 + 3) % 29) as f32 * 0.03) / (n_states as f32))
                .collect();
            let mm: Vec<u8> = (0..n_states)
                .map(|i| if (i * 13 + 5) % 7 == 0 { 1 } else { 0 })
                .collect();
            let mm_bits = pack_bits(&mm);
            let p_mismatch = [0.992f32, 0.008f32];
            let p_switch = 0.07f32;
            let fwd_sum: f32 = init.iter().sum();

            let mut fwd_simd = init.clone();
            let mut fwd_bits = init.clone();
            let mut fwd_wide = init.clone();
            let mut fwd_scal = init.clone();
            let sum_simd = fwd_update(&mut fwd_simd, fwd_sum, p_switch, &p_mismatch, &mm, n_states);
            let sum_bits =
                fwd_update_bits(&mut fwd_bits, fwd_sum, p_switch, &p_mismatch, &mm_bits, n_states);
            let sum_wide = unsafe {
                portable::fwd_update_bits(
                    &mut fwd_wide,
                    fwd_sum,
                    p_switch,
                    &p_mismatch,
                    &mm_bits,
                    n_states,
                )
            };
            let sum_scal = scalar_fwd_update(&mut fwd_scal, fwd_sum, p_switch, &p_mismatch, &mm, n_states);
            assert!((sum_simd - sum_scal).abs() < 1e-5, "n={n_states}");
            assert!((sum_bits - sum_scal).abs() < 1e-5, "n={n_states}");
            assert!((sum_wide - sum_scal).abs() < 1e-5, "n={n_states}");
            for i in 0..n_states {
                assert!((fwd_simd[i] - fwd_scal[i]).abs() < 1e-5);
                assert!((fwd_bits[i] - fwd_scal[i]).abs() < 1e-5);
                assert!((fwd_wide[i] - fwd_scal[i]).abs() < 1e-5);
            }

            let mut bwd_simd = init.clone();
            let mut bwd_bits = init.clone();
            let mut bwd_wide = init.clone();
            let mut bwd_scal = init.clone();
            bwd_update(&mut bwd_simd, p_switch, &p_mismatch, &mm, n_states);
            bwd_update_bits(&mut bwd_bits, p_switch, &p_mismatch, &mm_bits, n_states);
            unsafe {
                portable::bwd_update_bits(
                    &mut bwd_wide,
                    p_switch,
                    &p_mismatch,
                    &mm_bits,
                    n_states,
                );
            }
            scalar_bwd_update(&mut bwd_scal, p_switch, &p_mismatch, &mm, n_states);
            for i in 0..n_states {
                assert!((bwd_simd[i] - bwd_scal[i]).abs() < 1e-5);
                assert!((bwd_bits[i] - bwd_scal[i]).abs() < 1e-5);
                assert!((bwd_wide[i] - bwd_scal[i]).abs() < 1e-5);
            }

            let scale_f = 1.0f32 / (n_states as f32).max(1.0);
            let f1: Vec<f32> = (0..n_states)
                .map(|i| (((i % 17) as f32) * 0.013 + 0.05) * scale_f)
                .collect();
            let f2: Vec<f32> = (0..n_states)
                .map(|i| (((i % 11) as f32) * 0.021 + 0.04) * scale_f)
                .collect();
            let b1: Vec<f32> = (0..n_states)
                .map(|i| ((i % 7) as f32) * 0.031 + 0.02)
                .collect();
            let b2: Vec<f32> = (0..n_states)
                .map(|i| ((i % 13) as f32) * 0.017 + 0.03)
                .collect();
            let (s11, s12, s21, s22) = dot4(&f1, &f2, &b1, &b2);
            let (w11, w12, w21, w22) = unsafe { portable::dot4(&f1, &f2, &b1, &b2, n_states) };
            let (r11, r12, r21, r22) = scalar_dot4(&f1, &f2, &b1, &b2);
            assert!((s11 - r11).abs() < 1e-5, "n={n_states} p11: {s11} vs {r11}");
            assert!((s12 - r12).abs() < 1e-5, "n={n_states} p12: {s12} vs {r12}");
            assert!((s21 - r21).abs() < 1e-5, "n={n_states} p21: {s21} vs {r21}");
            assert!((s22 - r22).abs() < 1e-5, "n={n_states} p22: {s22} vs {r22}");
            assert!((w11 - r11).abs() < 1e-5);
            assert!((w12 - r12).abs() < 1e-5);
            assert!((w21 - r21).abs() < 1e-5);
            assert!((w22 - r22).abs() < 1e-5);

            // EM forward step test
            let shift = p_switch / (n_states as f32);
            let scale = (1.0f32 - p_switch) / fwd_sum;
            let no_switch_scale = ((1.0f32 - p_switch) + shift) / fwd_sum;
            let mut em_fwd_simd = init.clone();
            let mut em_fwd_wide = init.clone();
            let mut em_fwd_scal = init.clone();
            let (fs1, js1, ss1, ms1) = em_fwd_step_bits_with_isa(
                &mut em_fwd_simd,
                &b1,
                &mm_bits,
                n_states,
                shift,
                scale,
                no_switch_scale,
                &p_mismatch,
                has_avx512(),
            );
            let (fs2, js2, ss2, ms2) = unsafe {
                portable::em_fwd_step_bits(
                    &mut em_fwd_wide,
                    &b1,
                    &mm_bits,
                    n_states,
                    shift,
                    scale,
                    no_switch_scale,
                    &p_mismatch,
                )
            };
            let mut fs_ref = 0.0f32;
            let mut js_ref = 0.0f32;
            let mut ss_ref = 0.0f32;
            let mut ms_ref = 0.0f32;
            for k in 0..n_states {
                let em = if mm[k] == 0 { p_mismatch[0] } else { p_mismatch[1] };
                let fk = em_fwd_scal[k];
                let bk = b1[k];
                js_ref += bk * em * no_switch_scale * fk;
                let nf = em * (scale * fk + shift);
                em_fwd_scal[k] = nf;
                fs_ref += nf;
                let sp = nf * bk;
                ss_ref += sp;
                if mm[k] != 0 {
                    ms_ref += sp;
                }
            }
            assert!((fs1 - fs_ref).abs() < 1e-5 && (fs2 - fs_ref).abs() < 1e-5);
            assert!((js1 - js_ref).abs() < 1e-5 && (js2 - js_ref).abs() < 1e-5);
            assert!((ss1 - ss_ref).abs() < 1e-5 && (ss2 - ss_ref).abs() < 1e-5);
            assert!((ms1 - ms_ref).abs() < 1e-5 && (ms2 - ms_ref).abs() < 1e-5);
            for k in 0..n_states {
                assert!((em_fwd_simd[k] - em_fwd_scal[k]).abs() < 1e-5);
                assert!((em_fwd_wide[k] - em_fwd_scal[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn stage2_simd_bits_match_scalar_within_1e5() {
        let n_markers = 5usize;
        let p_recomb = [0.0f32, 0.03, 0.08, 0.02, 0.05];
        let p_mismatch = [0.99f32, 0.01f32];
        for &n_states in &[1usize, 7, 16, 63, 64, 65, 280, 1600] {
            let val_stride = n_states + 3;
            let bit_stride = n_states.div_ceil(64) + 1;
            let mut mm_bytes = vec![0u8; n_markers * val_stride];
            let mut mm_bits = vec![0u64; n_markers * bit_stride];
            for m in 0..n_markers {
                for j in 0..n_states {
                    let is_mm = (m * 31 + j * 13 + 7) % 9 == 0;
                    if is_mm {
                        mm_bytes[m * val_stride + j] = 1;
                        mm_bits[m * bit_stride + (j >> 6)] |= 1u64 << (j & 63);
                    }
                }
            }
            let mut probs_simd = vec![0.0f32; n_markers * val_stride];
            let mut probs_wide = vec![0.0f32; n_markers * val_stride];
            let mut probs_scal = vec![0.0f32; n_markers * val_stride];
            let mut bwd_simd = vec![0.0f32; n_states];
            let mut bwd_wide = vec![0.0f32; n_states];
            let mut bwd_scal = vec![0.0f32; n_states];

            stage2_run_fwd_bits(
                &mut probs_simd,
                &mm_bits,
                &p_recomb,
                &p_mismatch,
                n_markers,
                n_states,
                val_stride,
                bit_stride,
            );
            stage2_run_bwd_bits(
                &mut probs_simd,
                &mut bwd_simd,
                &mm_bits,
                &p_recomb,
                &p_mismatch,
                n_markers,
                n_states,
                val_stride,
                bit_stride,
            );

            unsafe {
                portable::stage2_run_fwd_bits(
                    &mut probs_wide,
                    &mm_bits,
                    &p_recomb,
                    &p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
                portable::stage2_run_bwd_bits(
                    &mut probs_wide,
                    &mut bwd_wide,
                    &mm_bits,
                    &p_recomb,
                    &p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
            }

            // Scalar reference
            let mut last_sum = 0.0f32;
            for j in 0..n_states {
                let v = if mm_bytes[j] == 0 { p_mismatch[0] } else { p_mismatch[1] };
                probs_scal[j] = v;
                last_sum += v;
            }
            for m in 1..n_markers {
                let p_rec = p_recomb[m];
                let shift = p_rec / (n_states as f32);
                let scale = (1.0f32 - p_rec) / last_sum;
                last_sum = 0.0f32;
                for j in 0..n_states {
                    let em = if mm_bytes[m * val_stride + j] == 0 {
                        p_mismatch[0]
                    } else {
                        p_mismatch[1]
                    };
                    let v = em * (scale * probs_scal[(m - 1) * val_stride + j] + shift);
                    probs_scal[m * val_stride + j] = v;
                    last_sum += v;
                }
            }
            bwd_scal.fill(1.0f32 / (n_states as f32));
            for m in (0..n_markers - 1).rev() {
                let m_p1 = m + 1;
                let mut sum = 0.0f32;
                for j in 0..n_states {
                    let em = if mm_bytes[m_p1 * val_stride + j] == 0 {
                        p_mismatch[0]
                    } else {
                        p_mismatch[1]
                    };
                    bwd_scal[j] *= em;
                    sum += bwd_scal[j];
                }
                let p_rec = p_recomb[m_p1];
                let scale = (1.0f32 - p_rec) / sum;
                let shift = p_rec / (n_states as f32);
                sum = 0.0f32;
                for j in 0..n_states {
                    bwd_scal[j] = scale * bwd_scal[j] + shift;
                    probs_scal[m * val_stride + j] *= bwd_scal[j];
                    sum += probs_scal[m * val_stride + j];
                }
                let inv_sum = 1.0f32 / sum;
                for j in 0..n_states {
                    probs_scal[m * val_stride + j] *= inv_sum;
                }
            }

            for m in 0..n_markers {
                for j in 0..n_states {
                    let idx = m * val_stride + j;
                    assert!(
                        (probs_simd[idx] - probs_scal[idx]).abs() < 1e-5,
                        "n={n_states} m={m} j={j} simd={} scal={}",
                        probs_simd[idx],
                        probs_scal[idx]
                    );
                    assert!((probs_wide[idx] - probs_scal[idx]).abs() < 1e-5);
                }
            }
            for j in 0..n_states {
                assert!((bwd_simd[j] - bwd_scal[j]).abs() < 1e-5);
                assert!((bwd_wide[j] - bwd_scal[j]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn lazy_bwd_and_fused_3chain_match_reference_within_1e5() {
        let use_avx512 = has_avx512();
        let p_mismatch = [0.996f32, 0.004f32];
        for &n_states in &[1usize, 7, 16, 31, 64, 93, 280] {
            let n_words = n_states.div_ceil(64);
            let mut mm0 = vec![0u64; n_words];
            let mut mm1 = vec![0u64; n_words];
            let mut mm2 = vec![0u64; n_words];

            let init = 1.0f32 / (n_states as f32);
            let mut bwd_ref = vec![init; n_states];
            let mut bwd_lazy = vec![init; n_states];
            let (mut scale_1, mut shift_1) = (1.0f32, 0.0f32);

            let mut bwd_3ref = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut bwd_3fused = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut scales_3 = [1.0f32; 3];
            let mut shifts_3 = [0.0f32; 3];

            let mut fwd_3ref = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut fwd_3fused = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut fsums_ref = [1.0f32; 3];
            let mut fsums_fused = [1.0f32; 3];

            let mut bwd_wide_ref = vec![init; n_states];
            let mut bwd_wide_lazy = vec![init; n_states];
            let (mut w_sc, mut w_sh) = (1.0f32, 0.0f32);
            let mut bwd_w3 = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut w_sc3 = [1.0f32; 3];
            let mut w_sh3 = [0.0f32; 3];
            let mut fwd_w3 = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
            let mut w_fs3 = [1.0f32; 3];

            for step in 0..20usize {
                for j in 0..n_states {
                    let w = j >> 6;
                    let b = j & 63;
                    if (j * 7 + step * 13) % 5 == 0 {
                        mm0[w] |= 1u64 << b;
                    } else {
                        mm0[w] &= !(1u64 << b);
                    }
                    if (j * 11 + step * 17 + 1) % 6 == 0 {
                        mm1[w] |= 1u64 << b;
                    } else {
                        mm1[w] &= !(1u64 << b);
                    }
                    if (j * 19 + step * 3 + 2) % 7 == 0 {
                        mm2[w] |= 1u64 << b;
                    } else {
                        mm2[w] &= !(1u64 << b);
                    }
                }
                let p_switch = 0.02f32 + ((step % 5) as f32) * 0.015f32;
                let chains_eq = step % 3 == 0;
                let (r_m1, r_m2) = if chains_eq { (&mm0[..], &mm0[..]) } else { (&mm1[..], &mm2[..]) };
                let mm12 = if chains_eq { None } else { Some((&mm1[..], &mm2[..])) };

                bwd_update_bits_with_isa(&mut bwd_ref, p_switch, &p_mismatch, &mm0, n_states, use_avx512);
                bwd_lazy_update_bits_with_isa(
                    &mut bwd_lazy,
                    &mut scale_1,
                    &mut shift_1,
                    p_switch,
                    &p_mismatch,
                    &mm0,
                    n_states,
                    use_avx512,
                );

                bwd_update_bits_with_isa(&mut bwd_3ref[0], p_switch, &p_mismatch, &mm0, n_states, use_avx512);
                bwd_update_bits_with_isa(&mut bwd_3ref[1], p_switch, &p_mismatch, r_m1, n_states, use_avx512);
                bwd_update_bits_with_isa(&mut bwd_3ref[2], p_switch, &p_mismatch, r_m2, n_states, use_avx512);
                bwd_lazy_update_3chains_bits_with_isa(
                    &mut bwd_3fused,
                    &mut scales_3,
                    &mut shifts_3,
                    p_switch,
                    &p_mismatch,
                    &mm0,
                    mm12,
                    n_states,
                    use_avx512,
                );

                fsums_ref[0] = fwd_update_bits_with_isa(
                    &mut fwd_3ref[0],
                    fsums_ref[0],
                    p_switch,
                    &p_mismatch,
                    &mm0,
                    n_states,
                    use_avx512,
                );
                fsums_ref[1] = fwd_update_bits_with_isa(
                    &mut fwd_3ref[1],
                    fsums_ref[1],
                    p_switch,
                    &p_mismatch,
                    r_m1,
                    n_states,
                    use_avx512,
                );
                fsums_ref[2] = fwd_update_bits_with_isa(
                    &mut fwd_3ref[2],
                    fsums_ref[2],
                    p_switch,
                    &p_mismatch,
                    r_m2,
                    n_states,
                    use_avx512,
                );
                fwd_update_3chains_bits_with_isa(
                    &mut fwd_3fused,
                    &mut fsums_fused,
                    p_switch,
                    &p_mismatch,
                    &mm0,
                    mm12,
                    n_states,
                    use_avx512,
                );

                // Also test portable wide kernels directly across all platforms.
                unsafe {
                    portable::bwd_update_bits(&mut bwd_wide_ref, p_switch, &p_mismatch, &mm0, n_states);
                    let ws1 = portable::bwd_lazy_update_bits(
                        &mut bwd_wide_lazy,
                        w_sc,
                        w_sh,
                        &p_mismatch,
                        &mm0,
                        n_states,
                    );
                    w_sh = p_switch / (n_states as f32);
                    w_sc = (1.0f32 - p_switch) / ws1;
                    let [bw0, bw1, bw2] = &mut bwd_w3;
                    let ws3 = portable::bwd_lazy_update_3chains(
                        bw0,
                        bw1,
                        bw2,
                        w_sc3,
                        w_sh3,
                        &p_mismatch,
                        &mm0,
                        mm12,
                        n_states,
                    );
                    for k in 0..3 {
                        w_sh3[k] = p_switch / (n_states as f32);
                        w_sc3[k] = (1.0f32 - p_switch) / ws3[k];
                    }
                    let sh_f = p_switch / (n_states as f32);
                    let sc_f = [
                        (1.0f32 - p_switch) / w_fs3[0],
                        (1.0f32 - p_switch) / w_fs3[1],
                        (1.0f32 - p_switch) / w_fs3[2],
                    ];
                    let [fw0, fw1, fw2] = &mut fwd_w3;
                    w_fs3 = portable::fwd_update_3chains(
                        fw0,
                        fw1,
                        fw2,
                        sc_f,
                        sh_f,
                        &p_mismatch,
                        &mm0,
                        mm12,
                        n_states,
                    );
                }
            }

            let mut mat_1 = vec![0.0f32; n_states];
            materialize_bwd_lazy_with_isa(&bwd_lazy, scale_1, shift_1, &mut mat_1, n_states, use_avx512);
            let mut mat_w = vec![0.0f32; n_states];
            unsafe {
                portable::materialize_bwd_lazy(&bwd_wide_lazy, w_sc, w_sh, &mut mat_w, n_states);
            }

            let mut mat_3 = [vec![0.0f32; n_states], vec![0.0f32; n_states], vec![0.0f32; n_states]];
            for k in 0..3 {
                materialize_bwd_lazy_with_isa(
                    &bwd_3fused[k],
                    scales_3[k],
                    shifts_3[k],
                    &mut mat_3[k],
                    n_states,
                    use_avx512,
                );
            }
            let mut mat_w3 = vec![0.0f32; n_states];
            unsafe {
                portable::materialize_bwd_lazy(
                    &bwd_w3[0],
                    w_sc3[0],
                    w_sh3[0],
                    &mut mat_w3,
                    n_states,
                );
            }

            for j in 0..n_states {
                assert!((mat_1[j] - bwd_ref[j]).abs() < 1e-5, "n={n_states} mat_1[{j}]");
                assert!((mat_w[j] - bwd_wide_ref[j]).abs() < 1e-5, "n={n_states} mat_w[{j}]");
                assert!((mat_w3[j] - bwd_wide_ref[j]).abs() < 1e-5, "n={n_states} mat_w3[{j}]");
                for k in 0..3 {
                    assert!(
                        (mat_3[k][j] - bwd_3ref[k][j]).abs() < 1e-5,
                        "n={n_states} chain={k} bwd[{j}]"
                    );
                    assert!(
                        (fwd_3fused[k][j] - fwd_3ref[k][j]).abs() < 1e-5,
                        "n={n_states} chain={k} fwd[{j}]"
                    );
                    let fdiff = (fwd_w3[k][j] - fwd_3ref[k][j]).abs();
                    assert!(fdiff < 1e-4, "n={n_states} chain={k} wide fwd[{j}] diff={fdiff}");
                }
            }
        }
    }
}
