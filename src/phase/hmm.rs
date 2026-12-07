//! Forward and backward haploid Li & Stephens HMM update kernels,
//! matching `beagle5/phase/HmmUpdater.java`, with multi-ISA hardware SIMD
//! (`x86_64` runtime AVX-512 + AVX2+FMA baseline, `aarch64` NEON, and portable `wide::f32x8`).

use wide::{f32x8, u32x8};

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

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
            return unsafe {
                x86::fwd_update_bits_avx512(fwd, fwd_sum, p_switch, p_mismatch, mismatch_bits, n_states)
            };
        }
        // SAFETY: x86-64-v3 baseline (avx2+fma) or runtime check; wait: check avx2+fma safely.
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe {
                x86::fwd_update_bits_avx2(fwd, fwd_sum, p_switch, p_mismatch, mismatch_bits, n_states)
            };
        }
        return portable::fwd_update_bits_wide(
            fwd,
            fwd_sum,
            p_switch,
            p_mismatch,
            mismatch_bits,
            n_states,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx512;
        // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
        unsafe {
            neon::fwd_update_bits_neon(fwd, fwd_sum, p_switch, p_mismatch, mismatch_bits, n_states)
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = use_avx512;
        portable::fwd_update_bits_wide(
            fwd,
            fwd_sum,
            p_switch,
            p_mismatch,
            mismatch_bits,
            n_states,
        )
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
            unsafe {
                x86::bwd_update_bits_avx512(bwd, p_switch, p_mismatch, mismatch_bits, n_states);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and slice bounds verified above.
            unsafe {
                x86::bwd_update_bits_avx2(bwd, p_switch, p_mismatch, mismatch_bits, n_states);
            }
            return;
        }
        portable::bwd_update_bits_wide(bwd, p_switch, p_mismatch, mismatch_bits, n_states);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx512;
        // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
        unsafe {
            neon::bwd_update_bits_neon(bwd, p_switch, p_mismatch, mismatch_bits, n_states);
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = use_avx512;
        portable::bwd_update_bits_wide(bwd, p_switch, p_mismatch, mismatch_bits, n_states);
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
            unsafe {
                x86::materialize_bwd_lazy_avx512(raw, scale, shift, dst, n_states);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and slice bounds verified above.
            unsafe {
                x86::materialize_bwd_lazy_avx2(raw, scale, shift, dst, n_states);
            }
            return;
        }
        portable::materialize_bwd_lazy_wide(raw, scale, shift, dst, n_states);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx512;
        // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
        unsafe {
            neon::materialize_bwd_lazy_neon(raw, scale, shift, dst, n_states);
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = use_avx512;
        portable::materialize_bwd_lazy_wide(raw, scale, shift, dst, n_states);
    }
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

    let sum = {
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx512 {
                // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
                unsafe {
                    x86::bwd_lazy_update_bits_avx512(
                        raw,
                        cur_scale,
                        cur_shift,
                        p_mismatch,
                        mismatch_bits,
                        n_states,
                    )
                }
            } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: CPU feature avx2+fma checked and slice bounds verified above.
                unsafe {
                    x86::bwd_lazy_update_bits_avx2(
                        raw,
                        cur_scale,
                        cur_shift,
                        p_mismatch,
                        mismatch_bits,
                        n_states,
                    )
                }
            } else {
                portable::bwd_lazy_update_bits_wide(
                    raw,
                    cur_scale,
                    cur_shift,
                    p_mismatch,
                    mismatch_bits,
                    n_states,
                )
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx512;
            // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
            unsafe {
                neon::bwd_lazy_update_bits_neon(
                    raw,
                    cur_scale,
                    cur_shift,
                    p_mismatch,
                    mismatch_bits,
                    n_states,
                )
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = use_avx512;
            portable::bwd_lazy_update_bits_wide(
                raw,
                cur_scale,
                cur_shift,
                p_mismatch,
                mismatch_bits,
                n_states,
            )
        }
    };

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

    let sums = {
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx512 {
                // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
                unsafe {
                    x86::bwd_lazy_update_3chains_avx512(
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
                }
            } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: CPU feature avx2+fma checked and slice bounds verified above.
                unsafe {
                    x86::bwd_lazy_update_3chains_avx2(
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
                }
            } else {
                portable::bwd_lazy_update_3chains_wide(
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
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx512;
            // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
            unsafe {
                neon::bwd_lazy_update_3chains_neon(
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
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = use_avx512;
            portable::bwd_lazy_update_3chains_wide(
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
        }
    };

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

    *fwd_sums = {
        #[cfg(target_arch = "x86_64")]
        {
            if use_avx512 {
                // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds verified above.
                unsafe {
                    x86::fwd_update_3chains_avx512(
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
                }
            } else if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: CPU feature avx2+fma checked and slice bounds verified above.
                unsafe {
                    x86::fwd_update_3chains_avx2(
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
                }
            } else {
                portable::fwd_update_3chains_wide(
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
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx512;
            // SAFETY: NEON is mandatory on aarch64 and slice bounds verified above.
            unsafe {
                neon::fwd_update_3chains_neon(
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
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = use_avx512;
            portable::fwd_update_3chains_wide(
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
        }
    };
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

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            // SAFETY: CPU feature avx512f+bw+vl checked and n <= min slice length.
            return unsafe { x86::dot4_avx512(f1, f2, b1, b2, n) };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and n <= min slice length.
            return unsafe { x86::dot4_avx2(f1, f2, b1, b2, n) };
        }
        return portable::dot4_wide(f1, f2, b1, b2, n);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx512;
        // SAFETY: NEON is mandatory on aarch64 and n <= min slice length.
        unsafe { neon::dot4_neon(f1, f2, b1, b2, n) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = use_avx512;
        portable::dot4_wide(f1, f2, b1, b2, n)
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            // SAFETY: CPU feature avx512f+bw+vl checked and bounds verified above.
            return unsafe {
                x86::em_fwd_step_bits_avx512(
                    fwd,
                    bwd_m,
                    mismatch_bits,
                    n_states,
                    shift,
                    scale,
                    no_switch_scale,
                    p_mismatch,
                )
            };
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and bounds verified above.
            return unsafe {
                x86::em_fwd_step_bits_avx2(
                    fwd,
                    bwd_m,
                    mismatch_bits,
                    n_states,
                    shift,
                    scale,
                    no_switch_scale,
                    p_mismatch,
                )
            };
        }
        return portable::em_fwd_step_bits_wide(
            fwd,
            bwd_m,
            mismatch_bits,
            n_states,
            shift,
            scale,
            no_switch_scale,
            p_mismatch,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx512;
        // SAFETY: NEON is mandatory on aarch64 and bounds verified above.
        unsafe {
            neon::em_fwd_step_bits_neon(
                fwd,
                bwd_m,
                mismatch_bits,
                n_states,
                shift,
                scale,
                no_switch_scale,
                p_mismatch,
            )
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = use_avx512;
        portable::em_fwd_step_bits_wide(
            fwd,
            bwd_m,
            mismatch_bits,
            n_states,
            shift,
            scale,
            no_switch_scale,
            p_mismatch,
        )
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: CPU feature avx512f+bw+vl checked and bounds verified above.
            unsafe {
                x86::stage2_run_fwd_bits_avx512(
                    probs,
                    mismatch_bits,
                    p_recomb,
                    p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and bounds verified above.
            unsafe {
                x86::stage2_run_fwd_bits_avx2(
                    probs,
                    mismatch_bits,
                    p_recomb,
                    p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
            }
            return;
        }
        portable::stage2_run_fwd_bits_wide(
            probs,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and bounds verified above.
        unsafe {
            neon::stage2_run_fwd_bits_neon(
                probs,
                mismatch_bits,
                p_recomb,
                p_mismatch,
                n_markers,
                n_states,
                val_stride,
                bit_stride,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        portable::stage2_run_fwd_bits_wide(
            probs,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        );
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: CPU feature avx512f+bw+vl checked and bounds verified above.
            unsafe {
                x86::stage2_run_bwd_bits_avx512(
                    probs,
                    bwd,
                    mismatch_bits,
                    p_recomb,
                    p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and bounds verified above.
            unsafe {
                x86::stage2_run_bwd_bits_avx2(
                    probs,
                    bwd,
                    mismatch_bits,
                    p_recomb,
                    p_mismatch,
                    n_markers,
                    n_states,
                    val_stride,
                    bit_stride,
                );
            }
            return;
        }
        portable::stage2_run_bwd_bits_wide(
            probs,
            bwd,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and bounds verified above.
        unsafe {
            neon::stage2_run_bwd_bits_neon(
                probs,
                bwd,
                mismatch_bits,
                p_recomb,
                p_mismatch,
                n_markers,
                n_states,
                val_stride,
                bit_stride,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        portable::stage2_run_bwd_bits_wide(
            probs,
            bwd,
            mismatch_bits,
            p_recomb,
            p_mismatch,
            n_markers,
            n_states,
            val_stride,
            bit_stride,
        );
    }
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

#[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64"), test))]
mod portable {
    use super::bit_at;
    use wide::{f32x8, u32x8};

    #[inline(always)]
    fn mask_from_byte(byte: u32) -> u32x8 {
        (u32x8::splat(byte) & u32x8::new([1, 2, 4, 8, 16, 32, 64, 128])).simd_eq(u32x8::ZERO)
    }

    pub fn fwd_update_bits_wide(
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

        let shift_v = f32x8::splat(shift);
        let scale_v = f32x8::splat(scale);
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);

        let (fwd_chunks, fwd_tail) = fwd[..n_states].as_chunks_mut::<8>();
        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;

        let mut idx = 0usize;
        while idx + 1 < fwd_chunks.len() {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1 = ((mismatch_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let em1 = mask_from_byte(b1).select(pm0_v, pm1_v);
            let f0 = f32x8::new(fwd_chunks[idx]);
            let f1 = f32x8::new(fwd_chunks[idx + 1]);
            let v0 = em0 * scale_v.mul_add(f0, shift_v);
            let v1 = em1 * scale_v.mul_add(f1, shift_v);
            fwd_chunks[idx] = v0.to_array();
            fwd_chunks[idx + 1] = v1.to_array();
            acc0 += v0;
            acc1 += v1;
            idx += 2;
        }
        if idx < fwd_chunks.len() {
            let j0 = idx * 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let f0 = f32x8::new(fwd_chunks[idx]);
            let v0 = em0 * scale_v.mul_add(f0, shift_v);
            fwd_chunks[idx] = v0.to_array();
            acc0 += v0;
        }

        let tail_base = fwd_chunks.len() * 8;
        let mut tail_sum = 0.0f32;
        for (off, f) in fwd_tail.iter_mut().enumerate() {
            let em = if bit_at(mismatch_bits, tail_base + off) == 0 {
                pm0
            } else {
                pm1
            };
            let val = em * scale.mul_add(*f, shift);
            *f = val;
            tail_sum += val;
        }

        (acc0 + acc1).reduce_add() + tail_sum
    }

    pub fn bwd_update_bits_wide(
        bwd: &mut [f32],
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);

        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;

        let (bwd_chunks, bwd_tail) = bwd[..n_states].as_chunks_mut::<8>();
        let mut idx = 0usize;
        while idx + 1 < bwd_chunks.len() {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1 = ((mismatch_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let em1 = mask_from_byte(b1).select(pm0_v, pm1_v);
            let v0 = f32x8::new(bwd_chunks[idx]) * em0;
            let v1 = f32x8::new(bwd_chunks[idx + 1]) * em1;
            bwd_chunks[idx] = v0.to_array();
            bwd_chunks[idx + 1] = v1.to_array();
            acc0 += v0;
            acc1 += v1;
            idx += 2;
        }
        if idx < bwd_chunks.len() {
            let j0 = idx * 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let v0 = f32x8::new(bwd_chunks[idx]) * em0;
            bwd_chunks[idx] = v0.to_array();
            acc0 += v0;
        }

        let tail_base = bwd_chunks.len() * 8;
        let mut tail_sum = 0.0f32;
        for (off, b) in bwd_tail.iter_mut().enumerate() {
            let em = if bit_at(mismatch_bits, tail_base + off) == 0 {
                pm0
            } else {
                pm1
            };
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

    pub fn dot4_wide(
        f1: &[f32],
        f2: &[f32],
        b1: &[f32],
        b2: &[f32],
        n: usize,
    ) -> (f32, f32, f32, f32) {
        let mut acc11 = f32x8::ZERO;
        let mut acc12 = f32x8::ZERO;
        let mut acc21 = f32x8::ZERO;
        let mut acc22 = f32x8::ZERO;

        let (f1_chunks, f1_tail) = f1[..n].as_chunks::<8>();
        let (f2_chunks, f2_tail) = f2[..n].as_chunks::<8>();
        let (b1_chunks, b1_tail) = b1[..n].as_chunks::<8>();
        let (b2_chunks, b2_tail) = b2[..n].as_chunks::<8>();

        for (((&c_f1, &c_f2), &c_b1), &c_b2) in f1_chunks
            .iter()
            .zip(f2_chunks.iter())
            .zip(b1_chunks.iter())
            .zip(b2_chunks.iter())
        {
            let vf1 = f32x8::new(c_f1);
            let vf2 = f32x8::new(c_f2);
            let vb1 = f32x8::new(c_b1);
            let vb2 = f32x8::new(c_b2);
            acc11 = vf1.mul_add(vb1, acc11);
            acc12 = vf1.mul_add(vb2, acc12);
            acc21 = vf2.mul_add(vb1, acc21);
            acc22 = vf2.mul_add(vb2, acc22);
        }

        let mut p11 = acc11.reduce_add();
        let mut p12 = acc12.reduce_add();
        let mut p21 = acc21.reduce_add();
        let mut p22 = acc22.reduce_add();

        for i in 0..f1_tail.len() {
            let vf1 = f1_tail[i];
            let vf2 = f2_tail[i];
            let vb1 = b1_tail[i];
            let vb2 = b2_tail[i];
            p11 = vf1.mul_add(vb1, p11);
            p12 = vf1.mul_add(vb2, p12);
            p21 = vf2.mul_add(vb1, p21);
            p22 = vf2.mul_add(vb2, p22);
        }

        (p11, p12, p21, p22)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn em_fwd_step_bits_wide(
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
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);
        let shift_v = f32x8::splat(shift);
        let scale_v = f32x8::splat(scale);

        let mut fwd_acc = f32x8::ZERO;
        let mut joint_acc = f32x8::ZERO;
        let mut state_acc = f32x8::ZERO;
        let mut mm_acc = f32x8::ZERO;

        let (fwd_chunks, fwd_tail) = fwd[..n_states].as_chunks_mut::<8>();
        let (bwd_chunks, bwd_tail) = bwd_m[..n_states].as_chunks::<8>();

        for (idx, (fc, &bc)) in fwd_chunks.iter_mut().zip(bwd_chunks.iter()).enumerate() {
            let j0 = idx * 8;
            let byte = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let is_zero = mask_from_byte(byte);
            let em = is_zero.select(pm0_v, pm1_v);
            let fk = f32x8::new(*fc);
            let bk = f32x8::new(bc);
            joint_acc = (fk * bk).mul_add(em, joint_acc);
            let new_fk = em * scale_v.mul_add(fk, shift_v);
            *fc = new_fk.to_array();
            fwd_acc += new_fk;
            let sp = new_fk * bk;
            state_acc += sp;
            mm_acc += is_zero.select(f32x8::ZERO, sp);
        }

        let tail_base = fwd_chunks.len() * 8;
        let mut fwd_tail_sum = 0.0f32;
        let mut joint_tail_sum = 0.0f32;
        let mut state_tail_sum = 0.0f32;
        let mut mm_tail_sum = 0.0f32;
        for (off, (f, &bk)) in fwd_tail.iter_mut().zip(bwd_tail.iter()).enumerate() {
            let mm = bit_at(mismatch_bits, tail_base + off);
            let em = if mm == 0 { pm0 } else { pm1 };
            let fk = *f;
            joint_tail_sum += fk * bk * em;
            let new_fk = em * scale.mul_add(fk, shift);
            *f = new_fk;
            fwd_tail_sum += new_fk;
            let sp = new_fk * bk;
            state_tail_sum += sp;
            if mm != 0 {
                mm_tail_sum += sp;
            }
        }

        let fwd_sum = fwd_acc.reduce_add() + fwd_tail_sum;
        let joint_state_sum = (joint_acc.reduce_add() + joint_tail_sum) * no_switch_scale;
        let state_sum = state_acc.reduce_add() + state_tail_sum;
        let mismatch_sum = mm_acc.reduce_add() + mm_tail_sum;
        (fwd_sum, joint_state_sum, state_sum, mismatch_sum)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage2_run_fwd_bits_wide(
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
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);

        let mut last_sum = {
            let row0 = &mut probs[..n_states];
            let bits0 = &mismatch_bits[..bit_stride];
            let (chunks, tail) = row0.as_chunks_mut::<8>();
            let mut acc = f32x8::ZERO;
            for (idx, c) in chunks.iter_mut().enumerate() {
                let j0 = idx * 8;
                let b = ((bits0[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
                let em = mask_from_byte(b).select(pm0_v, pm1_v);
                *c = em.to_array();
                acc += em;
            }
            let tail_base = chunks.len() * 8;
            let mut ts = 0.0f32;
            for (off, slot) in tail.iter_mut().enumerate() {
                let v = if bit_at(bits0, tail_base + off) == 0 {
                    pm0
                } else {
                    pm1
                };
                *slot = v;
                ts += v;
            }
            acc.reduce_add() + ts
        };

        for m in 1..n_markers {
            let p_rec = p_recomb[m];
            let shift = p_rec / (n_states as f32);
            let scale = (1.0f32 - p_rec) / last_sum;
            let shift_v = f32x8::splat(shift);
            let scale_v = f32x8::splat(scale);
            let (prev_all, cur_all) = probs.split_at_mut(m * val_stride);
            let prev_row = &prev_all[(m - 1) * val_stride..(m - 1) * val_stride + n_states];
            let cur_row = &mut cur_all[..n_states];
            let bits_m = &mismatch_bits[m * bit_stride..(m + 1) * bit_stride];

            let (cur_chunks, cur_tail) = cur_row.as_chunks_mut::<8>();
            let (prev_chunks, prev_tail) = prev_row.as_chunks::<8>();
            let mut acc = f32x8::ZERO;
            for (idx, (cc, &pc)) in cur_chunks.iter_mut().zip(prev_chunks.iter()).enumerate() {
                let j0 = idx * 8;
                let b = ((bits_m[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
                let em = mask_from_byte(b).select(pm0_v, pm1_v);
                let v = em * scale_v.mul_add(f32x8::new(pc), shift_v);
                *cc = v.to_array();
                acc += v;
            }
            let tail_base = cur_chunks.len() * 8;
            let mut ts = 0.0f32;
            for (off, (c, &p)) in cur_tail.iter_mut().zip(prev_tail.iter()).enumerate() {
                let em = if bit_at(bits_m, tail_base + off) == 0 {
                    pm0
                } else {
                    pm1
                };
                let v = em * scale.mul_add(p, shift);
                *c = v;
                ts += v;
            }
            last_sum = acc.reduce_add() + ts;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stage2_run_bwd_bits_wide(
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
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);
        let incl_end = n_markers - 1;
        bwd[..n_states].fill(1.0f32 / (n_states as f32));

        for m in (0..incl_end).rev() {
            let m_p1 = m + 1;
            let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];
            let (bwd_chunks, bwd_tail) = bwd[..n_states].as_chunks_mut::<8>();
            let mut bwd_acc = f32x8::ZERO;
            for (idx, bc) in bwd_chunks.iter_mut().enumerate() {
                let j0 = idx * 8;
                let b = ((bits_p1[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
                let em = mask_from_byte(b).select(pm0_v, pm1_v);
                let v = f32x8::new(*bc) * em;
                *bc = v.to_array();
                bwd_acc += v;
            }
            let tail_base = bwd_chunks.len() * 8;
            let mut bwd_ts = 0.0f32;
            for (off, b) in bwd_tail.iter_mut().enumerate() {
                let em = if bit_at(bits_p1, tail_base + off) == 0 {
                    pm0
                } else {
                    pm1
                };
                let v = (*b) * em;
                *b = v;
                bwd_ts += v;
            }
            let sum = bwd_acc.reduce_add() + bwd_ts;

            let p_rec = p_recomb[m_p1];
            let scale = (1.0f32 - p_rec) / sum;
            let shift = p_rec / (n_states as f32);
            let scale_v = f32x8::splat(scale);
            let shift_v = f32x8::splat(shift);
            let cur_row = &mut probs[m * val_stride..m * val_stride + n_states];
            let (bwd_chunks2, bwd_tail2) = bwd[..n_states].as_chunks_mut::<8>();
            let (prob_chunks, prob_tail) = cur_row.as_chunks_mut::<8>();
            let mut state_acc = f32x8::ZERO;
            for (bc, pc) in bwd_chunks2.iter_mut().zip(prob_chunks.iter_mut()) {
                let b = scale_v.mul_add(f32x8::new(*bc), shift_v);
                *bc = b.to_array();
                let post = f32x8::new(*pc) * b;
                *pc = post.to_array();
                state_acc += post;
            }
            let mut state_ts = 0.0f32;
            for (b, p) in bwd_tail2.iter_mut().zip(prob_tail.iter_mut()) {
                let nb = scale.mul_add(*b, shift);
                *b = nb;
                let post = (*p) * nb;
                *p = post;
                state_ts += post;
            }
            let inv_sum = 1.0f32 / (state_acc.reduce_add() + state_ts);
            let inv_v = f32x8::splat(inv_sum);
            let (prob_chunks2, prob_tail2) = cur_row.as_chunks_mut::<8>();
            for pc in prob_chunks2 {
                *pc = (f32x8::new(*pc) * inv_v).to_array();
            }
            for p in prob_tail2 {
                *p *= inv_sum;
            }
        }
    }

    pub fn materialize_bwd_lazy_wide(
        raw: &[f32],
        scale: f32,
        shift: f32,
        dst: &mut [f32],
        n_states: usize,
    ) {
        let scale_v = f32x8::splat(scale);
        let shift_v = f32x8::splat(shift);
        let (raw_chunks, raw_tail) = raw[..n_states].as_chunks::<8>();
        let (dst_chunks, dst_tail) = dst[..n_states].as_chunks_mut::<8>();
        for (dc, &rc) in dst_chunks.iter_mut().zip(raw_chunks.iter()) {
            *dc = scale_v.mul_add(f32x8::new(rc), shift_v).to_array();
        }
        for (d, &r) in dst_tail.iter_mut().zip(raw_tail.iter()) {
            *d = scale.mul_add(r, shift);
        }
    }

    pub fn bwd_lazy_update_bits_wide(
        raw: &mut [f32],
        scale: f32,
        shift: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) -> f32 {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);
        let scale_v = f32x8::splat(scale);
        let shift_v = f32x8::splat(shift);
        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;

        let (chunks, tail) = raw[..n_states].as_chunks_mut::<8>();
        let mut idx = 0usize;
        while idx + 1 < chunks.len() {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1 = ((mismatch_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let em1 = mask_from_byte(b1).select(pm0_v, pm1_v);
            let v0 = scale_v.mul_add(f32x8::new(chunks[idx]), shift_v) * em0;
            let v1 = scale_v.mul_add(f32x8::new(chunks[idx + 1]), shift_v) * em1;
            chunks[idx] = v0.to_array();
            chunks[idx + 1] = v1.to_array();
            acc0 += v0;
            acc1 += v1;
            idx += 2;
        }
        if idx < chunks.len() {
            let j0 = idx * 8;
            let b0 = ((mismatch_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = mask_from_byte(b0).select(pm0_v, pm1_v);
            let v0 = scale_v.mul_add(f32x8::new(chunks[idx]), shift_v) * em0;
            chunks[idx] = v0.to_array();
            acc0 += v0;
        }
        let tail_base = chunks.len() * 8;
        let mut tail_sum = 0.0f32;
        for (off, r) in tail.iter_mut().enumerate() {
            let em = if bit_at(mismatch_bits, tail_base + off) == 0 {
                pm0
            } else {
                pm1
            };
            let v = scale.mul_add(*r, shift) * em;
            *r = v;
            tail_sum += v;
        }
        (acc0 + acc1).reduce_add() + tail_sum
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bwd_lazy_update_3chains_wide(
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
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);
        let sc0 = f32x8::splat(scales[0]);
        let sc1 = f32x8::splat(scales[1]);
        let sc2 = f32x8::splat(scales[2]);
        let sh0 = f32x8::splat(shifts[0]);
        let sh1 = f32x8::splat(shifts[1]);
        let sh2 = f32x8::splat(shifts[2]);
        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;
        let mut acc2 = f32x8::ZERO;

        let (c0, t0) = b0[..n_states].as_chunks_mut::<8>();
        let (c1, t1) = b1[..n_states].as_chunks_mut::<8>();
        let (c2, t2) = b2[..n_states].as_chunks_mut::<8>();

        if let Some((mm1, mm2)) = mm12 {
            for (idx, ((x0, x1), x2)) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).enumerate() {
                let j = idx * 8;
                let em0 = mask_from_byte(((mm0[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let em1 = mask_from_byte(((mm1[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let em2 = mask_from_byte(((mm2[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let v0 = sc0.mul_add(f32x8::new(*x0), sh0) * em0;
                let v1 = sc1.mul_add(f32x8::new(*x1), sh1) * em1;
                let v2 = sc2.mul_add(f32x8::new(*x2), sh2) * em2;
                *x0 = v0.to_array();
                *x1 = v1.to_array();
                *x2 = v2.to_array();
                acc0 += v0;
                acc1 += v1;
                acc2 += v2;
            }
            let tail_base = c0.len() * 8;
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            for (off, ((r0, r1), r2)) in t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut()).enumerate() {
                let j = tail_base + off;
                let v0 = scales[0].mul_add(*r0, shifts[0]) * if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                let v1 = scales[1].mul_add(*r1, shifts[1]) * if bit_at(mm1, j) == 0 { pm0 } else { pm1 };
                let v2 = scales[2].mul_add(*r2, shifts[2]) * if bit_at(mm2, j) == 0 { pm0 } else { pm1 };
                *r0 = v0;
                *r1 = v1;
                *r2 = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
            }
            return [
                acc0.reduce_add() + ts0,
                acc1.reduce_add() + ts1,
                acc2.reduce_add() + ts2,
            ];
        }

        for (idx, ((x0, x1), x2)) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).enumerate() {
            let j = idx * 8;
            let em = mask_from_byte(((mm0[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
            let v0 = sc0.mul_add(f32x8::new(*x0), sh0) * em;
            let v1 = sc1.mul_add(f32x8::new(*x1), sh1) * em;
            let v2 = sc2.mul_add(f32x8::new(*x2), sh2) * em;
            *x0 = v0.to_array();
            *x1 = v1.to_array();
            *x2 = v2.to_array();
            acc0 += v0;
            acc1 += v1;
            acc2 += v2;
        }
        let tail_base = c0.len() * 8;
        let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
        for (off, ((r0, r1), r2)) in t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut()).enumerate() {
            let em = if bit_at(mm0, tail_base + off) == 0 { pm0 } else { pm1 };
            let v0 = scales[0].mul_add(*r0, shifts[0]) * em;
            let v1 = scales[1].mul_add(*r1, shifts[1]) * em;
            let v2 = scales[2].mul_add(*r2, shifts[2]) * em;
            *r0 = v0;
            *r1 = v1;
            *r2 = v2;
            ts0 += v0;
            ts1 += v1;
            ts2 += v2;
        }
        [
            acc0.reduce_add() + ts0,
            acc1.reduce_add() + ts1,
            acc2.reduce_add() + ts2,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fwd_update_3chains_wide(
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
        let pm0_v = f32x8::splat(pm0);
        let pm1_v = f32x8::splat(pm1);
        let sh_v = f32x8::splat(shift);
        let sc0 = f32x8::splat(scales[0]);
        let sc1 = f32x8::splat(scales[1]);
        let sc2 = f32x8::splat(scales[2]);
        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;
        let mut acc2 = f32x8::ZERO;

        let (c0, t0) = f0[..n_states].as_chunks_mut::<8>();
        let (c1, t1) = f1[..n_states].as_chunks_mut::<8>();
        let (c2, t2) = f2[..n_states].as_chunks_mut::<8>();

        if let Some((mm1, mm2)) = mm12 {
            for (idx, ((x0, x1), x2)) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).enumerate() {
                let j = idx * 8;
                let em0 = mask_from_byte(((mm0[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let em1 = mask_from_byte(((mm1[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let em2 = mask_from_byte(((mm2[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
                let v0 = em0 * sc0.mul_add(f32x8::new(*x0), sh_v);
                let v1 = em1 * sc1.mul_add(f32x8::new(*x1), sh_v);
                let v2 = em2 * sc2.mul_add(f32x8::new(*x2), sh_v);
                *x0 = v0.to_array();
                *x1 = v1.to_array();
                *x2 = v2.to_array();
                acc0 += v0;
                acc1 += v1;
                acc2 += v2;
            }
            let tail_base = c0.len() * 8;
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            for (off, ((r0, r1), r2)) in t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut()).enumerate() {
                let j = tail_base + off;
                let v0 = if bit_at(mm0, j) == 0 { pm0 } else { pm1 } * scales[0].mul_add(*r0, shift);
                let v1 = if bit_at(mm1, j) == 0 { pm0 } else { pm1 } * scales[1].mul_add(*r1, shift);
                let v2 = if bit_at(mm2, j) == 0 { pm0 } else { pm1 } * scales[2].mul_add(*r2, shift);
                *r0 = v0;
                *r1 = v1;
                *r2 = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
            }
            return [
                acc0.reduce_add() + ts0,
                acc1.reduce_add() + ts1,
                acc2.reduce_add() + ts2,
            ];
        }

        for (idx, ((x0, x1), x2)) in c0.iter_mut().zip(c1.iter_mut()).zip(c2.iter_mut()).enumerate() {
            let j = idx * 8;
            let em = mask_from_byte(((mm0[j >> 6] >> (j & 63)) & 0xFF) as u32).select(pm0_v, pm1_v);
            let v0 = em * sc0.mul_add(f32x8::new(*x0), sh_v);
            let v1 = em * sc1.mul_add(f32x8::new(*x1), sh_v);
            let v2 = em * sc2.mul_add(f32x8::new(*x2), sh_v);
            *x0 = v0.to_array();
            *x1 = v1.to_array();
            *x2 = v2.to_array();
            acc0 += v0;
            acc1 += v1;
            acc2 += v2;
        }
        let tail_base = c0.len() * 8;
        let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
        for (off, ((r0, r1), r2)) in t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut()).enumerate() {
            let em = if bit_at(mm0, tail_base + off) == 0 { pm0 } else { pm1 };
            let v0 = em * scales[0].mul_add(*r0, shift);
            let v1 = em * scales[1].mul_add(*r1, shift);
            let v2 = em * scales[2].mul_add(*r2, shift);
            *r0 = v0;
            *r1 = v1;
            *r2 = v2;
            ts0 += v0;
            ts1 += v1;
            ts2 += v2;
        }
        [
            acc0.reduce_add() + ts0,
            acc1.reduce_add() + ts1,
            acc2.reduce_add() + ts2,
        ]
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::bit_at;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum_avx2(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<1>(s2, s2));
        _mm_cvtss_f32(s1)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn expand_byte_mask_avx2(byte: i32, shifts: __m256i) -> __m256 {
        _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32(byte), shifts))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fwd_update_bits_avx512(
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

        let shift_v = _mm512_set1_ps(shift);
        let scale_v = _mm512_set1_ps(scale);
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();

        let ptr = fwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let f0 = _mm512_loadu_ps(ptr.add(j));
                let f1 = _mm512_loadu_ps(ptr.add(j + 16));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, f0, shift_v));
                let v1 = _mm512_mul_ps(em1, _mm512_fmadd_ps(scale_v, f1, shift_v));
                _mm512_storeu_ps(ptr.add(j), v0);
                _mm512_storeu_ps(ptr.add(j + 16), v1);
                acc0 = _mm512_add_ps(acc0, v0);
                acc1 = _mm512_add_ps(acc1, v1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let f0 = _mm512_loadu_ps(ptr.add(j));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, f0, shift_v));
                _mm512_storeu_ps(ptr.add(j), v0);
                acc0 = _mm512_add_ps(acc0, v0);
            }
            j += 16;
        }
        if j < n_states {
            let rem = n_states - j;
            let rem_mask = ((1u32 << rem) - 1) as __mmask16;
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let f0 = _mm512_maskz_loadu_ps(rem_mask, ptr.add(j));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, f0, shift_v));
                _mm512_mask_storeu_ps(ptr.add(j), rem_mask, v0);
                acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, v0);
            }
        }

        _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fwd_update_bits_avx2(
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

        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let shift_v = _mm256_set1_ps(shift);
        let scale_v = _mm256_set1_ps(scale);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        let ptr = fwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0 = ((w >> bit_off) & 0xFF) as i32;
            let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0, shifts);
                let m1 = expand_byte_mask_avx2(b1, shifts);
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                let em1 = _mm256_blendv_ps(pm0_v, pm1_v, m1);
                let f0 = _mm256_loadu_ps(ptr.add(j));
                let f1 = _mm256_loadu_ps(ptr.add(j + 8));
                let v0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, f0, shift_v));
                let v1 = _mm256_mul_ps(em1, _mm256_fmadd_ps(scale_v, f1, shift_v));
                _mm256_storeu_ps(ptr.add(j), v0);
                _mm256_storeu_ps(ptr.add(j + 8), v1);
                acc0 = _mm256_add_ps(acc0, v0);
                acc1 = _mm256_add_ps(acc1, v1);
            }
            j += 16;
        }
        if j + 8 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let b0 = ((w >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0, shifts);
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                let f0 = _mm256_loadu_ps(ptr.add(j));
                let v0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, f0, shift_v));
                _mm256_storeu_ps(ptr.add(j), v0);
                acc0 = _mm256_add_ps(acc0, v0);
            }
            j += 8;
        }
        let mut tail_sum = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = em * scale.mul_add(fwd[j], shift);
            fwd[j] = v;
            tail_sum += v;
            j += 1;
        }

        unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) + tail_sum }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn bwd_update_bits_avx512(
        bwd: &mut [f32],
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();

        let ptr = bwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_loadu_ps(ptr.add(j));
                let b1 = _mm512_loadu_ps(ptr.add(j + 16));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                let v1 = _mm512_mul_ps(b1, em1);
                _mm512_storeu_ps(ptr.add(j), v0);
                _mm512_storeu_ps(ptr.add(j + 16), v1);
                acc0 = _mm512_add_ps(acc0, v0);
                acc1 = _mm512_add_ps(acc1, v1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_loadu_ps(ptr.add(j));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                _mm512_storeu_ps(ptr.add(j), v0);
                acc0 = _mm512_add_ps(acc0, v0);
            }
            j += 16;
        }
        if j < n_states {
            let rem = n_states - j;
            let rem_mask = ((1u32 << rem) - 1) as __mmask16;
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let b0 = _mm512_maskz_loadu_ps(rem_mask, ptr.add(j));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                _mm512_mask_storeu_ps(ptr.add(j), rem_mask, v0);
                acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, v0);
            }
        }

        let sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / sum;
        let shift_v = _mm512_set1_ps(shift);
        let scale_v = _mm512_set1_ps(scale);

        let mut j = 0usize;
        while j + 32 <= n_states {
            unsafe {
                let b0 = _mm512_loadu_ps(ptr.add(j));
                let b1 = _mm512_loadu_ps(ptr.add(j + 16));
                _mm512_storeu_ps(ptr.add(j), _mm512_fmadd_ps(scale_v, b0, shift_v));
                _mm512_storeu_ps(ptr.add(j + 16), _mm512_fmadd_ps(scale_v, b1, shift_v));
            }
            j += 32;
        }
        if j + 16 <= n_states {
            unsafe {
                let b0 = _mm512_loadu_ps(ptr.add(j));
                _mm512_storeu_ps(ptr.add(j), _mm512_fmadd_ps(scale_v, b0, shift_v));
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            unsafe {
                let b0 = _mm512_maskz_loadu_ps(rem_mask, ptr.add(j));
                _mm512_mask_storeu_ps(
                    ptr.add(j),
                    rem_mask,
                    _mm512_fmadd_ps(scale_v, b0, shift_v),
                );
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bwd_update_bits_avx2(
        bwd: &mut [f32],
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();

        let ptr = bwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0_mask = ((w >> bit_off) & 0xFF) as i32;
            let b1_mask = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0_mask, shifts);
                let m1 = expand_byte_mask_avx2(b1_mask, shifts);
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                let em1 = _mm256_blendv_ps(pm0_v, pm1_v, m1);
                let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j)), em0);
                let v1 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j + 8)), em1);
                _mm256_storeu_ps(ptr.add(j), v0);
                _mm256_storeu_ps(ptr.add(j + 8), v1);
                acc0 = _mm256_add_ps(acc0, v0);
                acc1 = _mm256_add_ps(acc1, v1);
            }
            j += 16;
        }
        if j + 8 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let b0_mask = ((w >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0_mask, shifts);
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                let v0 = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(j)), em0);
                _mm256_storeu_ps(ptr.add(j), v0);
                acc0 = _mm256_add_ps(acc0, v0);
            }
            j += 8;
        }
        let mut tail_sum = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = bwd[j] * em;
            bwd[j] = v;
            tail_sum += v;
            j += 1;
        }

        let sum = unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) } + tail_sum;
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / sum;
        let shift_v = _mm256_set1_ps(shift);
        let scale_v = _mm256_set1_ps(scale);

        let mut j = 0usize;
        while j + 16 <= n_states {
            unsafe {
                let b0 = _mm256_loadu_ps(ptr.add(j));
                let b1 = _mm256_loadu_ps(ptr.add(j + 8));
                _mm256_storeu_ps(ptr.add(j), _mm256_fmadd_ps(scale_v, b0, shift_v));
                _mm256_storeu_ps(ptr.add(j + 8), _mm256_fmadd_ps(scale_v, b1, shift_v));
            }
            j += 16;
        }
        if j + 8 <= n_states {
            unsafe {
                let b0 = _mm256_loadu_ps(ptr.add(j));
                _mm256_storeu_ps(ptr.add(j), _mm256_fmadd_ps(scale_v, b0, shift_v));
            }
            j += 8;
        }
        while j < n_states {
            bwd[j] = scale.mul_add(bwd[j], shift);
            j += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn dot4_avx512(
        f1: &[f32],
        f2: &[f32],
        b1: &[f32],
        b2: &[f32],
        n: usize,
    ) -> (f32, f32, f32, f32) {
        let mut acc11_0 = _mm512_setzero_ps();
        let mut acc12_0 = _mm512_setzero_ps();
        let mut acc21_0 = _mm512_setzero_ps();
        let mut acc22_0 = _mm512_setzero_ps();
        let mut acc11_1 = _mm512_setzero_ps();
        let mut acc12_1 = _mm512_setzero_ps();
        let mut acc21_1 = _mm512_setzero_ps();
        let mut acc22_1 = _mm512_setzero_ps();

        let pf1 = f1.as_ptr();
        let pf2 = f2.as_ptr();
        let pb1 = b1.as_ptr();
        let pb2 = b2.as_ptr();

        let mut k = 0usize;
        while k + 32 <= n {
            unsafe {
                let vf1_0 = _mm512_loadu_ps(pf1.add(k));
                let vf2_0 = _mm512_loadu_ps(pf2.add(k));
                let vb1_0 = _mm512_loadu_ps(pb1.add(k));
                let vb2_0 = _mm512_loadu_ps(pb2.add(k));
                acc11_0 = _mm512_fmadd_ps(vf1_0, vb1_0, acc11_0);
                acc12_0 = _mm512_fmadd_ps(vf1_0, vb2_0, acc12_0);
                acc21_0 = _mm512_fmadd_ps(vf2_0, vb1_0, acc21_0);
                acc22_0 = _mm512_fmadd_ps(vf2_0, vb2_0, acc22_0);

                let vf1_1 = _mm512_loadu_ps(pf1.add(k + 16));
                let vf2_1 = _mm512_loadu_ps(pf2.add(k + 16));
                let vb1_1 = _mm512_loadu_ps(pb1.add(k + 16));
                let vb2_1 = _mm512_loadu_ps(pb2.add(k + 16));
                acc11_1 = _mm512_fmadd_ps(vf1_1, vb1_1, acc11_1);
                acc12_1 = _mm512_fmadd_ps(vf1_1, vb2_1, acc12_1);
                acc21_1 = _mm512_fmadd_ps(vf2_1, vb1_1, acc21_1);
                acc22_1 = _mm512_fmadd_ps(vf2_1, vb2_1, acc22_1);
            }
            k += 32;
        }
        if k + 16 <= n {
            unsafe {
                let vf1 = _mm512_loadu_ps(pf1.add(k));
                let vf2 = _mm512_loadu_ps(pf2.add(k));
                let vb1 = _mm512_loadu_ps(pb1.add(k));
                let vb2 = _mm512_loadu_ps(pb2.add(k));
                acc11_0 = _mm512_fmadd_ps(vf1, vb1, acc11_0);
                acc12_0 = _mm512_fmadd_ps(vf1, vb2, acc12_0);
                acc21_0 = _mm512_fmadd_ps(vf2, vb1, acc21_0);
                acc22_0 = _mm512_fmadd_ps(vf2, vb2, acc22_0);
            }
            k += 16;
        }
        if k < n {
            let rem_mask = ((1u32 << (n - k)) - 1) as __mmask16;
            unsafe {
                let vf1 = _mm512_maskz_loadu_ps(rem_mask, pf1.add(k));
                let vf2 = _mm512_maskz_loadu_ps(rem_mask, pf2.add(k));
                let vb1 = _mm512_maskz_loadu_ps(rem_mask, pb1.add(k));
                let vb2 = _mm512_maskz_loadu_ps(rem_mask, pb2.add(k));
                acc11_0 = _mm512_fmadd_ps(vf1, vb1, acc11_0);
                acc12_0 = _mm512_fmadd_ps(vf1, vb2, acc12_0);
                acc21_0 = _mm512_fmadd_ps(vf2, vb1, acc21_0);
                acc22_0 = _mm512_fmadd_ps(vf2, vb2, acc22_0);
            }
        }

        (
            _mm512_reduce_add_ps(_mm512_add_ps(acc11_0, acc11_1)),
            _mm512_reduce_add_ps(_mm512_add_ps(acc12_0, acc12_1)),
            _mm512_reduce_add_ps(_mm512_add_ps(acc21_0, acc21_1)),
            _mm512_reduce_add_ps(_mm512_add_ps(acc22_0, acc22_1)),
        )
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4_avx2(
        f1: &[f32],
        f2: &[f32],
        b1: &[f32],
        b2: &[f32],
        n: usize,
    ) -> (f32, f32, f32, f32) {
        let mut acc11_0 = _mm256_setzero_ps();
        let mut acc12_0 = _mm256_setzero_ps();
        let mut acc21_0 = _mm256_setzero_ps();
        let mut acc22_0 = _mm256_setzero_ps();
        let mut acc11_1 = _mm256_setzero_ps();
        let mut acc12_1 = _mm256_setzero_ps();
        let mut acc21_1 = _mm256_setzero_ps();
        let mut acc22_1 = _mm256_setzero_ps();

        let pf1 = f1.as_ptr();
        let pf2 = f2.as_ptr();
        let pb1 = b1.as_ptr();
        let pb2 = b2.as_ptr();

        let mut k = 0usize;
        while k + 16 <= n {
            unsafe {
                let vf1_0 = _mm256_loadu_ps(pf1.add(k));
                let vf2_0 = _mm256_loadu_ps(pf2.add(k));
                let vb1_0 = _mm256_loadu_ps(pb1.add(k));
                let vb2_0 = _mm256_loadu_ps(pb2.add(k));
                acc11_0 = _mm256_fmadd_ps(vf1_0, vb1_0, acc11_0);
                acc12_0 = _mm256_fmadd_ps(vf1_0, vb2_0, acc12_0);
                acc21_0 = _mm256_fmadd_ps(vf2_0, vb1_0, acc21_0);
                acc22_0 = _mm256_fmadd_ps(vf2_0, vb2_0, acc22_0);

                let vf1_1 = _mm256_loadu_ps(pf1.add(k + 8));
                let vf2_1 = _mm256_loadu_ps(pf2.add(k + 8));
                let vb1_1 = _mm256_loadu_ps(pb1.add(k + 8));
                let vb2_1 = _mm256_loadu_ps(pb2.add(k + 8));
                acc11_1 = _mm256_fmadd_ps(vf1_1, vb1_1, acc11_1);
                acc12_1 = _mm256_fmadd_ps(vf1_1, vb2_1, acc12_1);
                acc21_1 = _mm256_fmadd_ps(vf2_1, vb1_1, acc21_1);
                acc22_1 = _mm256_fmadd_ps(vf2_1, vb2_1, acc22_1);
            }
            k += 16;
        }
        if k + 8 <= n {
            unsafe {
                let vf1 = _mm256_loadu_ps(pf1.add(k));
                let vf2 = _mm256_loadu_ps(pf2.add(k));
                let vb1 = _mm256_loadu_ps(pb1.add(k));
                let vb2 = _mm256_loadu_ps(pb2.add(k));
                acc11_0 = _mm256_fmadd_ps(vf1, vb1, acc11_0);
                acc12_0 = _mm256_fmadd_ps(vf1, vb2, acc12_0);
                acc21_0 = _mm256_fmadd_ps(vf2, vb1, acc21_0);
                acc22_0 = _mm256_fmadd_ps(vf2, vb2, acc22_0);
            }
            k += 8;
        }
        let (mut p11, mut p12, mut p21, mut p22) = unsafe {
            (
                hsum_avx2(_mm256_add_ps(acc11_0, acc11_1)),
                hsum_avx2(_mm256_add_ps(acc12_0, acc12_1)),
                hsum_avx2(_mm256_add_ps(acc21_0, acc21_1)),
                hsum_avx2(_mm256_add_ps(acc22_0, acc22_1)),
            )
        };
        while k < n {
            let vf1 = f1[k];
            let vf2 = f2[k];
            let vb1 = b1[k];
            let vb2 = b2[k];
            p11 = vf1.mul_add(vb1, p11);
            p12 = vf1.mul_add(vb2, p12);
            p21 = vf2.mul_add(vb1, p21);
            p22 = vf2.mul_add(vb2, p22);
            k += 1;
        }
        (p11, p12, p21, p22)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn em_fwd_step_bits_avx512(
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
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let shift_v = _mm512_set1_ps(shift);
        let scale_v = _mm512_set1_ps(scale);

        let mut fwd_acc = _mm512_setzero_ps();
        let mut joint_acc = _mm512_setzero_ps();
        let mut state_acc = _mm512_setzero_ps();
        let mut mm_acc = _mm512_setzero_ps();

        let pf = fwd.as_mut_ptr();
        let pb = bwd_m.as_ptr();
        let mut k = 0usize;
        while k + 32 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(k >> 6) };
            let bit_off = k & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let fk0 = _mm512_loadu_ps(pf.add(k));
                let bk0 = _mm512_loadu_ps(pb.add(k));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                joint_acc = _mm512_fmadd_ps(_mm512_mul_ps(fk0, bk0), em0, joint_acc);
                let nf0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, fk0, shift_v));
                _mm512_storeu_ps(pf.add(k), nf0);
                fwd_acc = _mm512_add_ps(fwd_acc, nf0);
                let sp0 = _mm512_mul_ps(nf0, bk0);
                state_acc = _mm512_add_ps(state_acc, sp0);
                mm_acc = _mm512_mask_add_ps(mm_acc, k0, mm_acc, sp0);

                let fk1 = _mm512_loadu_ps(pf.add(k + 16));
                let bk1 = _mm512_loadu_ps(pb.add(k + 16));
                let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                joint_acc = _mm512_fmadd_ps(_mm512_mul_ps(fk1, bk1), em1, joint_acc);
                let nf1 = _mm512_mul_ps(em1, _mm512_fmadd_ps(scale_v, fk1, shift_v));
                _mm512_storeu_ps(pf.add(k + 16), nf1);
                fwd_acc = _mm512_add_ps(fwd_acc, nf1);
                let sp1 = _mm512_mul_ps(nf1, bk1);
                state_acc = _mm512_add_ps(state_acc, sp1);
                mm_acc = _mm512_mask_add_ps(mm_acc, k1, mm_acc, sp1);
            }
            k += 32;
        }
        if k + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(k >> 6) };
            let k0 = ((w >> (k & 63)) as u16) as __mmask16;
            unsafe {
                let fk0 = _mm512_loadu_ps(pf.add(k));
                let bk0 = _mm512_loadu_ps(pb.add(k));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                joint_acc = _mm512_fmadd_ps(_mm512_mul_ps(fk0, bk0), em0, joint_acc);
                let nf0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, fk0, shift_v));
                _mm512_storeu_ps(pf.add(k), nf0);
                fwd_acc = _mm512_add_ps(fwd_acc, nf0);
                let sp0 = _mm512_mul_ps(nf0, bk0);
                state_acc = _mm512_add_ps(state_acc, sp0);
                mm_acc = _mm512_mask_add_ps(mm_acc, k0, mm_acc, sp0);
            }
            k += 16;
        }
        if k < n_states {
            let rem_mask = ((1u32 << (n_states - k)) - 1) as __mmask16;
            let w = unsafe { *mismatch_bits.get_unchecked(k >> 6) };
            let k0 = (((w >> (k & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let fk0 = _mm512_maskz_loadu_ps(rem_mask, pf.add(k));
                let bk0 = _mm512_maskz_loadu_ps(rem_mask, pb.add(k));
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                joint_acc = _mm512_fmadd_ps(_mm512_mul_ps(fk0, bk0), em0, joint_acc);
                let nf0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, fk0, shift_v));
                _mm512_mask_storeu_ps(pf.add(k), rem_mask, nf0);
                fwd_acc = _mm512_mask_add_ps(fwd_acc, rem_mask, fwd_acc, nf0);
                let sp0 = _mm512_mul_ps(nf0, bk0);
                state_acc = _mm512_mask_add_ps(state_acc, rem_mask, state_acc, sp0);
                mm_acc = _mm512_mask_add_ps(mm_acc, k0, mm_acc, sp0);
            }
        }

        (
            _mm512_reduce_add_ps(fwd_acc),
            _mm512_reduce_add_ps(joint_acc) * no_switch_scale,
            _mm512_reduce_add_ps(state_acc),
            _mm512_reduce_add_ps(mm_acc),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn em_fwd_step_bits_avx2(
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
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let shift_v = _mm256_set1_ps(shift);
        let scale_v = _mm256_set1_ps(scale);
        let zero_v = _mm256_setzero_ps();

        let mut fwd_acc = zero_v;
        let mut joint_acc = zero_v;
        let mut state_acc = zero_v;
        let mut mm_acc = zero_v;

        let pf = fwd.as_mut_ptr();
        let pb = bwd_m.as_ptr();
        let mut k = 0usize;
        while k + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(k >> 6) };
            let bit_off = k & 63;
            let b0 = ((w >> bit_off) & 0xFF) as i32;
            let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0, shifts);
                let fk0 = _mm256_loadu_ps(pf.add(k));
                let bk0 = _mm256_loadu_ps(pb.add(k));
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                joint_acc = _mm256_fmadd_ps(_mm256_mul_ps(fk0, bk0), em0, joint_acc);
                let nf0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, fk0, shift_v));
                _mm256_storeu_ps(pf.add(k), nf0);
                fwd_acc = _mm256_add_ps(fwd_acc, nf0);
                let sp0 = _mm256_mul_ps(nf0, bk0);
                state_acc = _mm256_add_ps(state_acc, sp0);
                mm_acc = _mm256_add_ps(mm_acc, _mm256_blendv_ps(zero_v, sp0, m0));

                let m1 = expand_byte_mask_avx2(b1, shifts);
                let fk1 = _mm256_loadu_ps(pf.add(k + 8));
                let bk1 = _mm256_loadu_ps(pb.add(k + 8));
                let em1 = _mm256_blendv_ps(pm0_v, pm1_v, m1);
                joint_acc = _mm256_fmadd_ps(_mm256_mul_ps(fk1, bk1), em1, joint_acc);
                let nf1 = _mm256_mul_ps(em1, _mm256_fmadd_ps(scale_v, fk1, shift_v));
                _mm256_storeu_ps(pf.add(k + 8), nf1);
                fwd_acc = _mm256_add_ps(fwd_acc, nf1);
                let sp1 = _mm256_mul_ps(nf1, bk1);
                state_acc = _mm256_add_ps(state_acc, sp1);
                mm_acc = _mm256_add_ps(mm_acc, _mm256_blendv_ps(zero_v, sp1, m1));
            }
            k += 16;
        }
        if k + 8 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(k >> 6) };
            let b0 = ((w >> (k & 63)) & 0xFF) as i32;
            unsafe {
                let m0 = expand_byte_mask_avx2(b0, shifts);
                let fk0 = _mm256_loadu_ps(pf.add(k));
                let bk0 = _mm256_loadu_ps(pb.add(k));
                let em0 = _mm256_blendv_ps(pm0_v, pm1_v, m0);
                joint_acc = _mm256_fmadd_ps(_mm256_mul_ps(fk0, bk0), em0, joint_acc);
                let nf0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, fk0, shift_v));
                _mm256_storeu_ps(pf.add(k), nf0);
                fwd_acc = _mm256_add_ps(fwd_acc, nf0);
                let sp0 = _mm256_mul_ps(nf0, bk0);
                state_acc = _mm256_add_ps(state_acc, sp0);
                mm_acc = _mm256_add_ps(mm_acc, _mm256_blendv_ps(zero_v, sp0, m0));
            }
            k += 8;
        }

        let mut fwd_ts = 0.0f32;
        let mut joint_ts = 0.0f32;
        let mut state_ts = 0.0f32;
        let mut mm_ts = 0.0f32;
        while k < n_states {
            let mm = bit_at(mismatch_bits, k);
            let em = if mm == 0 { pm0 } else { pm1 };
            let fk = fwd[k];
            let bk = bwd_m[k];
            joint_ts += fk * bk * em;
            let new_fk = em * scale.mul_add(fk, shift);
            fwd[k] = new_fk;
            fwd_ts += new_fk;
            let sp = new_fk * bk;
            state_ts += sp;
            if mm != 0 {
                mm_ts += sp;
            }
            k += 1;
        }

        unsafe {
            (
                hsum_avx2(fwd_acc) + fwd_ts,
                (hsum_avx2(joint_acc) + joint_ts) * no_switch_scale,
                hsum_avx2(state_acc) + state_ts,
                hsum_avx2(mm_acc) + mm_ts,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn stage2_run_fwd_bits_avx512(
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
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let ptr = probs.as_mut_ptr();

        let mut last_sum = {
            let bits0 = &mismatch_bits[..bit_stride];
            let mut acc0 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 32 <= n_states {
                let w = unsafe { *bits0.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let k0 = ((w >> bit_off) as u16) as __mmask16;
                let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
                unsafe {
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                    _mm512_storeu_ps(ptr.add(j), em0);
                    _mm512_storeu_ps(ptr.add(j + 16), em1);
                    acc0 = _mm512_add_ps(acc0, _mm512_add_ps(em0, em1));
                }
                j += 32;
            }
            if j + 16 <= n_states {
                let w = unsafe { *bits0.get_unchecked(j >> 6) };
                let k0 = ((w >> (j & 63)) as u16) as __mmask16;
                unsafe {
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    _mm512_storeu_ps(ptr.add(j), em0);
                    acc0 = _mm512_add_ps(acc0, em0);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                let w = unsafe { *bits0.get_unchecked(j >> 6) };
                let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
                unsafe {
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    _mm512_mask_storeu_ps(ptr.add(j), rem_mask, em0);
                    acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, em0);
                }
            }
            _mm512_reduce_add_ps(acc0)
        };

        for m in 1..n_markers {
            let p_rec = p_recomb[m];
            let shift = p_rec / (n_states as f32);
            let scale = (1.0f32 - p_rec) / last_sum;
            let shift_v = _mm512_set1_ps(shift);
            let scale_v = _mm512_set1_ps(scale);
            let prev_ptr = unsafe { ptr.add((m - 1) * val_stride) };
            let cur_ptr = unsafe { ptr.add(m * val_stride) };
            let bits_m = &mismatch_bits[m * bit_stride..(m + 1) * bit_stride];

            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 32 <= n_states {
                let w = unsafe { *bits_m.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let k0 = ((w >> bit_off) as u16) as __mmask16;
                let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
                unsafe {
                    let p0 = _mm512_loadu_ps(prev_ptr.add(j));
                    let p1 = _mm512_loadu_ps(prev_ptr.add(j + 16));
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                    let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, p0, shift_v));
                    let v1 = _mm512_mul_ps(em1, _mm512_fmadd_ps(scale_v, p1, shift_v));
                    _mm512_storeu_ps(cur_ptr.add(j), v0);
                    _mm512_storeu_ps(cur_ptr.add(j + 16), v1);
                    acc0 = _mm512_add_ps(acc0, v0);
                    acc1 = _mm512_add_ps(acc1, v1);
                }
                j += 32;
            }
            if j + 16 <= n_states {
                let w = unsafe { *bits_m.get_unchecked(j >> 6) };
                let k0 = ((w >> (j & 63)) as u16) as __mmask16;
                unsafe {
                    let p0 = _mm512_loadu_ps(prev_ptr.add(j));
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, p0, shift_v));
                    _mm512_storeu_ps(cur_ptr.add(j), v0);
                    acc0 = _mm512_add_ps(acc0, v0);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                let w = unsafe { *bits_m.get_unchecked(j >> 6) };
                let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
                unsafe {
                    let p0 = _mm512_maskz_loadu_ps(rem_mask, prev_ptr.add(j));
                    let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                    let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, p0, shift_v));
                    _mm512_mask_storeu_ps(cur_ptr.add(j), rem_mask, v0);
                    acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, v0);
                }
            }
            last_sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn stage2_run_fwd_bits_avx2(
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
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let ptr = probs.as_mut_ptr();

        let mut last_sum = {
            let bits0 = &mismatch_bits[..bit_stride];
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w = unsafe { *bits0.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let b0 = ((w >> bit_off) & 0xFF) as i32;
                let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
                unsafe {
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    let em1 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b1, shifts));
                    _mm256_storeu_ps(ptr.add(j), em0);
                    _mm256_storeu_ps(ptr.add(j + 8), em1);
                    acc0 = _mm256_add_ps(acc0, em0);
                    acc1 = _mm256_add_ps(acc1, em1);
                }
                j += 16;
            }
            if j + 8 <= n_states {
                let w = unsafe { *bits0.get_unchecked(j >> 6) };
                let b0 = ((w >> (j & 63)) & 0xFF) as i32;
                unsafe {
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    _mm256_storeu_ps(ptr.add(j), em0);
                    acc0 = _mm256_add_ps(acc0, em0);
                }
                j += 8;
            }
            let mut ts = 0.0f32;
            while j < n_states {
                let v = if bit_at(bits0, j) == 0 { pm0 } else { pm1 };
                probs[j] = v;
                ts += v;
                j += 1;
            }
            unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) + ts }
        };

        for m in 1..n_markers {
            let p_rec = p_recomb[m];
            let shift = p_rec / (n_states as f32);
            let scale = (1.0f32 - p_rec) / last_sum;
            let shift_v = _mm256_set1_ps(shift);
            let scale_v = _mm256_set1_ps(scale);
            let prev_ptr = unsafe { ptr.add((m - 1) * val_stride) };
            let cur_ptr = unsafe { ptr.add(m * val_stride) };
            let bits_m = &mismatch_bits[m * bit_stride..(m + 1) * bit_stride];

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w = unsafe { *bits_m.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let b0 = ((w >> bit_off) & 0xFF) as i32;
                let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
                unsafe {
                    let p0 = _mm256_loadu_ps(prev_ptr.add(j));
                    let p1 = _mm256_loadu_ps(prev_ptr.add(j + 8));
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    let em1 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b1, shifts));
                    let v0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, p0, shift_v));
                    let v1 = _mm256_mul_ps(em1, _mm256_fmadd_ps(scale_v, p1, shift_v));
                    _mm256_storeu_ps(cur_ptr.add(j), v0);
                    _mm256_storeu_ps(cur_ptr.add(j + 8), v1);
                    acc0 = _mm256_add_ps(acc0, v0);
                    acc1 = _mm256_add_ps(acc1, v1);
                }
                j += 16;
            }
            if j + 8 <= n_states {
                let w = unsafe { *bits_m.get_unchecked(j >> 6) };
                let b0 = ((w >> (j & 63)) & 0xFF) as i32;
                unsafe {
                    let p0 = _mm256_loadu_ps(prev_ptr.add(j));
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    let v0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, p0, shift_v));
                    _mm256_storeu_ps(cur_ptr.add(j), v0);
                    acc0 = _mm256_add_ps(acc0, v0);
                }
                j += 8;
            }
            let mut ts = 0.0f32;
            while j < n_states {
                let em = if bit_at(bits_m, j) == 0 { pm0 } else { pm1 };
                let v = unsafe { em * scale.mul_add(*prev_ptr.add(j), shift) };
                unsafe { *cur_ptr.add(j) = v };
                ts += v;
                j += 1;
            }
            last_sum = unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) } + ts;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn stage2_run_bwd_bits_avx512(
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
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        bwd[..n_states].fill(1.0f32 / (n_states as f32));
        let bptr = bwd.as_mut_ptr();
        let pptr = probs.as_mut_ptr();

        for m in (0..n_markers - 1).rev() {
            let m_p1 = m + 1;
            let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];
            let mut bwd_acc0 = _mm512_setzero_ps();
            let mut bwd_acc1 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 32 <= n_states {
                let w = unsafe { *bits_p1.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let k0 = ((w >> bit_off) as u16) as __mmask16;
                let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
                unsafe {
                    let b0 = _mm512_loadu_ps(bptr.add(j));
                    let b1 = _mm512_loadu_ps(bptr.add(j + 16));
                    let v0 = _mm512_mul_ps(b0, _mm512_mask_blend_ps(k0, pm0_v, pm1_v));
                    let v1 = _mm512_mul_ps(b1, _mm512_mask_blend_ps(k1, pm0_v, pm1_v));
                    _mm512_storeu_ps(bptr.add(j), v0);
                    _mm512_storeu_ps(bptr.add(j + 16), v1);
                    bwd_acc0 = _mm512_add_ps(bwd_acc0, v0);
                    bwd_acc1 = _mm512_add_ps(bwd_acc1, v1);
                }
                j += 32;
            }
            if j + 16 <= n_states {
                let w = unsafe { *bits_p1.get_unchecked(j >> 6) };
                let k0 = ((w >> (j & 63)) as u16) as __mmask16;
                unsafe {
                    let b0 = _mm512_loadu_ps(bptr.add(j));
                    let v0 = _mm512_mul_ps(b0, _mm512_mask_blend_ps(k0, pm0_v, pm1_v));
                    _mm512_storeu_ps(bptr.add(j), v0);
                    bwd_acc0 = _mm512_add_ps(bwd_acc0, v0);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                let w = unsafe { *bits_p1.get_unchecked(j >> 6) };
                let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
                unsafe {
                    let b0 = _mm512_maskz_loadu_ps(rem_mask, bptr.add(j));
                    let v0 = _mm512_mul_ps(b0, _mm512_mask_blend_ps(k0, pm0_v, pm1_v));
                    _mm512_mask_storeu_ps(bptr.add(j), rem_mask, v0);
                    bwd_acc0 = _mm512_mask_add_ps(bwd_acc0, rem_mask, bwd_acc0, v0);
                }
            }
            let sum = _mm512_reduce_add_ps(_mm512_add_ps(bwd_acc0, bwd_acc1));
            let p_rec = p_recomb[m_p1];
            let scale = (1.0f32 - p_rec) / sum;
            let shift = p_rec / (n_states as f32);
            let scale_v = _mm512_set1_ps(scale);
            let shift_v = _mm512_set1_ps(shift);
            let cur_ptr = unsafe { pptr.add(m * val_stride) };

            let mut state_acc0 = _mm512_setzero_ps();
            let mut state_acc1 = _mm512_setzero_ps();
            let mut j = 0usize;
            while j + 32 <= n_states {
                unsafe {
                    let nb0 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j)), shift_v);
                    let nb1 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j + 16)), shift_v);
                    _mm512_storeu_ps(bptr.add(j), nb0);
                    _mm512_storeu_ps(bptr.add(j + 16), nb1);
                    let post0 = _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j)), nb0);
                    let post1 = _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j + 16)), nb1);
                    _mm512_storeu_ps(cur_ptr.add(j), post0);
                    _mm512_storeu_ps(cur_ptr.add(j + 16), post1);
                    state_acc0 = _mm512_add_ps(state_acc0, post0);
                    state_acc1 = _mm512_add_ps(state_acc1, post1);
                }
                j += 32;
            }
            if j + 16 <= n_states {
                unsafe {
                    let nb0 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j)), shift_v);
                    _mm512_storeu_ps(bptr.add(j), nb0);
                    let post0 = _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j)), nb0);
                    _mm512_storeu_ps(cur_ptr.add(j), post0);
                    state_acc0 = _mm512_add_ps(state_acc0, post0);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                unsafe {
                    let nb0 = _mm512_fmadd_ps(
                        scale_v,
                        _mm512_maskz_loadu_ps(rem_mask, bptr.add(j)),
                        shift_v,
                    );
                    _mm512_mask_storeu_ps(bptr.add(j), rem_mask, nb0);
                    let post0 =
                        _mm512_mul_ps(_mm512_maskz_loadu_ps(rem_mask, cur_ptr.add(j)), nb0);
                    _mm512_mask_storeu_ps(cur_ptr.add(j), rem_mask, post0);
                    state_acc0 = _mm512_mask_add_ps(state_acc0, rem_mask, state_acc0, post0);
                }
            }

            let inv_sum = 1.0f32 / _mm512_reduce_add_ps(_mm512_add_ps(state_acc0, state_acc1));
            let inv_v = _mm512_set1_ps(inv_sum);
            let mut j = 0usize;
            while j + 32 <= n_states {
                unsafe {
                    _mm512_storeu_ps(
                        cur_ptr.add(j),
                        _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j)), inv_v),
                    );
                    _mm512_storeu_ps(
                        cur_ptr.add(j + 16),
                        _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j + 16)), inv_v),
                    );
                }
                j += 32;
            }
            if j + 16 <= n_states {
                unsafe {
                    _mm512_storeu_ps(
                        cur_ptr.add(j),
                        _mm512_mul_ps(_mm512_loadu_ps(cur_ptr.add(j)), inv_v),
                    );
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                unsafe {
                    let p0 = _mm512_maskz_loadu_ps(rem_mask, cur_ptr.add(j));
                    _mm512_mask_storeu_ps(cur_ptr.add(j), rem_mask, _mm512_mul_ps(p0, inv_v));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn stage2_run_bwd_bits_avx2(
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
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        bwd[..n_states].fill(1.0f32 / (n_states as f32));
        let bptr = bwd.as_mut_ptr();
        let pptr = probs.as_mut_ptr();

        for m in (0..n_markers - 1).rev() {
            let m_p1 = m + 1;
            let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];
            let mut bwd_acc0 = _mm256_setzero_ps();
            let mut bwd_acc1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w = unsafe { *bits_p1.get_unchecked(j >> 6) };
                let bit_off = j & 63;
                let b0 = ((w >> bit_off) & 0xFF) as i32;
                let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
                unsafe {
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    let em1 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b1, shifts));
                    let v0 = _mm256_mul_ps(_mm256_loadu_ps(bptr.add(j)), em0);
                    let v1 = _mm256_mul_ps(_mm256_loadu_ps(bptr.add(j + 8)), em1);
                    _mm256_storeu_ps(bptr.add(j), v0);
                    _mm256_storeu_ps(bptr.add(j + 8), v1);
                    bwd_acc0 = _mm256_add_ps(bwd_acc0, v0);
                    bwd_acc1 = _mm256_add_ps(bwd_acc1, v1);
                }
                j += 16;
            }
            if j + 8 <= n_states {
                let w = unsafe { *bits_p1.get_unchecked(j >> 6) };
                let b0 = ((w >> (j & 63)) & 0xFF) as i32;
                unsafe {
                    let em0 = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0, shifts));
                    let v0 = _mm256_mul_ps(_mm256_loadu_ps(bptr.add(j)), em0);
                    _mm256_storeu_ps(bptr.add(j), v0);
                    bwd_acc0 = _mm256_add_ps(bwd_acc0, v0);
                }
                j += 8;
            }
            let mut bwd_ts = 0.0f32;
            while j < n_states {
                let em = if bit_at(bits_p1, j) == 0 { pm0 } else { pm1 };
                let v = bwd[j] * em;
                bwd[j] = v;
                bwd_ts += v;
                j += 1;
            }
            let sum = unsafe { hsum_avx2(_mm256_add_ps(bwd_acc0, bwd_acc1)) } + bwd_ts;

            let p_rec = p_recomb[m_p1];
            let scale = (1.0f32 - p_rec) / sum;
            let shift = p_rec / (n_states as f32);
            let scale_v = _mm256_set1_ps(scale);
            let shift_v = _mm256_set1_ps(shift);
            let cur_ptr = unsafe { pptr.add(m * val_stride) };

            let mut state_acc0 = _mm256_setzero_ps();
            let mut state_acc1 = _mm256_setzero_ps();
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    let nb0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                    let nb1 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j + 8)), shift_v);
                    _mm256_storeu_ps(bptr.add(j), nb0);
                    _mm256_storeu_ps(bptr.add(j + 8), nb1);
                    let post0 = _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j)), nb0);
                    let post1 = _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j + 8)), nb1);
                    _mm256_storeu_ps(cur_ptr.add(j), post0);
                    _mm256_storeu_ps(cur_ptr.add(j + 8), post1);
                    state_acc0 = _mm256_add_ps(state_acc0, post0);
                    state_acc1 = _mm256_add_ps(state_acc1, post1);
                }
                j += 16;
            }
            if j + 8 <= n_states {
                unsafe {
                    let nb0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                    _mm256_storeu_ps(bptr.add(j), nb0);
                    let post0 = _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j)), nb0);
                    _mm256_storeu_ps(cur_ptr.add(j), post0);
                    state_acc0 = _mm256_add_ps(state_acc0, post0);
                }
                j += 8;
            }
            let mut state_ts = 0.0f32;
            while j < n_states {
                let nb = scale.mul_add(bwd[j], shift);
                bwd[j] = nb;
                unsafe {
                    let post = (*cur_ptr.add(j)) * nb;
                    *cur_ptr.add(j) = post;
                    state_ts += post;
                }
                j += 1;
            }

            let inv_sum = 1.0f32 / (unsafe { hsum_avx2(_mm256_add_ps(state_acc0, state_acc1)) } + state_ts);
            let inv_v = _mm256_set1_ps(inv_sum);
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    _mm256_storeu_ps(
                        cur_ptr.add(j),
                        _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j)), inv_v),
                    );
                    _mm256_storeu_ps(
                        cur_ptr.add(j + 8),
                        _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j + 8)), inv_v),
                    );
                }
                j += 16;
            }
            if j + 8 <= n_states {
                unsafe {
                    _mm256_storeu_ps(
                        cur_ptr.add(j),
                        _mm256_mul_ps(_mm256_loadu_ps(cur_ptr.add(j)), inv_v),
                    );
                }
                j += 8;
            }
            while j < n_states {
                unsafe { *cur_ptr.add(j) *= inv_sum };
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn materialize_bwd_lazy_avx512(
        raw: &[f32],
        scale: f32,
        shift: f32,
        dst: &mut [f32],
        n_states: usize,
    ) {
        let rptr = raw.as_ptr();
        let dptr = dst.as_mut_ptr();
        let sc_v = _mm512_set1_ps(scale);
        let sh_v = _mm512_set1_ps(shift);
        let mut j = 0usize;
        while j + 32 <= n_states {
            unsafe {
                let v0 = _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(rptr.add(j)), sh_v);
                let v1 = _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(rptr.add(j + 16)), sh_v);
                _mm512_storeu_ps(dptr.add(j), v0);
                _mm512_storeu_ps(dptr.add(j + 16), v1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            unsafe {
                _mm512_storeu_ps(
                    dptr.add(j),
                    _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(rptr.add(j)), sh_v),
                );
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            unsafe {
                let v0 = _mm512_fmadd_ps(
                    sc_v,
                    _mm512_maskz_loadu_ps(rem_mask, rptr.add(j)),
                    sh_v,
                );
                _mm512_mask_storeu_ps(dptr.add(j), rem_mask, v0);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn materialize_bwd_lazy_avx2(
        raw: &[f32],
        scale: f32,
        shift: f32,
        dst: &mut [f32],
        n_states: usize,
    ) {
        let rptr = raw.as_ptr();
        let dptr = dst.as_mut_ptr();
        let sc_v = _mm256_set1_ps(scale);
        let sh_v = _mm256_set1_ps(shift);
        let mut j = 0usize;
        while j + 16 <= n_states {
            unsafe {
                _mm256_storeu_ps(
                    dptr.add(j),
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(rptr.add(j)), sh_v),
                );
                _mm256_storeu_ps(
                    dptr.add(j + 8),
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(rptr.add(j + 8)), sh_v),
                );
            }
            j += 16;
        }
        if j + 8 <= n_states {
            unsafe {
                _mm256_storeu_ps(
                    dptr.add(j),
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(rptr.add(j)), sh_v),
                );
            }
            j += 8;
        }
        while j < n_states {
            dst[j] = scale.mul_add(raw[j], shift);
            j += 1;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn bwd_lazy_update_bits_avx512(
        raw: &mut [f32],
        scale: f32,
        shift: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) -> f32 {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let sc_v = _mm512_set1_ps(scale);
        let sh_v = _mm512_set1_ps(shift);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let ptr = raw.as_mut_ptr();
        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(ptr.add(j)), sh_v);
                let b1 = _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(ptr.add(j + 16)), sh_v);
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let em1 = _mm512_mask_blend_ps(k1, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                let v1 = _mm512_mul_ps(b1, em1);
                _mm512_storeu_ps(ptr.add(j), v0);
                _mm512_storeu_ps(ptr.add(j + 16), v1);
                acc0 = _mm512_add_ps(acc0, v0);
                acc1 = _mm512_add_ps(acc1, v1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_fmadd_ps(sc_v, _mm512_loadu_ps(ptr.add(j)), sh_v);
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                _mm512_storeu_ps(ptr.add(j), v0);
                acc0 = _mm512_add_ps(acc0, v0);
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let b0 = _mm512_fmadd_ps(
                    sc_v,
                    _mm512_maskz_loadu_ps(rem_mask, ptr.add(j)),
                    sh_v,
                );
                let em0 = _mm512_mask_blend_ps(k0, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(b0, em0);
                _mm512_mask_storeu_ps(ptr.add(j), rem_mask, v0);
                acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, v0);
            }
        }
        _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bwd_lazy_update_bits_avx2(
        raw: &mut [f32],
        scale: f32,
        shift: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) -> f32 {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let sc_v = _mm256_set1_ps(scale);
        let sh_v = _mm256_set1_ps(shift);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let ptr = raw.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0_mask = ((w >> bit_off) & 0xFF) as i32;
            let b1_mask = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let em0 =
                    _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0_mask, shifts));
                let em1 =
                    _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b1_mask, shifts));
                let v0 = _mm256_mul_ps(
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(ptr.add(j)), sh_v),
                    em0,
                );
                let v1 = _mm256_mul_ps(
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(ptr.add(j + 8)), sh_v),
                    em1,
                );
                _mm256_storeu_ps(ptr.add(j), v0);
                _mm256_storeu_ps(ptr.add(j + 8), v1);
                acc0 = _mm256_add_ps(acc0, v0);
                acc1 = _mm256_add_ps(acc1, v1);
            }
            j += 16;
        }
        if j + 8 <= n_states {
            let w = unsafe { *mismatch_bits.get_unchecked(j >> 6) };
            let b0_mask = ((w >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let em0 =
                    _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(b0_mask, shifts));
                let v0 = _mm256_mul_ps(
                    _mm256_fmadd_ps(sc_v, _mm256_loadu_ps(ptr.add(j)), sh_v),
                    em0,
                );
                _mm256_storeu_ps(ptr.add(j), v0);
                acc0 = _mm256_add_ps(acc0, v0);
            }
            j += 8;
        }
        let mut tail_sum = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = scale.mul_add(raw[j], shift) * em;
            raw[j] = v;
            tail_sum += v;
            j += 1;
        }
        unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) + tail_sum }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn bwd_lazy_update_3chains_avx512(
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
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let sc0 = _mm512_set1_ps(scales[0]);
        let sc1 = _mm512_set1_ps(scales[1]);
        let sc2 = _mm512_set1_ps(scales[2]);
        let sh0 = _mm512_set1_ps(shifts[0]);
        let sh1 = _mm512_set1_ps(shifts[1]);
        let sh2 = _mm512_set1_ps(shifts[2]);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let p0 = b0.as_mut_ptr();
        let p1 = b1.as_mut_ptr();
        let p2 = b2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 16 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let k0 = ((*mm0.get_unchecked(idx) >> off) as u16) as __mmask16;
                let k1 = ((*mm1.get_unchecked(idx) >> off) as u16) as __mmask16;
                let k2 = ((*mm2.get_unchecked(idx) >> off) as u16) as __mmask16;
                unsafe {
                    let v0 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc0, _mm512_loadu_ps(p0.add(j)), sh0),
                        _mm512_mask_blend_ps(k0, pm0_v, pm1_v),
                    );
                    let v1 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc1, _mm512_loadu_ps(p1.add(j)), sh1),
                        _mm512_mask_blend_ps(k1, pm0_v, pm1_v),
                    );
                    let v2 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc2, _mm512_loadu_ps(p2.add(j)), sh2),
                        _mm512_mask_blend_ps(k2, pm0_v, pm1_v),
                    );
                    _mm512_storeu_ps(p0.add(j), v0);
                    _mm512_storeu_ps(p1.add(j), v1);
                    _mm512_storeu_ps(p2.add(j), v2);
                    a0 = _mm512_add_ps(a0, v0);
                    a1 = _mm512_add_ps(a1, v1);
                    a2 = _mm512_add_ps(a2, v2);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                let idx = j >> 6;
                let off = j & 63;
                let k0 = (((*mm0.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                let k1 = (((*mm1.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                let k2 = (((*mm2.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                unsafe {
                    let v0 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc0, _mm512_maskz_loadu_ps(rem_mask, p0.add(j)), sh0),
                        _mm512_mask_blend_ps(k0, pm0_v, pm1_v),
                    );
                    let v1 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc1, _mm512_maskz_loadu_ps(rem_mask, p1.add(j)), sh1),
                        _mm512_mask_blend_ps(k1, pm0_v, pm1_v),
                    );
                    let v2 = _mm512_mul_ps(
                        _mm512_fmadd_ps(sc2, _mm512_maskz_loadu_ps(rem_mask, p2.add(j)), sh2),
                        _mm512_mask_blend_ps(k2, pm0_v, pm1_v),
                    );
                    _mm512_mask_storeu_ps(p0.add(j), rem_mask, v0);
                    _mm512_mask_storeu_ps(p1.add(j), rem_mask, v1);
                    _mm512_mask_storeu_ps(p2.add(j), rem_mask, v2);
                    a0 = _mm512_mask_add_ps(a0, rem_mask, a0, v0);
                    a1 = _mm512_mask_add_ps(a1, rem_mask, a1, v1);
                    a2 = _mm512_mask_add_ps(a2, rem_mask, a2, v2);
                }
            }
            return [
                _mm512_reduce_add_ps(a0),
                _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2),
            ];
        }

        while j + 16 <= n_states {
            let k = ((*mm0.get_unchecked(j >> 6) >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let em = _mm512_mask_blend_ps(k, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(_mm512_fmadd_ps(sc0, _mm512_loadu_ps(p0.add(j)), sh0), em);
                let v1 = _mm512_mul_ps(_mm512_fmadd_ps(sc1, _mm512_loadu_ps(p1.add(j)), sh1), em);
                let v2 = _mm512_mul_ps(_mm512_fmadd_ps(sc2, _mm512_loadu_ps(p2.add(j)), sh2), em);
                _mm512_storeu_ps(p0.add(j), v0);
                _mm512_storeu_ps(p1.add(j), v1);
                _mm512_storeu_ps(p2.add(j), v2);
                a0 = _mm512_add_ps(a0, v0);
                a1 = _mm512_add_ps(a1, v1);
                a2 = _mm512_add_ps(a2, v2);
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            let k = (((*mm0.get_unchecked(j >> 6) >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let em = _mm512_mask_blend_ps(k, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(
                    _mm512_fmadd_ps(sc0, _mm512_maskz_loadu_ps(rem_mask, p0.add(j)), sh0),
                    em,
                );
                let v1 = _mm512_mul_ps(
                    _mm512_fmadd_ps(sc1, _mm512_maskz_loadu_ps(rem_mask, p1.add(j)), sh1),
                    em,
                );
                let v2 = _mm512_mul_ps(
                    _mm512_fmadd_ps(sc2, _mm512_maskz_loadu_ps(rem_mask, p2.add(j)), sh2),
                    em,
                );
                _mm512_mask_storeu_ps(p0.add(j), rem_mask, v0);
                _mm512_mask_storeu_ps(p1.add(j), rem_mask, v1);
                _mm512_mask_storeu_ps(p2.add(j), rem_mask, v2);
                a0 = _mm512_mask_add_ps(a0, rem_mask, a0, v0);
                a1 = _mm512_mask_add_ps(a1, rem_mask, a1, v1);
                a2 = _mm512_mask_add_ps(a2, rem_mask, a2, v2);
            }
        }
        [
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bwd_lazy_update_3chains_avx2(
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
        let shifts_v = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let sc0 = _mm256_set1_ps(scales[0]);
        let sc1 = _mm256_set1_ps(scales[1]);
        let sc2 = _mm256_set1_ps(scales[2]);
        let sh0 = _mm256_set1_ps(shifts[0]);
        let sh1 = _mm256_set1_ps(shifts[1]);
        let sh2 = _mm256_set1_ps(shifts[2]);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let p0 = b0.as_mut_ptr();
        let p1 = b1.as_mut_ptr();
        let p2 = b2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 8 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let k0 = ((*mm0.get_unchecked(idx) >> off) & 0xFF) as i32;
                let k1 = ((*mm1.get_unchecked(idx) >> off) & 0xFF) as i32;
                let k2 = ((*mm2.get_unchecked(idx) >> off) & 0xFF) as i32;
                unsafe {
                    let v0 = _mm256_mul_ps(
                        _mm256_fmadd_ps(sc0, _mm256_loadu_ps(p0.add(j)), sh0),
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k0, shifts_v)),
                    );
                    let v1 = _mm256_mul_ps(
                        _mm256_fmadd_ps(sc1, _mm256_loadu_ps(p1.add(j)), sh1),
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k1, shifts_v)),
                    );
                    let v2 = _mm256_mul_ps(
                        _mm256_fmadd_ps(sc2, _mm256_loadu_ps(p2.add(j)), sh2),
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k2, shifts_v)),
                    );
                    _mm256_storeu_ps(p0.add(j), v0);
                    _mm256_storeu_ps(p1.add(j), v1);
                    _mm256_storeu_ps(p2.add(j), v2);
                    a0 = _mm256_add_ps(a0, v0);
                    a1 = _mm256_add_ps(a1, v1);
                    a2 = _mm256_add_ps(a2, v2);
                }
                j += 8;
            }
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            while j < n_states {
                let v0 = scales[0].mul_add(b0[j], shifts[0]) * if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                let v1 = scales[1].mul_add(b1[j], shifts[1]) * if bit_at(mm1, j) == 0 { pm0 } else { pm1 };
                let v2 = scales[2].mul_add(b2[j], shifts[2]) * if bit_at(mm2, j) == 0 { pm0 } else { pm1 };
                b0[j] = v0;
                b1[j] = v1;
                b2[j] = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
                j += 1;
            }
            return unsafe {
                [
                    hsum_avx2(a0) + ts0,
                    hsum_avx2(a1) + ts1,
                    hsum_avx2(a2) + ts2,
                ]
            };
        }

        while j + 8 <= n_states {
            let k0 = ((*mm0.get_unchecked(j >> 6) >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let em = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k0, shifts_v));
                let v0 = _mm256_mul_ps(_mm256_fmadd_ps(sc0, _mm256_loadu_ps(p0.add(j)), sh0), em);
                let v1 = _mm256_mul_ps(_mm256_fmadd_ps(sc1, _mm256_loadu_ps(p1.add(j)), sh1), em);
                let v2 = _mm256_mul_ps(_mm256_fmadd_ps(sc2, _mm256_loadu_ps(p2.add(j)), sh2), em);
                _mm256_storeu_ps(p0.add(j), v0);
                _mm256_storeu_ps(p1.add(j), v1);
                _mm256_storeu_ps(p2.add(j), v2);
                a0 = _mm256_add_ps(a0, v0);
                a1 = _mm256_add_ps(a1, v1);
                a2 = _mm256_add_ps(a2, v2);
            }
            j += 8;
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
        unsafe {
            [
                hsum_avx2(a0) + ts0,
                hsum_avx2(a1) + ts1,
                hsum_avx2(a2) + ts2,
            ]
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fwd_update_3chains_avx512(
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
        let pm0_v = _mm512_set1_ps(pm0);
        let pm1_v = _mm512_set1_ps(pm1);
        let sc0 = _mm512_set1_ps(scales[0]);
        let sc1 = _mm512_set1_ps(scales[1]);
        let sc2 = _mm512_set1_ps(scales[2]);
        let sh_v = _mm512_set1_ps(shift);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let p0 = f0.as_mut_ptr();
        let p1 = f1.as_mut_ptr();
        let p2 = f2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 16 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let k0 = ((*mm0.get_unchecked(idx) >> off) as u16) as __mmask16;
                let k1 = ((*mm1.get_unchecked(idx) >> off) as u16) as __mmask16;
                let k2 = ((*mm2.get_unchecked(idx) >> off) as u16) as __mmask16;
                unsafe {
                    let v0 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k0, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc0, _mm512_loadu_ps(p0.add(j)), sh_v),
                    );
                    let v1 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k1, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc1, _mm512_loadu_ps(p1.add(j)), sh_v),
                    );
                    let v2 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k2, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc2, _mm512_loadu_ps(p2.add(j)), sh_v),
                    );
                    _mm512_storeu_ps(p0.add(j), v0);
                    _mm512_storeu_ps(p1.add(j), v1);
                    _mm512_storeu_ps(p2.add(j), v2);
                    a0 = _mm512_add_ps(a0, v0);
                    a1 = _mm512_add_ps(a1, v1);
                    a2 = _mm512_add_ps(a2, v2);
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                let idx = j >> 6;
                let off = j & 63;
                let k0 = (((*mm0.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                let k1 = (((*mm1.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                let k2 = (((*mm2.get_unchecked(idx) >> off) as u16) as __mmask16) & rem_mask;
                unsafe {
                    let v0 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k0, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc0, _mm512_maskz_loadu_ps(rem_mask, p0.add(j)), sh_v),
                    );
                    let v1 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k1, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc1, _mm512_maskz_loadu_ps(rem_mask, p1.add(j)), sh_v),
                    );
                    let v2 = _mm512_mul_ps(
                        _mm512_mask_blend_ps(k2, pm0_v, pm1_v),
                        _mm512_fmadd_ps(sc2, _mm512_maskz_loadu_ps(rem_mask, p2.add(j)), sh_v),
                    );
                    _mm512_mask_storeu_ps(p0.add(j), rem_mask, v0);
                    _mm512_mask_storeu_ps(p1.add(j), rem_mask, v1);
                    _mm512_mask_storeu_ps(p2.add(j), rem_mask, v2);
                    a0 = _mm512_mask_add_ps(a0, rem_mask, a0, v0);
                    a1 = _mm512_mask_add_ps(a1, rem_mask, a1, v1);
                    a2 = _mm512_mask_add_ps(a2, rem_mask, a2, v2);
                }
            }
            return [
                _mm512_reduce_add_ps(a0),
                _mm512_reduce_add_ps(a1),
                _mm512_reduce_add_ps(a2),
            ];
        }

        while j + 16 <= n_states {
            let k = ((*mm0.get_unchecked(j >> 6) >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let em = _mm512_mask_blend_ps(k, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(em, _mm512_fmadd_ps(sc0, _mm512_loadu_ps(p0.add(j)), sh_v));
                let v1 = _mm512_mul_ps(em, _mm512_fmadd_ps(sc1, _mm512_loadu_ps(p1.add(j)), sh_v));
                let v2 = _mm512_mul_ps(em, _mm512_fmadd_ps(sc2, _mm512_loadu_ps(p2.add(j)), sh_v));
                _mm512_storeu_ps(p0.add(j), v0);
                _mm512_storeu_ps(p1.add(j), v1);
                _mm512_storeu_ps(p2.add(j), v2);
                a0 = _mm512_add_ps(a0, v0);
                a1 = _mm512_add_ps(a1, v1);
                a2 = _mm512_add_ps(a2, v2);
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            let k = (((*mm0.get_unchecked(j >> 6) >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let em = _mm512_mask_blend_ps(k, pm0_v, pm1_v);
                let v0 = _mm512_mul_ps(
                    em,
                    _mm512_fmadd_ps(sc0, _mm512_maskz_loadu_ps(rem_mask, p0.add(j)), sh_v),
                );
                let v1 = _mm512_mul_ps(
                    em,
                    _mm512_fmadd_ps(sc1, _mm512_maskz_loadu_ps(rem_mask, p1.add(j)), sh_v),
                );
                let v2 = _mm512_mul_ps(
                    em,
                    _mm512_fmadd_ps(sc2, _mm512_maskz_loadu_ps(rem_mask, p2.add(j)), sh_v),
                );
                _mm512_mask_storeu_ps(p0.add(j), rem_mask, v0);
                _mm512_mask_storeu_ps(p1.add(j), rem_mask, v1);
                _mm512_mask_storeu_ps(p2.add(j), rem_mask, v2);
                a0 = _mm512_mask_add_ps(a0, rem_mask, a0, v0);
                a1 = _mm512_mask_add_ps(a1, rem_mask, a1, v1);
                a2 = _mm512_mask_add_ps(a2, rem_mask, a2, v2);
            }
        }
        [
            _mm512_reduce_add_ps(a0),
            _mm512_reduce_add_ps(a1),
            _mm512_reduce_add_ps(a2),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn fwd_update_3chains_avx2(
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
        let shifts_v = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let pm0_v = _mm256_set1_ps(pm0);
        let pm1_v = _mm256_set1_ps(pm1);
        let sc0 = _mm256_set1_ps(scales[0]);
        let sc1 = _mm256_set1_ps(scales[1]);
        let sc2 = _mm256_set1_ps(scales[2]);
        let sh_v = _mm256_set1_ps(shift);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let p0 = f0.as_mut_ptr();
        let p1 = f1.as_mut_ptr();
        let p2 = f2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 8 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let k0 = ((*mm0.get_unchecked(idx) >> off) & 0xFF) as i32;
                let k1 = ((*mm1.get_unchecked(idx) >> off) & 0xFF) as i32;
                let k2 = ((*mm2.get_unchecked(idx) >> off) & 0xFF) as i32;
                unsafe {
                    let v0 = _mm256_mul_ps(
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k0, shifts_v)),
                        _mm256_fmadd_ps(sc0, _mm256_loadu_ps(p0.add(j)), sh_v),
                    );
                    let v1 = _mm256_mul_ps(
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k1, shifts_v)),
                        _mm256_fmadd_ps(sc1, _mm256_loadu_ps(p1.add(j)), sh_v),
                    );
                    let v2 = _mm256_mul_ps(
                        _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k2, shifts_v)),
                        _mm256_fmadd_ps(sc2, _mm256_loadu_ps(p2.add(j)), sh_v),
                    );
                    _mm256_storeu_ps(p0.add(j), v0);
                    _mm256_storeu_ps(p1.add(j), v1);
                    _mm256_storeu_ps(p2.add(j), v2);
                    a0 = _mm256_add_ps(a0, v0);
                    a1 = _mm256_add_ps(a1, v1);
                    a2 = _mm256_add_ps(a2, v2);
                }
                j += 8;
            }
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            while j < n_states {
                let v0 = if bit_at(mm0, j) == 0 { pm0 } else { pm1 } * scales[0].mul_add(f0[j], shift);
                let v1 = if bit_at(mm1, j) == 0 { pm0 } else { pm1 } * scales[1].mul_add(f1[j], shift);
                let v2 = if bit_at(mm2, j) == 0 { pm0 } else { pm1 } * scales[2].mul_add(f2[j], shift);
                f0[j] = v0;
                f1[j] = v1;
                f2[j] = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
                j += 1;
            }
            return unsafe {
                [
                    hsum_avx2(a0) + ts0,
                    hsum_avx2(a1) + ts1,
                    hsum_avx2(a2) + ts2,
                ]
            };
        }

        while j + 8 <= n_states {
            let k0 = ((*mm0.get_unchecked(j >> 6) >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let em = _mm256_blendv_ps(pm0_v, pm1_v, expand_byte_mask_avx2(k0, shifts_v));
                let v0 = _mm256_mul_ps(em, _mm256_fmadd_ps(sc0, _mm256_loadu_ps(p0.add(j)), sh_v));
                let v1 = _mm256_mul_ps(em, _mm256_fmadd_ps(sc1, _mm256_loadu_ps(p1.add(j)), sh_v));
                let v2 = _mm256_mul_ps(em, _mm256_fmadd_ps(sc2, _mm256_loadu_ps(p2.add(j)), sh_v));
                _mm256_storeu_ps(p0.add(j), v0);
                _mm256_storeu_ps(p1.add(j), v1);
                _mm256_storeu_ps(p2.add(j), v2);
                a0 = _mm256_add_ps(a0, v0);
                a1 = _mm256_add_ps(a1, v1);
                a2 = _mm256_add_ps(a2, v2);
            }
            j += 8;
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
        unsafe {
            [
                hsum_avx2(a0) + ts0,
                hsum_avx2(a1) + ts1,
                hsum_avx2(a2) + ts2,
            ]
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::bit_at;
    use ::core::arch::aarch64::*;

    const M0: [u32; 4] = [1, 2, 4, 8];
    const M1: [u32; 4] = [16, 32, 64, 128];
    const M2: [u32; 4] = [256, 512, 1024, 2048];
    const M3: [u32; 4] = [4096, 8192, 16384, 32768];

    #[target_feature(enable = "neon")]
    pub unsafe fn fwd_update_bits_neon(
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

        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };

        let shift_v = vdupq_n_f32(shift);
        let scale_v = vdupq_n_f32(scale);
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);

        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;

        let ptr = fwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
            unsafe {
                let f0 = vld1q_f32(ptr.add(j));
                let f1 = vld1q_f32(ptr.add(j + 4));
                let f2 = vld1q_f32(ptr.add(j + 8));
                let f3 = vld1q_f32(ptr.add(j + 12));
                let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, f0));
                let v1 = vmulq_f32(em1, vfmaq_f32(shift_v, scale_v, f1));
                let v2 = vmulq_f32(em2, vfmaq_f32(shift_v, scale_v, f2));
                let v3 = vmulq_f32(em3, vfmaq_f32(shift_v, scale_v, f3));
                vst1q_f32(ptr.add(j), v0);
                vst1q_f32(ptr.add(j + 4), v1);
                vst1q_f32(ptr.add(j + 8), v2);
                vst1q_f32(ptr.add(j + 12), v3);
                acc0 = vaddq_f32(acc0, v0);
                acc1 = vaddq_f32(acc1, v1);
                acc2 = vaddq_f32(acc2, v2);
                acc3 = vaddq_f32(acc3, v3);
            }
            j += 16;
        }
        while j + 4 <= n_states {
            let w4 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
            unsafe {
                let f0 = vld1q_f32(ptr.add(j));
                let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, f0));
                vst1q_f32(ptr.add(j), v0);
                acc0 = vaddq_f32(acc0, v0);
            }
            j += 4;
        }

        let mut tail_sum = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = em * scale.mul_add(fwd[j], shift);
            fwd[j] = v;
            tail_sum += v;
            j += 1;
        }

        vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + tail_sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn bwd_update_bits_neon(
        bwd: &mut [f32],
        p_switch: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];

        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };

        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;

        let ptr = bwd.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(vld1q_f32(ptr.add(j)), em0);
                let v1 = vmulq_f32(vld1q_f32(ptr.add(j + 4)), em1);
                let v2 = vmulq_f32(vld1q_f32(ptr.add(j + 8)), em2);
                let v3 = vmulq_f32(vld1q_f32(ptr.add(j + 12)), em3);
                vst1q_f32(ptr.add(j), v0);
                vst1q_f32(ptr.add(j + 4), v1);
                vst1q_f32(ptr.add(j + 8), v2);
                vst1q_f32(ptr.add(j + 12), v3);
                acc0 = vaddq_f32(acc0, v0);
                acc1 = vaddq_f32(acc1, v1);
                acc2 = vaddq_f32(acc2, v2);
                acc3 = vaddq_f32(acc3, v3);
            }
            j += 16;
        }
        while j + 4 <= n_states {
            let w4 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(vld1q_f32(ptr.add(j)), em0);
                vst1q_f32(ptr.add(j), v0);
                acc0 = vaddq_f32(acc0, v0);
            }
            j += 4;
        }
        let mut tail_sum = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = bwd[j] * em;
            bwd[j] = v;
            tail_sum += v;
            j += 1;
        }

        let sum =
            vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + tail_sum;
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / sum;
        let shift_v = vdupq_n_f32(shift);
        let scale_v = vdupq_n_f32(scale);

        let mut j = 0usize;
        while j + 16 <= n_states {
            unsafe {
                let b0 = vld1q_f32(ptr.add(j));
                let b1 = vld1q_f32(ptr.add(j + 4));
                let b2 = vld1q_f32(ptr.add(j + 8));
                let b3 = vld1q_f32(ptr.add(j + 12));
                vst1q_f32(ptr.add(j), vfmaq_f32(shift_v, scale_v, b0));
                vst1q_f32(ptr.add(j + 4), vfmaq_f32(shift_v, scale_v, b1));
                vst1q_f32(ptr.add(j + 8), vfmaq_f32(shift_v, scale_v, b2));
                vst1q_f32(ptr.add(j + 12), vfmaq_f32(shift_v, scale_v, b3));
            }
            j += 16;
        }
        while j + 4 <= n_states {
            unsafe {
                let b0 = vld1q_f32(ptr.add(j));
                vst1q_f32(ptr.add(j), vfmaq_f32(shift_v, scale_v, b0));
            }
            j += 4;
        }
        while j < n_states {
            bwd[j] = scale.mul_add(bwd[j], shift);
            j += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot4_neon(
        f1: &[f32],
        f2: &[f32],
        b1: &[f32],
        b2: &[f32],
        n: usize,
    ) -> (f32, f32, f32, f32) {
        let mut a11_0 = vdupq_n_f32(0.0);
        let mut a11_1 = a11_0;
        let mut a11_2 = a11_0;
        let mut a11_3 = a11_0;
        let mut a12_0 = a11_0;
        let mut a12_1 = a11_0;
        let mut a12_2 = a11_0;
        let mut a12_3 = a11_0;
        let mut a21_0 = a11_0;
        let mut a21_1 = a11_0;
        let mut a21_2 = a11_0;
        let mut a21_3 = a11_0;
        let mut a22_0 = a11_0;
        let mut a22_1 = a11_0;
        let mut a22_2 = a11_0;
        let mut a22_3 = a11_0;

        let pf1 = f1.as_ptr();
        let pf2 = f2.as_ptr();
        let pb1 = b1.as_ptr();
        let pb2 = b2.as_ptr();

        let mut k = 0usize;
        while k + 16 <= n {
            unsafe {
                let vf1 = vld1q_f32(pf1.add(k));
                let vf2 = vld1q_f32(pf2.add(k));
                let vb1 = vld1q_f32(pb1.add(k));
                let vb2 = vld1q_f32(pb2.add(k));
                a11_0 = vfmaq_f32(a11_0, vf1, vb1);
                a12_0 = vfmaq_f32(a12_0, vf1, vb2);
                a21_0 = vfmaq_f32(a21_0, vf2, vb1);
                a22_0 = vfmaq_f32(a22_0, vf2, vb2);

                let vf1 = vld1q_f32(pf1.add(k + 4));
                let vf2 = vld1q_f32(pf2.add(k + 4));
                let vb1 = vld1q_f32(pb1.add(k + 4));
                let vb2 = vld1q_f32(pb2.add(k + 4));
                a11_1 = vfmaq_f32(a11_1, vf1, vb1);
                a12_1 = vfmaq_f32(a12_1, vf1, vb2);
                a21_1 = vfmaq_f32(a21_1, vf2, vb1);
                a22_1 = vfmaq_f32(a22_1, vf2, vb2);

                let vf1 = vld1q_f32(pf1.add(k + 8));
                let vf2 = vld1q_f32(pf2.add(k + 8));
                let vb1 = vld1q_f32(pb1.add(k + 8));
                let vb2 = vld1q_f32(pb2.add(k + 8));
                a11_2 = vfmaq_f32(a11_2, vf1, vb1);
                a12_2 = vfmaq_f32(a12_2, vf1, vb2);
                a21_2 = vfmaq_f32(a21_2, vf2, vb1);
                a22_2 = vfmaq_f32(a22_2, vf2, vb2);

                let vf1 = vld1q_f32(pf1.add(k + 12));
                let vf2 = vld1q_f32(pf2.add(k + 12));
                let vb1 = vld1q_f32(pb1.add(k + 12));
                let vb2 = vld1q_f32(pb2.add(k + 12));
                a11_3 = vfmaq_f32(a11_3, vf1, vb1);
                a12_3 = vfmaq_f32(a12_3, vf1, vb2);
                a21_3 = vfmaq_f32(a21_3, vf2, vb1);
                a22_3 = vfmaq_f32(a22_3, vf2, vb2);
            }
            k += 16;
        }
        while k + 4 <= n {
            unsafe {
                let vf1 = vld1q_f32(pf1.add(k));
                let vf2 = vld1q_f32(pf2.add(k));
                let vb1 = vld1q_f32(pb1.add(k));
                let vb2 = vld1q_f32(pb2.add(k));
                a11_0 = vfmaq_f32(a11_0, vf1, vb1);
                a12_0 = vfmaq_f32(a12_0, vf1, vb2);
                a21_0 = vfmaq_f32(a21_0, vf2, vb1);
                a22_0 = vfmaq_f32(a22_0, vf2, vb2);
            }
            k += 4;
        }

        let mut p11 = vaddvq_f32(vaddq_f32(vaddq_f32(a11_0, a11_1), vaddq_f32(a11_2, a11_3)));
        let mut p12 = vaddvq_f32(vaddq_f32(vaddq_f32(a12_0, a12_1), vaddq_f32(a12_2, a12_3)));
        let mut p21 = vaddvq_f32(vaddq_f32(vaddq_f32(a21_0, a21_1), vaddq_f32(a21_2, a21_3)));
        let mut p22 = vaddvq_f32(vaddq_f32(vaddq_f32(a22_0, a22_1), vaddq_f32(a22_2, a22_3)));
        while k < n {
            let vf1 = f1[k];
            let vf2 = f2[k];
            let vb1 = b1[k];
            let vb2 = b2[k];
            p11 = vf1.mul_add(vb1, p11);
            p12 = vf1.mul_add(vb2, p12);
            p21 = vf2.mul_add(vb1, p21);
            p22 = vf2.mul_add(vb2, p22);
            k += 1;
        }
        (p11, p12, p21, p22)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn em_fwd_step_bits_neon(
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

        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };

        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let shift_v = vdupq_n_f32(shift);
        let scale_v = vdupq_n_f32(scale);
        let zero_v = vdupq_n_f32(0.0);

        let mut fwd_acc0 = zero_v;
        let mut fwd_acc1 = zero_v;
        let mut joint_acc0 = zero_v;
        let mut joint_acc1 = zero_v;
        let mut state_acc0 = zero_v;
        let mut state_acc1 = zero_v;
        let mut mm_acc0 = zero_v;
        let mut mm_acc1 = zero_v;

        let pf = fwd.as_mut_ptr();
        let pb = bwd_m.as_ptr();
        let mut k = 0usize;
        while k + 16 <= n_states {
            let w16 = unsafe { ((*mismatch_bits.get_unchecked(k >> 6) >> (k & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let mask0 = vtstq_u32(wv, m0_bits);
            let mask1 = vtstq_u32(wv, m1_bits);
            let mask2 = vtstq_u32(wv, m2_bits);
            let mask3 = vtstq_u32(wv, m3_bits);

            unsafe {
                let fk0 = vld1q_f32(pf.add(k));
                let bk0 = vld1q_f32(pb.add(k));
                let em0 = vbslq_f32(mask0, pm1_v, pm0_v);
                joint_acc0 = vfmaq_f32(joint_acc0, vmulq_f32(fk0, bk0), em0);
                let nf0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, fk0));
                vst1q_f32(pf.add(k), nf0);
                fwd_acc0 = vaddq_f32(fwd_acc0, nf0);
                let sp0 = vmulq_f32(nf0, bk0);
                state_acc0 = vaddq_f32(state_acc0, sp0);
                mm_acc0 = vaddq_f32(mm_acc0, vbslq_f32(mask0, sp0, zero_v));

                let fk1 = vld1q_f32(pf.add(k + 4));
                let bk1 = vld1q_f32(pb.add(k + 4));
                let em1 = vbslq_f32(mask1, pm1_v, pm0_v);
                joint_acc1 = vfmaq_f32(joint_acc1, vmulq_f32(fk1, bk1), em1);
                let nf1 = vmulq_f32(em1, vfmaq_f32(shift_v, scale_v, fk1));
                vst1q_f32(pf.add(k + 4), nf1);
                fwd_acc1 = vaddq_f32(fwd_acc1, nf1);
                let sp1 = vmulq_f32(nf1, bk1);
                state_acc1 = vaddq_f32(state_acc1, sp1);
                mm_acc1 = vaddq_f32(mm_acc1, vbslq_f32(mask1, sp1, zero_v));

                let fk2 = vld1q_f32(pf.add(k + 8));
                let bk2 = vld1q_f32(pb.add(k + 8));
                let em2 = vbslq_f32(mask2, pm1_v, pm0_v);
                joint_acc0 = vfmaq_f32(joint_acc0, vmulq_f32(fk2, bk2), em2);
                let nf2 = vmulq_f32(em2, vfmaq_f32(shift_v, scale_v, fk2));
                vst1q_f32(pf.add(k + 8), nf2);
                fwd_acc0 = vaddq_f32(fwd_acc0, nf2);
                let sp2 = vmulq_f32(nf2, bk2);
                state_acc0 = vaddq_f32(state_acc0, sp2);
                mm_acc0 = vaddq_f32(mm_acc0, vbslq_f32(mask2, sp2, zero_v));

                let fk3 = vld1q_f32(pf.add(k + 12));
                let bk3 = vld1q_f32(pb.add(k + 12));
                let em3 = vbslq_f32(mask3, pm1_v, pm0_v);
                joint_acc1 = vfmaq_f32(joint_acc1, vmulq_f32(fk3, bk3), em3);
                let nf3 = vmulq_f32(em3, vfmaq_f32(shift_v, scale_v, fk3));
                vst1q_f32(pf.add(k + 12), nf3);
                fwd_acc1 = vaddq_f32(fwd_acc1, nf3);
                let sp3 = vmulq_f32(nf3, bk3);
                state_acc1 = vaddq_f32(state_acc1, sp3);
                mm_acc1 = vaddq_f32(mm_acc1, vbslq_f32(mask3, sp3, zero_v));
            }
            k += 16;
        }
        while k + 4 <= n_states {
            let w4 = unsafe { ((*mismatch_bits.get_unchecked(k >> 6) >> (k & 63)) & 0xF) as u32 };
            let mask0 = vtstq_u32(vdupq_n_u32(w4), m0_bits);
            unsafe {
                let fk0 = vld1q_f32(pf.add(k));
                let bk0 = vld1q_f32(pb.add(k));
                let em0 = vbslq_f32(mask0, pm1_v, pm0_v);
                joint_acc0 = vfmaq_f32(joint_acc0, vmulq_f32(fk0, bk0), em0);
                let nf0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, fk0));
                vst1q_f32(pf.add(k), nf0);
                fwd_acc0 = vaddq_f32(fwd_acc0, nf0);
                let sp0 = vmulq_f32(nf0, bk0);
                state_acc0 = vaddq_f32(state_acc0, sp0);
                mm_acc0 = vaddq_f32(mm_acc0, vbslq_f32(mask0, sp0, zero_v));
            }
            k += 4;
        }

        let mut fwd_ts = 0.0f32;
        let mut joint_ts = 0.0f32;
        let mut state_ts = 0.0f32;
        let mut mm_ts = 0.0f32;
        while k < n_states {
            let mm = bit_at(mismatch_bits, k);
            let em = if mm == 0 { pm0 } else { pm1 };
            let fk = fwd[k];
            let bk = bwd_m[k];
            joint_ts += fk * bk * em;
            let new_fk = em * scale.mul_add(fk, shift);
            fwd[k] = new_fk;
            fwd_ts += new_fk;
            let sp = new_fk * bk;
            state_ts += sp;
            if mm != 0 {
                mm_ts += sp;
            }
            k += 1;
        }

        (
            vaddvq_f32(vaddq_f32(fwd_acc0, fwd_acc1)) + fwd_ts,
            (vaddvq_f32(vaddq_f32(joint_acc0, joint_acc1)) + joint_ts) * no_switch_scale,
            vaddvq_f32(vaddq_f32(state_acc0, state_acc1)) + state_ts,
            vaddvq_f32(vaddq_f32(mm_acc0, mm_acc1)) + mm_ts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn stage2_run_fwd_bits_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let ptr = probs.as_mut_ptr();

        let mut last_sum = {
            let bits0 = &mismatch_bits[..bit_stride];
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = acc0;
            let mut acc2 = acc0;
            let mut acc3 = acc0;
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w16 = unsafe { ((*bits0.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
                let wv = vdupq_n_u32(w16);
                let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
                let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
                let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
                let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
                unsafe {
                    vst1q_f32(ptr.add(j), em0);
                    vst1q_f32(ptr.add(j + 4), em1);
                    vst1q_f32(ptr.add(j + 8), em2);
                    vst1q_f32(ptr.add(j + 12), em3);
                }
                acc0 = vaddq_f32(acc0, em0);
                acc1 = vaddq_f32(acc1, em1);
                acc2 = vaddq_f32(acc2, em2);
                acc3 = vaddq_f32(acc3, em3);
                j += 16;
            }
            while j + 4 <= n_states {
                let w4 = unsafe { ((*bits0.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
                let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
                unsafe { vst1q_f32(ptr.add(j), em0) };
                acc0 = vaddq_f32(acc0, em0);
                j += 4;
            }
            let mut ts = 0.0f32;
            while j < n_states {
                let v = if bit_at(bits0, j) == 0 { pm0 } else { pm1 };
                probs[j] = v;
                ts += v;
                j += 1;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + ts
        };

        for m in 1..n_markers {
            let p_rec = p_recomb[m];
            let shift = p_rec / (n_states as f32);
            let scale = (1.0f32 - p_rec) / last_sum;
            let shift_v = vdupq_n_f32(shift);
            let scale_v = vdupq_n_f32(scale);
            let prev_ptr = unsafe { ptr.add((m - 1) * val_stride) };
            let cur_ptr = unsafe { ptr.add(m * val_stride) };
            let bits_m = &mismatch_bits[m * bit_stride..(m + 1) * bit_stride];

            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = acc0;
            let mut acc2 = acc0;
            let mut acc3 = acc0;
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w16 =
                    unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
                let wv = vdupq_n_u32(w16);
                let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
                let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
                let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
                let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j))));
                    let v1 =
                        vmulq_f32(em1, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j + 4))));
                    let v2 =
                        vmulq_f32(em2, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j + 8))));
                    let v3 = vmulq_f32(
                        em3,
                        vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j + 12))),
                    );
                    vst1q_f32(cur_ptr.add(j), v0);
                    vst1q_f32(cur_ptr.add(j + 4), v1);
                    vst1q_f32(cur_ptr.add(j + 8), v2);
                    vst1q_f32(cur_ptr.add(j + 12), v3);
                    acc0 = vaddq_f32(acc0, v0);
                    acc1 = vaddq_f32(acc1, v1);
                    acc2 = vaddq_f32(acc2, v2);
                    acc3 = vaddq_f32(acc3, v3);
                }
                j += 16;
            }
            while j + 4 <= n_states {
                let w4 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
                let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j))));
                    vst1q_f32(cur_ptr.add(j), v0);
                    acc0 = vaddq_f32(acc0, v0);
                }
                j += 4;
            }
            let mut ts = 0.0f32;
            while j < n_states {
                let em = if bit_at(bits_m, j) == 0 { pm0 } else { pm1 };
                let v = unsafe { em * scale.mul_add(*prev_ptr.add(j), shift) };
                unsafe { *cur_ptr.add(j) = v };
                ts += v;
                j += 1;
            }
            last_sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + ts;
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn stage2_run_bwd_bits_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        bwd[..n_states].fill(1.0f32 / (n_states as f32));
        let bptr = bwd.as_mut_ptr();
        let pptr = probs.as_mut_ptr();

        for m in (0..n_markers - 1).rev() {
            let m_p1 = m + 1;
            let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];
            let mut bwd_acc0 = vdupq_n_f32(0.0);
            let mut bwd_acc1 = bwd_acc0;
            let mut bwd_acc2 = bwd_acc0;
            let mut bwd_acc3 = bwd_acc0;
            let mut j = 0usize;
            while j + 16 <= n_states {
                let w16 =
                    unsafe { ((*bits_p1.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
                let wv = vdupq_n_u32(w16);
                let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
                let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
                let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
                let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(vld1q_f32(bptr.add(j)), em0);
                    let v1 = vmulq_f32(vld1q_f32(bptr.add(j + 4)), em1);
                    let v2 = vmulq_f32(vld1q_f32(bptr.add(j + 8)), em2);
                    let v3 = vmulq_f32(vld1q_f32(bptr.add(j + 12)), em3);
                    vst1q_f32(bptr.add(j), v0);
                    vst1q_f32(bptr.add(j + 4), v1);
                    vst1q_f32(bptr.add(j + 8), v2);
                    vst1q_f32(bptr.add(j + 12), v3);
                    bwd_acc0 = vaddq_f32(bwd_acc0, v0);
                    bwd_acc1 = vaddq_f32(bwd_acc1, v1);
                    bwd_acc2 = vaddq_f32(bwd_acc2, v2);
                    bwd_acc3 = vaddq_f32(bwd_acc3, v3);
                }
                j += 16;
            }
            while j + 4 <= n_states {
                let w4 = unsafe { ((*bits_p1.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
                let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(vld1q_f32(bptr.add(j)), em0);
                    vst1q_f32(bptr.add(j), v0);
                    bwd_acc0 = vaddq_f32(bwd_acc0, v0);
                }
                j += 4;
            }
            let mut bwd_ts = 0.0f32;
            while j < n_states {
                let em = if bit_at(bits_p1, j) == 0 { pm0 } else { pm1 };
                let v = bwd[j] * em;
                bwd[j] = v;
                bwd_ts += v;
                j += 1;
            }
            let sum = vaddvq_f32(vaddq_f32(
                vaddq_f32(bwd_acc0, bwd_acc1),
                vaddq_f32(bwd_acc2, bwd_acc3),
            )) + bwd_ts;

            let p_rec = p_recomb[m_p1];
            let scale = (1.0f32 - p_rec) / sum;
            let shift = p_rec / (n_states as f32);
            let scale_v = vdupq_n_f32(scale);
            let shift_v = vdupq_n_f32(shift);
            let cur_ptr = unsafe { pptr.add(m * val_stride) };

            let mut state_acc0 = vdupq_n_f32(0.0);
            let mut state_acc1 = state_acc0;
            let mut state_acc2 = state_acc0;
            let mut state_acc3 = state_acc0;
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    let nb0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                    let nb1 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 4)));
                    let nb2 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 8)));
                    let nb3 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 12)));
                    vst1q_f32(bptr.add(j), nb0);
                    vst1q_f32(bptr.add(j + 4), nb1);
                    vst1q_f32(bptr.add(j + 8), nb2);
                    vst1q_f32(bptr.add(j + 12), nb3);
                    let p0 = vmulq_f32(vld1q_f32(cur_ptr.add(j)), nb0);
                    let p1 = vmulq_f32(vld1q_f32(cur_ptr.add(j + 4)), nb1);
                    let p2 = vmulq_f32(vld1q_f32(cur_ptr.add(j + 8)), nb2);
                    let p3 = vmulq_f32(vld1q_f32(cur_ptr.add(j + 12)), nb3);
                    vst1q_f32(cur_ptr.add(j), p0);
                    vst1q_f32(cur_ptr.add(j + 4), p1);
                    vst1q_f32(cur_ptr.add(j + 8), p2);
                    vst1q_f32(cur_ptr.add(j + 12), p3);
                    state_acc0 = vaddq_f32(state_acc0, p0);
                    state_acc1 = vaddq_f32(state_acc1, p1);
                    state_acc2 = vaddq_f32(state_acc2, p2);
                    state_acc3 = vaddq_f32(state_acc3, p3);
                }
                j += 16;
            }
            while j + 4 <= n_states {
                unsafe {
                    let nb0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                    vst1q_f32(bptr.add(j), nb0);
                    let p0 = vmulq_f32(vld1q_f32(cur_ptr.add(j)), nb0);
                    vst1q_f32(cur_ptr.add(j), p0);
                    state_acc0 = vaddq_f32(state_acc0, p0);
                }
                j += 4;
            }
            let mut state_ts = 0.0f32;
            while j < n_states {
                let nb = scale.mul_add(bwd[j], shift);
                bwd[j] = nb;
                unsafe {
                    let post = (*cur_ptr.add(j)) * nb;
                    *cur_ptr.add(j) = post;
                    state_ts += post;
                }
                j += 1;
            }

            let inv_sum = 1.0f32
                / (vaddvq_f32(vaddq_f32(
                    vaddq_f32(state_acc0, state_acc1),
                    vaddq_f32(state_acc2, state_acc3),
                )) + state_ts);
            let inv_v = vdupq_n_f32(inv_sum);
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    vst1q_f32(cur_ptr.add(j), vmulq_f32(vld1q_f32(cur_ptr.add(j)), inv_v));
                    vst1q_f32(
                        cur_ptr.add(j + 4),
                        vmulq_f32(vld1q_f32(cur_ptr.add(j + 4)), inv_v),
                    );
                    vst1q_f32(
                        cur_ptr.add(j + 8),
                        vmulq_f32(vld1q_f32(cur_ptr.add(j + 8)), inv_v),
                    );
                    vst1q_f32(
                        cur_ptr.add(j + 12),
                        vmulq_f32(vld1q_f32(cur_ptr.add(j + 12)), inv_v),
                    );
                }
                j += 16;
            }
            while j + 4 <= n_states {
                unsafe {
                    vst1q_f32(cur_ptr.add(j), vmulq_f32(vld1q_f32(cur_ptr.add(j)), inv_v));
                }
                j += 4;
            }
            while j < n_states {
                unsafe { *cur_ptr.add(j) *= inv_sum };
                j += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn materialize_bwd_lazy_neon(
        raw: &[f32],
        scale: f32,
        shift: f32,
        dst: &mut [f32],
        n_states: usize,
    ) {
        let rptr = raw.as_ptr();
        let dptr = dst.as_mut_ptr();
        let sc_v = vdupq_n_f32(scale);
        let sh_v = vdupq_n_f32(shift);
        let mut j = 0usize;
        while j + 16 <= n_states {
            unsafe {
                vst1q_f32(dptr.add(j), vfmaq_f32(sh_v, sc_v, vld1q_f32(rptr.add(j))));
                vst1q_f32(
                    dptr.add(j + 4),
                    vfmaq_f32(sh_v, sc_v, vld1q_f32(rptr.add(j + 4))),
                );
                vst1q_f32(
                    dptr.add(j + 8),
                    vfmaq_f32(sh_v, sc_v, vld1q_f32(rptr.add(j + 8))),
                );
                vst1q_f32(
                    dptr.add(j + 12),
                    vfmaq_f32(sh_v, sc_v, vld1q_f32(rptr.add(j + 12))),
                );
            }
            j += 16;
        }
        while j + 4 <= n_states {
            unsafe {
                vst1q_f32(dptr.add(j), vfmaq_f32(sh_v, sc_v, vld1q_f32(rptr.add(j))));
            }
            j += 4;
        }
        while j < n_states {
            dst[j] = scale.mul_add(raw[j], shift);
            j += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn bwd_lazy_update_bits_neon(
        raw: &mut [f32],
        scale: f32,
        shift: f32,
        p_mismatch: &[f32; 2],
        mismatch_bits: &[u64],
        n_states: usize,
    ) -> f32 {
        let pm0 = p_mismatch[0];
        let pm1 = p_mismatch[1];
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let sc_v = vdupq_n_f32(scale);
        let sh_v = vdupq_n_f32(shift);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;
        let ptr = raw.as_mut_ptr();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), pm1_v, pm0_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), pm1_v, pm0_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), pm1_v, pm0_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(vfmaq_f32(sh_v, sc_v, vld1q_f32(ptr.add(j))), em0);
                let v1 = vmulq_f32(vfmaq_f32(sh_v, sc_v, vld1q_f32(ptr.add(j + 4))), em1);
                let v2 = vmulq_f32(vfmaq_f32(sh_v, sc_v, vld1q_f32(ptr.add(j + 8))), em2);
                let v3 = vmulq_f32(vfmaq_f32(sh_v, sc_v, vld1q_f32(ptr.add(j + 12))), em3);
                vst1q_f32(ptr.add(j), v0);
                vst1q_f32(ptr.add(j + 4), v1);
                vst1q_f32(ptr.add(j + 8), v2);
                vst1q_f32(ptr.add(j + 12), v3);
                acc0 = vaddq_f32(acc0, v0);
                acc1 = vaddq_f32(acc1, v1);
                acc2 = vaddq_f32(acc2, v2);
                acc3 = vaddq_f32(acc3, v3);
            }
            j += 16;
        }
        while j + 4 <= n_states {
            let w4 = unsafe { ((*mismatch_bits.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(vfmaq_f32(sh_v, sc_v, vld1q_f32(ptr.add(j))), em0);
                vst1q_f32(ptr.add(j), v0);
                acc0 = vaddq_f32(acc0, v0);
            }
            j += 4;
        }
        let mut ts = 0.0f32;
        while j < n_states {
            let em = if bit_at(mismatch_bits, j) == 0 {
                pm0
            } else {
                pm1
            };
            let v = scale.mul_add(raw[j], shift) * em;
            raw[j] = v;
            ts += v;
            j += 1;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + ts
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn bwd_lazy_update_3chains_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let sc0 = vdupq_n_f32(scales[0]);
        let sc1 = vdupq_n_f32(scales[1]);
        let sc2 = vdupq_n_f32(scales[2]);
        let sh0 = vdupq_n_f32(shifts[0]);
        let sh1 = vdupq_n_f32(shifts[1]);
        let sh2 = vdupq_n_f32(shifts[2]);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = a0;
        let mut a2 = a0;
        let p0 = b0.as_mut_ptr();
        let p1 = b1.as_mut_ptr();
        let p2 = b2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 4 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let w0 = unsafe { ((*mm0.get_unchecked(idx) >> off) & 0xF) as u32 };
                let w1 = unsafe { ((*mm1.get_unchecked(idx) >> off) & 0xF) as u32 };
                let w2 = unsafe { ((*mm2.get_unchecked(idx) >> off) & 0xF) as u32 };
                let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w0), m0_bits), pm1_v, pm0_v);
                let em1 = vbslq_f32(vtstq_u32(vdupq_n_u32(w1), m0_bits), pm1_v, pm0_v);
                let em2 = vbslq_f32(vtstq_u32(vdupq_n_u32(w2), m0_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(vfmaq_f32(sh0, sc0, vld1q_f32(p0.add(j))), em0);
                    let v1 = vmulq_f32(vfmaq_f32(sh1, sc1, vld1q_f32(p1.add(j))), em1);
                    let v2 = vmulq_f32(vfmaq_f32(sh2, sc2, vld1q_f32(p2.add(j))), em2);
                    vst1q_f32(p0.add(j), v0);
                    vst1q_f32(p1.add(j), v1);
                    vst1q_f32(p2.add(j), v2);
                    a0 = vaddq_f32(a0, v0);
                    a1 = vaddq_f32(a1, v1);
                    a2 = vaddq_f32(a2, v2);
                }
                j += 4;
            }
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            while j < n_states {
                let v0 = scales[0].mul_add(b0[j], shifts[0]) * if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                let v1 = scales[1].mul_add(b1[j], shifts[1]) * if bit_at(mm1, j) == 0 { pm0 } else { pm1 };
                let v2 = scales[2].mul_add(b2[j], shifts[2]) * if bit_at(mm2, j) == 0 { pm0 } else { pm1 };
                b0[j] = v0;
                b1[j] = v1;
                b2[j] = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
                j += 1;
            }
            return [
                vaddvq_f32(a0) + ts0,
                vaddvq_f32(a1) + ts1,
                vaddvq_f32(a2) + ts2,
            ];
        }

        while j + 4 <= n_states {
            let w0 = unsafe { ((*mm0.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em = vbslq_f32(vtstq_u32(vdupq_n_u32(w0), m0_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(vfmaq_f32(sh0, sc0, vld1q_f32(p0.add(j))), em);
                let v1 = vmulq_f32(vfmaq_f32(sh1, sc1, vld1q_f32(p1.add(j))), em);
                let v2 = vmulq_f32(vfmaq_f32(sh2, sc2, vld1q_f32(p2.add(j))), em);
                vst1q_f32(p0.add(j), v0);
                vst1q_f32(p1.add(j), v1);
                vst1q_f32(p2.add(j), v2);
                a0 = vaddq_f32(a0, v0);
                a1 = vaddq_f32(a1, v1);
                a2 = vaddq_f32(a2, v2);
            }
            j += 4;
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
            vaddvq_f32(a0) + ts0,
            vaddvq_f32(a1) + ts1,
            vaddvq_f32(a2) + ts2,
        ]
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn fwd_update_3chains_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let pm0_v = vdupq_n_f32(pm0);
        let pm1_v = vdupq_n_f32(pm1);
        let sc0 = vdupq_n_f32(scales[0]);
        let sc1 = vdupq_n_f32(scales[1]);
        let sc2 = vdupq_n_f32(scales[2]);
        let sh_v = vdupq_n_f32(shift);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = a0;
        let mut a2 = a0;
        let p0 = f0.as_mut_ptr();
        let p1 = f1.as_mut_ptr();
        let p2 = f2.as_mut_ptr();
        let mut j = 0usize;

        if let Some((mm1, mm2)) = mm12 {
            while j + 4 <= n_states {
                let idx = j >> 6;
                let off = j & 63;
                let w0 = unsafe { ((*mm0.get_unchecked(idx) >> off) & 0xF) as u32 };
                let w1 = unsafe { ((*mm1.get_unchecked(idx) >> off) & 0xF) as u32 };
                let w2 = unsafe { ((*mm2.get_unchecked(idx) >> off) & 0xF) as u32 };
                let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w0), m0_bits), pm1_v, pm0_v);
                let em1 = vbslq_f32(vtstq_u32(vdupq_n_u32(w1), m0_bits), pm1_v, pm0_v);
                let em2 = vbslq_f32(vtstq_u32(vdupq_n_u32(w2), m0_bits), pm1_v, pm0_v);
                unsafe {
                    let v0 = vmulq_f32(em0, vfmaq_f32(sh_v, sc0, vld1q_f32(p0.add(j))));
                    let v1 = vmulq_f32(em1, vfmaq_f32(sh_v, sc1, vld1q_f32(p1.add(j))));
                    let v2 = vmulq_f32(em2, vfmaq_f32(sh_v, sc2, vld1q_f32(p2.add(j))));
                    vst1q_f32(p0.add(j), v0);
                    vst1q_f32(p1.add(j), v1);
                    vst1q_f32(p2.add(j), v2);
                    a0 = vaddq_f32(a0, v0);
                    a1 = vaddq_f32(a1, v1);
                    a2 = vaddq_f32(a2, v2);
                }
                j += 4;
            }
            let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
            while j < n_states {
                let v0 = if bit_at(mm0, j) == 0 { pm0 } else { pm1 } * scales[0].mul_add(f0[j], shift);
                let v1 = if bit_at(mm1, j) == 0 { pm0 } else { pm1 } * scales[1].mul_add(f1[j], shift);
                let v2 = if bit_at(mm2, j) == 0 { pm0 } else { pm1 } * scales[2].mul_add(f2[j], shift);
                f0[j] = v0;
                f1[j] = v1;
                f2[j] = v2;
                ts0 += v0;
                ts1 += v1;
                ts2 += v2;
                j += 1;
            }
            return [
                vaddvq_f32(a0) + ts0,
                vaddvq_f32(a1) + ts1,
                vaddvq_f32(a2) + ts2,
            ];
        }

        while j + 4 <= n_states {
            let w0 = unsafe { ((*mm0.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em = vbslq_f32(vtstq_u32(vdupq_n_u32(w0), m0_bits), pm1_v, pm0_v);
            unsafe {
                let v0 = vmulq_f32(em, vfmaq_f32(sh_v, sc0, vld1q_f32(p0.add(j))));
                let v1 = vmulq_f32(em, vfmaq_f32(sh_v, sc1, vld1q_f32(p1.add(j))));
                let v2 = vmulq_f32(em, vfmaq_f32(sh_v, sc2, vld1q_f32(p2.add(j))));
                vst1q_f32(p0.add(j), v0);
                vst1q_f32(p1.add(j), v1);
                vst1q_f32(p2.add(j), v2);
                a0 = vaddq_f32(a0, v0);
                a1 = vaddq_f32(a1, v1);
                a2 = vaddq_f32(a2, v2);
            }
            j += 4;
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
            vaddvq_f32(a0) + ts0,
            vaddvq_f32(a1) + ts1,
            vaddvq_f32(a2) + ts2,
        ]
    }
}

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
            let sum_wide = portable::fwd_update_bits_wide(
                &mut fwd_wide,
                fwd_sum,
                p_switch,
                &p_mismatch,
                &mm_bits,
                n_states,
            );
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
            portable::bwd_update_bits_wide(
                &mut bwd_wide,
                p_switch,
                &p_mismatch,
                &mm_bits,
                n_states,
            );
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
            let (w11, w12, w21, w22) = portable::dot4_wide(&f1, &f2, &b1, &b2, n_states);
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
            let (fs2, js2, ss2, ms2) = portable::em_fwd_step_bits_wide(
                &mut em_fwd_wide,
                &b1,
                &mm_bits,
                n_states,
                shift,
                scale,
                no_switch_scale,
                &p_mismatch,
            );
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

            portable::stage2_run_fwd_bits_wide(
                &mut probs_wide,
                &mm_bits,
                &p_recomb,
                &p_mismatch,
                n_markers,
                n_states,
                val_stride,
                bit_stride,
            );
            portable::stage2_run_bwd_bits_wide(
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
                portable::bwd_update_bits_wide(&mut bwd_wide_ref, p_switch, &p_mismatch, &mm0, n_states);
                let ws1 = portable::bwd_lazy_update_bits_wide(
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
                let ws3 = portable::bwd_lazy_update_3chains_wide(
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
                w_fs3 = portable::fwd_update_3chains_wide(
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

            let mut mat_1 = vec![0.0f32; n_states];
            materialize_bwd_lazy_with_isa(&bwd_lazy, scale_1, shift_1, &mut mat_1, n_states, use_avx512);
            let mut mat_w = vec![0.0f32; n_states];
            portable::materialize_bwd_lazy_wide(&bwd_wide_lazy, w_sc, w_sh, &mut mat_w, n_states);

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
            portable::materialize_bwd_lazy_wide(&bwd_w3[0], w_sc3[0], w_sh3[0], &mut mat_w3, n_states);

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
