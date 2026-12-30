//! Forward and backward haploid Li & Stephens HMM update kernels,
//! matching `beagle5/phase/HmmUpdater.java`, with unified multi-ISA hardware SIMD
//! (`x86_64` runtime AVX-512 + AVX2+FMA baseline, `aarch64` NEON, and portable `wide::f32x8`).

pub use crate::core::simd::has_avx512;
use crate::core::simd::{dispatch_f32_simd, instantiate_f32_simd};

#[inline(always)]
fn bit_at(bits: &[u64], j: usize) -> u64 {
    (bits[j >> 6] >> (j & 63)) & 1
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
        affine_emit_update_bits(
            &mut fwd[..n_states],
            (1.0f32 - p_switch) / fwd_sum,
            p_switch / (n_states as f32),
            p_mismatch,
            mismatch_bits,
        )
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

/// Materializes lazily scaled values in-place (`vals[j] = scale * vals[j] + shift`).
#[inline]
pub fn materialize_affine_inplace_with_isa(
    vals: &mut [f32],
    scale: f32,
    shift: f32,
    n_states: usize,
    use_avx512: bool,
) {
    if n_states == 0 {
        return;
    }
    assert!(vals.len() >= n_states);
    if scale == 1.0 && shift == 0.0 {
        return;
    }
    if scale == 0.0 {
        vals[..n_states].fill(shift);
        return;
    }
    dispatch_f32_simd!(
        use_avx512,
        materialize_affine_inplace(vals, scale, shift, n_states)
    );
}

/// Single-pass affine + emission update for one chain:
/// `vals[j] = em[j] * (scale * vals[j] + shift)`, returning the unnormalized sum.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn affine_emit_update_bits_with_isa(
    vals: &mut [f32],
    scale: f32,
    shift: f32,
    p_mismatch: &[f32; 2],
    mismatch_bits: &[u64],
    n_states: usize,
    use_avx512: bool,
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    assert!(vals.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));

    dispatch_f32_simd!(
        use_avx512,
        affine_emit_update_bits(&mut vals[..n_states], scale, shift, p_mismatch, mismatch_bits)
    )
}

/// Fused single-pass affine + emission update for all 3 chains, returning `[sum0, sum1, sum2]`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn affine_emit_update_3chains_bits_with_isa(
    vals: &mut [Vec<f32>; 3],
    scales: [f32; 3],
    shifts: [f32; 3],
    p_mismatch: &[f32; 2],
    mm0: &[u64],
    mm12: Option<(&[u64], &[u64])>,
    n_states: usize,
    use_avx512: bool,
) -> [f32; 3] {
    if n_states == 0 {
        return [0.0; 3];
    }
    let n_words = n_states.div_ceil(64);
    assert!(mm0.len() >= n_words);
    if let Some((mm1, mm2)) = mm12 {
        assert!(mm1.len() >= n_words && mm2.len() >= n_words);
    }
    let [v0, v1, v2] = vals;
    assert!(v0.len() >= n_states && v1.len() >= n_states && v2.len() >= n_states);

    dispatch_f32_simd!(
        use_avx512,
        affine_emit_update_3chains(
            &mut v0[..n_states],
            &mut v1[..n_states],
            &mut v2[..n_states],
            scales,
            shifts,
            p_mismatch,
            mm0,
            mm12,
        )
    )
}

/// Fused single-pass split update from 1 shared chain (`vals[0]`) into 3 diverged chains
/// (`vals[0]`, `vals[1]`, `vals[2]`), reading `vals[0]` once without copying it first.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn affine_emit_split_1to3_bits_with_isa(
    vals: &mut [Vec<f32>; 3],
    scale: f32,
    shift: f32,
    p_mismatch: &[f32; 2],
    mm0: &[u64],
    mm1: &[u64],
    mm2: &[u64],
    n_states: usize,
    use_avx512: bool,
) -> [f32; 3] {
    if n_states == 0 {
        return [0.0; 3];
    }
    let n_words = n_states.div_ceil(64);
    assert!(mm0.len() >= n_words && mm1.len() >= n_words && mm2.len() >= n_words);
    let [v0, v1, v2] = vals;
    assert!(v0.len() >= n_states && v1.len() >= n_states && v2.len() >= n_states);

    dispatch_f32_simd!(
        use_avx512,
        affine_emit_split_1to3(
            &mut v0[..n_states],
            &mut v1[..n_states],
            &mut v2[..n_states],
            scale,
            shift,
            p_mismatch,
            mm0,
            mm1,
            mm2,
        )
    )
}

/// Single-pass lazily scaled backward HMM update for one chain, returning the raw sum.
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
) -> f32 {
    if n_states == 0 {
        return 0.0;
    }
    assert!(raw.len() >= n_states);
    assert!(mismatch_bits.len() >= n_states.div_ceil(64));
    let cur_scale = *scale;
    let cur_shift = *shift;

    let sum = dispatch_f32_simd!(
        use_avx512,
        affine_emit_update_bits(
            &mut raw[..n_states],
            cur_scale,
            cur_shift,
            p_mismatch,
            mismatch_bits,
        )
    );

    if sum > 0.0 {
        *shift = p_switch / (n_states as f32);
        *scale = (1.0f32 - p_switch) / sum;
    } else {
        *shift = 1.0f32 / (n_states as f32);
        *scale = 0.0;
    }
    sum
}

/// Fused single-pass lazily scaled backward HMM update for all 3 diploid chains, returning raw sums.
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
) -> [f32; 3] {
    if n_states == 0 {
        return [0.0; 3];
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
        affine_emit_update_3chains(
            &mut b0[..n_states],
            &mut b1[..n_states],
            &mut b2[..n_states],
            cur_scales,
            cur_shifts,
            p_mismatch,
            mm0,
            mm12,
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
    sums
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
        affine_emit_update_3chains(
            &mut f0[..n_states],
            &mut f1[..n_states],
            &mut f2[..n_states],
            scales,
            [shift; 3],
            p_mismatch,
            mm0,
            mm12,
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

macro_rules! impl_phase_hmm_isa {
    ($mod_name:ident, $simd_path:path $(, #[$tf:meta])?) => {
        mod $mod_name {
            use super::bit_at;
            use $simd_path as S;

            $(#[$tf])?
            #[inline]
            fn emit_mul_sum(buf: &mut [f32], bits: &[u64], pm0: f32, pm1: f32) -> f32 {
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let (chunks, tail) = buf.as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, [c0, c1]) in pairs.iter_mut().enumerate() {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(bits, j);
                    let em0 = S::select(m0, pm0_v, pm1_v);
                    let em1 = S::select(m1, pm0_v, pm1_v);
                    let v0 = S::mul(S::load(c0), em0);
                    let v1 = S::mul(S::load(c1), em1);
                    S::store(c0, v0);
                    S::store(c1, v1);
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                }
                if let [c0] = rem {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits, j), pm0_v, pm1_v);
                    let v0 = S::mul(S::load(c0), em0);
                    S::store(c0, v0);
                    acc0 = S::add(acc0, v0);
                }
                let base = chunks.len() * S::LANES;
                let mut tail_sum = 0.0f32;
                for (off, x) in tail.iter_mut().enumerate() {
                    let em = if bit_at(bits, base + off) == 0 { pm0 } else { pm1 };
                    let v = (*x) * em;
                    *x = v;
                    tail_sum += v;
                }
                S::reduce_add(S::add(acc0, acc1)) + tail_sum
            }

            $(#[$tf])?
            pub fn affine_emit_update_bits(
                vals: &mut [f32],
                scale: f32,
                shift: f32,
                p_mismatch: &[f32; 2],
                mismatch_bits: &[u64],
            ) -> f32 {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();

                let (chunks, tail) = vals.as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, [c0, c1]) in pairs.iter_mut().enumerate() {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(mismatch_bits, j);
                    let em0 = S::select(m0, pm0_v, pm1_v);
                    let em1 = S::select(m1, pm0_v, pm1_v);
                    let v0 = S::mul(em0, S::fmadd(scale_v, S::load(c0), shift_v));
                    let v1 = S::mul(em1, S::fmadd(scale_v, S::load(c1), shift_v));
                    S::store(c0, v0);
                    S::store(c1, v1);
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                }
                if let [c0] = rem {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(mismatch_bits, j), pm0_v, pm1_v);
                    let v0 = S::mul(em0, S::fmadd(scale_v, S::load(c0), shift_v));
                    S::store(c0, v0);
                    acc0 = S::add(acc0, v0);
                }
                let base = chunks.len() * S::LANES;
                let mut tail_sum = 0.0f32;
                for (off, x) in tail.iter_mut().enumerate() {
                    let em = if bit_at(mismatch_bits, base + off) == 0 {
                        pm0
                    } else {
                        pm1
                    };
                    let val = em * scale.mul_add(*x, shift);
                    *x = val;
                    tail_sum += val;
                }
                S::reduce_add(S::add(acc0, acc1)) + tail_sum
            }

            $(#[$tf])?
            pub fn bwd_update_bits(
                bwd: &mut [f32],
                p_switch: f32,
                p_mismatch: &[f32; 2],
                mismatch_bits: &[u64],
                n_states: usize,
            ) {
                let sum = emit_mul_sum(&mut bwd[..n_states], mismatch_bits, p_mismatch[0], p_mismatch[1]);
                let shift = p_switch / (n_states as f32);
                let scale = (1.0f32 - p_switch) / sum;
                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);

                let (chunks, tail) = bwd[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for [c0, c1] in pairs.iter_mut() {
                    let n0 = S::fmadd(scale_v, S::load(c0), shift_v);
                    let n1 = S::fmadd(scale_v, S::load(c1), shift_v);
                    S::store(c0, n0);
                    S::store(c1, n1);
                }
                if let [c0] = rem {
                    S::store(c0, S::fmadd(scale_v, S::load(c0), shift_v));
                }
                for x in tail {
                    *x = scale.mul_add(*x, shift);
                }
            }

            $(#[$tf])?
            pub fn materialize_bwd_lazy(
                raw: &[f32],
                scale: f32,
                shift: f32,
                dst: &mut [f32],
                n_states: usize,
            ) {
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let (r_chunks, r_tail) = raw[..n_states].as_chunks::<{ S::LANES }>();
                let (d_chunks, d_tail) = dst[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (r_pairs, r_rem) = r_chunks.as_chunks::<2>();
                let (d_pairs, d_rem) = d_chunks.as_chunks_mut::<2>();
                for ([r0, r1], [d0, d1]) in r_pairs.iter().zip(d_pairs.iter_mut()) {
                    S::store(d0, S::fmadd(scale_v, S::load(r0), shift_v));
                    S::store(d1, S::fmadd(scale_v, S::load(r1), shift_v));
                }
                if let ([r0], [d0]) = (r_rem, d_rem) {
                    S::store(d0, S::fmadd(scale_v, S::load(r0), shift_v));
                }
                for (&r, d) in r_tail.iter().zip(d_tail.iter_mut()) {
                    *d = scale.mul_add(r, shift);
                }
            }

            $(#[$tf])?
            pub fn materialize_affine_inplace(
                vals: &mut [f32],
                scale: f32,
                shift: f32,
                n_states: usize,
            ) {
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let (chunks, tail) = vals[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for [c0, c1] in pairs.iter_mut() {
                    S::store(c0, S::fmadd(scale_v, S::load(c0), shift_v));
                    S::store(c1, S::fmadd(scale_v, S::load(c1), shift_v));
                }
                if let [c0] = rem {
                    S::store(c0, S::fmadd(scale_v, S::load(c0), shift_v));
                }
                for v in tail {
                    *v = scale.mul_add(*v, shift);
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            #[inline]
            fn affine_emit_3chains_inner<const DISTINCT_MASKS: bool>(
                c0: &mut [f32],
                c1: &mut [f32],
                c2: &mut [f32],
                scales: [f32; 3],
                shifts: [f32; 3],
                p_mismatch: &[f32; 2],
                mm0: &[u64],
                mm1: &[u64],
                mm2: &[u64],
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

                let (ch0, tl0) = c0.as_chunks_mut::<{ S::LANES }>();
                let (ch1, tl1) = c1.as_chunks_mut::<{ S::LANES }>();
                let (ch2, tl2) = c2.as_chunks_mut::<{ S::LANES }>();
                let (p0, r0) = ch0.as_chunks_mut::<2>();
                let (p1, r1) = ch1.as_chunks_mut::<2>();
                let (p2, r2) = ch2.as_chunks_mut::<2>();
                for (p_idx, (([k0a, k0b], [k1a, k1b]), [k2a, k2b])) in
                    p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0a, m0b) = S::mask_pair_from_bits(mm0, j);
                    let em0a = S::select(m0a, pm0_v, pm1_v);
                    let em0b = S::select(m0b, pm0_v, pm1_v);
                    let (em1a, em1b, em2a, em2b) = if DISTINCT_MASKS {
                        let (m1a, m1b) = S::mask_pair_from_bits(mm1, j);
                        let (m2a, m2b) = S::mask_pair_from_bits(mm2, j);
                        (
                            S::select(m1a, pm0_v, pm1_v),
                            S::select(m1b, pm0_v, pm1_v),
                            S::select(m2a, pm0_v, pm1_v),
                            S::select(m2b, pm0_v, pm1_v),
                        )
                    } else {
                        (em0a, em0b, em0a, em0b)
                    };
                    let v0a = S::mul(em0a, S::fmadd(sc0, S::load(k0a), sh0));
                    let v0b = S::mul(em0b, S::fmadd(sc0, S::load(k0b), sh0));
                    let v1a = S::mul(em1a, S::fmadd(sc1, S::load(k1a), sh1));
                    let v1b = S::mul(em1b, S::fmadd(sc1, S::load(k1b), sh1));
                    let v2a = S::mul(em2a, S::fmadd(sc2, S::load(k2a), sh2));
                    let v2b = S::mul(em2b, S::fmadd(sc2, S::load(k2b), sh2));
                    S::store(k0a, v0a);
                    S::store(k0b, v0b);
                    S::store(k1a, v1a);
                    S::store(k1b, v1b);
                    S::store(k2a, v2a);
                    S::store(k2b, v2b);
                    // Preserve exact left-to-right accumulator addition order for IEEE-754 parity.
                    a0 = S::add(S::add(a0, v0a), v0b);
                    a1 = S::add(S::add(a1, v1a), v1b);
                    a2 = S::add(S::add(a2, v2a), v2b);
                }
                if let ([k0], [k1], [k2]) = (r0, r1, r2) {
                    let j = p0.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(mm0, j), pm0_v, pm1_v);
                    let (em1, em2) = if DISTINCT_MASKS {
                        (
                            S::select(S::mask_from_bits(mm1, j), pm0_v, pm1_v),
                            S::select(S::mask_from_bits(mm2, j), pm0_v, pm1_v),
                        )
                    } else {
                        (em0, em0)
                    };
                    let v0 = S::mul(em0, S::fmadd(sc0, S::load(k0), sh0));
                    let v1 = S::mul(em1, S::fmadd(sc1, S::load(k1), sh1));
                    let v2 = S::mul(em2, S::fmadd(sc2, S::load(k2), sh2));
                    S::store(k0, v0);
                    S::store(k1, v1);
                    S::store(k2, v2);
                    a0 = S::add(a0, v0);
                    a1 = S::add(a1, v1);
                    a2 = S::add(a2, v2);
                }
                let base = ch0.len() * S::LANES;
                let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                for (off, ((x0, x1), x2)) in
                    tl0.iter_mut().zip(tl1.iter_mut()).zip(tl2.iter_mut()).enumerate()
                {
                    let j = base + off;
                    let em0 = if bit_at(mm0, j) == 0 { pm0 } else { pm1 };
                    let (em1, em2) = if DISTINCT_MASKS {
                        (
                            if bit_at(mm1, j) == 0 { pm0 } else { pm1 },
                            if bit_at(mm2, j) == 0 { pm0 } else { pm1 },
                        )
                    } else {
                        (em0, em0)
                    };
                    let v0 = em0 * scales[0].mul_add(*x0, shifts[0]);
                    let v1 = em1 * scales[1].mul_add(*x1, shifts[1]);
                    let v2 = em2 * scales[2].mul_add(*x2, shifts[2]);
                    *x0 = v0;
                    *x1 = v1;
                    *x2 = v2;
                    ts0 += v0;
                    ts1 += v1;
                    ts2 += v2;
                }
                [
                    S::reduce_add(a0) + ts0,
                    S::reduce_add(a1) + ts1,
                    S::reduce_add(a2) + ts2,
                ]
            }

            #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn affine_emit_split_1to3(
                c0: &mut [f32],
                c1: &mut [f32],
                c2: &mut [f32],
                scale: f32,
                shift: f32,
                p_mismatch: &[f32; 2],
                mm0: &[u64],
                mm1: &[u64],
                mm2: &[u64],
            ) -> [f32; 3] {
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);
                let sc = S::splat(scale);
                let sh = S::splat(shift);
                let mut a0 = S::zero();
                let mut a1 = S::zero();
                let mut a2 = S::zero();

                let (ch0, tl0) = c0.as_chunks_mut::<{ S::LANES }>();
                let (ch1, tl1) = c1.as_chunks_mut::<{ S::LANES }>();
                let (ch2, tl2) = c2.as_chunks_mut::<{ S::LANES }>();
                let (p0, r0) = ch0.as_chunks_mut::<2>();
                let (p1, r1) = ch1.as_chunks_mut::<2>();
                let (p2, r2) = ch2.as_chunks_mut::<2>();
                for (p_idx, (([k0a, k0b], [k1a, k1b]), [k2a, k2b])) in
                    p0.iter_mut().zip(p1.iter_mut()).zip(p2.iter_mut()).enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0a, m0b) = S::mask_pair_from_bits(mm0, j);
                    let (m1a, m1b) = S::mask_pair_from_bits(mm1, j);
                    let (m2a, m2b) = S::mask_pair_from_bits(mm2, j);
                    let base_a = S::fmadd(sc, S::load(k0a), sh);
                    let base_b = S::fmadd(sc, S::load(k0b), sh);
                    let v0a = S::mul(S::select(m0a, pm0_v, pm1_v), base_a);
                    let v0b = S::mul(S::select(m0b, pm0_v, pm1_v), base_b);
                    let v1a = S::mul(S::select(m1a, pm0_v, pm1_v), base_a);
                    let v1b = S::mul(S::select(m1b, pm0_v, pm1_v), base_b);
                    let v2a = S::mul(S::select(m2a, pm0_v, pm1_v), base_a);
                    let v2b = S::mul(S::select(m2b, pm0_v, pm1_v), base_b);
                    S::store(k0a, v0a);
                    S::store(k0b, v0b);
                    S::store(k1a, v1a);
                    S::store(k1b, v1b);
                    S::store(k2a, v2a);
                    S::store(k2b, v2b);
                    a0 = S::add(S::add(a0, v0a), v0b);
                    a1 = S::add(S::add(a1, v1a), v1b);
                    a2 = S::add(S::add(a2, v2a), v2b);
                }
                if let ([k0], [k1], [k2]) = (r0, r1, r2) {
                    let j = p0.len() * (S::LANES * 2);
                    let base = S::fmadd(sc, S::load(k0), sh);
                    let v0 = S::mul(S::select(S::mask_from_bits(mm0, j), pm0_v, pm1_v), base);
                    let v1 = S::mul(S::select(S::mask_from_bits(mm1, j), pm0_v, pm1_v), base);
                    let v2 = S::mul(S::select(S::mask_from_bits(mm2, j), pm0_v, pm1_v), base);
                    S::store(k0, v0);
                    S::store(k1, v1);
                    S::store(k2, v2);
                    a0 = S::add(a0, v0);
                    a1 = S::add(a1, v1);
                    a2 = S::add(a2, v2);
                }
                let base_idx = ch0.len() * S::LANES;
                let (mut ts0, mut ts1, mut ts2) = (0.0f32, 0.0f32, 0.0f32);
                for (off, ((x0, x1), x2)) in
                    tl0.iter_mut().zip(tl1.iter_mut()).zip(tl2.iter_mut()).enumerate()
                {
                    let j = base_idx + off;
                    let base = scale.mul_add(*x0, shift);
                    let v0 = (if bit_at(mm0, j) == 0 { pm0 } else { pm1 }) * base;
                    let v1 = (if bit_at(mm1, j) == 0 { pm0 } else { pm1 }) * base;
                    let v2 = (if bit_at(mm2, j) == 0 { pm0 } else { pm1 }) * base;
                    *x0 = v0;
                    *x1 = v1;
                    *x2 = v2;
                    ts0 += v0;
                    ts1 += v1;
                    ts2 += v2;
                }
                [
                    S::reduce_add(a0) + ts0,
                    S::reduce_add(a1) + ts1,
                    S::reduce_add(a2) + ts2,
                ]
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn affine_emit_update_3chains(
                c0: &mut [f32],
                c1: &mut [f32],
                c2: &mut [f32],
                scales: [f32; 3],
                shifts: [f32; 3],
                p_mismatch: &[f32; 2],
                mm0: &[u64],
                mm12: Option<(&[u64], &[u64])>,
            ) -> [f32; 3] {
                if let Some((mm1, mm2)) = mm12 {
                    affine_emit_3chains_inner::<true>(
                        c0, c1, c2, scales, shifts, p_mismatch, mm0, mm1, mm2,
                    )
                } else {
                    affine_emit_3chains_inner::<false>(
                        c0, c1, c2, scales, shifts, p_mismatch, mm0, mm0, mm0,
                    )
                }
            }

            $(#[$tf])?
            pub fn dot4(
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
                let (cf1, tf1) = f1[..n].as_chunks::<{ S::LANES }>();
                let (cf2, tf2) = f2[..n].as_chunks::<{ S::LANES }>();
                let (cb1, tb1) = b1[..n].as_chunks::<{ S::LANES }>();
                let (cb2, tb2) = b2[..n].as_chunks::<{ S::LANES }>();
                for (((kf1, kf2), kb1), kb2) in cf1
                    .iter()
                    .zip(cf2.iter())
                    .zip(cb1.iter())
                    .zip(cb2.iter())
                {
                    let (vf1, vf2, vb1, vb2) = (
                        S::load(kf1),
                        S::load(kf2),
                        S::load(kb1),
                        S::load(kb2),
                    );
                    acc11 = S::fmadd(vf1, vb1, acc11);
                    acc12 = S::fmadd(vf1, vb2, acc12);
                    acc21 = S::fmadd(vf2, vb1, acc21);
                    acc22 = S::fmadd(vf2, vb2, acc22);
                }
                let mut p11 = S::reduce_add(acc11);
                let mut p12 = S::reduce_add(acc12);
                let mut p21 = S::reduce_add(acc21);
                let mut p22 = S::reduce_add(acc22);
                for (((&vf1, &vf2), &vb1), &vb2) in tf1
                    .iter()
                    .zip(tf2.iter())
                    .zip(tb1.iter())
                    .zip(tb2.iter())
                {
                    p11 = vf1.mul_add(vb1, p11);
                    p12 = vf1.mul_add(vb2, p12);
                    p21 = vf2.mul_add(vb1, p21);
                    p22 = vf2.mul_add(vb2, p22);
                }
                (p11, p12, p21, p22)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn em_fwd_step_bits(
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

                let (f_chunks, f_tail) = fwd[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (b_chunks, b_tail) = bwd_m[..n_states].as_chunks::<{ S::LANES }>();
                for (c_idx, (fc, bc)) in f_chunks.iter_mut().zip(b_chunks.iter()).enumerate() {
                    let m = S::mask_from_bits(mismatch_bits, c_idx * S::LANES);
                    let em = S::select(m, pm0_v, pm1_v);
                    let fk = S::load(fc);
                    let bk = S::load(bc);
                    joint_acc = S::fmadd(S::mul(fk, bk), em, joint_acc);
                    let new_fk = S::mul(em, S::fmadd(scale_v, fk, shift_v));
                    S::store(fc, new_fk);
                    fwd_acc = S::add(fwd_acc, new_fk);
                    let sp = S::mul(new_fk, bk);
                    state_acc = S::add(state_acc, sp);
                    mm_acc = S::add(mm_acc, S::select(m, S::zero(), sp));
                }

                let base = f_chunks.len() * S::LANES;
                let mut fwd_tail_sum = 0.0f32;
                let mut joint_tail_sum = 0.0f32;
                let mut state_tail_sum = 0.0f32;
                let mut mm_tail_sum = 0.0f32;
                for (off, (fk_mut, &bk)) in f_tail.iter_mut().zip(b_tail.iter()).enumerate() {
                    let mm = bit_at(mismatch_bits, base + off);
                    let em = if mm == 0 { pm0 } else { pm1 };
                    let fk = *fk_mut;
                    joint_tail_sum += fk * bk * em;
                    let new_fk = em * scale.mul_add(fk, shift);
                    *fk_mut = new_fk;
                    fwd_tail_sum += new_fk;
                    let sp = new_fk * bk;
                    state_tail_sum += sp;
                    if mm != 0 {
                        mm_tail_sum += sp;
                    }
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
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let pm0_v = S::splat(pm0);
                let pm1_v = S::splat(pm1);

                let mut last_sum = {
                    let row0 = &mut probs[..n_states];
                    let bits0 = &mismatch_bits[..bit_stride];
                    let mut acc0 = S::zero();
                    let mut acc1 = S::zero();
                    let (chunks, tail) = row0.as_chunks_mut::<{ S::LANES }>();
                    let (pairs, rem) = chunks.as_chunks_mut::<2>();
                    for (p_idx, [c0, c1]) in pairs.iter_mut().enumerate() {
                        let j = p_idx * (S::LANES * 2);
                        let (m0, m1) = S::mask_pair_from_bits(bits0, j);
                        let em0 = S::select(m0, pm0_v, pm1_v);
                        let em1 = S::select(m1, pm0_v, pm1_v);
                        S::store(c0, em0);
                        S::store(c1, em1);
                        acc0 = S::add(acc0, em0);
                        acc1 = S::add(acc1, em1);
                    }
                    if let [c0] = rem {
                        let j = pairs.len() * (S::LANES * 2);
                        let em0 = S::select(S::mask_from_bits(bits0, j), pm0_v, pm1_v);
                        S::store(c0, em0);
                        acc0 = S::add(acc0, em0);
                    }
                    let base = chunks.len() * S::LANES;
                    let mut ts = 0.0f32;
                    for (off, x) in tail.iter_mut().enumerate() {
                        let v = if bit_at(bits0, base + off) == 0 { pm0 } else { pm1 };
                        *x = v;
                        ts += v;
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

                    let mut acc0 = S::zero();
                    let mut acc1 = S::zero();
                    let (p_chunks, p_tail) = prev_row.as_chunks::<{ S::LANES }>();
                    let (c_chunks, c_tail) = cur_row.as_chunks_mut::<{ S::LANES }>();
                    let (p_pairs, p_rem) = p_chunks.as_chunks::<2>();
                    let (c_pairs, c_rem) = c_chunks.as_chunks_mut::<2>();
                    for (p_idx, ([pr0, pr1], [cu0, cu1])) in
                        p_pairs.iter().zip(c_pairs.iter_mut()).enumerate()
                    {
                        let j = p_idx * (S::LANES * 2);
                        let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                        let em0 = S::select(m0, pm0_v, pm1_v);
                        let em1 = S::select(m1, pm0_v, pm1_v);
                        let v0 = S::mul(em0, S::fmadd(scale_v, S::load(pr0), shift_v));
                        let v1 = S::mul(em1, S::fmadd(scale_v, S::load(pr1), shift_v));
                        S::store(cu0, v0);
                        S::store(cu1, v1);
                        acc0 = S::add(acc0, v0);
                        acc1 = S::add(acc1, v1);
                    }
                    if let ([pr0], [cu0]) = (p_rem, c_rem) {
                        let j = p_pairs.len() * (S::LANES * 2);
                        let em0 = S::select(S::mask_from_bits(bits_m, j), pm0_v, pm1_v);
                        let v0 = S::mul(em0, S::fmadd(scale_v, S::load(pr0), shift_v));
                        S::store(cu0, v0);
                        acc0 = S::add(acc0, v0);
                    }
                    let base = p_chunks.len() * S::LANES;
                    let mut ts = 0.0f32;
                    for (off, (&pr, cu)) in p_tail.iter().zip(c_tail.iter_mut()).enumerate() {
                        let em = if bit_at(bits_m, base + off) == 0 {
                            pm0
                        } else {
                            pm1
                        };
                        let v = em * scale.mul_add(pr, shift);
                        *cu = v;
                        ts += v;
                    }
                    last_sum = S::reduce_add(S::add(acc0, acc1)) + ts;
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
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
                let pm0 = p_mismatch[0];
                let pm1 = p_mismatch[1];
                let incl_end = n_markers - 1;
                bwd[..n_states].fill(1.0f32 / (n_states as f32));

                for m in (0..incl_end).rev() {
                    let m_p1 = m + 1;
                    let bits_p1 = &mismatch_bits[m_p1 * bit_stride..(m_p1 + 1) * bit_stride];
                    let sum = emit_mul_sum(&mut bwd[..n_states], bits_p1, pm0, pm1);

                    let p_rec = p_recomb[m_p1];
                    let scale = (1.0f32 - p_rec) / sum;
                    let shift = p_rec / (n_states as f32);
                    let scale_v = S::splat(scale);
                    let shift_v = S::splat(shift);
                    let cur_row = &mut probs[m * val_stride..m * val_stride + n_states];

                    let state_sum = {
                        let (b_chunks, b_tail) = bwd[..n_states].as_chunks_mut::<{ S::LANES }>();
                        let (c_chunks, c_tail) = cur_row.as_chunks_mut::<{ S::LANES }>();
                        let (b_pairs, b_rem) = b_chunks.as_chunks_mut::<2>();
                        let (c_pairs, c_rem) = c_chunks.as_chunks_mut::<2>();
                        let mut acc0 = S::zero();
                        let mut acc1 = S::zero();
                        for ([b0, b1], [p0, p1]) in b_pairs.iter_mut().zip(c_pairs.iter_mut()) {
                            let nb0 = S::fmadd(scale_v, S::load(b0), shift_v);
                            let nb1 = S::fmadd(scale_v, S::load(b1), shift_v);
                            let post0 = S::mul(S::load(p0), nb0);
                            let post1 = S::mul(S::load(p1), nb1);
                            S::store(b0, nb0);
                            S::store(b1, nb1);
                            S::store(p0, post0);
                            S::store(p1, post1);
                            acc0 = S::add(acc0, post0);
                            acc1 = S::add(acc1, post1);
                        }
                        if let ([b0], [p0]) = (b_rem, c_rem) {
                            let nb0 = S::fmadd(scale_v, S::load(b0), shift_v);
                            let post0 = S::mul(S::load(p0), nb0);
                            S::store(b0, nb0);
                            S::store(p0, post0);
                            acc0 = S::add(acc0, post0);
                        }
                        let mut ts = 0.0f32;
                        for (b, p) in b_tail.iter_mut().zip(c_tail.iter_mut()) {
                            let nb = scale.mul_add(*b, shift);
                            *b = nb;
                            let post = (*p) * nb;
                            *p = post;
                            ts += post;
                        }
                        S::reduce_add(S::add(acc0, acc1)) + ts
                    };

                    let inv_sum = 1.0f32 / state_sum;
                    let inv_v = S::splat(inv_sum);
                    let (c_chunks, c_tail) = cur_row.as_chunks_mut::<{ S::LANES }>();
                    let (c_pairs, c_rem) = c_chunks.as_chunks_mut::<2>();
                    for [p0, p1] in c_pairs.iter_mut() {
                        S::store(p0, S::mul(S::load(p0), inv_v));
                        S::store(p1, S::mul(S::load(p1), inv_v));
                    }
                    if let [p0] = c_rem {
                        S::store(p0, S::mul(S::load(p0), inv_v));
                    }
                    for p in c_tail {
                        *p *= inv_sum;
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

            let mut fwd_bits = init.clone();
            let mut fwd_wide = init.clone();
            let mut fwd_scal = init.clone();
            let sum_bits =
                fwd_update_bits(&mut fwd_bits, fwd_sum, p_switch, &p_mismatch, &mm_bits, n_states);
            let sum_wide = portable::affine_emit_update_bits(
                &mut fwd_wide[..n_states],
                (1.0f32 - p_switch) / fwd_sum,
                p_switch / (n_states as f32),
                &p_mismatch,
                &mm_bits,
            );
            let sum_scal = scalar_fwd_update(&mut fwd_scal, fwd_sum, p_switch, &p_mismatch, &mm, n_states);
            assert!((sum_bits - sum_scal).abs() < 1e-5, "n={n_states}");
            assert!((sum_wide - sum_scal).abs() < 1e-5, "n={n_states}");
            for i in 0..n_states {
                assert!((fwd_bits[i] - fwd_scal[i]).abs() < 1e-5);
                assert!((fwd_wide[i] - fwd_scal[i]).abs() < 1e-5);
            }

            let mut bwd_bits = init.clone();
            let mut bwd_wide = init.clone();
            let mut bwd_scal = init.clone();
            bwd_update_bits(&mut bwd_bits, p_switch, &p_mismatch, &mm_bits, n_states);
            portable::bwd_update_bits(
                &mut bwd_wide,
                p_switch,
                &p_mismatch,
                &mm_bits,
                n_states,
            );
            scalar_bwd_update(&mut bwd_scal, p_switch, &p_mismatch, &mm, n_states);
            for i in 0..n_states {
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
            let (w11, w12, w21, w22) = portable::dot4(&f1, &f2, &b1, &b2, n_states);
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
            let (fs2, js2, ss2, ms2) = portable::em_fwd_step_bits(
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
                portable::bwd_update_bits(&mut bwd_wide_ref, p_switch, &p_mismatch, &mm0, n_states);
                let ws1 = portable::affine_emit_update_bits(
                    &mut bwd_wide_lazy[..n_states],
                    w_sc,
                    w_sh,
                    &p_mismatch,
                    &mm0,
                );
                w_sh = p_switch / (n_states as f32);
                w_sc = (1.0f32 - p_switch) / ws1;
                let [bw0, bw1, bw2] = &mut bwd_w3;
                let ws3 = portable::affine_emit_update_3chains(
                    bw0,
                    bw1,
                    bw2,
                    w_sc3,
                    w_sh3,
                    &p_mismatch,
                    &mm0,
                    mm12,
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
                w_fs3 = portable::affine_emit_update_3chains(
                    fw0,
                    fw1,
                    fw2,
                    sc_f,
                    [sh_f; 3],
                    &p_mismatch,
                    &mm0,
                    mm12,
                );
            }

            let mut mat_1 = vec![0.0f32; n_states];
            materialize_bwd_lazy_with_isa(&bwd_lazy, scale_1, shift_1, &mut mat_1, n_states, use_avx512);
            let mut mat_w = vec![0.0f32; n_states];
            portable::materialize_bwd_lazy(&bwd_wide_lazy, w_sc, w_sh, &mut mat_w, n_states);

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
            portable::materialize_bwd_lazy(
                &bwd_w3[0],
                w_sc3[0],
                w_sh3[0],
                &mut mat_w3,
                n_states,
            );
            let mut mat_inplace = bwd_lazy.clone();
            materialize_affine_inplace_with_isa(&mut mat_inplace, scale_1, shift_1, n_states, use_avx512);
            let mut mat_w_inplace = bwd_wide_lazy.clone();
            portable::materialize_affine_inplace(&mut mat_w_inplace, w_sc, w_sh, n_states);

            for j in 0..n_states {
                assert!((mat_1[j] - bwd_ref[j]).abs() < 1e-5, "n={n_states} mat_1[{j}]");
                assert!((mat_inplace[j] - bwd_ref[j]).abs() < 1e-5, "n={n_states} mat_in[{j}]");
                assert!((mat_w[j] - bwd_wide_ref[j]).abs() < 1e-5, "n={n_states} mat_w[{j}]");
                assert!((mat_w_inplace[j] - bwd_wide_ref[j]).abs() < 1e-5, "n={n_states} mat_win[{j}]");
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
