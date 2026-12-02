//! Forward and backward haploid Li & Stephens HMM update kernels,
//! matching `beagle5/phase/HmmUpdater.java`, vectorized with `wide::f32x8` + FMA.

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

/// Updates forward HMM probabilities in-place and returns their sum.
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

/// Updates backward HMM probabilities in-place.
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

/// Computes the 4-way dot product `(f1·b1, f1·b2, f2·b1, f2·b2)` used in `PhaseBaum2::phase_het`.
#[inline]
pub fn dot4(f1: &[f32], f2: &[f32], b1: &[f32], b2: &[f32]) -> (f32, f32, f32, f32) {
    let n = f1.len().min(f2.len()).min(b1.len()).min(b2.len());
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

#[cfg(test)]
mod tests {
    use super::*;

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
        for &n_states in &[1usize, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 280, 283] {
            let init: Vec<f32> = (0..n_states)
                .map(|i| 0.1 + ((i * 17 + 3) % 29) as f32 * 0.03)
                .collect();
            let mm: Vec<u8> = (0..n_states)
                .map(|i| if (i * 13 + 5) % 7 == 0 { 1 } else { 0 })
                .collect();
            let p_mismatch = [0.992f32, 0.008f32];
            let p_switch = 0.07f32;
            let fwd_sum: f32 = init.iter().sum();

            let mut fwd_simd = init.clone();
            let mut fwd_scal = init.clone();
            let sum_simd = fwd_update(&mut fwd_simd, fwd_sum, p_switch, &p_mismatch, &mm, n_states);
            let sum_scal = scalar_fwd_update(&mut fwd_scal, fwd_sum, p_switch, &p_mismatch, &mm, n_states);
            assert!(
                (sum_simd - sum_scal).abs() < 1e-5,
                "n={n_states} fwd sum mismatch: {sum_simd} vs {sum_scal}"
            );
            for (i, (&a, &b)) in fwd_simd.iter().zip(fwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} fwd[{i}] mismatch: {a} vs {b}"
                );
            }

            let mut bwd_simd = init.clone();
            let mut bwd_scal = init.clone();
            bwd_update(&mut bwd_simd, p_switch, &p_mismatch, &mm, n_states);
            scalar_bwd_update(&mut bwd_scal, p_switch, &p_mismatch, &mm, n_states);
            for (i, (&a, &b)) in bwd_simd.iter().zip(bwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} bwd[{i}] mismatch: {a} vs {b}"
                );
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
            let (r11, r12, r21, r22) = scalar_dot4(&f1, &f2, &b1, &b2);
            assert!((s11 - r11).abs() < 1e-5, "n={n_states} p11: {s11} vs {r11}");
            assert!((s12 - r12).abs() < 1e-5, "n={n_states} p12: {s12} vs {r12}");
            assert!((s21 - r21).abs() < 1e-5, "n={n_states} p21: {s21} vs {r21}");
            assert!((s22 - r22).abs() < 1e-5, "n={n_states} p22: {s22} vs {r22}");
        }
    }
}
