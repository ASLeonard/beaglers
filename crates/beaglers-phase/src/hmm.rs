//! Forward and backward haploid Li & Stephens HMM update kernels,
//! matching `beagle5/phase/HmmUpdater.java`.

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

/// Updates backward HMM probabilities in-place.
#[inline]
pub fn bwd_update(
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
