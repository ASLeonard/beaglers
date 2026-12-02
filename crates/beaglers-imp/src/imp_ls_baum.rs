//! Li & Stephens forward-backward HMM (`ImpLSBaum`) and parallel driver (`ImpLS`),
//! matching `beagle5/imp/ImpLSBaum.java` and `beagle5/imp/ImpLS.java`.

use crate::imp_data::ImpData;
use crate::imp_ibs::ImpIbs;
use crate::imp_states::ImpStates;
use crate::state_probs::CsrStateProbs;
use beaglers_core::profiler;
use rayon::prelude::*;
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

/// Reusable per-thread scratch buffers for `ImpLSBaum` (zero inner-loop heap allocations).
pub struct ImpWorkerScratch {
    states: ImpStates,
    hap_indices: Vec<u32>,
    alleles_match: Vec<u8>,
    fwd_val: Vec<f32>,
    bwd_val: Vec<f32>,
    csr_candidates: Vec<(u32, f32)>,
}

impl ImpWorkerScratch {
    /// Preallocates contiguous buffers sized for `(n_clusters, max_states)`.
    pub fn new(n_clusters: usize, max_states: usize) -> Self {
        let cap = n_clusters.saturating_mul(max_states);
        Self {
            states: ImpStates::new(max_states),
            hap_indices: Vec::with_capacity(cap),
            alleles_match: Vec::with_capacity(cap),
            fwd_val: Vec::with_capacity(cap),
            bwd_val: Vec::with_capacity(max_states),
            csr_candidates: Vec::with_capacity(max_states.min(128)),
        }
    }
}

/// Forward-backward HMM solver for target haplotype imputation (`beagle5/imp/ImpLSBaum.java`).
pub struct ImpLSBaum;

impl ImpLSBaum {
    /// Runs composite-state construction + forward-backward HMM for `targ_hap` using `scratch`,
    /// returning compacted `CsrStateProbs`.
    pub fn impute_hap(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        scratch: &mut ImpWorkerScratch,
    ) -> CsrStateProbs {
        let n_clusters = imp_data.n_clusters();
        let n_states = scratch.states.ibs_states(
            imp_data,
            ibs_haps,
            targ_hap,
            &mut scratch.hap_indices,
            &mut scratch.alleles_match,
        );

        let needed = n_clusters * n_states;
        scratch.fwd_val.resize(needed, 0.0);
        scratch.bwd_val.resize(n_states, 0.0);

        let exact = imp_data.config().exact;
        if exact {
            set_fwd_values_exact(
                imp_data,
                n_clusters,
                n_states,
                &scratch.alleles_match,
                &mut scratch.fwd_val,
            );
        } else {
            set_fwd_values(
                imp_data,
                n_clusters,
                n_states,
                &scratch.alleles_match,
                &mut scratch.fwd_val,
            );
        }

        let inv_n_states = 1.0_f32 / (n_states as f32);
        scratch.bwd_val[..n_states].fill(inv_n_states);
        let mut last_sum = 1.0_f32;
        for m in (0..n_clusters).rev() {
            last_sum = if exact {
                set_bwd_value_exact(
                    imp_data,
                    m,
                    n_clusters,
                    n_states,
                    last_sum,
                    &scratch.alleles_match,
                    &mut scratch.fwd_val,
                    &mut scratch.bwd_val,
                )
            } else {
                set_bwd_value(
                    imp_data,
                    m,
                    n_clusters,
                    n_states,
                    last_sum,
                    &scratch.alleles_match,
                    &mut scratch.fwd_val,
                    &mut scratch.bwd_val,
                )
            };
        }

        CsrStateProbs::from_baum_buffers_with_scratch(
            targ_hap,
            n_clusters,
            n_states,
            &scratch.hap_indices[..needed],
            &scratch.fwd_val[..needed],
            exact,
            &mut scratch.csr_candidates,
        )
    }
}

fn set_fwd_values(
    imp_data: &ImpData<'_>,
    n_clusters: usize,
    n_states: usize,
    alleles_match: &[u8],
    fwd_val: &mut [f32],
) {
    set_fwd_values_raw(
        n_clusters,
        n_states,
        |m| imp_data.err_prob(m),
        |m| imp_data.p_recomb(m),
        alleles_match,
        fwd_val,
    );
}

fn set_fwd_values_raw(
    n_clusters: usize,
    n_states: usize,
    err_prob_at: impl Fn(usize) -> f32,
    p_recomb_at: impl Fn(usize) -> f32,
    alleles_match: &[u8],
    fwd_val: &mut [f32],
) {
    let inv_n_states = 1.0_f32 / (n_states as f32);

    // m == 0
    let mut last_sum = {
        let p_err = err_prob_at(0);
        let p_no_err = 1.0_f32 - p_err;
        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let match_row = &alleles_match[..n_states];
        let fwd_row = &mut fwd_val[..n_states];

        let mut acc = f32x8::ZERO;
        let (fwd_chunks, fwd_tail) = fwd_row.as_chunks_mut::<8>();
        let (mm_chunks, mm_tail) = match_row.as_chunks::<8>();
        for (fc, mc) in fwd_chunks.iter_mut().zip(mm_chunks.iter()) {
            let m0 = eq_zero_mask(mc);
            let em = m0.select(p_err_v, p_no_err_v);
            *fc = em.to_array();
            acc += em;
        }
        let mut tail_sum = 0.0_f32;
        for (f, &mm) in fwd_tail.iter_mut().zip(mm_tail.iter()) {
            let em = if mm != 0 { p_no_err } else { p_err };
            *f = em;
            tail_sum += em;
        }
        let sum = acc.reduce_add() + tail_sum;
        if sum > 0.0 { sum } else { 1.0 }
    };

    for m in 1..n_clusters {
        let p_recomb = p_recomb_at(m);
        let p_err = err_prob_at(m);
        let p_no_err = 1.0_f32 - p_err;
        let shift = p_recomb * inv_n_states;
        let scale = (1.0_f32 - p_recomb) / last_sum;

        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let shift_v = f32x8::splat(shift);
        let scale_v = f32x8::splat(scale);

        let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
        let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
        let prev_row = &prev_slice[(m - 1) * n_states..m * n_states];
        let cur_row = &mut cur_slice[..n_states];

        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;

        let (cur_chunks, cur_tail) = cur_row.as_chunks_mut::<8>();
        let (prev_chunks, prev_tail) = prev_row.as_chunks::<8>();
        let (mm_chunks, mm_tail) = match_row.as_chunks::<8>();

        let mut idx = 0usize;
        while idx + 1 < cur_chunks.len() {
            let p0 = f32x8::new(prev_chunks[idx]);
            let p1 = f32x8::new(prev_chunks[idx + 1]);
            let m0 = eq_zero_mask(&mm_chunks[idx]);
            let m1 = eq_zero_mask(&mm_chunks[idx + 1]);
            let em0 = m0.select(p_err_v, p_no_err_v);
            let em1 = m1.select(p_err_v, p_no_err_v);
            let v0 = em0 * scale_v.mul_add(p0, shift_v);
            let v1 = em1 * scale_v.mul_add(p1, shift_v);
            cur_chunks[idx] = v0.to_array();
            cur_chunks[idx + 1] = v1.to_array();
            acc0 += v0;
            acc1 += v1;
            idx += 2;
        }
        if idx < cur_chunks.len() {
            let p0 = f32x8::new(prev_chunks[idx]);
            let m0 = eq_zero_mask(&mm_chunks[idx]);
            let em0 = m0.select(p_err_v, p_no_err_v);
            let v0 = em0 * scale_v.mul_add(p0, shift_v);
            cur_chunks[idx] = v0.to_array();
            acc0 += v0;
        }

        let mut tail_sum = 0.0_f32;
        for ((c, &p), &mm) in cur_tail
            .iter_mut()
            .zip(prev_tail.iter())
            .zip(mm_tail.iter())
        {
            let em = if mm != 0 { p_no_err } else { p_err };
            let v = em * scale.mul_add(p, shift);
            *c = v;
            tail_sum += v;
        }

        let sum = (acc0 + acc1).reduce_add() + tail_sum;
        if sum == 0.0 {
            cur_row.fill(inv_n_states);
            last_sum = 1.0;
        } else {
            last_sum = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn set_bwd_value(
    imp_data: &ImpData<'_>,
    m: usize,
    n_clusters: usize,
    n_states: usize,
    last_sum: f32,
    alleles_match: &[u8],
    fwd_val: &mut [f32],
    bwd_val: &mut [f32],
) -> f32 {
    let m_p1 = m + 1;
    let p_recomb = if m_p1 < n_clusters {
        imp_data.p_recomb(m_p1)
    } else {
        0.0_f32
    };
    let p_err = imp_data.err_prob(m);
    let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];
    set_bwd_value_raw(
        n_states,
        last_sum,
        p_recomb,
        p_err,
        match_row,
        fwd_row,
        &mut bwd_val[..n_states],
    )
}

fn set_bwd_value_raw(
    n_states: usize,
    last_sum: f32,
    p_recomb: f32,
    p_err: f32,
    match_row: &[u8],
    fwd_row: &mut [f32],
    bwd_row: &mut [f32],
) -> f32 {
    let p_no_err = 1.0_f32 - p_err;
    let inv_n_states = 1.0_f32 / (n_states as f32);
    let scale = (1.0_f32 - p_recomb) / last_sum;
    let shift = p_recomb * inv_n_states;

    let p_err_v = f32x8::splat(p_err);
    let p_no_err_v = f32x8::splat(p_no_err);
    let scale_v = f32x8::splat(scale);
    let shift_v = f32x8::splat(shift);

    let mut bwd_acc0 = f32x8::ZERO;
    let mut bwd_acc1 = f32x8::ZERO;
    let mut state_acc0 = f32x8::ZERO;
    let mut state_acc1 = f32x8::ZERO;

    let (fwd_chunks, fwd_tail) = fwd_row[..n_states].as_chunks_mut::<8>();
    let (bwd_chunks, bwd_tail) = bwd_row[..n_states].as_chunks_mut::<8>();
    let (mm_chunks, mm_tail) = match_row[..n_states].as_chunks::<8>();

    let mut idx = 0usize;
    while idx + 1 < fwd_chunks.len() {
        let bw0 = f32x8::new(bwd_chunks[idx]);
        let bw1 = f32x8::new(bwd_chunks[idx + 1]);
        let fw0 = f32x8::new(fwd_chunks[idx]);
        let fw1 = f32x8::new(fwd_chunks[idx + 1]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let m1 = eq_zero_mask(&mm_chunks[idx + 1]);

        let b0 = scale_v.mul_add(bw0, shift_v);
        let b1 = scale_v.mul_add(bw1, shift_v);
        let post0 = fw0 * b0;
        let post1 = fw1 * b1;
        fwd_chunks[idx] = post0.to_array();
        fwd_chunks[idx + 1] = post1.to_array();
        state_acc0 += post0;
        state_acc1 += post1;

        let em0 = m0.select(p_err_v, p_no_err_v);
        let em1 = m1.select(p_err_v, p_no_err_v);
        let bem0 = b0 * em0;
        let bem1 = b1 * em1;
        bwd_chunks[idx] = bem0.to_array();
        bwd_chunks[idx + 1] = bem1.to_array();
        bwd_acc0 += bem0;
        bwd_acc1 += bem1;
        idx += 2;
    }
    if idx < fwd_chunks.len() {
        let bw0 = f32x8::new(bwd_chunks[idx]);
        let fw0 = f32x8::new(fwd_chunks[idx]);
        let m0 = eq_zero_mask(&mm_chunks[idx]);
        let b0 = scale_v.mul_add(bw0, shift_v);
        let post0 = fw0 * b0;
        fwd_chunks[idx] = post0.to_array();
        state_acc0 += post0;

        let em0 = m0.select(p_err_v, p_no_err_v);
        let bem0 = b0 * em0;
        bwd_chunks[idx] = bem0.to_array();
        bwd_acc0 += bem0;
    }

    let mut bwd_tail_sum = 0.0_f32;
    let mut state_tail_sum = 0.0_f32;
    for ((f, b_slot), &mm) in fwd_tail
        .iter_mut()
        .zip(bwd_tail.iter_mut())
        .zip(mm_tail.iter())
    {
        let b = scale.mul_add(*b_slot, shift);
        let post = (*f) * b;
        *f = post;
        state_tail_sum += post;

        let em = if mm != 0 { p_no_err } else { p_err };
        let b_em = b * em;
        *b_slot = b_em;
        bwd_tail_sum += b_em;
    }

    let state_sum = (state_acc0 + state_acc1).reduce_add() + state_tail_sum;
    let bwd_val_sum = (bwd_acc0 + bwd_acc1).reduce_add() + bwd_tail_sum;

    if state_sum > 0.0 {
        let inv_state_sum = 1.0_f32 / state_sum;
        let inv_v = f32x8::splat(inv_state_sum);
        let (fwd_chunks2, fwd_tail2) = fwd_row[..n_states].as_chunks_mut::<8>();
        for fc in fwd_chunks2 {
            let v = f32x8::new(*fc) * inv_v;
            *fc = v.to_array();
        }
        for v in fwd_tail2 {
            *v *= inv_state_sum;
        }
    } else {
        fwd_row.fill(inv_n_states);
    }

    if bwd_val_sum > 0.0 {
        bwd_val_sum
    } else {
        1.0
    }
}

fn set_fwd_values_exact(
    imp_data: &ImpData<'_>,
    n_clusters: usize,
    n_states: usize,
    alleles_match: &[u8],
    fwd_val: &mut [f32],
) {
    let n_states_f = n_states as f32;
    let mut last_sum = 1.0_f32;

    // m == 0
    {
        let p_err = imp_data.err_prob(0);
        let p_no_err = 1.0_f32 - p_err;
        let match_row = &alleles_match[..n_states];
        let fwd_row = &mut fwd_val[..n_states];
        let mut sum = 0.0_f32;
        for j in 0..n_states {
            let em = if match_row[j] != 0 { p_no_err } else { p_err };
            fwd_row[j] = em;
            sum += em;
        }
        if sum > 0.0 {
            last_sum = sum;
        }
    }

    for m in 1..n_clusters {
        let p_recomb = imp_data.p_recomb(m);
        let p_err = imp_data.err_prob(m);
        let p_no_err = 1.0_f32 - p_err;
        let shift = p_recomb / n_states_f;
        let scale = (1.0_f32 - p_recomb) / last_sum;
        let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
        let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
        let prev_row = &prev_slice[(m - 1) * n_states..m * n_states];
        let cur_row = &mut cur_slice[..n_states];
        let mut sum = 0.0_f32;
        for j in 0..n_states {
            let em = if match_row[j] != 0 { p_no_err } else { p_err };
            let v = em * (scale * prev_row[j] + shift);
            cur_row[j] = v;
            sum += v;
        }
        if sum == 0.0 {
            cur_row.fill(1.0_f32 / n_states_f);
            last_sum = 1.0_f32;
        } else {
            last_sum = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn set_bwd_value_exact(
    imp_data: &ImpData<'_>,
    m: usize,
    n_clusters: usize,
    n_states: usize,
    last_sum: f32,
    alleles_match: &[u8],
    fwd_val: &mut [f32],
    bwd_val: &mut [f32],
) -> f32 {
    let m_p1 = m + 1;
    let p_recomb = if m_p1 < n_clusters {
        imp_data.p_recomb(m_p1)
    } else {
        0.0_f32
    };
    let p_err = imp_data.err_prob(m);
    let p_no_err = 1.0_f32 - p_err;
    let n_states_f = n_states as f32;
    let scale = (1.0_f32 - p_recomb) / last_sum;
    let shift = p_recomb / n_states_f;
    let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];
    let mut bwd_val_sum = 0.0_f32;
    let mut state_sum = 0.0_f32;
    for j in 0..n_states {
        let b = scale * bwd_val[j] + shift;
        let post = fwd_row[j] * b;
        fwd_row[j] = post;
        state_sum += post;
        let em = if match_row[j] != 0 { p_no_err } else { p_err };
        let b_em = b * em;
        bwd_val[j] = b_em;
        bwd_val_sum += b_em;
    }
    if state_sum > 0.0 {
        for v in fwd_row[..n_states].iter_mut() {
            *v /= state_sum;
        }
    } else {
        fwd_row[..n_states].fill(1.0_f32 / n_states_f);
    }
    if bwd_val_sum > 0.0 {
        bwd_val_sum
    } else {
        1.0
    }
}

/// Top-level parallel HMM imputation driver (`beagle5/imp/ImpLS.java`).
pub struct ImpLS;

impl ImpLS {
    /// Computes CSR-compacted HMM state probabilities for all target haplotypes in parallel
    /// using `rayon`.
    pub fn state_probs(imp_data: &ImpData<'_>) -> Vec<CsrStateProbs> {
        let ibs_haps = {
            let _prof = profiler::guard_imp_setup();
            ImpIbs::new(imp_data)
        };
        let n_targ_haps = imp_data.n_targ_haps();
        let n_clusters = imp_data.n_clusters();
        let max_states = imp_data.config().imp_states;

        let _prof = profiler::guard_imp_baum();
        (0..n_targ_haps)
            .into_par_iter()
            .map_init(
                || ImpWorkerScratch::new(n_clusters, max_states),
                |scratch, targ_hap| ImpLSBaum::impute_hap(imp_data, &ibs_haps, targ_hap, scratch),
            )
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_set_fwd(
        n_clusters: usize,
        n_states: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match: &[u8],
        fwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = {
            let p_err = err_prob_at(0);
            let p_no_err = 1.0_f32 - p_err;
            let match_row = &alleles_match[..n_states];
            let fwd_row = &mut fwd_val[..n_states];
            let mut sum = 0.0_f32;
            for j in 0..n_states {
                let em = if match_row[j] != 0 { p_no_err } else { p_err };
                fwd_row[j] = em;
                sum += em;
            }
            if sum > 0.0 { sum } else { 1.0 }
        };
        for m in 1..n_clusters {
            let p_recomb = p_recomb_at(m);
            let p_err = err_prob_at(m);
            let p_no_err = 1.0_f32 - p_err;
            let shift = p_recomb * inv_n_states;
            let scale = (1.0_f32 - p_recomb) / last_sum;
            let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
            let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
            let prev_row = &prev_slice[(m - 1) * n_states..m * n_states];
            let cur_row = &mut cur_slice[..n_states];
            let mut sum = 0.0_f32;
            for j in 0..n_states {
                let em = if match_row[j] != 0 { p_no_err } else { p_err };
                let v = em * scale.mul_add(prev_row[j], shift);
                cur_row[j] = v;
                sum += v;
            }
            if sum == 0.0 {
                cur_row.fill(inv_n_states);
                last_sum = 1.0;
            } else {
                last_sum = sum;
            }
        }
    }

    fn scalar_set_bwd(
        n_states: usize,
        last_sum: f32,
        p_recomb: f32,
        p_err: f32,
        match_row: &[u8],
        fwd_row: &mut [f32],
        bwd_val: &mut [f32],
    ) -> f32 {
        let p_no_err = 1.0_f32 - p_err;
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let scale = (1.0_f32 - p_recomb) / last_sum;
        let shift = p_recomb * inv_n_states;
        let mut bwd_val_sum = 0.0_f32;
        let mut state_sum = 0.0_f32;
        for j in 0..n_states {
            let b = scale.mul_add(bwd_val[j], shift);
            let post = fwd_row[j] * b;
            fwd_row[j] = post;
            state_sum += post;
            let em = if match_row[j] != 0 { p_no_err } else { p_err };
            let b_em = b * em;
            bwd_val[j] = b_em;
            bwd_val_sum += b_em;
        }
        if state_sum > 0.0 {
            let inv_state_sum = 1.0_f32 / state_sum;
            for v in fwd_row.iter_mut() {
                *v *= inv_state_sum;
            }
        } else {
            fwd_row.fill(inv_n_states);
        }
        if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 }
    }

    #[test]
    fn simd_imp_fwd_bwd_matches_scalar_within_1e5() {
        let n_clusters = 6usize;
        let err_probs = [0.002f32, 0.004, 0.001, 0.003, 0.005, 0.002];
        let p_recombs = [0.0f32, 0.03, 0.08, 0.02, 0.11, 0.04];

        for &n_states in &[1usize, 5, 7, 8, 9, 15, 16, 17, 31, 65, 283, 1603] {
            let mut alleles_match = vec![0u8; n_clusters * n_states];
            for (idx, slot) in alleles_match.iter_mut().enumerate() {
                *slot = u8::from((idx * 19 + 3) % 5 != 0);
            }

            let mut fwd_simd = vec![0.0f32; n_clusters * n_states];
            let mut fwd_scal = vec![0.0f32; n_clusters * n_states];

            set_fwd_values_raw(
                n_clusters,
                n_states,
                |m| err_probs[m],
                |m| p_recombs[m],
                &alleles_match,
                &mut fwd_simd,
            );
            scalar_set_fwd(
                n_clusters,
                n_states,
                |m| err_probs[m],
                |m| p_recombs[m],
                &alleles_match,
                &mut fwd_scal,
            );

            for (i, (&a, &b)) in fwd_simd.iter().zip(fwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} fwd[{i}] mismatch: {a} vs {b}"
                );
            }

            let inv_n = 1.0f32 / (n_states as f32);
            let mut bwd_simd = vec![inv_n; n_states];
            let mut bwd_scal = vec![inv_n; n_states];
            let mut sum_simd = 1.0f32;
            let mut sum_scal = 1.0f32;

            for m in (0..n_clusters).rev() {
                let p_rec = if m + 1 < n_clusters { p_recombs[m + 1] } else { 0.0 };
                let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
                sum_simd = set_bwd_value_raw(
                    n_states,
                    sum_simd,
                    p_rec,
                    err_probs[m],
                    match_row,
                    &mut fwd_simd[m * n_states..(m + 1) * n_states],
                    &mut bwd_simd,
                );
                sum_scal = scalar_set_bwd(
                    n_states,
                    sum_scal,
                    p_rec,
                    err_probs[m],
                    match_row,
                    &mut fwd_scal[m * n_states..(m + 1) * n_states],
                    &mut bwd_scal,
                );
                assert!(
                    (sum_simd - sum_scal).abs() < 1e-5,
                    "n={n_states} m={m} bwd sum mismatch: {sum_simd} vs {sum_scal}"
                );
            }

            for (i, (&a, &b)) in fwd_simd.iter().zip(fwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} post[{i}] mismatch: {a} vs {b}"
                );
            }
            for (i, (&a, &b)) in bwd_simd.iter().zip(bwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} bwd[{i}] mismatch: {a} vs {b}"
                );
            }
        }
    }
}
