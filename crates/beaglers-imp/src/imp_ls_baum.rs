//! Li & Stephens forward-backward HMM (`ImpLSBaum`) and parallel driver (`ImpLS`),
//! matching `beagle5/imp/ImpLSBaum.java` and `beagle5/imp/ImpLS.java`.

use crate::imp_data::ImpData;
use crate::imp_ibs::ImpIbs;
use crate::imp_states::ImpStates;
use crate::state_probs::CsrStateProbs;
use rayon::prelude::*;

/// Reusable per-thread scratch buffers for `ImpLSBaum` (zero inner-loop heap allocations).
pub struct ImpWorkerScratch {
    states: ImpStates,
    hap_indices: Vec<u32>,
    alleles_match: Vec<u8>,
    fwd_val: Vec<f32>,
    bwd_val: Vec<f32>,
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

        set_fwd_values(
            imp_data,
            n_clusters,
            n_states,
            &scratch.alleles_match,
            &mut scratch.fwd_val,
        );

        let inv_n_states = 1.0_f32 / (n_states as f32);
        scratch.bwd_val[..n_states].fill(inv_n_states);
        let mut last_sum = 1.0_f32;
        for m in (0..n_clusters).rev() {
            last_sum = set_bwd_value(
                imp_data,
                m,
                n_clusters,
                n_states,
                last_sum,
                &scratch.alleles_match,
                &mut scratch.fwd_val,
                &mut scratch.bwd_val,
            );
        }

        CsrStateProbs::from_baum_buffers(
            targ_hap,
            n_clusters,
            n_states,
            &scratch.hap_indices[..needed],
            &scratch.fwd_val[..needed],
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
    let inv_n_states = 1.0_f32 / (n_states as f32);

    // m == 0
    let mut last_sum = {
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
        if sum > 0.0 { sum } else { 1.0 }
    };

    for m in 1..n_clusters {
        let p_recomb = imp_data.p_recomb(m);
        let p_err = imp_data.err_prob(m);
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
    let p_no_err = 1.0_f32 - p_err;
    let inv_n_states = 1.0_f32 / (n_states as f32);
    let scale = (1.0_f32 - p_recomb) / last_sum;
    let shift = p_recomb * inv_n_states;

    let match_row = &alleles_match[m * n_states..(m + 1) * n_states];
    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];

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
        let ibs_haps = ImpIbs::new(imp_data);
        let n_targ_haps = imp_data.n_targ_haps();
        let n_clusters = imp_data.n_clusters();
        let max_states = imp_data.config().imp_states;

        (0..n_targ_haps)
            .into_par_iter()
            .map_init(
                || ImpWorkerScratch::new(n_clusters, max_states),
                |scratch, targ_hap| ImpLSBaum::impute_hap(imp_data, &ibs_haps, targ_hap, scratch),
            )
            .collect()
    }
}
