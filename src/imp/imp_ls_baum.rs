//! Li & Stephens forward-backward HMM (`ImpLSBaum`) and parallel driver (`ImpLS`),
//! matching `beagle5/imp/ImpLSBaum.java` and `beagle5/imp/ImpLS.java`,
//! with unified multi-ISA hardware SIMD (`x86_64` AVX-512 + AVX2+FMA, `aarch64` NEON,
//! and portable `wide::f32x8`).

use crate::core::profiler;
use crate::core::simd::{dispatch_f32_simd, has_avx512, instantiate_f32_simd};
use crate::imp::imp_data::ImpData;
use crate::imp::imp_ibs::ImpIbs;
use crate::imp::imp_states::ImpStates;
use crate::imp::state_probs::{
    BlockStateStaging, BucketBrick, CsrStateProbs, PRIMARY_COMPACT_THRESHOLD, WindowStateProbs,
    encode_q16, select_compact_candidates, select_top_k_slots,
};
use rayon::prelude::*;
use std::ops::Range;

const IMP_CHK_STRIDE: usize = 64;

#[inline(always)]
fn bit_at(bits: &[u64], j: usize) -> u64 {
    (bits[j >> 6] >> (j & 63)) & 1
}

/// Reusable per-thread scratch buffers for `ImpLSBaum` (zero inner-loop heap allocations).
pub struct ImpWorkerScratch {
    states: ImpStates,
    alleles_match_bits: Vec<u64>,
    fwd_val: Vec<f32>,
    bwd_val: Vec<f32>,
    chk_rows: Vec<f32>,
    chk_sums: Vec<f32>,
    block_fwd: Vec<f32>,
    cur_post: Vec<f32>,
    next_post: Vec<f32>,
    csr_candidates: Vec<(u32, f32)>,
    rev_cand_q16: Vec<(u32, u16, u16)>,
    cluster_spans: Vec<(u32, u32)>,
}

impl ImpWorkerScratch {
    /// Preallocates L2-sized checkpoint/block buffers for `(n_clusters, max_states)`.
    pub fn new(n_clusters: usize, max_states: usize) -> Self {
        let chk_blocks = n_clusters.div_ceil(IMP_CHK_STRIDE);
        let bit_cap = n_clusters.saturating_mul(max_states.div_ceil(64));
        Self {
            states: ImpStates::new(max_states),
            alleles_match_bits: Vec::with_capacity(bit_cap),
            fwd_val: Vec::new(),
            bwd_val: Vec::with_capacity(max_states),
            chk_rows: Vec::with_capacity(chk_blocks.saturating_mul(max_states)),
            chk_sums: Vec::with_capacity(chk_blocks),
            block_fwd: Vec::with_capacity(IMP_CHK_STRIDE.saturating_mul(max_states)),
            cur_post: Vec::with_capacity(max_states),
            next_post: Vec::with_capacity(max_states),
            csr_candidates: Vec::with_capacity(max_states.min(128)),
            rev_cand_q16: Vec::with_capacity(n_clusters.saturating_mul(16)),
            cluster_spans: Vec::with_capacity(n_clusters),
        }
    }
}

/// Forward-backward HMM solver for target haplotype imputation (`beagle5/imp/ImpLSBaum.java`).
pub struct ImpLSBaum;

impl ImpLSBaum {
    #[inline]
    fn run_hap_forward_backward_range(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        scratch: &mut ImpWorkerScratch,
    ) -> (usize, usize) {
        let total_clusters = imp_data.n_clusters();
        let hmm_start = hmm_range.start;
        let hmm_len = hmm_range.len();
        let n_states = scratch.states.ibs_states_bits_range(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range.clone(),
            &mut scratch.alleles_match_bits,
        );

        let needed = hmm_len * n_states;
        scratch.fwd_val.resize(needed, 0.0);
        scratch.bwd_val.resize(n_states, 0.0);

        let exact = imp_data.config().exact;
        if exact {
            assert_eq!(
                hmm_range,
                0..total_clusters,
                "exact mode requires full 0..n_clusters range"
            );
            set_fwd_values_exact_bits(
                imp_data,
                total_clusters,
                n_states,
                &scratch.alleles_match_bits,
                &mut scratch.fwd_val,
            );
            let inv_n_states = 1.0_f32 / (n_states as f32);
            scratch.bwd_val[..n_states].fill(inv_n_states);
            let mut last_sum = 1.0_f32;
            for m in (0..total_clusters).rev() {
                last_sum = set_bwd_value_exact_bits(
                    imp_data,
                    m,
                    total_clusters,
                    n_states,
                    last_sum,
                    &scratch.alleles_match_bits,
                    &mut scratch.fwd_val,
                    &mut scratch.bwd_val,
                );
            }
        } else {
            set_fwd_values_raw_bits(
                hmm_len,
                n_states,
                |lm| imp_data.err_prob(hmm_start + lm),
                |lm| imp_data.p_recomb(hmm_start + lm),
                &scratch.alleles_match_bits,
                &mut scratch.fwd_val,
            );
            set_bwd_values_raw_bits(
                hmm_len,
                n_states,
                |lm| imp_data.err_prob(hmm_start + lm),
                |lm| imp_data.p_recomb(hmm_start + lm),
                &scratch.alleles_match_bits,
                &mut scratch.fwd_val,
                &mut scratch.bwd_val,
            );
        }

        (hmm_len, n_states)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_hap_checkpointed_q16(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        scratch: &mut ImpWorkerScratch,
    ) -> usize {
        let active_start = active_clusters.start;
        let active_end = active_clusters.end;
        let active_len = active_end.saturating_sub(active_start);
        let n_states = scratch.states.ibs_states_bits_range(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range.clone(),
            &mut scratch.alleles_match_bits,
        );
        scratch.cluster_spans.clear();
        scratch.rev_cand_q16.clear();
        if active_len == 0 || n_states == 0 {
            return n_states;
        }
        let hmm_start = hmm_range.start;
        let hmm_len = hmm_range.len();
        let local_active_start = active_start - hmm_start;
        let local_active_end = active_end - hmm_start;
        let local_need_last = local_active_end.min(hmm_len - 1);
        let b_last = local_need_last / IMP_CHK_STRIDE;

        scratch.chk_rows.resize(b_last * n_states, 0.0);
        scratch.chk_sums.resize(b_last, 0.0);
        scratch.block_fwd.resize(IMP_CHK_STRIDE * n_states, 0.0);
        scratch.cur_post.resize(n_states, 0.0);
        scratch.next_post.resize(n_states, 0.0);
        scratch.bwd_val.resize(n_states, 0.0);
        scratch.cluster_spans.resize(active_len, (0, 0));

        let threshold = CsrStateProbs::threshold(n_states);
        let max_state_probs = imp_data.config().max_state_probs;

        run_checkpointed_q16_raw_bits(
            hmm_len,
            n_states,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            |lm| imp_data.err_prob(hmm_start + lm),
            |lm| imp_data.p_recomb(hmm_start + lm),
            &scratch.alleles_match_bits,
            &mut scratch.chk_rows,
            &mut scratch.chk_sums,
            &mut scratch.block_fwd,
            &mut scratch.cur_post,
            &mut scratch.next_post,
            &mut scratch.bwd_val,
            &mut scratch.csr_candidates,
            &mut scratch.rev_cand_q16,
            &mut scratch.cluster_spans,
        );
        n_states
    }

    /// Runs composite-state construction + forward-backward HMM for `targ_hap` using `scratch`,
    /// returning compacted `CsrStateProbs` directly from `ImpStates`'s mosaic segments.
    pub fn impute_hap(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        scratch: &mut ImpWorkerScratch,
    ) -> CsrStateProbs {
        let total_clusters = imp_data.n_clusters();
        if imp_data.config().exact {
            let (hmm_len, n_states) = Self::run_hap_forward_backward_range(
                imp_data,
                ibs_haps,
                targ_hap,
                0..total_clusters,
                scratch,
            );
            let needed = hmm_len * n_states;
            return CsrStateProbs::from_imp_states_and_baum(
                targ_hap,
                hmm_len,
                n_states,
                imp_data.n_ref_haps(),
                &mut scratch.states,
                &scratch.fwd_val[..needed],
                true,
                imp_data.config().max_state_probs,
                &mut scratch.csr_candidates,
            );
        }

        let n_states = Self::run_hap_checkpointed_q16(
            imp_data,
            ibs_haps,
            targ_hap,
            0..total_clusters,
            0..total_clusters,
            scratch,
        );
        CsrStateProbs::from_imp_states_and_preselected(
            targ_hap,
            total_clusters,
            n_states,
            imp_data.n_ref_haps(),
            &mut scratch.states,
            &scratch.cluster_spans,
            &scratch.rev_cand_q16,
        )
    }

    /// Runs composite-state construction + flanked `hmm_range` forward-backward HMM for `targ_hap`,
    /// writing compacted entries for `active_clusters` directly into `staging`.
    #[allow(clippy::too_many_arguments)]
    pub fn impute_hap_into_staging(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        lh: usize,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        scratch: &mut ImpWorkerScratch,
        staging: &mut BlockStateStaging,
    ) {
        let total_clusters = imp_data.n_clusters();
        if imp_data.config().exact {
            let (hmm_len, n_states) = Self::run_hap_forward_backward_range(
                imp_data,
                ibs_haps,
                targ_hap,
                hmm_range.clone(),
                scratch,
            );
            let needed = hmm_len * n_states;
            staging.compact_hap_subwindow(
                lh,
                hmm_range,
                active_clusters,
                total_clusters,
                n_states,
                imp_data.n_ref_haps(),
                &mut scratch.states,
                &scratch.fwd_val[..needed],
                true,
                imp_data.config().max_state_probs,
                &mut scratch.csr_candidates,
            );
            return;
        }

        let active_start = active_clusters.start;
        let active_end = active_clusters.end;
        assert!(
            hmm_range.start <= active_start && active_end <= hmm_range.end,
            "active_clusters {active_clusters:?} outside hmm_range {hmm_range:?}"
        );
        assert!(
            active_end == total_clusters || hmm_range.end > active_end,
            "hmm_range {hmm_range:?} must include right-flank cluster {active_end} (< {total_clusters})"
        );
        let n_states = Self::run_hap_checkpointed_q16(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range,
            active_clusters.clone(),
            scratch,
        );
        staging.append_hap_preselected(
            lh,
            active_clusters,
            n_states,
            imp_data.n_ref_haps(),
            &mut scratch.states,
            &scratch.cluster_spans,
            &scratch.rev_cand_q16,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_checkpointed_q16_raw_bits(
    hmm_len: usize,
    n_states: usize,
    local_active_start: usize,
    local_active_end: usize,
    max_state_probs: Option<usize>,
    threshold: f32,
    err_prob_at: impl Fn(usize) -> f32,
    p_recomb_at: impl Fn(usize) -> f32,
    alleles_match_bits: &[u64],
    chk_rows: &mut [f32],
    chk_sums: &mut [f32],
    block_fwd: &mut [f32],
    cur_post: &mut [f32],
    next_post: &mut [f32],
    bwd_val: &mut [f32],
    csr_candidates: &mut Vec<(u32, f32)>,
    rev_cand_q16: &mut Vec<(u32, u16, u16)>,
    cluster_spans: &mut [(u32, u32)],
) {
    if hmm_len == 0 || n_states == 0 {
        return;
    }
    let n_words = n_states.div_ceil(64);
    assert!(alleles_match_bits.len() >= hmm_len * n_words);
    assert!(
        cur_post.len() >= n_states && next_post.len() >= n_states && bwd_val.len() >= n_states
    );
    dispatch_f32_simd!(
        has_avx512(),
        run_checkpointed_q16(
            hmm_len,
            n_states,
            n_words,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            &err_prob_at,
            &p_recomb_at,
            alleles_match_bits,
            chk_rows,
            chk_sums,
            block_fwd,
            cur_post,
            next_post,
            bwd_val,
            csr_candidates,
            rev_cand_q16,
            cluster_spans,
        )
    );
}

fn set_fwd_values_raw_bits(
    n_clusters: usize,
    n_states: usize,
    err_prob_at: impl Fn(usize) -> f32,
    p_recomb_at: impl Fn(usize) -> f32,
    alleles_match_bits: &[u64],
    fwd_val: &mut [f32],
) {
    if n_clusters == 0 || n_states == 0 {
        return;
    }
    let n_words = n_states.div_ceil(64);
    assert!(alleles_match_bits.len() >= n_clusters * n_words);
    assert!(fwd_val.len() >= n_clusters * n_states);

    dispatch_f32_simd!(
        has_avx512(),
        set_fwd_values(
            n_clusters,
            n_states,
            n_words,
            &err_prob_at,
            &p_recomb_at,
            alleles_match_bits,
            fwd_val,
        )
    );
}

fn set_bwd_values_raw_bits(
    n_clusters: usize,
    n_states: usize,
    err_prob_at: impl Fn(usize) -> f32,
    p_recomb_at: impl Fn(usize) -> f32,
    alleles_match_bits: &[u64],
    fwd_val: &mut [f32],
    bwd_val: &mut [f32],
) {
    if n_clusters == 0 || n_states == 0 {
        return;
    }
    let n_words = n_states.div_ceil(64);
    assert!(alleles_match_bits.len() >= n_clusters * n_words);
    assert!(fwd_val.len() >= n_clusters * n_states);
    assert!(bwd_val.len() >= n_states);

    let inv_n_states = 1.0_f32 / (n_states as f32);
    bwd_val[..n_states].fill(inv_n_states);

    dispatch_f32_simd!(
        has_avx512(),
        set_bwd_values(
            n_clusters,
            n_states,
            n_words,
            &err_prob_at,
            &p_recomb_at,
            alleles_match_bits,
            fwd_val,
            bwd_val,
        )
    );
}

fn set_fwd_values_exact_bits(
    imp_data: &ImpData<'_>,
    n_clusters: usize,
    n_states: usize,
    alleles_match_bits: &[u64],
    fwd_val: &mut [f32],
) {
    let n_words = n_states.div_ceil(64);
    let n_states_f = n_states as f32;
    let mut last_sum = 1.0_f32;

    // m == 0
    {
        let p_err = imp_data.err_prob(0);
        let p_no_err = 1.0_f32 - p_err;
        let match_bits = &alleles_match_bits[..n_words];
        let fwd_row = &mut fwd_val[..n_states];
        let mut sum = 0.0_f32;
        for (j, slot) in fwd_row.iter_mut().enumerate() {
            let em = if bit_at(match_bits, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            *slot = em;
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
        let match_bits = &alleles_match_bits[m * n_words..(m + 1) * n_words];
        let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
        let prev_row = &prev_slice[(m - 1) * n_states..m * n_states];
        let cur_row = &mut cur_slice[..n_states];
        let mut sum = 0.0_f32;
        for j in 0..n_states {
            let em = if bit_at(match_bits, j) != 0 {
                p_no_err
            } else {
                p_err
            };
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
fn set_bwd_value_exact_bits(
    imp_data: &ImpData<'_>,
    m: usize,
    n_clusters: usize,
    n_states: usize,
    last_sum: f32,
    alleles_match_bits: &[u64],
    fwd_val: &mut [f32],
    bwd_val: &mut [f32],
) -> f32 {
    let n_words = n_states.div_ceil(64);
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
    let match_bits = &alleles_match_bits[m * n_words..(m + 1) * n_words];
    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];
    let mut bwd_val_sum = 0.0_f32;
    let mut state_sum = 0.0_f32;
    for j in 0..n_states {
        let b = scale * bwd_val[j] + shift;
        let post = fwd_row[j] * b;
        fwd_row[j] = post;
        state_sum += post;
        let em = if bit_at(match_bits, j) != 0 {
            p_no_err
        } else {
            p_err
        };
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

macro_rules! impl_imp_baum_isa {
    ($mod_name:ident, $simd_path:path $(, #[$tf:meta])?) => {
        mod $mod_name {
            use super::{
                bit_at, encode_q16, select_compact_candidates, select_top_k_slots,
                IMP_CHK_STRIDE, PRIMARY_COMPACT_THRESHOLD,
            };
            use $simd_path as S;

            $(#[$tf])?
            unsafe fn fwd_row0(
                bits0: &[u64],
                n_states: usize,
                p_err: f32,
                p_no_err: f32,
                out_row: &mut [f32],
            ) -> f32 {
                let ptr = out_row.as_mut_ptr();
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits0, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(bits0, j + S::LANES) },
                        p_err_v,
                        p_no_err_v,
                    );
                    unsafe {
                        S::store_ptr(ptr, j, em0);
                        S::store_ptr(ptr, j + S::LANES, em1);
                    }
                    acc0 = S::add(acc0, em0);
                    acc1 = S::add(acc1, em1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits0, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    unsafe { S::store_ptr(ptr, j, em0) };
                    acc0 = S::add(acc0, em0);
                    j += S::LANES;
                }
                let mut tail_sum = 0.0_f32;
                while j < n_states {
                    let em = if bit_at(bits0, j) != 0 { p_no_err } else { p_err };
                    out_row[j] = em;
                    tail_sum += em;
                    j += 1;
                }
                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                if sum > 0.0 { sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            unsafe fn fwd_row_step(
                bits_m: &[u64],
                prev_row: &[f32],
                cur_row: &mut [f32],
                n_states: usize,
                scale: f32,
                shift: f32,
                p_err: f32,
                p_no_err: f32,
                inv_n_states: f32,
            ) -> f32 {
                let prev_ptr = prev_row.as_ptr();
                let cur_ptr = cur_row.as_mut_ptr();
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j + S::LANES) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let (p0, p1) = unsafe {
                        (
                            S::load_ptr(prev_ptr, j),
                            S::load_ptr(prev_ptr, j + S::LANES),
                        )
                    };
                    let v0 = S::mul(em0, S::fmadd(scale_v, p0, shift_v));
                    let v1 = S::mul(em1, S::fmadd(scale_v, p1, shift_v));
                    unsafe {
                        S::store_ptr(cur_ptr, j, v0);
                        S::store_ptr(cur_ptr, j + S::LANES, v1);
                    }
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let p0 = unsafe { S::load_ptr(prev_ptr, j) };
                    let v0 = S::mul(em0, S::fmadd(scale_v, p0, shift_v));
                    unsafe { S::store_ptr(cur_ptr, j, v0) };
                    acc0 = S::add(acc0, v0);
                    j += S::LANES;
                }
                let mut tail_sum = 0.0_f32;
                while j < n_states {
                    let em = if bit_at(bits_m, j) != 0 { p_no_err } else { p_err };
                    let v = em * scale.mul_add(prev_row[j], shift);
                    cur_row[j] = v;
                    tail_sum += v;
                    j += 1;
                }
                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                if sum == 0.0 {
                    cur_row[..n_states].fill(inv_n_states);
                    1.0
                } else {
                    sum
                }
            }

            $(#[$tf])?
            unsafe fn bwd_step_only(
                bits_m: &[u64],
                bwd_val: &mut [f32],
                n_states: usize,
                scale: f32,
                shift: f32,
                p_err: f32,
                p_no_err: f32,
            ) -> f32 {
                let bptr = bwd_val.as_mut_ptr();
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let mut bwd_acc0 = S::zero();
                let mut bwd_acc1 = S::zero();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j + S::LANES) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let (bw0, bw1) =
                        unsafe { (S::load_ptr(bptr, j), S::load_ptr(bptr, j + S::LANES)) };
                    let bem0 = S::mul(S::fmadd(scale_v, bw0, shift_v), em0);
                    let bem1 = S::mul(S::fmadd(scale_v, bw1, shift_v), em1);
                    unsafe {
                        S::store_ptr(bptr, j, bem0);
                        S::store_ptr(bptr, j + S::LANES, bem1);
                    }
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    bwd_acc1 = S::add(bwd_acc1, bem1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let bw0 = unsafe { S::load_ptr(bptr, j) };
                    let bem0 = S::mul(S::fmadd(scale_v, bw0, shift_v), em0);
                    unsafe { S::store_ptr(bptr, j, bem0) };
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    j += S::LANES;
                }
                let mut bwd_tail_sum = 0.0_f32;
                while j < n_states {
                    let b = scale.mul_add(bwd_val[j], shift);
                    let em = if bit_at(bits_m, j) != 0 { p_no_err } else { p_err };
                    let b_em = b * em;
                    bwd_val[j] = b_em;
                    bwd_tail_sum += b_em;
                    j += 1;
                }
                let bwd_sum = S::reduce_add(S::add(bwd_acc0, bwd_acc1)) + bwd_tail_sum;
                if bwd_sum > 0.0 { bwd_sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            unsafe fn bwd_step_with_post_ptr(
                bits_m: &[u64],
                fptr: *const f32,
                bptr: *mut f32,
                pptr: *mut f32,
                n_states: usize,
                scale: f32,
                shift: f32,
                p_err: f32,
                p_no_err: f32,
            ) -> (f32, f32) {
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let mut bwd_acc0 = S::zero();
                let mut bwd_acc1 = S::zero();
                let mut state_acc0 = S::zero();
                let mut state_acc1 = S::zero();
                let step2 = S::LANES * 2;
                let mut j = 0usize;
                while j + step2 <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let em1 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j + S::LANES) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let (fw0, fw1, bw0, bw1) = unsafe {
                        (
                            S::load_ptr(fptr, j),
                            S::load_ptr(fptr, j + S::LANES),
                            S::load_ptr(bptr, j),
                            S::load_ptr(bptr, j + S::LANES),
                        )
                    };
                    let b0 = S::fmadd(scale_v, bw0, shift_v);
                    let b1 = S::fmadd(scale_v, bw1, shift_v);
                    let post0 = S::mul(fw0, b0);
                    let post1 = S::mul(fw1, b1);
                    let bem0 = S::mul(b0, em0);
                    let bem1 = S::mul(b1, em1);
                    unsafe {
                        S::store_ptr(pptr, j, post0);
                        S::store_ptr(pptr, j + S::LANES, post1);
                        S::store_ptr(bptr, j, bem0);
                        S::store_ptr(bptr, j + S::LANES, bem1);
                    }
                    state_acc0 = S::add(state_acc0, post0);
                    state_acc1 = S::add(state_acc1, post1);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    bwd_acc1 = S::add(bwd_acc1, bem1);
                    j += step2;
                }
                if j + S::LANES <= n_states {
                    let em0 = S::select(
                        unsafe { S::mask_from_bits(bits_m, j) },
                        p_err_v,
                        p_no_err_v,
                    );
                    let (fw0, bw0) =
                        unsafe { (S::load_ptr(fptr, j), S::load_ptr(bptr, j)) };
                    let b0 = S::fmadd(scale_v, bw0, shift_v);
                    let post0 = S::mul(fw0, b0);
                    let bem0 = S::mul(b0, em0);
                    unsafe {
                        S::store_ptr(pptr, j, post0);
                        S::store_ptr(bptr, j, bem0);
                    }
                    state_acc0 = S::add(state_acc0, post0);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    j += S::LANES;
                }
                let mut bwd_tail_sum = 0.0_f32;
                let mut state_tail_sum = 0.0_f32;
                while j < n_states {
                    let b = unsafe { scale.mul_add(*bptr.add(j), shift) };
                    let post = unsafe { (*fptr.add(j)) * b };
                    unsafe { *pptr.add(j) = post };
                    state_tail_sum += post;
                    let em = if bit_at(bits_m, j) != 0 { p_no_err } else { p_err };
                    let b_em = b * em;
                    unsafe { *bptr.add(j) = b_em };
                    bwd_tail_sum += b_em;
                    j += 1;
                }
                let state_sum = S::reduce_add(S::add(state_acc0, state_acc1)) + state_tail_sum;
                let bwd_val_sum = S::reduce_add(S::add(bwd_acc0, bwd_acc1)) + bwd_tail_sum;
                (state_sum, bwd_val_sum)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            unsafe fn norm_and_scan_post(
                cur_p: &mut [f32],
                next_p: &[f32],
                n_states: usize,
                is_active: bool,
                same_p1: bool,
                inv_state_sum: f32,
                cut: f32,
                candidates: &mut Vec<(u32, f32)>,
            ) {
                let inv_v = S::splat(inv_state_sum);
                let cur_ptr = cur_p.as_mut_ptr();
                if !is_active {
                    let mut j = 0usize;
                    while j + S::LANES <= n_states {
                        let p = S::mul(unsafe { S::load_ptr(cur_ptr, j) }, inv_v);
                        unsafe { S::store_ptr(cur_ptr, j, p) };
                        j += S::LANES;
                    }
                    while j < n_states {
                        cur_p[j] *= inv_state_sum;
                        j += 1;
                    }
                    return;
                }
                let cut_v = S::splat(cut);
                let next_ptr = next_p.as_ptr();
                let mut j = 0usize;
                while j + S::LANES <= n_states {
                    let p = S::mul(unsafe { S::load_ptr(cur_ptr, j) }, inv_v);
                    unsafe { S::store_ptr(cur_ptr, j, p) };
                    let vmax = if same_p1 {
                        p
                    } else {
                        S::max(p, unsafe { S::load_ptr(next_ptr, j) })
                    };
                    let mut mask = S::gt_bitmask(vmax, cut_v);
                    if mask != 0 {
                        let mut arr = [0.0_f32; 16];
                        S::store_lanes(vmax, &mut arr);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            candidates.push(((j + lane) as u32, arr[lane]));
                            mask &= mask - 1;
                        }
                    }
                    j += S::LANES;
                }
                while j < n_states {
                    let np = cur_p[j] * inv_state_sum;
                    cur_p[j] = np;
                    let s = if same_p1 { np } else { np.max(next_p[j]) };
                    if s > cut {
                        candidates.push((j as u32, s));
                    }
                    j += 1;
                }
            }

            $(#[$tf])?
            pub unsafe fn set_fwd_values(
                n_clusters: usize,
                n_states: usize,
                n_words: usize,
                err_prob_at: &impl Fn(usize) -> f32,
                p_recomb_at: &impl Fn(usize) -> f32,
                alleles_match_bits: &[u64],
                fwd_val: &mut [f32],
            ) {
                let inv_n_states = 1.0_f32 / (n_states as f32);
                let mut last_sum = unsafe {
                    fwd_row0(
                        &alleles_match_bits[..n_words],
                        n_states,
                        err_prob_at(0),
                        1.0_f32 - err_prob_at(0),
                        &mut fwd_val[..n_states],
                    )
                };
                for m in 1..n_clusters {
                    let p_recomb = p_recomb_at(m);
                    let p_err = err_prob_at(m);
                    let p_no_err = 1.0_f32 - p_err;
                    let shift = p_recomb * inv_n_states;
                    let scale = (1.0_f32 - p_recomb) / last_sum;
                    let match_bits = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                    let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
                    last_sum = unsafe {
                        fwd_row_step(
                            match_bits,
                            &prev_slice[(m - 1) * n_states..m * n_states],
                            &mut cur_slice[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            p_no_err,
                            inv_n_states,
                        )
                    };
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn set_bwd_values(
                n_clusters: usize,
                n_states: usize,
                n_words: usize,
                err_prob_at: &impl Fn(usize) -> f32,
                p_recomb_at: &impl Fn(usize) -> f32,
                alleles_match_bits: &[u64],
                fwd_val: &mut [f32],
                bwd_val: &mut [f32],
            ) {
                let inv_n_states = 1.0_f32 / (n_states as f32);
                let mut last_sum = 1.0_f32;
                let bptr = bwd_val.as_mut_ptr();
                for m in (0..n_clusters).rev() {
                    let p_recomb = if m + 1 < n_clusters {
                        p_recomb_at(m + 1)
                    } else {
                        0.0_f32
                    };
                    let p_err = err_prob_at(m);
                    let p_no_err = 1.0_f32 - p_err;
                    let scale = (1.0_f32 - p_recomb) / last_sum;
                    let shift = p_recomb * inv_n_states;
                    let match_bits = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                    let row_ptr = fwd_val[m * n_states..(m + 1) * n_states].as_mut_ptr();
                    let (state_sum, bwd_val_sum) = unsafe {
                        bwd_step_with_post_ptr(
                            match_bits,
                            row_ptr,
                            bptr,
                            row_ptr,
                            n_states,
                            scale,
                            shift,
                            p_err,
                            p_no_err,
                        )
                    };
                    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];
                    if state_sum > 0.0 {
                        let inv_state_sum = 1.0_f32 / state_sum;
                        let inv_v = S::splat(inv_state_sum);
                        let fptr = fwd_row.as_mut_ptr();
                        let mut j = 0usize;
                        while j + S::LANES <= n_states {
                            let v = S::mul(unsafe { S::load_ptr(fptr, j) }, inv_v);
                            unsafe { S::store_ptr(fptr, j, v) };
                            j += S::LANES;
                        }
                        while j < n_states {
                            fwd_row[j] *= inv_state_sum;
                            j += 1;
                        }
                    } else {
                        fwd_row.fill(inv_n_states);
                    }
                    last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub unsafe fn run_checkpointed_q16<'a>(
                hmm_len: usize,
                n_states: usize,
                n_words: usize,
                local_active_start: usize,
                local_active_end: usize,
                max_state_probs: Option<usize>,
                threshold: f32,
                err_prob_at: &impl Fn(usize) -> f32,
                p_recomb_at: &impl Fn(usize) -> f32,
                alleles_match_bits: &[u64],
                chk_rows: &mut [f32],
                chk_sums: &mut [f32],
                block_fwd: &mut [f32],
                mut cur_post: &'a mut [f32],
                mut next_post: &'a mut [f32],
                bwd_val: &mut [f32],
                csr_candidates: &mut Vec<(u32, f32)>,
                rev_cand_q16: &mut Vec<(u32, u16, u16)>,
                cluster_spans: &mut [(u32, u32)],
            ) {
                let inv_n_states = 1.0_f32 / (n_states as f32);
                let local_need_last = local_active_end.min(hmm_len - 1);
                let b_first = local_active_start / IMP_CHK_STRIDE;
                let b_last = local_need_last / IMP_CHK_STRIDE;

                // 1. Forward checkpoint pass over 0 .. b_last * 64 using two L1 rows.
                if b_last > 0 {
                    let p_err = err_prob_at(0);
                    let p_no_err = 1.0_f32 - p_err;
                    let mut last_sum = unsafe {
                        fwd_row0(
                            &alleles_match_bits[..n_words],
                            n_states,
                            p_err,
                            p_no_err,
                            &mut cur_post[..n_states],
                        )
                    };
                    let end_chk = b_last * IMP_CHK_STRIDE;
                    for m in 1..end_chk {
                        let p_recomb = p_recomb_at(m);
                        let p_err = err_prob_at(m);
                        let p_no_err = 1.0_f32 - p_err;
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        last_sum = unsafe {
                            fwd_row_step(
                                bits_m,
                                &cur_post[..n_states],
                                &mut next_post[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                p_no_err,
                                inv_n_states,
                            )
                        };
                        std::mem::swap(&mut cur_post, &mut next_post);
                        if (m + 1) % IMP_CHK_STRIDE == 0 {
                            let chk_idx = (m + 1) / IMP_CHK_STRIDE - 1;
                            chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states]
                                .copy_from_slice(&cur_post[..n_states]);
                            chk_sums[chk_idx] = last_sum;
                        }
                    }
                }

                // 2. Right-flank backward-only pass (no posteriors needed).
                bwd_val[..n_states].fill(inv_n_states);
                let mut last_sum = 1.0_f32;
                for m in ((local_need_last + 1)..hmm_len).rev() {
                    let p_recomb = if m + 1 < hmm_len {
                        p_recomb_at(m + 1)
                    } else {
                        0.0_f32
                    };
                    let p_err = err_prob_at(m);
                    let p_no_err = 1.0_f32 - p_err;
                    let scale = (1.0_f32 - p_recomb) / last_sum;
                    let shift = p_recomb * inv_n_states;
                    let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                    last_sum = unsafe {
                        bwd_step_only(
                            bits_m,
                            &mut bwd_val[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            p_no_err,
                        )
                    };
                }

                // 3. Block-by-block backward pass + L2 forward replay + fused candidate selection.
                let initial_cut = if max_state_probs.is_some() {
                    PRIMARY_COMPACT_THRESHOLD
                } else {
                    threshold
                };
                let mut cur_p = cur_post;
                let mut next_p = next_post;

                for b_idx in (b_first..=b_last).rev() {
                    let b_start = b_idx * IMP_CHK_STRIDE;
                    let b_end = ((b_idx + 1) * IMP_CHK_STRIDE).min(local_need_last + 1);

                    let mut fwd_last_sum = if b_idx == 0 {
                        let p_err = err_prob_at(0);
                        let p_no_err = 1.0_f32 - p_err;
                        unsafe {
                            fwd_row0(
                                &alleles_match_bits[..n_words],
                                n_states,
                                p_err,
                                p_no_err,
                                &mut block_fwd[..n_states],
                            )
                        }
                    } else {
                        let chk_idx = b_idx - 1;
                        let p_recomb = p_recomb_at(b_start);
                        let p_err = err_prob_at(b_start);
                        let p_no_err = 1.0_f32 - p_err;
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / chk_sums[chk_idx];
                        let bits_m = &alleles_match_bits[b_start * n_words..(b_start + 1) * n_words];
                        unsafe {
                            fwd_row_step(
                                bits_m,
                                &chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states],
                                &mut block_fwd[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                p_no_err,
                                inv_n_states,
                            )
                        }
                    };

                    for m in (b_start + 1)..b_end {
                        let lm = m - b_start;
                        let p_recomb = p_recomb_at(m);
                        let p_err = err_prob_at(m);
                        let p_no_err = 1.0_f32 - p_err;
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / fwd_last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let (prev_slice, cur_slice) = block_fwd.split_at_mut(lm * n_states);
                        let prev_row = &prev_slice[(lm - 1) * n_states..lm * n_states];
                        let cur_row = &mut cur_slice[..n_states];
                        fwd_last_sum = unsafe {
                            fwd_row_step(
                                bits_m,
                                prev_row,
                                cur_row,
                                n_states,
                                scale,
                                shift,
                                p_err,
                                p_no_err,
                                inv_n_states,
                            )
                        };
                    }

                    let m_lo = b_start.max(local_active_start);
                    for m in (m_lo..b_end).rev() {
                        let lm = m - b_start;
                        let p_recomb = if m + 1 < hmm_len {
                            p_recomb_at(m + 1)
                        } else {
                            0.0_f32
                        };
                        let p_err = err_prob_at(m);
                        let p_no_err = 1.0_f32 - p_err;
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let shift = p_recomb * inv_n_states;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let fwd_row = &block_fwd[lm * n_states..(lm + 1) * n_states];

                        let (state_sum, bwd_val_sum) = unsafe {
                            bwd_step_with_post_ptr(
                                bits_m,
                                fwd_row.as_ptr(),
                                bwd_val.as_mut_ptr(),
                                cur_p.as_mut_ptr(),
                                n_states,
                                scale,
                                shift,
                                p_err,
                                p_no_err,
                            )
                        };
                        last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };

                        let is_active = m < local_active_end;
                        let same_p1 = m + 1 == hmm_len;
                        csr_candidates.clear();
                        if state_sum > 0.0 {
                            let inv_state_sum = 1.0_f32 / state_sum;
                            unsafe {
                                norm_and_scan_post(
                                    &mut cur_p[..n_states],
                                    &next_p[..n_states],
                                    n_states,
                                    is_active,
                                    same_p1,
                                    inv_state_sum,
                                    initial_cut,
                                    csr_candidates,
                                );
                            }
                        } else {
                            cur_p[..n_states].fill(inv_n_states);
                        }

                        if is_active {
                            let p1_row = if same_p1 {
                                &cur_p[..n_states]
                            } else {
                                &next_p[..n_states]
                            };
                            if state_sum > 0.0 && !csr_candidates.is_empty() {
                                if let Some(cap) = max_state_probs {
                                    select_top_k_slots(csr_candidates, cap.max(1));
                                }
                            } else {
                                select_compact_candidates(
                                    &cur_p[..n_states],
                                    p1_row,
                                    threshold,
                                    max_state_probs,
                                    csr_candidates,
                                );
                            }

                            let start_idx = rev_cand_q16.len() as u32;
                            let cnt = csr_candidates.len() as u32;
                            cluster_spans[m - local_active_start] = (start_idx, cnt);
                            rev_cand_q16.reserve(csr_candidates.len());
                            for &(j_u32, _) in csr_candidates.iter() {
                                let j = j_u32 as usize;
                                rev_cand_q16.push((
                                    j_u32,
                                    encode_q16(cur_p[j]),
                                    encode_q16(p1_row[j]),
                                ));
                            }
                        }
                        std::mem::swap(&mut cur_p, &mut next_p);
                    }
                }
            }
        }
    };
}

instantiate_f32_simd!(impl_imp_baum_isa);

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

    /// Computes cluster-major, progressively releasable [`WindowStateProbs`] over `active_clusters`
    /// by running haplotype blocks in parallel and storing cluster-major bricks directly.
    pub fn window_state_probs(
        imp_data: &ImpData<'_>,
        active_clusters: Range<usize>,
    ) -> WindowStateProbs {
        let ibs_haps = {
            let _prof = profiler::guard_imp_setup();
            ImpIbs::new(imp_data)
        };
        let n_clusters = imp_data.n_clusters();
        Self::window_state_probs_with_ibs(imp_data, &ibs_haps, 0..n_clusters, active_clusters)
    }

    /// Computes [`WindowStateProbs`] over `active_clusters` using pre-built `ibs_haps` and running
    /// the forward-backward HMM over `hmm_range` (enabling zero-shard flanked sub-window streaming).
    pub fn window_state_probs_with_ibs(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
    ) -> WindowStateProbs {
        let n_targ_haps = imp_data.n_targ_haps();
        let n_clusters = imp_data.n_clusters();
        let max_states = imp_data.config().imp_states;
        let n_threads = imp_data.config().nthreads.max(1);
        let hap_block_size = if n_targ_haps <= 1 {
            1
        } else {
            ((n_targ_haps / (n_threads * 8)).clamp(8, 128) & !1).max(2)
        };
        let active_len = active_clusters.len();
        if active_len == 0 || n_targ_haps == 0 {
            return WindowStateProbs::from_block_bricks(
                n_targ_haps,
                n_clusters,
                active_clusters,
                hap_block_size,
                Vec::new(),
            );
        }

        let n_blocks = n_targ_haps.div_ceil(hap_block_size);
        let n_ref_haps = imp_data.n_ref_haps();
        let exact = imp_data.config().exact;
        let hmm_len = hmm_range.len();

        let block_bricks: Vec<Vec<BucketBrick>> = {
            let _prof = profiler::guard_imp_baum();
            (0..n_blocks)
                .into_par_iter()
                .map_init(
                    || {
                        (
                            ImpWorkerScratch::new(hmm_len, max_states),
                            BlockStateStaging::new(),
                        )
                    },
                    |(scratch, staging), b_idx| {
                        let h0 = b_idx * hap_block_size;
                        let h1 = (h0 + hap_block_size).min(n_targ_haps);
                        let block_haps = h1 - h0;
                        staging.prepare_block(active_len, block_haps);
                        for lh in 0..block_haps {
                            ImpLSBaum::impute_hap_into_staging(
                                imp_data,
                                ibs_haps,
                                h0 + lh,
                                lh,
                                hmm_range.clone(),
                                active_clusters.clone(),
                                scratch,
                                staging,
                            );
                        }
                        staging.into_bucket_bricks(block_haps, active_len, n_ref_haps, exact)
                    },
                )
                .collect()
        };

        WindowStateProbs::from_block_bricks(
            n_targ_haps,
            n_clusters,
            active_clusters,
            hap_block_size,
            block_bricks,
        )
    }

    /// Estimates `WindowStateProbs` memory (bytes per target-haplotype × active-cluster) by
    /// probing up to 8 evenly-spaced target haplotypes across the full window.
    pub fn estimate_state_probs_bytes_per_hap_cluster(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        active_clusters: Range<usize>,
    ) -> f64 {
        let n_targ_haps = imp_data.n_targ_haps();
        let active_len = active_clusters.len();
        if n_targ_haps == 0 || active_len == 0 {
            return 8.0;
        }
        let n_clusters = imp_data.n_clusters();
        let max_states = imp_data.config().imp_states;
        let n_probe = n_targ_haps.min(8);

        let total_states: usize = {
            let _prof = profiler::guard_imp_baum();
            let exact = imp_data.config().exact;
            (0..n_probe)
                .into_par_iter()
                .map_init(
                    || ImpWorkerScratch::new(n_clusters, max_states),
                    |scratch, i| {
                        let h = if n_probe == 1 {
                            0
                        } else {
                            (i * n_targ_haps) / n_probe
                        };
                        if exact {
                            let csr = ImpLSBaum::impute_hap(imp_data, ibs_haps, h, scratch);
                            active_clusters.clone().map(|c| csr.n_states(c)).sum::<usize>()
                        } else {
                            ImpLSBaum::run_hap_checkpointed_q16(
                                imp_data,
                                ibs_haps,
                                h,
                                0..n_clusters,
                                active_clusters.clone(),
                                scratch,
                            );
                            scratch.rev_cand_q16.len()
                        }
                    },
                )
                .sum()
        };

        let avg_states = (total_states as f64) / ((n_probe * active_len) as f64);
        let entry_bytes = if imp_data.n_ref_haps() <= (u16::MAX as usize) + 1 {
            6.0
        } else {
            8.0
        };
        ((avg_states * entry_bytes) + 4.0).max(8.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_match_bits(n_clusters: usize, n_states: usize, alleles_match: &[u8]) -> Vec<u64> {
        let n_words = n_states.div_ceil(64);
        let mut out = vec![0u64; n_clusters * n_words];
        for m in 0..n_clusters {
            for j in 0..n_states {
                if alleles_match[m * n_states + j] != 0 {
                    out[m * n_words + (j >> 6)] |= 1u64 << (j & 63);
                }
            }
        }
        out
    }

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

    fn scalar_set_bwd_all(
        n_clusters: usize,
        n_states: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match: &[u8],
        fwd_val: &mut [f32],
        bwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        bwd_val.fill(inv_n_states);
        let mut last_sum = 1.0_f32;
        for m in (0..n_clusters).rev() {
            let p_recomb = if m + 1 < n_clusters {
                p_recomb_at(m + 1)
            } else {
                0.0_f32
            };
            let p_err = err_prob_at(m);
            let p_no_err = 1.0_f32 - p_err;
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
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
        }
    }

    #[test]
    fn simd_imp_fwd_bwd_matches_scalar_within_1e5() {
        let n_clusters = 6usize;
        let err_probs = [0.002f32, 0.004, 0.001, 0.003, 0.005, 0.002];
        let p_recombs = [0.0f32, 0.03, 0.08, 0.02, 0.11, 0.04];

        for &n_states in &[
            1usize, 5, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 280, 283, 1600,
        ] {
            let mut alleles_match = vec![0u8; n_clusters * n_states];
            for (idx, slot) in alleles_match.iter_mut().enumerate() {
                *slot = u8::from((idx * 19 + 3) % 5 != 0);
            }
            let match_bits = pack_match_bits(n_clusters, n_states, &alleles_match);
            let n_words = n_states.div_ceil(64);

            let mut fwd_simd = vec![0.0f32; n_clusters * n_states];
            let mut fwd_wide = vec![0.0f32; n_clusters * n_states];
            let mut fwd_scal = vec![0.0f32; n_clusters * n_states];

            set_fwd_values_raw_bits(
                n_clusters,
                n_states,
                |m| err_probs[m],
                |m| p_recombs[m],
                &match_bits,
                &mut fwd_simd,
            );
            unsafe {
                portable::set_fwd_values(
                    n_clusters,
                    n_states,
                    n_words,
                    &|m| err_probs[m],
                    &|m| p_recombs[m],
                    &match_bits,
                    &mut fwd_wide,
                );
            }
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
                assert!((fwd_wide[i] - b).abs() < 1e-5);
            }

            let mut bwd_simd = vec![0.0f32; n_states];
            let mut bwd_wide = vec![0.0f32; n_states];
            let mut bwd_scal = vec![0.0f32; n_states];

            set_bwd_values_raw_bits(
                n_clusters,
                n_states,
                |m| err_probs[m],
                |m| p_recombs[m],
                &match_bits,
                &mut fwd_simd,
                &mut bwd_simd,
            );
            bwd_wide.fill(1.0_f32 / (n_states as f32));
            unsafe {
                portable::set_bwd_values(
                    n_clusters,
                    n_states,
                    n_words,
                    &|m| err_probs[m],
                    &|m| p_recombs[m],
                    &match_bits,
                    &mut fwd_wide,
                    &mut bwd_wide,
                );
            }
            scalar_set_bwd_all(
                n_clusters,
                n_states,
                |m| err_probs[m],
                |m| p_recombs[m],
                &alleles_match,
                &mut fwd_scal,
                &mut bwd_scal,
            );

            for (i, (&a, &b)) in fwd_simd.iter().zip(fwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} post[{i}] mismatch: {a} vs {b}"
                );
                assert!((fwd_wide[i] - b).abs() < 1e-5);
            }
            for (i, (&a, &b)) in bwd_simd.iter().zip(bwd_scal.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "n={n_states} bwd[{i}] mismatch: {a} vs {b}"
                );
                assert!((bwd_wide[i] - b).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn checkpointed_imp_matches_full_matrix_bit_for_bit() {
        let n_clusters = 210usize;
        for &n_states in &[53usize, 96] {
            let n_words = n_states.div_ceil(64);
            let mut alleles_match = vec![0u8; n_clusters * n_states];
            for m in 0..n_clusters {
                for j in 0..n_states {
                    alleles_match[m * n_states + j] =
                        u8::from(((m * 37 + j * 13 + 7) % 11) != 0);
                }
            }
            let match_bits = pack_match_bits(n_clusters, n_states, &alleles_match);
            let err_prob_at = |m: usize| 0.001_f32 + ((m % 5) as f32) * 0.0007_f32;
            let p_recomb_at = |m: usize| 0.015_f32 + ((m % 7) as f32) * 0.004_f32;

            for n_ref_haps in [5000usize, 80000usize] {
                let mut ref_states = ImpStates::new(n_states);
                let mut ref_haps_flat = vec![0u32; n_clusters * n_states];
                let mut base_haps = vec![0u32; n_states];
                for j in 0..n_states {
                    base_haps[j] = ((j * 97 + 11) % n_ref_haps) as u32;
                    ref_states.comp_hap_hap[j].clear();
                    ref_states.comp_hap_end[j].clear();
                    let switch_c = ((j * 17) % (n_clusters - 20)) + 10;
                    let alt_h = ((j * 131 + 29) % n_ref_haps) as u32;
                    ref_states.comp_hap_hap[j].push(base_haps[j]);
                    ref_states.comp_hap_end[j].push(switch_c);
                    ref_states.comp_hap_hap[j].push(alt_h);
                    ref_states.comp_hap_end[j].push(n_clusters);
                    for m in 0..n_clusters {
                        ref_haps_flat[m * n_states + j] = if m < switch_c {
                            base_haps[j]
                        } else {
                            alt_h
                        };
                    }
                }

                for (hmm_range, active_clusters) in [
                    (15usize..195usize, 35usize..170usize),
                    (15usize..210usize, 140usize..210usize),
                    (0usize..n_clusters, 0usize..n_clusters),
                ] {
                    let hmm_start = hmm_range.start;
                    let hmm_len = hmm_range.len();
                    let local_active_start = active_clusters.start - hmm_start;
                    let local_active_end = active_clusters.end - hmm_start;
                    let hmm_bits =
                        &match_bits[hmm_start * n_words..hmm_range.end * n_words];

                    let mut fwd_full = vec![0.0_f32; hmm_len * n_states];
                    let mut bwd_full = vec![0.0_f32; n_states];
                    set_fwd_values_raw_bits(
                        hmm_len,
                        n_states,
                        |lm| err_prob_at(hmm_start + lm),
                        |lm| p_recomb_at(hmm_start + lm),
                        hmm_bits,
                        &mut fwd_full,
                    );
                    set_bwd_values_raw_bits(
                        hmm_len,
                        n_states,
                        |lm| err_prob_at(hmm_start + lm),
                        |lm| p_recomb_at(hmm_start + lm),
                        hmm_bits,
                        &mut fwd_full,
                        &mut bwd_full,
                    );

                    for max_sp in [None, Some(4usize)] {
                        let threshold = CsrStateProbs::threshold(n_states);

                        let mut ref_staging = BlockStateStaging::new();
                        ref_staging.prepare_block(active_clusters.len(), 1);
                        let mut ref_cands = Vec::new();
                        ref_staging.compact_hap_subwindow(
                            0,
                            hmm_range.clone(),
                            active_clusters.clone(),
                            n_clusters,
                            n_states,
                            n_ref_haps,
                            &mut ref_states,
                            &fwd_full,
                            false,
                            max_sp,
                            &mut ref_cands,
                        );
                        let ref_bricks = ref_staging.into_bucket_bricks(
                            1,
                            active_clusters.len(),
                            n_ref_haps,
                            false,
                        );

                        let local_need_last = local_active_end.min(hmm_len - 1);
                        let b_last = local_need_last / IMP_CHK_STRIDE;
                        let mut chk_rows = vec![0.0_f32; b_last * n_states];
                        let mut chk_sums = vec![0.0_f32; b_last];
                        let mut block_fwd = vec![0.0_f32; IMP_CHK_STRIDE * n_states];
                        let mut cur_post = vec![0.0_f32; n_states];
                        let mut next_post = vec![0.0_f32; n_states];
                        let mut bwd_val = vec![0.0_f32; n_states];
                        let mut csr_cands = Vec::new();
                        let mut rev_cand_q16 = Vec::new();
                        let mut cluster_spans = vec![(0u32, 0u32); active_clusters.len()];

                        run_checkpointed_q16_raw_bits(
                            hmm_len,
                            n_states,
                            local_active_start,
                            local_active_end,
                            max_sp,
                            threshold,
                            |lm| err_prob_at(hmm_start + lm),
                            |lm| p_recomb_at(hmm_start + lm),
                            hmm_bits,
                            &mut chk_rows,
                            &mut chk_sums,
                            &mut block_fwd,
                            &mut cur_post,
                            &mut next_post,
                            &mut bwd_val,
                            &mut csr_cands,
                            &mut rev_cand_q16,
                            &mut cluster_spans,
                        );

                        let mut chk_staging = BlockStateStaging::new();
                        chk_staging.prepare_block(active_clusters.len(), 1);
                        chk_staging.append_hap_preselected(
                            0,
                            active_clusters.clone(),
                            n_states,
                            n_ref_haps,
                            &mut ref_states,
                            &cluster_spans,
                            &rev_cand_q16,
                        );
                        let chk_bricks = chk_staging.into_bucket_bricks(
                            1,
                            active_clusters.len(),
                            n_ref_haps,
                            false,
                        );

                        assert_eq!(chk_bricks, ref_bricks);
                        if hmm_range == (0..n_clusters) && active_clusters == (0..n_clusters) {
                            let ref_csr = CsrStateProbs::from_imp_states_and_baum(
                                0,
                                n_clusters,
                                n_states,
                                n_ref_haps,
                                &mut ref_states,
                                &fwd_full,
                                false,
                                max_sp,
                                &mut ref_cands,
                            );
                            let chk_csr = CsrStateProbs::from_imp_states_and_preselected(
                                0,
                                n_clusters,
                                n_states,
                                n_ref_haps,
                                &mut ref_states,
                                &cluster_spans,
                                &rev_cand_q16,
                            );
                            assert_eq!(chk_csr, ref_csr);
                        }

                        // Also verify portable wide checkpointed kernel against portable full-matrix reference.
                        let mut fwd_wide = vec![0.0_f32; hmm_len * n_states];
                        let mut bwd_wide = vec![1.0_f32 / (n_states as f32); n_states];
                        unsafe {
                            portable::set_fwd_values(
                                hmm_len,
                                n_states,
                                n_words,
                                &|lm| err_prob_at(hmm_start + lm),
                                &|lm| p_recomb_at(hmm_start + lm),
                                hmm_bits,
                                &mut fwd_wide,
                            );
                            portable::set_bwd_values(
                                hmm_len,
                                n_states,
                                n_words,
                                &|lm| err_prob_at(hmm_start + lm),
                                &|lm| p_recomb_at(hmm_start + lm),
                                hmm_bits,
                                &mut fwd_wide,
                                &mut bwd_wide,
                            );
                        }
                        let mut ref_wide_staging = BlockStateStaging::new();
                        ref_wide_staging.prepare_block(active_clusters.len(), 1);
                        ref_wide_staging.compact_hap_subwindow(
                            0,
                            hmm_range.clone(),
                            active_clusters.clone(),
                            n_clusters,
                            n_states,
                            n_ref_haps,
                            &mut ref_states,
                            &fwd_wide,
                            false,
                            max_sp,
                            &mut ref_cands,
                        );
                        let ref_wide_bricks = ref_wide_staging.into_bucket_bricks(
                            1,
                            active_clusters.len(),
                            n_ref_haps,
                            false,
                        );
                        rev_cand_q16.clear();
                        unsafe {
                            portable::run_checkpointed_q16(
                                hmm_len,
                                n_states,
                                n_words,
                                local_active_start,
                                local_active_end,
                                max_sp,
                                threshold,
                                &|lm| err_prob_at(hmm_start + lm),
                                &|lm| p_recomb_at(hmm_start + lm),
                                hmm_bits,
                                &mut chk_rows,
                                &mut chk_sums,
                                &mut block_fwd,
                                &mut cur_post,
                                &mut next_post,
                                &mut bwd_val,
                                &mut csr_cands,
                                &mut rev_cand_q16,
                                &mut cluster_spans,
                            );
                        }
                        let mut chk_wide_staging = BlockStateStaging::new();
                        chk_wide_staging.prepare_block(active_clusters.len(), 1);
                        chk_wide_staging.append_hap_preselected(
                            0,
                            active_clusters.clone(),
                            n_states,
                            n_ref_haps,
                            &mut ref_states,
                            &cluster_spans,
                            &rev_cand_q16,
                        );
                        let chk_wide_bricks = chk_wide_staging.into_bucket_bricks(
                            1,
                            active_clusters.len(),
                            n_ref_haps,
                            false,
                        );
                        assert_eq!(chk_wide_bricks, ref_wide_bricks);

                        if hmm_range == (0..n_clusters) && active_clusters == (0..n_clusters) {
                            let ref_wide_csr = CsrStateProbs::from_imp_states_and_baum(
                                0,
                                n_clusters,
                                n_states,
                                n_ref_haps,
                                &mut ref_states,
                                &fwd_wide,
                                false,
                                max_sp,
                                &mut ref_cands,
                            );
                            let chk_wide_csr = CsrStateProbs::from_imp_states_and_preselected(
                                0,
                                n_clusters,
                                n_states,
                                n_ref_haps,
                                &mut ref_states,
                                &cluster_spans,
                                &rev_cand_q16,
                            );
                            assert_eq!(chk_wide_csr, ref_wide_csr);
                        }
                    }
                }
            }
        }
    }
}
