//! Li & Stephens forward-backward HMM (`ImpLSBaum`) and parallel driver (`ImpLS`),
//! matching `beagle5/imp/ImpLSBaum.java` and `beagle5/imp/ImpLS.java`,
//! with multi-ISA hardware SIMD (`x86_64` runtime AVX-512 + AVX2+FMA, `aarch64` NEON,
//! and portable `wide::f32x8`).

use crate::imp::imp_data::ImpData;
use crate::imp::imp_ibs::ImpIbs;
use crate::imp::imp_states::ImpStates;
use crate::imp::state_probs::{
    BlockStateStaging, BucketBrick, CsrStateProbs, PRIMARY_COMPACT_THRESHOLD, WindowStateProbs,
    encode_q16, select_compact_candidates, select_top_k_slots,
};
use crate::core::profiler;
use rayon::prelude::*;
use std::ops::Range;

const IMP_CHK_STRIDE: usize = 64;

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
}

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
#[inline(always)]
fn run_checkpointed_driver<'a>(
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
    mut fwd_row0: impl FnMut(&[u64], f32, f32, &mut [f32]) -> f32,
    mut fwd_row_step: impl FnMut(&[u64], &[f32], &mut [f32], f32, f32, f32, f32, f32) -> f32,
    mut bwd_step_only: impl FnMut(&[u64], &mut [f32], f32, f32, f32, f32) -> f32,
    mut bwd_step_with_post: impl FnMut(
        &[u64],
        &[f32],
        &mut [f32],
        &mut [f32],
        f32,
        f32,
        f32,
        f32,
    ) -> (f32, f32),
    mut norm_and_scan_post: impl FnMut(
        &mut [f32],
        &[f32],
        bool,
        bool,
        f32,
        f32,
        &mut Vec<(u32, f32)>,
    ),
) {
    let inv_n_states = 1.0_f32 / (n_states as f32);
    let local_need_last = local_active_end.min(hmm_len - 1);
    let b_first = local_active_start / IMP_CHK_STRIDE;
    let b_last = local_need_last / IMP_CHK_STRIDE;

    // 1. Forward checkpoint pass over 0 .. b_last * 64 using two L1 rows.
    if b_last > 0 {
        let p_err = err_prob_at(0);
        let p_no_err = 1.0_f32 - p_err;
        let mut last_sum = fwd_row0(
            &alleles_match_bits[..n_words],
            p_err,
            p_no_err,
            &mut cur_post[..n_states],
        );
        let end_chk = b_last * IMP_CHK_STRIDE;
        for m in 1..end_chk {
            let p_recomb = p_recomb_at(m);
            let p_err = err_prob_at(m);
            let p_no_err = 1.0_f32 - p_err;
            let shift = p_recomb * inv_n_states;
            let scale = (1.0_f32 - p_recomb) / last_sum;
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            last_sum = fwd_row_step(
                bits_m,
                &cur_post[..n_states],
                &mut next_post[..n_states],
                scale,
                shift,
                p_err,
                p_no_err,
                inv_n_states,
            );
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
        last_sum = bwd_step_only(
            bits_m,
            &mut bwd_val[..n_states],
            scale,
            shift,
            p_err,
            p_no_err,
        );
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
            fwd_row0(
                &alleles_match_bits[..n_words],
                p_err,
                p_no_err,
                &mut block_fwd[..n_states],
            )
        } else {
            let chk_idx = b_idx - 1;
            let p_recomb = p_recomb_at(b_start);
            let p_err = err_prob_at(b_start);
            let p_no_err = 1.0_f32 - p_err;
            let shift = p_recomb * inv_n_states;
            let scale = (1.0_f32 - p_recomb) / chk_sums[chk_idx];
            let bits_m = &alleles_match_bits[b_start * n_words..(b_start + 1) * n_words];
            fwd_row_step(
                bits_m,
                &chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states],
                &mut block_fwd[..n_states],
                scale,
                shift,
                p_err,
                p_no_err,
                inv_n_states,
            )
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
            fwd_last_sum = fwd_row_step(
                bits_m,
                prev_row,
                cur_row,
                scale,
                shift,
                p_err,
                p_no_err,
                inv_n_states,
            );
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

            let (state_sum, bwd_val_sum) = bwd_step_with_post(
                bits_m,
                fwd_row,
                &mut bwd_val[..n_states],
                &mut cur_p[..n_states],
                scale,
                shift,
                p_err,
                p_no_err,
            );
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };

            let is_active = m < local_active_end;
            let same_p1 = m + 1 == hmm_len;
            csr_candidates.clear();
            if state_sum > 0.0 {
                let inv_state_sum = 1.0_f32 / state_sum;
                norm_and_scan_post(
                    &mut cur_p[..n_states],
                    &next_p[..n_states],
                    is_active,
                    same_p1,
                    inv_state_sum,
                    initial_cut,
                    csr_candidates,
                );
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
                    rev_cand_q16.push((j_u32, encode_q16(cur_p[j]), encode_q16(p1_row[j])));
                }
            }
            std::mem::swap(&mut cur_p, &mut next_p);
        }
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
    let n_words = n_states.div_ceil(64);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: CPU feature avx512f+bw+vl checked and slice bounds sized above.
            unsafe {
                x86::run_checkpointed_q16_avx512(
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
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and slice bounds sized above.
            unsafe {
                x86::run_checkpointed_q16_avx2(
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
                );
            }
            return;
        }
        portable::run_checkpointed_q16_wide(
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
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and slice bounds sized above.
        unsafe {
            neon::run_checkpointed_q16_neon(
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
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        portable::run_checkpointed_q16_wide(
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
        );
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: CPU feature avx512f+bw+vl checked and bounds verified above.
            unsafe {
                x86::set_fwd_values_avx512(
                    n_clusters,
                    n_states,
                    n_words,
                    err_prob_at,
                    p_recomb_at,
                    alleles_match_bits,
                    fwd_val,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and bounds verified above.
            unsafe {
                x86::set_fwd_values_avx2(
                    n_clusters,
                    n_states,
                    n_words,
                    err_prob_at,
                    p_recomb_at,
                    alleles_match_bits,
                    fwd_val,
                );
            }
            return;
        }
        portable::set_fwd_values_wide(
            n_clusters,
            n_states,
            n_words,
            err_prob_at,
            p_recomb_at,
            alleles_match_bits,
            fwd_val,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and bounds verified above.
        unsafe {
            neon::set_fwd_values_neon(
                n_clusters,
                n_states,
                n_words,
                err_prob_at,
                p_recomb_at,
                alleles_match_bits,
                fwd_val,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        portable::set_fwd_values_wide(
            n_clusters,
            n_states,
            n_words,
            err_prob_at,
            p_recomb_at,
            alleles_match_bits,
            fwd_val,
        );
    }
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

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: CPU feature avx512f+bw+vl checked and bounds verified above.
            unsafe {
                x86::set_bwd_values_avx512(
                    n_clusters,
                    n_states,
                    n_words,
                    err_prob_at,
                    p_recomb_at,
                    alleles_match_bits,
                    fwd_val,
                    bwd_val,
                );
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature avx2+fma checked and bounds verified above.
            unsafe {
                x86::set_bwd_values_avx2(
                    n_clusters,
                    n_states,
                    n_words,
                    err_prob_at,
                    p_recomb_at,
                    alleles_match_bits,
                    fwd_val,
                    bwd_val,
                );
            }
            return;
        }
        portable::set_bwd_values_wide(
            n_clusters,
            n_states,
            n_words,
            err_prob_at,
            p_recomb_at,
            alleles_match_bits,
            fwd_val,
            bwd_val,
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and bounds verified above.
        unsafe {
            neon::set_bwd_values_neon(
                n_clusters,
                n_states,
                n_words,
                err_prob_at,
                p_recomb_at,
                alleles_match_bits,
                fwd_val,
                bwd_val,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        portable::set_bwd_values_wide(
            n_clusters,
            n_states,
            n_words,
            err_prob_at,
            p_recomb_at,
            alleles_match_bits,
            fwd_val,
            bwd_val,
        );
    }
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

#[cfg(any(target_arch = "x86_64", not(target_arch = "aarch64"), test))]
mod portable {
    use super::{bit_at, run_checkpointed_driver};
    use wide::{f32x8, u32x8};

    #[inline(always)]
    fn zero_mask_from_byte(byte: u32) -> u32x8 {
        (u32x8::splat(byte) & u32x8::new([1, 2, 4, 8, 16, 32, 64, 128])).simd_eq(u32x8::ZERO)
    }

    #[inline]
    fn fwd_row0_wide(
        bits0: &[u64],
        n_states: usize,
        p_err: f32,
        p_no_err: f32,
        out_row: &mut [f32],
    ) -> f32 {
        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let fwd_row = &mut out_row[..n_states];
        let mut acc = f32x8::ZERO;
        let (fwd_chunks, fwd_tail) = fwd_row.as_chunks_mut::<8>();
        for (idx, fc) in fwd_chunks.iter_mut().enumerate() {
            let j0 = idx * 8;
            let byte = ((bits0[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em = zero_mask_from_byte(byte).select(p_err_v, p_no_err_v);
            *fc = em.to_array();
            acc += em;
        }
        let tail_base = fwd_chunks.len() * 8;
        let mut tail_sum = 0.0_f32;
        for (off, f) in fwd_tail.iter_mut().enumerate() {
            let em = if bit_at(bits0, tail_base + off) != 0 {
                p_no_err
            } else {
                p_err
            };
            *f = em;
            tail_sum += em;
        }
        let sum = acc.reduce_add() + tail_sum;
        if sum > 0.0 { sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn fwd_row_step_wide(
        match_bits: &[u64],
        prev_row: &[f32],
        cur_row: &mut [f32],
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
        inv_n_states: f32,
    ) -> f32 {
        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let shift_v = f32x8::splat(shift);
        let scale_v = f32x8::splat(scale);

        let mut acc0 = f32x8::ZERO;
        let mut acc1 = f32x8::ZERO;
        let cur_row = &mut cur_row[..n_states];
        let prev_row = &prev_row[..n_states];
        let (cur_chunks, cur_tail) = cur_row.as_chunks_mut::<8>();
        let (prev_chunks, prev_tail) = prev_row.as_chunks::<8>();

        let mut idx = 0usize;
        while idx + 1 < cur_chunks.len() {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0 = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1 = ((match_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0).select(p_err_v, p_no_err_v);
            let em1 = zero_mask_from_byte(b1).select(p_err_v, p_no_err_v);
            let p0 = f32x8::new(prev_chunks[idx]);
            let p1 = f32x8::new(prev_chunks[idx + 1]);
            let v0 = em0 * scale_v.mul_add(p0, shift_v);
            let v1 = em1 * scale_v.mul_add(p1, shift_v);
            cur_chunks[idx] = v0.to_array();
            cur_chunks[idx + 1] = v1.to_array();
            acc0 += v0;
            acc1 += v1;
            idx += 2;
        }
        if idx < cur_chunks.len() {
            let j0 = idx * 8;
            let b0 = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0).select(p_err_v, p_no_err_v);
            let p0 = f32x8::new(prev_chunks[idx]);
            let v0 = em0 * scale_v.mul_add(p0, shift_v);
            cur_chunks[idx] = v0.to_array();
            acc0 += v0;
        }

        let tail_base = cur_chunks.len() * 8;
        let mut tail_sum = 0.0_f32;
        for (off, (c, &p)) in cur_tail.iter_mut().zip(prev_tail.iter()).enumerate() {
            let em = if bit_at(match_bits, tail_base + off) != 0 {
                p_no_err
            } else {
                p_err
            };
            let v = em * scale.mul_add(p, shift);
            *c = v;
            tail_sum += v;
        }

        let sum = (acc0 + acc1).reduce_add() + tail_sum;
        if sum == 0.0 {
            cur_row.fill(inv_n_states);
            1.0
        } else {
            sum
        }
    }

    #[inline]
    fn bwd_step_only_wide(
        match_bits: &[u64],
        bwd_val: &mut [f32],
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
    ) -> f32 {
        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let scale_v = f32x8::splat(scale);
        let shift_v = f32x8::splat(shift);
        let mut bwd_acc0 = f32x8::ZERO;
        let mut bwd_acc1 = f32x8::ZERO;

        let (bwd_chunks, bwd_tail) = bwd_val[..n_states].as_chunks_mut::<8>();
        let mut idx = 0usize;
        while idx + 1 < bwd_chunks.len() {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0_mask = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1_mask = ((match_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0_mask).select(p_err_v, p_no_err_v);
            let em1 = zero_mask_from_byte(b1_mask).select(p_err_v, p_no_err_v);
            let b0 = scale_v.mul_add(f32x8::new(bwd_chunks[idx]), shift_v);
            let b1 = scale_v.mul_add(f32x8::new(bwd_chunks[idx + 1]), shift_v);
            let bem0 = b0 * em0;
            let bem1 = b1 * em1;
            bwd_chunks[idx] = bem0.to_array();
            bwd_chunks[idx + 1] = bem1.to_array();
            bwd_acc0 += bem0;
            bwd_acc1 += bem1;
            idx += 2;
        }
        if idx < bwd_chunks.len() {
            let j0 = idx * 8;
            let b0_mask = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0_mask).select(p_err_v, p_no_err_v);
            let b0 = scale_v.mul_add(f32x8::new(bwd_chunks[idx]), shift_v);
            let bem0 = b0 * em0;
            bwd_chunks[idx] = bem0.to_array();
            bwd_acc0 += bem0;
        }

        let tail_base = bwd_chunks.len() * 8;
        let mut bwd_tail_sum = 0.0_f32;
        for (off, b_slot) in bwd_tail.iter_mut().enumerate() {
            let b = scale.mul_add(*b_slot, shift);
            let em = if bit_at(match_bits, tail_base + off) != 0 {
                p_no_err
            } else {
                p_err
            };
            let b_em = b * em;
            *b_slot = b_em;
            bwd_tail_sum += b_em;
        }
        let bwd_val_sum = (bwd_acc0 + bwd_acc1).reduce_add() + bwd_tail_sum;
        if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_step_with_post_ptr_wide(
        match_bits: &[u64],
        fptr: *const f32,
        bptr: *mut f32,
        pptr: *mut f32,
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
    ) -> (f32, f32) {
        let p_err_v = f32x8::splat(p_err);
        let p_no_err_v = f32x8::splat(p_no_err);
        let scale_v = f32x8::splat(scale);
        let shift_v = f32x8::splat(shift);

        let mut bwd_acc0 = f32x8::ZERO;
        let mut bwd_acc1 = f32x8::ZERO;
        let mut state_acc0 = f32x8::ZERO;
        let mut state_acc1 = f32x8::ZERO;

        let n_chunks = n_states / 8;
        let mut idx = 0usize;
        while idx + 1 < n_chunks {
            let j0 = idx * 8;
            let j1 = j0 + 8;
            let b0_mask = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let b1_mask = ((match_bits[j1 >> 6] >> (j1 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0_mask).select(p_err_v, p_no_err_v);
            let em1 = zero_mask_from_byte(b1_mask).select(p_err_v, p_no_err_v);

            let (fw0, fw1, bw0, bw1) = unsafe {
                (
                    fptr.add(j0).cast::<[f32; 8]>().read_unaligned(),
                    fptr.add(j1).cast::<[f32; 8]>().read_unaligned(),
                    bptr.add(j0).cast::<[f32; 8]>().read_unaligned(),
                    bptr.add(j1).cast::<[f32; 8]>().read_unaligned(),
                )
            };
            let b0 = scale_v.mul_add(f32x8::new(bw0), shift_v);
            let b1 = scale_v.mul_add(f32x8::new(bw1), shift_v);
            let post0 = f32x8::new(fw0) * b0;
            let post1 = f32x8::new(fw1) * b1;
            let bem0 = b0 * em0;
            let bem1 = b1 * em1;
            unsafe {
                pptr.add(j0).cast::<[f32; 8]>().write_unaligned(post0.to_array());
                pptr.add(j1).cast::<[f32; 8]>().write_unaligned(post1.to_array());
                bptr.add(j0).cast::<[f32; 8]>().write_unaligned(bem0.to_array());
                bptr.add(j1).cast::<[f32; 8]>().write_unaligned(bem1.to_array());
            }
            state_acc0 += post0;
            state_acc1 += post1;
            bwd_acc0 += bem0;
            bwd_acc1 += bem1;
            idx += 2;
        }
        if idx < n_chunks {
            let j0 = idx * 8;
            let b0_mask = ((match_bits[j0 >> 6] >> (j0 & 63)) & 0xFF) as u32;
            let em0 = zero_mask_from_byte(b0_mask).select(p_err_v, p_no_err_v);
            let (fw0, bw0) = unsafe {
                (
                    fptr.add(j0).cast::<[f32; 8]>().read_unaligned(),
                    bptr.add(j0).cast::<[f32; 8]>().read_unaligned(),
                )
            };
            let b0 = scale_v.mul_add(f32x8::new(bw0), shift_v);
            let post0 = f32x8::new(fw0) * b0;
            let bem0 = b0 * em0;
            unsafe {
                pptr.add(j0).cast::<[f32; 8]>().write_unaligned(post0.to_array());
                bptr.add(j0).cast::<[f32; 8]>().write_unaligned(bem0.to_array());
            }
            state_acc0 += post0;
            bwd_acc0 += bem0;
        }

        let mut j = n_chunks * 8;
        let mut bwd_tail_sum = 0.0_f32;
        let mut state_tail_sum = 0.0_f32;
        while j < n_states {
            let b = unsafe { scale.mul_add(*bptr.add(j), shift) };
            let post = unsafe { (*fptr.add(j)) * b };
            unsafe { *pptr.add(j) = post };
            state_tail_sum += post;
            let em = if bit_at(match_bits, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let b_em = b * em;
            unsafe { *bptr.add(j) = b_em };
            bwd_tail_sum += b_em;
            j += 1;
        }

        let state_sum = (state_acc0 + state_acc1).reduce_add() + state_tail_sum;
        let bwd_val_sum = (bwd_acc0 + bwd_acc1).reduce_add() + bwd_tail_sum;
        (state_sum, bwd_val_sum)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn norm_and_scan_post_wide(
        cur_p: &mut [f32],
        next_p: &[f32],
        n_states: usize,
        is_active: bool,
        same_p1: bool,
        inv_state_sum: f32,
        cut: f32,
        candidates: &mut Vec<(u32, f32)>,
    ) {
        let inv_v = f32x8::splat(inv_state_sum);
        if !is_active {
            let (cur_chunks, cur_tail) = cur_p[..n_states].as_chunks_mut::<8>();
            for fc in cur_chunks {
                *fc = (f32x8::new(*fc) * inv_v).to_array();
            }
            for v in cur_tail {
                *v *= inv_state_sum;
            }
            return;
        }
        let cut_v = f32x8::splat(cut);
        let (cur_chunks, cur_tail) = cur_p[..n_states].as_chunks_mut::<8>();
        let (next_chunks, next_tail) = next_p[..n_states].as_chunks::<8>();
        for (idx, fc) in cur_chunks.iter_mut().enumerate() {
            let p = f32x8::new(*fc) * inv_v;
            *fc = p.to_array();
            let vmax = if same_p1 {
                p
            } else {
                p.max(f32x8::new(next_chunks[idx]))
            };
            let mut mask = vmax.simd_gt(cut_v).to_bitmask();
            if mask != 0 {
                let base_j = idx * 8;
                let scores = vmax.to_array();
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    candidates.push(((base_j + lane) as u32, scores[lane]));
                    mask &= mask - 1;
                }
            }
        }
        let tail_base = cur_chunks.len() * 8;
        for (off, p) in cur_tail.iter_mut().enumerate() {
            let np = *p * inv_state_sum;
            *p = np;
            let s = if same_p1 { np } else { np.max(next_tail[off]) };
            if s > cut {
                candidates.push(((tail_base + off) as u32, s));
            }
        }
    }

    pub fn set_fwd_values_wide(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = fwd_row0_wide(
            &alleles_match_bits[..n_words],
            n_states,
            err_prob_at(0),
            1.0_f32 - err_prob_at(0),
            &mut fwd_val[..n_states],
        );
        for m in 1..n_clusters {
            let p_recomb = p_recomb_at(m);
            let p_err = err_prob_at(m);
            let p_no_err = 1.0_f32 - p_err;
            let shift = p_recomb * inv_n_states;
            let scale = (1.0_f32 - p_recomb) / last_sum;
            let match_bits = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
            last_sum = fwd_row_step_wide(
                match_bits,
                &prev_slice[(m - 1) * n_states..m * n_states],
                &mut cur_slice[..n_states],
                n_states,
                scale,
                shift,
                p_err,
                p_no_err,
                inv_n_states,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_bwd_values_wide(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
        bwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = 1.0_f32;
        let fbase = fwd_val.as_mut_ptr();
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
            let fptr = unsafe { fbase.add(m * n_states) };
            let (state_sum, bwd_val_sum) = unsafe {
                bwd_step_with_post_ptr_wide(
                    match_bits,
                    fptr,
                    bptr,
                    fptr,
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
                let inv_v = f32x8::splat(inv_state_sum);
                let (fwd_chunks2, fwd_tail2) = fwd_row.as_chunks_mut::<8>();
                for fc in fwd_chunks2 {
                    *fc = (f32x8::new(*fc) * inv_v).to_array();
                }
                for v in fwd_tail2 {
                    *v *= inv_state_sum;
                }
            } else {
                fwd_row.fill(inv_n_states);
            }
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_checkpointed_q16_wide(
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
        cur_post: &mut [f32],
        next_post: &mut [f32],
        bwd_val: &mut [f32],
        csr_candidates: &mut Vec<(u32, f32)>,
        rev_cand_q16: &mut Vec<(u32, u16, u16)>,
        cluster_spans: &mut [(u32, u32)],
    ) {
        run_checkpointed_driver(
            hmm_len,
            n_states,
            n_words,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            err_prob_at,
            p_recomb_at,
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
            |bits, p_err, p_no_err, out| fwd_row0_wide(bits, n_states, p_err, p_no_err, out),
            |bits, prev, cur, scale, shift, p_err, p_no_err, inv_n| {
                fwd_row_step_wide(bits, prev, cur, n_states, scale, shift, p_err, p_no_err, inv_n)
            },
            |bits, bwd, scale, shift, p_err, p_no_err| {
                bwd_step_only_wide(bits, bwd, n_states, scale, shift, p_err, p_no_err)
            },
            |bits, fwd, bwd, post, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_with_post_ptr_wide(
                    bits,
                    fwd.as_ptr(),
                    bwd.as_mut_ptr(),
                    post.as_mut_ptr(),
                    n_states,
                    scale,
                    shift,
                    p_err,
                    p_no_err,
                )
            },
            |cur_p, next_p, is_active, same_p1, inv_sum, cut, cands| {
                norm_and_scan_post_wide(
                    cur_p, next_p, n_states, is_active, same_p1, inv_sum, cut, cands,
                );
            },
        );
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{bit_at, run_checkpointed_driver};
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
    unsafe fn fwd_row0_avx512(
        bits0: &[u64],
        n_states: usize,
        p_err: f32,
        p_no_err: f32,
        out_row: &mut [f32],
    ) -> f32 {
        let ptr = out_row.as_mut_ptr();
        let p_err_v = _mm512_set1_ps(p_err);
        let p_no_err_v = _mm512_set1_ps(p_no_err);
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *bits0.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let em1 = _mm512_mask_blend_ps(k1, p_err_v, p_no_err_v);
                _mm512_storeu_ps(ptr.add(j), em0);
                _mm512_storeu_ps(ptr.add(j + 16), em1);
                acc0 = _mm512_add_ps(acc0, em0);
                acc1 = _mm512_add_ps(acc1, em1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *bits0.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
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
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                _mm512_mask_storeu_ps(ptr.add(j), rem_mask, em0);
                acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, em0);
            }
        }
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        if sum > 0.0 { sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn fwd_row_step_avx512(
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
        let p_err_v = _mm512_set1_ps(p_err);
        let p_no_err_v = _mm512_set1_ps(p_no_err);
        let shift_v = _mm512_set1_ps(shift);
        let scale_v = _mm512_set1_ps(scale);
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
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let em1 = _mm512_mask_blend_ps(k1, p_err_v, p_no_err_v);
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
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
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
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let v0 = _mm512_mul_ps(em0, _mm512_fmadd_ps(scale_v, p0, shift_v));
                _mm512_mask_storeu_ps(cur_ptr.add(j), rem_mask, v0);
                acc0 = _mm512_mask_add_ps(acc0, rem_mask, acc0, v0);
            }
        }
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        if sum == 0.0 {
            cur_row[..n_states].fill(inv_n_states);
            1.0
        } else {
            sum
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn bwd_step_only_avx512(
        bits_m: &[u64],
        bwd_val: &mut [f32],
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
    ) -> f32 {
        let bptr = bwd_val.as_mut_ptr();
        let p_err_v = _mm512_set1_ps(p_err);
        let p_no_err_v = _mm512_set1_ps(p_no_err);
        let scale_v = _mm512_set1_ps(scale);
        let shift_v = _mm512_set1_ps(shift);
        let mut bwd_acc0 = _mm512_setzero_ps();
        let mut bwd_acc1 = _mm512_setzero_ps();
        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j)), shift_v);
                let b1 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j + 16)), shift_v);
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let em1 = _mm512_mask_blend_ps(k1, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                let bem1 = _mm512_mul_ps(b1, em1);
                _mm512_storeu_ps(bptr.add(j), bem0);
                _mm512_storeu_ps(bptr.add(j + 16), bem1);
                bwd_acc0 = _mm512_add_ps(bwd_acc0, bem0);
                bwd_acc1 = _mm512_add_ps(bwd_acc1, bem1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j)), shift_v);
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                _mm512_storeu_ps(bptr.add(j), bem0);
                bwd_acc0 = _mm512_add_ps(bwd_acc0, bem0);
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let b0 = _mm512_fmadd_ps(scale_v, _mm512_maskz_loadu_ps(rem_mask, bptr.add(j)), shift_v);
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                _mm512_mask_storeu_ps(bptr.add(j), rem_mask, bem0);
                bwd_acc0 = _mm512_mask_add_ps(bwd_acc0, rem_mask, bwd_acc0, bem0);
            }
        }
        let bwd_val_sum = _mm512_reduce_add_ps(_mm512_add_ps(bwd_acc0, bwd_acc1));
        if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn bwd_step_with_post_ptr_avx512(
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
        let p_err_v = _mm512_set1_ps(p_err);
        let p_no_err_v = _mm512_set1_ps(p_no_err);
        let scale_v = _mm512_set1_ps(scale);
        let shift_v = _mm512_set1_ps(shift);
        let mut bwd_acc0 = _mm512_setzero_ps();
        let mut bwd_acc1 = _mm512_setzero_ps();
        let mut state_acc0 = _mm512_setzero_ps();
        let mut state_acc1 = _mm512_setzero_ps();

        let mut j = 0usize;
        while j + 32 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let k0 = ((w >> bit_off) as u16) as __mmask16;
            let k1 = ((w >> (bit_off + 16)) as u16) as __mmask16;
            unsafe {
                let bw0 = _mm512_loadu_ps(bptr.add(j));
                let bw1 = _mm512_loadu_ps(bptr.add(j + 16));
                let fw0 = _mm512_loadu_ps(fptr.add(j));
                let fw1 = _mm512_loadu_ps(fptr.add(j + 16));
                let b0 = _mm512_fmadd_ps(scale_v, bw0, shift_v);
                let b1 = _mm512_fmadd_ps(scale_v, bw1, shift_v);
                let post0 = _mm512_mul_ps(fw0, b0);
                let post1 = _mm512_mul_ps(fw1, b1);
                _mm512_storeu_ps(pptr.add(j), post0);
                _mm512_storeu_ps(pptr.add(j + 16), post1);
                state_acc0 = _mm512_add_ps(state_acc0, post0);
                state_acc1 = _mm512_add_ps(state_acc1, post1);

                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let em1 = _mm512_mask_blend_ps(k1, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                let bem1 = _mm512_mul_ps(b1, em1);
                _mm512_storeu_ps(bptr.add(j), bem0);
                _mm512_storeu_ps(bptr.add(j + 16), bem1);
                bwd_acc0 = _mm512_add_ps(bwd_acc0, bem0);
                bwd_acc1 = _mm512_add_ps(bwd_acc1, bem1);
            }
            j += 32;
        }
        if j + 16 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let k0 = ((w >> (j & 63)) as u16) as __mmask16;
            unsafe {
                let b0 = _mm512_fmadd_ps(scale_v, _mm512_loadu_ps(bptr.add(j)), shift_v);
                let post0 = _mm512_mul_ps(_mm512_loadu_ps(fptr.add(j)), b0);
                _mm512_storeu_ps(pptr.add(j), post0);
                state_acc0 = _mm512_add_ps(state_acc0, post0);
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                _mm512_storeu_ps(bptr.add(j), bem0);
                bwd_acc0 = _mm512_add_ps(bwd_acc0, bem0);
            }
            j += 16;
        }
        if j < n_states {
            let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let k0 = (((w >> (j & 63)) as u16) as __mmask16) & rem_mask;
            unsafe {
                let bw0 = _mm512_maskz_loadu_ps(rem_mask, bptr.add(j));
                let fw0 = _mm512_maskz_loadu_ps(rem_mask, fptr.add(j));
                let b0 = _mm512_fmadd_ps(scale_v, bw0, shift_v);
                let post0 = _mm512_mul_ps(fw0, b0);
                _mm512_mask_storeu_ps(pptr.add(j), rem_mask, post0);
                state_acc0 = _mm512_mask_add_ps(state_acc0, rem_mask, state_acc0, post0);
                let em0 = _mm512_mask_blend_ps(k0, p_err_v, p_no_err_v);
                let bem0 = _mm512_mul_ps(b0, em0);
                _mm512_mask_storeu_ps(bptr.add(j), rem_mask, bem0);
                bwd_acc0 = _mm512_mask_add_ps(bwd_acc0, rem_mask, bwd_acc0, bem0);
            }
        }
        (
            _mm512_reduce_add_ps(_mm512_add_ps(state_acc0, state_acc1)),
            _mm512_reduce_add_ps(_mm512_add_ps(bwd_acc0, bwd_acc1)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn norm_and_scan_post_avx512(
        cur_p: &mut [f32],
        next_p: &[f32],
        n_states: usize,
        is_active: bool,
        same_p1: bool,
        inv_state_sum: f32,
        cut: f32,
        candidates: &mut Vec<(u32, f32)>,
    ) {
        let cptr = cur_p.as_mut_ptr();
        let inv_v = _mm512_set1_ps(inv_state_sum);
        if !is_active {
            let mut j = 0usize;
            while j + 32 <= n_states {
                unsafe {
                    _mm512_storeu_ps(cptr.add(j), _mm512_mul_ps(_mm512_loadu_ps(cptr.add(j)), inv_v));
                    _mm512_storeu_ps(
                        cptr.add(j + 16),
                        _mm512_mul_ps(_mm512_loadu_ps(cptr.add(j + 16)), inv_v),
                    );
                }
                j += 32;
            }
            if j + 16 <= n_states {
                unsafe {
                    _mm512_storeu_ps(cptr.add(j), _mm512_mul_ps(_mm512_loadu_ps(cptr.add(j)), inv_v));
                }
                j += 16;
            }
            if j < n_states {
                let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                unsafe {
                    let f0 = _mm512_maskz_loadu_ps(rem_mask, cptr.add(j));
                    _mm512_mask_storeu_ps(cptr.add(j), rem_mask, _mm512_mul_ps(f0, inv_v));
                }
            }
            return;
        }

        let nptr = next_p.as_ptr();
        let cut_v = _mm512_set1_ps(cut);
        let mut j = 0usize;
        while j + 16 <= n_states {
            unsafe {
                let p = _mm512_mul_ps(_mm512_loadu_ps(cptr.add(j)), inv_v);
                _mm512_storeu_ps(cptr.add(j), p);
                let vmax = if same_p1 {
                    p
                } else {
                    _mm512_max_ps(p, _mm512_loadu_ps(nptr.add(j)))
                };
                let mut mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vmax, cut_v) as u32;
                if mask != 0 {
                    let mut arr = [0.0_f32; 16];
                    _mm512_storeu_ps(arr.as_mut_ptr(), vmax);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        candidates.push(((j + lane) as u32, arr[lane]));
                        mask &= mask - 1;
                    }
                }
            }
            j += 16;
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn set_fwd_values_avx512(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = unsafe {
            fwd_row0_avx512(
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
            last_sum = unsafe {
                fwd_row_step_avx512(
                    bits_m,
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

    #[target_feature(enable = "avx2,fma")]
    unsafe fn fwd_row0_avx2(
        bits0: &[u64],
        n_states: usize,
        p_err: f32,
        p_no_err: f32,
        out_row: &mut [f32],
    ) -> f32 {
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let ptr = out_row.as_mut_ptr();
        let p_err_v = _mm256_set1_ps(p_err);
        let p_no_err_v = _mm256_set1_ps(p_no_err);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *bits0.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0 = ((w >> bit_off) & 0xFF) as i32;
            let b1 = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let em0 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0, shifts));
                let em1 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b1, shifts));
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
                let em0 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0, shifts));
                _mm256_storeu_ps(ptr.add(j), em0);
                acc0 = _mm256_add_ps(acc0, em0);
            }
            j += 8;
        }
        let mut tail_sum = 0.0_f32;
        while j < n_states {
            let em = if bit_at(bits0, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            unsafe { *ptr.add(j) = em };
            tail_sum += em;
            j += 1;
        }
        let sum = unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) } + tail_sum;
        if sum > 0.0 { sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fwd_row_step_avx2(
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
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let prev_ptr = prev_row.as_ptr();
        let cur_ptr = cur_row.as_mut_ptr();
        let p_err_v = _mm256_set1_ps(p_err);
        let p_no_err_v = _mm256_set1_ps(p_no_err);
        let shift_v = _mm256_set1_ps(shift);
        let scale_v = _mm256_set1_ps(scale);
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
                let em0 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0, shifts));
                let em1 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b1, shifts));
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
                let em0 = _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0, shifts));
                let v0 = _mm256_mul_ps(em0, _mm256_fmadd_ps(scale_v, p0, shift_v));
                _mm256_storeu_ps(cur_ptr.add(j), v0);
                acc0 = _mm256_add_ps(acc0, v0);
            }
            j += 8;
        }
        let mut tail_sum = 0.0_f32;
        while j < n_states {
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let v = unsafe { em * scale.mul_add(*prev_ptr.add(j), shift) };
            unsafe { *cur_ptr.add(j) = v };
            tail_sum += v;
            j += 1;
        }
        let sum = unsafe { hsum_avx2(_mm256_add_ps(acc0, acc1)) } + tail_sum;
        if sum == 0.0 {
            cur_row[..n_states].fill(inv_n_states);
            1.0
        } else {
            sum
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn bwd_step_only_avx2(
        bits_m: &[u64],
        bwd_val: &mut [f32],
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
    ) -> f32 {
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let bptr = bwd_val.as_mut_ptr();
        let p_err_v = _mm256_set1_ps(p_err);
        let p_no_err_v = _mm256_set1_ps(p_no_err);
        let scale_v = _mm256_set1_ps(scale);
        let shift_v = _mm256_set1_ps(shift);
        let mut bwd_acc0 = _mm256_setzero_ps();
        let mut bwd_acc1 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0_mask = ((w >> bit_off) & 0xFF) as i32;
            let b1_mask = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let b0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                let b1 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j + 8)), shift_v);
                let em0 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0_mask, shifts));
                let em1 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b1_mask, shifts));
                let bem0 = _mm256_mul_ps(b0, em0);
                let bem1 = _mm256_mul_ps(b1, em1);
                _mm256_storeu_ps(bptr.add(j), bem0);
                _mm256_storeu_ps(bptr.add(j + 8), bem1);
                bwd_acc0 = _mm256_add_ps(bwd_acc0, bem0);
                bwd_acc1 = _mm256_add_ps(bwd_acc1, bem1);
            }
            j += 16;
        }
        if j + 8 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let b0_mask = ((w >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let b0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                let em0 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0_mask, shifts));
                let bem0 = _mm256_mul_ps(b0, em0);
                _mm256_storeu_ps(bptr.add(j), bem0);
                bwd_acc0 = _mm256_add_ps(bwd_acc0, bem0);
            }
            j += 8;
        }
        let mut bwd_ts = 0.0_f32;
        while j < n_states {
            let b = scale.mul_add(bwd_val[j], shift);
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let bem = b * em;
            bwd_val[j] = bem;
            bwd_ts += bem;
            j += 1;
        }
        let bwd_val_sum = unsafe { hsum_avx2(_mm256_add_ps(bwd_acc0, bwd_acc1)) } + bwd_ts;
        if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn bwd_step_with_post_ptr_avx2(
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
        let shifts = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
        let p_err_v = _mm256_set1_ps(p_err);
        let p_no_err_v = _mm256_set1_ps(p_no_err);
        let scale_v = _mm256_set1_ps(scale);
        let shift_v = _mm256_set1_ps(shift);
        let mut bwd_acc0 = _mm256_setzero_ps();
        let mut bwd_acc1 = _mm256_setzero_ps();
        let mut state_acc0 = _mm256_setzero_ps();
        let mut state_acc1 = _mm256_setzero_ps();

        let mut j = 0usize;
        while j + 16 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let bit_off = j & 63;
            let b0_mask = ((w >> bit_off) & 0xFF) as i32;
            let b1_mask = ((w >> (bit_off + 8)) & 0xFF) as i32;
            unsafe {
                let b0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                let b1 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j + 8)), shift_v);
                let post0 = _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j)), b0);
                let post1 = _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j + 8)), b1);
                _mm256_storeu_ps(pptr.add(j), post0);
                _mm256_storeu_ps(pptr.add(j + 8), post1);
                state_acc0 = _mm256_add_ps(state_acc0, post0);
                state_acc1 = _mm256_add_ps(state_acc1, post1);

                let em0 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0_mask, shifts));
                let em1 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b1_mask, shifts));
                let bem0 = _mm256_mul_ps(b0, em0);
                let bem1 = _mm256_mul_ps(b1, em1);
                _mm256_storeu_ps(bptr.add(j), bem0);
                _mm256_storeu_ps(bptr.add(j + 8), bem1);
                bwd_acc0 = _mm256_add_ps(bwd_acc0, bem0);
                bwd_acc1 = _mm256_add_ps(bwd_acc1, bem1);
            }
            j += 16;
        }
        if j + 8 <= n_states {
            let w = unsafe { *bits_m.get_unchecked(j >> 6) };
            let b0_mask = ((w >> (j & 63)) & 0xFF) as i32;
            unsafe {
                let b0 = _mm256_fmadd_ps(scale_v, _mm256_loadu_ps(bptr.add(j)), shift_v);
                let post0 = _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j)), b0);
                _mm256_storeu_ps(pptr.add(j), post0);
                state_acc0 = _mm256_add_ps(state_acc0, post0);
                let em0 =
                    _mm256_blendv_ps(p_err_v, p_no_err_v, expand_byte_mask_avx2(b0_mask, shifts));
                let bem0 = _mm256_mul_ps(b0, em0);
                _mm256_storeu_ps(bptr.add(j), bem0);
                bwd_acc0 = _mm256_add_ps(bwd_acc0, bem0);
            }
            j += 8;
        }
        let mut bwd_ts = 0.0_f32;
        let mut state_ts = 0.0_f32;
        while j < n_states {
            let b = unsafe { scale.mul_add(*bptr.add(j), shift) };
            let post = unsafe { (*fptr.add(j)) * b };
            unsafe { *pptr.add(j) = post };
            state_ts += post;
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let bem = b * em;
            unsafe { *bptr.add(j) = bem };
            bwd_ts += bem;
            j += 1;
        }
        let state_sum = unsafe { hsum_avx2(_mm256_add_ps(state_acc0, state_acc1)) } + state_ts;
        let bwd_val_sum = unsafe { hsum_avx2(_mm256_add_ps(bwd_acc0, bwd_acc1)) } + bwd_ts;
        (state_sum, bwd_val_sum)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn norm_and_scan_post_avx2(
        cur_p: &mut [f32],
        next_p: &[f32],
        n_states: usize,
        is_active: bool,
        same_p1: bool,
        inv_state_sum: f32,
        cut: f32,
        candidates: &mut Vec<(u32, f32)>,
    ) {
        let cptr = cur_p.as_mut_ptr();
        let inv_v = _mm256_set1_ps(inv_state_sum);
        if !is_active {
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    _mm256_storeu_ps(cptr.add(j), _mm256_mul_ps(_mm256_loadu_ps(cptr.add(j)), inv_v));
                    _mm256_storeu_ps(
                        cptr.add(j + 8),
                        _mm256_mul_ps(_mm256_loadu_ps(cptr.add(j + 8)), inv_v),
                    );
                }
                j += 16;
            }
            if j + 8 <= n_states {
                unsafe {
                    _mm256_storeu_ps(cptr.add(j), _mm256_mul_ps(_mm256_loadu_ps(cptr.add(j)), inv_v));
                }
                j += 8;
            }
            while j < n_states {
                unsafe { *cptr.add(j) *= inv_state_sum };
                j += 1;
            }
            return;
        }

        let nptr = next_p.as_ptr();
        let cut_v = _mm256_set1_ps(cut);
        let mut j = 0usize;
        while j + 8 <= n_states {
            unsafe {
                let p = _mm256_mul_ps(_mm256_loadu_ps(cptr.add(j)), inv_v);
                _mm256_storeu_ps(cptr.add(j), p);
                let vmax = if same_p1 {
                    p
                } else {
                    _mm256_max_ps(p, _mm256_loadu_ps(nptr.add(j)))
                };
                let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(vmax, cut_v)) as u32;
                if mask != 0 {
                    let mut arr = [0.0_f32; 8];
                    _mm256_storeu_ps(arr.as_mut_ptr(), vmax);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        candidates.push(((j + lane) as u32, arr[lane]));
                        mask &= mask - 1;
                    }
                }
            }
            j += 8;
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

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn set_fwd_values_avx2(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = unsafe {
            fwd_row0_avx2(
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
            last_sum = unsafe {
                fwd_row_step_avx2(
                    bits_m,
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
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn set_bwd_values_avx512(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
        bwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = 1.0_f32;
        let fbase = fwd_val.as_mut_ptr();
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let fptr = unsafe { fbase.add(m * n_states) };
            let (state_sum, bwd_val_sum) = unsafe {
                bwd_step_with_post_ptr_avx512(
                    bits_m, fptr, bptr, fptr, n_states, scale, shift, p_err, p_no_err,
                )
            };
            if state_sum > 0.0 {
                let inv_v = _mm512_set1_ps(1.0_f32 / state_sum);
                let mut j = 0usize;
                while j + 32 <= n_states {
                    unsafe {
                        _mm512_storeu_ps(
                            fptr.add(j),
                            _mm512_mul_ps(_mm512_loadu_ps(fptr.add(j)), inv_v),
                        );
                        _mm512_storeu_ps(
                            fptr.add(j + 16),
                            _mm512_mul_ps(_mm512_loadu_ps(fptr.add(j + 16)), inv_v),
                        );
                    }
                    j += 32;
                }
                if j + 16 <= n_states {
                    unsafe {
                        _mm512_storeu_ps(
                            fptr.add(j),
                            _mm512_mul_ps(_mm512_loadu_ps(fptr.add(j)), inv_v),
                        );
                    }
                    j += 16;
                }
                if j < n_states {
                    let rem_mask = ((1u32 << (n_states - j)) - 1) as __mmask16;
                    unsafe {
                        let f0 = _mm512_maskz_loadu_ps(rem_mask, fptr.add(j));
                        _mm512_mask_storeu_ps(fptr.add(j), rem_mask, _mm512_mul_ps(f0, inv_v));
                    }
                }
            } else {
                fwd_val[m * n_states..(m + 1) * n_states].fill(inv_n_states);
            }
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn set_bwd_values_avx2(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
        bwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = 1.0_f32;
        let fbase = fwd_val.as_mut_ptr();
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let fptr = unsafe { fbase.add(m * n_states) };
            let (state_sum, bwd_val_sum) = unsafe {
                bwd_step_with_post_ptr_avx2(
                    bits_m, fptr, bptr, fptr, n_states, scale, shift, p_err, p_no_err,
                )
            };
            if state_sum > 0.0 {
                let inv_state_sum = 1.0_f32 / state_sum;
                let inv_v = _mm256_set1_ps(inv_state_sum);
                let mut j = 0usize;
                while j + 16 <= n_states {
                    unsafe {
                        _mm256_storeu_ps(
                            fptr.add(j),
                            _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j)), inv_v),
                        );
                        _mm256_storeu_ps(
                            fptr.add(j + 8),
                            _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j + 8)), inv_v),
                        );
                    }
                    j += 16;
                }
                if j + 8 <= n_states {
                    unsafe {
                        _mm256_storeu_ps(
                            fptr.add(j),
                            _mm256_mul_ps(_mm256_loadu_ps(fptr.add(j)), inv_v),
                        );
                    }
                    j += 8;
                }
                while j < n_states {
                    unsafe { *fptr.add(j) *= inv_state_sum };
                    j += 1;
                }
            } else {
                fwd_val[m * n_states..(m + 1) * n_states].fill(inv_n_states);
            }
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn run_checkpointed_q16_avx512(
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
        cur_post: &mut [f32],
        next_post: &mut [f32],
        bwd_val: &mut [f32],
        csr_candidates: &mut Vec<(u32, f32)>,
        rev_cand_q16: &mut Vec<(u32, u16, u16)>,
        cluster_spans: &mut [(u32, u32)],
    ) {
        run_checkpointed_driver(
            hmm_len,
            n_states,
            n_words,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            err_prob_at,
            p_recomb_at,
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
            |bits, p_err, p_no_err, out| unsafe {
                fwd_row0_avx512(bits, n_states, p_err, p_no_err, out)
            },
            |bits, prev, cur, scale, shift, p_err, p_no_err, inv_n| unsafe {
                fwd_row_step_avx512(bits, prev, cur, n_states, scale, shift, p_err, p_no_err, inv_n)
            },
            |bits, bwd, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_only_avx512(bits, bwd, n_states, scale, shift, p_err, p_no_err)
            },
            |bits, fwd, bwd, post, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_with_post_ptr_avx512(
                    bits,
                    fwd.as_ptr(),
                    bwd.as_mut_ptr(),
                    post.as_mut_ptr(),
                    n_states,
                    scale,
                    shift,
                    p_err,
                    p_no_err,
                )
            },
            |cur_p, next_p, is_active, same_p1, inv_sum, cut, cands| unsafe {
                norm_and_scan_post_avx512(
                    cur_p, next_p, n_states, is_active, same_p1, inv_sum, cut, cands,
                );
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_checkpointed_q16_avx2(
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
        cur_post: &mut [f32],
        next_post: &mut [f32],
        bwd_val: &mut [f32],
        csr_candidates: &mut Vec<(u32, f32)>,
        rev_cand_q16: &mut Vec<(u32, u16, u16)>,
        cluster_spans: &mut [(u32, u32)],
    ) {
        run_checkpointed_driver(
            hmm_len,
            n_states,
            n_words,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            err_prob_at,
            p_recomb_at,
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
            |bits, p_err, p_no_err, out| unsafe {
                fwd_row0_avx2(bits, n_states, p_err, p_no_err, out)
            },
            |bits, prev, cur, scale, shift, p_err, p_no_err, inv_n| unsafe {
                fwd_row_step_avx2(bits, prev, cur, n_states, scale, shift, p_err, p_no_err, inv_n)
            },
            |bits, bwd, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_only_avx2(bits, bwd, n_states, scale, shift, p_err, p_no_err)
            },
            |bits, fwd, bwd, post, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_with_post_ptr_avx2(
                    bits,
                    fwd.as_ptr(),
                    bwd.as_mut_ptr(),
                    post.as_mut_ptr(),
                    n_states,
                    scale,
                    shift,
                    p_err,
                    p_no_err,
                )
            },
            |cur_p, next_p, is_active, same_p1, inv_sum, cut, cands| unsafe {
                norm_and_scan_post_avx2(
                    cur_p, next_p, n_states, is_active, same_p1, inv_sum, cut, cands,
                );
            },
        );
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{bit_at, run_checkpointed_driver};
    use ::core::arch::aarch64::*;

    const M0: [u32; 4] = [1, 2, 4, 8];
    const M1: [u32; 4] = [16, 32, 64, 128];
    const M2: [u32; 4] = [256, 512, 1024, 2048];
    const M3: [u32; 4] = [4096, 8192, 16384, 32768];

    #[target_feature(enable = "neon")]
    unsafe fn fwd_row0_neon(
        bits0: &[u64],
        n_states: usize,
        p_err: f32,
        p_no_err: f32,
        out_row: &mut [f32],
    ) -> f32 {
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let ptr = out_row.as_mut_ptr();
        let p_err_v = vdupq_n_f32(p_err);
        let p_no_err_v = vdupq_n_f32(p_no_err);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*bits0.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), p_no_err_v, p_err_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), p_no_err_v, p_err_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), p_no_err_v, p_err_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), p_no_err_v, p_err_v);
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
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), p_no_err_v, p_err_v);
            unsafe { vst1q_f32(ptr.add(j), em0) };
            acc0 = vaddq_f32(acc0, em0);
            j += 4;
        }
        let mut ts = 0.0_f32;
        while j < n_states {
            let em = if bit_at(bits0, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            unsafe { *ptr.add(j) = em };
            ts += em;
            j += 1;
        }
        let sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + ts;
        if sum > 0.0 { sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    unsafe fn fwd_row_step_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let prev_ptr = prev_row.as_ptr();
        let cur_ptr = cur_row.as_mut_ptr();
        let p_err_v = vdupq_n_f32(p_err);
        let p_no_err_v = vdupq_n_f32(p_no_err);
        let shift_v = vdupq_n_f32(shift);
        let scale_v = vdupq_n_f32(scale);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = acc0;
        let mut acc2 = acc0;
        let mut acc3 = acc0;
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), p_no_err_v, p_err_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), p_no_err_v, p_err_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), p_no_err_v, p_err_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), p_no_err_v, p_err_v);
            unsafe {
                let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j))));
                let v1 = vmulq_f32(
                    em1,
                    vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j + 4))),
                );
                let v2 = vmulq_f32(
                    em2,
                    vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j + 8))),
                );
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
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), p_no_err_v, p_err_v);
            unsafe {
                let v0 = vmulq_f32(em0, vfmaq_f32(shift_v, scale_v, vld1q_f32(prev_ptr.add(j))));
                vst1q_f32(cur_ptr.add(j), v0);
                acc0 = vaddq_f32(acc0, v0);
            }
            j += 4;
        }
        let mut ts = 0.0_f32;
        while j < n_states {
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let v = unsafe { em * scale.mul_add(*prev_ptr.add(j), shift) };
            unsafe { *cur_ptr.add(j) = v };
            ts += v;
            j += 1;
        }
        let sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) + ts;
        if sum == 0.0 {
            cur_row[..n_states].fill(inv_n_states);
            1.0
        } else {
            sum
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn bwd_step_only_neon(
        bits_m: &[u64],
        bwd_val: &mut [f32],
        n_states: usize,
        scale: f32,
        shift: f32,
        p_err: f32,
        p_no_err: f32,
    ) -> f32 {
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let bptr = bwd_val.as_mut_ptr();
        let p_err_v = vdupq_n_f32(p_err);
        let p_no_err_v = vdupq_n_f32(p_no_err);
        let scale_v = vdupq_n_f32(scale);
        let shift_v = vdupq_n_f32(shift);
        let mut bwd_acc0 = vdupq_n_f32(0.0);
        let mut bwd_acc1 = bwd_acc0;
        let mut bwd_acc2 = bwd_acc0;
        let mut bwd_acc3 = bwd_acc0;
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), p_no_err_v, p_err_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), p_no_err_v, p_err_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), p_no_err_v, p_err_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), p_no_err_v, p_err_v);
            unsafe {
                let b0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                let b1 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 4)));
                let b2 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 8)));
                let b3 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 12)));
                let bem0 = vmulq_f32(b0, em0);
                let bem1 = vmulq_f32(b1, em1);
                let bem2 = vmulq_f32(b2, em2);
                let bem3 = vmulq_f32(b3, em3);
                vst1q_f32(bptr.add(j), bem0);
                vst1q_f32(bptr.add(j + 4), bem1);
                vst1q_f32(bptr.add(j + 8), bem2);
                vst1q_f32(bptr.add(j + 12), bem3);
                bwd_acc0 = vaddq_f32(bwd_acc0, bem0);
                bwd_acc1 = vaddq_f32(bwd_acc1, bem1);
                bwd_acc2 = vaddq_f32(bwd_acc2, bem2);
                bwd_acc3 = vaddq_f32(bwd_acc3, bem3);
            }
            j += 16;
        }
        while j + 4 <= n_states {
            let w4 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), p_no_err_v, p_err_v);
            unsafe {
                let b0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                let bem0 = vmulq_f32(b0, em0);
                vst1q_f32(bptr.add(j), bem0);
                bwd_acc0 = vaddq_f32(bwd_acc0, bem0);
            }
            j += 4;
        }
        let mut bwd_ts = 0.0_f32;
        while j < n_states {
            let b = scale.mul_add(bwd_val[j], shift);
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let bem = b * em;
            bwd_val[j] = bem;
            bwd_ts += bem;
            j += 1;
        }
        let bwd_val_sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(bwd_acc0, bwd_acc1),
            vaddq_f32(bwd_acc2, bwd_acc3),
        )) + bwd_ts;
        if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    unsafe fn bwd_step_with_post_ptr_neon(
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
        let m0_bits = unsafe { vld1q_u32(M0.as_ptr()) };
        let m1_bits = unsafe { vld1q_u32(M1.as_ptr()) };
        let m2_bits = unsafe { vld1q_u32(M2.as_ptr()) };
        let m3_bits = unsafe { vld1q_u32(M3.as_ptr()) };
        let p_err_v = vdupq_n_f32(p_err);
        let p_no_err_v = vdupq_n_f32(p_no_err);
        let scale_v = vdupq_n_f32(scale);
        let shift_v = vdupq_n_f32(shift);
        let mut bwd_acc0 = vdupq_n_f32(0.0);
        let mut bwd_acc1 = bwd_acc0;
        let mut bwd_acc2 = bwd_acc0;
        let mut bwd_acc3 = bwd_acc0;
        let mut state_acc0 = bwd_acc0;
        let mut state_acc1 = bwd_acc0;
        let mut state_acc2 = bwd_acc0;
        let mut state_acc3 = bwd_acc0;
        let mut j = 0usize;
        while j + 16 <= n_states {
            let w16 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xFFFF) as u32 };
            let wv = vdupq_n_u32(w16);
            let em0 = vbslq_f32(vtstq_u32(wv, m0_bits), p_no_err_v, p_err_v);
            let em1 = vbslq_f32(vtstq_u32(wv, m1_bits), p_no_err_v, p_err_v);
            let em2 = vbslq_f32(vtstq_u32(wv, m2_bits), p_no_err_v, p_err_v);
            let em3 = vbslq_f32(vtstq_u32(wv, m3_bits), p_no_err_v, p_err_v);
            unsafe {
                let b0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                let b1 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 4)));
                let b2 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 8)));
                let b3 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j + 12)));

                let post0 = vmulq_f32(vld1q_f32(fptr.add(j)), b0);
                let post1 = vmulq_f32(vld1q_f32(fptr.add(j + 4)), b1);
                let post2 = vmulq_f32(vld1q_f32(fptr.add(j + 8)), b2);
                let post3 = vmulq_f32(vld1q_f32(fptr.add(j + 12)), b3);
                vst1q_f32(pptr.add(j), post0);
                vst1q_f32(pptr.add(j + 4), post1);
                vst1q_f32(pptr.add(j + 8), post2);
                vst1q_f32(pptr.add(j + 12), post3);
                state_acc0 = vaddq_f32(state_acc0, post0);
                state_acc1 = vaddq_f32(state_acc1, post1);
                state_acc2 = vaddq_f32(state_acc2, post2);
                state_acc3 = vaddq_f32(state_acc3, post3);

                let bem0 = vmulq_f32(b0, em0);
                let bem1 = vmulq_f32(b1, em1);
                let bem2 = vmulq_f32(b2, em2);
                let bem3 = vmulq_f32(b3, em3);
                vst1q_f32(bptr.add(j), bem0);
                vst1q_f32(bptr.add(j + 4), bem1);
                vst1q_f32(bptr.add(j + 8), bem2);
                vst1q_f32(bptr.add(j + 12), bem3);
                bwd_acc0 = vaddq_f32(bwd_acc0, bem0);
                bwd_acc1 = vaddq_f32(bwd_acc1, bem1);
                bwd_acc2 = vaddq_f32(bwd_acc2, bem2);
                bwd_acc3 = vaddq_f32(bwd_acc3, bem3);
            }
            j += 16;
        }
        while j + 4 <= n_states {
            let w4 = unsafe { ((*bits_m.get_unchecked(j >> 6) >> (j & 63)) & 0xF) as u32 };
            let em0 = vbslq_f32(vtstq_u32(vdupq_n_u32(w4), m0_bits), p_no_err_v, p_err_v);
            unsafe {
                let b0 = vfmaq_f32(shift_v, scale_v, vld1q_f32(bptr.add(j)));
                let post0 = vmulq_f32(vld1q_f32(fptr.add(j)), b0);
                vst1q_f32(pptr.add(j), post0);
                state_acc0 = vaddq_f32(state_acc0, post0);
                let bem0 = vmulq_f32(b0, em0);
                vst1q_f32(bptr.add(j), bem0);
                bwd_acc0 = vaddq_f32(bwd_acc0, bem0);
            }
            j += 4;
        }
        let mut bwd_ts = 0.0_f32;
        let mut state_ts = 0.0_f32;
        while j < n_states {
            let b = unsafe { scale.mul_add(*bptr.add(j), shift) };
            let post = unsafe { (*fptr.add(j)) * b };
            unsafe { *pptr.add(j) = post };
            state_ts += post;
            let em = if bit_at(bits_m, j) != 0 {
                p_no_err
            } else {
                p_err
            };
            let bem = b * em;
            unsafe { *bptr.add(j) = bem };
            bwd_ts += bem;
            j += 1;
        }
        let state_sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(state_acc0, state_acc1),
            vaddq_f32(state_acc2, state_acc3),
        )) + state_ts;
        let bwd_val_sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(bwd_acc0, bwd_acc1),
            vaddq_f32(bwd_acc2, bwd_acc3),
        )) + bwd_ts;
        (state_sum, bwd_val_sum)
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    unsafe fn norm_and_scan_post_neon(
        cur_p: &mut [f32],
        next_p: &[f32],
        n_states: usize,
        is_active: bool,
        same_p1: bool,
        inv_state_sum: f32,
        cut: f32,
        candidates: &mut Vec<(u32, f32)>,
    ) {
        let cptr = cur_p.as_mut_ptr();
        let inv_v = vdupq_n_f32(inv_state_sum);
        if !is_active {
            let mut j = 0usize;
            while j + 16 <= n_states {
                unsafe {
                    vst1q_f32(cptr.add(j), vmulq_f32(vld1q_f32(cptr.add(j)), inv_v));
                    vst1q_f32(
                        cptr.add(j + 4),
                        vmulq_f32(vld1q_f32(cptr.add(j + 4)), inv_v),
                    );
                    vst1q_f32(
                        cptr.add(j + 8),
                        vmulq_f32(vld1q_f32(cptr.add(j + 8)), inv_v),
                    );
                    vst1q_f32(
                        cptr.add(j + 12),
                        vmulq_f32(vld1q_f32(cptr.add(j + 12)), inv_v),
                    );
                }
                j += 16;
            }
            while j + 4 <= n_states {
                unsafe { vst1q_f32(cptr.add(j), vmulq_f32(vld1q_f32(cptr.add(j)), inv_v)) };
                j += 4;
            }
            while j < n_states {
                unsafe { *cptr.add(j) *= inv_state_sum };
                j += 1;
            }
            return;
        }

        let nptr = next_p.as_ptr();
        let cut_v = vdupq_n_f32(cut);
        let bit_v = unsafe { vld1q_u32(M0.as_ptr()) };
        let mut j = 0usize;
        while j + 8 <= n_states {
            unsafe {
                let p0 = vmulq_f32(vld1q_f32(cptr.add(j)), inv_v);
                let p1 = vmulq_f32(vld1q_f32(cptr.add(j + 4)), inv_v);
                vst1q_f32(cptr.add(j), p0);
                vst1q_f32(cptr.add(j + 4), p1);
                let (xmax0, xmax1) = if same_p1 {
                    (p0, p1)
                } else {
                    (
                        vmaxq_f32(p0, vld1q_f32(nptr.add(j))),
                        vmaxq_f32(p1, vld1q_f32(nptr.add(j + 4))),
                    )
                };
                let m0 = vaddvq_u32(vandq_u32(vcgtq_f32(xmax0, cut_v), bit_v));
                let m1 = vaddvq_u32(vandq_u32(vcgtq_f32(xmax1, cut_v), bit_v));
                let mut mask = m0 | (m1 << 4);
                if mask != 0 {
                    let mut arr = [0.0_f32; 8];
                    vst1q_f32(arr.as_mut_ptr(), xmax0);
                    vst1q_f32(arr.as_mut_ptr().add(4), xmax1);
                    while mask != 0 {
                        let lane = mask.trailing_zeros() as usize;
                        candidates.push(((j + lane) as u32, arr[lane]));
                        mask &= mask - 1;
                    }
                }
            }
            j += 8;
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

    #[target_feature(enable = "neon")]
    pub unsafe fn set_fwd_values_neon(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = unsafe {
            fwd_row0_neon(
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let (prev_slice, cur_slice) = fwd_val.split_at_mut(m * n_states);
            last_sum = unsafe {
                fwd_row_step_neon(
                    bits_m,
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
    #[target_feature(enable = "neon")]
    pub unsafe fn set_bwd_values_neon(
        n_clusters: usize,
        n_states: usize,
        n_words: usize,
        err_prob_at: impl Fn(usize) -> f32,
        p_recomb_at: impl Fn(usize) -> f32,
        alleles_match_bits: &[u64],
        fwd_val: &mut [f32],
        bwd_val: &mut [f32],
    ) {
        let inv_n_states = 1.0_f32 / (n_states as f32);
        let mut last_sum = 1.0_f32;
        let fbase = fwd_val.as_mut_ptr();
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
            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
            let fptr = unsafe { fbase.add(m * n_states) };
            let (state_sum, bwd_val_sum) = unsafe {
                bwd_step_with_post_ptr_neon(
                    bits_m, fptr, bptr, fptr, n_states, scale, shift, p_err, p_no_err,
                )
            };
            if state_sum > 0.0 {
                let inv_state_sum = 1.0_f32 / state_sum;
                let inv_v = vdupq_n_f32(inv_state_sum);
                let mut j = 0usize;
                while j + 16 <= n_states {
                    unsafe {
                        vst1q_f32(fptr.add(j), vmulq_f32(vld1q_f32(fptr.add(j)), inv_v));
                        vst1q_f32(
                            fptr.add(j + 4),
                            vmulq_f32(vld1q_f32(fptr.add(j + 4)), inv_v),
                        );
                        vst1q_f32(
                            fptr.add(j + 8),
                            vmulq_f32(vld1q_f32(fptr.add(j + 8)), inv_v),
                        );
                        vst1q_f32(
                            fptr.add(j + 12),
                            vmulq_f32(vld1q_f32(fptr.add(j + 12)), inv_v),
                        );
                    }
                    j += 16;
                }
                while j + 4 <= n_states {
                    unsafe {
                        vst1q_f32(fptr.add(j), vmulq_f32(vld1q_f32(fptr.add(j)), inv_v));
                    }
                    j += 4;
                }
                while j < n_states {
                    unsafe { *fptr.add(j) *= inv_state_sum };
                    j += 1;
                }
            } else {
                fwd_val[m * n_states..(m + 1) * n_states].fill(inv_n_states);
            }
            last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn run_checkpointed_q16_neon(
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
        cur_post: &mut [f32],
        next_post: &mut [f32],
        bwd_val: &mut [f32],
        csr_candidates: &mut Vec<(u32, f32)>,
        rev_cand_q16: &mut Vec<(u32, u16, u16)>,
        cluster_spans: &mut [(u32, u32)],
    ) {
        run_checkpointed_driver(
            hmm_len,
            n_states,
            n_words,
            local_active_start,
            local_active_end,
            max_state_probs,
            threshold,
            err_prob_at,
            p_recomb_at,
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
            |bits, p_err, p_no_err, out| unsafe {
                fwd_row0_neon(bits, n_states, p_err, p_no_err, out)
            },
            |bits, prev, cur, scale, shift, p_err, p_no_err, inv_n| unsafe {
                fwd_row_step_neon(bits, prev, cur, n_states, scale, shift, p_err, p_no_err, inv_n)
            },
            |bits, bwd, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_only_neon(bits, bwd, n_states, scale, shift, p_err, p_no_err)
            },
            |bits, fwd, bwd, post, scale, shift, p_err, p_no_err| unsafe {
                bwd_step_with_post_ptr_neon(
                    bits,
                    fwd.as_ptr(),
                    bwd.as_mut_ptr(),
                    post.as_mut_ptr(),
                    n_states,
                    scale,
                    shift,
                    p_err,
                    p_no_err,
                )
            },
            |cur_p, next_p, is_active, same_p1, inv_sum, cut, cands| unsafe {
                norm_and_scan_post_neon(
                    cur_p, next_p, n_states, is_active, same_p1, inv_sum, cut, cands,
                );
            },
        );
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
            portable::set_fwd_values_wide(
                n_clusters,
                n_states,
                n_words,
                |m| err_probs[m],
                |m| p_recombs[m],
                &match_bits,
                &mut fwd_wide,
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
            portable::set_bwd_values_wide(
                n_clusters,
                n_states,
                n_words,
                |m| err_probs[m],
                |m| p_recombs[m],
                &match_bits,
                &mut fwd_wide,
                &mut bwd_wide,
            );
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
                        portable::set_fwd_values_wide(
                            hmm_len,
                            n_states,
                            n_words,
                            |lm| err_prob_at(hmm_start + lm),
                            |lm| p_recomb_at(hmm_start + lm),
                            hmm_bits,
                            &mut fwd_wide,
                        );
                        portable::set_bwd_values_wide(
                            hmm_len,
                            n_states,
                            n_words,
                            |lm| err_prob_at(hmm_start + lm),
                            |lm| p_recomb_at(hmm_start + lm),
                            hmm_bits,
                            &mut fwd_wide,
                            &mut bwd_wide,
                        );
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
                        portable::run_checkpointed_q16_wide(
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
