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

#[cfg(test)]
const IMP_CHK_STRIDE: usize = 64;
const IMP_COLLAPSED_STRIDE: usize = 32;

#[inline(always)]
fn bit_at(bits: &[u64], j: usize) -> u64 {
    (bits[j >> 6] >> (j & 63)) & 1
}

/// Reusable per-worker scratch for exact pattern-collapsed `<=32`-cluster HMM blocks.
#[derive(Default)]
struct CollapsedBlockScratch {
    pats: Vec<u32>,
    ht_keys: Vec<u32>,
    ht_gen: Vec<u32>,
    ht_vals: Vec<u16>,
    cur_gen: u32,
    state_class: Vec<u16>,
    class_pats: Vec<u32>,
    class_counts: Vec<u32>,
    class_off: Vec<u32>,
    class_members: Vec<u32>,
    class_cursor: Vec<u32>,
    m_cnt: Vec<f32>,
    s_sum: Vec<f32>,
    w_sum: Vec<f32>,
    x_sum: Vec<f32>,
    n_sum: Vec<f32>,
    p_tbl: Vec<f32>,
    q_tbl: Vec<f32>,
    r_raw_tbl: Vec<f32>,
    t_raw_tbl: Vec<f32>,
    gamma_tbl: Vec<f32>,
    r_work: Vec<f32>,
    t_work: Vec<f32>,
    r_end: Vec<f32>,
    t_end: Vec<f32>,
    inv_state_sums: [f32; IMP_COLLAPSED_STRIDE],
    state_sum_pos: [bool; IMP_COLLAPSED_STRIDE],
    tmp_p1_row: Vec<f32>,
    tmp_cands: Vec<(u32, f32, f32, f32)>,
}

impl CollapsedBlockScratch {
    fn new(max_states: usize) -> Self {
        let ht_cap = (max_states.saturating_mul(2)).next_power_of_two().max(4096);
        let init_k = max_states.min(256);
        Self {
            pats: Vec::with_capacity(max_states),
            ht_keys: vec![0; ht_cap],
            ht_gen: vec![0; ht_cap],
            ht_vals: vec![0; ht_cap],
            cur_gen: 1,
            state_class: Vec::with_capacity(max_states),
            class_pats: Vec::with_capacity(init_k),
            class_counts: Vec::with_capacity(init_k),
            class_off: Vec::with_capacity(init_k + 1),
            class_members: Vec::with_capacity(max_states),
            class_cursor: Vec::with_capacity(init_k),
            m_cnt: Vec::with_capacity(init_k),
            s_sum: Vec::with_capacity(init_k),
            w_sum: Vec::with_capacity(init_k),
            x_sum: Vec::with_capacity(init_k),
            n_sum: Vec::with_capacity(init_k),
            p_tbl: Vec::with_capacity(IMP_COLLAPSED_STRIDE * init_k),
            q_tbl: Vec::with_capacity(IMP_COLLAPSED_STRIDE * init_k),
            r_raw_tbl: Vec::with_capacity(IMP_COLLAPSED_STRIDE * init_k),
            t_raw_tbl: Vec::with_capacity(IMP_COLLAPSED_STRIDE * init_k),
            gamma_tbl: Vec::with_capacity(IMP_COLLAPSED_STRIDE * init_k),
            r_work: Vec::with_capacity(init_k),
            t_work: Vec::with_capacity(init_k),
            r_end: Vec::with_capacity(init_k),
            t_end: Vec::with_capacity(init_k),
            inv_state_sums: [0.0; IMP_COLLAPSED_STRIDE],
            state_sum_pos: [false; IMP_COLLAPSED_STRIDE],
            tmp_p1_row: Vec::with_capacity(max_states),
            tmp_cands: Vec::with_capacity(max_states.min(128)),
        }
    }
}

fn build_block_classes(
    bits_block: &[u64],
    n_words: usize,
    n_states: usize,
    block_len: usize,
    need_members: bool,
    cs: &mut CollapsedBlockScratch,
) -> usize {
    debug_assert!(block_len <= IMP_COLLAPSED_STRIDE);
    let max_classes = (n_states * 3) / 4;
    if max_classes == 0 {
        return n_states;
    }

    cs.pats.resize(n_states, 0);
    cs.pats[..n_states].fill(0);

    let last_rem = n_states & 63;
    let last_mask = if last_rem == 0 {
        u64::MAX
    } else {
        (1u64 << last_rem) - 1
    };
    for t in 0..block_len {
        let row = &bits_block[t * n_words..(t + 1) * n_words];
        let bit = 1u32 << t;
        for (w, &word) in row.iter().enumerate() {
            let valid = if w + 1 == n_words {
                last_mask
            } else {
                u64::MAX
            };
            let mut mm = (!word) & valid;
            let base = w << 6;
            while mm != 0 {
                let tz = mm.trailing_zeros() as usize;
                cs.pats[base + tz] |= bit;
                mm &= mm - 1;
            }
        }
    }

    let needed_ht = (max_classes.saturating_mul(2)).next_power_of_two().max(256);
    if cs.ht_keys.len() < needed_ht {
        cs.ht_keys.resize(needed_ht, 0);
        cs.ht_gen.resize(needed_ht, 0);
        cs.ht_vals.resize(needed_ht, 0);
    }
    let ht_mask = cs.ht_keys.len() - 1;
    cs.cur_gen = cs.cur_gen.wrapping_add(1);
    if cs.cur_gen == 0 {
        cs.ht_gen.fill(0);
        cs.cur_gen = 1;
    }
    let stamp = cs.cur_gen;

    cs.state_class.resize(n_states, 0);
    cs.class_pats.clear();
    cs.class_counts.clear();
    let mut zero_class = u16::MAX;

    for j in 0..n_states {
        let pat = cs.pats[j];
        if pat == 0 {
            if zero_class == u16::MAX {
                let c = cs.class_pats.len();
                if c >= max_classes {
                    return max_classes + 1;
                }
                zero_class = c as u16;
                cs.class_pats.push(0);
                cs.class_counts.push(0);
            }
            cs.state_class[j] = zero_class;
            cs.class_counts[zero_class as usize] += 1;
        } else {
            let mut x = pat.wrapping_mul(0x9E37_79B1);
            x ^= x >> 16;
            let mut h = (x as usize) & ht_mask;
            loop {
                if cs.ht_gen[h] != stamp {
                    let c = cs.class_pats.len();
                    if c >= max_classes {
                        return max_classes + 1;
                    }
                    cs.ht_gen[h] = stamp;
                    cs.ht_keys[h] = pat;
                    cs.ht_vals[h] = c as u16;
                    cs.class_pats.push(pat);
                    cs.class_counts.push(1);
                    cs.state_class[j] = c as u16;
                    break;
                }
                if cs.ht_keys[h] == pat {
                    let c = cs.ht_vals[h];
                    cs.state_class[j] = c;
                    cs.class_counts[c as usize] += 1;
                    break;
                }
                h = (h + 1) & ht_mask;
            }
        }
    }

    let k = cs.class_pats.len();
    cs.m_cnt.resize(k, 0.0);
    for (dst, &cnt) in cs.m_cnt[..k].iter_mut().zip(cs.class_counts[..k].iter()) {
        *dst = cnt as f32;
    }

    if need_members {
        cs.class_off.resize(k + 1, 0);
        let mut acc = 0u32;
        for c in 0..k {
            cs.class_off[c] = acc;
            acc += cs.class_counts[c];
        }
        cs.class_off[k] = acc;
        cs.class_cursor.resize(k, 0);
        cs.class_cursor[..k].copy_from_slice(&cs.class_off[..k]);
        cs.class_members.resize(n_states, 0);
        for (j, &c_u16) in cs.state_class[..n_states].iter().enumerate() {
            let c = c_u16 as usize;
            let dst = cs.class_cursor[c] as usize;
            cs.class_cursor[c] += 1;
            cs.class_members[dst] = j as u32;
        }
    }

    k
}

/// Reusable per-thread scratch buffers for `ImpLSBaum` (zero inner-loop heap allocations).
pub struct ImpWorkerScratch {
    states: ImpStates,
    alleles_match_bits: Vec<u64>,
    bwd_val: Vec<f32>,
    chk_rows: Vec<f32>,
    chk_sums: Vec<f32>,
    block_fwd: Vec<f32>,
    cur_post: Vec<f32>,
    next_post: Vec<f32>,
    csr_candidates: Vec<(u32, f32)>,
    rev_cand_q16: Vec<(u32, u16, u16)>,
    cluster_spans: Vec<(u32, u32)>,
    collapsed: CollapsedBlockScratch,
}

impl ImpWorkerScratch {
    /// Preallocates L2-sized checkpoint/block buffers for `(n_clusters, max_states)`.
    pub fn new(n_clusters: usize, max_states: usize) -> Self {
        let chk_blocks = n_clusters.div_ceil(IMP_COLLAPSED_STRIDE);
        let bit_cap = n_clusters.saturating_mul(max_states.div_ceil(64));
        Self {
            states: ImpStates::new(max_states),
            alleles_match_bits: Vec::with_capacity(bit_cap),
            bwd_val: Vec::with_capacity(max_states),
            chk_rows: Vec::with_capacity(chk_blocks.saturating_mul(max_states)),
            chk_sums: Vec::with_capacity(chk_blocks),
            block_fwd: Vec::with_capacity(IMP_COLLAPSED_STRIDE.saturating_mul(max_states)),
            cur_post: Vec::with_capacity(max_states),
            next_post: Vec::with_capacity(max_states),
            csr_candidates: Vec::with_capacity(max_states.min(128)),
            rev_cand_q16: Vec::with_capacity(n_clusters.saturating_mul(16)),
            cluster_spans: Vec::with_capacity(n_clusters),
            collapsed: CollapsedBlockScratch::new(max_states),
        }
    }
}

/// Forward-backward HMM solver for target haplotype imputation (`beagle5/imp/ImpLSBaum.java`).
pub struct ImpLSBaum;

impl ImpLSBaum {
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
        let b_last = local_need_last / IMP_COLLAPSED_STRIDE;

        scratch.chk_rows.resize(b_last * n_states, 0.0);
        scratch.chk_sums.resize(b_last, 0.0);
        scratch.block_fwd.resize(IMP_COLLAPSED_STRIDE * n_states, 0.0);
        scratch.cur_post.resize(n_states, 0.0);
        scratch.next_post.resize(n_states, 0.0);
        scratch.bwd_val.resize(n_states, 0.0);
        scratch.cluster_spans.resize(active_len, (0, 0));

        let threshold = CsrStateProbs::threshold(n_states);
        let max_state_probs = imp_data.config().max_state_probs;

        run_checkpointed_q16_collapsed_raw_bits(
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
            &mut scratch.collapsed,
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
fn run_checkpointed_q16_collapsed_raw_bits(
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
    collapsed: &mut CollapsedBlockScratch,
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
        run_checkpointed_q16_collapsed(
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
            collapsed,
        )
    );
}

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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

macro_rules! impl_imp_baum_isa {
    ($mod_name:ident, $simd_path:path $(, #[$tf:meta])?) => {
        mod $mod_name {
            use super::{
                CollapsedBlockScratch, IMP_COLLAPSED_STRIDE, PRIMARY_COMPACT_THRESHOLD, bit_at,
                build_block_classes, encode_q16, select_compact_candidates, select_top_k_slots,
            };
            #[cfg(test)]
            use super::IMP_CHK_STRIDE;
            use $simd_path as S;

            $(#[$tf])?
            #[inline]
            fn norm_slice(cur_p: &mut [f32], inv_state_sum: f32) {
                let inv_v = S::splat(inv_state_sum);
                let (chunks, tail) = cur_p.as_chunks_mut::<{ S::LANES }>();
                for c in chunks.iter_mut() {
                    S::store(c, S::mul(S::load(c), inv_v));
                }
                for p in tail {
                    *p *= inv_state_sum;
                }
            }

            $(#[$tf])?
            fn fwd_row0(
                bits0: &[u64],
                n_states: usize,
                p_err: f32,
                p_no_err: f32,
                out_row: &mut [f32],
            ) -> f32 {
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let (chunks, tail) = out_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, [c0, c1]) in pairs.iter_mut().enumerate() {
                    let j = p_idx * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits0, j), p_err_v, p_no_err_v);
                    let em1 =
                        S::select(S::mask_from_bits(bits0, j + S::LANES), p_err_v, p_no_err_v);
                    S::store(c0, em0);
                    S::store(c1, em1);
                    acc0 = S::add(acc0, em0);
                    acc1 = S::add(acc1, em1);
                }
                if let [c0] = rem {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits0, j), p_err_v, p_no_err_v);
                    S::store(c0, em0);
                    acc0 = S::add(acc0, em0);
                }
                let base = chunks.len() * S::LANES;
                let mut tail_sum = 0.0_f32;
                for (off, x) in tail.iter_mut().enumerate() {
                    let em = if bit_at(bits0, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    *x = em;
                    tail_sum += em;
                }
                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                if sum > 0.0 { sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn fwd_row_step(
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
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let shift_v = S::splat(shift);
                let scale_v = S::splat(scale);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let (p_chunks, p_tail) = prev_row[..n_states].as_chunks::<{ S::LANES }>();
                let (c_chunks, c_tail) = cur_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (p_pairs, p_rem) = p_chunks.as_chunks::<2>();
                let (c_pairs, c_rem) = c_chunks.as_chunks_mut::<2>();
                for (p_idx, ([pr0, pr1], [cu0, cu1])) in
                    p_pairs.iter().zip(c_pairs.iter_mut()).enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let em1 =
                        S::select(S::mask_from_bits(bits_m, j + S::LANES), p_err_v, p_no_err_v);
                    let v0 = S::mul(em0, S::fmadd(scale_v, S::load(pr0), shift_v));
                    let v1 = S::mul(em1, S::fmadd(scale_v, S::load(pr1), shift_v));
                    S::store(cu0, v0);
                    S::store(cu1, v1);
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                }
                if let ([pr0], [cu0]) = (p_rem, c_rem) {
                    let j = p_pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let v0 = S::mul(em0, S::fmadd(scale_v, S::load(pr0), shift_v));
                    S::store(cu0, v0);
                    acc0 = S::add(acc0, v0);
                }
                let base = p_chunks.len() * S::LANES;
                let mut tail_sum = 0.0_f32;
                for (off, (&pr, cu)) in p_tail.iter().zip(c_tail.iter_mut()).enumerate() {
                    let em = if bit_at(bits_m, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let v = em * scale.mul_add(pr, shift);
                    *cu = v;
                    tail_sum += v;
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
            fn bwd_step_only(
                bits_m: &[u64],
                bwd_val: &mut [f32],
                n_states: usize,
                scale: f32,
                shift: f32,
                p_err: f32,
                p_no_err: f32,
            ) -> f32 {
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let scale_v = S::splat(scale);
                let shift_v = S::splat(shift);
                let mut bwd_acc0 = S::zero();
                let mut bwd_acc1 = S::zero();
                let (chunks, tail) = bwd_val[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, [c0, c1]) in pairs.iter_mut().enumerate() {
                    let j = p_idx * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let em1 =
                        S::select(S::mask_from_bits(bits_m, j + S::LANES), p_err_v, p_no_err_v);
                    let bem0 = S::mul(S::fmadd(scale_v, S::load(c0), shift_v), em0);
                    let bem1 = S::mul(S::fmadd(scale_v, S::load(c1), shift_v), em1);
                    S::store(c0, bem0);
                    S::store(c1, bem1);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    bwd_acc1 = S::add(bwd_acc1, bem1);
                }
                if let [c0] = rem {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let bem0 = S::mul(S::fmadd(scale_v, S::load(c0), shift_v), em0);
                    S::store(c0, bem0);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                }
                let base = chunks.len() * S::LANES;
                let mut bwd_tail_sum = 0.0_f32;
                for (off, x) in tail.iter_mut().enumerate() {
                    let b = scale.mul_add(*x, shift);
                    let em = if bit_at(bits_m, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let b_em = b * em;
                    *x = b_em;
                    bwd_tail_sum += b_em;
                }
                let bwd_sum = S::reduce_add(S::add(bwd_acc0, bwd_acc1)) + bwd_tail_sum;
                if bwd_sum > 0.0 { bwd_sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn bwd_step_with_post(
                bits_m: &[u64],
                fwd_row: &[f32],
                bwd_val: &mut [f32],
                post_row: &mut [f32],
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
                let (f_chunks, f_tail) = fwd_row[..n_states].as_chunks::<{ S::LANES }>();
                let (b_chunks, b_tail) = bwd_val[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (p_chunks, p_tail) = post_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (f_pairs, f_rem) = f_chunks.as_chunks::<2>();
                let (b_pairs, b_rem) = b_chunks.as_chunks_mut::<2>();
                let (p_pairs, p_rem) = p_chunks.as_chunks_mut::<2>();
                for (p_idx, (([fw0, fw1], [bw0, bw1]), [po0, po1])) in f_pairs
                    .iter()
                    .zip(b_pairs.iter_mut())
                    .zip(p_pairs.iter_mut())
                    .enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let em1 =
                        S::select(S::mask_from_bits(bits_m, j + S::LANES), p_err_v, p_no_err_v);
                    let b0 = S::fmadd(scale_v, S::load(bw0), shift_v);
                    let b1 = S::fmadd(scale_v, S::load(bw1), shift_v);
                    let post0 = S::mul(S::load(fw0), b0);
                    let post1 = S::mul(S::load(fw1), b1);
                    let bem0 = S::mul(b0, em0);
                    let bem1 = S::mul(b1, em1);
                    S::store(po0, post0);
                    S::store(po1, post1);
                    S::store(bw0, bem0);
                    S::store(bw1, bem1);
                    state_acc0 = S::add(state_acc0, post0);
                    state_acc1 = S::add(state_acc1, post1);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                    bwd_acc1 = S::add(bwd_acc1, bem1);
                }
                if let ([fw0], [bw0], [po0]) = (f_rem, b_rem, p_rem) {
                    let j = f_pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let b0 = S::fmadd(scale_v, S::load(bw0), shift_v);
                    let post0 = S::mul(S::load(fw0), b0);
                    let bem0 = S::mul(b0, em0);
                    S::store(po0, post0);
                    S::store(bw0, bem0);
                    state_acc0 = S::add(state_acc0, post0);
                    bwd_acc0 = S::add(bwd_acc0, bem0);
                }
                let base = f_chunks.len() * S::LANES;
                let mut bwd_tail_sum = 0.0_f32;
                let mut state_tail_sum = 0.0_f32;
                for (off, ((&fw, bw), po)) in f_tail
                    .iter()
                    .zip(b_tail.iter_mut())
                    .zip(p_tail.iter_mut())
                    .enumerate()
                {
                    let b = scale.mul_add(*bw, shift);
                    let post = fw * b;
                    *po = post;
                    state_tail_sum += post;
                    let em = if bit_at(bits_m, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let b_em = b * em;
                    *bw = b_em;
                    bwd_tail_sum += b_em;
                }
                let state_sum = S::reduce_add(S::add(state_acc0, state_acc1)) + state_tail_sum;
                let bwd_val_sum = S::reduce_add(S::add(bwd_acc0, bwd_acc1)) + bwd_tail_sum;
                (state_sum, bwd_val_sum)
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn norm_and_scan_post(
                cur_p: &mut [f32],
                next_p: &[f32],
                n_states: usize,
                is_active: bool,
                same_p1: bool,
                inv_state_sum: f32,
                cut: f32,
                candidates: &mut Vec<(u32, f32)>,
            ) {
                if !is_active {
                    norm_slice(&mut cur_p[..n_states], inv_state_sum);
                    return;
                }
                let inv_v = S::splat(inv_state_sum);
                let cut_v = S::splat(cut);
                let (c_chunks, c_tail) = cur_p[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (n_chunks, n_tail) = next_p[..n_states].as_chunks::<{ S::LANES }>();
                let mut arr = [0.0_f32; 16];
                for (c_idx, (cc, nc)) in c_chunks.iter_mut().zip(n_chunks.iter()).enumerate() {
                    let p = S::mul(S::load(cc), inv_v);
                    S::store(cc, p);
                    let vmax = if same_p1 { p } else { S::max(p, S::load(nc)) };
                    let mut mask = S::gt_bitmask(vmax, cut_v);
                    if mask != 0 {
                        S::store_lanes(vmax, &mut arr);
                        let base = c_idx * S::LANES;
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            candidates.push(((base + lane) as u32, arr[lane]));
                            mask &= mask - 1;
                        }
                    }
                }
                let base = c_chunks.len() * S::LANES;
                for (off, (cp, &np_next)) in c_tail.iter_mut().zip(n_tail.iter()).enumerate() {
                    let np = (*cp) * inv_state_sum;
                    *cp = np;
                    let s = if same_p1 { np } else { np.max(np_next) };
                    if s > cut {
                        candidates.push(((base + off) as u32, s));
                    }
                }
            }

            #[cfg(test)]
            $(#[$tf])?
            pub fn set_fwd_values(
                n_clusters: usize,
                n_states: usize,
                n_words: usize,
                err_prob_at: &impl Fn(usize) -> f32,
                p_recomb_at: &impl Fn(usize) -> f32,
                alleles_match_bits: &[u64],
                fwd_val: &mut [f32],
            ) {
                let inv_n_states = 1.0_f32 / (n_states as f32);
                let p_err0 = err_prob_at(0);
                let mut last_sum = fwd_row0(
                    &alleles_match_bits[..n_words],
                    n_states,
                    p_err0,
                    1.0_f32 - p_err0,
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
                    last_sum = fwd_row_step(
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

            #[cfg(test)]
            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn set_bwd_values(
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
                let mut post_scratch = vec![0.0_f32; n_states];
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
                    let fwd_row = &mut fwd_val[m * n_states..(m + 1) * n_states];
                    let (state_sum, bwd_val_sum) = bwd_step_with_post(
                        match_bits,
                        fwd_row,
                        &mut bwd_val[..n_states],
                        &mut post_scratch,
                        n_states,
                        scale,
                        shift,
                        p_err,
                        p_no_err,
                    );
                    if state_sum > 0.0 {
                        norm_slice(&mut post_scratch, 1.0_f32 / state_sum);
                        fwd_row.copy_from_slice(&post_scratch);
                    } else {
                        fwd_row.fill(inv_n_states);
                    }
                    last_sum = if bwd_val_sum > 0.0 { bwd_val_sum } else { 1.0 };
                }
            }

            #[cfg(test)]
            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn run_checkpointed_q16<'a>(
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
                    let mut last_sum = fwd_row0(
                        &alleles_match_bits[..n_words],
                        n_states,
                        p_err,
                        1.0_f32 - p_err,
                        &mut cur_post[..n_states],
                    );
                    let end_chk = b_last * IMP_CHK_STRIDE;
                    for m in 1..end_chk {
                        let p_recomb = p_recomb_at(m);
                        let p_err = err_prob_at(m);
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        last_sum = fwd_row_step(
                            bits_m,
                            &cur_post[..n_states],
                            &mut next_post[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            1.0_f32 - p_err,
                            inv_n_states,
                        );
                        std::mem::swap(&mut cur_post, &mut next_post);
                        if (m + 1).is_multiple_of(IMP_CHK_STRIDE) {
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
                    let scale = (1.0_f32 - p_recomb) / last_sum;
                    let shift = p_recomb * inv_n_states;
                    let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                    last_sum = bwd_step_only(
                        bits_m,
                        &mut bwd_val[..n_states],
                        n_states,
                        scale,
                        shift,
                        p_err,
                        1.0_f32 - p_err,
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
                        fwd_row0(
                            &alleles_match_bits[..n_words],
                            n_states,
                            p_err,
                            1.0_f32 - p_err,
                            &mut block_fwd[..n_states],
                        )
                    } else {
                        let chk_idx = b_idx - 1;
                        let p_recomb = p_recomb_at(b_start);
                        let p_err = err_prob_at(b_start);
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / chk_sums[chk_idx];
                        let bits_m = &alleles_match_bits[b_start * n_words..(b_start + 1) * n_words];
                        fwd_row_step(
                            bits_m,
                            &chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states],
                            &mut block_fwd[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            1.0_f32 - p_err,
                            inv_n_states,
                        )
                    };

                    for m in (b_start + 1)..b_end {
                        let lm = m - b_start;
                        let p_recomb = p_recomb_at(m);
                        let p_err = err_prob_at(m);
                        let shift = p_recomb * inv_n_states;
                        let scale = (1.0_f32 - p_recomb) / fwd_last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let (prev_slice, cur_slice) = block_fwd.split_at_mut(lm * n_states);
                        fwd_last_sum = fwd_row_step(
                            bits_m,
                            &prev_slice[(lm - 1) * n_states..lm * n_states],
                            &mut cur_slice[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            1.0_f32 - p_err,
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
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let shift = p_recomb * inv_n_states;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let fwd_row = &block_fwd[lm * n_states..(lm + 1) * n_states];

                        let (state_sum, bwd_val_sum) = bwd_step_with_post(
                            bits_m,
                            fwd_row,
                            &mut bwd_val[..n_states],
                            &mut cur_p[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            1.0_f32 - p_err,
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
                                n_states,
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

            #[allow(dead_code, clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn run_checkpointed_q16_collapsed<'a>(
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
                cs: &mut CollapsedBlockScratch,
            ) {
                let inv_n_states = 1.0_f32 / (n_states as f32);
                let local_need_last = local_active_end.min(hmm_len - 1);
                let b_first = local_active_start / IMP_COLLAPSED_STRIDE;
                let b_last = local_need_last / IMP_COLLAPSED_STRIDE;

                // 1. Forward checkpoint pass over 0 .. b_last * 32.
                if b_last > 0 {
                    let mut last_sum = 1.0_f32;
                    for b_idx in 0..b_last {
                        let b_start = b_idx * IMP_COLLAPSED_STRIDE;
                        let b_end = b_start + IMP_COLLAPSED_STRIDE;
                        let bits_block = &alleles_match_bits[b_start * n_words..b_end * n_words];
                        let k = build_block_classes(
                            bits_block,
                            n_words,
                            n_states,
                            IMP_COLLAPSED_STRIDE,
                            false,
                            cs,
                        );
                        let mut collapsed_ok = false;
                        if k <= (n_states * 3) / 4 {
                            cs.s_sum.resize(k, 0.0);
                            cs.s_sum[..k].fill(0.0);
                            if b_idx > 0 {
                                for (&c_u16, &f) in
                                    cs.state_class[..n_states].iter().zip(&cur_post[..n_states])
                                {
                                    cs.s_sum[c_u16 as usize] += f;
                                }
                            }
                            cs.p_tbl.resize(k, if b_idx == 0 { 0.0 } else { 1.0 });
                            cs.q_tbl.resize(k, 0.0);
                            cs.p_tbl[..k].fill(if b_idx == 0 { 0.0 } else { 1.0 });
                            cs.q_tbl[..k].fill(0.0);
                            let mut blk_sum = last_sum;
                            collapsed_ok = true;
                            for t in 0..IMP_COLLAPSED_STRIDE {
                                let m = b_start + t;
                                let p_err = err_prob_at(m);
                                let p_no_err = 1.0_f32 - p_err;
                                let bit = 1u32 << t;
                                let mut z_t = 0.0_f32;
                                let mut max_p = 0.0_f32;
                                if b_idx == 0 && t == 0 {
                                    for c in 0..k {
                                        let em = if (cs.class_pats[c] & bit) != 0 {
                                            p_err
                                        } else {
                                            p_no_err
                                        };
                                        cs.p_tbl[c] = 0.0;
                                        cs.q_tbl[c] = em;
                                        z_t += em * cs.m_cnt[c];
                                    }
                                } else {
                                    let p_rec = p_recomb_at(m);
                                    let scale = (1.0_f32 - p_rec) / blk_sum;
                                    let shift = p_rec * inv_n_states;
                                    for c in 0..k {
                                        let em = if (cs.class_pats[c] & bit) != 0 {
                                            p_err
                                        } else {
                                            p_no_err
                                        };
                                        let p_new = em * scale * cs.p_tbl[c];
                                        let q_new = em * scale.mul_add(cs.q_tbl[c], shift);
                                        cs.p_tbl[c] = p_new;
                                        cs.q_tbl[c] = q_new;
                                        max_p = max_p.max(p_new.abs());
                                        z_t += p_new.mul_add(cs.s_sum[c], q_new * cs.m_cnt[c]);
                                    }
                                }
                                if !z_t.is_finite() || z_t <= 0.0 || max_p > 1e15 {
                                    collapsed_ok = false;
                                    break;
                                }
                                blk_sum = z_t;
                            }
                            if collapsed_ok {
                                if b_idx == 0 {
                                    for (&c_u16, dst) in cs.state_class[..n_states]
                                        .iter()
                                        .zip(&mut next_post[..n_states])
                                    {
                                        *dst = cs.q_tbl[c_u16 as usize];
                                    }
                                } else {
                                    for ((&c_u16, &f), dst) in cs.state_class[..n_states]
                                        .iter()
                                        .zip(&cur_post[..n_states])
                                        .zip(&mut next_post[..n_states])
                                    {
                                        let c = c_u16 as usize;
                                        *dst = cs.p_tbl[c].mul_add(f, cs.q_tbl[c]);
                                    }
                                }
                                std::mem::swap(&mut cur_post, &mut next_post);
                                last_sum = blk_sum;
                                chk_rows[b_idx * n_states..(b_idx + 1) * n_states]
                                    .copy_from_slice(&cur_post[..n_states]);
                                chk_sums[b_idx] = last_sum;
                            }
                        }

                        if !collapsed_ok {
                            for m in b_start..b_end {
                                let p_err = err_prob_at(m);
                                let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                                if m == 0 {
                                    last_sum = fwd_row0(
                                        bits_m,
                                        n_states,
                                        p_err,
                                        1.0_f32 - p_err,
                                        &mut cur_post[..n_states],
                                    );
                                } else {
                                    let p_rec = p_recomb_at(m);
                                    let shift = p_rec * inv_n_states;
                                    let scale = (1.0_f32 - p_rec) / last_sum;
                                    last_sum = fwd_row_step(
                                        bits_m,
                                        &cur_post[..n_states],
                                        &mut next_post[..n_states],
                                        n_states,
                                        scale,
                                        shift,
                                        p_err,
                                        1.0_f32 - p_err,
                                        inv_n_states,
                                    );
                                    std::mem::swap(&mut cur_post, &mut next_post);
                                }
                            }
                            chk_rows[b_idx * n_states..(b_idx + 1) * n_states]
                                .copy_from_slice(&cur_post[..n_states]);
                            chk_sums[b_idx] = last_sum;
                        }
                    }
                }

                // 2. Right-flank backward-only pass in <= 32-cluster collapsed chunks.
                bwd_val[..n_states].fill(inv_n_states);
                let mut last_sum = 1.0_f32;
                let mut rf_end = hmm_len;
                let rf_start_all = local_need_last + 1;
                while rf_end > rf_start_all {
                    let rf_start = rf_end.saturating_sub(IMP_COLLAPSED_STRIDE).max(rf_start_all);
                    let chunk_len = rf_end - rf_start;
                    let mut chunk_ok = false;
                    if chunk_len >= 4 {
                        let bits_block =
                            &alleles_match_bits[rf_start * n_words..rf_end * n_words];
                        let k = build_block_classes(
                            bits_block,
                            n_words,
                            n_states,
                            chunk_len,
                            false,
                            cs,
                        );
                        if k <= (n_states * 3) / 4 {
                            cs.w_sum.resize(k, 0.0);
                            cs.w_sum[..k].fill(0.0);
                            for (&c_u16, &b) in
                                cs.state_class[..n_states].iter().zip(&bwd_val[..n_states])
                            {
                                cs.w_sum[c_u16 as usize] += b;
                            }
                            cs.r_work.resize(k, 1.0);
                            cs.t_work.resize(k, 0.0);
                            cs.r_work[..k].fill(1.0);
                            cs.t_work[..k].fill(0.0);
                            let mut blk_bwd_sum = last_sum;
                            chunk_ok = true;
                            for t in (0..chunk_len).rev() {
                                let m = rf_start + t;
                                let p_rec = if m + 1 < hmm_len {
                                    p_recomb_at(m + 1)
                                } else {
                                    0.0_f32
                                };
                                let p_err = err_prob_at(m);
                                let p_no_err = 1.0_f32 - p_err;
                                let scale = (1.0_f32 - p_rec) / blk_bwd_sum;
                                let shift = p_rec * inv_n_states;
                                let bit = 1u32 << t;
                                let mut b_sum = 0.0_f32;
                                let mut max_r = 0.0_f32;
                                for c in 0..k {
                                    let em = if (cs.class_pats[c] & bit) != 0 {
                                        p_err
                                    } else {
                                        p_no_err
                                    };
                                    let r_new = em * scale * cs.r_work[c];
                                    let t_new = em * scale.mul_add(cs.t_work[c], shift);
                                    cs.r_work[c] = r_new;
                                    cs.t_work[c] = t_new;
                                    max_r = max_r.max(r_new.abs());
                                    b_sum += r_new.mul_add(cs.w_sum[c], t_new * cs.m_cnt[c]);
                                }
                                if !b_sum.is_finite() || b_sum <= 0.0 || max_r > 1e15 {
                                    chunk_ok = false;
                                    break;
                                }
                                blk_bwd_sum = b_sum;
                            }
                            if chunk_ok {
                                for (&c_u16, b) in cs.state_class[..n_states]
                                    .iter()
                                    .zip(&mut bwd_val[..n_states])
                                {
                                    let c = c_u16 as usize;
                                    *b = cs.r_work[c].mul_add(*b, cs.t_work[c]);
                                }
                                last_sum = blk_bwd_sum;
                            }
                        }
                    }
                    if !chunk_ok {
                        for m in (rf_start..rf_end).rev() {
                            let p_rec = if m + 1 < hmm_len {
                                p_recomb_at(m + 1)
                            } else {
                                0.0_f32
                            };
                            let p_err = err_prob_at(m);
                            let scale = (1.0_f32 - p_rec) / last_sum;
                            let shift = p_rec * inv_n_states;
                            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                            last_sum = bwd_step_only(
                                bits_m,
                                &mut bwd_val[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                            );
                        }
                    }
                    rf_end = rf_start;
                }

                // 3. Block-by-block backward pass + exact pattern-collapsed DP / uncollapsed fallback.
                let initial_cut = if max_state_probs.is_some() {
                    PRIMARY_COMPACT_THRESHOLD
                } else {
                    threshold
                };
                let mut cur_p = cur_post;
                let mut next_p = next_post;

                for b_idx in (b_first..=b_last).rev() {
                    let b_start = b_idx * IMP_COLLAPSED_STRIDE;
                    let b_end = ((b_idx + 1) * IMP_COLLAPSED_STRIDE).min(local_need_last + 1);
                    let block_len = b_end - b_start;
                    let m_lo = b_start.max(local_active_start);

                    let mut block_ok = false;
                    if block_len >= 4 {
                        let bits_block = &alleles_match_bits[b_start * n_words..b_end * n_words];
                        let k = build_block_classes(
                            bits_block,
                            n_words,
                            n_states,
                            block_len,
                            true,
                            cs,
                        );
                        if k <= (n_states * 3) / 4 {
                            let need_n_sum = b_idx < b_last
                                && (b_end - 1) < local_active_end
                                && b_end < hmm_len;
                            cs.s_sum.resize(k, 0.0);
                            cs.w_sum.resize(k, 0.0);
                            cs.x_sum.resize(k, 0.0);
                            cs.s_sum[..k].fill(0.0);
                            cs.w_sum[..k].fill(0.0);
                            cs.x_sum[..k].fill(0.0);
                            if need_n_sum {
                                cs.n_sum.resize(k, 0.0);
                                cs.n_sum[..k].fill(0.0);
                            }

                            if b_idx == 0 {
                                if need_n_sum {
                                    for ((&c_u16, &b_val), &n_val) in cs.state_class[..n_states]
                                        .iter()
                                        .zip(&bwd_val[..n_states])
                                        .zip(&next_p[..n_states])
                                    {
                                        let c = c_u16 as usize;
                                        cs.w_sum[c] += b_val;
                                        cs.n_sum[c] += n_val;
                                    }
                                } else {
                                    for (&c_u16, &b_val) in
                                        cs.state_class[..n_states].iter().zip(&bwd_val[..n_states])
                                    {
                                        cs.w_sum[c_u16 as usize] += b_val;
                                    }
                                }
                            } else {
                                let f_in = &chk_rows[(b_idx - 1) * n_states..b_idx * n_states];
                                if need_n_sum {
                                    for (((&c_u16, &f_val), &b_val), &n_val) in
                                        cs.state_class[..n_states]
                                            .iter()
                                            .zip(f_in)
                                            .zip(&bwd_val[..n_states])
                                            .zip(&next_p[..n_states])
                                    {
                                        let c = c_u16 as usize;
                                        cs.s_sum[c] += f_val;
                                        cs.w_sum[c] += b_val;
                                        cs.x_sum[c] += f_val * b_val;
                                        cs.n_sum[c] += n_val;
                                    }
                                } else {
                                    for ((&c_u16, &f_val), &b_val) in cs.state_class[..n_states]
                                        .iter()
                                        .zip(f_in)
                                        .zip(&bwd_val[..n_states])
                                    {
                                        let c = c_u16 as usize;
                                        cs.s_sum[c] += f_val;
                                        cs.w_sum[c] += b_val;
                                        cs.x_sum[c] += f_val * b_val;
                                    }
                                }
                            }

                            let table_len = block_len * k;
                            cs.p_tbl.resize(table_len, 0.0);
                            cs.q_tbl.resize(table_len, 0.0);
                            cs.r_raw_tbl.resize(table_len, 0.0);
                            cs.t_raw_tbl.resize(table_len, 0.0);
                            cs.gamma_tbl.resize(table_len, 0.0);

                            // Collapsed forward over 0..block_len
                            let mut fwd_sum = if b_idx == 0 { 1.0_f32 } else { chk_sums[b_idx - 1] };
                            let mut fwd_ok = true;
                            for t in 0..block_len {
                                let m = b_start + t;
                                let p_err = err_prob_at(m);
                                let p_no_err = 1.0_f32 - p_err;
                                let bit = 1u32 << t;
                                let off_t = t * k;
                                let mut z_t = 0.0_f32;
                                let mut max_p = 0.0_f32;
                                if b_idx == 0 && t == 0 {
                                    for c in 0..k {
                                        let em = if (cs.class_pats[c] & bit) != 0 {
                                            p_err
                                        } else {
                                            p_no_err
                                        };
                                        cs.p_tbl[c] = 0.0;
                                        cs.q_tbl[c] = em;
                                        z_t += em * cs.m_cnt[c];
                                    }
                                } else {
                                    let p_rec = p_recomb_at(m);
                                    let scale = (1.0_f32 - p_rec) / fwd_sum;
                                    let shift = p_rec * inv_n_states;
                                    for c in 0..k {
                                        let em = if (cs.class_pats[c] & bit) != 0 {
                                            p_err
                                        } else {
                                            p_no_err
                                        };
                                        let (p_prev, q_prev) = if t == 0 {
                                            (1.0_f32, 0.0_f32)
                                        } else {
                                            let off_prev = (t - 1) * k;
                                            (cs.p_tbl[off_prev + c], cs.q_tbl[off_prev + c])
                                        };
                                        let p_new = em * scale * p_prev;
                                        let q_new = em * scale.mul_add(q_prev, shift);
                                        cs.p_tbl[off_t + c] = p_new;
                                        cs.q_tbl[off_t + c] = q_new;
                                        max_p = max_p.max(p_new.abs());
                                        z_t += p_new.mul_add(cs.s_sum[c], q_new * cs.m_cnt[c]);
                                    }
                                }
                                if !z_t.is_finite() || z_t <= 0.0 || max_p > 1e15 {
                                    fwd_ok = false;
                                    break;
                                }
                                fwd_sum = z_t;
                            }

                            // Collapsed backward over (0..block_len).rev()
                            let mut blk_last_sum = last_sum;
                            if fwd_ok {
                                cs.r_work.resize(k, 1.0);
                                cs.t_work.resize(k, 0.0);
                                cs.r_work[..k].fill(1.0);
                                cs.t_work[..k].fill(0.0);
                                block_ok = true;
                                for t in (0..block_len).rev() {
                                    let m = b_start + t;
                                    let p_rec = if m + 1 < hmm_len {
                                        p_recomb_at(m + 1)
                                    } else {
                                        0.0_f32
                                    };
                                    let p_err = err_prob_at(m);
                                    let p_no_err = 1.0_f32 - p_err;
                                    let scale = (1.0_f32 - p_rec) / blk_last_sum;
                                    let shift = p_rec * inv_n_states;
                                    let bit = 1u32 << t;
                                    let off_t = t * k;
                                    let mut st_sum = 0.0_f32;
                                    let mut bwd_sum = 0.0_f32;
                                    let mut max_r = 0.0_f32;
                                    for c in 0..k {
                                        let em = if (cs.class_pats[c] & bit) != 0 {
                                            p_err
                                        } else {
                                            p_no_err
                                        };
                                        let r_raw = scale * cs.r_work[c];
                                        let t_raw = scale.mul_add(cs.t_work[c], shift);
                                        cs.r_raw_tbl[off_t + c] = r_raw;
                                        cs.t_raw_tbl[off_t + c] = t_raw;
                                        let p_tc = cs.p_tbl[off_t + c];
                                        let q_tc = cs.q_tbl[off_t + c];
                                        let class_post_sum = p_tc * r_raw * cs.x_sum[c]
                                            + p_tc * t_raw * cs.s_sum[c]
                                            + q_tc * r_raw * cs.w_sum[c]
                                            + q_tc * t_raw * cs.m_cnt[c];
                                        cs.gamma_tbl[off_t + c] = class_post_sum;
                                        st_sum += class_post_sum;

                                        let r_after = em * r_raw;
                                        let t_after = em * t_raw;
                                        cs.r_work[c] = r_after;
                                        cs.t_work[c] = t_after;
                                        max_r = max_r.max(r_after.abs());
                                        bwd_sum += r_after.mul_add(cs.w_sum[c], t_after * cs.m_cnt[c]);
                                    }
                                    if !st_sum.is_finite()
                                        || st_sum <= 0.0
                                        || !bwd_sum.is_finite()
                                        || bwd_sum <= 0.0
                                        || max_r > 1e15
                                    {
                                        block_ok = false;
                                        break;
                                    }
                                    let inv_ss = 1.0_f32 / st_sum;
                                    cs.inv_state_sums[t] = inv_ss;
                                    cs.state_sum_pos[t] = true;
                                    for g in &mut cs.gamma_tbl[off_t..off_t + k] {
                                        *g *= inv_ss;
                                    }
                                    blk_last_sum = bwd_sum;
                                }
                            }

                            if block_ok {
                                cs.r_end.resize(k, 0.0);
                                cs.t_end.resize(k, 0.0);
                                cs.r_end[..k].copy_from_slice(&cs.r_work[..k]);
                                cs.t_end[..k].copy_from_slice(&cs.t_work[..k]);

                                let f_in: Option<&[f32]> = if b_idx == 0 {
                                    None
                                } else {
                                    Some(&chk_rows[(b_idx - 1) * n_states..b_idx * n_states])
                                };

                                for m in (m_lo..b_end).rev() {
                                    if m >= local_active_end {
                                        continue;
                                    }
                                    let t = m - b_start;
                                    let off_t = t * k;
                                    let same_p1 = m + 1 == hmm_len;
                                    let is_block_exit = t + 1 == block_len;
                                    let inv_ss_t = cs.inv_state_sums[t];

                                    cs.tmp_cands.clear();
                                    for c in 0..k {
                                        let skip = if same_p1 {
                                            cs.gamma_tbl[off_t + c] <= initial_cut
                                        } else if is_block_exit {
                                            cs.gamma_tbl[off_t + c] <= initial_cut
                                                && cs.n_sum[c] <= initial_cut
                                        } else {
                                            cs.gamma_tbl[off_t + c] <= initial_cut
                                                && cs.gamma_tbl[off_t + k + c] <= initial_cut
                                        };
                                        if skip {
                                            continue;
                                        }
                                        let p_t = cs.p_tbl[off_t + c];
                                        let q_t = cs.q_tbl[off_t + c];
                                        let r_t = cs.r_raw_tbl[off_t + c];
                                        let t_t = cs.t_raw_tbl[off_t + c];
                                        let (p_n, q_n, r_n, t_n, inv_ss_n) =
                                            if !same_p1 && !is_block_exit {
                                                let off_n = off_t + k;
                                                (
                                                    cs.p_tbl[off_n + c],
                                                    cs.q_tbl[off_n + c],
                                                    cs.r_raw_tbl[off_n + c],
                                                    cs.t_raw_tbl[off_n + c],
                                                    cs.inv_state_sums[t + 1],
                                                )
                                            } else {
                                                (0.0, 0.0, 0.0, 0.0, 0.0)
                                            };

                                        let c0 = cs.class_off[c] as usize;
                                        let c1 = cs.class_off[c + 1] as usize;
                                        for &j_u32 in &cs.class_members[c0..c1] {
                                            let j = j_u32 as usize;
                                            let fj = f_in.map_or(0.0_f32, |fr| fr[j]);
                                            let bj = bwd_val[j];
                                            let p_cur =
                                                p_t.mul_add(fj, q_t) * r_t.mul_add(bj, t_t) * inv_ss_t;
                                            let p_nxt = if same_p1 {
                                                p_cur
                                            } else if is_block_exit {
                                                next_p[j]
                                            } else {
                                                p_n.mul_add(fj, q_n)
                                                    * r_n.mul_add(bj, t_n)
                                                    * inv_ss_n
                                            };
                                            let s = p_cur.max(p_nxt);
                                            if s > initial_cut {
                                                cs.tmp_cands.push((j_u32, s, p_cur, p_nxt));
                                            }
                                        }
                                    }

                                    let start_idx = rev_cand_q16.len() as u32;
                                    if !cs.tmp_cands.is_empty() {
                                        if let Some(cap) = max_state_probs {
                                            let cap = cap.max(1);
                                            if cs.tmp_cands.len() > cap {
                                                cs.tmp_cands.select_nth_unstable_by(cap - 1, |a, b| {
                                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                                });
                                                cs.tmp_cands.truncate(cap);
                                            }
                                        }
                                        cs.tmp_cands.sort_unstable_by_key(|x| x.0);
                                        cluster_spans[m - local_active_start] =
                                            (start_idx, cs.tmp_cands.len() as u32);
                                        rev_cand_q16.reserve(cs.tmp_cands.len());
                                        for &(j_u32, _, p_cur, p_nxt) in &cs.tmp_cands {
                                            rev_cand_q16.push((
                                                j_u32,
                                                encode_q16(p_cur),
                                                encode_q16(p_nxt),
                                            ));
                                        }
                                    } else {
                                        for j in 0..n_states {
                                            let c = cs.state_class[j] as usize;
                                            let fj = f_in.map_or(0.0_f32, |fr| fr[j]);
                                            let bj = bwd_val[j];
                                            cur_p[j] = cs.p_tbl[off_t + c].mul_add(fj, cs.q_tbl[off_t + c])
                                                * cs.r_raw_tbl[off_t + c].mul_add(bj, cs.t_raw_tbl[off_t + c])
                                                * inv_ss_t;
                                        }
                                        let p1_row: &[f32] = if same_p1 {
                                            &cur_p[..n_states]
                                        } else if is_block_exit {
                                            &next_p[..n_states]
                                        } else {
                                            let off_n = off_t + k;
                                            let inv_ss_n = cs.inv_state_sums[t + 1];
                                            cs.tmp_p1_row.resize(n_states, 0.0);
                                            for j in 0..n_states {
                                                let c = cs.state_class[j] as usize;
                                                let fj = f_in.map_or(0.0_f32, |fr| fr[j]);
                                                let bj = bwd_val[j];
                                                cs.tmp_p1_row[j] =
                                                    cs.p_tbl[off_n + c].mul_add(fj, cs.q_tbl[off_n + c])
                                                        * cs.r_raw_tbl[off_n + c]
                                                            .mul_add(bj, cs.t_raw_tbl[off_n + c])
                                                        * inv_ss_n;
                                            }
                                            &cs.tmp_p1_row[..n_states]
                                        };
                                        csr_candidates.clear();
                                        select_compact_candidates(
                                            &cur_p[..n_states],
                                            p1_row,
                                            threshold,
                                            max_state_probs,
                                            csr_candidates,
                                        );
                                        cluster_spans[m - local_active_start] =
                                            (start_idx, csr_candidates.len() as u32);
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
                                }

                                if b_idx > b_first {
                                    // Materialize next_p = posterior at t=0 BEFORE updating bwd_val.
                                    let inv_ss_0 = cs.inv_state_sums[0];
                                    if let Some(fr) = f_in {
                                        for j in 0..n_states {
                                            let c = cs.state_class[j] as usize;
                                            let fj = fr[j];
                                            let bj = bwd_val[j];
                                            next_p[j] = cs.p_tbl[c].mul_add(fj, cs.q_tbl[c])
                                                * cs.r_raw_tbl[c].mul_add(bj, cs.t_raw_tbl[c])
                                                * inv_ss_0;
                                            bwd_val[j] = cs.r_end[c].mul_add(bj, cs.t_end[c]);
                                        }
                                    } else {
                                        for j in 0..n_states {
                                            let c = cs.state_class[j] as usize;
                                            let bj = bwd_val[j];
                                            next_p[j] = cs.q_tbl[c]
                                                * cs.r_raw_tbl[c].mul_add(bj, cs.t_raw_tbl[c])
                                                * inv_ss_0;
                                            bwd_val[j] = cs.r_end[c].mul_add(bj, cs.t_end[c]);
                                        }
                                    }
                                    last_sum = blk_last_sum;
                                }
                            }
                        }
                    }

                    if !block_ok {
                        let mut fwd_last_sum = if b_idx == 0 {
                            let p_err = err_prob_at(0);
                            fwd_row0(
                                &alleles_match_bits[..n_words],
                                n_states,
                                p_err,
                                1.0_f32 - p_err,
                                &mut block_fwd[..n_states],
                            )
                        } else {
                            let chk_idx = b_idx - 1;
                            let p_recomb = p_recomb_at(b_start);
                            let p_err = err_prob_at(b_start);
                            let shift = p_recomb * inv_n_states;
                            let scale = (1.0_f32 - p_recomb) / chk_sums[chk_idx];
                            let bits_m =
                                &alleles_match_bits[b_start * n_words..(b_start + 1) * n_words];
                            fwd_row_step(
                                bits_m,
                                &chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states],
                                &mut block_fwd[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                                inv_n_states,
                            )
                        };

                        for m in (b_start + 1)..b_end {
                            let lm = m - b_start;
                            let p_recomb = p_recomb_at(m);
                            let p_err = err_prob_at(m);
                            let shift = p_recomb * inv_n_states;
                            let scale = (1.0_f32 - p_recomb) / fwd_last_sum;
                            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                            let (prev_slice, cur_slice) = block_fwd.split_at_mut(lm * n_states);
                            fwd_last_sum = fwd_row_step(
                                bits_m,
                                &prev_slice[(lm - 1) * n_states..lm * n_states],
                                &mut cur_slice[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                                inv_n_states,
                            );
                        }

                        for m in (m_lo..b_end).rev() {
                            let lm = m - b_start;
                            let p_recomb = if m + 1 < hmm_len {
                                p_recomb_at(m + 1)
                            } else {
                                0.0_f32
                            };
                            let p_err = err_prob_at(m);
                            let scale = (1.0_f32 - p_recomb) / last_sum;
                            let shift = p_recomb * inv_n_states;
                            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                            let fwd_row = &block_fwd[lm * n_states..(lm + 1) * n_states];

                            let (state_sum, bwd_val_sum) = bwd_step_with_post(
                                bits_m,
                                fwd_row,
                                &mut bwd_val[..n_states],
                                &mut cur_p[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                            );
                            last_sum = if bwd_val_sum > 0.0 {
                                bwd_val_sum
                            } else {
                                1.0
                            };

                            let is_active = m < local_active_end;
                            let same_p1 = m + 1 == hmm_len;
                            csr_candidates.clear();
                            if state_sum > 0.0 {
                                let inv_state_sum = 1.0_f32 / state_sum;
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
                        staging.into_bucket_bricks(block_haps, active_len, n_ref_haps)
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
                        ImpLSBaum::run_hap_checkpointed_q16(
                            imp_data,
                            ibs_haps,
                            h,
                            0..n_clusters,
                            active_clusters.clone(),
                            scratch,
                        );
                        scratch.rev_cand_q16.len()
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
            portable::set_fwd_values(
                n_clusters,
                n_states,
                n_words,
                &|m| err_probs[m],
                &|m| p_recombs[m],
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
                for j in 0..n_states {
                    let base_hap = ((j * 97 + 11) % n_ref_haps) as u32;
                    ref_states.comp_hap_hap[j].clear();
                    ref_states.comp_hap_end[j].clear();
                    let switch_c = ((j * 17) % (n_clusters - 20)) + 10;
                    let alt_h = ((j * 131 + 29) % n_ref_haps) as u32;
                    ref_states.comp_hap_hap[j].push(base_hap);
                    ref_states.comp_hap_end[j].push(switch_c);
                    ref_states.comp_hap_hap[j].push(alt_h);
                    ref_states.comp_hap_end[j].push(n_clusters);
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

                    let mut fwd_wide = vec![0.0_f32; hmm_len * n_states];
                    let mut bwd_wide = vec![1.0_f32 / (n_states as f32); n_states];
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

                    type ChkRunner<'a> = dyn FnMut(
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                        &mut [f32],
                        &mut Vec<(u32, f32)>,
                        &mut Vec<(u32, u16, u16)>,
                        &mut [(u32, u32)],
                    ) + 'a;
                    for max_sp in [None, Some(4usize)] {
                        let mut verify_impl = |fwd_ref: &[f32], run_chk: &mut ChkRunner<'_>| {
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
                                fwd_ref,
                                max_sp,
                                &mut ref_cands,
                            );
                            let ref_bricks = ref_staging.into_bucket_bricks(
                                1,
                                active_clusters.len(),
                                n_ref_haps,
                            );

                            let b_last = local_active_end.min(hmm_len - 1) / IMP_CHK_STRIDE;
                            let mut chk_rows = vec![0.0_f32; b_last * n_states];
                            let mut chk_sums = vec![0.0_f32; b_last];
                            let mut block_fwd = vec![0.0_f32; IMP_CHK_STRIDE * n_states];
                            let mut cur_post = vec![0.0_f32; n_states];
                            let mut next_post = vec![0.0_f32; n_states];
                            let mut bwd_val = vec![0.0_f32; n_states];
                            let mut csr_cands = Vec::new();
                            let mut rev_cand_q16 = Vec::new();
                            let mut cluster_spans = vec![(0u32, 0u32); active_clusters.len()];

                            run_chk(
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
                            );
                            assert_eq!(chk_bricks, ref_bricks);

                            if hmm_range == (0..n_clusters) && active_clusters == (0..n_clusters) {
                                let ref_csr = CsrStateProbs::from_imp_states_and_baum(
                                    0,
                                    n_clusters,
                                    n_states,
                                    n_ref_haps,
                                    &mut ref_states,
                                    fwd_ref,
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
                        };

                        let threshold = CsrStateProbs::threshold(n_states);
                        verify_impl(
                            &fwd_full,
                            &mut |cr, cs, bf, cp, np, bv, cc, rc, sp| {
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
                                    cr,
                                    cs,
                                    bf,
                                    cp,
                                    np,
                                    bv,
                                    cc,
                                    rc,
                                    sp,
                                );
                            },
                        );
                        verify_impl(
                            &fwd_wide,
                            &mut |cr, cs, bf, cp, np, bv, cc, rc, sp| {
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
                                    cr,
                                    cs,
                                    bf,
                                    cp,
                                    np,
                                    bv,
                                    cc,
                                    rc,
                                    sp,
                                );
                            },
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn collapsed_imp_matches_uncollapsed_within_1_q16_ulp() {
        let n_clusters = 145usize;
        let err_prob_at = |m: usize| 0.001_f32 + ((m % 5) as f32) * 0.0005_f32;
        let p_recomb_at = |m: usize| 0.012_f32 + ((m % 7) as f32) * 0.003_f32;

        for &n_states in &[1usize, 7, 53, 96, 400] {
            let n_words = n_states.div_ceil(64);
            // Structured haplotypes so blocks naturally have few equivalence classes (<= 8 classes)
            // plus one high-diversity middle block (32..64) that triggers uncollapsed fallback.
            let mut alleles_match = vec![0u8; n_clusters * n_states];
            for m in 0..n_clusters {
                for j in 0..n_states {
                    let v = if (32..64).contains(&m) {
                        u8::from(((m * 37 + j * 13 + 7) % 5) != 0)
                    } else if (64..96).contains(&m) {
                        1 // all-match block (K = 1)
                    } else {
                        let grp = j % 6;
                        u8::from(!((grp == 1 && m % 11 == 3) || (grp == 4 && m % 17 == 5)))
                    };
                    alleles_match[m * n_states + j] = v;
                }
            }
            let match_bits = pack_match_bits(n_clusters, n_states, &alleles_match);
            let n_ref_haps = 4096usize;
            let mut ref_states = ImpStates::new(n_states);
            for j in 0..n_states {
                let base_hap = ((j * 97 + 11) % n_ref_haps) as u32;
                ref_states.comp_hap_hap[j].clear();
                ref_states.comp_hap_end[j].clear();
                let switch_c = ((j * 17) % (n_clusters - 20)) + 10;
                let alt_h = ((j * 131 + 29) % n_ref_haps) as u32;
                ref_states.comp_hap_hap[j].push(base_hap);
                ref_states.comp_hap_end[j].push(switch_c);
                ref_states.comp_hap_hap[j].push(alt_h);
                ref_states.comp_hap_end[j].push(n_clusters);
            }

            for (hmm_range, active_clusters) in [
                (10usize..135usize, 20usize..110usize),
                (15usize..145usize, 90usize..145usize),
                (0usize..n_clusters, 0usize..n_clusters),
            ] {
                let hmm_start = hmm_range.start;
                let hmm_len = hmm_range.len();
                let local_active_start = active_clusters.start - hmm_start;
                let local_active_end = active_clusters.end - hmm_start;
                let local_need_last = local_active_end.min(hmm_len - 1);
                let hmm_bits = &match_bits[hmm_start * n_words..hmm_range.end * n_words];
                let threshold = CsrStateProbs::threshold(n_states);

                for max_sp in [None, Some(4usize)] {
                    // Uncollapsed reference
                    let b_last_ref = local_need_last / IMP_CHK_STRIDE;
                    let mut cr_ref = vec![0.0_f32; b_last_ref * n_states];
                    let mut cs_ref = vec![0.0_f32; b_last_ref];
                    let mut bf_ref = vec![0.0_f32; IMP_CHK_STRIDE * n_states];
                    let mut cp_ref = vec![0.0_f32; n_states];
                    let mut np_ref = vec![0.0_f32; n_states];
                    let mut bv_ref = vec![0.0_f32; n_states];
                    let mut cc_ref = Vec::new();
                    let mut rc_ref = Vec::new();
                    let mut sp_ref = vec![(0u32, 0u32); active_clusters.len()];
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
                        &mut cr_ref,
                        &mut cs_ref,
                        &mut bf_ref,
                        &mut cp_ref,
                        &mut np_ref,
                        &mut bv_ref,
                        &mut cc_ref,
                        &mut rc_ref,
                        &mut sp_ref,
                    );

                    // Collapsed version
                    let b_last_col = local_need_last / IMP_COLLAPSED_STRIDE;
                    let mut cr_col = vec![0.0_f32; b_last_col * n_states];
                    let mut cs_col = vec![0.0_f32; b_last_col];
                    let mut bf_col = vec![0.0_f32; IMP_COLLAPSED_STRIDE * n_states];
                    let mut cp_col = vec![0.0_f32; n_states];
                    let mut np_col = vec![0.0_f32; n_states];
                    let mut bv_col = vec![0.0_f32; n_states];
                    let mut cc_col = Vec::new();
                    let mut rc_col = Vec::new();
                    let mut sp_col = vec![(0u32, 0u32); active_clusters.len()];
                    let mut collapsed = CollapsedBlockScratch::new(n_states);
                    run_checkpointed_q16_collapsed_raw_bits(
                        hmm_len,
                        n_states,
                        local_active_start,
                        local_active_end,
                        max_sp,
                        threshold,
                        |lm| err_prob_at(hmm_start + lm),
                        |lm| p_recomb_at(hmm_start + lm),
                        hmm_bits,
                        &mut cr_col,
                        &mut cs_col,
                        &mut bf_col,
                        &mut cp_col,
                        &mut np_col,
                        &mut bv_col,
                        &mut cc_col,
                        &mut rc_col,
                        &mut sp_col,
                        &mut collapsed,
                    );

                    // Compare cluster-by-cluster selected state sets & Q16 probabilities
                    assert_eq!(sp_col.len(), sp_ref.len());
                    let inv_q16 = 1.0_f32 / 65535.0_f32;
                    for (c_off, (&(s0_c, cnt_c), &(s0_r, cnt_r))) in
                        sp_col.iter().zip(sp_ref.iter()).enumerate()
                    {
                        let slice_c = &rc_col[s0_c as usize..(s0_c + cnt_c) as usize];
                        let slice_r = &rc_ref[s0_r as usize..(s0_r + cnt_r) as usize];
                        let mut ic = 0usize;
                        let mut ir = 0usize;
                        while ic < slice_c.len() || ir < slice_r.len() {
                            let jc = slice_c.get(ic).map_or(u32::MAX, |x| x.0);
                            let jr = slice_r.get(ir).map_or(u32::MAX, |x| x.0);
                            if jc == jr {
                                let (_, q1_c, q2_c) = slice_c[ic];
                                let (_, q1_r, q2_r) = slice_r[ir];
                                let d1 = ((q1_c as i32 - q1_r as i32).abs() as f32) * inv_q16;
                                let d2 = ((q2_c as i32 - q2_r as i32).abs() as f32) * inv_q16;
                                assert!(
                                    d1 <= 2e-5 && d2 <= 2e-5,
                                    "n={n_states} c_off={c_off} j={jc} q1=({q1_c},{q1_r}) q2=({q2_c},{q2_r})"
                                );
                                ic += 1;
                                ir += 1;
                            } else if jc < jr {
                                let (_, q1_c, q2_c) = slice_c[ic];
                                assert!(
                                    (q1_c as f32 * inv_q16) <= threshold + 2e-5
                                        && (q2_c as f32 * inv_q16) <= threshold + 2e-5,
                                    "extra state {jc} above threshold: ({q1_c}, {q2_c})"
                                );
                                ic += 1;
                            } else {
                                let (_, q1_r, q2_r) = slice_r[ir];
                                assert!(
                                    (q1_r as f32 * inv_q16) <= threshold + 2e-5
                                        && (q2_r as f32 * inv_q16) <= threshold + 2e-5,
                                    "missing state {jr} above threshold: ({q1_r}, {q2_r})"
                                );
                                ir += 1;
                            }
                        }
                    }
                }
            }
        }
    }
}
