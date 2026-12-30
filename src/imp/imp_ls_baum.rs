//! Li & Stephens forward-backward HMM (`ImpLSBaum`) and parallel driver (`ImpLS`),
//! matching `beagle5/imp/ImpLSBaum.java` and `beagle5/imp/ImpLS.java`,
//! with unified multi-ISA hardware SIMD (`x86_64` AVX-512 + AVX2+FMA, `aarch64` NEON,
//! and portable `wide::f32x8`).

use crate::core::{Config, profiler};
use crate::core::simd::{dispatch_f32_simd, has_avx512, instantiate_f32_simd};
use crate::imp::imp_data::ImpData;
use crate::imp::imp_ibs::ImpIbs;
use crate::imp::imp_states::{CachedHapMosaic, ImpStates};
use crate::imp::pbwt_ibs::{PbwtBatchScratch, PbwtTargView};
use crate::imp::state_probs::{
    BlockStateStaging, BucketBrick, CsrStateProbs, PRIMARY_COMPACT_THRESHOLD, WindowStateProbs,
    encode_q16, select_compact_candidates, select_top_k_slots,
};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

const IMP_CHK_STRIDE: usize = 64;
const DIRECT_FWD_MAX_FLOATS: usize = 262_144;

#[derive(Clone, Copy)]
enum ErrSchedule<'a> {
    Const(f32),
    Slice(&'a [f32]),
    Scaled {
        base: f32,
        imp_data: &'a ImpData<'a>,
        hmm_start: usize,
    },
}

impl ErrSchedule<'_> {
    #[inline(always)]
    fn at(&self, lm: usize) -> f32 {
        match *self {
            Self::Const(e) => e,
            Self::Slice(s) => s[lm],
            Self::Scaled {
                base,
                imp_data,
                hmm_start,
            } => {
                let c = hmm_start + lm;
                let clen = (imp_data.targ_cluster_end(c) - imp_data.targ_cluster_start(c)) as f32;
                (base * clen).min(0.5_f32)
            }
        }
    }
}

#[inline(always)]
fn bit_at(bits: &[u64], j: usize) -> u64 {
    (bits[j >> 6] >> (j & 63)) & 1
}

/// Reusable per-thread scratch buffers for `ImpLSBaum` (zero inner-loop heap allocations).
pub struct ImpWorkerScratch {
    states: ImpStates,
    alleles_match_bits: Vec<u64>,
    bwd_val: Vec<f32>,
    chk_rows: Vec<f32>,
    chk_sums: Vec<f32>,
    block_fwd: Vec<f32>,
    last_chk_block_fwd: Vec<f32>,
    cur_post: Vec<f32>,
    next_post: Vec<f32>,
    csr_candidates: Vec<(u32, f32)>,
    rev_cand_q16: Vec<(u32, u16, u16)>,
    cluster_spans: Vec<(u32, u32)>,
    err_ring_bits: Vec<u64>,
    state_weights: Vec<f32>,
    prior_match_counts: Vec<u32>,
    any_flanked: Vec<u64>,
    any_flanked_match: Vec<u64>,
    single_targ_bits: Vec<u64>,
    single_targ_multi_mask: Vec<u64>,
    single_targ_alleles: Vec<u8>,
}

impl ImpWorkerScratch {
    /// Preallocates L2-sized checkpoint/block buffers for `(n_clusters, max_states)`.
    pub fn new(n_clusters: usize, max_states: usize) -> Self {
        let chk_blocks = n_clusters.div_ceil(IMP_CHK_STRIDE);
        let bit_cap = n_clusters.saturating_mul(max_states.div_ceil(64));
        Self {
            states: ImpStates::new(max_states),
            alleles_match_bits: Vec::with_capacity(bit_cap),
            bwd_val: Vec::with_capacity(max_states),
            chk_rows: Vec::with_capacity(chk_blocks.saturating_mul(max_states)),
            chk_sums: Vec::with_capacity(chk_blocks),
            block_fwd: Vec::with_capacity(IMP_CHK_STRIDE.saturating_mul(max_states)),
            last_chk_block_fwd: Vec::new(),
            cur_post: Vec::with_capacity(max_states),
            next_post: Vec::with_capacity(max_states),
            csr_candidates: Vec::with_capacity(max_states.min(128)),
            rev_cand_q16: Vec::with_capacity(n_clusters.saturating_mul(16)),
            cluster_spans: Vec::with_capacity(n_clusters),
            err_ring_bits: Vec::with_capacity((2 * AUTO_ERR_FLANK + 1) * max_states.div_ceil(64)),
            state_weights: Vec::with_capacity(max_states),
            prior_match_counts: Vec::with_capacity(max_states),
            any_flanked: Vec::new(),
            any_flanked_match: Vec::new(),
            single_targ_bits: Vec::new(),
            single_targ_multi_mask: Vec::new(),
            single_targ_alleles: Vec::new(),
        }
    }
}

const PRIOR_MATCH_TAU: f64 = 0.5;
const PRIOR_Z_CLAMP: f64 = 3.0;

#[inline]
fn accumulate_mismatch_bits_row(
    row: &[u64],
    n_words: usize,
    tail_mask: u64,
    mismatch_counts: &mut [u32],
) {
    for (w_idx, &raw_word) in row.iter().enumerate().take(n_words) {
        let mask = if w_idx + 1 == n_words {
            tail_mask
        } else {
            !0u64
        };
        let mut mm = (!raw_word) & mask;
        let base = w_idx * 64;
        while mm != 0 {
            let lane = mm.trailing_zeros() as usize;
            mismatch_counts[base + lane] += 1;
            mm &= mm - 1;
        }
    }
}

fn apply_mixed_ref_male_multiplicity(
    imp_data: &ImpData<'_>,
    states: &mut crate::imp::ImpStates,
    n_states: usize,
    weights: &mut [f32],
) {
    let ref_gt = imp_data.ref_gt();
    if ref_gt.is_compacted() || !ref_gt.has_haploid_skip_mask(false) {
        return;
    }
    let Some(c_hap) = (0..imp_data.n_clusters()).find(|&c| imp_data.is_cluster_haploid(c)) else {
        return;
    };
    let ref_m = imp_data.ref_cluster_start(c_hap);
    let is_fa = imp_data.is_ref_marker_female_absent(ref_m);
    let ref_samples = ref_gt.samples();
    let n_ref_samples = ref_samples.len();
    states.reset_segment_cursor(n_states);
    states.advance_to_cluster(c_hap, n_states);
    let active = states.active_haps(n_states);
    let mut seen = vec![0u8; n_ref_samples];
    for &raw_h in active {
        let h = raw_h as usize;
        let s = h >> 1;
        if ref_samples.is_hemizygous(s) {
            seen[s] |= 1u8 << (h & 1);
        }
    }
    let mut changed = false;
    for (j, &raw_h) in active.iter().enumerate() {
        let h = raw_h as usize;
        let s = h >> 1;
        if is_fa && ref_gt.is_hap_skipped_at_haploid(h, true) {
            weights[j] = 0.0;
            changed = true;
        } else if ref_samples.is_hemizygous(s) && seen[s] == 0b11 {
            weights[j] *= 0.5;
            changed = true;
        }
    }
    if changed {
        let sum: f32 = weights[..n_states].iter().sum();
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut weights[..n_states] {
                *w *= inv;
            }
        }
    }
}

fn finalize_weights_from_mismatches(mismatch_counts: &[u32], out_weights: &mut Vec<f32>) {
    let n_states = mismatch_counts.len();
    out_weights.resize(n_states, 0.0);
    if n_states == 0 {
        return;
    }
    let mean = mismatch_counts.iter().map(|&c| c as f64).sum::<f64>() / (n_states as f64);
    let var = mismatch_counts
        .iter()
        .map(|&c| {
            let d = (c as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n_states as f64);
    let std = var.sqrt().max(1e-3);
    let mut sum = 0.0_f64;
    for (j, &mm) in mismatch_counts.iter().enumerate() {
        let z = -(((mm as f64) - mean) / std);
        let raw = (PRIOR_MATCH_TAU * z)
            .clamp(-PRIOR_Z_CLAMP, PRIOR_Z_CLAMP)
            .exp();
        out_weights[j] = raw as f32;
        sum += raw;
    }
    let inv_sum = (1.0_f64 / sum.max(1e-12)) as f32;
    for w in out_weights.iter_mut() {
        *w *= inv_sum;
    }
}

fn compute_prior_weights_from_bits(
    alleles_match_bits: &[u64],
    hmm_len: usize,
    n_states: usize,
    mismatch_counts: &mut Vec<u32>,
    out_weights: &mut Vec<f32>,
) {
    mismatch_counts.clear();
    mismatch_counts.resize(n_states, 0);
    let n_words = n_states.div_ceil(64);
    let tail_mask = if (n_states & 63) == 0 {
        !0u64
    } else {
        (1u64 << (n_states & 63)) - 1
    };
    for m in 0..hmm_len {
        let row = &alleles_match_bits[m * n_words..(m + 1) * n_words];
        accumulate_mismatch_bits_row(row, n_words, tail_mask, mismatch_counts);
    }
    finalize_weights_from_mismatches(mismatch_counts, out_weights);
}

const AUTO_ERR_FLANK: usize = 3;
const AUTO_ERR_PRIOR_N: f32 = 100.0;
const AUTO_ERR_SCALE: f32 = 1.5;

#[inline]
fn eval_flanked_center<'a>(
    row_at: impl Fn(isize) -> &'a [u64],
    n_words: usize,
    tail_mask: u64,
) -> (bool, bool) {
    let row_m = row_at(0);
    let mut any_flanked = false;
    let mut any_flanked_match = false;
    for (w, &row_word) in row_m.iter().enumerate().take(n_words) {
        let mut flank_w = if w + 1 == n_words { tail_mask } else { !0u64 };
        for k in 1..=(AUTO_ERR_FLANK as isize) {
            let left = row_at(-k)[w];
            let right = row_at(k)[w];
            flank_w &= left & right;
            if flank_w == 0 {
                break;
            }
        }
        if flank_w != 0 {
            any_flanked = true;
            if (flank_w & row_word) != 0 {
                any_flanked_match = true;
                break;
            }
        }
    }
    (any_flanked, any_flanked_match)
}

#[inline]
fn finalize_hap_err(base_err: f32, flanked_sites: usize, isolated_errs: usize) -> f32 {
    let raw = ((isolated_errs as f32) * AUTO_ERR_SCALE + base_err * AUTO_ERR_PRIOR_N)
        / ((flanked_sites as f32) + AUTO_ERR_PRIOR_N);
    raw.clamp(base_err, 0.02_f32.max(base_err))
}

/// Estimates a per-target-haplotype genotyping/phasing emission error rate from isolated
/// single-marker mismatches flanked by `AUTO_ERR_FLANK` exact matches on both sides within
/// the same template state. Batch-invariant and O(n_clusters * n_words) with early exit.
pub(crate) fn estimate_hap_err_with_counts(
    alleles_match_bits: &[u64],
    n_clusters: usize,
    n_states: usize,
    base_err: f32,
) -> (f32, usize, usize) {
    if n_states == 0 || n_clusters <= 2 * AUTO_ERR_FLANK {
        return (base_err, 0, 0);
    }
    let n_words = n_states.div_ceil(64);
    let tail_bits = n_states & 63;
    let tail_mask = if tail_bits == 0 {
        !0u64
    } else {
        (1u64 << tail_bits) - 1
    };
    let mut flanked_sites: usize = 0;
    let mut isolated_errs: usize = 0;
    for m in AUTO_ERR_FLANK..(n_clusters - AUTO_ERR_FLANK) {
        let (any_flanked, any_flanked_match) = eval_flanked_center(
            |off| {
                let idx = ((m as isize) + off) as usize;
                &alleles_match_bits[idx * n_words..(idx + 1) * n_words]
            },
            n_words,
            tail_mask,
        );
        if any_flanked {
            flanked_sites += 1;
            if !any_flanked_match {
                isolated_errs += 1;
            }
        }
    }
    (
        finalize_hap_err(base_err, flanked_sites, isolated_errs),
        flanked_sites,
        isolated_errs,
    )
}

/// Streaming full-window variant used when `hmm_range` is a sub-window pass so the
/// estimated haplotype error and non-uniform jump prior are bit-for-bit identical between
/// single-pass and sub-window runs.
#[allow(clippy::too_many_arguments)]
fn scan_full_window_err_and_weights(
    states: &mut ImpStates,
    imp_data: &ImpData<'_>,
    targ_hap: usize,
    n_states: usize,
    base_err: f32,
    need_err: bool,
    ring_bits: &mut Vec<u64>,
    mismatch_counts: &mut Vec<u32>,
    out_weights: &mut Vec<f32>,
) -> f32 {
    let n_clusters = imp_data.n_clusters();
    mismatch_counts.clear();
    mismatch_counts.resize(n_states, 0);
    if n_states == 0 {
        out_weights.clear();
        return base_err;
    }
    let ring_len = 2 * AUTO_ERR_FLANK + 1;
    let n_words = n_states.div_ceil(64);
    let tail_bits = n_states & 63;
    let tail_mask = if tail_bits == 0 {
        !0u64
    } else {
        (1u64 << tail_bits) - 1
    };
    ring_bits.resize(ring_len * n_words, 0);
    let shifted_targ_hap = imp_data.n_ref_haps() + targ_hap;
    states.reset_cluster_row_cursor(n_states);

    let eval_err = need_err && n_clusters > 2 * AUTO_ERR_FLANK;
    let mut flanked_sites: usize = 0;
    let mut isolated_errs: usize = 0;
    for m in 0..n_clusters {
        let slot = m % ring_len;
        let row_bits = &mut ring_bits[slot * n_words..(slot + 1) * n_words];
        states.pack_next_cluster_row(imp_data, targ_hap, shifted_targ_hap, n_states, m, row_bits);
        accumulate_mismatch_bits_row(row_bits, n_words, tail_mask, mismatch_counts);
        if eval_err && m >= 2 * AUTO_ERR_FLANK {
            let center = (m - AUTO_ERR_FLANK) as isize;
            let (any_flanked, any_flanked_match) = eval_flanked_center(
                |off| {
                    let s = ((center + off) as usize) % ring_len;
                    &ring_bits[s * n_words..(s + 1) * n_words]
                },
                n_words,
                tail_mask,
            );
            if any_flanked {
                flanked_sites += 1;
                if !any_flanked_match {
                    isolated_errs += 1;
                }
            }
        }
    }
    finalize_weights_from_mismatches(mismatch_counts, out_weights);
    if eval_err {
        finalize_hap_err(base_err, flanked_sites, isolated_errs)
    } else {
        base_err
    }
}

#[inline]
pub(crate) fn estimate_hap_err(
    alleles_match_bits: &[u64],
    n_clusters: usize,
    n_states: usize,
    base_err: f32,
) -> f32 {
    estimate_hap_err_with_counts(alleles_match_bits, n_clusters, n_states, base_err).0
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
        cached_hap_errs: Option<&[AtomicU32]>,
        cached_hap_weights: Option<&[std::sync::OnceLock<Box<[f32]>>]>,
        cached_hap_mosaics: Option<&[std::sync::OnceLock<CachedHapMosaic>]>,
        pbwt_picked: Option<&[(u32, u32)]>,
        pbwt_targ: Option<PbwtTargView<'_>>,
    ) -> usize {
        let active_start = active_clusters.start;
        let active_end = active_clusters.end;
        let active_len = active_end.saturating_sub(active_start);
        if imp_data.is_all_ref_female_absent() && imp_data.targ_samples().is_female(targ_hap >> 1)
        {
            scratch.cluster_spans.clear();
            scratch.cluster_spans.resize(active_len, (0, 0));
            scratch.rev_cand_q16.clear();
            return 0;
        }
        let is_hemi_sample = imp_data.is_all_ref_all_1n()
            || (imp_data.has_hemizygous_haploid_sites()
                && imp_data.targ_samples().is_hemizygous(targ_hap >> 1));
        let is_odd_hap = (targ_hap & 1) == 1;
        if is_hemi_sample
            && is_odd_hap
            && imp_data.is_all_ref_haploid()
            && imp_data.is_all_targ_haploid()
        {
            scratch.cluster_spans.clear();
            scratch.cluster_spans.resize(active_len, (0, 0));
            scratch.rev_cand_q16.clear();
            return 0;
        }
        let active_pbwt_targ = if let Some(tv) = pbwt_targ {
            Some(tv)
        } else if imp_data.is_single_marker_clusters()
            && let Some(pbwt) = ibs_haps.pbwt_ref()
        {
            pbwt.extract_targ_hap(
                imp_data.targ_gt(),
                targ_hap,
                &mut scratch.single_targ_alleles,
                &mut scratch.single_targ_bits,
                &mut scratch.single_targ_multi_mask,
            );
            Some(PbwtTargView {
                pbwt,
                targ_bits: scratch.single_targ_bits.as_slice(),
                targ_multi_mask: scratch.single_targ_multi_mask.as_slice(),
                targ_alleles: scratch.single_targ_alleles.as_slice(),
            })
        } else {
            None
        };
        let hmm_start = hmm_range.start;
        let hmm_len = hmm_range.len();
        let is_full_window = hmm_start == 0 && hmm_range.end == imp_data.n_clusters();
        let need_auto_err = imp_data.config().err.is_none();
        let want_fused_full_scan = is_full_window
            && imp_data.is_single_marker_clusters()
            && active_pbwt_targ.is_some();
        let (n_states, fused_scan_res) = scratch.states.ibs_states_bits_only_or_scan(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range.clone(),
            &mut scratch.alleles_match_bits,
            cached_hap_mosaics.map(|c| &c[targ_hap]),
            pbwt_picked,
            active_pbwt_targ,
            want_fused_full_scan.then_some((
                need_auto_err,
                AUTO_ERR_FLANK,
                &mut scratch.prior_match_counts,
                &mut scratch.any_flanked,
                &mut scratch.any_flanked_match,
            )),
        );
        scratch.cluster_spans.clear();
        scratch.rev_cand_q16.clear();
        if active_len == 0 || n_states == 0 {
            return n_states;
        }
        let local_active_start = active_start - hmm_start;
        let local_active_end = active_end - hmm_start;
        let local_need_last = local_active_end.min(hmm_len - 1);
        let b_last = local_need_last / IMP_CHK_STRIDE;
        let direct_fwd = (local_need_last + 1).saturating_mul(n_states) <= DIRECT_FWD_MAX_FLOATS;

        if direct_fwd {
            scratch
                .block_fwd
                .resize((local_need_last + 1) * n_states, 0.0);
        } else {
            scratch.chk_rows.resize(b_last * n_states, 0.0);
            scratch.chk_sums.resize(b_last, 0.0);
            scratch.block_fwd.resize(IMP_CHK_STRIDE * n_states, 0.0);
            if b_last >= 1 {
                scratch
                    .last_chk_block_fwd
                    .resize(IMP_CHK_STRIDE * n_states, 0.0);
            }
        }
        scratch.cur_post.resize(n_states, 0.0);
        scratch.next_post.resize(n_states, 0.0);
        scratch.bwd_val.resize(n_states, 0.0);
        scratch.cluster_spans.resize(active_len, (0, 0));

        let threshold = CsrStateProbs::threshold(n_states);
        let max_state_probs = imp_data.config().max_state_probs;

        enum WeightSrc<'a> {
            Scratch,
            Slice(&'a [f32]),
        }
        let auto_hap_err: Option<f32>;
        let weight_src: WeightSrc<'_> = if let Some((flanked_sites, isolated_errs)) = fused_scan_res
        {
            finalize_weights_from_mismatches(
                &scratch.prior_match_counts,
                &mut scratch.state_weights,
            );
            auto_hap_err = if need_auto_err {
                let base_err = imp_data.config().err(imp_data.n_ref_haps());
                Some(if imp_data.n_clusters() > 2 * AUTO_ERR_FLANK {
                    finalize_hap_err(base_err, flanked_sites, isolated_errs)
                } else {
                    base_err
                })
            } else {
                None
            };
            WeightSrc::Scratch
        } else if is_full_window {
            auto_hap_err = if need_auto_err {
                let base_err = imp_data.config().err(imp_data.n_ref_haps());
                Some(estimate_hap_err(
                    &scratch.alleles_match_bits,
                    hmm_len,
                    n_states,
                    base_err,
                ))
            } else {
                None
            };
            compute_prior_weights_from_bits(
                &scratch.alleles_match_bits,
                hmm_len,
                n_states,
                &mut scratch.prior_match_counts,
                &mut scratch.state_weights,
            );
            WeightSrc::Scratch
        } else {
            let cached_err = if need_auto_err {
                cached_hap_errs.and_then(|c| {
                    let bits = c[targ_hap].load(Ordering::Relaxed);
                    (bits != 0).then(|| f32::from_bits(bits))
                })
            } else {
                None
            };
            let cached_w = cached_hap_weights.and_then(|c| c[targ_hap].get());
            if let Some(w_box) = cached_w
                && (!need_auto_err || cached_err.is_some())
            {
                auto_hap_err = cached_err;
                WeightSrc::Slice(w_box.as_ref())
            } else {
                let base_err = imp_data.config().err(imp_data.n_ref_haps());
                let eval_err = need_auto_err && cached_err.is_none();
                let scanned_err = if imp_data.is_single_marker_clusters()
                    && let Some(tv) = active_pbwt_targ
                {
                    let (flanked_sites, isolated_errs) = tv.pbwt.scan_err_and_weights_fast(
                        &scratch.states,
                        n_states,
                        eval_err,
                        AUTO_ERR_FLANK,
                        tv.targ_bits,
                        tv.targ_multi_mask,
                        tv.targ_alleles,
                        &mut scratch.prior_match_counts,
                        &mut scratch.any_flanked,
                        &mut scratch.any_flanked_match,
                    );
                    finalize_weights_from_mismatches(
                        &scratch.prior_match_counts,
                        &mut scratch.state_weights,
                    );
                    if eval_err && imp_data.n_clusters() > 2 * AUTO_ERR_FLANK {
                        finalize_hap_err(base_err, flanked_sites, isolated_errs)
                    } else {
                        base_err
                    }
                } else {
                    scan_full_window_err_and_weights(
                        &mut scratch.states,
                        imp_data,
                        targ_hap,
                        n_states,
                        base_err,
                        eval_err,
                        &mut scratch.err_ring_bits,
                        &mut scratch.prior_match_counts,
                        &mut scratch.state_weights,
                    )
                };
                auto_hap_err = if need_auto_err {
                    let e = cached_err.unwrap_or(scanned_err);
                    if let Some(cache) = cached_hap_errs
                        && cached_err.is_none()
                    {
                        cache[targ_hap].store(e.to_bits(), Ordering::Relaxed);
                    }
                    Some(e)
                } else {
                    None
                };
                if let Some(cache) = cached_hap_weights {
                    let w_ref = cache[targ_hap]
                        .get_or_init(|| scratch.state_weights[..n_states].into())
                        .as_ref();
                    WeightSrc::Slice(w_ref)
                } else {
                    WeightSrc::Scratch
                }
            }
        };

        let state_weights_final: Option<&[f32]> = {
            let needs_mixed_mult = !imp_data.ref_gt().is_compacted()
                && imp_data.ref_gt().has_haploid_skip_mask(false);
            match weight_src {
                WeightSrc::Scratch => {
                    if needs_mixed_mult {
                        apply_mixed_ref_male_multiplicity(
                            imp_data,
                            &mut scratch.states,
                            n_states,
                            &mut scratch.state_weights[..n_states],
                        );
                    }
                    Some(&scratch.state_weights[..n_states])
                }
                WeightSrc::Slice(w_src) => {
                    if needs_mixed_mult {
                        scratch.state_weights.resize(n_states, 0.0);
                        scratch.state_weights[..n_states].copy_from_slice(&w_src[..n_states]);
                        apply_mixed_ref_male_multiplicity(
                            imp_data,
                            &mut scratch.states,
                            n_states,
                            &mut scratch.state_weights[..n_states],
                        );
                        Some(&scratch.state_weights[..n_states])
                    } else {
                        Some(w_src)
                    }
                }
            }
        };

        let err_sched = match auto_hap_err {
            Some(e) if imp_data.is_single_marker_clusters() => ErrSchedule::Const(e.min(0.5_f32)),
            Some(e) => ErrSchedule::Scaled {
                base: e,
                imp_data,
                hmm_start,
            },
            None => ErrSchedule::Slice(&imp_data.err_probs_slice()[hmm_start..hmm_range.end]),
        };
        let p_recomb_slice = &imp_data.p_recomb_slice()[hmm_start..hmm_range.end];
        run_checkpointed_q16_raw_bits(
            hmm_len,
            n_states,
            local_active_start,
            local_active_end,
            direct_fwd,
            max_state_probs,
            threshold,
            err_sched,
            p_recomb_slice,
            &scratch.alleles_match_bits,
            state_weights_final,
            &mut scratch.chk_rows,
            &mut scratch.chk_sums,
            &mut scratch.block_fwd,
            &mut scratch.last_chk_block_fwd,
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
        let n_states = Self::run_hap_checkpointed_q16(
            imp_data,
            ibs_haps,
            targ_hap,
            0..total_clusters,
            0..total_clusters,
            scratch,
            None,
            None,
            None,
            None,
            None,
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
        Self::impute_hap_into_staging_cached(
            imp_data,
            ibs_haps,
            targ_hap,
            lh,
            hmm_range,
            active_clusters,
            scratch,
            staging,
            None,
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn impute_hap_into_staging_cached(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        lh: usize,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        scratch: &mut ImpWorkerScratch,
        staging: &mut BlockStateStaging,
        cached_hap_errs: Option<&[AtomicU32]>,
        cached_hap_weights: Option<&[std::sync::OnceLock<Box<[f32]>>]>,
        cached_hap_mosaics: Option<&[std::sync::OnceLock<CachedHapMosaic>]>,
    ) {
        Self::impute_hap_into_staging_with_pbwt(
            imp_data,
            ibs_haps,
            targ_hap,
            lh,
            hmm_range,
            active_clusters,
            scratch,
            staging,
            cached_hap_errs,
            cached_hap_weights,
            cached_hap_mosaics,
            None,
            None,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn impute_hap_into_staging_with_pbwt(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        lh: usize,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        scratch: &mut ImpWorkerScratch,
        staging: &mut BlockStateStaging,
        cached_hap_errs: Option<&[AtomicU32]>,
        cached_hap_weights: Option<&[std::sync::OnceLock<Box<[f32]>>]>,
        cached_hap_mosaics: Option<&[std::sync::OnceLock<CachedHapMosaic>]>,
        pbwt_picked: Option<&[(u32, u32)]>,
        pbwt_targ: Option<PbwtTargView<'_>>,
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
            cached_hap_errs,
            cached_hap_weights,
            cached_hap_mosaics,
            pbwt_picked,
            pbwt_targ,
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
    direct_fwd: bool,
    max_state_probs: Option<usize>,
    threshold: f32,
    err_sched: ErrSchedule<'_>,
    p_recomb: &[f32],
    alleles_match_bits: &[u64],
    state_weights: Option<&[f32]>,
    chk_rows: &mut [f32],
    chk_sums: &mut [f32],
    block_fwd: &mut [f32],
    last_chk_block_fwd: &mut [f32],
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
    if let Some(w) = state_weights {
        assert!(w.len() >= n_states);
    }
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
            direct_fwd,
            max_state_probs,
            threshold,
            err_sched,
            p_recomb,
            alleles_match_bits,
            state_weights,
            chk_rows,
            chk_sums,
            block_fwd,
            last_chk_block_fwd,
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
                ErrSchedule, bit_at, encode_q16, select_compact_candidates, select_top_k_slots,
                IMP_CHK_STRIDE, PRIMARY_COMPACT_THRESHOLD,
            };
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
                    let (m0, m1) = S::mask_pair_from_bits(bits0, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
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
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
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
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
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
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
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

            $(#[$tf])?
            fn fwd_row0_weighted(
                bits0: &[u64],
                weights: &[f32],
                n_states: usize,
                p_err: f32,
                p_no_err: f32,
                out_row: &mut [f32],
            ) -> f32 {
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let (w_chunks, w_tail) = weights[..n_states].as_chunks::<{ S::LANES }>();
                let (chunks, tail) = out_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (w_pairs, w_rem) = w_chunks.as_chunks::<2>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, ([wc0, wc1], [c0, c1])) in
                    w_pairs.iter().zip(pairs.iter_mut()).enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(bits0, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
                    let v0 = S::mul(em0, S::load(wc0));
                    let v1 = S::mul(em1, S::load(wc1));
                    S::store(c0, v0);
                    S::store(c1, v1);
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                }
                if let ([wc0], [c0]) = (w_rem, rem) {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits0, j), p_err_v, p_no_err_v);
                    let v0 = S::mul(em0, S::load(wc0));
                    S::store(c0, v0);
                    acc0 = S::add(acc0, v0);
                }
                let base = chunks.len() * S::LANES;
                let mut tail_sum = 0.0_f32;
                for (off, (&w, x)) in w_tail.iter().zip(tail.iter_mut()).enumerate() {
                    let em = if bit_at(bits0, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let v = em * w;
                    *x = v;
                    tail_sum += v;
                }
                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                if sum > 0.0 { sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn fwd_row_step_weighted(
                bits_m: &[u64],
                prev_row: &[f32],
                weights: &[f32],
                cur_row: &mut [f32],
                n_states: usize,
                scale: f32,
                p_recomb: f32,
                p_err: f32,
                p_no_err: f32,
            ) -> f32 {
                let p_err_v = S::splat(p_err);
                let p_no_err_v = S::splat(p_no_err);
                let p_recomb_v = S::splat(p_recomb);
                let scale_v = S::splat(scale);
                let mut acc0 = S::zero();
                let mut acc1 = S::zero();
                let (p_chunks, p_tail) = prev_row[..n_states].as_chunks::<{ S::LANES }>();
                let (w_chunks, w_tail) = weights[..n_states].as_chunks::<{ S::LANES }>();
                let (c_chunks, c_tail) = cur_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (p_pairs, p_rem) = p_chunks.as_chunks::<2>();
                let (w_pairs, w_rem) = w_chunks.as_chunks::<2>();
                let (c_pairs, c_rem) = c_chunks.as_chunks_mut::<2>();
                for (p_idx, (([pr0, pr1], [wc0, wc1]), [cu0, cu1])) in p_pairs
                    .iter()
                    .zip(w_pairs.iter())
                    .zip(c_pairs.iter_mut())
                    .enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
                    let v0 = S::mul(
                        em0,
                        S::fmadd(scale_v, S::load(pr0), S::mul(p_recomb_v, S::load(wc0))),
                    );
                    let v1 = S::mul(
                        em1,
                        S::fmadd(scale_v, S::load(pr1), S::mul(p_recomb_v, S::load(wc1))),
                    );
                    S::store(cu0, v0);
                    S::store(cu1, v1);
                    acc0 = S::add(acc0, v0);
                    acc1 = S::add(acc1, v1);
                }
                if let ([pr0], [wc0], [cu0]) = (p_rem, w_rem, c_rem) {
                    let j = p_pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let v0 = S::mul(
                        em0,
                        S::fmadd(scale_v, S::load(pr0), S::mul(p_recomb_v, S::load(wc0))),
                    );
                    S::store(cu0, v0);
                    acc0 = S::add(acc0, v0);
                }
                let base = p_chunks.len() * S::LANES;
                let mut tail_sum = 0.0_f32;
                for (off, ((&pr, &w), cu)) in
                    p_tail.iter().zip(w_tail.iter()).zip(c_tail.iter_mut()).enumerate()
                {
                    let em = if bit_at(bits_m, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let v = em * scale.mul_add(pr, p_recomb * w);
                    *cu = v;
                    tail_sum += v;
                }
                let sum = S::reduce_add(S::add(acc0, acc1)) + tail_sum;
                if sum == 0.0 {
                    cur_row[..n_states].copy_from_slice(&weights[..n_states]);
                    1.0
                } else {
                    sum
                }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn bwd_step_only_weighted(
                bits_m: &[u64],
                weights: &[f32],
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
                let (w_chunks, w_tail) = weights[..n_states].as_chunks::<{ S::LANES }>();
                let (chunks, tail) = bwd_val[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (w_pairs, w_rem) = w_chunks.as_chunks::<2>();
                let (pairs, rem) = chunks.as_chunks_mut::<2>();
                for (p_idx, ([wc0, wc1], [c0, c1])) in
                    w_pairs.iter().zip(pairs.iter_mut()).enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
                    let bem0 = S::mul(S::fmadd(scale_v, S::load(c0), shift_v), em0);
                    let bem1 = S::mul(S::fmadd(scale_v, S::load(c1), shift_v), em1);
                    S::store(c0, bem0);
                    S::store(c1, bem1);
                    bwd_acc0 = S::fmadd(S::load(wc0), bem0, bwd_acc0);
                    bwd_acc1 = S::fmadd(S::load(wc1), bem1, bwd_acc1);
                }
                if let ([wc0], [c0]) = (w_rem, rem) {
                    let j = pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let bem0 = S::mul(S::fmadd(scale_v, S::load(c0), shift_v), em0);
                    S::store(c0, bem0);
                    bwd_acc0 = S::fmadd(S::load(wc0), bem0, bwd_acc0);
                }
                let base = chunks.len() * S::LANES;
                let mut bwd_tail_sum = 0.0_f32;
                for (off, (&w, x)) in w_tail.iter().zip(tail.iter_mut()).enumerate() {
                    let b = scale.mul_add(*x, shift);
                    let em = if bit_at(bits_m, base + off) != 0 {
                        p_no_err
                    } else {
                        p_err
                    };
                    let b_em = b * em;
                    *x = b_em;
                    bwd_tail_sum = w.mul_add(b_em, bwd_tail_sum);
                }
                let bwd_sum = S::reduce_add(S::add(bwd_acc0, bwd_acc1)) + bwd_tail_sum;
                if bwd_sum > 0.0 { bwd_sum } else { 1.0 }
            }

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            fn bwd_step_with_post_weighted(
                bits_m: &[u64],
                fwd_row: &[f32],
                weights: &[f32],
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
                let (w_chunks, w_tail) = weights[..n_states].as_chunks::<{ S::LANES }>();
                let (b_chunks, b_tail) = bwd_val[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (p_chunks, p_tail) = post_row[..n_states].as_chunks_mut::<{ S::LANES }>();
                let (f_pairs, f_rem) = f_chunks.as_chunks::<2>();
                let (w_pairs, w_rem) = w_chunks.as_chunks::<2>();
                let (b_pairs, b_rem) = b_chunks.as_chunks_mut::<2>();
                let (p_pairs, p_rem) = p_chunks.as_chunks_mut::<2>();
                for (p_idx, ((([fw0, fw1], [wc0, wc1]), [bw0, bw1]), [po0, po1])) in f_pairs
                    .iter()
                    .zip(w_pairs.iter())
                    .zip(b_pairs.iter_mut())
                    .zip(p_pairs.iter_mut())
                    .enumerate()
                {
                    let j = p_idx * (S::LANES * 2);
                    let (m0, m1) = S::mask_pair_from_bits(bits_m, j);
                    let em0 = S::select(m0, p_err_v, p_no_err_v);
                    let em1 = S::select(m1, p_err_v, p_no_err_v);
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
                    bwd_acc0 = S::fmadd(S::load(wc0), bem0, bwd_acc0);
                    bwd_acc1 = S::fmadd(S::load(wc1), bem1, bwd_acc1);
                }
                if let ([fw0], [wc0], [bw0], [po0]) = (f_rem, w_rem, b_rem, p_rem) {
                    let j = f_pairs.len() * (S::LANES * 2);
                    let em0 = S::select(S::mask_from_bits(bits_m, j), p_err_v, p_no_err_v);
                    let b0 = S::fmadd(scale_v, S::load(bw0), shift_v);
                    let post0 = S::mul(S::load(fw0), b0);
                    let bem0 = S::mul(b0, em0);
                    S::store(po0, post0);
                    S::store(bw0, bem0);
                    state_acc0 = S::add(state_acc0, post0);
                    bwd_acc0 = S::fmadd(S::load(wc0), bem0, bwd_acc0);
                }
                let base = f_chunks.len() * S::LANES;
                let mut bwd_tail_sum = 0.0_f32;
                let mut state_tail_sum = 0.0_f32;
                for (off, (((&fw, &w), bw), po)) in f_tail
                    .iter()
                    .zip(w_tail.iter())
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
                    bwd_tail_sum = w.mul_add(b_em, bwd_tail_sum);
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

            #[allow(clippy::too_many_arguments)]
            $(#[$tf])?
            pub fn run_checkpointed_q16<'a>(
                hmm_len: usize,
                n_states: usize,
                n_words: usize,
                local_active_start: usize,
                local_active_end: usize,
                direct_fwd: bool,
                max_state_probs: Option<usize>,
                threshold: f32,
                err_sched: ErrSchedule<'_>,
                p_recomb_slice: &[f32],
                alleles_match_bits: &[u64],
                state_weights: Option<&[f32]>,
                chk_rows: &mut [f32],
                chk_sums: &mut [f32],
                block_fwd: &mut [f32],
                last_chk_block_fwd: &mut [f32],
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

                // 1. Forward pass: single-pass L2-direct when <= DIRECT_FWD_MAX_FLOATS, else
                // checkpoint every 64 clusters and cache block `b_last - 1` to avoid replay.
                if direct_fwd {
                    let p_err = err_sched.at(0);
                    let mut last_sum = if let Some(weights) = state_weights {
                        fwd_row0_weighted(
                            &alleles_match_bits[..n_words],
                            weights,
                            n_states,
                            p_err,
                            1.0_f32 - p_err,
                            &mut block_fwd[..n_states],
                        )
                    } else {
                        fwd_row0(
                            &alleles_match_bits[..n_words],
                            n_states,
                            p_err,
                            1.0_f32 - p_err,
                            &mut block_fwd[..n_states],
                        )
                    };
                    for m in 1..=local_need_last {
                        let p_recomb = p_recomb_slice[m];
                        let p_err = err_sched.at(m);
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let (prev_slice, cur_slice) = block_fwd.split_at_mut(m * n_states);
                        last_sum = if let Some(weights) = state_weights {
                            fwd_row_step_weighted(
                                bits_m,
                                &prev_slice[(m - 1) * n_states..m * n_states],
                                weights,
                                &mut cur_slice[..n_states],
                                n_states,
                                scale,
                                p_recomb,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        } else {
                            let shift = p_recomb * inv_n_states;
                            fwd_row_step(
                                bits_m,
                                &prev_slice[(m - 1) * n_states..m * n_states],
                                &mut cur_slice[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                                inv_n_states,
                            )
                        };
                    }
                } else if b_last > 0 {
                    let save_block_start = (b_last - 1) * IMP_CHK_STRIDE;
                    let p_err = err_sched.at(0);
                    let mut last_sum = if let Some(weights) = state_weights {
                        fwd_row0_weighted(
                            &alleles_match_bits[..n_words],
                            weights,
                            n_states,
                            p_err,
                            1.0_f32 - p_err,
                            &mut cur_post[..n_states],
                        )
                    } else {
                        fwd_row0(
                            &alleles_match_bits[..n_words],
                            n_states,
                            p_err,
                            1.0_f32 - p_err,
                            &mut cur_post[..n_states],
                        )
                    };
                    if save_block_start == 0 {
                        last_chk_block_fwd[..n_states].copy_from_slice(&cur_post[..n_states]);
                    }
                    let end_chk = b_last * IMP_CHK_STRIDE;
                    for m in 1..end_chk {
                        let p_recomb = p_recomb_slice[m];
                        let p_err = err_sched.at(m);
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        last_sum = if let Some(weights) = state_weights {
                            fwd_row_step_weighted(
                                bits_m,
                                &cur_post[..n_states],
                                weights,
                                &mut next_post[..n_states],
                                n_states,
                                scale,
                                p_recomb,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        } else {
                            let shift = p_recomb * inv_n_states;
                            fwd_row_step(
                                bits_m,
                                &cur_post[..n_states],
                                &mut next_post[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                                inv_n_states,
                            )
                        };
                        std::mem::swap(&mut cur_post, &mut next_post);
                        if m >= save_block_start {
                            let off = (m - save_block_start) * n_states;
                            last_chk_block_fwd[off..off + n_states]
                                .copy_from_slice(&cur_post[..n_states]);
                        }
                        if (m + 1).is_multiple_of(IMP_CHK_STRIDE) {
                            let chk_idx = (m + 1) / IMP_CHK_STRIDE - 1;
                            chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states]
                                .copy_from_slice(&cur_post[..n_states]);
                            chk_sums[chk_idx] = last_sum;
                        }
                    }
                }

                // 2. Right-flank backward-only pass (no posteriors needed).
                if state_weights.is_some() {
                    bwd_val[..n_states].fill(1.0_f32);
                } else {
                    bwd_val[..n_states].fill(inv_n_states);
                }
                let mut last_sum = 1.0_f32;
                for m in ((local_need_last + 1)..hmm_len).rev() {
                    let p_recomb = if m + 1 < hmm_len {
                        p_recomb_slice[m + 1]
                    } else {
                        0.0_f32
                    };
                    let p_err = err_sched.at(m);
                    let scale = (1.0_f32 - p_recomb) / last_sum;
                    let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                    last_sum = if let Some(weights) = state_weights {
                        bwd_step_only_weighted(
                            bits_m,
                            weights,
                            &mut bwd_val[..n_states],
                            n_states,
                            scale,
                            p_recomb,
                            p_err,
                            1.0_f32 - p_err,
                        )
                    } else {
                        let shift = p_recomb * inv_n_states;
                        bwd_step_only(
                            bits_m,
                            &mut bwd_val[..n_states],
                            n_states,
                            scale,
                            shift,
                            p_err,
                            1.0_f32 - p_err,
                        )
                    };
                }

                // 3. Backward pass + fused candidate selection.
                let initial_cut = if max_state_probs.is_some() {
                    PRIMARY_COMPACT_THRESHOLD
                } else {
                    threshold
                };
                let mut cur_p = cur_post;
                let mut next_p = next_post;

                if direct_fwd {
                    for m in (local_active_start..=local_need_last).rev() {
                        let p_recomb = if m + 1 < hmm_len {
                            p_recomb_slice[m + 1]
                        } else {
                            0.0_f32
                        };
                        let p_err = err_sched.at(m);
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let fwd_row = &block_fwd[m * n_states..(m + 1) * n_states];
                        let (state_sum, bwd_val_sum) = if let Some(weights) = state_weights {
                            bwd_step_with_post_weighted(
                                bits_m,
                                fwd_row,
                                weights,
                                &mut bwd_val[..n_states],
                                &mut cur_p[..n_states],
                                n_states,
                                scale,
                                p_recomb,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        } else {
                            let shift = p_recomb * inv_n_states;
                            bwd_step_with_post(
                                bits_m,
                                fwd_row,
                                &mut bwd_val[..n_states],
                                &mut cur_p[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        };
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
                        } else if let Some(weights) = state_weights {
                            cur_p[..n_states].copy_from_slice(&weights[..n_states]);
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
                    return;
                }

                for b_idx in (b_first..=b_last).rev() {
                    let b_start = b_idx * IMP_CHK_STRIDE;
                    let b_end = ((b_idx + 1) * IMP_CHK_STRIDE).min(local_need_last + 1);
                    let use_saved_last = b_last >= 1 && b_idx == b_last - 1;

                    if !use_saved_last {
                        let mut fwd_last_sum = if b_idx == 0 {
                            let p_err = err_sched.at(0);
                            if let Some(weights) = state_weights {
                                fwd_row0_weighted(
                                    &alleles_match_bits[..n_words],
                                    weights,
                                    n_states,
                                    p_err,
                                    1.0_f32 - p_err,
                                    &mut block_fwd[..n_states],
                                )
                            } else {
                                fwd_row0(
                                    &alleles_match_bits[..n_words],
                                    n_states,
                                    p_err,
                                    1.0_f32 - p_err,
                                    &mut block_fwd[..n_states],
                                )
                            }
                        } else {
                            let chk_idx = b_idx - 1;
                            let p_recomb = p_recomb_slice[b_start];
                            let p_err = err_sched.at(b_start);
                            let scale = (1.0_f32 - p_recomb) / chk_sums[chk_idx];
                            let bits_m =
                                &alleles_match_bits[b_start * n_words..(b_start + 1) * n_words];
                            if let Some(weights) = state_weights {
                                fwd_row_step_weighted(
                                    bits_m,
                                    &chk_rows[chk_idx * n_states..(chk_idx + 1) * n_states],
                                    weights,
                                    &mut block_fwd[..n_states],
                                    n_states,
                                    scale,
                                    p_recomb,
                                    p_err,
                                    1.0_f32 - p_err,
                                )
                            } else {
                                let shift = p_recomb * inv_n_states;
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
                            }
                        };

                        for m in (b_start + 1)..b_end {
                            let lm = m - b_start;
                            let p_recomb = p_recomb_slice[m];
                            let p_err = err_sched.at(m);
                            let scale = (1.0_f32 - p_recomb) / fwd_last_sum;
                            let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                            let (prev_slice, cur_slice) = block_fwd.split_at_mut(lm * n_states);
                            fwd_last_sum = if let Some(weights) = state_weights {
                                fwd_row_step_weighted(
                                    bits_m,
                                    &prev_slice[(lm - 1) * n_states..lm * n_states],
                                    weights,
                                    &mut cur_slice[..n_states],
                                    n_states,
                                    scale,
                                    p_recomb,
                                    p_err,
                                    1.0_f32 - p_err,
                                )
                            } else {
                                let shift = p_recomb * inv_n_states;
                                fwd_row_step(
                                    bits_m,
                                    &prev_slice[(lm - 1) * n_states..lm * n_states],
                                    &mut cur_slice[..n_states],
                                    n_states,
                                    scale,
                                    shift,
                                    p_err,
                                    1.0_f32 - p_err,
                                    inv_n_states,
                                )
                            };
                        }
                    }

                    let fwd_src: &[f32] = if use_saved_last {
                        last_chk_block_fwd
                    } else {
                        block_fwd
                    };
                    let m_lo = b_start.max(local_active_start);
                    for m in (m_lo..b_end).rev() {
                        let lm = m - b_start;
                        let p_recomb = if m + 1 < hmm_len {
                            p_recomb_slice[m + 1]
                        } else {
                            0.0_f32
                        };
                        let p_err = err_sched.at(m);
                        let scale = (1.0_f32 - p_recomb) / last_sum;
                        let bits_m = &alleles_match_bits[m * n_words..(m + 1) * n_words];
                        let fwd_row = &fwd_src[lm * n_states..(lm + 1) * n_states];

                        let (state_sum, bwd_val_sum) = if let Some(weights) = state_weights {
                            bwd_step_with_post_weighted(
                                bits_m,
                                fwd_row,
                                weights,
                                &mut bwd_val[..n_states],
                                &mut cur_p[..n_states],
                                n_states,
                                scale,
                                p_recomb,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        } else {
                            let shift = p_recomb * inv_n_states;
                            bwd_step_with_post(
                                bits_m,
                                fwd_row,
                                &mut bwd_val[..n_states],
                                &mut cur_p[..n_states],
                                n_states,
                                scale,
                                shift,
                                p_err,
                                1.0_f32 - p_err,
                            )
                        };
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
                        } else if let Some(weights) = state_weights {
                            cur_p[..n_states].copy_from_slice(&weights[..n_states]);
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

/// Shared per-haplotype cache reused across sub-window passes so auto-error, jump-prior
/// affinity weights, and PBWT composite mosaics are each computed once per window/chunk.
pub struct ImpSubwindowCache {
    hap_errs: Option<Vec<AtomicU32>>,
    hap_weights: Option<Vec<std::sync::OnceLock<Box<[f32]>>>>,
    hap_mosaics: Option<Vec<std::sync::OnceLock<CachedHapMosaic>>>,
}

impl ImpSubwindowCache {
    /// Allocates lazy caches only when `n_passes > 1`; zero allocation for single-pass windows.
    pub fn new(config: &Config, n_targ_haps: usize, n_passes: usize) -> Self {
        if n_passes <= 1 {
            return Self {
                hap_errs: None,
                hap_weights: None,
                hap_mosaics: None,
            };
        }
        Self {
            hap_errs: config
                .err
                .is_none()
                .then(|| (0..n_targ_haps).map(|_| AtomicU32::new(0)).collect()),
            hap_weights: Some((0..n_targ_haps).map(|_| std::sync::OnceLock::new()).collect()),
            hap_mosaics: Some((0..n_targ_haps).map(|_| std::sync::OnceLock::new()).collect()),
        }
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
        Self::window_state_probs_with_ibs_cached(
            imp_data,
            ibs_haps,
            hmm_range,
            active_clusters,
            None,
        )
    }

    /// Cached variant of [`window_state_probs_with_ibs`] sharing per-haplotype auto-error,
    /// prior weight, and PBWT mosaic estimates across flanked sub-window streaming passes.
    pub fn window_state_probs_with_ibs_cached(
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        cache: Option<&ImpSubwindowCache>,
    ) -> WindowStateProbs {
        let cached_hap_errs = cache.and_then(|c| c.hap_errs.as_deref());
        let cached_hap_weights = cache.and_then(|c| c.hap_weights.as_deref());
        let cached_hap_mosaics = cache.and_then(|c| c.hap_mosaics.as_deref());
        let n_targ_haps = imp_data.n_targ_haps();
        let n_clusters = imp_data.n_clusters();
        let max_states = imp_data.config().imp_states;
        let hap_block_size = if n_targ_haps <= 1 {
            1
        } else if n_targ_haps <= 256 {
            2
        } else if n_targ_haps <= 4096 {
            32
        } else {
            128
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

        let pbwt_opt = ibs_haps.pbwt_ref();
        let single_marker_clusters = imp_data.is_single_marker_clusters();

        let block_bricks: Vec<Vec<BucketBrick>> = {
            let _prof = profiler::guard_imp_baum();
            (0..n_blocks)
                .into_par_iter()
                .map_init(
                    || {
                        (
                            ImpWorkerScratch::new(hmm_len, max_states),
                            BlockStateStaging::new(),
                            PbwtBatchScratch::default(),
                        )
                    },
                    |(scratch, staging, pbwt_batch), b_idx| {
                        let h0 = b_idx * hap_block_size;
                        let h1 = (h0 + hap_block_size).min(n_targ_haps);
                        let block_haps = h1 - h0;
                        let need_mosaics = pbwt_opt.is_some()
                            && n_ref_haps > max_states
                            && cached_hap_mosaics
                                .is_none_or(|c| (h0..h1).any(|h| c[h].get().is_none()));
                        let use_batch_targs =
                            pbwt_opt.is_some() && (need_mosaics || single_marker_clusters);
                        if let Some(pbwt) = pbwt_opt {
                            if need_mosaics {
                                pbwt.run_batch(imp_data, h0..h1, pbwt_batch);
                            } else if single_marker_clusters {
                                pbwt.extract_batch_targs(imp_data, h0..h1, pbwt_batch);
                            }
                        }
                        staging.prepare_block(active_len, block_haps);
                        for lh in 0..block_haps {
                            let (pbwt_picked, pbwt_targ) =
                                if use_batch_targs && let Some(pbwt) = pbwt_opt {
                                    let picked =
                                        pbwt_batch.has_picked().then(|| pbwt_batch.picked_for(lh));
                                    (picked, Some(pbwt_batch.targ_view(pbwt, lh)))
                                } else {
                                    (None, None)
                                };
                            ImpLSBaum::impute_hap_into_staging_with_pbwt(
                                imp_data,
                                ibs_haps,
                                h0 + lh,
                                lh,
                                hmm_range.clone(),
                                active_clusters.clone(),
                                scratch,
                                staging,
                                cached_hap_errs,
                                cached_hap_weights,
                                cached_hap_mosaics,
                                pbwt_picked,
                                pbwt_targ,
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
                            None,
                            None,
                            None,
                            None,
                            None,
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

                        let err_vec: Vec<f32> = (0..hmm_len).map(|lm| err_prob_at(hmm_start + lm)).collect();
                        let prec_vec: Vec<f32> = (0..hmm_len).map(|lm| p_recomb_at(hmm_start + lm)).collect();
                        let mut last_chk_buf = vec![0.0f32; IMP_CHK_STRIDE * n_states];
                        let threshold = CsrStateProbs::threshold(n_states);
                        for direct_fwd in [false, true] {
                            verify_impl(
                                &fwd_full,
                                &mut |cr, cs, bf, cp, np, bv, cc, rc, sp| {
                                    let mut bf_local = if direct_fwd {
                                        vec![0.0f32; hmm_len * n_states]
                                    } else {
                                        bf.to_vec()
                                    };
                                    run_checkpointed_q16_raw_bits(
                                        hmm_len,
                                        n_states,
                                        local_active_start,
                                        local_active_end,
                                        direct_fwd,
                                        max_sp,
                                        threshold,
                                        ErrSchedule::Slice(&err_vec),
                                        &prec_vec,
                                        hmm_bits,
                                        None,
                                        cr,
                                        cs,
                                        &mut bf_local,
                                        &mut last_chk_buf,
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
                                    let mut bf_local = if direct_fwd {
                                        vec![0.0f32; hmm_len * n_states]
                                    } else {
                                        bf.to_vec()
                                    };
                                    portable::run_checkpointed_q16(
                                        hmm_len,
                                        n_states,
                                        n_words,
                                        local_active_start,
                                        local_active_end,
                                        direct_fwd,
                                        max_sp,
                                        threshold,
                                        ErrSchedule::Slice(&err_vec),
                                        &prec_vec,
                                        hmm_bits,
                                        None,
                                        cr,
                                        cs,
                                        &mut bf_local,
                                        &mut last_chk_buf,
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
    }

    #[test]
    fn estimate_hap_err_detects_isolated_errors_not_shared_alleles() {
        let n_clusters = 1_000usize;
        let n_states = 68usize; // spans 2 words with partial tail mask
        let n_words = n_states.div_ceil(64);
        let base_err = 1e-4_f32;

        // Clean haplotype: state 0 matches everywhere -> 0 isolated errors.
        let mut clean = vec![0u64; n_clusters * n_words];
        for m in 0..n_clusters {
            clean[m * n_words] = 1u64; // state 0 matches
        }
        let (est_clean, flanked_clean, errs_clean) =
            estimate_hap_err_with_counts(&clean, n_clusters, n_states, base_err);
        assert_eq!(flanked_clean, n_clusters - 2 * AUTO_ERR_FLANK);
        assert_eq!(errs_clean, 0);
        assert!((est_clean - base_err).abs() < 1e-5, "est_clean={est_clean}");

        // Shared rare allele on state 67 at cluster 500: all states share flanking matches around 500
        // and state 67 matches 500 too -> 0 isolated errors.
        let mut shared = vec![0u64; n_clusters * n_words];
        for m in 0..n_clusters {
            shared[m * n_words] = !0u64;
            shared[m * n_words + 1] = 0b1111; // states 64..=67
        }
        shared[500 * n_words] = 0; // states 0..63 mismatch
        shared[500 * n_words + 1] = 0b1000; // state 67 still matches at 500!
        let (est_shared, _, errs_shared) =
            estimate_hap_err_with_counts(&shared, n_clusters, n_states, base_err);
        assert_eq!(errs_shared, 0);
        assert!((est_shared - base_err).abs() < 1e-5);

        // Inject 5 isolated errors on state 0 (spaced well apart) -> ~0.5% raw * 1.5 scale.
        let mut noisy = clean.clone();
        for m in [100usize, 300, 500, 700, 900] {
            noisy[m * n_words] = 0;
        }
        let (est_noisy, flanked_noisy, errs_noisy) =
            estimate_hap_err_with_counts(&noisy, n_clusters, n_states, base_err);
        assert_eq!(errs_noisy, 5);
        assert_eq!(
            flanked_noisy,
            n_clusters - 2 * AUTO_ERR_FLANK - 5 * 2 * AUTO_ERR_FLANK
        );
        let expected = (5.0 * AUTO_ERR_SCALE + base_err * AUTO_ERR_PRIOR_N)
            / (flanked_noisy as f32 + AUTO_ERR_PRIOR_N);
        assert!((est_noisy - expected).abs() < 1e-6);

        // Small reference panels (or explicit --err > 0.02) must not panic in clamp().
        let (est_high_base, _, _) =
            estimate_hap_err_with_counts(&noisy, n_clusters, n_states, 0.0585_f32);
        assert_eq!(est_high_base, 0.0585_f32);
    }

    #[test]
    fn non_uniform_prior_matches_naive_quadratic_f64() {
        let decode_q16 = |q: u16| -> f32 { (q as f32) / 65535.0 };
        let hmm_len = 80usize;
        let local_active_start = 8usize;
        let local_active_end = 70usize;
        for &n_states in &[5usize, 17, 70] {
            let mut weights_f64 = vec![0.0_f64; n_states];
            let mut w_sum = 0.0_f64;
            for (j, slot) in weights_f64.iter_mut().enumerate() {
                *slot = ((j * 7 + 3) % 19 + 1) as f64;
                w_sum += *slot;
            }
            for w in weights_f64.iter_mut() {
                *w /= w_sum;
            }
            let weights: Vec<f32> = weights_f64.iter().map(|&w| w as f32).collect();
            let err_probs: Vec<f32> = (0..hmm_len)
                .map(|m| 0.001 + 0.001 * ((m % 5) as f32))
                .collect();
            let p_recombs: Vec<f32> = (0..hmm_len)
                .map(|m| if m == 0 { 0.0 } else { 0.02 + 0.015 * ((m % 4) as f32) })
                .collect();

            let mut alleles_match = vec![0u8; hmm_len * n_states];
            for m in 0..hmm_len {
                for j in 0..n_states {
                    alleles_match[m * n_states + j] = u8::from((m * 13 + j * 7 + 2) % 5 != 0);
                }
            }
            let bits = pack_match_bits(hmm_len, n_states, &alleles_match);
            let n_words = n_states.div_ceil(64);
            let chk_blocks = hmm_len.div_ceil(IMP_CHK_STRIDE);
            let mut chk_rows = vec![0.0f32; chk_blocks * n_states];
            let mut chk_sums = vec![0.0f32; chk_blocks];
            let mut block_fwd = vec![0.0f32; IMP_CHK_STRIDE * n_states];
            let mut last_chk_block_fwd = vec![0.0f32; IMP_CHK_STRIDE * n_states];
            let mut cur_post = vec![0.0f32; n_states];
            let mut next_post = vec![0.0f32; n_states];
            let mut bwd_val = vec![0.0f32; n_states];
            let mut csr_cands = Vec::new();
            let mut rev_q16 = Vec::new();
            let mut spans = vec![(0u32, 0u32); local_active_end - local_active_start];

            run_checkpointed_q16_raw_bits(
                hmm_len,
                n_states,
                local_active_start,
                local_active_end,
                false,
                None,
                0.0,
                ErrSchedule::Slice(&err_probs),
                &p_recombs,
                &bits,
                Some(&weights),
                &mut chk_rows,
                &mut chk_sums,
                &mut block_fwd,
                &mut last_chk_block_fwd,
                &mut cur_post,
                &mut next_post,
                &mut bwd_val,
                &mut csr_cands,
                &mut rev_q16,
                &mut spans,
            );

            // Brute-force O(K^2 * M) f64 forward-backward reference
            let mut fwd = vec![vec![0.0_f64; n_states]; hmm_len];
            for j in 0..n_states {
                let pe = err_probs[0] as f64;
                let em = if alleles_match[j] != 0 { 1.0 - pe } else { pe };
                fwd[0][j] = weights_f64[j] * em;
            }
            let s0: f64 = fwd[0].iter().sum();
            for v in fwd[0].iter_mut() {
                *v /= s0;
            }
            for m in 1..hmm_len {
                let pr = p_recombs[m] as f64;
                let pe = err_probs[m] as f64;
                for j in 0..n_states {
                    let mut tr = 0.0_f64;
                    for (i, &fi) in fwd[m - 1].iter().enumerate() {
                        let t_ij = (if i == j { 1.0 - pr } else { 0.0 }) + pr * weights_f64[j];
                        tr += fi * t_ij;
                    }
                    let em = if alleles_match[m * n_states + j] != 0 {
                        1.0 - pe
                    } else {
                        pe
                    };
                    fwd[m][j] = tr * em;
                }
                let sm: f64 = fwd[m].iter().sum();
                for v in fwd[m].iter_mut() {
                    *v /= sm;
                }
            }
            let mut bwd = vec![vec![1.0_f64; n_states]; hmm_len];
            for m in (0..(hmm_len - 1)).rev() {
                let pr = p_recombs[m + 1] as f64;
                let pe = err_probs[m + 1] as f64;
                for i in 0..n_states {
                    let mut acc = 0.0_f64;
                    for j in 0..n_states {
                        let t_ij = (if i == j { 1.0 - pr } else { 0.0 }) + pr * weights_f64[j];
                        let em = if alleles_match[(m + 1) * n_states + j] != 0 {
                            1.0 - pe
                        } else {
                            pe
                        };
                        acc += t_ij * em * bwd[m + 1][j];
                    }
                    bwd[m][i] = acc;
                }
                let bm: f64 = bwd[m].iter().sum();
                for v in bwd[m].iter_mut() {
                    *v /= bm;
                }
            }

            // Compare posteriors at every active cluster
            for m in local_active_start..local_active_end {
                let (st, cnt) = spans[m - local_active_start];
                assert_eq!(cnt as usize, n_states);
                let mut post_ref = vec![0.0_f64; n_states];
                let mut ps = 0.0_f64;
                for j in 0..n_states {
                    post_ref[j] = fwd[m][j] * bwd[m][j];
                    ps += post_ref[j];
                }
                for &(j_u32, p0_q16, _) in &rev_q16[st as usize..(st + cnt) as usize] {
                    let p_simd = decode_q16(p0_q16) as f64;
                    let p_ref = post_ref[j_u32 as usize] / ps;
                    assert!(
                        (p_simd - p_ref).abs() < 2e-4,
                        "mismatch n_states={n_states} m={m} j={j_u32}: simd={p_simd} ref={p_ref}"
                    );
                }
            }

            // Also verify uniform 1/K weights match state_weights=None within Q16 rounding (2e-5).
            let uni_weights = vec![1.0_f32 / (n_states as f32); n_states];
            let mut rev_uni_w = Vec::new();
            let mut rev_uni_none = Vec::new();
            let mut sp1 = vec![(0u32, 0u32); local_active_end - local_active_start];
            let mut sp2 = vec![(0u32, 0u32); local_active_end - local_active_start];
            let _ = n_words;
            run_checkpointed_q16_raw_bits(
                hmm_len,
                n_states,
                local_active_start,
                local_active_end,
                false,
                None,
                0.0,
                ErrSchedule::Slice(&err_probs),
                &p_recombs,
                &bits,
                Some(&uni_weights),
                &mut chk_rows,
                &mut chk_sums,
                &mut block_fwd,
                &mut last_chk_block_fwd,
                &mut cur_post,
                &mut next_post,
                &mut bwd_val,
                &mut csr_cands,
                &mut rev_uni_w,
                &mut sp1,
            );
            run_checkpointed_q16_raw_bits(
                hmm_len,
                n_states,
                local_active_start,
                local_active_end,
                false,
                None,
                0.0,
                ErrSchedule::Slice(&err_probs),
                &p_recombs,
                &bits,
                None,
                &mut chk_rows,
                &mut chk_sums,
                &mut block_fwd,
                &mut last_chk_block_fwd,
                &mut cur_post,
                &mut next_post,
                &mut bwd_val,
                &mut csr_cands,
                &mut rev_uni_none,
                &mut sp2,
            );
            assert_eq!(sp1, sp2);
            for (&(j1, a1, b1), &(j2, a2, b2)) in rev_uni_w.iter().zip(rev_uni_none.iter()) {
                assert_eq!(j1, j2);
                assert!((decode_q16(a1) - decode_q16(a2)).abs() <= 2e-5);
                assert!((decode_q16(b1) - decode_q16(b2)).abs() <= 2e-5);
            }
        }

        // Verify mismatch-bit weight computation matches direct match-bit counting.
        let mut mm_counts = Vec::new();
        let mut w_from_mm = Vec::new();
        let hmm_m = 40usize;
        let k_states = 70usize;
        let n_w = k_states.div_ceil(64);
        let mut raw_bits = vec![0u64; hmm_m * n_w];
        for m in 0..hmm_m {
            for j in 0..k_states {
                if (m * 11 + j * 5) % 9 != 0 {
                    raw_bits[m * n_w + (j >> 6)] |= 1u64 << (j & 63);
                }
            }
        }
        compute_prior_weights_from_bits(&raw_bits, hmm_m, k_states, &mut mm_counts, &mut w_from_mm);
        let mut match_counts = vec![0u32; k_states];
        for m in 0..hmm_m {
            for j in 0..k_states {
                if ((raw_bits[m * n_w + (j >> 6)] >> (j & 63)) & 1) != 0 {
                    match_counts[j] += 1;
                }
            }
        }
        let mean_m = match_counts.iter().map(|&c| c as f64).sum::<f64>() / (k_states as f64);
        let var_m = match_counts
            .iter()
            .map(|&c| {
                let d = (c as f64) - mean_m;
                d * d
            })
            .sum::<f64>()
            / (k_states as f64);
        let std_m = var_m.sqrt().max(1e-3);
        let raw_ref: Vec<f64> = match_counts
            .iter()
            .map(|&c| (0.5 * ((c as f64) - mean_m) / std_m).clamp(-3.0, 3.0).exp())
            .collect();
        let s_ref: f64 = raw_ref.iter().sum();
        for (j, &wf) in w_from_mm.iter().enumerate() {
            let wr = (raw_ref[j] / s_ref) as f32;
            assert!((wf - wr).abs() < 1e-6, "j={j} wf={wf} wr={wr}");
        }
    }

    #[test]
    fn batched_window_state_probs_matches_unbatched_state_probs_bit_for_bit() {
        use crate::core::{
            ChromIds, Config, GeneticMap, HaplotypeMatrix, ImpIbsMode, MarkerIndices,
            MarkerTable, RefPanel, RefRecord, SampleTable, Window,
        };
        use crate::imp::state_probs::StateProbsAccess;
        use std::sync::Arc;

        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let n_markers = 210usize;
        let mut markers = MarkerTable::new();
        let mut n_als = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let alts: &[&str] = if m % 19 == 3 {
                n_als.push(3usize);
                &["G", "T"]
            } else {
                n_als.push(2usize);
                &["G"]
            };
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", alts, None)
                .unwrap();
        }
        let markers = Arc::new(markers);

        let n_ref_samples = 40usize;
        let n_ref_haps = n_ref_samples * 2;
        let mut rng = fastrand::Rng::with_seed(7777);
        let mut records = Vec::with_capacity(n_markers);
        for &na in &n_als {
            let col: Vec<u8> = (0..n_ref_haps).map(|_| rng.usize(0..na) as u8).collect();
            records.push(RefRecord::dense_from_alleles(na as u16, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("R{i}")).collect())
                .unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        // 140 target samples = 280 haps -> exercises hap_block_size = 32 across multiple blocks.
        let n_targ_samples = 140usize;
        let n_targ_haps = n_targ_samples * 2;
        let targ_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect())
                .unwrap(),
        );
        let mut flat_targ = Vec::with_capacity(n_markers * n_targ_haps);
        for (m, &na) in n_als.iter().enumerate() {
            for h in 0..n_targ_haps {
                let val = if (m / 25 + h) % 2 == 0 {
                    ref_gt.allele(m, h % n_ref_haps)
                } else {
                    rng.usize(0..na) as u8
                };
                flat_targ.push(val);
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let indices = MarkerIndices::new(&vec![true; n_markers], n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();
        let cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 32,
            imp_segment: 6.0,
            imp_step: 0.05,
            cluster: 0.0,
            seed: 12345,
            ..Default::default()
        };
        let imp_data = ImpData::new(&cfg, &window, &phased_targ).unwrap();
        let ibs = ImpIbs::new(&imp_data);
        let n_clusters = imp_data.n_clusters();

        // 1. Single-pass batched window_state_probs vs unbatched ImpLS::state_probs.
        let unbatched = ImpLS::state_probs(&imp_data);
        let batched = ImpLS::window_state_probs_with_ibs_cached(
            &imp_data,
            &ibs,
            0..n_clusters,
            0..n_clusters,
            None,
        );
        for m in 0..n_clusters {
            let b_handle = batched.acquire_cluster(m);
            for (h, u_sp_h) in unbatched.iter().enumerate().take(n_targ_haps) {
                let mut u_entries: Vec<(u32, u32, u32)> = Vec::new();
                u_sp_h.for_each_state(m, |rh, p0, p1| {
                    u_entries.push((rh, p0.to_bits(), p1.to_bits()));
                });
                let mut b_entries: Vec<(u32, u32, u32)> = Vec::new();
                b_handle.for_each_state(h, |rh, p0, p1| {
                    b_entries.push((rh, p0.to_bits(), p1.to_bits()));
                });
                assert_eq!(b_entries, u_entries, "single-pass mismatch at m={m} h={h}");
            }
        }

        // 2. 3-pass sub-window batched vs 3-pass unbatched with ImpSubwindowCache.
        let passes = [
            (0usize..90usize, 0usize..70usize),
            (50usize..160usize, 70usize..140usize),
            (120usize..n_clusters, 140usize..n_clusters),
        ];
        let cache_b = ImpSubwindowCache::new(&cfg, n_targ_haps, passes.len());
        let cache_u = ImpSubwindowCache::new(&cfg, n_targ_haps, passes.len());
        for (hmm_rng, emit_rng) in passes {
            let b_sp = ImpLS::window_state_probs_with_ibs_cached(
                &imp_data,
                &ibs,
                hmm_rng.clone(),
                emit_rng.clone(),
                Some(&cache_b),
            );

            let mut staging_u = BlockStateStaging::new();
            staging_u.prepare_block(emit_rng.len(), n_targ_haps);
            let mut scratch_u = ImpWorkerScratch::new(hmm_rng.len(), cfg.imp_states);
            for h in 0..n_targ_haps {
                ImpLSBaum::impute_hap_into_staging_cached(
                    &imp_data,
                    &ibs,
                    h,
                    h,
                    hmm_rng.clone(),
                    emit_rng.clone(),
                    &mut scratch_u,
                    &mut staging_u,
                    cache_u.hap_errs.as_deref(),
                    cache_u.hap_weights.as_deref(),
                    cache_u.hap_mosaics.as_deref(),
                );
            }
            let bricks_u = staging_u.into_bucket_bricks(n_targ_haps, emit_rng.len(), n_ref_haps);
            let u_sp = WindowStateProbs::from_block_bricks(
                n_targ_haps,
                n_clusters,
                emit_rng.clone(),
                n_targ_haps,
                vec![bricks_u],
            );
            for m in emit_rng.clone() {
                let b_handle = b_sp.acquire_cluster(m);
                let u_handle = u_sp.acquire_cluster(m);
                for h in 0..n_targ_haps {
                    let mut u_entries: Vec<(u32, u32, u32)> = Vec::new();
                    u_handle.for_each_state(h, |rh, p0, p1| {
                        u_entries.push((rh, p0.to_bits(), p1.to_bits()));
                    });
                    let mut b_entries: Vec<(u32, u32, u32)> = Vec::new();
                    b_handle.for_each_state(h, |rh, p0, p1| {
                        b_entries.push((rh, p0.to_bits(), p1.to_bits()));
                    });
                    assert_eq!(b_entries, u_entries, "3-pass mismatch at m={m} h={h}");
                }
            }
        }
    }
}
