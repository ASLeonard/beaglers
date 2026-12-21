#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::needless_borrow,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]
//! Continuous-GL Li & Stephens HMM engine (`ls_gl`) supporting:
//! - Auto-dispatch Path A: Exact all-panel symmetric diploid L&S forward-backward
//!   (`ref_panel` with `H_ref <= 192` and `gl_ref_dag || n_samples <= 1`) with
//!   `STRIDE = 64/128` checkpointing, Baum-Welch `(lambda, mu)` EM, and exact
//!   antisymmetric pairwise het phasing (`gamma` message, zero MC variance).
//! - Auto-dispatch Path B: General two-stage PBWT + continuous-GL L&S (ref-free,
//!   unified `targ ∪ ref` with leave-self-out, or chunked `--gl-ref-dag` ref-only)
//!   with:
//!   - 6-iter HWE-EM + soft-HWE PBWT initialization returning `mean_e_single`,
//!   - Jacobi-double-buffered mate-conditioned haploid Gibbs (`K_gibbs = 128`,
//!     SIMD `hmm` kernels, adaptive `12..20` iterations, 4-iter data-derived
//!     burn-in uncertainty floor) + exact 2-state `{stay, swap}` block-swap move,
//!   - genetic-distance-aware `PbwtStepMosaicPlan` (dense informative-marker
//!     checkpoints, `>= 1.25 cM` residence, `0` seams on `<= 1.25 cM`) with
//!     upper-triangular symmetric diploid `SymWorkspace` (`K_SYM = 64`,
//!     `K_SYM_REF = 72`), exact independent seam-reset transitions (forward,
//!     backward, and antisymmetric `gamma`, skipping EM switches on seams), and
//!     Bayes deconvolution with diploid Cromwell floor,
//!   - post-Gibbs exact diploid EM refinement on a centered `<= 4,096`-marker
//!     subrange (`mu` reset to `base_mu`), and
//!   - streaming 3-snapshot post-EM Rao-Blackwellized polish (`Replace`,
//!     `Blend(2.0 / 3.0)`, `Blend(0.5)` with linear 1:2:3 weights).

use crate::core::{
    BeagleRng, Config, GeneticMap, MarkerMap, MarkerTable, Pedigree, RefPanel, genotype_index,
};
use crate::gl::consensus::{
    GV_MULTI_BIT, GenotypeValues, HapPair, decode_bi_q16, encode_bi_q16,
};
use crate::gl::gl_view::GlView;
use crate::gl::ls_pool::{
    BitHapPool, MosaicBuffer, PbwtDonorPlan, PbwtSpanPolicy, PbwtStepMosaicPlan,
    gl_observation_info_fraction, init_haps_from_gl_pbwt_with_stats, splitmix64,
};
use crate::phase::em::ParamEstimates;
use crate::phase::hmm;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::ops::Range;
use std::time::Instant;

const EXACT_SYM_MAX_HAPS: usize = 192;
const SYM_FULL_POOL_MAX_HAPS: usize = 96;
const K_GIBBS: usize = 128;
const K_SYM: usize = 64;
const K_SYM_EM: usize = 48;
const K_SYM_REF: usize = 72;
const MIN_GIBBS_ITERS: usize = 12;
const MAX_GIBBS_ITERS: usize = 20;
const MAX_GIBBS_EM_SAMPLES: usize = 64;
const EM_REL_TOL_LAMBDA: f32 = 0.02;
const EM_REL_TOL_MU: f32 = 0.04;
const EM_STABLE_ITERS: usize = 2;
const N_DIP_EM_ITERS: usize = 4;
const POOL_CONSENSUS_DRAWS: usize = 3;
const MAX_DIP_EM_SAMPLES: usize = 32;
const MAX_DIP_EM_MARKERS: usize = 4_096;
const MAX_SYM_EM_ITERS: usize = 8;
const MAX_SYM_EM_SAMPLES: usize = 32;
const EM_REL_TOL_3PCT: f32 = 0.03;
const CHK_STRIDE_DEFAULT: usize = 64;
const CHK_STRIDE_LONG: usize = 128;
const LONG_WINDOW_MARKERS: usize = 32_768;
const LAMBDA_MIN: f32 = 1e-4;
const LAMBDA_MAX: f32 = 500.0;
const MU_MIN: f32 = 5e-5;
const MU_MAX: f32 = 0.05;
const HARD_GT_MIN_ERR: f32 = 1e-4;
const CONF_HET_PROB: f32 = 0.8;
const GAMMA_RESCALE_LO: f32 = 1e-18;
const GAMMA_RESCALE_HI: f32 = 1e18;
const TWO_TIER_EPS: f32 = 1e-6;
const EM_PRIOR_COPIES: f64 = 200.0;

#[derive(Clone, Copy, Debug)]
struct MuPair {
    sub: f32,
    len: f32,
}

impl MuPair {
    #[inline]
    fn uniform(mu: f32) -> Self {
        Self { sub: mu, len: mu }
    }

    #[inline]
    fn at(self, is_snp: bool) -> f32 {
        if is_snp { self.sub } else { self.len }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SymEmStats {
    mc_ref_sub: f64,
    ms_ref_sub: f64,
    mc_ref_len: f64,
    ms_ref_len: f64,
    mc_targ_sub: f64,
    ms_targ_sub: f64,
    mc_targ_len: f64,
    ms_targ_len: f64,
    sw_dist: f64,
    sw_sum: f64,
}

fn build_is_point_snp(markers: &MarkerTable) -> Vec<bool> {
    (0..markers.len())
        .map(|m| {
            markers.n_alleles(m) == 2
                && markers.ref_allele(m).len() == 1
                && markers.alt_raw(m).len() == 1
                && markers.alt_raw(m) != "."
        })
        .collect()
}

fn eb_shrink_mu(rows: &mut [(f64, f64)], prior_mu: f32, floor_mu: f32) -> f32 {
    let lo = floor_mu.max(MU_MIN);
    if rows.is_empty() {
        return prior_mu.clamp(lo, MU_MAX);
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
    let mut sum_w = 0.0_f64;
    let mut sum_p = 0.0_f64;
    for &(w, p_sum) in rows.iter() {
        sum_w += w;
        sum_p += p_sum;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() || !sum_p.is_finite() {
        return prior_mu.clamp(lo, MU_MAX);
    }
    (((sum_p + EM_PRIOR_COPIES * (prior_mu as f64)) / (sum_w + EM_PRIOR_COPIES)) as f32)
        .clamp(lo, MU_MAX)
}

#[inline]
fn is_flat_l_raw(l_raw: [f32; 3]) -> bool {
    (l_raw[0] - 1.0).abs() <= 1e-6
        && (l_raw[1] - 1.0).abs() <= 1e-6
        && (l_raw[2] - 1.0).abs() <= 1e-6
}

#[inline]
fn is_flat_bi(em: &BiEm) -> bool {
    em.hard_gt.is_none() && is_flat_l_raw(em.l_raw)
}

#[inline]
fn is_flat_bi_tt(em: &BiEmTwoTier) -> bool {
    em.hard_gt.is_none() && is_flat_l_raw(em.l_raw)
}

#[inline]
fn is_informative_bi(l_raw: [f32; 3]) -> bool {
    let max_v = l_raw[0].max(l_raw[1]).max(l_raw[2]);
    let min_v = l_raw[0].min(l_raw[1]).min(l_raw[2]);
    max_v > 0.0 && (max_v - min_v) > 1e-5 * max_v
}

#[inline]
fn is_informative_slice(l_raw: &[f32]) -> bool {
    let mut max_v = 0.0_f32;
    let mut min_v = f32::INFINITY;
    for &v in l_raw {
        if v > max_v {
            max_v = v;
        }
        if v < min_v {
            min_v = v;
        }
    }
    max_v > 0.0 && min_v.is_finite() && (max_v - min_v) > 1e-5 * max_v
}

#[derive(Clone, Copy, PartialEq)]
enum GvWriteMode {
    None,
    Replace,
    Blend(f32),
}

enum AlleleSource<'a> {
    Pool(&'a BitHapPool, &'a [u32]),
    Mosaic(&'a MosaicBuffer),
}

impl AlleleSource<'_> {
    #[inline]
    fn splice_mask_at(&self, m: usize) -> u128 {
        match self {
            AlleleSource::Pool(_, _) => 0,
            AlleleSource::Mosaic(mb) => mb.splice_mask_at(m),
        }
    }
}

#[inline]
fn sample_seed(iter_seed: i64, sample: usize, tag: u64) -> i64 {
    splitmix64((iter_seed as u64) ^ (sample as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ tag)
        as i64
}

#[inline]
fn chk_stride(n_markers: usize) -> usize {
    if n_markers > LONG_WINDOW_MARKERS {
        CHK_STRIDE_LONG
    } else {
        CHK_STRIDE_DEFAULT
    }
}

#[inline]
fn compute_min_lr(config: &Config) -> f32 {
    (1.0_f64 / (config.maxlr.max(1.0) as f64)).clamp(1e-6, 0.05) as f32
}

#[inline]
fn effective_min_lr(base_min_lr: f32, mu: f32) -> f32 {
    base_min_lr.min(0.1_f32 * mu).clamp(1e-7, 0.05)
}

#[inline]
fn effective_diploid_min_lr(base_min_lr: f32, mu: f32) -> f32 {
    base_min_lr.min(0.05_f32 * mu * mu).clamp(1e-12, 0.05)
}

#[inline]
fn initial_lambda(config: &Config, n_haps: usize) -> f32 {
    (0.04_f32 * config.ne / (n_haps.max(2) as f32)).clamp(LAMBDA_MIN, LAMBDA_MAX)
}

#[inline]
fn em_step_converged(
    prev_l: f32,
    cur_l: f32,
    prev_m: f32,
    cur_m: f32,
    tol_l: f32,
    tol_m: f32,
) -> bool {
    (cur_l - prev_l).abs() <= tol_l * prev_l && (cur_m - prev_m).abs() <= tol_m * prev_m
}

#[inline]
fn burn_in_mu(mu: f32, mean_e_single: f32, it: usize) -> f32 {
    let burn_floor = if it < 4 {
        (0.12_f32 * mean_e_single * 0.5_f32.powi(it as i32)).clamp(0.0, 0.025)
    } else {
        0.0
    };
    mu.max(burn_floor)
}

#[inline]
fn total_cm_span(gen_dist: &[f32]) -> f32 {
    gen_dist
        .iter()
        .skip(1)
        .copied()
        .filter(|d| d.is_finite() && *d > 0.0)
        .sum::<f32>()
        .max(1e-4)
}

#[inline]
fn adjust_em_mu(cur_mu: f32, obs_pm: f32, f_obs: f32, has_ref: bool) -> f32 {
    let eff = if !has_ref && obs_pm > cur_mu {
        let f = f_obs.clamp(0.02, 1.0);
        f * obs_pm + (1.0 - f) * cur_mu
    } else {
        obs_pm
    };
    eff.clamp(MU_MIN, MU_MAX)
}

#[inline]
fn adjust_em_lambda(
    ri: f32,
    base_lambda: f32,
    f_obs: f32,
    n_markers: usize,
    total_cm: f32,
    has_ref: bool,
) -> f32 {
    let f = f_obs.clamp(0.02, 1.0);
    let info_per_cm = (f * (n_markers as f32)) / total_cm.max(1e-4);
    let nyquist_prior = info_per_cm / 64.0_f32;
    let cap_l = if has_ref { 7.5_f32 } else { 5.5_f32 };
    let prior_l = base_lambda.min(nyquist_prior).min(cap_l);
    let max_l = (info_per_cm / 48.0_f32).max(cap_l);
    let eff = if ri < prior_l {
        ri.powf(f) * prior_l.powf(1.0 - f)
    } else {
        ri.min(max_l)
    };
    eff.clamp(LAMBDA_MIN, LAMBDA_MAX)
}

fn centered_em_range(n_markers: usize) -> Range<usize> {
    if n_markers <= MAX_DIP_EM_MARKERS {
        0..n_markers
    } else {
        let start = (n_markers - MAX_DIP_EM_MARKERS) / 2;
        start..start + MAX_DIP_EM_MARKERS
    }
}

fn compute_gen_dist(markers: &MarkerTable, gen_map: &GeneticMap) -> Vec<f32> {
    let n = markers.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    if let Ok(mm) = MarkerMap::create(gen_map, markers) {
        return mm.gen_dist().to_vec();
    }
    // Fallback when all markers share the same physical position (degenerate window).
    let mut gd = vec![1e-6_f32; n];
    gd[0] = 0.0;
    gd
}

fn compute_p_recomb(gen_dist: &[f32], lambda: f32) -> Vec<f32> {
    let n = gen_dist.len();
    let mut pr = vec![0.0_f32; n];
    let c = -(lambda.clamp(LAMBDA_MIN, LAMBDA_MAX) as f64);
    for m in 1..n {
        let p = -(c * (gen_dist[m] as f64)).exp_m1() as f32;
        pr[m] = p.clamp(1e-8, 0.49);
    }
    pr
}

fn deterministic_em_samples(n_samples: usize, max_em: usize, seed: i64) -> Vec<usize> {
    if n_samples == 0 || max_em == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..n_samples).collect();
    if n_samples > max_em {
        let mut rng = BeagleRng::new(seed);
        rng.shuffle_prefix(&mut idx, max_em);
        idx.truncate(max_em);
    }
    idx
}

fn deterministic_weighted_p_mismatch(rows: &mut [(f64, f64)]) -> Option<f32> {
    rows.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
    let mut sum_w = 0.0_f64;
    let mut sum_p = 0.0_f64;
    for &(w, p_sum) in rows.iter() {
        sum_w += w;
        sum_p += p_sum;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() || !sum_p.is_finite() {
        None
    } else {
        Some((sum_p / sum_w) as f32)
    }
}

#[inline]
fn hard_gt_info(gl: &GlView<'_>, m: usize, s: usize) -> Option<(u8, u8, bool)> {
    let o1 = gl.allele1(m, s);
    let o2 = gl.allele2(m, s);
    if o1 >= 0 && o2 >= 0 {
        Some((o1 as u8, o2 as u8, gl.is_phased(m, s)))
    } else {
        None
    }
}

/// Biallelic emission for homogeneous template pairs `(s1, s2)` plus floored raw likelihoods.
#[derive(Clone, Copy)]
struct BiEm {
    /// Floored, max-normalized raw likelihoods `[L'(0,0), L'(0,1), L'(1,1)]`.
    l_raw: [f32; 3],
    /// Symmetrized template emission `[em_s(0,0), em_s(0,1), em_s(1,1)]` for unordered DP.
    l_sym: [f32; 3],
    /// Present for `overlap_haps` and known `gtgl=` genotypes `(obs1, obs2, phased)`.
    hard_gt: Option<(u8, u8, bool)>,
}

/// Biallelic two-tier emission `M(e1) * L_raw * M(e2)^T` for `(rr, rt, tt)`.
#[derive(Clone, Copy)]
struct BiEmTwoTier {
    l_raw: [f32; 3],
    /// `[00, 01, 10, 11]` for `rr` (`(mu_ref, mu_ref)`).
    lt_rr: [f32; 4],
    /// `[00, 01, 10, 11]` for `rt` (`(mu_ref, mu_targ)` — copy 0 is ref, copy 1 is targ).
    lt_rt: [f32; 4],
    /// `[00, 01, 10, 11]` for `tt` (`(mu_targ, mu_targ)`).
    lt_tt: [f32; 4],
    hard_gt: Option<(u8, u8, bool)>,
}

#[inline]
fn convolve_bi_het(l_raw: [f32; 3], e1: f32, e2: f32) -> [f32; 4] {
    let f1 = 1.0_f32 - e1;
    let f2 = 1.0_f32 - e2;
    let f1f2 = f1 * f2;
    let f1e2 = f1 * e2;
    let e1f2 = e1 * f2;
    let e1e2 = e1 * e2;
    let [l00, l01, l11] = l_raw;
    [
        f1f2 * l00 + (f1e2 + e1f2) * l01 + e1e2 * l11,
        f1e2 * l00 + (f1f2 + e1e2) * l01 + e1f2 * l11,
        e1f2 * l00 + (f1f2 + e1e2) * l01 + f1e2 * l11,
        e1e2 * l00 + (f1e2 + e1f2) * l01 + f1f2 * l11,
    ]
}

#[inline]
fn hard_bi_het(o1: u8, o2: u8, phased: bool, e1: f32, e2: f32) -> [f32; 4] {
    let f1 = 1.0_f32 - e1;
    let f2 = 1.0_f32 - e2;
    let p_pair = |x: u8, y: u8, a1: u8, a2: u8| -> f32 {
        (if x == a1 { f1 } else { e1 }) * (if y == a2 { f2 } else { e2 })
    };
    if o1 == o2 || phased {
        [
            p_pair(o1, o2, 0, 0),
            p_pair(o1, o2, 0, 1),
            p_pair(o1, o2, 1, 0),
            p_pair(o1, o2, 1, 1),
        ]
    } else {
        [
            p_pair(o1, o2, 0, 0) + p_pair(o2, o1, 0, 0),
            p_pair(o1, o2, 0, 1) + p_pair(o2, o1, 0, 1),
            p_pair(o1, o2, 1, 0) + p_pair(o2, o1, 1, 0),
            p_pair(o1, o2, 1, 1) + p_pair(o2, o1, 1, 1),
        ]
    }
}

#[inline]
fn build_bi_em(gl: &GlView<'_>, m: usize, s: usize, mu: f32, eff_min_lr: f32) -> BiEm {
    if let Some((o1, o2, phased)) = hard_gt_info(gl, m, s) {
        let err = mu.max(HARD_GT_MIN_ERR);
        let [t00, t01, t10, t11] = hard_bi_het(o1, o2, phased, err, err);
        let l_raw = match (o1, o2) {
            (0, 0) => [1.0, 0.0, 0.0],
            (1, 1) => [0.0, 0.0, 1.0],
            _ => [0.0, 1.0, 0.0],
        };
        return BiEm {
            l_raw,
            l_sym: [t00, 0.5 * (t01 + t10), t11],
            hard_gt: Some((o1, o2, phased)),
        };
    }

    let [r00, r01, _r10, r11] = gl.biallelic_gl_4(m, s).unwrap_or_else(|| {
        [
            gl.gl(m, s, 0, 0),
            gl.gl(m, s, 0, 1),
            gl.gl(m, s, 1, 0),
            gl.gl(m, s, 1, 1),
        ]
    });
    let max_l = r00.max(r01).max(r11);
    let l_raw = if max_l > 0.0 && max_l.is_finite() {
        let inv = 1.0_f32 / max_l;
        [
            (r00 * inv).max(eff_min_lr),
            (r01 * inv).max(eff_min_lr),
            (r11 * inv).max(eff_min_lr),
        ]
    } else {
        [1.0, 1.0, 1.0]
    };
    let [lt00, lt01, _lt10, lt11] = convolve_bi_het(l_raw, mu, mu);
    BiEm {
        l_raw,
        l_sym: [lt00, lt01, lt11],
        hard_gt: None,
    }
}

#[inline]
fn build_bi_em_two_tier(
    gl: &GlView<'_>,
    m: usize,
    s: usize,
    mu_ref: f32,
    mu_targ: f32,
    eff_min_lr: f32,
) -> BiEmTwoTier {
    if let Some((o1, o2, phased)) = hard_gt_info(gl, m, s) {
        let er = mu_ref.max(HARD_GT_MIN_ERR);
        let et = mu_targ.max(HARD_GT_MIN_ERR);
        let l_raw = match (o1, o2) {
            (0, 0) => [1.0, 0.0, 0.0],
            (1, 1) => [0.0, 0.0, 1.0],
            _ => [0.0, 1.0, 0.0],
        };
        return BiEmTwoTier {
            l_raw,
            lt_rr: hard_bi_het(o1, o2, phased, er, er),
            lt_rt: hard_bi_het(o1, o2, phased, er, et),
            lt_tt: hard_bi_het(o1, o2, phased, et, et),
            hard_gt: Some((o1, o2, phased)),
        };
    }

    let [r00, r01, _r10, r11] = gl.biallelic_gl_4(m, s).unwrap_or_else(|| {
        [
            gl.gl(m, s, 0, 0),
            gl.gl(m, s, 0, 1),
            gl.gl(m, s, 1, 0),
            gl.gl(m, s, 1, 1),
        ]
    });
    let max_l = r00.max(r01).max(r11);
    let l_raw = if max_l > 0.0 && max_l.is_finite() {
        let inv = 1.0_f32 / max_l;
        [
            (r00 * inv).max(eff_min_lr),
            (r01 * inv).max(eff_min_lr),
            (r11 * inv).max(eff_min_lr),
        ]
    } else {
        [1.0, 1.0, 1.0]
    };
    BiEmTwoTier {
        l_raw,
        lt_rr: convolve_bi_het(l_raw, mu_ref, mu_ref),
        lt_rt: convolve_bi_het(l_raw, mu_ref, mu_targ),
        lt_tt: convolve_bi_het(l_raw, mu_targ, mu_targ),
        hard_gt: None,
    }
}

/// Deconvolves unordered biallelic template posteriors `[q00, q01, q11]` back to true
/// genotype posteriors `[p00, p01, p11]` and expected mutations in `[0, 2]`.
#[inline]
fn deconvolve_bi(q: [f32; 3], em: &BiEm, mu: f32) -> ([f32; 3], f32) {
    if let Some((o1, o2, _)) = em.hard_gt {
        let p = match (o1, o2) {
            (0, 0) => [1.0, 0.0, 0.0],
            (1, 1) => [0.0, 0.0, 1.0],
            _ => [0.0, 1.0, 0.0],
        };
        return (p, 0.0);
    }

    let lt00 = em.l_sym[0];
    let lt01 = em.l_sym[1];
    let lt11 = em.l_sym[2];
    let r00 = if lt00 > 0.0 { q[0] / lt00 } else { 0.0 };
    let r01 = if lt01 > 0.0 { q[1] / lt01 } else { 0.0 };
    let r11 = if lt11 > 0.0 { q[2] / lt11 } else { 0.0 };

    let f = 1.0_f32 - mu;
    let e = mu;
    let ff = f * f;
    let ef = e * f;
    let ee = e * e;

    let l00 = em.l_raw[0];
    let l01 = em.l_raw[1];
    let l11 = em.l_raw[2];

    let p00 = l00 * (ff * r00 + ef * r01 + ee * r11);
    let p01 = l01 * (2.0 * ef * (r00 + r11) + (ff + ee) * r01);
    let p11 = l11 * (ee * r00 + ef * r01 + ff * r11);
    let sum = p00 + p01 + p11;
    let gp = if sum > 0.0 && sum.is_finite() {
        let inv = 1.0_f32 / sum;
        [p00 * inv, p01 * inv, p11 * inv]
    } else {
        [1.0 / 3.0; 3]
    };

    let q_sum = q[0] + q[1] + q[2];
    let e_mut = if q_sum > 0.0 && q_sum.is_finite() {
        let m00 = 2.0 * e * (f * l01 + e * l11) * r00;
        let m01 = (ef * (l00 + l11) + 2.0 * ee * l01) * r01;
        let m11 = 2.0 * e * (f * l01 + e * l00) * r11;
        ((m00 + m01 + m11) / q_sum).clamp(0.0, 2.0)
    } else {
        0.0
    };
    (gp, e_mut)
}

#[inline]
fn accum_bi_het_deconv(
    q: [f32; 4],
    lt: [f32; 4],
    l_raw: [f32; 3],
    e1: f32,
    e2: f32,
    p_acc: &mut [f64; 3],
    want_c1_mut: bool,
    want_c2_mut: bool,
) -> (f64, f64) {
    let r = [
        if lt[0] > 0.0 { q[0] / lt[0] } else { 0.0 } as f64,
        if lt[1] > 0.0 { q[1] / lt[1] } else { 0.0 } as f64,
        if lt[2] > 0.0 { q[2] / lt[2] } else { 0.0 } as f64,
        if lt[3] > 0.0 { q[3] / lt[3] } else { 0.0 } as f64,
    ];
    let e1 = e1 as f64;
    let e2 = e2 as f64;
    let f1 = 1.0 - e1;
    let f2 = 1.0 - e2;
    let f1f2 = f1 * f2;
    let f1e2 = f1 * e2;
    let e1f2 = e1 * f2;
    let e1e2 = e1 * e2;
    let l00 = l_raw[0] as f64;
    let l01 = l_raw[1] as f64;
    let l11 = l_raw[2] as f64;

    p_acc[0] += l00 * (f1f2 * r[0] + f1e2 * r[1] + e1f2 * r[2] + e1e2 * r[3]);
    p_acc[1] += l01 * ((f1e2 + e1f2) * (r[0] + r[3]) + (f1f2 + e1e2) * (r[1] + r[2]));
    p_acc[2] += l11 * (e1e2 * r[0] + e1f2 * r[1] + f1e2 * r[2] + f1f2 * r[3]);

    let m1 = if want_c1_mut {
        (e1f2 * l01 + e1e2 * l11) * r[0]
            + (e1e2 * l01 + e1f2 * l11) * r[1]
            + (e1f2 * l00 + e1e2 * l01) * r[2]
            + (e1e2 * l00 + e1f2 * l01) * r[3]
    } else {
        0.0
    };
    let m2 = if want_c2_mut {
        (f1e2 * l01 + e1e2 * l11) * r[0]
            + (f1e2 * l00 + e1e2 * l01) * r[1]
            + (e1e2 * l01 + f1e2 * l11) * r[2]
            + (e1e2 * l00 + f1e2 * l01) * r[3]
    } else {
        0.0
    };
    (m1, m2)
}

/// Deconvolves two-tier biallelic template posteriors `[q_rr, q_rt, q_tt]` back to true
/// genotype posteriors `[p00, p01, p11]` and `(mc_ref, ms_ref, mc_targ, ms_targ)` EM stats.
#[inline]
fn deconvolve_bi_two_tier(
    q_tier: [[f32; 4]; 3],
    em: &BiEmTwoTier,
    mu_ref: f32,
    mu_targ: f32,
    need_em: bool,
) -> ([f32; 3], f64, f64, f64, f64) {
    if let Some((o1, o2, _)) = em.hard_gt {
        let p = match (o1, o2) {
            (0, 0) => [1.0, 0.0, 0.0],
            (1, 1) => [0.0, 0.0, 1.0],
            _ => [0.0, 1.0, 0.0],
        };
        return (p, 0.0, 0.0, 0.0, 0.0);
    }

    let mut p_acc = [0.0_f64; 3];
    let mut e_mut_ref = 0.0_f64;
    let mut e_mut_targ = 0.0_f64;
    let q_rr: f64 = q_tier[0].iter().map(|&v| v as f64).sum();
    let q_rt: f64 = q_tier[1].iter().map(|&v| v as f64).sum();
    let q_tt: f64 = q_tier[2].iter().map(|&v| v as f64).sum();
    let q_tot = q_rr + q_rt + q_tt;

    if q_rr > 0.0 {
        let (m1, m2) = accum_bi_het_deconv(
            q_tier[0],
            em.lt_rr,
            em.l_raw,
            mu_ref,
            mu_ref,
            &mut p_acc,
            need_em,
            need_em,
        );
        e_mut_ref += m1 + m2;
    }
    if q_rt > 0.0 {
        let (m1, m2) = accum_bi_het_deconv(
            q_tier[1],
            em.lt_rt,
            em.l_raw,
            mu_ref,
            mu_targ,
            &mut p_acc,
            need_em,
            need_em,
        );
        e_mut_ref += m1;
        e_mut_targ += m2;
    }
    if q_tt > 0.0 {
        let (m1, m2) = accum_bi_het_deconv(
            q_tier[2],
            em.lt_tt,
            em.l_raw,
            mu_targ,
            mu_targ,
            &mut p_acc,
            need_em,
            need_em,
        );
        e_mut_targ += m1 + m2;
    }

    let sum = p_acc[0] + p_acc[1] + p_acc[2];
    let gp = if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        [
            (p_acc[0] * inv) as f32,
            (p_acc[1] * inv) as f32,
            (p_acc[2] * inv) as f32,
        ]
    } else {
        [1.0 / 3.0; 3]
    };

    if !need_em || q_tot <= 0.0 || !q_tot.is_finite() {
        return (gp, 0.0, 0.0, 0.0, 0.0);
    }
    let mc_ref = ((2.0 * q_rr + q_rt) / q_tot).clamp(0.0, 2.0);
    let ms_ref = if mc_ref > 1e-6 {
        (e_mut_ref / q_tot).clamp(0.0, mc_ref)
    } else {
        0.0
    };
    let mc_targ = ((q_rt + 2.0 * q_tt) / q_tot).clamp(0.0, 2.0);
    let ms_targ = if mc_targ > 1e-6 {
        (e_mut_targ / q_tot).clamp(0.0, mc_targ)
    } else {
        0.0
    };
    (
        gp,
        if mc_ref > 1e-6 { mc_ref } else { 0.0 },
        ms_ref,
        if mc_targ > 1e-6 { mc_targ } else { 0.0 },
        ms_targ,
    )
}

/// Reusable multiallelic `A x A` emission & deconvolution buffers (homogeneous & two-tier).
#[derive(Default)]
struct MultiEmBuf {
    l_raw: Vec<f32>,
    l_tilde: Vec<f32>,
    l_sym: Vec<f32>,
    // Two-tier matrices: `rr`, `rt`, `tt`
    lt_rt: Vec<f32>,
    lt_tt: Vec<f32>,
    tmp: Vec<f32>,
    col_sum: Vec<f32>,
    r_buf: Vec<f32>,
    u_buf: Vec<f32>,
    q_ord: Vec<f32>,
    q_ord_rt: Vec<f32>,
    q_ord_tt: Vec<f32>,
    gp_acc: Vec<f64>,
    hard_gt: Option<(u8, u8, bool)>,
}

impl MultiEmBuf {
    fn convolve_het(
        l_raw: &[f32],
        n_al: usize,
        e1: f32,
        e2: f32,
        tmp: &mut [f32],
        col_sum: &mut [f32],
        out: &mut [f32],
    ) {
        let m1 = 1.0_f32 - e1;
        let mis1 = if n_al > 1 { e1 / ((n_al - 1) as f32) } else { 0.0 };
        let d1 = m1 - mis1;
        let m2 = 1.0_f32 - e2;
        let mis2 = if n_al > 1 { e2 / ((n_al - 1) as f32) } else { 0.0 };
        let d2 = m2 - mis2;

        // T = M(e1) * L_raw
        col_sum[..n_al].fill(0.0);
        for a1 in 0..n_al {
            let row = &l_raw[a1 * n_al..(a1 + 1) * n_al];
            for (cs, &v) in col_sum[..n_al].iter_mut().zip(row.iter()) {
                *cs += v;
            }
        }
        for s1 in 0..n_al {
            let src = &l_raw[s1 * n_al..(s1 + 1) * n_al];
            let dst = &mut tmp[s1 * n_al..(s1 + 1) * n_al];
            for a2 in 0..n_al {
                dst[a2] = d1 * src[a2] + mis1 * col_sum[a2];
            }
        }
        // out = T * M(e2)^T
        for s1 in 0..n_al {
            let t_row = &tmp[s1 * n_al..(s1 + 1) * n_al];
            let r_sum: f32 = t_row.iter().sum();
            let dst = &mut out[s1 * n_al..(s1 + 1) * n_al];
            for s2 in 0..n_al {
                dst[s2] = d2 * t_row[s2] + mis2 * r_sum;
            }
        }
    }

    fn build_hard_het(o1: u8, o2: u8, phased: bool, n_al: usize, e1: f32, e2: f32, out: &mut [f32]) {
        let f1 = 1.0_f32 - e1;
        let f2 = 1.0_f32 - e2;
        let es1 = if n_al > 1 { e1 / ((n_al - 1) as f32) } else { 0.0 };
        let es2 = if n_al > 1 { e2 / ((n_al - 1) as f32) } else { 0.0 };
        let p_pair = |x: u8, y: u8, a1: usize, a2: usize| -> f32 {
            (if x as usize == a1 { f1 } else { es1 }) * (if y as usize == a2 { f2 } else { es2 })
        };
        for a1 in 0..n_al {
            for a2 in 0..n_al {
                out[a1 * n_al + a2] = if o1 == o2 || phased {
                    p_pair(o1, o2, a1, a2)
                } else {
                    p_pair(o1, o2, a1, a2) + p_pair(o2, o1, a1, a2)
                };
            }
        }
    }

    fn build_raw(&mut self, gl: &GlView<'_>, m: usize, s: usize, n_al: usize, eff_min_lr: f32) {
        let aa = n_al * n_al;
        self.l_raw.resize(aa, 0.0);
        self.l_tilde.resize(aa, 0.0);
        self.l_sym.resize(aa, 0.0);
        self.tmp.resize(aa, 0.0);
        self.col_sum.resize(n_al, 0.0);

        if let Some((o1, o2, phased)) = hard_gt_info(gl, m, s) {
            for a1 in 0..n_al {
                for a2 in 0..n_al {
                    let is_obs = if phased {
                        o1 as usize == a1 && o2 as usize == a2
                    } else {
                        (o1 as usize == a1 && o2 as usize == a2)
                            || (o1 as usize == a2 && o2 as usize == a1)
                    };
                    self.l_raw[a1 * n_al + a2] = if is_obs { 1.0 } else { 0.0 };
                }
            }
            self.hard_gt = Some((o1, o2, phased));
            return;
        }
        self.hard_gt = None;
        let mut max_l = 0.0_f32;
        for a1 in 0..n_al {
            for a2 in a1..n_al {
                let v = gl.gl(m, s, a1, a2);
                self.l_raw[a1 * n_al + a2] = v;
                self.l_raw[a2 * n_al + a1] = v;
                if v > max_l {
                    max_l = v;
                }
            }
        }
        if max_l > 0.0 && max_l.is_finite() {
            let inv = 1.0_f32 / max_l;
            for x in &mut self.l_raw[..aa] {
                *x = (*x * inv).max(eff_min_lr);
            }
        } else {
            self.l_raw[..aa].fill(1.0);
        }
    }

    fn build(&mut self, gl: &GlView<'_>, m: usize, s: usize, n_al: usize, mu: f32, eff_min_lr: f32) {
        let aa = n_al * n_al;
        self.build_raw(gl, m, s, n_al, eff_min_lr);
        if let Some((o1, o2, phased)) = self.hard_gt {
            let err = mu.max(HARD_GT_MIN_ERR);
            Self::build_hard_het(o1, o2, phased, n_al, err, err, &mut self.l_tilde[..aa]);
            for a1 in 0..n_al {
                for a2 in a1..n_al {
                    let sym = 0.5 * (self.l_tilde[a1 * n_al + a2] + self.l_tilde[a2 * n_al + a1]);
                    self.l_sym[a1 * n_al + a2] = sym;
                    self.l_sym[a2 * n_al + a1] = sym;
                }
            }
            return;
        }
        Self::convolve_het(
            &self.l_raw[..aa],
            n_al,
            mu,
            mu,
            &mut self.tmp[..aa],
            &mut self.col_sum[..n_al],
            &mut self.l_tilde[..aa],
        );
        self.l_sym[..aa].copy_from_slice(&self.l_tilde[..aa]);
    }

    fn build_two_tier(
        &mut self,
        gl: &GlView<'_>,
        m: usize,
        s: usize,
        n_al: usize,
        mu_ref: f32,
        mu_targ: f32,
        eff_min_lr: f32,
    ) {
        let aa = n_al * n_al;
        self.build_raw(gl, m, s, n_al, eff_min_lr);
        self.lt_rt.resize(aa, 0.0);
        self.lt_tt.resize(aa, 0.0);
        if let Some((o1, o2, phased)) = self.hard_gt {
            let er = mu_ref.max(HARD_GT_MIN_ERR);
            let et = mu_targ.max(HARD_GT_MIN_ERR);
            Self::build_hard_het(o1, o2, phased, n_al, er, er, &mut self.l_tilde[..aa]);
            Self::build_hard_het(o1, o2, phased, n_al, er, et, &mut self.lt_rt[..aa]);
            Self::build_hard_het(o1, o2, phased, n_al, et, et, &mut self.lt_tt[..aa]);
            self.l_sym[..aa].copy_from_slice(&self.l_tilde[..aa]);
            return;
        }
        Self::convolve_het(
            &self.l_raw[..aa],
            n_al,
            mu_ref,
            mu_ref,
            &mut self.tmp[..aa],
            &mut self.col_sum[..n_al],
            &mut self.l_tilde[..aa],
        );
        Self::convolve_het(
            &self.l_raw[..aa],
            n_al,
            mu_ref,
            mu_targ,
            &mut self.tmp[..aa],
            &mut self.col_sum[..n_al],
            &mut self.lt_rt[..aa],
        );
        Self::convolve_het(
            &self.l_raw[..aa],
            n_al,
            mu_targ,
            mu_targ,
            &mut self.tmp[..aa],
            &mut self.col_sum[..n_al],
            &mut self.lt_tt[..aa],
        );
        self.l_sym[..aa].copy_from_slice(&self.l_tilde[..aa]);
    }

    #[allow(clippy::too_many_arguments)]
    fn accum_het_deconv_gp(
        q_ord: &[f32],
        lt: &[f32],
        l_raw: &[f32],
        n_al: usize,
        e1: f32,
        e2: f32,
        col_sum: &mut [f32],
        r_buf: &mut [f32],
        u_buf: &mut [f32],
        gp_acc: &mut [f64],
        want_c1_mut: bool,
        want_c2_mut: bool,
    ) -> (f64, f64) {
        let aa = n_al * n_al;
        for i in 0..aa {
            r_buf[i] = if lt[i] > 0.0 { q_ord[i] / lt[i] } else { 0.0 };
        }
        let m1 = 1.0_f32 - e1;
        let mis1 = if n_al > 1 { e1 / ((n_al - 1) as f32) } else { 0.0 };
        let d1 = m1 - mis1;
        let m2 = 1.0_f32 - e2;
        let mis2 = if n_al > 1 { e2 / ((n_al - 1) as f32) } else { 0.0 };
        let d2 = m2 - mis2;

        // U = M(e1)^T * R
        col_sum[..n_al].fill(0.0);
        for s1 in 0..n_al {
            let row = &r_buf[s1 * n_al..(s1 + 1) * n_al];
            for (cs, &v) in col_sum[..n_al].iter_mut().zip(row.iter()) {
                *cs += v;
            }
        }
        for a1 in 0..n_al {
            let r_row = &r_buf[a1 * n_al..(a1 + 1) * n_al];
            let u_row = &mut u_buf[a1 * n_al..(a1 + 1) * n_al];
            for s2 in 0..n_al {
                u_row[s2] = d1 * r_row[s2] + mis1 * col_sum[s2];
            }
        }
        // P_ord = L_raw .* (U * M(e2))
        for a1 in 0..n_al {
            let u_row = &u_buf[a1 * n_al..(a1 + 1) * n_al];
            let r_sum: f32 = u_row.iter().sum();
            let l_row = &l_raw[a1 * n_al..(a1 + 1) * n_al];
            for a2 in 0..n_al {
                let p = l_row[a2] * (d2 * u_row[a2] + mis2 * r_sum);
                gp_acc[genotype_index(a1, a2)] += p as f64;
            }
        }

        let mut e_c1 = 0.0_f64;
        let mut e_c2 = 0.0_f64;
        if (want_c1_mut || want_c2_mut) && n_al > 1 {
            for s1 in 0..n_al {
                for s2 in 0..n_al {
                    let r = r_buf[s1 * n_al + s2] as f64;
                    if r <= 0.0 {
                        continue;
                    }
                    for a1 in 0..n_al {
                        let p1 = if a1 == s1 { m1 } else { mis1 } as f64;
                        let m1_flag = want_c1_mut && a1 != s1;
                        for a2 in 0..n_al {
                            let m2_flag = want_c2_mut && a2 != s2;
                            if m1_flag || m2_flag {
                                let p2 = if a2 == s2 { m2 } else { mis2 } as f64;
                                let contrib = r * p1 * p2 * (l_raw[a1 * n_al + a2] as f64);
                                if m1_flag {
                                    e_c1 += contrib;
                                }
                                if m2_flag {
                                    e_c2 += contrib;
                                }
                            }
                        }
                    }
                }
            }
        }
        (e_c1, e_c2)
    }

    fn deconvolve_to_gp(
        &mut self,
        n_al: usize,
        out_gp: &mut [f32],
        mu: f32,
        need_em: bool,
    ) -> f32 {
        out_gp.fill(0.0);
        if let Some((o1, o2, _)) = self.hard_gt {
            out_gp[genotype_index(o1 as usize, o2 as usize)] = 1.0;
            return 0.0;
        }
        let aa = n_al * n_al;
        let q_sum: f32 = self.q_ord[..aa].iter().sum();
        if q_sum <= 0.0 || !q_sum.is_finite() {
            let u = 1.0_f32 / (out_gp.len().max(1) as f32);
            out_gp.fill(u);
            return 0.0;
        }
        self.r_buf.resize(aa, 0.0);
        self.u_buf.resize(aa, 0.0);
        self.gp_acc.resize(out_gp.len(), 0.0);
        self.gp_acc[..out_gp.len()].fill(0.0);

        let (m1, m2) = Self::accum_het_deconv_gp(
            &self.q_ord[..aa],
            &self.l_tilde[..aa],
            &self.l_raw[..aa],
            n_al,
            mu,
            mu,
            &mut self.col_sum[..n_al],
            &mut self.r_buf[..aa],
            &mut self.u_buf[..aa],
            &mut self.gp_acc[..out_gp.len()],
            need_em,
            need_em,
        );
        let e_mut_num = m1 + m2;
        let n_gp = out_gp.len();
        let gp_sum: f64 = self.gp_acc[..n_gp].iter().sum();
        if gp_sum > 0.0 && gp_sum.is_finite() {
            let inv = 1.0 / gp_sum;
            for (dst, &src) in out_gp.iter_mut().zip(self.gp_acc[..n_gp].iter()) {
                *dst = (src * inv) as f32;
            }
        } else {
            let u = 1.0_f32 / (n_gp.max(1) as f32);
            out_gp.fill(u);
        }
        if !need_em || n_al <= 1 {
            0.0
        } else {
            ((e_mut_num / (q_sum as f64)).clamp(0.0, 2.0)) as f32
        }
    }

    fn deconvolve_two_tier_to_gp(
        &mut self,
        n_al: usize,
        out_gp: &mut [f32],
        mu_ref: f32,
        mu_targ: f32,
        need_em: bool,
    ) -> (f64, f64, f64, f64) {
        out_gp.fill(0.0);
        if let Some((o1, o2, _)) = self.hard_gt {
            out_gp[genotype_index(o1 as usize, o2 as usize)] = 1.0;
            return (0.0, 0.0, 0.0, 0.0);
        }
        let aa = n_al * n_al;
        let q_rr: f64 = self.q_ord[..aa].iter().map(|&v| v as f64).sum();
        let q_rt: f64 = self.q_ord_rt[..aa].iter().map(|&v| v as f64).sum();
        let q_tt: f64 = self.q_ord_tt[..aa].iter().map(|&v| v as f64).sum();
        let q_tot = q_rr + q_rt + q_tt;
        if q_tot <= 0.0 || !q_tot.is_finite() {
            let u = 1.0_f32 / (out_gp.len().max(1) as f32);
            out_gp.fill(u);
            return (0.0, 0.0, 0.0, 0.0);
        }
        self.r_buf.resize(aa, 0.0);
        self.u_buf.resize(aa, 0.0);
        self.gp_acc.resize(out_gp.len(), 0.0);
        self.gp_acc[..out_gp.len()].fill(0.0);
        let mut e_mut_ref = 0.0_f64;
        let mut e_mut_targ = 0.0_f64;

        if q_rr > 0.0 {
            let (m1, m2) = Self::accum_het_deconv_gp(
                &self.q_ord[..aa],
                &self.l_tilde[..aa],
                &self.l_raw[..aa],
                n_al,
                mu_ref,
                mu_ref,
                &mut self.col_sum[..n_al],
                &mut self.r_buf[..aa],
                &mut self.u_buf[..aa],
                &mut self.gp_acc[..out_gp.len()],
                need_em,
                need_em,
            );
            e_mut_ref += m1 + m2;
        }
        if q_rt > 0.0 {
            let (m1, m2) = Self::accum_het_deconv_gp(
                &self.q_ord_rt[..aa],
                &self.lt_rt[..aa],
                &self.l_raw[..aa],
                n_al,
                mu_ref,
                mu_targ,
                &mut self.col_sum[..n_al],
                &mut self.r_buf[..aa],
                &mut self.u_buf[..aa],
                &mut self.gp_acc[..out_gp.len()],
                need_em,
                need_em,
            );
            e_mut_ref += m1;
            e_mut_targ += m2;
        }
        if q_tt > 0.0 {
            let (m1, m2) = Self::accum_het_deconv_gp(
                &self.q_ord_tt[..aa],
                &self.lt_tt[..aa],
                &self.l_raw[..aa],
                n_al,
                mu_targ,
                mu_targ,
                &mut self.col_sum[..n_al],
                &mut self.r_buf[..aa],
                &mut self.u_buf[..aa],
                &mut self.gp_acc[..out_gp.len()],
                need_em,
                need_em,
            );
            e_mut_targ += m1 + m2;
        }

        let n_gp = out_gp.len();
        let gp_sum: f64 = self.gp_acc[..n_gp].iter().sum();
        if gp_sum > 0.0 && gp_sum.is_finite() {
            let inv = 1.0 / gp_sum;
            for (dst, &src) in out_gp.iter_mut().zip(self.gp_acc[..n_gp].iter()) {
                *dst = (src * inv) as f32;
            }
        } else {
            let u = 1.0_f32 / (n_gp.max(1) as f32);
            out_gp.fill(u);
        }

        if !need_em || n_al <= 1 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let mc_ref = ((2.0 * q_rr + q_rt) / q_tot).clamp(0.0, 2.0);
        let ms_ref = if mc_ref > 1e-6 {
            (e_mut_ref / q_tot).clamp(0.0, mc_ref)
        } else {
            0.0
        };
        let mc_targ = ((q_rt + 2.0 * q_tt) / q_tot).clamp(0.0, 2.0);
        let ms_targ = if mc_targ > 1e-6 {
            (e_mut_targ / q_tot).clamp(0.0, mc_targ)
        } else {
            0.0
        };
        (
            if mc_ref > 1e-6 { mc_ref } else { 0.0 },
            ms_ref,
            if mc_targ > 1e-6 { mc_targ } else { 0.0 },
            ms_targ,
        )
    }
}

#[inline]
fn best_gt_from_slice(n_al: usize, gp: &[f32]) -> (u8, u8, f32) {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in gp.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    let mut gt = 0usize;
    for a2 in 0..n_al {
        for a1 in 0..=a2 {
            if gt == best_idx {
                return (a1 as u8, a2 as u8, best_val);
            }
            gt += 1;
        }
    }
    (0, 0, best_val.max(0.0))
}

#[inline]
fn write_bi_gp(gvs: &mut [f32], base: usize, gp: [f32; 3], mode: GvWriteMode) -> [f32; 3] {
    match mode {
        GvWriteMode::None => gp,
        GvWriteMode::Replace => {
            gvs[base..base + 3].copy_from_slice(&gp);
            gp
        }
        GvWriteMode::Blend(w) => {
            let omw = 1.0_f32 - w;
            let blended = [
                omw * gvs[base] + w * gp[0],
                omw * gvs[base + 1] + w * gp[1],
                omw * gvs[base + 2] + w * gp[2],
            ];
            gvs[base..base + 3].copy_from_slice(&blended);
            blended
        }
    }
}

#[inline]
fn write_multi_gp(gvs: &mut [f32], base: usize, gp: &mut [f32], mode: GvWriteMode) {
    match mode {
        GvWriteMode::None => {}
        GvWriteMode::Replace => {
            gvs[base..base + gp.len()].copy_from_slice(gp);
        }
        GvWriteMode::Blend(w) => {
            let omw = 1.0_f32 - w;
            for (dst, src) in gvs[base..base + gp.len()].iter_mut().zip(gp.iter_mut()) {
                let v = omw * *dst + w * *src;
                *dst = v;
                *src = v;
            }
        }
    }
}

enum GvSampleSink<'a> {
    Compact {
        marker_to_slot: &'a [u32],
        bi_row: &'a mut [[u16; 2]],
        multi_row: &'a mut [f32],
    },
    FullF32(&'a mut [f32]),
}

impl<'a> GvSampleSink<'a> {
    #[inline]
    fn write_bi(&mut self, m: usize, base: usize, gp: [f32; 3], mode: GvWriteMode) -> [f32; 3] {
        match self {
            GvSampleSink::FullF32(gvs) => write_bi_gp(gvs, base, gp, mode),
            GvSampleSink::Compact {
                marker_to_slot,
                bi_row,
                multi_row,
            } => {
                let slot = marker_to_slot[m];
                if (slot & GV_MULTI_BIT) != 0 {
                    return write_bi_gp(multi_row, (slot & !GV_MULTI_BIT) as usize, gp, mode);
                }
                let idx = slot as usize;
                match mode {
                    GvWriteMode::None => gp,
                    GvWriteMode::Replace => {
                        let q = encode_bi_q16(gp[0] as f64, gp[1] as f64, gp[2] as f64);
                        bi_row[idx] = q;
                        decode_bi_q16(q).map_or(gp, |p| [p[0] as f32, p[1] as f32, p[2] as f32])
                    }
                    GvWriteMode::Blend(w) => {
                        let prev = decode_bi_q16(bi_row[idx])
                            .unwrap_or([gp[0] as f64, gp[1] as f64, gp[2] as f64]);
                        let wf = w as f64;
                        let omw = 1.0 - wf;
                        let b = [
                            omw * prev[0] + wf * (gp[0] as f64),
                            omw * prev[1] + wf * (gp[1] as f64),
                            omw * prev[2] + wf * (gp[2] as f64),
                        ];
                        let q = encode_bi_q16(b[0], b[1], b[2]);
                        bi_row[idx] = q;
                        decode_bi_q16(q).map_or([b[0] as f32, b[1] as f32, b[2] as f32], |p| {
                            [p[0] as f32, p[1] as f32, p[2] as f32]
                        })
                    }
                }
            }
        }
    }

    #[inline]
    fn write_multi(&mut self, m: usize, base: usize, gp: &mut [f32], mode: GvWriteMode) {
        match self {
            GvSampleSink::FullF32(gvs) => write_multi_gp(gvs, base, gp, mode),
            GvSampleSink::Compact {
                marker_to_slot,
                multi_row,
                ..
            } => {
                let slot = marker_to_slot[m];
                debug_assert!((slot & GV_MULTI_BIT) != 0);
                write_multi_gp(multi_row, (slot & !GV_MULTI_BIT) as usize, gp, mode);
            }
        }
    }
}

fn collect_gv_sample_sinks<'a>(gv: &'a mut GenotypeValues, n_samples: usize) -> Vec<GvSampleSink<'a>> {
    if gv.is_compact() {
        let (marker_to_slot, iter) = gv
            .compact_sample_chunks_mut()
            .expect("compact GenotypeValues returns compact sample chunks");
        iter.take(n_samples)
            .map(|(bi_row, multi_row)| GvSampleSink::Compact {
                marker_to_slot,
                bi_row,
                multi_row,
            })
            .collect()
    } else {
        gv.sample_chunks_mut()
            .take(n_samples)
            .map(GvSampleSink::FullF32)
            .collect()
    }
}

#[inline]
fn direct_gl_posterior_and_hap_range(
    gl: &GlView<'_>,
    sample: usize,
    m_range: Range<usize>,
    mu: f32,
    min_lr: f32,
    prev_splice: usize,
    gv_mode: GvWriteMode,
    mut gv_slice: Option<&mut GvSampleSink<'_>>,
) -> (Vec<u8>, Vec<u8>) {
    let eff_min_lr = effective_diploid_min_lr(min_lr, mu);
    let local_len = m_range.len();
    let markers = gl.base().markers();
    let mut a1_out = vec![0u8; local_len];
    let mut a2_out = vec![0u8; local_len];
    let mut multi = MultiEmBuf::default();
    let mut gp_buf = Vec::new();
    for (lm, m) in m_range.enumerate() {
        let n_al = gl.n_alleles(m);
        let n_gt = gl.n_genotypes(m);
        let base = markers.cum_genotypes(m) as usize;
        if n_al == 2 {
            let em = build_bi_em(gl, m, sample, mu, eff_min_lr);
            let q = [em.l_sym[0], 2.0 * em.l_sym[1], em.l_sym[2]];
            let (gp, _) = deconvolve_bi(q, &em, mu);
            let gp_eff = if let Some(gvs) = gv_slice.as_deref_mut() {
                gvs.write_bi(m, base, gp, gv_mode)
            } else {
                gp
            };
            let (b1, b2, _) = best_gt_from_slice(2, &gp_eff);
            if m < prev_splice {
                a1_out[lm] = gl.allele1(m, sample).max(0) as u8;
                a2_out[lm] = gl.allele2(m, sample).max(0) as u8;
            } else if let Some((o1, o2, _)) = em.hard_gt {
                a1_out[lm] = o1;
                a2_out[lm] = o2;
            } else {
                a1_out[lm] = b1;
                a2_out[lm] = b2;
            }
        } else {
            multi.build(gl, m, sample, n_al, mu, eff_min_lr);
            let aa = n_al * n_al;
            multi.q_ord.resize(aa, 0.0);
            multi.q_ord[..aa].copy_from_slice(&multi.l_sym[..aa]);
            gp_buf.resize(n_gt, 0.0);
            multi.deconvolve_to_gp(n_al, &mut gp_buf, mu, false);
            if let Some(gvs) = gv_slice.as_deref_mut() {
                gvs.write_multi(m, base, &mut gp_buf, gv_mode);
            }
            let (b1, b2, _) = best_gt_from_slice(n_al, &gp_buf);
            if m < prev_splice {
                a1_out[lm] = gl.allele1(m, sample).max(0) as u8;
                a2_out[lm] = gl.allele2(m, sample).max(0) as u8;
            } else if let Some((o1, o2, _)) = multi.hard_gt {
                a1_out[lm] = o1;
                a2_out[lm] = o2;
            } else {
                a1_out[lm] = b1;
                a2_out[lm] = b2;
            }
        }
    }
    (a1_out, a2_out)
}

#[inline]
fn direct_gl_posterior_and_hap(
    gl: &GlView<'_>,
    sample: usize,
    mu: f32,
    min_lr: f32,
    prev_splice: usize,
    gv_slice: &mut GvSampleSink<'_>,
) -> HapPair {
    let n_markers = gl.n_markers();
    let (a1, a2) = direct_gl_posterior_and_hap_range(
        gl,
        sample,
        0..n_markers,
        mu,
        min_lr,
        prev_splice,
        GvWriteMode::Replace,
        Some(gv_slice),
    );
    HapPair::new(sample, a1, a2)
}

/// Top-level entry point called by `gl_phase_window_with_ctx`.
pub fn gl_phase_window_ls(
    config: &Config,
    ped: &Pedigree,
    gl_fwd: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    gen_map: &GeneticMap,
    window_index: usize,
    prev_splice: usize,
    gv: &mut GenotypeValues,
) -> Vec<HapPair> {
    let n_markers = gl_fwd.n_markers();
    let n_samples = gl_fwd.n_samples();
    if n_samples == 0 || n_markers == 0 {
        return (0..n_samples)
            .map(|s| HapPair::new(s, Vec::new(), Vec::new()))
            .collect();
    }

    let seed = config.seed ^ ((window_index as i64) << 16);
    let markers = gl_fwd.base().markers();
    let gen_dist = compute_gen_dist(markers, gen_map);
    let min_lr = compute_min_lr(config);

    // Path A: Exact all-panel symmetric diploid L&S FB when ref_panel is small
    // and either explicitly ref-only (`--gl-ref-dag`) or a single target sample.
    if let Some(rp) = ref_panel
        && rp.n_haps() >= 1
        && rp.n_haps() <= EXACT_SYM_MAX_HAPS
        && (config.gl_ref_dag || n_samples <= 1)
    {
        return run_exact_sym_path(
            config,
            gl_fwd,
            rp,
            &gen_dist,
            min_lr,
            prev_splice,
            seed,
            gv,
        );
    }

    // Path B: General two-stage PBWT + continuous-GL L&S engine.
    run_pbwt_two_stage_path(
        config,
        ped,
        gl_fwd,
        ref_panel,
        &gen_dist,
        min_lr,
        prev_splice,
        seed,
        gv,
    )
}

// ============================================================================
// Symmetric Upper-Triangular Diploid L&S Forward-Backward (`SymWorkspace`)
// ============================================================================

struct SymWorkspace {
    row_offs: Vec<usize>,
    u_len: usize,
    h: usize,
    alpha: Vec<f32>,
    next_alpha: Vec<f32>,
    r_prev: Vec<f32>,
    r_cur: Vec<f32>,
    chk_rows: Vec<f32>,
    chk_sums: Vec<f32>,
    block_fwd: Vec<f32>,
    block_r: Vec<f32>,
    block_sums: Vec<f32>,
    bwd: Vec<f32>,
    next_bwd: Vec<f32>,
    b_row: Vec<f32>,
    gamma: Vec<f32>,
    next_gamma: Vec<f32>,
    d_gamma: Vec<f32>,
    hap_al: Vec<u8>,
    ref_al_f32: Vec<f32>,
    is_ref_buf: Vec<u8>,
    code_buf: Vec<u8>,
    em_rows: Vec<f32>,
    em_row_len: usize,
    seam_stay: Vec<f32>,
    seam_sw: Vec<f32>,
    seam_rsw: Vec<f32>,
    multi: MultiEmBuf,
    gp_buf: Vec<f32>,
    q_bi: [f32; 3],
    q_tier: [[f32; 4]; 3],
}

impl SymWorkspace {
    fn new(h_max: usize, max_len: usize, stride: usize) -> Self {
        let u_max = h_max.saturating_mul(h_max.saturating_add(1)) / 2;
        let n_chk = max_len.div_ceil(stride).max(1);
        let mut ws = Self {
            row_offs: Vec::with_capacity(h_max),
            u_len: 0,
            h: 0,
            alpha: vec![0.0; u_max],
            next_alpha: vec![0.0; u_max],
            r_prev: vec![0.0; h_max],
            r_cur: vec![0.0; h_max],
            chk_rows: vec![0.0; n_chk * u_max],
            chk_sums: vec![0.0; n_chk],
            block_fwd: vec![0.0; stride * u_max],
            block_r: vec![0.0; stride * h_max],
            block_sums: vec![0.0; stride],
            bwd: vec![0.0; u_max],
            next_bwd: vec![0.0; u_max],
            b_row: vec![0.0; h_max],
            gamma: vec![0.0; u_max],
            next_gamma: vec![0.0; u_max],
            d_gamma: vec![0.0; h_max],
            hap_al: vec![0u8; h_max],
            ref_al_f32: vec![0.0; h_max],
            is_ref_buf: vec![0u8; h_max],
            code_buf: vec![0u8; h_max],
            em_rows: vec![0.0; 4 * h_max],
            em_row_len: h_max,
            seam_stay: vec![0.0; h_max],
            seam_sw: vec![0.0; h_max],
            seam_rsw: vec![0.0; h_max],
            multi: MultiEmBuf::default(),
            gp_buf: Vec::with_capacity(16),
            q_bi: [0.0; 3],
            q_tier: [[0.0; 4]; 3],
        };
        if h_max > 0 {
            ws.configure_h(h_max, max_len, stride);
        }
        ws
    }

    fn configure_h(&mut self, h: usize, local_len: usize, stride: usize) {
        if self.h != h {
            self.row_offs.clear();
            let mut off = 0usize;
            for i in 0..h {
                self.row_offs.push(off);
                off += h - i;
            }
            self.u_len = off;
            self.h = h;
            self.em_row_len = h;
        }
        let u_len = self.u_len;
        let n_chk = local_len.div_ceil(stride).max(1);
        if self.alpha.len() < u_len {
            self.alpha.resize(u_len, 0.0);
            self.next_alpha.resize(u_len, 0.0);
            self.bwd.resize(u_len, 0.0);
            self.next_bwd.resize(u_len, 0.0);
            self.gamma.resize(u_len, 0.0);
            self.next_gamma.resize(u_len, 0.0);
        }
        if self.r_prev.len() < h {
            self.r_prev.resize(h, 0.0);
            self.r_cur.resize(h, 0.0);
            self.b_row.resize(h, 0.0);
            self.d_gamma.resize(h, 0.0);
            self.hap_al.resize(h, 0);
            self.ref_al_f32.resize(h, 0.0);
            self.is_ref_buf.resize(h, 0);
            self.code_buf.resize(h, 0);
            self.seam_stay.resize(h, 0.0);
            self.seam_sw.resize(h, 0.0);
            self.seam_rsw.resize(h, 0.0);
        }
        if self.chk_rows.len() < n_chk * u_len {
            self.chk_rows.resize(n_chk * u_len, 0.0);
        }
        if self.chk_sums.len() < n_chk {
            self.chk_sums.resize(n_chk, 0.0);
        }
        if self.block_fwd.len() < stride * u_len {
            self.block_fwd.resize(stride * u_len, 0.0);
        }
        if self.block_r.len() < stride * h {
            self.block_r.resize(stride * h, 0.0);
        }
        if self.block_sums.len() < stride {
            self.block_sums.resize(stride, 0.0);
        }
    }

    #[inline]
    fn load_alleles<'a>(
        source: &'a AlleleSource<'a>,
        m: usize,
        h: usize,
        scratch: &'a mut [u8],
    ) -> &'a [u8] {
        match source {
            AlleleSource::Pool(pool, donors) => {
                pool.fill_marker_alleles(m, &donors[..h], &mut scratch[..h]);
                &scratch[..h]
            }
            AlleleSource::Mosaic(mb) => mb.marker_alleles(m, h),
        }
    }

    #[inline]
    fn load_is_ref<'a>(
        source: &'a AlleleSource<'a>,
        m: usize,
        h: usize,
        scratch: &'a mut [u8],
    ) -> &'a [u8] {
        match source {
            AlleleSource::Pool(pool, donors) => {
                for (dst, &d) in scratch[..h].iter_mut().zip(donors[..h].iter()) {
                    *dst = u8::from(pool.is_ref_hap(d as usize));
                }
                &scratch[..h]
            }
            AlleleSource::Mosaic(mb) => mb.marker_is_ref(m, h),
        }
    }

    #[inline]
    fn encode_two_tier_codes(
        ref_al: &[u8],
        is_ref: &[u8],
        h: usize,
        n_al: usize,
        codes: &mut [u8],
    ) {
        let nb = n_al as u8;
        for i in 0..h {
            codes[i] = (1 - is_ref[i]) * nb + ref_al[i];
        }
    }

    #[inline]
    fn fill_seam_vectors(h: usize, splice_mask: u128, p_rec: f32, stay: &mut [f32], sw: &mut [f32]) {
        let inv_h = 1.0_f32 / (h as f32);
        let one_m = 1.0_f32 - p_rec;
        for i in 0..h {
            let st = if ((splice_mask >> i) & 1) != 0 {
                0.0
            } else {
                one_m
            };
            stay[i] = st;
            sw[i] = (1.0_f32 - st) * inv_h;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fwd_step_flat_raw(
        row_offs: &[usize],
        h: usize,
        prev: &[f32],
        r_prev: &[f32],
        prev_sum: f32,
        p_rec: f32,
        cur: &mut [f32],
        r_cur: &mut [f32],
    ) -> f32 {
        let inv_h = 1.0_f32 / (h as f32);
        let inv_prev = if prev_sum > 0.0 && prev_sum.is_finite() {
            1.0_f32 / prev_sum
        } else {
            1.0_f32
        };
        let one_m = 1.0_f32 - p_rec;
        let r0 = one_m * one_m * inv_prev;
        let r1 = one_m * p_rec * inv_h * inv_prev;
        let r2_sum = (p_rec * p_rec * inv_h * inv_h) * (prev_sum * inv_prev);

        r_cur[..h].fill(0.0);
        let mut s_total = 0.0_f32;
        for i in 0..h {
            let off = row_offs[i];
            let len = h - i;
            let p_row = &prev[off..off + len];
            let c_row = &mut cur[off..off + len];
            let r_slice = &r_prev[i..h];
            let ri = r_prev[i];
            let a_i = r1 * ri + r2_sum;

            let v0 = r0 * p_row[0] + (r1 + r1) * ri + r2_sum;
            c_row[0] = v0;
            let p_tail = &p_row[1..len];
            let r_tail = &r_slice[1..len];
            let c_tail = &mut c_row[1..len];
            let rc_tail = &mut r_cur[i + 1..h];
            let tail_len = len - 1;
            let mut acc = [0.0_f32; 4];
            let mut p_it = p_tail.chunks_exact(4);
            let mut r_it = r_tail.chunks_exact(4);
            let mut c_it = c_tail.chunks_exact_mut(4);
            let mut rc_it = rc_tail.chunks_exact_mut(4);
            while let (Some(pc), Some(rc), Some(cc), Some(rcc)) =
                (p_it.next(), r_it.next(), c_it.next(), rc_it.next())
            {
                for l in 0..4 {
                    let v = r0 * pc[l] + r1 * rc[l] + a_i;
                    cc[l] = v;
                    rcc[l] += v;
                    acc[l] += v;
                }
            }
            let rem_start = tail_len & !3;
            let mut rem_sum = 0.0_f32;
            for idx in rem_start..tail_len {
                let v = r0 * p_tail[idx] + r1 * r_tail[idx] + a_i;
                c_tail[idx] = v;
                rc_tail[idx] += v;
                rem_sum += v;
            }
            let row_offdiag = (acc[0] + acc[1]) + (acc[2] + acc[3]) + rem_sum;
            r_cur[i] += v0 + row_offdiag;
            s_total += v0 + row_offdiag + row_offdiag;
        }
        s_total
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fwd_step_raw(
        row_offs: &[usize],
        em_rows: &[f32],
        em_row_len: usize,
        h: usize,
        prev: &[f32],
        r_prev: &[f32],
        prev_sum: f32,
        p_rec: f32,
        em_codes: &[u8],
        cur: &mut [f32],
        r_cur: &mut [f32],
    ) -> f32 {
        let inv_h = 1.0_f32 / (h as f32);
        let inv_prev = if prev_sum > 0.0 && prev_sum.is_finite() {
            1.0_f32 / prev_sum
        } else {
            1.0_f32
        };
        let one_m = 1.0_f32 - p_rec;
        let r0 = one_m * one_m * inv_prev;
        let r1 = one_m * p_rec * inv_h * inv_prev;
        let r2_sum = (p_rec * p_rec * inv_h * inv_h) * (prev_sum * inv_prev);

        r_cur[..h].fill(0.0);
        let mut s_total = 0.0_f32;
        for i in 0..h {
            let off = row_offs[i];
            let len = h - i;
            let p_row = &prev[off..off + len];
            let c_row = &mut cur[off..off + len];
            let r_slice = &r_prev[i..h];
            let ci = em_codes[i] as usize;
            let em_row = &em_rows[ci * em_row_len + i..ci * em_row_len + h];

            let ri = r_prev[i];
            let a_i = r1 * ri + r2_sum;

            let v0 = em_row[0] * (r0 * p_row[0] + (r1 + r1) * ri + r2_sum);
            c_row[0] = v0;
            let p_tail = &p_row[1..len];
            let r_tail = &r_slice[1..len];
            let e_tail = &em_row[1..len];
            let c_tail = &mut c_row[1..len];
            let rc_tail = &mut r_cur[i + 1..h];
            let tail_len = len - 1;
            let mut acc = [0.0_f32; 4];
            let mut p_it = p_tail.chunks_exact(4);
            let mut r_it = r_tail.chunks_exact(4);
            let mut e_it = e_tail.chunks_exact(4);
            let mut c_it = c_tail.chunks_exact_mut(4);
            let mut rc_it = rc_tail.chunks_exact_mut(4);
            while let (Some(pc), Some(rc), Some(ec), Some(cc), Some(rcc)) =
                (p_it.next(), r_it.next(), e_it.next(), c_it.next(), rc_it.next())
            {
                for l in 0..4 {
                    let v = ec[l] * (r0 * pc[l] + r1 * rc[l] + a_i);
                    cc[l] = v;
                    rcc[l] += v;
                    acc[l] += v;
                }
            }
            let rem_start = tail_len & !3;
            let mut rem_sum = 0.0_f32;
            for idx in rem_start..tail_len {
                let v = e_tail[idx] * (r0 * p_tail[idx] + r1 * r_tail[idx] + a_i);
                c_tail[idx] = v;
                rc_tail[idx] += v;
                rem_sum += v;
            }
            let row_offdiag = (acc[0] + acc[1]) + (acc[2] + acc[3]) + rem_sum;
            r_cur[i] += v0 + row_offdiag;
            s_total += v0 + row_offdiag + row_offdiag;
        }
        s_total
    }

    /// Exact stochastic forward transition when `splice_mask != 0`:
    /// retired tracks (`stay[i'] = 0, sw[i'] = 1/h`) reset uniformly to `0..h`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn fwd_step_seam_raw(
        row_offs: &[usize],
        em_rows: &[f32],
        em_row_len: usize,
        h: usize,
        prev: &[f32],
        prev_sum: f32,
        p_rec: f32,
        splice_mask: u128,
        em_codes: &[u8],
        stay: &mut [f32],
        sw: &mut [f32],
        r_sw: &mut [f32],
        cur: &mut [f32],
        r_cur: &mut [f32],
    ) -> f32 {
        Self::fill_seam_vectors(h, splice_mask, p_rec, stay, sw);
        let inv_prev = if prev_sum > 0.0 && prev_sum.is_finite() {
            1.0_f32 / prev_sum
        } else {
            1.0_f32
        };

        r_sw[..h].fill(0.0);
        for i in 0..h {
            let off = row_offs[i];
            let len = h - i;
            let p_row = &prev[off..off + len];
            let sw_i = sw[i];
            let mut acc_i = p_row[0] * sw_i;
            for k in 1..len {
                let v = p_row[k];
                let j = i + k;
                acc_i += v * sw[j];
                r_sw[j] += v * sw_i;
            }
            r_sw[i] += acc_i;
        }
        let mut z_sw = 0.0_f32;
        for i in 0..h {
            z_sw += r_sw[i] * sw[i];
        }
        let z_sw_n = z_sw * inv_prev;

        r_cur[..h].fill(0.0);
        let mut s_total = 0.0_f32;
        for i in 0..h {
            let off = row_offs[i];
            let len = h - i;
            let p_row = &prev[off..off + len];
            let c_row = &mut cur[off..off + len];
            let ci = em_codes[i] as usize;
            let em_row = &em_rows[ci * em_row_len + i..ci * em_row_len + h];
            let st_i = stay[i];
            let term_i = st_i * r_sw[i] * inv_prev + z_sw_n;
            let st_i_n = st_i * inv_prev;

            let v0 = em_row[0] * (st_i_n * st_i * p_row[0] + st_i * r_sw[i] * inv_prev + term_i);
            c_row[0] = v0;
            let mut row_offdiag = 0.0_f32;
            for k in 1..len {
                let j = i + k;
                let st_j = stay[j];
                let v = em_row[k] * (st_i_n * st_j * p_row[k] + st_j * r_sw[j] * inv_prev + term_i);
                c_row[k] = v;
                row_offdiag += v;
                r_cur[j] += v;
            }
            r_cur[i] += v0 + row_offdiag;
            s_total += v0 + row_offdiag + row_offdiag;
        }
        s_total
    }

    #[inline]
    fn compute_r_from_u(row_offs: &[usize], h: usize, u: &[f32], r_out: &mut [f32]) -> f32 {
        r_out[..h].fill(0.0);
        let mut s_total = 0.0_f32;
        for i in 0..h {
            let off = row_offs[i];
            let len = h - i;
            let row = &u[off..off + len];
            let v0 = row[0];
            let r_tail = &row[1..len];
            let o_tail = &mut r_out[i + 1..h];
            let tail_len = len - 1;
            let mut acc = [0.0_f32; 4];
            let mut r_it = r_tail.chunks_exact(4);
            let mut o_it = o_tail.chunks_exact_mut(4);
            while let (Some(rc), Some(oc)) = (r_it.next(), o_it.next()) {
                for l in 0..4 {
                    let v = rc[l];
                    oc[l] += v;
                    acc[l] += v;
                }
            }
            let rem_start = tail_len & !3;
            let mut rem_sum = 0.0_f32;
            for idx in rem_start..tail_len {
                let v = r_tail[idx];
                o_tail[idx] += v;
                rem_sum += v;
            }
            let row_offdiag = (acc[0] + acc[1]) + (acc[2] + acc[3]) + rem_sum;
            r_out[i] += v0 + row_offdiag;
            s_total += v0 + row_offdiag + row_offdiag;
        }
        s_total
    }

    #[inline]
    fn fill_em_rows_bi_raw(em_rows: &mut Vec<f32>, h: usize, ref_al: &[u8], em: &BiEm) {
        em_rows.resize(2 * h, 0.0);
        let [e00, e01, e11] = em.l_sym;
        let (r0, r1) = em_rows.split_at_mut(h);
        for (j, &a) in ref_al[..h].iter().enumerate() {
            if a == 0 {
                r0[j] = e00;
                r1[j] = e01;
            } else {
                r0[j] = e01;
                r1[j] = e11;
            }
        }
    }

    #[inline]
    fn fill_em_rows_bi_two_tier(
        em_rows: &mut Vec<f32>,
        h: usize,
        codes: &[u8],
        em: &BiEmTwoTier,
    ) {
        em_rows.resize(4 * h, 0.0);
        let [rr00, rr01, _rr10, rr11] = em.lt_rr;
        let [rt00, rt01, rt10, rt11] = em.lt_rt;
        let [tt00, tt01, _tt10, tt11] = em.lt_tt;
        // Row `c`: 0=(ref,0), 1=(ref,1), 2=(targ,0), 3=(targ,1).
        let lut: [[f32; 4]; 4] = [
            [rr00, rr01, rt00, rt01],
            [rr01, rr11, rt10, rt11],
            [rt00, rt10, tt00, tt01],
            [rt01, rt11, tt01, tt11],
        ];
        for c in 0..4 {
            let row_lut = lut[c];
            let dst = &mut em_rows[c * h..(c + 1) * h];
            for (j, &cj) in codes[..h].iter().enumerate() {
                dst[j] = row_lut[cj as usize];
            }
        }
    }

    #[inline]
    fn fill_em_rows_multi_raw(
        em_rows: &mut Vec<f32>,
        l_sym: &[f32],
        h: usize,
        ref_al: &[u8],
        n_al: usize,
    ) {
        em_rows.resize(n_al * h, 0.0);
        for s1 in 0..n_al {
            let em_src = &l_sym[s1 * n_al..(s1 + 1) * n_al];
            let dst = &mut em_rows[s1 * h..(s1 + 1) * h];
            for (j, &a2) in ref_al[..h].iter().enumerate() {
                dst[j] = em_src[a2 as usize];
            }
        }
    }

    #[inline]
    fn fill_em_rows_multi_two_tier(
        em_rows: &mut Vec<f32>,
        h: usize,
        codes: &[u8],
        n_al: usize,
        multi: &MultiEmBuf,
    ) {
        let rows = 2 * n_al;
        em_rows.resize(rows * h, 0.0);
        for c1 in 0..rows {
            let t1 = usize::from(c1 >= n_al);
            let s1 = if t1 == 0 { c1 } else { c1 - n_al };
            let dst = &mut em_rows[c1 * h..(c1 + 1) * h];
            for (j, &c2) in codes[..h].iter().enumerate() {
                let c2u = c2 as usize;
                let t2 = usize::from(c2u >= n_al);
                let s2 = if t2 == 0 { c2u } else { c2u - n_al };
                dst[j] = match (t1, t2) {
                    (0, 0) => multi.l_tilde[s1 * n_al + s2],
                    (0, 1) => multi.lt_rt[s1 * n_al + s2],
                    (1, 0) => multi.lt_rt[s2 * n_al + s1],
                    _ => multi.lt_tt[s1 * n_al + s2],
                };
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn accum_sym_em_switch(
        row_offs: &[usize],
        h: usize,
        inv_h: f32,
        inv_h2: f32,
        prev_f: &[f32],
        prev_r: &[f32],
        prev_s: f32,
        be: &[f32],
        b_row: &[f32],
        b_sum: f32,
        p_rec: f32,
        gd_m: f32,
        sw_dist: &mut f64,
        sw_sum: &mut f64,
    ) {
        if !(prev_s > 0.0 && prev_s.is_finite() && b_sum > 0.0 && b_sum.is_finite()) {
            return;
        }
        let one_m = 1.0_f32 - p_rec;
        let r0 = one_m * one_m;
        let r1 = one_m * p_rec * inv_h;
        let r2 = p_rec * p_rec * inv_h2;
        let mut diag_dot = 0.0_f64;
        for i in 0..h {
            let uoff = row_offs[i];
            let len = h - i;
            let pf = &prev_f[uoff..uoff + len];
            let ber = &be[uoff..uoff + len];
            diag_dot += (pf[0] as f64) * (ber[0] as f64);
            let mut row_d = 0.0_f64;
            for k in 1..len {
                row_d += (pf[k] as f64) * (ber[k] as f64);
            }
            diag_dot += row_d + row_d;
        }
        let mut rb_dot = 0.0_f64;
        for i in 0..h {
            rb_dot += (prev_r[i] as f64) * (b_row[i] as f64);
        }
        let one_sw = 2.0 * (r1 as f64) * rb_dot;
        let two_sw = 2.0 * (r2 as f64) * (prev_s as f64) * (b_sum as f64);
        let z_m = (r0 as f64) * diag_dot + one_sw + (two_sw * 0.5);
        if z_m > 0.0 && z_m.is_finite() {
            let es = ((one_sw + two_sw) / z_m).clamp(0.0, 2.0);
            if es > 0.0 {
                *sw_dist += 2.0 * (gd_m as f64);
                *sw_sum += es;
            }
        }
    }

    fn init_uniform_alpha(&mut self) -> f32 {
        let h = self.h;
        let u_len = self.u_len;
        let inv_h = 1.0_f32 / (h as f32);
        let inv_h2 = inv_h * inv_h;
        self.alpha[..u_len].fill(inv_h2);
        self.r_prev[..h].fill(inv_h);
        1.0
    }

    fn init_marker0(&mut self, em_codes: &[u8]) -> f32 {
        let h = self.h;
        let inv_h2 = 1.0_f32 / ((h * h) as f32);
        let row_stride = h;
        self.em_row_len = h;
        self.r_prev[..h].fill(0.0);
        let mut s_total = 0.0_f32;
        for i in 0..h {
            let off = self.row_offs[i];
            let len = h - i;
            let c_row = &mut self.alpha[off..off + len];
            let ci = em_codes[i] as usize;
            let em_row = &self.em_rows[ci * row_stride + i..ci * row_stride + h];
            let v0 = em_row[0] * inv_h2;
            c_row[0] = v0;
            let mut row_offdiag = 0.0_f32;
            for k in 1..len {
                let v = em_row[k] * inv_h2;
                c_row[k] = v;
                row_offdiag += v;
                self.r_prev[i + k] += v;
            }
            self.r_prev[i] += v0 + row_offdiag;
            s_total += v0 + row_offdiag + row_offdiag;
        }
        if s_total <= 0.0 || !s_total.is_finite() {
            return self.init_uniform_alpha();
        }
        s_total
    }

    /// Runs exact symmetric diploid FB over `h` haplotypes from `source` across `m_range`.
    /// When `(mu_targ.at(snp) - mu_ref.at(snp)).abs() > TWO_TIER_EPS`, applies exact two-tier
    /// heterogeneous emission/deconvolution using `source.is_ref_hap`.
    #[allow(clippy::too_many_arguments)]
    fn run_sample(
        &mut self,
        source: &AlleleSource<'_>,
        h: usize,
        gl: &GlView<'_>,
        sample: usize,
        m_range: Range<usize>,
        p_recomb: &[f32],
        gen_dist: &[f32],
        is_snp: Option<&[bool]>,
        mu_ref: MuPair,
        mu_targ: MuPair,
        min_lr: f32,
        prev_splice: usize,
        stride: usize,
        em_only: bool,
        gv_mode: GvWriteMode,
        phase_hets: bool,
        mut gv_slice: Option<&mut GvSampleSink<'_>>,
    ) -> (Option<(Vec<u8>, Vec<u8>)>, SymEmStats) {
        let local_len = m_range.len();
        let m_start = m_range.start;
        if h == 0 || local_len <= 1 {
            if em_only {
                return (None, SymEmStats::default());
            }
            let pair = direct_gl_posterior_and_hap_range(
                gl,
                sample,
                m_range,
                mu_ref.sub,
                min_lr,
                prev_splice,
                gv_mode,
                gv_slice,
            );
            return (phase_hets.then_some(pair), SymEmStats::default());
        }

        debug_assert_eq!(p_recomb.len(), local_len);
        debug_assert_eq!(gen_dist.len(), local_len);
        let h_mask = if h >= 128 {
            u128::MAX
        } else {
            (1u128 << h) - 1
        };

        self.configure_h(h, local_len, stride);
        let u_len = self.u_len;
        let markers = gl.base().markers();
        let do_phase = !em_only && phase_hets;

        let mut al_scratch = std::mem::take(&mut self.hap_al);
        let mut ir_scratch = std::mem::take(&mut self.is_ref_buf);
        let mut code_scratch = std::mem::take(&mut self.code_buf);

        // Forward pass storing checkpoints every `stride` markers.
        let mut prev_sum = 1.0_f32;
        for lm in 0..local_len {
            let m = m_start + lm;
            let n_al = gl.n_alleles(m);
            let snp = is_snp.is_none_or(|flags| flags[m]);
            let mr = mu_ref.at(snp);
            let mt = mu_targ.at(snp);
            let two_tier_m = (mt - mr).abs() > TWO_TIER_EPS;
            let eff_min_lr = effective_diploid_min_lr(min_lr, mr);
            let ref_al = Self::load_alleles(source, m, h, &mut al_scratch);
            let splice_mask = if lm == 0 {
                0
            } else {
                source.splice_mask_at(m) & h_mask
            };
            let mut flat_bi_step = false;
            let em_codes: &[u8] = if two_tier_m {
                if n_al == 2 {
                    let em = build_bi_em_two_tier(gl, m, sample, mr, mt, eff_min_lr);
                    if lm > 0 && splice_mask == 0 && is_flat_bi_tt(&em) {
                        flat_bi_step = true;
                        ref_al
                    } else {
                        let is_ref = Self::load_is_ref(source, m, h, &mut ir_scratch);
                        Self::encode_two_tier_codes(ref_al, is_ref, h, n_al, &mut code_scratch);
                        Self::fill_em_rows_bi_two_tier(&mut self.em_rows, h, &code_scratch, &em);
                        &code_scratch[..h]
                    }
                } else {
                    let is_ref = Self::load_is_ref(source, m, h, &mut ir_scratch);
                    Self::encode_two_tier_codes(ref_al, is_ref, h, n_al, &mut code_scratch);
                    self.multi
                        .build_two_tier(gl, m, sample, n_al, mr, mt, eff_min_lr);
                    Self::fill_em_rows_multi_two_tier(
                        &mut self.em_rows,
                        h,
                        &code_scratch,
                        n_al,
                        &self.multi,
                    );
                    &code_scratch[..h]
                }
            } else {
                if n_al == 2 {
                    let em = build_bi_em(gl, m, sample, mr, eff_min_lr);
                    if lm > 0 && splice_mask == 0 && is_flat_bi(&em) {
                        flat_bi_step = true;
                    } else {
                        Self::fill_em_rows_bi_raw(&mut self.em_rows, h, ref_al, &em);
                    }
                } else {
                    self.multi.build(gl, m, sample, n_al, mr, eff_min_lr);
                    Self::fill_em_rows_multi_raw(
                        &mut self.em_rows,
                        &self.multi.l_sym,
                        h,
                        ref_al,
                        n_al,
                    );
                }
                ref_al
            };

            if lm == 0 {
                prev_sum = self.init_marker0(em_codes);
            } else {
                self.em_row_len = h;
                let mut cur_sum = if flat_bi_step {
                    Self::fwd_step_flat_raw(
                        &self.row_offs,
                        h,
                        &self.alpha[..u_len],
                        &self.r_prev[..h],
                        prev_sum,
                        p_recomb[lm],
                        &mut self.next_alpha[..u_len],
                        &mut self.r_cur[..h],
                    )
                } else if splice_mask == 0 {
                    Self::fwd_step_raw(
                        &self.row_offs,
                        &self.em_rows,
                        self.em_row_len,
                        h,
                        &self.alpha[..u_len],
                        &self.r_prev[..h],
                        prev_sum,
                        p_recomb[lm],
                        em_codes,
                        &mut self.next_alpha[..u_len],
                        &mut self.r_cur[..h],
                    )
                } else {
                    Self::fwd_step_seam_raw(
                        &self.row_offs,
                        &self.em_rows,
                        self.em_row_len,
                        h,
                        &self.alpha[..u_len],
                        prev_sum,
                        p_recomb[lm],
                        splice_mask,
                        em_codes,
                        &mut self.seam_stay[..h],
                        &mut self.seam_sw[..h],
                        &mut self.seam_rsw[..h],
                        &mut self.next_alpha[..u_len],
                        &mut self.r_cur[..h],
                    )
                };
                if cur_sum <= 0.0 || !cur_sum.is_finite() {
                    cur_sum = self.init_uniform_alpha();
                } else {
                    std::mem::swap(&mut self.alpha, &mut self.next_alpha);
                    std::mem::swap(&mut self.r_prev, &mut self.r_cur);
                }
                prev_sum = cur_sum;
            }
            if lm % stride == 0 {
                let blk = lm / stride;
                self.chk_rows[blk * u_len..(blk + 1) * u_len]
                    .copy_from_slice(&self.alpha[..u_len]);
                self.chk_sums[blk] = prev_sum;
            }
        }

        // Backward sweep with block recomputation.
        let inv_h2 = 1.0_f32 / ((h * h) as f32);
        let inv_h = 1.0_f32 / (h as f32);
        self.bwd[..u_len].fill(inv_h2);
        let mut has_gamma = false;
        let mut overlap_vote = 0.0_f64;

        let mut em_stats = SymEmStats::default();
        let mut pending_em_lm: Option<(usize, f32)> = None;

        let mut a1_out = if do_phase { vec![0u8; local_len] } else { Vec::new() };
        let mut a2_out = if do_phase { vec![0u8; local_len] } else { Vec::new() };
        let mut het_positions: Vec<usize> = Vec::new();

        let n_blocks = local_len.div_ceil(stride);
        for blk in (0..n_blocks).rev() {
            let lm0 = blk * stride;
            let lm1 = (lm0 + stride).min(local_len);
            let blk_len = lm1 - lm0;

            self.block_fwd[..u_len]
                .copy_from_slice(&self.chk_rows[blk * u_len..(blk + 1) * u_len]);
            self.block_sums[0] = self.chk_sums[blk];
            let s0 = Self::compute_r_from_u(
                &self.row_offs,
                h,
                &self.block_fwd[..u_len],
                &mut self.block_r[..h],
            );
            if s0 <= 0.0 || !s0.is_finite() {
                self.block_fwd[..u_len].fill(inv_h2);
                self.block_r[..h].fill(inv_h);
                self.block_sums[0] = 1.0;
            }
            for off in 1..blk_len {
                let lm = lm0 + off;
                let m = m_start + lm;
                let n_al = gl.n_alleles(m);
                let snp = is_snp.is_none_or(|flags| flags[m]);
                let mr = mu_ref.at(snp);
                let mt = mu_targ.at(snp);
                let two_tier_m = (mt - mr).abs() > TWO_TIER_EPS;
                let eff_min_lr = effective_diploid_min_lr(min_lr, mr);
                let ref_al = Self::load_alleles(source, m, h, &mut al_scratch);
                let splice_mask = source.splice_mask_at(m) & h_mask;
                let mut flat_bi_step = false;
                let em_codes: &[u8] = if two_tier_m {
                    if n_al == 2 {
                        let em = build_bi_em_two_tier(gl, m, sample, mr, mt, eff_min_lr);
                        if splice_mask == 0 && is_flat_bi_tt(&em) {
                            flat_bi_step = true;
                            ref_al
                        } else {
                            let is_ref = Self::load_is_ref(source, m, h, &mut ir_scratch);
                            Self::encode_two_tier_codes(ref_al, is_ref, h, n_al, &mut code_scratch);
                            Self::fill_em_rows_bi_two_tier(&mut self.em_rows, h, &code_scratch, &em);
                            &code_scratch[..h]
                        }
                    } else {
                        let is_ref = Self::load_is_ref(source, m, h, &mut ir_scratch);
                        Self::encode_two_tier_codes(ref_al, is_ref, h, n_al, &mut code_scratch);
                        self.multi
                            .build_two_tier(gl, m, sample, n_al, mr, mt, eff_min_lr);
                        Self::fill_em_rows_multi_two_tier(
                            &mut self.em_rows,
                            h,
                            &code_scratch,
                            n_al,
                            &self.multi,
                        );
                        &code_scratch[..h]
                    }
                } else {
                    if n_al == 2 {
                        let em = build_bi_em(gl, m, sample, mr, eff_min_lr);
                        if splice_mask == 0 && is_flat_bi(&em) {
                            flat_bi_step = true;
                        } else {
                            Self::fill_em_rows_bi_raw(&mut self.em_rows, h, ref_al, &em);
                        }
                    } else {
                        self.multi.build(gl, m, sample, n_al, mr, eff_min_lr);
                        Self::fill_em_rows_multi_raw(
                            &mut self.em_rows,
                            &self.multi.l_sym,
                            h,
                            ref_al,
                            n_al,
                        );
                    }
                    ref_al
                };
                self.em_row_len = h;
                let prev_off = (off - 1) * u_len;
                let cur_off = off * u_len;
                let pr_off = (off - 1) * h;
                let cr_off = off * h;
                let (prev_slice, cur_slice) = self.block_fwd.split_at_mut(cur_off);
                let (pr_slice, cr_slice) = self.block_r.split_at_mut(cr_off);
                let mut csum = if flat_bi_step {
                    Self::fwd_step_flat_raw(
                        &self.row_offs,
                        h,
                        &prev_slice[prev_off..prev_off + u_len],
                        &pr_slice[pr_off..pr_off + h],
                        self.block_sums[off - 1],
                        p_recomb[lm],
                        &mut cur_slice[..u_len],
                        &mut cr_slice[..h],
                    )
                } else if splice_mask == 0 {
                    Self::fwd_step_raw(
                        &self.row_offs,
                        &self.em_rows,
                        self.em_row_len,
                        h,
                        &prev_slice[prev_off..prev_off + u_len],
                        &pr_slice[pr_off..pr_off + h],
                        self.block_sums[off - 1],
                        p_recomb[lm],
                        em_codes,
                        &mut cur_slice[..u_len],
                        &mut cr_slice[..h],
                    )
                } else {
                    Self::fwd_step_seam_raw(
                        &self.row_offs,
                        &self.em_rows,
                        self.em_row_len,
                        h,
                        &prev_slice[prev_off..prev_off + u_len],
                        self.block_sums[off - 1],
                        p_recomb[lm],
                        splice_mask,
                        em_codes,
                        &mut self.seam_stay[..h],
                        &mut self.seam_sw[..h],
                        &mut self.seam_rsw[..h],
                        &mut cur_slice[..u_len],
                        &mut cr_slice[..h],
                    )
                };
                if csum <= 0.0 || !csum.is_finite() {
                    cur_slice[..u_len].fill(inv_h2);
                    cr_slice[..h].fill(inv_h);
                    csum = 1.0;
                }
                self.block_sums[off] = csum;
            }

            // Finish pending cross-block EM transition (only reached when splice_mask == 0).
            if let Some((plm, pb_sum)) = pending_em_lm.take() {
                let last_off = blk_len - 1;
                Self::accum_sym_em_switch(
                    &self.row_offs,
                    h,
                    inv_h,
                    inv_h2,
                    &self.block_fwd[last_off * u_len..(last_off + 1) * u_len],
                    &self.block_r[last_off * h..(last_off + 1) * h],
                    self.block_sums[last_off],
                    &self.next_bwd[..u_len],
                    &self.b_row[..h],
                    pb_sum,
                    p_recomb[plm],
                    gen_dist[plm],
                    &mut em_stats.sw_dist,
                    &mut em_stats.sw_sum,
                );
            }

            for off in (0..blk_len).rev() {
                let lm = lm0 + off;
                let m = m_start + lm;
                let n_al = gl.n_alleles(m);
                let n_gt = gl.n_genotypes(m);
                let snp = is_snp.is_none_or(|flags| flags[m]);
                let mr = mu_ref.at(snp);
                let mt = mu_targ.at(snp);
                let two_tier_m = (mt - mr).abs() > TWO_TIER_EPS;
                let eff_min_lr = effective_diploid_min_lr(min_lr, mr);
                let ref_al = Self::load_alleles(source, m, h, &mut al_scratch);
                let is_ref_opt: Option<&[u8]> = if two_tier_m {
                    Some(Self::load_is_ref(source, m, h, &mut ir_scratch))
                } else {
                    None
                };
                let f_row = &self.block_fwd[off * u_len..(off + 1) * u_len];

                let (ba1, ba2, best_p, is_hard, bi_em_hom, bi_em_tt) = if let Some(is_ref) = is_ref_opt {
                    if n_al == 2 {
                        let em = build_bi_em_two_tier(gl, m, sample, mr, mt, eff_min_lr);
                        self.q_tier = [[0.0; 4]; 3];
                        for i in 0..h {
                            let uoff = self.row_offs[i];
                            let len = h - i;
                            let si = ref_al[i] as usize;
                            let ti = (1 - is_ref[i]) as usize;
                            let fr = &f_row[uoff..uoff + len];
                            let br = &self.bwd[uoff..uoff + len];
                            let p0 = fr[0] * br[0];
                            let diag_tier = if ti == 0 { 0 } else { 2 };
                            self.q_tier[diag_tier][si * 2 + si] += p0;
                            for k in 1..len {
                                let j = i + k;
                                let sj = ref_al[j] as usize;
                                let tj = (1 - is_ref[j]) as usize;
                                let p2 = fr[k] * br[k];
                                let p2 = p2 + p2;
                                if ti == tj {
                                    let t_idx = if ti == 0 { 0 } else { 2 };
                                    self.q_tier[t_idx][si * 2 + sj] += p2;
                                } else if ti == 0 {
                                    self.q_tier[1][si * 2 + sj] += p2;
                                } else {
                                    self.q_tier[1][sj * 2 + si] += p2;
                                }
                            }
                        }
                        let (gp, mc_r, ms_r, mc_t, ms_t) =
                            deconvolve_bi_two_tier(self.q_tier, &em, mr, mt, em_only);
                        if em_only && em.hard_gt.is_none() && is_informative_bi(em.l_raw) {
                            if snp {
                                em_stats.mc_ref_sub += mc_r;
                                em_stats.ms_ref_sub += ms_r;
                                em_stats.mc_targ_sub += mc_t;
                                em_stats.ms_targ_sub += ms_t;
                            } else {
                                em_stats.mc_ref_len += mc_r;
                                em_stats.ms_ref_len += ms_r;
                                em_stats.mc_targ_len += mc_t;
                                em_stats.ms_targ_len += ms_t;
                            }
                        }
                        let gp_eff = if let Some(gvs) = gv_slice.as_deref_mut() {
                            gvs.write_bi(m, markers.cum_genotypes(m) as usize, gp, gv_mode)
                        } else {
                            gp
                        };
                        let (b1, b2, bp) = best_gt_from_slice(2, &gp_eff);
                        (b1, b2, bp, em.hard_gt, None, Some(em))
                    } else {
                        self.multi
                            .build_two_tier(gl, m, sample, n_al, mr, mt, eff_min_lr);
                        let aa = n_al * n_al;
                        self.multi.q_ord.resize(aa, 0.0);
                        self.multi.q_ord_rt.resize(aa, 0.0);
                        self.multi.q_ord_tt.resize(aa, 0.0);
                        self.multi.q_ord[..aa].fill(0.0);
                        self.multi.q_ord_rt[..aa].fill(0.0);
                        self.multi.q_ord_tt[..aa].fill(0.0);
                        for i in 0..h {
                            let uoff = self.row_offs[i];
                            let len = h - i;
                            let si = ref_al[i] as usize;
                            let ti = (1 - is_ref[i]) as usize;
                            let fr = &f_row[uoff..uoff + len];
                            let br = &self.bwd[uoff..uoff + len];
                            let p0 = fr[0] * br[0];
                            if ti == 0 {
                                self.multi.q_ord[si * n_al + si] += p0;
                            } else {
                                self.multi.q_ord_tt[si * n_al + si] += p0;
                            }
                            for k in 1..len {
                                let j = i + k;
                                let sj = ref_al[j] as usize;
                                let tj = (1 - is_ref[j]) as usize;
                                let p = fr[k] * br[k];
                                if ti == 0 && tj == 0 {
                                    self.multi.q_ord[si * n_al + sj] += p;
                                    self.multi.q_ord[sj * n_al + si] += p;
                                } else if ti == 1 && tj == 1 {
                                    self.multi.q_ord_tt[si * n_al + sj] += p;
                                    self.multi.q_ord_tt[sj * n_al + si] += p;
                                } else if ti == 0 {
                                    self.multi.q_ord_rt[si * n_al + sj] += p + p;
                                } else {
                                    self.multi.q_ord_rt[sj * n_al + si] += p + p;
                                }
                            }
                        }
                        self.gp_buf.resize(n_gt, 0.0);
                        let (mc_r, ms_r, mc_t, ms_t) = self.multi.deconvolve_two_tier_to_gp(
                            n_al,
                            &mut self.gp_buf,
                            mr,
                            mt,
                            em_only,
                        );
                        if em_only
                            && self.multi.hard_gt.is_none()
                            && is_informative_slice(&self.multi.l_raw)
                        {
                            if snp {
                                em_stats.mc_ref_sub += mc_r;
                                em_stats.ms_ref_sub += ms_r;
                                em_stats.mc_targ_sub += mc_t;
                                em_stats.ms_targ_sub += ms_t;
                            } else {
                                em_stats.mc_ref_len += mc_r;
                                em_stats.ms_ref_len += ms_r;
                                em_stats.mc_targ_len += mc_t;
                                em_stats.ms_targ_len += ms_t;
                            }
                        }
                        if let Some(gvs) = gv_slice.as_deref_mut() {
                            gvs.write_multi(
                                m,
                                markers.cum_genotypes(m) as usize,
                                &mut self.gp_buf,
                                gv_mode,
                            );
                        }
                        let (b1, b2, bp) = best_gt_from_slice(n_al, &self.gp_buf);
                        (b1, b2, bp, self.multi.hard_gt, None, None)
                    }
                } else if n_al == 2 {
                    let em = build_bi_em(gl, m, sample, mr, eff_min_lr);
                    let mut q_tot = 0.0_f32;
                    self.q_bi = [0.0; 3];
                    for (dst, &a) in self.ref_al_f32[..h].iter_mut().zip(ref_al[..h].iter()) {
                        *dst = a as f32;
                    }
                    for i in 0..h {
                        let uoff = self.row_offs[i];
                        let len = h - i;
                        let si = ref_al[i] as usize;
                        let fr = &f_row[uoff..uoff + len];
                        let br = &self.bwd[uoff..uoff + len];
                        let p0 = fr[0] * br[0];
                        let fr_tail = &fr[1..len];
                        let br_tail = &br[1..len];
                        let af_tail = &self.ref_al_f32[i + 1..h];
                        let tail_len = len - 1;
                        let mut tot_acc = [0.0_f32; 4];
                        let mut alt_acc = [0.0_f32; 4];
                        let mut f_it = fr_tail.chunks_exact(4);
                        let mut b_it = br_tail.chunks_exact(4);
                        let mut a_it = af_tail.chunks_exact(4);
                        while let (Some(fc), Some(bc), Some(ac)) =
                            (f_it.next(), b_it.next(), a_it.next())
                        {
                            for l in 0..4 {
                                let p = fc[l] * bc[l];
                                tot_acc[l] += p;
                                alt_acc[l] += ac[l] * p;
                            }
                        }
                        let rem_start = tail_len & !3;
                        let mut rem_tot = 0.0_f32;
                        let mut rem_alt = 0.0_f32;
                        for idx in rem_start..tail_len {
                            let p = fr_tail[idx] * br_tail[idx];
                            rem_tot += p;
                            rem_alt += af_tail[idx] * p;
                        }
                        let off_tot2 =
                            2.0_f32 * ((tot_acc[0] + tot_acc[1]) + (tot_acc[2] + tot_acc[3]) + rem_tot);
                        let off_alt2 =
                            2.0_f32 * ((alt_acc[0] + alt_acc[1]) + (alt_acc[2] + alt_acc[3]) + rem_alt);
                        self.q_bi[si + si] += p0;
                        self.q_bi[si] += off_tot2 - off_alt2;
                        self.q_bi[si + 1] += off_alt2;
                        q_tot += p0 + off_tot2;
                    }
                    let (gp, e_mut) = deconvolve_bi(self.q_bi, &em, mr);
                    if em_only && em.hard_gt.is_none() && q_tot > 0.0 && is_informative_bi(em.l_raw) {
                        if snp {
                            em_stats.mc_ref_sub += 2.0;
                            em_stats.ms_ref_sub += e_mut as f64;
                        } else {
                            em_stats.mc_ref_len += 2.0;
                            em_stats.ms_ref_len += e_mut as f64;
                        }
                    }
                    let gp_eff = if let Some(gvs) = gv_slice.as_deref_mut() {
                        gvs.write_bi(m, markers.cum_genotypes(m) as usize, gp, gv_mode)
                    } else {
                        gp
                    };
                    let (b1, b2, bp) = best_gt_from_slice(2, &gp_eff);
                    (b1, b2, bp, em.hard_gt, Some(em), None)
                } else {
                    self.multi.build(gl, m, sample, n_al, mr, eff_min_lr);
                    let aa = n_al * n_al;
                    self.multi.q_ord.resize(aa, 0.0);
                    self.multi.q_ord[..aa].fill(0.0);
                    let mut q_tot = 0.0_f32;
                    for i in 0..h {
                        let uoff = self.row_offs[i];
                        let len = h - i;
                        let si = ref_al[i] as usize;
                        let fr = &f_row[uoff..uoff + len];
                        let br = &self.bwd[uoff..uoff + len];
                        let p0 = fr[0] * br[0];
                        self.multi.q_ord[si * n_al + si] += p0;
                        q_tot += p0;
                        for k in 1..len {
                            let sj = ref_al[i + k] as usize;
                            let p = fr[k] * br[k];
                            self.multi.q_ord[si * n_al + sj] += p;
                            self.multi.q_ord[sj * n_al + si] += p;
                            q_tot += p + p;
                        }
                    }
                    self.gp_buf.resize(n_gt, 0.0);
                    let e_mut = self
                        .multi
                        .deconvolve_to_gp(n_al, &mut self.gp_buf, mr, em_only);
                    if em_only
                        && self.multi.hard_gt.is_none()
                        && q_tot > 0.0
                        && is_informative_slice(&self.multi.l_raw)
                    {
                        if snp {
                            em_stats.mc_ref_sub += 2.0;
                            em_stats.ms_ref_sub += e_mut as f64;
                        } else {
                            em_stats.mc_ref_len += 2.0;
                            em_stats.ms_ref_len += e_mut as f64;
                        }
                    }
                    if let Some(gvs) = gv_slice.as_deref_mut() {
                        gvs.write_multi(
                            m,
                            markers.cum_genotypes(m) as usize,
                            &mut self.gp_buf,
                            gv_mode,
                        );
                    }
                    let (b1, b2, bp) = best_gt_from_slice(n_al, &self.gp_buf);
                    (b1, b2, bp, self.multi.hard_gt, None, None)
                };

                // Exact antisymmetric pairwise het phasing.
                if do_phase {
                    if m < prev_splice {
                        let o1 = gl.allele1(m, sample).max(0) as u8;
                        let o2 = gl.allele2(m, sample).max(0) as u8;
                        a1_out[lm] = o1;
                        a2_out[lm] = o2;
                        if o1 != o2 && has_gamma {
                            let (lo, hi) = if o1 < o2 { (o1, o2) } else { (o2, o1) };
                            let ov_sign = if o1 < o2 { 1.0_f64 } else { -1.0_f64 };
                            let mut c_val = 0.0_f64;
                            for i in 0..h {
                                let si = ref_al[i];
                                if si != lo && si != hi {
                                    continue;
                                }
                                let uoff = self.row_offs[i];
                                let len = h - i;
                                let fr = &f_row[uoff..uoff + len];
                                let gr = &self.gamma[uoff..uoff + len];
                                let target_sj = if si == lo { hi } else { lo };
                                let s_sign = if si == lo { 1.0_f64 } else { -1.0_f64 };
                                for k in 1..len {
                                    if ref_al[i + k] == target_sj {
                                        c_val += s_sign * (fr[k] as f64) * (gr[k] as f64);
                                    }
                                }
                            }
                            overlap_vote += ov_sign * c_val;
                        }
                    } else if ba1 == ba2 {
                        a1_out[lm] = ba1;
                        a2_out[lm] = ba2;
                    } else if let Some((o1, o2, true)) = is_hard {
                        a1_out[lm] = o1;
                        a2_out[lm] = o2;
                    } else {
                        let (lo, hi) = (ba1, ba2);
                        let mut c_val = 0.0_f64;
                        if has_gamma {
                            for i in 0..h {
                                let si = ref_al[i];
                                if si != lo && si != hi {
                                    continue;
                                }
                                let uoff = self.row_offs[i];
                                let len = h - i;
                                let fr = &f_row[uoff..uoff + len];
                                let gr = &self.gamma[uoff..uoff + len];
                                let target_sj = if si == lo { hi } else { lo };
                                let s_sign = if si == lo { 1.0_f64 } else { -1.0_f64 };
                                for k in 1..len {
                                    if ref_al[i + k] == target_sj {
                                        c_val += s_sign * (fr[k] as f64) * (gr[k] as f64);
                                    }
                                }
                            }
                        }
                        let orient: i8 = if has_gamma && c_val != 0.0 {
                            if c_val > 0.0 { 1 } else { -1 }
                        } else {
                            1
                        };
                        if orient > 0 {
                            a1_out[lm] = lo;
                            a2_out[lm] = hi;
                        } else {
                            a1_out[lm] = hi;
                            a2_out[lm] = lo;
                        }
                        het_positions.push(lm);

                        if best_p >= CONF_HET_PROB || !has_gamma || c_val == 0.0 {
                            let os = orient as f32;
                            self.gamma[..u_len].fill(0.0);
                            for i in 0..h {
                                let si = ref_al[i];
                                if si != lo && si != hi {
                                    continue;
                                }
                                let uoff = self.row_offs[i];
                                let len = h - i;
                                let br = &self.bwd[uoff..uoff + len];
                                let gr = &mut self.gamma[uoff..uoff + len];
                                let target_sj = if si == lo { hi } else { lo };
                                let s_sign = if si == lo { os } else { -os };
                                for k in 1..len {
                                    if ref_al[i + k] == target_sj {
                                        gr[k] = s_sign * br[k];
                                    }
                                }
                            }
                            has_gamma = true;
                        }
                    }
                }

                // Propagate backward message (and gamma) from lm -> lm - 1.
                if lm > 0 {
                    let p_rec = p_recomb[lm];
                    let splice_mask = source.splice_mask_at(m) & h_mask;
                    let flat_bi_fast = !em_only
                        && splice_mask == 0
                        && (bi_em_hom.as_ref().is_some_and(is_flat_bi)
                            || bi_em_tt.as_ref().is_some_and(is_flat_bi_tt));
                    if flat_bi_fast {
                        let b_sum = Self::compute_r_from_u(
                            &self.row_offs,
                            h,
                            &self.bwd[..u_len],
                            &mut self.b_row[..h],
                        );
                        if b_sum <= 0.0 || !b_sum.is_finite() {
                            self.bwd[..u_len].fill(inv_h2);
                        } else {
                            let inv_b = 1.0_f32 / b_sum;
                            let one_m = 1.0_f32 - p_rec;
                            let r0_n = one_m * one_m * inv_b;
                            let r1_n = one_m * p_rec * inv_h * inv_b;
                            let r2_n = p_rec * p_rec * inv_h2 * b_sum * inv_b;
                            for i in 0..h {
                                let uoff = self.row_offs[i];
                                let len = h - i;
                                let br = &mut self.bwd[uoff..uoff + len];
                                let a_i = r1_n * self.b_row[i] + r2_n;
                                br[0] = r0_n * br[0] + (r1_n + r1_n) * self.b_row[i] + r2_n;
                                let b_tail = &self.b_row[i + 1..h];
                                let br_tail = &mut br[1..len];
                                for (dst, &bv) in br_tail.iter_mut().zip(b_tail.iter()) {
                                    *dst = r0_n * *dst + r1_n * bv + a_i;
                                }
                            }
                            if do_phase && has_gamma {
                                self.d_gamma[..h].fill(0.0);
                                for i in 0..h {
                                    let uoff = self.row_offs[i];
                                    let len = h - i;
                                    let gr = &self.gamma[uoff..uoff + len];
                                    let mut dg_i = 0.0_f32;
                                    for k in 1..len {
                                        let v = gr[k];
                                        dg_i += v;
                                        self.d_gamma[i + k] -= v;
                                    }
                                    self.d_gamma[i] += dg_i;
                                }
                                let mut max_abs_g = 0.0_f32;
                                for i in 0..h {
                                    let uoff = self.row_offs[i];
                                    let len = h - i;
                                    let gr = &mut self.gamma[uoff..uoff + len];
                                    let dgi = self.d_gamma[i];
                                    gr[0] = 0.0;
                                    for k in 1..len {
                                        let v = r0_n * gr[k] + r1_n * (dgi - self.d_gamma[i + k]);
                                        gr[k] = v;
                                        let av = v.abs();
                                        if av > max_abs_g {
                                            max_abs_g = av;
                                        }
                                    }
                                }
                                if max_abs_g > 0.0 && max_abs_g < GAMMA_RESCALE_LO {
                                    for x in &mut self.gamma[..u_len] {
                                        *x *= GAMMA_RESCALE_HI;
                                    }
                                    overlap_vote *= GAMMA_RESCALE_HI as f64;
                                } else if max_abs_g > GAMMA_RESCALE_HI {
                                    let s = 1.0_f32 / GAMMA_RESCALE_HI;
                                    for x in &mut self.gamma[..u_len] {
                                        *x *= s;
                                    }
                                    overlap_vote *= s as f64;
                                }
                            }
                        }
                    } else {
                        let em_codes: &[u8] = if let Some(is_ref) = is_ref_opt {
                            Self::encode_two_tier_codes(ref_al, is_ref, h, n_al, &mut code_scratch);
                            if let Some(ref em) = bi_em_tt {
                                Self::fill_em_rows_bi_two_tier(&mut self.em_rows, h, &code_scratch, em);
                            } else {
                                Self::fill_em_rows_multi_two_tier(
                                    &mut self.em_rows,
                                    h,
                                    &code_scratch,
                                    n_al,
                                    &self.multi,
                                );
                            }
                            &code_scratch[..h]
                        } else {
                            if let Some(ref em) = bi_em_hom {
                                Self::fill_em_rows_bi_raw(&mut self.em_rows, h, ref_al, em);
                            } else {
                                Self::fill_em_rows_multi_raw(
                                    &mut self.em_rows,
                                    &self.multi.l_sym,
                                    h,
                                    ref_al,
                                    n_al,
                                );
                            }
                            ref_al
                        };
                        self.em_row_len = h;
                        let row_stride = self.em_row_len;

                        self.b_row[..h].fill(0.0);
                        let mut b_sum = 0.0_f32;
                        for i in 0..h {
                            let uoff = self.row_offs[i];
                            let len = h - i;
                            let ci = em_codes[i] as usize;
                            let em_row = &self.em_rows[ci * row_stride + i..ci * row_stride + h];
                            let br = &self.bwd[uoff..uoff + len];
                            let nb = &mut self.next_bwd[uoff..uoff + len];
                            let v0 = em_row[0] * br[0];
                            nb[0] = v0;
                            let e_tail = &em_row[1..len];
                            let br_tail = &br[1..len];
                            let nb_tail = &mut nb[1..len];
                            let brow_tail = &mut self.b_row[i + 1..h];
                            let tail_len = len - 1;
                            let mut acc = [0.0_f32; 4];
                            let mut e_it = e_tail.chunks_exact(4);
                            let mut b_it = br_tail.chunks_exact(4);
                            let mut n_it = nb_tail.chunks_exact_mut(4);
                            let mut br_it = brow_tail.chunks_exact_mut(4);
                            while let (Some(ec), Some(bc), Some(nc), Some(brc)) =
                                (e_it.next(), b_it.next(), n_it.next(), br_it.next())
                            {
                                for l in 0..4 {
                                    let v = ec[l] * bc[l];
                                    nc[l] = v;
                                    brc[l] += v;
                                    acc[l] += v;
                                }
                            }
                            let rem_start = tail_len & !3;
                            let mut rem_sum = 0.0_f32;
                            for idx in rem_start..tail_len {
                                let v = e_tail[idx] * br_tail[idx];
                                nb_tail[idx] = v;
                                brow_tail[idx] += v;
                                rem_sum += v;
                            }
                            let row_offdiag = (acc[0] + acc[1]) + (acc[2] + acc[3]) + rem_sum;
                            self.b_row[i] += v0 + row_offdiag;
                            b_sum += v0 + row_offdiag + row_offdiag;
                        }

                        // Skip EM switch accumulation on seam markers so track evictions don't inflate `lambda`.
                        if em_only && splice_mask == 0 && b_sum > 0.0 && b_sum.is_finite() {
                            if off > 0 {
                                Self::accum_sym_em_switch(
                                    &self.row_offs,
                                    h,
                                    inv_h,
                                    inv_h2,
                                    &self.block_fwd[(off - 1) * u_len..off * u_len],
                                    &self.block_r[(off - 1) * h..off * h],
                                    self.block_sums[off - 1],
                                    &self.next_bwd[..u_len],
                                    &self.b_row[..h],
                                    b_sum,
                                    p_rec,
                                    gen_dist[lm],
                                    &mut em_stats.sw_dist,
                                    &mut em_stats.sw_sum,
                                );
                            } else {
                                pending_em_lm = Some((lm, b_sum));
                            }
                        }

                        if b_sum <= 0.0 || !b_sum.is_finite() {
                            self.bwd[..u_len].fill(inv_h2);
                        } else {
                            let inv_b = 1.0_f32 / b_sum;
                            if splice_mask == 0 {
                                let one_m = 1.0_f32 - p_rec;
                                let r0_n = one_m * one_m * inv_b;
                                let r1_n = one_m * p_rec * inv_h * inv_b;
                                let r2_n = p_rec * p_rec * inv_h2 * b_sum * inv_b;
                                for i in 0..h {
                                    let uoff = self.row_offs[i];
                                    let len = h - i;
                                    let be_row = &self.next_bwd[uoff..uoff + len];
                                    let br = &mut self.bwd[uoff..uoff + len];
                                    let a_i = r1_n * self.b_row[i] + r2_n;
                                    br[0] = r0_n * be_row[0] + (r1_n + r1_n) * self.b_row[i] + r2_n;
                                    let b_tail = &self.b_row[i + 1..h];
                                    let be_tail = &be_row[1..len];
                                    let br_tail = &mut br[1..len];
                                    for ((dst, &be), &bv) in
                                        br_tail.iter_mut().zip(be_tail.iter()).zip(b_tail.iter())
                                    {
                                        *dst = r0_n * be + r1_n * bv + a_i;
                                    }
                                }
                            } else {
                                Self::fill_seam_vectors(
                                    h,
                                    splice_mask,
                                    p_rec,
                                    &mut self.seam_stay[..h],
                                    &mut self.seam_sw[..h],
                                );
                                for i in 0..h {
                                    let uoff = self.row_offs[i];
                                    let len = h - i;
                                    let be_row = &self.next_bwd[uoff..uoff + len];
                                    let br = &mut self.bwd[uoff..uoff + len];
                                    let st_i = self.seam_stay[i];
                                    let sw_i = self.seam_sw[i];
                                    let bi_row = self.b_row[i];
                                    br[0] = inv_b
                                        * (st_i * st_i * be_row[0]
                                            + 2.0 * st_i * sw_i * bi_row
                                            + sw_i * sw_i * b_sum);
                                    for k in 1..len {
                                        let j = i + k;
                                        let st_j = self.seam_stay[j];
                                        let sw_j = self.seam_sw[j];
                                        br[k] = inv_b
                                            * (st_i * st_j * be_row[k]
                                                + st_i * sw_j * bi_row
                                                + sw_i * st_j * self.b_row[j]
                                                + sw_i * sw_j * b_sum);
                                    }
                                }
                            }

                            // Propagate antisymmetric gamma message (exact adjoint on seams too).
                            if do_phase && has_gamma {
                                self.d_gamma[..h].fill(0.0);
                                for i in 0..h {
                                    let uoff = self.row_offs[i];
                                    let len = h - i;
                                    let ci = em_codes[i] as usize;
                                    let em_row =
                                        &self.em_rows[ci * row_stride + i..ci * row_stride + h];
                                    let gr = &self.gamma[uoff..uoff + len];
                                    let ng = &mut self.next_gamma[uoff..uoff + len];
                                    ng[0] = 0.0;
                                    let mut dg_i = 0.0_f32;
                                    for k in 1..len {
                                        let v = em_row[k] * gr[k];
                                        ng[k] = v;
                                        dg_i += v;
                                        self.d_gamma[i + k] -= v;
                                    }
                                    self.d_gamma[i] += dg_i;
                                }
                                let mut max_abs_g = 0.0_f32;
                                if splice_mask == 0 {
                                    let one_m = 1.0_f32 - p_rec;
                                    let r0_n = one_m * one_m * inv_b;
                                    let r1_n = one_m * p_rec * inv_h * inv_b;
                                    for i in 0..h {
                                        let uoff = self.row_offs[i];
                                        let len = h - i;
                                        let ng = &self.next_gamma[uoff..uoff + len];
                                        let gr = &mut self.gamma[uoff..uoff + len];
                                        let dgi = self.d_gamma[i];
                                        gr[0] = 0.0;
                                        for k in 1..len {
                                            let v = r0_n * ng[k] + r1_n * (dgi - self.d_gamma[i + k]);
                                            gr[k] = v;
                                            let av = v.abs();
                                            if av > max_abs_g {
                                                max_abs_g = av;
                                            }
                                        }
                                    }
                                } else {
                                    for i in 0..h {
                                        let uoff = self.row_offs[i];
                                        let len = h - i;
                                        let ng = &self.next_gamma[uoff..uoff + len];
                                        let gr = &mut self.gamma[uoff..uoff + len];
                                        let st_i = self.seam_stay[i];
                                        let sw_i = self.seam_sw[i];
                                        let dgi = self.d_gamma[i];
                                        gr[0] = 0.0;
                                        for k in 1..len {
                                            let j = i + k;
                                            let st_j = self.seam_stay[j];
                                            let sw_j = self.seam_sw[j];
                                            let v = inv_b
                                                * (st_i * st_j * ng[k]
                                                    + st_i * sw_j * dgi
                                                    - sw_i * st_j * self.d_gamma[j]);
                                            gr[k] = v;
                                            let av = v.abs();
                                            if av > max_abs_g {
                                                max_abs_g = av;
                                            }
                                        }
                                    }
                                }
                                if max_abs_g > 0.0 && max_abs_g < GAMMA_RESCALE_LO {
                                    for x in &mut self.gamma[..u_len] {
                                        *x *= GAMMA_RESCALE_HI;
                                    }
                                    overlap_vote *= GAMMA_RESCALE_HI as f64;
                                } else if max_abs_g > GAMMA_RESCALE_HI {
                                    let s = 1.0_f32 / GAMMA_RESCALE_HI;
                                    for x in &mut self.gamma[..u_len] {
                                        *x *= s;
                                    }
                                    overlap_vote *= s as f64;
                                }
                            }
                        }
                    }
                }
            }
        }

        self.hap_al = al_scratch;
        self.is_ref_buf = ir_scratch;
        self.code_buf = code_scratch;
        if em_only {
            return (None, em_stats);
        }
        if !do_phase {
            return (None, SymEmStats::default());
        }
        if m_start < prev_splice && prev_splice > 0 && overlap_vote < 0.0 {
            for &lm in &het_positions {
                std::mem::swap(&mut a1_out[lm], &mut a2_out[lm]);
            }
        }
        (Some((a1_out, a2_out)), SymEmStats::default())
    }
}

// ============================================================================
// Path A: Exact All-Panel Symmetric Diploid L&S Forward-Backward (H_ref <= 192)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_exact_sym_path(
    config: &Config,
    gl_fwd: &GlView<'_>,
    ref_panel: &RefPanel,
    gen_dist: &[f32],
    min_lr: f32,
    prev_splice: usize,
    seed: i64,
    gv: &mut GenotypeValues,
) -> Vec<HapPair> {
    let t0 = Instant::now();
    let n_markers = gl_fwd.n_markers();
    let n_samples = gl_fwd.n_samples();
    let h_ref = ref_panel.n_haps();
    let stride = chk_stride(n_markers);
    let pool = BitHapPool::from_ref_panel(ref_panel);
    let all_donors: Vec<u32> = (0..h_ref as u32).collect();
    let source = AlleleSource::Pool(&pool, &all_donors);

    let base_lambda = initial_lambda(config, h_ref);
    let mut lambda = base_lambda;
    let mut mu = config.err(h_ref.max(1)).clamp(MU_MIN, MU_MAX);
    let f_obs = if config.em && n_markers > 1 {
        gl_observation_info_fraction(gl_fwd)
    } else {
        1.0
    };

    let t_em0 = Instant::now();
    if config.em && n_markers > 1 {
        let em_samples = deterministic_em_samples(n_samples, MAX_SYM_EM_SAMPLES, seed ^ 0x51A7);
        for _it in 0..MAX_SYM_EM_ITERS {
            let prev_l = lambda;
            let prev_m = mu;
            let p_recomb = compute_p_recomb(&gen_dist, lambda);
            let rows: Vec<SymEmStats> = em_samples
                .par_iter()
                .map_init(
                    || SymWorkspace::new(h_ref, n_markers, stride),
                    |ws, &s| {
                        let mu_p = MuPair::uniform(mu);
                        ws.run_sample(
                            &source,
                            h_ref,
                            gl_fwd,
                            s,
                            0..n_markers,
                            &p_recomb,
                            &gen_dist,
                            None,
                            mu_p,
                            mu_p,
                            min_lr,
                            prev_splice,
                            stride,
                            true,
                            GvWriteMode::None,
                            false,
                            None,
                        )
                        .1
                    },
                )
                .collect();
            let mut est = ParamEstimates::new();
            let mut mut_rows: Vec<(f64, f64)> = Vec::with_capacity(rows.len());
            for st in rows {
                if st.mc_ref_sub > 0.0
                    && st.ms_ref_sub > 0.0
                    && st.mc_ref_sub.is_finite()
                    && st.ms_ref_sub.is_finite()
                {
                    mut_rows.push((st.mc_ref_sub, st.ms_ref_sub));
                }
                est.add_switch_data(st.sw_dist, st.sw_sum);
            }
            if let Some(ri) = est.recomb_intensity()
                && ri.is_finite()
                && ri > 0.0
            {
                lambda = adjust_em_lambda(
                    ri,
                    base_lambda,
                    f_obs,
                    n_markers,
                    total_cm_span(&gen_dist),
                    true,
                );
            }
            if let Some(pm) = deterministic_weighted_p_mismatch(&mut mut_rows)
                && pm.is_finite()
                && pm > 0.0
            {
                mu = pm.clamp(MU_MIN, MU_MAX);
            }
            if em_step_converged(prev_l, lambda, prev_m, mu, EM_REL_TOL_3PCT, EM_REL_TOL_3PCT) {
                break;
            }
        }
    }
    let em_s = t_em0.elapsed().as_secs_f64();

    let t_dip0 = Instant::now();
    let p_recomb = compute_p_recomb(&gen_dist, lambda);
    let total_gt = gl_fwd.total_genotypes();
    let out: Vec<HapPair> = if total_gt > 0 {
        let mut chunks = collect_gv_sample_sinks(gv, n_samples);
        chunks
            .par_iter_mut()
            .enumerate()
            .map_init(
                || SymWorkspace::new(h_ref, n_markers, stride),
                |ws, (s, gv_slice)| {
                    if n_markers == 1 {
                        direct_gl_posterior_and_hap(gl_fwd, s, mu, min_lr, prev_splice, gv_slice)
                    } else {
                        let mu_p = MuPair::uniform(mu);
                        let (a1, a2) = ws
                            .run_sample(
                                &source,
                                h_ref,
                                gl_fwd,
                                s,
                                0..n_markers,
                                &p_recomb,
                                &gen_dist,
                                None,
                                mu_p,
                                mu_p,
                                min_lr,
                                prev_splice,
                                stride,
                                false,
                                GvWriteMode::Replace,
                                true,
                                Some(gv_slice),
                            )
                            .0
                            .expect("final exact sym pass always returns HapPair");
                        HapPair::new(s, a1, a2)
                    }
                },
            )
            .collect()
    } else {
        (0..n_samples)
            .map(|s| HapPair::new(s, vec![0u8; n_markers], vec![0u8; n_markers]))
            .collect()
    };
    let dip_s = t_dip0.elapsed().as_secs_f64();
    if config.profile {
        eprintln!(
            "[PROFILE_GL] mode=exact_sym H_ref={h_ref} N={n_samples} M={n_markers} lambda={lambda:.5} mu={mu:.6} f_obs={f_obs:.4} pbwt_s=0.000 em_s={em_s:.3} gibbs_s=0.000 dip_s={dip_s:.3} total_s={:.3}",
            t0.elapsed().as_secs_f64()
        );
    }
    out
}

// ============================================================================
// Path B: General Two-Stage PBWT + Continuous-GL L&S (Haploid Gibbs + Mosaic Sym FB)
// ============================================================================

struct HaploidWorkspace {
    use_avx512: bool,
    fwd: Vec<f32>,
    bwd: Vec<f32>,
    chk_rows: Vec<f32>,
    chk_sums: Vec<f32>,
    block_fwd: Vec<f32>,
    block_sums: Vec<f32>,
    trans_bi_bits: Vec<u64>,
    hap_al: Vec<u8>,
    sampled_al: Vec<u8>,
    union_donors: Vec<u32>,
    f1: Vec<f32>,
    f2: Vec<f32>,
    b1: Vec<f32>,
    b2: Vec<f32>,
    b1_chk: Vec<f32>,
    b2_chk: Vec<f32>,
    b1_block: Vec<f32>,
    b2_block: Vec<f32>,
    b1_sums: Vec<f32>,
    b2_sums: Vec<f32>,
    b1_blk_sums: Vec<f32>,
    b2_blk_sums: Vec<f32>,
}

impl HaploidWorkspace {
    fn new(k_max: usize, n_markers: usize, stride: usize) -> Self {
        let n_chk = n_markers.div_ceil(stride);
        let n_words = k_max.div_ceil(64);
        Self {
            use_avx512: hmm::has_avx512(),
            fwd: vec![0.0; k_max],
            bwd: vec![0.0; k_max],
            chk_rows: vec![0.0; n_chk * k_max],
            chk_sums: vec![0.0; n_chk],
            block_fwd: vec![0.0; stride * k_max],
            block_sums: vec![0.0; stride],
            trans_bi_bits: Vec::with_capacity(n_markers.saturating_mul(n_words)),
            hap_al: vec![0u8; k_max],
            sampled_al: vec![0u8; n_markers],
            union_donors: Vec::with_capacity(k_max),
            f1: vec![0.0; k_max],
            f2: vec![0.0; k_max],
            b1: vec![0.0; k_max],
            b2: vec![0.0; k_max],
            b1_chk: vec![0.0; n_chk * k_max],
            b2_chk: vec![0.0; n_chk * k_max],
            b1_block: vec![0.0; stride * k_max],
            b2_block: vec![0.0; stride * k_max],
            b1_sums: vec![0.0; n_chk],
            b2_sums: vec![0.0; n_chk],
            b1_blk_sums: vec![0.0; stride],
            b2_blk_sums: vec![0.0; stride],
        }
    }

    #[inline]
    fn bi_haploid_em(
        gl: &GlView<'_>,
        m: usize,
        s: usize,
        copy: usize,
        mate_al: u8,
        mu: f32,
        eff_min_lr: f32,
    ) -> ([f32; 2], [f32; 2], bool) {
        if let Some((o1, o2, phased)) = hard_gt_info(gl, m, s) {
            let err = mu.max(HARD_GT_MIN_ERR);
            let f = 1.0_f32 - err;
            if o1 == o2 {
                let em = if o1 == 0 { [f, err] } else { [err, f] };
                let l = if o1 == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
                return (em, l, true);
            }
            if phased {
                let target = if copy == 0 { o1 } else { o2 };
                let em = if target == 0 { [f, err] } else { [err, f] };
                let l = if target == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
                return (em, l, true);
            }
            let target = if mate_al == o1 { o2 } else { o1 };
            let em = if target == 0 { [f, err] } else { [err, f] };
            let l = if target == 0 { [1.0, 0.0] } else { [0.0, 1.0] };
            return (em, l, true);
        }

        let [r00, r01, _r10, r11] = gl.biallelic_gl_4(m, s).unwrap_or_else(|| {
            [
                gl.gl(m, s, 0, 0),
                gl.gl(m, s, 0, 1),
                gl.gl(m, s, 1, 0),
                gl.gl(m, s, 1, 1),
            ]
        });
        let max_l = r00.max(r01).max(r11);
        let (l00, l01, l11) = if max_l > 0.0 && max_l.is_finite() {
            let inv = 1.0_f32 / max_l;
            (
                (r00 * inv).max(eff_min_lr),
                (r01 * inv).max(eff_min_lr),
                (r11 * inv).max(eff_min_lr),
            )
        } else {
            (1.0, 1.0, 1.0)
        };
        let (la0, la1) = if mate_al == 0 { (l00, l01) } else { (l01, l11) };
        let f = 1.0_f32 - mu;
        let e = mu;
        let e0 = f * la0 + e * la1;
        let e1 = e * la0 + f * la1;
        ([e0, e1], [la0, la1], false)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn multi_haploid_em(
        gl: &GlView<'_>,
        m: usize,
        s: usize,
        copy: usize,
        n_al: usize,
        mate_al: u8,
        mu: f32,
        eff_min_lr: f32,
        em_out: &mut [f32],
        la_out: &mut [f32],
    ) -> bool {
        if let Some((o1, o2, phased)) = hard_gt_info(gl, m, s) {
            let err = mu.max(HARD_GT_MIN_ERR);
            let f = 1.0_f32 - err;
            let e_sub = if n_al > 1 {
                err / ((n_al - 1) as f32)
            } else {
                0.0
            };
            let target = if o1 == o2 {
                o1
            } else if phased {
                if copy == 0 { o1 } else { o2 }
            } else if mate_al == o1 {
                o2
            } else {
                o1
            };
            em_out[..n_al].fill(e_sub);
            em_out[target as usize] = f;
            la_out[..n_al].fill(0.0);
            la_out[target as usize] = 1.0;
            return true;
        }
        let mut max_l = 0.0_f32;
        for a1 in 0..n_al {
            for a2 in a1..n_al {
                let v = gl.gl(m, s, a1, a2);
                if v > max_l {
                    max_l = v;
                }
            }
        }
        let ma = (mate_al as usize).min(n_al - 1);
        if max_l > 0.0 && max_l.is_finite() {
            let inv = 1.0_f32 / max_l;
            for a1 in 0..n_al {
                la_out[a1] = (gl.gl(m, s, a1, ma) * inv).max(eff_min_lr);
            }
        } else {
            la_out[..n_al].fill(1.0);
        }
        let la_sum: f32 = la_out[..n_al].iter().sum();
        let match_p = 1.0_f32 - mu;
        let mis_p = if n_al > 1 {
            mu / ((n_al - 1) as f32)
        } else {
            0.0
        };
        let diff = match_p - mis_p;
        for s1 in 0..n_al {
            em_out[s1] = diff * la_out[s1] + mis_p * la_sum;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_haploid_copy(
        &mut self,
        pool: &BitHapPool,
        donors: &[u32],
        gl: &GlView<'_>,
        sample: usize,
        copy: usize,
        mate: &[u8],
        p_recomb: &[f32],
        gen_dist: &[f32],
        path_mu: MuPair,
        targ_draw_mu: f32,
        ref_draw_mu: f32,
        is_snp: Option<&[bool]>,
        min_lr: f32,
        stride: usize,
        collect_em: bool,
        rng: &mut BeagleRng,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let k = donors.len();
        let n_markers = gl.n_markers();
        if k == 0 || n_markers == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let n_words = k.div_ceil(64);
        let inv_k = 1.0_f32 / (k as f32);
        let mut em_multi = Vec::new();
        let mut la_multi = Vec::new();
        pool.pack_donor_bi_bits(donors, &mut self.trans_bi_bits);

        let mut prev_sum = 1.0_f32;
        for m in 0..n_markers {
            let n_al = gl.n_alleles(m);
            let snp_m = is_snp.is_none_or(|flags| flags[m]);
            let mu_m = path_mu.at(snp_m);
            let eff_min_lr_m = effective_min_lr(min_lr, mu_m);
            let p_sw = if m == 0 { 0.0 } else { p_recomb[m] };
            let scale = if m == 0 {
                0.0
            } else {
                (1.0_f32 - p_sw) / prev_sum
            };
            let shift = if m == 0 { inv_k } else { p_sw * inv_k };

            let mut cur_sum = if n_al == 2 {
                let ([e0, e1], _la, _hard) =
                    Self::bi_haploid_em(gl, m, sample, copy, mate[m], mu_m, eff_min_lr_m);
                let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                hmm::affine_emit_update_bits_with_isa(
                    &mut self.fwd[..k],
                    scale,
                    shift,
                    &[e0, e1],
                    row,
                    k,
                    self.use_avx512,
                )
            } else {
                em_multi.resize(n_al, 0.0);
                la_multi.resize(n_al, 0.0);
                Self::multi_haploid_em(
                    gl,
                    m,
                    sample,
                    copy,
                    n_al,
                    mate[m],
                    mu_m,
                    eff_min_lr_m,
                    &mut em_multi,
                    &mut la_multi,
                );
                pool.fill_marker_alleles(m, donors, &mut self.hap_al[..k]);
                let mut s = 0.0_f32;
                for j in 0..k {
                    let al = self.hap_al[j] as usize;
                    let v = em_multi[al] * scale.mul_add(self.fwd[j], shift);
                    self.fwd[j] = v;
                    s += v;
                }
                s
            };
            if cur_sum <= 0.0 || !cur_sum.is_finite() {
                self.fwd[..k].fill(inv_k);
                cur_sum = 1.0;
            }
            prev_sum = cur_sum;
            if m % stride == 0 {
                let blk = m / stride;
                self.chk_rows[blk * k..(blk + 1) * k].copy_from_slice(&self.fwd[..k]);
                self.chk_sums[blk] = cur_sum;
            }
        }

        let mut bwd_scale = 0.0_f32;
        let mut bwd_shift = inv_k;
        if collect_em {
            self.bwd[..k].fill(inv_k);
            bwd_scale = 1.0;
            bwd_shift = 0.0;
        }
        let mut sub_mc = 0.0_f64;
        let mut sub_ms = 0.0_f64;
        let mut len_mc = 0.0_f64;
        let mut len_ms = 0.0_f64;
        let mut sw_dist = 0.0_f64;
        let mut sw_sum = 0.0_f64;
        let mut next_state: Option<usize> = None;
        let mut pending_em_m: Option<(usize, f32)> = None;
        let mut pending_bwd = vec![0.0_f32; if collect_em { k } else { 0 }];

        let n_blocks = n_markers.div_ceil(stride);
        for blk in (0..n_blocks).rev() {
            let m0 = blk * stride;
            let m1 = (m0 + stride).min(n_markers);
            let blk_len = m1 - m0;

            self.block_fwd[..k].copy_from_slice(&self.chk_rows[blk * k..(blk + 1) * k]);
            self.block_sums[0] = self.chk_sums[blk];
            for off in 1..blk_len {
                let m = m0 + off;
                let n_al = gl.n_alleles(m);
                let p_sw = p_recomb[m];
                let scale = (1.0_f32 - p_sw) / self.block_sums[off - 1];
                let shift = p_sw * inv_k;
                let (prev_slice, cur_slice) = self.block_fwd.split_at_mut(off * k);
                cur_slice[..k].copy_from_slice(&prev_slice[(off - 1) * k..off * k]);
                let mut cur_sum = if n_al == 2 {
                    let snp_m = is_snp.is_none_or(|flags| flags[m]);
                    let mu_m = path_mu.at(snp_m);
                    let eff_min_lr_m = effective_min_lr(min_lr, mu_m);
                    let ([e0, e1], _, _) =
                        Self::bi_haploid_em(gl, m, sample, copy, mate[m], mu_m, eff_min_lr_m);
                    let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                    hmm::affine_emit_update_bits_with_isa(
                        &mut cur_slice[..k],
                        scale,
                        shift,
                        &[e0, e1],
                        row,
                        k,
                        self.use_avx512,
                    )
                } else {
                    let snp_m = is_snp.is_none_or(|flags| flags[m]);
                    let mu_m = path_mu.at(snp_m);
                    let eff_min_lr_m = effective_min_lr(min_lr, mu_m);
                    em_multi.resize(n_al, 0.0);
                    la_multi.resize(n_al, 0.0);
                    Self::multi_haploid_em(
                        gl,
                        m,
                        sample,
                        copy,
                        n_al,
                        mate[m],
                        mu_m,
                        eff_min_lr_m,
                        &mut em_multi,
                        &mut la_multi,
                    );
                    pool.fill_marker_alleles(m, donors, &mut self.hap_al[..k]);
                    let mut s = 0.0_f32;
                    for j in 0..k {
                        let al = self.hap_al[j] as usize;
                        let v = em_multi[al] * scale.mul_add(cur_slice[j], shift);
                        cur_slice[j] = v;
                        s += v;
                    }
                    s
                };
                if cur_sum <= 0.0 || !cur_sum.is_finite() {
                    cur_slice[..k].fill(inv_k);
                    cur_sum = 1.0;
                }
                self.block_sums[off] = cur_sum;
            }

            if let Some((pm, raw_b_sum)) = pending_em_m.take() {
                let last_off = blk_len - 1;
                let prev_f = &self.block_fwd[last_off * k..(last_off + 1) * k];
                let prev_s = self.block_sums[last_off];
                let p_sw = p_recomb[pm];
                if prev_s > 0.0 && raw_b_sum > 0.0 {
                    let mut stay_dot = 0.0_f64;
                    for j in 0..k {
                        stay_dot += (prev_f[j] as f64) * (pending_bwd[j] as f64);
                    }
                    let shift_mass =
                        ((p_sw * inv_k) as f64) * (prev_s as f64) * (raw_b_sum as f64);
                    let z_m = ((1.0_f32 - p_sw) as f64) * stay_dot + shift_mass;
                    if z_m > 0.0 && z_m.is_finite() {
                        let es = (shift_mass / z_m).clamp(0.0, 1.0);
                        if es > 0.0 {
                            sw_dist += gen_dist[pm] as f64;
                            sw_sum += es;
                        }
                    }
                }
            }

            for off in (0..blk_len).rev() {
                let m = m0 + off;
                let n_al = gl.n_alleles(m);
                let f_row = &self.block_fwd[off * k..(off + 1) * k];

                let chosen_j = if let Some(jn) = next_state {
                    let p_sw = p_recomb[m + 1];
                    let stay = 1.0_f32 - p_sw;
                    let jump = p_sw * inv_k;
                    let tot = jump * self.block_sums[off] + stay * f_row[jn];
                    if jump <= 0.0 {
                        jn
                    } else if tot > 0.0 && tot.is_finite() {
                        let u = rng.next_float() * tot;
                        let stay_mass = stay * f_row[jn];
                        if u < stay_mass {
                            jn
                        } else {
                            let target = (u - stay_mass).max(0.0) / jump;
                            let mut acc = 0.0_f32;
                            let mut pick = k - 1;
                            for j in 0..k {
                                acc += f_row[j];
                                if target <= acc {
                                    pick = j;
                                    break;
                                }
                            }
                            pick
                        }
                    } else {
                        rng.next_usize(k)
                    }
                } else {
                    let u = rng.next_float() * self.block_sums[off];
                    let mut acc = 0.0_f32;
                    let mut pick = k - 1;
                    for j in 0..k {
                        acc += f_row[j];
                        if u <= acc {
                            pick = j;
                            break;
                        }
                    }
                    pick
                };
                next_state = Some(chosen_j);

                let tpl_a = pool.allele(m, donors[chosen_j] as usize);
                let snp_m = is_snp.is_none_or(|flags| flags[m]);
                let mu_m = path_mu.at(snp_m);
                let eff_min_lr_m = effective_min_lr(min_lr, mu_m);
                if n_al == 2 {
                    let ([e0, e1], [la0, la1], is_hard) =
                        Self::bi_haploid_em(gl, m, sample, copy, mate[m], mu_m, eff_min_lr_m);
                    let sampled = if is_hard {
                        if la0 >= la1 { 0u8 } else { 1u8 }
                    } else if (la0 - la1).abs() <= 1e-5 * la0.max(la1) {
                        tpl_a
                    } else {
                        let draw_mu = if pool.is_ref_hap(donors[chosen_j] as usize) {
                            ref_draw_mu
                        } else {
                            targ_draw_mu
                        };
                        let f = 1.0_f32 - draw_mu;
                        let e = draw_mu;
                        let p0 = la0 * if tpl_a == 0 { f } else { e };
                        let p1 = la1 * if tpl_a == 1 { f } else { e };
                        let sum = p0 + p1;
                        if sum > 0.0 && rng.next_float() * sum >= p0 {
                            1u8
                        } else {
                            0u8
                        }
                    };
                    self.sampled_al[m] = sampled;

                    if collect_em {
                        let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                        let mut p_tpl0 = 0.0_f64;
                        let mut p_tpl1 = 0.0_f64;
                        let mut dot_fb = 0.0_f64;
                        let mut b_sum = 0.0_f64;
                        for j in 0..k {
                            let b_mat = bwd_scale.mul_add(self.bwd[j], bwd_shift);
                            let post = (f_row[j] as f64) * (b_mat as f64);
                            dot_fb += post;
                            b_sum += b_mat as f64;
                            let is_one = ((row[j >> 6] >> (j & 63)) & 1) != 0;
                            if is_one {
                                p_tpl1 += post;
                            } else {
                                p_tpl0 += post;
                            }
                        }
                        if !is_hard && dot_fb > 0.0 && (la0 - la1).abs() > 1e-5 * la0.max(la1) {
                            let e = mu_m as f64;
                            let r0 = if e0 > 0.0 { p_tpl0 / (e0 as f64) } else { 0.0 };
                            let r1 = if e1 > 0.0 { p_tpl1 / (e1 as f64) } else { 0.0 };
                            let emut = (e * ((la1 as f64) * r0 + (la0 as f64) * r1) / dot_fb)
                                .clamp(0.0, 1.0);
                            if snp_m {
                                sub_mc += 1.0;
                                sub_ms += emut;
                            } else {
                                len_mc += 1.0;
                                len_ms += emut;
                            }
                        }
                        if m > 0 {
                            let p_sw = p_recomb[m];
                            let raw_b_sum = hmm::bwd_lazy_update_bits_with_isa(
                                &mut self.bwd[..k],
                                &mut bwd_scale,
                                &mut bwd_shift,
                                p_sw,
                                &[e0, e1],
                                row,
                                k,
                                self.use_avx512,
                            );
                            if raw_b_sum > 0.0 && b_sum >= 0.0 {
                                if off > 0 {
                                    let prev_f = &self.block_fwd[(off - 1) * k..off * k];
                                    let prev_s = self.block_sums[off - 1];
                                    if prev_s > 0.0 {
                                        let mut stay_dot = 0.0_f64;
                                        for j in 0..k {
                                            stay_dot += (prev_f[j] as f64) * (self.bwd[j] as f64);
                                        }
                                        let shift_mass = ((p_sw * inv_k) as f64)
                                            * (prev_s as f64)
                                            * (raw_b_sum as f64);
                                        let z_m = ((1.0_f32 - p_sw) as f64) * stay_dot + shift_mass;
                                        if z_m > 0.0 && z_m.is_finite() {
                                            let es = (shift_mass / z_m).clamp(0.0, 1.0);
                                            if es > 0.0 {
                                                sw_dist += gen_dist[m] as f64;
                                                sw_sum += es;
                                            }
                                        }
                                    }
                                } else {
                                    pending_bwd.copy_from_slice(&self.bwd[..k]);
                                    pending_em_m = Some((m, raw_b_sum));
                                }
                            }
                        }
                    }
                } else {
                    em_multi.resize(n_al, 0.0);
                    la_multi.resize(n_al, 0.0);
                    let is_hard = Self::multi_haploid_em(
                        gl,
                        m,
                        sample,
                        copy,
                        n_al,
                        mate[m],
                        mu_m,
                        eff_min_lr_m,
                        &mut em_multi,
                        &mut la_multi,
                    );
                    let sampled = if is_hard {
                        let mut best = 0usize;
                        for a in 1..n_al {
                            if la_multi[a] > la_multi[best] {
                                best = a;
                            }
                        }
                        best as u8
                    } else {
                        let mut max_la = 0.0_f32;
                        let mut min_la = f32::INFINITY;
                        for &v in &la_multi[..n_al] {
                            if v > max_la {
                                max_la = v;
                            }
                            if v < min_la {
                                min_la = v;
                            }
                        }
                        if (tpl_a as usize) < n_al && (max_la - min_la) <= 1e-5 * max_la {
                            tpl_a
                        } else {
                            let draw_mu = if pool.is_ref_hap(donors[chosen_j] as usize) {
                                ref_draw_mu
                            } else {
                                targ_draw_mu
                            };
                            let match_p = 1.0_f32 - draw_mu;
                            let mis_p = draw_mu / ((n_al - 1) as f32);
                            let mut tot = 0.0_f32;
                            for a in 0..n_al {
                                let mp = if a == tpl_a as usize { match_p } else { mis_p };
                                tot += mp * la_multi[a];
                            }
                            let u = rng.next_float() * tot;
                            let mut acc = 0.0_f32;
                            let mut pick = (n_al - 1) as u8;
                            for a in 0..n_al {
                                let mp = if a == tpl_a as usize { match_p } else { mis_p };
                                acc += mp * la_multi[a];
                                if u <= acc {
                                    pick = a as u8;
                                    break;
                                }
                            }
                            pick
                        }
                    };
                    self.sampled_al[m] = sampled;

                    if collect_em {
                        pool.fill_marker_alleles(m, donors, &mut self.hap_al[..k]);
                        if !is_hard && is_informative_slice(&la_multi[..n_al]) {
                            let mut dot_fb = 0.0_f64;
                            let mut r_la = 0.0_f64;
                            for j in 0..k {
                                let al = self.hap_al[j] as usize;
                                if al < n_al {
                                    let b_mat = bwd_scale.mul_add(self.bwd[j], bwd_shift);
                                    let post = (f_row[j] as f64) * (b_mat as f64);
                                    dot_fb += post;
                                    let ej = em_multi[al] as f64;
                                    if ej > 0.0 {
                                        r_la += post * ((la_multi[al] as f64) / ej);
                                    }
                                }
                            }
                            if dot_fb > 0.0 && dot_fb.is_finite() {
                                let p_match =
                                    ((1.0_f64 - (mu_m as f64)) * r_la / dot_fb).clamp(0.0, 1.0);
                                let emut = (1.0_f64 - p_match).clamp(0.0, 1.0);
                                if snp_m {
                                    sub_mc += 1.0;
                                    sub_ms += emut;
                                } else {
                                    len_mc += 1.0;
                                    len_ms += emut;
                                }
                            }
                        }
                        if m > 0 {
                            let p_sw = p_recomb[m];
                            let mut raw_b_sum = 0.0_f32;
                            for j in 0..k {
                                let al = self.hap_al[j] as usize;
                                let v = em_multi[al] * bwd_scale.mul_add(self.bwd[j], bwd_shift);
                                self.bwd[j] = v;
                                raw_b_sum += v;
                            }
                            if raw_b_sum > 0.0 {
                                bwd_shift = p_sw * inv_k;
                                bwd_scale = (1.0_f32 - p_sw) / raw_b_sum;
                            } else {
                                bwd_shift = inv_k;
                                bwd_scale = 0.0;
                            }
                        }
                    }
                }
            }
        }
        (sub_mc, sub_ms, len_mc, len_ms, sw_dist, sw_sum)
    }

    #[allow(clippy::too_many_arguments)]
    fn block_swap_move(
        &mut self,
        pool: &BitHapPool,
        d1: &[u32],
        d2: &[u32],
        gl: &GlView<'_>,
        sample: usize,
        h1: &mut [u8],
        h2: &mut [u8],
        p_recomb: &[f32],
        mu: MuPair,
        is_snp: Option<&[bool]>,
        prev_splice: usize,
        stride: usize,
        rng: &mut BeagleRng,
    ) {
        let n_markers = gl.n_markers();
        if n_markers <= 1 {
            return;
        }
        self.union_donors.clear();
        let max_len = d1.len().max(d2.len());
        for idx in 0..max_len {
            if idx < d1.len() && self.union_donors.len() < K_GIBBS {
                let x = d1[idx];
                if !self.union_donors.contains(&x) {
                    self.union_donors.push(x);
                }
            }
            if idx < d2.len() && self.union_donors.len() < K_GIBBS {
                let x = d2[idx];
                if !self.union_donors.contains(&x) {
                    self.union_donors.push(x);
                }
            }
            if self.union_donors.len() >= K_GIBBS {
                break;
            }
        }
        let k = self.union_donors.len();
        if k < 2 {
            return;
        }
        let n_words = k.div_ceil(64);
        let inv_k = 1.0_f32 / (k as f32);
        let mu_at = |m: usize| -> (f32, f32) {
            let e = mu.at(is_snp.is_none_or(|flags| flags[m])).clamp(MU_MIN, MU_MAX);
            (e, 1.0_f32 - e)
        };
        pool.pack_donor_bi_bits(&self.union_donors, &mut self.trans_bi_bits);

        self.b1[..k].fill(inv_k);
        self.b2[..k].fill(inv_k);
        let mut s1 = 1.0_f32;
        let mut s2 = 1.0_f32;
        for m in (0..n_markers).rev() {
            if m % stride == (stride - 1) || m == n_markers - 1 {
                let blk = m / stride;
                self.b1_chk[blk * k..(blk + 1) * k].copy_from_slice(&self.b1[..k]);
                self.b2_chk[blk * k..(blk + 1) * k].copy_from_slice(&self.b2[..k]);
                self.b1_sums[blk] = s1;
                self.b2_sums[blk] = s2;
            }
            let (e_b, f_b) = mu_at(m);
            let p_sw = p_recomb[m];
            let sc1 = (1.0_f32 - p_sw) / s1;
            let sc2 = (1.0_f32 - p_sw) / s2;
            let sh = p_sw * inv_k;
            let n_al = gl.n_alleles(m);
            if n_al == 2 {
                let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                let probs1 = if h1[m] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                let probs2 = if h2[m] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                s1 = hmm::affine_emit_update_bits_with_isa(
                    &mut self.b1[..k],
                    sc1,
                    sh,
                    &probs1,
                    row,
                    k,
                    self.use_avx512,
                );
                s2 = hmm::affine_emit_update_bits_with_isa(
                    &mut self.b2[..k],
                    sc2,
                    sh,
                    &probs2,
                    row,
                    k,
                    self.use_avx512,
                );
            } else {
                let e_sub = e_b / ((n_al - 1) as f32);
                pool.fill_marker_alleles(m, &self.union_donors, &mut self.hap_al[..k]);
                let (mut ns1, mut ns2) = (0.0_f32, 0.0_f32);
                let (a1, a2) = (h1[m], h2[m]);
                for j in 0..k {
                    let da = self.hap_al[j];
                    let v1 = (if da == a1 { f_b } else { e_sub }) * sc1.mul_add(self.b1[j], sh);
                    let v2 = (if da == a2 { f_b } else { e_sub }) * sc2.mul_add(self.b2[j], sh);
                    self.b1[j] = v1;
                    self.b2[j] = v2;
                    ns1 += v1;
                    ns2 += v2;
                }
                s1 = ns1;
                s2 = ns2;
            }
            if s1 <= 0.0 || !s1.is_finite() {
                self.b1[..k].fill(inv_k);
                s1 = 1.0;
            }
            if s2 <= 0.0 || !s2.is_finite() {
                self.b2[..k].fill(inv_k);
                s2 = 1.0;
            }
        }

        self.f1[..k].fill(inv_k);
        self.f2[..k].fill(inv_k);
        let mut fs1 = 1.0_f32;
        let mut fs2 = 1.0_f32;
        let mut swapped = false;

        let n_blocks = n_markers.div_ceil(stride);
        for blk in 0..n_blocks {
            let m0 = blk * stride;
            let m1 = (m0 + stride).min(n_markers);
            let blk_len = m1 - m0;

            self.b1_block[(blk_len - 1) * k..blk_len * k]
                .copy_from_slice(&self.b1_chk[blk * k..(blk + 1) * k]);
            self.b2_block[(blk_len - 1) * k..blk_len * k]
                .copy_from_slice(&self.b2_chk[blk * k..(blk + 1) * k]);
            self.b1_blk_sums[blk_len - 1] = self.b1_sums[blk];
            self.b2_blk_sums[blk_len - 1] = self.b2_sums[blk];

            for off in (0..blk_len - 1).rev() {
                let mp1 = m0 + off + 1;
                let (e_b, f_b) = mu_at(mp1);
                let p_sw = p_recomb[mp1];
                let sc1 = (1.0_f32 - p_sw) / self.b1_blk_sums[off + 1];
                let sc2 = (1.0_f32 - p_sw) / self.b2_blk_sums[off + 1];
                let sh = p_sw * inv_k;
                let (lo1, hi1) = self.b1_block.split_at_mut((off + 1) * k);
                let (lo2, hi2) = self.b2_block.split_at_mut((off + 1) * k);
                let dst1 = &mut lo1[off * k..(off + 1) * k];
                let dst2 = &mut lo2[off * k..(off + 1) * k];
                dst1.copy_from_slice(&hi1[..k]);
                dst2.copy_from_slice(&hi2[..k]);
                let n_al = gl.n_alleles(mp1);
                let (mut ns1, mut ns2) = if n_al == 2 {
                    let row = &self.trans_bi_bits[mp1 * n_words..(mp1 + 1) * n_words];
                    let probs1 = if h1[mp1] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                    let probs2 = if h2[mp1] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                    (
                        hmm::affine_emit_update_bits_with_isa(
                            dst1,
                            sc1,
                            sh,
                            &probs1,
                            row,
                            k,
                            self.use_avx512,
                        ),
                        hmm::affine_emit_update_bits_with_isa(
                            dst2,
                            sc2,
                            sh,
                            &probs2,
                            row,
                            k,
                            self.use_avx512,
                        ),
                    )
                } else {
                    let e_sub = e_b / ((n_al - 1) as f32);
                    pool.fill_marker_alleles(mp1, &self.union_donors, &mut self.hap_al[..k]);
                    let (mut x1, mut x2) = (0.0_f32, 0.0_f32);
                    let (a1, a2) = (h1[mp1], h2[mp1]);
                    for j in 0..k {
                        let da = self.hap_al[j];
                        let v1 = (if da == a1 { f_b } else { e_sub }) * sc1.mul_add(dst1[j], sh);
                        let v2 = (if da == a2 { f_b } else { e_sub }) * sc2.mul_add(dst2[j], sh);
                        dst1[j] = v1;
                        dst2[j] = v2;
                        x1 += v1;
                        x2 += v2;
                    }
                    (x1, x2)
                };
                if ns1 <= 0.0 || !ns1.is_finite() {
                    dst1.fill(inv_k);
                    ns1 = 1.0;
                }
                if ns2 <= 0.0 || !ns2.is_finite() {
                    dst2.fill(inv_k);
                    ns2 = 1.0;
                }
                self.b1_blk_sums[off] = ns1;
                self.b2_blk_sums[off] = ns2;
            }

            for off in 0..blk_len {
                let m = m0 + off;
                let (e_b, f_b) = mu_at(m);
                let p_sw = if m == 0 { 0.0 } else { p_recomb[m] };
                let fsc1 = if m == 0 { 0.0 } else { (1.0_f32 - p_sw) / fs1 };
                let fsc2 = if m == 0 { 0.0 } else { (1.0_f32 - p_sw) / fs2 };
                let fsh = if m == 0 { inv_k } else { p_sw * inv_k };

                hmm::materialize_affine_inplace_with_isa(
                    &mut self.f1[..k],
                    fsc1,
                    fsh,
                    k,
                    self.use_avx512,
                );
                hmm::materialize_affine_inplace_with_isa(
                    &mut self.f2[..k],
                    fsc2,
                    fsh,
                    k,
                    self.use_avx512,
                );

                if m > 0 && m >= prev_splice && h1[m] != h2[m] && !gl.is_phased(m, sample) {
                    let b_row1 = &self.b1_block[off * k..(off + 1) * k];
                    let b_row2 = &self.b2_block[off * k..(off + 1) * k];
                    let (b_stay1, b_stay2, em_a1, em_a2) = if swapped {
                        (b_row2, b_row1, h2[m], h1[m])
                    } else {
                        (b_row1, b_row2, h1[m], h2[m])
                    };
                    let n_al = gl.n_alleles(m);
                    if n_al == 2 {
                        let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                        for j in 0..k {
                            let da = ((row[j >> 6] >> (j & 63)) & 1) as u8;
                            self.b1[j] = b_stay1[j] * if da == em_a1 { f_b } else { e_b };
                            self.b2[j] = b_stay2[j] * if da == em_a2 { f_b } else { e_b };
                        }
                    } else {
                        let e_sub = e_b / ((n_al - 1) as f32);
                        pool.fill_marker_alleles(m, &self.union_donors, &mut self.hap_al[..k]);
                        for j in 0..k {
                            let da = self.hap_al[j];
                            self.b1[j] = b_stay1[j] * if da == em_a1 { f_b } else { e_sub };
                            self.b2[j] = b_stay2[j] * if da == em_a2 { f_b } else { e_sub };
                        }
                    }
                    let (p11, p12, p21, p22) = hmm::dot4_with_isa(
                        &self.f1[..k],
                        &self.f2[..k],
                        &self.b1[..k],
                        &self.b2[..k],
                        self.use_avx512,
                    );
                    let stay_l = (p11 as f64) * (p22 as f64);
                    let swap_l = (p12 as f64) * (p21 as f64);
                    let tot = stay_l + swap_l;
                    if tot > 0.0 && tot.is_finite() {
                        let p_swap = swap_l / tot;
                        if rng.next_double() < p_swap {
                            swapped = !swapped;
                        }
                    }
                }

                if swapped {
                    std::mem::swap(&mut h1[m], &mut h2[m]);
                }
                let n_al = gl.n_alleles(m);
                let (mut nfs1, mut nfs2) = if n_al == 2 {
                    let row = &self.trans_bi_bits[m * n_words..(m + 1) * n_words];
                    let probs1 = if h1[m] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                    let probs2 = if h2[m] == 1 { [e_b, f_b] } else { [f_b, e_b] };
                    (
                        hmm::affine_emit_update_bits_with_isa(
                            &mut self.f1[..k],
                            1.0,
                            0.0,
                            &probs1,
                            row,
                            k,
                            self.use_avx512,
                        ),
                        hmm::affine_emit_update_bits_with_isa(
                            &mut self.f2[..k],
                            1.0,
                            0.0,
                            &probs2,
                            row,
                            k,
                            self.use_avx512,
                        ),
                    )
                } else {
                    let e_sub = e_b / ((n_al - 1) as f32);
                    pool.fill_marker_alleles(m, &self.union_donors, &mut self.hap_al[..k]);
                    let (mut x1, mut x2) = (0.0_f32, 0.0_f32);
                    let (a1, a2) = (h1[m], h2[m]);
                    for j in 0..k {
                        let da = self.hap_al[j];
                        let v1 = self.f1[j] * if da == a1 { f_b } else { e_sub };
                        let v2 = self.f2[j] * if da == a2 { f_b } else { e_sub };
                        self.f1[j] = v1;
                        self.f2[j] = v2;
                        x1 += v1;
                        x2 += v2;
                    }
                    (x1, x2)
                };
                if nfs1 <= 0.0 || !nfs1.is_finite() {
                    self.f1[..k].fill(inv_k);
                    nfs1 = 1.0;
                }
                if nfs2 <= 0.0 || !nfs2.is_finite() {
                    self.f2[..k].fill(inv_k);
                    nfs2 = 1.0;
                }
                fs1 = nfs1;
                fs2 = nfs2;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_gibbs_sweep(
    pool: &BitHapPool,
    plan: &PbwtDonorPlan,
    gl_fwd: &GlView<'_>,
    cur_haps: &mut [HapPair],
    chunk_start: usize,
    is_em_local: Option<&[bool]>,
    p_recomb: &[f32],
    gen_dist: &[f32],
    path_mu: MuPair,
    targ_draw_mu: f32,
    ref_draw_mu: f32,
    is_snp: Option<&[bool]>,
    min_lr: f32,
    prev_splice: usize,
    stride: usize,
    iter_seed: i64,
    rng_tag: u64,
) -> Option<(f32, f32, f32)> {
    let c_len = cur_haps.len();
    let n_markers = gl_fwd.n_markers();
    let do_em = is_em_local.is_some();
    let results: Vec<(HapPair, (f64, f64, f64, f64, f64, f64))> = (0..c_len)
        .into_par_iter()
        .map_init(
            || HaploidWorkspace::new(K_GIBBS, n_markers, stride),
            |ws, offset| {
                let s = chunk_start + offset;
                let mut rng = BeagleRng::new(sample_seed(iter_seed, s, rng_tag));
                let mut h1 = cur_haps[offset].alleles1.clone();
                let mut h2 = cur_haps[offset].alleles2.clone();
                let d0 = plan.donors(offset, 0);
                let d1 = plan.donors(offset, 1);
                let collect = is_em_local.is_some_and(|flags| flags[offset]);
                let e0 = if !d0.is_empty() {
                    let e = ws.sample_haploid_copy(
                        pool,
                        d0,
                        gl_fwd,
                        s,
                        0,
                        &h2,
                        p_recomb,
                        gen_dist,
                        path_mu,
                        targ_draw_mu,
                        ref_draw_mu,
                        is_snp,
                        min_lr,
                        stride,
                        collect,
                        &mut rng,
                    );
                    h1.copy_from_slice(&ws.sampled_al);
                    e
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                let e1 = if !d1.is_empty() {
                    let e = ws.sample_haploid_copy(
                        pool,
                        d1,
                        gl_fwd,
                        s,
                        1,
                        &h1,
                        p_recomb,
                        gen_dist,
                        path_mu,
                        targ_draw_mu,
                        ref_draw_mu,
                        is_snp,
                        min_lr,
                        stride,
                        collect,
                        &mut rng,
                    );
                    h2.copy_from_slice(&ws.sampled_al);
                    e
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                };
                ws.block_swap_move(
                    pool,
                    d0,
                    d1,
                    gl_fwd,
                    s,
                    &mut h1,
                    &mut h2,
                    p_recomb,
                    path_mu,
                    is_snp,
                    prev_splice,
                    stride,
                    &mut rng,
                );
                (
                    HapPair::new(s, h1, h2),
                    (
                        e0.0 + e1.0,
                        e0.1 + e1.1,
                        e0.2 + e1.2,
                        e0.3 + e1.3,
                        e0.4 + e1.4,
                        e0.5 + e1.5,
                    ),
                )
            },
        )
        .collect();

    let em_update = if do_em {
        let mut est = ParamEstimates::new();
        let mut sub_rows: Vec<(f64, f64)> = Vec::with_capacity(results.len());
        let mut len_rows: Vec<(f64, f64)> = Vec::with_capacity(results.len());
        for (_, (smc, sms, lmc, lms, gd, ss)) in &results {
            if *smc > 0.0 && *sms > 0.0 && smc.is_finite() && sms.is_finite() {
                sub_rows.push((*smc, *sms));
            }
            if *lmc > 0.0 && *lms >= 0.0 && lmc.is_finite() && lms.is_finite() {
                len_rows.push((*lmc, *lms));
            }
            est.add_switch_data(*gd, *ss);
        }
        let nl = est
            .recomb_intensity()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(LAMBDA_MIN, LAMBDA_MAX));
        let nm_sub = deterministic_weighted_p_mismatch(&mut sub_rows)
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.clamp(MU_MIN, MU_MAX));
        nl.zip(nm_sub).map(|(l, s)| {
            let nm_len = eb_shrink_mu(&mut len_rows, s, s);
            (l, s, nm_len)
        })
    } else {
        None
    };
    for (dst, (hp, _)) in cur_haps.iter_mut().zip(results) {
        *dst = hp;
    }
    em_update
}

#[allow(clippy::too_many_arguments)]
fn run_mosaic_dip_em(
    pool: &BitHapPool,
    mosaic_plan: &PbwtStepMosaicPlan,
    gl_fwd: &GlView<'_>,
    ped: &Pedigree,
    is_ref_pool: bool,
    has_ref_and_targ: bool,
    f_obs: f32,
    base_lambda: f32,
    em_local_samples: &[usize],
    chunk_start: usize,
    k_sym: usize,
    em_range: Range<usize>,
    em_gd: &[f32],
    base_mu: f32,
    mut lambda: f32,
    min_lr: f32,
    prev_splice: usize,
    stride: usize,
    is_snp: Option<&[bool]>,
) -> (f32, MuPair) {
    let n_markers = gl_fwd.n_markers();
    let n_haps = pool.n_haps();
    let has_ref = is_ref_pool || has_ref_and_targ;
    let mut mu_ref = MuPair::uniform(base_mu);
    let is_snp_eff = if has_ref_and_targ { is_snp } else { None };
    for _it in 0..N_DIP_EM_ITERS {
        let prev_l = lambda;
        let prev_mr = mu_ref;
        let p_rec_em = compute_p_recomb(em_gd, lambda);
        let rows: Vec<SymEmStats> = em_local_samples
            .par_iter()
            .map_init(
                || {
                    (
                        MosaicBuffer::new(k_sym, n_markers, n_haps),
                        SymWorkspace::new(k_sym, em_range.len(), stride),
                    )
                },
                |(mb, ws), &local_s| {
                    let global_s = chunk_start + local_s;
                    let h = mb.build_sample_mosaic(
                        pool,
                        mosaic_plan,
                        gl_fwd,
                        local_s,
                        global_s,
                        ped,
                        is_ref_pool,
                        k_sym,
                    );
                    let src = AlleleSource::Mosaic(mb);
                    ws.run_sample(
                        &src,
                        h,
                        gl_fwd,
                        global_s,
                        em_range.clone(),
                        &p_rec_em,
                        em_gd,
                        is_snp_eff,
                        mu_ref,
                        mu_ref,
                        min_lr,
                        prev_splice,
                        stride,
                        true,
                        GvWriteMode::None,
                        false,
                        None,
                    )
                    .1
                },
            )
            .collect();
        let mut est = ParamEstimates::new();
        let mut ref_sub_rows: Vec<(f64, f64)> = Vec::with_capacity(rows.len());
        let mut ref_len_rows: Vec<(f64, f64)> = Vec::with_capacity(rows.len());
        for st in rows {
            if st.mc_ref_sub > 0.0
                && st.mc_ref_sub.is_finite()
                && st.ms_ref_sub.is_finite()
                && (if has_ref_and_targ {
                    st.ms_ref_sub >= 0.0
                } else {
                    st.ms_ref_sub > 0.0
                })
            {
                ref_sub_rows.push((st.mc_ref_sub, st.ms_ref_sub));
            }
            if has_ref_and_targ
                && st.mc_ref_len > 0.0
                && st.ms_ref_len >= 0.0
                && st.mc_ref_len.is_finite()
                && st.ms_ref_len.is_finite()
            {
                ref_len_rows.push((st.mc_ref_len, st.ms_ref_len));
            }
            est.add_switch_data(st.sw_dist, st.sw_sum);
        }
        if let Some(ri) = est.recomb_intensity()
            && ri.is_finite()
            && ri > 0.0
        {
            lambda = adjust_em_lambda(
                ri,
                base_lambda,
                f_obs,
                em_range.len(),
                total_cm_span(em_gd),
                has_ref,
            );
        }
        if let Some(pm) = deterministic_weighted_p_mismatch(&mut ref_sub_rows)
            && pm.is_finite()
            && pm > 0.0
        {
            mu_ref.sub = adjust_em_mu(mu_ref.sub, pm, f_obs, has_ref);
        }
        if has_ref_and_targ {
            mu_ref.len = eb_shrink_mu(&mut ref_len_rows, mu_ref.sub, mu_ref.sub);
            if em_step_converged(
                prev_l,
                lambda,
                prev_mr.sub,
                mu_ref.sub,
                EM_REL_TOL_3PCT,
                EM_REL_TOL_3PCT,
            ) && (mu_ref.len - prev_mr.len).abs() <= EM_REL_TOL_3PCT * prev_mr.len
            {
                break;
            }
        } else {
            mu_ref.len = mu_ref.sub;
            if em_step_converged(
                prev_l,
                lambda,
                prev_mr.sub,
                mu_ref.sub,
                EM_REL_TOL_3PCT,
                EM_REL_TOL_3PCT,
            ) {
                break;
            }
        }
    }
    (lambda, mu_ref)
}

#[allow(clippy::too_many_arguments)]
fn run_mosaic_dip_pass(
    pool: &BitHapPool,
    mosaic_plan: &PbwtStepMosaicPlan,
    gl_fwd: &GlView<'_>,
    ped: &Pedigree,
    is_ref_pool: bool,
    chunk_start: usize,
    k_sym: usize,
    p_recomb: &[f32],
    gen_dist: &[f32],
    is_snp: Option<&[bool]>,
    mu_ref: MuPair,
    mu_targ: MuPair,
    min_lr: f32,
    prev_splice: usize,
    stride: usize,
    gv_mode: GvWriteMode,
    phase_hets: bool,
    gv_chunks: &mut [GvSampleSink<'_>],
) -> Option<Vec<HapPair>> {
    let n_markers = gl_fwd.n_markers();
    let n_haps = pool.n_haps();
    if phase_hets {
        let out: Vec<HapPair> = gv_chunks
            .par_iter_mut()
            .enumerate()
            .map_init(
                || {
                    (
                        MosaicBuffer::new(k_sym, n_markers, n_haps),
                        SymWorkspace::new(k_sym, n_markers, stride),
                    )
                },
                |(mb, ws), (local_s, gv_slice)| {
                    let global_s = chunk_start + local_s;
                    let h = mb.build_sample_mosaic(
                        pool,
                        mosaic_plan,
                        gl_fwd,
                        local_s,
                        global_s,
                        ped,
                        is_ref_pool,
                        k_sym,
                    );
                    let src = AlleleSource::Mosaic(mb);
                    let (a1, a2) = ws
                        .run_sample(
                            &src,
                            h,
                            gl_fwd,
                            global_s,
                            0..n_markers,
                            p_recomb,
                            gen_dist,
                            is_snp,
                            mu_ref,
                            mu_targ,
                            min_lr,
                            prev_splice,
                            stride,
                            false,
                            gv_mode,
                            true,
                            Some(gv_slice),
                        )
                        .0
                        .expect("phase_hets=true always returns alleles");
                    HapPair::new(global_s, a1, a2)
                },
            )
            .collect();
        Some(out)
    } else {
        gv_chunks.par_iter_mut().enumerate().for_each_init(
            || {
                (
                    MosaicBuffer::new(k_sym, n_markers, n_haps),
                    SymWorkspace::new(k_sym, n_markers, stride),
                )
            },
            |(mb, ws), (local_s, gv_slice)| {
                let global_s = chunk_start + local_s;
                let h = mb.build_sample_mosaic(
                    pool,
                    mosaic_plan,
                    gl_fwd,
                    local_s,
                    global_s,
                    ped,
                    is_ref_pool,
                    k_sym,
                );
                let src = AlleleSource::Mosaic(mb);
                ws.run_sample(
                    &src,
                    h,
                    gl_fwd,
                    global_s,
                    0..n_markers,
                    p_recomb,
                    gen_dist,
                    is_snp,
                    mu_ref,
                    mu_targ,
                    min_lr,
                    prev_splice,
                    stride,
                    false,
                    gv_mode,
                    false,
                    Some(gv_slice),
                );
            },
        );
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DrawRelPhase {
    Identical,
    Opposite,
    Inconsistent,
}

impl DrawRelPhase {
    #[inline]
    fn flip(self) -> Self {
        match self {
            DrawRelPhase::Identical => DrawRelPhase::Opposite,
            DrawRelPhase::Opposite => DrawRelPhase::Identical,
            DrawRelPhase::Inconsistent => DrawRelPhase::Inconsistent,
        }
    }
}

/// Collapses `draws` (typically 3 Gibbs sweeps) into one consensus `Vec<HapPair>`
/// using strict majority genotype voting and 5-het exponentially lag-weighted
/// relative phase alignment (mirroring `ConsensusPhaser::run_with_gv`).
fn consensus_aligned_draws(
    markers: &MarkerTable,
    draws: &[Vec<HapPair>],
    prev_splice: usize,
    seed: i64,
) -> Vec<HapPair> {
    const HIST_CAP: usize = 5;
    const LAG_WEIGHTS: [u32; HIST_CAP] = [16, 8, 4, 2, 1];

    let n_draws = draws.len();
    if n_draws == 0 {
        return Vec::new();
    }
    if n_draws == 1 {
        return draws[0].clone();
    }
    let n_samples = draws[0].len();
    let n_markers = markers.len();
    let mut master_rng = BeagleRng::new(seed);
    let sample_seeds: Vec<i64> = (0..n_samples).map(|_| master_rng.next_long()).collect();

    (0..n_samples)
        .into_par_iter()
        .map(|s| {
            let mut rng = BeagleRng::new(sample_seeds[s]);
            let last_hp = &draws[n_draws - 1][s];
            let sample_index = last_hp.sample_index;
            let mut alleles1 = vec![0u8; n_markers];
            let mut alleles2 = vec![0u8; n_markers];
            let mut gt_counts: Vec<usize> = Vec::new();
            let mut hist: VecDeque<(DrawRelPhase, Vec<DrawRelPhase>)> =
                VecDeque::with_capacity(HIST_CAP);
            let mut cur_phase = vec![DrawRelPhase::Inconsistent; n_draws];

            for m in 0..n_markers {
                if m < prev_splice {
                    let a1 = last_hp.alleles1[m];
                    let a2 = last_hp.alleles2[m];
                    alleles1[m] = a1;
                    alleles2[m] = a2;
                    if a1 != a2 {
                        let (ba1, ba2, chosen) = if a1 < a2 {
                            (a1, a2, DrawRelPhase::Identical)
                        } else {
                            (a2, a1, DrawRelPhase::Opposite)
                        };
                        let mut n_cons = 0usize;
                        for d in 0..n_draws {
                            let hp = &draws[d][s];
                            let b1 = hp.alleles1[m];
                            let b2 = hp.alleles2[m];
                            cur_phase[d] = if b1 == ba1 && b2 == ba2 {
                                n_cons += 1;
                                DrawRelPhase::Identical
                            } else if b1 == ba2 && b2 == ba1 {
                                n_cons += 1;
                                DrawRelPhase::Opposite
                            } else {
                                DrawRelPhase::Inconsistent
                            };
                        }
                        if n_cons > 0 {
                            let recycled = if hist.len() == HIST_CAP {
                                hist.pop_back().map(|(_, v)| v).unwrap()
                            } else {
                                vec![DrawRelPhase::Inconsistent; n_draws]
                            };
                            let pushed = std::mem::replace(&mut cur_phase, recycled);
                            hist.push_front((chosen, pushed));
                        }
                    }
                    continue;
                }

                let n_gt = (markers.n_genotypes(m) as usize).max(1);
                gt_counts.clear();
                gt_counts.resize(n_gt, 0usize);
                let mut max_cnt = 0usize;
                for d in 0..n_draws {
                    let hp = &draws[d][s];
                    let gt = genotype_index(hp.alleles1[m] as usize, hp.alleles2[m] as usize);
                    let c = gt_counts[gt] + 1;
                    gt_counts[gt] = c;
                    if c > max_cnt {
                        max_cnt = c;
                    }
                }
                let last_gt =
                    genotype_index(last_hp.alleles1[m] as usize, last_hp.alleles2[m] as usize);
                let best_gt = if gt_counts[last_gt] == max_cnt {
                    last_gt
                } else {
                    let start = rng.next_usize(n_gt);
                    let mut chosen_gt = start;
                    for j in 0..n_gt {
                        let mut gt = start + j;
                        if gt >= n_gt {
                            gt -= n_gt;
                        }
                        if gt_counts[gt] == max_cnt {
                            chosen_gt = gt;
                            break;
                        }
                    }
                    chosen_gt
                };

                let mut ba1 = 0u8;
                let mut ba2 = 0u8;
                for d in 0..n_draws {
                    let hp = &draws[d][s];
                    let a1 = hp.alleles1[m];
                    let a2 = hp.alleles2[m];
                    if genotype_index(a1 as usize, a2 as usize) == best_gt {
                        if a1 <= a2 {
                            ba1 = a1;
                            ba2 = a2;
                        } else {
                            ba1 = a2;
                            ba2 = a1;
                        }
                        break;
                    }
                }
                if ba1 == ba2 {
                    alleles1[m] = ba1;
                    alleles2[m] = ba2;
                    continue;
                }

                let mut n_cons = 0usize;
                let mut cur_ident = 0u32;
                let mut cur_opp = 0u32;
                for d in 0..n_draws {
                    let hp = &draws[d][s];
                    let b1 = hp.alleles1[m];
                    let b2 = hp.alleles2[m];
                    cur_phase[d] = if b1 == ba1 && b2 == ba2 {
                        n_cons += 1;
                        cur_ident += 1;
                        DrawRelPhase::Identical
                    } else if b1 == ba2 && b2 == ba1 {
                        n_cons += 1;
                        cur_opp += 1;
                        DrawRelPhase::Opposite
                    } else {
                        DrawRelPhase::Inconsistent
                    };
                }

                let mut last_tie = || {
                    let l1 = last_hp.alleles1[m];
                    let l2 = last_hp.alleles2[m];
                    if l1 == ba1 && l2 == ba2 {
                        DrawRelPhase::Identical
                    } else if l1 == ba2 && l2 == ba1 {
                        DrawRelPhase::Opposite
                    } else if rng.next_bool() {
                        DrawRelPhase::Identical
                    } else {
                        DrawRelPhase::Opposite
                    }
                };
                let chosen = if !hist.is_empty() {
                    let mut ident_score = 0u32;
                    let mut opp_score = 0u32;
                    for (lag, (prev_cons, prev_phases)) in hist.iter().enumerate() {
                        let w = LAG_WEIGHTS[lag];
                        for (&p1, &p2) in prev_phases.iter().zip(cur_phase.iter()) {
                            if p1 != DrawRelPhase::Inconsistent
                                && p2 != DrawRelPhase::Inconsistent
                            {
                                let implied = if p1 == p2 {
                                    *prev_cons
                                } else {
                                    prev_cons.flip()
                                };
                                if implied == DrawRelPhase::Identical {
                                    ident_score += w;
                                } else {
                                    opp_score += w;
                                }
                            }
                        }
                    }
                    if ident_score > opp_score {
                        DrawRelPhase::Identical
                    } else if opp_score > ident_score {
                        DrawRelPhase::Opposite
                    } else if cur_ident > cur_opp {
                        DrawRelPhase::Identical
                    } else if cur_opp > cur_ident {
                        DrawRelPhase::Opposite
                    } else {
                        last_tie()
                    }
                } else if cur_ident > cur_opp {
                    DrawRelPhase::Identical
                } else if cur_opp > cur_ident {
                    DrawRelPhase::Opposite
                } else {
                    last_tie()
                };

                if chosen == DrawRelPhase::Identical {
                    alleles1[m] = ba1;
                    alleles2[m] = ba2;
                } else {
                    alleles1[m] = ba2;
                    alleles2[m] = ba1;
                }

                if n_cons > 0 {
                    let recycled = if hist.len() == HIST_CAP {
                        hist.pop_back().map(|(_, v)| v).unwrap()
                    } else {
                        vec![DrawRelPhase::Inconsistent; n_draws]
                    };
                    let pushed = std::mem::replace(&mut cur_phase, recycled);
                    hist.push_front((chosen, pushed));
                }
            }

            HapPair::new(sample_index, alleles1, alleles2)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_pbwt_two_stage_path(
    config: &Config,
    ped: &Pedigree,
    gl_fwd: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    gen_dist: &[f32],
    min_lr: f32,
    prev_splice: usize,
    seed: i64,
    gv: &mut GenotypeValues,
) -> Vec<HapPair> {
    let t0 = Instant::now();
    let n_markers = gl_fwd.n_markers();
    let n_samples = gl_fwd.n_samples();
    let markers = gl_fwd.base().markers();
    let stride = chk_stride(n_markers);
    let total_gt = gl_fwd.total_genotypes();

    // Handle degenerate single-marker or single-sample ref-free windows directly.
    if n_markers <= 1 || (ref_panel.is_none() && n_samples <= 1) {
        let out = if total_gt > 0 {
            let mut chunks = collect_gv_sample_sinks(gv, n_samples);
            chunks
                .par_iter_mut()
                .enumerate()
                .map(|(s, gv_slice)| {
                    direct_gl_posterior_and_hap(
                        gl_fwd,
                        s,
                        config.err(2).clamp(MU_MIN, MU_MAX),
                        min_lr,
                        prev_splice,
                        gv_slice,
                    )
                })
                .collect()
        } else {
            (0..n_samples)
                .map(|s| HapPair::new(s, vec![0u8; n_markers], vec![0u8; n_markers]))
                .collect()
        };
        if config.profile {
            eprintln!(
                "[PROFILE_GL] mode=direct_gl N={n_samples} M={n_markers} total_s={:.3}",
                t0.elapsed().as_secs_f64()
            );
        }
        return out;
    }

    let em_range = centered_em_range(n_markers);

    let mut pbwt_s = 0.0_f64;
    let mut em_s = 0.0_f64;
    let mut gibbs_s = 0.0_f64;
    let mut dip_s = 0.0_f64;

    if let Some(rp) = ref_panel
        && config.gl_ref_dag
    {
        // Explicit `--gl-ref-dag` chunked reference-only mode: O(N_ref + N_chunk) memory.
        let ref_pool = BitHapPool::from_ref_panel(rp);
        let em_gd = &gen_dist[em_range.clone()];
        let h_ref = rp.n_haps();
        let k_sym = K_SYM_REF.min(h_ref);
        let k_em = K_SYM_EM.min(k_sym);
        let chunk_size = config.sample_chunk.unwrap_or(n_samples).max(1);
        let mut all_out = Vec::with_capacity(n_samples);
        let gv_chunks_all = if total_gt > 0 {
            collect_gv_sample_sinks(gv, n_samples)
        } else {
            Vec::new()
        };
        let (mut init_haps, mean_e_single, f_obs) =
            init_haps_from_gl_pbwt_with_stats(gl_fwd, Some(rp), ped, seed ^ 0x1117);
        let mut gv_iter = gv_chunks_all.into_iter();
        let base_lambda = initial_lambda(config, h_ref);
        let base_mu = config.err(h_ref.max(1)).clamp(MU_MIN, MU_MAX);
        let mut last_lambda = base_lambda;
        let mut last_mu = base_mu;

        for chunk_start in (0..n_samples).step_by(chunk_size) {
            let chunk_end = (chunk_start + chunk_size).min(n_samples);
            let c_len = chunk_end - chunk_start;
            let mut cur_chunk: Vec<HapPair> = init_haps[chunk_start..chunk_end].to_vec();
            let mut chunk_lambda = base_lambda;
            let mut chunk_mu = base_mu;
            let em_local = deterministic_em_samples(
                c_len,
                MAX_GIBBS_EM_SAMPLES,
                seed ^ 0x2229 ^ (chunk_start as i64),
            );
            let mut is_em_local = vec![false; c_len];
            for &ls in &em_local {
                is_em_local[ls] = true;
            }
            let mut stable_cnt = 0usize;

            // Stage 2A: Adaptive `10..20` Jacobi mate-conditioned haploid Gibbs.
            for it in 0..MAX_GIBBS_ITERS {
                let iter_seed = seed ^ ((it as i64) << 20) ^ (chunk_start as i64);
                let tp = Instant::now();
                let plan = PbwtDonorPlan::build_for_ref_chunk(
                    &ref_pool,
                    &cur_chunk,
                    chunk_start..chunk_end,
                    gl_fwd,
                    K_GIBBS,
                    iter_seed,
                );
                pbwt_s += tp.elapsed().as_secs_f64();

                let p_recomb = compute_p_recomb(&gen_dist, chunk_lambda);
                let iter_mu = burn_in_mu(chunk_mu, mean_e_single, it);
                let prev_l = chunk_lambda;
                let prev_m = chunk_mu;
                let tg = Instant::now();
                let em_upd = run_gibbs_sweep(
                    &ref_pool,
                    &plan,
                    gl_fwd,
                    &mut cur_chunk,
                    chunk_start,
                    config.em.then_some(is_em_local.as_slice()),
                    &p_recomb,
                    &gen_dist,
                    MuPair::uniform(iter_mu),
                    iter_mu,
                    iter_mu,
                    None,
                    min_lr,
                    prev_splice,
                    stride,
                    iter_seed,
                    0xA1,
                );
                gibbs_s += tg.elapsed().as_secs_f64();

                if let Some((nl, nm, _)) = em_upd {
                    chunk_lambda = adjust_em_lambda(
                        nl,
                        base_lambda,
                        f_obs,
                        n_markers,
                        total_cm_span(&gen_dist),
                        true,
                    );
                    // Only update `chunk_mu` once the burn-in sampling floor is inactive.
                    if iter_mu <= chunk_mu {
                        chunk_mu = nm;
                    }
                }
                if config.em {
                    if it >= 4
                        && em_step_converged(
                            prev_l,
                            chunk_lambda,
                            prev_m,
                            chunk_mu,
                            EM_REL_TOL_LAMBDA,
                            EM_REL_TOL_MU,
                        )
                    {
                        stable_cnt += 1;
                        if it + 1 >= MIN_GIBBS_ITERS && stable_cnt >= EM_STABLE_ITERS {
                            break;
                        }
                    } else {
                        stable_cnt = 0;
                    }
                } else if it + 1 >= MIN_GIBBS_ITERS {
                    break;
                }
            }

            // Stage 2B EM: Post-Gibbs diploid SymWorkspace EM on centered `<= 4,096`-marker subrange.
            let tp = Instant::now();
            let snap1_plan = PbwtStepMosaicPlan::build_for_ref_chunk_with_gen_dist(
                &ref_pool,
                &cur_chunk,
                chunk_start..chunk_end,
                gl_fwd,
                &gen_dist,
                seed ^ 0xF1A1_i64 ^ (chunk_start as i64),
            );
            pbwt_s += tp.elapsed().as_secs_f64();

            if config.em && em_range.len() > 1 {
                let te = Instant::now();
                let dip_em_local = deterministic_em_samples(
                    c_len,
                    MAX_DIP_EM_SAMPLES,
                    seed ^ 0xD19E ^ (chunk_start as i64),
                );
                let (nl, nm_ref) = run_mosaic_dip_em(
                    &ref_pool,
                    &snap1_plan,
                    gl_fwd,
                    ped,
                    true,
                    false,
                    f_obs,
                    base_lambda,
                    &dip_em_local,
                    chunk_start,
                    k_em,
                    em_range.clone(),
                    em_gd,
                    base_mu,
                    chunk_lambda,
                    min_lr,
                    prev_splice,
                    stride,
                    None,
                );
                chunk_lambda = nl;
                chunk_mu = nm_ref.sub;
                em_s += te.elapsed().as_secs_f64();
            }

            // Streaming 3-snapshot post-EM Rao-Blackwellized polish.
            let mut chunk_gv: Vec<GvSampleSink<'_>> = gv_iter.by_ref().take(c_len).collect();
            let mut chunk_out = if !chunk_gv.is_empty() {
                let p_recomb = compute_p_recomb(&gen_dist, chunk_lambda);
                let chunk_mu_p = MuPair::uniform(chunk_mu);
                let td1 = Instant::now();
                run_mosaic_dip_pass(
                    &ref_pool,
                    &snap1_plan,
                    gl_fwd,
                    ped,
                    true,
                    chunk_start,
                    k_sym,
                    &p_recomb,
                    &gen_dist,
                    None,
                    chunk_mu_p,
                    chunk_mu_p,
                    min_lr,
                    prev_splice,
                    stride,
                    GvWriteMode::Replace,
                    false,
                    &mut chunk_gv,
                );
                dip_s += td1.elapsed().as_secs_f64();
                drop(snap1_plan);

                // Stationary Gibbs sweep -> Snapshot 2 (`Blend(0.5)`).
                let s2_seed = seed ^ (0x5A20_i64 << 8) ^ (chunk_start as i64);
                let tp2 = Instant::now();
                let g2_plan = PbwtDonorPlan::build_for_ref_chunk(
                    &ref_pool,
                    &cur_chunk,
                    chunk_start..chunk_end,
                    gl_fwd,
                    K_GIBBS,
                    s2_seed,
                );
                pbwt_s += tp2.elapsed().as_secs_f64();
                let tg2 = Instant::now();
                run_gibbs_sweep(
                    &ref_pool,
                    &g2_plan,
                    gl_fwd,
                    &mut cur_chunk,
                    chunk_start,
                    None,
                    &p_recomb,
                    &gen_dist,
                    MuPair::uniform(chunk_mu),
                    chunk_mu,
                    chunk_mu,
                    None,
                    min_lr,
                    prev_splice,
                    stride,
                    s2_seed,
                    0xA2,
                );
                gibbs_s += tg2.elapsed().as_secs_f64();
                let tp2m = Instant::now();
                let snap2_plan = PbwtStepMosaicPlan::build_for_ref_chunk_with_gen_dist(
                    &ref_pool,
                    &cur_chunk,
                    chunk_start..chunk_end,
                    gl_fwd,
                    &gen_dist,
                    seed ^ 0xF1A2_i64 ^ (chunk_start as i64),
                );
                pbwt_s += tp2m.elapsed().as_secs_f64();
                let td2 = Instant::now();
                run_mosaic_dip_pass(
                    &ref_pool,
                    &snap2_plan,
                    gl_fwd,
                    ped,
                    true,
                    chunk_start,
                    k_sym,
                    &p_recomb,
                    &gen_dist,
                    None,
                    chunk_mu_p,
                    chunk_mu_p,
                    min_lr,
                    prev_splice,
                    stride,
                    GvWriteMode::Blend(2.0 / 3.0),
                    false,
                    &mut chunk_gv,
                );
                dip_s += td2.elapsed().as_secs_f64();
                drop(snap2_plan);

                // Stationary Gibbs sweep -> Snapshot 3 (`Blend(0.5)`, exact `gamma` phasing; linear 1:2:3 weights).
                let s3_seed = seed ^ (0x5A30_i64 << 8) ^ (chunk_start as i64);
                let tp3 = Instant::now();
                let g3_plan = PbwtDonorPlan::build_for_ref_chunk(
                    &ref_pool,
                    &cur_chunk,
                    chunk_start..chunk_end,
                    gl_fwd,
                    K_GIBBS,
                    s3_seed,
                );
                pbwt_s += tp3.elapsed().as_secs_f64();
                let tg3 = Instant::now();
                run_gibbs_sweep(
                    &ref_pool,
                    &g3_plan,
                    gl_fwd,
                    &mut cur_chunk,
                    chunk_start,
                    None,
                    &p_recomb,
                    &gen_dist,
                    MuPair::uniform(chunk_mu),
                    chunk_mu,
                    chunk_mu,
                    None,
                    min_lr,
                    prev_splice,
                    stride,
                    s3_seed,
                    0xA3,
                );
                gibbs_s += tg3.elapsed().as_secs_f64();
                let tp3m = Instant::now();
                let snap3_plan = PbwtStepMosaicPlan::build_for_ref_chunk_with_gen_dist(
                    &ref_pool,
                    &cur_chunk,
                    chunk_start..chunk_end,
                    gl_fwd,
                    &gen_dist,
                    seed ^ 0xF1A3_i64 ^ (chunk_start as i64),
                );
                pbwt_s += tp3m.elapsed().as_secs_f64();
                let td3 = Instant::now();
                let out = run_mosaic_dip_pass(
                    &ref_pool,
                    &snap3_plan,
                    gl_fwd,
                    ped,
                    true,
                    chunk_start,
                    k_sym,
                    &p_recomb,
                    &gen_dist,
                    None,
                    chunk_mu_p,
                    chunk_mu_p,
                    min_lr,
                    prev_splice,
                    stride,
                    GvWriteMode::Blend(0.5),
                    true,
                    &mut chunk_gv,
                )
                .expect("phase_hets=true returns Vec<HapPair>");
                dip_s += td3.elapsed().as_secs_f64();
                out
            } else {
                cur_chunk
            };
            last_lambda = chunk_lambda;
            last_mu = chunk_mu;
            all_out.append(&mut chunk_out);
        }
        init_haps.clear();

        if config.profile {
            eprintln!(
                "[PROFILE_GL] mode=pbwt_ref_chunk H_ref={h_ref} N={n_samples} M={n_markers} k_sym={k_sym} lambda={last_lambda:.5} mu={last_mu:.6} f_obs={f_obs:.4} pbwt_s={pbwt_s:.3} em_s={em_s:.3} gibbs_s={gibbs_s:.3} dip_s={dip_s:.3} total_s={:.3}",
                t0.elapsed().as_secs_f64()
            );
        }
        return all_out;
    }

    // Standard two-stage PBWT + continuous-GL L&S (ref-free OR `targ ∪ ref` with leave-self-out).
    let has_ref_and_targ = ref_panel.is_some();
    let n_haps_init = (2 * n_samples + ref_panel.map_or(0, RefPanel::n_haps)).max(2);
    let base_mu = config.err(n_haps_init).clamp(MU_MIN, MU_MAX);
    let base_lambda = initial_lambda(config, n_haps_init);
    let mut lambda = base_lambda;
    let mut mu = base_mu;

    let (mut cur_haps, mean_e_single, f_obs) =
        init_haps_from_gl_pbwt_with_stats(gl_fwd, ref_panel, ped, seed ^ 0x1117);
    let cohort_policy = PbwtSpanPolicy::for_cohort(has_ref_and_targ, f_obs);
    let min_gibbs_iters = if has_ref_and_targ {
        MIN_GIBBS_ITERS
    } else {
        (((MIN_GIBBS_ITERS as f32) / f_obs.clamp(0.10, 1.0).sqrt()).round() as usize)
            .clamp(MIN_GIBBS_ITERS, MAX_GIBBS_ITERS)
    };
    let draw_bytes = 2usize.saturating_mul(n_samples).saturating_mul(n_markers);
    let n_cons_draws = if !has_ref_and_targ
        && draw_bytes.saturating_mul(POOL_CONSENSUS_DRAWS) <= 256 * 1024 * 1024
    {
        POOL_CONSENSUS_DRAWS
    } else {
        1
    };
    let is_snp_vec = has_ref_and_targ.then(|| build_is_point_snp(markers));
    let mut mu_len = mu;
    let mut stage2a_ring: VecDeque<Vec<HapPair>> = VecDeque::with_capacity(n_cons_draws);
    let em_samples = deterministic_em_samples(n_samples, MAX_GIBBS_EM_SAMPLES, seed ^ 0x2229);
    let mut is_em = vec![false; n_samples];
    for &s in &em_samples {
        is_em[s] = true;
    }

    let build_pool = |pairs: &[HapPair]| -> BitHapPool {
        match ref_panel {
            Some(rp) => BitHapPool::from_hap_pairs_and_ref(markers, pairs, rp),
            None => BitHapPool::from_hap_pairs(markers, pairs),
        }
    };

    let init_pool = build_pool(&cur_haps);
    let mut cached_pool = Some(init_pool);

    // Stage 2A: Adaptive `12..20` Jacobi mate-conditioned haploid Gibbs.
    let mut stable_cnt = 0usize;
    for it in 0..MAX_GIBBS_ITERS {
        let iter_seed = seed ^ ((it as i64) << 20);
        let tp = Instant::now();
        let pool = cached_pool.take().unwrap_or_else(|| build_pool(&cur_haps));
        let plan = PbwtDonorPlan::build_with_policy(
            &pool, n_samples, gl_fwd, false, ped, K_GIBBS, cohort_policy, iter_seed,
        );
        pbwt_s += tp.elapsed().as_secs_f64();

        let p_recomb = compute_p_recomb(&gen_dist, lambda);
        let sub_iter = burn_in_mu(mu, mean_e_single, it);
        let (path_mu, targ_draw_mu, ref_draw_mu) = if has_ref_and_targ {
            (
                MuPair {
                    sub: sub_iter,
                    len: mu_len.max(sub_iter),
                },
                sub_iter,
                mu,
            )
        } else {
            (MuPair::uniform(sub_iter), sub_iter, sub_iter)
        };
        let prev_l = lambda;
        let prev_m = mu;
        let tg = Instant::now();
        let em_upd = run_gibbs_sweep(
            &pool,
            &plan,
            gl_fwd,
            &mut cur_haps,
            0,
            config.em.then_some(is_em.as_slice()),
            &p_recomb,
            &gen_dist,
            path_mu,
            targ_draw_mu,
            ref_draw_mu,
            is_snp_vec.as_deref(),
            min_lr,
            prev_splice,
            stride,
            iter_seed,
            0xB2,
        );
        gibbs_s += tg.elapsed().as_secs_f64();

        if n_cons_draws > 1 && it >= 4 {
            if stage2a_ring.len() == n_cons_draws {
                stage2a_ring.pop_front();
            }
            stage2a_ring.push_back(cur_haps.clone());
        }

        if let Some((nl, nm_sub, nm_len)) = em_upd {
            lambda = adjust_em_lambda(
                nl,
                base_lambda,
                f_obs,
                n_markers,
                total_cm_span(&gen_dist),
                has_ref_and_targ,
            );
            // Only update `mu` once the burn-in sampling floor is inactive.
            if sub_iter <= mu {
                mu = adjust_em_mu(mu, nm_sub, f_obs, has_ref_and_targ);
                if has_ref_and_targ {
                    mu_len = nm_len.max(mu).clamp(MU_MIN, MU_MAX);
                }
            }
        }
        if config.em {
            if it >= 4
                && em_step_converged(prev_l, lambda, prev_m, mu, EM_REL_TOL_LAMBDA, EM_REL_TOL_MU)
            {
                stable_cnt += 1;
                if it + 1 >= min_gibbs_iters && stable_cnt >= EM_STABLE_ITERS {
                    break;
                }
            } else {
                stable_cnt = 0;
            }
        } else if it + 1 >= min_gibbs_iters {
            break;
        }
    }

    // Build Snapshot 1 consensus pool & mosaic plan.
    let tp1 = Instant::now();
    let cons1 = if stage2a_ring.len() > 1 {
        consensus_aligned_draws(
            markers,
            stage2a_ring.make_contiguous(),
            prev_splice,
            seed ^ 0xC051,
        )
    } else {
        std::mem::take(&mut cur_haps)
    };
    drop(stage2a_ring);
    cur_haps.clear();
    let snap1_pool = build_pool(&cons1);
    let em_gd = &gen_dist[em_range.clone()];
    let target_k_sym = if has_ref_and_targ { K_SYM_REF } else { K_SYM };
    let k_sym = if snap1_pool.n_haps() <= SYM_FULL_POOL_MAX_HAPS {
        snap1_pool.n_haps()
    } else {
        target_k_sym.min(snap1_pool.n_haps())
    };
    let k_em = K_SYM_EM.min(k_sym);
    let snap1_plan = PbwtStepMosaicPlan::build_with_gen_dist_and_policy(
        &snap1_pool,
        n_samples,
        gl_fwd,
        &gen_dist,
        false,
        ped,
        cohort_policy,
        seed ^ 0xF1A1_i64,
    );
    pbwt_s += tp1.elapsed().as_secs_f64();

    // Stage 2B EM: Exact diploid continuous-GL EM on centered `<= 4,096`-marker subrange.
    let mut mu_pair = MuPair {
        sub: mu,
        len: if has_ref_and_targ {
            mu_len.max(mu)
        } else {
            mu
        },
    };
    if config.em && em_range.len() > 1 {
        let te = Instant::now();
        let dip_em_samples = deterministic_em_samples(n_samples, MAX_DIP_EM_SAMPLES, seed ^ 0xD19E);
        let (nl, nm_ref) = run_mosaic_dip_em(
            &snap1_pool,
            &snap1_plan,
            gl_fwd,
            ped,
            false,
            has_ref_and_targ,
            f_obs,
            base_lambda,
            &dip_em_samples,
            0,
            k_em,
            em_range,
            em_gd,
            base_mu,
            lambda,
            min_lr,
            prev_splice,
            stride,
            is_snp_vec.as_deref(),
        );
        lambda = nl;
        mu_pair = nm_ref;
        mu = mu_pair.sub;
        em_s += te.elapsed().as_secs_f64();
    }

    // Stage 2B: Streaming 3-snapshot post-EM Rao-Blackwellized polish over 3-draw consensus pools.
    let out = if total_gt > 0 {
        let mut gv_chunks = collect_gv_sample_sinks(gv, n_samples);
        let p_recomb = compute_p_recomb(&gen_dist, lambda);

        let mut draw_stationary_consensus = |pool: &BitHapPool,
                                             plan: &PbwtDonorPlan,
                                             mut base_haps: Vec<HapPair>,
                                             base_seed: i64,
                                             base_tag: u64,
                                             cons_seed: i64|
         -> Vec<HapPair> {
            let tg = Instant::now();
            let out = if n_cons_draws <= 1 {
                run_gibbs_sweep(
                    pool,
                    plan,
                    gl_fwd,
                    &mut base_haps,
                    0,
                    None,
                    &p_recomb,
                    &gen_dist,
                    mu_pair,
                    mu_pair.sub,
                    mu_pair.sub,
                    is_snp_vec.as_deref(),
                    min_lr,
                    prev_splice,
                    stride,
                    base_seed,
                    base_tag,
                );
                base_haps
            } else {
                let mut d1 = base_haps.clone();
                let mut d2 = base_haps.clone();
                let mut d3 = base_haps;
                run_gibbs_sweep(
                    pool,
                    plan,
                    gl_fwd,
                    &mut d1,
                    0,
                    None,
                    &p_recomb,
                    &gen_dist,
                    mu_pair,
                    mu_pair.sub,
                    mu_pair.sub,
                    is_snp_vec.as_deref(),
                    min_lr,
                    prev_splice,
                    stride,
                    base_seed,
                    base_tag,
                );
                run_gibbs_sweep(
                    pool,
                    plan,
                    gl_fwd,
                    &mut d2,
                    0,
                    None,
                    &p_recomb,
                    &gen_dist,
                    mu_pair,
                    mu_pair.sub,
                    mu_pair.sub,
                    is_snp_vec.as_deref(),
                    min_lr,
                    prev_splice,
                    stride,
                    base_seed ^ 0x101_0101,
                    base_tag + 1,
                );
                run_gibbs_sweep(
                    pool,
                    plan,
                    gl_fwd,
                    &mut d3,
                    0,
                    None,
                    &p_recomb,
                    &gen_dist,
                    mu_pair,
                    mu_pair.sub,
                    mu_pair.sub,
                    is_snp_vec.as_deref(),
                    min_lr,
                    prev_splice,
                    stride,
                    base_seed ^ 0x202_0202,
                    base_tag + 2,
                );
                consensus_aligned_draws(markers, &[d1, d2, d3], prev_splice, cons_seed)
            };
            gibbs_s += tg.elapsed().as_secs_f64();
            out
        };

        let td1 = Instant::now();
        run_mosaic_dip_pass(
            &snap1_pool,
            &snap1_plan,
            gl_fwd,
            ped,
            false,
            0,
            k_sym,
            &p_recomb,
            &gen_dist,
            is_snp_vec.as_deref(),
            mu_pair,
            mu_pair,
            min_lr,
            prev_splice,
            stride,
            GvWriteMode::Replace,
            false,
            &mut gv_chunks,
        );
        dip_s += td1.elapsed().as_secs_f64();
        drop(snap1_plan);

        // Stationary 3-draw consensus reusing `snap1_pool`/`g2_plan` -> Snapshot 2.
        let s2_seed = seed ^ (0x5A20_i64 << 8);
        let tp2 = Instant::now();
        let g2_plan = PbwtDonorPlan::build_with_policy(
            &snap1_pool, n_samples, gl_fwd, false, ped, K_GIBBS, cohort_policy, s2_seed,
        );
        pbwt_s += tp2.elapsed().as_secs_f64();
        let cons2 = draw_stationary_consensus(
            &snap1_pool,
            &g2_plan,
            cons1,
            s2_seed,
            0xB3,
            seed ^ 0xC052,
        );
        drop(g2_plan);
        drop(snap1_pool);

        let tp2m = Instant::now();
        let snap2_pool = build_pool(&cons2);
        let snap2_plan = PbwtStepMosaicPlan::build_with_gen_dist_and_policy(
            &snap2_pool,
            n_samples,
            gl_fwd,
            &gen_dist,
            false,
            ped,
            cohort_policy,
            seed ^ 0xF1A2_i64,
        );
        pbwt_s += tp2m.elapsed().as_secs_f64();
        let td2 = Instant::now();
        run_mosaic_dip_pass(
            &snap2_pool,
            &snap2_plan,
            gl_fwd,
            ped,
            false,
            0,
            k_sym,
            &p_recomb,
            &gen_dist,
            is_snp_vec.as_deref(),
            mu_pair,
            mu_pair,
            min_lr,
            prev_splice,
            stride,
            GvWriteMode::Blend(2.0 / 3.0),
            false,
            &mut gv_chunks,
        );
        dip_s += td2.elapsed().as_secs_f64();
        drop(snap2_plan);

        // Stationary 3-draw consensus reusing `snap2_pool`/`g3_plan` -> Snapshot 3 (linear 1:2:3 weights).
        let s3_seed = seed ^ (0x5A30_i64 << 8);
        let tp3 = Instant::now();
        let g3_plan = PbwtDonorPlan::build_with_policy(
            &snap2_pool, n_samples, gl_fwd, false, ped, K_GIBBS, cohort_policy, s3_seed,
        );
        pbwt_s += tp3.elapsed().as_secs_f64();
        let cons3 = draw_stationary_consensus(
            &snap2_pool,
            &g3_plan,
            cons2,
            s3_seed,
            0xB6,
            seed ^ 0xC053,
        );
        drop(g3_plan);
        drop(snap2_pool);

        let tp3m = Instant::now();
        let snap3_pool = build_pool(&cons3);
        let snap3_plan = PbwtStepMosaicPlan::build_with_gen_dist_and_policy(
            &snap3_pool,
            n_samples,
            gl_fwd,
            &gen_dist,
            false,
            ped,
            cohort_policy,
            seed ^ 0xF1A3_i64,
        );
        drop(cons3);
        pbwt_s += tp3m.elapsed().as_secs_f64();
        let td3 = Instant::now();
        let res = run_mosaic_dip_pass(
            &snap3_pool,
            &snap3_plan,
            gl_fwd,
            ped,
            false,
            0,
            k_sym,
            &p_recomb,
            &gen_dist,
            is_snp_vec.as_deref(),
            mu_pair,
            mu_pair,
            min_lr,
            prev_splice,
            stride,
            GvWriteMode::Blend(0.5),
            true,
            &mut gv_chunks,
        )
        .expect("phase_hets=true returns Vec<HapPair>");
        dip_s += td3.elapsed().as_secs_f64();
        res
    } else {
        cons1
    };

    if config.profile {
        if has_ref_and_targ {
            eprintln!(
                "[PROFILE_GL] mode=pbwt_targ_ref H_pool={n_haps_init} N={n_samples} M={n_markers} k_sym={k_sym} lambda={lambda:.5} mu={mu:.6} mu_pair=({:.6},{:.6}) e_single={mean_e_single:.4} f_obs={f_obs:.4} pbwt_s={pbwt_s:.3} em_s={em_s:.3} gibbs_s={gibbs_s:.3} dip_s={dip_s:.3} total_s={:.3}",
                mu_pair.sub,
                mu_pair.len,
                t0.elapsed().as_secs_f64()
            );
        } else {
            eprintln!(
                "[PROFILE_GL] mode=pbwt_reffree H_pool={n_haps_init} N={n_samples} M={n_markers} k_sym={k_sym} lambda={lambda:.5} mu={mu:.6} e_single={mean_e_single:.4} f_obs={f_obs:.4} pbwt_s={pbwt_s:.3} em_s={em_s:.3} gibbs_s={gibbs_s:.3} dip_s={dip_s:.3} total_s={:.3}",
                t0.elapsed().as_secs_f64()
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::gl::quantize_pl_values;
    use crate::core::{GlMatrix, MarkerTable, RefRecord, SampleTable};
    use std::sync::Arc;

    #[test]
    fn deconvolve_bi_conserves_mass_and_protects_singletons_when_mu_exceeds_floor() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pls = [0u8; 3];
        quantize_pl_values(&[255, 0, 255], 5000.0, &mut pls);
        b.push_marker_pls(Some(&pls)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);

        let mu = 1e-3_f32;
        let em = build_bi_em(&gl, 0, 0, mu, effective_min_lr(2e-4, mu));
        let (gp, e_mut) = deconvolve_bi([1.0, 0.0, 0.0], &em, mu);
        let s = gp[0] + gp[1] + gp[2];
        assert!((s - 1.0).abs() < 1e-6);
        assert!(gp[1] > 0.85, "expected singleton het preserved, got {gp:?}");
        assert!(e_mut > 0.8 && e_mut <= 1.05, "unexpected e_mut={e_mut}");
    }

    #[test]
    fn singleton_pl255_retained_at_mu_2e5() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pls = [0u8; 3];
        quantize_pl_values(&[255, 0, 255], 5000.0, &mut pls);
        b.push_marker_pls(Some(&pls)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);

        let mu = 2e-5_f32;
        let eff = effective_min_lr(2e-4, mu);
        assert!((eff - 2e-6).abs() < 1e-9, "unexpected eff_min_lr={eff}");
        let em = build_bi_em(&gl, 0, 0, mu, eff);
        let (gp, _) = deconvolve_bi([1.0, 0.0, 0.0], &em, mu);
        assert!(
            gp[1] > 0.90,
            "expected true singleton het retained at mu=2e-5, got {gp:?}"
        );
    }

    #[test]
    fn exact_sym_h2_matches_ordered_pair_probabilities() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["R0".into()]).unwrap());
        let rp = RefPanel::new(
            markers.clone(),
            samples.clone(),
            vec![
                RefRecord::dense_from_alleles(2, &[0, 1]),
                RefRecord::dense_from_alleles(2, &[0, 1]),
            ],
        )
        .unwrap();
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pl = [0u8; 3];
        quantize_pl_values(&[30, 0, 30], 5000.0, &mut pl);
        b.push_marker_pls(Some(&pl)).unwrap();
        b.push_marker_pls(Some(&pl)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);
        let pool = BitHapPool::from_ref_panel(&rp);
        let donors = [0u32, 1u32];
        let src = AlleleSource::Pool(&pool, &donors);
        let mut ws = SymWorkspace::new(2, 2, 64);
        let mut gv = vec![0.0_f32; 6];
        let p_rec = [0.0_f32, 0.05];
        let gd = [0.0_f32, 0.01];
        let (a1, a2) = ws
            .run_sample(
                &src,
                2,
                &gl,
                0,
                0..2,
                &p_rec,
                &gd,
                None,
                MuPair::uniform(0.001),
                MuPair::uniform(0.001),
                2e-4,
                0,
                64,
                false,
                GvWriteMode::Replace,
                true,
                Some(&mut GvSampleSink::FullF32(&mut gv)),
            )
            .0
            .unwrap();
        assert_eq!(a1[0], a1[1], "expected cis phase, got {a1:?} / {a2:?}");
        assert_ne!(a1[0], a2[0]);
        assert!(gv[1] > 0.99 && gv[4] > 0.99, "expected het GP > 0.99, got {gv:?}");
    }

    #[test]
    fn seam_reset_fwd_bwd_gamma_match_bruteforce_matrix_and_conserve_mass() {
        let h = 4usize;
        let row_offs = [0usize, 4, 7, 9];
        let u_len = 10usize;
        let p_rec = 0.07_f32;
        let splice_mask = (1u128 << 1) | (1u128 << 3);
        let inv_h = 1.0_f32 / (h as f32);

        // Arbitrary symmetric positive forward state and symmetric positive backward emission.
        let mut alpha_mat = [[0.0_f64; 4]; 4];
        let mut be_mat = [[0.0_f64; 4]; 4];
        let mut ng_mat = [[0.0_f64; 4]; 4];
        let mut prev_u = vec![0.0_f32; u_len];
        let mut be_u = vec![0.0_f32; u_len];
        let mut ng_u = vec![0.0_f32; u_len];
        let mut alpha_sum = 0.0_f64;
        for i in 0..h {
            for j in i..h {
                let v = (0.1 + 0.07 * (i as f64) + 0.13 * (j as f64) + 0.05 * ((i * j) as f64)) as f32;
                let bv = (0.2 + 0.11 * (i as f64) + 0.03 * (j as f64) + 0.02 * ((i + j) as f64)) as f32;
                let gv = if i == j {
                    0.0_f32
                } else {
                    (0.3 * (j as f64 - i as f64) - 0.15 * ((i % 2) as f64)) as f32
                };
                let idx = row_offs[i] + (j - i);
                prev_u[idx] = v;
                be_u[idx] = bv;
                ng_u[idx] = gv;
                alpha_mat[i][j] = v as f64;
                alpha_mat[j][i] = v as f64;
                be_mat[i][j] = bv as f64;
                be_mat[j][i] = bv as f64;
                ng_mat[i][j] = gv as f64;
                ng_mat[j][i] = -(gv as f64);
                alpha_sum += if i == j { v as f64 } else { 2.0 * v as f64 };
            }
        }

        // Brute-force stochastic transition matrix T[i_prev][i_next].
        let mut t_mat = [[0.0_f64; 4]; 4];
        for i in 0..h {
            let st = if ((splice_mask >> i) & 1) != 0 {
                0.0
            } else {
                1.0 - p_rec as f64
            };
            let sw = (1.0 - st) / (h as f64);
            for j in 0..h {
                t_mat[i][j] = sw + if i == j { st } else { 0.0 };
            }
            let rsum: f64 = t_mat[i].iter().sum();
            assert!((rsum - 1.0).abs() < 1e-12);
        }

        // Brute-force forward, backward, and gamma.
        let mut bf_fwd = [[0.0_f64; 4]; 4];
        let mut bf_bwd = [[0.0_f64; 4]; 4];
        let mut bf_gam = [[0.0_f64; 4]; 4];
        let mut b_sum = 0.0_f64;
        for i in 0..h {
            for j in 0..h {
                b_sum += be_mat[i][j];
            }
        }
        let mut fwd_mass = 0.0_f64;
        for i in 0..h {
            for j in 0..h {
                let mut f_acc = 0.0_f64;
                let mut b_acc = 0.0_f64;
                let mut g_acc = 0.0_f64;
                for ip in 0..h {
                    for jp in 0..h {
                        f_acc += alpha_mat[ip][jp] * t_mat[ip][i] * t_mat[jp][j];
                        b_acc += t_mat[i][ip] * t_mat[j][jp] * be_mat[ip][jp];
                        g_acc += t_mat[i][ip] * t_mat[j][jp] * ng_mat[ip][jp];
                    }
                }
                bf_fwd[i][j] = f_acc / alpha_sum;
                bf_bwd[i][j] = b_acc / b_sum;
                bf_gam[i][j] = g_acc / b_sum;
                fwd_mass += bf_fwd[i][j];
            }
        }
        assert!((fwd_mass - 1.0).abs() < 1e-12);

        // Fast upper-triangular seam forward.
        let em_ones = vec![1.0_f32; h];
        let codes = vec![0u8; h];
        let mut stay = vec![0.0_f32; h];
        let mut sw = vec![0.0_f32; h];
        let mut rsw = vec![0.0_f32; h];
        let mut cur_u = vec![0.0_f32; u_len];
        let mut r_cur = vec![0.0_f32; h];
        let cur_sum = SymWorkspace::fwd_step_seam_raw(
            &row_offs,
            &em_ones,
            h,
            h,
            &prev_u,
            alpha_sum as f32,
            p_rec,
            splice_mask,
            &codes,
            &mut stay,
            &mut sw,
            &mut rsw,
            &mut cur_u,
            &mut r_cur,
        );
        assert!((cur_sum - 1.0).abs() < 1e-5, "mass={cur_sum}");
        for i in 0..h {
            for j in i..h {
                let idx = row_offs[i] + (j - i);
                assert!(
                    (cur_u[idx] as f64 - bf_fwd[i][j]).abs() < 1e-5,
                    "fwd mismatch ({i},{j}): {} vs {}",
                    cur_u[idx],
                    bf_fwd[i][j]
                );
            }
        }

        // Fast upper-triangular seam backward & gamma.
        let mut b_row = vec![0.0_f32; h];
        let mut d_gam = vec![0.0_f32; h];
        for i in 0..h {
            for j in 0..h {
                b_row[i] += be_mat[i][j] as f32;
                d_gam[i] += ng_mat[i][j] as f32;
            }
        }
        let inv_b = 1.0_f32 / (b_sum as f32);
        let mut fast_bwd = vec![0.0_f32; u_len];
        let mut fast_gam = vec![0.0_f32; u_len];
        let _ = inv_h;
        for i in 0..h {
            let uoff = row_offs[i];
            let len = h - i;
            let st_i = stay[i];
            let sw_i = sw[i];
            let bi_row = b_row[i];
            let dgi = d_gam[i];
            fast_bwd[uoff] = inv_b
                * (st_i * st_i * be_u[uoff]
                    + 2.0 * st_i * sw_i * bi_row
                    + sw_i * sw_i * (b_sum as f32));
            fast_gam[uoff] = 0.0;
            for k in 1..len {
                let j = i + k;
                let st_j = stay[j];
                let sw_j = sw[j];
                fast_bwd[uoff + k] = inv_b
                    * (st_i * st_j * be_u[uoff + k]
                        + st_i * sw_j * bi_row
                        + sw_i * st_j * b_row[j]
                        + sw_i * sw_j * (b_sum as f32));
                fast_gam[uoff + k] = inv_b
                    * (st_i * st_j * ng_u[uoff + k] + st_i * sw_j * dgi - sw_i * st_j * d_gam[j]);
            }
        }
        for i in 0..h {
            for j in i..h {
                let idx = row_offs[i] + (j - i);
                assert!(
                    (fast_bwd[idx] as f64 - bf_bwd[i][j]).abs() < 1e-5,
                    "bwd mismatch ({i},{j}): {} vs {}",
                    fast_bwd[idx],
                    bf_bwd[i][j]
                );
                assert!(
                    (fast_gam[idx] as f64 - bf_gam[i][j]).abs() < 1e-5,
                    "gamma mismatch ({i},{j}): {} vs {}",
                    fast_gam[idx],
                    bf_gam[i][j]
                );
            }
        }

        // Exact adjointness: <fwd_step(alpha), be> == <alpha, bwd_step(be)>.
        let mut lhs = 0.0_f64;
        let mut rhs = 0.0_f64;
        for i in 0..h {
            for j in 0..h {
                lhs += bf_fwd[i][j] * alpha_sum * be_mat[i][j];
                rhs += alpha_mat[i][j] * bf_bwd[i][j] * b_sum;
            }
        }
        assert!(
            (lhs - rhs).abs() < 1e-9,
            "adjoint mismatch: lhs={lhs} rhs={rhs}"
        );
    }

    #[test]
    fn two_tier_bi_and_multi_conserve_mass_and_trust_ref_over_targ() {
        // Biallelic: strong 0/0 read, ref template says 0, targ template says 1.
        let mut mt_bi = MarkerTable::new();
        mt_bi.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        let m_bi = Arc::new(mt_bi);
        let s_bi = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b_bi = GlMatrix::builder(m_bi, s_bi, false);
        let mut pl_bi = [0u8; 3];
        quantize_pl_values(&[0, 60, 120], 5000.0, &mut pl_bi);
        b_bi.push_marker_pls(Some(&pl_bi)).unwrap();
        let gl_bi_mat = b_bi.build().unwrap();
        let gl_bi = GlView::new(&gl_bi_mat);

        let mu_ref = 1e-4_f32;
        let mu_targ = 1e-2_f32;
        let em_bi = build_bi_em_two_tier(&gl_bi, 0, 0, mu_ref, mu_targ, 1e-5);
        // `rt` pair (ref=0, targ=1) must be ~100x more likely than (ref=1, targ=0).
        assert!(
            em_bi.lt_rt[1] > 50.0 * em_bi.lt_rt[2],
            "expected ref=0,targ=1 >> ref=1,targ=0, got {:?}",
            em_bi.lt_rt
        );
        let (gp_bi, mc_r, ms_r, mc_t, ms_t) = deconvolve_bi_two_tier(
            [[0.1, 0.2, 0.0, 0.05], [0.1, 0.4, 0.05, 0.0], [0.05, 0.0, 0.0, 0.05]],
            &em_bi,
            mu_ref,
            mu_targ,
            true,
        );
        let s: f32 = gp_bi.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "biallelic two-tier mass={s}");
        assert!(mc_r > 0.0 && mc_r <= 2.0 && ms_r >= 0.0 && ms_r <= mc_r, "mc_r={mc_r} ms_r={ms_r}");
        assert!(mc_t > 0.0 && mc_t <= 2.0 && ms_t >= 0.0 && ms_t <= mc_t, "mc_t={mc_t} ms_t={ms_t}");
        assert!(((mc_r + mc_t) - 2.0).abs() < 1e-5, "copy mass={}", mc_r + mc_t);

        // Multiallelic (3 alleles): strong 0/0 read, ref=0/targ=1 >> ref=1/targ=0.
        let mut mt_m = MarkerTable::new();
        mt_m.push(0, 100, -1, "m0", "A", &["C", "G"], None).unwrap();
        let m_m = Arc::new(mt_m);
        let s_m = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b_m = GlMatrix::builder(m_m, s_m, false);
        let mut pl_m = [0u8; 6];
        quantize_pl_values(&[0, 60, 120, 60, 120, 120], 5000.0, &mut pl_m);
        b_m.push_marker_pls(Some(&pl_m)).unwrap();
        let gl_m_mat = b_m.build().unwrap();
        let gl_m = GlView::new(&gl_m_mat);

        let mut mb = MultiEmBuf::default();
        mb.build_two_tier(&gl_m, 0, 0, 3, mu_ref, mu_targ, 1e-5);
        assert!(
            mb.lt_rt[1] > 50.0 * mb.lt_rt[3],
            "expected multi ref=0,targ=1 >> ref=1,targ=0, got {} vs {}",
            mb.lt_rt[1],
            mb.lt_rt[3]
        );
        mb.q_ord = vec![0.1, 0.05, 0.02, 0.05, 0.01, 0.0, 0.02, 0.0, 0.0];
        mb.q_ord_rt = vec![0.1, 0.3, 0.05, 0.02, 0.0, 0.0, 0.01, 0.0, 0.0];
        mb.q_ord_tt = vec![0.05, 0.1, 0.02, 0.05, 0.02, 0.01, 0.01, 0.01, 0.0];
        let mut gp_m = vec![0.0_f32; 6];
        let (mcm_r, msm_r, mcm_t, msm_t) =
            mb.deconvolve_two_tier_to_gp(3, &mut gp_m, mu_ref, mu_targ, true);
        let sm: f32 = gp_m.iter().sum();
        assert!((sm - 1.0).abs() < 1e-5, "multiallelic two-tier mass={sm}");
        assert!(mcm_r > 0.0 && mcm_r <= 2.0 && msm_r >= 0.0 && msm_r <= mcm_r, "mcm_r={mcm_r} msm_r={msm_r}");
        assert!(mcm_t > 0.0 && mcm_t <= 2.0 && msm_t >= 0.0 && msm_t <= mcm_t, "mcm_t={mcm_t} msm_t={msm_t}");
        assert!(((mcm_r + mcm_t) - 2.0).abs() < 1e-5, "multi copy mass={}", mcm_r + mcm_t);
    }

    #[test]
    fn sym_workspace_subrange_blend_and_no_phase() {
        let full_haps: [[u8; 4]; 6] = [
            [1, 0, 1, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
        ];
        let raw_pls: [[i32; 3]; 6] = [
            [0, 0, 0],
            [30, 0, 30],
            [0, 8, 40],
            [0, 0, 0],
            [35, 0, 25],
            [18, 12, 0],
        ];
        let p_full = [0.0_f32, 0.0, 0.08, 0.12, 0.05, 0.10];
        let gd_full = [0.0_f32, 0.0, 0.02, 0.03, 0.01, 0.025];
        let mu = 0.01_f32;
        let min_lr = 2e-4_f32;

        let mut mt_full = MarkerTable::new();
        for m in 0..6 {
            mt_full
                .push(0, (m as u32 + 1) * 1000, -1, &format!("f{m}"), "A", &["G"], None)
                .unwrap();
        }
        let mt_full = Arc::new(mt_full);
        let full_samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let recs_full: Vec<RefRecord> = full_haps
            .iter()
            .map(|r| RefRecord::dense_from_alleles(2, r))
            .collect();
        let rp_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into(), "R1".into()]).unwrap());
        let rp_full = RefPanel::new(mt_full.clone(), rp_samples, recs_full).unwrap();
        let mut bf = GlMatrix::builder(mt_full, full_samples.clone(), false);
        let mut pl = [0u8; 3];
        for r in &raw_pls {
            quantize_pl_values(r, 5000.0, &mut pl);
            bf.push_marker_pls(Some(&pl)).unwrap();
        }
        let gl_full_mat = bf.build().unwrap();
        let gl_full = GlView::new(&gl_full_mat);
        let pool_full = BitHapPool::from_ref_panel(&rp_full);

        let mut mt_sub = MarkerTable::new();
        for m in 0..4 {
            mt_sub
                .push(0, (m as u32 + 2) * 1000, -1, &format!("s{m}"), "A", &["G"], None)
                .unwrap();
        }
        let mt_sub = Arc::new(mt_sub);
        let sub_rp_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into()]).unwrap());
        let recs_sub: Vec<RefRecord> = (1..5)
            .map(|m| RefRecord::dense_from_alleles(2, &[full_haps[m][0], full_haps[m][2]]))
            .collect();
        let rp_sub = RefPanel::new(mt_sub.clone(), sub_rp_samples, recs_sub).unwrap();
        let mut bs = GlMatrix::builder(mt_sub, full_samples, false);
        for r in &raw_pls[1..5] {
            quantize_pl_values(r, 5000.0, &mut pl);
            bs.push_marker_pls(Some(&pl)).unwrap();
        }
        let gl_sub_mat = bs.build().unwrap();
        let gl_sub = GlView::new(&gl_sub_mat);
        let pool_sub = BitHapPool::from_ref_panel(&rp_sub);

        let d_sub = [0u32, 2u32];
        let d_ref = [0u32, 1u32];
        let src_sub = AlleleSource::Pool(&pool_full, &d_sub);
        let src_ref = AlleleSource::Pool(&pool_sub, &d_ref);
        let mut ws_sub = SymWorkspace::new(4, 6, 2);
        let mut ws_ref = SymWorkspace::new(2, 4, 2);
        let mut gv_full = vec![-1.0_f32; 18];
        let mut gv_ref = vec![0.0_f32; 12];

        let r0 = ws_sub.run_sample(
            &src_sub,
            2,
            &gl_full,
            0,
            1..5,
            &p_full[1..5],
            &gd_full[1..5],
            None,
            MuPair::uniform(mu),
            MuPair::uniform(mu),
            min_lr,
            0,
            2,
            false,
            GvWriteMode::Replace,
            false,
            Some(&mut GvSampleSink::FullF32(&mut gv_full)),
        );
        assert!(r0.0.is_none());
        let (a1_ref, a2_ref) = ws_ref
            .run_sample(
                &src_ref,
                2,
                &gl_sub,
                0,
                0..4,
                &p_full[1..5],
                &gd_full[1..5],
                None,
                MuPair::uniform(mu),
                MuPair::uniform(mu),
                min_lr,
                0,
                2,
                false,
                GvWriteMode::Replace,
                true,
                Some(&mut GvSampleSink::FullF32(&mut gv_ref)),
            )
            .0
            .unwrap();
        assert_eq!(&gv_full[0..3], &[-1.0, -1.0, -1.0]);
        assert_eq!(&gv_full[15..18], &[-1.0, -1.0, -1.0]);
        let (a1_sub, a2_sub) = ws_sub
            .run_sample(
                &src_sub,
                2,
                &gl_full,
                0,
                1..5,
                &p_full[1..5],
                &gd_full[1..5],
                None,
                MuPair::uniform(mu),
                MuPair::uniform(mu),
                min_lr,
                0,
                2,
                false,
                GvWriteMode::Blend(0.5),
                true,
                Some(&mut GvSampleSink::FullF32(&mut gv_full)),
            )
            .0
            .unwrap();
        assert_eq!(a1_sub, a1_ref);
        assert_eq!(a2_sub, a2_ref);
        for m in 1..5 {
            let sm = m - 1;
            for g in 0..3 {
                assert!((gv_full[m * 3 + g] - gv_ref[sm * 3 + g]).abs() < 1e-6);
            }
        }
        let em_sub = ws_sub
            .run_sample(
                &src_sub,
                2,
                &gl_full,
                0,
                1..5,
                &p_full[1..5],
                &gd_full[1..5],
                None,
                MuPair::uniform(mu),
                MuPair::uniform(mu),
                min_lr,
                0,
                2,
                true,
                GvWriteMode::None,
                false,
                None,
            )
            .1;
        let em_ref = ws_ref
            .run_sample(
                &src_ref,
                2,
                &gl_sub,
                0,
                0..4,
                &p_full[1..5],
                &gd_full[1..5],
                None,
                MuPair::uniform(mu),
                MuPair::uniform(mu),
                min_lr,
                0,
                2,
                true,
                GvWriteMode::None,
                false,
                None,
            )
            .1;
        assert_eq!(em_sub.mc_ref_sub, em_ref.mc_ref_sub);
        assert!((em_sub.ms_ref_sub - em_ref.ms_ref_sub).abs() < 1e-6);
        assert!((em_sub.sw_dist - em_ref.sw_dist).abs() < 1e-6);
        assert!((em_sub.sw_sum - em_ref.sw_sum).abs() < 1e-6);
    }

    #[test]
    fn sample_haploid_copy_backward_sample_reaches_low_index_donor() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let rp = RefPanel::new(
            markers.clone(),
            samples.clone(),
            vec![
                RefRecord::dense_from_alleles(2, &[0, 1]),
                RefRecord::dense_from_alleles(2, &[0, 1]),
            ],
        )
        .unwrap();
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pl0 = [0u8; 3];
        let mut pl1 = [0u8; 3];
        quantize_pl_values(&[0, 60, 120], 5000.0, &mut pl0);
        quantize_pl_values(&[120, 60, 0], 5000.0, &mut pl1);
        b.push_marker_pls(Some(&pl0)).unwrap();
        b.push_marker_pls(Some(&pl1)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);
        let pool = BitHapPool::from_ref_panel(&rp);
        let mut ws = HaploidWorkspace::new(2, 2, 64);
        let p_rec = [0.0_f32, 0.45];
        let gd = [0.0_f32, 0.1];
        let mate = [0u8, 1u8];
        let mut saw_zero_at_m0 = 0usize;
        for trial in 0..64 {
            let mut rng = BeagleRng::new(1000 + trial);
            ws.sample_haploid_copy(
                &pool,
                &[0, 1],
                &gl,
                0,
                0,
                &mate,
                &p_rec,
                &gd,
                MuPair::uniform(0.01),
                0.01,
                0.01,
                None,
                2e-4,
                64,
                false,
                &mut rng,
            );
            if ws.sampled_al[0] == 0 {
                saw_zero_at_m0 += 1;
            }
        }
        assert!(
            saw_zero_at_m0 > 40,
            "expected backward jump to donor 0 at m=0 most of the time, got {saw_zero_at_m0}/64"
        );
    }

    #[test]
    fn sample_haploid_copy_keeps_template_allele_only_when_flat() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let rp = RefPanel::new(
            markers.clone(),
            samples.clone(),
            vec![
                RefRecord::dense_from_alleles(2, &[0, 0]),
                RefRecord::dense_from_alleles(2, &[1, 1]),
            ],
        )
        .unwrap();
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pl_flat = [0u8; 3];
        let mut pl_weak = [0u8; 3];
        quantize_pl_values(&[0, 0, 0], 5000.0, &mut pl_flat);
        quantize_pl_values(&[0, 3, 20], 5000.0, &mut pl_weak);
        b.push_marker_pls(Some(&pl_flat)).unwrap();
        b.push_marker_pls(Some(&pl_weak)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);
        let pool = BitHapPool::from_ref_panel(&rp);
        let mut ws = HaploidWorkspace::new(2, 2, 64);
        let p_rec = [0.0_f32, 0.01];
        let gd = [0.0_f32, 0.01];
        let mate = [0u8, 0u8];
        let mut saw_alt_at_weak = false;
        for trial in 0..128 {
            let mut rng = BeagleRng::new(5000 + trial);
            ws.sample_haploid_copy(
                &pool,
                &[0],
                &gl,
                0,
                0,
                &mate,
                &p_rec,
                &gd,
                MuPair::uniform(0.15),
                0.15,
                0.15,
                None,
                2e-4,
                64,
                false,
                &mut rng,
            );
            assert_eq!(ws.sampled_al[0], 0, "flat site must keep template allele");
            if ws.sampled_al[1] == 0 {
                saw_alt_at_weak = true;
            }
        }
        assert!(
            saw_alt_at_weak,
            "non-flat site must allow stochastic non-template allele draws"
        );
    }

    #[test]
    fn sample_haploid_copy_protects_ref_donor_from_burn_in_flip() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["AT"], None).unwrap();
        let markers = Arc::new(mt);
        let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
        let ref_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into()]).unwrap());
        let rp = RefPanel::new(
            markers.clone(),
            ref_samples,
            vec![RefRecord::dense_from_alleles(2, &[0, 0])],
        )
        .unwrap();
        // Weak false-ALT read PL=[23, 3, 0] (like 1x homopolymer stutter).
        let mut b = GlMatrix::builder(markers.clone(), targ_samples, false);
        let mut pl = [0u8; 3];
        quantize_pl_values(&[23, 3, 0], 5000.0, &mut pl);
        b.push_marker_pls(Some(&pl)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);
        // Hap 0, 1 are target (T0); hap 2, 3 are reference (R0, allele 0).
        let targ_pairs = vec![HapPair::new(0, vec![0], vec![0])];
        let pool = BitHapPool::from_hap_pairs_and_ref(&markers, &targ_pairs, &rp);
        assert!(!pool.is_ref_hap(0));
        assert!(pool.is_ref_hap(2));

        let mut ws = HaploidWorkspace::new(2, 1, 64);
        let p_rec = [0.0_f32];
        let gd = [0.0_f32];
        let mate = [0u8];
        let path_mu = MuPair::uniform(0.02);
        let mut flips_ref = 0usize;
        let mut flips_targ = 0usize;
        for trial in 0..256 {
            let mut rng = BeagleRng::new(9000 + trial);
            ws.sample_haploid_copy(
                &pool,
                &[2],
                &gl,
                0,
                0,
                &mate,
                &p_rec,
                &gd,
                path_mu,
                0.02,
                0.0002,
                Some(&[false]),
                2e-4,
                64,
                false,
                &mut rng,
            );
            if ws.sampled_al[0] == 1 {
                flips_ref += 1;
            }
            let mut rng_t = BeagleRng::new(9000 + trial);
            ws.sample_haploid_copy(
                &pool,
                &[0],
                &gl,
                0,
                0,
                &mate,
                &p_rec,
                &gd,
                path_mu,
                0.02,
                0.0002,
                Some(&[false]),
                2e-4,
                64,
                false,
                &mut rng_t,
            );
            if ws.sampled_al[0] == 1 {
                flips_targ += 1;
            }
        }
        assert!(
            flips_targ > 20 && flips_ref * 10 < flips_targ,
            "expected ref donor protected from burn-in mutation (flips_ref={flips_ref}, flips_targ={flips_targ})"
        );
    }

    #[test]
    fn hom_alt_singleton_pl255_retained_at_mu_2e5() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b = GlMatrix::builder(markers, samples, false);
        let mut pls = [0u8; 3];
        quantize_pl_values(&[255, 60, 0], 5000.0, &mut pls);
        b.push_marker_pls(Some(&pls)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl = GlView::new(&gl_mat);

        let mu = 2e-5_f32;
        let eff = effective_diploid_min_lr(2e-4, mu);
        assert!(eff <= 1e-10, "expected quadratic diploid floor, got {eff}");
        let em = build_bi_em(&gl, 0, 0, mu, eff);
        let (gp, _) = deconvolve_bi([1.0, 0.0, 0.0], &em, mu);
        assert!(
            gp[2] > 0.94 && gp[0] < 0.06,
            "expected GQ=60 hom-alt singleton retained at mu=2e-5, got {gp:?}"
        );
    }

    #[test]
    fn sym_workspace_flat_fast_path_matches_unit_emission() {
        let h = 4usize;
        let u_len = h * (h + 1) / 2;
        let mut row_offs = vec![0usize; h];
        let mut acc = 0usize;
        for i in 0..h {
            row_offs[i] = acc;
            acc += h - i;
        }
        let prev = vec![0.12_f32, 0.05, 0.08, 0.03, 0.09, 0.04, 0.06, 0.11, 0.02, 0.07];
        let mut r_prev = vec![0.0_f32; h];
        let prev_sum = SymWorkspace::compute_r_from_u(&row_offs, h, &prev, &mut r_prev);
        let ones = vec![1.0_f32; 2 * h];
        let codes = [0u8, 1, 0, 1];
        let mut cur_dense = vec![0.0_f32; u_len];
        let mut r_dense = vec![0.0_f32; h];
        let mut cur_flat = vec![0.0_f32; u_len];
        let mut r_flat = vec![0.0_f32; h];
        let s_dense = SymWorkspace::fwd_step_raw(
            &row_offs,
            &ones,
            h,
            h,
            &prev,
            &r_prev,
            prev_sum,
            0.07,
            &codes,
            &mut cur_dense,
            &mut r_dense,
        );
        let s_flat = SymWorkspace::fwd_step_flat_raw(
            &row_offs,
            h,
            &prev,
            &r_prev,
            prev_sum,
            0.07,
            &mut cur_flat,
            &mut r_flat,
        );
        assert!((s_dense - s_flat).abs() < 1e-6);
        assert!((s_flat - 1.0).abs() < 1e-6);
        for i in 0..u_len {
            assert!((cur_dense[i] - cur_flat[i]).abs() < 1e-7);
        }
        for i in 0..h {
            assert!((r_dense[i] - r_flat[i]).abs() < 1e-7);
        }
    }

    #[test]
    fn consensus_aligned_draws_majority_vote_preserves_overlap_and_bridges_missing_het() {
        let mut markers = MarkerTable::new();
        for (i, pos) in [100, 200, 300, 400, 500, 600, 700, 800, 900].into_iter().enumerate() {
            markers.push(0, pos, -1, &format!("m{i}"), "A", &["G"], None).unwrap();
        }
        // Markers 0, 1 are overlap (`prev_splice = 2`): exact `1|0` and `0|1` from draw 2.
        // Marker 2: majority vote removes single-draw false ALT (`0/1` in d0, `0/0` in d1 & d2).
        // Marker 3: anchor het (consistent across all 3 draws).
        // Marker 4: d1 drops het to hom `0/0` while d0/d2 keep it phased relative to marker 3 & 5.
        // Markers 5..8: all 3 draws carry phased hets, with d1 phase-flipped relative to d0/d2.
        let d0 = vec![HapPair::new(
            0,
            vec![1, 0, 0, 0, 0, 1, 0, 1, 0],
            vec![0, 1, 1, 1, 1, 0, 1, 0, 1],
        )];
        let d1 = vec![HapPair::new(
            0,
            vec![1, 0, 0, 1, 0, 0, 1, 0, 1],
            vec![0, 1, 0, 0, 0, 1, 0, 1, 0],
        )];
        let d2 = vec![HapPair::new(
            0,
            vec![1, 0, 0, 0, 0, 1, 0, 1, 0],
            vec![0, 1, 0, 1, 1, 0, 1, 0, 1],
        )];
        let cons = consensus_aligned_draws(&markers, &[d0, d1, d2], 2, 12345);
        assert_eq!(cons.len(), 1);
        assert_eq!(cons[0].alleles1, vec![1, 0, 0, 0, 0, 1, 0, 1, 0]);
        assert_eq!(cons[0].alleles2, vec![0, 1, 0, 1, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn gl_phase_window_ls_preserves_compact_gv_backing() {
        let mut mt = MarkerTable::new();
        mt.push(0, 1000, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 2000, -1, "m1", "A", &["G", "T"], None).unwrap();
        mt.push(0, 3000, -1, "m2", "A", &["C"], None).unwrap();
        mt.push(0, 4000, -1, "m3", "A", &["T"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(
            SampleTable::all_diploid((0..4).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut b = GlMatrix::builder(markers.clone(), samples.clone(), false);
        // Bi markers: PL=[0, 15, 45], [30, 0, 30], [45, 15, 0], [5, 0, 25]
        let pl_bi_rows = [
            vec![0, 15, 45, 30, 0, 30, 45, 15, 0, 5, 0, 25],
            vec![0, 20, 50, 25, 0, 25, 50, 20, 0, 0, 10, 40],
            vec![45, 10, 0, 30, 0, 30, 0, 10, 45, 10, 0, 10],
        ];
        // Tri marker (6 genotypes per sample).
        let pl_tri = vec![
            0, 20, 50, 20, 50, 50,
            25, 0, 25, 30, 40, 50,
            50, 50, 50, 0, 30, 20,
            10, 5, 30, 0, 25, 35,
        ];
        let mut q3 = [0u8; 3];
        let mut q6 = [0u8; 6];
        let mut pack_row = |raw: &[i32], step: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.chunks_exact(step) {
                if step == 3 {
                    quantize_pl_values(chunk, 5000.0, &mut q3);
                    out.extend_from_slice(&q3);
                } else {
                    quantize_pl_values(chunk, 5000.0, &mut q6);
                    out.extend_from_slice(&q6);
                }
            }
            out
        };
        b.push_marker_pls(Some(&pack_row(&pl_bi_rows[0], 3))).unwrap();
        b.push_marker_pls(Some(&pack_row(&pl_tri, 6))).unwrap();
        b.push_marker_pls(Some(&pack_row(&pl_bi_rows[1], 3))).unwrap();
        b.push_marker_pls(Some(&pack_row(&pl_bi_rows[2], 3))).unwrap();
        let gl_mat = b.build().unwrap();
        let mut gv = GenotypeValues::new(markers.clone(), samples.clone());
        assert!(gv.is_compact(), "GenotypeValues must start compact");
        let cfg = Config::default();
        let ped = Pedigree::unrelated(4);
        let gen_map = GeneticMap::default();
        let gl_fwd = GlView::new(&gl_mat);
        let haps = gl_phase_window_ls(&cfg, &ped, &gl_fwd, None, &gen_map, 0, 0, &mut gv);
        assert!(gv.is_compact(), "gl_phase_window_ls must preserve compact GenotypeValues backing");
        assert_eq!(haps.len(), 4);
        for m in 0..4 {
            let n_al = markers.n_alleles(m) as usize;
            for s in 0..4 {
                let mut h_gt = [haps[s].alleles1[m], haps[s].alleles2[m]];
                h_gt.sort_unstable();
                if n_al == 2 {
                    let (gp, (b1, b2)) = gv.bi_gp_and_best_gt(m, s).expect("populated bi GP");
                    let gp_sum: f64 = gp.iter().sum();
                    assert!((gp_sum - 1.0).abs() < 1e-3, "bi GP sum mismatch: {gp_sum}");
                    assert_eq!(h_gt, [b1, b2], "GT != argmax(GP) at bi m={m} s={s}: {gp:?}");
                } else {
                    let raw = gv.raw_probs(m, s);
                    let (b1, b2, _) = best_gt_from_slice(n_al, raw);
                    let mut best = [b1, b2];
                    best.sort_unstable();
                    assert_eq!(h_gt, best, "GT != argmax(GP) at multi m={m} s={s}: {raw:?}");
                }
            }
        }
    }

    #[test]
    fn sym_workspace_vectorized_hom_alt_q_bi_preserves_p11() {
        let mut mt = MarkerTable::new();
        mt.push(0, 1000, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 2000, -1, "m1", "A", &["G"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let mut b = GlMatrix::builder(markers.clone(), samples.clone(), false);
        // Flat PL=[0,0,0] at both markers so posterior comes solely from hom-alt templates (si = 1).
        b.push_marker_pls(Some(&[0u8, 0, 0])).unwrap();
        b.push_marker_pls(Some(&[0u8, 0, 0])).unwrap();
        let gl_mat = b.build().unwrap();
        let gl_view = GlView::new(&gl_mat);

        let pairs = vec![
            HapPair::new(0, vec![1, 1], vec![1, 1]),
            HapPair::new(1, vec![1, 1], vec![1, 1]),
            HapPair::new(2, vec![1, 1], vec![1, 1]),
        ];
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let donors: Vec<u32> = (0..6).collect();
        let src = AlleleSource::Pool(&pool, &donors);
        let mut ws = SymWorkspace::new(6, 2, 64);
        let mut gv = vec![0.0_f32; 6];
        let p_rec = [0.0_f32, 0.01];
        let gd = [0.0_f32, 0.01];
        let (a1, a2) = ws
            .run_sample(
                &src,
                6,
                &gl_view,
                0,
                0..2,
                &p_rec,
                &gd,
                None,
                MuPair::uniform(0.001),
                MuPair::uniform(0.001),
                2e-4,
                0,
                64,
                false,
                GvWriteMode::Replace,
                true,
                Some(&mut GvSampleSink::FullF32(&mut gv)),
            )
            .0
            .unwrap();
        assert_eq!(a1, vec![1, 1]);
        assert_eq!(a2, vec![1, 1]);
        for m in 0..2 {
            let gp = &gv[m * 3..(m + 1) * 3];
            assert!(
                gp[2] > 0.99,
                "hom-alt templates must put posterior mass on 1/1 (gp[2]), got {gp:?}"
            );
        }
    }
}
