//! CSR-flattened HMM state probabilities for a single target haplotype,
//! replacing Java's ragged `BasicStateProbs` (`beagle5/imp/StateProbs{,Factory}.java`).

use crate::imp::imp_states::ImpStates;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const WINDOW_BUCKET_CLUSTERS: usize = 64;

pub(crate) const PRIMARY_COMPACT_THRESHOLD: f32 = 0.005;
const INV_65535: f32 = 1.0_f32 / 65535.0_f32;

#[inline(always)]
pub(crate) fn encode_q16(p: f32) -> u16 {
    (p.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline(always)]
fn decode_q16(q: u16) -> f32 {
    (q as f32) * INV_65535
}

#[inline]
pub(crate) fn select_top_k_slots(candidates: &mut Vec<(u32, f32)>, cap: usize) {
    if candidates.len() > cap {
        candidates.select_nth_unstable_by(cap - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(cap);
        candidates.sort_unstable_by_key(|c| c.0);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn collect_simd_above_avx512(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
    use std::arch::x86_64::*;
    let n = row_m.len();
    let cut_v = _mm512_set1_ps(cut);
    let mut j = 0usize;
    let m_ptr = row_m.as_ptr();
    let p1_ptr = row_p1.as_ptr();
    while j + 16 <= n {
        let vm = unsafe { _mm512_loadu_ps(m_ptr.add(j)) };
        let vp1 = unsafe { _mm512_loadu_ps(p1_ptr.add(j)) };
        let vmax = _mm512_max_ps(vm, vp1);
        let mut mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vmax, cut_v) as u32;
        if mask != 0 {
            let mut arr = [0.0_f32; 16];
            unsafe { _mm512_storeu_ps(arr.as_mut_ptr(), vmax) };
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                candidates.push(((j + lane) as u32, arr[lane]));
                mask &= mask - 1;
            }
        }
        j += 16;
    }
    while j < n {
        let s = row_m[j].max(row_p1[j]);
        if s > cut {
            candidates.push((j as u32, s));
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_simd_above_avx2(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
    use std::arch::x86_64::*;
    let n = row_m.len();
    let cut_v = _mm256_set1_ps(cut);
    let mut j = 0usize;
    let m_ptr = row_m.as_ptr();
    let p1_ptr = row_p1.as_ptr();
    while j + 8 <= n {
        let vm = unsafe { _mm256_loadu_ps(m_ptr.add(j)) };
        let vp1 = unsafe { _mm256_loadu_ps(p1_ptr.add(j)) };
        let vmax = _mm256_max_ps(vm, vp1);
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(vmax, cut_v)) as u32;
        if mask != 0 {
            let mut arr = [0.0_f32; 8];
            unsafe { _mm256_storeu_ps(arr.as_mut_ptr(), vmax) };
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                candidates.push(((j + lane) as u32, arr[lane]));
                mask &= mask - 1;
            }
        }
        j += 8;
    }
    while j < n {
        let s = row_m[j].max(row_p1[j]);
        if s > cut {
            candidates.push((j as u32, s));
        }
        j += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn collect_simd_above_neon(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
    use std::arch::aarch64::*;
    let n = row_m.len();
    let cut_v = vdupq_n_f32(cut);
    // SAFETY: 4 x u32 matches 128-bit `uint32x4_t` bit layout.
    let bit_v: uint32x4_t = unsafe { std::mem::transmute([1u32, 2, 4, 8]) };
    let mut j = 0usize;
    let m_ptr = row_m.as_ptr();
    let p1_ptr = row_p1.as_ptr();
    while j + 8 <= n {
        let vm0 = unsafe { vld1q_f32(m_ptr.add(j)) };
        let vp0 = unsafe { vld1q_f32(p1_ptr.add(j)) };
        let vm1 = unsafe { vld1q_f32(m_ptr.add(j + 4)) };
        let vp1 = unsafe { vld1q_f32(p1_ptr.add(j + 4)) };
        let xmax0 = vmaxq_f32(vm0, vp0);
        let xmax1 = vmaxq_f32(vm1, vp1);
        let m0 = vaddvq_u32(vandq_u32(vcgtq_f32(xmax0, cut_v), bit_v));
        let m1 = vaddvq_u32(vandq_u32(vcgtq_f32(xmax1, cut_v), bit_v));
        let mut mask = m0 | (m1 << 4);
        if mask != 0 {
            let mut arr = [0.0_f32; 8];
            unsafe {
                vst1q_f32(arr.as_mut_ptr(), xmax0);
                vst1q_f32(arr.as_mut_ptr().add(4), xmax1);
            }
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                candidates.push(((j + lane) as u32, arr[lane]));
                mask &= mask - 1;
            }
        }
        j += 8;
    }
    while j < n {
        let s = row_m[j].max(row_p1[j]);
        if s > cut {
            candidates.push((j as u32, s));
        }
        j += 1;
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn collect_simd_above_wide(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
    use wide::f32x8;
    let cut_v = f32x8::splat(cut);
    let (m_chunks, m_tail) = row_m.as_chunks::<8>();
    let (p1_chunks, p1_tail) = row_p1.as_chunks::<8>();
    for (chunk_idx, (&mc, &p1c)) in m_chunks.iter().zip(p1_chunks.iter()).enumerate() {
        let vmax = f32x8::new(mc).max(f32x8::new(p1c));
        let mut mask = vmax.simd_gt(cut_v).to_bitmask();
        if mask != 0 {
            let base_j = chunk_idx * 8;
            let scores = vmax.to_array();
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                candidates.push(((base_j + lane) as u32, scores[lane]));
                mask &= mask - 1;
            }
        }
    }
    let tail_base = m_chunks.len() * 8;
    for (off, (&p, &p1)) in m_tail.iter().zip(p1_tail.iter()).enumerate() {
        let s = p.max(p1);
        if s > cut {
            candidates.push(((tail_base + off) as u32, s));
        }
    }
}

#[inline]
fn collect_simd_above(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            // SAFETY: runtime AVX-512F feature check verified and slices equal len.
            unsafe { collect_simd_above_avx512(row_m, row_p1, cut, candidates) };
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 feature check verified and slices equal len.
            unsafe { collect_simd_above_avx2(row_m, row_p1, cut, candidates) };
            return;
        }
        collect_simd_above_wide(row_m, row_p1, cut, candidates);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64 and slices equal len.
        unsafe { collect_simd_above_neon(row_m, row_p1, cut, candidates) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        collect_simd_above_wide(row_m, row_p1, cut, candidates);
    }
}

/// Vectorized `!exact` candidate selection for one cluster row pair `(row_m, row_p1)`.
pub(crate) fn select_compact_candidates(
    row_m: &[f32],
    row_p1: &[f32],
    threshold: f32,
    max_state_probs: Option<usize>,
    candidates: &mut Vec<(u32, f32)>,
) {
    let n_states = row_m.len();
    candidates.clear();

    if let Some(cap) = max_state_probs {
        let cap = cap.max(1);
        collect_simd_above(row_m, row_p1, PRIMARY_COMPACT_THRESHOLD, candidates);
        if !candidates.is_empty() {
            select_top_k_slots(candidates, cap);
            return;
        }
        collect_simd_above(row_m, row_p1, threshold, candidates);
        if !candidates.is_empty() {
            select_top_k_slots(candidates, cap);
            return;
        }
    } else {
        collect_simd_above(row_m, row_p1, threshold, candidates);
        if !candidates.is_empty() {
            return;
        }
    }

    let mut best_j = 0usize;
    let mut best_score = row_m[0].max(row_p1[0]);
    for j in 1..n_states {
        let s = row_m[j].max(row_p1[j]);
        if s > best_score {
            best_score = s;
            best_j = j;
        }
    }
    candidates.push((best_j as u32, best_score));
}

/// Storage backend for retained reference haplotype indices (`u16` when `n_ref_haps <= 65536`
/// in `!exact` mode, `u32` otherwise).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateHapIndices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl StateHapIndices {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, index: usize) -> u32 {
        match self {
            Self::U16(v) => v[index] as u32,
            Self::U32(v) => v[index],
        }
    }

    #[inline]
    fn push_u32(&mut self, hap: u32) {
        match self {
            Self::U16(v) => v.push(hap as u16),
            Self::U32(v) => v.push(hap),
        }
    }

    fn shrink_if_excess(&mut self) {
        match self {
            Self::U16(v) if v.capacity() > v.len().saturating_mul(2) => v.shrink_to_fit(),
            Self::U32(v) if v.capacity() > v.len().saturating_mul(2) => v.shrink_to_fit(),
            _ => {}
        }
    }
}

/// Borrowed per-cluster reference haplotype index slice across `U16` and `U32` storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClusterHapSlice<'a> {
    U16(&'a [u16]),
    U32(&'a [u32]),
}

impl<'a> ClusterHapSlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::U16(s) => s.len(),
            Self::U32(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, index: usize) -> u32 {
        match self {
            Self::U16(s) => s[index] as u32,
            Self::U32(s) => s[index],
        }
    }

    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::U16(s) => s.iter().map(|&h| h as u32).collect(),
            Self::U32(s) => s.to_vec(),
        }
    }
}

/// Storage backend for `CsrStateProbs`: exact `f32` (`--exact`) or bounded `u16` quantized (default).
#[derive(Debug, Clone, PartialEq)]
pub enum StateProbValues {
    Exact {
        probs: Vec<f32>,
        probs_p1: Vec<f32>,
    },
    CompactQ16 {
        probs_q16: Vec<u16>,
        probs_p1_q16: Vec<u16>,
    },
}

/// Borrowed per-cluster probability slice view across `Exact` and `CompactQ16` modes.
#[derive(Debug, Clone, Copy)]
pub enum ClusterProbSlice<'a> {
    Exact(&'a [f32]),
    CompactQ16(&'a [u16]),
}

impl<'a> ClusterProbSlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Exact(s) => s.len(),
            Self::CompactQ16(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        match self {
            Self::Exact(s) => s[index],
            Self::CompactQ16(s) => decode_q16(s[index]),
        }
    }
}

/// CSR-flattened posterior HMM state probabilities across target clusters
/// for a single target haplotype.
///
/// In `--exact` mode, retains all states where `prob[m][j] > threshold || prob[m + 1][j] > threshold`
/// (with `threshold = min(0.005, 0.9999 / n_states)`) in `f32` with `u32` hap indices.
/// In default compact mode (`!exact`), retains all states passing `threshold(n_states)` (or top
/// `cap` if `--max-state-probs <cap>` is set) in `u16`-quantized probabilities, and stores `u16`
/// hap indices when `n_ref_haps <= 65536`.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrStateProbs {
    pub targ_hap: usize,
    pub n_targ_markers: usize,
    /// Cluster boundary offsets into `haps` and `values` (`len == n_targ_markers + 1`).
    pub offsets: Vec<u32>,
    /// Retained reference haplotype indices per cluster (`u16` or `u32`).
    pub haps: StateHapIndices,
    /// Posterior state probabilities at cluster `m` and `m + 1` (or `m` at last cluster).
    pub values: StateProbValues,
}

impl CsrStateProbs {
    /// Exact Beagle 5.5 state probability retention threshold (`StateProbsFactory.java:133`).
    #[inline]
    pub fn threshold(n_states: usize) -> f32 {
        (0.005_f32).min(0.9999_f32 / (n_states as f32))
    }

    /// Compacts rectangular `(n_targ_markers * n_states)` Baum forward/posterior buffers
    /// into exact `f32` CSR layout using `threshold(n_states)` with no state cap.
    pub fn from_baum_buffers(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
    ) -> Self {
        let mut scratch = Vec::new();
        Self::from_baum_buffers_with_scratch(
            targ_hap,
            n_targ_markers,
            n_states,
            hap_indices,
            state_probs,
            true,
            None,
            &mut scratch,
        )
    }

    /// Compacts rectangular `(n_targ_markers * n_states)` Baum forward/posterior buffers
    /// in either exact (`exact = true`) or uncapped `u16`-quantized (`exact = false`) mode.
    pub fn from_baum_buffers_mode(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
        exact: bool,
    ) -> Self {
        Self::from_baum_buffers_capped(
            targ_hap,
            n_targ_markers,
            n_states,
            hap_indices,
            state_probs,
            exact,
            None,
        )
    }

    /// Compacts rectangular `(n_targ_markers * n_states)` Baum forward/posterior buffers
    /// in either exact (`exact = true`) or `CompactQ16` (`exact = false`) mode with an optional
    /// per-cluster state cap.
    pub fn from_baum_buffers_capped(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
    ) -> Self {
        let mut scratch = if exact {
            Vec::new()
        } else {
            Vec::with_capacity(n_states.min(128))
        };
        Self::from_baum_buffers_with_scratch(
            targ_hap,
            n_targ_markers,
            n_states,
            hap_indices,
            state_probs,
            exact,
            max_state_probs,
            &mut scratch,
        )
    }

    /// Compacts Baum buffers using a caller-owned reusable `candidates_scratch` buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn from_baum_buffers_with_scratch(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
        candidates_scratch: &mut Vec<(u32, f32)>,
    ) -> Self {
        assert!(n_targ_markers > 0, "n_targ_markers must be positive");
        assert!(n_states > 0, "n_states must be positive");
        assert_eq!(hap_indices.len(), n_targ_markers * n_states);
        assert_eq!(state_probs.len(), n_targ_markers * n_states);

        Self::build_compact(
            targ_hap,
            n_targ_markers,
            n_states,
            false,
            state_probs,
            exact,
            max_state_probs,
            candidates_scratch,
            |m, j| hap_indices[m * n_states + j],
            |_| {},
        )
    }

    /// Compacts Baum posterior probabilities directly from `ImpStates`'s compact mosaic
    /// segments, eliminating the `(n_clusters * n_states)` `hap_indices` buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn from_imp_states_and_baum(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        n_ref_haps: usize,
        states: &mut ImpStates,
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
        candidates_scratch: &mut Vec<(u32, f32)>,
    ) -> Self {
        assert!(n_targ_markers > 0, "n_targ_markers must be positive");
        assert!(n_states > 0, "n_states must be positive");
        assert_eq!(state_probs.len(), n_targ_markers * n_states);

        let use_u16_haps = !exact && n_ref_haps <= (u16::MAX as usize) + 1;
        states.reset_segment_cursor(n_states);

        let threshold = Self::threshold(n_states);
        let n_targ_markers_m1 = n_targ_markers - 1;
        let mut offsets = Vec::with_capacity(n_targ_markers + 1);
        offsets.push(0);

        if exact {
            let est_cap = n_targ_markers * n_states.min(16);
            let mut haps = Vec::with_capacity(est_cap);
            let mut probs = Vec::with_capacity(est_cap);
            let mut probs_p1 = Vec::with_capacity(est_cap);

            for m in 0..n_targ_markers {
                states.advance_to_cluster(m, n_states);
                let active_haps = states.active_haps(n_states);
                let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
                let row_m = &state_probs[m * n_states..(m + 1) * n_states];
                let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
                for j in 0..n_states {
                    let p = row_m[j];
                    let p1 = row_p1[j];
                    if p > threshold || p1 > threshold {
                        haps.push(active_haps[j]);
                        probs.push(p);
                        probs_p1.push(p1);
                    }
                }
                offsets.push(haps.len() as u32);
            }

            return Self {
                targ_hap,
                n_targ_markers,
                offsets,
                haps: StateHapIndices::U32(haps),
                values: StateProbValues::Exact { probs, probs_p1 },
            };
        }

        let est_cap = n_targ_markers * n_states.min(16);
        let mut probs_q16 = Vec::with_capacity(est_cap);
        let mut probs_p1_q16 = Vec::with_capacity(est_cap);
        let haps = if use_u16_haps {
            let mut haps_u16 = Vec::with_capacity(est_cap);
            for m in 0..n_targ_markers {
                states.advance_to_cluster(m, n_states);
                let active_haps = states.active_haps(n_states);
                let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
                let row_m = &state_probs[m * n_states..(m + 1) * n_states];
                let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
                select_compact_candidates(
                    row_m,
                    row_p1,
                    threshold,
                    max_state_probs,
                    candidates_scratch,
                );
                for &(j_u32, _) in candidates_scratch.iter() {
                    let j = j_u32 as usize;
                    haps_u16.push(active_haps[j] as u16);
                    probs_q16.push(encode_q16(row_m[j]));
                    probs_p1_q16.push(encode_q16(row_p1[j]));
                }
                offsets.push(haps_u16.len() as u32);
            }
            StateHapIndices::U16(haps_u16)
        } else {
            let mut haps_u32 = Vec::with_capacity(est_cap);
            for m in 0..n_targ_markers {
                states.advance_to_cluster(m, n_states);
                let active_haps = states.active_haps(n_states);
                let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
                let row_m = &state_probs[m * n_states..(m + 1) * n_states];
                let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
                select_compact_candidates(
                    row_m,
                    row_p1,
                    threshold,
                    max_state_probs,
                    candidates_scratch,
                );
                for &(j_u32, _) in candidates_scratch.iter() {
                    let j = j_u32 as usize;
                    haps_u32.push(active_haps[j]);
                    probs_q16.push(encode_q16(row_m[j]));
                    probs_p1_q16.push(encode_q16(row_p1[j]));
                }
                offsets.push(haps_u32.len() as u32);
            }
            StateHapIndices::U32(haps_u32)
        };

        let mut out_haps = haps;
        out_haps.shrink_if_excess();
        if probs_q16.capacity() > probs_q16.len().saturating_mul(2) {
            probs_q16.shrink_to_fit();
        }
        if probs_p1_q16.capacity() > probs_p1_q16.len().saturating_mul(2) {
            probs_p1_q16.shrink_to_fit();
        }

        Self {
            targ_hap,
            n_targ_markers,
            offsets,
            haps: out_haps,
            values: StateProbValues::CompactQ16 {
                probs_q16,
                probs_p1_q16,
            },
        }
    }

    /// Builds `!exact` `CsrStateProbs` from preselected `(j_slot, q_m, q_p1)` candidates and per-cluster
    /// `(start, count)` spans by resolving `j_slot -> ref_hap` once via `ImpStates`'s forward cursor.
    #[allow(clippy::too_many_arguments)]
    pub fn from_imp_states_and_preselected(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        n_ref_haps: usize,
        states: &mut ImpStates,
        cluster_spans: &[(u32, u32)],
        cand_q16: &[(u32, u16, u16)],
    ) -> Self {
        assert!(n_targ_markers > 0, "n_targ_markers must be positive");
        assert!(n_states > 0, "n_states must be positive");
        assert_eq!(cluster_spans.len(), n_targ_markers);

        let use_u16_haps = n_ref_haps <= (u16::MAX as usize) + 1;
        states.reset_segment_cursor(n_states);

        let est_cap = cand_q16.len();
        let mut offsets = Vec::with_capacity(n_targ_markers + 1);
        offsets.push(0);
        let mut probs_q16 = Vec::with_capacity(est_cap);
        let mut probs_p1_q16 = Vec::with_capacity(est_cap);

        let haps = if use_u16_haps {
            let mut haps_u16 = Vec::with_capacity(est_cap);
            for (m, &(start, cnt)) in cluster_spans.iter().enumerate() {
                states.advance_to_cluster(m, n_states);
                let active_haps = states.active_haps(n_states);
                for &(j_u32, qm, qp1) in &cand_q16[start as usize..(start + cnt) as usize] {
                    haps_u16.push(active_haps[j_u32 as usize] as u16);
                    probs_q16.push(qm);
                    probs_p1_q16.push(qp1);
                }
                offsets.push(haps_u16.len() as u32);
            }
            StateHapIndices::U16(haps_u16)
        } else {
            let mut haps_u32 = Vec::with_capacity(est_cap);
            for (m, &(start, cnt)) in cluster_spans.iter().enumerate() {
                states.advance_to_cluster(m, n_states);
                let active_haps = states.active_haps(n_states);
                for &(j_u32, qm, qp1) in &cand_q16[start as usize..(start + cnt) as usize] {
                    haps_u32.push(active_haps[j_u32 as usize]);
                    probs_q16.push(qm);
                    probs_p1_q16.push(qp1);
                }
                offsets.push(haps_u32.len() as u32);
            }
            StateHapIndices::U32(haps_u32)
        };

        let mut out_haps = haps;
        out_haps.shrink_if_excess();
        if probs_q16.capacity() > probs_q16.len().saturating_mul(2) {
            probs_q16.shrink_to_fit();
        }
        if probs_p1_q16.capacity() > probs_p1_q16.len().saturating_mul(2) {
            probs_p1_q16.shrink_to_fit();
        }

        Self {
            targ_hap,
            n_targ_markers,
            offsets,
            haps: out_haps,
            values: StateProbValues::CompactQ16 {
                probs_q16,
                probs_p1_q16,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_compact(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        use_u16_haps: bool,
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
        candidates_scratch: &mut Vec<(u32, f32)>,
        mut hap_at: impl FnMut(usize, usize) -> u32,
        mut on_cluster: impl FnMut(usize),
    ) -> Self {
        let threshold = Self::threshold(n_states);
        let n_targ_markers_m1 = n_targ_markers - 1;

        let mut offsets = Vec::with_capacity(n_targ_markers + 1);
        offsets.push(0);

        if exact {
            let est_cap = n_targ_markers * n_states.min(16);
            let mut haps = Vec::with_capacity(est_cap);
            let mut probs = Vec::with_capacity(est_cap);
            let mut probs_p1 = Vec::with_capacity(est_cap);

            for m in 0..n_targ_markers {
                on_cluster(m);
                let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
                let row_m = &state_probs[m * n_states..(m + 1) * n_states];
                let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
                for j in 0..n_states {
                    let p = row_m[j];
                    let p1 = row_p1[j];
                    if p > threshold || p1 > threshold {
                        haps.push(hap_at(m, j));
                        probs.push(p);
                        probs_p1.push(p1);
                    }
                }
                offsets.push(haps.len() as u32);
            }

            return Self {
                targ_hap,
                n_targ_markers,
                offsets,
                haps: StateHapIndices::U32(haps),
                values: StateProbValues::Exact { probs, probs_p1 },
            };
        }

        let est_cap = n_targ_markers * n_states.min(16);
        let mut haps = if use_u16_haps {
            StateHapIndices::U16(Vec::with_capacity(est_cap))
        } else {
            StateHapIndices::U32(Vec::with_capacity(est_cap))
        };
        let mut probs_q16 = Vec::with_capacity(est_cap);
        let mut probs_p1_q16 = Vec::with_capacity(est_cap);

        for m in 0..n_targ_markers {
            on_cluster(m);
            let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
            let row_m = &state_probs[m * n_states..(m + 1) * n_states];
            let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];

            select_compact_candidates(
                row_m,
                row_p1,
                threshold,
                max_state_probs,
                candidates_scratch,
            );

            for &(j_u32, _) in candidates_scratch.iter() {
                let j = j_u32 as usize;
                haps.push_u32(hap_at(m, j));
                probs_q16.push(encode_q16(row_m[j]));
                probs_p1_q16.push(encode_q16(row_p1[j]));
            }
            offsets.push(haps.len() as u32);
        }

        haps.shrink_if_excess();
        if probs_q16.capacity() > probs_q16.len().saturating_mul(2) {
            probs_q16.shrink_to_fit();
        }
        if probs_p1_q16.capacity() > probs_p1_q16.len().saturating_mul(2) {
            probs_p1_q16.shrink_to_fit();
        }

        Self {
            targ_hap,
            n_targ_markers,
            offsets,
            haps,
            values: StateProbValues::CompactQ16 {
                probs_q16,
                probs_p1_q16,
            },
        }
    }

    #[inline]
    pub fn is_exact(&self) -> bool {
        matches!(self.values, StateProbValues::Exact { .. })
    }

    #[inline]
    pub fn targ_hap(&self) -> usize {
        self.targ_hap
    }

    #[inline]
    pub fn n_targ_markers(&self) -> usize {
        self.n_targ_markers
    }

    #[inline]
    pub fn n_states(&self, targ_marker: usize) -> usize {
        (self.offsets[targ_marker + 1] - self.offsets[targ_marker]) as usize
    }

    #[inline]
    pub fn ref_hap(&self, targ_marker: usize, index: usize) -> u32 {
        let base = self.offsets[targ_marker] as usize;
        self.haps.get(base + index)
    }

    #[inline]
    pub fn probs(&self, targ_marker: usize, index: usize) -> f32 {
        let idx = self.offsets[targ_marker] as usize + index;
        match &self.values {
            StateProbValues::Exact { probs, .. } => probs[idx],
            StateProbValues::CompactQ16 { probs_q16, .. } => decode_q16(probs_q16[idx]),
        }
    }

    #[inline]
    pub fn probs_p1(&self, targ_marker: usize, index: usize) -> f32 {
        let idx = self.offsets[targ_marker] as usize + index;
        match &self.values {
            StateProbValues::Exact { probs_p1, .. } => probs_p1[idx],
            StateProbValues::CompactQ16 { probs_p1_q16, .. } => decode_q16(probs_p1_q16[idx]),
        }
    }

    /// Returns borrowed retained reference haplotype indices for `targ_marker`.
    #[inline]
    pub fn cluster_haps(&self, targ_marker: usize) -> ClusterHapSlice<'_> {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        match &self.haps {
            StateHapIndices::U16(v) => ClusterHapSlice::U16(&v[s..e]),
            StateHapIndices::U32(v) => ClusterHapSlice::U32(&v[s..e]),
        }
    }

    /// Returns borrowed `(ref_haps, probs, probs_p1)` slice views for `targ_marker`.
    #[inline]
    pub fn cluster_slice(
        &self,
        targ_marker: usize,
    ) -> (ClusterHapSlice<'_>, ClusterProbSlice<'_>, ClusterProbSlice<'_>) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        let haps = self.cluster_haps(targ_marker);
        match &self.values {
            StateProbValues::Exact { probs, probs_p1 } => (
                haps,
                ClusterProbSlice::Exact(&probs[s..e]),
                ClusterProbSlice::Exact(&probs_p1[s..e]),
            ),
            StateProbValues::CompactQ16 {
                probs_q16,
                probs_p1_q16,
            } => (
                haps,
                ClusterProbSlice::CompactQ16(&probs_q16[s..e]),
                ClusterProbSlice::CompactQ16(&probs_p1_q16[s..e]),
            ),
        }
    }

    /// Iterates retained reference haplotype indices at `targ_marker` without per-state branching.
    #[inline]
    pub fn for_each_hap(&self, targ_marker: usize, mut f: impl FnMut(u32)) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        match &self.haps {
            StateHapIndices::U16(v) => {
                for &hap in &v[s..e] {
                    f(hap as u32);
                }
            }
            StateHapIndices::U32(v) => {
                for &hap in &v[s..e] {
                    f(hap);
                }
            }
        }
    }

    /// Iterates `(ref_hap, prob, prob_p1)` at `targ_marker` without per-state mode branching.
    #[inline]
    pub fn for_each_state(&self, targ_marker: usize, mut f: impl FnMut(u32, f32, f32)) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        match (&self.haps, &self.values) {
            (StateHapIndices::U32(haps), StateProbValues::Exact { probs, probs_p1 }) => {
                for ((&hap, &p), &p1) in haps[s..e]
                    .iter()
                    .zip(&probs[s..e])
                    .zip(&probs_p1[s..e])
                {
                    f(hap, p, p1);
                }
            }
            (StateHapIndices::U16(haps), StateProbValues::Exact { probs, probs_p1 }) => {
                for ((&hap, &p), &p1) in haps[s..e]
                    .iter()
                    .zip(&probs[s..e])
                    .zip(&probs_p1[s..e])
                {
                    f(hap as u32, p, p1);
                }
            }
            (
                StateHapIndices::U16(haps),
                StateProbValues::CompactQ16 {
                    probs_q16,
                    probs_p1_q16,
                },
            ) => {
                for ((&hap, &q), &q1) in haps[s..e]
                    .iter()
                    .zip(&probs_q16[s..e])
                    .zip(&probs_p1_q16[s..e])
                {
                    f(hap as u32, decode_q16(q), decode_q16(q1));
                }
            }
            (
                StateHapIndices::U32(haps),
                StateProbValues::CompactQ16 {
                    probs_q16,
                    probs_p1_q16,
                },
            ) => {
                for ((&hap, &q), &q1) in haps[s..e]
                    .iter()
                    .zip(&probs_q16[s..e])
                    .zip(&probs_p1_q16[s..e])
                {
                    f(hap, decode_q16(q), decode_q16(q1));
                }
            }
        }
    }
}

/// Interleaved AoS entry buffer for a cluster-major [`BucketBrick`].
#[derive(Debug, PartialEq)]
pub enum BrickEntries {
    U16Q16(Box<[[u16; 3]]>),
    U32Q16(Box<[(u32, u16, u16)]>),
    ExactF32(Box<[(u32, f32, f32)]>),
}

/// One `(64-cluster x hap_block_size)` cluster-major tile inside [`ClusterBucket`].
#[derive(Debug, PartialEq)]
pub struct BucketBrick {
    pub(crate) block_haps: usize,
    pub(crate) offsets: Box<[u32]>,
    pub(crate) entries: BrickEntries,
}

/// Self-contained cluster-major bucket of `<= 64` target clusters across all haplotypes.
pub struct ClusterBucket {
    pub(crate) active_start_cluster: usize,
    pub(crate) local_cluster_count: usize,
    pub(crate) bricks: Box<[BucketBrick]>,
    pub(crate) cluster_haps_cache: Box<[OnceLock<Box<[u32]>>]>,
}

impl ClusterBucket {
    #[inline]
    pub fn for_each_state(
        &self,
        targ_cluster: usize,
        hap: usize,
        hap_block_size: usize,
        mut f: impl FnMut(u32, f32, f32),
    ) {
        let local_c = targ_cluster - self.active_start_cluster;
        assert!(local_c < self.local_cluster_count);
        let b_idx = hap / hap_block_size;
        let lh = hap - b_idx * hap_block_size;
        let brick = &self.bricks[b_idx];
        let slot = local_c * brick.block_haps + lh;
        let s = brick.offsets[slot] as usize;
        let e = brick.offsets[slot + 1] as usize;
        match &brick.entries {
            BrickEntries::U16Q16(v) => {
                for &[h, q, q1] in &v[s..e] {
                    f(h as u32, decode_q16(q), decode_q16(q1));
                }
            }
            BrickEntries::U32Q16(v) => {
                for &(h, q, q1) in &v[s..e] {
                    f(h, decode_q16(q), decode_q16(q1));
                }
            }
            BrickEntries::ExactF32(v) => {
                for &(h, p, p1) in &v[s..e] {
                    f(h, p, p1);
                }
            }
        }
    }

    /// Computes or returns the deduplicated ascending reference haplotypes seen in `targ_cluster`.
    pub fn cached_cluster_haps(
        &self,
        targ_cluster: usize,
        n_ref_haps: usize,
        seen_words: &mut Vec<u64>,
    ) -> &[u32] {
        let local_c = targ_cluster - self.active_start_cluster;
        assert!(local_c < self.local_cluster_count);
        self.cluster_haps_cache[local_c].get_or_init(|| {
            let n_words = n_ref_haps.div_ceil(64);
            seen_words.clear();
            seen_words.resize(n_words, 0);
            for brick in &self.bricks {
                let base_slot = local_c * brick.block_haps;
                let s = brick.offsets[base_slot] as usize;
                let e = brick.offsets[base_slot + brick.block_haps] as usize;
                match &brick.entries {
                    BrickEntries::U16Q16(v) => {
                        for &[h, _, _] in &v[s..e] {
                            let hu = h as usize;
                            seen_words[hu >> 6] |= 1u64 << (hu & 63);
                        }
                    }
                    BrickEntries::U32Q16(v) => {
                        for &(h, _, _) in &v[s..e] {
                            let hu = h as usize;
                            seen_words[hu >> 6] |= 1u64 << (hu & 63);
                        }
                    }
                    BrickEntries::ExactF32(v) => {
                        for &(h, _, _) in &v[s..e] {
                            let hu = h as usize;
                            seen_words[hu >> 6] |= 1u64 << (hu & 63);
                        }
                    }
                }
            }
            let count: usize = seen_words.iter().map(|w| w.count_ones() as usize).sum();
            let mut out = Vec::with_capacity(count);
            for (w_idx, &word_val) in seen_words.iter().enumerate() {
                let mut w = word_val;
                let base = (w_idx << 6) as u32;
                while w != 0 {
                    let tz = w.trailing_zeros();
                    out.push(base + tz);
                    w &= w - 1;
                }
            }
            out.into_boxed_slice()
        })
    }
}

/// Borrowed or reference-counted view for a single target cluster during emission.
pub enum ClusterHandle<'a> {
    CsrSlice {
        slice: &'a [CsrStateProbs],
        targ_cluster: usize,
    },
    Bucket {
        bucket: Arc<ClusterBucket>,
        targ_cluster: usize,
        hap_block_size: usize,
    },
}

impl<'a> ClusterHandle<'a> {
    #[inline]
    pub fn for_each_state(&self, targ_hap: usize, f: impl FnMut(u32, f32, f32)) {
        match self {
            Self::CsrSlice {
                slice,
                targ_cluster,
            } => slice[targ_hap].for_each_state(*targ_cluster, f),
            Self::Bucket {
                bucket,
                targ_cluster,
                hap_block_size,
            } => bucket.for_each_state(*targ_cluster, targ_hap, *hap_block_size, f),
        }
    }

    #[inline]
    pub fn for_each_hap_in_cluster(&self, mut f: impl FnMut(u32)) {
        match self {
            Self::CsrSlice {
                slice,
                targ_cluster,
            } => {
                for sp in *slice {
                    sp.for_each_hap(*targ_cluster, &mut f);
                }
            }
            Self::Bucket {
                bucket,
                targ_cluster,
                ..
            } => {
                let local_c = *targ_cluster - bucket.active_start_cluster;
                assert!(local_c < bucket.local_cluster_count);
                for brick in &bucket.bricks {
                    let base_slot = local_c * brick.block_haps;
                    let s = brick.offsets[base_slot] as usize;
                    let e = brick.offsets[base_slot + brick.block_haps] as usize;
                    match &brick.entries {
                        BrickEntries::U16Q16(v) => {
                            for &[h, _, _] in &v[s..e] {
                                f(h as u32);
                            }
                        }
                        BrickEntries::U32Q16(v) => {
                            for &(h, _, _) in &v[s..e] {
                                f(h);
                            }
                        }
                        BrickEntries::ExactF32(v) => {
                            for &(h, _, _) in &v[s..e] {
                                f(h);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Populates `seen_words` and sorted ascending `out_i2hap` for the cluster.
    /// Uses `ClusterBucket::cached_cluster_haps` to avoid re-scanning split-cluster tasks.
    pub fn collect_unique_haps(
        &self,
        n_ref_haps: usize,
        seen_words: &mut Vec<u64>,
        out_i2hap: &mut Vec<u32>,
    ) {
        out_i2hap.clear();
        match self {
            Self::CsrSlice {
                slice,
                targ_cluster,
            } => {
                let n_words = n_ref_haps.div_ceil(64);
                seen_words.clear();
                seen_words.resize(n_words, 0);
                for sp in *slice {
                    sp.for_each_hap(*targ_cluster, |hap| {
                        let h = hap as usize;
                        seen_words[h >> 6] |= 1u64 << (h & 63);
                    });
                }
                for (w_idx, &word_val) in seen_words.iter().enumerate() {
                    let mut w = word_val;
                    let base = (w_idx << 6) as u32;
                    while w != 0 {
                        let tz = w.trailing_zeros();
                        out_i2hap.push(base + tz);
                        w &= w - 1;
                    }
                }
            }
            Self::Bucket {
                bucket,
                targ_cluster,
                ..
            } => {
                let cached = bucket.cached_cluster_haps(*targ_cluster, n_ref_haps, seen_words);
                out_i2hap.extend_from_slice(cached);
            }
        }
    }
}

/// Cluster-major, progressively releasable window state probabilities partitioned into 64-cluster
/// [`ClusterBucket`]s over `[active_clusters.start .. active_clusters.end)`.
pub struct WindowStateProbs {
    n_targ_haps: usize,
    n_clusters: usize,
    active_clusters: Range<usize>,
    hap_block_size: usize,
    buckets: Vec<Mutex<Option<Arc<ClusterBucket>>>>,
    bucket_task_refs: Vec<AtomicUsize>,
    refcounts_armed: AtomicBool,
}

/// Thread-local reusable staging buffer for populating a [`WindowStateProbs`] haplotype block.
pub struct BlockStateStaging {
    counts: Vec<u32>,
    u16_tmp: Vec<[u16; 3]>,
    u32_tmp: Vec<(u32, u16, u16)>,
    f32_tmp: Vec<(u32, f32, f32)>,
    hap_cursors: Vec<u32>,
}

impl BlockStateStaging {
    pub fn new() -> Self {
        Self {
            counts: Vec::new(),
            u16_tmp: Vec::new(),
            u32_tmp: Vec::new(),
            f32_tmp: Vec::new(),
            hap_cursors: Vec::new(),
        }
    }

    pub fn prepare_block(&mut self, active_len: usize, block_haps: usize) {
        self.counts.clear();
        self.counts.resize(active_len * block_haps, 0);
        self.u16_tmp.clear();
        self.u32_tmp.clear();
        self.f32_tmp.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_hap_active(
        &mut self,
        lh: usize,
        active_clusters: Range<usize>,
        n_states: usize,
        n_ref_haps: usize,
        states: &mut ImpStates,
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
        candidates_scratch: &mut Vec<(u32, f32)>,
    ) {
        let total_clusters = state_probs.len() / n_states;
        self.compact_hap_subwindow(
            lh,
            0..total_clusters,
            active_clusters,
            total_clusters,
            n_states,
            n_ref_haps,
            states,
            state_probs,
            exact,
            max_state_probs,
            candidates_scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_hap_preselected(
        &mut self,
        lh: usize,
        active_clusters: Range<usize>,
        n_states: usize,
        n_ref_haps: usize,
        states: &mut ImpStates,
        cluster_spans: &[(u32, u32)],
        cand_q16: &[(u32, u16, u16)],
    ) {
        let active_start = active_clusters.start;
        let active_end = active_clusters.end;
        let active_len = active_end.saturating_sub(active_start);
        if active_len == 0 {
            return;
        }
        debug_assert_eq!(cluster_spans.len(), active_len);
        let use_u16_haps = n_ref_haps <= (u16::MAX as usize) + 1;

        states.reset_segment_cursor(n_states);
        for m in 0..active_start {
            states.advance_to_cluster(m, n_states);
        }

        for lc in 0..active_len {
            let m = active_start + lc;
            states.advance_to_cluster(m, n_states);
            let active_haps = states.active_haps(n_states);
            let (start, cnt) = cluster_spans[lc];
            self.counts[lh * active_len + lc] = cnt;
            let slice = &cand_q16[start as usize..(start + cnt) as usize];
            if use_u16_haps {
                self.u16_tmp.reserve(slice.len());
                for &(j_u32, qm, qp1) in slice {
                    self.u16_tmp
                        .push([active_haps[j_u32 as usize] as u16, qm, qp1]);
                }
            } else {
                self.u32_tmp.reserve(slice.len());
                for &(j_u32, qm, qp1) in slice {
                    self.u32_tmp.push((active_haps[j_u32 as usize], qm, qp1));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact_hap_subwindow(
        &mut self,
        lh: usize,
        hmm_range: Range<usize>,
        active_clusters: Range<usize>,
        total_clusters: usize,
        n_states: usize,
        n_ref_haps: usize,
        states: &mut ImpStates,
        state_probs: &[f32],
        exact: bool,
        max_state_probs: Option<usize>,
        candidates_scratch: &mut Vec<(u32, f32)>,
    ) {
        let active_start = active_clusters.start;
        let active_end = active_clusters.end;
        let active_len = active_end.saturating_sub(active_start);
        if active_len == 0 {
            return;
        }
        assert!(
            hmm_range.start <= active_start && active_end <= hmm_range.end,
            "active_clusters {active_clusters:?} outside hmm_range {hmm_range:?}"
        );
        assert!(
            active_end == total_clusters || hmm_range.end > active_end,
            "hmm_range {hmm_range:?} must include right-flank cluster {active_end} (< {total_clusters})"
        );
        let hmm_len = hmm_range.len();
        debug_assert_eq!(state_probs.len(), hmm_len * n_states);
        let hmm_m1 = hmm_len - 1;
        let threshold = CsrStateProbs::threshold(n_states);
        let use_u16_haps = !exact && n_ref_haps <= (u16::MAX as usize) + 1;

        states.reset_segment_cursor(n_states);
        for m in 0..active_start {
            states.advance_to_cluster(m, n_states);
        }

        for m in active_start..active_end {
            states.advance_to_cluster(m, n_states);
            let active_haps = states.active_haps(n_states);
            let local_m = m - hmm_range.start;
            let local_p1 = if local_m < hmm_m1 { local_m + 1 } else { local_m };
            let row_m = &state_probs[local_m * n_states..(local_m + 1) * n_states];
            let row_p1 = &state_probs[local_p1 * n_states..(local_p1 + 1) * n_states];
            let lc_abs = m - active_start;
            let count_slot = &mut self.counts[lh * active_len + lc_abs];

            if exact {
                let before = self.f32_tmp.len();
                for j in 0..n_states {
                    let p = row_m[j];
                    let p1 = row_p1[j];
                    if p > threshold || p1 > threshold {
                        self.f32_tmp.push((active_haps[j], p, p1));
                    }
                }
                *count_slot = (self.f32_tmp.len() - before) as u32;
            } else {
                select_compact_candidates(
                    row_m,
                    row_p1,
                    threshold,
                    max_state_probs,
                    candidates_scratch,
                );
                *count_slot = candidates_scratch.len() as u32;
                if use_u16_haps {
                    for &(j_u32, _) in candidates_scratch.iter() {
                        let j = j_u32 as usize;
                        self.u16_tmp.push([
                            active_haps[j] as u16,
                            encode_q16(row_m[j]),
                            encode_q16(row_p1[j]),
                        ]);
                    }
                } else {
                    for &(j_u32, _) in candidates_scratch.iter() {
                        let j = j_u32 as usize;
                        self.u32_tmp.push((
                            active_haps[j],
                            encode_q16(row_m[j]),
                            encode_q16(row_p1[j]),
                        ));
                    }
                }
            }
        }
    }

    pub fn into_bucket_bricks(
        &mut self,
        block_haps: usize,
        active_len: usize,
        n_ref_haps: usize,
        exact: bool,
    ) -> Vec<BucketBrick> {
        let n_buckets = active_len.div_ceil(WINDOW_BUCKET_CLUSTERS);
        if n_buckets == 0 {
            return Vec::new();
        }
        let use_u16_haps = !exact && n_ref_haps <= (u16::MAX as usize) + 1;

        self.hap_cursors.clear();
        let mut running = 0u32;
        for lh in 0..block_haps {
            self.hap_cursors.push(running);
            let row = &self.counts[lh * active_len..(lh + 1) * active_len];
            let sum_h: u32 = row.iter().copied().sum();
            running += sum_h;
        }

        let mut bricks = Vec::with_capacity(n_buckets);
        for b in 0..n_buckets {
            let c0 = b * WINDOW_BUCKET_CLUSTERS;
            let c1 = (c0 + WINDOW_BUCKET_CLUSTERS).min(active_len);
            let lc_cnt = c1 - c0;

            let mut total_entries = 0usize;
            let mut offsets = Vec::with_capacity(lc_cnt * block_haps + 1);
            for lc in c0..c1 {
                for lh in 0..block_haps {
                    offsets.push(total_entries as u32);
                    total_entries += self.counts[lh * active_len + lc] as usize;
                }
            }
            offsets.push(total_entries as u32);

            let entries = if exact {
                let mut vec = Vec::with_capacity(total_entries);
                for lc in c0..c1 {
                    for lh in 0..block_haps {
                        let cnt = self.counts[lh * active_len + lc] as usize;
                        let start = self.hap_cursors[lh] as usize;
                        vec.extend_from_slice(&self.f32_tmp[start..start + cnt]);
                        self.hap_cursors[lh] += cnt as u32;
                    }
                }
                BrickEntries::ExactF32(vec.into_boxed_slice())
            } else if use_u16_haps {
                let mut vec = Vec::with_capacity(total_entries);
                for lc in c0..c1 {
                    for lh in 0..block_haps {
                        let cnt = self.counts[lh * active_len + lc] as usize;
                        let start = self.hap_cursors[lh] as usize;
                        vec.extend_from_slice(&self.u16_tmp[start..start + cnt]);
                        self.hap_cursors[lh] += cnt as u32;
                    }
                }
                BrickEntries::U16Q16(vec.into_boxed_slice())
            } else {
                let mut vec = Vec::with_capacity(total_entries);
                for lc in c0..c1 {
                    for lh in 0..block_haps {
                        let cnt = self.counts[lh * active_len + lc] as usize;
                        let start = self.hap_cursors[lh] as usize;
                        vec.extend_from_slice(&self.u32_tmp[start..start + cnt]);
                        self.hap_cursors[lh] += cnt as u32;
                    }
                }
                BrickEntries::U32Q16(vec.into_boxed_slice())
            };

            bricks.push(BucketBrick {
                block_haps,
                offsets: offsets.into_boxed_slice(),
                entries,
            });
        }
        bricks
    }
}

impl Default for BlockStateStaging {
    fn default() -> Self {
        Self::new()
    }
}

impl WindowStateProbs {
    /// Assembles cluster-major [`ClusterBucket`]s from `[block][bucket]` bricks.
    pub fn from_block_bricks(
        n_targ_haps: usize,
        n_clusters: usize,
        active_clusters: Range<usize>,
        hap_block_size: usize,
        mut block_bricks: Vec<Vec<BucketBrick>>,
    ) -> Self {
        let active_start = active_clusters.start;
        let active_len = active_clusters.end.saturating_sub(active_start);
        let n_buckets = active_len.div_ceil(WINDOW_BUCKET_CLUSTERS);
        let n_blocks = block_bricks.len();

        let mut bucket_brick_vecs: Vec<Vec<BucketBrick>> = (0..n_buckets)
            .map(|_| Vec::with_capacity(n_blocks))
            .collect();
        for mut block in block_bricks.drain(..) {
            for (b, brick) in block.drain(..).enumerate() {
                bucket_brick_vecs[b].push(brick);
            }
        }

        let mut buckets = Vec::with_capacity(n_buckets);
        let mut bucket_task_refs = Vec::with_capacity(n_buckets);
        for (b, bricks_vec) in bucket_brick_vecs.into_iter().enumerate() {
            let b_start = active_start + b * WINDOW_BUCKET_CLUSTERS;
            let b_end = (b_start + WINDOW_BUCKET_CLUSTERS).min(active_clusters.end);
            let lc_cnt = b_end - b_start;
            let caches: Vec<OnceLock<Box<[u32]>>> = (0..lc_cnt).map(|_| OnceLock::new()).collect();
            let bucket = Arc::new(ClusterBucket {
                active_start_cluster: b_start,
                local_cluster_count: lc_cnt,
                bricks: bricks_vec.into_boxed_slice(),
                cluster_haps_cache: caches.into_boxed_slice(),
            });
            buckets.push(Mutex::new(Some(bucket)));
            bucket_task_refs.push(AtomicUsize::new(0));
        }

        Self {
            n_targ_haps,
            n_clusters,
            active_clusters,
            hap_block_size,
            buckets,
            bucket_task_refs,
            refcounts_armed: AtomicBool::new(false),
        }
    }

    #[inline]
    pub fn active_clusters(&self) -> Range<usize> {
        self.active_clusters.clone()
    }

    /// Returns the number of [`ClusterBucket`]s currently retained in memory.
    pub fn live_buckets(&self) -> usize {
        self.buckets
            .iter()
            .filter(|m| m.lock().unwrap_or_else(|e| e.into_inner()).is_some())
            .count()
    }
}

/// Abstract read & lifecycle interface over haplotype-major `[CsrStateProbs]` and cluster-major
/// [`WindowStateProbs`].
pub trait StateProbsAccess: Sync {
    fn n_targ_haps(&self) -> usize;

    fn acquire_cluster(&self, targ_cluster: usize) -> ClusterHandle<'_>;

    fn prepare_task_refcounts(&self, cluster_task_counts: &[usize]);

    fn complete_cluster_task(&self, targ_cluster: usize);
}

impl StateProbsAccess for [CsrStateProbs] {
    #[inline]
    fn n_targ_haps(&self) -> usize {
        self.len()
    }

    #[inline]
    fn acquire_cluster(&self, targ_cluster: usize) -> ClusterHandle<'_> {
        ClusterHandle::CsrSlice {
            slice: self,
            targ_cluster,
        }
    }

    #[inline]
    fn prepare_task_refcounts(&self, _cluster_task_counts: &[usize]) {}

    #[inline]
    fn complete_cluster_task(&self, _targ_cluster: usize) {}
}

impl StateProbsAccess for Vec<CsrStateProbs> {
    #[inline]
    fn n_targ_haps(&self) -> usize {
        self.len()
    }

    #[inline]
    fn acquire_cluster(&self, targ_cluster: usize) -> ClusterHandle<'_> {
        ClusterHandle::CsrSlice {
            slice: self.as_slice(),
            targ_cluster,
        }
    }

    #[inline]
    fn prepare_task_refcounts(&self, _cluster_task_counts: &[usize]) {}

    #[inline]
    fn complete_cluster_task(&self, _targ_cluster: usize) {}
}

impl StateProbsAccess for WindowStateProbs {
    #[inline]
    fn n_targ_haps(&self) -> usize {
        self.n_targ_haps
    }

    #[inline]
    fn acquire_cluster(&self, targ_cluster: usize) -> ClusterHandle<'_> {
        assert!(
            targ_cluster >= self.active_clusters.start && targ_cluster < self.active_clusters.end,
            "targ_cluster {} outside WindowStateProbs active range {:?}",
            targ_cluster,
            self.active_clusters
        );
        let b = (targ_cluster - self.active_clusters.start) / WINDOW_BUCKET_CLUSTERS;
        let bucket = {
            let g = self.buckets[b].lock().unwrap_or_else(|e| e.into_inner());
            Arc::clone(
                g.as_ref()
                    .expect("ClusterBucket must still be live when acquired"),
            )
        };
        ClusterHandle::Bucket {
            bucket,
            targ_cluster,
            hap_block_size: self.hap_block_size,
        }
    }

    fn prepare_task_refcounts(&self, cluster_task_counts: &[usize]) {
        if self.buckets.is_empty() {
            return;
        }
        let n_c = cluster_task_counts.len().min(self.n_clusters);
        for (b, slot) in self.buckets.iter().enumerate() {
            let c0 = self.active_clusters.start + b * WINDOW_BUCKET_CLUSTERS;
            let c1 = (c0 + WINDOW_BUCKET_CLUSTERS)
                .min(self.active_clusters.end)
                .min(n_c);
            let sum: usize = if c0 < c1 {
                cluster_task_counts[c0..c1].iter().sum()
            } else {
                0
            };
            self.bucket_task_refs[b].store(sum, Ordering::Release);
            if sum == 0 {
                let dropped = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
                drop(dropped);
            }
        }
        self.refcounts_armed.store(true, Ordering::Release);
    }

    #[inline]
    fn complete_cluster_task(&self, targ_cluster: usize) {
        if !self.refcounts_armed.load(Ordering::Acquire) {
            return;
        }
        if targ_cluster < self.active_clusters.start || targ_cluster >= self.active_clusters.end {
            return;
        }
        let b = (targ_cluster - self.active_clusters.start) / WINDOW_BUCKET_CLUSTERS;
        if self.bucket_task_refs[b].fetch_sub(1, Ordering::AcqRel) == 1 {
            let dropped = self.buckets[b]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            drop(dropped);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imp_states_and_baum_uses_u16_under_65536_and_u32_above() {
        let n_clusters = 4usize;
        let n_states = 20usize;
        let mut states = ImpStates::new(n_states);
        let haps_row: Vec<u32> = (0..n_states as u32).map(|j| 100 + j).collect();
        let mut flat_haps = Vec::with_capacity(n_clusters * n_states);
        let mut probs = vec![0.0_f32; n_clusters * n_states];

        // Populate ImpStates segments manually via test-accessible fields inside crate.
        for j in 0..n_states {
            states.comp_hap_hap[j].clear();
            states.comp_hap_end[j].clear();
            states.comp_hap_hap[j].push(haps_row[j]);
            if j % 2 == 0 {
                states.comp_hap_end[j].push(2);
                states.comp_hap_hap[j].push(500 + j as u32);
                states.comp_hap_end[j].push(n_clusters);
            } else {
                states.comp_hap_end[j].push(n_clusters);
            }
        }
        for m in 0..n_clusters {
            for j in 0..n_states {
                let h = if j % 2 == 0 && m >= 2 {
                    500 + j as u32
                } else {
                    haps_row[j]
                };
                flat_haps.push(h);
                probs[m * n_states + j] = if j < 4 { 0.24 } else { 0.002 };
            }
        }

        let mut scratch = Vec::new();
        let csr_u16 = CsrStateProbs::from_imp_states_and_baum(
            1,
            n_clusters,
            n_states,
            65_536,
            &mut states,
            &probs,
            false,
            None,
            &mut scratch,
        );
        assert!(matches!(csr_u16.haps, StateHapIndices::U16(_)));

        let csr_u32 = CsrStateProbs::from_imp_states_and_baum(
            1,
            n_clusters,
            n_states,
            65_537,
            &mut states,
            &probs,
            false,
            None,
            &mut scratch,
        );
        assert!(matches!(csr_u32.haps, StateHapIndices::U32(_)));

        let csr_ref = CsrStateProbs::from_baum_buffers_mode(
            1, n_clusters, n_states, &flat_haps, &probs, false,
        );
        assert_eq!(csr_u16.offsets, csr_ref.offsets);
        assert_eq!(csr_u32, csr_ref);
        for m in 0..n_clusters {
            assert_eq!(csr_u16.cluster_haps(m).to_vec(), csr_ref.cluster_haps(m).to_vec());
            for i in 0..csr_ref.n_states(m) {
                assert_eq!(csr_u16.ref_hap(m, i), csr_ref.ref_hap(m, i));
                assert!((csr_u16.probs(m, i) - csr_ref.probs(m, i)).abs() < 1e-7);
                assert!((csr_u16.probs_p1(m, i) - csr_ref.probs_p1(m, i)).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn default_compact_q16_is_uncapped_while_opt_in_cap_truncates() {
        // 250 tied haplotypes with p = 1/250 = 0.004 (< 0.005, > 0.9999/250 = 0.0039996)
        let n_states = 250usize;
        let haps: Vec<u32> = (0..n_states as u32).collect();
        let probs = vec![0.004_f32; n_states];

        let mut scratch = Vec::new();
        let uncapped = CsrStateProbs::from_baum_buffers_with_scratch(
            0,
            1,
            n_states,
            &haps,
            &probs,
            false,
            None,
            &mut scratch,
        );
        assert!(!uncapped.is_exact());
        assert_eq!(uncapped.n_states(0), n_states);
        for i in 0..n_states {
            assert!((uncapped.probs(0, i) - 0.004).abs() < 1e-4);
        }

        let capped = CsrStateProbs::from_baum_buffers_capped(
            0,
            1,
            n_states,
            &haps,
            &probs,
            false,
            Some(64),
        );
        assert_eq!(capped.n_states(0), 64);
    }

    #[test]
    fn collect_simd_above_matches_portable_across_tail_lengths() {
        let cut = 0.005_f32;
        for &len in &[0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65] {
            let row_m: Vec<f32> = (0..len)
                .map(|j| match j % 5 {
                    0 => 0.006 + (j as f32) * 1e-4,
                    1 => 0.005, // exact equality should NOT be > cut
                    2 => 0.001,
                    3 => 0.02,
                    _ => 0.0,
                })
                .collect();
            let row_p1: Vec<f32> = (0..len)
                .map(|j| match j % 7 {
                    0 => 0.004,
                    2 => 0.009 + (j as f32) * 1e-4,
                    4 => 0.005,
                    _ => 0.002,
                })
                .collect();

            let mut got = Vec::new();
            let mut want = Vec::new();
            collect_simd_above(&row_m, &row_p1, cut, &mut got);
            collect_simd_above_wide(&row_m, &row_p1, cut, &mut want);
            assert_eq!(got, want, "mismatch at len={len}");
        }
    }
}

