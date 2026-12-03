//! CSR-flattened HMM state probabilities for a single target haplotype,
//! replacing Java's ragged `BasicStateProbs` (`beagle5/imp/StateProbs{,Factory}.java`).

use crate::imp::imp_states::ImpStates;
use wide::f32x8;

const PRIMARY_COMPACT_THRESHOLD: f32 = 0.005;
const INV_65535: f32 = 1.0_f32 / 65535.0_f32;

#[inline(always)]
fn encode_q16(p: f32) -> u16 {
    (p.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[inline(always)]
fn decode_q16(q: u16) -> f32 {
    (q as f32) * INV_65535
}

#[inline]
fn select_top_k_slots(candidates: &mut Vec<(u32, f32)>, cap: usize) {
    if candidates.len() > cap {
        candidates.select_nth_unstable_by(cap - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(cap);
        candidates.sort_unstable_by_key(|c| c.0);
    }
}

#[inline]
fn collect_simd_above(
    row_m: &[f32],
    row_p1: &[f32],
    cut: f32,
    candidates: &mut Vec<(u32, f32)>,
) {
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

/// Vectorized `!exact` candidate selection for one cluster row pair `(row_m, row_p1)`.
fn select_compact_candidates(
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
}

