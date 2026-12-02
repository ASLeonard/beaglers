//! CSR-flattened HMM state probabilities for a single target haplotype,
//! replacing Java's ragged `BasicStateProbs` (`beagle5/imp/StateProbs{,Factory}.java`).

const PRIMARY_COMPACT_THRESHOLD: f32 = 0.005;
const PRIMARY_COMPACT_CAP: usize = 64;
const FALLBACK_COMPACT_CAP: usize = 32;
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
/// (with `threshold = min(0.005, 0.9999 / n_states)`) in `f32`.
/// In default compact mode (`!exact`), retains at most `64` states passing `0.005` (with a bounded
/// `32`-state fallback using `threshold(n_states)` / argmax only when `0` states pass `0.005`) and
/// stores `u16`-quantized probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrStateProbs {
    pub targ_hap: usize,
    pub n_targ_markers: usize,
    /// Cluster boundary offsets into `haps` and `values` (`len == n_targ_markers + 1`).
    pub offsets: Vec<u32>,
    /// Retained reference haplotype indices per cluster.
    pub haps: Vec<u32>,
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
            &mut scratch,
        )
    }

    /// Compacts rectangular `(n_targ_markers * n_states)` Baum forward/posterior buffers
    /// in either exact (`exact = true`) or compact bounded `u16` (`exact = false`) mode.
    pub fn from_baum_buffers_mode(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
        exact: bool,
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
            &mut scratch,
        )
    }

    /// Compacts Baum buffers using a caller-owned reusable `candidates_scratch` buffer.
    pub fn from_baum_buffers_with_scratch(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
        exact: bool,
        candidates_scratch: &mut Vec<(u32, f32)>,
    ) -> Self {
        assert!(n_targ_markers > 0, "n_targ_markers must be positive");
        assert!(n_states > 0, "n_states must be positive");
        assert_eq!(hap_indices.len(), n_targ_markers * n_states);
        assert_eq!(state_probs.len(), n_targ_markers * n_states);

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
                let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
                let row_m = &state_probs[m * n_states..(m + 1) * n_states];
                let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
                let haps_m = &hap_indices[m * n_states..(m + 1) * n_states];
                for j in 0..n_states {
                    let p = row_m[j];
                    let p1 = row_p1[j];
                    if p > threshold || p1 > threshold {
                        haps.push(haps_m[j]);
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
                haps,
                values: StateProbValues::Exact { probs, probs_p1 },
            };
        }

        let est_cap = n_targ_markers * n_states.min(8);
        let mut haps = Vec::with_capacity(est_cap);
        let mut probs_q16 = Vec::with_capacity(est_cap);
        let mut probs_p1_q16 = Vec::with_capacity(est_cap);

        for m in 0..n_targ_markers {
            let m_p1 = if m < n_targ_markers_m1 { m + 1 } else { m };
            let row_m = &state_probs[m * n_states..(m + 1) * n_states];
            let row_p1 = &state_probs[m_p1 * n_states..(m_p1 + 1) * n_states];
            let haps_m = &hap_indices[m * n_states..(m + 1) * n_states];

            candidates_scratch.clear();
            for j in 0..n_states {
                let p = row_m[j];
                let p1 = row_p1[j];
                if p > PRIMARY_COMPACT_THRESHOLD || p1 > PRIMARY_COMPACT_THRESHOLD {
                    candidates_scratch.push((j as u32, p.max(p1)));
                }
            }

            if !candidates_scratch.is_empty() {
                select_top_k_slots(candidates_scratch, PRIMARY_COMPACT_CAP);
            } else {
                for j in 0..n_states {
                    let p = row_m[j];
                    let p1 = row_p1[j];
                    if p > threshold || p1 > threshold {
                        candidates_scratch.push((j as u32, p.max(p1)));
                    }
                }
                if candidates_scratch.is_empty() {
                    let mut best_j = 0usize;
                    let mut best_score = row_m[0].max(row_p1[0]);
                    for j in 1..n_states {
                        let s = row_m[j].max(row_p1[j]);
                        if s > best_score {
                            best_score = s;
                            best_j = j;
                        }
                    }
                    candidates_scratch.push((best_j as u32, best_score));
                } else {
                    select_top_k_slots(candidates_scratch, FALLBACK_COMPACT_CAP);
                }
            }

            for &(j_u32, _) in candidates_scratch.iter() {
                let j = j_u32 as usize;
                haps.push(haps_m[j]);
                probs_q16.push(encode_q16(row_m[j]));
                probs_p1_q16.push(encode_q16(row_p1[j]));
            }
            offsets.push(haps.len() as u32);
        }

        if haps.capacity() > haps.len().saturating_mul(2) {
            haps.shrink_to_fit();
        }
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
        self.haps[base + index]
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
    pub fn cluster_haps(&self, targ_marker: usize) -> &[u32] {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        &self.haps[s..e]
    }

    /// Returns borrowed `(ref_haps, probs, probs_p1)` slice views for `targ_marker`.
    #[inline]
    pub fn cluster_slice(
        &self,
        targ_marker: usize,
    ) -> (&[u32], ClusterProbSlice<'_>, ClusterProbSlice<'_>) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        let haps = &self.haps[s..e];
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

    /// Iterates `(ref_hap, prob, prob_p1)` at `targ_marker` without per-state mode branching.
    #[inline]
    pub fn for_each_state(&self, targ_marker: usize, mut f: impl FnMut(u32, f32, f32)) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        let haps = &self.haps[s..e];
        match &self.values {
            StateProbValues::Exact { probs, probs_p1 } => {
                for ((&hap, &p), &p1) in haps.iter().zip(&probs[s..e]).zip(&probs_p1[s..e]) {
                    f(hap, p, p1);
                }
            }
            StateProbValues::CompactQ16 {
                probs_q16,
                probs_p1_q16,
            } => {
                for ((&hap, &q), &q1) in haps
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
