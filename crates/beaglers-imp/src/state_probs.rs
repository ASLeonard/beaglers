//! CSR-flattened HMM state probabilities for a single target haplotype,
//! replacing Java's ragged `BasicStateProbs` (`beagle5/imp/StateProbs{,Factory}.java`).

/// CSR-flattened posterior HMM state probabilities across target clusters
/// for a single target haplotype.
///
/// Only states where `prob[m][j] > threshold || prob[m + 1][j] > threshold`
/// (with `threshold = min(0.005, 0.9999 / n_states)`) are retained.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrStateProbs {
    pub targ_hap: usize,
    pub n_targ_markers: usize,
    /// Cluster boundary offsets into `haps`, `probs`, and `probs_p1` (`len == n_targ_markers + 1`).
    pub offsets: Vec<u32>,
    /// Retained reference haplotype indices per cluster.
    pub haps: Vec<u32>,
    /// Posterior state probabilities at cluster `m`.
    pub probs: Vec<f32>,
    /// Posterior state probabilities for the same state slot at cluster `m + 1` (or `m` at last cluster).
    pub probs_p1: Vec<f32>,
}

impl CsrStateProbs {
    /// Exact Beagle 5.5 state probability retention threshold (`StateProbsFactory.java:133`).
    #[inline]
    pub fn threshold(n_states: usize) -> f32 {
        (0.005_f32).min(0.9999_f32 / (n_states as f32))
    }

    /// Compacts rectangular `(n_targ_markers * n_states)` Baum forward/posterior buffers
    /// into CSR layout using `threshold(n_states)`.
    pub fn from_baum_buffers(
        targ_hap: usize,
        n_targ_markers: usize,
        n_states: usize,
        hap_indices: &[u32],
        state_probs: &[f32],
    ) -> Self {
        assert!(n_targ_markers > 0, "n_targ_markers must be positive");
        assert!(n_states > 0, "n_states must be positive");
        assert_eq!(hap_indices.len(), n_targ_markers * n_states);
        assert_eq!(state_probs.len(), n_targ_markers * n_states);

        let threshold = Self::threshold(n_states);
        let n_targ_markers_m1 = n_targ_markers - 1;

        let mut offsets = Vec::with_capacity(n_targ_markers + 1);
        offsets.push(0);
        // Estimate ~8-16 states retained per cluster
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

        Self {
            targ_hap,
            n_targ_markers,
            offsets,
            haps,
            probs,
            probs_p1,
        }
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
        let base = self.offsets[targ_marker] as usize;
        self.probs[base + index]
    }

    #[inline]
    pub fn probs_p1(&self, targ_marker: usize, index: usize) -> f32 {
        let base = self.offsets[targ_marker] as usize;
        self.probs_p1[base + index]
    }

    /// Returns borrowed `(ref_haps, probs, probs_p1)` slices for `targ_marker`.
    #[inline]
    pub fn cluster_slice(&self, targ_marker: usize) -> (&[u32], &[f32], &[f32]) {
        let s = self.offsets[targ_marker] as usize;
        let e = self.offsets[targ_marker + 1] as usize;
        (&self.haps[s..e], &self.probs[s..e], &self.probs_p1[s..e])
    }
}
