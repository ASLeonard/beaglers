//! Diploid 4-way haplotype phase updating and missing-allele imputation
//! (`beagle5/phase/PhaseBaum2.java`).

use crate::phase::hmm;
use crate::phase::phase_data::{ClustType, MarkerCluster, SamplePhase, SwapRate};
use crate::phase::phase_ibs::PbwtPhaseIbs;
use crate::phase::phase_states::BasicPhaseStates;
use crate::core::MarkerTable;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Reusable per-thread Li & Stephens diploid phase-updating HMM (`PhaseBaum2.java`).
pub struct PhaseBaum2<'a> {
    exact: bool,
    use_avx512: bool,
    burnin: bool,
    lr_threshold: f32,
    mask_trailing_hets: bool,
    markers: Arc<MarkerTable>,
    p_recomb: &'a [f32],
    p_mismatch: f32,
    em_probs: [f32; 2],

    plane_stride: usize,
    states: BasicPhaseStates<'a>,
    n_states: usize,
    mc: MarkerCluster,

    ref_alleles: Vec<u8>,
    mismatches_0_bits: Vec<u64>,
    mismatches_1_bits: Vec<u64>,
    mismatches_2_bits: Vec<u64>,
    chains_equal: Vec<bool>,

    fwd: [Vec<f32>; 3],
    bwd: [Vec<f32>; 3],
    fwd_sums: [f32; 3],
    bwd_scales: [f32; 3],
    bwd_shifts: [f32; 3],
    bwd12_equal_0: bool,
    fwd12_equal_0: bool,
    bwd_miss1: Vec<f32>,
    bwd_miss2: Vec<f32>,
    bwd_het1: Vec<f32>,
    bwd_het2: Vec<f32>,
    al_freq1: Vec<f32>,
    al_freq2: Vec<f32>,

    swap_haps: bool,
    n_swaps: usize,

    prof_sinks: Option<(&'a AtomicU64, &'a AtomicU64)>,
    prof_states_ns: u64,
    prof_baum_ns: u64,
}

impl<'a> PhaseBaum2<'a> {
    pub fn new(
        phase_ibs: &'a PbwtPhaseIbs,
        p_recomb: &'a [f32],
        p_mismatch: f32,
        lr_threshold: f32,
    ) -> Self {
        Self::new_inner(phase_ibs, p_recomb, p_mismatch, lr_threshold, None)
    }

    pub(crate) fn new_with_sinks(
        phase_ibs: &'a PbwtPhaseIbs,
        p_recomb: &'a [f32],
        p_mismatch: f32,
        lr_threshold: f32,
        states_ns: &'a AtomicU64,
        baum_ns: &'a AtomicU64,
    ) -> Self {
        Self::new_inner(
            phase_ibs,
            p_recomb,
            p_mismatch,
            lr_threshold,
            Some((states_ns, baum_ns)),
        )
    }

    fn new_inner(
        phase_ibs: &'a PbwtPhaseIbs,
        p_recomb: &'a [f32],
        p_mismatch: f32,
        lr_threshold: f32,
        prof_sinks: Option<(&'a AtomicU64, &'a AtomicU64)>,
    ) -> Self {
        let t0 = prof_sinks.map(|_| Instant::now());
        let fpd = phase_ibs.fpd();
        let burnin = phase_ibs.it() < fpd.config.burnin;
        let mask_trailing_hets = lr_threshold < 50.0f32;
        let markers = fpd.stage1_targ_gt.markers_arc().clone();
        let n_markers = markers.len();
        let max_states = fpd.config.phase_states;
        let plane_stride = max_states.div_ceil(64);
        let states = BasicPhaseStates::new(phase_ibs, max_states);
        let init_states_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);

        Self {
            exact: fpd.config.exact,
            use_avx512: hmm::has_avx512(),
            burnin,
            lr_threshold,
            mask_trailing_hets,
            markers,
            p_recomb,
            p_mismatch,
            em_probs: [1.0f32 - p_mismatch, p_mismatch],
            plane_stride,
            states,
            n_states: 0,
            mc: MarkerCluster::empty(),
            ref_alleles: Vec::new(),
            mismatches_0_bits: vec![0u64; n_markers * plane_stride],
            mismatches_1_bits: vec![0u64; n_markers * plane_stride],
            mismatches_2_bits: vec![0u64; n_markers * plane_stride],
            chains_equal: vec![false; n_markers],
            fwd: [
                vec![0.0f32; max_states],
                vec![0.0f32; max_states],
                vec![0.0f32; max_states],
            ],
            bwd: [
                vec![0.0f32; max_states],
                vec![0.0f32; max_states],
                vec![0.0f32; max_states],
            ],
            fwd_sums: [0.0f32; 3],
            bwd_scales: [1.0f32; 3],
            bwd_shifts: [0.0f32; 3],
            bwd12_equal_0: true,
            fwd12_equal_0: true,
            bwd_miss1: Vec::new(),
            bwd_miss2: Vec::new(),
            bwd_het1: Vec::new(),
            bwd_het2: Vec::new(),
            al_freq1: Vec::with_capacity(8),
            al_freq2: Vec::with_capacity(8),
            swap_haps: false,
            n_swaps: 0,
            prof_sinks,
            prof_states_ns: init_states_ns,
            prof_baum_ns: 0,
        }
    }

    pub fn phase(&mut self, sample_phase: &mut SamplePhase, swap_rate: &SwapRate) {
        let prof = self.prof_sinks.is_some();
        let t_states = if prof { Some(Instant::now()) } else { None };
        if self.mask_trailing_hets {
            sample_phase.mask_trailing_unphased_hets();
        }
        let n_unph_hets = sample_phase.n_unphased();
        let n_masked_hets = sample_phase.n_masked();
        let n_missing_or_masked = sample_phase.n_missing() + n_masked_hets;
        if n_missing_or_masked > 0 || n_unph_hets > 0 {
            self.n_swaps = 0;
            self.swap_haps = false;
            let mut mc = std::mem::replace(&mut self.mc, MarkerCluster::empty());
            mc.reset_from(sample_phase, self.p_recomb);
            if self.chains_equal.len() < mc.n_clusters() {
                self.chains_equal.resize(mc.n_clusters(), false);
            }
            self.n_states = self.states.ibs_states_for_baum(
                &mc,
                sample_phase,
                &mut self.ref_alleles,
                &mut self.mismatches_0_bits,
                &mut self.mismatches_1_bits,
                &mut self.mismatches_2_bits,
                &mut self.chains_equal,
                self.plane_stride,
            );
            if let Some(ts) = t_states {
                self.prof_states_ns += ts.elapsed().as_nanos() as u64;
            }
            if self.n_states == 0 {
                self.mc = mc;
                return;
            }
            self.ensure_capacity(n_unph_hets, n_missing_or_masked);
            let t_baum = if prof { Some(Instant::now()) } else { None };
            self.bwd_alg(&mc, sample_phase);
            self.fwd_alg(&mc, sample_phase);
            swap_rate.increment(n_unph_hets, self.n_swaps);
            self.mc = mc;
            if let Some(tb) = t_baum {
                self.prof_baum_ns += tb.elapsed().as_nanos() as u64;
            }
        } else if let Some(ts) = t_states {
            self.prof_states_ns += ts.elapsed().as_nanos() as u64;
        }
    }

    fn ensure_capacity(&mut self, n_unph: usize, n_miss: usize) {
        let miss_len = n_miss * self.n_states;
        if self.bwd_miss1.len() < miss_len {
            self.bwd_miss1.resize(miss_len, 0.0f32);
            self.bwd_miss2.resize(miss_len, 0.0f32);
        }
        let het_len = n_unph * self.n_states;
        if self.bwd_het1.len() < het_len {
            self.bwd_het1.resize(het_len, 0.0f32);
            self.bwd_het2.resize(het_len, 0.0f32);
        }
    }

    fn bwd_alg(&mut self, mc: &MarkerCluster, sample_phase: &SamplePhase) {
        let n_states = self.n_states;
        let mut miss_idx = sample_phase.n_missing() + sample_phase.n_masked();
        let mut unph_idx = sample_phase.n_unphased();
        self.initialize_bwd_fields();
        let last_cluster = mc.n_clusters() - 1;
        let last_ctype = sample_phase.clust_type(last_cluster);
        if last_ctype == ClustType::MissingGt || last_ctype == ClustType::MaskedHet {
            miss_idx -= 1;
            let off = miss_idx * n_states;
            store_bwd_pair(
                self.exact,
                self.use_avx512,
                self.bwd12_equal_0,
                &self.bwd,
                self.bwd_scales,
                self.bwd_shifts,
                n_states,
                &mut self.bwd_miss1[off..off + n_states],
                &mut self.bwd_miss2[off..off + n_states],
            );
        }
        for c in (0..last_cluster).rev() {
            self.bwd_step(mc, c);
            let ctype = sample_phase.clust_type(c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                miss_idx -= 1;
                let off = miss_idx * n_states;
                store_bwd_pair(
                    self.exact,
                    self.use_avx512,
                    self.bwd12_equal_0,
                    &self.bwd,
                    self.bwd_scales,
                    self.bwd_shifts,
                    n_states,
                    &mut self.bwd_miss1[off..off + n_states],
                    &mut self.bwd_miss2[off..off + n_states],
                );
            }
            if sample_phase.clust_type(c + 1) == ClustType::UnphasedHet {
                unph_idx -= 1;
                let off = unph_idx * n_states;
                store_bwd_pair(
                    self.exact,
                    self.use_avx512,
                    self.bwd12_equal_0,
                    &self.bwd,
                    self.bwd_scales,
                    self.bwd_shifts,
                    n_states,
                    &mut self.bwd_het1[off..off + n_states],
                    &mut self.bwd_het2[off..off + n_states],
                );
                self.bwd12_equal_0 = true;
            }
        }
        debug_assert_eq!(miss_idx, 0);
        debug_assert_eq!(unph_idx, 0);
    }

    fn initialize_bwd_fields(&mut self) {
        let init = 1.0f32 / (self.n_states as f32);
        self.bwd[0][..self.n_states].fill(init);
        self.bwd_scales = [1.0f32; 3];
        self.bwd_shifts = [0.0f32; 3];
        self.bwd12_equal_0 = true;
    }

    fn bwd_step(&mut self, mc: &MarkerCluster, cluster: usize) {
        let c_p1 = cluster + 1;
        let p_rec = mc.p_recomb()[c_p1];
        let clust_len = (mc.cluster_end(c_p1) - mc.cluster_start(c_p1)) as f32;
        let clust_em = (clust_len * self.p_mismatch).min(0.5f32);
        self.em_probs[1] = clust_em;
        self.em_probs[0] = 1.0f32 - clust_em;
        let off = c_p1 * self.plane_stride;

        if self.bwd12_equal_0 && self.chains_equal[c_p1] {
            if self.exact {
                hmm::bwd_update_bits_exact(
                    &mut self.bwd[0],
                    p_rec,
                    &self.em_probs,
                    &self.mismatches_0_bits[off..],
                    self.n_states,
                );
            } else {
                hmm::bwd_lazy_update_bits_with_isa(
                    &mut self.bwd[0],
                    &mut self.bwd_scales[0],
                    &mut self.bwd_shifts[0],
                    p_rec,
                    &self.em_probs,
                    &self.mismatches_0_bits[off..],
                    self.n_states,
                    self.use_avx512,
                );
            }
            return;
        }

        if self.bwd12_equal_0 {
            let (b0, rest) = self.bwd.split_at_mut(1);
            rest[0][..self.n_states].copy_from_slice(&b0[0][..self.n_states]);
            rest[1][..self.n_states].copy_from_slice(&b0[0][..self.n_states]);
            self.bwd_scales[1] = self.bwd_scales[0];
            self.bwd_scales[2] = self.bwd_scales[0];
            self.bwd_shifts[1] = self.bwd_shifts[0];
            self.bwd_shifts[2] = self.bwd_shifts[0];
            self.bwd12_equal_0 = false;
        }

        let chains_eq = self.chains_equal[c_p1];
        let mm0 = &self.mismatches_0_bits[off..];
        let mm12 = if chains_eq {
            None
        } else {
            Some((
                &self.mismatches_1_bits[off..],
                &self.mismatches_2_bits[off..],
            ))
        };

        if self.exact {
            let (mm1, mm2) = mm12.unwrap_or((mm0, mm0));
            hmm::bwd_update_bits_exact(&mut self.bwd[0], p_rec, &self.em_probs, mm0, self.n_states);
            hmm::bwd_update_bits_exact(&mut self.bwd[1], p_rec, &self.em_probs, mm1, self.n_states);
            hmm::bwd_update_bits_exact(&mut self.bwd[2], p_rec, &self.em_probs, mm2, self.n_states);
        } else {
            hmm::bwd_lazy_update_3chains_bits_with_isa(
                &mut self.bwd,
                &mut self.bwd_scales,
                &mut self.bwd_shifts,
                p_rec,
                &self.em_probs,
                mm0,
                mm12,
                self.n_states,
                self.use_avx512,
            );
        }
    }

    fn fwd_alg(&mut self, mc: &MarkerCluster, sample_phase: &mut SamplePhase) {
        let mut miss_idx = 0usize;
        let mut unph_het_idx = 0usize;
        self.initialize_fwd_fields();
        let unph_clusters = mc.unphased_het_clusters();
        let n_clusters = mc.n_clusters();

        for c in 0..n_clusters {
            if sample_phase.clust_type(c) == ClustType::UnphasedHet {
                self.phase_het(sample_phase, unph_het_idx, c);
                unph_het_idx += 1;
                if self.swap_haps {
                    let swap_end = if unph_het_idx < unph_clusters.len() {
                        unph_clusters[unph_het_idx]
                    } else {
                        n_clusters
                    };
                    self.swap_hap_range(mc, sample_phase, c, swap_end);
                }
                self.fwd12_equal_0 = true;
            }
            self.fwd_step(mc, c);
            let ctype = sample_phase.clust_type(c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                self.impute_alleles(mc, sample_phase, c, miss_idx);
                miss_idx += 1;
            }
        }
    }

    fn initialize_fwd_fields(&mut self) {
        let init = 1.0f32 / (self.n_states as f32);
        self.fwd[0][..self.n_states].fill(init);
        self.fwd_sums = [1.0f32, 1.0f32, 1.0f32];
        self.fwd12_equal_0 = true;
    }

    fn fwd_step(&mut self, mc: &MarkerCluster, cluster: usize) {
        let p_rec = mc.p_recomb()[cluster];
        let clust_len = (mc.cluster_end(cluster) - mc.cluster_start(cluster)) as f32;
        let clust_em = (clust_len * self.p_mismatch).min(0.5f32);
        self.em_probs[1] = clust_em;
        self.em_probs[0] = 1.0f32 - clust_em;
        let off = cluster * self.plane_stride;

        if self.fwd12_equal_0 && self.chains_equal[cluster] {
            self.fwd_sums[0] = if self.exact {
                hmm::fwd_update_bits_exact(
                    &mut self.fwd[0],
                    self.fwd_sums[0],
                    p_rec,
                    &self.em_probs,
                    &self.mismatches_0_bits[off..],
                    self.n_states,
                )
            } else {
                hmm::fwd_update_bits_with_isa(
                    &mut self.fwd[0],
                    self.fwd_sums[0],
                    p_rec,
                    &self.em_probs,
                    &self.mismatches_0_bits[off..],
                    self.n_states,
                    self.use_avx512,
                )
            };
            return;
        }

        if self.fwd12_equal_0 {
            let (f0, rest) = self.fwd.split_at_mut(1);
            rest[0][..self.n_states].copy_from_slice(&f0[0][..self.n_states]);
            rest[1][..self.n_states].copy_from_slice(&f0[0][..self.n_states]);
            self.fwd_sums[1] = self.fwd_sums[0];
            self.fwd_sums[2] = self.fwd_sums[0];
            self.fwd12_equal_0 = false;
        }

        let chains_eq = self.chains_equal[cluster];
        let mm0 = &self.mismatches_0_bits[off..];
        let mm12 = if chains_eq {
            None
        } else {
            Some((
                &self.mismatches_1_bits[off..],
                &self.mismatches_2_bits[off..],
            ))
        };

        if self.exact {
            let (mm1, mm2) = mm12.unwrap_or((mm0, mm0));
            self.fwd_sums[0] = hmm::fwd_update_bits_exact(
                &mut self.fwd[0],
                self.fwd_sums[0],
                p_rec,
                &self.em_probs,
                mm0,
                self.n_states,
            );
            self.fwd_sums[1] = hmm::fwd_update_bits_exact(
                &mut self.fwd[1],
                self.fwd_sums[1],
                p_rec,
                &self.em_probs,
                mm1,
                self.n_states,
            );
            self.fwd_sums[2] = hmm::fwd_update_bits_exact(
                &mut self.fwd[2],
                self.fwd_sums[2],
                p_rec,
                &self.em_probs,
                mm2,
                self.n_states,
            );
        } else {
            hmm::fwd_update_3chains_bits_with_isa(
                &mut self.fwd,
                &mut self.fwd_sums,
                p_rec,
                &self.em_probs,
                mm0,
                mm12,
                self.n_states,
                self.use_avx512,
            );
        }
    }

    fn swap_hap_range(
        &mut self,
        mc: &MarkerCluster,
        sample_phase: &mut SamplePhase,
        start_clust: usize,
        end_clust: usize,
    ) {
        let n_plane_words = self.n_states.div_ceil(64);
        for c in start_clust..end_clust {
            if !self.chains_equal[c] {
                let off = c * self.plane_stride;
                self.mismatches_1_bits[off..off + n_plane_words]
                    .swap_with_slice(&mut self.mismatches_2_bits[off..off + n_plane_words]);
            }
        }
        sample_phase.swap_haps(mc.cluster_start(start_clust), mc.cluster_end(end_clust - 1));
    }

    fn impute_alleles(
        &mut self,
        mc: &MarkerCluster,
        sample_phase: &mut SamplePhase,
        cluster: usize,
        miss_idx: usize,
    ) {
        debug_assert_eq!(mc.cluster_end(cluster) - mc.cluster_start(cluster), 1);
        let n_states = self.n_states;
        let off = miss_idx * n_states;
        let (state_probs1, state_probs2) = if self.swap_haps {
            (
                &self.bwd_miss2[off..off + n_states],
                &self.bwd_miss1[off..off + n_states],
            )
        } else {
            (
                &self.bwd_miss1[off..off + n_states],
                &self.bwd_miss2[off..off + n_states],
            )
        };
        let ref_al = &self.ref_alleles[off..off + n_states];
        let marker = mc.cluster_start(cluster);
        let n_alleles = self.markers.n_alleles(marker) as usize;
        self.al_freq1.clear();
        self.al_freq1.resize(n_alleles, 0.0f32);
        self.al_freq2.clear();
        self.al_freq2.resize(n_alleles, 0.0f32);

        let (f1, f2) = if self.fwd12_equal_0 {
            (&self.fwd[0][..self.n_states], &self.fwd[0][..self.n_states])
        } else {
            (&self.fwd[1][..self.n_states], &self.fwd[2][..self.n_states])
        };
        for k in 0..self.n_states {
            let p1 = state_probs1[k] * f1[k];
            let p2 = state_probs2[k] * f2[k];
            let al = ref_al[k] as usize;
            self.al_freq1[al] += p1;
            self.al_freq2[al] += p2;
        }

        match sample_phase.clust_type(cluster) {
            ClustType::MissingGt => {
                let mut a1 = 0usize;
                let mut a2 = 0usize;
                for j in 1..n_alleles {
                    if self.al_freq1[j] > self.al_freq1[a1] {
                        a1 = j;
                    }
                    if self.al_freq2[j] > self.al_freq2[a2] {
                        a2 = j;
                    }
                }
                sample_phase.set_allele1(marker, a1 as u8);
                sample_phase.set_allele2(marker, a2 as u8);
            }
            ClustType::MaskedHet => {
                let a1 = sample_phase.allele1(marker);
                let a2 = sample_phase.allele2(marker);
                debug_assert_ne!(a1, a2);
                let p_no_switch = self.al_freq1[a1 as usize] * self.al_freq2[a2 as usize];
                let p_switch = self.al_freq1[a2 as usize] * self.al_freq2[a1 as usize];
                if p_switch > p_no_switch {
                    sample_phase.set_allele1(marker, a2);
                    sample_phase.set_allele2(marker, a1);
                    if p_switch >= self.lr_threshold * p_no_switch {
                        sample_phase.mark_masked_het_cluster_as_phased(cluster);
                    }
                } else if p_no_switch >= self.lr_threshold * p_switch {
                    sample_phase.mark_masked_het_cluster_as_phased(cluster);
                }
            }
            _ => {}
        }
    }

    fn phase_het(&mut self, sample_phase: &mut SamplePhase, unph_het_idx: usize, cluster: usize) {
        let n_states = self.n_states;
        let off = unph_het_idx * n_states;
        let b1 = &self.bwd_het1[off..off + n_states];
        let b2 = &self.bwd_het2[off..off + n_states];
        let (f1, f2) = if self.fwd12_equal_0 {
            (&self.fwd[0][..n_states], &self.fwd[0][..n_states])
        } else {
            (&self.fwd[1][..n_states], &self.fwd[2][..n_states])
        };
        let (p11, p12, p21, p22) = if self.exact {
            hmm::dot4_exact(f1, f2, b1, b2)
        } else {
            hmm::dot4_with_isa(f1, f2, b1, b2, self.use_avx512)
        };
        let num = p11 * p22;
        let den = p12 * p21;
        let last_swap_haps = self.swap_haps;
        self.swap_haps = num < den;
        if self.swap_haps != last_swap_haps {
            self.n_swaps += 1;
        }
        if !self.burnin
            && (num >= den * self.lr_threshold || (self.swap_haps && den >= num * self.lr_threshold))
        {
            sample_phase.mark_unphased_het_cluster_as_phased(cluster);
        }
    }
}

impl Drop for PhaseBaum2<'_> {
    fn drop(&mut self) {
        if let Some((states_sink, baum_sink)) = self.prof_sinks {
            if self.prof_states_ns > 0 {
                states_sink.fetch_add(self.prof_states_ns, Ordering::Relaxed);
            }
            if self.prof_baum_ns > 0 {
                baum_sink.fetch_add(self.prof_baum_ns, Ordering::Relaxed);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn store_bwd_pair(
    exact: bool,
    use_avx512: bool,
    bwd12_equal_0: bool,
    bwd: &[Vec<f32>; 3],
    bwd_scales: [f32; 3],
    bwd_shifts: [f32; 3],
    n_states: usize,
    dst1: &mut [f32],
    dst2: &mut [f32],
) {
    if exact {
        if bwd12_equal_0 {
            dst1.copy_from_slice(&bwd[0][..n_states]);
            dst2.copy_from_slice(&bwd[0][..n_states]);
        } else {
            dst1.copy_from_slice(&bwd[1][..n_states]);
            dst2.copy_from_slice(&bwd[2][..n_states]);
        }
    } else if bwd12_equal_0 {
        hmm::materialize_bwd_lazy_with_isa(
            &bwd[0],
            bwd_scales[0],
            bwd_shifts[0],
            dst1,
            n_states,
            use_avx512,
        );
        dst2.copy_from_slice(dst1);
    } else {
        hmm::materialize_bwd_lazy_with_isa(
            &bwd[1],
            bwd_scales[1],
            bwd_shifts[1],
            dst1,
            n_states,
            use_avx512,
        );
        hmm::materialize_bwd_lazy_with_isa(
            &bwd[2],
            bwd_scales[2],
            bwd_shifts[2],
            dst2,
            n_states,
            use_avx512,
        );
    }
}
