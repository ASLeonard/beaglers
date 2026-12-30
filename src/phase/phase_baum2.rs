//! Diploid 4-way haplotype phase updating and missing-allele imputation
//! (`beagle5/phase/PhaseBaum2.java`).

use crate::phase::hmm;
use crate::phase::phase_data::{ClustType, MarkerCluster, SamplePhase};
use crate::phase::phase_ibs::PbwtPhaseIbs;
use crate::phase::phase_states::BasicPhaseStates;
use crate::core::MarkerTable;
use std::sync::Arc;
use std::time::Instant;

/// Reusable per-thread Li & Stephens diploid phase-updating HMM (`PhaseBaum2.java`).
pub struct PhaseBaum2<'a> {
    fpd: &'a crate::phase::fixed_phase_data::FixedPhaseData,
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
    fwd_scales: [f32; 3],
    fwd_shifts: [f32; 3],
    fwd_raw_sums: [f32; 3],
    bwd_scales: [f32; 3],
    bwd_shifts: [f32; 3],
    bwd_raw_sums: [f32; 3],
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
    total_unph_hets: usize,
    total_swaps: usize,

    profile: bool,
    prof_states_ns: u64,
    prof_baum_ns: u64,
}

impl<'a> PhaseBaum2<'a> {
    pub fn new(
        phase_ibs: &'a PbwtPhaseIbs,
        p_recomb: &'a [f32],
        p_mismatch: f32,
        lr_threshold: f32,
        profile: bool,
    ) -> Self {
        let t0 = profile.then(Instant::now);
        let fpd = phase_ibs.fpd();
        let burnin = phase_ibs.it() < fpd.config.burnin;
        let mask_trailing_hets = lr_threshold < 50.0f32;
        let markers = fpd.stage1_targ_gt.markers_arc().clone();
        let max_states = fpd.config.phase_states;
        let plane_stride = max_states.div_ceil(64);
        let states = BasicPhaseStates::new(phase_ibs, max_states);
        let init_states_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);

        Self {
            fpd,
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
            mismatches_0_bits: Vec::new(),
            mismatches_1_bits: Vec::new(),
            mismatches_2_bits: Vec::new(),
            chains_equal: Vec::new(),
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
            fwd_scales: [1.0f32; 3],
            fwd_shifts: [0.0f32; 3],
            fwd_raw_sums: [1.0f32; 3],
            bwd_scales: [1.0f32; 3],
            bwd_shifts: [0.0f32; 3],
            bwd_raw_sums: [1.0f32; 3],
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
            total_unph_hets: 0,
            total_swaps: 0,
            profile,
            prof_states_ns: init_states_ns,
            prof_baum_ns: 0,
        }
    }

    /// Returns `(total_unph_hets, total_swaps, states_cpu_ns, baum_cpu_ns)` accumulated by this worker.
    #[inline]
    pub fn stats(&self) -> (usize, usize, u64, u64) {
        (
            self.total_unph_hets,
            self.total_swaps,
            self.prof_states_ns,
            self.prof_baum_ns,
        )
    }

    pub fn phase(&mut self, sample_phase: &mut SamplePhase) {
        if self.fpd.stage1_all_female_absent
            && self
                .fpd
                .stage1_targ_gt
                .samples()
                .is_female(sample_phase.sample())
        {
            return;
        }
        let t_states = self.profile.then(Instant::now);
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
            let pab_masks = if !self.fpd.stage1_all_haploid {
                self.fpd
                    .stage1_haploid_mask
                    .as_ref()
                    .map(|hm| (hm, self.fpd.stage1_female_absent_mask.as_ref()))
            } else {
                None
            };
            mc.reset_from_with_pab(sample_phase, self.p_recomb, pab_masks);
            let n_clusters = mc.n_clusters();
            if self.chains_equal.len() < n_clusters {
                self.chains_equal.resize(n_clusters, false);
            }
            let needed_bits = n_clusters * self.plane_stride;
            if self.mismatches_0_bits.len() < needed_bits {
                self.mismatches_0_bits.resize(needed_bits, 0u64);
                self.mismatches_1_bits.resize(needed_bits, 0u64);
                self.mismatches_2_bits.resize(needed_bits, 0u64);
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
                self.total_unph_hets += n_unph_hets;
                return;
            }
            let t_baum = self.profile.then(Instant::now);
            self.ensure_capacity(n_unph_hets, n_missing_or_masked);
            let (first_need_bwd, last_need_fwd) = active_cluster_bounds(&mc, sample_phase);
            self.bwd_alg(&mc, sample_phase, first_need_bwd);
            self.fwd_alg(&mc, sample_phase, last_need_fwd);
            self.total_unph_hets += n_unph_hets;
            self.total_swaps += self.n_swaps;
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

    fn bwd_alg(&mut self, mc: &MarkerCluster, sample_phase: &SamplePhase, first_need_bwd: usize) {
        let mut miss_idx = sample_phase.n_missing() + sample_phase.n_masked();
        let mut unph_idx = sample_phase.n_unphased();
        self.initialize_bwd_fields();
        let last_cluster = mc.n_clusters() - 1;
        let last_ctype = sample_phase.clust_type(last_cluster);
        if last_ctype == ClustType::MissingGt || last_ctype == ClustType::MaskedHet {
            self.store_bwd_slot(&mut miss_idx, false);
        }
        for c in (first_need_bwd..last_cluster).rev() {
            self.bwd_step(mc, c);
            let ctype = sample_phase.clust_type(c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                self.store_bwd_slot(&mut miss_idx, false);
            }
            if sample_phase.clust_type(c + 1) == ClustType::UnphasedHet {
                self.store_bwd_slot(&mut unph_idx, true);
                self.bwd12_equal_0 = true;
            }
        }
        debug_assert_eq!(miss_idx, 0);
        debug_assert_eq!(unph_idx, 0);
    }

    fn store_bwd_slot(&mut self, slot_idx: &mut usize, to_het: bool) {
        *slot_idx -= 1;
        let off = *slot_idx * self.n_states;
        let (dst1, dst2) = if to_het {
            (&mut self.bwd_het1, &mut self.bwd_het2)
        } else {
            (&mut self.bwd_miss1, &mut self.bwd_miss2)
        };
        store_bwd_pair(
            self.use_avx512,
            self.bwd12_equal_0,
            &self.bwd,
            self.bwd_scales,
            self.bwd_shifts,
            self.n_states,
            &mut dst1[off..off + self.n_states],
            &mut dst2[off..off + self.n_states],
        );
    }

    fn set_cluster_em_probs(&mut self, mc: &MarkerCluster, cluster: usize) {
        let clust_len = (mc.cluster_end(cluster) - mc.cluster_start(cluster)) as f32;
        let clust_em = (clust_len * self.p_mismatch).min(0.5f32);
        self.em_probs[1] = clust_em;
        self.em_probs[0] = 1.0f32 - clust_em;
    }

    fn initialize_bwd_fields(&mut self) {
        let init = 1.0f32 / (self.n_states as f32);
        let raw_sum = (self.n_states as f32) * init;
        self.bwd[0][..self.n_states].fill(init);
        self.bwd_scales = [1.0f32; 3];
        self.bwd_shifts = [0.0f32; 3];
        self.bwd_raw_sums = [raw_sum; 3];
        self.bwd12_equal_0 = true;
    }

    fn bwd_step(&mut self, mc: &MarkerCluster, cluster: usize) {
        let c_p1 = cluster + 1;
        let p_rec = mc.p_recomb()[c_p1];
        self.set_cluster_em_probs(mc, c_p1);
        let off = c_p1 * self.plane_stride;
        let n_states = self.n_states;
        let n_plane_words = n_states.div_ceil(64);
        let inv_k = 1.0f32 / (n_states as f32);
        let one_m = 1.0f32 - p_rec;
        let chains_eq = self.chains_equal[c_p1];

        if chains_eq {
            let mm0 = &self.mismatches_0_bits[off..off + n_plane_words];
            let mm_cnt: u32 = mm0.iter().map(|w| w.count_ones()).sum();
            let active_end = if self.bwd12_equal_0 { 1 } else { 3 };
            if mm_cnt == 0 {
                let ok = (0..active_end)
                    .all(|k| self.bwd_scales[k] > 1e-20 || self.bwd_scales[k] == 0.0);
                if ok {
                    for k in 0..active_end {
                        self.bwd_scales[k] *= one_m;
                        self.bwd_shifts[k] = self.bwd_shifts[k].mul_add(one_m, p_rec * inv_k);
                    }
                    return;
                }
            } else if mm_cnt <= (n_states / 16) as u32 && self.em_probs[0] > 0.0 {
                let n_states_f = n_states as f32;
                let ok = (0..active_end).all(|k| {
                    self.bwd_scales[k] > 1e-12
                        && self.bwd_raw_sums[k] > 0.0
                        && self.bwd_shifts[k] * n_states_f
                            <= 8.0 * self.bwd_scales[k] * self.bwd_raw_sums[k]
                });
                if ok {
                    let gamma = self.em_probs[1] / self.em_probs[0];
                    let one_m_gamma = 1.0f32 - gamma;
                    let ratio = self.bwd_shifts[0] / self.bwd_scales[0];
                    let delta = sparse_affine_step(
                        &mut self.bwd[0][..n_states],
                        mm0,
                        gamma,
                        one_m_gamma,
                        ratio,
                    );
                    let _ = delta;
                    if active_end == 1 {
                        self.bwd_raw_sums[0] += delta;
                    } else {
                        let ratio1 = self.bwd_shifts[1] / self.bwd_scales[1];
                        let ratio2 = self.bwd_shifts[2] / self.bwd_scales[2];
                        let [_, b1, b2] = &mut self.bwd;
                        let d12 = sparse_affine_step_2chains(
                            &mut b1[..n_states],
                            &mut b2[..n_states],
                            mm0,
                            gamma,
                            one_m_gamma,
                            ratio1,
                            ratio2,
                        );
                        self.bwd_raw_sums[0] += delta;
                        self.bwd_raw_sums[1] += d12[0];
                        self.bwd_raw_sums[2] += d12[1];
                    }
                    for k in 0..active_end {
                        let new_total = self.bwd_scales[k]
                            .mul_add(self.bwd_raw_sums[k], n_states_f * self.bwd_shifts[k]);
                        if new_total > 0.0 {
                            self.bwd_scales[k] = one_m * self.bwd_scales[k] / new_total;
                            self.bwd_shifts[k] =
                                (one_m * self.bwd_shifts[k] / new_total) + p_rec * inv_k;
                        } else {
                            self.bwd_scales[k] = 0.0;
                            self.bwd_shifts[k] = inv_k;
                            self.bwd[k][..n_states].fill(0.0);
                            self.bwd_raw_sums[k] = 0.0;
                        }
                    }
                    return;
                }
            }
        }

        if self.bwd12_equal_0 && chains_eq {
            self.bwd_raw_sums[0] = hmm::bwd_lazy_update_bits_with_isa(
                &mut self.bwd[0],
                &mut self.bwd_scales[0],
                &mut self.bwd_shifts[0],
                p_rec,
                &self.em_probs,
                &self.mismatches_0_bits[off..],
                n_states,
                self.use_avx512,
            );
            return;
        }

        if self.bwd12_equal_0 {
            let mm0 = &self.mismatches_0_bits[off..];
            let mm1 = &self.mismatches_1_bits[off..];
            let mm2 = &self.mismatches_2_bits[off..];
            self.bwd_raw_sums = hmm::affine_emit_split_1to3_bits_with_isa(
                &mut self.bwd,
                self.bwd_scales[0],
                self.bwd_shifts[0],
                &self.em_probs,
                mm0,
                mm1,
                mm2,
                n_states,
                self.use_avx512,
            );
            self.bwd12_equal_0 = false;
            for k in 0..3 {
                if self.bwd_raw_sums[k] > 0.0 {
                    self.bwd_shifts[k] = p_rec / (n_states as f32);
                    self.bwd_scales[k] = one_m / self.bwd_raw_sums[k];
                } else {
                    self.bwd_shifts[k] = 1.0f32 / (n_states as f32);
                    self.bwd_scales[k] = 0.0;
                }
            }
            return;
        }

        let mm0 = &self.mismatches_0_bits[off..];
        let mm12 = if chains_eq {
            None
        } else {
            Some((
                &self.mismatches_1_bits[off..],
                &self.mismatches_2_bits[off..],
            ))
        };

        self.bwd_raw_sums = hmm::bwd_lazy_update_3chains_bits_with_isa(
            &mut self.bwd,
            &mut self.bwd_scales,
            &mut self.bwd_shifts,
            p_rec,
            &self.em_probs,
            mm0,
            mm12,
            n_states,
            self.use_avx512,
        );
    }

    fn fwd_alg(
        &mut self,
        mc: &MarkerCluster,
        sample_phase: &mut SamplePhase,
        last_need_fwd: usize,
    ) {
        let mut miss_idx = 0usize;
        let mut unph_het_idx = 0usize;
        self.initialize_fwd_fields();
        let unph_clusters = mc.unphased_het_clusters();
        let n_clusters = mc.n_clusters();

        for c in 0..=last_need_fwd {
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
            let ctype = sample_phase.clust_type(c);
            if c == last_need_fwd && ctype == ClustType::UnphasedHet {
                break;
            }
            self.fwd_step(mc, c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                self.impute_alleles(mc, sample_phase, c, miss_idx);
                miss_idx += 1;
            }
        }
    }

    fn initialize_fwd_fields(&mut self) {
        let init = 1.0f32 / (self.n_states as f32);
        let raw_sum = (self.n_states as f32) * init;
        self.fwd[0][..self.n_states].fill(init);
        self.fwd_scales = [1.0f32; 3];
        self.fwd_shifts = [0.0f32; 3];
        self.fwd_raw_sums = [raw_sum; 3];
        self.fwd12_equal_0 = true;
    }

    #[inline]
    fn ensure_fwd_materialized(&mut self) {
        let n_states = self.n_states;
        if self.fwd12_equal_0 {
            if self.fwd_scales[0] != 1.0 || self.fwd_shifts[0] != 0.0 {
                hmm::materialize_affine_inplace_with_isa(
                    &mut self.fwd[0],
                    self.fwd_scales[0],
                    self.fwd_shifts[0],
                    n_states,
                    self.use_avx512,
                );
                self.fwd_scales[0] = 1.0;
                self.fwd_shifts[0] = 0.0;
                self.fwd_raw_sums[0] = 1.0;
            }
        } else {
            for k in 1..3 {
                if self.fwd_scales[k] != 1.0 || self.fwd_shifts[k] != 0.0 {
                    hmm::materialize_affine_inplace_with_isa(
                        &mut self.fwd[k],
                        self.fwd_scales[k],
                        self.fwd_shifts[k],
                        n_states,
                        self.use_avx512,
                    );
                    self.fwd_scales[k] = 1.0;
                    self.fwd_shifts[k] = 0.0;
                    self.fwd_raw_sums[k] = 1.0;
                }
            }
        }
    }

    fn fwd_step(&mut self, mc: &MarkerCluster, cluster: usize) {
        let p_rec = mc.p_recomb()[cluster];
        self.set_cluster_em_probs(mc, cluster);
        let off = cluster * self.plane_stride;
        let n_states = self.n_states;
        let n_plane_words = n_states.div_ceil(64);
        let inv_k = 1.0f32 / (n_states as f32);
        let one_m = 1.0f32 - p_rec;
        let chains_eq = self.chains_equal[cluster];
        let active_end = if self.fwd12_equal_0 { 1 } else { 3 };

        let mut scale_pre = [0.0f32; 3];
        let mut shift_pre = [0.0f32; 3];
        for k in 0..active_end {
            scale_pre[k] = one_m * self.fwd_scales[k];
            shift_pre[k] = one_m.mul_add(self.fwd_shifts[k], p_rec * inv_k);
        }

        if chains_eq {
            let mm0 = &self.mismatches_0_bits[off..off + n_plane_words];
            let mm_cnt: u32 = mm0.iter().map(|w| w.count_ones()).sum();
            if mm_cnt == 0 {
                let ok =
                    (0..active_end).all(|k| scale_pre[k] > 1e-20 || scale_pre[k] == 0.0);
                if ok {
                    self.fwd_scales[..active_end].copy_from_slice(&scale_pre[..active_end]);
                    self.fwd_shifts[..active_end].copy_from_slice(&shift_pre[..active_end]);
                    return;
                }
            } else if mm_cnt <= (n_states / 16) as u32 && self.em_probs[0] > 0.0 {
                let n_states_f = n_states as f32;
                let ok = (0..active_end).all(|k| {
                    scale_pre[k] > 1e-12
                        && self.fwd_raw_sums[k] > 0.0
                        && shift_pre[k] * n_states_f <= 8.0 * scale_pre[k] * self.fwd_raw_sums[k]
                });
                if ok {
                    let gamma = self.em_probs[1] / self.em_probs[0];
                    let one_m_gamma = 1.0f32 - gamma;
                    let ratio = shift_pre[0] / scale_pre[0];
                    let delta = sparse_affine_step(
                        &mut self.fwd[0][..n_states],
                        mm0,
                        gamma,
                        one_m_gamma,
                        ratio,
                    );
                    if active_end == 1 {
                        self.fwd_raw_sums[0] += delta;
                    } else {
                        let ratio1 = shift_pre[1] / scale_pre[1];
                        let ratio2 = shift_pre[2] / scale_pre[2];
                        let [_, f1, f2] = &mut self.fwd;
                        let d12 = sparse_affine_step_2chains(
                            &mut f1[..n_states],
                            &mut f2[..n_states],
                            mm0,
                            gamma,
                            one_m_gamma,
                            ratio1,
                            ratio2,
                        );
                        self.fwd_raw_sums[0] += delta;
                        self.fwd_raw_sums[1] += d12[0];
                        self.fwd_raw_sums[2] += d12[1];
                    }
                    for k in 0..active_end {
                        let new_total = scale_pre[k]
                            .mul_add(self.fwd_raw_sums[k], n_states_f * shift_pre[k]);
                        if new_total > 0.0 {
                            self.fwd_scales[k] = scale_pre[k] / new_total;
                            self.fwd_shifts[k] = shift_pre[k] / new_total;
                        } else {
                            self.fwd_scales[k] = 0.0;
                            self.fwd_shifts[k] = inv_k;
                            self.fwd[k][..n_states].fill(0.0);
                            self.fwd_raw_sums[k] = 0.0;
                        }
                    }
                    return;
                }
            }
        }

        if self.fwd12_equal_0 && chains_eq {
            let sum = hmm::affine_emit_update_bits_with_isa(
                &mut self.fwd[0],
                scale_pre[0],
                shift_pre[0],
                &self.em_probs,
                &self.mismatches_0_bits[off..],
                n_states,
                self.use_avx512,
            );
            self.fwd_raw_sums[0] = sum;
            if sum > 0.0 {
                self.fwd_scales[0] = 1.0 / sum;
                self.fwd_shifts[0] = 0.0;
            } else {
                self.fwd_scales[0] = 0.0;
                self.fwd_shifts[0] = inv_k;
            }
            return;
        }

        if self.fwd12_equal_0 {
            let mm0 = &self.mismatches_0_bits[off..];
            let mm1 = &self.mismatches_1_bits[off..];
            let mm2 = &self.mismatches_2_bits[off..];
            let sums = hmm::affine_emit_split_1to3_bits_with_isa(
                &mut self.fwd,
                scale_pre[0],
                shift_pre[0],
                &self.em_probs,
                mm0,
                mm1,
                mm2,
                n_states,
                self.use_avx512,
            );
            self.fwd_raw_sums = sums;
            self.fwd12_equal_0 = false;
            for k in 0..3 {
                if sums[k] > 0.0 {
                    self.fwd_scales[k] = 1.0 / sums[k];
                    self.fwd_shifts[k] = 0.0;
                } else {
                    self.fwd_scales[k] = 0.0;
                    self.fwd_shifts[k] = inv_k;
                }
            }
            return;
        }

        let mm0 = &self.mismatches_0_bits[off..];
        let mm12 = if chains_eq {
            None
        } else {
            Some((
                &self.mismatches_1_bits[off..],
                &self.mismatches_2_bits[off..],
            ))
        };

        let sums = hmm::affine_emit_update_3chains_bits_with_isa(
            &mut self.fwd,
            scale_pre,
            shift_pre,
            &self.em_probs,
            mm0,
            mm12,
            n_states,
            self.use_avx512,
        );
        self.fwd_raw_sums = sums;
        for k in 0..3 {
            if sums[k] > 0.0 {
                self.fwd_scales[k] = 1.0 / sums[k];
                self.fwd_shifts[k] = 0.0;
            } else {
                self.fwd_scales[k] = 0.0;
                self.fwd_shifts[k] = inv_k;
            }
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
        self.ensure_fwd_materialized();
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
                let (a1, a2) = if self.fpd.is_stage1_hemi_haploid(marker, sample_phase.sample()) {
                    let mut best = 0usize;
                    let mut best_val = self.al_freq1[0] + self.al_freq2[0];
                    for j in 1..n_alleles {
                        let v = self.al_freq1[j] + self.al_freq2[j];
                        if v > best_val {
                            best_val = v;
                            best = j;
                        }
                    }
                    (best, best)
                } else {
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
                    (a1, a2)
                };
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
        self.ensure_fwd_materialized();
        let n_states = self.n_states;
        let off = unph_het_idx * n_states;
        let b1 = &self.bwd_het1[off..off + n_states];
        let b2 = &self.bwd_het2[off..off + n_states];
        let (f1, f2) = if self.fwd12_equal_0 {
            (&self.fwd[0][..n_states], &self.fwd[0][..n_states])
        } else {
            (&self.fwd[1][..n_states], &self.fwd[2][..n_states])
        };
        let (p11, p12, p21, p22) = hmm::dot4_with_isa(f1, f2, b1, b2, self.use_avx512);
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn store_bwd_pair(
    use_avx512: bool,
    bwd12_equal_0: bool,
    bwd: &[Vec<f32>; 3],
    bwd_scales: [f32; 3],
    bwd_shifts: [f32; 3],
    n_states: usize,
    dst1: &mut [f32],
    dst2: &mut [f32],
) {
    if bwd12_equal_0 {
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

#[inline]
fn active_cluster_bounds(mc: &MarkerCluster, sample_phase: &SamplePhase) -> (usize, usize) {
    let n_clusters = mc.n_clusters();
    let last_cluster = n_clusters - 1;
    let mut first_need_bwd = last_cluster;
    let mut last_need_fwd = 0usize;
    for c in 0..n_clusters {
        let ct = sample_phase.clust_type(c);
        if ct == ClustType::MissingGt || ct == ClustType::MaskedHet {
            if c < first_need_bwd {
                first_need_bwd = c;
            }
            last_need_fwd = c;
        } else if ct == ClustType::UnphasedHet {
            if c > 0 && (c - 1) < first_need_bwd {
                first_need_bwd = c - 1;
            }
            last_need_fwd = c;
        }
    }
    (first_need_bwd, last_need_fwd)
}

#[inline]
fn sparse_affine_step_2chains(
    raw1: &mut [f32],
    raw2: &mut [f32],
    mm_bits: &[u64],
    gamma: f32,
    one_m_gamma: f32,
    ratio1: f32,
    ratio2: f32,
) -> [f32; 2] {
    let mut delta1 = 0.0f32;
    let mut delta2 = 0.0f32;
    let s1 = -one_m_gamma * ratio1;
    let s2 = -one_m_gamma * ratio2;
    for (w_idx, &word_val) in mm_bits.iter().enumerate() {
        let mut w = word_val;
        let base = w_idx << 6;
        while w != 0 {
            let j = base + w.trailing_zeros() as usize;
            let o1 = raw1[j];
            let n1 = gamma.mul_add(o1, s1);
            raw1[j] = n1;
            delta1 += n1 - o1;
            let o2 = raw2[j];
            let n2 = gamma.mul_add(o2, s2);
            raw2[j] = n2;
            delta2 += n2 - o2;
            w &= w - 1;
        }
    }
    [delta1, delta2]
}

#[inline]
fn sparse_affine_step(
    raw: &mut [f32],
    mm_bits: &[u64],
    gamma: f32,
    one_m_gamma: f32,
    ratio: f32,
) -> f32 {
    let mut delta_u = 0.0f32;
    for (w_idx, &word_val) in mm_bits.iter().enumerate() {
        let mut w = word_val;
        let base = w_idx << 6;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let j = base + tz;
            let old_u = raw[j];
            let new_u = gamma.mul_add(old_u, -one_m_gamma * ratio);
            raw[j] = new_u;
            delta_u += new_u - old_u;
            w &= w - 1;
        }
    }
    delta_u
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        BitArray, Config, GeneticMap, MarkerIndices, MarkerTable, Pedigree, SampleTable,
        TargetGT, Window,
    };
    use crate::phase::fixed_phase_data::FixedPhaseData;
    use crate::phase::phase_data::PhaseData;
    use crate::phase::phase_ibs::CodedSteps;

    struct ScalarRefResult {
        n_unph: usize,
        n_swaps: usize,
        bwd_miss1: Vec<f32>,
        bwd_miss2: Vec<f32>,
        bwd_het1: Vec<f32>,
        bwd_het2: Vec<f32>,
        has_tie: bool,
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn scalar_reference_phase(
        mc: &MarkerCluster,
        sample_phase: &mut SamplePhase,
        ref_alleles: &[u8],
        mm0_bits: &[u64],
        mm1_bits: &[u64],
        mm2_bits: &[u64],
        chains_equal: &[bool],
        plane_stride: usize,
        n_states: usize,
        p_mismatch: f32,
        lr_threshold: f32,
        burnin: bool,
        markers: &MarkerTable,
    ) -> ScalarRefResult {
        let bit_at = |bits: &[u64], j: usize| ((bits[j >> 6] >> (j & 63)) & 1) != 0;
        let em_for = |c: usize| -> [f32; 2] {
            let len = (mc.cluster_end(c) - mc.cluster_start(c)) as f32;
            let em1 = (len * p_mismatch).min(0.5);
            [1.0 - em1, em1]
        };
        let n_clusters = mc.n_clusters();
        let n_miss = sample_phase.n_missing() + sample_phase.n_masked();
        let n_unph = sample_phase.n_unphased();
        let mut bwd_miss1 = vec![0.0f32; n_miss * n_states];
        let mut bwd_miss2 = vec![0.0f32; n_miss * n_states];
        let mut bwd_het1 = vec![0.0f32; n_unph * n_states];
        let mut bwd_het2 = vec![0.0f32; n_unph * n_states];

        let init = 1.0f32 / (n_states as f32);
        let mut bwd = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
        let mut miss_idx = n_miss;
        let mut unph_idx = n_unph;

        let last_c = n_clusters - 1;
        let last_ct = sample_phase.clust_type(last_c);
        if last_ct == ClustType::MissingGt || last_ct == ClustType::MaskedHet {
            miss_idx -= 1;
            let off = miss_idx * n_states;
            bwd_miss1[off..off + n_states].copy_from_slice(&bwd[1]);
            bwd_miss2[off..off + n_states].copy_from_slice(&bwd[2]);
        }

        for c in (0..last_c).rev() {
            let c_p1 = c + 1;
            let p_rec = mc.p_recomb()[c_p1];
            let em = em_for(c_p1);
            let off = c_p1 * plane_stride;
            let shift = p_rec / (n_states as f32);
            for k in 0..3 {
                let bits = if chains_equal[c_p1] || k == 0 {
                    &mm0_bits[off..]
                } else if k == 1 {
                    &mm1_bits[off..]
                } else {
                    &mm2_bits[off..]
                };
                let mut sum = 0.0f32;
                for j in 0..n_states {
                    bwd[k][j] *= if bit_at(bits, j) { em[1] } else { em[0] };
                    sum += bwd[k][j];
                }
                if sum > 0.0 {
                    let scale = (1.0 - p_rec) / sum;
                    for j in 0..n_states {
                        bwd[k][j] = scale * bwd[k][j] + shift;
                    }
                } else {
                    bwd[k].fill(init);
                }
            }
            let ct = sample_phase.clust_type(c);
            if ct == ClustType::MissingGt || ct == ClustType::MaskedHet {
                miss_idx -= 1;
                let off_m = miss_idx * n_states;
                bwd_miss1[off_m..off_m + n_states].copy_from_slice(&bwd[1]);
                bwd_miss2[off_m..off_m + n_states].copy_from_slice(&bwd[2]);
            }
            if sample_phase.clust_type(c + 1) == ClustType::UnphasedHet {
                unph_idx -= 1;
                let off_h = unph_idx * n_states;
                bwd_het1[off_h..off_h + n_states].copy_from_slice(&bwd[1]);
                bwd_het2[off_h..off_h + n_states].copy_from_slice(&bwd[2]);
                let (b0, rest) = bwd.split_at_mut(1);
                rest[0].copy_from_slice(&b0[0]);
                rest[1].copy_from_slice(&b0[0]);
            }
        }
        assert_eq!(miss_idx, 0);
        assert_eq!(unph_idx, 0);

        // Forward pass
        let mut fwd = [vec![init; n_states], vec![init; n_states], vec![init; n_states]];
        let mut fsums = [1.0f32; 3];
        let mut swap_haps = false;
        let mut n_swaps = 0usize;
        let mut has_tie = false;
        let mut mm1_local = mm1_bits.to_vec();
        let mut mm2_local = mm2_bits.to_vec();
        let unph_clusters = mc.unphased_het_clusters();
        let n_plane_words = n_states.div_ceil(64);
        miss_idx = 0;
        unph_idx = 0;

        for c in 0..n_clusters {
            if sample_phase.clust_type(c) == ClustType::UnphasedHet {
                let off_h = unph_idx * n_states;
                let (mut p11, mut p12, mut p21, mut p22) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for j in 0..n_states {
                    p11 += fwd[1][j] * bwd_het1[off_h + j];
                    p12 += fwd[1][j] * bwd_het2[off_h + j];
                    p21 += fwd[2][j] * bwd_het1[off_h + j];
                    p22 += fwd[2][j] * bwd_het2[off_h + j];
                }
                let num = p11 * p22;
                let den = p12 * p21;
                if (num - den).abs() <= 1e-5 * num.max(den) {
                    has_tie = true;
                }
                let last_sw = swap_haps;
                swap_haps = num < den;
                if swap_haps != last_sw {
                    n_swaps += 1;
                }
                if !burnin && (num >= den * lr_threshold || (swap_haps && den >= num * lr_threshold)) {
                    sample_phase.mark_unphased_het_cluster_as_phased(c);
                }
                unph_idx += 1;
                if swap_haps {
                    let swap_end = if unph_idx < unph_clusters.len() {
                        unph_clusters[unph_idx]
                    } else {
                        n_clusters
                    };
                    for cc in c..swap_end {
                        if !chains_equal[cc] {
                            let off_s = cc * plane_stride;
                            mm1_local[off_s..off_s + n_plane_words]
                                .swap_with_slice(&mut mm2_local[off_s..off_s + n_plane_words]);
                        }
                    }
                    sample_phase.swap_haps(mc.cluster_start(c), mc.cluster_end(swap_end - 1));
                }
                let (f0, rest) = fwd.split_at_mut(1);
                rest[0].copy_from_slice(&f0[0]);
                rest[1].copy_from_slice(&f0[0]);
                fsums[1] = fsums[0];
                fsums[2] = fsums[0];
            }

            let p_rec = mc.p_recomb()[c];
            let em = em_for(c);
            let off = c * plane_stride;
            let shift = p_rec / (n_states as f32);
            for k in 0..3 {
                let bits = if chains_equal[c] || k == 0 {
                    &mm0_bits[off..]
                } else if k == 1 {
                    &mm1_local[off..]
                } else {
                    &mm2_local[off..]
                };
                let scale = (1.0 - p_rec) / fsums[k];
                let mut sum = 0.0f32;
                for j in 0..n_states {
                    let e = if bit_at(bits, j) { em[1] } else { em[0] };
                    let nv = e * (scale * fwd[k][j] + shift);
                    fwd[k][j] = nv;
                    sum += nv;
                }
                fsums[k] = sum;
            }

            let ct = sample_phase.clust_type(c);
            if ct == ClustType::MissingGt || ct == ClustType::MaskedHet {
                let off_m = miss_idx * n_states;
                let (sp1, sp2) = if swap_haps {
                    (&bwd_miss2[off_m..], &bwd_miss1[off_m..])
                } else {
                    (&bwd_miss1[off_m..], &bwd_miss2[off_m..])
                };
                let m = mc.cluster_start(c);
                let na = markers.n_alleles(m) as usize;
                let mut af1 = vec![0.0f32; na];
                let mut af2 = vec![0.0f32; na];
                for j in 0..n_states {
                    let al = ref_alleles[off_m + j] as usize;
                    af1[al] += sp1[j] * fwd[1][j];
                    af2[al] += sp2[j] * fwd[2][j];
                }
                if ct == ClustType::MissingGt {
                    let a1 = af1
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                        .unwrap()
                        .0;
                    let a2 = af2
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
                        .unwrap()
                        .0;
                    sample_phase.set_allele1(m, a1 as u8);
                    sample_phase.set_allele2(m, a2 as u8);
                } else {
                    let a1 = sample_phase.allele1(m);
                    let a2 = sample_phase.allele2(m);
                    let p_no = af1[a1 as usize] * af2[a2 as usize];
                    let p_sw = af1[a2 as usize] * af2[a1 as usize];
                    if p_sw > p_no {
                        sample_phase.set_allele1(m, a2);
                        sample_phase.set_allele2(m, a1);
                        if p_sw >= lr_threshold * p_no {
                            sample_phase.mark_masked_het_cluster_as_phased(c);
                        }
                    } else if p_no >= lr_threshold * p_sw {
                        sample_phase.mark_masked_het_cluster_as_phased(c);
                    }
                }
                miss_idx += 1;
            }
        }
        ScalarRefResult {
            n_unph,
            n_swaps,
            bwd_miss1,
            bwd_miss2,
            bwd_het1,
            bwd_het2,
            has_tie,
        }
    }

    #[test]
    fn phase_baum2_lazy_sparse_and_trimmed_bounds_match_scalar_reference() {
        let n_markers = 65usize;
        let n_samples = 40usize;
        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(0, ((m + 1) * 20_000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(mt);
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        let mut rng = fastrand::Rng::with_seed(98765);
        let mut alleles = vec![0i16; n_markers * n_samples * 2];
        let mut phased = BitArray::new(n_markers * n_samples);
        for m in 0..n_markers {
            for s in 0..n_samples {
                let h = s * 2;
                if s < 5 && (m == 3 || m == 11 || m == 19 || m == 37 || m == 58) {
                    if m == 19 {
                        alleles[m * n_samples * 2 + h] = -1;
                        alleles[m * n_samples * 2 + h + 1] = -1;
                    } else {
                        alleles[m * n_samples * 2 + h] = 0;
                        alleles[m * n_samples * 2 + h + 1] = 1;
                    }
                } else {
                    let a1 = if rng.i32(0..10) == 0 { 1 } else { 0 };
                    let a2 = if rng.i32(0..10) == 0 { 1 } else { 0 };
                    alleles[m * n_samples * 2 + h] = a1;
                    alleles[m * n_samples * 2 + h + 1] = a2;
                    if a1 == a2 {
                        phased.set(m * n_samples + s);
                    }
                }
            }
        }

        let targ_gt = TargetGT::new(markers.clone(), samples, alleles, phased).unwrap();
        let cfg = Config {
            phase_states: 67, // intentionally non-multiple of 64
            threads: 1,
            burnin: 1,
            iterations: 4,
            ..Config::default()
        };
        let mi = MarkerIndices::new(&vec![true; n_markers], 0, n_markers).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            mi,
            Some(targ_gt),
            None,
            None,
        )
        .unwrap();
        let ped = Pedigree::unrelated(n_samples);
        let fpd = Arc::new(FixedPhaseData::new(&cfg, &ped, &window, None).unwrap());
        let mut pd = PhaseData::new(fpd, 123).unwrap();
        // Advance to final iteration so lr_threshold == 4.0 (< 50.0 -> mask_trailing_unphased_hets active).
        for _ in 0..4 {
            pd.increment_it();
        }

        let coded = CodedSteps::new(&pd).unwrap();
        let phase_ibs = PbwtPhaseIbs::new(&pd, &coded, false);
        let mut baum = PhaseBaum2::new(&phase_ibs, pd.p_recomb(), pd.p_mismatch(), pd.lr_threshold(), false);
        assert!(baum.mask_trailing_hets);

        for s in 0..10 {
            let mut sp_fast = pd.est_phase().get(s).clone();
            let mut sp_ref = sp_fast.clone();
            if sp_ref.n_unphased() == 0 && sp_ref.n_missing() == 0 && sp_ref.n_masked() == 0 {
                continue;
            }

            // Build identical states/mismatch planes for scalar reference before `baum.phase` mutates `sp_fast`.
            if baum.mask_trailing_hets {
                sp_ref.mask_trailing_unphased_hets();
            }
            let mut mc = MarkerCluster::empty();
            mc.reset_from(&sp_ref, pd.p_recomb());
            let mut ref_alleles = Vec::new();
            let stride = baum.plane_stride;
            let mut mm0 = vec![0u64; mc.n_clusters() * stride];
            let mut mm1 = vec![0u64; mc.n_clusters() * stride];
            let mut mm2 = vec![0u64; mc.n_clusters() * stride];
            let mut ch_eq = vec![false; mc.n_clusters()];
            let n_states = baum.states.ibs_states_for_baum(
                &mc,
                &sp_ref,
                &mut ref_alleles,
                &mut mm0,
                &mut mm1,
                &mut mm2,
                &mut ch_eq,
                stride,
            );

            let ref_res = scalar_reference_phase(
                &mc,
                &mut sp_ref,
                &ref_alleles,
                &mm0,
                &mm1,
                &mm2,
                &ch_eq,
                stride,
                n_states,
                pd.p_mismatch(),
                pd.lr_threshold(),
                false,
                &markers,
            );

            baum.n_swaps = 0;
            baum.total_unph_hets = 0;
            baum.total_swaps = 0;
            baum.phase(&mut sp_fast);

            for i in 0..ref_res.bwd_miss1.len() {
                assert!(
                    (baum.bwd_miss1[i] - ref_res.bwd_miss1[i]).abs()
                        <= 1e-5 * ref_res.bwd_miss1[i].abs().max(1.0),
                    "s={s} bwd_miss1[{i}] fast={} ref={}",
                    baum.bwd_miss1[i],
                    ref_res.bwd_miss1[i]
                );
                assert!(
                    (baum.bwd_miss2[i] - ref_res.bwd_miss2[i]).abs()
                        <= 1e-5 * ref_res.bwd_miss2[i].abs().max(1.0),
                    "s={s} bwd_miss2[{i}] fast={} ref={}",
                    baum.bwd_miss2[i],
                    ref_res.bwd_miss2[i]
                );
            }
            for i in 0..ref_res.bwd_het1.len() {
                assert!(
                    (baum.bwd_het1[i] - ref_res.bwd_het1[i]).abs()
                        <= 1e-5 * ref_res.bwd_het1[i].abs().max(1.0),
                    "s={s} bwd_het1[{i}] fast={} ref={}",
                    baum.bwd_het1[i],
                    ref_res.bwd_het1[i]
                );
                assert!(
                    (baum.bwd_het2[i] - ref_res.bwd_het2[i]).abs()
                        <= 1e-5 * ref_res.bwd_het2[i].abs().max(1.0),
                    "s={s} bwd_het2[{i}] fast={} ref={}",
                    baum.bwd_het2[i],
                    ref_res.bwd_het2[i]
                );
            }

            assert_eq!(baum.total_unph_hets, ref_res.n_unph);
            assert_eq!(sp_fast.n_unphased(), sp_ref.n_unphased());
            assert_eq!(sp_fast.n_masked(), sp_ref.n_masked());
            if !ref_res.has_tie {
                assert_eq!(baum.total_swaps, ref_res.n_swaps, "s={s} swaps");
                for m in 0..n_markers {
                    assert_eq!(sp_fast.allele1(m), sp_ref.allele1(m), "s={s} m={m} a1");
                    assert_eq!(sp_fast.allele2(m), sp_ref.allele2(m), "s={s} m={m} a2");
                }
            }
        }
    }
}
