//! Mutable phasing state (`SamplePhase`, `EstPhase`, `MarkerCluster`, `SwapRate`, `PhaseData`),
//! matching `beagle5/phase/{SamplePhase,EstPhase,MarkerCluster,SwapRate,PhaseData}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::pbwt::PbwtPhaser;
use anyhow::Result;
use crate::core::{BitArray, Config, HaplotypeMatrix, MarkerMap, MarkerTable};
use rayon::prelude::*;
use std::sync::Arc;

const MAX_CLUSTER_CM: f64 = 0.005;

/// Cluster classification in `SamplePhase` (`SamplePhase.ClustType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ClustType {
    MissingGt = 0,
    MaskedHet = 1,
    HomozygousGt = 2,
    PhasedHet = 3,
    UnphasedHet = 4,
}

/// Estimated haplotype pair and heterozygote/missing cluster partition for one sample
/// (`beagle5/phase/SamplePhase.java`).
#[derive(Debug, Clone)]
pub struct SamplePhase {
    sample: usize,
    markers: Arc<MarkerTable>,
    hap1: BitArray,
    hap2: BitArray,
    clust_size: Vec<u8>,
    clust_type: Vec<ClustType>,
    clust_type_cnt: [usize; 5],
}

impl SamplePhase {
    pub fn new(
        sample: usize,
        markers: Arc<MarkerTable>,
        gen_pos: &[f64],
        hap1_alleles: &[u8],
        hap2_alleles: &[u8],
        unphased_hets: &[usize],
        missing_gts: &[usize],
    ) -> Self {
        Self::new_with_region_masks(
            sample,
            markers,
            gen_pos,
            hap1_alleles,
            hap2_alleles,
            unphased_hets,
            missing_gts,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_region_masks(
        sample: usize,
        markers: Arc<MarkerTable>,
        gen_pos: &[f64],
        hap1_alleles: &[u8],
        hap2_alleles: &[u8],
        unphased_hets: &[usize],
        missing_gts: &[usize],
        haploid_mask: Option<&BitArray>,
        female_absent_mask: Option<&BitArray>,
    ) -> Self {
        let n_markers = markers.len();
        assert_eq!(gen_pos.len(), n_markers);
        assert_eq!(hap1_alleles.len(), n_markers);
        assert_eq!(hap2_alleles.len(), n_markers);
        check_strictly_increasing(unphased_hets, n_markers);
        check_strictly_increasing(missing_gts, n_markers);

        let total_bits = markers.total_hap_bits() as usize;
        let mut hap1 = BitArray::new(total_bits);
        let mut hap2 = BitArray::new(total_bits);
        for m in 0..n_markers {
            let start = markers.cum_hap_bits(m) as usize;
            let bpa = markers.bits_per_allele(m) as usize;
            let a1 = hap1_alleles[m];
            let a2 = hap2_alleles[m];
            for bit in 0..bpa {
                if ((a1 >> bit) & 1) == 1 {
                    hap1.set(start + bit);
                }
                if ((a2 >> bit) & 1) == 1 {
                    hap2.set(start + bit);
                }
            }
        }

        let mut clust_type = Vec::new();
        let mut clust_size = Vec::new();
        let mut clust_type_cnt = [0usize; 5];
        set_clusters(
            hap1_alleles,
            hap2_alleles,
            missing_gts,
            unphased_hets,
            gen_pos,
            MAX_CLUSTER_CM,
            haploid_mask,
            female_absent_mask,
            &mut clust_type,
            &mut clust_type_cnt,
            &mut clust_size,
        );
        debug_assert_eq!(clust_size.len(), clust_type.len());

        Self {
            sample,
            markers,
            hap1,
            hap2,
            clust_size,
            clust_type,
            clust_type_cnt,
        }
    }

    #[inline]
    pub fn sample(&self) -> usize {
        self.sample
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn n_clusters(&self) -> usize {
        self.clust_size.len()
    }

    #[inline]
    pub fn clust_size(&self, cluster: usize) -> usize {
        self.clust_size[cluster] as usize
    }

    #[inline]
    pub fn clust_type(&self, cluster: usize) -> ClustType {
        self.clust_type[cluster]
    }

    #[inline]
    pub fn n_unphased(&self) -> usize {
        self.clust_type_cnt[ClustType::UnphasedHet as usize]
    }

    #[inline]
    pub fn n_phased(&self) -> usize {
        self.clust_type_cnt[ClustType::PhasedHet as usize]
    }

    #[inline]
    pub fn n_masked(&self) -> usize {
        self.clust_type_cnt[ClustType::MaskedHet as usize]
    }

    #[inline]
    pub fn n_missing(&self) -> usize {
        self.clust_type_cnt[ClustType::MissingGt as usize]
    }

    #[inline]
    pub fn hap1(&self) -> &BitArray {
        &self.hap1
    }

    #[inline]
    pub fn hap2(&self) -> &BitArray {
        &self.hap2
    }

    /// Masks trailing unphased heterozygotes in maximal runs of size 2 or 3 spanning <= 3000 bp.
    pub fn mask_trailing_unphased_hets(&mut self) {
        const MAX_UNPH_HET_CLUSTERS: usize = 3;
        const MAX_MASKED_BASE_PAIRS: u32 = 3000;
        let mut unph_het_markers: Vec<usize> = Vec::new();
        let mut unph_het_clusters: Vec<usize> = Vec::new();
        let mut start_marker = 0usize;

        for c in 0..self.clust_type.len() {
            let ct = self.clust_type[c];
            match ct {
                ClustType::PhasedHet => {
                    if (2..=MAX_UNPH_HET_CLUSTERS).contains(&unph_het_clusters.len()) {
                        self.mask_trailing_run(
                            &unph_het_clusters,
                            &unph_het_markers,
                            MAX_MASKED_BASE_PAIRS,
                        );
                    }
                    unph_het_markers.clear();
                    unph_het_clusters.clear();
                }
                ClustType::UnphasedHet => {
                    unph_het_markers.push(start_marker);
                    unph_het_clusters.push(c);
                }
                _ => {}
            }
            start_marker += self.clust_size[c] as usize;
        }
        if (2..=MAX_UNPH_HET_CLUSTERS).contains(&unph_het_clusters.len()) {
            self.mask_trailing_run(
                &unph_het_clusters,
                &unph_het_markers,
                MAX_MASKED_BASE_PAIRS,
            );
        }
        debug_assert_eq!(start_marker, self.markers.len());
    }

    fn mask_trailing_run(
        &mut self,
        unph_het_clusters: &[usize],
        unph_het_markers: &[usize],
        max_masked_bp: u32,
    ) {
        let last_masked_idx = unph_het_clusters.len() - 2;
        if last_masked_idx == 0 {
            self.mask_het_cluster(unph_het_clusters[0]);
        } else if last_masked_idx > 0 {
            let start_pos = self.markers.pos(unph_het_markers[0]);
            let end_pos = self.markers.pos(unph_het_markers[last_masked_idx]);
            if end_pos.saturating_sub(start_pos) <= max_masked_bp {
                for &cl in &unph_het_clusters[..=last_masked_idx] {
                    self.mask_het_cluster(cl);
                }
            }
        }
    }

    fn transition_cluster(&mut self, cluster: usize, from: ClustType, to: ClustType) {
        assert_eq!(self.clust_type[cluster], from);
        self.clust_type[cluster] = to;
        self.clust_type_cnt[from as usize] -= 1;
        self.clust_type_cnt[to as usize] += 1;
    }

    pub fn mask_het_cluster(&mut self, cluster: usize) {
        self.transition_cluster(cluster, ClustType::UnphasedHet, ClustType::MaskedHet);
    }

    pub fn mark_unphased_het_cluster_as_phased(&mut self, cluster: usize) {
        self.transition_cluster(cluster, ClustType::UnphasedHet, ClustType::PhasedHet);
    }

    pub fn mark_masked_het_cluster_as_phased(&mut self, cluster: usize) {
        self.transition_cluster(cluster, ClustType::MaskedHet, ClustType::PhasedHet);
    }

    #[inline]
    pub fn allele1(&self, marker: usize) -> u8 {
        read_allele(&self.markers, &self.hap1, marker)
    }

    #[inline]
    pub fn allele2(&self, marker: usize) -> u8 {
        read_allele(&self.markers, &self.hap2, marker)
    }

    #[inline]
    pub fn set_allele1(&mut self, marker: usize, allele: u8) {
        write_allele(&self.markers, &mut self.hap1, marker, allele);
    }

    #[inline]
    pub fn set_allele2(&mut self, marker: usize, allele: u8) {
        write_allele(&self.markers, &mut self.hap2, marker, allele);
    }

    pub fn swap_haps(&mut self, start: usize, end: usize) {
        let start_bit = self.markers.cum_hap_bits(start) as usize;
        let end_bit = self.markers.cum_hap_bits(end) as usize;
        BitArray::swap_bits(&mut self.hap1, &mut self.hap2, start_bit, end_bit)
            .expect("valid swap_haps range");
    }

    #[inline]
    pub fn into_haps(self) -> (BitArray, BitArray) {
        (self.hap1, self.hap2)
    }
}

#[inline]
fn read_allele(markers: &MarkerTable, hap: &BitArray, marker: usize) -> u8 {
    let start = markers.cum_hap_bits(marker) as usize;
    let bpa = markers.bits_per_allele(marker) as usize;
    if bpa == 0 {
        return 0;
    }
    if bpa == 1 {
        return u8::from(hap.get(start));
    }
    let mut al = 0u8;
    for bit in 0..bpa {
        if hap.get(start + bit) {
            al |= 1u8 << bit;
        }
    }
    al
}

#[inline]
fn write_allele(markers: &MarkerTable, hap: &mut BitArray, marker: usize, allele: u8) {
    let start = markers.cum_hap_bits(marker) as usize;
    let bpa = markers.bits_per_allele(marker) as usize;
    for bit in 0..bpa {
        hap.set_to(start + bit, ((allele >> bit) & 1) == 1);
    }
}

fn check_strictly_increasing(ia: &[usize], n_markers: usize) {
    for w in ia.windows(2) {
        assert!(w[0] < w[1], "indices not strictly increasing");
    }
    if let Some(&last) = ia.last() {
        assert!(last < n_markers, "index {last} >= n_markers ({n_markers})");
    }
}

#[allow(clippy::too_many_arguments)]
fn set_clusters(
    hap1: &[u8],
    hap2: &[u8],
    missing_gt: &[usize],
    unph_hets: &[usize],
    gen_pos: &[f64],
    max_cm: f64,
    haploid_mask: Option<&BitArray>,
    female_absent_mask: Option<&BitArray>,
    clust_type: &mut Vec<ClustType>,
    clust_type_cnt: &mut [usize; 5],
    clust_size: &mut Vec<u8>,
) {
    let n_markers = gen_pos.len();
    let mut max_clust_end = gen_pos[0] + max_cm;
    let mut prev_is_missing_or_het = false;
    let mut last_end = 0usize;
    let mut miss_idx = 0usize;
    let mut unph_idx = 0usize;
    let mut next_miss = missing_gt.get(miss_idx).copied();
    if next_miss.is_some() {
        miss_idx += 1;
    }
    let mut next_unph = unph_hets.get(unph_idx).copied();
    if next_unph.is_some() {
        unph_idx += 1;
    }
    let mut prev_type = ClustType::HomozygousGt;

    for m in 0..n_markers {
        let size = m - last_end;
        let is_miss = next_miss == Some(m);
        let is_unph = next_unph == Some(m);
        let ctype = if is_miss {
            ClustType::MissingGt
        } else if hap1[m] == hap2[m] {
            ClustType::HomozygousGt
        } else if is_unph {
            ClustType::UnphasedHet
        } else {
            ClustType::PhasedHet
        };

        if ctype == ClustType::MissingGt {
            next_miss = missing_gt.get(miss_idx).copied();
            if next_miss.is_some() {
                miss_idx += 1;
            }
        } else if ctype == ClustType::UnphasedHet {
            next_unph = unph_hets.get(unph_idx).copied();
            if next_unph.is_some() {
                unph_idx += 1;
            }
        }

        let is_missing_or_het = matches!(
            ctype,
            ClustType::MissingGt | ClustType::UnphasedHet | ClustType::PhasedHet
        );
        let pab_break = m > 0
            && (haploid_mask.is_some_and(|hm| hm.get(m) != hm.get(m - 1))
                || female_absent_mask.is_some_and(|fa| fa.get(m) != fa.get(m - 1)));
        if is_missing_or_het
            || prev_is_missing_or_het
            || pab_break
            || gen_pos[m] > max_clust_end
            || size == 255
        {
            if m > 0 {
                clust_type.push(prev_type);
                clust_type_cnt[prev_type as usize] += 1;
                clust_size.push(size as u8);
                max_clust_end = gen_pos[m] + max_cm;
                last_end = m;
            }
            prev_type = ctype;
        }
        prev_is_missing_or_het = is_missing_or_het;
    }
    clust_type.push(prev_type);
    clust_type_cnt[prev_type as usize] += 1;
    clust_size.push((n_markers - last_end) as u8);
}

/// Marker cluster view with cluster recombination probabilities
/// (`beagle5/phase/MarkerCluster.java`).
#[derive(Debug, Clone)]
pub struct MarkerCluster {
    cluster_to_end: Vec<usize>,
    unph_het_clusters: Vec<usize>,
    p_recomb: Vec<f32>,
}

impl MarkerCluster {
    pub fn empty() -> Self {
        Self {
            cluster_to_end: Vec::new(),
            unph_het_clusters: Vec::new(),
            p_recomb: Vec::new(),
        }
    }

    pub fn new(sample_phase: &SamplePhase, map_p_recomb: &[f32]) -> Self {
        let mut mc = Self::empty();
        mc.reset_from(sample_phase, map_p_recomb);
        mc
    }

    pub fn reset_from(&mut self, sample_phase: &SamplePhase, map_p_recomb: &[f32]) {
        self.reset_from_with_pab(sample_phase, map_p_recomb, None);
    }

    pub fn reset_from_with_pab(
        &mut self,
        sample_phase: &SamplePhase,
        map_p_recomb: &[f32],
        hemi_pab_masks: Option<(&BitArray, Option<&BitArray>)>,
    ) {
        let n_clusters = sample_phase.n_clusters();
        self.cluster_to_end.clear();
        self.cluster_to_end.reserve(n_clusters);
        self.unph_het_clusters.clear();
        let mut cum = 0usize;
        for c in 0..n_clusters {
            cum += sample_phase.clust_size(c);
            self.cluster_to_end.push(cum);
            if sample_phase.clust_type(c) == ClustType::UnphasedHet {
                self.unph_het_clusters.push(c);
            }
        }
        self.p_recomb.resize(n_clusters, 0.0f32);
        if n_clusters > 0 {
            self.p_recomb[0] = 0.0f32;
            let mut start = self.cluster_to_end[0];
            for j in 1..n_clusters {
                let end = self.cluster_to_end[j];
                let is_pab_break = hemi_pab_masks.is_some_and(|(hm, fa_opt)| {
                    start > 0
                        && (hm.get(start) != hm.get(start - 1)
                            || fa_opt.is_some_and(|fa| fa.get(start) != fa.get(start - 1)))
                });
                if is_pab_break {
                    self.p_recomb[j] = 1.0f32;
                } else {
                    let mut p_no_recomb = 1.0f32;
                    for &pr in &map_p_recomb[start..end] {
                        p_no_recomb *= 1.0f32 - pr;
                    }
                    self.p_recomb[j] = 1.0f32 - p_no_recomb;
                }
                start = end;
            }
        }
    }

    #[inline]
    pub fn n_clusters(&self) -> usize {
        self.cluster_to_end.len()
    }

    #[inline]
    pub fn cluster_start(&self, index: usize) -> usize {
        if index == 0 {
            0
        } else {
            self.cluster_to_end[index - 1]
        }
    }

    #[inline]
    pub fn cluster_end(&self, index: usize) -> usize {
        self.cluster_to_end[index]
    }

    #[inline]
    pub fn p_recomb(&self) -> &[f32] {
        &self.p_recomb
    }

    #[inline]
    pub fn unphased_het_clusters(&self) -> &[usize] {
        &self.unph_het_clusters
    }
}

/// Swap-rate accumulator (`beagle5/phase/SwapRate.java`).
#[derive(Debug, Default)]
pub struct SwapRate {
    n_swaps: u64,
    n_unph_hets: u64,
}

impl SwapRate {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn increment(&mut self, n_unph_hets: usize, n_swaps: usize) {
        self.n_swaps += n_swaps as u64;
        self.n_unph_hets += n_unph_hets as u64;
    }

    pub fn get_and_reset(&mut self) -> f64 {
        let swaps = std::mem::take(&mut self.n_swaps);
        let unph = std::mem::take(&mut self.n_unph_hets);
        if unph == 0 {
            0.0
        } else {
            (swaps as f64) / (unph as f64)
        }
    }
}

/// Current estimated phased genotypes for all target samples at Stage 1 markers
/// (`beagle5/phase/EstPhase.java`).
#[derive(Debug, Clone)]
pub struct EstPhase {
    fpd: Arc<FixedPhaseData>,
    samples: Vec<SamplePhase>,
}

impl EstPhase {
    pub fn new(fpd: Arc<FixedPhaseData>, seed: u64) -> Self {
        let samples = PbwtPhaser::init_phase(&fpd, seed);
        Self { fpd, samples }
    }

    #[inline]
    pub fn fpd(&self) -> &FixedPhaseData {
        &self.fpd
    }

    #[inline]
    pub fn fpd_arc(&self) -> &Arc<FixedPhaseData> {
        &self.fpd
    }

    #[inline]
    pub fn get(&self, sample: usize) -> &SamplePhase {
        &self.samples[sample]
    }

    #[inline]
    pub fn get_mut(&mut self, sample: usize) -> &mut SamplePhase {
        &mut self.samples[sample]
    }

    #[inline]
    pub fn samples(&self) -> &[SamplePhase] {
        &self.samples
    }

    #[inline]
    pub fn samples_mut(&mut self) -> &mut [SamplePhase] {
        &mut self.samples
    }

    pub fn into_phased_haps(self) -> Result<HaplotypeMatrix> {
        let markers = self.fpd.stage1_targ_gt.markers_arc().clone();
        let samples = self.fpd.stage1_targ_gt.samples_arc().clone();
        let haps: Vec<BitArray> = if self.samples.len() >= 1024 {
            self.samples
                .into_par_iter()
                .flat_map_iter(|sp| {
                    let (h1, h2) = sp.into_haps();
                    [h1, h2]
                })
                .collect()
        } else {
            let mut haps = Vec::with_capacity(self.samples.len() * 2);
            for sp in self.samples {
                let (h1, h2) = sp.into_haps();
                haps.push(h1);
                haps.push(h2);
            }
            haps
        };
        HaplotypeMatrix::from_haps(markers, samples, haps)
    }

    pub fn phased_haps_with_ref(&self) -> Result<HaplotypeMatrix> {
        let n_targ = self.samples.len();
        let n_ref_haps = self
            .fpd
            .stage1_xref_gt
            .as_ref()
            .map_or(0, HaplotypeMatrix::n_haps);
        let total_haps = n_targ * 2 + n_ref_haps;
        let haps = if n_targ >= 1024 {
            let mut haps = Vec::with_capacity(total_haps);
            haps.par_extend(
                self.samples
                    .par_iter()
                    .flat_map_iter(|sp| [sp.hap1().clone(), sp.hap2().clone()]),
            );
            if let Some(ref ref_haps) = self.fpd.stage1_xref_gt {
                haps.par_extend(
                    (0..n_ref_haps)
                        .into_par_iter()
                        .map(|h| ref_haps.hap_bits(h).clone()),
                );
            }
            haps
        } else {
            let mut haps = Vec::with_capacity(total_haps);
            for sp in &self.samples {
                haps.push(sp.hap1().clone());
                haps.push(sp.hap2().clone());
            }
            if let Some(ref ref_haps) = self.fpd.stage1_xref_gt {
                for h in 0..n_ref_haps {
                    haps.push(ref_haps.hap_bits(h).clone());
                }
            }
            haps
        };
        HaplotypeMatrix::from_ref_haps(
            self.fpd.stage1_targ_gt.markers_arc().clone(),
            self.fpd.stage1_all_samples.clone(),
            haps,
        )
    }
}

/// Mutable iteration state and HMM parameters (`beagle5/phase/PhaseData.java`).
#[derive(Debug)]
pub struct PhaseData {
    est_phase: EstPhase,
    seed: u64,
    it: usize,
    lr_threshold: f32,
    recomb_intensity: f32,
    p_recomb: Vec<f32>,
    p_mismatch: f32,
    pub swap_rate: SwapRate,
}

impl PhaseData {
    pub fn new(fpd: Arc<FixedPhaseData>, seed: u64) -> Result<Self> {
        let recomb_intensity = 0.04f32 * fpd.config.ne / (fpd.n_bio_haps as f32);
        let mut p_recomb = fpd.stage1_map.p_recomb(recomb_intensity)?;
        apply_non_recomb_mask(&fpd, &mut p_recomb);
        let p_mismatch = match fpd.config.err {
            Some(e) if e > 0.0 => e,
            _ => Config::li_stephens_p_mismatch(fpd.n_bio_haps),
        };
        let lr_threshold = Self::compute_lr_threshold(&fpd.config, 0);
        let est_phase = EstPhase::new(fpd, seed);
        Ok(Self {
            est_phase,
            seed,
            it: 0,
            lr_threshold,
            recomb_intensity,
            p_recomb,
            p_mismatch,
            swap_rate: SwapRate::new(),
        })
    }

    pub fn compute_lr_threshold(config: &Config, it: usize) -> f32 {
        let n_burnin = config.burnin;
        let n_its_m1 = config.iterations.saturating_sub(1);
        if it < n_burnin {
            f32::INFINITY
        } else if n_its_m1 == 0 || it >= n_its_m1 + n_burnin {
            1.0f32
        } else {
            let last_val = 4.0f64;
            let exp = (n_its_m1 - (it - n_burnin)) as f64 / (n_its_m1 as f64);
            let base = (config.initial_lr as f64) / last_val;
            (last_val * base.powf(exp)) as f32
        }
    }

    #[inline]
    pub fn recomb_intensity(&self) -> f32 {
        self.recomb_intensity
    }

    pub fn update_recomb_intensity(&mut self, recomb_intensity: f32) -> Result<()> {
        anyhow::ensure!(
            recomb_intensity.is_finite() && recomb_intensity > 0.0,
            "invalid recomb_intensity: {recomb_intensity}"
        );
        self.recomb_intensity = recomb_intensity;
        let mut p_recomb = self.stage1_map().p_recomb(recomb_intensity)?;
        apply_non_recomb_mask(self.fpd(), &mut p_recomb);
        self.p_recomb = p_recomb;
        Ok(())
    }

    #[inline]
    pub fn stage1_map(&self) -> &MarkerMap {
        &self.est_phase.fpd().stage1_map
    }

    #[inline]
    pub fn p_recomb(&self) -> &[f32] {
        &self.p_recomb
    }

    #[inline]
    pub fn p_mismatch(&self) -> f32 {
        self.p_mismatch
    }

    pub fn update_p_mismatch(&mut self, p_mismatch: f32) {
        assert!(p_mismatch.is_finite() && (0.0..=1.0).contains(&p_mismatch));
        self.p_mismatch = p_mismatch;
    }

    #[inline]
    pub fn increment_it(&mut self) {
        self.it += 1;
        self.lr_threshold = Self::compute_lr_threshold(&self.est_phase.fpd().config, self.it);
    }

    #[inline]
    pub fn it(&self) -> usize {
        self.it
    }

    pub fn advance_to_first_phasing_it(&mut self) {
        let n_burnin = self.est_phase.fpd().config.burnin;
        if self.it < n_burnin {
            self.it = n_burnin;
            self.lr_threshold = Self::compute_lr_threshold(&self.est_phase.fpd().config, self.it);
        }
    }

    #[inline]
    pub fn fpd(&self) -> &FixedPhaseData {
        self.est_phase.fpd()
    }

    #[inline]
    pub fn est_phase(&self) -> &EstPhase {
        &self.est_phase
    }

    #[inline]
    pub fn est_phase_mut(&mut self) -> &mut EstPhase {
        &mut self.est_phase
    }

    #[inline]
    pub fn lr_threshold(&self) -> f32 {
        self.lr_threshold
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed.wrapping_add(self.it as u64)
    }

    #[inline]
    pub fn split_for_baum(&mut self) -> (&mut [SamplePhase], &mut SwapRate, &[f32], f32, f32) {
        (
            self.est_phase.samples_mut(),
            &mut self.swap_rate,
            &self.p_recomb,
            self.p_mismatch,
            self.lr_threshold,
        )
    }

    #[inline]
    pub fn into_phased_haps(self) -> Result<HaplotypeMatrix> {
        self.est_phase.into_phased_haps()
    }
}

fn apply_non_recomb_mask(fpd: &FixedPhaseData, p_recomb: &mut [f32]) {
    if fpd.stage1_all_non_recomb {
        p_recomb.fill(0.0f32);
    } else if let Some(ref mask) = fpd.stage1_non_recomb_mask {
        for (m, pr) in p_recomb.iter_mut().enumerate().skip(1) {
            if mask.get(m - 1) && mask.get(m) {
                *pr = 0.0f32;
            }
        }
    }
}
