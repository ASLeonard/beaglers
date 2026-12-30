//! Input data and marker clustering for genotype imputation,
//! matching `beagle5/imp/ImpData.java`.

use crate::imp::haplotype_coder::{ClusterSeqs, HaplotypeCoder, HaplotypeCoderScratch};
use anyhow::{Result, bail};
use crate::core::{
    BitArray, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel, RefRecord,
    SampleTable, Window, profiler,
};
use rayon::prelude::*;

const MIN_CM_DIST: f64 = 1e-7;

/// Immutable imputation input data for a single sliding window (`beagle5/imp/ImpData.java`).
pub struct ImpData<'a> {
    config: &'a Config,
    marker_indices: &'a MarkerIndices,
    ref_gt: &'a RefPanel,
    phased_targ: &'a HaplotypeMatrix,
    targ_gv: Option<&'a crate::gl::GenotypeValues>,
    targ_clust_start_end: Vec<usize>,
    ref_cluster_start: Vec<usize>,
    ref_cluster_end: Vec<usize>,
    hap_to_seq: Vec<ClusterSeqs>,
    err_prob: Vec<f32>,
    pos: Vec<f64>,
    p_recomb: Vec<f32>,
    weight: Vec<f32>,
    n_clusters: usize,
    n_ref_haps: usize,
    n_targ_haps: usize,
    n_input_targ_haps: usize,
    n_diploid_cohort_haps: usize,
    n_haploid_cohort_haps: usize,
    n_msy_cohort_haps: usize,
    n_all_1n_cohort_haps: usize,
    ref_haploid_mask: Option<BitArray>,
    all_ref_haploid: bool,
    ref_female_absent_mask: Option<BitArray>,
    all_ref_female_absent: bool,
    ref_all_1n_mask: Option<BitArray>,
    all_ref_all_1n: bool,
    ref_non_recomb_mask: Option<BitArray>,
    all_non_recombinant: bool,
    pab_cluster_break: Option<BitArray>,
    fa_cluster_break: Option<BitArray>,
    cluster_haploid: Option<BitArray>,
    all_targ_haploid: bool,
    has_hemizygous_haploid_sites: bool,
    has_female_absent_sites: bool,
    has_all_1n_sites: bool,
    n_haps: usize,
}

impl<'a> ImpData<'a> {
    /// Constructs `ImpData` from `config`, `window`, and `phased_targ`.
    pub fn new(
        config: &'a Config,
        window: &'a Window,
        phased_targ: &'a HaplotypeMatrix,
    ) -> Result<Self> {
        Self::new_with_cohort_samples(config, window, phased_targ, phased_targ.samples())
    }

    /// Constructs `ImpData` for a target sample chunk. Stage 2 emission error and
    /// recombination probabilities scale strictly with `n_ref_haps`, making imputation
    /// invariant to `--sample-chunk` and target cohort size.
    pub fn new_with_total_targ_haps(
        config: &'a Config,
        window: &'a Window,
        phased_targ: &'a HaplotypeMatrix,
        _total_targ_haps: usize,
    ) -> Result<Self> {
        Self::new_with_cohort_samples(config, window, phased_targ, phased_targ.samples())
    }

    /// Constructs `ImpData` with cohort-wide sample ploidy/sex metadata for biological QC scaling.
    pub fn new_with_cohort_samples(
        config: &'a Config,
        window: &'a Window,
        phased_targ: &'a HaplotypeMatrix,
        cohort_samples: &SampleTable,
    ) -> Result<Self> {
        let _prof = profiler::guard_imp_setup();
        let ref_gt = window
            .ref_gt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ImpData requires window.ref_gt to be present"))?;
        if ref_gt.n_markers() == 0 {
            bail!("ImpData: reference panel has 0 markers");
        }
        if ref_gt.n_haps() == 0 {
            bail!("ImpData: reference panel has 0 haplotypes");
        }
        if phased_targ.n_markers() == 0 {
            bail!("ImpData: target haplotype matrix has 0 markers");
        }
        if phased_targ.n_haps() == 0 {
            bail!("ImpData: target haplotype matrix has 0 haplotypes");
        }

        if let Some(ref tg) = window.targ_gt {
            if !tg.markers().same_markers(phased_targ.markers()) {
                bail!("ImpData: inconsistent markers between window.targ_gt and phased_targ");
            }
            if tg.samples().ids() != phased_targ.samples().ids() {
                bail!("ImpData: inconsistent samples between window.targ_gt and phased_targ");
            }
        } else if let Some(ref gl) = window.targ_gl {
            if !gl.markers().same_markers(phased_targ.markers()) {
                bail!("ImpData: inconsistent markers between window.targ_gl and phased_targ");
            }
            if gl.samples().ids() != phased_targ.samples().ids() {
                bail!("ImpData: inconsistent samples between window.targ_gl and phased_targ");
            }
        }

        let owned_restrict;
        let restrict_ref = match window.restrict_ref_gt.as_ref() {
            Some(r) => {
                if !r.markers().same_markers(phased_targ.markers()) {
                    bail!("ImpData: inconsistent markers between restrict_ref_gt and phased_targ");
                }
                r
            }
            None => {
                owned_restrict = ref_gt.restrict(
                    phased_targ.markers_arc().clone(),
                    &window.indices.targ_to_marker,
                )?;
                &owned_restrict
            }
        };

        let map = window.gen_map.as_ref();
        let targ_to_ref = &window.indices.targ_to_marker;
        let targ_pos = cum_pos(phased_targ.markers(), map)?;
        let targ_clust_start_end = if config.cluster <= 0.0 {
            (0..=targ_pos.len()).collect()
        } else {
            let block_end = targ_block_end(
                ref_gt,
                targ_to_ref,
                phased_targ.markers(),
                &config.haploid_regions,
            );
            targ_clust_start_end(&targ_pos, &block_end, config.cluster)
        };
        let pos = mid_pos(&targ_pos, &targ_clust_start_end);
        let n_clusters = targ_clust_start_end.len() - 1;
        let n_ref_haps = ref_gt.n_haps();
        let n_targ_haps = phased_targ.n_haps();
        let n_input_targ_haps = phased_targ
            .samples()
            .is_diploid_slice()
            .iter()
            .map(|&d| if d { 2usize } else { 1usize })
            .sum();
        let n_diploid_cohort_haps = cohort_samples.n_bio_haps(false);
        let n_haploid_cohort_haps = cohort_samples.n_bio_haps(true);
        let n_msy_cohort_haps = cohort_samples.n_bio_haps_for_site_all1n(true, true, false);
        let n_all_1n_cohort_haps = cohort_samples.n_bio_haps_for_site_all1n(true, false, true);
        let ref_masks = config.haploid_regions.marker_masks(ref_gt.markers());
        let (ref_haploid_mask, all_ref_haploid) = match ref_masks.haploid {
            Some((mask, all_hap)) => (Some(mask), all_hap),
            None => (None, false),
        };
        let (ref_female_absent_mask, all_ref_female_absent) = match ref_masks.female_absent {
            Some((mask, all_fa)) => (Some(mask), all_fa),
            None => (None, false),
        };
        let (ref_all_1n_mask, all_ref_all_1n) = match ref_masks.all_1n {
            Some((mask, is_all)) => (Some(mask), is_all),
            None => (None, false),
        };
        let (ref_non_recomb_mask, all_non_recombinant) = match ref_masks.non_recombinant {
            Some((mask, all_nr)) => (Some(mask), all_nr),
            None => (None, false),
        };
        let all_targ_haploid = config
            .haploid_regions
            .marker_mask(phased_targ.markers())
            .is_some_and(|(_, all)| all);
        let has_hemizygous_haploid_sites =
            ref_haploid_mask.is_some() && cohort_samples.any_hemizygous();
        let has_female_absent_sites = ref_female_absent_mask.is_some();
        let has_all_1n_sites = ref_all_1n_mask.is_some();
        let n_haps = n_ref_haps + n_targ_haps;

        let coder = HaplotypeCoder::new(restrict_ref, phased_targ)?;
        let hap_to_seq: Vec<ClusterSeqs> = (0..n_clusters)
            .into_par_iter()
            .map_init(HaplotypeCoderScratch::default, |scratch, c| {
                coder.run_with_scratch(
                    targ_clust_start_end[c],
                    targ_clust_start_end[c + 1],
                    scratch,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let ref_cluster_start: Vec<usize> = (0..n_clusters)
            .map(|c| targ_to_ref[targ_clust_start_end[c]])
            .collect();
        let ref_cluster_end: Vec<usize> = (0..n_clusters)
            .map(|c| targ_to_ref[targ_clust_start_end[c + 1] - 1] + 1)
            .collect();
        // Stage 2 copies strictly from n_ref_haps; do not scale err by target batch size.
        let err_prob = compute_err_probs(config.err(n_ref_haps), &targ_clust_start_end);
        let mut p_recomb = compute_p_recomb(config.ne, n_ref_haps, &pos);
        let (pab_cluster_break, fa_cluster_break, cluster_haploid) = if ref_haploid_mask.is_some()
        {
            let n_bio_x_ref_haps = if ref_gt.is_compacted() {
                n_ref_haps
            } else {
                ref_gt.samples().n_bio_haps_for_site(true, false).max(1)
            };
            let c_x = -0.04 * (0.75 * config.ne as f64) / (n_bio_x_ref_haps as f64);
            let mut ch = BitArray::new(n_clusters);
            let mut pab: Option<BitArray> = None;
            let mut fa_break: Option<BitArray> = None;
            let mut prev_props = config.haploid_regions.props_at(
                ref_gt.markers().chrom_idx(ref_cluster_start[0]),
                ref_gt.markers().pos(ref_cluster_start[0]),
            );
            if prev_props.is_some() {
                ch.set(0);
            }
            for c in 1..n_clusters {
                let rm = ref_cluster_start[c];
                let cur_props = config
                    .haploid_regions
                    .props_at(ref_gt.markers().chrom_idx(rm), ref_gt.markers().pos(rm));
                if cur_props.is_some() {
                    ch.set(c);
                }
                if cur_props != prev_props {
                    pab.get_or_insert_with(|| BitArray::new(n_clusters)).set(c);
                    p_recomb[c] = 1.0;
                }
                if cur_props.is_some_and(|p| p.is_female_absent())
                    != prev_props.is_some_and(|p| p.is_female_absent())
                {
                    fa_break
                        .get_or_insert_with(|| BitArray::new(n_clusters))
                        .set(c);
                }
                if prev_props.is_some_and(|p| !p.recombinant)
                    && cur_props.is_some_and(|p| !p.recombinant)
                {
                    p_recomb[c] = 0.0;
                } else if prev_props
                    .is_some_and(|p| p.recombinant && !p.is_female_absent() && !p.is_all_1n())
                    && cur_props
                        .is_some_and(|p| p.recombinant && !p.is_female_absent() && !p.is_all_1n())
                {
                    p_recomb[c] = -((c_x * (pos[c] - pos[c - 1])).exp_m1()) as f32;
                }
                prev_props = cur_props;
            }
            (pab, fa_break, Some(ch))
        } else {
            (None, None, None)
        };
        let weight = compute_weights(ref_gt.markers(), &ref_cluster_start, &ref_cluster_end, map)?;

        Ok(Self {
            config,
            marker_indices: &window.indices,
            ref_gt,
            phased_targ,
            targ_gv: None,
            targ_clust_start_end,
            ref_cluster_start,
            ref_cluster_end,
            hap_to_seq,
            err_prob,
            pos,
            p_recomb,
            weight,
            n_clusters,
            n_ref_haps,
            n_targ_haps,
            n_input_targ_haps,
            n_diploid_cohort_haps,
            n_haploid_cohort_haps,
            n_msy_cohort_haps,
            n_all_1n_cohort_haps,
            ref_haploid_mask,
            all_ref_haploid,
            ref_female_absent_mask,
            all_ref_female_absent,
            ref_all_1n_mask,
            all_ref_all_1n,
            ref_non_recomb_mask,
            all_non_recombinant,
            pab_cluster_break,
            fa_cluster_break,
            cluster_haploid,
            all_targ_haploid,
            has_hemizygous_haploid_sites,
            has_female_absent_sites,
            has_all_1n_sites,
            n_haps,
        })
    }

    /// Attaches target GL posterior `GenotypeValues` so typed markers preserve continuous
    /// posteriors (`DS`, `AP1`/`AP2`, `GP`, `AF`, `DR2`) during `ImpLS` emission.
    pub fn with_targ_gv(mut self, targ_gv: Option<&'a crate::gl::GenotypeValues>) -> Result<Self> {
        if let Some(gv) = targ_gv {
            if gv.n_markers() != self.phased_targ.n_markers() {
                bail!(
                    "ImpData: targ_gv.n_markers() ({}) != phased_targ.n_markers() ({})",
                    gv.n_markers(),
                    self.phased_targ.n_markers()
                );
            }
            if gv.n_samples() != self.phased_targ.n_samples() {
                bail!(
                    "ImpData: targ_gv.n_samples() ({}) != phased_targ.n_samples() ({})",
                    gv.n_samples(),
                    self.phased_targ.n_samples()
                );
            }
        }
        self.targ_gv = targ_gv;
        Ok(self)
    }

    #[inline]
    pub fn targ_gv(&self) -> Option<&'a crate::gl::GenotypeValues> {
        self.targ_gv
    }

    #[inline]
    pub fn phased_targ(&self) -> &'a HaplotypeMatrix {
        self.phased_targ
    }

    #[inline]
    pub fn is_ref_marker_haploid(&self, ref_marker: usize) -> bool {
        self.ref_haploid_mask
            .as_ref()
            .is_some_and(|m| m.get(ref_marker))
    }

    #[inline]
    pub fn is_ref_marker_female_absent(&self, ref_marker: usize) -> bool {
        self.ref_female_absent_mask
            .as_ref()
            .is_some_and(|m| m.get(ref_marker))
    }

    #[inline]
    pub fn is_all_ref_female_absent(&self) -> bool {
        self.all_ref_female_absent
    }

    #[inline]
    pub fn has_female_absent_sites(&self) -> bool {
        self.has_female_absent_sites
    }

    #[inline]
    pub fn is_ref_marker_all_1n(&self, ref_marker: usize) -> bool {
        self.ref_all_1n_mask
            .as_ref()
            .is_some_and(|m| m.get(ref_marker))
    }

    #[inline]
    pub fn is_all_ref_all_1n(&self) -> bool {
        self.all_ref_all_1n
    }

    #[inline]
    pub fn has_all_1n_sites(&self) -> bool {
        self.has_all_1n_sites
    }

    #[inline]
    pub fn is_ref_marker_non_recomb(&self, ref_marker: usize) -> bool {
        self.ref_non_recomb_mask
            .as_ref()
            .is_some_and(|m| m.get(ref_marker))
    }

    #[inline]
    pub fn is_all_non_recombinant(&self) -> bool {
        self.all_non_recombinant
    }

    #[inline]
    pub fn is_all_ref_haploid(&self) -> bool {
        self.all_ref_haploid
    }

    #[inline]
    pub fn is_fa_cluster_break(&self, cluster: usize) -> bool {
        self.fa_cluster_break
            .as_ref()
            .is_some_and(|m| m.get(cluster))
    }

    /// Returns `true` when every reference marker covered by `active` (including flanking subcluster
    /// boundaries) lies inside a haploid region.
    #[inline]
    pub fn are_active_clusters_purely_haploid(&self, active: std::ops::Range<usize>) -> bool {
        let Some(ref hm) = self.ref_haploid_mask else {
            return false;
        };
        if active.is_empty() {
            return true;
        }
        let lo = self.ref_cluster_start[active.start.saturating_sub(1)];
        let hi_c = active.end.min(self.n_clusters.saturating_sub(1));
        let hi = self.ref_cluster_end[hi_c];
        (lo..hi).all(|m| hm.get(m))
    }

    #[inline]
    pub fn has_pab_cluster_breaks(&self) -> bool {
        self.pab_cluster_break.is_some()
    }

    #[inline]
    pub fn is_pab_cluster_break(&self, cluster: usize) -> bool {
        self.pab_cluster_break
            .as_ref()
            .is_some_and(|m| m.get(cluster))
    }

    #[inline]
    pub fn is_cluster_haploid(&self, cluster: usize) -> bool {
        self.cluster_haploid
            .as_ref()
            .is_some_and(|m| m.get(cluster))
    }

    #[inline]
    pub fn n_bio_haps_for_ref_marker(&self, ref_marker: usize) -> usize {
        if self.is_ref_marker_female_absent(ref_marker) {
            self.n_msy_cohort_haps
        } else if self.is_ref_marker_all_1n(ref_marker) {
            self.n_all_1n_cohort_haps
        } else if self.is_ref_marker_haploid(ref_marker) {
            self.n_haploid_cohort_haps
        } else {
            self.n_diploid_cohort_haps
        }
    }

    #[inline]
    pub fn has_hemizygous_haploid_sites(&self) -> bool {
        self.has_hemizygous_haploid_sites || self.has_female_absent_sites || self.has_all_1n_sites
    }

    #[inline]
    pub fn is_all_targ_haploid(&self) -> bool {
        self.all_targ_haploid
    }

    #[inline]
    pub fn config(&self) -> &'a Config {
        self.config
    }

    #[inline]
    pub fn marker_indices(&self) -> &'a MarkerIndices {
        self.marker_indices
    }

    #[inline]
    pub fn ref_gt(&self) -> &'a RefPanel {
        self.ref_gt
    }

    #[inline]
    pub fn targ_gt(&self) -> &'a HaplotypeMatrix {
        self.phased_targ
    }

    #[inline]
    pub fn targ_cluster_start(&self, cluster: usize) -> usize {
        self.targ_clust_start_end[cluster]
    }

    #[inline]
    pub fn targ_cluster_end(&self, cluster: usize) -> usize {
        self.targ_clust_start_end[cluster + 1]
    }

    #[inline]
    pub fn ref_cluster_start(&self, cluster: usize) -> usize {
        self.ref_cluster_start[cluster]
    }

    #[inline]
    pub fn ref_cluster_end(&self, cluster: usize) -> usize {
        self.ref_cluster_end[cluster]
    }

    #[inline]
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// Returns `true` when every cluster spans exactly one target marker (`--cluster 0`).
    #[inline]
    pub fn is_single_marker_clusters(&self) -> bool {
        self.n_clusters == self.phased_targ.n_markers()
    }

    #[inline]
    pub fn targ_samples(&self) -> &'a SampleTable {
        self.phased_targ.samples()
    }

    #[inline]
    pub fn n_targ_samples(&self) -> usize {
        self.phased_targ.n_samples()
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        self.n_haps
    }

    #[inline]
    pub fn n_ref_haps(&self) -> usize {
        self.n_ref_haps
    }

    #[inline]
    pub fn n_targ_haps(&self) -> usize {
        self.n_targ_haps
    }

    #[inline]
    pub fn n_input_targ_haps(&self) -> usize {
        self.n_input_targ_haps
    }

    #[inline]
    pub fn allele(&self, cluster: usize, hap: usize) -> usize {
        self.hap_to_seq[cluster].get(hap)
    }

    #[inline]
    pub fn hap_to_seq(&self, cluster: usize) -> &ClusterSeqs {
        &self.hap_to_seq[cluster]
    }

    #[inline]
    pub fn err_prob(&self, cluster: usize) -> f32 {
        self.err_prob[cluster]
    }

    #[inline]
    pub fn err_probs_slice(&self) -> &[f32] {
        &self.err_prob
    }

    #[inline]
    pub fn pos(&self, cluster: usize) -> f64 {
        self.pos[cluster]
    }

    #[inline]
    pub fn positions(&self) -> &[f64] {
        &self.pos
    }

    #[inline]
    pub fn p_recomb(&self, cluster: usize) -> f32 {
        self.p_recomb[cluster]
    }

    #[inline]
    pub fn p_recomb_slice(&self) -> &[f32] {
        &self.p_recomb
    }

    #[inline]
    pub fn weight(&self, ref_marker: usize) -> f64 {
        self.weight[ref_marker] as f64
    }

    #[inline]
    pub fn weight_f32(&self, ref_marker: usize) -> f32 {
        let w = self.weight[ref_marker];
        debug_assert!(!w.is_nan(), "weight queried for in-cluster marker {ref_marker}");
        w
    }
}

fn cum_pos(markers: &MarkerTable, map: &GeneticMap) -> Result<Vec<f64>> {
    let n = markers.len();
    let mut cum_pos = Vec::with_capacity(n);
    let mut last_gen_pos = map.gen_pos(markers.chrom_idx(0), markers.pos(0))?;
    cum_pos.push(0.0_f64);
    for j in 1..n {
        let gen_pos = map.gen_pos(markers.chrom_idx(j), markers.pos(j))?;
        let gen_dist = (gen_pos - last_gen_pos).abs().max(MIN_CM_DIST);
        cum_pos.push(cum_pos[j - 1] + gen_dist);
        last_gen_pos = gen_pos;
    }
    Ok(cum_pos)
}

fn targ_block_end(
    ref_gt: &RefPanel,
    targ_to_ref: &[usize],
    targ_markers: &MarkerTable,
    haploid_regions: &crate::core::HaploidRegions,
) -> Vec<usize> {
    let mut list = Vec::with_capacity((targ_to_ref.len() >> 2).max(1));
    let mut prev_ref_idx: Option<usize> = None;
    let check_haploid = !haploid_regions.is_empty();
    let mut prev_props = if check_haploid && !targ_markers.is_empty() {
        haploid_regions.props_at(targ_markers.chrom_idx(0), targ_markers.pos(0))
    } else {
        None
    };
    for (j, &ref_idx) in targ_to_ref.iter().enumerate() {
        let mut broke = false;
        if check_haploid && j > 0 {
            let cur_props =
                haploid_regions.props_at(targ_markers.chrom_idx(j), targ_markers.pos(j));
            if cur_props != prev_props {
                list.push(j);
                broke = true;
            }
            prev_props = cur_props;
        }
        let rec = ref_gt.record(ref_idx);
        if matches!(rec, RefRecord::SeqCoded { .. }) {
            if !broke
                && let Some(prev) = prev_ref_idx
                && !rec.same_seq_block(ref_gt.record(prev))
            {
                list.push(j);
            }
            prev_ref_idx = Some(ref_idx);
        }
    }
    list.push(targ_to_ref.len());
    list
}

fn targ_clust_start_end(
    raw_pos: &[f64],
    targ_block_end: &[usize],
    cluster_dist: f32,
) -> Vec<usize> {
    let mut clust_start_end = Vec::with_capacity(raw_pos.len() + 1);
    clust_start_end.push(0);
    let cluster_dist_f64 = cluster_dist as f64;
    for &block_end in targ_block_end {
        let clust_start = *clust_start_end.last().unwrap();
        let mut start_pos = raw_pos[clust_start];
        for (m, &pos) in raw_pos.iter().enumerate().take(block_end).skip(clust_start + 1) {
            if (pos - start_pos) > cluster_dist_f64 {
                clust_start_end.push(m);
                start_pos = pos;
            }
        }
        clust_start_end.push(block_end);
    }
    clust_start_end
}

fn mid_pos(pos: &[f64], start_end: &[usize]) -> Vec<f64> {
    (1..start_end.len())
        .map(|j| f64::midpoint(pos[start_end[j - 1]], pos[start_end[j] - 1]))
        .collect()
}

fn compute_err_probs(err_rate: f32, start_end: &[usize]) -> Vec<f32> {
    const MAX_ERR_PROB: f32 = 0.5;
    (0..start_end.len() - 1)
        .map(|j| (err_rate * ((start_end[j + 1] - start_end[j]) as f32)).min(MAX_ERR_PROB))
        .collect()
}

fn compute_p_recomb(ne: f32, n_haps: usize, pos: &[f64]) -> Vec<f32> {
    let mut p_recomb = vec![0.0f32; pos.len()];
    let c = -0.04 * (ne as f64) / (n_haps as f64);
    for j in 1..p_recomb.len() {
        p_recomb[j] = -((c * (pos[j] - pos[j - 1])).exp_m1()) as f32;
    }
    p_recomb
}

fn compute_weights(
    ref_markers: &MarkerTable,
    ref_cluster_start: &[usize],
    ref_cluster_end: &[usize],
    map: &GeneticMap,
) -> Result<Vec<f32>> {
    let cum_pos = cum_pos(ref_markers, map)?;
    let n_clust_m1 = ref_cluster_start.len() - 1;
    let mut wts = vec![f32::NAN; cum_pos.len()];
    for j in 0..n_clust_m1 {
        let end = ref_cluster_end[j];
        let next_start = ref_cluster_start[j + 1];
        let next_start_pos = cum_pos[next_start];
        let total_length = next_start_pos - cum_pos[end - 1];
        for m in end..next_start {
            wts[m] = ((next_start_pos - cum_pos[m]) / total_length) as f32;
        }
    }
    Ok(wts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{ChromIds, MarkerTable, SampleTable};
    use std::sync::Arc;

    fn build_imp_fixture(seq_coded: bool) -> (Window, HaplotypeMatrix) {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let mut markers = MarkerTable::new();
        markers.push(chr, 100, -1, "m0", "A", &["G"], None).unwrap();
        markers.push(chr, 200, -1, "m1", "C", &["T"], None).unwrap();
        markers.push(chr, 300, -1, "m2", "G", &["A"], None).unwrap();
        let markers = Arc::new(markers);

        let ref_samples = Arc::new(
            SampleTable::all_diploid(vec!["r0".into(), "r1".into()]).unwrap(),
        );
        let records = if seq_coded {
            vec![
                RefRecord::SeqCoded {
                    block_id: 0,
                    hap_to_seq: Arc::from([0u16, 1, 0, 1]),
                    seq_to_allele: Box::new([0u8, 1]),
                },
                RefRecord::SeqCoded {
                    block_id: 1,
                    hap_to_seq: Arc::from([0u16, 1, 1, 0]),
                    seq_to_allele: Box::new([0u8, 1]),
                },
                RefRecord::SeqCoded {
                    block_id: 2,
                    hap_to_seq: Arc::from([1u16, 0, 0, 1]),
                    seq_to_allele: Box::new([0u8, 1]),
                },
            ]
        } else {
            vec![
                RefRecord::dense_from_alleles(2, &[0, 1, 0, 1]),
                RefRecord::dense_from_alleles(2, &[0, 1, 1, 0]),
                RefRecord::dense_from_alleles(2, &[1, 0, 0, 1]),
            ]
        };
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        let targ_samples = Arc::new(SampleTable::all_diploid(vec!["t0".into()]).unwrap());
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &[0, 1, 1, 0, 0, 1])
                .unwrap();
        let indices = MarkerIndices::new(&[true, true, true], 3, 0).unwrap();
        let gen_map = Arc::new(GeneticMap::default());
        let window = Window::new(
            gen_map,
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();
        (window, phased_targ)
    }

    #[test]
    fn cluster_zero_yields_per_marker_clusters_even_across_seq_blocks() {
        let (window_seq, targ) = build_imp_fixture(true);
        let cfg_zero = Config::default();
        assert_eq!(cfg_zero.cluster, 0.0);
        let imp_zero = ImpData::new(&cfg_zero, &window_seq, &targ).unwrap();
        assert_eq!(imp_zero.n_clusters(), 3);

        // With positive cluster diameter, SeqCoder3 block boundaries force clusters
        // even when markers are closer than 0.005 cM.
        let cfg_pos = Config {
            cluster: 0.005,
            ..Default::default()
        };
        let imp_seq_pos = ImpData::new(&cfg_pos, &window_seq, &targ).unwrap();
        assert_eq!(imp_seq_pos.n_clusters(), 3);

        let (window_dense, targ_dense) = build_imp_fixture(false);
        let imp_dense_pos = ImpData::new(&cfg_pos, &window_dense, &targ_dense).unwrap();
        assert_eq!(imp_dense_pos.n_clusters(), 1);
    }

    #[test]
    fn stage2_err_and_recomb_are_invariant_to_target_batch_size() {
        let (window, targ) = build_imp_fixture(false);
        let cfg = Config::default();
        let small_batch = ImpData::new_with_total_targ_haps(&cfg, &window, &targ, 10).unwrap();
        let biobank_batch =
            ImpData::new_with_total_targ_haps(&cfg, &window, &targ, 1_600_000).unwrap();

        for c in 0..small_batch.n_clusters() {
            assert_eq!(small_batch.err_prob(c), biobank_batch.err_prob(c));
            assert_eq!(small_batch.p_recomb(c), biobank_batch.p_recomb(c));
        }
    }
}
