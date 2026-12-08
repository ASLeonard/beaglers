//! Input data and marker clustering for genotype imputation,
//! matching `beagle5/imp/ImpData.java`.

use crate::imp::haplotype_coder::{ClusterSeqs, HaplotypeCoder, HaplotypeCoderScratch};
use anyhow::{Result, bail};
use crate::core::{
    Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, RefPanel, RefRecord,
    SampleTable, Window, profiler,
};
use rayon::prelude::*;
use std::sync::Arc;

const MIN_CM_DIST: f64 = 1e-7;

/// Immutable imputation input data for a single sliding window (`beagle5/imp/ImpData.java`).
pub struct ImpData<'a> {
    config: &'a Config,
    marker_indices: &'a MarkerIndices,
    ref_gt: &'a RefPanel,
    phased_targ: &'a HaplotypeMatrix,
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
    n_haps: usize,
}

impl<'a> ImpData<'a> {
    /// Constructs `ImpData` from `config`, `window`, and `phased_targ`.
    pub fn new(
        config: &'a Config,
        window: &'a Window,
        phased_targ: &'a HaplotypeMatrix,
    ) -> Result<Self> {
        Self::new_with_total_targ_haps(config, window, phased_targ, phased_targ.n_haps())
    }

    /// Constructs `ImpData` for a target sample chunk while computing the global
    /// Li & Stephens error probability against `total_targ_haps` (matching unchunked runs).
    pub fn new_with_total_targ_haps(
        config: &'a Config,
        window: &'a Window,
        phased_targ: &'a HaplotypeMatrix,
        total_targ_haps: usize,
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
        let block_end = targ_block_end(ref_gt, targ_to_ref);
        let targ_clust_start_end = targ_clust_start_end(&targ_pos, &block_end, config.cluster);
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
        let n_haps = n_ref_haps + n_targ_haps;
        let global_n_haps = n_ref_haps + total_targ_haps.max(n_targ_haps);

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
        let err_prob = compute_err_probs(config.err(global_n_haps), &targ_clust_start_end);
        let p_recomb = compute_p_recomb(config.ne, n_ref_haps, &pos);
        let weight = compute_weights(ref_gt.markers(), &ref_cluster_start, &ref_cluster_end, map)?;

        Ok(Self {
            config,
            marker_indices: &window.indices,
            ref_gt,
            phased_targ,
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
            n_haps,
        })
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
    pub fn pos(&self, cluster: usize) -> f64 {
        self.pos[cluster]
    }

    #[inline]
    pub fn cluster_gen_pos(&self, cluster: usize) -> f64 {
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

fn targ_block_end(ref_gt: &RefPanel, targ_to_ref: &[usize]) -> Vec<usize> {
    let mut list = Vec::with_capacity((targ_to_ref.len() >> 2).max(1));
    let mut last_block: Option<(u32, Arc<[u16]>)> = None;
    for (j, &ref_idx) in targ_to_ref.iter().enumerate() {
        if let RefRecord::SeqCoded {
            block_id,
            hap_to_seq,
            ..
        } = ref_gt.record(ref_idx)
        {
            match &last_block {
                Some((prev_id, prev_h2s)) => {
                    if *block_id != *prev_id
                        || (!Arc::ptr_eq(hap_to_seq, prev_h2s)
                            && hap_to_seq.as_ref() != prev_h2s.as_ref())
                    {
                        list.push(j);
                        last_block = Some((*block_id, Arc::clone(hap_to_seq)));
                    }
                }
                None => {
                    last_block = Some((*block_id, Arc::clone(hap_to_seq)));
                }
            }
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
    let c = -(0.04 * (ne as f64) / (n_haps as f64));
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
