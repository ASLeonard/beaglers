//! Immutable per-window phasing data, Stage 1 vs Stage 2 marker split,
//! and overlap splicing (`beagle5/phase/FixedPhaseData.java`).

use crate::ibs2::Ibs2;
use anyhow::{Result, bail};
use beaglers_core::{
    BitArray, CarrierList, Config, HaplotypeMatrix, JavaRng, MarkerMap, MarkerTable, Pedigree,
    RefPanel, RefRecord, Steps, TargetGT, Window,
};
use rayon::prelude::*;
use std::sync::Arc;

const MAX_HIFREQ_PROP: f32 = 0.75;

/// Immutable data for phasing a marker window (`beagle5/phase/FixedPhaseData.java`).
#[derive(Debug, Clone)]
pub struct FixedPhaseData {
    pub config: Config,
    pub ped: Pedigree,
    pub window_index: usize,

    pub map: MarkerMap,
    pub stage1_steps: Steps,
    pub targ_gt: TargetGT,
    pub restricted_ref_gt: Option<RefPanel>,
    pub overlap: usize,

    pub stage1_map: MarkerMap,
    pub ibs_step: f32,
    pub stage1_targ_gt: TargetGT,
    pub stage1_ref_gt: Option<RefPanel>,
    pub stage1_xref_gt: Option<HaplotypeMatrix>,
    pub stage1_maf: Vec<f32>,
    pub stage1_overlap: usize,
    pub stage1_ibs2: Ibs2,

    pub n_haps: usize,
    pub carriers: Vec<Vec<CarrierList>>,

    pub stage1_to_2: Vec<usize>,
    pub prev_stage1_marker: Vec<usize>,
    pub prev_stage1_wt: Vec<f32>,
}

impl FixedPhaseData {
    pub fn new(
        config: &Config,
        ped: &Pedigree,
        window: &Window,
        phased_overlap: Option<Arc<HaplotypeMatrix>>,
    ) -> Result<Self> {
        let base_targ_gt = window
            .targ_gt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Window {} has no target genotypes", window.window_index))?;

        let n_targ_markers = base_targ_gt.n_markers();
        if n_targ_markers < 2 {
            bail!("FixedPhaseData requires at least 2 target markers, got {n_targ_markers}");
        }

        let map = MarkerMap::create(&window.gen_map, base_targ_gt.markers())?;
        let overlap = phased_overlap.as_ref().map_or(0, |ov| ov.n_markers());
        let targ_gt = match phased_overlap {
            Some(ov) if ov.n_markers() > 0 => {
                check_overlap(base_targ_gt, &ov)?;
                base_targ_gt.clone().with_spliced_overlap(ov)?
            }
            _ => base_targ_gt.clone(),
        };

        let restricted_ref_gt = window.restrict_ref_gt.clone();
        let n_ref_haps = window.ref_gt.as_ref().map_or(0, |r| r.n_haps());
        let n_haps = base_targ_gt.n_haps() + n_ref_haps;

        let n_ref_samples = window.ref_gt.as_ref().map_or(0, |r| r.n_samples());
        let total_samples = base_targ_gt.n_samples() + n_ref_samples;
        let max_carriers = 3usize.max(((total_samples as f64) * (config.rare as f64)).floor() as usize);
        let mut rare_carriers =
            base_targ_gt.carriers(max_carriers, restricted_ref_gt.as_ref());

        let hi_freq_ind: Vec<usize> = (0..rare_carriers.len())
            .into_par_iter()
            .filter(|&m| {
                rare_carriers[m]
                    .iter()
                    .filter(|c| **c == CarrierList::HighFreq)
                    .count()
                    > 1
            })
            .collect();

        let (
            stage1_map,
            ibs_step,
            stage1_steps,
            stage1_targ_gt,
            stage1_ref_gt,
            stage1_xref_gt,
            stage1_overlap,
            stage1_to_2,
            prev_stage1_marker,
            prev_stage1_wt,
        ) = if hi_freq_ind.len() < 2
            || (hi_freq_ind.len() as f32) > MAX_HIFREQ_PROP * (n_targ_markers as f32)
        {
            let all_ind: Vec<usize> = (0..n_targ_markers).collect();
            for row in &mut rare_carriers {
                row.fill(CarrierList::HighFreq);
            }
            let s1_map = map.clone();
            let step = config.step_scale * median_diff(s1_map.gen_pos());
            let steps = Steps::new(s1_map.clone(), step)?;
            let s1_targ = targ_gt.clone();
            let s1_ref = restricted_ref_gt.clone();
            let s1_xref = s1_ref
                .as_ref()
                .map(ref_panel_to_haplotype_matrix)
                .transpose()?;
            let prev_mkr: Vec<usize> = (0..n_targ_markers).collect();
            let prev_wt = vec![1.0f32; n_targ_markers];
            (
                s1_map, step, steps, s1_targ, s1_ref, s1_xref, overlap, all_ind, prev_mkr, prev_wt,
            )
        } else {
            let hi_freq_markers = Arc::new(targ_gt.markers().restrict(&hi_freq_ind)?);
            let s1_map = map.restrict(&hi_freq_ind)?;
            let step = config.step_scale * median_diff(s1_map.gen_pos());
            let steps = Steps::new(s1_map.clone(), step)?;
            let s1_targ = restrict_target_gt(&targ_gt, hi_freq_markers.clone(), &hi_freq_ind)?;
            let s1_ref = match &restricted_ref_gt {
                Some(r) => Some(r.restrict(hi_freq_markers, &hi_freq_ind)?),
                None => None,
            };
            let s1_xref = s1_ref
                .as_ref()
                .map(ref_panel_to_haplotype_matrix)
                .transpose()?;
            let s1_overlap = stage1_targ_overlap(overlap, &hi_freq_ind);
            let prev_mkr = compute_prev_stage1_marker(n_targ_markers, &hi_freq_ind);
            let prev_wt = compute_prev_wt(map.gen_pos(), &hi_freq_ind);
            (
                s1_map,
                step,
                steps,
                s1_targ,
                s1_ref,
                s1_xref,
                s1_overlap,
                hi_freq_ind,
                prev_mkr,
                prev_wt,
            )
        };

        let max_maf_haps = 10_000;
        let stage1_maf = compute_maf(
            stage1_ref_gt.as_ref(),
            &stage1_targ_gt,
            max_maf_haps,
            config.seed,
        );
        let stage1_ibs2 = Ibs2::new(&stage1_targ_gt, &stage1_map, &stage1_maf);

        Ok(Self {
            config: config.clone(),
            ped: ped.clone(),
            window_index: window.window_index,
            map,
            stage1_steps,
            targ_gt,
            restricted_ref_gt,
            overlap,
            stage1_map,
            ibs_step,
            stage1_targ_gt,
            stage1_ref_gt,
            stage1_xref_gt,
            stage1_maf,
            stage1_overlap,
            stage1_ibs2,
            n_haps,
            carriers: rare_carriers,
            stage1_to_2,
            prev_stage1_marker,
            prev_stage1_wt,
        })
    }

    #[inline]
    pub fn is_low_freq(&self, marker: usize, allele: usize) -> bool {
        self.carriers[marker][allele] != CarrierList::HighFreq
    }

    /// Returns `true` if every target genotype (respecting spliced overlap) is
    /// phased and has no missing alleles.
    pub fn is_targ_fully_phased(&self) -> bool {
        let n_m = self.targ_gt.n_markers();
        let n_s = self.targ_gt.n_samples();
        let n_h = self.targ_gt.n_haps();
        for m in 0..n_m {
            for s in 0..n_s {
                if !self.targ_gt.is_phased(m, s) {
                    return false;
                }
            }
            for h in 0..n_h {
                if self.targ_gt.allele(m, h) < 0 {
                    return false;
                }
            }
        }
        true
    }
}

fn check_overlap(targ: &TargetGT, ov: &HaplotypeMatrix) -> Result<()> {
    if targ.samples().ids() != ov.samples().ids() {
        bail!("phased_overlap samples do not match window target samples");
    }
    if ov.n_markers() > targ.n_markers() {
        bail!(
            "phased_overlap markers ({}) > target markers ({})",
            ov.n_markers(),
            targ.n_markers()
        );
    }
    for m in 0..ov.n_markers() {
        if ov.markers().chrom_idx(m) != targ.markers().chrom_idx(m)
            || ov.markers().pos(m) != targ.markers().pos(m)
            || ov.markers().alleles_raw(m) != targ.markers().alleles_raw(m)
        {
            bail!("phased_overlap marker {m} does not match target marker");
        }
    }
    Ok(())
}

/// Restricts `TargetGT` to strictly increasing marker `indices`, copying spliced
/// overlap alleles and phase flags directly.
pub fn restrict_target_gt(
    targ_gt: &TargetGT,
    restricted_markers: Arc<MarkerTable>,
    indices: &[usize],
) -> Result<TargetGT> {
    let n_new = indices.len();
    let n_samples = targ_gt.n_samples();
    let n_haps = targ_gt.n_haps();
    let mut alleles = Vec::with_capacity(n_new * n_haps);
    let mut phased = BitArray::new(n_new * n_samples);

    for (new_m, &old_m) in indices.iter().enumerate() {
        for h in 0..n_haps {
            alleles.push(targ_gt.allele(old_m, h));
        }
        for s in 0..n_samples {
            if targ_gt.is_phased(old_m, s) {
                phased.set(new_m * n_samples + s);
            }
        }
    }
    TargetGT::new(restricted_markers, targ_gt.samples_arc().clone(), alleles, phased)
}

/// Converts a phased `RefPanel` into haplotype-major `HaplotypeMatrix` (`XRefGT`).
pub fn ref_panel_to_haplotype_matrix(ref_gt: &RefPanel) -> Result<HaplotypeMatrix> {
    let n_markers = ref_gt.n_markers();
    let n_haps = ref_gt.n_haps();
    let total_bits = ref_gt.markers().total_hap_bits() as usize;

    let all_non_allele_coded = (0..n_markers)
        .all(|m| !matches!(ref_gt.record(m), RefRecord::AlleleCoded { .. }));

    let haps = if all_non_allele_coded {
        (0..n_haps)
            .into_par_iter()
            .map(|h| {
                let mut ba = BitArray::new(total_bits);
                for m in 0..n_markers {
                    let start_bit = ref_gt.markers().cum_hap_bits(m) as usize;
                    let bpa = ref_gt.markers().bits_per_allele(m) as usize;
                    let al = ref_gt.allele(m, h);
                    for bit in 0..bpa {
                        if ((al >> bit) & 1) == 1 {
                            ba.set(start_bit + bit);
                        }
                    }
                }
                ba
            })
            .collect()
    } else {
        let mut haps = vec![BitArray::new(total_bits); n_haps];
        for m in 0..n_markers {
            let start_bit = ref_gt.markers().cum_hap_bits(m) as usize;
            let bpa = ref_gt.markers().bits_per_allele(m) as usize;
            if bpa == 0 {
                continue;
            }
            match ref_gt.record(m) {
                RefRecord::AlleleCoded {
                    major_allele,
                    minor_haps,
                } => {
                    if *major_allele != 0 {
                        for ba in &mut haps {
                            set_bits(ba, start_bit, bpa, *major_allele);
                        }
                    }
                    for (al, carry_haps) in minor_haps.iter().enumerate() {
                        if al != (*major_allele as usize) {
                            for &h in carry_haps.iter() {
                                let ba = &mut haps[h as usize];
                                if *major_allele != 0 {
                                    clear_bits(ba, start_bit, bpa);
                                }
                                set_bits(ba, start_bit, bpa, al as u8);
                            }
                        }
                    }
                }
                _ => {
                    for (h, ba) in haps.iter_mut().enumerate() {
                        let al = ref_gt.allele(m, h);
                        set_bits(ba, start_bit, bpa, al);
                    }
                }
            }
        }
        haps
    };

    HaplotypeMatrix::from_haps(
        ref_gt.markers_arc().clone(),
        ref_gt.samples_arc().clone(),
        haps,
    )
}

#[inline]
fn set_bits(ba: &mut BitArray, start_bit: usize, bpa: usize, al: u8) {
    if bpa == 1 {
        if (al & 1) == 1 {
            ba.set(start_bit);
        }
    } else {
        for bit in 0..bpa {
            if ((al >> bit) & 1) == 1 {
                ba.set(start_bit + bit);
            }
        }
    }
}

#[inline]
fn clear_bits(ba: &mut BitArray, start_bit: usize, bpa: usize) {
    for bit in 0..bpa {
        ba.clear(start_bit + bit);
    }
}

fn median_diff(da: &[f64]) -> f32 {
    let mut diffs: Vec<f64> = (1..da.len())
        .into_par_iter()
        .map(|j| da[j] - da[j - 1])
        .collect();
    diffs.par_sort_unstable_by(f64::total_cmp);
    let n = diffs.len();
    0.5f32 * ((diffs[(n - 1) >> 1] + diffs[n >> 1]) as f32)
}

fn compute_maf(
    opt_ref_gt: Option<&RefPanel>,
    targ_gt: &TargetGT,
    max_haps: usize,
    seed: i64,
) -> Vec<f32> {
    let mut rng = JavaRng::new(seed);
    let targ_haps = rand_haps(targ_gt.n_haps(), max_haps, &mut rng);
    let ref_haps = if targ_haps.len() < max_haps {
        if let Some(ref_gt) = opt_ref_gt {
            let max_ref_haps = max_haps - targ_haps.len();
            rand_haps(ref_gt.n_haps(), max_ref_haps, &mut rng)
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    (0..targ_gt.n_markers())
        .into_par_iter()
        .map(|m| marker_maf(targ_gt, opt_ref_gt, &targ_haps, &ref_haps, m))
        .collect()
}

fn rand_haps(n_haps: usize, max_haps: usize, rng: &mut JavaRng) -> Vec<usize> {
    let mut ia: Vec<usize> = (0..n_haps).collect();
    if n_haps > max_haps {
        rng.shuffle_prefix(&mut ia, max_haps);
        ia.truncate(max_haps);
        ia.sort_unstable();
    }
    ia
}

fn marker_maf(
    gt: &TargetGT,
    opt_ref_gt: Option<&RefPanel>,
    targ_haps: &[usize],
    ref_haps: &[usize],
    m: usize,
) -> f32 {
    let n_alleles = gt.markers().n_alleles(m) as usize;
    let mut mod_cnts = vec![0usize; n_alleles + 1];
    for &h in targ_haps {
        let idx = (gt.allele(m, h) + 1) as usize;
        mod_cnts[idx] += 1;
    }
    if let Some(ref_gt) = opt_ref_gt
        && !ref_haps.is_empty()
    {
        for &h in ref_haps {
            let idx = (ref_gt.allele(m, h) + 1) as usize;
            mod_cnts[idx] += 1;
        }
    }
    mod_cnts[0] = 0; // zero-out missing count
    mod_cnts.sort_unstable();
    let den: usize = mod_cnts[1..].iter().sum();
    if den == 0 {
        0.0
    } else {
        (mod_cnts[mod_cnts.len() - 2] as f64 / den as f64) as f32
    }
}

fn stage1_targ_overlap(overlap: usize, hi_freq_mkrs: &[usize]) -> usize {
    if overlap == 0 {
        return 0;
    }
    hi_freq_mkrs.partition_point(|&m| m < overlap)
}

fn compute_prev_stage1_marker(n_markers: usize, stage1_indices: &[usize]) -> Vec<usize> {
    let mut mkr_a = vec![0usize; n_markers];
    let n_hi_freq = stage1_indices.len();
    let mut start = stage1_indices[1];
    for (j, &end) in stage1_indices.iter().enumerate().skip(2) {
        mkr_a[start..end].fill(j - 1);
        start = end;
    }
    mkr_a[start..n_markers].fill(n_hi_freq - 1);
    mkr_a
}

fn compute_prev_wt(gen_pos: &[f64], marker_indices: &[usize]) -> Vec<f32> {
    let mut prev_wt = vec![1.0f32; gen_pos.len()];
    let mut start = marker_indices[0];
    for &end in &marker_indices[1..] {
        let pos_a = gen_pos[start];
        let pos_b = gen_pos[end];
        let d = pos_b - pos_a;
        prev_wt[start] = 1.0f32;
        for m in (start + 1)..end {
            prev_wt[m] = ((pos_b - gen_pos[m]) / d) as f32;
        }
        start = end;
    }
    prev_wt
}
