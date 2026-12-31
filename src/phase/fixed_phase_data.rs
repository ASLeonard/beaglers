//! Immutable per-window phasing data, Stage 1 vs Stage 2 marker split,
//! and overlap splicing (`beagle5/phase/FixedPhaseData.java`).

use crate::phase::ibs2::Ibs2;
use anyhow::{Result, bail};
use crate::core::{
    BitArray, CarrierList, Config, HaplotypeMatrix, MarkerMap, Pedigree, RefPanel, RefRecord,
    SampleTable, Steps, TargetGT, Window, shuffle_prefix,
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
    pub stage1_all_samples: Arc<SampleTable>,
    pub stage1_maf: Vec<f32>,
    pub stage1_overlap: usize,
    pub stage1_ibs2: Ibs2,

    pub n_haps: usize,
    pub n_bio_haps: usize,
    pub targ_haploid_mask: Option<BitArray>,
    pub targ_all_haploid: bool,
    pub unphase_hemi_stage1_overlap: bool,
    pub stage1_haploid_mask: Option<BitArray>,
    pub stage1_all_haploid: bool,
    pub stage1_step_haploid: Option<BitArray>,
    pub targ_female_absent_mask: Option<BitArray>,
    pub stage1_female_absent_mask: Option<BitArray>,
    pub stage1_all_female_absent: bool,
    pub stage1_step_female_absent: Option<BitArray>,
    pub targ_all_1n_mask: Option<BitArray>,
    pub stage1_all_1n_mask: Option<BitArray>,
    pub stage1_all_1n: bool,
    pub stage1_step_all_1n: Option<BitArray>,
    pub stage1_non_recomb_mask: Option<BitArray>,
    pub stage1_all_non_recomb: bool,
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
        let mut targ_gt = match phased_overlap {
            Some(ov) if ov.n_markers() > 0 => {
                check_overlap(base_targ_gt, &ov)?;
                base_targ_gt.clone().with_spliced_overlap(ov)?
            }
            _ => base_targ_gt.clone(),
        };
        if !config.haploid_regions.is_empty() {
            targ_gt.sanitize_haploid_regions(&config.haploid_regions);
        }

        let restricted_ref_gt = if let Some(ref r) = window.restrict_ref_gt {
            if config.haploid_regions.has_any_configured() {
                let mut r_prep = r.clone();
                r_prep.prepare_for_haploid(&config.haploid_regions)?;
                Some(r_prep)
            } else {
                Some(r.clone())
            }
        } else {
            None
        };
        let n_ref_haps = restricted_ref_gt.as_ref().map_or_else(
            || window.ref_gt.as_ref().map_or(0, |r| r.n_haps()),
            |r| r.n_haps(),
        );
        let n_haps = base_targ_gt.n_haps() + n_ref_haps;

        let targ_masks = config.haploid_regions.marker_masks(base_targ_gt.markers());
        let (targ_haploid_mask, targ_all_haploid) = match targ_masks.haploid {
            Some((mask, all_hap)) => (Some(mask), all_hap),
            None => (None, false),
        };
        let targ_female_absent_mask = targ_masks.female_absent.map(|(mask, _)| mask);
        let targ_all_1n_mask = targ_masks.all_1n.map(|(mask, _)| mask);
        let unphase_hemi_stage1_overlap = overlap > 0
            && (base_targ_gt.samples().any_hemizygous() || targ_all_1n_mask.is_some())
            && targ_haploid_mask
                .as_ref()
                .is_some_and(|hm| !(0..overlap).any(|m| hm.get(m)));

        let n_ref_samples = restricted_ref_gt.as_ref().map_or(0, |r| r.n_samples());
        let total_samples = base_targ_gt.n_samples() + n_ref_samples;
        let max_carriers = 3usize.max(((total_samples as f64) * (config.rare as f64)).floor() as usize);
        let mut rare_carriers = base_targ_gt.carriers_with_mask(
            max_carriers,
            restricted_ref_gt.as_ref(),
            targ_female_absent_mask.as_ref(),
        );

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
            stage1_targ_gt,
            stage1_ref_gt,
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
            (
                map.clone(),
                targ_gt.clone(),
                restricted_ref_gt.clone(),
                overlap,
                all_ind,
                (0..n_targ_markers).collect(),
                vec![1.0f32; n_targ_markers],
            )
        } else {
            let hi_freq_markers = Arc::new(targ_gt.markers().restrict(&hi_freq_ind)?);
            let s1_ref = restricted_ref_gt
                .as_ref()
                .map(|r| r.restrict(hi_freq_markers.clone(), &hi_freq_ind))
                .transpose()?;
            let prev_mkr = compute_prev_stage1_marker(n_targ_markers, &hi_freq_ind);
            let prev_wt = compute_prev_wt(map.gen_pos(), &hi_freq_ind);
            (
                map.restrict(&hi_freq_ind)?,
                targ_gt.restrict_markers(hi_freq_markers, &hi_freq_ind)?,
                s1_ref,
                stage1_targ_overlap(overlap, &hi_freq_ind),
                hi_freq_ind,
                prev_mkr,
                prev_wt,
            )
        };
        let ibs_step = config.step_scale * median_diff(stage1_map.gen_pos());
        let stage1_steps = Steps::new(stage1_map.clone(), ibs_step)?;
        let stage1_xref_gt = stage1_ref_gt
            .as_ref()
            .map(ref_panel_to_haplotype_matrix)
            .transpose()?;

        let s1_masks = config
            .haploid_regions
            .marker_masks(stage1_targ_gt.markers());
        let (stage1_haploid_mask, stage1_all_haploid) = match s1_masks.haploid {
            Some((mask, all_hap)) => (Some(mask), all_hap),
            None => (None, false),
        };
        let (stage1_female_absent_mask, stage1_all_female_absent) = match s1_masks.female_absent {
            Some((mask, all_fa)) => (Some(mask), all_fa),
            None => (None, false),
        };
        let (stage1_all_1n_mask, stage1_all_1n) = match s1_masks.all_1n {
            Some((mask, is_all)) => (Some(mask), is_all),
            None => (None, false),
        };
        let (stage1_non_recomb_mask, stage1_all_non_recomb) = match s1_masks.non_recombinant {
            Some((mask, all_nr)) => (Some(mask), all_nr),
            None => (None, false),
        };
        let build_step_all_mask = |m_mask: &BitArray| -> BitArray {
            let n_steps = stage1_steps.len();
            let mut s_mask = BitArray::new(n_steps);
            for step in 0..n_steps {
                let s0 = stage1_steps.start(step);
                let s1 = stage1_steps.end(step);
                if s0 < s1 && (s0..s1).all(|m| m_mask.get(m)) {
                    s_mask.set(step);
                }
            }
            s_mask
        };
        let stage1_step_haploid = stage1_haploid_mask.as_ref().map(build_step_all_mask);
        let stage1_step_female_absent = stage1_female_absent_mask.as_ref().map(build_step_all_mask);
        let stage1_step_all_1n = stage1_all_1n_mask.as_ref().map(build_step_all_mask);
        let n_bio_haps = if stage1_all_female_absent {
            (stage1_targ_gt
                .samples()
                .n_bio_haps_for_site_all1n(true, true, false)
                + n_ref_haps)
                .max(1)
        } else if stage1_all_1n {
            (stage1_targ_gt
                .samples()
                .n_bio_haps_for_site_all1n(true, false, true)
                + n_ref_haps)
                .max(1)
        } else if stage1_all_haploid {
            (stage1_targ_gt.samples().n_bio_haps(true) + n_ref_haps).max(1)
        } else {
            n_haps.max(1)
        };

        let max_maf_haps = 10_000;
        let stage1_maf = compute_maf(
            stage1_ref_gt.as_ref(),
            &stage1_targ_gt,
            stage1_haploid_mask.as_ref(),
            stage1_female_absent_mask.as_ref(),
            stage1_all_1n_mask.as_ref(),
            max_maf_haps,
            config.seed,
        );
        let stage1_all_samples = match &stage1_xref_gt {
            Some(ref_haps) => Arc::new(stage1_targ_gt.samples().combine(ref_haps.samples())?),
            None => stage1_targ_gt.samples_arc().clone(),
        };
        let ibs2_exclude: Option<Vec<bool>> = if stage1_all_haploid {
            let s = stage1_targ_gt.samples();
            Some(
                (0..s.len())
                    .map(|idx| {
                        s.is_site_absent(idx, stage1_all_female_absent)
                            || s.is_site_hemizygous_all1n(
                                idx,
                                true,
                                stage1_all_female_absent,
                                stage1_all_1n,
                            )
                    })
                    .collect(),
            )
        } else {
            None
        };
        let stage1_ibs2 = Ibs2::new_for_steps_filtered(
            &stage1_targ_gt,
            &stage1_map,
            &stage1_maf,
            &stage1_steps,
            ibs2_exclude.as_deref(),
        );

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
            stage1_all_samples,
            stage1_maf,
            stage1_overlap,
            stage1_ibs2,
            n_haps,
            n_bio_haps,
            targ_haploid_mask,
            targ_all_haploid,
            unphase_hemi_stage1_overlap,
            stage1_haploid_mask,
            stage1_all_haploid,
            stage1_step_haploid,
            targ_female_absent_mask,
            stage1_female_absent_mask,
            stage1_all_female_absent,
            stage1_step_female_absent,
            targ_all_1n_mask,
            stage1_all_1n_mask,
            stage1_all_1n,
            stage1_step_all_1n,
            stage1_non_recomb_mask,
            stage1_all_non_recomb,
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

    #[inline]
    pub fn is_stage1_marker_haploid(&self, marker: usize) -> bool {
        self.stage1_haploid_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_stage1_hemi_haploid(&self, marker: usize, sample: usize) -> bool {
        self.stage1_targ_gt.samples().is_site_hemizygous_all1n(
            sample,
            self.is_stage1_marker_haploid(marker),
            self.is_stage1_marker_female_absent(marker),
            self.is_stage1_marker_all_1n(marker),
        )
    }

    #[inline]
    pub fn is_stage1_marker_female_absent(&self, marker: usize) -> bool {
        self.stage1_female_absent_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_stage1_marker_all_1n(&self, marker: usize) -> bool {
        self.stage1_all_1n_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_stage1_sample_absent(&self, marker: usize, sample: usize) -> bool {
        self.is_stage1_marker_female_absent(marker) && self.stage1_targ_gt.samples().is_female(sample)
    }

    #[inline]
    pub fn is_stage1_marker_non_recomb(&self, marker: usize) -> bool {
        self.stage1_non_recomb_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_stage1_all_non_recomb(&self) -> bool {
        self.stage1_all_non_recomb
    }

    #[inline]
    pub fn is_targ_marker_haploid(&self, marker: usize) -> bool {
        self.targ_haploid_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_targ_marker_female_absent(&self, marker: usize) -> bool {
        self.targ_female_absent_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_targ_marker_all_1n(&self, marker: usize) -> bool {
        self.targ_all_1n_mask
            .as_ref()
            .is_some_and(|mask| mask.get(marker))
    }

    #[inline]
    pub fn is_targ_sample_absent(&self, marker: usize, sample: usize) -> bool {
        self.is_targ_marker_female_absent(marker) && self.targ_gt.samples().is_female(sample)
    }

    #[inline]
    pub fn is_targ_hemi_haploid(&self, marker: usize, sample: usize) -> bool {
        self.targ_gt.samples().is_site_hemizygous_all1n(
            sample,
            self.is_targ_marker_haploid(marker),
            self.is_targ_marker_female_absent(marker),
            self.is_targ_marker_all_1n(marker),
        )
    }

    #[inline]
    pub fn is_stage1_step_haploid(&self, step: usize) -> bool {
        self.stage1_step_haploid
            .as_ref()
            .is_some_and(|mask| mask.get(step))
    }

    #[inline]
    pub fn is_stage1_step_female_absent(&self, step: usize) -> bool {
        self.stage1_step_female_absent
            .as_ref()
            .is_some_and(|mask| mask.get(step))
    }

    #[inline]
    pub fn is_stage1_step_all_1n(&self, step: usize) -> bool {
        self.stage1_step_all_1n
            .as_ref()
            .is_some_and(|mask| mask.get(step))
    }

    /// Maps a combined sample index `0..(n_targ_samples + n_ref_samples)` to its haplotype range
    /// inside `all_haps` (`0..n_haps`), honoring compacted `0n`/`1n`/`2n` reference panel ploidy.
    #[inline]
    pub fn sample_hap_range_in_all_haps(&self, sample: usize) -> std::ops::Range<usize> {
        let n_targ_samples = self.targ_gt.n_samples();
        if sample < n_targ_samples {
            (sample << 1)..((sample << 1) + 2)
        } else if let Some(ref ref_gt) = self.stage1_ref_gt {
            let n_targ_haps = self.targ_gt.n_haps();
            let r = ref_gt.sample_hap_range(sample - n_targ_samples);
            (n_targ_haps + r.start)..(n_targ_haps + r.end)
        } else {
            0..0
        }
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

    HaplotypeMatrix::from_ref_haps(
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
    haploid_mask: Option<&BitArray>,
    female_absent_mask: Option<&BitArray>,
    all_1n_mask: Option<&BitArray>,
    max_haps: usize,
    seed: u64,
) -> Vec<f32> {
    let mut rng = fastrand::Rng::with_seed(seed);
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
        .map(|m| {
            let is_hap = haploid_mask.is_some_and(|mask| mask.get(m));
            let is_fa = female_absent_mask.is_some_and(|mask| mask.get(m));
            let is_all_1n = all_1n_mask.is_some_and(|mask| mask.get(m));
            marker_maf(
                targ_gt,
                opt_ref_gt,
                &targ_haps,
                &ref_haps,
                m,
                is_hap,
                is_fa,
                is_all_1n,
            )
        })
        .collect()
}

fn rand_haps(n_haps: usize, max_haps: usize, rng: &mut fastrand::Rng) -> Vec<usize> {
    let mut ia: Vec<usize> = (0..n_haps).collect();
    if n_haps > max_haps {
        shuffle_prefix(rng, &mut ia, max_haps);
        ia.truncate(max_haps);
        ia.sort_unstable();
    }
    ia
}

#[allow(clippy::too_many_arguments)]
fn marker_maf(
    gt: &TargetGT,
    opt_ref_gt: Option<&RefPanel>,
    targ_haps: &[usize],
    ref_haps: &[usize],
    m: usize,
    is_haploid_marker: bool,
    is_female_absent: bool,
    is_all_1n: bool,
) -> f32 {
    let n_alleles = gt.markers().n_alleles(m) as usize;
    let mut mod_cnts = vec![0usize; n_alleles + 1];
    let samples = gt.samples();
    let skip_odd_hemi = is_haploid_marker && (samples.any_hemizygous() || is_female_absent || is_all_1n);
    for &h in targ_haps {
        let s = h >> 1;
        if is_female_absent && samples.is_female(s) {
            continue;
        }
        if skip_odd_hemi
            && (h & 1) == 1
            && (is_female_absent || is_all_1n || samples.is_hemizygous(s))
        {
            continue;
        }
        let idx = (gt.allele(m, h) + 1) as usize;
        mod_cnts[idx] += 1;
    }
    if let Some(ref_gt) = opt_ref_gt
        && !ref_haps.is_empty()
    {
        let skip_ref = is_haploid_marker && ref_gt.has_haploid_skip_mask(is_female_absent);
        for &h in ref_haps {
            if skip_ref && ref_gt.is_hap_skipped_at_haploid(h, is_female_absent) {
                continue;
            }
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
