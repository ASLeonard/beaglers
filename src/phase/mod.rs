//! Beagle 5.5 phasing engine (`PhaseLS`: `PbwtDivUpdater`, `PhaseBaum2`, `EM`, and `Stage2Baum`).

pub mod em;
pub mod fixed_phase_data;
pub mod hmm;
pub mod ibs2;
pub mod pbwt;
pub mod phase_baum2;
pub mod phase_data;
pub mod phase_ibs;
pub mod phase_states;
pub mod stage2;

pub use em::{HmmParamData, ParamEstimates, PhaseLS};
pub use fixed_phase_data::FixedPhaseData;
pub use ibs2::{Ibs2, Ibs2Markers, Ibs2Sets, SampleSeg};
pub use pbwt::{FwdPbwtPhaser, PbwtDivUpdater, PbwtPhaser, PbwtRecPhaser, PbwtUpdater, RevPbwtPhaser};
pub use phase_baum2::PhaseBaum2;
pub use phase_data::{ClustType, EstPhase, MarkerCluster, PhaseData, SamplePhase, SwapRate};
pub use phase_ibs::{CodedStep, CodedSteps, HapToSeq, PbwtIbsData, PbwtPhaseIbs};
pub use phase_states::{BasicPhaseStates, CompHapSegment};
pub use stage2::{
    HmmStateProbs, LowFreqPhaseIbs, LowFreqPhaseStates, Stage2Baum, Stage2Haps,
};

use anyhow::{Result, bail};
use crate::core::{Config, HaplotypeMatrix, Pedigree, Window, profiler};
use std::sync::Arc;

/// High-level Beagle 5.5 phasing entrypoint for a single sliding window.
///
/// Runs Stage 1 (PBWT initialization + `PhaseBaum2` + optional EM parameter updates)
/// and, when low-frequency variants (`MAF < rare`) are split out, Stage 2 (`Stage2Baum`).
///
/// Returns `(phased_targ, next_phased_overlap)`, where `phased_targ` holds phased,
/// non-missing haplotypes for all target markers in `window` and `next_phased_overlap`
/// holds the `[targ_overlap_start .. targ_next_splice]` slice for splicing into the next window.
pub fn phase_window(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    phased_overlap: Option<Arc<HaplotypeMatrix>>,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(HaplotypeMatrix, Option<Arc<HaplotypeMatrix>>)> {
    match pool {
        Some(tp) => tp.install(|| phase_window_inner(config, ped, window, phased_overlap)),
        None => phase_window_inner(config, ped, window, phased_overlap),
    }
}

fn phase_window_inner(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    phased_overlap: Option<Arc<HaplotypeMatrix>>,
) -> Result<(HaplotypeMatrix, Option<Arc<HaplotypeMatrix>>)> {
    let base_targ_gt = window
        .targ_gt
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Window {} has no target genotypes", window.window_index))?;

    let n_markers = base_targ_gt.n_markers();
    if n_markers == 0 {
        bail!("Window {} has 0 target markers", window.window_index);
    }

    let mut window_rng = fastrand::Rng::with_seed(config.seed);
    let mut window_seed = 0u64;
    for _ in 0..window.window_index.max(1) {
        window_seed = window_rng.u64(..);
    }

    let phased_targ = if n_markers == 1 {
        let _prof = profiler::guard_phase_init();
        phase_single_marker(config, base_targ_gt, phased_overlap)?
    } else {
        let fpd = {
            let _prof = profiler::guard_phase_init();
            Arc::new(FixedPhaseData::new(config, ped, window, phased_overlap)?)
        };
        if fpd.is_targ_fully_phased() {
            let _prof = profiler::guard_phase_init();
            HaplotypeMatrix::from_unphased_or_phased(&fpd.targ_gt)?
        } else {
            let mut pd = {
                let _prof = profiler::guard_phase_init();
                PhaseData::new(fpd.clone(), window_seed)?
            };
            PhaseLS::phase_stage1_variants(&mut pd)?;
            if fpd.stage1_targ_gt.n_markers() == fpd.targ_gt.n_markers() {
                pd.into_phased_haps()?
            } else {
                let _prof = profiler::guard_phase_stage2();
                let stage2_haps = PhaseLS::run_stage2(&pd)?;
                stage2_haps.to_haplotype_matrix(pd.est_phase())?
            }
        }
    };

    let mi = &window.indices;
    let next_overlap = if mi.targ_next_splice > mi.targ_overlap_start {
        Some(Arc::new(
            phased_targ.restrict_markers(mi.targ_overlap_start..mi.targ_next_splice)?,
        ))
    } else {
        None
    };

    Ok((phased_targ, next_overlap))
}

fn phase_single_marker(
    config: &Config,
    targ_gt: &crate::core::TargetGT,
    phased_overlap: Option<Arc<HaplotypeMatrix>>,
) -> Result<HaplotypeMatrix> {
    if let Some(ov) = phased_overlap
        && ov.n_markers() == 1
    {
        return Ok((*ov).clone());
    }
    let samples = targ_gt.samples();
    let hap_props = config
        .haploid_regions
        .props_at(targ_gt.markers().chrom_idx(0), targ_gt.markers().pos(0));
    let is_hap = hap_props.is_some();
    let is_fa = hap_props.is_some_and(|p| p.is_female_absent());
    let is_all_1n = hap_props.is_some_and(|p| p.is_all_1n());
    let n_haps = targ_gt.n_haps();
    let n_al = targ_gt.markers().n_alleles(0) as usize;
    let mut counts = vec![0usize; n_al];
    for h in 0..n_haps {
        let s = h >> 1;
        if is_fa && samples.is_female(s) {
            continue;
        }
        if is_hap && (h & 1) == 1 && samples.is_site_hemizygous_all1n(s, true, is_fa, is_all_1n) {
            continue;
        }
        let a = targ_gt.allele(0, h);
        if a >= 0 {
            counts[a as usize] += 1;
        }
    }
    let maj = counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, c)| c)
        .map_or(0u8, |(i, _)| i as u8);
    let mut alleles = Vec::with_capacity(n_haps);
    for s in 0..targ_gt.n_samples() {
        let h1 = s << 1;
        let h2 = h1 | 1;
        let a1 = targ_gt.allele(0, h1);
        let a2 = targ_gt.allele(0, h2);
        if is_fa && samples.is_female(s) {
            alleles.push(0);
            alleles.push(0);
        } else if is_hap && samples.is_site_hemizygous_all1n(s, true, is_fa, is_all_1n) {
            let v = if a1 >= 0 && a1 == a2 { a1 as u8 } else { maj };
            alleles.push(v);
            alleles.push(v);
        } else {
            alleles.push(if a1 >= 0 { a1 as u8 } else { maj });
            alleles.push(if a2 >= 0 { a2 as u8 } else { maj });
        }
    }
    HaplotypeMatrix::from_phased_alleles(
        targ_gt.markers_arc().clone(),
        targ_gt.samples_arc().clone(),
        &alleles,
    )
}
