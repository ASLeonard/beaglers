//! High-level Beagle 4.1 GL window phasing & calling entrypoint (`gl_phase_window`).

use crate::gl::consensus::{ConsensusPhaser, GenotypeValues, HapPair, hap_pairs_to_matrix};
use crate::gl::dag::{Dag, ImmutableDag, MergeableDag};
use crate::gl::gl_view::GlView;
use crate::gl::recomb_baum::{DENSE_EXT_WINDOW_MARKERS, RestrictedDag};
use crate::gl::sampler::{
    DEFAULT_N_INIT_LEVELS, GlBaumPool, HapPairSampler, IBD_EXTEND, IBD_LENGTH,
    RecombHapPairSampler, UNPHASED_N_INIT_LEVELS, compute_recomb_rate,
};
use anyhow::{Result, bail};
use crate::core::{
    Config, GlMatrix, HaplotypeMatrix, MarkerTable, Pedigree, RefPanel, Window, profiler,
};
use rayon::prelude::*;
use std::sync::Arc;

/// Persistent across-window scratch state for `gl_phase_window_with_ctx`.
#[derive(Default)]
pub struct GlPipelineContext {
    pub baum_pool: GlBaumPool,
    pub gv_buf: Option<GenotypeValues>,
}

/// Runs Beagle 4.1 GL calling & phasing for one sliding `Window`, returning:
/// 1. Phased, GT-consistent `HaplotypeMatrix` (ready for `ImpLS` or phased output),
/// 2. `GenotypeValues` accumulating `GP`, `DS`, and best-guess `GT`,
/// 3. Optional `next_overlap: Option<HaplotypeMatrix>` for splicing into the next window.
pub fn gl_phase_window(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    overlap_haps: Option<&HaplotypeMatrix>,
) -> Result<(HaplotypeMatrix, GenotypeValues, Option<HaplotypeMatrix>)> {
    let mut ctx = GlPipelineContext::default();
    let (phased, _gv_ref, next_ov) =
        gl_phase_window_with_ctx(config, ped, window, overlap_haps, &mut ctx)?;
    let gv = ctx
        .gv_buf
        .take()
        .expect("gl_phase_window_with_ctx always populates gv_buf");
    Ok((phased, gv, next_ov))
}

/// Runs Beagle 4.1 GL calling & phasing for one sliding `Window`, reusing `ctx`
/// HMM workspaces and `GenotypeValues` backing buffers across windows.
pub fn gl_phase_window_with_ctx<'a>(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    overlap_haps: Option<&HaplotypeMatrix>,
    ctx: &'a mut GlPipelineContext,
) -> Result<(HaplotypeMatrix, &'a GenotypeValues, Option<HaplotypeMatrix>)> {
    let targ_gl = window
        .targ_gl
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("gl_phase_window requires window.targ_gl"))?;
    let n_samples = targ_gl.n_samples();
    let n_markers = targ_gl.n_markers();
    if ped.n_samples() != n_samples {
        bail!(
            "ped.n_samples() ({}) != targ_gl.n_samples() ({n_samples})",
            ped.n_samples()
        );
    }
    if let Some(ov) = overlap_haps {
        if ov.n_samples() != n_samples {
            bail!(
                "overlap_haps.n_samples() ({}) != targ_gl.n_samples() ({n_samples})",
                ov.n_samples()
            );
        }
        if ov.n_markers() >= n_markers {
            bail!(
                "overlap_haps.n_markers() ({}) >= targ_gl.n_markers() ({n_markers})",
                ov.n_markers()
            );
        }
    }

    let markers = targ_gl.markers_arc().clone();
    let samples = targ_gl.samples_arc().clone();
    ctx.baum_pool.reset_costs();
    let gv = ctx
        .gv_buf
        .get_or_insert_with(|| GenotypeValues::new(Arc::new(MarkerTable::new()), samples.clone()));
    gv.reset_for_window(markers.clone(), samples.clone());
    let region_masks = config.haploid_regions.marker_masks(&markers);
    let gl_fwd = GlView::new(targ_gl)
        .with_overlap(overlap_haps)
        .with_region_masks(&region_masks);

    let consensus = match (config.gl_ref_dag, window.restrict_ref_gt.as_ref()) {
        (true, Some(ref_panel)) => {
            let prebuilt = PrebuiltRefDagModel::build(config, window, ref_panel)?;
            let chunk_size = config.sample_chunk.unwrap_or(n_samples).max(1);
            let mut all_consensus = Vec::with_capacity(n_samples);
            for chunk_start in (0..n_samples).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(n_samples);
                let mut chunk_consensus = run_ref_dag_chunk_range(
                    config,
                    &gl_fwd,
                    &prebuilt,
                    chunk_start..chunk_end,
                    0,
                    gv,
                    &ctx.baum_pool,
                );
                all_consensus.append(&mut chunk_consensus);
            }
            all_consensus
        }
        _ => run_standard_gl_phasing(
            config,
            ped,
            window,
            &gl_fwd,
            window.restrict_ref_gt.as_ref(),
            gv,
            &ctx.baum_pool,
        )?,
    };

    let phased = hap_pairs_to_matrix(markers, samples, &consensus)?;
    let next_ov = extract_next_overlap(&phased, window)?;
    Ok((phased, &*gv, next_ov))
}

/// Runs unphased GL calling (no haplotype phase output or Stage 2 `ImpLS` imputation)
/// for one sliding `Window`, skipping phasing-only DAG lookahead, overlap splicing,
/// `cum_haps`/`cum_recomb` retention, final consensus phasing, and `HaplotypeMatrix` packing.
pub fn gl_call_unphased_window_with_ctx<'a>(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    ctx: &'a mut GlPipelineContext,
) -> Result<&'a GenotypeValues> {
    let targ_gl = window
        .targ_gl
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("gl_call_unphased_window requires window.targ_gl"))?;
    let n_samples = targ_gl.n_samples();
    if ped.n_samples() != n_samples {
        bail!(
            "ped.n_samples() ({}) != targ_gl.n_samples() ({n_samples})",
            ped.n_samples()
        );
    }

    let markers = targ_gl.markers_arc().clone();
    let samples = targ_gl.samples_arc().clone();
    ctx.baum_pool.reset_costs();
    let gv = ctx
        .gv_buf
        .get_or_insert_with(|| GenotypeValues::new(Arc::new(MarkerTable::new()), samples.clone()));
    gv.reset_for_window(markers.clone(), samples);
    let region_masks = config.haploid_regions.marker_masks(&markers);
    let gl_fwd = GlView::new(targ_gl).with_region_masks(&region_masks);

    match (config.gl_ref_dag, window.restrict_ref_gt.as_ref()) {
        (true, Some(ref_panel)) => {
            let prebuilt =
                PrebuiltRefDagModel::build_with_phase_mode(config, window, ref_panel, false)?;
            let chunk_size = config.sample_chunk.unwrap_or(n_samples).max(1);
            for chunk_start in (0..n_samples).step_by(chunk_size) {
                let chunk_end = (chunk_start + chunk_size).min(n_samples);
                run_ref_dag_chunk_range_unphased(
                    config,
                    &gl_fwd,
                    &prebuilt,
                    chunk_start..chunk_end,
                    0,
                    gv,
                    &ctx.baum_pool,
                );
            }
        }
        _ => run_standard_gl_calling_unphased(
            config,
            ped,
            window,
            &gl_fwd,
            window.restrict_ref_gt.as_ref(),
            gv,
            &ctx.baum_pool,
        )?,
    }

    Ok(&*gv)
}

/// Evaluates an externally sliced `chunk_gl` against a window-shared [`PrebuiltRefDagModel`]
/// without retaining phased haplotypes or running final consensus phasing.
pub fn gl_call_unphased_chunk_with_ref_dag<'a>(
    config: &Config,
    chunk_gl: &GlMatrix,
    prebuilt: &PrebuiltRefDagModel,
    global_sample_offset: usize,
    ctx: &'a mut GlPipelineContext,
) -> Result<&'a GenotypeValues> {
    let n_samples = chunk_gl.n_samples();
    let markers = chunk_gl.markers_arc().clone();
    let samples = chunk_gl.samples_arc().clone();
    ctx.baum_pool.reset_costs();
    let gv = ctx
        .gv_buf
        .get_or_insert_with(|| GenotypeValues::new(Arc::new(MarkerTable::new()), samples.clone()));
    gv.reset_for_window(markers.clone(), samples);
    let region_masks = config.haploid_regions.marker_masks(&markers);
    let gl_fwd = GlView::new(chunk_gl).with_region_masks(&region_masks);
    run_ref_dag_chunk_range_unphased(
        config,
        &gl_fwd,
        prebuilt,
        0..n_samples,
        global_sample_offset,
        gv,
        &ctx.baum_pool,
    );
    Ok(&*gv)
}

/// Evaluates an externally sliced `chunk_gl` against a window-shared [`PrebuiltRefDagModel`]
/// using `global_sample_offset` so output is invariant to `--sample-chunk` size (`O(N_ref + N_chunk)` RAM).
pub fn gl_phase_chunk_with_ref_dag<'a>(
    config: &Config,
    window: &Window,
    chunk_gl: &GlMatrix,
    overlap_haps: Option<&HaplotypeMatrix>,
    prebuilt: &PrebuiltRefDagModel,
    global_sample_offset: usize,
    ctx: &'a mut GlPipelineContext,
) -> Result<(HaplotypeMatrix, &'a GenotypeValues, Option<HaplotypeMatrix>)> {
    let n_samples = chunk_gl.n_samples();
    let n_markers = chunk_gl.n_markers();
    if let Some(ov) = overlap_haps {
        if ov.n_samples() != n_samples {
            bail!(
                "overlap_haps.n_samples() ({}) != chunk_gl.n_samples() ({n_samples})",
                ov.n_samples()
            );
        }
        if ov.n_markers() >= n_markers {
            bail!(
                "overlap_haps.n_markers() ({}) >= chunk_gl.n_markers() ({n_markers})",
                ov.n_markers()
            );
        }
    }
    let markers = chunk_gl.markers_arc().clone();
    let samples = chunk_gl.samples_arc().clone();
    ctx.baum_pool.reset_costs();
    let gv = ctx
        .gv_buf
        .get_or_insert_with(|| GenotypeValues::new(Arc::new(MarkerTable::new()), samples.clone()));
    gv.reset_for_window(markers.clone(), samples.clone());
    let region_masks = config.haploid_regions.marker_masks(&markers);
    let gl_fwd = GlView::new(chunk_gl)
        .with_overlap(overlap_haps)
        .with_region_masks(&region_masks);
    let consensus = run_ref_dag_chunk_range(
        config,
        &gl_fwd,
        prebuilt,
        0..n_samples,
        global_sample_offset,
        gv,
        &ctx.baum_pool,
    );
    let phased = hap_pairs_to_matrix(markers, samples, &consensus)?;
    let next_ov = extract_next_overlap(&phased, window)?;
    Ok((phased, &*gv, next_ov))
}

fn run_standard_gl_phasing(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    gl_fwd: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) -> Result<Vec<HapPair>> {
    let mut iter_rng = fastrand::Rng::with_seed(config.seed ^ ((window.window_index as u64) << 16));
    let mut hap_pairs = HapPairSampler::initial_haps_with_pool(config, gl_fwd, iter_rng.u64(..), pool)?;

    for j in 0..config.gl_burnin_its {
        let use_rev = !j.is_multiple_of(2);
        hap_pairs = HapPairSampler::sample_with_pool(
            config,
            ped,
            gl_fwd,
            ref_panel,
            &hap_pairs,
            use_rev,
            None,
            iter_rng.u64(..),
            pool,
        )?;
    }

    let mut cum_haps = Vec::with_capacity(
        config
            .gl_phase_its
            .saturating_mul(gl_fwd.n_samples())
            .saturating_mul(config.nsamples),
    );
    let est_phase_gv = config.gl_niterations == 0;
    let phase_start = config.gl_burnin_its;
    let phase_end = phase_start + config.gl_phase_its;
    for j in phase_start..phase_end {
        let use_rev = !j.is_multiple_of(2);
        let gv_opt = if est_phase_gv {
            Some(&mut *gv)
        } else {
            None
        };
        hap_pairs = HapPairSampler::sample_with_pool(
            config,
            ped,
            gl_fwd,
            ref_panel,
            &hap_pairs,
            use_rev,
            gv_opt,
            iter_rng.u64(..),
            pool,
        )?;
        if j + 1 < phase_end {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            cum_haps.par_extend(hap_pairs.par_iter().cloned());
        } else {
            cum_haps.append(&mut hap_pairs);
        }
    }
    if !cum_haps.is_empty() {
        hap_pairs = cum_haps;
    }

    let markers = gl_fwd.base().markers();
    let samples = gl_fwd.base().samples();
    let hap_mask = if config.haploid_regions.is_empty() {
        None
    } else {
        config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
    };
    if config.gl_niterations > 0 {
        hap_pairs = {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run_with_haploid_mask(
                markers,
                &hap_pairs,
                hap_pairs.len() as u64,
                0,
                hap_mask.as_ref(),
                samples,
            )
        };
        let mut cum_recomb = Vec::with_capacity(
            config
                .gl_niterations
                .saturating_mul(gl_fwd.n_samples())
                .saturating_mul(config.nsamples),
        );
        let recomb_start = phase_end;
        let recomb_end = recomb_start + config.gl_niterations;
        for j in recomb_start..recomb_end {
            let use_rev = !j.is_multiple_of(2);
            let gv_weight = (j - recomb_start + 1) as f32;
            hap_pairs = RecombHapPairSampler::sample_with_pool_weighted(
                config,
                ped,
                &window.gen_map,
                gl_fwd,
                ref_panel,
                &hap_pairs,
                use_rev,
                Some(&mut *gv),
                gv_weight,
                iter_rng.u64(..),
                pool,
            )?;
            if j + 1 < recomb_end {
                let _prof = profiler::guard_gl_baum();
                let _prof_post = profiler::guard_gl_baum_post();
                cum_recomb.par_extend(hap_pairs.par_iter().cloned());
            } else {
                cum_recomb.append(&mut hap_pairs);
            }
        }
        let _prof = profiler::guard_gl_baum();
        let _prof_post = profiler::guard_gl_baum_post();
        Ok(ConsensusPhaser::run_with_gv_and_haploid_mask(
            markers,
            &cum_recomb,
            gv,
            cum_recomb.len() as u64,
            0,
            hap_mask.as_ref(),
            samples,
        ))
    } else {
        let _prof = profiler::guard_gl_baum();
        let _prof_post = profiler::guard_gl_baum_post();
        Ok(ConsensusPhaser::run_with_gv_and_haploid_mask(
            markers,
            &hap_pairs,
            gv,
            hap_pairs.len() as u64,
            0,
            hap_mask.as_ref(),
            samples,
        ))
    }
}

fn run_standard_gl_calling_unphased(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    gl_fwd: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) -> Result<()> {
    let mut iter_rng = fastrand::Rng::with_seed(config.seed ^ ((window.window_index as u64) << 16));
    if config.gl_burnin_its == 0 && config.gl_phase_its == 0 && config.gl_niterations == 0 {
        let _ = HapPairSampler::initial_haps_with_pool_opts(
            config,
            gl_fwd,
            0,
            Some(&mut *gv),
            iter_rng.u64(..),
            pool,
        )?;
        return Ok(());
    }
    let mut hap_pairs =
        HapPairSampler::initial_haps_with_pool(config, gl_fwd, iter_rng.u64(..), pool)?;

    for j in 0..config.gl_burnin_its {
        let use_rev = !j.is_multiple_of(2);
        hap_pairs = HapPairSampler::sample_with_pool_opts(
            config,
            ped,
            gl_fwd,
            ref_panel,
            &hap_pairs,
            use_rev,
            UNPHASED_N_INIT_LEVELS,
            config.nsamples,
            None,
            iter_rng.u64(..),
            pool,
        )?;
    }

    let phase_start = config.gl_burnin_its;
    if config.gl_niterations > 0 {
        let eff_phase_its = config.gl_phase_its.min(1);
        let phase_end = phase_start + eff_phase_its;
        for j in phase_start..phase_end {
            let use_rev = !j.is_multiple_of(2);
            hap_pairs = HapPairSampler::sample_with_pool_opts(
                config,
                ped,
                gl_fwd,
                ref_panel,
                &hap_pairs,
                use_rev,
                UNPHASED_N_INIT_LEVELS,
                config.nsamples,
                None,
                iter_rng.u64(..),
                pool,
            )?;
        }
        let recomb_start = phase_end;
        let recomb_end = recomb_start + config.gl_niterations;
        for j in recomb_start..recomb_end {
            let use_rev = !(j - recomb_start).is_multiple_of(2);
            let gv_weight = (j - recomb_start + 1) as f32;
            let n_copies = if j + 1 < recomb_end {
                config.nsamples
            } else {
                0
            };
            hap_pairs = RecombHapPairSampler::sample_with_pool_weighted_opts(
                config,
                ped,
                &window.gen_map,
                gl_fwd,
                ref_panel,
                &hap_pairs,
                use_rev,
                UNPHASED_N_INIT_LEVELS,
                n_copies,
                false,
                Some(&mut *gv),
                gv_weight,
                iter_rng.u64(..),
                pool,
            )?;
        }
    } else {
        let phase_end = phase_start + config.gl_phase_its;
        for j in phase_start..phase_end {
            let use_rev = !j.is_multiple_of(2);
            let n_copies = if j + 1 < phase_end {
                config.nsamples
            } else {
                0
            };
            hap_pairs = HapPairSampler::sample_with_pool_opts(
                config,
                ped,
                gl_fwd,
                ref_panel,
                &hap_pairs,
                use_rev,
                UNPHASED_N_INIT_LEVELS,
                n_copies,
                Some(&mut *gv),
                iter_rng.u64(..),
                pool,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::large_enum_variant)]
enum RefDagModel {
    Plain(ImmutableDag),
    Restricted {
        rdag: RestrictedDag,
        p_recomb: Vec<f32>,
    },
}

impl RefDagModel {
    fn build(
        config: &Config,
        window: &Window,
        ref_panel: &RefPanel,
        reversed: bool,
        with_recomb: bool,
        n_init_levels: usize,
    ) -> Result<Self> {
        let dag = MergeableDag::from_ref_panel(
            ref_panel,
            config.modelscale,
            n_init_levels,
            reversed,
        )?;
        if with_recomb {
            let mut p_recomb = compute_recomb_rate(
                ref_panel.markers(),
                &window.gen_map,
                config.mapscale,
                &dag,
                reversed,
            )?;
            let nr_mask = config
                .haploid_regions
                .marker_masks(ref_panel.markers())
                .non_recombinant;
            crate::gl::sampler::zero_non_recomb_rates(
                &mut p_recomb,
                nr_mask.as_ref().map(|(b, _)| b),
                reversed,
            );
            let ext_ibd_len = if ref_panel.n_markers() > DENSE_EXT_WINDOW_MARKERS {
                IBD_LENGTH
            } else {
                0.5 * IBD_LENGTH
            };
            let rdag = RestrictedDag::from_ref_panel(
                dag,
                ref_panel,
                reversed,
                ext_ibd_len,
                IBD_EXTEND,
            );
            Ok(Self::Restricted { rdag, p_recomb })
        } else {
            Ok(Self::Plain(dag))
        }
    }

    fn dag(&self) -> &ImmutableDag {
        match self {
            Self::Plain(d) => d,
            Self::Restricted { rdag, .. } => rdag.dag(),
        }
    }
}

/// Pre-built forward/reverse reference haplotype-cluster DAGs and deterministic window
/// iteration seeds shared across `--sample-chunk` batches in `--gl-ref-dag` mode.
pub struct PrebuiltRefDagModel {
    model_fwd: RefDagModel,
    model_rev: Option<RefDagModel>,
    single_pass_seeds: Vec<u64>,
    recomb_iter_seeds: Vec<u64>,
    consensus_base_seed: u64,
}

impl PrebuiltRefDagModel {
    /// Builds forward (and if needed reverse) DAG/RestrictedDag models once for a window.
    pub fn build(config: &Config, window: &Window, ref_panel: &RefPanel) -> Result<Self> {
        Self::build_with_phase_mode(config, window, ref_panel, true)
    }

    /// Builds forward (and if needed reverse) DAG/RestrictedDag models once for a window,
    /// using compact unphased DAG lookahead when `needs_phased_haps` is `false`.
    pub fn build_with_phase_mode(
        config: &Config,
        window: &Window,
        ref_panel: &RefPanel,
        needs_phased_haps: bool,
    ) -> Result<Self> {
        let with_recomb = config.gl_niterations > 0;
        let n_dag_passes = config.gl_phase_its.clamp(1, 2);
        let need_rev = n_dag_passes > 1 || config.gl_niterations > 1;
        let n_init_levels = if needs_phased_haps {
            DEFAULT_N_INIT_LEVELS
        } else {
            UNPHASED_N_INIT_LEVELS
        };
        let (model_fwd, model_rev) = {
            let _prof = profiler::guard_gl_dag();
            if need_rev {
                let (fwd_res, rev_res) = rayon::join(
                    || {
                        RefDagModel::build(
                            config,
                            window,
                            ref_panel,
                            false,
                            with_recomb,
                            n_init_levels,
                        )
                    },
                    || {
                        RefDagModel::build(
                            config,
                            window,
                            ref_panel,
                            true,
                            with_recomb,
                            n_init_levels,
                        )
                    },
                );
                (fwd_res?, Some(rev_res?))
            } else {
                (
                    RefDagModel::build(
                        config,
                        window,
                        ref_panel,
                        false,
                        with_recomb,
                        n_init_levels,
                    )?,
                    None,
                )
            }
        };
        let mut iter_rng = fastrand::Rng::with_seed(config.seed ^ ((window.window_index as u64) << 16));
        let single_pass_seeds = (0..n_dag_passes).map(|_| iter_rng.u64(..)).collect();
        let recomb_iter_seeds = (0..config.gl_niterations)
            .map(|_| iter_rng.u64(..))
            .collect();
        let consensus_base_seed = iter_rng.u64(..);
        Ok(Self {
            model_fwd,
            model_rev,
            single_pass_seeds,
            recomb_iter_seeds,
            consensus_base_seed,
        })
    }
}

fn run_ref_dag_chunk_range(
    config: &Config,
    gl_fwd: &GlView<'_>,
    prebuilt: &PrebuiltRefDagModel,
    sample_range: std::ops::Range<usize>,
    global_sample_offset: usize,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) -> Vec<HapPair> {
    let markers = gl_fwd.base().markers();
    let with_recomb = config.gl_niterations > 0;
    let gl_rev = gl_fwd.with_reversed(true);
    let gl_fuzzy_fwd = gl_fwd.with_fuzzy_err(config.gl_err);
    let gl_fuzzy_rev = gl_fuzzy_fwd.with_reversed(true);
    let use_full_recomb_init =
        with_recomb && prebuilt.model_fwd.dag().max_edges() <= 64 && markers.len() <= 4096;

    let run_recomb_iters = |mut cur_consensus: Option<Vec<HapPair>>,
                            gv: &mut GenotypeValues|
     -> Vec<HapPair> {
        let mut cum_recomb = Vec::new();
        for (j, &iter_seed) in prebuilt.recomb_iter_seeds.iter().enumerate() {
            let use_rev = !j.is_multiple_of(2) && prebuilt.model_rev.is_some();
            let (model, gl_view) = if use_rev {
                (prebuilt.model_rev.as_ref().unwrap(), &gl_fuzzy_rev)
            } else {
                (&prebuilt.model_fwd, &gl_fuzzy_fwd)
            };
            if let RefDagModel::Restricted { rdag, p_recomb } = model {
                let gv_weight = (j + 1) as f32;
                let sampled =
                    RecombHapPairSampler::sample_chunk_with_ref_rdag_and_pool_weighted_offset(
                        rdag,
                        gl_view,
                        p_recomb,
                        cur_consensus.as_deref(),
                        config.nsamples,
                        iter_seed,
                        sample_range.clone(),
                        global_sample_offset,
                        Some(&mut *gv),
                        gv_weight,
                        pool,
                    );
                if j + 1 < prebuilt.recomb_iter_seeds.len() {
                    let _prof = profiler::guard_gl_baum();
                    let _prof_post = profiler::guard_gl_baum_post();
                    let samples = gl_fwd.base().samples();
                    let hap_mask = if config.haploid_regions.is_empty() {
                        None
                    } else {
                        config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
                    };
                    cur_consensus = Some(ConsensusPhaser::run_with_haploid_mask(
                        markers,
                        &sampled,
                        prebuilt.consensus_base_seed,
                        global_sample_offset,
                        hap_mask.as_ref(),
                        samples,
                    ));
                }
                cum_recomb.par_extend(sampled.into_par_iter());
            }
        }
        let _prof = profiler::guard_gl_baum();
        let _prof_post = profiler::guard_gl_baum_post();
        let samples = gl_fwd.base().samples();
        let hap_mask = if config.haploid_regions.is_empty() {
            None
        } else {
            config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
        };
        ConsensusPhaser::run_with_gv_and_haploid_mask(
            markers,
            &cum_recomb,
            gv,
            prebuilt.consensus_base_seed,
            global_sample_offset,
            hap_mask.as_ref(),
            samples,
        )
    };

    if use_full_recomb_init {
        run_recomb_iters(None, gv)
    } else if with_recomb && markers.len() <= DENSE_EXT_WINDOW_MARKERS {
        let init_haps = match &prebuilt.model_fwd {
            RefDagModel::Restricted { rdag, p_recomb } => {
                RecombHapPairSampler::sample_init_top_fallback_with_ref_rdag_offset(
                    rdag,
                    &gl_fuzzy_fwd,
                    p_recomb,
                    config.nsamples,
                    prebuilt.single_pass_seeds[0],
                    sample_range.clone(),
                    global_sample_offset,
                    pool,
                )
            }
            RefDagModel::Plain(_) => unreachable!("with_recomb always builds Restricted model"),
        };
        let samples = gl_fwd.base().samples();
        let hap_mask = if config.haploid_regions.is_empty() {
            None
        } else {
            config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
        };
        let cur_consensus = {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run_with_haploid_mask(
                markers,
                &init_haps,
                prebuilt.consensus_base_seed,
                global_sample_offset,
                hap_mask.as_ref(),
                samples,
            )
        };
        run_recomb_iters(Some(cur_consensus), gv)
    } else {
        let mut chunk_haps = Vec::new();
        let est_gv_in_single = !with_recomb;
        for (pass, &iter_seed) in prebuilt.single_pass_seeds.iter().enumerate() {
            let use_rev = !pass.is_multiple_of(2) && prebuilt.model_rev.is_some();
            let (dag, gl_view) = if use_rev {
                (prebuilt.model_rev.as_ref().unwrap().dag(), &gl_rev)
            } else {
                (prebuilt.model_fwd.dag(), gl_fwd)
            };
            let gv_opt = if est_gv_in_single {
                Some(&mut *gv)
            } else {
                None
            };
            let sampled = HapPairSampler::sample_with_dag_and_pool_offset(
                dag,
                gl_view,
                config.nsamples,
                iter_seed,
                sample_range.clone(),
                global_sample_offset,
                gv_opt,
                pool,
            );
            chunk_haps.par_extend(sampled.into_par_iter());
        }
        let samples = gl_fwd.base().samples();
        let hap_mask = if config.haploid_regions.is_empty() {
            None
        } else {
            config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
        };
        if with_recomb {
            let cur_consensus = {
                let _prof = profiler::guard_gl_baum();
                let _prof_post = profiler::guard_gl_baum_post();
                ConsensusPhaser::run_with_haploid_mask(
                    markers,
                    &chunk_haps,
                    prebuilt.consensus_base_seed,
                    global_sample_offset,
                    hap_mask.as_ref(),
                    samples,
                )
            };
            run_recomb_iters(Some(cur_consensus), gv)
        } else {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run_with_gv_and_haploid_mask(
                markers,
                &chunk_haps,
                gv,
                prebuilt.consensus_base_seed,
                global_sample_offset,
                hap_mask.as_ref(),
                samples,
            )
        }
    }
}

fn run_ref_dag_chunk_range_unphased(
    config: &Config,
    gl_fwd: &GlView<'_>,
    prebuilt: &PrebuiltRefDagModel,
    sample_range: std::ops::Range<usize>,
    global_sample_offset: usize,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) {
    let markers = gl_fwd.base().markers();
    let with_recomb = config.gl_niterations > 0;
    let gl_rev = gl_fwd.with_reversed(true);
    let gl_fuzzy_fwd = gl_fwd.with_fuzzy_err(config.gl_err);
    let gl_fuzzy_rev = gl_fuzzy_fwd.with_reversed(true);
    let use_full_recomb_init =
        with_recomb && prebuilt.model_fwd.dag().max_edges() <= 64 && markers.len() <= 4096;

    let run_recomb_iters = |mut cur_consensus: Option<Vec<HapPair>>, gv: &mut GenotypeValues| {
        for (j, &iter_seed) in prebuilt.recomb_iter_seeds.iter().enumerate() {
            let use_rev = !j.is_multiple_of(2) && prebuilt.model_rev.is_some();
            let (model, gl_view) = if use_rev {
                (prebuilt.model_rev.as_ref().unwrap(), &gl_fuzzy_rev)
            } else {
                (&prebuilt.model_fwd, &gl_fuzzy_fwd)
            };
            if let RefDagModel::Restricted { rdag, p_recomb } = model {
                let gv_weight = (j + 1) as f32;
                let is_last = j + 1 == prebuilt.recomb_iter_seeds.len();
                let n_copies = if is_last { 0 } else { config.nsamples };
                let sampled =
                    RecombHapPairSampler::sample_chunk_with_ref_rdag_and_pool_weighted_opts(
                        rdag,
                        gl_view,
                        p_recomb,
                        cur_consensus.as_deref(),
                        n_copies,
                        false,
                        iter_seed,
                        sample_range.clone(),
                        global_sample_offset,
                        Some(&mut *gv),
                        gv_weight,
                        pool,
                    );
                if !is_last {
                    let _prof = profiler::guard_gl_baum();
                    let _prof_post = profiler::guard_gl_baum_post();
                    let samples = gl_fwd.base().samples();
                    let hap_mask = if config.haploid_regions.is_empty() {
                        None
                    } else {
                        config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
                    };
                    cur_consensus = Some(ConsensusPhaser::run_with_haploid_mask(
                        markers,
                        &sampled,
                        prebuilt.consensus_base_seed,
                        global_sample_offset,
                        hap_mask.as_ref(),
                        samples,
                    ));
                }
            }
        }
    };

    if use_full_recomb_init {
        run_recomb_iters(None, gv);
    } else if with_recomb && markers.len() <= DENSE_EXT_WINDOW_MARKERS {
        let init_haps = match &prebuilt.model_fwd {
            RefDagModel::Restricted { rdag, p_recomb } => {
                RecombHapPairSampler::sample_init_top_fallback_with_ref_rdag_offset(
                    rdag,
                    &gl_fuzzy_fwd,
                    p_recomb,
                    config.nsamples,
                    prebuilt.single_pass_seeds[0],
                    sample_range.clone(),
                    global_sample_offset,
                    pool,
                )
            }
            RefDagModel::Plain(_) => unreachable!("with_recomb always builds Restricted model"),
        };
        let samples = gl_fwd.base().samples();
        let hap_mask = if config.haploid_regions.is_empty() {
            None
        } else {
            config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
        };
        let cur_consensus = {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run_with_haploid_mask(
                markers,
                &init_haps,
                prebuilt.consensus_base_seed,
                global_sample_offset,
                hap_mask.as_ref(),
                samples,
            )
        };
        run_recomb_iters(Some(cur_consensus), gv);
    } else if with_recomb {
        let mut chunk_haps = Vec::new();
        for (pass, &iter_seed) in prebuilt.single_pass_seeds.iter().enumerate() {
            let use_rev = !pass.is_multiple_of(2) && prebuilt.model_rev.is_some();
            let (dag, gl_view) = if use_rev {
                (prebuilt.model_rev.as_ref().unwrap().dag(), &gl_rev)
            } else {
                (prebuilt.model_fwd.dag(), gl_fwd)
            };
            let sampled = HapPairSampler::sample_with_dag_and_pool_offset(
                dag,
                gl_view,
                config.nsamples,
                iter_seed,
                sample_range.clone(),
                global_sample_offset,
                None,
                pool,
            );
            chunk_haps.par_extend(sampled.into_par_iter());
        }
        let samples = gl_fwd.base().samples();
        let hap_mask = if config.haploid_regions.is_empty() {
            None
        } else {
            config.haploid_regions.marker_mask(markers).map(|(m, _)| m)
        };
        let cur_consensus = {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run_with_haploid_mask(
                markers,
                &chunk_haps,
                prebuilt.consensus_base_seed,
                global_sample_offset,
                hap_mask.as_ref(),
                samples,
            )
        };
        run_recomb_iters(Some(cur_consensus), gv);
    } else {
        for (pass, &iter_seed) in prebuilt.single_pass_seeds.iter().enumerate() {
            let use_rev = !pass.is_multiple_of(2) && prebuilt.model_rev.is_some();
            let (dag, gl_view) = if use_rev {
                (prebuilt.model_rev.as_ref().unwrap().dag(), &gl_rev)
            } else {
                (prebuilt.model_fwd.dag(), gl_fwd)
            };
            let _ = HapPairSampler::sample_with_dag_and_pool_offset(
                dag,
                gl_view,
                0,
                iter_seed,
                sample_range.clone(),
                global_sample_offset,
                Some(&mut *gv),
                pool,
            );
        }
    }
}

fn extract_next_overlap(
    phased: &HaplotypeMatrix,
    window: &Window,
) -> Result<Option<HaplotypeMatrix>> {
    if window.last_window {
        return Ok(None);
    }
    let start = window.indices.targ_overlap_start;
    let end = window.indices.targ_next_splice;
    if end <= start {
        return Ok(None);
    }
    Ok(Some(phased.restrict_markers(start..end)?))
}
