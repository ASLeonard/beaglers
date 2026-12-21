//! High-level Beagle 4.1 GL window phasing & calling entrypoint (`gl_phase_window`).

use crate::gl::consensus::{
    ConsensusPhaser, GenotypeCorrection, GenotypeValues, HapPair, hap_pairs_to_matrix,
};
use crate::gl::dag::{Dag, ImmutableDag, MergeableDag};
use crate::gl::gl_view::GlView;
use crate::gl::recomb_baum::RestrictedDag;
use crate::gl::sampler::{
    DEFAULT_N_INIT_LEVELS, GlBaumPool, HapPairSampler, IBD_EXTEND, IBD_LENGTH,
    RecombHapPairSampler, compute_recomb_rate,
};
use anyhow::{Result, bail};
use crate::core::{
    BeagleRng, Config, HaplotypeMatrix, MarkerTable, Pedigree, RefPanel, Window, profiler,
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
    let haploid_mask = config.haploid_regions.marker_mask(&markers);
    if config.gtgl.is_some() {
        gv.initialize_from_gt_with_haploid(targ_gl, haploid_mask.as_ref());
    }

    let gl_fwd = GlView::new(targ_gl)
        .with_overlap(overlap_haps)
        .with_haploid_mask(haploid_mask.as_ref());

    let has_hemi_gt_het = haploid_mask.as_ref().is_some_and(|(bits, all_h)| {
        samples.any_hemizygous()
            && (0..n_markers).any(|m| {
                (*all_h || bits.get(m))
                    && (0..n_samples).any(|s| {
                        samples.is_hemizygous(s)
                            && targ_gl.allele1(m, s) >= 0
                            && targ_gl.allele2(m, s) >= 0
                            && targ_gl.allele1(m, s) != targ_gl.allele2(m, s)
                    })
            })
    });

    // Fast path when all genotypes in target GL are already phased hard calls
    if gl_fwd.is_ref_data() && overlap_haps.is_none() && !has_hemi_gt_het {
        let mut alleles = vec![0u8; n_markers * 2 * n_samples];
        for m in 0..n_markers {
            for s in 0..n_samples {
                let a1 = targ_gl.allele1(m, s).max(0) as u8;
                let a2 = targ_gl.allele2(m, s).max(0) as u8;
                alleles[m * 2 * n_samples + 2 * s] = a1;
                alleles[m * 2 * n_samples + 2 * s + 1] = a2;
            }
        }
        if config.gtgl.is_none() {
            gv.initialize_from_gt_with_haploid(targ_gl, haploid_mask.as_ref());
        }
        let phased = HaplotypeMatrix::from_phased_alleles(markers, samples, &alleles)?;
        let next_ov = extract_next_overlap(&phased, window)?;
        return Ok((phased, &*gv, next_ov));
    }

    let prev_splice = overlap_haps.map_or(0, |ov| ov.n_markers());
    let next_splice = if window.last_window {
        n_markers
    } else {
        window.indices.targ_next_splice
    };

    let consensus = match (config.gl_ref_dag, window.restrict_ref_gt.as_ref()) {
        (true, Some(ref_panel)) => run_ref_dag_chunked(
            config,
            window,
            &gl_fwd,
            ref_panel,
            prev_splice,
            next_splice,
            gv,
            &ctx.baum_pool,
        )?,
        _ => run_standard_gl_phasing(
            config,
            ped,
            window,
            &gl_fwd,
            window.restrict_ref_gt.as_ref(),
            prev_splice,
            next_splice,
            gv,
            &ctx.baum_pool,
        )?,
    };

    let phased = hap_pairs_to_matrix(markers, samples, &consensus)?;
    let next_ov = extract_next_overlap(&phased, window)?;
    Ok((phased, &*gv, next_ov))
}

#[allow(clippy::too_many_arguments)]
fn run_standard_gl_phasing(
    config: &Config,
    ped: &Pedigree,
    window: &Window,
    gl_fwd: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    prev_splice: usize,
    next_splice: usize,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) -> Result<Vec<HapPair>> {
    let mut iter_rng = BeagleRng::new(config.seed ^ ((window.window_index as i64) << 16));
    let mut hap_pairs = HapPairSampler::initial_haps_with_pool(config, gl_fwd, iter_rng.next_long(), pool)?;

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
            iter_rng.next_long(),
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
            iter_rng.next_long(),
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
    if config.gl_niterations > 0 {
        hap_pairs = {
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            ConsensusPhaser::run(markers, &hap_pairs)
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
                iter_rng.next_long(),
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
        let mut consensus = ConsensusPhaser::run_with_gv(markers, &cum_recomb, gv);
        let masked_gl = gl_fwd.with_mask_range(prev_splice, next_splice);
        GenotypeCorrection::run(&mut consensus, &masked_gl, config.seed);
        Ok(consensus)
    } else {
        let _prof = profiler::guard_gl_baum();
        let _prof_post = profiler::guard_gl_baum_post();
        let mut consensus = ConsensusPhaser::run_with_gv(markers, &hap_pairs, gv);
        let masked_gl = gl_fwd.with_mask_range(prev_splice, next_splice);
        GenotypeCorrection::run(&mut consensus, &masked_gl, config.seed);
        Ok(consensus)
    }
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
    ) -> Result<Self> {
        let dag = MergeableDag::from_ref_panel(
            ref_panel,
            config.modelscale,
            DEFAULT_N_INIT_LEVELS,
            reversed,
        )?;
        if with_recomb {
            let p_recomb = compute_recomb_rate(
                ref_panel.markers(),
                &window.gen_map,
                config.mapscale,
                &dag,
                reversed,
            )?;
            let rdag =
                RestrictedDag::from_ref_panel(dag, ref_panel, reversed, IBD_LENGTH, IBD_EXTEND);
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

/// `--gl-ref-dag` mode: builds the DAG once from `ref_panel` and evaluates target
/// samples in independent `--sample-chunk` batches (`O(N_ref + N_chunk)` memory).
#[allow(clippy::too_many_arguments)]
fn run_ref_dag_chunked(
    config: &Config,
    window: &Window,
    gl_fwd: &GlView<'_>,
    ref_panel: &RefPanel,
    prev_splice: usize,
    next_splice: usize,
    gv: &mut GenotypeValues,
    pool: &GlBaumPool,
) -> Result<Vec<HapPair>> {
    let n_samples = gl_fwd.n_samples();
    let markers = gl_fwd.base().markers();
    let chunk_size = config.sample_chunk.unwrap_or(n_samples).max(1);
    let mut iter_rng = BeagleRng::new(config.seed ^ ((window.window_index as i64) << 16));

    let with_recomb = config.gl_niterations > 0;
    let n_dag_passes = config.gl_phase_its.clamp(1, 2);
    let need_rev = n_dag_passes > 1 || config.gl_niterations > 1;

    let (model_fwd, model_rev) = {
        let _prof = profiler::guard_gl_dag();
        if need_rev {
            let (fwd_res, rev_res) = rayon::join(
                || RefDagModel::build(config, window, ref_panel, false, with_recomb),
                || RefDagModel::build(config, window, ref_panel, true, with_recomb),
            );
            (fwd_res?, Some(rev_res?))
        } else {
            (
                RefDagModel::build(config, window, ref_panel, false, with_recomb)?,
                None,
            )
        }
    };

    let gl_rev = gl_fwd.with_reversed(true);
    let gl_fuzzy_fwd = gl_fwd.with_fuzzy_err(config.gl_err);
    let gl_fuzzy_rev = gl_fuzzy_fwd.with_reversed(true);
    let masked_gl = gl_fwd.with_mask_range(prev_splice, next_splice);

    let mut all_consensus = Vec::with_capacity(n_samples);

    let use_full_recomb_init = with_recomb && model_fwd.dag().max_edges() <= 64;

    for chunk_start in (0..n_samples).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(n_samples);

        let run_recomb_iters = |mut cur_consensus: Option<Vec<HapPair>>,
                                iter_rng: &mut BeagleRng,
                                gv: &mut GenotypeValues|
         -> Vec<HapPair> {
            let mut cum_recomb = Vec::new();
            for j in 0..config.gl_niterations {
                let use_rev = !j.is_multiple_of(2) && model_rev.is_some();
                let (model, gl_view) = if use_rev {
                    (model_rev.as_ref().unwrap(), &gl_fuzzy_rev)
                } else {
                    (&model_fwd, &gl_fuzzy_fwd)
                };
                if let RefDagModel::Restricted { rdag, p_recomb } = model {
                    let gv_weight = (j + 1) as f32;
                    let sampled = RecombHapPairSampler::sample_chunk_with_ref_rdag_and_pool_weighted(
                        rdag,
                        gl_view,
                        p_recomb,
                        cur_consensus.as_deref(),
                        config.nsamples,
                        iter_rng.next_long(),
                        chunk_start..chunk_end,
                        Some(&mut *gv),
                        gv_weight,
                        pool,
                    );
                    if cur_consensus.is_some() {
                        let _prof = profiler::guard_gl_baum();
                        let _prof_post = profiler::guard_gl_baum_post();
                        cur_consensus = Some(ConsensusPhaser::run(markers, &sampled));
                    }
                    cum_recomb.par_extend(sampled.into_par_iter());
                }
            }
            let _prof = profiler::guard_gl_baum();
            let _prof_post = profiler::guard_gl_baum_post();
            let mut final_chunk = ConsensusPhaser::run_with_gv(markers, &cum_recomb, gv);
            GenotypeCorrection::run(&mut final_chunk, &masked_gl, config.seed);
            final_chunk
        };

        let mut chunk_consensus = if use_full_recomb_init {
            run_recomb_iters(None, &mut iter_rng, gv)
        } else {
            let mut chunk_haps = Vec::new();
            let est_gv_in_single = !with_recomb;
            for pass in 0..n_dag_passes {
                let use_rev = !pass.is_multiple_of(2) && model_rev.is_some();
                let (dag, gl_view) = if use_rev {
                    (model_rev.as_ref().unwrap().dag(), &gl_rev)
                } else {
                    (model_fwd.dag(), gl_fwd)
                };
                let gv_opt = if est_gv_in_single {
                    Some(&mut *gv)
                } else {
                    None
                };
                let sampled = HapPairSampler::sample_with_dag_and_pool(
                    dag,
                    gl_view,
                    config.nsamples,
                    iter_rng.next_long(),
                    chunk_start..chunk_end,
                    gv_opt,
                    pool,
                );
                chunk_haps.par_extend(sampled.into_par_iter());
            }
            if with_recomb {
                let cur_consensus = {
                    let _prof = profiler::guard_gl_baum();
                    let _prof_post = profiler::guard_gl_baum_post();
                    ConsensusPhaser::run(markers, &chunk_haps)
                };
                run_recomb_iters(Some(cur_consensus), &mut iter_rng, gv)
            } else {
                let _prof = profiler::guard_gl_baum();
                let _prof_post = profiler::guard_gl_baum_post();
                ConsensusPhaser::run_with_gv(markers, &chunk_haps, gv)
            }
        };

        all_consensus.append(&mut chunk_consensus);
    }

    Ok(all_consensus)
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
