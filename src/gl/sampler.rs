//! `HapPairSampler`, `RecombHapPairSampler`, and `Weights` matching
//! `beagle4/main/{HapPairSampler,RecombHapPairSampler}.java`,
//! `beagle4/haplotype/Weights.java`, and `beagle4/sample/SamplerData.java`.

use crate::gl::consensus::{ConsensusPhaser, GenotypeValues, HapPair, add_into_sample_slice};
use crate::gl::dag::{Dag, ImmutableDag, LinkageEquilibriumDag, MergeableDag};
use crate::gl::gl_view::GlView;
use crate::gl::recomb_baum::{RecombSingleBaum, RestrictedDag};
use crate::gl::single_baum::SingleBaum;
use anyhow::Result;
use crate::core::{BeagleRng, Config, GeneticMap, MarkerTable, Pedigree, RefPanel, profiler};
use rayon::prelude::*;

const DEFAULT_N_INIT_LEVELS: usize = 500;
const LINKAGE_EQ_MIN_FREQ: f32 = 0.0001;
const MIN_CM_DIST: f64 = 1e-7;
const IBD_LENGTH: f64 = 0.07;
const IBD_EXTEND: f64 = 0.13;

/// Computes per-haplotype DAG weights matching `beagle4/haplotype/Weights.java`.
pub fn compute_weights(ped: &Pedigree, hap_pairs: &[HapPair], n_ref_haps: usize) -> Vec<f32> {
    let n_samples = ped.n_samples();
    let mut cnts = vec![0usize; n_samples];
    for hp in hap_pairs {
        cnts[hp.sample_index] += 1;
    }

    let mut weights = Vec::with_capacity(2 * hap_pairs.len() + n_ref_haps);
    for hp in hap_pairs {
        let s = hp.sample_index;
        let parent_cnt = usize::from(ped.father(s).is_some()) + usize::from(ped.mother(s).is_some());
        let cnt = cnts[s].max(1) as f32;
        let wt = 1.0f32 / cnt;
        let min_wt = 0.01f32 / cnt;
        weights.push(if parent_cnt > 0 { min_wt } else { wt });
        weights.push(if parent_cnt == 2 { min_wt } else { wt });
    }
    weights.resize(weights.len() + n_ref_haps, 1.0f32);
    weights
}

/// Computes recombination probabilities between adjacent markers matching
/// `beagle4/sample/SamplerData.java` and `beagle4/main/CurrentData.java`.
pub fn compute_recomb_rate(
    markers: &MarkerTable,
    gen_map: &GeneticMap,
    mapscale: f32,
    dag: &ImmutableDag,
    reversed: bool,
) -> Result<Vec<f32>> {
    let n = markers.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let c = -2.0 * (mapscale as f64);
    let mut rr = vec![0.0f32; n];

    match gen_map {
        GeneticMap::Plink(_) => {
            let gpos = gen_map.markers_gen_pos(MIN_CM_DIST, markers)?;
            for j in 1..n {
                let dist = (gpos[j] - gpos[j - 1]).abs().max(MIN_CM_DIST);
                rr[j] = -(c * dist).exp_m1() as f32;
            }
        }
        GeneticMap::Position(_) => {
            let mut bgl_dist = dag.pos_array();
            for p in &mut bgl_dist {
                *p *= 0.2;
            }
            let mut last = bgl_dist[0];
            for j in 1..n {
                let cur = bgl_dist[j];
                let dist = (cur - last).abs().max(MIN_CM_DIST);
                rr[j] = -(c * dist).exp_m1() as f32;
                last = cur;
            }
            return Ok(rr);
        }
    }

    if reversed {
        for j in 1..n.div_ceil(2) {
            rr.swap(j, n - j);
        }
        rr[0] = 0.0;
    }
    Ok(rr)
}

#[inline]
fn per_sample_seeds(seed: i64, n_samples: usize, java_rng: bool) -> Vec<i64> {
    let mut rng = BeagleRng::new(seed, java_rng);
    (0..n_samples).map(|_| rng.next_long()).collect()
}

/// Samples haplotype pairs using a haplotype-cluster DAG without recombination
/// (`beagle4/main/HapPairSampler.java`).
pub struct HapPairSampler;

impl HapPairSampler {
    /// Initial haplotype sampling under a `LinkageEquilibriumDag`.
    pub fn initial_haps(config: &Config, gl: &GlView<'_>, iter_seed: i64) -> Result<Vec<HapPair>> {
        let dag = {
            let _prof = profiler::guard_gl_dag();
            LinkageEquilibriumDag::new(gl, LINKAGE_EQ_MIN_FREQ)?
        };
        Ok(Self::sample_with_dag_mode(
            &dag,
            gl,
            config.nsamples,
            config.lowmem,
            config.exact,
            config.use_java_rng(),
            iter_seed,
            0..gl.n_samples(),
            None,
        ))
    }

    /// Samples haplotype pairs conditional on a `MergeableDag` built from `hap_pairs`
    /// and optional `ref_panel`, optionally accumulating posterior `GenotypeValues`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        config: &Config,
        ped: &Pedigree,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        gv: Option<&mut GenotypeValues>,
        iter_seed: i64,
    ) -> Result<Vec<HapPair>> {
        let dag = {
            let _prof = profiler::guard_gl_dag();
            let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
            let weights = compute_weights(ped, hap_pairs, n_ref_haps);
            MergeableDag::from_hap_pairs(
                gl_fwd.base().markers_arc().clone(),
                hap_pairs,
                ref_panel,
                &weights,
                config.modelscale,
                DEFAULT_N_INIT_LEVELS,
                use_rev_dag,
            )?
        };
        let gl = gl_fwd.with_reversed(use_rev_dag);
        Ok(Self::sample_with_dag_mode(
            &dag,
            &gl,
            config.nsamples,
            config.lowmem,
            config.exact,
            config.use_java_rng(),
            iter_seed,
            0..gl.n_samples(),
            gv,
        ))
    }

    /// Evaluates a contiguous sample range `[sample_range)` against a pre-built `Dag`.
    pub fn sample_with_dag<D: Dag>(
        dag: &D,
        gl: &GlView<'_>,
        n_copies: usize,
        low_mem: bool,
        iter_seed: i64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        Self::sample_with_dag_mode(
            dag,
            gl,
            n_copies,
            low_mem,
            false,
            false,
            iter_seed,
            sample_range,
            gv,
        )
    }

    /// Evaluates a contiguous sample range `[sample_range)` against a pre-built `Dag`
    /// in default (`exact = false`) or unpruned (`exact = true`) mode.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_dag_mode<D: Dag>(
        dag: &D,
        gl: &GlView<'_>,
        n_copies: usize,
        low_mem: bool,
        exact: bool,
        java_rng: bool,
        iter_seed: i64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        let _prof = profiler::guard_gl_baum();
        let n_total_samples = gl.n_samples();
        let seeds = per_sample_seeds(iter_seed, n_total_samples, java_rng);
        let reversed = gl.is_reversed();
        let total_gt = gl.total_genotypes();
        let markers = gl.base().markers();

        let per_sample: Vec<Vec<HapPair>> = match gv {
            Some(gv_ref) => {
                let start = sample_range.start;
                let end = sample_range.end;
                let mut chunks: Vec<&mut [f32]> = gv_ref.sample_chunks_mut().collect();
                chunks[start..end]
                    .par_iter_mut()
                    .enumerate()
                    .map(|(offset, dst_slice)| {
                        let sample = start + offset;
                        let mut baum = SingleBaum::new(dag, gl, seeds[sample], n_copies, low_mem)
                            .with_exact(exact)
                            .with_java_rng(java_rng);
                        let mut gprobs = vec![0.0f64; total_gt];
                        let mut hps = baum.random_sample(sample, Some(&mut gprobs));
                        add_into_sample_slice(markers, dst_slice, &gprobs, reversed);
                        if reversed {
                            for hp in &mut hps {
                                *hp = hp.reversed();
                            }
                        }
                        hps
                    })
                    .collect()
            }
            None => sample_range
                .into_par_iter()
                .map(|sample| {
                    let mut baum = SingleBaum::new(dag, gl, seeds[sample], n_copies, low_mem)
                        .with_exact(exact)
                        .with_java_rng(java_rng);
                    let mut hps = baum.random_sample(sample, None);
                    if reversed {
                        for hp in &mut hps {
                            *hp = hp.reversed();
                        }
                    }
                    hps
                })
                .collect(),
        };

        per_sample.into_iter().flatten().collect()
    }
}

/// Samples haplotype pairs using `RestrictedDag` + `RecombSingleBaum`
/// (`beagle4/main/RecombHapPairSampler.java`).
pub struct RecombHapPairSampler;

impl RecombHapPairSampler {
    #[allow(clippy::too_many_arguments)]
    pub fn sample(
        config: &Config,
        ped: &Pedigree,
        gen_map: &GeneticMap,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        gv: Option<&mut GenotypeValues>,
        iter_seed: i64,
    ) -> Result<Vec<HapPair>> {
        let java_rng = config.use_java_rng();
        let markers = gl_fwd.base().markers_arc();
        let (p_recomb, rdag) = {
            let _prof = profiler::guard_gl_dag();
            let consensus = ConsensusPhaser::run_with_rng(markers, hap_pairs, java_rng);
            let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
            let weights = compute_weights(ped, &consensus, n_ref_haps);
            let dag = MergeableDag::from_hap_pairs(
                markers.clone(),
                &consensus,
                ref_panel,
                &weights,
                config.modelscale,
                DEFAULT_N_INIT_LEVELS,
                use_rev_dag,
            )?;
            let p_recomb =
                compute_recomb_rate(markers, gen_map, config.mapscale, &dag, use_rev_dag)?;
            let rdag = RestrictedDag::new(
                dag,
                &consensus,
                ref_panel,
                use_rev_dag,
                IBD_LENGTH,
                IBD_EXTEND,
            );
            (p_recomb, rdag)
        };
        let _prof_baum = profiler::guard_gl_baum();
        let gl = gl_fwd.with_fuzzy_err(config.gl_err).with_reversed(use_rev_dag);
        let n_samples = gl.n_samples();
        let seeds = per_sample_seeds(iter_seed, n_samples, java_rng);
        let n_copies = config.nsamples;
        let low_mem = config.lowmem;
        let exact = config.exact;
        let total_gt = gl.total_genotypes();

        let per_sample: Vec<Vec<HapPair>> = match gv {
            Some(gv_ref) => {
                let mut chunks: Vec<&mut [f32]> = gv_ref.sample_chunks_mut().collect();
                chunks
                    .par_iter_mut()
                    .enumerate()
                    .map(|(sample, dst_slice)| {
                        let mut baum = RecombSingleBaum::new(
                            &rdag,
                            &gl,
                            &p_recomb,
                            seeds[sample],
                            n_copies,
                            low_mem,
                        )
                        .with_java_rng(java_rng);
                        let mut permitted = rdag.single_states(sample).with_exact(exact);
                        let mut gprobs = vec![0.0f64; total_gt];
                        let mut hps =
                            baum.random_sample(sample, &mut permitted, Some(&mut gprobs));
                        add_into_sample_slice(markers, dst_slice, &gprobs, use_rev_dag);
                        if use_rev_dag {
                            for hp in &mut hps {
                                *hp = hp.reversed();
                            }
                        }
                        hps
                    })
                    .collect()
            }
            None => (0..n_samples)
                .into_par_iter()
                .map(|sample| {
                    let mut baum = RecombSingleBaum::new(
                        &rdag,
                        &gl,
                        &p_recomb,
                        seeds[sample],
                        n_copies,
                        low_mem,
                    )
                    .with_java_rng(java_rng);
                    let mut permitted = rdag.single_states(sample).with_exact(exact);
                    let mut hps = baum.random_sample(sample, &mut permitted, None);
                    if use_rev_dag {
                        for hp in &mut hps {
                            *hp = hp.reversed();
                        }
                    }
                    hps
                })
                .collect(),
        };

        Ok(per_sample.into_iter().flatten().collect())
    }

    /// Evaluates a chunk of external target samples against a pre-built reference
    /// `RestrictedDag` (`--gl-ref-dag` + `--sample-chunk` mode).
    /// If `chunk_consensus` is `None`, permits all DAG edges at every marker.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunk_with_ref_rdag(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        low_mem: bool,
        iter_seed: i64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        Self::sample_chunk_with_ref_rdag_mode(
            rdag,
            gl,
            p_recomb,
            chunk_consensus,
            n_copies,
            low_mem,
            false,
            false,
            iter_seed,
            sample_range,
            gv,
        )
    }

    /// Evaluates a chunk of external target samples against a pre-built reference
    /// `RestrictedDag` (`--gl-ref-dag` + `--sample-chunk` mode) with explicit `exact` mode.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunk_with_ref_rdag_mode(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        low_mem: bool,
        exact: bool,
        java_rng: bool,
        iter_seed: i64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        let _prof = profiler::guard_gl_baum();
        let reversed = gl.is_reversed();
        let n_markers = gl.n_markers();
        let n_total_samples = gl.n_samples();
        let seeds = per_sample_seeds(iter_seed, n_total_samples, java_rng);
        let total_gt = gl.total_genotypes();
        let markers = gl.base().markers();
        let sample_start = sample_range.start;
        let chunk_end = sample_range.end;

        let make_permitted = |offset: usize| -> crate::gl::recomb_baum::PermittedStates {
            match chunk_consensus {
                None => crate::gl::recomb_baum::PermittedStates::all_dag_edges(),
                Some(consensus) => {
                    let hp = &consensus[offset];
                    let mut a1 = hp.alleles1.clone();
                    let mut a2 = hp.alleles2.clone();
                    if reversed {
                        a1.reverse();
                        a2.reverse();
                    }
                    debug_assert_eq!(a1.len(), n_markers);
                    rdag.external_states(&a1, &a2).with_exact(exact)
                }
            }
        };

        let per_sample: Vec<Vec<HapPair>> = match gv {
            Some(gv_ref) => {
                let mut chunks: Vec<&mut [f32]> = gv_ref.sample_chunks_mut().collect();
                chunks[sample_start..chunk_end]
                    .par_iter_mut()
                    .enumerate()
                    .map(|(offset, dst_slice)| {
                        let sample = sample_start + offset;
                        let mut permitted = make_permitted(offset);
                        let mut baum = RecombSingleBaum::new(
                            rdag,
                            gl,
                            p_recomb,
                            seeds[sample],
                            n_copies,
                            low_mem,
                        )
                        .with_java_rng(java_rng);
                        let mut gprobs = vec![0.0f64; total_gt];
                        let mut hps =
                            baum.random_sample(sample, &mut permitted, Some(&mut gprobs));
                        add_into_sample_slice(markers, dst_slice, &gprobs, reversed);
                        if reversed {
                            for hp in &mut hps {
                                *hp = hp.reversed();
                            }
                        }
                        hps
                    })
                    .collect()
            }
            None => (0..(chunk_end - sample_start))
                .into_par_iter()
                .map(|offset| {
                    let sample = sample_start + offset;
                    let mut permitted = make_permitted(offset);
                    let mut baum = RecombSingleBaum::new(
                        rdag,
                        gl,
                        p_recomb,
                        seeds[sample],
                        n_copies,
                        low_mem,
                    )
                    .with_java_rng(java_rng);
                    let mut hps = baum.random_sample(sample, &mut permitted, None);
                    if reversed {
                        for hp in &mut hps {
                            *hp = hp.reversed();
                        }
                    }
                    hps
                })
                .collect(),
        };

        per_sample.into_iter().flatten().collect()
    }
}
