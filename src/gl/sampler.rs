//! `HapPairSampler`, `RecombHapPairSampler`, `GlBaumPool`, and `Weights` matching
//! `beagle4/main/{HapPairSampler,RecombHapPairSampler}.java`,
//! `beagle4/haplotype/Weights.java`, and `beagle4/sample/SamplerData.java`.

use crate::core::{Config, GeneticMap, MarkerTable, Pedigree, RefPanel, profiler};
use crate::gl::consensus::{ConsensusPhaser, GenotypeValues, HapPair};
use crate::gl::dag::{Dag, ImmutableDag, LinkageEquilibriumDag, MergeableDag};
use crate::gl::gl_view::GlView;
use crate::gl::recomb_baum::{
    PermittedStates, RecombSamplingState, RecombSingleBaum, RecombSingleNodes, RestrictedDag,
};
use crate::gl::single_baum::{
    BackwardScratch, ForwardTraceArena, GtProbSink, SingleBaum, SingleSamplingState, build_hap_list,
};
use anyhow::Result;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::sync::Mutex;

pub(crate) const DEFAULT_N_INIT_LEVELS: usize = 500;
const LINKAGE_EQ_MIN_FREQ: f32 = 0.0001;
const MIN_CM_DIST: f64 = 1e-7;
pub(crate) const IBD_LENGTH: f64 = 0.07;
pub(crate) const IBD_EXTEND: f64 = 0.13;

/// Reusable per-worker forward-backward HMM workspace kept across iterations and windows.
pub(crate) struct GlBaumWorkspace {
    trace: ForwardTraceArena,
    bwd_scratch: BackwardScratch,
    fwd_nodes: RecombSingleNodes,
    bwd_nodes: RecombSingleNodes,
    permitted: PermittedStates,
    single_state: SingleSamplingState,
    recomb_state: RecombSamplingState,
}

impl GlBaumWorkspace {
    fn new(n_markers: usize, max_nodes: usize) -> Self {
        Self {
            trace: ForwardTraceArena::new(n_markers),
            bwd_scratch: BackwardScratch::default(),
            fwd_nodes: RecombSingleNodes::new(max_nodes),
            bwd_nodes: RecombSingleNodes::new(max_nodes),
            permitted: PermittedStates::all_dag_edges(),
            single_state: SingleSamplingState::new(0, 0, 0),
            recomb_state: RecombSamplingState::new(0, 0, 0),
        }
    }

    fn prepare_single(&mut self, seed: u64, n_copies: usize, n_markers: usize) {
        if self.single_state.alleles1.is_empty() && !self.recomb_state.alleles1.is_empty() {
            std::mem::swap(&mut self.single_state.alleles1, &mut self.recomb_state.alleles1);
            std::mem::swap(&mut self.single_state.alleles2, &mut self.recomb_state.alleles2);
        }
        self.single_state.rng = fastrand::Rng::with_seed(seed);
        self.single_state.node1.resize(n_copies, 0);
        self.single_state.node2.resize(n_copies, 0);
        self.single_state.node_value.resize(n_copies, 0.0);
        Self::resize_hap_bufs(&mut self.single_state.alleles1, &mut self.single_state.alleles2, n_copies, n_markers);
    }

    fn prepare_recomb(&mut self, seed: u64, n_copies: usize, n_markers: usize) {
        if self.recomb_state.alleles1.is_empty() && !self.single_state.alleles1.is_empty() {
            std::mem::swap(&mut self.recomb_state.alleles1, &mut self.single_state.alleles1);
            std::mem::swap(&mut self.recomb_state.alleles2, &mut self.single_state.alleles2);
        }
        self.recomb_state.rng = fastrand::Rng::with_seed(seed);
        self.recomb_state.node1.resize(n_copies, 0);
        self.recomb_state.node2.resize(n_copies, 0);
        self.recomb_state.base_tr_prob.resize(n_copies, 0.0);
        self.recomb_state.max_sum.resize(n_copies, 0.0);
        Self::resize_hap_bufs(&mut self.recomb_state.alleles1, &mut self.recomb_state.alleles2, n_copies, n_markers);
    }

    #[inline]
    fn resize_hap_bufs(
        alleles1: &mut Vec<Vec<u8>>,
        alleles2: &mut Vec<Vec<u8>>,
        n_copies: usize,
        n_markers: usize,
    ) {
        alleles1.truncate(n_copies);
        alleles1.resize_with(n_copies, Vec::new);
        alleles2.truncate(n_copies);
        alleles2.resize_with(n_copies, Vec::new);
        for v in alleles1.iter_mut() {
            v.resize(n_markers, 0);
        }
        for v in alleles2.iter_mut() {
            v.resize(n_markers, 0);
        }
    }
}

/// Persistent pool of `<= nthreads` Baum HMM workspaces plus per-sample
/// state-count history for LPT (Longest-Processing-Time-First) scheduling.
#[derive(Default)]
pub struct GlBaumPool {
    workspaces: Mutex<Vec<GlBaumWorkspace>>,
    sample_costs: Mutex<Vec<usize>>,
    flat_alleles: Mutex<Vec<u8>>,
    dag_chunk_costs: Mutex<Vec<u64>>,
}

impl GlBaumPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets per-sample cost weights and DAG chunk costs at the start of a new sliding window.
    pub fn reset_costs(&self) {
        if let Ok(mut costs) = self.sample_costs.lock() {
            costs.clear();
        }
        if let Ok(mut chunk_costs) = self.dag_chunk_costs.lock() {
            chunk_costs.clear();
        }
    }

    fn take_dag_buffers(&self) -> (Vec<u8>, Vec<u64>) {
        let flat = self
            .flat_alleles
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let costs = self
            .dag_chunk_costs
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        (flat, costs)
    }

    fn put_dag_buffers(&self, flat: Vec<u8>, costs: Vec<u64>) {
        if let Ok(mut g) = self.flat_alleles.lock()
            && flat.capacity() >= g.capacity()
        {
            *g = flat;
        }
        if let Ok(mut g) = self.dag_chunk_costs.lock() {
            *g = costs;
        }
    }

    fn acquire(&self, n_markers: usize, max_nodes: usize) -> GlBaumWorkspace {
        let mut guard = self.workspaces.lock().expect("GlBaumPool lock poisoned");
        guard
            .pop()
            .unwrap_or_else(|| GlBaumWorkspace::new(n_markers, max_nodes))
    }

    fn release(&self, ws: GlBaumWorkspace) {
        let mut guard = self.workspaces.lock().expect("GlBaumPool lock poisoned");
        guard.push(ws);
    }

    fn snapshot_costs(&self, n_samples: usize) -> Vec<usize> {
        let mut guard = self.sample_costs.lock().expect("GlBaumPool costs lock poisoned");
        if guard.len() != n_samples {
            guard.clear();
            guard.resize(n_samples, 0);
        }
        guard.clone()
    }

    fn update_costs(&self, sample_start: usize, updated: &[usize]) {
        let mut guard = self.sample_costs.lock().expect("GlBaumPool costs lock poisoned");
        let needed = sample_start + updated.len();
        if guard.len() < needed {
            guard.resize(needed, 0);
        }
        guard[sample_start..needed].copy_from_slice(updated);
    }
}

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

fn compute_weights_for_gl(
    ped: &Pedigree,
    gl: &GlView<'_>,
    hap_pairs: &[HapPair],
    n_ref_haps: usize,
) -> Vec<f32> {
    let mut weights = compute_weights(ped, hap_pairs, n_ref_haps);
    if gl.is_all_haploid() && gl.base().samples().any_hemizygous() {
        let samples = gl.base().samples();
        for (i, hp) in hap_pairs.iter().enumerate() {
            if samples.is_hemizygous(hp.sample_index) {
                weights[2 * i] *= 0.5;
                weights[2 * i + 1] *= 0.5;
            }
        }
    }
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
            let gpos = gen_map.markers_gen_pos(MIN_CM_DIST, markers)?;
            let mut last = bgl_dist[0];
            for j in 1..n {
                let cur = bgl_dist[j];
                let dag_dist = (cur - last).abs();
                let (p_cur, p_prev) = if reversed {
                    (gpos[n - 1 - j], gpos[n - j])
                } else {
                    (gpos[j], gpos[j - 1])
                };
                let phys_dist = (p_cur - p_prev).abs();
                let dist = (0.5 * dag_dist + 0.5 * phys_dist).max(MIN_CM_DIST);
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
fn per_sample_seeds(seed: u64, n_samples: usize) -> Vec<u64> {
    per_sample_seeds_offset(seed, 0, n_samples)
}

#[inline]
fn per_sample_seeds_offset(seed: u64, sample_offset: usize, count: usize) -> Vec<u64> {
    let mut rng = fastrand::Rng::with_seed(seed);
    for _ in 0..sample_offset {
        let _ = rng.u64(..);
    }
    (0..count).map(|_| rng.u64(..)).collect()
}

fn run_parallel_sampling(
    gl: &GlView<'_>,
    sample_range: std::ops::Range<usize>,
    max_nodes: usize,
    pool: &GlBaumPool,
    gv: Option<&mut GenotypeValues>,
    run_one: impl Fn(&mut GlBaumWorkspace, usize, usize, Option<&mut [f32]>) -> (Vec<HapPair>, usize)
        + Sync,
) -> Vec<HapPair> {
    let reversed = gl.is_reversed();
    let n_markers = gl.n_markers();
    let sample_start = sample_range.start;
    let sample_end = sample_range.end;
    let count = sample_end.saturating_sub(sample_start);
    if count == 0 {
        return Vec::new();
    }

    let finalize_hps = |mut hps: Vec<HapPair>| {
        if reversed {
            for hp in &mut hps {
                hp.reverse_in_place();
            }
        }
        hps
    };

    let prev_costs = pool.snapshot_costs(gl.n_samples());
    let has_gt_slots = gl.total_genotypes() > 0;
    let mut tasks: Vec<(usize, Option<&mut [f32]>)> = match gv {
        Some(gv_ref) if has_gt_slots => gv_ref
            .sample_chunks_mut()
            .skip(sample_start)
            .take(count)
            .enumerate()
            .map(|(offset, slice)| (offset, Some(slice)))
            .collect(),
        _ => (0..count).map(|offset| (offset, None)).collect(),
    };

    tasks.sort_unstable_by_key(|(offset, _)| (Reverse(prev_costs[sample_start + *offset]), *offset));

    let track_sample_max = profiler::is_enabled();
    let results: Vec<(usize, Vec<HapPair>, usize, u64)> = tasks
        .into_par_iter()
        .with_max_len(1)
        .map(|(offset, gv_slice)| {
            let t0 = track_sample_max.then(std::time::Instant::now);
            let mut ws = pool.acquire(n_markers, max_nodes);
            let (hps, visited) = run_one(&mut ws, sample_start + offset, offset, gv_slice);
            pool.release(ws);
            let elapsed_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
            (offset, finalize_hps(hps), visited, elapsed_ns)
        })
        .collect();

    let mut ordered: Vec<Option<Vec<HapPair>>> = vec![None; count];
    let mut new_costs = vec![0usize; count];
    let mut max_sample_ns = 0u64;
    for (offset, hps, visited, elapsed_ns) in results {
        ordered[offset] = Some(hps);
        new_costs[offset] = visited;
        max_sample_ns = max_sample_ns.max(elapsed_ns);
    }
    profiler::add_gl_baum_sample_max_ns(max_sample_ns);
    pool.update_costs(sample_start, &new_costs);
    ordered.into_iter().flat_map(Option::unwrap).collect()
}

/// Samples haplotype pairs using a haplotype-cluster DAG without recombination
/// (`beagle4/main/HapPairSampler.java`).
pub struct HapPairSampler;

impl HapPairSampler {
    /// Initial haplotype sampling under a `LinkageEquilibriumDag`.
    pub fn initial_haps(config: &Config, gl: &GlView<'_>, iter_seed: u64) -> Result<Vec<HapPair>> {
        Self::initial_haps_with_pool(config, gl, iter_seed, &GlBaumPool::new())
    }

    pub fn initial_haps_with_pool(
        config: &Config,
        gl: &GlView<'_>,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        let dag = {
            let _prof = profiler::guard_gl_dag();
            LinkageEquilibriumDag::new(gl, LINKAGE_EQ_MIN_FREQ)?
        };
        Ok(Self::sample_with_dag_and_pool(
            &dag,
            gl,
            config.nsamples,
            iter_seed,
            0..gl.n_samples(),
            None,
            pool,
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
        iter_seed: u64,
    ) -> Result<Vec<HapPair>> {
        Self::sample_with_pool(
            config,
            ped,
            gl_fwd,
            ref_panel,
            hap_pairs,
            use_rev_dag,
            gv,
            iter_seed,
            &GlBaumPool::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_pool(
        config: &Config,
        ped: &Pedigree,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        gv: Option<&mut GenotypeValues>,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        let dag = {
            let _prof = profiler::guard_gl_dag();
            let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
            let weights = compute_weights_for_gl(ped, gl_fwd, hap_pairs, n_ref_haps);
            let (mut flat_buf, mut chunk_costs) = pool.take_dag_buffers();
            let dag_res = MergeableDag::from_hap_pairs_pooled(
                gl_fwd.base().markers_arc().clone(),
                hap_pairs,
                ref_panel,
                &weights,
                config.modelscale,
                DEFAULT_N_INIT_LEVELS,
                use_rev_dag,
                Some(&mut flat_buf),
                Some(&mut chunk_costs),
            );
            pool.put_dag_buffers(flat_buf, chunk_costs);
            dag_res?
        };
        let gl = gl_fwd.with_reversed(use_rev_dag);
        Ok(Self::sample_with_dag_and_pool(
            &dag,
            &gl,
            config.nsamples,
            iter_seed,
            0..gl.n_samples(),
            gv,
            pool,
        ))
    }

    /// Evaluates a contiguous sample range `[sample_range)` against a pre-built `Dag`.
    pub fn sample_with_dag<D: Dag>(
        dag: &D,
        gl: &GlView<'_>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        Self::sample_with_dag_and_pool(
            dag,
            gl,
            n_copies,
            iter_seed,
            sample_range,
            gv,
            &GlBaumPool::new(),
        )
    }

    pub fn sample_with_dag_and_pool<D: Dag>(
        dag: &D,
        gl: &GlView<'_>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        Self::sample_with_dag_and_pool_offset(
            dag,
            gl,
            n_copies,
            iter_seed,
            sample_range,
            0,
            gv,
            pool,
        )
    }

    /// Like [`Self::sample_with_dag_and_pool`], offsetting RNG stream selection by
    /// `global_sample_offset` so sliced chunks draw the exact same per-sample seeds.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_dag_and_pool_offset<D: Dag>(
        dag: &D,
        gl: &GlView<'_>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        global_sample_offset: usize,
        gv: Option<&mut GenotypeValues>,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        let _prof = profiler::guard_gl_baum();
        let _prof_single = profiler::guard_gl_baum_single();
        let n_markers = dag.n_levels();
        let max_nodes = dag.max_nodes().max(1);
        let seeds = per_sample_seeds_offset(
            iter_seed,
            global_sample_offset + sample_range.start,
            sample_range.len(),
        );
        run_parallel_sampling(gl, sample_range, max_nodes, pool, gv, |ws, sample, offset, gv_slice| {
            ws.prepare_single(seeds[offset], n_copies, n_markers);
            let sink = match gv_slice {
                Some(slice) => GtProbSink::AddGvF32(slice),
                None => GtProbSink::None,
            };
            let visited = SingleBaum::run_with_buffers(
                dag,
                gl,
                sample,
                n_copies,
                &mut ws.single_state,
                &mut ws.trace,
                ws.fwd_nodes.inner_mut(),
                ws.bwd_nodes.inner_mut(),
                &mut ws.bwd_scratch,
                sink,
            );
            let hps = if n_markers == 0 {
                (0..n_copies)
                    .map(|_| HapPair::new(sample, Vec::new(), Vec::new()))
                    .collect()
            } else {
                build_hap_list(sample, &ws.single_state.alleles1, &ws.single_state.alleles2)
            };
            (hps, visited)
        })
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
        iter_seed: u64,
    ) -> Result<Vec<HapPair>> {
        Self::sample_with_pool(
            config,
            ped,
            gen_map,
            gl_fwd,
            ref_panel,
            hap_pairs,
            use_rev_dag,
            gv,
            iter_seed,
            &GlBaumPool::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_pool(
        config: &Config,
        ped: &Pedigree,
        gen_map: &GeneticMap,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        gv: Option<&mut GenotypeValues>,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        Self::sample_with_pool_weighted(
            config,
            ped,
            gen_map,
            gl_fwd,
            ref_panel,
            hap_pairs,
            use_rev_dag,
            gv,
            1.0,
            iter_seed,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_pool_weighted(
        config: &Config,
        ped: &Pedigree,
        gen_map: &GeneticMap,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        gv: Option<&mut GenotypeValues>,
        gv_weight: f32,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        let markers = gl_fwd.base().markers_arc();
        let (p_recomb, rdag) = {
            let _prof = profiler::guard_gl_dag();
            let consensus = ConsensusPhaser::run(markers, hap_pairs);
            let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
            let weights = compute_weights_for_gl(ped, gl_fwd, &consensus, n_ref_haps);
            let (mut flat_buf, mut chunk_costs) = pool.take_dag_buffers();
            let dag_res = MergeableDag::from_hap_pairs_pooled(
                markers.clone(),
                &consensus,
                ref_panel,
                &weights,
                config.modelscale,
                DEFAULT_N_INIT_LEVELS,
                use_rev_dag,
                Some(&mut flat_buf),
                Some(&mut chunk_costs),
            );
            pool.put_dag_buffers(flat_buf, chunk_costs);
            let dag = dag_res?;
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
        let _prof_recomb = profiler::guard_gl_baum_recomb();
        let gl = gl_fwd.with_fuzzy_err(config.gl_err).with_reversed(use_rev_dag);
        let n_samples = gl.n_samples();
        let n_markers = gl.n_markers();
        let max_nodes = rdag.dag().max_nodes().max(1);
        let seeds = per_sample_seeds(iter_seed, n_samples);
        let n_copies = config.nsamples;

        Ok(run_parallel_sampling(
            &gl,
            0..n_samples,
            max_nodes,
            pool,
            gv,
            |ws, sample, _offset, gv_slice| {
                ws.prepare_recomb(seeds[sample], n_copies, n_markers);
                rdag.populate_single_states(sample, &mut ws.permitted);
                let sink = match gv_slice {
                    Some(slice) if gv_weight != 1.0 => GtProbSink::AddGvWeightedF32 {
                        dst: slice,
                        weight: gv_weight,
                    },
                    Some(slice) => GtProbSink::AddGvF32(slice),
                    None => GtProbSink::None,
                };
                let visited = RecombSingleBaum::run_with_buffers(
                    &rdag,
                    &gl,
                    &p_recomb,
                    sample,
                    n_copies,
                    &mut ws.permitted,
                    &mut ws.recomb_state,
                    &mut ws.trace,
                    &mut ws.fwd_nodes,
                    &mut ws.bwd_nodes,
                    &mut ws.bwd_scratch,
                    sink,
                );
                let hps = if n_markers == 0 {
                    (0..n_copies)
                        .map(|_| HapPair::new(sample, Vec::new(), Vec::new()))
                        .collect()
                } else {
                    build_hap_list(sample, &ws.recomb_state.alleles1, &ws.recomb_state.alleles2)
                };
                (hps, visited)
            },
        ))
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
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
    ) -> Vec<HapPair> {
        Self::sample_chunk_with_ref_rdag_and_pool(
            rdag,
            gl,
            p_recomb,
            chunk_consensus,
            n_copies,
            iter_seed,
            sample_range,
            gv,
            &GlBaumPool::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunk_with_ref_rdag_and_pool(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        Self::sample_chunk_with_ref_rdag_and_pool_weighted(
            rdag,
            gl,
            p_recomb,
            chunk_consensus,
            n_copies,
            iter_seed,
            sample_range,
            gv,
            1.0,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunk_with_ref_rdag_and_pool_weighted(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        gv: Option<&mut GenotypeValues>,
        gv_weight: f32,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        Self::sample_chunk_with_ref_rdag_and_pool_weighted_offset(
            rdag,
            gl,
            p_recomb,
            chunk_consensus,
            n_copies,
            iter_seed,
            sample_range,
            0,
            gv,
            gv_weight,
            pool,
        )
    }

    /// Like [`Self::sample_chunk_with_ref_rdag_and_pool_weighted`], offsetting RNG stream
    /// selection by `global_sample_offset` so sliced chunks draw the exact same per-sample seeds.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_chunk_with_ref_rdag_and_pool_weighted_offset(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        global_sample_offset: usize,
        gv: Option<&mut GenotypeValues>,
        gv_weight: f32,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        let _prof = profiler::guard_gl_baum();
        let _prof_recomb = profiler::guard_gl_baum_recomb();
        let reversed = gl.is_reversed();
        let n_markers = gl.n_markers();
        let max_nodes = rdag.dag().max_nodes().max(1);
        let seeds = per_sample_seeds_offset(
            iter_seed,
            global_sample_offset + sample_range.start,
            sample_range.len(),
        );

        run_parallel_sampling(
            gl,
            sample_range,
            max_nodes,
            pool,
            gv,
            |ws, sample, offset, gv_slice| {
                ws.prepare_recomb(seeds[offset], n_copies, n_markers);
                match chunk_consensus {
                    None => ws.permitted.reset_all_dag_edges(),
                    Some(consensus) => {
                        let hp = &consensus[offset];
                        rdag.populate_external_states_with_order(
                            &hp.alleles1,
                            &hp.alleles2,
                            reversed,
                            &mut ws.permitted,
                        );
                    }
                }
                let sink = match gv_slice {
                    Some(slice) if gv_weight != 1.0 => GtProbSink::AddGvWeightedF32 {
                        dst: slice,
                        weight: gv_weight,
                    },
                    Some(slice) => GtProbSink::AddGvF32(slice),
                    None => GtProbSink::None,
                };
                let visited = RecombSingleBaum::run_with_buffers(
                    rdag,
                    gl,
                    p_recomb,
                    sample,
                    n_copies,
                    &mut ws.permitted,
                    &mut ws.recomb_state,
                    &mut ws.trace,
                    &mut ws.fwd_nodes,
                    &mut ws.bwd_nodes,
                    &mut ws.bwd_scratch,
                    sink,
                );
                let hps = if n_markers == 0 {
                    (0..n_copies)
                        .map(|_| HapPair::new(sample, Vec::new(), Vec::new()))
                        .collect()
                } else {
                    build_hap_list(sample, &ws.recomb_state.alleles1, &ws.recomb_state.alleles2)
                };
                (hps, visited)
            },
        )
    }
}
