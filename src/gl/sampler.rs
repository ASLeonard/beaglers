//! `HapPairSampler`, `RecombHapPairSampler`, `GlBaumPool`, and `Weights` matching
//! `beagle4/main/{HapPairSampler,RecombHapPairSampler}.java`,
//! `beagle4/haplotype/Weights.java`, and `beagle4/sample/SamplerData.java`.

use crate::core::{Config, GeneticMap, MarkerTable, Pedigree, RefPanel, profiler};
use crate::gl::consensus::{ConsensusPhaser, GenotypeValues, HapPair};
use crate::gl::dag::{Dag, ImmutableDag, LinkageEquilibriumDag, MergeableDag};
use crate::gl::gl_view::GlView;
use crate::gl::recomb_baum::{
    DENSE_EXT_WINDOW_MARKERS, PermittedStates, RecombSamplingState, RecombSingleBaum,
    RecombSingleNodes, RestrictedDag,
};
use crate::gl::single_baum::{
    BackwardScratch, ForwardTraceArena, GtProbSink, SingleBaum, SingleSamplingState, build_hap_list,
};
use anyhow::Result;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::sync::Mutex;

pub(crate) const DEFAULT_N_INIT_LEVELS: usize = 500;
pub(crate) const UNPHASED_N_INIT_LEVELS: usize = 24;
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

/// Computes sex-aware per-haplotype DAG weights for `HapPairSampler` / `RecombHapPairSampler`.
///
/// - Autosomal / PAR (`!all_haploid`): delegates directly to [`compute_weights`].
/// - Non-PAR X (`all_haploid && !all_female_absent`): hemizygous males inherit X solely from
///   their mother (`1/sqrt(2)` if mother is in-cohort, `1.0` if founder or father-only duo);
///   females keep diploid parent downweighting.
/// - MSY (`all_haploid && all_female_absent`): known females receive weight `0.0`; non-females
///   inherit Y solely from their father (`0.5` if non-female father is in-cohort, `1.0` otherwise).
pub(crate) fn compute_weights_for_gl(
    ped: &Pedigree,
    gl: &GlView<'_>,
    hap_pairs: &[HapPair],
    n_ref_haps: usize,
) -> Vec<f32> {
    if !gl.is_all_haploid() {
        return compute_weights(ped, hap_pairs, n_ref_haps);
    }
    let samples = gl.base().samples();
    let all_fa = gl.is_all_female_absent();
    let all_1n = gl.is_all_1n();
    if !all_fa && !all_1n && !samples.any_hemizygous() {
        return compute_weights(ped, hap_pairs, n_ref_haps);
    }

    let n_samples = ped.n_samples();
    let mut cnts = vec![0usize; n_samples];
    for hp in hap_pairs {
        cnts[hp.sample_index] += 1;
    }

    let mut weights = Vec::with_capacity(2 * hap_pairs.len() + n_ref_haps);
    for hp in hap_pairs {
        let s = hp.sample_index;
        let cnt = cnts[s].max(1) as f32;
        if all_fa {
            if samples.is_female(s) {
                weights.push(0.0);
                weights.push(0.0);
            } else {
                let has_father = ped.father(s).is_some_and(|f| !samples.is_female(f));
                let w = if has_father { 0.5 / cnt } else { 1.0 / cnt };
                weights.push(0.5 * w);
                weights.push(0.5 * w);
            }
        } else if all_1n {
            let w = 1.0 / cnt;
            weights.push(0.5 * w);
            weights.push(0.5 * w);
        } else if samples.is_hemizygous(s) {
            let has_mother = ped.mother(s).is_some();
            let w = if has_mother {
                std::f32::consts::FRAC_1_SQRT_2 / cnt
            } else {
                1.0 / cnt
            };
            weights.push(0.5 * w);
            weights.push(0.5 * w);
        } else {
            let parent_cnt = usize::from(ped.father(s).is_some()) + usize::from(ped.mother(s).is_some());
            let wt = 1.0f32 / cnt;
            let min_wt = 0.01f32 / cnt;
            weights.push(if parent_cnt > 0 { min_wt } else { wt });
            weights.push(if parent_cnt == 2 { min_wt } else { wt });
        }
    }
    weights.resize(weights.len() + n_ref_haps, 1.0f32);
    weights
}

/// Zeroes transition probabilities `rr[j]` where both adjacent markers (`j - 1` and `j`)
/// are marked non-recombinant in `non_recomb_mask` (forward marker coordinates).
pub(crate) fn zero_non_recomb_rates(
    rr: &mut [f32],
    non_recomb_mask: Option<&crate::core::BitArray>,
    reversed: bool,
) {
    let Some(mask) = non_recomb_mask else {
        return;
    };
    let n = rr.len();
    for (j, slot) in rr.iter_mut().enumerate().skip(1) {
        let (prev_pm, cur_pm) = if reversed {
            (n - j, n - 1 - j)
        } else {
            (j - 1, j)
        };
        if mask.get(prev_pm) && mask.get(cur_pm) {
            *slot = 0.0;
        }
    }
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
        Self::initial_haps_with_pool_opts(config, gl, config.nsamples, None, iter_seed, pool)
    }

    pub(crate) fn initial_haps_with_pool_opts(
        _config: &Config,
        gl: &GlView<'_>,
        n_copies: usize,
        gv: Option<&mut GenotypeValues>,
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
            n_copies,
            iter_seed,
            0..gl.n_samples(),
            gv,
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
        Self::sample_with_pool_opts(
            config,
            ped,
            gl_fwd,
            ref_panel,
            hap_pairs,
            use_rev_dag,
            DEFAULT_N_INIT_LEVELS,
            config.nsamples,
            gv,
            iter_seed,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_with_pool_opts(
        config: &Config,
        ped: &Pedigree,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        n_init_levels: usize,
        n_copies: usize,
        gv: Option<&mut GenotypeValues>,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        let filtered_pairs: Option<Vec<HapPair>> =
            if gl_fwd.is_all_female_absent() && gl_fwd.base().samples().any_female() {
                Some(
                    hap_pairs
                        .iter()
                        .filter(|hp| !gl_fwd.base().samples().is_female(hp.sample_index))
                        .cloned()
                        .collect(),
                )
            } else {
                None
            };
        let active_pairs = filtered_pairs.as_deref().unwrap_or(hap_pairs);
        let n_ref_haps_chk = ref_panel.map_or(0, |r| r.n_haps());
        if active_pairs.is_empty() && n_ref_haps_chk == 0 {
            if n_copies == 0 {
                return Ok(Vec::new());
            }
            let n_markers = gl_fwd.n_markers();
            let mut out = Vec::with_capacity(gl_fwd.n_samples() * n_copies);
            for s in 0..gl_fwd.n_samples() {
                for _ in 0..n_copies {
                    out.push(HapPair::new(s, vec![0u8; n_markers], vec![0u8; n_markers]));
                }
            }
            return Ok(out);
        }
        let dag = {
            let _prof = profiler::guard_gl_dag();
            let n_ref_haps = n_ref_haps_chk;
            let weights = compute_weights_for_gl(ped, gl_fwd, active_pairs, n_ref_haps);
            let (mut flat_buf, mut chunk_costs) = pool.take_dag_buffers();
            let dag_res = MergeableDag::from_hap_pairs_pooled(
                gl_fwd.base().markers_arc().clone(),
                active_pairs,
                ref_panel,
                &weights,
                config.modelscale,
                n_init_levels,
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
            n_copies,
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
            if gl.sample_is_absent_all(sample) {
                let hps = (0..n_copies)
                    .map(|_| HapPair::new(sample, vec![0u8; n_markers], vec![0u8; n_markers]))
                    .collect();
                return (hps, 0);
            }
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
            let hps = if n_markers == 0 || n_copies == 0 {
                Vec::new()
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
        Self::sample_with_pool_weighted_opts(
            config,
            ped,
            gen_map,
            gl_fwd,
            ref_panel,
            hap_pairs,
            use_rev_dag,
            DEFAULT_N_INIT_LEVELS,
            config.nsamples,
            true,
            gv,
            gv_weight,
            iter_seed,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_with_pool_weighted_opts(
        config: &Config,
        ped: &Pedigree,
        gen_map: &GeneticMap,
        gl_fwd: &GlView<'_>,
        ref_panel: Option<&RefPanel>,
        hap_pairs: &[HapPair],
        use_rev_dag: bool,
        n_init_levels: usize,
        n_copies: usize,
        sparse_supplement: bool,
        gv: Option<&mut GenotypeValues>,
        gv_weight: f32,
        iter_seed: u64,
        pool: &GlBaumPool,
    ) -> Result<Vec<HapPair>> {
        let markers = gl_fwd.base().markers_arc();
        let n_ref_haps_chk = ref_panel.map_or(0, |r| r.n_haps());
        let filter_msy_females =
            gl_fwd.is_all_female_absent() && gl_fwd.base().samples().any_female();
        let mut sample_to_active: Option<Vec<usize>> = None;
        let (p_recomb, rdag) = {
            let _prof = profiler::guard_gl_dag();
            let consensus = ConsensusPhaser::run(markers, hap_pairs);
            let filtered_consensus: Option<Vec<HapPair>> = if filter_msy_females {
                let mut map = vec![usize::MAX; gl_fwd.n_samples()];
                let mut active = Vec::with_capacity(consensus.len());
                for hp in &consensus {
                    if !gl_fwd.base().samples().is_female(hp.sample_index) {
                        map[hp.sample_index] = active.len();
                        active.push(hp.clone());
                    }
                }
                sample_to_active = Some(map);
                Some(active)
            } else {
                None
            };
            let active_consensus = filtered_consensus.as_deref().unwrap_or(&consensus);
            if active_consensus.is_empty() && n_ref_haps_chk == 0 {
                if n_copies == 0 {
                    return Ok(Vec::new());
                }
                let n_markers = gl_fwd.n_markers();
                let mut out = Vec::with_capacity(gl_fwd.n_samples() * n_copies);
                for s in 0..gl_fwd.n_samples() {
                    for _ in 0..n_copies {
                        out.push(HapPair::new(s, vec![0u8; n_markers], vec![0u8; n_markers]));
                    }
                }
                return Ok(out);
            }
            let n_ref_haps = n_ref_haps_chk;
            let weights = compute_weights_for_gl(ped, gl_fwd, active_consensus, n_ref_haps);
            let (mut flat_buf, mut chunk_costs) = pool.take_dag_buffers();
            let dag_res = MergeableDag::from_hap_pairs_pooled(
                markers.clone(),
                active_consensus,
                ref_panel,
                &weights,
                config.modelscale,
                n_init_levels,
                use_rev_dag,
                Some(&mut flat_buf),
                Some(&mut chunk_costs),
            );
            pool.put_dag_buffers(flat_buf, chunk_costs);
            let dag = dag_res?;
            let mut p_recomb =
                compute_recomb_rate(markers, gen_map, config.mapscale, &dag, use_rev_dag)?;
            zero_non_recomb_rates(&mut p_recomb, gl_fwd.non_recomb_mask(), use_rev_dag);
            let rdag = RestrictedDag::new(
                dag,
                active_consensus,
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

        Ok(run_parallel_sampling(
            &gl,
            0..n_samples,
            max_nodes,
            pool,
            gv,
            |ws, sample, _offset, gv_slice| {
                if gl.sample_is_absent_all(sample) {
                    let hps = (0..n_copies)
                        .map(|_| HapPair::new(sample, vec![0u8; n_markers], vec![0u8; n_markers]))
                        .collect();
                    return (hps, 0);
                }
                ws.prepare_recomb(seeds[sample], n_copies, n_markers);
                let active_idx = sample_to_active
                    .as_deref()
                    .map_or(sample, |m| m[sample]);
                ws.permitted.set_sparse_supplement(sparse_supplement);
                rdag.populate_single_states(active_idx, &mut ws.permitted);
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
                let hps = if n_markers == 0 || n_copies == 0 {
                    Vec::new()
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
        Self::sample_chunk_with_ref_rdag_and_pool_weighted_opts(
            rdag,
            gl,
            p_recomb,
            chunk_consensus,
            n_copies,
            true,
            iter_seed,
            sample_range,
            global_sample_offset,
            gv,
            gv_weight,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_chunk_with_ref_rdag_and_pool_weighted_opts(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        chunk_consensus: Option<&[HapPair]>,
        n_copies: usize,
        sparse_supplement: bool,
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
                if gl.sample_is_absent_all(sample) {
                    let hps = (0..n_copies)
                        .map(|_| HapPair::new(sample, vec![0u8; n_markers], vec![0u8; n_markers]))
                        .collect();
                    return (hps, 0);
                }
                ws.prepare_recomb(seeds[offset], n_copies, n_markers);
                ws.permitted.set_sparse_supplement(sparse_supplement);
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
                let hps = if n_markers == 0 || n_copies == 0 {
                    Vec::new()
                } else {
                    build_hap_list(sample, &ws.recomb_state.alleles1, &ws.recomb_state.alleles2)
                };
                (hps, visited)
            },
        )
    }

    /// Runs a recombinant initialization pass restricted to each marker's allele-stratified
    /// `top_fallback_edges` (`<= 32` edges/hap), avoiding non-recombinant `SingleBaum` crashes
    /// on ref-only DAGs while staying invariant to `--sample-chunk`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_init_top_fallback_with_ref_rdag_offset(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        n_copies: usize,
        iter_seed: u64,
        sample_range: std::ops::Range<usize>,
        global_sample_offset: usize,
        pool: &GlBaumPool,
    ) -> Vec<HapPair> {
        let _prof = profiler::guard_gl_baum();
        let _prof_recomb = profiler::guard_gl_baum_recomb();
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
            None,
            |ws, sample, offset, _gv_slice| {
                if gl.sample_is_absent_all(sample) {
                    let hps = (0..n_copies)
                        .map(|_| HapPair::new(sample, vec![0u8; n_markers], vec![0u8; n_markers]))
                        .collect();
                    return (hps, 0);
                }
                ws.prepare_recomb(seeds[offset], n_copies, n_markers);
                let init_cap = if n_markers > DENSE_EXT_WINDOW_MARKERS {
                    16
                } else {
                    24
                };
                ws.permitted.set_sparse_supplement(true);
                ws.permitted.reset_top_fallback_only(init_cap);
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
                    GtProbSink::None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        BitArray, GlMatrix, HaploidMarkerMasks, MarkerTable, SampleSex, SampleTable,
    };
    use std::io::Cursor;
    use std::sync::Arc;

    #[test]
    fn compute_weights_for_gl_respects_msy_and_x_pedigree_biology() {
        let mut mt = MarkerTable::new();
        mt.push(0, 1000, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 2000, -1, "m1", "C", &["T"], None).unwrap();
        let markers = Arc::new(mt);

        let ids = vec![
            "F_mom".to_string(),
            "M_dad".to_string(),
            "M_son_trio".to_string(),
            "M_son_mat_only".to_string(),
            "F_dau_trio".to_string(),
            "M_son_dad_only".to_string(),
        ];
        let mut samples = SampleTable::all_diploid(ids).unwrap();
        let sex_tsv = "\
IID\tSEX
F_mom\t2
M_dad\t1
M_son_trio\t1
M_son_mat_only\t1
F_dau_trio\t2
M_son_dad_only\t1
";
        samples
            .apply_sex_map_reader(Cursor::new(sex_tsv), "test_sex_map")
            .unwrap();
        assert_eq!(samples.sex(0), SampleSex::Female);
        assert_eq!(samples.sex(1), SampleSex::Male);
        let ped_tsv = "\
FAM F_mom 0 0 2 -9
FAM M_dad 0 0 1 -9
FAM M_son_trio M_dad F_mom 1 -9
FAM M_son_mat_only 0 F_mom 1 -9
FAM F_dau_trio M_dad F_mom 2 -9
FAM M_son_dad_only M_dad 0 1 -9
";
        let ped = Pedigree::from_reader(&samples, Cursor::new(ped_tsv)).unwrap();

        let mut builder = GlMatrix::builder(markers, Arc::new(samples));
        builder.push_marker_pls(&[0u8; 6 * 3]).unwrap();
        builder.push_marker_pls(&[0u8; 6 * 3]).unwrap();
        let gl_mat = builder.build().unwrap();
        let hap_pairs: Vec<HapPair> = (0..6)
            .map(|s| HapPair::new(s, vec![0, 0], vec![0, 0]))
            .collect();

        let mut all_bits = BitArray::new(2);
        all_bits.set(0);
        all_bits.set(1);

        // MSY: females -> 0.0; father-son -> 0.5 total; mother-only / founder -> 1.0 total.
        let msy_masks = HaploidMarkerMasks {
            haploid: Some((all_bits.clone(), true)),
            female_absent: Some((all_bits.clone(), true)),
            all_1n: None,
            non_recombinant: Some((all_bits.clone(), true)),
        };
        let gl_msy = GlView::new(&gl_mat).with_region_masks(&msy_masks);
        let w_msy = compute_weights_for_gl(&ped, &gl_msy, &hap_pairs, 0);
        let sum_pair = |w: &[f32], s: usize| w[2 * s] + w[2 * s + 1];
        assert_eq!(sum_pair(&w_msy, 0), 0.0); // F_mom
        assert!((sum_pair(&w_msy, 1) - 1.0).abs() < 1e-6); // M_dad
        assert!((sum_pair(&w_msy, 2) - 0.5).abs() < 1e-6); // M_son_trio
        assert!((sum_pair(&w_msy, 3) - 1.0).abs() < 1e-6); // M_son_mat_only
        assert_eq!(sum_pair(&w_msy, 4), 0.0); // F_dau_trio
        assert!((sum_pair(&w_msy, 5) - 0.5).abs() < 1e-6); // M_son_dad_only

        // Non-PAR X: male with mother -> FRAC_1_SQRT_2 total; male with father-only -> 1.0; females match diploid.
        let x_masks = HaploidMarkerMasks {
            haploid: Some((all_bits, true)),
            female_absent: None,
            all_1n: None,
            non_recombinant: None,
        };
        let gl_x = GlView::new(&gl_mat).with_region_masks(&x_masks);
        let w_x = compute_weights_for_gl(&ped, &gl_x, &hap_pairs, 0);
        let w_dip = compute_weights(&ped, &hap_pairs, 0);
        assert!((sum_pair(&w_x, 1) - 1.0).abs() < 1e-6); // M_dad
        assert!((sum_pair(&w_x, 2) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6); // M_son_trio
        assert!((sum_pair(&w_x, 3) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6); // M_son_mat_only
        assert!((sum_pair(&w_x, 5) - 1.0).abs() < 1e-6); // M_son_dad_only
        assert_eq!(&w_x[0..2], &w_dip[0..2]); // F_mom
        assert_eq!(&w_x[8..10], &w_dip[8..10]); // F_dau_trio
    }
}
