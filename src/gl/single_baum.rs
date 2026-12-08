//! `SingleNodes`, `ForwardTraceArena`, and `SingleBaum`
//! matching `beagle4/sample/{SingleNodes,SingleBaumLevel,SingleBaum}.java`.

use crate::gl::consensus::HapPair;
use crate::gl::dag::Dag;
use crate::gl::gl_view::GlView;
use crate::core::{BeagleRng, genotype_index};

const INITIAL_LEVEL_CAPACITY: usize = 400;
const MIN_VALUE: f32 = 100.0 * f32::MIN_POSITIVE;
const LOAD_FACTOR: f32 = 0.75;
const FLAT_NODE_LIMIT: usize = 512;
const BEAM_REL_CUTOFF: f32 = 1e-6;

#[derive(Debug, Clone, Copy)]
struct FlatNodePair {
    node1: u16,
    node2: u16,
    idx: u32,
}

/// Lookup table storing ordered DAG node pairs `(node1, node2)` and accumulated
/// probability mass (`beagle4/sample/SingleNodes.java`).
///
/// Uses a generation-stamped flat lookup table + compact active-pair list when
/// level `n_nodes <= 512`, and falls back to open-addressed double hashing otherwise.
#[derive(Debug, Clone)]
pub struct SingleNodes {
    use_flat: bool,
    level_n_nodes: usize,
    stride: usize,
    cur_gen: u32,
    gen_stamp: Vec<u32>,
    flat_value: Vec<f32>,
    flat_entries: Vec<FlatNodePair>,
    size: usize,
    capacity: usize,
    rehash_threshold: usize,
    index: Vec<usize>,
    node1: Vec<u32>,
    node2: Vec<u32>,
    value: Vec<f32>,
}

impl Default for SingleNodes {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleNodes {
    pub fn new() -> Self {
        Self::new_for_level(FLAT_NODE_LIMIT + 1)
    }

    pub(crate) fn new_for_level(n_nodes: usize) -> Self {
        let n_nodes = n_nodes.max(1);
        let use_flat = n_nodes <= FLAT_NODE_LIMIT;
        let (stride, gen_stamp, flat_value, capacity, index, node1, node2, value) = if use_flat {
            let needed = n_nodes * n_nodes;
            (
                n_nodes,
                vec![0u32; needed],
                vec![0.0f32; needed],
                0usize,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        } else {
            let capacity = 1usize << 10;
            (
                0usize,
                Vec::new(),
                Vec::new(),
                capacity,
                vec![0; capacity],
                vec![0; capacity],
                vec![0; capacity],
                vec![0.0; capacity],
            )
        };
        let rehash_threshold = (LOAD_FACTOR * (capacity as f32)) as usize;
        Self {
            use_flat,
            level_n_nodes: if use_flat { n_nodes } else { 0 },
            stride,
            cur_gen: 1,
            gen_stamp,
            flat_value,
            flat_entries: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            size: 0,
            capacity,
            rehash_threshold,
            index,
            node1,
            node2,
            value,
        }
    }

    fn ensure_hash_allocated(&mut self) {
        if self.capacity == 0 {
            let capacity = 1usize << 10;
            self.capacity = capacity;
            self.rehash_threshold = (LOAD_FACTOR * (capacity as f32)) as usize;
            self.index = vec![0; capacity];
            self.node1 = vec![0; capacity];
            self.node2 = vec![0; capacity];
            self.value = vec![0.0; capacity];
        }
    }

    #[inline]
    fn hash1(node1: u32, node2: u32) -> u64 {
        let mut hash: u64 = 5;
        hash = hash.wrapping_mul(71).wrapping_add(node1 as u64);
        hash = hash.wrapping_mul(71).wrapping_add(node2 as u64);
        hash
    }

    #[inline]
    fn hash2(node1: u32, node2: u32) -> u64 {
        let mut hash: u64 = 7;
        hash = hash.wrapping_mul(97).wrapping_add(node1 as u64);
        hash = hash.wrapping_mul(97).wrapping_add(node2 as u64);
        hash
    }

    #[inline]
    fn slot(&self, node1: u32, node2: u32) -> usize {
        let mask = self.capacity - 1;
        let h1 = Self::hash1(node1, node2);
        let mut h2 = Self::hash2(node1, node2);
        if (h2 & 1) == 0 {
            h2 = h2.wrapping_add(1);
        }
        let mut l = h1;
        for _ in 0..self.capacity {
            let i = (l as usize) & mask;
            if self.value[i] == 0.0 || (self.node1[i] == node1 && self.node2[i] == node2) {
                return i;
            }
            l = l.wrapping_add(h2);
        }
        unreachable!("SingleNodes hash table full")
    }

    fn rehash(&mut self) {
        let new_cap = self.capacity * 2;
        let old_index = std::mem::replace(&mut self.index, vec![0; new_cap]);
        let old_node1 = std::mem::replace(&mut self.node1, vec![0; new_cap]);
        let old_node2 = std::mem::replace(&mut self.node2, vec![0; new_cap]);
        let old_value = std::mem::replace(&mut self.value, vec![0.0; new_cap]);
        self.capacity = new_cap;
        self.rehash_threshold = (LOAD_FACTOR * (new_cap as f32)) as usize;

        for j in 0..self.size {
            let old_ind = old_index[j];
            let n1 = old_node1[old_ind];
            let n2 = old_node2[old_ind];
            let new_ind = self.slot(n1, n2);
            self.index[j] = new_ind;
            self.node1[new_ind] = n1;
            self.node2[new_ind] = n2;
            self.value[new_ind] = old_value[old_ind];
        }
    }

    #[inline]
    pub fn sum_update(&mut self, node1: usize, node2: usize, value: f32) {
        debug_assert!(value > 0.0 && value.is_finite());
        if self.use_flat {
            debug_assert!(node1 < self.level_n_nodes && node2 < self.level_n_nodes);
            let idx = node1 * self.stride + node2;
            if self.gen_stamp[idx] != self.cur_gen {
                self.gen_stamp[idx] = self.cur_gen;
                self.flat_value[idx] = value;
                self.flat_entries.push(FlatNodePair {
                    node1: node1 as u16,
                    node2: node2 as u16,
                    idx: idx as u32,
                });
                self.size += 1;
            } else {
                self.flat_value[idx] += value;
            }
            return;
        }
        let n1 = node1 as u32;
        let n2 = node2 as u32;
        let i = self.slot(n1, n2);
        let add_node = self.value[i] == 0.0;
        self.value[i] += value;
        if add_node {
            self.index[self.size] = i;
            self.size += 1;
            self.node1[i] = n1;
            self.node2[i] = n2;
            if self.size >= self.rehash_threshold {
                self.rehash();
            }
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn enum_node1(&self, idx: usize) -> usize {
        if self.use_flat {
            self.flat_entries[idx].node1 as usize
        } else {
            self.node1[self.index[idx]] as usize
        }
    }

    #[inline]
    pub fn enum_node2(&self, idx: usize) -> usize {
        if self.use_flat {
            self.flat_entries[idx].node2 as usize
        } else {
            self.node2[self.index[idx]] as usize
        }
    }

    #[inline]
    pub fn enum_value(&self, idx: usize) -> f32 {
        if self.use_flat {
            self.flat_value[self.flat_entries[idx].idx as usize]
        } else {
            self.value[self.index[idx]]
        }
    }

    #[inline]
    pub fn value(&self, node1: usize, node2: usize) -> f32 {
        if self.use_flat {
            if node1 >= self.level_n_nodes || node2 >= self.level_n_nodes {
                return 0.0;
            }
            let idx = node1 * self.stride + node2;
            if self.gen_stamp[idx] == self.cur_gen {
                self.flat_value[idx]
            } else {
                0.0
            }
        } else {
            self.value[self.slot(node1 as u32, node2 as u32)]
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        if self.use_flat {
            self.flat_entries.clear();
            self.size = 0;
            self.advance_gen();
        } else {
            for j in 0..self.size {
                self.value[self.index[j]] = 0.0;
            }
            self.size = 0;
        }
    }

    #[inline]
    fn advance_gen(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.gen_stamp.fill(0);
            self.cur_gen = 1;
        }
    }

    #[inline]
    pub(crate) fn for_each_active_pair(&self, mut f: impl FnMut(usize, usize)) {
        if self.use_flat {
            for e in &self.flat_entries {
                f(e.node1 as usize, e.node2 as usize);
            }
        } else {
            for j in 0..self.size {
                let ind = self.index[j];
                f(self.node1[ind] as usize, self.node2[ind] as usize);
            }
        }
    }

    /// Clears all entries and configures flat-table mode when `n_nodes <= 512`,
    /// reusing allocations across levels and samples.
    #[inline]
    pub fn clear_for_level(&mut self, n_nodes: usize) {
        if self.use_flat {
            self.flat_entries.clear();
            self.size = 0;
        } else {
            for j in 0..self.size {
                self.value[self.index[j]] = 0.0;
            }
            self.size = 0;
        }

        if n_nodes <= FLAT_NODE_LIMIT {
            let stride = n_nodes.max(1);
            let needed = stride * stride;
            if self.gen_stamp.len() < needed {
                self.gen_stamp.resize(needed, 0);
                self.flat_value.resize(needed, 0.0);
            }
            self.use_flat = true;
            self.level_n_nodes = stride;
            self.stride = stride;
            self.advance_gen();
        } else {
            self.use_flat = false;
            self.level_n_nodes = n_nodes;
            self.ensure_hash_allocated();
        }
    }
}

/// Stack-resident 4x4 emission likelihood cache for `<= 4` alleles.
pub(crate) struct EmCache {
    use_cache: bool,
    table: [f32; 16],
}

impl EmCache {
    #[inline]
    pub(crate) fn new(gl: &GlView<'_>, marker: usize, sample: usize) -> Self {
        let n_al = gl.n_alleles(marker);
        let use_cache = n_al <= 4;
        let mut table = [0.0f32; 16];
        if use_cache {
            for a1 in 0..n_al {
                for a2 in 0..n_al {
                    table[(a1 << 2) | a2] = gl.gl(marker, sample, a1, a2);
                }
            }
        }
        Self { use_cache, table }
    }

    #[inline]
    pub(crate) fn get(&self, gl: &GlView<'_>, marker: usize, sample: usize, s1: usize, s2: usize) -> f32 {
        if self.use_cache {
            self.table[(s1 << 2) | s2]
        } else {
            gl.gl(marker, sample, s1, s2)
        }
    }
}

/// Contiguous flat forward-trace arena for single-pass forward/backward sampling
/// in `SingleBaum` and `RecombSingleBaum` (12 bytes per active state).
#[derive(Debug, Clone)]
pub(crate) struct ForwardTraceArena {
    pub(crate) level_offsets: Vec<u32>,
    pub(crate) fwd_value_sums: Vec<f32>,
    pub(crate) edges1: Vec<u32>,
    pub(crate) edges2: Vec<u32>,
    pub(crate) fwd_values: Vec<f32>,
    pub(crate) bwd_scratch: Vec<f32>,
    pub(crate) gt_scratch: Vec<f32>,
}

impl ForwardTraceArena {
    pub(crate) fn new(n_markers: usize) -> Self {
        let mut level_offsets = Vec::with_capacity(n_markers + 1);
        level_offsets.push(0);
        let init_states = n_markers.saturating_mul(8);
        Self {
            level_offsets,
            fwd_value_sums: Vec::with_capacity(n_markers),
            edges1: Vec::with_capacity(init_states),
            edges2: Vec::with_capacity(init_states),
            fwd_values: Vec::with_capacity(init_states),
            bwd_scratch: Vec::new(),
            gt_scratch: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self, n_markers: usize) {
        self.level_offsets.clear();
        self.level_offsets.reserve(n_markers + 1);
        self.level_offsets.push(0);
        self.fwd_value_sums.clear();
        self.fwd_value_sums.reserve(n_markers);
        self.edges1.clear();
        self.edges2.clear();
        self.fwd_values.clear();
    }

    #[inline]
    pub(crate) fn cur_offset(&self) -> usize {
        self.edges1.len()
    }

    #[inline]
    pub(crate) fn push_state(&mut self, e1: u32, e2: u32, fwd_val: f32) {
        self.edges1.push(e1);
        self.edges2.push(e2);
        self.fwd_values.push(fwd_val);
    }

    #[inline]
    pub(crate) fn finish_level(&mut self, start: usize, value_sum: f32) -> std::ops::Range<usize> {
        let end = self.edges1.len();
        if value_sum > 0.0 {
            let inv = 1.0 / value_sum;
            for v in &mut self.fwd_values[start..end] {
                *v *= inv;
            }
        }
        self.fwd_value_sums.push(value_sum);
        self.level_offsets
            .push(u32::try_from(end).expect("ForwardTraceArena state count exceeds u32::MAX"));
        start..end
    }

    #[inline]
    pub(crate) fn level_range(&self, marker: usize) -> std::ops::Range<usize> {
        (self.level_offsets[marker] as usize)..(self.level_offsets[marker + 1] as usize)
    }

    #[inline]
    pub(crate) fn write_normalized_gt_probs(
        &mut self,
        gt_probs_sum: f32,
        n_gt: usize,
        dst: &mut [f64],
    ) {
        if gt_probs_sum > 0.0 {
            let inv_gt = 1.0 / gt_probs_sum;
            for (g_dst, &g_src) in dst.iter_mut().zip(self.gt_scratch[..n_gt].iter()) {
                *g_dst = (g_src * inv_gt) as f64;
            }
        } else {
            let u = (1.0 / (n_gt.max(1) as f32)) as f64;
            dst[..n_gt].fill(u);
        }
    }
}

/// Forward-backward HMM sampler without recombination (`beagle4/sample/SingleBaum.java`).
pub struct SingleBaum<'a, D: Dag> {
    dag: &'a D,
    gl: &'a GlView<'a>,
    n_markers: usize,
    n_samples_per_individual: usize,
    rng: BeagleRng,
    marker_gt_offsets: Vec<usize>,
    node1: Vec<usize>,
    node2: Vec<usize>,
    node_value: Vec<f64>,
    alleles1: Vec<Vec<u8>>,
    alleles2: Vec<Vec<u8>>,
    trace: ForwardTraceArena,
    fwd_nodes: SingleNodes,
    bwd_nodes: SingleNodes,
}

impl<'a, D: Dag> SingleBaum<'a, D> {
    pub fn new(
        dag: &'a D,
        gl: &'a GlView<'a>,
        seed: i64,
        n_samples_per_individual: usize,
    ) -> Self {
        assert_eq!(dag.n_levels(), gl.n_markers());
        assert!(n_samples_per_individual >= 1);
        let n_markers = dag.n_levels();
        let marker_gt_offsets = compute_marker_gt_offsets(gl);

        Self {
            dag,
            gl,
            n_markers,
            n_samples_per_individual,
            rng: BeagleRng::new(seed),
            marker_gt_offsets,
            node1: vec![0; n_samples_per_individual],
            node2: vec![0; n_samples_per_individual],
            node_value: vec![0.0; n_samples_per_individual],
            alleles1: vec![vec![0u8; n_markers]; n_samples_per_individual],
            alleles2: vec![vec![0u8; n_markers]; n_samples_per_individual],
            trace: ForwardTraceArena::new(n_markers),
            fwd_nodes: SingleNodes::new(),
            bwd_nodes: SingleNodes::new(),
        }
    }

    /// Reseeds the RNG before reusing this scratch buffer on another sample.
    #[inline]
    pub fn reseed(&mut self, seed: i64) {
        self.rng = BeagleRng::new(seed);
    }

    /// Samples `n_samples_per_individual` phased `HapPair`s for `sample`, optionally
    /// writing posterior genotype probabilities into `gt_probs`.
    pub fn random_sample(
        &mut self,
        sample: usize,
        mut gt_probs: Option<&mut [f64]>,
    ) -> Vec<HapPair> {
        if self.n_markers == 0 {
            return (0..self.n_samples_per_individual)
                .map(|_| HapPair::new(sample, Vec::new(), Vec::new()))
                .collect();
        }
        self.forward_algorithm(sample);
        let last_m = self.n_markers - 1;
        self.save_current_data(last_m, sample);
        if let Some(ref mut gp) = gt_probs {
            self.init_backward_nodes(last_m);
            self.backward_step(last_m, sample, gp);
        }
        for m in (0..last_m).rev() {
            self.save_current_data(m, sample);
            if let Some(ref mut gp) = gt_probs {
                self.backward_step(m, sample, gp);
            }
        }
        self.hap_list(sample)
    }

    fn hap_list(&self, sample: usize) -> Vec<HapPair> {
        build_hap_list(sample, &self.alleles1, &self.alleles2)
    }

    fn save_current_data(&mut self, marker: usize, sample: usize) {
        for copy in 0..self.n_samples_per_individual {
            let state = if marker + 1 == self.n_markers {
                self.initial_random_state(marker)
            } else {
                self.random_previous_state(
                    marker,
                    self.node1[copy],
                    self.node2[copy],
                    self.node_value[copy],
                )
            };
            let e1 = self.trace.edges1[state] as usize;
            let e2 = self.trace.edges2[state] as usize;
            self.node1[copy] = self.dag.parent_node(marker, e1);
            self.node2[copy] = self.dag.parent_node(marker, e2);
            self.node_value[copy] = self.parent_sum(marker, sample, state);
            self.alleles1[copy][marker] = self.dag.symbol(marker, e1) as u8;
            self.alleles2[copy][marker] = self.dag.symbol(marker, e2) as u8;
        }
    }

    fn initial_random_state(&mut self, marker: usize) -> usize {
        let range = self.trace.level_range(marker);
        let d = self.rng.next_double();
        let mut sum = 0.0f64;
        for j in range.clone() {
            sum += self.trace.fwd_values[j] as f64;
            if d <= sum {
                return j;
            }
        }
        range.end - 1
    }

    fn parent_sum(&self, marker: usize, sample: usize, state: usize) -> f64 {
        let fwd_val =
            (self.trace.fwd_value_sums[marker] as f64) * (self.trace.fwd_values[state] as f64);
        let e1 = self.trace.edges1[state] as usize;
        let e2 = self.trace.edges2[state] as usize;
        let tp1 = self.dag.cond_edge_prob(marker, e1) as f64;
        let tp2 = self.dag.cond_edge_prob(marker, e2) as f64;
        let s1 = self.dag.symbol(marker, e1);
        let s2 = self.dag.symbol(marker, e2);
        let ep = self.gl.gl(marker, sample, s1, s2) as f64;
        let denom = ep * tp1 * tp2;
        if denom > 0.0 {
            fwd_val / denom
        } else {
            fwd_val / (tp1 * tp2)
        }
    }

    fn random_previous_state(
        &mut self,
        marker: usize,
        node1: usize,
        node2: usize,
        node_val: f64,
    ) -> usize {
        let range = self.trace.level_range(marker);
        let d = self.rng.next_double() * node_val;
        let mut sum = 0.0f64;
        for j in range.clone() {
            let cn1 = self.dag.child_node(marker, self.trace.edges1[j] as usize);
            let cn2 = self.dag.child_node(marker, self.trace.edges2[j] as usize);
            if cn1 == node1 && cn2 == node2 {
                sum += self.trace.fwd_values[j] as f64;
                if d <= sum {
                    return j;
                }
            }
        }
        range.end - 1
    }

    fn forward_algorithm(&mut self, sample: usize) {
        self.trace.reset(self.n_markers);
        self.fwd_nodes.clear_for_level(self.dag.n_parent_nodes(0));
        self.fwd_nodes.sum_update(0, 0, 1.0);

        for marker in 0..self.n_markers {
            let start = self.trace.cur_offset();
            let em_cache = EmCache::new(self.gl, marker, sample);

            let cutoff = if self.fwd_nodes.size() > 1 {
                let mut max_val = 0.0f32;
                for j in 0..self.fwd_nodes.size() {
                    let v = self.fwd_nodes.enum_value(j);
                    if v > max_val {
                        max_val = v;
                    }
                }
                BEAM_REL_CUTOFF * max_val
            } else {
                0.0
            };

            let mut value_sum = 0.0f32;
            // Second pass falls back to unmasked transition probs when no edge emits ep > 0 (`--gl-ref-dag`).
            for check_ep in [true, false] {
                for j in 0..self.fwd_nodes.size() {
                    let node_val = self.fwd_nodes.enum_value(j);
                    if node_val < cutoff {
                        continue;
                    }
                    let node1 = self.fwd_nodes.enum_node1(j);
                    let node2 = self.fwd_nodes.enum_node2(j);
                    let n_out1 = self.dag.n_out_edges(marker, node1);
                    let n_out2 = self.dag.n_out_edges(marker, node2);
                    for i1 in 0..n_out1 {
                        let edge1 = self.dag.out_edge(marker, node1, i1);
                        let sym1 = self.dag.symbol(marker, edge1);
                        let tp1 = self.dag.cond_edge_prob(marker, edge1);
                        for i2 in 0..n_out2 {
                            let edge2 = self.dag.out_edge(marker, node2, i2);
                            let ep = if check_ep {
                                let sym2 = self.dag.symbol(marker, edge2);
                                let ep = em_cache.get(self.gl, marker, sample, sym1, sym2);
                                if ep <= 0.0 {
                                    continue;
                                }
                                ep
                            } else {
                                1.0
                            };
                            let tp2 = self.dag.cond_edge_prob(marker, edge2);
                            let mut fwd_val = ep * node_val * (tp1 * tp2);
                            if fwd_val < MIN_VALUE && node_val > 0.0 {
                                fwd_val = MIN_VALUE;
                            }
                            self.trace.push_state(edge1 as u32, edge2 as u32, fwd_val);
                            value_sum += fwd_val;
                        }
                    }
                }
                if self.trace.cur_offset() > start {
                    break;
                }
            }

            let range = self.trace.finish_level(start, value_sum);
            self.fwd_nodes
                .clear_for_level(self.dag.n_child_nodes(marker));
            for k in range {
                let cn1 = self.dag.child_node(marker, self.trace.edges1[k] as usize);
                let cn2 = self.dag.child_node(marker, self.trace.edges2[k] as usize);
                self.fwd_nodes
                    .sum_update(cn1, cn2, self.trace.fwd_values[k]);
            }
        }
    }

    fn init_backward_nodes(&mut self, last_marker: usize) {
        self.bwd_nodes
            .clear_for_level(self.dag.n_child_nodes(last_marker));
        for j in self.trace.level_range(last_marker) {
            let cn1 = self.dag.child_node(last_marker, self.trace.edges1[j] as usize);
            let cn2 = self.dag.child_node(last_marker, self.trace.edges2[j] as usize);
            self.bwd_nodes.sum_update(cn1, cn2, 1.0);
        }
    }

    fn backward_step(&mut self, marker: usize, sample: usize, gt_probs: &mut [f64]) {
        let range = self.trace.level_range(marker);
        let size = range.len();
        self.trace.bwd_scratch.resize(size, 0.0);

        let mut bwd_sum = 0.0f32;
        for (local_j, j) in range.clone().enumerate() {
            let cn1 = self.dag.child_node(marker, self.trace.edges1[j] as usize);
            let cn2 = self.dag.child_node(marker, self.trace.edges2[j] as usize);
            let bv = self.bwd_nodes.value(cn1, cn2);
            self.trace.bwd_scratch[local_j] = bv;
            bwd_sum += bv;
        }
        self.bwd_nodes
            .clear_for_level(self.dag.n_parent_nodes(marker));

        let n_gt = self.gl.n_genotypes(marker);
        let base = self.marker_gt_offsets[marker];
        let gp_dst = &mut gt_probs[base..base + n_gt];
        if self.trace.gt_scratch.len() < n_gt {
            self.trace.gt_scratch.resize(n_gt, 0.0);
        }
        if bwd_sum <= 0.0 {
            self.trace.write_normalized_gt_probs(0.0, n_gt, gp_dst);
            return;
        }

        let em_cache = EmCache::new(self.gl, marker, sample);
        let inv_bwd = 1.0 / bwd_sum;
        self.trace.gt_scratch[..n_gt].fill(0.0);
        let mut gt_probs_sum = 0.0f32;

        for (local_j, j) in range.enumerate() {
            let bv_norm = self.trace.bwd_scratch[local_j] * inv_bwd;
            let e1 = self.trace.edges1[j] as usize;
            let e2 = self.trace.edges2[j] as usize;
            let s1 = self.dag.symbol(marker, e1);
            let s2 = self.dag.symbol(marker, e2);
            let tp1 = self.dag.cond_edge_prob(marker, e1);
            let tp2 = self.dag.cond_edge_prob(marker, e2);

            let state_prob = self.trace.fwd_values[j] * bv_norm;
            self.trace.gt_scratch[genotype_index(s1, s2)] += state_prob;
            gt_probs_sum += state_prob;

            let ep = em_cache.get(self.gl, marker, sample, s1, s2);
            let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
            if bwd_val < MIN_VALUE && bv_norm > 0.0 {
                bwd_val = MIN_VALUE;
            }
            if bwd_val > 0.0 {
                let pn1 = self.dag.parent_node(marker, e1);
                let pn2 = self.dag.parent_node(marker, e2);
                self.bwd_nodes.sum_update(pn1, pn2, bwd_val);
            }
        }

        self.trace
            .write_normalized_gt_probs(gt_probs_sum, n_gt, gp_dst);
    }
}

pub(crate) fn compute_marker_gt_offsets(gl: &GlView<'_>) -> Vec<usize> {
    let n_markers = gl.n_markers();
    let mut offsets = Vec::with_capacity(n_markers + 1);
    let mut acc = 0usize;
    for m in 0..n_markers {
        offsets.push(acc);
        acc += gl.n_genotypes(m);
    }
    offsets.push(acc);
    offsets
}

pub(crate) fn build_hap_list(sample: usize, alleles1: &[Vec<u8>], alleles2: &[Vec<u8>]) -> Vec<HapPair> {
    alleles1
        .iter()
        .zip(alleles2.iter())
        .map(|(a1, a2)| HapPair::new(sample, a1.clone(), a2.clone()))
        .collect()
}
