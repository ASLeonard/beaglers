//! `SingleNodes`, `SingleBaumLevel`, and `SingleBaum` with `lowmem` sqrt(M)
//! checkpointing and `100.0 * f32::MIN_POSITIVE` underflow guard, matching
//! `beagle4/sample/{SingleNodes,SingleBaumLevel,SingleBaum}.java`.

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

/// Forward/backward HMM state buffer for one marker level (`beagle4/sample/SingleBaumLevel.java`).
#[derive(Debug, Clone)]
pub struct SingleBaumLevel {
    marker: usize,
    sample: usize,
    size: usize,
    edges1: Vec<u32>,
    edges2: Vec<u32>,
    fwd_values: Vec<f32>,
    bwd_values: Vec<f32>,
    fwd_value_sum: f32,
    bwd_value_sum: f32,
    n_genotypes: usize,
    gt_probs: Vec<f32>,
}

impl SingleBaumLevel {
    pub fn new() -> Self {
        Self {
            marker: 0,
            sample: 0,
            size: 0,
            edges1: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            edges2: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            fwd_values: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            bwd_values: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            fwd_value_sum: 0.0,
            bwd_value_sum: 0.0,
            n_genotypes: 0,
            gt_probs: vec![0.0; 3],
        }
    }

    pub fn set_forward_values<D: Dag>(
        &mut self,
        dag: &D,
        gl: &GlView<'_>,
        nodes: &mut SingleNodes,
        marker: usize,
        sample: usize,
    ) {
        self.marker = marker;
        self.sample = sample;
        self.n_genotypes = gl.n_genotypes(marker);
        self.size = 0;
        self.fwd_value_sum = 0.0;
        self.bwd_value_sum = 0.0;
        self.edges1.clear();
        self.edges2.clear();
        self.fwd_values.clear();

        if self.gt_probs.len() < self.n_genotypes {
            self.gt_probs.resize(self.n_genotypes, 0.0);
        }
        self.gt_probs[..self.n_genotypes].fill(0.0);

        let n_al = gl.n_alleles(marker);
        let use_em_cache = n_al <= 4;
        let mut em_cache = [0.0f32; 16];
        if use_em_cache {
            for a1 in 0..n_al {
                for a2 in 0..n_al {
                    em_cache[(a1 << 2) | a2] = gl.gl(marker, sample, a1, a2);
                }
            }
        }

        let cutoff = if nodes.size() > 1 {
            let mut max_val = 0.0f32;
            for j in 0..nodes.size() {
                let v = nodes.enum_value(j);
                if v > max_val {
                    max_val = v;
                }
            }
            BEAM_REL_CUTOFF * max_val
        } else {
            0.0
        };

        let mut value_sum = 0.0f32;
        for j in 0..nodes.size() {
            let node_val = nodes.enum_value(j);
            if node_val < cutoff {
                continue;
            }
            let node1 = nodes.enum_node1(j);
            let node2 = nodes.enum_node2(j);
            let n_out1 = dag.n_out_edges(marker, node1);
            let n_out2 = dag.n_out_edges(marker, node2);
            for i1 in 0..n_out1 {
                let edge1 = dag.out_edge(marker, node1, i1);
                let sym1 = dag.symbol(marker, edge1);
                let tp1 = dag.cond_edge_prob(marker, edge1);
                for i2 in 0..n_out2 {
                    let edge2 = dag.out_edge(marker, node2, i2);
                    let sym2 = dag.symbol(marker, edge2);
                    let ep = if use_em_cache {
                        em_cache[(sym1 << 2) | sym2]
                    } else {
                        gl.gl(marker, sample, sym1, sym2)
                    };
                    if ep > 0.0 {
                        let tp2 = dag.cond_edge_prob(marker, edge2);
                        let mut fwd_val = ep * node_val * (tp1 * tp2);
                        if fwd_val < MIN_VALUE && node_val > 0.0 {
                            fwd_val = MIN_VALUE;
                        }
                        self.edges1.push(edge1 as u32);
                        self.edges2.push(edge2 as u32);
                        self.fwd_values.push(fwd_val);
                        value_sum += fwd_val;
                    }
                }
            }
        }

        // Guard for `--gl-ref-dag` / inconsistent hard GT where no reachable DAG edges emit ep > 0.
        if self.edges1.is_empty() {
            for j in 0..nodes.size() {
                let node_val = nodes.enum_value(j);
                if node_val < cutoff {
                    continue;
                }
                let node1 = nodes.enum_node1(j);
                let node2 = nodes.enum_node2(j);
                let n_out1 = dag.n_out_edges(marker, node1);
                let n_out2 = dag.n_out_edges(marker, node2);
                for i1 in 0..n_out1 {
                    let edge1 = dag.out_edge(marker, node1, i1);
                    let tp1 = dag.cond_edge_prob(marker, edge1);
                    for i2 in 0..n_out2 {
                        let edge2 = dag.out_edge(marker, node2, i2);
                        let tp2 = dag.cond_edge_prob(marker, edge2);
                        let mut fwd_val = node_val * (tp1 * tp2);
                        if fwd_val < MIN_VALUE && node_val > 0.0 {
                            fwd_val = MIN_VALUE;
                        }
                        self.edges1.push(edge1 as u32);
                        self.edges2.push(edge2 as u32);
                        self.fwd_values.push(fwd_val);
                        value_sum += fwd_val;
                    }
                }
            }
        }

        self.size = self.edges1.len();
        self.bwd_values.resize(self.size, 0.0);
        if value_sum > 0.0 {
            let inv = 1.0 / value_sum;
            for v in &mut self.fwd_values[..self.size] {
                *v *= inv;
            }
        }
        self.fwd_value_sum = value_sum;
        self.set_child_nodes(dag, nodes);
    }

    pub fn set_child_nodes<D: Dag>(&self, dag: &D, nodes: &mut SingleNodes) {
        nodes.clear_for_level(dag.n_child_nodes(self.marker));
        for k in 0..self.size {
            let cn1 = dag.child_node(self.marker, self.edges1[k] as usize);
            let cn2 = dag.child_node(self.marker, self.edges2[k] as usize);
            nodes.sum_update(cn1, cn2, self.fwd_values[k]);
        }
    }

    pub fn set_backward_values<D: Dag>(
        &mut self,
        dag: &D,
        gl: &GlView<'_>,
        nodes: &mut SingleNodes,
    ) {
        let mut bwd_sum = 0.0f32;
        for j in 0..self.size {
            let cn1 = dag.child_node(self.marker, self.edges1[j] as usize);
            let cn2 = dag.child_node(self.marker, self.edges2[j] as usize);
            let bv = nodes.value(cn1, cn2);
            self.bwd_values[j] = bv;
            bwd_sum += bv;
        }
        self.bwd_value_sum = bwd_sum;
        nodes.clear_for_level(dag.n_parent_nodes(self.marker));

        if bwd_sum <= 0.0 {
            let u = 1.0 / (self.n_genotypes.max(1) as f32);
            self.gt_probs[..self.n_genotypes].fill(u);
            return;
        }

        let n_al = gl.n_alleles(self.marker);
        let use_em_cache = n_al <= 4;
        let mut em_cache = [0.0f32; 16];
        if use_em_cache {
            for a1 in 0..n_al {
                for a2 in 0..n_al {
                    em_cache[(a1 << 2) | a2] = gl.gl(self.marker, self.sample, a1, a2);
                }
            }
        }

        let inv_bwd = 1.0 / bwd_sum;
        let mut gt_probs_sum = 0.0f32;
        for j in 0..self.size {
            let bv_norm = self.bwd_values[j] * inv_bwd;
            self.bwd_values[j] = bv_norm;
            let e1 = self.edges1[j] as usize;
            let e2 = self.edges2[j] as usize;
            let s1 = dag.symbol(self.marker, e1);
            let s2 = dag.symbol(self.marker, e2);
            let tp1 = dag.cond_edge_prob(self.marker, e1);
            let tp2 = dag.cond_edge_prob(self.marker, e2);

            let state_prob = self.fwd_values[j] * bv_norm;
            let gt_idx = genotype_index(s1, s2);
            self.gt_probs[gt_idx] += state_prob;
            gt_probs_sum += state_prob;

            let ep = if use_em_cache {
                em_cache[(s1 << 2) | s2]
            } else {
                gl.gl(self.marker, self.sample, s1, s2)
            };
            let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
            if bwd_val < MIN_VALUE && bv_norm > 0.0 {
                bwd_val = MIN_VALUE;
            }
            if bwd_val > 0.0 {
                let pn1 = dag.parent_node(self.marker, e1);
                let pn2 = dag.parent_node(self.marker, e2);
                nodes.sum_update(pn1, pn2, bwd_val);
            }
        }

        if gt_probs_sum > 0.0 {
            let inv_gt = 1.0 / gt_probs_sum;
            for p in &mut self.gt_probs[..self.n_genotypes] {
                *p *= inv_gt;
            }
        } else {
            let u = 1.0 / (self.n_genotypes.max(1) as f32);
            self.gt_probs[..self.n_genotypes].fill(u);
        }
    }

    #[inline]
    pub fn marker(&self) -> usize {
        self.marker
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn edge1(&self, state: usize) -> usize {
        self.edges1[state] as usize
    }

    #[inline]
    pub fn edge2(&self, state: usize) -> usize {
        self.edges2[state] as usize
    }

    #[inline]
    pub fn forward_value(&self, state: usize) -> f32 {
        self.fwd_values[state]
    }

    #[inline]
    pub fn forward_values_sum(&self) -> f32 {
        self.fwd_value_sum
    }

    #[inline]
    pub fn gt_prob(&self, gt: usize) -> f32 {
        self.gt_probs[gt]
    }
}

impl Default for SingleBaumLevel {
    fn default() -> Self {
        Self::new()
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
    levels: Vec<SingleBaumLevel>,
    fwd_nodes: SingleNodes,
    bwd_nodes: SingleNodes,
    window_index: isize,
    array_index: usize,
}

impl<'a, D: Dag> SingleBaum<'a, D> {
    pub fn new(
        dag: &'a D,
        gl: &'a GlView<'a>,
        seed: i64,
        n_samples_per_individual: usize,
        low_mem: bool,
    ) -> Self {
        assert_eq!(dag.n_levels(), gl.n_markers());
        assert!(n_samples_per_individual >= 1);
        let n_markers = dag.n_levels();
        let marker_gt_offsets = compute_marker_gt_offsets(gl);

        let size = if low_mem {
            (((1.0 + 8.0 * (n_markers as f64)).sqrt() / 2.0).ceil() as usize) + 1
        } else {
            n_markers.max(1)
        };
        let levels = (0..size).map(|_| SingleBaumLevel::new()).collect();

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
            levels,
            fwd_nodes: SingleNodes::new(),
            bwd_nodes: SingleNodes::new(),
            window_index: -1,
            array_index: size - 1,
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
        self.init_sample_alleles(sample);
        if let Some(ref mut gp) = gt_probs {
            self.set_initial_backward_nodes_values();
            self.write_gt_probs(self.array_index, gp);
        }
        for _ in (0..(self.n_markers - 1)).rev() {
            let lvl_idx = self.previous_level(sample);
            self.sample_alleles(lvl_idx, sample);
            if let Some(ref mut gp) = gt_probs {
                self.levels[lvl_idx].set_backward_values(
                    self.dag,
                    self.gl,
                    &mut self.bwd_nodes,
                );
                self.write_gt_probs(lvl_idx, gp);
            }
        }
        self.hap_list(sample)
    }

    fn write_gt_probs(&self, level_idx: usize, gt_probs: &mut [f64]) {
        let lvl = &self.levels[level_idx];
        let m = lvl.marker();
        let n_gt = self.gl.n_genotypes(m);
        let base = self.marker_gt_offsets[m];
        for j in 0..n_gt {
            gt_probs[base + j] = lvl.gt_prob(j) as f64;
        }
    }

    fn hap_list(&self, sample: usize) -> Vec<HapPair> {
        build_hap_list(sample, &self.alleles1, &self.alleles2)
    }

    fn init_sample_alleles(&mut self, sample: usize) {
        let idx = self.array_index;
        let m = self.levels[idx].marker();
        for copy in 0..self.n_samples_per_individual {
            let state = self.initial_random_state(idx);
            let e1 = self.levels[idx].edge1(state);
            let e2 = self.levels[idx].edge2(state);
            self.node1[copy] = self.dag.parent_node(m, e1);
            self.node2[copy] = self.dag.parent_node(m, e2);
            self.node_value[copy] = self.parent_sum(idx, sample, state);
            self.alleles1[copy][m] = self.dag.symbol(m, e1) as u8;
            self.alleles2[copy][m] = self.dag.symbol(m, e2) as u8;
        }
    }

    fn initial_random_state(&mut self, level_idx: usize) -> usize {
        let lvl = &self.levels[level_idx];
        let d = self.rng.next_double();
        let mut sum = 0.0f64;
        for j in 0..lvl.size() {
            sum += lvl.forward_value(j) as f64;
            if d <= sum {
                return j;
            }
        }
        lvl.size() - 1
    }

    fn parent_sum(&self, level_idx: usize, sample: usize, state: usize) -> f64 {
        let lvl = &self.levels[level_idx];
        let m = lvl.marker();
        let fwd_val = (lvl.forward_values_sum() as f64) * (lvl.forward_value(state) as f64);
        let e1 = lvl.edge1(state);
        let e2 = lvl.edge2(state);
        let tp1 = self.dag.cond_edge_prob(m, e1) as f64;
        let tp2 = self.dag.cond_edge_prob(m, e2) as f64;
        let s1 = self.dag.symbol(m, e1);
        let s2 = self.dag.symbol(m, e2);
        let ep = self.gl.gl(m, sample, s1, s2) as f64;
        let denom = ep * tp1 * tp2;
        if denom > 0.0 {
            fwd_val / denom
        } else {
            fwd_val / (tp1 * tp2)
        }
    }

    fn sample_alleles(&mut self, level_idx: usize, sample: usize) {
        let m = self.levels[level_idx].marker();
        for copy in 0..self.n_samples_per_individual {
            let state = self.random_previous_state(
                level_idx,
                self.node1[copy],
                self.node2[copy],
                self.node_value[copy],
            );
            let e1 = self.levels[level_idx].edge1(state);
            let e2 = self.levels[level_idx].edge2(state);
            self.node1[copy] = self.dag.parent_node(m, e1);
            self.node2[copy] = self.dag.parent_node(m, e2);
            self.node_value[copy] = self.parent_sum(level_idx, sample, state);
            self.alleles1[copy][m] = self.dag.symbol(m, e1) as u8;
            self.alleles2[copy][m] = self.dag.symbol(m, e2) as u8;
        }
    }

    fn random_previous_state(
        &mut self,
        level_idx: usize,
        node1: usize,
        node2: usize,
        node_val: f64,
    ) -> usize {
        let lvl = &self.levels[level_idx];
        let m = lvl.marker();
        let d = self.rng.next_double() * node_val;
        let mut sum = 0.0f64;
        for j in 0..lvl.size() {
            let cn1 = self.dag.child_node(m, lvl.edge1(j));
            let cn2 = self.dag.child_node(m, lvl.edge2(j));
            if cn1 == node1 && cn2 == node2 {
                sum += lvl.forward_value(j) as f64;
                if d <= sum {
                    return j;
                }
            }
        }
        lvl.size() - 1
    }

    fn next_level(&mut self) -> usize {
        self.array_index += 1;
        if self.array_index == self.levels.len() {
            self.window_index += 1;
            self.array_index = self.window_index as usize;
        }
        self.array_index
    }

    fn previous_level(&mut self, sample: usize) -> usize {
        if (self.array_index as isize) == self.window_index {
            self.window_index -= 1;
            self.array_index = self.window_index as usize;
            self.levels[self.array_index].set_child_nodes(self.dag, &mut self.fwd_nodes);
            let start_level = self.levels[self.window_index as usize].marker() + 1;
            let end_level =
                start_level + (self.levels.len() - ((self.window_index + 1) as usize));
            for marker in start_level..end_level {
                let idx = self.next_level();
                self.levels[idx].set_forward_values(
                    self.dag,
                    self.gl,
                    &mut self.fwd_nodes,
                    marker,
                    sample,
                );
            }
            self.array_index
        } else {
            self.array_index -= 1;
            self.array_index
        }
    }

    fn forward_algorithm(&mut self, sample: usize) {
        self.fwd_nodes.clear_for_level(self.dag.n_parent_nodes(0));
        self.fwd_nodes.sum_update(0, 0, 1.0);
        self.window_index = -1;
        self.array_index = self.levels.len() - 1;
        for marker in 0..self.n_markers {
            let idx = self.next_level();
            self.levels[idx].set_forward_values(
                self.dag,
                self.gl,
                &mut self.fwd_nodes,
                marker,
                sample,
            );
        }
    }

    fn set_initial_backward_nodes_values(&mut self) {
        let idx = self.array_index;
        let m = self.levels[idx].marker();
        let size = self.levels[idx].size();
        self.bwd_nodes.clear_for_level(self.dag.n_child_nodes(m));
        for j in 0..size {
            let cn1 = self.dag.child_node(m, self.levels[idx].edge1(j));
            let cn2 = self.dag.child_node(m, self.levels[idx].edge2(j));
            self.bwd_nodes.sum_update(cn1, cn2, 1.0);
        }
        self.levels[idx].set_backward_values(self.dag, self.gl, &mut self.bwd_nodes);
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
