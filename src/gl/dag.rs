//! Arena-flattened CSR haplotype-cluster DAG (`ImmutableDag`), builder
//! (`MergeableDag` / `MergeableDagLevel`), and initial `LinkageEquilibriumDag`
//! matching `beagle4/dag/{Dag,ImmutableDag,MergeableDag,MergeableDagLevel,LinkageEquilibriumDag}.java`.

use crate::gl::consensus::HapPair;
use crate::gl::gl_view::GlView;
use anyhow::{Result, bail};
use crate::core::{MarkerTable, RefPanel};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

const MAX_THRESHOLD_RATIO: f32 = 1.4;
const MIN_DEPTH: usize = 10;
const MAX_LOOKAHEAD_DEPTH: usize = 500;
const CHUNK_MAX_LOOKAHEAD: usize = 200;
const CHUNK_ZERO_INIT_DEPTH: usize = 128;
const CHUNK_INIT_DEPTH: usize = 24;
const PAR_CHUNK_THRESHOLD: usize = 512;
const CHUNK_LARGE_THRESHOLD: usize = 16_384;
const CHUNK_LEN_SMALL: usize = 256;
const CHUNK_LEN_LARGE: usize = 1024;
const MIN_CHUNK_RUNT: usize = 128;
const BURNIN_LEN_SMALL: usize = 96;
const BURNIN_LEN_LARGE: usize = 160;
const MAX_FLAT_ALLELE_BYTES: usize = 128 * 1024 * 1024;

/// Leveled directed acyclic graph (DAG) interface matching `beagle4/dag/Dag.java`.
pub trait Dag: Sync {
    fn n_levels(&self) -> usize;
    fn n_edges_at(&self, level: usize) -> usize;
    fn n_parent_nodes(&self, level: usize) -> usize;
    fn n_child_nodes(&self, level: usize) -> usize;
    fn parent_node(&self, level: usize, edge: usize) -> usize;
    fn child_node(&self, level: usize, edge: usize) -> usize;
    fn symbol(&self, level: usize, edge: usize) -> usize;
    fn cond_edge_prob(&self, level: usize, edge: usize) -> f32;
    fn edge_prob(&self, level: usize, edge: usize) -> f32;
    fn parent_prob(&self, level: usize, parent_node: usize) -> f32;
    fn n_nodes(&self) -> usize;
    fn n_edges(&self) -> usize;
    fn max_nodes(&self) -> usize;
    fn max_edges(&self) -> usize;
    fn n_out_edges(&self, level: usize, parent_node: usize) -> usize;
    fn out_edge(&self, level: usize, parent_node: usize, out_edge: usize) -> usize;
    fn out_edge_by_symbol(&self, level: usize, parent_node: usize, symbol: usize) -> Option<usize>;
    fn pos_array(&self) -> Vec<f64>;
}

#[derive(Debug, Clone, Copy)]
struct LevelMeta {
    edge_offset: u32,
    n_edges: u32,
    parent_offset: u32,
    n_parent_nodes: u32,
    parent_csr_offset: u32,
    n_child_nodes: u32,
}

/// Arena-flattened CSR immutable leveled DAG (`beagle4/dag/ImmutableDag.java`).
#[derive(Debug, Clone)]
pub struct ImmutableDag {
    markers: Arc<MarkerTable>,
    reversed: bool,
    levels: Vec<LevelMeta>,
    // Edge-indexed arenas (length = total_edges)
    edge_parent_node: Vec<u32>,
    edge_child_node: Vec<u32>,
    edge_symbol: Vec<u16>,
    edge_prob: Vec<f32>,
    cond_edge_prob: Vec<f32>,
    // Parent-node-indexed arena (length = total_parent_nodes)
    parent_prob: Vec<f32>,
    inv_parent_prob: Vec<f32>,
    // CSR outgoing edges per parent node
    parent_csr_offsets: Vec<u32>,
    parent_csr_edges: Vec<u32>,
    // Cumulative -log10(meanScore) distance from root
    pos_array: Vec<f64>,
    n_nodes: usize,
    n_edges: usize,
    max_nodes: usize,
    max_edges: usize,
}

impl ImmutableDag {
    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn is_reversed(&self) -> bool {
        self.reversed
    }

    /// Returns the slice of outgoing local edge indices for `(level, parent_node)`.
    #[inline]
    pub fn out_edges(&self, level: usize, parent_node: usize) -> &[u32] {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        let off = meta.parent_csr_offset as usize + parent_node;
        let start = self.parent_csr_offsets[off] as usize;
        let end = self.parent_csr_offsets[off + 1] as usize;
        &self.parent_csr_edges[start..end]
    }

    /// Returns the precomputed reciprocal `1.0 / parent_prob(level, parent_node)`.
    #[inline]
    pub fn inv_parent_prob(&self, level: usize, parent_node: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        self.inv_parent_prob[meta.parent_offset as usize + parent_node]
    }

    #[inline]
    pub fn edge_parent_node_slice(&self, level: usize) -> &[u32] {
        let meta = &self.levels[level];
        let s = meta.edge_offset as usize;
        &self.edge_parent_node[s..s + meta.n_edges as usize]
    }

    #[inline]
    pub fn edge_child_node_slice(&self, level: usize) -> &[u32] {
        let meta = &self.levels[level];
        let s = meta.edge_offset as usize;
        &self.edge_child_node[s..s + meta.n_edges as usize]
    }

    #[inline]
    pub fn edge_symbol_slice(&self, level: usize) -> &[u16] {
        let meta = &self.levels[level];
        let s = meta.edge_offset as usize;
        &self.edge_symbol[s..s + meta.n_edges as usize]
    }

    #[inline]
    pub fn edge_prob_slice(&self, level: usize) -> &[f32] {
        let meta = &self.levels[level];
        let s = meta.edge_offset as usize;
        &self.edge_prob[s..s + meta.n_edges as usize]
    }

    #[inline]
    pub fn cond_edge_prob_slice(&self, level: usize) -> &[f32] {
        let meta = &self.levels[level];
        let s = meta.edge_offset as usize;
        &self.cond_edge_prob[s..s + meta.n_edges as usize]
    }

    #[inline]
    pub fn parent_prob_slice(&self, level: usize) -> &[f32] {
        let meta = &self.levels[level];
        let s = meta.parent_offset as usize;
        &self.parent_prob[s..s + meta.n_parent_nodes as usize]
    }

    #[inline]
    pub fn inv_parent_prob_slice(&self, level: usize) -> &[f32] {
        let meta = &self.levels[level];
        let s = meta.parent_offset as usize;
        &self.inv_parent_prob[s..s + meta.n_parent_nodes as usize]
    }
}

impl Dag for ImmutableDag {
    #[inline]
    fn n_levels(&self) -> usize {
        self.levels.len()
    }

    #[inline]
    fn n_edges_at(&self, level: usize) -> usize {
        self.levels[level].n_edges as usize
    }

    #[inline]
    fn n_parent_nodes(&self, level: usize) -> usize {
        self.levels[level].n_parent_nodes as usize
    }

    #[inline]
    fn n_child_nodes(&self, level: usize) -> usize {
        self.levels[level].n_child_nodes as usize
    }

    #[inline]
    fn parent_node(&self, level: usize, edge: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.edge_parent_node[meta.edge_offset as usize + edge] as usize
    }

    #[inline]
    fn child_node(&self, level: usize, edge: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.edge_child_node[meta.edge_offset as usize + edge] as usize
    }

    #[inline]
    fn symbol(&self, level: usize, edge: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.edge_symbol[meta.edge_offset as usize + edge] as usize
    }

    #[inline]
    fn cond_edge_prob(&self, level: usize, edge: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.cond_edge_prob[meta.edge_offset as usize + edge]
    }

    #[inline]
    fn edge_prob(&self, level: usize, edge: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.edge_prob[meta.edge_offset as usize + edge]
    }

    #[inline]
    fn parent_prob(&self, level: usize, parent_node: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        self.parent_prob[meta.parent_offset as usize + parent_node]
    }

    #[inline]
    fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    #[inline]
    fn n_edges(&self) -> usize {
        self.n_edges
    }

    #[inline]
    fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    #[inline]
    fn max_edges(&self) -> usize {
        self.max_edges
    }

    #[inline]
    fn n_out_edges(&self, level: usize, parent_node: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        let off = meta.parent_csr_offset as usize + parent_node;
        (self.parent_csr_offsets[off + 1] - self.parent_csr_offsets[off]) as usize
    }

    #[inline]
    fn out_edge(&self, level: usize, parent_node: usize, out_edge: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        let off = meta.parent_csr_offset as usize + parent_node;
        let start = self.parent_csr_offsets[off] as usize;
        let end = self.parent_csr_offsets[off + 1] as usize;
        debug_assert!(out_edge < end - start);
        self.parent_csr_edges[start + out_edge] as usize
    }

    #[inline]
    fn out_edge_by_symbol(&self, level: usize, parent_node: usize, symbol: usize) -> Option<usize> {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        let off = meta.parent_csr_offset as usize + parent_node;
        let start = self.parent_csr_offsets[off] as usize;
        let end = self.parent_csr_offsets[off + 1] as usize;
        let edge_base = meta.edge_offset as usize;
        for &e in &self.parent_csr_edges[start..end] {
            if self.edge_symbol[edge_base + e as usize] as usize == symbol {
                return Some(e as usize);
            }
        }
        None
    }

    fn pos_array(&self) -> Vec<f64> {
        self.pos_array.clone()
    }
}

/// Linkage-equilibrium single-node-per-level DAG (`beagle4/dag/LinkageEquilibriumDag.java`).
#[derive(Debug, Clone)]
pub struct LinkageEquilibriumDag {
    allele_freq: Vec<Vec<f32>>,
    max_alleles: usize,
    sum_alleles: usize,
}

impl LinkageEquilibriumDag {
    /// Constructs a `LinkageEquilibriumDag` from genotype likelihoods `gl` with
    /// minimum allele frequency `min_freq` (default `0.0001` in `HapPairSampler`).
    pub fn new(gl: &GlView<'_>, min_freq: f32) -> Result<Self> {
        if !min_freq.is_finite() || min_freq <= 0.0 || min_freq >= 0.5 {
            bail!("invalid min_freq: {min_freq}");
        }
        let n_markers = gl.n_markers();
        let n_samples = gl.n_samples();
        let compute_marker_freq = |m: usize, scaled: &mut Vec<f32>| -> Vec<f32> {
            let n_al = gl.n_alleles(m);
            let mut freq = vec![0.0f32; n_al];
            scaled.resize(n_al, 0.0f32);

            for s in 0..n_samples {
                scaled.fill(0.0);
                for a1 in 0..n_al {
                    for a2 in 0..n_al {
                        let like = gl.gl(m, s, a1, a2);
                        scaled[a1] += like;
                        scaled[a2] += like;
                    }
                }
                divide_by_sum_or_uniform(scaled);
                for (dst, &src) in freq.iter_mut().zip(scaled.iter()) {
                    *dst += src;
                }
            }
            divide_by_sum_or_uniform(&mut freq);
            enforce_min_frequency(&mut freq, min_freq);
            freq
        };

        let allele_freq: Vec<Vec<f32>> = if n_markers.saturating_mul(n_samples) >= 16_384 {
            (0..n_markers)
                .into_par_iter()
                .map_init(Vec::new, |scaled, m| compute_marker_freq(m, scaled))
                .collect()
        } else {
            let mut scaled = Vec::new();
            (0..n_markers)
                .map(|m| compute_marker_freq(m, &mut scaled))
                .collect()
        };

        let mut max_alleles = 0usize;
        let mut sum_alleles = 0usize;
        for f in &allele_freq {
            max_alleles = max_alleles.max(f.len());
            sum_alleles += f.len();
        }

        Ok(Self {
            allele_freq,
            max_alleles,
            sum_alleles,
        })
    }
}

fn divide_by_sum_or_uniform(slice: &mut [f32]) {
    let sum: f32 = slice.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in slice.iter_mut() {
            *v *= inv;
        }
    } else if !slice.is_empty() {
        let u = 1.0 / (slice.len() as f32);
        slice.fill(u);
    }
}

fn enforce_min_frequency(freq: &mut [f32], min_freq: f32) {
    let mut changed = false;
    for v in freq.iter_mut() {
        if *v < min_freq {
            *v = min_freq;
            changed = true;
        }
    }
    if changed {
        divide_by_sum_or_uniform(freq);
    }
}

impl Dag for LinkageEquilibriumDag {
    #[inline]
    fn n_levels(&self) -> usize {
        self.allele_freq.len()
    }

    #[inline]
    fn n_edges_at(&self, level: usize) -> usize {
        self.allele_freq[level].len()
    }

    #[inline]
    fn n_parent_nodes(&self, _level: usize) -> usize {
        1
    }

    #[inline]
    fn n_child_nodes(&self, _level: usize) -> usize {
        1
    }

    #[inline]
    fn parent_node(&self, _level: usize, _edge: usize) -> usize {
        0
    }

    #[inline]
    fn child_node(&self, _level: usize, _edge: usize) -> usize {
        0
    }

    #[inline]
    fn symbol(&self, _level: usize, edge: usize) -> usize {
        edge
    }

    #[inline]
    fn cond_edge_prob(&self, level: usize, edge: usize) -> f32 {
        self.allele_freq[level][edge]
    }

    #[inline]
    fn edge_prob(&self, level: usize, edge: usize) -> f32 {
        self.allele_freq[level][edge]
    }

    #[inline]
    fn parent_prob(&self, _level: usize, _parent_node: usize) -> f32 {
        1.0
    }

    #[inline]
    fn n_nodes(&self) -> usize {
        self.allele_freq.len() + 1
    }

    #[inline]
    fn n_edges(&self) -> usize {
        self.sum_alleles
    }

    #[inline]
    fn max_nodes(&self) -> usize {
        1
    }

    #[inline]
    fn max_edges(&self) -> usize {
        self.max_alleles
    }

    #[inline]
    fn n_out_edges(&self, level: usize, _parent_node: usize) -> usize {
        self.allele_freq[level].len()
    }

    #[inline]
    fn out_edge(&self, _level: usize, _parent_node: usize, out_edge: usize) -> usize {
        out_edge
    }

    #[inline]
    fn out_edge_by_symbol(&self, level: usize, _parent_node: usize, symbol: usize) -> Option<usize> {
        if symbol < self.allele_freq[level].len() {
            Some(symbol)
        } else {
            None
        }
    }

    fn pos_array(&self) -> Vec<f64> {
        let mut pos = Vec::with_capacity(self.allele_freq.len());
        let mut acc = 0.0f64;
        for freqs in &self.allele_freq {
            let mut cond = 0.0f64;
            for &f in freqs {
                let fd = f as f64;
                cond += fd * fd;
            }
            acc -= cond.log10();
            pos.push(acc);
        }
        pos
    }
}

/// Mutable level of a DAG during Ron-Singer-Tishby haplotype-cluster merging
/// (`beagle4/dag/MergeableDagLevel.java`).
pub struct MergeableDagLevel {
    level_index: usize,
    n_alleles: usize,
    n_parent_slots: usize,
    /// `[symbol * n_parent_slots + parent_node] -> edge` or `-1`
    out_edges: Vec<i32>,
    child2_first_in_edge: Vec<i32>,
    in_edge2_next_in_edge: Vec<i32>,
    parent_nodes: Vec<i32>,
    child_nodes: Vec<i32>,
    symbols: Vec<i32>,
    counts: Vec<f32>,
    /// Only populated while this level is the leaf level.
    child2_first_hap: Vec<i32>,
    hap2_next_hap: Vec<i32>,
}

impl MergeableDagLevel {
    fn empty() -> Self {
        Self {
            level_index: 0,
            n_alleles: 0,
            n_parent_slots: 0,
            out_edges: Vec::new(),
            child2_first_in_edge: Vec::new(),
            in_edge2_next_in_edge: Vec::new(),
            parent_nodes: Vec::new(),
            child_nodes: Vec::new(),
            symbols: Vec::new(),
            counts: Vec::new(),
            child2_first_hap: Vec::new(),
            hap2_next_hap: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_into(
        &mut self,
        level_index: usize,
        n_parent_slots: usize,
        n_alleles: usize,
        alleles: &[u8],
        weights: &[f32],
        hap_next_pool: &mut Vec<Vec<i32>>,
        for_each_hap: impl FnOnce(&mut dyn FnMut(usize, usize)),
    ) {
        let n_haps = alleles.len();
        self.level_index = level_index;
        self.n_alleles = n_alleles;
        self.n_parent_slots = n_parent_slots;

        let out_len = n_alleles * n_parent_slots;
        self.out_edges.clear();
        self.out_edges.resize(out_len, -1);

        let est_edges = out_len.min(n_haps.max(1));
        self.child2_first_in_edge.clear();
        self.child2_first_in_edge.reserve(est_edges);
        self.in_edge2_next_in_edge.clear();
        self.in_edge2_next_in_edge.reserve(est_edges);
        self.parent_nodes.clear();
        self.parent_nodes.reserve(est_edges);
        self.child_nodes.clear();
        self.child_nodes.reserve(est_edges);
        self.symbols.clear();
        self.symbols.reserve(est_edges);
        self.counts.clear();
        self.counts.reserve(est_edges);
        self.child2_first_hap.clear();
        self.child2_first_hap.reserve(est_edges);

        if self.hap2_next_hap.is_empty()
            && let Some(reused) = hap_next_pool.pop()
        {
            self.hap2_next_hap = reused;
        }
        if self.hap2_next_hap.len() < n_haps {
            self.hap2_next_hap.resize(n_haps, -1);
        }

        let out_edges = &mut self.out_edges;
        let child2_first_in_edge = &mut self.child2_first_in_edge;
        let in_edge2_next_in_edge = &mut self.in_edge2_next_in_edge;
        let parent_nodes = &mut self.parent_nodes;
        let child_nodes = &mut self.child_nodes;
        let symbols = &mut self.symbols;
        let counts = &mut self.counts;
        let child2_first_hap = &mut self.child2_first_hap;
        let hap2_next_hap = &mut self.hap2_next_hap;

        let mut push_hap = |node: usize, h: usize| {
            let symbol = alleles[h] as usize;
            let count = weights[h];
            let slot = symbol * n_parent_slots + node;
            let edge = out_edges[slot];
            if edge == -1 {
                let e = parent_nodes.len();
                let child = e;
                out_edges[slot] = e as i32;
                child2_first_in_edge.push(e as i32);
                in_edge2_next_in_edge.push(-1);
                parent_nodes.push(node as i32);
                child_nodes.push(child as i32);
                symbols.push(symbol as i32);
                counts.push(count);
                child2_first_hap.push(h as i32);
                hap2_next_hap[h] = -1;
            } else {
                let e = edge as usize;
                let child = child_nodes[e] as usize;
                counts[e] += count;
                hap2_next_hap[h] = child2_first_hap[child];
                child2_first_hap[child] = h as i32;
            }
        };
        for_each_hap(&mut push_hap);
    }

    fn new_first_into(
        dst: &mut Self,
        n_alleles: usize,
        alleles: &[u8],
        weights: &[f32],
        hap_next_pool: &mut Vec<Vec<i32>>,
    ) {
        dst.build_into(0, 1, n_alleles, alleles, weights, hap_next_pool, |emit| {
            for h in 0..alleles.len() {
                emit(0, h);
            }
        });
    }

    fn new_next_into(
        dst: &mut Self,
        prev: &mut Self,
        n_alleles: usize,
        alleles: &[u8],
        weights: &[f32],
        hap_next_pool: &mut Vec<Vec<i32>>,
    ) {
        let n_parent_slots = prev.child2_first_hap.len().max(1);
        dst.build_into(
            prev.level_index + 1,
            n_parent_slots,
            n_alleles,
            alleles,
            weights,
            hap_next_pool,
            |emit| {
                for node in 0..prev.child2_first_hap.len() {
                    let mut hap = prev.child2_first_hap[node];
                    while hap != -1 {
                        let h = hap as usize;
                        emit(node, h);
                        hap = prev.hap2_next_hap[h];
                    }
                }
            },
        );
        prev.child2_first_hap.clear();
        let prev_hap_next = std::mem::take(&mut prev.hap2_next_hap);
        if !prev_hap_next.is_empty() {
            hap_next_pool.push(prev_hap_next);
        }
    }

    /// Builds level 0 from marker alleles and haplotype weights.
    pub fn new_first(n_alleles: usize, alleles: &[u8], weights: &[f32]) -> Self {
        let mut pool = Vec::new();
        let mut dst = Self::empty();
        Self::new_first_into(&mut dst, n_alleles, alleles, weights, &mut pool);
        dst
    }

    /// Builds the next level from `prev` and the next marker's alleles, clearing
    /// haplotype lists from `prev`.
    pub fn new_next(prev: &mut Self, n_alleles: usize, alleles: &[u8], weights: &[f32]) -> Self {
        let mut pool = Vec::new();
        let mut dst = Self::empty();
        Self::new_next_into(&mut dst, prev, n_alleles, alleles, weights, &mut pool);
        dst
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.level_index
    }

    #[inline]
    pub fn n_alleles(&self) -> usize {
        self.n_alleles
    }

    #[inline]
    pub fn edge_count(&self, edge: usize) -> f32 {
        self.counts[edge]
    }

    #[inline]
    pub fn child_node(&self, edge: usize) -> i32 {
        self.child_nodes[edge]
    }

    #[inline]
    pub fn out_edge(&self, parent_node: usize, symbol: usize) -> i32 {
        self.out_edges[symbol * self.n_parent_slots + parent_node]
    }

    #[inline]
    pub fn node_count(&self, parent_node: usize) -> f32 {
        let mut sum = 0.0f32;
        for symbol in 0..self.n_alleles {
            let e = self.out_edge(parent_node, symbol);
            if e >= 0 {
                sum += self.counts[e as usize];
            }
        }
        sum
    }

    /// Returns `true` if `parent_node` has a sibling via `prev_level`.
    pub fn has_sibling(&self, prev_level: &Self, parent_node: usize) -> bool {
        let mut edge = prev_level.child2_first_in_edge[parent_node];
        while edge >= 0 {
            let pn = prev_level.parent_nodes[edge as usize] as usize;
            let mut cnt = 0usize;
            for allele in 0..prev_level.n_alleles {
                if prev_level.out_edge(pn, allele) >= 0 {
                    cnt += 1;
                    if cnt > 1 {
                        return true;
                    }
                }
            }
            edge = prev_level.in_edge2_next_in_edge[edge as usize];
        }
        false
    }

    fn fill_parent_nodes(&self, out: &mut Vec<usize>) {
        out.clear();
        for &p in &self.parent_nodes {
            if p != -1 {
                out.push(p as usize);
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    fn merge_child_nodes(&mut self, retained_node: usize, removed_node: usize) {
        let mut last_edge = -1i32;
        let mut edge = self.child2_first_in_edge[removed_node];
        while edge != -1 {
            let e = edge as usize;
            debug_assert_eq!(self.child_nodes[e], removed_node as i32);
            self.child_nodes[e] = retained_node as i32;
            last_edge = edge;
            edge = self.in_edge2_next_in_edge[e];
        }
        if last_edge != -1 {
            self.in_edge2_next_in_edge[last_edge as usize] =
                self.child2_first_in_edge[retained_node];
            self.child2_first_in_edge[retained_node] = self.child2_first_in_edge[removed_node];
            self.child2_first_in_edge[removed_node] = -1;
        }
    }

    fn change_parent(&mut self, edge: usize, new_parent: usize) {
        let old_parent = self.parent_nodes[edge] as usize;
        let symbol = self.symbols[edge] as usize;
        debug_assert_eq!(
            self.out_edges[symbol * self.n_parent_slots + old_parent],
            edge as i32
        );
        debug_assert_eq!(
            self.out_edges[symbol * self.n_parent_slots + new_parent],
            -1
        );
        self.out_edges[symbol * self.n_parent_slots + old_parent] = -1;
        self.out_edges[symbol * self.n_parent_slots + new_parent] = edge as i32;
        self.parent_nodes[edge] = new_parent as i32;
    }

    fn merge_haplotypes(&mut self, retained_child: usize, removed_child: usize) {
        let mut hap = self.child2_first_hap[removed_child];
        while self.hap2_next_hap[hap as usize] != -1 {
            hap = self.hap2_next_hap[hap as usize];
        }
        self.hap2_next_hap[hap as usize] = self.child2_first_hap[retained_child];
        self.child2_first_hap[retained_child] = self.child2_first_hap[removed_child];
        self.child2_first_hap[removed_child] = -1;
    }

    fn merge_edges(&mut self, retained_edge: usize, removed_edge: usize, is_leaf: bool) {
        debug_assert_eq!(self.symbols[retained_edge], self.symbols[removed_edge]);
        debug_assert!(self.counts[removed_edge] > 0.0);
        self.counts[retained_edge] += self.counts[removed_edge];
        if is_leaf {
            let rc = self.child_nodes[retained_edge] as usize;
            let dc = self.child_nodes[removed_edge] as usize;
            self.merge_haplotypes(rc, dc);
        }
        let parent_node = self.parent_nodes[removed_edge] as usize;
        let child_node = self.child_nodes[removed_edge] as usize;
        let symbol = self.symbols[removed_edge] as usize;
        self.out_edges[symbol * self.n_parent_slots + parent_node] = -1;
        self.child2_first_in_edge[child_node] = -1;
        self.counts[removed_edge] = 0.0;
        self.parent_nodes[removed_edge] = -1;
        self.child_nodes[removed_edge] = -1;
        self.symbols[removed_edge] = -1;
    }
}

#[derive(Debug, Clone, Copy)]
struct Score {
    node_a: usize,
    node_b: usize,
    score: f32,
    is_mergeable: bool,
}

impl Score {
    const MAX: Self = Self {
        node_a: 0,
        node_b: 0,
        score: f32::INFINITY,
        is_mergeable: false,
    };
}

/// Ron-Singer-Tishby DAG builder matching `beagle4/dag/MergeableDag.java`.
pub struct MergeableDag;

#[derive(Default)]
struct DagMergeScratch {
    scores: Vec<Score>,
    parents: Vec<usize>,
    node_counts: Vec<f32>,
}

struct RawDagLevel {
    level_index: usize,
    n_parent_nodes: usize,
    n_child_nodes: usize,
    edges: Vec<(u32, u32, u16, f32)>,
}

impl RawDagLevel {
    fn from_mergeable(
        level: &MergeableDagLevel,
        parent_rank: &mut Vec<i32>,
        child_rank: &mut Vec<i32>,
    ) -> Result<Self> {
        let mut n_edges = 0usize;
        let mut max_p = 0i32;
        let mut max_c = 0i32;
        for (idx, &c) in level.counts.iter().enumerate() {
            if c != 0.0 {
                max_p = max_p.max(level.parent_nodes[idx]);
                max_c = max_c.max(level.child_nodes[idx]);
                n_edges += 1;
            }
        }
        if n_edges == 0 {
            bail!("DAG level {} has 0 active edges", level.level_index);
        }

        let n_parent_nodes = ArenaDagBuilder::rank_nodes_into(
            parent_rank,
            &level.parent_nodes,
            &level.counts,
            max_p as usize,
        );
        let n_child_nodes = ArenaDagBuilder::rank_nodes_into(
            child_rank,
            &level.child_nodes,
            &level.counts,
            max_c as usize,
        );

        let mut edges = Vec::with_capacity(n_edges);
        for (idx, &w) in level.counts.iter().enumerate() {
            if w != 0.0 {
                let p = parent_rank[level.parent_nodes[idx] as usize] as u32;
                let c = child_rank[level.child_nodes[idx] as usize] as u32;
                let sym = level.symbols[idx] as u16;
                edges.push((p, c, sym, w));
            }
        }

        Ok(Self {
            level_index: level.level_index,
            n_parent_nodes,
            n_child_nodes,
            edges,
        })
    }
}

struct ChunkDag {
    levels: Vec<RawDagLevel>,
    entry_hap_parent: Vec<u32>,
    exit_hap_child: Vec<u32>,
}

impl MergeableDag {
    /// Builds an `ImmutableDag` from `RefPanel` (`--gl-ref-dag` mode), with unit
    /// weights `1.0` for every reference haplotype.
    pub fn from_ref_panel(
        ref_panel: &RefPanel,
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
    ) -> Result<ImmutableDag> {
        let n_haps = ref_panel.n_haps();
        let weights = vec![1.0f32; n_haps];
        let n_markers = ref_panel.n_markers();
        let total_bytes = n_markers.saturating_mul(n_haps);
        if n_markers >= PAR_CHUNK_THRESHOLD && n_haps > 0 && total_bytes <= MAX_FLAT_ALLELE_BYTES {
            let mut flat = vec![0u8; total_bytes];
            flat.par_chunks_mut(n_haps)
                .enumerate()
                .for_each(|(m, row)| ref_panel.fill_marker_alleles(m, row));
            return Self::build_parallel_sync(
                ref_panel.markers_arc().clone(),
                n_haps,
                &weights,
                scale,
                n_init_levels,
                reversed,
                |phys_m, out| out.copy_from_slice(&flat[phys_m * n_haps..(phys_m + 1) * n_haps]),
            );
        }
        Self::build_parallel_sync(
            ref_panel.markers_arc().clone(),
            n_haps,
            &weights,
            scale,
            n_init_levels,
            reversed,
            |phys_m, out| ref_panel.fill_marker_alleles(phys_m, out),
        )
    }

    /// Builds an `ImmutableDag` from target `HapPair`s and an optional restricted `RefPanel`.
    pub fn from_hap_pairs(
        markers: Arc<MarkerTable>,
        hap_pairs: &[HapPair],
        ref_panel: Option<&RefPanel>,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
    ) -> Result<ImmutableDag> {
        let n_targ_haps = 2 * hap_pairs.len();
        let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
        let n_haps = n_targ_haps + n_ref_haps;

        let n_markers = markers.len();
        let total_bytes = n_markers.saturating_mul(n_haps);
        if n_markers >= PAR_CHUNK_THRESHOLD && n_haps > 0 && total_bytes <= MAX_FLAT_ALLELE_BYTES {
            const M_TILE: usize = 64;
            const HP_TILE: usize = 32;
            let mut flat = vec![0u8; total_bytes];
            flat.par_chunks_mut(M_TILE * n_haps)
                .enumerate()
                .for_each(|(tile_idx, strip)| {
                    let m0 = tile_idx * M_TILE;
                    let m_len = strip.len() / n_haps;
                    for hp_base in (0..hap_pairs.len()).step_by(HP_TILE) {
                        let hp_end = (hp_base + HP_TILE).min(hap_pairs.len());
                        for (i, hp) in hap_pairs[hp_base..hp_end].iter().enumerate() {
                            let col = 2 * (hp_base + i);
                            let a1 = &hp.alleles1[m0..m0 + m_len];
                            let a2 = &hp.alleles2[m0..m0 + m_len];
                            for off in 0..m_len {
                                let row_off = off * n_haps + col;
                                strip[row_off] = a1[off];
                                strip[row_off + 1] = a2[off];
                            }
                        }
                    }
                    if let Some(rp) = ref_panel {
                        for off in 0..m_len {
                            rp.fill_marker_alleles(
                                m0 + off,
                                &mut strip[off * n_haps + n_targ_haps..(off + 1) * n_haps],
                            );
                        }
                    }
                });
            return Self::build_parallel_sync(
                markers,
                n_haps,
                weights,
                scale,
                n_init_levels,
                reversed,
                |phys_m, out| out.copy_from_slice(&flat[phys_m * n_haps..(phys_m + 1) * n_haps]),
            );
        }

        Self::build_parallel_sync(
            markers,
            n_haps,
            weights,
            scale,
            n_init_levels,
            reversed,
            |phys_m, out| {
                for (i, hp) in hap_pairs.iter().enumerate() {
                    out[2 * i] = hp.allele1(phys_m);
                    out[2 * i + 1] = hp.allele2(phys_m);
                }
                if let Some(rp) = ref_panel {
                    rp.fill_marker_alleles(phys_m, &mut out[n_targ_haps..]);
                }
            },
        )
    }

    /// Parallel chunked DAG construction with burn-in and boundary stitching.
    ///
    /// Chunk boundaries depend only on `markers.len()` and stitching is deterministic,
    /// producing identical results regardless of thread count.
    pub fn build_parallel_sync<F>(
        markers: Arc<MarkerTable>,
        n_haps: usize,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
        fill_marker_alleles: F,
    ) -> Result<ImmutableDag>
    where
        F: Fn(usize, &mut [u8]) + Sync,
    {
        let n_markers = markers.len();
        if n_markers < PAR_CHUNK_THRESHOLD {
            return Self::build(
                markers,
                n_haps,
                weights,
                scale,
                n_init_levels,
                reversed,
                |phys_m, out| fill_marker_alleles(phys_m, out),
            );
        }
        Self::validate_build_args(n_markers, n_haps, weights, scale, n_init_levels)?;

        let max_chunk_depth = n_init_levels.min(CHUNK_MAX_LOOKAHEAD);
        let (chunk_len, burnin_len) = if n_markers >= CHUNK_LARGE_THRESHOLD {
            (CHUNK_LEN_LARGE, BURNIN_LEN_LARGE)
        } else {
            (CHUNK_LEN_SMALL, BURNIN_LEN_SMALL)
        };
        let mut chunks: Vec<(usize, usize)> = Vec::new();
        let mut s = 0usize;
        while s < n_markers {
            let mut e = (s + chunk_len).min(n_markers);
            if n_markers - e > 0 && n_markers - e < MIN_CHUNK_RUNT {
                e = n_markers;
            }
            chunks.push((s, e));
            s = e;
        }
        let n_chunks = chunks.len();
        let max_unmerged = 0.01f32 * weights.iter().sum::<f32>();

        let mut chunk_dags: Vec<ChunkDag> = chunks
            .into_par_iter()
            .enumerate()
            .map(|(chunk_idx, (s_k, e_k))| -> Result<ChunkDag> {
                let chunk_init = if chunk_idx == 0 {
                    CHUNK_ZERO_INIT_DEPTH.min(max_chunk_depth)
                } else {
                    CHUNK_INIT_DEPTH.min(max_chunk_depth)
                };
                let start_read = s_k.saturating_sub(burnin_len);
                let read_limit = (e_k + max_chunk_depth).min(n_markers);
                let mut last_read_depth = chunk_init;
                let mut allele_buf = vec![0u8; n_haps];
                let mut step_allele_buf = vec![0u8; n_haps];
                let mut cur_hap_node = vec![0u32; n_haps];
                let mut level_pool: Vec<MergeableDagLevel> =
                    Vec::with_capacity(max_chunk_depth + 4);
                let mut hap_next_pool: Vec<Vec<i32>> = Vec::with_capacity(4);
                let mut parent_rank = Vec::new();
                let mut child_rank = Vec::new();
                let mut scratch = DagMergeScratch::default();

                let mut raw_levels = Vec::with_capacity(e_k - s_k);
                let mut entry_hap_parent = if chunk_idx > 0 {
                    vec![0u32; n_haps]
                } else {
                    Vec::new()
                };
                let mut exit_hap_child = if chunk_idx + 1 < n_chunks {
                    vec![0u32; n_haps]
                } else {
                    Vec::new()
                };

                let read_one = |g_lvl: usize,
                                prev: Option<&mut MergeableDagLevel>,
                                buf: &mut [u8],
                                level_pool: &mut Vec<MergeableDagLevel>,
                                hap_next_pool: &mut Vec<Vec<i32>>|
                 -> MergeableDagLevel {
                    let phys_m = if reversed { n_markers - 1 - g_lvl } else { g_lvl };
                    let n_alleles = markers.n_alleles(phys_m) as usize;
                    fill_marker_alleles(phys_m, buf);
                    let mut dst = level_pool.pop().unwrap_or_else(MergeableDagLevel::empty);
                    match prev {
                        None => MergeableDagLevel::new_first_into(
                            &mut dst,
                            n_alleles,
                            buf,
                            weights,
                            hap_next_pool,
                        ),
                        Some(p) => MergeableDagLevel::new_next_into(
                            &mut dst,
                            p,
                            n_alleles,
                            buf,
                            weights,
                            hap_next_pool,
                        ),
                    }
                    dst
                };

                let mut window: VecDeque<MergeableDagLevel> =
                    VecDeque::with_capacity(max_chunk_depth + 2);
                let first = read_one(
                    start_read,
                    None,
                    &mut allele_buf,
                    &mut level_pool,
                    &mut hap_next_pool,
                );
                window.push_back(first);
                let mut next_g_lvl = start_read + 1;
                while next_g_lvl < read_limit && (next_g_lvl - start_read) <= chunk_init {
                    let lvl = {
                        let back = window.back_mut().unwrap();
                        read_one(
                            next_g_lvl,
                            Some(back),
                            &mut allele_buf,
                            &mut level_pool,
                            &mut hap_next_pool,
                        )
                    };
                    window.push_back(lvl);
                    next_g_lvl += 1;
                }

                let mut cur_g_lvl = start_read;
                let mut process_popped = |lvl: &MergeableDagLevel, g_lvl: usize| -> Result<()> {
                    let phys_m = if reversed { n_markers - 1 - g_lvl } else { g_lvl };
                    fill_marker_alleles(phys_m, &mut step_allele_buf);

                    if g_lvl >= s_k {
                        let mut raw =
                            RawDagLevel::from_mergeable(lvl, &mut parent_rank, &mut child_rank)?;
                        raw.level_index = g_lvl;
                        if chunk_idx > 0 && g_lvl == s_k {
                            for (h, dst) in entry_hap_parent.iter_mut().enumerate() {
                                *dst = parent_rank[cur_hap_node[h] as usize] as u32;
                            }
                        }
                        for (h, node) in cur_hap_node.iter_mut().enumerate() {
                            let e = lvl.out_edge(*node as usize, step_allele_buf[h] as usize);
                            debug_assert!(e >= 0);
                            *node = lvl.child_node(e as usize) as u32;
                        }
                        if chunk_idx + 1 < n_chunks && g_lvl + 1 == e_k {
                            for (h, dst) in exit_hap_child.iter_mut().enumerate() {
                                *dst = child_rank[cur_hap_node[h] as usize] as u32;
                            }
                        }
                        raw_levels.push(raw);
                    } else {
                        for (h, node) in cur_hap_node.iter_mut().enumerate() {
                            let e = lvl.out_edge(*node as usize, step_allele_buf[h] as usize);
                            debug_assert!(e >= 0);
                            *node = lvl.child_node(e as usize) as u32;
                        }
                    }
                    Ok(())
                };

                while cur_g_lvl < e_k && window.len() > 1 {
                    let mut n_unmerged_at_leaf = 0.0f32;
                    merge_parent_nodes(&mut window, scale, &mut n_unmerged_at_leaf, &mut scratch);
                    let finished_prev = window.pop_front().unwrap();
                    process_popped(&finished_prev, cur_g_lvl)?;
                    cur_g_lvl += 1;
                    level_pool.push(finished_prev);

                    if cur_g_lvl >= e_k {
                        break;
                    }

                    if next_g_lvl < read_limit {
                        let ratio = n_unmerged_at_leaf / max_unmerged;
                        let depth = window.len() - 1;
                        let read_depth = next_read_depth(ratio, depth, last_read_depth, max_chunk_depth);
                        if read_depth > depth {
                            let to_read = read_depth - depth;
                            for _ in 0..to_read {
                                if next_g_lvl >= read_limit {
                                    break;
                                }
                                let lvl = {
                                    let back = window.back_mut().unwrap();
                                    read_one(
                                        next_g_lvl,
                                        Some(back),
                                        &mut allele_buf,
                                        &mut level_pool,
                                        &mut hap_next_pool,
                                    )
                                };
                                window.push_back(lvl);
                                next_g_lvl += 1;
                            }
                            last_read_depth = read_depth;
                        }
                    }
                }

                if cur_g_lvl < e_k
                    && let Some(last_level) = window.pop_front()
                {
                    process_popped(&last_level, cur_g_lvl)?;
                }

                Ok(ChunkDag {
                    levels: raw_levels,
                    entry_hap_parent,
                    exit_hap_child,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        stitch_chunk_boundaries(
            &mut chunk_dags,
            &markers,
            n_haps,
            weights,
            reversed,
            &fill_marker_alleles,
        );

        let chunk_arenas: Vec<ArenaDagBuilder> = chunk_dags
            .par_iter()
            .map(|chunk| {
                let mut local = ArenaDagBuilder::new(markers.clone(), reversed, chunk.levels.len());
                for raw in &chunk.levels {
                    local.push_raw_level(raw)?;
                }
                Ok(local)
            })
            .collect::<Result<Vec<_>>>()?;
        ArenaDagBuilder::merge_chunks(markers, reversed, chunk_arenas)
    }

    fn validate_build_args(
        n_markers: usize,
        n_haps: usize,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
    ) -> Result<()> {
        if n_markers == 0 {
            bail!("MergeableDag requires at least 1 marker");
        }
        if n_init_levels < 1 {
            bail!("n_init_levels must be >= 1, got {n_init_levels}");
        }
        if !scale.is_finite() || scale <= 0.0 {
            bail!("invalid modelscale: {scale}");
        }
        if weights.len() != n_haps {
            bail!(
                "weights.len() ({}) != n_haps ({n_haps})",
                weights.len()
            );
        }
        for (i, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                bail!("invalid weight[{i}] = {w}");
            }
        }
        Ok(())
    }

    /// Generic streaming DAG construction from a marker-by-marker allele filler.
    pub fn build<F>(
        markers: Arc<MarkerTable>,
        n_haps: usize,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
        mut fill_marker_alleles: F,
    ) -> Result<ImmutableDag>
    where
        F: FnMut(usize, &mut [u8]),
    {
        let n_markers = markers.len();
        Self::validate_build_args(n_markers, n_haps, weights, scale, n_init_levels)?;

        let eff_init = n_init_levels.min(MAX_LOOKAHEAD_DEPTH);
        let max_unmerged = 0.01f32 * weights.iter().sum::<f32>();
        let mut last_read_depth = eff_init;
        let mut allele_buf = vec![0u8; n_haps];
        let mut level_pool: Vec<MergeableDagLevel> = Vec::with_capacity(eff_init + 4);
        let mut hap_next_pool: Vec<Vec<i32>> = Vec::with_capacity(4);

        let read_one = |lvl_idx: usize,
                        prev: Option<&mut MergeableDagLevel>,
                        buf: &mut [u8],
                        fill: &mut F,
                        level_pool: &mut Vec<MergeableDagLevel>,
                        hap_next_pool: &mut Vec<Vec<i32>>|
         -> MergeableDagLevel {
            let phys_m = if reversed {
                n_markers - 1 - lvl_idx
            } else {
                lvl_idx
            };
            let n_alleles = markers.n_alleles(phys_m) as usize;
            fill(phys_m, buf);
            let mut dst = level_pool.pop().unwrap_or_else(MergeableDagLevel::empty);
            match prev {
                None => MergeableDagLevel::new_first_into(
                    &mut dst,
                    n_alleles,
                    buf,
                    weights,
                    hap_next_pool,
                ),
                Some(p) => MergeableDagLevel::new_next_into(
                    &mut dst,
                    p,
                    n_alleles,
                    buf,
                    weights,
                    hap_next_pool,
                ),
            }
            dst
        };

        let mut window: VecDeque<MergeableDagLevel> = VecDeque::with_capacity(eff_init + 2);
        let first = read_one(
            0,
            None,
            &mut allele_buf,
            &mut fill_marker_alleles,
            &mut level_pool,
            &mut hap_next_pool,
        );
        window.push_back(first);
        let mut next_level_idx = 1usize;

        while next_level_idx < n_markers && next_level_idx <= eff_init {
            let lvl = {
                let back = window.back_mut().unwrap();
                read_one(
                    next_level_idx,
                    Some(back),
                    &mut allele_buf,
                    &mut fill_marker_alleles,
                    &mut level_pool,
                    &mut hap_next_pool,
                )
            };
            window.push_back(lvl);
            next_level_idx += 1;
        }

        let mut builder = ArenaDagBuilder::new(markers.clone(), reversed, n_markers);
        let mut scratch = DagMergeScratch::default();

        // `window[0]` is `current` until we step into `window[1]`.
        while window.len() > 1 {
            let mut n_unmerged_at_leaf = 0.0f32;
            merge_parent_nodes(&mut window, scale, &mut n_unmerged_at_leaf, &mut scratch);
            let finished_prev = window.pop_front().unwrap();
            builder.push_level(&finished_prev)?;
            level_pool.push(finished_prev);

            if next_level_idx < n_markers {
                let ratio = n_unmerged_at_leaf / max_unmerged;
                let depth = window.len() - 1; // leaf.index - current.index
                let read_depth = next_read_depth(ratio, depth, last_read_depth, eff_init);
                if read_depth > depth {
                    let to_read = read_depth - depth;
                    for _ in 0..to_read {
                        if next_level_idx >= n_markers {
                            break;
                        }
                        let lvl = {
                            let back = window.back_mut().unwrap();
                            read_one(
                                next_level_idx,
                                Some(back),
                                &mut allele_buf,
                                &mut fill_marker_alleles,
                                &mut level_pool,
                                &mut hap_next_pool,
                            )
                        };
                        window.push_back(lvl);
                        next_level_idx += 1;
                    }
                    last_read_depth = read_depth;
                }
            }
        }

        let last_level = window.pop_front().unwrap();
        builder.push_level(&last_level)?;
        Ok(builder.finish())
    }
}

fn build_dense_map(map: &mut Vec<u32>, active: &[u32], len: usize) -> usize {
    map.clear();
    map.resize(len, u32::MAX);
    for &u in active {
        map[u as usize] = 0;
    }
    let mut next_id = 0u32;
    for slot in map.iter_mut() {
        if *slot == 0 {
            *slot = next_id;
            next_id += 1;
        }
    }
    next_id as usize
}

fn stitch_chunk_boundaries<F>(
    chunk_dags: &mut [ChunkDag],
    markers: &MarkerTable,
    n_haps: usize,
    weights: &[f32],
    reversed: bool,
    fill_marker_alleles: &F,
) where
    F: Fn(usize, &mut [u8]),
{
    if chunk_dags.len() <= 1 || n_haps == 0 {
        return;
    }
    let n_markers = markers.len();
    let mut allele_buf = vec![0u8; n_haps];
    let mut orig_node = vec![0u32; n_haps];
    let mut routed_node = vec![0u32; n_haps];
    let mut pairs_buf: Vec<(u32, u32, f32)> = Vec::with_capacity(n_haps);
    let mut c_to_p: Vec<u32> = Vec::new();
    let mut p_dense_map: Vec<u32> = Vec::new();
    let mut c_dense_map: Vec<u32> = Vec::new();
    let mut orig_child: Vec<u32> = Vec::new();
    let mut rout_child: Vec<u32> = Vec::new();
    let mut rout_weight: Vec<f32> = Vec::new();

    for k in 0..(chunk_dags.len() - 1) {
        let (left_slice, right_slice) = chunk_dags.split_at_mut(k + 1);
        let left = &mut left_slice[k];
        let right = &mut right_slice[0];
        let left_last = left.levels.last_mut().unwrap();
        let n_c = left_last.n_child_nodes;
        let n_p_orig = right.levels[0].n_parent_nodes;

        pairs_buf.clear();
        for h in 0..n_haps {
            pairs_buf.push((left.exit_hap_child[h], right.entry_hap_parent[h], weights[h]));
        }
        pairs_buf.sort_unstable_by_key(|&(c, p, _)| (c, p));

        c_to_p.clear();
        c_to_p.resize(n_c, 0);
        let mut idx = 0usize;
        while idx < pairs_buf.len() {
            let c = pairs_buf[idx].0;
            let mut best_p = pairs_buf[idx].1;
            let mut best_w = -1.0f32;
            while idx < pairs_buf.len() && pairs_buf[idx].0 == c {
                let p = pairs_buf[idx].1;
                let mut w_sum = 0.0f32;
                while idx < pairs_buf.len() && pairs_buf[idx].0 == c && pairs_buf[idx].1 == p {
                    w_sum += pairs_buf[idx].2;
                    idx += 1;
                }
                if w_sum > best_w {
                    best_w = w_sum;
                    best_p = p;
                }
            }
            c_to_p[c as usize] = best_p;
        }

        orig_node.copy_from_slice(&right.entry_hap_parent);
        for (dst, &c) in routed_node.iter_mut().zip(left.exit_hap_child.iter()) {
            *dst = c_to_p[c as usize];
        }

        if orig_node == routed_node {
            left_last.n_child_nodes = n_p_orig;
            for edge in &mut left_last.edges {
                edge.1 = c_to_p[edge.1 as usize];
            }
            continue;
        }

        let n_right_lvls = right.levels.len();
        for t in 0..n_right_lvls {
            let orig_n_p = right.levels[t].n_parent_nodes;
            let dense_n_p = build_dense_map(&mut p_dense_map, &routed_node, orig_n_p);

            if t == 0 {
                left_last.n_child_nodes = dense_n_p;
                for edge in &mut left_last.edges {
                    edge.1 = p_dense_map[c_to_p[edge.1 as usize] as usize];
                }
            } else {
                let prev_lvl = &mut right.levels[t - 1];
                prev_lvl.n_child_nodes = dense_n_p;
                for edge in &mut prev_lvl.edges {
                    edge.1 = p_dense_map[edge.1 as usize];
                }
            }

            let g_lvl = right.levels[t].level_index;
            let phys_m = if reversed { n_markers - 1 - g_lvl } else { g_lvl };
            let n_al = markers.n_alleles(phys_m) as usize;
            fill_marker_alleles(phys_m, &mut allele_buf);

            orig_child.clear();
            orig_child.resize(orig_n_p * n_al, u32::MAX);
            for &(p, c, sym, _) in &right.levels[t].edges {
                orig_child[p as usize * n_al + sym as usize] = c;
            }

            rout_child.clear();
            rout_child.resize(dense_n_p * n_al, u32::MAX);
            rout_weight.clear();
            rout_weight.resize(dense_n_p * n_al, 0.0);
            for (p_u, &dp) in p_dense_map.iter().enumerate() {
                if dp != u32::MAX {
                    let src = &orig_child[p_u * n_al..(p_u + 1) * n_al];
                    let dst = &mut rout_child[dp as usize * n_al..(dp as usize + 1) * n_al];
                    dst.copy_from_slice(src);
                }
            }

            let mut all_converged = true;
            for h in 0..n_haps {
                let sym = allele_buf[h] as usize;
                let c_orig = orig_child[orig_node[h] as usize * n_al + sym];
                debug_assert!(c_orig != u32::MAX);
                let dp = p_dense_map[routed_node[h] as usize] as usize;
                let slot = dp * n_al + sym;
                let c_rout = if rout_child[slot] != u32::MAX {
                    rout_child[slot]
                } else {
                    rout_child[slot] = c_orig;
                    c_orig
                };
                rout_weight[slot] += weights[h];
                orig_node[h] = c_orig;
                routed_node[h] = c_rout;
                if c_rout != c_orig {
                    all_converged = false;
                }
            }

            let lvl = &mut right.levels[t];
            lvl.n_parent_nodes = dense_n_p;
            lvl.edges.clear();
            for dp in 0..dense_n_p {
                let base = dp * n_al;
                for sym in 0..n_al {
                    let w = rout_weight[base + sym];
                    if w > 0.0 {
                        lvl.edges
                            .push((dp as u32, rout_child[base + sym], sym as u16, w));
                    }
                }
            }

            if t + 1 == n_right_lvls {
                let orig_n_c = right.levels[t].n_child_nodes;
                let dense_n_c = build_dense_map(&mut c_dense_map, &routed_node, orig_n_c);
                let last_lvl = &mut right.levels[t];
                last_lvl.n_child_nodes = dense_n_c;
                for edge in &mut last_lvl.edges {
                    edge.1 = c_dense_map[edge.1 as usize];
                }
                if !right.exit_hap_child.is_empty() {
                    for (dst, &rc) in right.exit_hap_child.iter_mut().zip(routed_node.iter()) {
                        *dst = c_dense_map[rc as usize];
                    }
                }
                break;
            } else if all_converged {
                let next_n_p = right.levels[t + 1].n_parent_nodes;
                right.levels[t].n_child_nodes = next_n_p;
                break;
            }
        }
    }
}

#[inline]
fn next_read_depth(
    unmerged_ratio: f32,
    depth: usize,
    last_depth: usize,
    max_depth: usize,
) -> usize {
    let raw = if unmerged_ratio <= 1.0 {
        MIN_DEPTH
    } else if (depth as f64) < 0.85 * (last_depth as f64) {
        1 + (0.95 * (last_depth as f64)).round() as usize
    } else if unmerged_ratio > 2.0 && (depth as f64) > 0.95 * (last_depth as f64) {
        ((1.0 + (unmerged_ratio as f64) / 20.0) * (last_depth as f64)).ceil() as usize
    } else {
        last_depth
    };
    raw.min(max_depth)
}

fn merge_parent_nodes(
    window: &mut VecDeque<MergeableDagLevel>,
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
    scratch: &mut DagMergeScratch,
) {
    // window[0] = prevLevel, window[1] = currentLevel
    let mut min = get_pairwise_scores(window, scale, n_unmerged_at_leaf, scratch);

    while min.is_mergeable {
        let mut retained = min.node_a;
        let mut removed = min.node_b;
        if !window[1].has_sibling(&window[0], retained) {
            if window[1].has_sibling(&window[0], removed) {
                std::mem::swap(&mut retained, &mut removed);
            }
        } else if window[1].has_sibling(&window[0], removed)
            && scratch.node_counts[min.node_a] < scratch.node_counts[min.node_b]
        {
            std::mem::swap(&mut retained, &mut removed);
        }

        window[0].merge_child_nodes(retained, removed);
        merge_parent_nodes_recursive(window, 1, retained, removed);
        scratch.node_counts[retained] = window[1].node_count(retained);

        let levels = window.make_contiguous();
        let node_counts = &scratch.node_counts;
        let mut next_min = Score::MAX;
        let mut write = 0usize;
        for read in 0..scratch.scores.len() {
            let mut s = scratch.scores[read];
            if s.node_a == removed || s.node_b == removed {
                continue;
            }
            if s.node_a == retained || s.node_b == retained {
                let (upd, d) = score_pair(
                    levels,
                    1,
                    s.node_a,
                    s.node_b,
                    node_counts[s.node_a],
                    node_counts[s.node_b],
                    scale,
                );
                *n_unmerged_at_leaf += d;
                let Some(new_s) = upd else {
                    continue;
                };
                s = new_s;
            }
            if s.is_mergeable && s.score < next_min.score {
                next_min = s;
            }
            scratch.scores[write] = s;
            write += 1;
        }
        scratch.scores.truncate(write);
        min = next_min;
    }
}

fn merge_parent_nodes_recursive(
    window: &mut VecDeque<MergeableDagLevel>,
    level_pos: usize,
    retained_node: usize,
    removed_node: usize,
) {
    let n_alleles = window[level_pos].n_alleles();
    let is_leaf = level_pos + 1 >= window.len();
    for allele in 0..n_alleles {
        let retained_edge = window[level_pos].out_edge(retained_node, allele);
        let removed_edge = window[level_pos].out_edge(removed_node, allele);
        if removed_edge >= 0 {
            let rem_e = removed_edge as usize;
            if retained_edge == -1 {
                window[level_pos].change_parent(rem_e, retained_node);
            } else {
                let ret_e = retained_edge as usize;
                let retained_child = window[level_pos].child_node(ret_e) as usize;
                let removed_child = window[level_pos].child_node(rem_e) as usize;
                window[level_pos].merge_edges(ret_e, rem_e, is_leaf);
                if !is_leaf {
                    merge_parent_nodes_recursive(
                        window,
                        level_pos + 1,
                        retained_child,
                        removed_child,
                    );
                }
            }
        }
    }
}

fn get_pairwise_scores(
    window: &mut VecDeque<MergeableDagLevel>,
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
    scratch: &mut DagMergeScratch,
) -> Score {
    let levels = window.make_contiguous();
    levels[1].fill_parent_nodes(&mut scratch.parents);
    let parents = &mut scratch.parents;

    let mut i1 = 0usize;
    let mut i2 = parents.len().saturating_sub(1);
    while i1 < i2 {
        if levels[1].has_sibling(&levels[0], parents[i1]) {
            i1 += 1;
        } else {
            parents.swap(i1, i2);
            i2 -= 1;
        }
    }
    if !parents.is_empty() && levels[1].has_sibling(&levels[0], parents[i1]) {
        i1 += 1;
    }
    let n_with_sibs = i1;

    scratch.node_counts.clear();
    scratch.node_counts.resize(levels[1].n_parent_slots, 0.0);
    for &p in parents.iter() {
        scratch.node_counts[p] = levels[1].node_count(p);
    }

    scratch.scores.clear();
    let mut min_score = Score::MAX;
    let node_counts = &scratch.node_counts;
    for j in 0..n_with_sibs {
        let na = parents[j];
        let cnt_a = node_counts[na];
        for &nb in &parents[(j + 1)..] {
            let (s_opt, d) = score_pair(levels, 1, na, nb, cnt_a, node_counts[nb], scale);
            *n_unmerged_at_leaf += d;
            if let Some(s) = s_opt {
                if s.is_mergeable && s.score < min_score.score {
                    min_score = s;
                }
                scratch.scores.push(s);
            }
        }
    }
    min_score
}

#[inline]
fn score_pair(
    levels: &[MergeableDagLevel],
    level_pos: usize,
    node_a: usize,
    node_b: usize,
    cnt_a: f32,
    cnt_b: f32,
    scale: f32,
) -> (Option<Score>, f32) {
    let threshold =
        ((scale as f64) * ((1.0 / (cnt_a as f64)) + (1.0 / (cnt_b as f64))).sqrt()) as f32;
    let mut unmerged = 0.0f32;
    let max_diff = similar(
        levels,
        level_pos,
        Some(node_a),
        Some(node_b),
        cnt_a,
        cnt_b,
        cnt_a,
        cnt_b,
        0.0f32,
        threshold,
        &mut unmerged,
    );
    let score_opt = if max_diff > MAX_THRESHOLD_RATIO * threshold {
        None
    } else {
        Some(Score {
            node_a,
            node_b,
            score: max_diff,
            is_mergeable: max_diff < threshold,
        })
    };
    (score_opt, unmerged)
}

#[allow(clippy::too_many_arguments)]
fn similar(
    levels: &[MergeableDagLevel],
    level_pos: usize,
    node_a: Option<usize>,
    node_b: Option<usize>,
    node_cnt_a: f32,
    node_cnt_b: f32,
    n_a: f32,
    n_b: f32,
    mut max_diff: f32,
    threshold: f32,
    n_unmerged_at_leaf: &mut f32,
) -> f32 {
    let prop_a = node_cnt_a / n_a;
    let prop_b = node_cnt_b / n_b;
    let diff = (prop_a - prop_b).abs();
    if diff >= threshold {
        return diff;
    } else if prop_a <= max_diff && prop_b <= max_diff {
        return max_diff;
    } else if diff > max_diff {
        max_diff = diff;
    }

    let (Some(na_usize), Some(nb_usize)) = (node_a, node_b) else {
        return max_diff;
    };
    if level_pos >= levels.len() {
        *n_unmerged_at_leaf += node_cnt_a + node_cnt_b;
        return max_diff;
    }

    let lvl = &levels[level_pos];
    for j in 0..lvl.n_alleles() {
        let edge_a = lvl.out_edge(na_usize, j);
        let edge_b = lvl.out_edge(nb_usize, j);
        if edge_a < 0 && edge_b < 0 {
            continue;
        }
        let child_a = (edge_a >= 0).then(|| lvl.child_node(edge_a as usize) as usize);
        let child_b = (edge_b >= 0).then(|| lvl.child_node(edge_b as usize) as usize);
        let cnt_a = if edge_a >= 0 {
            lvl.edge_count(edge_a as usize)
        } else {
            0.0f32
        };
        let cnt_b = if edge_b >= 0 {
            lvl.edge_count(edge_b as usize)
        } else {
            0.0f32
        };
        let child_max_diff = similar(
            levels,
            level_pos + 1,
            child_a,
            child_b,
            cnt_a,
            cnt_b,
            n_a,
            n_b,
            max_diff,
            threshold,
            n_unmerged_at_leaf,
        );
        if child_max_diff > max_diff {
            if child_max_diff >= threshold {
                return child_max_diff;
            }
            max_diff = child_max_diff;
        }
    }
    max_diff
}

struct ArenaDagBuilder {
    markers: Arc<MarkerTable>,
    reversed: bool,
    levels: Vec<LevelMeta>,
    edge_parent_node: Vec<u32>,
    edge_child_node: Vec<u32>,
    edge_symbol: Vec<u16>,
    edge_prob: Vec<f32>,
    cond_edge_prob: Vec<f32>,
    parent_prob: Vec<f32>,
    inv_parent_prob: Vec<f32>,
    parent_csr_offsets: Vec<u32>,
    parent_csr_edges: Vec<u32>,
    pos_array: Vec<f64>,
    n_nodes: usize,
    max_nodes: usize,
    max_edges: usize,
    // Reusable scratch buffers for level construction & node ranking
    rank_buf: Vec<i32>,
    child_rank_buf: Vec<i32>,
    p_cursor: Vec<u32>,
    level_edge_weight: Vec<f32>,
    level_parent_weight: Vec<f32>,
}

impl ArenaDagBuilder {
    fn new(markers: Arc<MarkerTable>, reversed: bool, n_markers: usize) -> Self {
        Self {
            markers,
            reversed,
            levels: Vec::with_capacity(n_markers),
            edge_parent_node: Vec::new(),
            edge_child_node: Vec::new(),
            edge_symbol: Vec::new(),
            edge_prob: Vec::new(),
            cond_edge_prob: Vec::new(),
            parent_prob: Vec::new(),
            inv_parent_prob: Vec::new(),
            parent_csr_offsets: Vec::new(),
            parent_csr_edges: Vec::new(),
            pos_array: Vec::with_capacity(n_markers),
            n_nodes: 1, // root node
            max_nodes: 0,
            max_edges: 0,
            rank_buf: Vec::new(),
            child_rank_buf: Vec::new(),
            p_cursor: Vec::new(),
            level_edge_weight: Vec::new(),
            level_parent_weight: Vec::new(),
        }
    }

    fn push_level(&mut self, level: &MergeableDagLevel) -> Result<()> {
        let raw =
            RawDagLevel::from_mergeable(level, &mut self.rank_buf, &mut self.child_rank_buf)?;
        self.push_raw_level(&raw)
    }

    fn push_raw_level(&mut self, raw: &RawDagLevel) -> Result<()> {
        let n_edges = raw.edges.len();
        if n_edges == 0 {
            bail!("DAG level {} has 0 active edges", raw.level_index);
        }
        let n_parent_nodes = raw.n_parent_nodes;
        let n_child_nodes = raw.n_child_nodes;

        if let Some(prev) = self.levels.last()
            && prev.n_child_nodes as usize != n_parent_nodes
        {
            bail!(
                "inconsistent DAG levels at {}: prev n_child_nodes={} != n_parent_nodes={}",
                raw.level_index,
                prev.n_child_nodes,
                n_parent_nodes
            );
        }

        let edge_offset = self.edge_parent_node.len() as u32;
        let parent_offset = self.parent_prob.len() as u32;
        let parent_csr_offset = self.parent_csr_offsets.len() as u32;
        let start_e = self.edge_parent_node.len();

        self.edge_parent_node.reserve(n_edges);
        self.edge_child_node.reserve(n_edges);
        self.edge_symbol.reserve(n_edges);
        self.level_edge_weight.clear();
        self.level_edge_weight.reserve(n_edges);

        // Parent weights & outgoing CSR counts
        self.level_parent_weight.clear();
        self.level_parent_weight.resize(n_parent_nodes, 0.0);
        self.p_cursor.clear();
        self.p_cursor.resize(n_parent_nodes, 0);

        for &(p, c, sym, w) in &raw.edges {
            self.edge_parent_node.push(p);
            self.edge_child_node.push(c);
            self.edge_symbol.push(sym);
            self.level_edge_weight.push(w);
            let pu = p as usize;
            self.level_parent_weight[pu] += w;
            self.p_cursor[pu] += 1;
        }

        let total_weight: f32 = self.level_parent_weight.iter().sum();

        self.parent_prob.reserve(n_parent_nodes);
        self.inv_parent_prob.reserve(n_parent_nodes);
        for &pw in &self.level_parent_weight {
            let pp = pw / total_weight;
            self.parent_prob.push(pp);
            self.inv_parent_prob.push(if pp > 0.0 { 1.0 / pp } else { 0.0 });
        }

        // Build global offsets into parent_csr_edges
        let mut p_acc = edge_offset;
        self.parent_csr_offsets.push(p_acc);
        for p in 0..n_parent_nodes {
            let cnt = self.p_cursor[p];
            self.p_cursor[p] = p_acc;
            p_acc += cnt;
            self.parent_csr_offsets.push(p_acc);
        }

        let csr_start = self.parent_csr_edges.len();
        self.parent_csr_edges.resize(csr_start + n_edges, 0);
        self.cond_edge_prob.reserve(n_edges);
        self.edge_prob.reserve(n_edges);

        let mut mean_score = 0.0f32;
        for e in 0..n_edges {
            let p = self.edge_parent_node[start_e + e] as usize;
            let w = self.level_edge_weight[e];
            let cond = w / self.level_parent_weight[p];
            let ep = w / total_weight;
            self.cond_edge_prob.push(cond);
            self.edge_prob.push(ep);
            mean_score += ep * cond;

            let p_slot = self.p_cursor[p] as usize;
            self.parent_csr_edges[p_slot] = e as u32;
            self.p_cursor[p] += 1;
        }

        let d = -(mean_score as f64).log10();
        let d_clamped = if d < 0.0 { 0.0 } else { d };
        self.pos_array.push(d_clamped);

        self.n_nodes += n_child_nodes;
        self.max_nodes = self.max_nodes.max(n_child_nodes);
        self.max_edges = self.max_edges.max(n_edges);

        self.levels.push(LevelMeta {
            edge_offset,
            n_edges: n_edges as u32,
            parent_offset,
            n_parent_nodes: n_parent_nodes as u32,
            parent_csr_offset,
            n_child_nodes: n_child_nodes as u32,
        });

        Ok(())
    }

    fn rank_nodes_into(rank_buf: &mut Vec<i32>, nodes: &[i32], counts: &[f32], max_id: usize) -> usize {
        rank_buf.clear();
        rank_buf.resize(max_id + 1, -1);
        for (&n, &w) in nodes.iter().zip(counts.iter()) {
            if w != 0.0 {
                rank_buf[n as usize] = 0;
            }
        }
        let mut next_rank = 0i32;
        for slot in rank_buf.iter_mut() {
            if *slot == 0 {
                *slot = next_rank;
                next_rank += 1;
            }
        }
        next_rank as usize
    }

    fn finish(mut self) -> ImmutableDag {
        let mut acc = 0.0f64;
        for p in &mut self.pos_array {
            acc += *p;
            *p = acc;
        }
        let n_edges = self.edge_parent_node.len();
        ImmutableDag {
            markers: self.markers,
            reversed: self.reversed,
            levels: self.levels,
            edge_parent_node: self.edge_parent_node,
            edge_child_node: self.edge_child_node,
            edge_symbol: self.edge_symbol,
            edge_prob: self.edge_prob,
            cond_edge_prob: self.cond_edge_prob,
            parent_prob: self.parent_prob,
            inv_parent_prob: self.inv_parent_prob,
            parent_csr_offsets: self.parent_csr_offsets,
            parent_csr_edges: self.parent_csr_edges,
            pos_array: self.pos_array,
            n_nodes: self.n_nodes,
            n_edges,
            max_nodes: self.max_nodes,
            max_edges: self.max_edges,
        }
    }

    fn merge_chunks(
        markers: Arc<MarkerTable>,
        reversed: bool,
        chunks: Vec<ArenaDagBuilder>,
    ) -> Result<ImmutableDag> {
        let total_levels: usize = chunks.iter().map(|c| c.levels.len()).sum();
        let total_edges: usize = chunks.iter().map(|c| c.edge_parent_node.len()).sum();
        let total_parents: usize = chunks.iter().map(|c| c.parent_prob.len()).sum();
        let total_csr_offsets: usize = chunks.iter().map(|c| c.parent_csr_offsets.len()).sum();

        let mut levels: Vec<LevelMeta> = Vec::with_capacity(total_levels);
        let mut edge_parent_node = Vec::with_capacity(total_edges);
        let mut edge_child_node = Vec::with_capacity(total_edges);
        let mut edge_symbol = Vec::with_capacity(total_edges);
        let mut edge_prob = Vec::with_capacity(total_edges);
        let mut cond_edge_prob = Vec::with_capacity(total_edges);
        let mut parent_prob = Vec::with_capacity(total_parents);
        let mut inv_parent_prob = Vec::with_capacity(total_parents);
        let mut parent_csr_offsets = Vec::with_capacity(total_csr_offsets);
        let mut parent_csr_edges = Vec::with_capacity(total_edges);
        let mut pos_array = Vec::with_capacity(total_levels);

        let mut n_nodes = 1usize;
        let mut max_nodes = 0usize;
        let mut max_edges = 0usize;

        for chunk in chunks {
            if let Some(prev) = levels.last()
                && let Some(first) = chunk.levels.first()
                && prev.n_child_nodes != first.n_parent_nodes
            {
                bail!(
                    "inconsistent DAG chunk boundary: prev n_child_nodes={} != next n_parent_nodes={}",
                    prev.n_child_nodes,
                    first.n_parent_nodes
                );
            }
            let edge_base = edge_parent_node.len() as u32;
            let parent_base = parent_prob.len() as u32;
            let csr_off_base = parent_csr_offsets.len() as u32;

            for mut meta in chunk.levels {
                meta.edge_offset += edge_base;
                meta.parent_offset += parent_base;
                meta.parent_csr_offset += csr_off_base;
                levels.push(meta);
            }
            for off in chunk.parent_csr_offsets {
                parent_csr_offsets.push(off + edge_base);
            }
            edge_parent_node.extend_from_slice(&chunk.edge_parent_node);
            edge_child_node.extend_from_slice(&chunk.edge_child_node);
            edge_symbol.extend_from_slice(&chunk.edge_symbol);
            edge_prob.extend_from_slice(&chunk.edge_prob);
            cond_edge_prob.extend_from_slice(&chunk.cond_edge_prob);
            parent_prob.extend_from_slice(&chunk.parent_prob);
            inv_parent_prob.extend_from_slice(&chunk.inv_parent_prob);
            parent_csr_edges.extend_from_slice(&chunk.parent_csr_edges);
            pos_array.extend_from_slice(&chunk.pos_array);

            n_nodes += chunk.n_nodes - 1;
            max_nodes = max_nodes.max(chunk.max_nodes);
            max_edges = max_edges.max(chunk.max_edges);
        }

        let mut acc = 0.0f64;
        for p in &mut pos_array {
            acc += *p;
            *p = acc;
        }

        let n_edges = edge_parent_node.len();
        Ok(ImmutableDag {
            markers,
            reversed,
            levels,
            edge_parent_node,
            edge_child_node,
            edge_symbol,
            edge_prob,
            cond_edge_prob,
            parent_prob,
            inv_parent_prob,
            parent_csr_offsets,
            parent_csr_edges,
            pos_array,
            n_nodes,
            n_edges,
            max_nodes,
            max_edges,
        })
    }
}
