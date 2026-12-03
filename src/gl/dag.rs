//! Arena-flattened CSR haplotype-cluster DAG (`ImmutableDag`), builder
//! (`MergeableDag` / `MergeableDagLevel`), and initial `LinkageEquilibriumDag`
//! matching `beagle4/dag/{Dag,ImmutableDag,MergeableDag,MergeableDagLevel,LinkageEquilibriumDag}.java`.

use crate::gl::consensus::HapPair;
use crate::gl::gl_view::GlView;
use anyhow::{Result, bail};
use crate::core::{HaplotypeMatrix, MarkerTable, RefPanel};
use std::collections::VecDeque;
use std::sync::Arc;

const MAX_THRESHOLD_RATIO: f32 = 1.4;
const MIN_DEPTH: usize = 10;

/// Leveled directed acyclic graph (DAG) interface matching `beagle4/dag/Dag.java`.
pub trait Dag: Sync {
    fn n_levels(&self) -> usize;
    fn n_edges_at(&self, level: usize) -> usize;
    fn n_parent_nodes(&self, level: usize) -> usize;
    fn n_child_nodes(&self, level: usize) -> usize;
    fn parent_node(&self, level: usize, edge: usize) -> usize;
    fn child_node(&self, level: usize, edge: usize) -> usize;
    fn symbol(&self, level: usize, edge: usize) -> usize;
    fn edge_weight(&self, level: usize, edge: usize) -> f32;
    fn parent_weight(&self, level: usize, parent_node: usize) -> f32;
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
    fn n_in_edges(&self, level: usize, child_node: usize) -> usize;
    fn in_edge(&self, level: usize, child_node: usize, in_edge: usize) -> usize;
    fn is_child_of(&self, parent_level: usize, parent_edge: usize, child_edge: usize) -> bool;
    fn pos_array(&self) -> Vec<f64>;
}

#[derive(Debug, Clone, Copy)]
struct LevelMeta {
    edge_offset: u32,
    n_edges: u32,
    parent_offset: u32,
    n_parent_nodes: u32,
    parent_csr_offset: u32,
    child_csr_offset: u32,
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
    edge_weight: Vec<f32>,
    edge_prob: Vec<f32>,
    cond_edge_prob: Vec<f32>,
    // Parent-node-indexed arena (length = total_parent_nodes)
    parent_weight: Vec<f32>,
    parent_prob: Vec<f32>,
    inv_parent_prob: Vec<f32>,
    // CSR outgoing edges per parent node
    parent_csr_offsets: Vec<u32>,
    parent_csr_edges: Vec<u32>,
    // CSR incoming edges per child node
    child_csr_offsets: Vec<u32>,
    child_csr_edges: Vec<u32>,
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
    fn edge_weight(&self, level: usize, edge: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(edge < meta.n_edges as usize);
        self.edge_weight[meta.edge_offset as usize + edge]
    }

    #[inline]
    fn parent_weight(&self, level: usize, parent_node: usize) -> f32 {
        let meta = &self.levels[level];
        debug_assert!(parent_node < meta.n_parent_nodes as usize);
        self.parent_weight[meta.parent_offset as usize + parent_node]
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

    #[inline]
    fn n_in_edges(&self, level: usize, child_node: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(child_node < meta.n_child_nodes as usize);
        let off = meta.child_csr_offset as usize + child_node;
        (self.child_csr_offsets[off + 1] - self.child_csr_offsets[off]) as usize
    }

    #[inline]
    fn in_edge(&self, level: usize, child_node: usize, in_edge: usize) -> usize {
        let meta = &self.levels[level];
        debug_assert!(child_node < meta.n_child_nodes as usize);
        let off = meta.child_csr_offset as usize + child_node;
        let start = self.child_csr_offsets[off] as usize;
        let end = self.child_csr_offsets[off + 1] as usize;
        debug_assert!(in_edge < end - start);
        self.child_csr_edges[start + in_edge] as usize
    }

    #[inline]
    fn is_child_of(&self, parent_level: usize, parent_edge: usize, child_edge: usize) -> bool {
        self.parent_node(parent_level + 1, child_edge)
            == self.child_node(parent_level, parent_edge)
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
        let mut allele_freq = Vec::with_capacity(n_markers);
        let mut max_alleles = 0usize;
        let mut sum_alleles = 0usize;
        let mut scaled = Vec::new();

        for m in 0..n_markers {
            let n_al = gl.n_alleles(m);
            max_alleles = max_alleles.max(n_al);
            sum_alleles += n_al;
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
                divide_by_sum_or_uniform(&mut scaled);
                for (dst, &src) in freq.iter_mut().zip(scaled.iter()) {
                    *dst += src;
                }
            }
            divide_by_sum_or_uniform(&mut freq);
            enforce_min_frequency(&mut freq, min_freq);
            allele_freq.push(freq);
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
    fn edge_weight(&self, level: usize, edge: usize) -> f32 {
        self.allele_freq[level][edge]
    }

    #[inline]
    fn parent_weight(&self, _level: usize, _parent_node: usize) -> f32 {
        1.0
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

    #[inline]
    fn n_in_edges(&self, level: usize, _child_node: usize) -> usize {
        self.allele_freq[level].len()
    }

    #[inline]
    fn in_edge(&self, _level: usize, _child_node: usize, in_edge: usize) -> usize {
        in_edge
    }

    #[inline]
    fn is_child_of(&self, _parent_level: usize, _parent_edge: usize, _child_edge: usize) -> bool {
        true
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
    /// Builds level 0 from marker alleles and haplotype weights.
    pub fn new_first(n_alleles: usize, alleles: &[u8], weights: &[f32]) -> Self {
        let n_haps = alleles.len();
        let n_parent_slots = 1usize;
        let mut out_edges = vec![-1i32; n_alleles * n_parent_slots];
        let mut child2_first_in_edge = vec![-1i32; n_haps];
        let mut in_edge2_next_in_edge = vec![-1i32; n_haps];
        let mut parent_nodes = vec![-1i32; n_haps];
        let mut child_nodes = vec![-1i32; n_haps];
        let mut symbols = vec![-1i32; n_haps];
        let mut counts = vec![0.0f32; n_haps];
        let mut child2_first_hap = vec![-1i32; n_haps];
        let mut hap2_next_hap = vec![-1i32; n_haps];

        let parent_node = 0usize;
        let mut n_edges = 0usize;
        for hap in 0..n_haps {
            let symbol = alleles[hap] as usize;
            let count = weights[hap];
            let slot = symbol * n_parent_slots + parent_node;
            let edge = out_edges[slot];
            if edge == -1 {
                let e = n_edges;
                n_edges += 1;
                let child = e;
                out_edges[slot] = e as i32;
                child2_first_in_edge[child] = e as i32;
                parent_nodes[e] = parent_node as i32;
                child_nodes[e] = child as i32;
                symbols[e] = symbol as i32;
                counts[e] = count;
                child2_first_hap[child] = hap as i32;
            } else {
                let e = edge as usize;
                let child = child_nodes[e] as usize;
                counts[e] += count;
                hap2_next_hap[hap] = child2_first_hap[child];
                child2_first_hap[child] = hap as i32;
            }
        }

        if n_edges * 4 < 3 * n_haps {
            child2_first_in_edge.truncate(n_edges);
            in_edge2_next_in_edge.truncate(n_edges);
            parent_nodes.truncate(n_edges);
            child_nodes.truncate(n_edges);
            symbols.truncate(n_edges);
            counts.truncate(n_edges);
            child2_first_hap.truncate(n_edges);
        }

        Self {
            level_index: 0,
            n_alleles,
            n_parent_slots,
            out_edges,
            child2_first_in_edge,
            in_edge2_next_in_edge,
            parent_nodes,
            child_nodes,
            symbols,
            counts,
            child2_first_hap,
            hap2_next_hap,
        }
    }

    /// Builds the next level from `prev` and the next marker's alleles, clearing
    /// haplotype lists from `prev`.
    pub fn new_next(prev: &mut Self, n_alleles: usize, alleles: &[u8], weights: &[f32]) -> Self {
        let n_haps = alleles.len();
        let n_parent_slots = prev.child2_first_hap.len().max(1);
        let mut out_edges = vec![-1i32; n_alleles * n_parent_slots];
        let mut child2_first_in_edge = vec![-1i32; n_haps];
        let mut in_edge2_next_in_edge = vec![-1i32; n_haps];
        let mut parent_nodes = vec![-1i32; n_haps];
        let mut child_nodes = vec![-1i32; n_haps];
        let mut symbols = vec![-1i32; n_haps];
        let mut counts = vec![0.0f32; n_haps];
        let mut child2_first_hap = vec![-1i32; n_haps];
        let mut hap2_next_hap = vec![-1i32; n_haps];

        let mut n_edges = 0usize;
        for node in 0..prev.child2_first_hap.len() {
            let mut hap = prev.child2_first_hap[node];
            while hap != -1 {
                let h = hap as usize;
                let symbol = alleles[h] as usize;
                let count = weights[h];
                let slot = symbol * n_parent_slots + node;
                let edge = out_edges[slot];
                if edge == -1 {
                    let e = n_edges;
                    n_edges += 1;
                    let child = e;
                    out_edges[slot] = e as i32;
                    child2_first_in_edge[child] = e as i32;
                    parent_nodes[e] = node as i32;
                    child_nodes[e] = child as i32;
                    symbols[e] = symbol as i32;
                    counts[e] = count;
                    child2_first_hap[child] = h as i32;
                } else {
                    let e = edge as usize;
                    let child = child_nodes[e] as usize;
                    counts[e] += count;
                    hap2_next_hap[h] = child2_first_hap[child];
                    child2_first_hap[child] = h as i32;
                }
                hap = prev.hap2_next_hap[h];
            }
        }

        if n_edges * 4 < 3 * n_haps {
            child2_first_in_edge.truncate(n_edges);
            in_edge2_next_in_edge.truncate(n_edges);
            parent_nodes.truncate(n_edges);
            child_nodes.truncate(n_edges);
            symbols.truncate(n_edges);
            counts.truncate(n_edges);
            child2_first_hap.truncate(n_edges);
        }

        prev.child2_first_hap = Vec::new();
        prev.hap2_next_hap = Vec::new();

        Self {
            level_index: prev.level_index + 1,
            n_alleles,
            n_parent_slots,
            out_edges,
            child2_first_in_edge,
            in_edge2_next_in_edge,
            parent_nodes,
            child_nodes,
            symbols,
            counts,
            child2_first_hap,
            hap2_next_hap,
        }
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

    fn parent_node_array(&self) -> Vec<usize> {
        let mut arr: Vec<usize> = self
            .parent_nodes
            .iter()
            .filter(|&&p| p != -1)
            .map(|&p| p as usize)
            .collect();
        arr.sort_unstable();
        arr.dedup();
        arr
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
        Self::build(
            ref_panel.markers_arc().clone(),
            n_haps,
            &weights,
            scale,
            n_init_levels,
            reversed,
            |phys_m, out| {
                for (h, dst) in out.iter_mut().enumerate() {
                    *dst = ref_panel.allele(phys_m, h);
                }
            },
        )
    }

    /// Builds an `ImmutableDag` from a `HaplotypeMatrix` and per-haplotype `weights`.
    pub fn from_haplotype_matrix(
        haps: &HaplotypeMatrix,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
    ) -> Result<ImmutableDag> {
        let n_haps = haps.n_haps();
        Self::build(
            haps.markers_arc().clone(),
            n_haps,
            weights,
            scale,
            n_init_levels,
            reversed,
            |phys_m, out| {
                for (h, dst) in out.iter_mut().enumerate() {
                    *dst = haps.allele(phys_m, h);
                }
            },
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
        Self::build(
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
                    for h in 0..n_ref_haps {
                        out[n_targ_haps + h] = rp.allele(phys_m, h);
                    }
                }
            },
        )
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

        let max_unmerged = 0.01f32 * weights.iter().sum::<f32>();
        let mut last_read_depth = n_init_levels;
        let mut allele_buf = vec![0u8; n_haps];

        let read_one = |lvl_idx: usize,
                        prev: Option<&mut MergeableDagLevel>,
                        buf: &mut [u8],
                        fill: &mut F|
         -> MergeableDagLevel {
            let phys_m = if reversed {
                n_markers - 1 - lvl_idx
            } else {
                lvl_idx
            };
            let n_alleles = markers.n_alleles(phys_m) as usize;
            fill(phys_m, buf);
            match prev {
                None => MergeableDagLevel::new_first(n_alleles, buf, weights),
                Some(p) => MergeableDagLevel::new_next(p, n_alleles, buf, weights),
            }
        };

        let mut window: VecDeque<MergeableDagLevel> = VecDeque::with_capacity(n_init_levels + 2);
        let first = read_one(0, None, &mut allele_buf, &mut fill_marker_alleles);
        window.push_back(first);
        let mut next_level_idx = 1usize;

        while next_level_idx < n_markers && next_level_idx <= n_init_levels {
            let lvl = {
                let back = window.back_mut().unwrap();
                read_one(
                    next_level_idx,
                    Some(back),
                    &mut allele_buf,
                    &mut fill_marker_alleles,
                )
            };
            window.push_back(lvl);
            next_level_idx += 1;
        }

        let mut builder = ArenaDagBuilder::new(markers.clone(), reversed, n_markers);

        // `window[0]` is `current` until we step into `window[1]`.
        while window.len() > 1 {
            let mut n_unmerged_at_leaf = 0.0f32;
            merge_parent_nodes(&mut window, scale, &mut n_unmerged_at_leaf);
            let finished_prev = window.pop_front().unwrap();
            builder.push_level(&finished_prev)?;

            if next_level_idx < n_markers {
                let ratio = n_unmerged_at_leaf / max_unmerged;
                let depth = window.len() - 1; // leaf.index - current.index
                let read_depth = next_read_depth(ratio, depth, last_read_depth);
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

#[inline]
fn next_read_depth(unmerged_ratio: f32, depth: usize, last_depth: usize) -> usize {
    if unmerged_ratio <= 1.0 {
        MIN_DEPTH
    } else if (depth as f64) < 0.85 * (last_depth as f64) {
        1 + (0.95 * (last_depth as f64)).round() as usize
    } else if unmerged_ratio > 2.0 && (depth as f64) > 0.95 * (last_depth as f64) {
        ((1.0 + (unmerged_ratio as f64) / 20.0) * (last_depth as f64)).ceil() as usize
    } else {
        last_depth
    }
}

fn merge_parent_nodes(
    window: &mut VecDeque<MergeableDagLevel>,
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
) {
    // window[0] = prevLevel, window[1] = currentLevel
    let mut scores = Vec::new();
    let mut min = get_pairwise_scores(window, scale, n_unmerged_at_leaf, &mut scores);

    while min.is_mergeable {
        let mut retained = min.node_a;
        let mut removed = min.node_b;
        if !window[1].has_sibling(&window[0], retained) {
            if window[1].has_sibling(&window[0], removed) {
                std::mem::swap(&mut retained, &mut removed);
            }
        } else if window[1].has_sibling(&window[0], removed)
            && window[1].node_count(min.node_a) < window[1].node_count(min.node_b)
        {
            removed = min.node_b;
            retained = min.node_a;
        }

        window[0].merge_child_nodes(retained, removed);
        merge_parent_nodes_recursive(window, 1, retained, removed);

        let mut next_min = Score::MAX;
        let mut write = 0usize;
        for read in 0..scores.len() {
            let mut s = scores[read];
            if s.node_a == removed || s.node_b == removed {
                continue;
            }
            if s.node_a == retained || s.node_b == retained {
                match score_pair(window, 1, s.node_a, s.node_b, scale, n_unmerged_at_leaf) {
                    Some(updated) => s = updated,
                    None => continue,
                }
            }
            if s.is_mergeable && s.score < next_min.score {
                next_min = s;
            }
            scores[write] = s;
            write += 1;
        }
        scores.truncate(write);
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
    window: &VecDeque<MergeableDagLevel>,
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
    scores: &mut Vec<Score>,
) -> Score {
    let mut parents = window[1].parent_node_array();
    let mut i1 = 0usize;
    let mut i2 = parents.len().saturating_sub(1);
    while i1 < i2 {
        if window[1].has_sibling(&window[0], parents[i1]) {
            i1 += 1;
        } else {
            parents.swap(i1, i2);
            i2 -= 1;
        }
    }
    if !parents.is_empty() && window[1].has_sibling(&window[0], parents[i1]) {
        i1 += 1;
    }
    let n_with_sibs = i1;

    let mut min_score = Score::MAX;
    for j in 0..n_with_sibs {
        let node_a = parents[j];
        for &node_b in &parents[(j + 1)..] {
            if let Some(s) = score_pair(window, 1, node_a, node_b, scale, n_unmerged_at_leaf) {
                if s.is_mergeable && s.score < min_score.score {
                    min_score = s;
                }
                scores.push(s);
            }
        }
    }
    min_score
}

fn score_pair(
    window: &VecDeque<MergeableDagLevel>,
    level_pos: usize,
    node_a: usize,
    node_b: usize,
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
) -> Option<Score> {
    let cnt_a = window[level_pos].node_count(node_a);
    let cnt_b = window[level_pos].node_count(node_b);
    let threshold = ((scale as f64) * ((1.0 / (cnt_a as f64)) + (1.0 / (cnt_b as f64))).sqrt()) as f32;
    let max_diff = similar(
        window,
        level_pos,
        node_a as i32,
        node_b as i32,
        cnt_a,
        cnt_b,
        cnt_a,
        cnt_b,
        0.0f32,
        threshold,
        n_unmerged_at_leaf,
    );
    if max_diff > MAX_THRESHOLD_RATIO * threshold {
        None
    } else {
        Some(Score {
            node_a,
            node_b,
            score: max_diff,
            is_mergeable: max_diff < threshold,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn similar(
    window: &VecDeque<MergeableDagLevel>,
    level_pos: usize,
    node_a: i32,
    node_b: i32,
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

    if (node_a == -1) ^ (node_b == -1) {
        return max_diff;
    } else if level_pos >= window.len() {
        *n_unmerged_at_leaf += node_cnt_a + node_cnt_b;
        return max_diff;
    }

    let lvl = &window[level_pos];
    let na_usize = node_a as usize;
    let nb_usize = node_b as usize;
    for j in 0..lvl.n_alleles() {
        let edge_a = lvl.out_edge(na_usize, j);
        let edge_b = lvl.out_edge(nb_usize, j);
        let child_a = if edge_a != -1 {
            lvl.child_node(edge_a as usize)
        } else {
            -1
        };
        let child_b = if edge_b != -1 {
            lvl.child_node(edge_b as usize)
        } else {
            -1
        };
        let cnt_a = if edge_a != -1 {
            lvl.edge_count(edge_a as usize)
        } else {
            0.0f32
        };
        let cnt_b = if edge_b != -1 {
            lvl.edge_count(edge_b as usize)
        } else {
            0.0f32
        };
        let child_max_diff = similar(
            window,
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
    edge_weight: Vec<f32>,
    edge_prob: Vec<f32>,
    cond_edge_prob: Vec<f32>,
    parent_weight: Vec<f32>,
    parent_prob: Vec<f32>,
    inv_parent_prob: Vec<f32>,
    parent_csr_offsets: Vec<u32>,
    parent_csr_edges: Vec<u32>,
    child_csr_offsets: Vec<u32>,
    child_csr_edges: Vec<u32>,
    pos_array: Vec<f64>,
    n_nodes: usize,
    max_nodes: usize,
    max_edges: usize,
    // Reusable scratch buffers for ranking nodes
    rank_buf: Vec<i32>,
    p_cursor: Vec<u32>,
    c_cursor: Vec<u32>,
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
            edge_weight: Vec::new(),
            edge_prob: Vec::new(),
            cond_edge_prob: Vec::new(),
            parent_weight: Vec::new(),
            parent_prob: Vec::new(),
            inv_parent_prob: Vec::new(),
            parent_csr_offsets: Vec::new(),
            parent_csr_edges: Vec::new(),
            child_csr_offsets: Vec::new(),
            child_csr_edges: Vec::new(),
            pos_array: Vec::with_capacity(n_markers),
            n_nodes: 1, // root node
            max_nodes: 0,
            max_edges: 0,
            rank_buf: Vec::new(),
            p_cursor: Vec::new(),
            c_cursor: Vec::new(),
        }
    }

    fn push_level(&mut self, level: &MergeableDagLevel) -> Result<()> {
        let edge_offset = self.edge_weight.len() as u32;
        let parent_offset = self.parent_weight.len() as u32;
        let parent_csr_offset = self.parent_csr_offsets.len() as u32;
        let child_csr_offset = self.child_csr_offsets.len() as u32;

        // Collect active edges
        let mut n_edges = 0usize;
        let mut max_p = 0i32;
        let mut max_c = 0i32;
        for (idx, &c) in level.counts.iter().enumerate() {
            if c != 0.0 {
                let p = level.parent_nodes[idx];
                let ch = level.child_nodes[idx];
                max_p = max_p.max(p);
                max_c = max_c.max(ch);
                n_edges += 1;
            }
        }
        if n_edges == 0 {
            bail!("DAG level {} has 0 active edges", level.level_index);
        }

        // Rank parent nodes densely to 0..n_parent_nodes preserving order
        let n_parent_nodes = self.rank_nodes(&level.parent_nodes, &level.counts, max_p as usize);
        let start_e = self.edge_parent_node.len();
        self.edge_parent_node.reserve(n_edges);
        self.edge_child_node.reserve(n_edges);
        self.edge_symbol.reserve(n_edges);
        self.edge_weight.reserve(n_edges);
        for (idx, &w) in level.counts.iter().enumerate() {
            if w != 0.0 {
                self.edge_parent_node
                    .push(self.rank_buf[level.parent_nodes[idx] as usize] as u32);
                self.edge_symbol.push(level.symbols[idx] as u16);
                self.edge_weight.push(w);
            }
        }
        let n_child_nodes = self.rank_nodes(&level.child_nodes, &level.counts, max_c as usize);
        for (idx, &w) in level.counts.iter().enumerate() {
            if w != 0.0 {
                self.edge_child_node
                    .push(self.rank_buf[level.child_nodes[idx] as usize] as u32);
            }
        }

        if let Some(prev) = self.levels.last()
            && prev.n_child_nodes as usize != n_parent_nodes
        {
            bail!(
                "inconsistent DAG levels at {}: prev n_child_nodes={} != n_parent_nodes={}",
                level.level_index,
                prev.n_child_nodes,
                n_parent_nodes
            );
        }

        // Parent weights & CSR counts
        let p_base = self.parent_weight.len();
        self.parent_weight.resize(p_base + n_parent_nodes, 0.0);
        self.p_cursor.clear();
        self.p_cursor.resize(n_parent_nodes, 0);
        self.c_cursor.clear();
        self.c_cursor.resize(n_child_nodes, 0);

        for e in 0..n_edges {
            let p = self.edge_parent_node[start_e + e] as usize;
            let c = self.edge_child_node[start_e + e] as usize;
            let w = self.edge_weight[start_e + e];
            self.parent_weight[p_base + p] += w;
            self.p_cursor[p] += 1;
            self.c_cursor[c] += 1;
        }

        let total_weight: f32 = self.parent_weight[p_base..p_base + n_parent_nodes]
            .iter()
            .sum();

        self.parent_prob.reserve(n_parent_nodes);
        self.inv_parent_prob.reserve(n_parent_nodes);
        for &pw in &self.parent_weight[p_base..p_base + n_parent_nodes] {
            let pp = pw / total_weight;
            self.parent_prob.push(pp);
            self.inv_parent_prob.push(if pp > 0.0 { 1.0 / pp } else { 0.0 });
        }

        // Build global offsets into parent_csr_edges / child_csr_edges
        let mut p_acc = edge_offset;
        self.parent_csr_offsets.push(p_acc);
        for p in 0..n_parent_nodes {
            let cnt = self.p_cursor[p];
            self.p_cursor[p] = p_acc;
            p_acc += cnt;
            self.parent_csr_offsets.push(p_acc);
        }

        let mut c_acc = edge_offset;
        self.child_csr_offsets.push(c_acc);
        for c in 0..n_child_nodes {
            let cnt = self.c_cursor[c];
            self.c_cursor[c] = c_acc;
            c_acc += cnt;
            self.child_csr_offsets.push(c_acc);
        }

        let csr_start = self.parent_csr_edges.len();
        self.parent_csr_edges.resize(csr_start + n_edges, 0);
        self.child_csr_edges.resize(csr_start + n_edges, 0);
        self.cond_edge_prob.reserve(n_edges);
        self.edge_prob.reserve(n_edges);

        let mut mean_score = 0.0f32;
        for e in 0..n_edges {
            let p = self.edge_parent_node[start_e + e] as usize;
            let c = self.edge_child_node[start_e + e] as usize;
            let w = self.edge_weight[start_e + e];
            let cond = w / self.parent_weight[p_base + p];
            let ep = w / total_weight;
            self.cond_edge_prob.push(cond);
            self.edge_prob.push(ep);
            mean_score += ep * cond;

            let p_slot = self.p_cursor[p] as usize;
            self.parent_csr_edges[p_slot] = e as u32;
            self.p_cursor[p] += 1;

            let c_slot = self.c_cursor[c] as usize;
            self.child_csr_edges[c_slot] = e as u32;
            self.c_cursor[c] += 1;
        }

        let d = -(mean_score as f64).log10();
        let d_clamped = if d < 0.0 { 0.0 } else { d };
        let prev_pos = self.pos_array.last().copied().unwrap_or(0.0);
        self.pos_array.push(prev_pos + d_clamped);

        self.n_nodes += n_child_nodes;
        self.max_nodes = self.max_nodes.max(n_child_nodes);
        self.max_edges = self.max_edges.max(n_edges);

        self.levels.push(LevelMeta {
            edge_offset,
            n_edges: n_edges as u32,
            parent_offset,
            n_parent_nodes: n_parent_nodes as u32,
            parent_csr_offset,
            child_csr_offset,
            n_child_nodes: n_child_nodes as u32,
        });

        Ok(())
    }

    fn rank_nodes(&mut self, nodes: &[i32], counts: &[f32], max_id: usize) -> usize {
        self.rank_buf.clear();
        self.rank_buf.resize(max_id + 1, -1);
        for (&n, &w) in nodes.iter().zip(counts.iter()) {
            if w != 0.0 {
                self.rank_buf[n as usize] = 0;
            }
        }
        let mut next_rank = 0i32;
        for slot in &mut self.rank_buf {
            if *slot == 0 {
                *slot = next_rank;
                next_rank += 1;
            }
        }
        next_rank as usize
    }

    fn finish(self) -> ImmutableDag {
        let n_edges = self.edge_weight.len();
        ImmutableDag {
            markers: self.markers,
            reversed: self.reversed,
            levels: self.levels,
            edge_parent_node: self.edge_parent_node,
            edge_child_node: self.edge_child_node,
            edge_symbol: self.edge_symbol,
            edge_weight: self.edge_weight,
            edge_prob: self.edge_prob,
            cond_edge_prob: self.cond_edge_prob,
            parent_weight: self.parent_weight,
            parent_prob: self.parent_prob,
            inv_parent_prob: self.inv_parent_prob,
            parent_csr_offsets: self.parent_csr_offsets,
            parent_csr_edges: self.parent_csr_edges,
            child_csr_offsets: self.child_csr_offsets,
            child_csr_edges: self.child_csr_edges,
            pos_array: self.pos_array,
            n_nodes: self.n_nodes,
            n_edges,
            max_nodes: self.max_nodes,
            max_edges: self.max_edges,
        }
    }
}
