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
const CHUNK_MAX_LOOKAHEAD: usize = 2500;
const CHUNK_ZERO_INIT_DEPTH: usize = 500;
const CHUNK_INIT_DEPTH: usize = 500;
const PAR_CHUNK_THRESHOLD: usize = 256;
const CHUNK_LARGE_THRESHOLD: usize = 16_384;
const TARGET_CHUNKS_HI: usize = 96;
const COHORT_MAX_LOOKAHEAD: usize = 1000;
const COHORT_ZERO_INIT_DEPTH: usize = 250;
const COHORT_INTERIOR_INIT_DEPTH: usize = 128;
const COMPACT_INIT_DEPTH: usize = 24;
const COMPACT_MAX_LOOKAHEAD: usize = 200;
const COMPACT_BURNIN_LEN: usize = 200;
const MAX_FLAT_ALLELE_BYTES: usize = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DagChunkPlan {
    Sequential,
    FixedStep {
        chunk_len: usize,
        burnin_len: usize,
        min_runt: usize,
        max_lookahead: usize,
        zero_init_depth: usize,
        interior_init_depth: usize,
    },
    Balanced {
        n_chunks: usize,
        burnin_len: usize,
        max_lookahead: usize,
        zero_init_depth: usize,
        interior_init_depth: usize,
    },
}

#[inline]
fn select_dag_chunk_plan(n_markers: usize, n_haps: usize, n_init_levels: usize) -> DagChunkPlan {
    if n_init_levels <= COMPACT_INIT_DEPTH {
        if n_markers < 512 {
            return DagChunkPlan::Sequential;
        }
        let max_chunk = 100_000usize.div_ceil(TARGET_CHUNKS_HI);
        let ideal_chunk = (n_markers / TARGET_CHUNKS_HI).clamp(384, max_chunk);
        let n_chunks = ((n_markers + ideal_chunk / 2) / ideal_chunk).max(1);
        if n_chunks <= 1 {
            return DagChunkPlan::Sequential;
        }
        let init_depth = n_init_levels.max(MIN_DEPTH);
        return DagChunkPlan::Balanced {
            n_chunks,
            burnin_len: COMPACT_BURNIN_LEN,
            max_lookahead: COMPACT_MAX_LOOKAHEAD,
            zero_init_depth: init_depth,
            interior_init_depth: init_depth,
        };
    }

    let min_chunk = if n_haps < 500 {
        if n_markers < 1536 {
            return DagChunkPlan::Sequential;
        }
        if n_markers < CHUNK_LARGE_THRESHOLD {
            return DagChunkPlan::FixedStep {
                chunk_len: 1536,
                burnin_len: 600,
                min_runt: 512,
                max_lookahead: CHUNK_MAX_LOOKAHEAD,
                zero_init_depth: CHUNK_ZERO_INIT_DEPTH,
                interior_init_depth: CHUNK_INIT_DEPTH,
            };
        }
        640usize
    } else {
        let par_threshold = if n_haps >= 1500 {
            PAR_CHUNK_THRESHOLD
        } else {
            384
        };
        if n_markers < par_threshold {
            return DagChunkPlan::Sequential;
        }
        if n_markers >= CHUNK_LARGE_THRESHOLD {
            640
        } else if n_haps >= 1500 {
            384
        } else {
            512
        }
    };

    let max_chunk = 100_000usize.div_ceil(TARGET_CHUNKS_HI);
    let ideal_chunk = (n_markers / TARGET_CHUNKS_HI).clamp(min_chunk, max_chunk);
    let n_chunks = ((n_markers + ideal_chunk / 2) / ideal_chunk).max(1);
    if n_chunks <= 1 {
        return DagChunkPlan::Sequential;
    }
    let avg_len = n_markers / n_chunks;
    let burnin_len = if avg_len <= 600 { 320 } else { 360 };
    DagChunkPlan::Balanced {
        n_chunks,
        burnin_len,
        max_lookahead: COHORT_MAX_LOOKAHEAD,
        zero_init_depth: COHORT_ZERO_INIT_DEPTH,
        interior_init_depth: COHORT_INTERIOR_INIT_DEPTH,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OutSlot {
    count: f32,
    child: i32,
}

impl OutSlot {
    const EMPTY: Self = Self {
        count: 0.0,
        child: -1,
    };
}

/// Cache-hot packed representation of an outgoing DAG edge in `parent_csr` order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PackedOutEdge {
    pub edge: u32,
    pub child: u32,
    pub sym: u16,
    pub _pad: u16,
    pub cond_prob: f32,
}

/// Direct per-level slice handle for `ImmutableDag` so HMM loops hoist bounds
/// checks out of inner edge/node loops.
#[derive(Clone, Copy)]
pub struct ImmutableLevelSlices<'a> {
    pub n_parent_nodes: usize,
    pub n_child_nodes: usize,
    pub edge_parent_node: &'a [u32],
    pub edge_child_node: &'a [u32],
    pub edge_symbol: &'a [u16],
    pub cond_edge_prob: &'a [f32],
    pub parent_csr_offsets: &'a [u32],
    pub parent_csr_edges: &'a [u32],
    pub packed_out_edges: &'a [PackedOutEdge],
    pub child_in_csr_offsets: &'a [u32],
    pub child_in_csr_edges: &'a [u32],
}

impl<'a> ImmutableLevelSlices<'a> {
    #[inline]
    pub fn out_edges(&self, parent_node: usize) -> &'a [u32] {
        let s = self.parent_csr_offsets[parent_node] as usize;
        let e = self.parent_csr_offsets[parent_node + 1] as usize;
        &self.parent_csr_edges[s..e]
    }

    #[inline]
    pub fn out_edges_packed(&self, parent_node: usize) -> &'a [PackedOutEdge] {
        let s = self.parent_csr_offsets[parent_node] as usize;
        let e = self.parent_csr_offsets[parent_node + 1] as usize;
        &self.packed_out_edges[s..e]
    }

    #[inline]
    pub fn in_edges(&self, child_node: usize) -> &'a [u32] {
        let s = self.child_in_csr_offsets[child_node] as usize;
        let e = self.child_in_csr_offsets[child_node + 1] as usize;
        &self.child_in_csr_edges[s..e]
    }
}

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
    #[inline]
    fn immutable_level_slices(&self, _level: usize) -> Option<ImmutableLevelSlices<'_>> {
        None
    }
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
    edge_prob: Vec<f32>,
    cond_edge_prob: Vec<f32>,
    // Parent-node-indexed arena (length = total_parent_nodes)
    parent_prob: Vec<f32>,
    inv_parent_prob: Vec<f32>,
    // CSR outgoing edges per parent node
    parent_csr_offsets: Vec<u32>,
    parent_csr_edges: Vec<u32>,
    packed_out_edges: Vec<PackedOutEdge>,
    // CSR incoming edges per child node
    child_in_csr_offsets: Vec<u32>,
    child_in_csr_edges: Vec<u32>,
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

    #[inline]
    fn immutable_level_slices(&self, level: usize) -> Option<ImmutableLevelSlices<'_>> {
        let meta = &self.levels[level];
        let e0 = meta.edge_offset as usize;
        let e1 = e0 + meta.n_edges as usize;
        let c0 = meta.parent_csr_offset as usize;
        let c1 = c0 + meta.n_parent_nodes as usize + 1;
        let ci0 = meta.child_csr_offset as usize;
        let ci1 = ci0 + meta.n_child_nodes as usize + 1;
        Some(ImmutableLevelSlices {
            n_parent_nodes: meta.n_parent_nodes as usize,
            n_child_nodes: meta.n_child_nodes as usize,
            edge_parent_node: &self.edge_parent_node[e0..e1],
            edge_child_node: &self.edge_child_node[e0..e1],
            edge_symbol: &self.edge_symbol[e0..e1],
            cond_edge_prob: &self.cond_edge_prob[e0..e1],
            parent_csr_offsets: &self.parent_csr_offsets[c0..c1],
            parent_csr_edges: &self.parent_csr_edges,
            packed_out_edges: &self.packed_out_edges,
            child_in_csr_offsets: &self.child_in_csr_offsets[ci0..ci1],
            child_in_csr_edges: &self.child_in_csr_edges,
        })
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
        let samples = gl.base().samples();
        let compute_marker_freq = |m: usize, scaled: &mut Vec<f32>| -> Vec<f32> {
            let n_al = gl.n_alleles(m);
            let mut freq = vec![0.0f32; n_al];
            scaled.resize(n_al, 0.0f32);
            let m_haploid = gl.is_marker_haploid(m);
            let m_fa = gl.is_marker_female_absent(m);
            let m_all_1n = gl.is_marker_all_1n(m);
            let m_any_hemi = m_haploid && (samples.any_hemizygous() || m_fa || m_all_1n);

            for s in 0..n_samples {
                if m_fa && samples.is_female(s) {
                    continue;
                }
                scaled.fill(0.0);
                if samples.is_site_hemizygous_all1n(s, m_any_hemi, m_fa, m_all_1n) {
                    for (a, slot) in scaled.iter_mut().enumerate().take(n_al) {
                        *slot = gl.haploid_gl(m, s, a);
                    }
                    divide_by_sum_or_uniform(scaled);
                    for (dst, &src) in freq.iter_mut().zip(scaled.iter()) {
                        *dst += src;
                    }
                } else {
                    for a1 in 0..n_al {
                        for a2 in 0..n_al {
                            let like = gl.gl(m, s, a1, a2);
                            scaled[a1] += like;
                            scaled[a2] += like;
                        }
                    }
                    divide_by_sum_or_uniform(scaled);
                    let wt = if m_any_hemi { 2.0f32 } else { 1.0f32 };
                    for (dst, &src) in freq.iter_mut().zip(scaled.iter()) {
                        *dst += wt * src;
                    }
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
    n_child_slots: usize,
    /// `[parent_node * n_alleles + symbol]` (parent-major for single-cache-line scans).
    out_slots: Vec<OutSlot>,
    /// Lazy incoming child edge links, only populated on `levels[0]` before merging.
    in_links_ready: bool,
    child2_first_in_slot: Vec<i32>,
    in_slot2_next_in_slot: Vec<i32>,
    /// `(first_hap, last_hap)` per child node while this level is the leaf level.
    child_haps: Vec<(i32, i32)>,
    hap2_next_hap: Vec<i32>,
}

impl MergeableDagLevel {
    fn empty() -> Self {
        Self {
            level_index: 0,
            n_alleles: 0,
            n_parent_slots: 0,
            n_child_slots: 0,
            out_slots: Vec::new(),
            in_links_ready: false,
            child2_first_in_slot: Vec::new(),
            in_slot2_next_in_slot: Vec::new(),
            child_haps: Vec::new(),
            hap2_next_hap: Vec::new(),
        }
    }

    fn prepare_build(
        &mut self,
        level_index: usize,
        n_parent_slots: usize,
        n_alleles: usize,
        n_haps: usize,
        hap_next_pool: &mut Vec<Vec<i32>>,
    ) {
        self.level_index = level_index;
        self.n_alleles = n_alleles;
        self.n_parent_slots = n_parent_slots;
        self.in_links_ready = false;

        let out_len = n_alleles * n_parent_slots;
        self.out_slots.clear();
        self.out_slots.resize(out_len, OutSlot::EMPTY);

        let est_edges = out_len.min(n_haps.max(1));
        self.child_haps.clear();
        self.child_haps.reserve(est_edges);

        if self.hap2_next_hap.is_empty()
            && let Some(reused) = hap_next_pool.pop()
        {
            self.hap2_next_hap = reused;
        }
        if self.hap2_next_hap.len() < n_haps {
            self.hap2_next_hap.resize(n_haps, -1);
        }
    }

    #[inline(always)]
    fn push_hap_slot(
        slot: &mut OutSlot,
        h: usize,
        count: f32,
        child_haps: &mut Vec<(i32, i32)>,
        hap2_next_hap: &mut [i32],
    ) {
        if slot.child < 0 {
            let child = child_haps.len();
            *slot = OutSlot {
                count,
                child: child as i32,
            };
            child_haps.push((h as i32, h as i32));
            hap2_next_hap[h] = -1;
        } else {
            let child = slot.child as usize;
            slot.count += count;
            hap2_next_hap[h] = child_haps[child].0;
            child_haps[child].0 = h as i32;
        }
    }

    fn new_first_into(
        dst: &mut Self,
        n_alleles: usize,
        alleles: &[u8],
        weights: &[f32],
        hap_next_pool: &mut Vec<Vec<i32>>,
    ) {
        dst.prepare_build(0, 1, n_alleles, alleles.len(), hap_next_pool);
        let out_slots = &mut dst.out_slots;
        let child_haps = &mut dst.child_haps;
        let hap2_next_hap = &mut dst.hap2_next_hap;
        for (h, (&al, &w)) in alleles.iter().zip(weights.iter()).enumerate() {
            Self::push_hap_slot(
                &mut out_slots[al as usize],
                h,
                w,
                child_haps,
                hap2_next_hap,
            );
        }
        dst.n_child_slots = dst.child_haps.len();
    }

    fn new_next_into(
        dst: &mut Self,
        prev: &mut Self,
        n_alleles: usize,
        alleles: &[u8],
        weights: &[f32],
        hap_next_pool: &mut Vec<Vec<i32>>,
    ) {
        let n_parent_slots = prev.n_child_slots.max(1);
        dst.prepare_build(
            prev.level_index + 1,
            n_parent_slots,
            n_alleles,
            alleles.len(),
            hap_next_pool,
        );
        let out_slots = &mut dst.out_slots;
        let child_haps = &mut dst.child_haps;
        let hap2_next_hap = &mut dst.hap2_next_hap;
        let prev_next = &prev.hap2_next_hap;
        for (node, &(mut hap, _)) in prev.child_haps.iter().enumerate() {
            let row_base = node * n_alleles;
            let row = &mut out_slots[row_base..row_base + n_alleles];
            while hap != -1 {
                let h = hap as usize;
                let symbol = alleles[h] as usize;
                Self::push_hap_slot(&mut row[symbol], h, weights[h], child_haps, hap2_next_hap);
                hap = prev_next[h];
            }
        }
        dst.n_child_slots = dst.child_haps.len();
        prev.child_haps.clear();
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
    pub fn out_child(&self, parent_node: usize, symbol: usize) -> i32 {
        self.out_slots[parent_node * self.n_alleles + symbol].child
    }

    #[inline]
    pub fn node_count(&self, parent_node: usize) -> f32 {
        let base = parent_node * self.n_alleles;
        let row = &self.out_slots[base..base + self.n_alleles];
        if self.n_alleles == 2 {
            let mut sum = 0.0f32;
            if row[0].child >= 0 {
                sum += row[0].count;
            }
            if row[1].child >= 0 {
                sum += row[1].count;
            }
            return sum;
        }
        let mut sum = 0.0f32;
        for s in row {
            if s.child >= 0 {
                sum += s.count;
            }
        }
        sum
    }

    fn ensure_in_links(&mut self) {
        if self.in_links_ready {
            return;
        }
        self.child2_first_in_slot.clear();
        self.child2_first_in_slot.resize(self.n_child_slots, -1);
        self.in_slot2_next_in_slot.clear();
        self.in_slot2_next_in_slot.resize(self.out_slots.len(), -1);
        for (slot_idx, s) in self.out_slots.iter().enumerate() {
            if s.child >= 0 {
                let c = s.child as usize;
                self.in_slot2_next_in_slot[slot_idx] = self.child2_first_in_slot[c];
                self.child2_first_in_slot[c] = slot_idx as i32;
            }
        }
        self.in_links_ready = true;
    }

    /// Returns `true` if `parent_node` has a sibling via `prev_level`.
    pub fn has_sibling(&self, prev_level: &Self, parent_node: usize) -> bool {
        debug_assert!(prev_level.in_links_ready);
        if parent_node >= prev_level.child2_first_in_slot.len() {
            return false;
        }
        let mut slot = prev_level.child2_first_in_slot[parent_node];
        let n_al = prev_level.n_alleles;
        if n_al == 2 {
            while slot >= 0 {
                let su = slot as usize;
                if prev_level.out_slots[su ^ 1].child >= 0 {
                    return true;
                }
                slot = prev_level.in_slot2_next_in_slot[su];
            }
            return false;
        }
        while slot >= 0 {
            let su = slot as usize;
            let pn = su / n_al;
            let row = &prev_level.out_slots[pn * n_al..(pn + 1) * n_al];
            let mut cnt = 0usize;
            for s in row {
                if s.child >= 0 {
                    cnt += 1;
                    if cnt > 1 {
                        return true;
                    }
                }
            }
            slot = prev_level.in_slot2_next_in_slot[su];
        }
        false
    }

    fn fill_parent_nodes(&self, out: &mut Vec<usize>) {
        out.clear();
        let n_al = self.n_alleles;
        for (p, row) in self.out_slots.chunks_exact(n_al).enumerate() {
            if row.iter().any(|s| s.child >= 0) {
                out.push(p);
            }
        }
    }

    fn merge_child_nodes(&mut self, retained_node: usize, removed_node: usize) {
        debug_assert!(self.in_links_ready);
        let mut last_slot = -1i32;
        let mut slot = self.child2_first_in_slot[removed_node];
        while slot != -1 {
            let su = slot as usize;
            debug_assert_eq!(self.out_slots[su].child, removed_node as i32);
            self.out_slots[su].child = retained_node as i32;
            last_slot = slot;
            slot = self.in_slot2_next_in_slot[su];
        }
        if last_slot != -1 {
            self.in_slot2_next_in_slot[last_slot as usize] =
                self.child2_first_in_slot[retained_node];
            self.child2_first_in_slot[retained_node] = self.child2_first_in_slot[removed_node];
            self.child2_first_in_slot[removed_node] = -1;
        }
    }

    fn merge_haplotypes(&mut self, retained_child: usize, removed_child: usize) {
        let (rem_first, rem_last) = self.child_haps[removed_child];
        if rem_first != -1 {
            let ret_first = self.child_haps[retained_child].0;
            self.hap2_next_hap[rem_last as usize] = ret_first;
            if ret_first == -1 {
                self.child_haps[retained_child].1 = rem_last;
            }
            self.child_haps[retained_child].0 = rem_first;
            self.child_haps[removed_child] = (-1, -1);
        }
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
    inv_counts_f64: Vec<f64>,
    inv_counts_f32: Vec<f32>,
    merge_stack: Vec<(u32, u32, u32)>,
}

#[derive(Clone)]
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
        let n_al = level.n_alleles;
        parent_rank.clear();
        parent_rank.resize(level.n_parent_slots, -1);
        child_rank.clear();
        child_rank.resize(level.n_child_slots, -1);

        let mut n_edges = 0usize;
        let mut n_parent_nodes = 0i32;
        for (p_orig, row) in level.out_slots.chunks_exact(n_al).enumerate() {
            let mut has_edge = false;
            for s in row {
                if s.child >= 0 {
                    has_edge = true;
                    child_rank[s.child as usize] = 0;
                    n_edges += 1;
                }
            }
            if has_edge {
                parent_rank[p_orig] = n_parent_nodes;
                n_parent_nodes += 1;
            }
        }
        if n_edges == 0 {
            bail!("DAG level {} has 0 active edges", level.level_index);
        }

        let mut n_child_nodes = 0i32;
        for slot in child_rank.iter_mut() {
            if *slot == 0 {
                *slot = n_child_nodes;
                n_child_nodes += 1;
            }
        }

        let mut edges = Vec::with_capacity(n_edges);
        for (p_orig, row) in level.out_slots.chunks_exact(n_al).enumerate() {
            let rp = parent_rank[p_orig];
            if rp < 0 {
                continue;
            }
            let p = rp as u32;
            for (sym, s) in row.iter().enumerate() {
                if s.child >= 0 {
                    let c = child_rank[s.child as usize] as u32;
                    edges.push((p, c, sym as u16, s.count));
                }
            }
        }

        Ok(Self {
            level_index: level.level_index,
            n_parent_nodes: n_parent_nodes as usize,
            n_child_nodes: n_child_nodes as usize,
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
        if !matches!(
            select_dag_chunk_plan(n_markers, n_haps, n_init_levels),
            DagChunkPlan::Sequential
        )
            && n_haps > 0
            && total_bytes <= MAX_FLAT_ALLELE_BYTES
        {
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
        Self::from_hap_pairs_pooled(
            markers,
            hap_pairs,
            ref_panel,
            weights,
            scale,
            n_init_levels,
            reversed,
            None,
            None,
        )
    }

    /// Builds an `ImmutableDag` from target `HapPair`s while reusing a caller-supplied
    /// flat allele buffer and per-chunk build durations for LPT scheduling.
    #[allow(clippy::too_many_arguments)]
    pub fn from_hap_pairs_pooled(
        markers: Arc<MarkerTable>,
        hap_pairs: &[HapPair],
        ref_panel: Option<&RefPanel>,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
        flat_buf: Option<&mut Vec<u8>>,
        chunk_costs: Option<&mut Vec<u64>>,
    ) -> Result<ImmutableDag> {
        let n_targ_haps = 2 * hap_pairs.len();
        let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
        let n_haps = n_targ_haps + n_ref_haps;

        let n_markers = markers.len();
        let total_bytes = n_markers.saturating_mul(n_haps);
        if !matches!(
            select_dag_chunk_plan(n_markers, n_haps, n_init_levels),
            DagChunkPlan::Sequential
        )
            && n_haps > 0
            && total_bytes <= MAX_FLAT_ALLELE_BYTES
        {
            const M_TILE: usize = 64;
            const HP_TILE: usize = 32;
            let mut owned_flat = Vec::new();
            let flat = match flat_buf {
                Some(buf) => buf,
                None => &mut owned_flat,
            };
            {
                let _prof_flat = crate::core::profiler::guard_gl_dag_flat();
                flat.resize(total_bytes, 0);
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
            }
            return Self::build_parallel_sync_with_costs(
                markers,
                n_haps,
                weights,
                scale,
                n_init_levels,
                reversed,
                chunk_costs,
                |phys_m, out| out.copy_from_slice(&flat[phys_m * n_haps..(phys_m + 1) * n_haps]),
            );
        }

        Self::build_parallel_sync_with_costs(
            markers,
            n_haps,
            weights,
            scale,
            n_init_levels,
            reversed,
            chunk_costs,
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
        Self::build_parallel_sync_with_costs(
            markers,
            n_haps,
            weights,
            scale,
            n_init_levels,
            reversed,
            None,
            fill_marker_alleles,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_parallel_sync_with_costs<F>(
        markers: Arc<MarkerTable>,
        n_haps: usize,
        weights: &[f32],
        scale: f32,
        n_init_levels: usize,
        reversed: bool,
        chunk_costs: Option<&mut Vec<u64>>,
        fill_marker_alleles: F,
    ) -> Result<ImmutableDag>
    where
        F: Fn(usize, &mut [u8]) + Sync,
    {
        let n_markers = markers.len();
        let (chunks, burnin_len, max_lookahead, zero_init_depth, interior_init_depth) =
            match select_dag_chunk_plan(n_markers, n_haps, n_init_levels) {
                DagChunkPlan::Sequential => {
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
                DagChunkPlan::FixedStep {
                    chunk_len,
                    burnin_len,
                    min_runt,
                    max_lookahead,
                    zero_init_depth,
                    interior_init_depth,
                } => {
                    let mut chunks = Vec::new();
                    let mut s = 0usize;
                    while s < n_markers {
                        let mut e = (s + chunk_len).min(n_markers);
                        if n_markers - e > 0 && n_markers - e < min_runt {
                            e = n_markers;
                        }
                        chunks.push((s, e));
                        s = e;
                    }
                    (
                        chunks,
                        burnin_len,
                        max_lookahead,
                        zero_init_depth,
                        interior_init_depth,
                    )
                }
                DagChunkPlan::Balanced {
                    n_chunks,
                    burnin_len,
                    max_lookahead,
                    zero_init_depth,
                    interior_init_depth,
                } => {
                    let chunks = (0..n_chunks)
                        .map(|k| (k * n_markers / n_chunks, (k + 1) * n_markers / n_chunks))
                        .collect();
                    (
                        chunks,
                        burnin_len,
                        max_lookahead,
                        zero_init_depth,
                        interior_init_depth,
                    )
                }
            };
        Self::validate_build_args(n_markers, n_haps, weights, scale, n_init_levels)?;

        let max_chunk_depth = max_lookahead.min(n_markers);
        let init_cap = n_init_levels.min(max_chunk_depth);
        let n_chunks = chunks.len();
        let max_unmerged = 0.01f32 * weights.iter().sum::<f32>();

        let mut tasks: Vec<(usize, (usize, usize))> = chunks.into_iter().enumerate().collect();
        if let Some(prev) = chunk_costs.as_deref()
            && prev.len() == n_chunks
        {
            tasks.sort_unstable_by_key(|&(chunk_idx, _)| {
                let phys_idx = if reversed {
                    n_chunks - 1 - chunk_idx
                } else {
                    chunk_idx
                };
                (std::cmp::Reverse(prev[phys_idx]), chunk_idx)
            });
        } else {
            tasks.sort_unstable_by_key(|&(chunk_idx, (s_k, e_k))| {
                let start_read = s_k.saturating_sub(burnin_len);
                let proxy: u64 = (start_read..e_k)
                    .map(|g| {
                        let pm = if reversed { n_markers - 1 - g } else { g };
                        markers.n_alleles(pm) as u64
                    })
                    .sum();
                (std::cmp::Reverse(proxy), chunk_idx)
            });
        }
        let track_costs = crate::core::profiler::is_enabled() || chunk_costs.is_some();

        let mut chunk_dags = {
            let _prof_chunks = crate::core::profiler::guard_gl_dag_chunks();
            let built: Vec<(usize, ChunkDag, u64)> = tasks
                .into_par_iter()
                .with_max_len(1)
                .map(|(chunk_idx, (s_k, e_k))| -> Result<(usize, ChunkDag, u64)> {
                    let t0 = track_costs.then(std::time::Instant::now);
                    let chunk_init = if chunk_idx == 0 {
                        zero_init_depth.min(init_cap)
                    } else {
                        interior_init_depth.min(init_cap)
                    };
                    let start_read = s_k.saturating_sub(burnin_len);
                    let read_limit = (e_k + max_chunk_depth).min(n_markers);
                    let mut last_read_depth = chunk_init;
                    let mut allele_buf = vec![0u8; n_haps];
                    let mut step_allele_buf = vec![0u8; n_haps];
                    let mut cur_hap_node = vec![0u32; n_haps];
                    let mut level_pool: Vec<MergeableDagLevel> =
                        Vec::with_capacity(chunk_init + 4);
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
                                let c = lvl.out_child(*node as usize, step_allele_buf[h] as usize);
                                debug_assert!(c >= 0);
                                *node = c as u32;
                            }
                            if chunk_idx + 1 < n_chunks && g_lvl + 1 == e_k {
                                for (h, dst) in exit_hap_child.iter_mut().enumerate() {
                                    *dst = child_rank[cur_hap_node[h] as usize] as u32;
                                }
                            }
                            raw_levels.push(raw);
                        } else {
                            for (h, node) in cur_hap_node.iter_mut().enumerate() {
                                let c = lvl.out_child(*node as usize, step_allele_buf[h] as usize);
                                debug_assert!(c >= 0);
                                *node = c as u32;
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

                    let elapsed_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
                    Ok((
                        chunk_idx,
                        ChunkDag {
                            levels: raw_levels,
                            entry_hap_parent,
                            exit_hap_child,
                        },
                        elapsed_ns,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;

            let mut max_chunk_ns = 0u64;
            if let Some(costs) = chunk_costs {
                if costs.len() != n_chunks {
                    costs.clear();
                    costs.resize(n_chunks, 0);
                }
                for &(chunk_idx, _, ns) in &built {
                    let phys_idx = if reversed {
                        n_chunks - 1 - chunk_idx
                    } else {
                        chunk_idx
                    };
                    costs[phys_idx] = ns;
                }
            }
            let mut ordered: Vec<Option<ChunkDag>> = (0..n_chunks).map(|_| None).collect();
            for (chunk_idx, cd, ns) in built {
                max_chunk_ns = max_chunk_ns.max(ns);
                ordered[chunk_idx] = Some(cd);
            }
            crate::core::profiler::add_gl_dag_chunk_max_ns(max_chunk_ns);
            ordered.into_iter().map(Option::unwrap).collect::<Vec<_>>()
        };

        stitch_chunk_boundaries(
            &mut chunk_dags,
            &markers,
            n_haps,
            weights,
            reversed,
            &fill_marker_alleles,
        );

        let _prof_arena = crate::core::profiler::guard_gl_dag_arena();
        let chunk_arenas: Vec<ArenaDagBuilder> = chunk_dags
            .par_iter()
            .with_max_len(1)
            .map(|chunk| {
                let mut local = ArenaDagBuilder::new(markers.clone(), reversed, chunk.levels.len());
                for raw in &chunk.levels {
                    local.push_raw_level(raw)?;
                }
                Ok(local)
            })
            .collect::<Result<Vec<_>>>()?;
        if rayon::current_num_threads() > 1 {
            chunk_dags.into_par_iter().for_each(drop);
        } else {
            drop(chunk_dags);
        }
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

        let eff_init = n_init_levels.min(n_markers);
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
                let read_depth = next_read_depth(ratio, depth, last_read_depth, n_markers);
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

#[derive(Default)]
struct StitchScratch {
    allele_buf: Vec<u8>,
    orig_node: Vec<u32>,
    routed_node: Vec<u32>,
    hap_slot: Vec<u32>,
    pairs_buf: Vec<(u32, u32, f32)>,
    c_to_p: Vec<u32>,
    c_conflict: Vec<u8>,
    p_dense_map: Vec<u32>,
    c_dense_map: Vec<u32>,
    orig_child: Vec<u32>,
    rout_child: Vec<u32>,
    rout_weight: Vec<f32>,
    slot_conflict: Vec<u8>,
}

impl StitchScratch {
    fn with_haps(n_haps: usize) -> Self {
        Self {
            allele_buf: vec![0u8; n_haps],
            orig_node: vec![0u32; n_haps],
            routed_node: vec![0u32; n_haps],
            hap_slot: vec![0u32; n_haps],
            pairs_buf: Vec::with_capacity(n_haps),
            ..Self::default()
        }
    }

    fn ensure_haps(&mut self, n_haps: usize) {
        if self.allele_buf.len() < n_haps {
            self.allele_buf.resize(n_haps, 0);
            self.orig_node.resize(n_haps, 0);
            self.routed_node.resize(n_haps, 0);
            self.hap_slot.resize(n_haps, 0);
        }
    }
}

struct StitchCtx<'a, F> {
    markers: &'a MarkerTable,
    n_haps: usize,
    weights: &'a [f32],
    reversed: bool,
    fill_marker_alleles: &'a F,
}

struct LeftRemap {
    new_n_child: usize,
    edge_remap: Vec<u32>,
    exit_changed: bool,
    levels_walked: u64,
}

fn stitch_right_chunk<F>(
    left_exit: &[u32],
    left_n_c: usize,
    right: &mut ChunkDag,
    ctx: &StitchCtx<'_, F>,
    scratch: &mut StitchScratch,
) -> LeftRemap
where
    F: Fn(usize, &mut [u8]),
{
    let n_haps = ctx.n_haps;
    let n_markers = ctx.markers.len();
    scratch.ensure_haps(n_haps);

    let n_p_orig = right.levels[0].n_parent_nodes;

    scratch.c_to_p.clear();
    scratch.c_to_p.resize(left_n_c, u32::MAX);
    scratch.c_conflict.clear();
    scratch.c_conflict.resize(left_n_c, 0);
    let mut entry_conflict = false;
    for h in 0..n_haps {
        let c = left_exit[h] as usize;
        let p = right.entry_hap_parent[h];
        let prev = scratch.c_to_p[c];
        if prev == u32::MAX {
            scratch.c_to_p[c] = p;
        } else if prev != p {
            scratch.c_conflict[c] = 1;
            entry_conflict = true;
        }
    }
    for slot in &mut scratch.c_to_p {
        if *slot == u32::MAX {
            *slot = 0;
        }
    }
    if entry_conflict {
        scratch.pairs_buf.clear();
        for h in 0..n_haps {
            let c = left_exit[h];
            if scratch.c_conflict[c as usize] != 0 {
                scratch
                    .pairs_buf
                    .push((c, right.entry_hap_parent[h], ctx.weights[h]));
            }
        }
        scratch.pairs_buf.sort_unstable_by_key(|&(c, p, _)| (c, p));
        let mut idx = 0usize;
        while idx < scratch.pairs_buf.len() {
            let c = scratch.pairs_buf[idx].0;
            let mut best_p = scratch.pairs_buf[idx].1;
            let mut best_w = -1.0f32;
            while idx < scratch.pairs_buf.len() && scratch.pairs_buf[idx].0 == c {
                let p = scratch.pairs_buf[idx].1;
                let mut w_sum = 0.0f32;
                while idx < scratch.pairs_buf.len()
                    && scratch.pairs_buf[idx].0 == c
                    && scratch.pairs_buf[idx].1 == p
                {
                    w_sum += scratch.pairs_buf[idx].2;
                    idx += 1;
                }
                if w_sum > best_w {
                    best_w = w_sum;
                    best_p = p;
                }
            }
            scratch.c_to_p[c as usize] = best_p;
        }
    }

    scratch.orig_node[..n_haps].copy_from_slice(&right.entry_hap_parent);
    for (dst, &c) in scratch.routed_node[..n_haps]
        .iter_mut()
        .zip(left_exit.iter())
    {
        *dst = scratch.c_to_p[c as usize];
    }

    if scratch.orig_node[..n_haps] == scratch.routed_node[..n_haps] {
        return LeftRemap {
            new_n_child: n_p_orig,
            edge_remap: scratch.c_to_p.clone(),
            exit_changed: false,
            levels_walked: 0,
        };
    }

    let n_right_lvls = right.levels.len();
    let mut left_new_n_child = n_p_orig;
    let mut left_edge_remap = Vec::new();

    for t in 0..n_right_lvls {
        let orig_n_p = right.levels[t].n_parent_nodes;
        let dense_n_p =
            build_dense_map(&mut scratch.p_dense_map, &scratch.routed_node[..n_haps], orig_n_p);

        if t == 0 {
            left_new_n_child = dense_n_p;
            left_edge_remap = scratch
                .c_to_p
                .iter()
                .map(|&p| scratch.p_dense_map[p as usize])
                .collect();
            for h in 0..n_haps {
                right.entry_hap_parent[h] = scratch.p_dense_map[scratch.routed_node[h] as usize];
            }
        } else {
            let prev_lvl = &mut right.levels[t - 1];
            prev_lvl.n_child_nodes = dense_n_p;
            for edge in &mut prev_lvl.edges {
                edge.1 = scratch.p_dense_map[edge.1 as usize];
            }
        }

        let g_lvl = right.levels[t].level_index;
        let phys_m = if ctx.reversed { n_markers - 1 - g_lvl } else { g_lvl };
        let n_al = ctx.markers.n_alleles(phys_m) as usize;
        (ctx.fill_marker_alleles)(phys_m, &mut scratch.allele_buf[..n_haps]);

        scratch.orig_child.clear();
        scratch.orig_child.resize(orig_n_p * n_al, u32::MAX);
        for &(p, c, sym, _) in &right.levels[t].edges {
            scratch.orig_child[p as usize * n_al + sym as usize] = c;
        }

        let n_slots = dense_n_p * n_al;
        scratch.rout_child.clear();
        scratch.rout_child.resize(n_slots, u32::MAX);
        scratch.rout_weight.clear();
        scratch.rout_weight.resize(n_slots, 0.0);
        scratch.slot_conflict.clear();
        scratch.slot_conflict.resize(n_slots, 0);
        let mut level_conflict = false;
        for h in 0..n_haps {
            let sym = scratch.allele_buf[h] as usize;
            let c_orig = scratch.orig_child[scratch.orig_node[h] as usize * n_al + sym];
            debug_assert!(c_orig != u32::MAX);
            let dp = scratch.p_dense_map[scratch.routed_node[h] as usize] as usize;
            let slot = dp * n_al + sym;
            scratch.orig_node[h] = c_orig;
            scratch.hap_slot[h] = slot as u32;
            scratch.rout_weight[slot] += ctx.weights[h];
            let prev = scratch.rout_child[slot];
            if prev == u32::MAX {
                scratch.rout_child[slot] = c_orig;
            } else if prev != c_orig {
                scratch.slot_conflict[slot] = 1;
                level_conflict = true;
            }
        }
        if level_conflict {
            scratch.pairs_buf.clear();
            for h in 0..n_haps {
                let slot = scratch.hap_slot[h];
                if scratch.slot_conflict[slot as usize] != 0 {
                    scratch
                        .pairs_buf
                        .push((slot, scratch.orig_node[h], ctx.weights[h]));
                }
            }
            scratch.pairs_buf.sort_unstable_by_key(|&(slot, c, _)| (slot, c));
            let mut v_idx = 0usize;
            while v_idx < scratch.pairs_buf.len() {
                let slot = scratch.pairs_buf[v_idx].0;
                let mut best_c = scratch.pairs_buf[v_idx].1;
                let mut best_w = -1.0f32;
                let mut total_w = 0.0f32;
                while v_idx < scratch.pairs_buf.len() && scratch.pairs_buf[v_idx].0 == slot {
                    let c = scratch.pairs_buf[v_idx].1;
                    let mut w_sum = 0.0f32;
                    while v_idx < scratch.pairs_buf.len()
                        && scratch.pairs_buf[v_idx].0 == slot
                        && scratch.pairs_buf[v_idx].1 == c
                    {
                        w_sum += scratch.pairs_buf[v_idx].2;
                        v_idx += 1;
                    }
                    total_w += w_sum;
                    if w_sum > best_w {
                        best_w = w_sum;
                        best_c = c;
                    }
                }
                scratch.rout_child[slot as usize] = best_c;
                scratch.rout_weight[slot as usize] = total_w;
            }
        }

        let mut diff_bits = 0u32;
        for h in 0..n_haps {
            let c_rout = scratch.rout_child[scratch.hap_slot[h] as usize];
            debug_assert!(c_rout != u32::MAX);
            scratch.routed_node[h] = c_rout;
            diff_bits |= c_rout ^ scratch.orig_node[h];
        }
        let all_converged = diff_bits == 0;

        let lvl = &mut right.levels[t];
        lvl.n_parent_nodes = dense_n_p;
        lvl.edges.clear();
        for dp in 0..dense_n_p {
            let base = dp * n_al;
            for sym in 0..n_al {
                let w = scratch.rout_weight[base + sym];
                if w > 0.0 {
                    lvl.edges
                        .push((dp as u32, scratch.rout_child[base + sym], sym as u16, w));
                }
            }
        }

        if t + 1 == n_right_lvls {
            let orig_n_c = right.levels[t].n_child_nodes;
            let dense_n_c =
                build_dense_map(&mut scratch.c_dense_map, &scratch.routed_node[..n_haps], orig_n_c);
            let last_lvl = &mut right.levels[t];
            last_lvl.n_child_nodes = dense_n_c;
            for edge in &mut last_lvl.edges {
                edge.1 = scratch.c_dense_map[edge.1 as usize];
            }
            let mut exit_changed = false;
            if !right.exit_hap_child.is_empty() {
                for (dst, &rc) in right
                    .exit_hap_child
                    .iter_mut()
                    .zip(scratch.routed_node[..n_haps].iter())
                {
                    let next_c = scratch.c_dense_map[rc as usize];
                    if *dst != next_c {
                        exit_changed = true;
                        *dst = next_c;
                    }
                }
            }
            return LeftRemap {
                new_n_child: left_new_n_child,
                edge_remap: left_edge_remap,
                exit_changed,
                levels_walked: (t + 1) as u64,
            };
        } else if all_converged {
            let next_n_p = right.levels[t + 1].n_parent_nodes;
            right.levels[t].n_child_nodes = next_n_p;
            return LeftRemap {
                new_n_child: left_new_n_child,
                edge_remap: left_edge_remap,
                exit_changed: false,
                levels_walked: (t + 1) as u64,
            };
        }
    }

    LeftRemap {
        new_n_child: left_new_n_child,
        edge_remap: left_edge_remap,
        exit_changed: false,
        levels_walked: 0,
    }
}

fn apply_left_remap(left_last: &mut RawDagLevel, remap: &LeftRemap) {
    left_last.n_child_nodes = remap.new_n_child;
    for edge in &mut left_last.edges {
        edge.1 = remap.edge_remap[edge.1 as usize];
    }
}

fn stitch_boundary_at<F>(
    chunks: &mut [ChunkDag],
    k: usize,
    ctx: &StitchCtx<'_, F>,
    scratch: &mut StitchScratch,
) -> (bool, u64)
where
    F: Fn(usize, &mut [u8]),
{
    let (left_slice, right_slice) = chunks.split_at_mut(k + 1);
    let left = &mut left_slice[k];
    let right = &mut right_slice[0];
    let left_last = left.levels.last_mut().unwrap();
    let remap = stitch_right_chunk(
        &left.exit_hap_child,
        left_last.n_child_nodes,
        right,
        ctx,
        scratch,
    );
    apply_left_remap(left_last, &remap);
    (remap.exit_changed, remap.levels_walked)
}

fn stitch_chunk_boundaries<F>(
    chunk_dags: &mut [ChunkDag],
    markers: &MarkerTable,
    n_haps: usize,
    weights: &[f32],
    reversed: bool,
    fill_marker_alleles: &F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let n_chunks = chunk_dags.len();
    if n_chunks <= 1 || n_haps == 0 {
        return;
    }
    let _prof_stitch = crate::core::profiler::guard_gl_dag_stitch();
    let ctx = StitchCtx {
        markers,
        n_haps,
        weights,
        reversed,
        fill_marker_alleles,
    };

    let n_bounds = n_chunks - 1;
    let orig_exits: Vec<(Vec<u32>, usize)> = chunk_dags[..n_bounds]
        .iter()
        .map(|c| {
            (
                c.exit_hap_child.clone(),
                c.levels.last().unwrap().n_child_nodes,
            )
        })
        .collect();

    let remaps: Vec<LeftRemap> = if n_bounds > 1 && rayon::current_num_threads() > 1 {
        chunk_dags[1..]
            .par_iter_mut()
            .zip(orig_exits.par_iter())
            .with_max_len(1)
            .map_init(
                || StitchScratch::with_haps(n_haps),
                |scratch, (right, (left_exit, left_n_c))| {
                    stitch_right_chunk(left_exit, *left_n_c, right, &ctx, scratch)
                },
            )
            .collect()
    } else {
        let mut scratch = StitchScratch::with_haps(n_haps);
        chunk_dags[1..]
            .iter_mut()
            .zip(orig_exits.iter())
            .map(|(right, (left_exit, left_n_c))| {
                stitch_right_chunk(left_exit, *left_n_c, right, &ctx, &mut scratch)
            })
            .collect()
    };

    let mut needs_repair = vec![false; n_bounds];
    for (k, r) in remaps.iter().enumerate() {
        if r.exit_changed && k + 1 < n_bounds {
            needs_repair[k + 1] = true;
        }
    }

    if n_bounds > 16 && rayon::current_num_threads() > 1 {
        chunk_dags[..n_bounds]
            .par_iter_mut()
            .zip(remaps.par_iter())
            .zip(needs_repair.par_iter())
            .for_each(|((chunk, remap), &skip)| {
                if !skip {
                    apply_left_remap(chunk.levels.last_mut().unwrap(), remap);
                }
            });
    } else {
        for ((chunk, remap), &skip) in chunk_dags[..n_bounds]
            .iter_mut()
            .zip(remaps.iter())
            .zip(needs_repair.iter())
        {
            if !skip {
                apply_left_remap(chunk.levels.last_mut().unwrap(), remap);
            }
        }
    }

    let mut cascades = 0u64;
    let mut total_lvls: u64 = remaps.iter().map(|r| r.levels_walked).sum();
    let mut frontier: Vec<usize> = Vec::new();
    loop {
        frontier.clear();
        for j in 0..n_bounds {
            if needs_repair[j] && (j == 0 || !needs_repair[j - 1]) {
                frontier.push(j);
            }
        }
        if frontier.is_empty() {
            break;
        }
        cascades += frontier.len() as u64;
        if frontier.len() > 1 && rayon::current_num_threads() > 1 {
            let mut pairs: Vec<(usize, &mut [ChunkDag])> = Vec::with_capacity(frontier.len());
            let mut rest: &mut [ChunkDag] = chunk_dags;
            let mut base = 0usize;
            for &j in &frontier {
                let skip = j - base;
                let (_, after_skip) = rest.split_at_mut(skip);
                let (pair, tail) = after_skip.split_at_mut(2);
                pairs.push((j, pair));
                rest = tail;
                base = j + 2;
            }
            let outcomes: Vec<(usize, bool, u64)> = pairs
                .into_par_iter()
                .with_max_len(1)
                .map_init(
                    || StitchScratch::with_haps(n_haps),
                    |scratch, (j, pair)| {
                        let (changed, lvls) = stitch_boundary_at(pair, 0, &ctx, scratch);
                        (j, changed, lvls)
                    },
                )
                .collect();
            for (j, changed, lvls) in outcomes {
                needs_repair[j] = false;
                total_lvls += lvls;
                if changed && j + 1 < n_bounds {
                    needs_repair[j + 1] = true;
                }
            }
        } else {
            let mut scratch = StitchScratch::with_haps(n_haps);
            for &j in &frontier {
                let (changed, lvls) = stitch_boundary_at(chunk_dags, j, &ctx, &mut scratch);
                needs_repair[j] = false;
                total_lvls += lvls;
                if changed && j + 1 < n_bounds {
                    needs_repair[j + 1] = true;
                }
            }
        }
    }
    crate::core::profiler::add_gl_dag_stitch_stats(total_lvls, cascades);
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
    // levels[0] = prevLevel, levels[1] = currentLevel
    let levels = window.make_contiguous();
    levels[0].ensure_in_links();
    let mut min = get_pairwise_scores(levels, scale, n_unmerged_at_leaf, scratch);

    while min.is_mergeable {
        let mut retained = min.node_a;
        let mut removed = min.node_b;
        if !levels[1].has_sibling(&levels[0], retained) {
            if levels[1].has_sibling(&levels[0], removed) {
                std::mem::swap(&mut retained, &mut removed);
            }
        } else if levels[1].has_sibling(&levels[0], removed)
            && scratch.node_counts[min.node_a] < scratch.node_counts[min.node_b]
        {
            std::mem::swap(&mut retained, &mut removed);
        }

        levels[0].merge_child_nodes(retained, removed);
        merge_parent_nodes_subtrees(levels, retained, removed, &mut scratch.merge_stack);
        let new_cnt = levels[1].node_count(retained);
        scratch.node_counts[retained] = new_cnt;
        let new_inv_f64 = 1.0 / (new_cnt as f64);
        scratch.inv_counts_f64[retained] = new_inv_f64;
        scratch.inv_counts_f32[retained] = new_inv_f64 as f32;

        let node_counts = &scratch.node_counts;
        let inv_f64 = &scratch.inv_counts_f64;
        let inv_f32 = &scratch.inv_counts_f32;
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
                    inv_f64[s.node_a],
                    inv_f64[s.node_b],
                    inv_f32[s.node_a],
                    inv_f32[s.node_b],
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

fn merge_parent_nodes_subtrees(
    levels: &mut [MergeableDagLevel],
    retained_root: usize,
    removed_root: usize,
    stack: &mut Vec<(u32, u32, u32)>,
) {
    stack.clear();
    let n_levels = levels.len();
    let mut level_pos = 1usize;
    let mut retained_node = retained_root;
    let mut removed_node = removed_root;

    loop {
        if level_pos < n_levels {
            let lvl = &mut levels[level_pos];
            let n_al = lvl.n_alleles;
            let is_leaf = level_pos + 1 >= n_levels;

            if n_al == 2 {
                let ret_base = retained_node << 1;
                let rem_base = removed_node << 1;
                let mut next: Option<(usize, usize)> = None;
                let rem0 = lvl.out_slots[rem_base];
                if rem0.child >= 0 {
                    let ret0 = lvl.out_slots[ret_base];
                    if ret0.child < 0 {
                        lvl.out_slots[ret_base] = rem0;
                        lvl.out_slots[rem_base] = OutSlot::EMPTY;
                    } else {
                        let rc = ret0.child as usize;
                        let dc = rem0.child as usize;
                        lvl.out_slots[ret_base].count = ret0.count + rem0.count;
                        lvl.out_slots[rem_base] = OutSlot::EMPTY;
                        if is_leaf {
                            if rc != dc {
                                lvl.merge_haplotypes(rc, dc);
                            }
                        } else {
                            next = Some((rc, dc));
                        }
                    }
                }
                let rem1 = lvl.out_slots[rem_base + 1];
                if rem1.child >= 0 {
                    let ret1 = lvl.out_slots[ret_base + 1];
                    if ret1.child < 0 {
                        lvl.out_slots[ret_base + 1] = rem1;
                        lvl.out_slots[rem_base + 1] = OutSlot::EMPTY;
                    } else {
                        let rc = ret1.child as usize;
                        let dc = rem1.child as usize;
                        lvl.out_slots[ret_base + 1].count = ret1.count + rem1.count;
                        lvl.out_slots[rem_base + 1] = OutSlot::EMPTY;
                        if is_leaf {
                            if rc != dc {
                                lvl.merge_haplotypes(rc, dc);
                            }
                        } else if let Some((rc0, dc0)) = next {
                            stack.push(((level_pos + 1) as u32, rc as u32, dc as u32));
                            next = Some((rc0, dc0));
                        } else {
                            next = Some((rc, dc));
                        }
                    }
                }
                if let Some((rc, dc)) = next {
                    level_pos += 1;
                    retained_node = rc;
                    removed_node = dc;
                    continue;
                }
            } else {
                let ret_base = retained_node * n_al;
                let rem_base = removed_node * n_al;
                let push_base = stack.len();
                for allele in 0..n_al {
                    let rem_slot = lvl.out_slots[rem_base + allele];
                    if rem_slot.child < 0 {
                        continue;
                    }
                    let ret_slot = lvl.out_slots[ret_base + allele];
                    if ret_slot.child < 0 {
                        lvl.out_slots[ret_base + allele] = rem_slot;
                        lvl.out_slots[rem_base + allele] = OutSlot::EMPTY;
                    } else {
                        let rc = ret_slot.child as usize;
                        let dc = rem_slot.child as usize;
                        lvl.out_slots[ret_base + allele].count = ret_slot.count + rem_slot.count;
                        lvl.out_slots[rem_base + allele] = OutSlot::EMPTY;
                        if is_leaf {
                            if rc != dc {
                                lvl.merge_haplotypes(rc, dc);
                            }
                        } else {
                            stack.push(((level_pos + 1) as u32, rc as u32, dc as u32));
                        }
                    }
                }
                if stack.len() > push_base {
                    stack[push_base..].reverse();
                }
            }
        }

        let Some((next_lp, next_ret, next_rem)) = stack.pop() else {
            break;
        };
        level_pos = next_lp as usize;
        retained_node = next_ret as usize;
        removed_node = next_rem as usize;
    }
}

fn get_pairwise_scores(
    levels: &[MergeableDagLevel],
    scale: f32,
    n_unmerged_at_leaf: &mut f32,
    scratch: &mut DagMergeScratch,
) -> Score {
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
    scratch.inv_counts_f64.clear();
    scratch.inv_counts_f64.resize(levels[1].n_parent_slots, 0.0);
    scratch.inv_counts_f32.clear();
    scratch.inv_counts_f32.resize(levels[1].n_parent_slots, 0.0);
    for &p in parents.iter() {
        let cnt = levels[1].node_count(p);
        scratch.node_counts[p] = cnt;
        let inv64 = 1.0 / (cnt as f64);
        scratch.inv_counts_f64[p] = inv64;
        scratch.inv_counts_f32[p] = inv64 as f32;
    }

    scratch.scores.clear();
    let mut min_score = Score::MAX;
    let node_counts = &scratch.node_counts;
    let inv_f64 = &scratch.inv_counts_f64;
    let inv_f32 = &scratch.inv_counts_f32;
    for j in 0..n_with_sibs {
        let na = parents[j];
        let cnt_a = node_counts[na];
        let inv_a_f64 = inv_f64[na];
        let inv_a_f32 = inv_f32[na];
        for &nb in &parents[(j + 1)..] {
            let (s_opt, d) = score_pair(
                levels,
                1,
                na,
                nb,
                cnt_a,
                node_counts[nb],
                inv_a_f64,
                inv_f64[nb],
                inv_a_f32,
                inv_f32[nb],
                scale,
            );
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn score_pair(
    levels: &[MergeableDagLevel],
    level_pos: usize,
    node_a: usize,
    node_b: usize,
    cnt_a: f32,
    cnt_b: f32,
    inv_a_f64: f64,
    inv_b_f64: f64,
    inv_a: f32,
    inv_b: f32,
    scale: f32,
) -> (Option<Score>, f32) {
    let threshold = ((scale as f64) * (inv_a_f64 + inv_b_f64).sqrt()) as f32;
    let mut unmerged = 0.0f32;
    let max_diff = similar(
        levels,
        level_pos,
        node_a,
        node_b,
        cnt_a,
        cnt_b,
        inv_a,
        inv_b,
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
    mut level_pos: usize,
    mut na_usize: usize,
    mut nb_usize: usize,
    mut node_cnt_a: f32,
    mut node_cnt_b: f32,
    inv_a: f32,
    inv_b: f32,
    mut max_diff: f32,
    threshold: f32,
    n_unmerged_at_leaf: &mut f32,
) -> f32 {
    'outer: loop {
        let prop_a = node_cnt_a * inv_a;
        let prop_b = node_cnt_b * inv_b;
        let diff = (prop_a - prop_b).abs();
        if diff >= threshold {
            return diff;
        } else if prop_a <= max_diff && prop_b <= max_diff {
            return max_diff;
        } else if diff > max_diff {
            max_diff = diff;
        }

        if level_pos >= levels.len() {
            *n_unmerged_at_leaf += node_cnt_a + node_cnt_b;
            return max_diff;
        }

        let lvl = &levels[level_pos];
        let n_al = lvl.n_alleles;
        let slots = &lvl.out_slots;

        if n_al == 2 {
            let a_base = na_usize << 1;
            let b_base = nb_usize << 1;
            let row_a = &slots[a_base..a_base + 2];
            let row_b = &slots[b_base..b_base + 2];
            let a0 = row_a[0];
            let b0 = row_b[0];
            let a1 = row_a[1];
            let b1 = row_b[1];
            if a0.child < 0 {
                if b0.child >= 0 {
                    let prop_b_leaf = b0.count * inv_b;
                    if prop_b_leaf >= threshold {
                        return prop_b_leaf;
                    }
                    if prop_b_leaf > max_diff {
                        max_diff = prop_b_leaf;
                    }
                }
            } else if b0.child < 0 {
                let prop_a_leaf = a0.count * inv_a;
                if prop_a_leaf >= threshold {
                    return prop_a_leaf;
                }
                if prop_a_leaf > max_diff {
                    max_diff = prop_a_leaf;
                }
            } else if a1.child < 0 && b1.child < 0 {
                level_pos += 1;
                na_usize = a0.child as usize;
                nb_usize = b0.child as usize;
                node_cnt_a = a0.count;
                node_cnt_b = b0.count;
                continue 'outer;
            } else {
                let d0 = (a0.count * inv_a - b0.count * inv_b).abs();
                if d0 >= threshold {
                    return d0;
                }
                let d1 = (a1.count * inv_a - b1.count * inv_b).abs();
                if d1 >= threshold {
                    return d1;
                }
                let child_max_diff = similar(
                    levels,
                    level_pos + 1,
                    a0.child as usize,
                    b0.child as usize,
                    a0.count,
                    b0.count,
                    inv_a,
                    inv_b,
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

            if a1.child < 0 {
                if b1.child >= 0 {
                    let prop_b_leaf = b1.count * inv_b;
                    if prop_b_leaf >= threshold {
                        return prop_b_leaf;
                    }
                    if prop_b_leaf > max_diff {
                        max_diff = prop_b_leaf;
                    }
                }
                return max_diff;
            } else if b1.child < 0 {
                let prop_a_leaf = a1.count * inv_a;
                if prop_a_leaf >= threshold {
                    return prop_a_leaf;
                }
                if prop_a_leaf > max_diff {
                    max_diff = prop_a_leaf;
                }
                return max_diff;
            } else {
                level_pos += 1;
                na_usize = a1.child as usize;
                nb_usize = b1.child as usize;
                node_cnt_a = a1.count;
                node_cnt_b = b1.count;
                continue 'outer;
            }
        }

        let row_a = &slots[na_usize * n_al..(na_usize + 1) * n_al];
        let row_b = &slots[nb_usize * n_al..(nb_usize + 1) * n_al];

        let mut last_active = 0usize;
        for j in (0..n_al).rev() {
            if row_a[j].child >= 0 || row_b[j].child >= 0 {
                last_active = j;
                break;
            }
        }

        for j in 0..=last_active {
            let sa = row_a[j];
            let sb = row_b[j];
            if sa.child < 0 {
                if sb.child >= 0 {
                    let prop_b_leaf = sb.count * inv_b;
                    if prop_b_leaf >= threshold {
                        return prop_b_leaf;
                    }
                    if prop_b_leaf > max_diff {
                        max_diff = prop_b_leaf;
                    }
                }
                continue;
            }
            if sb.child < 0 {
                let prop_a_leaf = sa.count * inv_a;
                if prop_a_leaf >= threshold {
                    return prop_a_leaf;
                }
                if prop_a_leaf > max_diff {
                    max_diff = prop_a_leaf;
                }
                continue;
            }
            if j == last_active {
                level_pos += 1;
                na_usize = sa.child as usize;
                nb_usize = sb.child as usize;
                node_cnt_a = sa.count;
                node_cnt_b = sb.count;
                continue 'outer;
            }
            let child_max_diff = similar(
                levels,
                level_pos + 1,
                sa.child as usize,
                sb.child as usize,
                sa.count,
                sb.count,
                inv_a,
                inv_b,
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
        return max_diff;
    }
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
    packed_out_edges: Vec<PackedOutEdge>,
    child_in_csr_offsets: Vec<u32>,
    child_in_csr_edges: Vec<u32>,
    pos_array: Vec<f64>,
    n_nodes: usize,
    max_nodes: usize,
    max_edges: usize,
    // Reusable scratch buffers for level construction & node ranking
    rank_buf: Vec<i32>,
    child_rank_buf: Vec<i32>,
    p_cursor: Vec<u32>,
    c_cursor: Vec<u32>,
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
            packed_out_edges: Vec::new(),
            child_in_csr_offsets: Vec::new(),
            child_in_csr_edges: Vec::new(),
            pos_array: Vec::with_capacity(n_markers),
            n_nodes: 1, // root node
            max_nodes: 0,
            max_edges: 0,
            rank_buf: Vec::new(),
            child_rank_buf: Vec::new(),
            p_cursor: Vec::new(),
            c_cursor: Vec::new(),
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
        let child_csr_offset = self.child_in_csr_offsets.len() as u32;
        let start_e = self.edge_parent_node.len();

        self.edge_parent_node.reserve(n_edges);
        self.edge_child_node.reserve(n_edges);
        self.edge_symbol.reserve(n_edges);
        self.level_edge_weight.clear();
        self.level_edge_weight.reserve(n_edges);

        // Parent weights & outgoing/incoming CSR counts
        self.level_parent_weight.clear();
        self.level_parent_weight.resize(n_parent_nodes, 0.0);
        self.p_cursor.clear();
        self.p_cursor.resize(n_parent_nodes, 0);
        self.c_cursor.clear();
        self.c_cursor.resize(n_child_nodes, 0);

        for &(p, c, sym, w) in &raw.edges {
            self.edge_parent_node.push(p);
            self.edge_child_node.push(c);
            self.edge_symbol.push(sym);
            self.level_edge_weight.push(w);
            let pu = p as usize;
            self.level_parent_weight[pu] += w;
            self.p_cursor[pu] += 1;
            self.c_cursor[c as usize] += 1;
        }

        let total_weight: f32 = self.level_parent_weight.iter().sum();

        self.parent_prob.reserve(n_parent_nodes);
        self.inv_parent_prob.reserve(n_parent_nodes);
        for &pw in &self.level_parent_weight {
            let pp = pw / total_weight;
            self.parent_prob.push(pp);
            self.inv_parent_prob.push(if pp > 0.0 { 1.0 / pp } else { 0.0 });
        }

        // Build global offsets into parent_csr_edges / packed_out_edges
        let mut p_acc = edge_offset;
        self.parent_csr_offsets.push(p_acc);
        for p in 0..n_parent_nodes {
            let cnt = self.p_cursor[p];
            self.p_cursor[p] = p_acc;
            p_acc += cnt;
            self.parent_csr_offsets.push(p_acc);
        }

        // Build global offsets into child_in_csr_edges
        let mut c_acc = edge_offset;
        self.child_in_csr_offsets.push(c_acc);
        for c in 0..n_child_nodes {
            let cnt = self.c_cursor[c];
            self.c_cursor[c] = c_acc;
            c_acc += cnt;
            self.child_in_csr_offsets.push(c_acc);
        }

        let csr_start = self.parent_csr_edges.len();
        self.parent_csr_edges.resize(csr_start + n_edges, 0);
        self.packed_out_edges.resize(
            csr_start + n_edges,
            PackedOutEdge {
                edge: 0,
                child: 0,
                sym: 0,
                _pad: 0,
                cond_prob: 0.0,
            },
        );
        self.child_in_csr_edges.resize(csr_start + n_edges, 0);
        self.cond_edge_prob.reserve(n_edges);
        self.edge_prob.reserve(n_edges);

        let mut mean_score = 0.0f32;
        for e in 0..n_edges {
            let p = self.edge_parent_node[start_e + e] as usize;
            let c = self.edge_child_node[start_e + e];
            let sym = self.edge_symbol[start_e + e];
            let w = self.level_edge_weight[e];
            let cond = w / self.level_parent_weight[p];
            let ep = w / total_weight;
            self.cond_edge_prob.push(cond);
            self.edge_prob.push(ep);
            mean_score += ep * cond;

            let p_slot = self.p_cursor[p] as usize;
            self.parent_csr_edges[p_slot] = e as u32;
            self.packed_out_edges[p_slot] = PackedOutEdge {
                edge: e as u32,
                child: c,
                sym,
                _pad: 0,
                cond_prob: cond,
            };
            self.p_cursor[p] += 1;

            let cu = c as usize;
            let c_slot = self.c_cursor[cu] as usize;
            self.child_in_csr_edges[c_slot] = e as u32;
            self.c_cursor[cu] += 1;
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
            child_csr_offset,
            n_child_nodes: n_child_nodes as u32,
        });

        Ok(())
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
            packed_out_edges: self.packed_out_edges,
            child_in_csr_offsets: self.child_in_csr_offsets,
            child_in_csr_edges: self.child_in_csr_edges,
            pos_array: self.pos_array,
            n_nodes: self.n_nodes,
            n_edges,
            max_nodes: self.max_nodes,
            max_edges: self.max_edges,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_merged_chunks_par(
        chunks: &[ArenaDagBuilder],
        lvl_offs: &[usize],
        edge_offs: &[usize],
        parent_offs: &[usize],
        csr_offs: &[usize],
        child_csr_offs: &[usize],
        levels: &mut [LevelMeta],
        edge_parent_node: &mut [u32],
        edge_child_node: &mut [u32],
        edge_symbol: &mut [u16],
        edge_prob: &mut [f32],
        cond_edge_prob: &mut [f32],
        parent_prob: &mut [f32],
        inv_parent_prob: &mut [f32],
        parent_csr_offsets: &mut [u32],
        parent_csr_edges: &mut [u32],
        packed_out_edges: &mut [PackedOutEdge],
        child_in_csr_offsets: &mut [u32],
        child_in_csr_edges: &mut [u32],
        pos_array: &mut [f64],
    ) {
        let base_e = edge_offs[0];
        let total_e = edge_offs[chunks.len()] - base_e;
        if chunks.len() <= 1 || total_e < 16_384 {
            let base_l = lvl_offs[0];
            let base_p = parent_offs[0];
            let base_c = csr_offs[0];
            let base_ci = child_csr_offs[0];
            for (i, chunk) in chunks.iter().enumerate() {
                let l0 = lvl_offs[i] - base_l;
                let l1 = lvl_offs[i + 1] - base_l;
                let e0 = edge_offs[i] - base_e;
                let e1 = edge_offs[i + 1] - base_e;
                let p0 = parent_offs[i] - base_p;
                let p1 = parent_offs[i + 1] - base_p;
                let c0 = csr_offs[i] - base_c;
                let c1 = csr_offs[i + 1] - base_c;
                let ci0 = child_csr_offs[i] - base_ci;
                let ci1 = child_csr_offs[i + 1] - base_ci;

                let edge_base = edge_offs[i] as u32;
                let parent_base = parent_offs[i] as u32;
                let csr_off_base = csr_offs[i] as u32;
                let child_csr_off_base = child_csr_offs[i] as u32;

                for (dst, &meta) in levels[l0..l1].iter_mut().zip(chunk.levels.iter()) {
                    let mut m = meta;
                    m.edge_offset += edge_base;
                    m.parent_offset += parent_base;
                    m.parent_csr_offset += csr_off_base;
                    m.child_csr_offset += child_csr_off_base;
                    *dst = m;
                }
                for (dst, &off) in parent_csr_offsets[c0..c1]
                    .iter_mut()
                    .zip(chunk.parent_csr_offsets.iter())
                {
                    *dst = off + edge_base;
                }
                for (dst, &off) in child_in_csr_offsets[ci0..ci1]
                    .iter_mut()
                    .zip(chunk.child_in_csr_offsets.iter())
                {
                    *dst = off + edge_base;
                }
                edge_parent_node[e0..e1].copy_from_slice(&chunk.edge_parent_node);
                edge_child_node[e0..e1].copy_from_slice(&chunk.edge_child_node);
                edge_symbol[e0..e1].copy_from_slice(&chunk.edge_symbol);
                edge_prob[e0..e1].copy_from_slice(&chunk.edge_prob);
                cond_edge_prob[e0..e1].copy_from_slice(&chunk.cond_edge_prob);
                parent_prob[p0..p1].copy_from_slice(&chunk.parent_prob);
                inv_parent_prob[p0..p1].copy_from_slice(&chunk.inv_parent_prob);
                parent_csr_edges[e0..e1].copy_from_slice(&chunk.parent_csr_edges);
                packed_out_edges[e0..e1].copy_from_slice(&chunk.packed_out_edges);
                child_in_csr_edges[e0..e1].copy_from_slice(&chunk.child_in_csr_edges);
                pos_array[l0..l1].copy_from_slice(&chunk.pos_array);
            }
            return;
        }

        let mid = chunks.len() / 2;
        let l_split = lvl_offs[mid] - lvl_offs[0];
        let e_split = edge_offs[mid] - edge_offs[0];
        let p_split = parent_offs[mid] - parent_offs[0];
        let c_split = csr_offs[mid] - csr_offs[0];
        let ci_split = child_csr_offs[mid] - child_csr_offs[0];

        let (lvl_l, lvl_r) = levels.split_at_mut(l_split);
        let (epn_l, epn_r) = edge_parent_node.split_at_mut(e_split);
        let (ecn_l, ecn_r) = edge_child_node.split_at_mut(e_split);
        let (esym_l, esym_r) = edge_symbol.split_at_mut(e_split);
        let (eprob_l, eprob_r) = edge_prob.split_at_mut(e_split);
        let (ceprob_l, ceprob_r) = cond_edge_prob.split_at_mut(e_split);
        let (pprob_l, pprob_r) = parent_prob.split_at_mut(p_split);
        let (ipprob_l, ipprob_r) = inv_parent_prob.split_at_mut(p_split);
        let (pcsroff_l, pcsroff_r) = parent_csr_offsets.split_at_mut(c_split);
        let (pcsred_l, pcsred_r) = parent_csr_edges.split_at_mut(e_split);
        let (poe_l, poe_r) = packed_out_edges.split_at_mut(e_split);
        let (cicsroff_l, cicsroff_r) = child_in_csr_offsets.split_at_mut(ci_split);
        let (cicsred_l, cicsred_r) = child_in_csr_edges.split_at_mut(e_split);
        let (pos_l, pos_r) = pos_array.split_at_mut(l_split);

        rayon::join(
            || {
                Self::fill_merged_chunks_par(
                    &chunks[..mid],
                    &lvl_offs[..=mid],
                    &edge_offs[..=mid],
                    &parent_offs[..=mid],
                    &csr_offs[..=mid],
                    &child_csr_offs[..=mid],
                    lvl_l,
                    epn_l,
                    ecn_l,
                    esym_l,
                    eprob_l,
                    ceprob_l,
                    pprob_l,
                    ipprob_l,
                    pcsroff_l,
                    pcsred_l,
                    poe_l,
                    cicsroff_l,
                    cicsred_l,
                    pos_l,
                );
            },
            || {
                Self::fill_merged_chunks_par(
                    &chunks[mid..],
                    &lvl_offs[mid..],
                    &edge_offs[mid..],
                    &parent_offs[mid..],
                    &csr_offs[mid..],
                    &child_csr_offs[mid..],
                    lvl_r,
                    epn_r,
                    ecn_r,
                    esym_r,
                    eprob_r,
                    ceprob_r,
                    pprob_r,
                    ipprob_r,
                    pcsroff_r,
                    pcsred_r,
                    poe_r,
                    cicsroff_r,
                    cicsred_r,
                    pos_r,
                );
            },
        );
    }

    fn merge_chunks(
        markers: Arc<MarkerTable>,
        reversed: bool,
        chunks: Vec<ArenaDagBuilder>,
    ) -> Result<ImmutableDag> {
        let mut lvl_offs = Vec::with_capacity(chunks.len() + 1);
        let mut edge_offs = Vec::with_capacity(chunks.len() + 1);
        let mut parent_offs = Vec::with_capacity(chunks.len() + 1);
        let mut csr_offs = Vec::with_capacity(chunks.len() + 1);
        let mut child_csr_offs = Vec::with_capacity(chunks.len() + 1);
        lvl_offs.push(0usize);
        edge_offs.push(0usize);
        parent_offs.push(0usize);
        csr_offs.push(0usize);
        child_csr_offs.push(0usize);

        let mut prev_last_child: Option<u32> = None;
        let mut n_nodes = 1usize;
        let mut max_nodes = 0usize;
        let mut max_edges = 0usize;

        for chunk in &chunks {
            if let Some(prev_c) = prev_last_child
                && let Some(first) = chunk.levels.first()
                && prev_c != first.n_parent_nodes
            {
                bail!(
                    "inconsistent DAG chunk boundary: prev n_child_nodes={} != next n_parent_nodes={}",
                    prev_c,
                    first.n_parent_nodes
                );
            }
            if let Some(last) = chunk.levels.last() {
                prev_last_child = Some(last.n_child_nodes);
            }
            lvl_offs.push(lvl_offs.last().unwrap() + chunk.levels.len());
            edge_offs.push(edge_offs.last().unwrap() + chunk.edge_parent_node.len());
            parent_offs.push(parent_offs.last().unwrap() + chunk.parent_prob.len());
            csr_offs.push(csr_offs.last().unwrap() + chunk.parent_csr_offsets.len());
            child_csr_offs.push(child_csr_offs.last().unwrap() + chunk.child_in_csr_offsets.len());
            n_nodes += chunk.n_nodes - 1;
            max_nodes = max_nodes.max(chunk.max_nodes);
            max_edges = max_edges.max(chunk.max_edges);
        }

        let total_levels = *lvl_offs.last().unwrap();
        let total_edges = *edge_offs.last().unwrap();
        let total_parents = *parent_offs.last().unwrap();
        let total_csr_offsets = *csr_offs.last().unwrap();
        let total_child_csr_offsets = *child_csr_offs.last().unwrap();

        let (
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
            packed_out_edges,
            child_in_csr_offsets,
            child_in_csr_edges,
            mut pos_array,
        ) = if total_edges >= 65_536 && rayon::current_num_threads() > 1 {
            let zero_meta = LevelMeta {
                edge_offset: 0,
                n_edges: 0,
                parent_offset: 0,
                n_parent_nodes: 0,
                parent_csr_offset: 0,
                child_csr_offset: 0,
                n_child_nodes: 0,
            };
            let zero_packed = PackedOutEdge {
                edge: 0,
                child: 0,
                sym: 0,
                _pad: 0,
                cond_prob: 0.0,
            };
            let mut levels = vec![zero_meta; total_levels];
            let mut edge_parent_node = vec![0u32; total_edges];
            let mut edge_child_node = vec![0u32; total_edges];
            let mut edge_symbol = vec![0u16; total_edges];
            let mut edge_prob = vec![0.0f32; total_edges];
            let mut cond_edge_prob = vec![0.0f32; total_edges];
            let mut parent_prob = vec![0.0f32; total_parents];
            let mut inv_parent_prob = vec![0.0f32; total_parents];
            let mut parent_csr_offsets = vec![0u32; total_csr_offsets];
            let mut parent_csr_edges = vec![0u32; total_edges];
            let mut packed_out_edges = vec![zero_packed; total_edges];
            let mut child_in_csr_offsets = vec![0u32; total_child_csr_offsets];
            let mut child_in_csr_edges = vec![0u32; total_edges];
            let mut pos_array = vec![0.0f64; total_levels];

            Self::fill_merged_chunks_par(
                &chunks,
                &lvl_offs,
                &edge_offs,
                &parent_offs,
                &csr_offs,
                &child_csr_offs,
                &mut levels,
                &mut edge_parent_node,
                &mut edge_child_node,
                &mut edge_symbol,
                &mut edge_prob,
                &mut cond_edge_prob,
                &mut parent_prob,
                &mut inv_parent_prob,
                &mut parent_csr_offsets,
                &mut parent_csr_edges,
                &mut packed_out_edges,
                &mut child_in_csr_offsets,
                &mut child_in_csr_edges,
                &mut pos_array,
            );
            (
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
                packed_out_edges,
                child_in_csr_offsets,
                child_in_csr_edges,
                pos_array,
            )
        } else {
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
            let mut packed_out_edges = Vec::with_capacity(total_edges);
            let mut child_in_csr_offsets = Vec::with_capacity(total_child_csr_offsets);
            let mut child_in_csr_edges = Vec::with_capacity(total_edges);
            let mut pos_array = Vec::with_capacity(total_levels);

            for chunk in chunks {
                let edge_base = edge_parent_node.len() as u32;
                let parent_base = parent_prob.len() as u32;
                let csr_off_base = parent_csr_offsets.len() as u32;
                let child_csr_off_base = child_in_csr_offsets.len() as u32;

                for mut meta in chunk.levels {
                    meta.edge_offset += edge_base;
                    meta.parent_offset += parent_base;
                    meta.parent_csr_offset += csr_off_base;
                    meta.child_csr_offset += child_csr_off_base;
                    levels.push(meta);
                }
                for off in chunk.parent_csr_offsets {
                    parent_csr_offsets.push(off + edge_base);
                }
                for off in chunk.child_in_csr_offsets {
                    child_in_csr_offsets.push(off + edge_base);
                }
                edge_parent_node.extend_from_slice(&chunk.edge_parent_node);
                edge_child_node.extend_from_slice(&chunk.edge_child_node);
                edge_symbol.extend_from_slice(&chunk.edge_symbol);
                edge_prob.extend_from_slice(&chunk.edge_prob);
                cond_edge_prob.extend_from_slice(&chunk.cond_edge_prob);
                parent_prob.extend_from_slice(&chunk.parent_prob);
                inv_parent_prob.extend_from_slice(&chunk.inv_parent_prob);
                parent_csr_edges.extend_from_slice(&chunk.parent_csr_edges);
                packed_out_edges.extend_from_slice(&chunk.packed_out_edges);
                child_in_csr_edges.extend_from_slice(&chunk.child_in_csr_edges);
                pos_array.extend_from_slice(&chunk.pos_array);
            }
            (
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
                packed_out_edges,
                child_in_csr_offsets,
                child_in_csr_edges,
                pos_array,
            )
        };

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
            packed_out_edges,
            child_in_csr_offsets,
            child_in_csr_edges,
            pos_array,
            n_nodes,
            n_edges,
            max_nodes,
            max_edges,
        })
    }
}
