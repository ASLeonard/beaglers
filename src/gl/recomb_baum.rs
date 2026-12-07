//! `RecombSingleNodes`, `RestrictedDag` (`IbsHapSegments`), `RecombSingleBaumLevel`,
//! and `RecombSingleBaum` with `lowmem` sqrt(M) checkpointing and
//! `100.0 * f32::MIN_POSITIVE` underflow guard, matching
//! `beagle4/sample/{RecombSingleNodes,RestrictedDag,RecombSingleBaumLevel,RecombSingleBaum}.java`
//! and `beagle4/ibd/IbsHapSegments.java`.

use crate::gl::consensus::HapPair;
use crate::gl::dag::{Dag, ImmutableDag};
use crate::gl::gl_view::GlView;
use crate::core::{BeagleRng, RefPanel, genotype_index};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

const INITIAL_LEVEL_CAPACITY: usize = 400;
const MIN_VALUE: f32 = 100.0 * f32::MIN_POSITIVE;
const LOAD_FACTOR: f32 = 0.75;
const END_FILTER: usize = 1;
const FLAT_NODE_LIMIT: usize = 512;
const EMPTY_IBS_FALLBACK_CAP: usize = 32;

/// Lookup table storing ordered DAG node pairs `(node1, node2)` along with marginal
/// `node1` sums, marginal `node2` sums, and total sum for $O(1)$ Li-Stephens
/// recombination transitions (`beagle4/sample/RecombSingleNodes.java`).
///
/// Uses a generation-stamped flat lookup table + compact active-pair list when
/// level `n_nodes <= 512`, and falls back to open-addressed double hashing otherwise.
#[derive(Debug, Clone)]
pub struct RecombSingleNodes {
    use_flat: bool,
    n_nodes: usize,
    stride: usize,
    cur_gen: u32,
    gen_stamp: Vec<u32>,
    flat_value: Vec<f32>,
    active_pairs: Vec<(u16, u16)>,
    size: usize,
    capacity: usize,
    rehash_threshold: usize,
    index: Vec<usize>,
    node1: Vec<u32>,
    node2: Vec<u32>,
    value: Vec<f32>,
    sum_node1_value: Vec<f32>,
    sum_node2_value: Vec<f32>,
    sum_value: f32,
}

impl RecombSingleNodes {
    pub fn new(n_nodes: usize) -> Self {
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
        let rehash_threshold = ((LOAD_FACTOR as f64) * (capacity as f64)) as usize;
        Self {
            use_flat,
            n_nodes,
            stride,
            cur_gen: 1,
            gen_stamp,
            flat_value,
            active_pairs: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            size: 0,
            capacity,
            rehash_threshold,
            index,
            node1,
            node2,
            value,
            sum_node1_value: vec![0.0; n_nodes],
            sum_node2_value: vec![0.0; n_nodes],
            sum_value: 0.0,
        }
    }

    fn ensure_hash_allocated(&mut self) {
        if self.capacity == 0 {
            let capacity = 1usize << 10;
            self.capacity = capacity;
            self.rehash_threshold = ((LOAD_FACTOR as f64) * (capacity as f64)) as usize;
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
        unreachable!("RecombSingleNodes hash table full")
    }

    fn rehash(&mut self) {
        let new_cap = self.capacity * 2;
        let old_index = std::mem::replace(&mut self.index, vec![0; new_cap]);
        let old_node1 = std::mem::replace(&mut self.node1, vec![0; new_cap]);
        let old_node2 = std::mem::replace(&mut self.node2, vec![0; new_cap]);
        let old_value = std::mem::replace(&mut self.value, vec![0.0; new_cap]);
        self.capacity = new_cap;
        self.rehash_threshold = ((LOAD_FACTOR as f64) * (new_cap as f64)) as usize;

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
        debug_assert!(node1 < self.n_nodes && node2 < self.n_nodes);
        self.sum_node1_value[node1] += value;
        self.sum_node2_value[node2] += value;
        self.sum_value += value;
        if self.use_flat {
            let idx = node1 * self.stride + node2;
            if self.gen_stamp[idx] != self.cur_gen {
                self.gen_stamp[idx] = self.cur_gen;
                self.flat_value[idx] = value;
                self.active_pairs.push((node1 as u16, node2 as u16));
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
    pub fn value(&self, node1: usize, node2: usize) -> f32 {
        if self.use_flat {
            if node1 >= self.n_nodes || node2 >= self.n_nodes {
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
    pub fn sum_node1_value(&self, node1: usize) -> f32 {
        self.sum_node1_value[node1]
    }

    #[inline]
    pub fn sum_node2_value(&self, node2: usize) -> f32 {
        self.sum_node2_value[node2]
    }

    #[inline]
    pub fn sum_value(&self) -> f32 {
        self.sum_value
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
    fn clear_current(&mut self) {
        if self.use_flat {
            if self.active_pairs.len() * 2 < self.n_nodes {
                for &(n1, n2) in &self.active_pairs {
                    self.sum_node1_value[n1 as usize] = 0.0;
                    self.sum_node2_value[n2 as usize] = 0.0;
                }
            } else {
                self.sum_node1_value[..self.n_nodes].fill(0.0);
                self.sum_node2_value[..self.n_nodes].fill(0.0);
            }
            self.active_pairs.clear();
        } else {
            for j in 0..self.size {
                let ind = self.index[j];
                self.value[ind] = 0.0;
                self.sum_node1_value[self.node1[ind] as usize] = 0.0;
                self.sum_node2_value[self.node2[ind] as usize] = 0.0;
            }
        }
        self.sum_value = 0.0;
        self.size = 0;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.clear_current();
        if self.use_flat {
            self.advance_gen();
        }
    }

    /// Clears all entries and switches between flat lookup (`n_nodes <= 512`) and hash mode
    /// while reusing allocations across levels and samples.
    #[inline]
    pub fn clear_for_level(&mut self, n_nodes: usize) {
        let n_nodes = n_nodes.max(1);
        self.clear_current();
        if self.sum_node1_value.len() < n_nodes {
            self.sum_node1_value.resize(n_nodes, 0.0);
            self.sum_node2_value.resize(n_nodes, 0.0);
        }
        self.n_nodes = n_nodes;
        if n_nodes <= FLAT_NODE_LIMIT {
            let needed = n_nodes * n_nodes;
            if self.gen_stamp.len() < needed {
                self.gen_stamp.resize(needed, 0);
                self.flat_value.resize(needed, 0.0);
            }
            self.use_flat = true;
            self.stride = n_nodes;
            self.advance_gen();
        } else {
            self.use_flat = false;
            self.ensure_hash_allocated();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HapSegment {
    start: usize,
    end: usize,
    hap: usize,
}

/// Static centered interval index for fast `intersect(marker)` queries.
struct CenteredIntervalIndex {
    nodes: Vec<IntervalNode>,
    min_start: usize,
    max_end: usize,
}

struct IntervalNode {
    center: usize,
    by_start: Vec<HapSegment>, // sorted by start ASC
    by_end: Vec<HapSegment>,   // sorted by end DESC
    left: i32,
    right: i32,
}

impl CenteredIntervalIndex {
    fn build(segments: &[HapSegment], min_start: usize, max_end: usize) -> Self {
        let mut nodes = Vec::new();
        if !segments.is_empty() && min_start <= max_end {
            let length = max_end - min_start + 1;
            let center = min_start + length / 2;
            nodes.push(IntervalNode {
                center,
                by_start: Vec::new(),
                by_end: Vec::new(),
                left: -1,
                right: -1,
            });
            for &seg in segments {
                Self::insert(&mut nodes, 0, min_start, max_end, seg);
            }
            for node in &mut nodes {
                node.by_start.sort_by_key(|s| (s.start, s.end, s.hap));
                node.by_end.sort_by_key(|a| std::cmp::Reverse(a.end));
            }
        }
        Self {
            nodes,
            min_start,
            max_end,
        }
    }

    fn insert(
        nodes: &mut Vec<IntervalNode>,
        node_idx: usize,
        lo: usize,
        hi: usize,
        seg: HapSegment,
    ) {
        let center = nodes[node_idx].center;
        if seg.end < center {
            let child_hi = center - 1;
            let mut left = nodes[node_idx].left;
            if left == -1 {
                let child_center = lo + (child_hi - lo).div_ceil(2);
                left = nodes.len() as i32;
                nodes[node_idx].left = left;
                nodes.push(IntervalNode {
                    center: child_center,
                    by_start: Vec::new(),
                    by_end: Vec::new(),
                    left: -1,
                    right: -1,
                });
            }
            Self::insert(nodes, left as usize, lo, child_hi, seg);
        } else if seg.start > center {
            let child_lo = center + 1;
            let mut right = nodes[node_idx].right;
            if right == -1 {
                let child_center = child_lo + (hi - child_lo).div_ceil(2);
                right = nodes.len() as i32;
                nodes[node_idx].right = right;
                nodes.push(IntervalNode {
                    center: child_center,
                    by_start: Vec::new(),
                    by_end: Vec::new(),
                    left: -1,
                    right: -1,
                });
            }
            Self::insert(nodes, right as usize, child_lo, hi, seg);
        } else {
            nodes[node_idx].by_start.push(seg);
            nodes[node_idx].by_end.push(seg);
        }
    }

    fn intersect_haps(&self, point: usize, out_haps: &mut Vec<usize>) {
        out_haps.clear();
        if self.nodes.is_empty() || point < self.min_start || point > self.max_end {
            return;
        }
        let mut idx = 0usize;
        loop {
            let node = &self.nodes[idx];
            if point <= node.center {
                for seg in &node.by_start {
                    if seg.start <= point {
                        out_haps.push(seg.hap);
                    } else {
                        break;
                    }
                }
                if point < node.center && node.left >= 0 {
                    idx = node.left as usize;
                    continue;
                }
            } else {
                for seg in &node.by_end {
                    if seg.end >= point {
                        out_haps.push(seg.hap);
                    } else {
                        break;
                    }
                }
                if node.right >= 0 {
                    idx = node.right as usize;
                    continue;
                }
            }
            break;
        }
    }
}

/// Per-window IBS equivalence classes (`beagle4/ibd/IbsHapSegments.java`).
struct IbsWindow {
    start: usize,
    end: usize,
    /// `group_of_hap[hap] = group_id` or `u32::MAX` for singleton.
    group_of_hap: Vec<u32>,
    /// CSR offsets into `group_members` (`len = n_groups + 1`).
    group_offsets: Vec<u32>,
    group_members: Vec<u32>,
    /// Lookup from haplotype slice hash -> group_id for target haplotypes not in `dag` (`--gl-ref-dag`).
    hash_to_groups: FxHashMap<u64, Vec<u32>>,
}

/// Restricted DAG storing IBS haplotype segments (`beagle4/sample/RestrictedDag.java`).
pub struct RestrictedDag {
    dag: ImmutableDag,
    n_markers: usize,
    n_dag_haps: usize,
    /// Haplotype-major alleles `[hap * n_markers + m]` for haplotypes in `dag`.
    hap_alleles: Vec<u8>,
    /// Marker-major DAG edge indices `[m * n_dag_haps + hap]`.
    hap_states: Vec<u32>,
    /// CSR offsets into `top_fallback_edges` (`len = n_markers + 1`).
    top_fallback_offsets: Vec<u32>,
    /// Top `<= 32` DAG edges per marker ordered ascending by edge index (selected by `edge_prob`).
    top_fallback_edges: Vec<u32>,
    pos: Vec<f64>,
    ibd_length: f64,
    ibd_extend: f64,
    windows: Vec<IbsWindow>,
}

impl RestrictedDag {
    /// Builds a `RestrictedDag` from an `ImmutableDag` and the exact haplotypes used
    /// to construct it (target consensus haplotypes followed by optional restricted `RefPanel`).
    pub fn new(
        dag: ImmutableDag,
        target_haps: &[HapPair],
        ref_panel: Option<&RefPanel>,
        reversed: bool,
        ibd_length: f64,
        ibd_extend: f64,
    ) -> Self {
        let n_markers = dag.n_levels();
        let n_targ_haps = 2 * target_haps.len();
        let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
        let n_dag_haps = n_targ_haps + n_ref_haps;

        let mut hap_alleles = vec![0u8; n_dag_haps * n_markers];
        for (i, hp) in target_haps.iter().enumerate() {
            let h1 = 2 * i;
            let h2 = h1 + 1;
            for m in 0..n_markers {
                let pm = if reversed { n_markers - 1 - m } else { m };
                hap_alleles[h1 * n_markers + m] = hp.allele1(pm);
                hap_alleles[h2 * n_markers + m] = hp.allele2(pm);
            }
        }
        if let Some(rp) = ref_panel {
            for h in 0..n_ref_haps {
                let off = (n_targ_haps + h) * n_markers;
                for m in 0..n_markers {
                    let pm = if reversed { n_markers - 1 - m } else { m };
                    hap_alleles[off + m] = rp.allele(pm, h);
                }
            }
        }

        Self::from_hap_alleles(dag, hap_alleles, n_dag_haps, ibd_length, ibd_extend, false)
    }

    /// Builds a `RestrictedDag` purely from `ref_panel` (`--gl-ref-dag` mode).
    pub fn from_ref_panel(
        dag: ImmutableDag,
        ref_panel: &RefPanel,
        reversed: bool,
        ibd_length: f64,
        ibd_extend: f64,
    ) -> Self {
        let n_markers = dag.n_levels();
        let n_dag_haps = ref_panel.n_haps();
        let mut hap_alleles = vec![0u8; n_dag_haps * n_markers];
        for h in 0..n_dag_haps {
            let off = h * n_markers;
            for m in 0..n_markers {
                let pm = if reversed { n_markers - 1 - m } else { m };
                hap_alleles[off + m] = ref_panel.allele(pm, h);
            }
        }
        Self::from_hap_alleles(dag, hap_alleles, n_dag_haps, ibd_length, ibd_extend, true)
    }

    fn from_hap_alleles(
        dag: ImmutableDag,
        hap_alleles: Vec<u8>,
        n_dag_haps: usize,
        ibd_length: f64,
        ibd_extend: f64,
        index_hashes: bool,
    ) -> Self {
        let n_markers = dag.n_levels();
        let mut pos = dag.pos_array();
        for p in &mut pos {
            *p *= 0.2;
        }

        let mut hap_states = vec![0u32; n_markers * n_dag_haps];
        for h in 0..n_dag_haps {
            let mut node = 0usize;
            let h_off = h * n_markers;
            for m in 0..n_markers {
                let sym = hap_alleles[h_off + m] as usize;
                let edge = dag
                    .out_edge_by_symbol(m, node, sym)
                    .expect("DAG haplotype allele missing from DAG");
                hap_states[m * n_dag_haps + h] = edge as u32;
                node = dag.child_node(m, edge);
            }
        }

        let mut top_fallback_offsets = Vec::with_capacity(n_markers + 1);
        let mut top_fallback_edges = Vec::new();
        let mut ranked_buf: Vec<(f32, u32)> = Vec::new();
        top_fallback_offsets.push(0);
        for m in 0..n_markers {
            let n_e = dag.n_edges_at(m);
            if n_e <= EMPTY_IBS_FALLBACK_CAP {
                for e in 0..n_e {
                    top_fallback_edges.push(e as u32);
                }
            } else {
                let ep_slice = dag.edge_prob_slice(m);
                ranked_buf.clear();
                ranked_buf.extend(ep_slice.iter().enumerate().map(|(e, &p)| (p, e as u32)));
                ranked_buf.select_nth_unstable_by(EMPTY_IBS_FALLBACK_CAP - 1, |a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                let start = top_fallback_edges.len();
                top_fallback_edges.extend(
                    ranked_buf[..EMPTY_IBS_FALLBACK_CAP]
                        .iter()
                        .map(|&(_, e)| e),
                );
                top_fallback_edges[start..].sort_unstable();
            }
            top_fallback_offsets.push(top_fallback_edges.len() as u32);
        }

        let window_starts = Self::compute_window_starts(&pos, ibd_length);
        let windows: Vec<IbsWindow> = (0..window_starts.len())
            .into_par_iter()
            .map(|w| {
                let start = window_starts[w];
                let end = if w + 1 < window_starts.len() {
                    window_starts[w + 1]
                } else {
                    n_markers
                };
                Self::build_ibs_window(&hap_alleles, n_markers, n_dag_haps, start, end, index_hashes)
            })
            .collect();

        Self {
            dag,
            n_markers,
            n_dag_haps,
            hap_alleles,
            hap_states,
            top_fallback_offsets,
            top_fallback_edges,
            pos,
            ibd_length,
            ibd_extend,
            windows,
        }
    }

    #[inline]
    pub fn dag(&self) -> &ImmutableDag {
        &self.dag
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.n_markers
    }

    #[inline]
    pub fn top_fallback_edges(&self, marker: usize) -> &[u32] {
        let s = self.top_fallback_offsets[marker] as usize;
        let e = self.top_fallback_offsets[marker + 1] as usize;
        &self.top_fallback_edges[s..e]
    }

    fn compute_window_starts(pos: &[f64], min_length: f64) -> Vec<usize> {
        if pos.is_empty() {
            return Vec::new();
        }
        let step = min_length / 2.0;
        let mut starts = Vec::with_capacity((pos.len() / 10).max(1));
        let mut index = 0usize;
        while index < pos.len() {
            starts.push(index);
            let target = pos[index] + step;
            let rel = pos[index..].partition_point(|&p| p < target);
            index += rel;
        }
        starts
    }

    #[inline]
    fn hash_slice(slice: &[u8]) -> u64 {
        let mut h: u64 = 17;
        for &b in slice {
            h = h.wrapping_mul(31).wrapping_add(b as u64);
        }
        h
    }

    fn build_ibs_window(
        hap_alleles: &[u8],
        n_markers: usize,
        n_dag_haps: usize,
        start: usize,
        end: usize,
        index_hashes: bool,
    ) -> IbsWindow {
        let mut buckets: FxHashMap<u64, Vec<Vec<u32>>> = FxHashMap::default();
        for h in 0..n_dag_haps {
            let slice = &hap_alleles[h * n_markers + start..h * n_markers + end];
            let hash = Self::hash_slice(slice);
            let classes = buckets.entry(hash).or_default();
            let mut placed = false;
            for cls in classes.iter_mut() {
                let rep = cls[0] as usize;
                let rep_slice = &hap_alleles[rep * n_markers + start..rep * n_markers + end];
                if rep_slice == slice {
                    cls.push(h as u32);
                    placed = true;
                    break;
                }
            }
            if !placed {
                classes.push(vec![h as u32]);
            }
        }

        let mut group_of_hap = vec![u32::MAX; n_dag_haps];
        let mut group_offsets = Vec::new();
        let mut group_members = Vec::new();
        let mut hash_to_groups: FxHashMap<u64, Vec<u32>> = FxHashMap::default();

        group_offsets.push(0);
        for (hash, classes) in buckets {
            for cls in classes {
                if cls.len() > 1 || index_hashes {
                    let gid = (group_offsets.len() - 1) as u32;
                    for &h in &cls {
                        group_of_hap[h as usize] = gid;
                    }
                    group_members.extend_from_slice(&cls);
                    group_offsets.push(group_members.len() as u32);
                    if index_hashes {
                        hash_to_groups.entry(hash).or_default().push(gid);
                    }
                }
            }
        }

        IbsWindow {
            start,
            end,
            group_of_hap,
            group_offsets,
            group_members,
            hash_to_groups,
        }
    }

    /// Finds filtered & containment-pruned IBS segments for a haplotype in `0..n_dag_haps`.
    fn ibs_segs_for_dag_hap(&self, hap: usize) -> Vec<HapSegment> {
        let mut segs = self.filtered_find_with_alleles(
            Some(hap),
            &self.hap_alleles[hap * self.n_markers..(hap + 1) * self.n_markers],
        );
        Self::containment_filter(&mut segs, END_FILTER);
        segs
    }

    /// Finds filtered & containment-pruned IBS segments for an external target haplotype
    /// against `self.hap_alleles` (`--gl-ref-dag` mode).
    fn ibs_segs_for_external_hap(&self, query_alleles: &[u8]) -> Vec<HapSegment> {
        let mut segs = self.filtered_find_with_alleles(None, query_alleles);
        Self::containment_filter(&mut segs, END_FILTER);
        segs
    }

    fn filtered_find_with_alleles(
        &self,
        self_hap: Option<usize>,
        query_alleles: &[u8],
    ) -> Vec<HapSegment> {
        let mut segments = Vec::new();
        if self.windows.is_empty() {
            return segments;
        }
        const DEL: i32 = -67;
        let mut prev: FxHashMap<u32, i32> = FxHashMap::default();
        let mut next: FxHashMap<u32, i32> = FxHashMap::default();

        self.window_matches(0, self_hap, query_alleles, &mut prev);
        for w in 1..self.windows.len() {
            self.window_matches(w, self_hap, query_alleles, &mut next);
            let mut min_ext_start = i32::MAX;
            for (&h, start_w) in next.iter_mut() {
                if let Some(&prev_start) = prev.get(&h) {
                    *start_w = prev_start;
                    prev.insert(h, DEL);
                    if prev_start < min_ext_start {
                        min_ext_start = prev_start;
                    }
                }
            }
            for (&h, &start_w) in &prev {
                if start_w != DEL && start_w <= min_ext_start {
                    self.maybe_save_segment(
                        query_alleles,
                        h as usize,
                        self.windows[start_w as usize].start,
                        self.windows[w].start,
                        &mut segments,
                    );
                }
            }
            prev.clear();
            std::mem::swap(&mut prev, &mut next);
        }
        let w_last = self.windows.len() as i32;
        for (&h, &start_w) in &prev {
            if start_w != DEL && start_w <= w_last {
                self.maybe_save_segment(
                    query_alleles,
                    h as usize,
                    self.windows[start_w as usize].start,
                    self.n_markers,
                    &mut segments,
                );
            }
        }
        segments
    }

    fn window_matches(
        &self,
        w_idx: usize,
        self_hap: Option<usize>,
        query_alleles: &[u8],
        out: &mut FxHashMap<u32, i32>,
    ) {
        out.clear();
        let win = &self.windows[w_idx];
        if let Some(sh) = self_hap {
            let gid = win.group_of_hap[sh];
            if gid != u32::MAX {
                let s = win.group_offsets[gid as usize] as usize;
                let e = win.group_offsets[gid as usize + 1] as usize;
                for &h in &win.group_members[s..e] {
                    if h as usize != sh {
                        out.insert(h, w_idx as i32);
                    }
                }
            }
        } else {
            let q_slice = &query_alleles[win.start..win.end];
            let hash = Self::hash_slice(q_slice);
            if let Some(gids) = win.hash_to_groups.get(&hash) {
                for &gid in gids {
                    let s = win.group_offsets[gid as usize] as usize;
                    let e = win.group_offsets[gid as usize + 1] as usize;
                    let rep = win.group_members[s] as usize;
                    let rep_slice =
                        &self.hap_alleles[rep * self.n_markers + win.start..rep * self.n_markers + win.end];
                    if rep_slice == q_slice {
                        for &h in &win.group_members[s..e] {
                            out.insert(h, w_idx as i32);
                        }
                        break;
                    }
                }
            }
        }
    }

    fn maybe_save_segment(
        &self,
        query_alleles: &[u8],
        other_hap: usize,
        mut start: usize,
        mut end: usize,
        out: &mut Vec<HapSegment>,
    ) {
        let other_off = other_hap * self.n_markers;
        while start > 0 && query_alleles[start - 1] == self.hap_alleles[other_off + start - 1] {
            start -= 1;
        }
        while end < self.n_markers && query_alleles[end] == self.hap_alleles[other_off + end] {
            end += 1;
        }
        let incl_end = end - 1;
        if self.pos[incl_end] - self.pos[start] >= self.ibd_length {
            out.push(HapSegment {
                start,
                end: incl_end,
                hap: other_hap,
            });
        }
    }

    fn containment_filter(segs: &mut Vec<HapSegment>, min_end_diff: usize) {
        if segs.is_empty() {
            return;
        }
        segs.sort_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| b.end.cmp(&a.end))
                .then_with(|| a.hap.cmp(&b.hap))
        });
        let mut active: Vec<HapSegment> = Vec::new();
        let mut filtered: Vec<HapSegment> = Vec::with_capacity(segs.len() / 5 + 1);
        for &hs in segs.iter() {
            let mut exclude = false;
            active.retain(|cover| {
                if cover.end <= hs.start {
                    false
                } else {
                    if hs.start >= cover.start + min_end_diff
                        && cover.end >= hs.end + min_end_diff
                    {
                        exclude = true;
                    }
                    true
                }
            });
            if !exclude {
                active.push(hs);
                filtered.push(hs);
            }
        }
        *segs = filtered;
    }

    fn extend_segments(&self, self_hap: Option<usize>, ibd_segs: &[HapSegment]) -> Vec<HapSegment> {
        let mut extended = Vec::with_capacity(ibd_segs.len() + 1);
        let last_marker = self.n_markers.saturating_sub(1);
        if let Some(h) = self_hap {
            extended.push(HapSegment {
                hap: h,
                start: 0,
                end: last_marker,
            });
        }
        for &hs in ibd_segs {
            let max_start = self.ext_start_index(hs.start);
            let min_end = self.ext_end_index(hs.end);

            let has_cover = |a: usize, b: usize| -> bool {
                let limit = ibd_segs.partition_point(|s| s.start <= a);
                ibd_segs[..limit].iter().any(|s| s.end >= b)
            };

            let start = if has_cover(max_start, hs.end) {
                hs.start
            } else {
                max_start
            };
            let end = if has_cover(hs.start, min_end) {
                hs.end
            } else {
                min_end
            };
            extended.push(HapSegment {
                hap: hs.hap,
                start,
                end,
            });
        }
        extended
    }

    fn ext_start_index(&self, start: usize) -> usize {
        let target = self.pos[start] - self.ibd_extend;
        self.pos.partition_point(|&p| p < target)
    }

    fn ext_end_index(&self, end: usize) -> usize {
        let target = self.pos[end] + self.ibd_extend;
        self.pos.partition_point(|&p| p <= target).saturating_sub(1)
    }

    /// Builds `PermittedStates` for a target sample whose two haplotypes are in `dag`.
    pub fn single_states(&self, sample: usize) -> PermittedStates {
        let hap1 = 2 * sample;
        let hap2 = hap1 + 1;
        let segs1 = self.ibs_segs_for_dag_hap(hap1);
        let segs2 = self.ibs_segs_for_dag_hap(hap2);
        let ext1 = self.extend_segments(Some(hap1), &segs1);
        let ext2 = self.extend_segments(Some(hap2), &segs2);
        let last = self.n_markers.saturating_sub(1);
        PermittedStates {
            all_edges: false,
            exact: false,
            tree1: CenteredIntervalIndex::build(&ext1, 0, last),
            tree2: CenteredIntervalIndex::build(&ext2, 0, last),
            haps1: Vec::new(),
            haps2: Vec::new(),
            edges1: Vec::new(),
            edges2: Vec::new(),
            in_edges1: Vec::new(),
            in_edges2: Vec::new(),
            pairs: Vec::new(),
        }
    }

    /// Builds `PermittedStates` for an external target haplotype pair (`--gl-ref-dag` mode).
    pub fn external_states(&self, q_alleles1: &[u8], q_alleles2: &[u8]) -> PermittedStates {
        let segs1 = self.ibs_segs_for_external_hap(q_alleles1);
        let segs2 = self.ibs_segs_for_external_hap(q_alleles2);
        let ext1 = self.extend_segments(None, &segs1);
        let ext2 = self.extend_segments(None, &segs2);
        let last = self.n_markers.saturating_sub(1);
        PermittedStates {
            all_edges: false,
            exact: false,
            tree1: CenteredIntervalIndex::build(&ext1, 0, last),
            tree2: CenteredIntervalIndex::build(&ext2, 0, last),
            haps1: Vec::new(),
            haps2: Vec::new(),
            edges1: Vec::new(),
            edges2: Vec::new(),
            in_edges1: Vec::new(),
            in_edges2: Vec::new(),
            pairs: Vec::new(),
        }
    }
}

/// Permitted `(edge1, edge2)` state pairs per marker (`SinglePermittedStates`).
pub struct PermittedStates {
    all_edges: bool,
    exact: bool,
    tree1: CenteredIntervalIndex,
    tree2: CenteredIntervalIndex,
    haps1: Vec<usize>,
    haps2: Vec<usize>,
    edges1: Vec<u32>,
    edges2: Vec<u32>,
    in_edges1: Vec<bool>,
    in_edges2: Vec<bool>,
    pairs: Vec<(u32, u32)>,
}

impl PermittedStates {
    /// Permits all `(edge1, edge2)` pairs in `rdag.dag()` at every marker.
    pub fn all_dag_edges() -> Self {
        Self {
            all_edges: true,
            exact: false,
            tree1: CenteredIntervalIndex::build(&[], 0, 0),
            tree2: CenteredIntervalIndex::build(&[], 0, 0),
            haps1: Vec::new(),
            haps2: Vec::new(),
            edges1: Vec::new(),
            edges2: Vec::new(),
            in_edges1: Vec::new(),
            in_edges2: Vec::new(),
            pairs: Vec::new(),
        }
    }

    /// Configures `--exact` mode (disables empty-IBS top-32 edge cap when `true`).
    #[inline]
    pub fn with_exact(mut self, exact: bool) -> Self {
        self.exact = exact;
        self
    }

    /// Populates `self.pairs` with deduplicated symmetric `(edge1, edge2)` pairs for `marker`.
    pub fn set_marker(&mut self, rdag: &RestrictedDag, marker: usize) -> &[(u32, u32)] {
        if self.all_edges {
            let n_e = rdag.dag.n_edges_at(marker) as u32;
            self.pairs.clear();
            self.pairs.reserve((n_e as usize) * (n_e as usize));
            for e1 in 0..n_e {
                for e2 in 0..n_e {
                    self.pairs.push((e1, e2));
                }
            }
            return &self.pairs;
        }
        self.tree1.intersect_haps(marker, &mut self.haps1);
        self.tree2.intersect_haps(marker, &mut self.haps2);
        let base = marker * rdag.n_dag_haps;

        self.edges1.clear();
        for &h in &self.haps1 {
            self.edges1.push(rdag.hap_states[base + h]);
        }
        self.edges1.sort_unstable();
        self.edges1.dedup();

        self.edges2.clear();
        for &h in &self.haps2 {
            self.edges2.push(rdag.hap_states[base + h]);
        }
        self.edges2.sort_unstable();
        self.edges2.dedup();

        // Fallback if external `--gl-ref-dag` target hap has 0 IBS matches at `marker`:
        // permit top-probability DAG edges (<= 32) in default mode, or all DAG edges in `--exact`.
        if self.edges1.is_empty() {
            if self.exact {
                let n_e = rdag.dag.n_edges_at(marker) as u32;
                self.edges1.extend(0..n_e);
            } else {
                self.edges1
                    .extend_from_slice(rdag.top_fallback_edges(marker));
            }
        }
        if self.edges2.is_empty() {
            if self.exact {
                let n_e = rdag.dag.n_edges_at(marker) as u32;
                self.edges2.extend(0..n_e);
            } else {
                self.edges2
                    .extend_from_slice(rdag.top_fallback_edges(marker));
            }
        }

        self.in_edges2.clear();
        self.in_edges2.resize(self.edges1.len(), false);
        self.in_edges1.clear();
        self.in_edges1.resize(self.edges2.len(), false);
        let mut i1 = 0usize;
        let mut i2 = 0usize;
        while i1 < self.edges1.len() && i2 < self.edges2.len() {
            let e1 = self.edges1[i1];
            let e2 = self.edges2[i2];
            if e1 == e2 {
                self.in_edges2[i1] = true;
                self.in_edges1[i2] = true;
                i1 += 1;
                i2 += 1;
            } else if e1 < e2 {
                i1 += 1;
            } else {
                i2 += 1;
            }
        }

        self.pairs.clear();
        for (i, &e1) in self.edges1.iter().enumerate() {
            let e1_in_2 = self.in_edges2[i];
            for (j, &e2) in self.edges2.iter().enumerate() {
                self.pairs.push((e1, e2));
                if !self.in_edges1[j] || !e1_in_2 {
                    self.pairs.push((e2, e1));
                }
            }
        }
        &self.pairs
    }
}

/// Forward/backward HMM state buffer with recombination (`beagle4/sample/RecombSingleBaumLevel.java`).
#[derive(Debug, Clone)]
pub struct RecombSingleBaumLevel {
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

impl RecombSingleBaumLevel {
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

    pub fn capacity(&self) -> usize {
        self.edges1.capacity()
    }

    pub fn reset_capacity(&mut self, new_capacity: usize) {
        self.size = 0;
        self.edges1 = Vec::with_capacity(new_capacity);
        self.edges2 = Vec::with_capacity(new_capacity);
        self.fwd_values = Vec::with_capacity(new_capacity);
        self.bwd_values = Vec::with_capacity(new_capacity);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_forward_values(
        &mut self,
        dag: &ImmutableDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        nodes: &mut RecombSingleNodes,
        permitted_pairs: &[(u32, u32)],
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

        let p_rec = p_recomb[marker];
        let rec0 = (1.0 - p_rec) * (1.0 - p_rec);
        let rec1 = p_rec * (1.0 - p_rec);
        let rec2 = p_rec * p_rec;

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

        let symbols = dag.edge_symbol_slice(marker);
        let cond_ep = dag.cond_edge_prob_slice(marker);
        let p_nodes = dag.edge_parent_node_slice(marker);
        let p_probs = dag.parent_prob_slice(marker);
        let sum_val = nodes.sum_value();

        let mut value_sum = 0.0f32;
        for &(e1_u32, e2_u32) in permitted_pairs {
            let e1 = e1_u32 as usize;
            let e2 = e2_u32 as usize;
            let sym1 = symbols[e1] as usize;
            let sym2 = symbols[e2] as usize;
            let em_prob = if use_em_cache {
                em_cache[(sym1 << 2) | sym2]
            } else {
                gl.gl(marker, sample, sym1, sym2)
            };
            if em_prob > 0.0 {
                let ep = cond_ep[e1] * cond_ep[e2];
                let pn1 = p_nodes[e1] as usize;
                let pn2 = p_nodes[e2] as usize;
                let pnp1 = p_probs[pn1];
                let pnp2 = p_probs[pn2];

                let mut fwd_val = rec0 * em_prob * ep * nodes.value(pn1, pn2)
                    + rec1 * em_prob * ep * pnp2 * nodes.sum_node1_value(pn1)
                    + rec1 * em_prob * ep * pnp1 * nodes.sum_node2_value(pn2)
                    + rec2 * em_prob * ep * pnp1 * pnp2 * sum_val;
                if fwd_val < MIN_VALUE {
                    fwd_val = MIN_VALUE;
                }
                self.edges1.push(e1_u32);
                self.edges2.push(e2_u32);
                self.fwd_values.push(fwd_val);
                value_sum += fwd_val;
            }
        }

        // Guard if all permitted pairs had em_prob == 0.0
        if self.edges1.is_empty() {
            for &(e1_u32, e2_u32) in permitted_pairs {
                let e1 = e1_u32 as usize;
                let e2 = e2_u32 as usize;
                let ep = cond_ep[e1] * cond_ep[e2];
                let pn1 = p_nodes[e1] as usize;
                let pn2 = p_nodes[e2] as usize;
                let pnp1 = p_probs[pn1];
                let pnp2 = p_probs[pn2];
                let mut fwd_val = rec0 * ep * nodes.value(pn1, pn2)
                    + rec1 * ep * pnp2 * nodes.sum_node1_value(pn1)
                    + rec1 * ep * pnp1 * nodes.sum_node2_value(pn2)
                    + rec2 * ep * pnp1 * pnp2 * sum_val;
                if fwd_val < MIN_VALUE {
                    fwd_val = MIN_VALUE;
                }
                self.edges1.push(e1_u32);
                self.edges2.push(e2_u32);
                self.fwd_values.push(fwd_val);
                value_sum += fwd_val;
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

    pub fn set_child_nodes(&self, dag: &ImmutableDag, nodes: &mut RecombSingleNodes) {
        nodes.clear_for_level(dag.n_child_nodes(self.marker));
        let c_nodes = dag.edge_child_node_slice(self.marker);
        for k in 0..self.size {
            let cn1 = c_nodes[self.edges1[k] as usize] as usize;
            let cn2 = c_nodes[self.edges2[k] as usize] as usize;
            nodes.sum_update(cn1, cn2, self.fwd_values[k]);
        }
    }

    pub fn set_initial_backward_values(
        &mut self,
        dag: &ImmutableDag,
        gl: &GlView<'_>,
        nodes: &mut RecombSingleNodes,
    ) {
        let bwd_val = 1.0 / (self.size as f32);
        self.bwd_value_sum = self.size as f32;
        nodes.clear_for_level(dag.n_parent_nodes(self.marker));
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
        let symbols = dag.edge_symbol_slice(self.marker);
        let e_probs = dag.edge_prob_slice(self.marker);
        let p_nodes = dag.edge_parent_node_slice(self.marker);
        for j in 0..self.size {
            self.bwd_values[j] = bwd_val;
            let e1 = self.edges1[j] as usize;
            let e2 = self.edges2[j] as usize;
            let s1 = symbols[e1] as usize;
            let s2 = symbols[e2] as usize;
            let gt_idx = genotype_index(s1, s2);
            self.gt_probs[gt_idx] += self.fwd_values[j];

            let em_prob = if use_em_cache {
                em_cache[(s1 << 2) | s2]
            } else {
                gl.gl(self.marker, self.sample, s1, s2)
            };
            let mut next_base = em_prob * bwd_val * e_probs[e1] * e_probs[e2];
            if next_base < MIN_VALUE && bwd_val > 0.0 {
                next_base = MIN_VALUE;
            }
            let pn1 = p_nodes[e1] as usize;
            let pn2 = p_nodes[e2] as usize;
            nodes.sum_update(pn1, pn2, next_base);
        }
    }

    pub fn set_backward_values(
        &mut self,
        dag: &ImmutableDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        nodes: &mut RecombSingleNodes,
    ) {
        let p_rec = p_recomb[self.marker + 1];
        let rec0 = (1.0 - p_rec) * (1.0 - p_rec);
        let rec1 = p_rec * (1.0 - p_rec);
        let rec2 = p_rec * p_rec;

        let c_nodes = dag.edge_child_node_slice(self.marker);
        let inv_cp = dag.inv_parent_prob_slice(self.marker + 1);
        let rec2_sum = rec2 * nodes.sum_value();

        let mut bwd_sum = 0.0f32;
        for j in 0..self.size {
            let e1 = self.edges1[j] as usize;
            let e2 = self.edges2[j] as usize;
            let child1 = c_nodes[e1] as usize;
            let child2 = c_nodes[e2] as usize;
            let inv_cp1 = inv_cp[child1];
            let inv_cp2 = inv_cp[child2];

            let bv = rec0 * nodes.value(child1, child2) * (inv_cp1 * inv_cp2)
                + rec1 * nodes.sum_node1_value(child1) * inv_cp1
                + rec1 * nodes.sum_node2_value(child2) * inv_cp2
                + rec2_sum;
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
        let symbols = dag.edge_symbol_slice(self.marker);
        let e_probs = dag.edge_prob_slice(self.marker);
        let p_nodes = dag.edge_parent_node_slice(self.marker);

        let inv_bwd = 1.0 / bwd_sum;
        let mut gt_probs_sum = 0.0f32;
        for j in 0..self.size {
            let bv_norm = self.bwd_values[j] * inv_bwd;
            self.bwd_values[j] = bv_norm;
            let e1 = self.edges1[j] as usize;
            let e2 = self.edges2[j] as usize;
            let s1 = symbols[e1] as usize;
            let s2 = symbols[e2] as usize;
            let state_prob = self.fwd_values[j] * bv_norm;
            let gt_idx = genotype_index(s1, s2);
            self.gt_probs[gt_idx] += state_prob;
            gt_probs_sum += state_prob;

            let em_prob = if use_em_cache {
                em_cache[(s1 << 2) | s2]
            } else {
                gl.gl(self.marker, self.sample, s1, s2)
            };
            let mut next_base = em_prob * bv_norm * e_probs[e1] * e_probs[e2];
            if next_base < MIN_VALUE && bv_norm > 0.0 {
                next_base = MIN_VALUE;
            }
            if next_base > 0.0 {
                let pn1 = p_nodes[e1] as usize;
                let pn2 = p_nodes[e2] as usize;
                nodes.sum_update(pn1, pn2, next_base);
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

impl Default for RecombSingleBaumLevel {
    fn default() -> Self {
        Self::new()
    }
}

/// Forward-backward HMM sampler with Li-Stephens-style DAG recombination
/// (`beagle4/sample/RecombSingleBaum.java`).
pub struct RecombSingleBaum<'a> {
    rdag: &'a RestrictedDag,
    gl: &'a GlView<'a>,
    p_recomb: &'a [f32],
    n_markers: usize,
    n_samples_per_individual: usize,
    seed: i64,
    rng: BeagleRng,
    marker_gt_offsets: Vec<usize>,
    node1: Vec<usize>,
    node2: Vec<usize>,
    base_tr_prob: Vec<f32>,
    max_sum: Vec<f32>,
    alleles1: Vec<Vec<u8>>,
    alleles2: Vec<Vec<u8>>,
    levels: Vec<RecombSingleBaumLevel>,
    fwd_nodes: RecombSingleNodes,
    bwd_nodes: RecombSingleNodes,
    window_index: isize,
    array_index: usize,
}

impl<'a> RecombSingleBaum<'a> {
    pub fn new(
        rdag: &'a RestrictedDag,
        gl: &'a GlView<'a>,
        p_recomb: &'a [f32],
        seed: i64,
        n_samples_per_individual: usize,
        low_mem: bool,
    ) -> Self {
        let dag = rdag.dag();
        assert_eq!(dag.n_levels(), gl.n_markers());
        assert_eq!(p_recomb.len(), gl.n_markers());
        assert!(n_samples_per_individual >= 1);

        let n_markers = dag.n_levels();
        let mut marker_gt_offsets = Vec::with_capacity(n_markers + 1);
        let mut acc = 0usize;
        for m in 0..n_markers {
            marker_gt_offsets.push(acc);
            acc += gl.n_genotypes(m);
        }
        marker_gt_offsets.push(acc);

        let size = if low_mem {
            (((1.0 + 8.0 * (n_markers as f64)).sqrt() / 2.0).ceil() as usize) + 1
        } else {
            n_markers.max(1)
        };
        let levels = (0..size).map(|_| RecombSingleBaumLevel::new()).collect();
        let max_nodes = dag.max_nodes().max(1);

        Self {
            rdag,
            gl,
            p_recomb,
            n_markers,
            n_samples_per_individual,
            seed,
            rng: BeagleRng::fast(seed),
            marker_gt_offsets,
            node1: vec![0; n_samples_per_individual],
            node2: vec![0; n_samples_per_individual],
            base_tr_prob: vec![0.0; n_samples_per_individual],
            max_sum: vec![0.0; n_samples_per_individual],
            alleles1: vec![vec![0u8; n_markers]; n_samples_per_individual],
            alleles2: vec![vec![0u8; n_markers]; n_samples_per_individual],
            levels,
            fwd_nodes: RecombSingleNodes::new(max_nodes),
            bwd_nodes: RecombSingleNodes::new(max_nodes),
            window_index: -1,
            array_index: size - 1,
        }
    }

    #[inline]
    pub fn with_java_rng(mut self, java_rng: bool) -> Self {
        self.rng = BeagleRng::new(self.seed, java_rng);
        self
    }

    pub fn random_sample(
        &mut self,
        sample: usize,
        permitted: &mut PermittedStates,
        mut gt_probs: Option<&mut [f64]>,
    ) -> Vec<HapPair> {
        if self.n_markers == 0 {
            return (0..self.n_samples_per_individual)
                .map(|_| HapPair::new(sample, Vec::new(), Vec::new()))
                .collect();
        }
        self.forward_algorithm(sample, permitted);
        self.init_sample_alleles(sample);
        if let Some(ref mut gp) = gt_probs {
            let idx = self.array_index;
            self.levels[idx].set_initial_backward_values(
                self.rdag.dag(),
                self.gl,
                &mut self.bwd_nodes,
            );
            self.write_gt_probs(idx, gp);
        }
        for _ in (0..(self.n_markers - 1)).rev() {
            let lvl_idx = self.previous_level(sample, permitted);
            self.sample_alleles(lvl_idx, sample);
            if let Some(ref mut gp) = gt_probs {
                self.levels[lvl_idx].set_backward_values(
                    self.rdag.dag(),
                    self.gl,
                    self.p_recomb,
                    &mut self.bwd_nodes,
                );
                self.write_gt_probs(lvl_idx, gp);
            }
        }
        self.prune_levels();
        self.hap_list(sample)
    }

    fn prune_levels(&mut self) {
        const N_SAMPLE: usize = 20;
        let mut size_sum = 0usize;
        let n_levels = self.levels.len();
        for _ in 0..N_SAMPLE {
            let idx = self.rng.next_int(n_levels as i32) as usize;
            size_sum += self.levels[idx].size();
        }
        let mean_size = size_sum / N_SAMPLE;
        let cap_thresh = 3 * mean_size;
        let new_cap = (3 * mean_size) / 2 + 1;
        for lvl in &mut self.levels {
            if lvl.capacity() > cap_thresh {
                lvl.reset_capacity(new_cap);
            }
        }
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
        let mut out = Vec::with_capacity(self.n_samples_per_individual);
        for copy in 0..self.n_samples_per_individual {
            out.push(HapPair::new(
                sample,
                self.alleles1[copy].clone(),
                self.alleles2[copy].clone(),
            ));
        }
        out
    }

    fn init_sample_alleles(&mut self, sample: usize) {
        let idx = self.array_index;
        for copy in 0..self.n_samples_per_individual {
            let state = self.initial_random_state(idx);
            self.save_current_data(idx, sample, copy, state);
        }
    }

    fn initial_random_state(&mut self, level_idx: usize) -> usize {
        let lvl = &self.levels[level_idx];
        let d = self.rng.next_float();
        let mut sum = 0.0f32;
        for j in 0..lvl.size() {
            sum += lvl.forward_value(j);
            if d <= sum {
                return j;
            }
        }
        lvl.size() - 1
    }

    fn save_current_data(&mut self, level_idx: usize, sample: usize, copy: usize, state_idx: usize) {
        let dag = self.rdag.dag();
        let lvl = &self.levels[level_idx];
        let m = lvl.marker();
        let e1 = lvl.edge1(state_idx);
        let e2 = lvl.edge2(state_idx);
        let s1 = dag.symbol(m, e1);
        let s2 = dag.symbol(m, e2);
        self.node1[copy] = dag.parent_node(m, e1);
        self.node2[copy] = dag.parent_node(m, e2);
        let p1 = dag.edge_prob(m, e1);
        let p2 = dag.edge_prob(m, e2);
        self.base_tr_prob[copy] = p1 * p2;
        let em = self.gl.gl(m, sample, s1, s2);
        let num = lvl.forward_value(state_idx) * lvl.forward_values_sum();
        self.max_sum[copy] = if em > 0.0 { num / em } else { num };
        self.alleles1[copy][m] = s1 as u8;
        self.alleles2[copy][m] = s2 as u8;
    }

    fn sample_alleles(&mut self, level_idx: usize, sample: usize) {
        for copy in 0..self.n_samples_per_individual {
            let state = self.random_previous_state(level_idx, copy);
            self.save_current_data(level_idx, sample, copy, state);
        }
    }

    fn random_previous_state(&mut self, level_idx: usize, copy: usize) -> usize {
        let dag = self.rdag.dag();
        let lvl = &self.levels[level_idx];
        let m = lvl.marker();
        let n1 = self.node1[copy];
        let n2 = self.node2[copy];
        let inv_np1 = dag.inv_parent_prob(m + 1, n1);
        let inv_np2 = dag.inv_parent_prob(m + 1, n2);
        let p_recomb = self.p_recomb[m + 1];
        let base_tp = self.base_tr_prob[copy];
        let rec0 = (1.0 - p_recomb) * (1.0 - p_recomb) * base_tp * (inv_np1 * inv_np2);
        let rec1_a = (1.0 - p_recomb) * p_recomb * base_tp * inv_np1;
        let rec1_b = p_recomb * (1.0 - p_recomb) * base_tp * inv_np2;
        let rec2 = p_recomb * p_recomb * base_tp;

        let d = self.rng.next_float() * self.max_sum[copy];
        let mut sum = 0.0f32;
        for j in 0..lvl.size() {
            let cn1 = dag.child_node(m, lvl.edge1(j));
            let cn2 = dag.child_node(m, lvl.edge2(j));
            let no_jump1 = cn1 == n1;
            let no_jump2 = cn2 == n2;
            let mut tp = rec2;
            if no_jump1 && no_jump2 {
                tp += rec0;
            }
            if no_jump1 {
                tp += rec1_a;
            }
            if no_jump2 {
                tp += rec1_b;
            }
            sum += lvl.forward_value(j) * tp;
            if d <= sum {
                return j;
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

    fn previous_level(&mut self, sample: usize, permitted: &mut PermittedStates) -> usize {
        if (self.array_index as isize) == self.window_index {
            self.window_index -= 1;
            self.array_index = self.window_index as usize;
            let dag = self.rdag.dag();
            self.levels[self.array_index].set_child_nodes(dag, &mut self.fwd_nodes);
            let start_level = self.levels[self.window_index as usize].marker() + 1;
            let end_level =
                start_level + (self.levels.len() - ((self.window_index + 1) as usize));
            for marker in start_level..end_level {
                let idx = self.next_level();
                let pairs = permitted.set_marker(self.rdag, marker);
                self.levels[idx].set_forward_values(
                    dag,
                    self.gl,
                    self.p_recomb,
                    &mut self.fwd_nodes,
                    pairs,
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

    fn forward_algorithm(&mut self, sample: usize, permitted: &mut PermittedStates) {
        let dag = self.rdag.dag();
        self.fwd_nodes.clear_for_level(dag.n_parent_nodes(0));
        self.fwd_nodes.sum_update(0, 0, 1.0);
        self.window_index = -1;
        self.array_index = self.levels.len() - 1;
        for marker in 0..self.n_markers {
            let idx = self.next_level();
            let pairs = permitted.set_marker(self.rdag, marker);
            self.levels[idx].set_forward_values(
                dag,
                self.gl,
                self.p_recomb,
                &mut self.fwd_nodes,
                pairs,
                marker,
                sample,
            );
        }
    }
}
