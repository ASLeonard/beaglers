//! `RecombSingleNodes`, `RestrictedDag` (`IbsHapSegments`), and `RecombSingleBaum`
//! with `100.0 * f32::MIN_POSITIVE` underflow guard, matching
//! `beagle4/sample/{RecombSingleNodes,RestrictedDag,RecombSingleBaumLevel,RecombSingleBaum}.java`
//! and `beagle4/ibd/IbsHapSegments.java`.

use crate::gl::consensus::HapPair;
use crate::gl::dag::{Dag, ImmutableDag};
use crate::gl::gl_view::GlView;
use crate::gl::single_baum::{
    BackwardScratch, EmCache, ForwardTraceArena, GtProbSink, SingleNodes, build_hap_list,
    compute_marker_gt_offsets,
};
use crate::core::{BeagleRng, RefPanel, genotype_index};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

const MIN_VALUE: f32 = 100.0 * f32::MIN_POSITIVE;
const END_FILTER: usize = 1;
const EMPTY_IBS_FALLBACK_CAP: usize = 32;

/// Lookup table storing ordered DAG node pairs `(node1, node2)` along with marginal
/// `node1` sums, marginal `node2` sums, and total sum for $O(1)$ Li-Stephens
/// recombination transitions (`beagle4/sample/RecombSingleNodes.java`).
#[derive(Debug, Clone)]
pub struct RecombSingleNodes {
    inner: SingleNodes,
    n_nodes: usize,
    sum_node1_value: Vec<f32>,
    sum_node2_value: Vec<f32>,
    sum_value: f32,
    used_via_inner: bool,
}

impl RecombSingleNodes {
    pub fn new(n_nodes: usize) -> Self {
        let n_nodes = n_nodes.max(1);
        Self {
            inner: SingleNodes::new_for_level(n_nodes),
            n_nodes,
            sum_node1_value: vec![0.0; n_nodes],
            sum_node2_value: vec![0.0; n_nodes],
            sum_value: 0.0,
            used_via_inner: false,
        }
    }

    #[inline]
    pub fn sum_update(&mut self, node1: usize, node2: usize, value: f32) {
        debug_assert!(value > 0.0 && value.is_finite());
        debug_assert!(node1 < self.n_nodes && node2 < self.n_nodes);
        self.sum_node1_value[node1] += value;
        self.sum_node2_value[node2] += value;
        self.sum_value += value;
        self.inner.sum_update(node1, node2, value);
    }

    #[inline]
    pub fn value(&self, node1: usize, node2: usize) -> f32 {
        self.inner.value(node1, node2)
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
    fn clear_marginals(&mut self) {
        if self.used_via_inner {
            self.sum_value = 0.0;
            self.used_via_inner = false;
            return;
        }
        if self.inner.size() * 2 < self.n_nodes {
            let s1 = &mut self.sum_node1_value;
            let s2 = &mut self.sum_node2_value;
            self.inner.for_each_active_pair(|n1, n2| {
                s1[n1] = 0.0;
                s2[n2] = 0.0;
            });
        } else {
            self.sum_node1_value[..self.n_nodes].fill(0.0);
            self.sum_node2_value[..self.n_nodes].fill(0.0);
        }
        self.sum_value = 0.0;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.clear_marginals();
        self.inner.clear();
    }

    /// Clears all entries and delegates flat/hash level configuration to `SingleNodes`
    /// while reusing allocations across levels and samples.
    #[inline]
    pub fn clear_for_level(&mut self, n_nodes: usize) {
        let n_nodes = n_nodes.max(1);
        self.clear_marginals();
        if self.sum_node1_value.len() < n_nodes {
            self.sum_node1_value.resize(n_nodes, 0.0);
            self.sum_node2_value.resize(n_nodes, 0.0);
        }
        self.n_nodes = n_nodes;
        self.inner.clear_for_level(n_nodes);
    }

    #[inline]
    pub(crate) fn inner_mut(&mut self) -> &mut SingleNodes {
        if !self.used_via_inner {
            self.clear_marginals();
            self.used_via_inner = true;
        }
        &mut self.inner
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HapSegment {
    start: usize,
    end: usize,
    hap: usize,
}

/// Monotonic sweep-line active-segment cursor for `intersect(marker)` queries.
struct HapSweepCursor {
    starts: Vec<HapSegment>,
    next_idx: usize,
    active: Vec<(u32, u32)>, // (end, hap)
    last_marker: Option<usize>,
}

impl HapSweepCursor {
    fn new(segments: &[HapSegment]) -> Self {
        let mut cursor = Self {
            starts: Vec::new(),
            next_idx: 0,
            active: Vec::new(),
            last_marker: None,
        };
        cursor.reset_from(segments);
        cursor
    }

    fn reset_from(&mut self, segments: &[HapSegment]) {
        self.starts.clear();
        self.starts.extend_from_slice(segments);
        self.starts.sort_unstable_by_key(|s| (s.start, s.end, s.hap));
        self.next_idx = 0;
        self.active.clear();
        self.last_marker = None;
    }

    #[inline]
    fn advance_to(&mut self, marker: usize) {
        if self.last_marker.is_some_and(|prev| marker < prev) {
            self.next_idx = 0;
            self.active.clear();
        }
        self.last_marker = Some(marker);
        let m32 = marker as u32;
        self.active.retain(|&(end, _)| end >= m32);
        while self.next_idx < self.starts.len() && self.starts[self.next_idx].start <= marker {
            let seg = self.starts[self.next_idx];
            self.next_idx += 1;
            if seg.end >= marker {
                self.active.push((seg.end as u32, seg.hap as u32));
            }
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
        let _prof_rdag = crate::core::profiler::guard_gl_dag_rdag();
        let n_markers = dag.n_levels();
        let n_targ_haps = 2 * target_haps.len();
        let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
        let n_dag_haps = n_targ_haps + n_ref_haps;

        let mut hap_alleles = vec![0u8; n_dag_haps * n_markers];
        hap_alleles[..n_targ_haps * n_markers]
            .par_chunks_mut(2 * n_markers)
            .zip(target_haps.par_iter())
            .for_each(|(pair_slice, hp)| {
                let (h1_slice, h2_slice) = pair_slice.split_at_mut(n_markers);
                if !reversed {
                    h1_slice.copy_from_slice(&hp.alleles1);
                    h2_slice.copy_from_slice(&hp.alleles2);
                } else {
                    for m in 0..n_markers {
                        let pm = n_markers - 1 - m;
                        h1_slice[m] = hp.allele1(pm);
                        h2_slice[m] = hp.allele2(pm);
                    }
                }
            });
        if let Some(rp) = ref_panel {
            Self::fill_ref_hap_alleles(
                &mut hap_alleles[n_targ_haps * n_markers..],
                n_markers,
                rp,
                reversed,
            );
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
        let _prof_rdag = crate::core::profiler::guard_gl_dag_rdag();
        let n_markers = dag.n_levels();
        let n_dag_haps = ref_panel.n_haps();
        let mut hap_alleles = vec![0u8; n_dag_haps * n_markers];
        Self::fill_ref_hap_alleles(&mut hap_alleles, n_markers, ref_panel, reversed);
        Self::from_hap_alleles(dag, hap_alleles, n_dag_haps, ibd_length, ibd_extend, true)
    }

    fn fill_ref_hap_alleles(
        out_ref_rows: &mut [u8],
        n_markers: usize,
        rp: &RefPanel,
        reversed: bool,
    ) {
        let n_ref_haps = rp.n_haps();
        if n_markers == 0 || n_ref_haps == 0 {
            return;
        }
        debug_assert_eq!(out_ref_rows.len(), n_ref_haps * n_markers);
        let tile_markers = ((16 * 1024 * 1024) / n_ref_haps.max(1))
            .clamp(8, 256)
            .min(n_markers);
        let mut tile = vec![0u8; tile_markers * n_ref_haps];
        for m0 in (0..n_markers).step_by(tile_markers) {
            let tile_len = (n_markers - m0).min(tile_markers);
            let active = &mut tile[..tile_len * n_ref_haps];
            active
                .par_chunks_mut(n_ref_haps)
                .enumerate()
                .for_each(|(off, row)| {
                    let m = m0 + off;
                    let pm = if reversed { n_markers - 1 - m } else { m };
                    rp.fill_marker_alleles(pm, row);
                });
            out_ref_rows
                .par_chunks_mut(n_markers)
                .enumerate()
                .for_each(|(h, dst_row)| {
                    for off in 0..tile_len {
                        dst_row[m0 + off] = active[off * n_ref_haps + h];
                    }
                });
        }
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
        if n_markers > 0 && n_dag_haps > 0 {
            let h_block = (n_dag_haps / 128).clamp(4, 32);
            let strip_markers = ((16 * 1024 * 1024) / (n_dag_haps.max(1) * 4))
                .clamp(16, 4096)
                .min(n_markers);
            let mut cur_nodes = vec![0u32; n_dag_haps];
            let mut strip_buf = vec![0u32; strip_markers * n_dag_haps];
            for m0 in (0..n_markers).step_by(strip_markers) {
                let m1 = (m0 + strip_markers).min(n_markers);
                let strip_len = m1 - m0;
                let active_strip = &mut strip_buf[..strip_len * n_dag_haps];
                active_strip
                    .par_chunks_mut(h_block * strip_len)
                    .zip(cur_nodes.par_chunks_mut(h_block))
                    .enumerate()
                    .for_each(|(blk_idx, (local, nodes_chunk))| {
                        let h0 = blk_idx * h_block;
                        let h_len = nodes_chunk.len();
                        for (lh, node_ref) in nodes_chunk.iter_mut().enumerate() {
                            let h = h0 + lh;
                            let h_off = h * n_markers;
                            let mut node = *node_ref as usize;
                            for (off, m) in (m0..m1).enumerate() {
                                let sym = hap_alleles[h_off + m] as usize;
                                let edge = dag
                                    .out_edge_by_symbol(m, node, sym)
                                    .expect("DAG haplotype allele missing from DAG");
                                local[off * h_len + lh] = edge as u32;
                                node = dag.child_node(m, edge);
                            }
                            *node_ref = node as u32;
                        }
                    });

                hap_states[m0 * n_dag_haps..m1 * n_dag_haps]
                    .par_chunks_mut(n_dag_haps)
                    .enumerate()
                    .for_each(|(off, row)| {
                        let mut h0 = 0usize;
                        for blk in active_strip.chunks(h_block * strip_len) {
                            let h_len = (n_dag_haps - h0).min(h_block);
                            row[h0..h0 + h_len]
                                .copy_from_slice(&blk[off * h_len..(off + 1) * h_len]);
                            h0 += h_len;
                        }
                    });
            }
        }

        let per_marker_fallbacks: Vec<([u32; EMPTY_IBS_FALLBACK_CAP], u8)> = (0..n_markers)
            .into_par_iter()
            .map_init(Vec::<(f32, u32)>::new, |ranked_buf, m| {
                let n_e = dag.n_edges_at(m);
                let mut arr = [0u32; EMPTY_IBS_FALLBACK_CAP];
                if n_e <= EMPTY_IBS_FALLBACK_CAP {
                    for (e, slot) in arr.iter_mut().take(n_e).enumerate() {
                        *slot = e as u32;
                    }
                    (arr, n_e as u8)
                } else {
                    let ep_slice = dag.edge_prob_slice(m);
                    ranked_buf.clear();
                    ranked_buf.extend(ep_slice.iter().enumerate().map(|(e, &p)| (p, e as u32)));
                    ranked_buf.select_nth_unstable_by(EMPTY_IBS_FALLBACK_CAP - 1, |a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                    for (dst, &(_, e)) in arr
                        .iter_mut()
                        .zip(ranked_buf[..EMPTY_IBS_FALLBACK_CAP].iter())
                    {
                        *dst = e;
                    }
                    arr.sort_unstable();
                    (arr, EMPTY_IBS_FALLBACK_CAP as u8)
                }
            })
            .collect();

        let mut top_fallback_offsets = Vec::with_capacity(n_markers + 1);
        let total_fallback: usize = per_marker_fallbacks.iter().map(|(_, n)| *n as usize).sum();
        let mut top_fallback_edges = Vec::with_capacity(total_fallback);
        top_fallback_offsets.push(0);
        for (arr, len) in per_marker_fallbacks {
            top_fallback_edges.extend_from_slice(&arr[..len as usize]);
            top_fallback_offsets.push(top_fallback_edges.len() as u32);
        }

        let window_starts = Self::compute_window_starts(&pos, ibd_length);
        let windows: Vec<IbsWindow> = (0..window_starts.len())
            .into_par_iter()
            .with_max_len(1)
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
    fn ibs_segs_for_dag_hap_into(
        &self,
        hap: usize,
        scratch: &mut IbsQueryScratch,
        out_segs: &mut Vec<HapSegment>,
    ) {
        self.filtered_find_with_alleles_into(
            Some(hap),
            &self.hap_alleles[hap * self.n_markers..(hap + 1) * self.n_markers],
            &mut scratch.prev,
            &mut scratch.next,
            &mut scratch.raw_segs,
        );
        Self::containment_filter_into(&mut scratch.raw_segs, &mut scratch.active, out_segs, END_FILTER);
    }

    /// Finds filtered & containment-pruned IBS segments for an external target haplotype
    /// against `self.hap_alleles` (`--gl-ref-dag` mode).
    fn ibs_segs_for_external_hap_into(
        &self,
        query_alleles: &[u8],
        scratch: &mut IbsQueryScratch,
        out_segs: &mut Vec<HapSegment>,
    ) {
        self.filtered_find_with_alleles_into(
            None,
            query_alleles,
            &mut scratch.prev,
            &mut scratch.next,
            &mut scratch.raw_segs,
        );
        Self::containment_filter_into(&mut scratch.raw_segs, &mut scratch.active, out_segs, END_FILTER);
    }

    fn filtered_find_with_alleles_into(
        &self,
        self_hap: Option<usize>,
        query_alleles: &[u8],
        prev: &mut FxHashMap<u32, usize>,
        next: &mut FxHashMap<u32, usize>,
        segments: &mut Vec<HapSegment>,
    ) {
        segments.clear();
        if self.windows.is_empty() {
            return;
        }
        prev.clear();
        next.clear();

        self.window_matches(0, self_hap, query_alleles, prev);
        for w in 1..self.windows.len() {
            self.window_matches(w, self_hap, query_alleles, next);
            let mut min_ext_start = usize::MAX;
            for (&h, start_w) in next.iter_mut() {
                if let Some(prev_start) = prev.remove(&h) {
                    *start_w = prev_start;
                    if prev_start < min_ext_start {
                        min_ext_start = prev_start;
                    }
                }
            }
            for (&h, &start_w) in prev.iter() {
                if start_w <= min_ext_start {
                    self.maybe_save_segment(
                        query_alleles,
                        h as usize,
                        self.windows[start_w].start,
                        self.windows[w].start,
                        segments,
                    );
                }
            }
            prev.clear();
            std::mem::swap(prev, next);
        }
        for (&h, &start_w) in prev.iter() {
            self.maybe_save_segment(
                query_alleles,
                h as usize,
                self.windows[start_w].start,
                self.n_markers,
                segments,
            );
        }
    }

    fn window_matches(
        &self,
        w_idx: usize,
        self_hap: Option<usize>,
        query_alleles: &[u8],
        out: &mut FxHashMap<u32, usize>,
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
                        out.insert(h, w_idx);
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
                            out.insert(h, w_idx);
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

    fn containment_filter_into(
        segs: &mut [HapSegment],
        active: &mut Vec<HapSegment>,
        filtered: &mut Vec<HapSegment>,
        min_end_diff: usize,
    ) {
        filtered.clear();
        if segs.is_empty() {
            return;
        }
        segs.sort_unstable_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then_with(|| b.end.cmp(&a.end))
                .then_with(|| a.hap.cmp(&b.hap))
        });
        active.clear();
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
    }

    fn extend_segments_into(
        &self,
        self_hap: Option<usize>,
        ibd_segs: &[HapSegment],
        extended: &mut Vec<HapSegment>,
    ) {
        extended.clear();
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
    }

    fn ext_start_index(&self, start: usize) -> usize {
        let target = self.pos[start] - self.ibd_extend;
        self.pos.partition_point(|&p| p < target)
    }

    fn ext_end_index(&self, end: usize) -> usize {
        let target = self.pos[end] + self.ibd_extend;
        self.pos.partition_point(|&p| p <= target).saturating_sub(1)
    }

    /// Populates `out` with permitted state segments for a target sample whose two
    /// haplotypes are in `dag`, reusing internal scratch buffers across samples.
    pub fn populate_single_states(&self, sample: usize, out: &mut PermittedStates) {
        let hap1 = 2 * sample;
        let hap2 = hap1 + 1;
        {
            let mut segs1 = std::mem::take(&mut out.query.segs1);
            let mut segs2 = std::mem::take(&mut out.query.segs2);
            self.ibs_segs_for_dag_hap_into(hap1, &mut out.query, &mut segs1);
            self.ibs_segs_for_dag_hap_into(hap2, &mut out.query, &mut segs2);
            self.extend_segments_into(Some(hap1), &segs1, &mut out.query.ext1);
            self.extend_segments_into(Some(hap2), &segs2, &mut out.query.ext2);
            out.query.segs1 = segs1;
            out.query.segs2 = segs2;
        }
        out.all_edges = false;
        out.sweep1.reset_from(&out.query.ext1);
        out.sweep2.reset_from(&out.query.ext2);
    }

    /// Populates `out` for an external target haplotype pair (`--gl-ref-dag` mode),
    /// reusing all IBS/sweep allocations across samples.
    pub fn populate_external_states(
        &self,
        q_alleles1: &[u8],
        q_alleles2: &[u8],
        out: &mut PermittedStates,
    ) {
        {
            let mut segs1 = std::mem::take(&mut out.query.segs1);
            let mut segs2 = std::mem::take(&mut out.query.segs2);
            self.ibs_segs_for_external_hap_into(q_alleles1, &mut out.query, &mut segs1);
            self.ibs_segs_for_external_hap_into(q_alleles2, &mut out.query, &mut segs2);
            self.extend_segments_into(None, &segs1, &mut out.query.ext1);
            self.extend_segments_into(None, &segs2, &mut out.query.ext2);
            out.query.segs1 = segs1;
            out.query.segs2 = segs2;
        }
        out.all_edges = false;
        out.sweep1.reset_from(&out.query.ext1);
        out.sweep2.reset_from(&out.query.ext2);
    }

    /// Reverses forward query haplotypes in scratch when needed and populates `out`.
    pub fn populate_external_states_with_order(
        &self,
        fwd_alleles1: &[u8],
        fwd_alleles2: &[u8],
        reversed: bool,
        out: &mut PermittedStates,
    ) {
        if !reversed {
            self.populate_external_states(fwd_alleles1, fwd_alleles2, out);
            return;
        }
        let mut rev1 = std::mem::take(&mut out.query.rev1);
        let mut rev2 = std::mem::take(&mut out.query.rev2);
        rev1.clear();
        rev1.extend(fwd_alleles1.iter().rev().copied());
        rev2.clear();
        rev2.extend(fwd_alleles2.iter().rev().copied());
        self.populate_external_states(&rev1, &rev2, out);
        out.query.rev1 = rev1;
        out.query.rev2 = rev2;
    }

    /// Builds `PermittedStates` for a target sample whose two haplotypes are in `dag`.
    pub fn single_states(&self, sample: usize) -> PermittedStates {
        let mut out = PermittedStates::all_dag_edges();
        self.populate_single_states(sample, &mut out);
        out
    }

    /// Builds `PermittedStates` for an external target haplotype pair (`--gl-ref-dag` mode).
    pub fn external_states(&self, q_alleles1: &[u8], q_alleles2: &[u8]) -> PermittedStates {
        let mut out = PermittedStates::all_dag_edges();
        self.populate_external_states(q_alleles1, q_alleles2, &mut out);
        out
    }
}

#[derive(Default)]
struct IbsQueryScratch {
    prev: FxHashMap<u32, usize>,
    next: FxHashMap<u32, usize>,
    raw_segs: Vec<HapSegment>,
    active: Vec<HapSegment>,
    segs1: Vec<HapSegment>,
    segs2: Vec<HapSegment>,
    ext1: Vec<HapSegment>,
    ext2: Vec<HapSegment>,
    rev1: Vec<u8>,
    rev2: Vec<u8>,
}

/// Permitted `(edge1, edge2)` state pairs per marker (`SinglePermittedStates`).
pub struct PermittedStates {
    all_edges: bool,
    sweep1: HapSweepCursor,
    sweep2: HapSweepCursor,
    edges1: Vec<u32>,
    edges2: Vec<u32>,
    stamp1: Vec<u32>,
    stamp2: Vec<u32>,
    cur_gen: u32,
    pairs: Vec<(u32, u32)>,
    query: IbsQueryScratch,
}

impl PermittedStates {
    /// Permits all `(edge1, edge2)` pairs in `rdag.dag()` at every marker.
    pub fn all_dag_edges() -> Self {
        Self {
            all_edges: true,
            sweep1: HapSweepCursor::new(&[]),
            sweep2: HapSweepCursor::new(&[]),
            edges1: Vec::new(),
            edges2: Vec::new(),
            stamp1: Vec::new(),
            stamp2: Vec::new(),
            cur_gen: 0,
            pairs: Vec::new(),
            query: IbsQueryScratch::default(),
        }
    }

    #[inline]
    pub fn reset_all_dag_edges(&mut self) {
        self.all_edges = true;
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
        self.sweep1.advance_to(marker);
        self.sweep2.advance_to(marker);
        let n_e = rdag.dag.n_edges_at(marker);
        if self.stamp1.len() < n_e {
            self.stamp1.resize(n_e, 0);
            self.stamp2.resize(n_e, 0);
        }
        if self.cur_gen == u32::MAX {
            self.stamp1.fill(0);
            self.stamp2.fill(0);
            self.cur_gen = 1;
        } else {
            self.cur_gen += 1;
        }
        let stamp_gen = self.cur_gen;
        let base = marker * rdag.n_dag_haps;

        self.edges1.clear();
        for &(_, h) in &self.sweep1.active {
            let e = rdag.hap_states[base + h as usize];
            if self.stamp1[e as usize] != stamp_gen {
                self.stamp1[e as usize] = stamp_gen;
                self.edges1.push(e);
            }
        }
        if self.edges1.is_empty() {
            for &e in rdag.top_fallback_edges(marker) {
                self.edges1.push(e);
                self.stamp1[e as usize] = stamp_gen;
            }
        } else if self.edges1.len() > 1 {
            self.edges1.sort_unstable();
        }

        self.edges2.clear();
        for &(_, h) in &self.sweep2.active {
            let e = rdag.hap_states[base + h as usize];
            if self.stamp2[e as usize] != stamp_gen {
                self.stamp2[e as usize] = stamp_gen;
                self.edges2.push(e);
            }
        }
        if self.edges2.is_empty() {
            for &e in rdag.top_fallback_edges(marker) {
                self.edges2.push(e);
                self.stamp2[e as usize] = stamp_gen;
            }
        } else if self.edges2.len() > 1 {
            self.edges2.sort_unstable();
        }

        self.pairs.clear();
        for &e1 in &self.edges1 {
            let e1_in_2 = self.stamp2[e1 as usize] == stamp_gen;
            for &e2 in &self.edges2 {
                self.pairs.push((e1, e2));
                if !e1_in_2 || self.stamp1[e2 as usize] != stamp_gen {
                    self.pairs.push((e2, e1));
                }
            }
        }
        &self.pairs
    }
}

#[derive(Debug, Clone)]
pub(crate) struct RecombSamplingState {
    pub(crate) rng: BeagleRng,
    pub(crate) node1: Vec<usize>,
    pub(crate) node2: Vec<usize>,
    pub(crate) base_tr_prob: Vec<f32>,
    pub(crate) max_sum: Vec<f32>,
    pub(crate) alleles1: Vec<Vec<u8>>,
    pub(crate) alleles2: Vec<Vec<u8>>,
}

impl RecombSamplingState {
    pub(crate) fn new(seed: i64, n_copies: usize, n_markers: usize) -> Self {
        Self {
            rng: BeagleRng::new(seed),
            node1: vec![0; n_copies],
            node2: vec![0; n_copies],
            base_tr_prob: vec![0.0; n_copies],
            max_sum: vec![0.0; n_copies],
            alleles1: vec![vec![0u8; n_markers]; n_copies],
            alleles2: vec![vec![0u8; n_markers]; n_copies],
        }
    }
}

/// Forward-backward HMM sampler with Li-Stephens-style DAG recombination
/// (`beagle4/sample/RecombSingleBaum.java`).
pub struct RecombSingleBaum<'a> {
    rdag: &'a RestrictedDag,
    gl: &'a GlView<'a>,
    p_recomb: &'a [f32],
    n_samples_per_individual: usize,
    sample_state: RecombSamplingState,
    trace: ForwardTraceArena,
    fwd_nodes: RecombSingleNodes,
    bwd_nodes: RecombSingleNodes,
    bwd_scratch: BackwardScratch,
}

impl<'a> RecombSingleBaum<'a> {
    pub fn new(
        rdag: &'a RestrictedDag,
        gl: &'a GlView<'a>,
        p_recomb: &'a [f32],
        seed: i64,
        n_samples_per_individual: usize,
    ) -> Self {
        let dag = rdag.dag();
        assert_eq!(dag.n_levels(), gl.n_markers());
        assert_eq!(p_recomb.len(), gl.n_markers());
        assert!(n_samples_per_individual >= 1);

        let n_markers = dag.n_levels();
        let max_nodes = dag.max_nodes().max(1);

        Self {
            rdag,
            gl,
            p_recomb,
            n_samples_per_individual,
            sample_state: RecombSamplingState::new(seed, n_samples_per_individual, n_markers),
            trace: ForwardTraceArena::new(n_markers),
            fwd_nodes: RecombSingleNodes::new(max_nodes),
            bwd_nodes: RecombSingleNodes::new(max_nodes),
            bwd_scratch: BackwardScratch::default(),
        }
    }

    /// Reseeds the RNG before reusing this scratch buffer on another sample.
    #[inline]
    pub fn reseed(&mut self, seed: i64) {
        self.sample_state.rng = BeagleRng::new(seed);
    }

    pub fn random_sample(
        &mut self,
        sample: usize,
        permitted: &mut PermittedStates,
        gt_probs: Option<&mut [f64]>,
    ) -> Vec<HapPair> {
        let offsets;
        let sink = match gt_probs {
            Some(dst) => {
                offsets = compute_marker_gt_offsets(self.gl);
                GtProbSink::WriteF64 {
                    dst,
                    offsets: &offsets,
                }
            }
            None => GtProbSink::None,
        };
        Self::run_with_buffers(
            self.rdag,
            self.gl,
            self.p_recomb,
            sample,
            self.n_samples_per_individual,
            permitted,
            &mut self.sample_state,
            &mut self.trace,
            &mut self.fwd_nodes,
            &mut self.bwd_nodes,
            &mut self.bwd_scratch,
            sink,
        );
        build_hap_list(
            sample,
            &self.sample_state.alleles1,
            &self.sample_state.alleles2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_with_buffers(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        permitted: &mut PermittedStates,
        sample_state: &mut RecombSamplingState,
        trace: &mut ForwardTraceArena,
        fwd_nodes: &mut RecombSingleNodes,
        bwd_nodes: &mut RecombSingleNodes,
        bwd_scratch: &mut BackwardScratch,
        mut gt_sink: GtProbSink<'_>,
    ) -> usize {
        let n_markers = rdag.dag().n_levels();
        if n_markers == 0 {
            return 0;
        }
        Self::forward_algorithm(rdag, gl, p_recomb, sample, permitted, trace, fwd_nodes);
        let visited = trace.total_states();
        match gt_sink {
            GtProbSink::None => {
                Self::run_backward_sample(rdag, gl, p_recomb, sample, n_copies, trace, sample_state);
            }
            _ if gl.n_samples() < 2 * rayon::current_num_threads() => {
                rayon::join(
                    || {
                        Self::run_backward_sample(
                            rdag,
                            gl,
                            p_recomb,
                            sample,
                            n_copies,
                            trace,
                            sample_state,
                        );
                    },
                    || {
                        Self::run_backward_gp(
                            rdag,
                            gl,
                            p_recomb,
                            sample,
                            trace,
                            bwd_nodes,
                            bwd_scratch,
                            &mut gt_sink,
                        );
                    },
                );
            }
            _ => {
                Self::run_backward_sample(rdag, gl, p_recomb, sample, n_copies, trace, sample_state);
                Self::run_backward_gp(
                    rdag,
                    gl,
                    p_recomb,
                    sample,
                    trace,
                    bwd_nodes,
                    bwd_scratch,
                    &mut gt_sink,
                );
            }
        }
        visited
    }

    fn run_backward_sample(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        trace: &ForwardTraceArena,
        st: &mut RecombSamplingState,
    ) {
        let n_markers = rdag.dag().n_levels();
        let last_m = n_markers - 1;
        let em_cache = EmCache::new(gl, last_m, sample);
        for copy in 0..n_copies {
            let state = Self::initial_random_state(trace, last_m, &mut st.rng);
            Self::save_current_data(rdag, gl, &em_cache, trace, st, last_m, sample, copy, state);
        }
        for m in (0..last_m).rev() {
            let em_cache = EmCache::new(gl, m, sample);
            if n_copies > 1 && n_copies <= 8 {
                let dag = rdag.dag();
                let range = trace.level_range(m);
                let last_idx = range.end - 1;
                let c_nodes = dag.edge_child_node_slice(m);
                let p_rec = p_recomb[m + 1];
                let one_m = 1.0 - p_rec;
                let f00 = one_m * one_m;
                let f01_a = one_m * p_rec;
                let f01_b = p_rec * one_m;
                let f11 = p_rec * p_rec;

                let mut n1s = [0u32; 8];
                let mut n2s = [0u32; 8];
                let mut rec0 = [0.0f32; 8];
                let mut rec1_a = [0.0f32; 8];
                let mut rec1_b = [0.0f32; 8];
                let mut rec2 = [0.0f32; 8];
                let mut d = [0.0f32; 8];
                for copy in 0..n_copies {
                    let n1 = st.node1[copy];
                    let n2 = st.node2[copy];
                    let inv_np1 = dag.inv_parent_prob(m + 1, n1);
                    let inv_np2 = dag.inv_parent_prob(m + 1, n2);
                    let base_tp = st.base_tr_prob[copy];
                    n1s[copy] = n1 as u32;
                    n2s[copy] = n2 as u32;
                    rec0[copy] = f00 * base_tp * (inv_np1 * inv_np2);
                    rec1_a[copy] = f01_a * base_tp * inv_np1;
                    rec1_b[copy] = f01_b * base_tp * inv_np2;
                    rec2[copy] = f11 * base_tp;
                    d[copy] = st.rng.next_float() * st.max_sum[copy];
                }

                let mut states = [last_idx; 8];
                let mut sums = [0.0f32; 8];
                let mut done_mask = 0u8;
                let all_done_mask = if n_copies == 8 {
                    u8::MAX
                } else {
                    (1u8 << n_copies) - 1
                };

                for (off, &ts) in trace.states[range.clone()].iter().enumerate() {
                    let cn1 = c_nodes[ts.e1 as usize];
                    let cn2 = c_nodes[ts.e2 as usize];
                    let val = ts.val;
                    let abs_idx = range.start + off;
                    for c in 0..n_copies {
                        let bit = 1u8 << c;
                        if (done_mask & bit) != 0 {
                            continue;
                        }
                        let no_jump1 = cn1 == n1s[c];
                        let no_jump2 = cn2 == n2s[c];
                        let mut tp = rec2[c];
                        if no_jump1 && no_jump2 {
                            tp += rec0[c];
                        }
                        if no_jump1 {
                            tp += rec1_a[c];
                        }
                        if no_jump2 {
                            tp += rec1_b[c];
                        }
                        sums[c] += val * tp;
                        if d[c] <= sums[c] {
                            states[c] = abs_idx;
                            done_mask |= bit;
                        }
                    }
                    if done_mask == all_done_mask {
                        break;
                    }
                }

                for (copy, &state) in states.iter().enumerate().take(n_copies) {
                    Self::save_current_data(
                        rdag,
                        gl,
                        &em_cache,
                        trace,
                        st,
                        m,
                        sample,
                        copy,
                        state,
                    );
                }
            } else {
                for copy in 0..n_copies {
                    let state = Self::random_previous_state(rdag, p_recomb, trace, st, m, copy);
                    Self::save_current_data(rdag, gl, &em_cache, trace, st, m, sample, copy, state);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backward_gp(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        trace: &ForwardTraceArena,
        bwd_nodes: &mut RecombSingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let n_markers = rdag.dag().n_levels();
        let last_m = n_markers - 1;
        Self::set_initial_backward_values(
            rdag,
            gl,
            trace,
            bwd_nodes,
            bwd_scratch,
            last_m,
            sample,
            gt_sink,
        );
        for m in (0..last_m).rev() {
            Self::set_backward_values(
                rdag,
                gl,
                p_recomb,
                trace,
                bwd_nodes,
                bwd_scratch,
                m,
                sample,
                gt_sink,
            );
        }
    }

    fn initial_random_state(trace: &ForwardTraceArena, marker: usize, rng: &mut BeagleRng) -> usize {
        let range = trace.level_range(marker);
        let d = rng.next_float();
        let mut sum = 0.0f32;
        for (off, ts) in trace.states[range.clone()].iter().enumerate() {
            sum += ts.val;
            if d <= sum {
                return range.start + off;
            }
        }
        range.end - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn save_current_data(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        em_cache: &EmCache,
        trace: &ForwardTraceArena,
        st: &mut RecombSamplingState,
        marker: usize,
        sample: usize,
        copy: usize,
        state_idx: usize,
    ) {
        let dag = rdag.dag();
        let ts = trace.states[state_idx];
        let e1 = ts.e1 as usize;
        let e2 = ts.e2 as usize;
        let s1 = dag.symbol(marker, e1);
        let s2 = dag.symbol(marker, e2);
        st.node1[copy] = dag.parent_node(marker, e1);
        st.node2[copy] = dag.parent_node(marker, e2);
        let p1 = dag.edge_prob(marker, e1);
        let p2 = dag.edge_prob(marker, e2);
        st.base_tr_prob[copy] = p1 * p2;
        let em = em_cache.get(gl, marker, sample, s1, s2);
        let num = ts.val * trace.fwd_value_sums[marker];
        st.max_sum[copy] = if em > 0.0 { num / em } else { num };
        st.alleles1[copy][marker] = s1 as u8;
        st.alleles2[copy][marker] = s2 as u8;
    }

    fn random_previous_state(
        rdag: &RestrictedDag,
        p_recomb_arr: &[f32],
        trace: &ForwardTraceArena,
        st: &mut RecombSamplingState,
        marker: usize,
        copy: usize,
    ) -> usize {
        let dag = rdag.dag();
        let range = trace.level_range(marker);
        let n1 = st.node1[copy];
        let n2 = st.node2[copy];
        let inv_np1 = dag.inv_parent_prob(marker + 1, n1);
        let inv_np2 = dag.inv_parent_prob(marker + 1, n2);
        let p_recomb = p_recomb_arr[marker + 1];
        let base_tp = st.base_tr_prob[copy];
        let rec0 = (1.0 - p_recomb) * (1.0 - p_recomb) * base_tp * (inv_np1 * inv_np2);
        let rec1_a = (1.0 - p_recomb) * p_recomb * base_tp * inv_np1;
        let rec1_b = p_recomb * (1.0 - p_recomb) * base_tp * inv_np2;
        let rec2 = p_recomb * p_recomb * base_tp;

        let c_nodes = dag.edge_child_node_slice(marker);
        let n1_u32 = n1 as u32;
        let n2_u32 = n2 as u32;
        let d = st.rng.next_float() * st.max_sum[copy];
        let mut sum = 0.0f32;
        for (off, ts) in trace.states[range.clone()].iter().enumerate() {
            let no_jump1 = c_nodes[ts.e1 as usize] == n1_u32;
            let no_jump2 = c_nodes[ts.e2 as usize] == n2_u32;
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
            sum += ts.val * tp;
            if d <= sum {
                return range.start + off;
            }
        }
        range.end - 1
    }

    fn forward_algorithm(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        permitted: &mut PermittedStates,
        trace: &mut ForwardTraceArena,
        fwd_nodes: &mut RecombSingleNodes,
    ) {
        let dag = rdag.dag();
        let n_markers = dag.n_levels();
        trace.reset(n_markers);
        fwd_nodes.clear_for_level(dag.n_parent_nodes(0));
        fwd_nodes.sum_update(0, 0, 1.0);

        for (marker, &p_rec) in p_recomb.iter().enumerate().take(n_markers) {
            let permitted_pairs = permitted.set_marker(rdag, marker);
            let start = trace.cur_offset();

            let rec0 = (1.0 - p_rec) * (1.0 - p_rec);
            let rec1 = p_rec * (1.0 - p_rec);
            let rec2 = p_rec * p_rec;
            let em_cache = EmCache::new(gl, marker, sample);

            let symbols = dag.edge_symbol_slice(marker);
            let cond_ep = dag.cond_edge_prob_slice(marker);
            let p_nodes = dag.edge_parent_node_slice(marker);
            let p_probs = dag.parent_prob_slice(marker);
            let sum_val = fwd_nodes.sum_value();

            let mut value_sum = 0.0f32;
            for check_ep in [true, false] {
                for &(e1_u32, e2_u32) in permitted_pairs {
                    let e1 = e1_u32 as usize;
                    let e2 = e2_u32 as usize;
                    let em_prob = if check_ep {
                        let em = em_cache.get(
                            gl,
                            marker,
                            sample,
                            symbols[e1] as usize,
                            symbols[e2] as usize,
                        );
                        if em <= 0.0 {
                            continue;
                        }
                        em
                    } else {
                        1.0
                    };
                    let ep = cond_ep[e1] * cond_ep[e2] * em_prob;
                    let pn1 = p_nodes[e1] as usize;
                    let pn2 = p_nodes[e2] as usize;
                    let pnp1 = p_probs[pn1];
                    let pnp2 = p_probs[pn2];

                    let mut fwd_val = rec0 * ep * fwd_nodes.value(pn1, pn2)
                        + rec1 * ep * pnp2 * fwd_nodes.sum_node1_value(pn1)
                        + rec1 * ep * pnp1 * fwd_nodes.sum_node2_value(pn2)
                        + rec2 * ep * pnp1 * pnp2 * sum_val;
                    if fwd_val < MIN_VALUE {
                        fwd_val = MIN_VALUE;
                    }
                    trace.push_state(e1_u32, e2_u32, fwd_val);
                    value_sum += fwd_val;
                }
                if trace.cur_offset() > start {
                    break;
                }
            }

            let range = trace.finish_level(start, value_sum);
            fwd_nodes.clear_for_level(dag.n_child_nodes(marker));
            let c_nodes = dag.edge_child_node_slice(marker);
            for k in range {
                let ts = trace.states[k];
                let cn1 = c_nodes[ts.e1 as usize] as usize;
                let cn2 = c_nodes[ts.e2 as usize] as usize;
                fwd_nodes.sum_update(cn1, cn2, ts.val);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_backward_parents(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        trace: &ForwardTraceArena,
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        marker: usize,
        sample: usize,
        inv_bwd: f32,
        uniform_bwd: Option<f32>,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let range = trace.level_range(marker);
        let em_cache = EmCache::new(gl, marker, sample);
        let symbols = dag.edge_symbol_slice(marker);
        let e_probs = dag.edge_prob_slice(marker);
        let p_nodes = dag.edge_parent_node_slice(marker);

        let n_gt = gl.n_genotypes(marker);
        if scratch.gt_scratch.len() < n_gt {
            scratch.gt_scratch.resize(n_gt, 0.0);
        }
        scratch.gt_scratch[..n_gt].fill(0.0);

        let mut gt_probs_sum = 0.0f32;
        for (local_j, j) in range.enumerate() {
            let ts = trace.states[j];
            let bv_norm = uniform_bwd.unwrap_or_else(|| scratch.bwd_scratch[local_j] * inv_bwd);
            let e1 = ts.e1 as usize;
            let e2 = ts.e2 as usize;
            let s1 = symbols[e1] as usize;
            let s2 = symbols[e2] as usize;
            let gt_idx = genotype_index(s1, s2);
            let state_prob = if uniform_bwd.is_some() {
                ts.val
            } else {
                ts.val * bv_norm
            };
            scratch.gt_scratch[gt_idx] += state_prob;
            gt_probs_sum += state_prob;

            let em_prob = em_cache.get(gl, marker, sample, s1, s2);
            let mut next_base = em_prob * bv_norm * e_probs[e1] * e_probs[e2];
            if next_base < MIN_VALUE && bv_norm > 0.0 {
                next_base = MIN_VALUE;
            }
            if uniform_bwd.is_some() || next_base > 0.0 {
                bwd_nodes.sum_update(p_nodes[e1] as usize, p_nodes[e2] as usize, next_base);
            }
        }

        gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn set_initial_backward_values(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        trace: &ForwardTraceArena,
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        last_marker: usize,
        sample: usize,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let size = trace.level_range(last_marker).len();
        let bwd_val = 1.0 / (size as f32);
        bwd_nodes.clear_for_level(rdag.dag().n_parent_nodes(last_marker));
        Self::update_backward_parents(
            rdag,
            gl,
            trace,
            bwd_nodes,
            scratch,
            last_marker,
            sample,
            1.0,
            Some(bwd_val),
            gt_sink,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn set_backward_values(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        trace: &ForwardTraceArena,
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        marker: usize,
        sample: usize,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let range = trace.level_range(marker);
        let size = range.len();
        scratch.bwd_scratch.resize(size, 0.0);

        let p_rec = p_recomb[marker + 1];
        let rec0 = (1.0 - p_rec) * (1.0 - p_rec);
        let rec1 = p_rec * (1.0 - p_rec);
        let rec2 = p_rec * p_rec;

        let c_nodes = dag.edge_child_node_slice(marker);
        let inv_cp = dag.inv_parent_prob_slice(marker + 1);
        let rec2_sum = rec2 * bwd_nodes.sum_value();

        let mut bwd_sum = 0.0f32;
        for (local_j, j) in range.enumerate() {
            let ts = trace.states[j];
            let e1 = ts.e1 as usize;
            let e2 = ts.e2 as usize;
            let child1 = c_nodes[e1] as usize;
            let child2 = c_nodes[e2] as usize;
            let inv_cp1 = inv_cp[child1];
            let inv_cp2 = inv_cp[child2];

            let bv = rec0 * bwd_nodes.value(child1, child2) * (inv_cp1 * inv_cp2)
                + rec1 * bwd_nodes.sum_node1_value(child1) * inv_cp1
                + rec1 * bwd_nodes.sum_node2_value(child2) * inv_cp2
                + rec2_sum;
            scratch.bwd_scratch[local_j] = bv;
            bwd_sum += bv;
        }
        bwd_nodes.clear_for_level(dag.n_parent_nodes(marker));

        if bwd_sum <= 0.0 {
            let n_gt = gl.n_genotypes(marker);
            if scratch.gt_scratch.len() < n_gt {
                scratch.gt_scratch.resize(n_gt, 0.0);
            }
            gt_sink.write_marker(gl, marker, 0.0, n_gt, &scratch.gt_scratch);
            return;
        }

        Self::update_backward_parents(
            rdag,
            gl,
            trace,
            bwd_nodes,
            scratch,
            marker,
            sample,
            1.0 / bwd_sum,
            None,
            gt_sink,
        );
    }
}
