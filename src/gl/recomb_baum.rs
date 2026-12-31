//! `RecombSingleNodes`, `RestrictedDag` (`IbsHapSegments`), and `RecombSingleBaum`
//! with `100.0 * f32::MIN_POSITIVE` underflow guard, matching
//! `beagle4/sample/{RecombSingleNodes,RestrictedDag,RecombSingleBaumLevel,RecombSingleBaum}.java`
//! and `beagle4/ibd/IbsHapSegments.java`.

use crate::gl::consensus::HapPair;
use crate::gl::dag::{Dag, ImmutableDag};
use crate::gl::gl_view::GlView;
use crate::gl::single_baum::{
    BackwardScratch, EmCache, FlatCell, ForwardTraceArena, GtProbSink, HapEmCache, SingleNodes,
    TraceElem, build_hap_list, compute_marker_gt_offsets,
};
use crate::core::{RefPanel, genotype_index};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

const UNDERFLOW_FLOOR: f32 = 100.0 * f32::MIN_POSITIVE;
const END_FILTER: usize = 1;
const EMPTY_IBS_FALLBACK_CAP: usize = 32;
/// Marker-count threshold separating short/sparse external ref-DAG windows from dense WGS windows.
pub(crate) const DENSE_EXT_WINDOW_MARKERS: usize = 16_384;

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
        if self.inner.use_flat {
            let idx = node1 * self.inner.stride + node2;
            let cur_gen = self.inner.cur_gen;
            let cell = &mut self.inner.flat_cells[idx];
            if cell.stamp != cur_gen {
                cell.stamp = cur_gen;
                cell.value = value;
                self.inner.size += 1;
            } else {
                cell.value += value;
            }
        } else {
            self.inner.sum_update(node1, node2, value);
        }
    }

    #[inline]
    pub(crate) fn is_flat(&self) -> bool {
        self.inner.use_flat
    }

    #[inline]
    pub(crate) fn normalize_and_sum_update_trace<T: TraceElem>(
        &mut self,
        states: &mut [T],
        value_sum: f32,
        c_nodes: &[u32],
    ) {
        let do_norm = value_sum > 0.0;
        let inv = if do_norm { 1.0 / value_sum } else { 1.0 };
        if self.inner.use_flat {
            let n_nodes = self.n_nodes;
            let stride = self.inner.stride;
            let cur_gen = self.inner.cur_gen;
            let len = self.inner.level_n_nodes * stride;
            let flat_cells = &mut self.inner.flat_cells[..len];
            let s1 = &mut self.sum_node1_value[..n_nodes];
            let s2 = &mut self.sum_node2_value[..n_nodes];
            let mut sum_val = self.sum_value;
            let mut size = self.inner.size;
            if do_norm {
                for ts in states.iter_mut() {
                    let v = ts.val() * inv;
                    ts.set_val(v);
                    let cn1 = c_nodes[ts.e1()] as usize;
                    let cn2 = c_nodes[ts.e2()] as usize;
                    s1[cn1] += v;
                    s2[cn2] += v;
                    sum_val += v;
                    let cell = &mut flat_cells[cn1 * stride + cn2];
                    if cell.stamp != cur_gen {
                        cell.stamp = cur_gen;
                        cell.value = v;
                        size += 1;
                    } else {
                        cell.value += v;
                    }
                }
            } else {
                for &ts in states.iter() {
                    let v = ts.val();
                    let cn1 = c_nodes[ts.e1()] as usize;
                    let cn2 = c_nodes[ts.e2()] as usize;
                    s1[cn1] += v;
                    s2[cn2] += v;
                    sum_val += v;
                    let cell = &mut flat_cells[cn1 * stride + cn2];
                    if cell.stamp != cur_gen {
                        cell.stamp = cur_gen;
                        cell.value = v;
                        size += 1;
                    } else {
                        cell.value += v;
                    }
                }
            }
            self.sum_value = sum_val;
            self.inner.size = size;
        } else {
            for ts in states.iter_mut() {
                let v = if do_norm {
                    let nv = ts.val() * inv;
                    ts.set_val(nv);
                    nv
                } else {
                    ts.val()
                };
                let cn1 = c_nodes[ts.e1()] as usize;
                let cn2 = c_nodes[ts.e2()] as usize;
                self.sum_update(cn1, cn2, v);
            }
        }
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
        if !self.inner.use_flat && self.inner.size() * 2 < self.n_nodes {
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
    min_active_end: u32,
    last_marker: Option<usize>,
}

impl HapSweepCursor {
    fn new(segments: &[HapSegment]) -> Self {
        let mut cursor = Self {
            starts: Vec::new(),
            next_idx: 0,
            active: Vec::new(),
            min_active_end: u32::MAX,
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
        self.min_active_end = u32::MAX;
        self.last_marker = None;
    }

    #[inline]
    fn advance_to(&mut self, marker: usize) {
        if self.last_marker.is_some_and(|prev| marker < prev) {
            self.next_idx = 0;
            self.active.clear();
            self.min_active_end = u32::MAX;
        }
        self.last_marker = Some(marker);
        let m32 = marker as u32;
        if m32 > self.min_active_end {
            let mut new_min = u32::MAX;
            self.active.retain(|&(end, _)| {
                if end >= m32 {
                    new_min = new_min.min(end);
                    true
                } else {
                    false
                }
            });
            self.min_active_end = new_min;
        }
        while self.next_idx < self.starts.len() && self.starts[self.next_idx].start <= marker {
            let seg = self.starts[self.next_idx];
            self.next_idx += 1;
            if seg.end >= marker {
                let end32 = seg.end as u32;
                self.active.push((end32, seg.hap as u32));
                self.min_active_end = self.min_active_end.min(end32);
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

enum HapStates {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

/// Restricted DAG storing IBS haplotype segments (`beagle4/sample/RestrictedDag.java`).
pub struct RestrictedDag {
    dag: ImmutableDag,
    n_markers: usize,
    n_dag_haps: usize,
    /// Haplotype-major alleles `[hap * n_markers + m]` for haplotypes in `dag`.
    hap_alleles: Vec<u8>,
    /// Marker-major DAG edge indices `[m * n_dag_haps + hap]`.
    hap_states: HapStates,
    /// CSR offsets into `top_fallback_edges` (`len = n_markers + 1`).
    top_fallback_offsets: Vec<u32>,
    /// Top `<= 32` allele-stratified DAG edges per marker (Round 1: #1 per allele, Round 2: balanced top edges per allele, Round 3: remaining by `edge_prob desc`).
    top_fallback_edges: Vec<u32>,
    /// CSR offsets into `best_allele_edges` (empty unless `index_hashes` is enabled).
    best_allele_offsets: Vec<u32>,
    /// Per-marker highest-prior edge index for each symbol `0..n_alleles` (`u32::MAX` if absent).
    best_allele_edges: Vec<u32>,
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

        let hap_states = if dag.max_edges() <= u16::MAX as usize {
            let mut hs16 = vec![0u16; n_markers * n_dag_haps];
            if n_markers > 0 && n_dag_haps > 0 {
                let h_block = (n_dag_haps / 128).clamp(4, 32);
                let strip_markers = ((16 * 1024 * 1024) / (n_dag_haps.max(1) * 2))
                    .clamp(16, 4096)
                    .min(n_markers);
                let mut cur_nodes = vec![0u32; n_dag_haps];
                let mut strip_buf = vec![0u16; strip_markers * n_dag_haps];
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
                                    local[off * h_len + lh] = edge as u16;
                                    node = dag.child_node(m, edge);
                                }
                                *node_ref = node as u32;
                            }
                        });

                    hs16[m0 * n_dag_haps..m1 * n_dag_haps]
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
            HapStates::U16(hs16)
        } else {
            let mut hs32 = vec![0u32; n_markers * n_dag_haps];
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

                    hs32[m0 * n_dag_haps..m1 * n_dag_haps]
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
            HapStates::U32(hs32)
        };

        let per_marker_meta: Vec<([u32; EMPTY_IBS_FALLBACK_CAP], u8, Vec<u32>)> = (0..n_markers)
            .into_par_iter()
            .map_init(
                || (Vec::<(f32, u32)>::new(), Vec::<u32>::new(), Vec::<bool>::new()),
                |(ranked_buf, al_counts, chosen), m| {
                    let n_e = dag.n_edges_at(m);
                    let ep_slice = dag.edge_prob_slice(m);
                    let sym_slice = dag.edge_symbol_slice(m);
                    let n_alleles = sym_slice.iter().copied().max().map_or(0, |s| s as usize + 1);
                    let mut arr = [0u32; EMPTY_IBS_FALLBACK_CAP];
                    ranked_buf.clear();
                    ranked_buf.extend(ep_slice.iter().enumerate().map(|(e, &p)| (p, e as u32)));
                    ranked_buf.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });

                    let mut best_by_al = if index_hashes {
                        vec![u32::MAX; n_alleles]
                    } else {
                        Vec::new()
                    };
                    if index_hashes {
                        for &(_, e) in ranked_buf.iter() {
                            let sym = sym_slice[e as usize] as usize;
                            if best_by_al[sym] == u32::MAX {
                                best_by_al[sym] = e;
                            }
                        }
                    }

                    let keep = n_e.min(EMPTY_IBS_FALLBACK_CAP);
                    if n_e <= EMPTY_IBS_FALLBACK_CAP || n_alleles <= 1 {
                        for (dst, &(_, e)) in arr.iter_mut().zip(ranked_buf[..keep].iter()) {
                            *dst = e;
                        }
                    } else {
                        let k_per_al = (EMPTY_IBS_FALLBACK_CAP / (2 * n_alleles)).clamp(4, 8) as u32;
                        al_counts.clear();
                        al_counts.resize(n_alleles, 0);
                        chosen.clear();
                        chosen.resize(n_e, false);
                        let mut out_idx = 0usize;
                        // Round 1: put the #1 edge for every present allele first so small caps
                        // (e.g. MIN_PERMITTED_EDGES_EXT = 16) always cover REF and every ALT.
                        for &(_, e) in ranked_buf.iter() {
                            if out_idx >= keep {
                                break;
                            }
                            let ei = e as usize;
                            let sym = sym_slice[ei] as usize;
                            if al_counts[sym] == 0 {
                                chosen[ei] = true;
                                al_counts[sym] = 1;
                                arr[out_idx] = e;
                                out_idx += 1;
                            }
                        }
                        // Round 2: reserve up to k_per_al top edges per present allele directly
                        // after Round 1 so balanced REF/ALT diversity stays in the front slots.
                        for &(_, e) in ranked_buf.iter() {
                            if out_idx >= keep {
                                break;
                            }
                            let ei = e as usize;
                            let sym = sym_slice[ei] as usize;
                            if !chosen[ei] && al_counts[sym] < k_per_al {
                                chosen[ei] = true;
                                al_counts[sym] += 1;
                                arr[out_idx] = e;
                                out_idx += 1;
                            }
                        }
                        // Round 3: fill remaining slots by highest unconditional edge probability.
                        for &(_, e) in ranked_buf.iter() {
                            if out_idx >= keep {
                                break;
                            }
                            let ei = e as usize;
                            if !chosen[ei] {
                                chosen[ei] = true;
                                arr[out_idx] = e;
                                out_idx += 1;
                            }
                        }
                    }
                    (arr, keep as u8, best_by_al)
                },
            )
            .collect();

        let mut top_fallback_offsets = Vec::with_capacity(n_markers + 1);
        let total_fallback: usize = per_marker_meta.iter().map(|(_, n, _)| *n as usize).sum();
        let mut top_fallback_edges = Vec::with_capacity(total_fallback);
        let mut best_allele_offsets = if index_hashes {
            Vec::with_capacity(n_markers + 1)
        } else {
            Vec::new()
        };
        let total_best_al: usize = per_marker_meta.iter().map(|(_, _, b)| b.len()).sum();
        let mut best_allele_edges = Vec::with_capacity(total_best_al);
        top_fallback_offsets.push(0);
        if index_hashes {
            best_allele_offsets.push(0);
        }
        for (arr, len, best_by_al) in per_marker_meta {
            top_fallback_edges.extend_from_slice(&arr[..len as usize]);
            top_fallback_offsets.push(top_fallback_edges.len() as u32);
            if index_hashes {
                best_allele_edges.extend_from_slice(&best_by_al);
                best_allele_offsets.push(best_allele_edges.len() as u32);
            }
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
            best_allele_offsets,
            best_allele_edges,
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

    #[inline]
    fn best_allele_edge(&self, marker: usize, sym: usize) -> Option<u32> {
        let edge = *self.best_allele_edges_slice(marker).get(sym)?;
        (edge != u32::MAX).then_some(edge)
    }

    #[inline]
    pub(crate) fn best_allele_edges_slice(&self, marker: usize) -> &[u32] {
        if self.best_allele_offsets.is_empty() {
            return &[];
        }
        let s = self.best_allele_offsets[marker] as usize;
        let e = self.best_allele_offsets[marker + 1] as usize;
        &self.best_allele_edges[s..e]
    }

    fn trace_external_path(&self, q_alleles: &[u8], out_edges: &mut Vec<u32>) {
        out_edges.clear();
        out_edges.reserve(self.n_markers);
        let mut cur_node = 0usize;
        for (m, &al) in q_alleles.iter().take(self.n_markers).enumerate() {
            let sym = al as usize;
            let edge = self
                .dag
                .out_edge_by_symbol(m, cur_node, sym)
                .or_else(|| self.best_allele_edge(m, sym).map(|e| e as usize))
                .unwrap_or(0);
            out_edges.push(edge as u32);
            cur_node = self.dag.child_node(m, edge);
        }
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
            scratch,
        );
        Self::containment_filter_into(
            &mut scratch.raw_segs,
            &mut scratch.active,
            out_segs,
            END_FILTER,
        );
    }

    /// Finds filtered & containment-pruned IBS segments for an external target haplotype
    /// against `self.hap_alleles` (`--gl-ref-dag` mode).
    fn ibs_segs_for_external_hap_into(
        &self,
        query_alleles: &[u8],
        scratch: &mut IbsQueryScratch,
        out_segs: &mut Vec<HapSegment>,
    ) {
        self.filtered_find_with_alleles_into(None, query_alleles, scratch);
        Self::containment_filter_into(
            &mut scratch.raw_segs,
            &mut scratch.active,
            out_segs,
            END_FILTER,
        );
    }

    fn filtered_find_with_alleles_into(
        &self,
        self_hap: Option<usize>,
        query_alleles: &[u8],
        scratch: &mut IbsQueryScratch,
    ) {
        let segments = &mut scratch.raw_segs;
        segments.clear();
        if self.windows.is_empty() {
            return;
        }
        let n_haps = self.n_dag_haps;
        if scratch.prev_stamp.len() < n_haps {
            scratch.prev_stamp.resize(n_haps, 0);
            scratch.prev_start_w.resize(n_haps, 0);
            scratch.next_stamp.resize(n_haps, 0);
            scratch.next_start_w.resize(n_haps, 0);
        }

        let mut prev_gen = scratch.prev_gen.wrapping_add(1);
        if prev_gen == 0 {
            scratch.prev_stamp[..n_haps].fill(0);
            prev_gen = 1;
        }
        let mut next_gen = scratch.next_gen.wrapping_add(1);
        if next_gen == 0 {
            scratch.next_stamp[..n_haps].fill(0);
            next_gen = 1;
        }

        let mut prev_stamp = std::mem::take(&mut scratch.prev_stamp);
        let mut prev_start_w = std::mem::take(&mut scratch.prev_start_w);
        let mut prev_haps = std::mem::take(&mut scratch.prev_haps);
        let mut next_stamp = std::mem::take(&mut scratch.next_stamp);
        let mut next_start_w = std::mem::take(&mut scratch.next_start_w);
        let mut next_haps = std::mem::take(&mut scratch.next_haps);

        self.window_matches_dense(
            0,
            self_hap,
            query_alleles,
            prev_gen,
            &mut prev_stamp,
            &mut prev_start_w,
            &mut prev_haps,
        );
        for w in 1..self.windows.len() {
            self.window_matches_dense(
                w,
                self_hap,
                query_alleles,
                next_gen,
                &mut next_stamp,
                &mut next_start_w,
                &mut next_haps,
            );
            let mut min_ext_start = usize::MAX;
            for &h in &next_haps {
                let hi = h as usize;
                if prev_stamp[hi] == prev_gen {
                    let prev_start = prev_start_w[hi];
                    prev_stamp[hi] = 0;
                    next_start_w[hi] = prev_start;
                    if prev_start < min_ext_start {
                        min_ext_start = prev_start;
                    }
                }
            }
            for &h in &prev_haps {
                let hi = h as usize;
                if prev_stamp[hi] == prev_gen {
                    let start_w = prev_start_w[hi];
                    if start_w <= min_ext_start {
                        self.maybe_save_segment(
                            query_alleles,
                            hi,
                            self.windows[start_w].start,
                            self.windows[w].start,
                            segments,
                        );
                    }
                }
            }
            std::mem::swap(&mut prev_stamp, &mut next_stamp);
            std::mem::swap(&mut prev_start_w, &mut next_start_w);
            std::mem::swap(&mut prev_haps, &mut next_haps);
            std::mem::swap(&mut prev_gen, &mut next_gen);
            next_gen = next_gen.wrapping_add(1);
            if next_gen == 0 {
                next_stamp[..n_haps].fill(0);
                next_gen = 1;
            }
        }
        for &h in &prev_haps {
            let hi = h as usize;
            if prev_stamp[hi] == prev_gen {
                let start_w = prev_start_w[hi];
                self.maybe_save_segment(
                    query_alleles,
                    hi,
                    self.windows[start_w].start,
                    self.n_markers,
                    segments,
                );
            }
        }

        scratch.prev_stamp = prev_stamp;
        scratch.prev_start_w = prev_start_w;
        scratch.prev_haps = prev_haps;
        scratch.prev_gen = prev_gen;
        scratch.next_stamp = next_stamp;
        scratch.next_start_w = next_start_w;
        scratch.next_haps = next_haps;
        scratch.next_gen = next_gen;
    }

    #[allow(clippy::too_many_arguments)]
    fn window_matches_dense(
        &self,
        w_idx: usize,
        self_hap: Option<usize>,
        query_alleles: &[u8],
        cur_gen: u32,
        out_stamp: &mut [u32],
        out_start_w: &mut [usize],
        out_haps: &mut Vec<u32>,
    ) {
        out_haps.clear();
        let win = &self.windows[w_idx];
        if let Some(sh) = self_hap {
            let gid = win.group_of_hap[sh];
            if gid != u32::MAX {
                let s = win.group_offsets[gid as usize] as usize;
                let e = win.group_offsets[gid as usize + 1] as usize;
                for &h in &win.group_members[s..e] {
                    let hi = h as usize;
                    if hi != sh && out_stamp[hi] != cur_gen {
                        out_stamp[hi] = cur_gen;
                        out_start_w[hi] = w_idx;
                        out_haps.push(h);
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
                            let hi = h as usize;
                            if out_stamp[hi] != cur_gen {
                                out_stamp[hi] = cur_gen;
                                out_start_w[hi] = w_idx;
                                out_haps.push(h);
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn maybe_save_segment(
        &self,
        query_alleles: &[u8],
        other_hap: usize,
        mut start: usize,
        mut end: usize,
        out: &mut Vec<HapSegment>,
    ) {
        let other_off = other_hap * self.n_markers;
        let q = &query_alleles[..self.n_markers];
        let o = &self.hap_alleles[other_off..other_off + self.n_markers];
        while start >= 8 {
            let qb = u64::from_ne_bytes(q[start - 8..start].try_into().unwrap());
            let ob = u64::from_ne_bytes(o[start - 8..start].try_into().unwrap());
            if qb != ob {
                break;
            }
            start -= 8;
        }
        while start > 0 && q[start - 1] == o[start - 1] {
            start -= 1;
        }
        while end + 8 <= self.n_markers {
            let qb = u64::from_ne_bytes(q[end..end + 8].try_into().unwrap());
            let ob = u64::from_ne_bytes(o[end..end + 8].try_into().unwrap());
            if qb != ob {
                break;
            }
            end += 8;
        }
        while end < self.n_markers && q[end] == o[end] {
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
        prefix_max_end: &mut Vec<usize>,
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
        if ibd_segs.is_empty() {
            return;
        }
        prefix_max_end.clear();
        prefix_max_end.reserve(ibd_segs.len());
        let mut run_max = 0usize;
        for s in ibd_segs {
            run_max = run_max.max(s.end);
            prefix_max_end.push(run_max);
        }
        for &hs in ibd_segs {
            let max_start = self.ext_start_index(hs.start);
            let min_end = self.ext_end_index(hs.end);

            let lim1 = ibd_segs.partition_point(|s| s.start <= max_start);
            let start = if lim1 > 0 && prefix_max_end[lim1 - 1] >= hs.end {
                hs.start
            } else {
                max_start
            };
            let lim2 = ibd_segs.partition_point(|s| s.start <= hs.start);
            let end = if lim2 > 0 && prefix_max_end[lim2 - 1] >= min_end {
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
            self.extend_segments_into(
                Some(hap1),
                &segs1,
                &mut out.query.prefix_max_end,
                &mut out.query.ext1,
            );
            self.extend_segments_into(
                Some(hap2),
                &segs2,
                &mut out.query.prefix_max_end,
                &mut out.query.ext2,
            );
            out.query.segs1 = segs1;
            out.query.segs2 = segs2;
        }
        out.all_edges = false;
        out.has_ext_self = false;
        out.top_fallback_cap = 0;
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
            self.extend_segments_into(
                None,
                &segs1,
                &mut out.query.prefix_max_end,
                &mut out.query.ext1,
            );
            self.extend_segments_into(
                None,
                &segs2,
                &mut out.query.prefix_max_end,
                &mut out.query.ext2,
            );
            out.query.segs1 = segs1;
            out.query.segs2 = segs2;
        }
        self.trace_external_path(q_alleles1, &mut out.ext_self_edges1);
        self.trace_external_path(q_alleles2, &mut out.ext_self_edges2);
        out.has_ext_self = true;
        out.all_edges = false;
        out.top_fallback_cap = 0;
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

#[derive(Clone, Copy)]
struct EdgePrep {
    edge: u32,
    sym: u16,
    pn: u32,
    cond_ep: f32,
    pnp: f32,
    sn2: f32,
}

#[derive(Default)]
struct IbsQueryScratch {
    prev_stamp: Vec<u32>,
    prev_start_w: Vec<usize>,
    prev_haps: Vec<u32>,
    prev_gen: u32,
    next_stamp: Vec<u32>,
    next_start_w: Vec<usize>,
    next_haps: Vec<u32>,
    next_gen: u32,
    raw_segs: Vec<HapSegment>,
    active: Vec<HapSegment>,
    prefix_max_end: Vec<usize>,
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
    has_ext_self: bool,
    sparse_supplement: bool,
    top_fallback_cap: u8,
    ext_self_edges1: Vec<u32>,
    ext_self_edges2: Vec<u32>,
    sweep1: HapSweepCursor,
    sweep2: HapSweepCursor,
    edges1: Vec<u32>,
    edges2: Vec<u32>,
    pub(crate) edges1_only: Vec<u32>,
    pub(crate) edges_both: Vec<u32>,
    pub(crate) edges2_only: Vec<u32>,
    pub(crate) edges_union: Vec<u32>,
    prep1_only: Vec<EdgePrep>,
    prep_both: Vec<EdgePrep>,
    prep2_only: Vec<EdgePrep>,
    prep_all: Vec<EdgePrep>,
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
            has_ext_self: false,
            sparse_supplement: true,
            top_fallback_cap: 0,
            ext_self_edges1: Vec::new(),
            ext_self_edges2: Vec::new(),
            sweep1: HapSweepCursor::new(&[]),
            sweep2: HapSweepCursor::new(&[]),
            edges1: Vec::new(),
            edges2: Vec::new(),
            edges1_only: Vec::new(),
            edges_both: Vec::new(),
            edges2_only: Vec::new(),
            edges_union: Vec::new(),
            prep1_only: Vec::new(),
            prep_both: Vec::new(),
            prep2_only: Vec::new(),
            prep_all: Vec::new(),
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
        self.has_ext_self = false;
        self.top_fallback_cap = 0;
    }

    #[inline]
    pub fn reset_top_fallback_only(&mut self, cap: usize) {
        self.all_edges = false;
        self.has_ext_self = false;
        self.top_fallback_cap = cap.clamp(1, EMPTY_IBS_FALLBACK_CAP) as u8;
    }

    #[inline]
    pub(crate) fn set_sparse_supplement(&mut self, enable: bool) {
        self.sparse_supplement = enable;
    }

    #[inline]
    fn populate_edge_lists(&mut self, rdag: &RestrictedDag, marker: usize) -> u32 {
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
        self.edges2.clear();
        if self.top_fallback_cap > 0 {
            for &e in rdag
                .top_fallback_edges(marker)
                .iter()
                .take(self.top_fallback_cap as usize)
            {
                let eu = e as usize;
                if eu < n_e {
                    if self.stamp1[eu] != stamp_gen {
                        self.stamp1[eu] = stamp_gen;
                        self.edges1.push(e);
                    }
                    if self.stamp2[eu] != stamp_gen {
                        self.stamp2[eu] = stamp_gen;
                        self.edges2.push(e);
                    }
                }
            }
            if self.edges1.len() > 1 {
                self.edges1.sort_unstable();
            }
            if self.edges2.len() > 1 {
                self.edges2.sort_unstable();
            }
            return stamp_gen;
        }
        match &rdag.hap_states {
            HapStates::U16(hs) => {
                let row = &hs[base..base + rdag.n_dag_haps];
                for &(_, h) in &self.sweep1.active {
                    let e = row[h as usize] as usize;
                    if self.stamp1[e] != stamp_gen {
                        self.stamp1[e] = stamp_gen;
                        self.edges1.push(e as u32);
                    }
                }
                for &(_, h) in &self.sweep2.active {
                    let e = row[h as usize] as usize;
                    if self.stamp2[e] != stamp_gen {
                        self.stamp2[e] = stamp_gen;
                        self.edges2.push(e as u32);
                    }
                }
            }
            HapStates::U32(hs) => {
                let row = &hs[base..base + rdag.n_dag_haps];
                for &(_, h) in &self.sweep1.active {
                    let e = row[h as usize];
                    if self.stamp1[e as usize] != stamp_gen {
                        self.stamp1[e as usize] = stamp_gen;
                        self.edges1.push(e);
                    }
                }
                for &(_, h) in &self.sweep2.active {
                    let e = row[h as usize];
                    if self.stamp2[e as usize] != stamp_gen {
                        self.stamp2[e as usize] = stamp_gen;
                        self.edges2.push(e);
                    }
                }
            }
        }
        if self.has_ext_self {
            if let Some(&e1) = self.ext_self_edges1.get(marker) {
                let e1u = e1 as usize;
                if e1u < n_e && self.stamp1[e1u] != stamp_gen {
                    self.stamp1[e1u] = stamp_gen;
                    self.edges1.push(e1);
                }
            }
            if let Some(&e2) = self.ext_self_edges2.get(marker) {
                let e2u = e2 as usize;
                if e2u < n_e && self.stamp2[e2u] != stamp_gen {
                    self.stamp2[e2u] = stamp_gen;
                    self.edges2.push(e2);
                }
            }
            // Unconditionally keep the highest-prior edge for every present allele on short/sparse
            // windows so IBS-matched major-allele reference segments cannot starve ALT alleles; on
            // ultra-dense windows (>16k markers) the Cartesian beam pays quadratically per marker.
            if rdag.n_markers <= DENSE_EXT_WINDOW_MARKERS {
                for &e in rdag.best_allele_edges_slice(marker) {
                    if e == u32::MAX {
                        continue;
                    }
                    let eu = e as usize;
                    if eu < n_e {
                        if self.stamp1[eu] != stamp_gen {
                            self.stamp1[eu] = stamp_gen;
                            self.edges1.push(e);
                        }
                        if self.stamp2[eu] != stamp_gen {
                            self.stamp2[eu] = stamp_gen;
                            self.edges2.push(e);
                        }
                    }
                }
            }
        }
        const MIN_PERMITTED_EDGES: usize = 6;
        let min_edges = if self.has_ext_self {
            if rdag.n_markers <= DENSE_EXT_WINDOW_MARKERS {
                24
            } else {
                16
            }
        } else if self.sparse_supplement {
            MIN_PERMITTED_EDGES
        } else {
            1
        };
        if self.edges1.is_empty() || self.edges1.len() < min_edges {
            let target = min_edges.max(MIN_PERMITTED_EDGES);
            for &e in rdag.top_fallback_edges(marker) {
                if self.edges1.len() >= target {
                    break;
                }
                if self.stamp1[e as usize] != stamp_gen {
                    self.stamp1[e as usize] = stamp_gen;
                    self.edges1.push(e);
                }
            }
        }
        if self.edges1.len() > 1 {
            self.edges1.sort_unstable();
        }
        if self.edges2.is_empty() || self.edges2.len() < min_edges {
            let target = min_edges.max(MIN_PERMITTED_EDGES);
            for &e in rdag.top_fallback_edges(marker) {
                if self.edges2.len() >= target {
                    break;
                }
                if self.stamp2[e as usize] != stamp_gen {
                    self.stamp2[e as usize] = stamp_gen;
                    self.edges2.push(e);
                }
            }
        }
        if self.edges2.len() > 1 {
            self.edges2.sort_unstable();
        }
        stamp_gen
    }

    /// Populates disjoint edge partitions `(edges1_only, edges_both, edges2_only)` (or `edges_union`
    /// when `all_edges`) for `marker` without materializing `(e1, e2)` pairs.
    #[inline]
    pub(crate) fn set_marker_edges(&mut self, rdag: &RestrictedDag, marker: usize) {
        self.edges1_only.clear();
        self.edges_both.clear();
        self.edges2_only.clear();
        if self.all_edges {
            self.edges_union.clear();
            let n_e = rdag.dag.n_edges_at(marker) as u32;
            self.edges_union.extend(0..n_e);
            return;
        }
        self.populate_edge_lists(rdag, marker);
        let e1s = &self.edges1;
        let e2s = &self.edges2;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < e1s.len() && j < e2s.len() {
            let a = e1s[i];
            let b = e2s[j];
            if a < b {
                self.edges1_only.push(a);
                i += 1;
            } else if b < a {
                self.edges2_only.push(b);
                j += 1;
            } else {
                self.edges_both.push(a);
                i += 1;
                j += 1;
            }
        }
        while i < e1s.len() {
            self.edges1_only.push(e1s[i]);
            i += 1;
        }
        while j < e2s.len() {
            self.edges2_only.push(e2s[j]);
            j += 1;
        }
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
        let stamp_gen = self.populate_edge_lists(rdag, marker);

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
    pub(crate) rng: fastrand::Rng,
    pub(crate) node1: Vec<usize>,
    pub(crate) node2: Vec<usize>,
    pub(crate) base_tr_prob: Vec<f32>,
    pub(crate) max_sum: Vec<f32>,
    pub(crate) alleles1: Vec<Vec<u8>>,
    pub(crate) alleles2: Vec<Vec<u8>>,
}

impl RecombSamplingState {
    pub(crate) fn new(seed: u64, n_copies: usize, n_markers: usize) -> Self {
        Self {
            rng: fastrand::Rng::with_seed(seed),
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
        seed: u64,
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
    pub fn reseed(&mut self, seed: u64) {
        self.sample_state.rng = fastrand::Rng::with_seed(seed);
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
        if gl.sample_is_absent_all(sample) {
            for v in sample_state.alleles1.iter_mut().take(n_copies) {
                let end = n_markers.min(v.len());
                v[..end].fill(0);
            }
            for v in sample_state.alleles2.iter_mut().take(n_copies) {
                let end = n_markers.min(v.len());
                v[..end].fill(0);
            }
            return 0;
        }
        if gl.sample_all_haploid(sample) {
            return Self::run_haploid_recomb_with_buffers(
                rdag,
                gl,
                p_recomb,
                sample,
                n_copies,
                sample_state,
                bwd_scratch,
                &mut gt_sink,
            );
        }
        Self::forward_algorithm(rdag, gl, p_recomb, sample, permitted, trace, fwd_nodes);
        let visited = trace.total_states();
        match gt_sink {
            GtProbSink::None => {
                if n_copies > 0 {
                    Self::run_backward_sample(
                        rdag,
                        gl,
                        p_recomb,
                        sample,
                        n_copies,
                        trace,
                        sample_state,
                    );
                }
            }
            _ if n_copies == 0 => {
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
                Self::run_backward_sample_and_gp(
                    rdag,
                    gl,
                    p_recomb,
                    sample,
                    n_copies,
                    trace,
                    sample_state,
                    bwd_nodes,
                    bwd_scratch,
                    &mut gt_sink,
                );
            }
        }
        visited
    }

    /// Exact 1D O(E) forward-backward HMM with recombination for hemizygous samples on all-haploid levels.
    #[allow(clippy::too_many_arguments)]
    fn run_haploid_recomb_with_buffers(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        st: &mut RecombSamplingState,
        scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) -> usize {
        let dag = rdag.dag();
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        scratch.h_fwd_vals.clear();
        scratch.h_level_offsets.clear();
        scratch.h_level_offsets.reserve(n_markers + 1);
        scratch.h_level_offsets.push(0);
        scratch.h_fwd_nodes.clear();
        scratch.h_node_offsets.clear();
        scratch.h_node_offsets.reserve(n_markers + 1);
        scratch.h_node_offsets.push(0);
        scratch.h_used_fallback.clear();
        scratch.h_used_fallback.reserve(n_markers);

        let n_init_parent = dag.n_parent_nodes(0).max(1);
        scratch.h_bwd_node.resize(n_init_parent, 0.0);
        scratch.h_bwd_node[..n_init_parent].fill(0.0);
        scratch.h_bwd_node[0] = 1.0;

        let mut visited = 0usize;
        for m in 0..n_markers {
            let symbols = dag.edge_symbol_slice(m);
            let p_nodes = dag.edge_parent_node_slice(m);
            let c_nodes = dag.edge_child_node_slice(m);
            let cond_ep = dag.cond_edge_prob_slice(m);
            let e_probs = dag.edge_prob_slice(m);
            let n_edges = symbols.len();
            let n_child = dag.n_child_nodes(m);
            visited += n_edges;

            let r = if m == 0 { 0.0 } else { p_recomb[m] };
            let one_m_r = 1.0 - r;
            let start = scratch.h_fwd_vals.len();
            scratch.h_fwd_vals.resize(start + n_edges, 0.0);
            let out = &mut scratch.h_fwd_vals[start..start + n_edges];

            let prev_node_slice: &[f32] = if m == 0 {
                &scratch.h_bwd_node[..n_init_parent]
            } else {
                let ns = scratch.h_node_offsets[m - 1] as usize;
                let ne = scratch.h_node_offsets[m] as usize;
                &scratch.h_fwd_nodes[ns..ne]
            };

            let mut sum = 0.0f32;
            let mut used_fb = false;
            let hap_em = HapEmCache::new(gl, m, sample);
            for e in 0..n_edges {
                let trans = one_m_r * prev_node_slice[p_nodes[e] as usize] * cond_ep[e]
                    + r * e_probs[e];
                let ep = hap_em.get(gl, m, sample, symbols[e] as usize);
                let mut val = trans * ep;
                if val < UNDERFLOW_FLOOR && trans > 0.0 && ep > 0.0 {
                    val = UNDERFLOW_FLOOR;
                }
                out[e] = val;
                sum += val;
            }
            if sum <= 0.0 {
                used_fb = true;
                sum = 0.0;
                for e in 0..n_edges {
                    let mut trans = one_m_r * prev_node_slice[p_nodes[e] as usize] * cond_ep[e]
                        + r * e_probs[e];
                    if trans < UNDERFLOW_FLOOR && trans > 0.0 {
                        trans = UNDERFLOW_FLOOR;
                    }
                    out[e] = trans;
                    sum += trans;
                }
            }

            let node_start = scratch.h_fwd_nodes.len();
            scratch.h_fwd_nodes.resize(node_start + n_child, 0.0);
            let cur_nodes = &mut scratch.h_fwd_nodes[node_start..node_start + n_child];
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for e in 0..n_edges {
                    let v = out[e] * inv;
                    out[e] = v;
                    cur_nodes[c_nodes[e] as usize] += v;
                }
            }
            scratch.h_used_fallback.push(used_fb);
            scratch
                .h_level_offsets
                .push(u32::try_from(scratch.h_fwd_vals.len()).expect("haploid trace overflow"));
            scratch
                .h_node_offsets
                .push(u32::try_from(scratch.h_fwd_nodes.len()).expect("haploid node overflow"));
        }

        // Backward sampling: draw one edge per copy using exact stay vs. recomb weights.
        for copy in 0..n_copies {
            let mut e_next = 0usize;
            for m in (0..n_markers).rev() {
                let start = scratch.h_level_offsets[m] as usize;
                let end = scratch.h_level_offsets[m + 1] as usize;
                let vals = &scratch.h_fwd_vals[start..end];
                let symbols = dag.edge_symbol_slice(m);
                if vals.is_empty() {
                    st.alleles1[copy][m] = 0;
                    st.alleles2[copy][m] = 0;
                    e_next = 0;
                    continue;
                }
                let e_cur = if m == last_m {
                    let d = st.rng.f64();
                    let mut acc = 0.0f64;
                    let mut pick = vals.len() - 1;
                    for (e, &v) in vals.iter().enumerate() {
                        acc += v as f64;
                        if d <= acc {
                            pick = e;
                            break;
                        }
                    }
                    pick
                } else {
                    let p_nodes_next = dag.edge_parent_node_slice(m + 1);
                    let cond_ep_next = dag.cond_edge_prob_slice(m + 1);
                    let e_probs_next = dag.edge_prob_slice(m + 1);
                    let pn = p_nodes_next[e_next] as usize;
                    let r_next = p_recomb[m + 1] as f64;
                    let ns = scratch.h_node_offsets[m] as usize;
                    let ne = scratch.h_node_offsets[m + 1] as usize;
                    let fwd_node_m = &scratch.h_fwd_nodes[ns..ne];
                    let w_stay = (1.0 - r_next)
                        * (fwd_node_m[pn] as f64)
                        * (cond_ep_next[e_next] as f64);
                    let w_rec = r_next * (e_probs_next[e_next] as f64);
                    let w_tot = w_stay + w_rec;
                    let recomb = w_tot <= 0.0 || st.rng.f64() * w_tot < w_rec;
                    if recomb {
                        let d = st.rng.f64();
                        let mut acc = 0.0f64;
                        let mut pick = vals.len() - 1;
                        for (e, &v) in vals.iter().enumerate() {
                            acc += v as f64;
                            if d <= acc {
                                pick = e;
                                break;
                            }
                        }
                        pick
                    } else {
                        let c_nodes = dag.edge_child_node_slice(m);
                        let mut total = 0.0f64;
                        let mut last_match = None;
                        for (e, &v) in vals.iter().enumerate() {
                            if c_nodes[e] as usize == pn {
                                total += v as f64;
                                last_match = Some(e);
                            }
                        }
                        if total > 0.0 {
                            let d = st.rng.f64() * total;
                            let mut acc = 0.0f64;
                            let mut pick = last_match.unwrap_or(vals.len() - 1);
                            for (e, &v) in vals.iter().enumerate() {
                                if c_nodes[e] as usize == pn {
                                    acc += v as f64;
                                    if d <= acc {
                                        pick = e;
                                        break;
                                    }
                                }
                            }
                            pick
                        } else if let Some(e) = last_match {
                            e
                        } else {
                            vals.len() - 1
                        }
                    }
                };
                let sym = symbols[e_cur] as u8;
                st.alleles1[copy][m] = sym;
                st.alleles2[copy][m] = sym;
                e_next = e_cur;
            }
        }

        if matches!(gt_sink, GtProbSink::None) {
            return visited;
        }

        // Exact 1D backward pass accumulating strictly homozygous posteriors.
        let n_last_child = dag.n_child_nodes(last_m).max(1);
        scratch.h_bwd_node.resize(n_last_child, 1.0);
        scratch.h_bwd_node[..n_last_child].fill(1.0);

        for m in (0..n_markers).rev() {
            let start = scratch.h_level_offsets[m] as usize;
            let end = scratch.h_level_offsets[m + 1] as usize;
            let vals = &scratch.h_fwd_vals[start..end];
            let symbols = dag.edge_symbol_slice(m);
            let p_nodes = dag.edge_parent_node_slice(m);
            let c_nodes = dag.edge_child_node_slice(m);
            let cond_ep = dag.cond_edge_prob_slice(m);
            let e_probs = dag.edge_prob_slice(m);

            let n_gt = gl.n_genotypes(m);
            if scratch.gt_scratch.len() < n_gt {
                scratch.gt_scratch.resize(n_gt, 0.0);
            }
            scratch.gt_scratch[..n_gt].fill(0.0);
            let use_fb = scratch.h_used_fallback[m];
            let hap_em = HapEmCache::new(gl, m, sample);
            let mut gt_probs_sum = 0.0f32;
            let n_parent = dag.n_parent_nodes(m);
            let r = p_recomb[m];
            let one_m_r = 1.0 - r;
            let mut rec_sum = 0.0f32;
            if m > 0 {
                scratch.h_prev_bwd_node.resize(n_parent, 0.0);
                scratch.h_prev_bwd_node[..n_parent].fill(0.0);
            }

            for (e, &fv) in vals.iter().enumerate() {
                let bv = scratch.h_bwd_node[c_nodes[e] as usize];
                let sym = symbols[e] as usize;
                let state_prob = fv * bv;
                scratch.gt_scratch[genotype_index(sym, sym)] += state_prob;
                gt_probs_sum += state_prob;
                if m > 0 {
                    let ep = if use_fb {
                        1.0
                    } else {
                        hap_em.get(gl, m, sample, sym)
                    };
                    let mut q = bv * ep;
                    if q < UNDERFLOW_FLOOR && bv > 0.0 && ep > 0.0 {
                        q = UNDERFLOW_FLOOR;
                    }
                    rec_sum += e_probs[e] * q;
                    scratch.h_prev_bwd_node[p_nodes[e] as usize] += one_m_r * cond_ep[e] * q;
                }
            }
            gt_sink.write_marker(gl, m, gt_probs_sum, n_gt, &scratch.gt_scratch, true);

            if m > 0 {
                let rec_add = r * rec_sum;
                let mut prev_bwd_sum = 0.0f32;
                for v in &mut scratch.h_prev_bwd_node[..n_parent] {
                    *v += rec_add;
                    prev_bwd_sum += *v;
                }
                if prev_bwd_sum > 0.0 {
                    let inv = 1.0 / prev_bwd_sum;
                    for v in &mut scratch.h_prev_bwd_node[..n_parent] {
                        *v *= inv;
                    }
                }
                std::mem::swap(&mut scratch.h_bwd_node, &mut scratch.h_prev_bwd_node);
            }
        }
        visited
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn backward_sample_level<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        em_cache: &EmCache,
        fwd_sum_m: f32,
        level_offsets: &[u32],
        states_buf: &[T],
        st: &mut RecombSamplingState,
        m: usize,
        sample: usize,
        n_copies: usize,
    ) {
        let dag = rdag.dag();
        let symbols = dag.edge_symbol_slice(m);
        let p_nodes = dag.edge_parent_node_slice(m);
        let e_probs = dag.edge_prob_slice(m);
        let range = (level_offsets[m] as usize)..(level_offsets[m + 1] as usize);
        let level_states = &states_buf[range.clone()];

        if n_copies == 4 {
            let last_idx = range.end - 1;
            let c_nodes = dag.edge_child_node_slice(m);
            let inv_cp = dag.inv_parent_prob_slice(m + 1);
            let p_rec = p_recomb[m + 1];
            let one_m = 1.0 - p_rec;
            let f00 = one_m * one_m;
            let f01_a = one_m * p_rec;
            let f01_b = p_rec * one_m;
            let f11 = p_rec * p_rec;

            let mut make_lut = |copy: usize| -> (u32, u32, [f32; 4], f32) {
                let n1 = st.node1[copy];
                let n2 = st.node2[copy];
                let inv_np1 = inv_cp[n1];
                let inv_np2 = inv_cp[n2];
                let base_tp = st.base_tr_prob[copy];
                let r0 = f00 * base_tp * (inv_np1 * inv_np2);
                let r1a = f01_a * base_tp * inv_np1;
                let r1b = f01_b * base_tp * inv_np2;
                let r2 = f11 * base_tp;
                (
                    n1 as u32,
                    n2 as u32,
                    [r2, r2 + r1b, r2 + r1a, ((r2 + r0) + r1a) + r1b],
                    st.rng.f32() * st.max_sum[copy],
                )
            };
            let (n1_0, n2_0, lut0, d0) = make_lut(0);
            let (n1_1, n2_1, lut1, d1) = make_lut(1);
            let (n1_2, n2_2, lut2, d2) = make_lut(2);
            let (n1_3, n2_3, lut3, d3) = make_lut(3);

            let mut st0 = last_idx;
            let mut st1 = last_idx;
            let mut st2 = last_idx;
            let mut st3 = last_idx;
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;
            let mut done = 0u8;

            let mut last_e1 = u32::MAX;
            let mut miss0 = 0.0f32;
            let mut hit0 = 0.0f32;
            let mut miss1 = 0.0f32;
            let mut hit1 = 0.0f32;
            let mut miss2 = 0.0f32;
            let mut hit2 = 0.0f32;
            let mut miss3 = 0.0f32;
            let mut hit3 = 0.0f32;

            for (off, &ts) in level_states.iter().enumerate() {
                let e1_u32 = ts.e1_u32();
                if e1_u32 != last_e1 {
                    last_e1 = e1_u32;
                    let cn1 = c_nodes[e1_u32 as usize];
                    (miss0, hit0) = if cn1 == n1_0 { (lut0[2], lut0[3]) } else { (lut0[0], lut0[1]) };
                    (miss1, hit1) = if cn1 == n1_1 { (lut1[2], lut1[3]) } else { (lut1[0], lut1[1]) };
                    (miss2, hit2) = if cn1 == n1_2 { (lut2[2], lut2[3]) } else { (lut2[0], lut2[1]) };
                    (miss3, hit3) = if cn1 == n1_3 { (lut3[2], lut3[3]) } else { (lut3[0], lut3[1]) };
                }
                let cn2 = c_nodes[ts.e2()];
                let val = ts.val();
                let abs_idx = range.start + off;
                if (done & 1) == 0 {
                    let s = sum0 + val * if cn2 == n2_0 { hit0 } else { miss0 };
                    sum0 = s;
                    if d0 <= s {
                        st0 = abs_idx;
                        done |= 1;
                    }
                }
                if (done & 2) == 0 {
                    let s = sum1 + val * if cn2 == n2_1 { hit1 } else { miss1 };
                    sum1 = s;
                    if d1 <= s {
                        st1 = abs_idx;
                        done |= 2;
                    }
                }
                if (done & 4) == 0 {
                    let s = sum2 + val * if cn2 == n2_2 { hit2 } else { miss2 };
                    sum2 = s;
                    if d2 <= s {
                        st2 = abs_idx;
                        done |= 4;
                    }
                }
                if (done & 8) == 0 {
                    let s = sum3 + val * if cn2 == n2_3 { hit3 } else { miss3 };
                    sum3 = s;
                    if d3 <= s {
                        st3 = abs_idx;
                        done |= 8;
                    }
                }
                if done == 0x0F {
                    break;
                }
            }

            let chosen = [st0, st1, st2, st3];
            for (copy, &state) in chosen.iter().enumerate() {
                Self::save_current_data_slices(
                    symbols,
                    p_nodes,
                    e_probs,
                    fwd_sum_m,
                    gl,
                    em_cache,
                    states_buf[state],
                    st,
                    m,
                    sample,
                    copy,
                );
            }
        } else if n_copies > 1 && n_copies <= 8 {
            let last_idx = range.end - 1;
            let c_nodes = dag.edge_child_node_slice(m);
            let inv_cp = dag.inv_parent_prob_slice(m + 1);
            let p_rec = p_recomb[m + 1];
            let one_m = 1.0 - p_rec;
            let f00 = one_m * one_m;
            let f01_a = one_m * p_rec;
            let f01_b = p_rec * one_m;
            let f11 = p_rec * p_rec;

            let mut n1s = [0u32; 8];
            let mut n2s = [0u32; 8];
            let mut tp_lut = [[0.0f32; 4]; 8];
            let mut d = [0.0f32; 8];
            for copy in 0..n_copies {
                let n1 = st.node1[copy];
                let n2 = st.node2[copy];
                let inv_np1 = inv_cp[n1];
                let inv_np2 = inv_cp[n2];
                let base_tp = st.base_tr_prob[copy];
                n1s[copy] = n1 as u32;
                n2s[copy] = n2 as u32;
                let r0 = f00 * base_tp * (inv_np1 * inv_np2);
                let r1a = f01_a * base_tp * inv_np1;
                let r1b = f01_b * base_tp * inv_np2;
                let r2 = f11 * base_tp;
                tp_lut[copy] = [r2, r2 + r1b, r2 + r1a, ((r2 + r0) + r1a) + r1b];
                d[copy] = st.rng.f32() * st.max_sum[copy];
            }

            let mut states = [last_idx; 8];
            let mut sums = [0.0f32; 8];
            let mut active = [0usize, 1, 2, 3, 4, 5, 6, 7];
            let mut rem = n_copies;

            for (off, &ts) in level_states.iter().enumerate() {
                let cn1 = c_nodes[ts.e1()];
                let cn2 = c_nodes[ts.e2()];
                let val = ts.val();
                let abs_idx = range.start + off;
                let mut i = 0usize;
                while i < rem {
                    let c = active[i];
                    let lut_idx = (usize::from(cn1 == n1s[c]) << 1) | usize::from(cn2 == n2s[c]);
                    let s = sums[c] + val * tp_lut[c][lut_idx];
                    sums[c] = s;
                    if d[c] <= s {
                        states[c] = abs_idx;
                        rem -= 1;
                        active[i] = active[rem];
                    } else {
                        i += 1;
                    }
                }
                if rem == 0 {
                    break;
                }
            }

            for (copy, &state) in states.iter().enumerate().take(n_copies) {
                Self::save_current_data_slices(
                    symbols,
                    p_nodes,
                    e_probs,
                    fwd_sum_m,
                    gl,
                    em_cache,
                    states_buf[state],
                    st,
                    m,
                    sample,
                    copy,
                );
            }
        } else {
            for copy in 0..n_copies {
                let state = Self::random_previous_state(
                    rdag,
                    p_recomb,
                    level_states,
                    range.start,
                    range.end,
                    st,
                    m,
                    copy,
                );
                Self::save_current_data_slices(
                    symbols,
                    p_nodes,
                    e_probs,
                    fwd_sum_m,
                    gl,
                    em_cache,
                    states_buf[state],
                    st,
                    m,
                    sample,
                    copy,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backward_sample_and_gp(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        trace: &ForwardTraceArena,
        st: &mut RecombSamplingState,
        bwd_nodes: &mut RecombSingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        if trace.is_u16() {
            Self::run_backward_sample_and_gp_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                n_copies,
                &trace.fwd_value_sums,
                &trace.level_offsets,
                &trace.states16,
                st,
                bwd_nodes,
                bwd_scratch,
                gt_sink,
            );
        } else {
            Self::run_backward_sample_and_gp_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                n_copies,
                &trace.fwd_value_sums,
                &trace.level_offsets,
                &trace.states32,
                st,
                bwd_nodes,
                bwd_scratch,
                gt_sink,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backward_sample_and_gp_typed<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        fwd_value_sums: &[f32],
        level_offsets: &[u32],
        states_buf: &[T],
        st: &mut RecombSamplingState,
        bwd_nodes: &mut RecombSingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        {
            let em_cache = EmCache::new(gl, last_m, sample);
            let symbols = dag.edge_symbol_slice(last_m);
            let p_nodes = dag.edge_parent_node_slice(last_m);
            let e_probs = dag.edge_prob_slice(last_m);
            let fwd_sum = fwd_value_sums[last_m];
            let last_range = (level_offsets[last_m] as usize)..(level_offsets[last_m + 1] as usize);
            let last_states = &states_buf[last_range.clone()];
            for copy in 0..n_copies {
                let state =
                    Self::initial_random_state(last_states, last_range.start, last_range.end, &mut st.rng);
                Self::save_current_data_slices(
                    symbols,
                    p_nodes,
                    e_probs,
                    fwd_sum,
                    gl,
                    &em_cache,
                    states_buf[state],
                    st,
                    last_m,
                    sample,
                    copy,
                );
            }
            Self::set_initial_backward_values_with_em(
                rdag,
                gl,
                &em_cache,
                last_states,
                bwd_nodes,
                bwd_scratch,
                last_m,
                sample,
                gt_sink,
            );
        }
        for m in (0..last_m).rev() {
            let em_cache = EmCache::new(gl, m, sample);
            Self::backward_sample_level(
                rdag,
                gl,
                p_recomb,
                &em_cache,
                fwd_value_sums[m],
                level_offsets,
                states_buf,
                st,
                m,
                sample,
                n_copies,
            );
            let range = (level_offsets[m] as usize)..(level_offsets[m + 1] as usize);
            Self::set_backward_values_with_em(
                rdag,
                gl,
                p_recomb,
                &em_cache,
                &states_buf[range],
                bwd_nodes,
                bwd_scratch,
                m,
                sample,
                gt_sink,
            );
        }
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
        if trace.is_u16() {
            Self::run_backward_sample_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                n_copies,
                &trace.fwd_value_sums,
                &trace.level_offsets,
                &trace.states16,
                st,
            );
        } else {
            Self::run_backward_sample_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                n_copies,
                &trace.fwd_value_sums,
                &trace.level_offsets,
                &trace.states32,
                st,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backward_sample_typed<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        n_copies: usize,
        fwd_value_sums: &[f32],
        level_offsets: &[u32],
        states_buf: &[T],
        st: &mut RecombSamplingState,
    ) {
        let dag = rdag.dag();
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        {
            let em_cache = EmCache::new(gl, last_m, sample);
            let symbols = dag.edge_symbol_slice(last_m);
            let p_nodes = dag.edge_parent_node_slice(last_m);
            let e_probs = dag.edge_prob_slice(last_m);
            let fwd_sum = fwd_value_sums[last_m];
            let last_range = (level_offsets[last_m] as usize)..(level_offsets[last_m + 1] as usize);
            let last_states = &states_buf[last_range.clone()];
            for copy in 0..n_copies {
                let state =
                    Self::initial_random_state(last_states, last_range.start, last_range.end, &mut st.rng);
                Self::save_current_data_slices(
                    symbols,
                    p_nodes,
                    e_probs,
                    fwd_sum,
                    gl,
                    &em_cache,
                    states_buf[state],
                    st,
                    last_m,
                    sample,
                    copy,
                );
            }
        }
        for m in (0..last_m).rev() {
            let em_cache = EmCache::new(gl, m, sample);
            Self::backward_sample_level(
                rdag,
                gl,
                p_recomb,
                &em_cache,
                fwd_value_sums[m],
                level_offsets,
                states_buf,
                st,
                m,
                sample,
                n_copies,
            );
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
        if trace.is_u16() {
            Self::run_backward_gp_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                &trace.level_offsets,
                &trace.states16,
                bwd_nodes,
                bwd_scratch,
                gt_sink,
            );
        } else {
            Self::run_backward_gp_typed(
                rdag,
                gl,
                p_recomb,
                sample,
                &trace.level_offsets,
                &trace.states32,
                bwd_nodes,
                bwd_scratch,
                gt_sink,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_backward_gp_typed<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        sample: usize,
        level_offsets: &[u32],
        states_buf: &[T],
        bwd_nodes: &mut RecombSingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let n_markers = rdag.dag().n_levels();
        let last_m = n_markers - 1;
        let em_last = EmCache::new(gl, last_m, sample);
        let last_range = (level_offsets[last_m] as usize)..(level_offsets[last_m + 1] as usize);
        Self::set_initial_backward_values_with_em(
            rdag,
            gl,
            &em_last,
            &states_buf[last_range],
            bwd_nodes,
            bwd_scratch,
            last_m,
            sample,
            gt_sink,
        );
        for m in (0..last_m).rev() {
            let em_cache = EmCache::new(gl, m, sample);
            let range = (level_offsets[m] as usize)..(level_offsets[m + 1] as usize);
            Self::set_backward_values_with_em(
                rdag,
                gl,
                p_recomb,
                &em_cache,
                &states_buf[range],
                bwd_nodes,
                bwd_scratch,
                m,
                sample,
                gt_sink,
            );
        }
    }

    fn initial_random_state<T: TraceElem>(
        level_states: &[T],
        start: usize,
        end: usize,
        rng: &mut fastrand::Rng,
    ) -> usize {
        let d = rng.f32();
        let mut sum = 0.0f32;
        for (off, &ts) in level_states.iter().enumerate() {
            sum += ts.val();
            if d <= sum {
                return start + off;
            }
        }
        end - 1
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn save_current_data_slices<T: TraceElem>(
        symbols: &[u16],
        p_nodes: &[u32],
        e_probs: &[f32],
        fwd_sum: f32,
        gl: &GlView<'_>,
        em_cache: &EmCache,
        ts: T,
        st: &mut RecombSamplingState,
        marker: usize,
        sample: usize,
        copy: usize,
    ) {
        let e1 = ts.e1();
        let e2 = ts.e2();
        let s1 = symbols[e1] as usize;
        let s2 = symbols[e2] as usize;
        st.node1[copy] = p_nodes[e1] as usize;
        st.node2[copy] = p_nodes[e2] as usize;
        st.base_tr_prob[copy] = e_probs[e1] * e_probs[e2];
        let em = em_cache.get(gl, marker, sample, s1, s2);
        let num = ts.val() * fwd_sum;
        st.max_sum[copy] = if em > 0.0 { num / em } else { num };
        st.alleles1[copy][marker] = s1 as u8;
        st.alleles2[copy][marker] = if gl.is_hemi_haploid(marker, sample) {
            s1
        } else {
            s2
        } as u8;
    }

    #[allow(clippy::too_many_arguments)]
    fn random_previous_state<T: TraceElem>(
        rdag: &RestrictedDag,
        p_recomb_arr: &[f32],
        level_states: &[T],
        start: usize,
        end: usize,
        st: &mut RecombSamplingState,
        marker: usize,
        copy: usize,
    ) -> usize {
        let dag = rdag.dag();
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
        let d = st.rng.f32() * st.max_sum[copy];
        let mut sum = 0.0f32;
        for (off, &ts) in level_states.iter().enumerate() {
            let no_jump1 = c_nodes[ts.e1()] == n1_u32;
            let no_jump2 = c_nodes[ts.e2()] == n2_u32;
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
            sum += ts.val() * tp;
            if d <= sum {
                return start + off;
            }
        }
        end - 1
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn build_edge_prep(
        edges: &[u32],
        valid_mask: u8,
        filter_mask: bool,
        symbols: &[u16],
        cond_ep: &[f32],
        p_nodes: &[u32],
        p_probs: &[f32],
        sn2: &[f32],
        out: &mut Vec<EdgePrep>,
    ) {
        out.clear();
        for &edge in edges {
            let e = edge as usize;
            let sym = symbols[e];
            if filter_mask && (sym >= 4 || (valid_mask & (1u8 << sym)) == 0) {
                continue;
            }
            let pn = p_nodes[e];
            let pni = pn as usize;
            out.push(EdgePrep {
                edge,
                sym,
                pn,
                cond_ep: cond_ep[e],
                pnp: p_probs[pni],
                sn2: sn2[pni],
            });
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn emit_rect_flat_cached_n<T: TraceElem, const N: usize>(
        outer_edges: &[u32],
        inner_groups: [&[EdgePrep]; N],
        valid_s1: u8,
        symbols: &[u16],
        cond_ep: &[f32],
        p_nodes: &[u32],
        p_probs: &[f32],
        sn1: &[f32],
        em_table: &[f32; 16],
        stride: usize,
        cur_gen: u32,
        flat_cells: &[FlatCell],
        rec0: f32,
        rec1: f32,
        rec2_sum: f32,
        out_states: &mut Vec<T>,
        value_sum: &mut f32,
    ) {
        if outer_edges.is_empty() || inner_groups.iter().all(|g| g.is_empty()) {
            return;
        }
        for &e1_u32 in outer_edges {
            let e1 = e1_u32 as usize;
            let s1 = symbols[e1] as usize;
            if s1 >= 4 || (valid_s1 & (1u8 << s1)) == 0 {
                continue;
            }
            let c1 = cond_ep[e1];
            let pn1 = p_nodes[e1] as usize;
            let pnp1 = p_probs[pn1];
            let a1 = rec1 * sn1[pn1] + rec2_sum * pnp1;
            let b1 = rec1 * pnp1;
            let em_base = s1 << 2;
            let em_row = &em_table[em_base..em_base + 4];
            let row_off = pn1 * stride;
            let row_cells = &flat_cells[row_off..row_off + stride];

            for inner_prep in inner_groups {
                for p2 in inner_prep {
                    let em = em_row[(p2.sym as usize) & 3];
                    if em <= 0.0 {
                        continue;
                    }
                    let cell = row_cells[p2.pn as usize];
                    let v = if cell.stamp == cur_gen { cell.value } else { 0.0 };
                    let ep = c1 * p2.cond_ep * em;
                    let mut fwd_val = ep * (rec0 * v + a1 * p2.pnp + b1 * p2.sn2);
                    if fwd_val < UNDERFLOW_FLOOR {
                        fwd_val = UNDERFLOW_FLOOR;
                    }
                    out_states.push(T::make(e1_u32, p2.edge, fwd_val));
                    *value_sum += fwd_val;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_flat_cached_all<T: TraceElem>(
        all_edges: bool,
        edges_union: &[u32],
        edges1_only: &[u32],
        edges_both: &[u32],
        edges2_only: &[u32],
        prep_all: &[EdgePrep],
        prep1_only: &[EdgePrep],
        prep_both: &[EdgePrep],
        prep2_only: &[EdgePrep],
        valid_s1: u8,
        symbols: &[u16],
        cond_ep: &[f32],
        p_nodes: &[u32],
        p_probs: &[f32],
        sn1: &[f32],
        em_table: &[f32; 16],
        stride: usize,
        cur_gen: u32,
        flat_cells: &[FlatCell],
        rec0: f32,
        rec1: f32,
        rec2_sum: f32,
        out_states: &mut Vec<T>,
    ) -> f32 {
        let mut value_sum = 0.0f32;
        if all_edges {
            Self::emit_rect_flat_cached_n(
                edges_union,
                [prep_all],
                valid_s1,
                symbols,
                cond_ep,
                p_nodes,
                p_probs,
                sn1,
                em_table,
                stride,
                cur_gen,
                flat_cells,
                rec0,
                rec1,
                rec2_sum,
                out_states,
                &mut value_sum,
            );
        } else {
            Self::emit_rect_flat_cached_n(
                edges1_only,
                [prep_both, prep2_only],
                valid_s1,
                symbols,
                cond_ep,
                p_nodes,
                p_probs,
                sn1,
                em_table,
                stride,
                cur_gen,
                flat_cells,
                rec0,
                rec1,
                rec2_sum,
                out_states,
                &mut value_sum,
            );
            Self::emit_rect_flat_cached_n(
                edges_both,
                [prep1_only, prep_both, prep2_only],
                valid_s1,
                symbols,
                cond_ep,
                p_nodes,
                p_probs,
                sn1,
                em_table,
                stride,
                cur_gen,
                flat_cells,
                rec0,
                rec1,
                rec2_sum,
                out_states,
                &mut value_sum,
            );
            Self::emit_rect_flat_cached_n(
                edges2_only,
                [prep1_only, prep_both],
                valid_s1,
                symbols,
                cond_ep,
                p_nodes,
                p_probs,
                sn1,
                em_table,
                stride,
                cur_gen,
                flat_cells,
                rec0,
                rec1,
                rec2_sum,
                out_states,
                &mut value_sum,
            );
        }
        value_sum
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_rect_general_n<const N: usize>(
        outer_edges: &[u32],
        inner_groups: [&[EdgePrep]; N],
        check_ep: bool,
        valid_s1: u8,
        filter_s1: bool,
        symbols: &[u16],
        cond_ep: &[f32],
        p_nodes: &[u32],
        p_probs: &[f32],
        fwd_nodes: &RecombSingleNodes,
        gl: &GlView<'_>,
        marker: usize,
        sample: usize,
        em_cache: &EmCache,
        rec0: f32,
        rec1: f32,
        rec2_sum: f32,
        trace: &mut ForwardTraceArena,
        value_sum: &mut f32,
    ) {
        if outer_edges.is_empty() || inner_groups.iter().all(|g| g.is_empty()) {
            return;
        }
        for &e1_u32 in outer_edges {
            let e1 = e1_u32 as usize;
            let s1 = symbols[e1] as usize;
            if filter_s1 && (s1 >= 4 || (valid_s1 & (1u8 << s1)) == 0) {
                continue;
            }
            let c1 = cond_ep[e1];
            let pn1 = p_nodes[e1] as usize;
            let pnp1 = p_probs[pn1];
            let a1 = rec1 * fwd_nodes.sum_node1_value(pn1) + rec2_sum * pnp1;
            let b1 = rec1 * pnp1;

            for inner_prep in inner_groups {
                for p2 in inner_prep {
                    let em = if check_ep {
                        let e = em_cache.get(gl, marker, sample, s1, p2.sym as usize);
                        if e <= 0.0 {
                            continue;
                        }
                        e
                    } else {
                        1.0
                    };
                    let ep = c1 * p2.cond_ep * em;
                    let pn2 = p2.pn as usize;
                    let v = fwd_nodes.value(pn1, pn2);
                    let mut fwd_val = ep * (rec0 * v + a1 * p2.pnp + b1 * p2.sn2);
                    if fwd_val < UNDERFLOW_FLOOR {
                        fwd_val = UNDERFLOW_FLOOR;
                    }
                    trace.push_state(e1_u32, p2.edge, fwd_val);
                    *value_sum += fwd_val;
                }
            }
        }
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
        trace.reset(n_markers, dag.max_edges());
        fwd_nodes.clear_for_level(dag.n_parent_nodes(0));
        fwd_nodes.sum_update(0, 0, 1.0);

        for (marker, &p_rec) in p_recomb.iter().enumerate().take(n_markers) {
            permitted.set_marker_edges(rdag, marker);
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
            let rec2_sum = rec2 * sum_val;

            let PermittedStates {
                all_edges,
                edges1,
                edges2,
                edges1_only,
                edges_both,
                edges2_only,
                edges_union,
                prep1_only,
                prep_both,
                prep2_only,
                prep_all,
                ..
            } = permitted;

            let max_pairs = if *all_edges {
                edges_union.len() * edges_union.len()
            } else {
                edges1_only.len() * edges2.len()
                    + edges_both.len() * (edges1.len() + edges2_only.len())
                    + edges2_only.len() * edges1.len()
            };
            trace.reserve_states(max_pairs);

            let mut value_sum = 0.0f32;
            let (valid_s1, valid_s2) = if em_cache.use_cache {
                let n_al = gl.n_alleles(marker);
                let mut m1 = 0u8;
                let mut m2 = 0u8;
                for a1 in 0..n_al {
                    let base = a1 << 2;
                    for a2 in 0..n_al {
                        if em_cache.table[base | a2] > 0.0 {
                            m1 |= 1u8 << a1;
                            m2 |= 1u8 << a2;
                        }
                    }
                }
                (m1, m2)
            } else {
                (0, 0)
            };

            let sn2_full = &fwd_nodes.sum_node2_value[..fwd_nodes.n_nodes];
            let need_p1_only = !edges_both.is_empty() || !edges2_only.is_empty();
            let need_p_both =
                !edges1_only.is_empty() || !edges_both.is_empty() || !edges2_only.is_empty();
            let need_p2_only = !edges1_only.is_empty() || !edges_both.is_empty();

            if em_cache.use_cache && valid_s1 != 0 && valid_s2 != 0 && fwd_nodes.is_flat() {
                if *all_edges {
                    Self::build_edge_prep(
                        edges_union,
                        valid_s2,
                        true,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        sn2_full,
                        prep_all,
                    );
                } else {
                    if need_p1_only {
                        Self::build_edge_prep(
                            edges1_only,
                            valid_s2,
                            true,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep1_only,
                        );
                    } else {
                        prep1_only.clear();
                    }
                    if need_p_both {
                        Self::build_edge_prep(
                            edges_both,
                            valid_s2,
                            true,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep_both,
                        );
                    } else {
                        prep_both.clear();
                    }
                    if need_p2_only {
                        Self::build_edge_prep(
                            edges2_only,
                            valid_s2,
                            true,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep2_only,
                        );
                    } else {
                        prep2_only.clear();
                    }
                }
                let stride = fwd_nodes.inner.stride;
                let cur_gen = fwd_nodes.inner.cur_gen;
                let flat_len = fwd_nodes.inner.level_n_nodes * stride;
                let flat_cells = &fwd_nodes.inner.flat_cells[..flat_len];
                let sn1 = &fwd_nodes.sum_node1_value[..fwd_nodes.n_nodes];
                value_sum = if trace.is_u16() {
                    Self::emit_flat_cached_all(
                        *all_edges,
                        edges_union,
                        edges1_only,
                        edges_both,
                        edges2_only,
                        prep_all,
                        prep1_only,
                        prep_both,
                        prep2_only,
                        valid_s1,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        sn1,
                        &em_cache.table,
                        stride,
                        cur_gen,
                        flat_cells,
                        rec0,
                        rec1,
                        rec2_sum,
                        &mut trace.states16,
                    )
                } else {
                    Self::emit_flat_cached_all(
                        *all_edges,
                        edges_union,
                        edges1_only,
                        edges_both,
                        edges2_only,
                        prep_all,
                        prep1_only,
                        prep_both,
                        prep2_only,
                        valid_s1,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        sn1,
                        &em_cache.table,
                        stride,
                        cur_gen,
                        flat_cells,
                        rec0,
                        rec1,
                        rec2_sum,
                        &mut trace.states32,
                    )
                };
            } else if !em_cache.use_cache || (valid_s1 != 0 && valid_s2 != 0) {
                let filter = em_cache.use_cache;
                if *all_edges {
                    Self::build_edge_prep(
                        edges_union,
                        valid_s2,
                        filter,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        sn2_full,
                        prep_all,
                    );
                    Self::emit_rect_general_n(
                        edges_union,
                        [prep_all],
                        true,
                        valid_s1,
                        filter,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                } else {
                    if need_p1_only {
                        Self::build_edge_prep(
                            edges1_only,
                            valid_s2,
                            filter,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep1_only,
                        );
                    } else {
                        prep1_only.clear();
                    }
                    if need_p_both {
                        Self::build_edge_prep(
                            edges_both,
                            valid_s2,
                            filter,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep_both,
                        );
                    } else {
                        prep_both.clear();
                    }
                    if need_p2_only {
                        Self::build_edge_prep(
                            edges2_only,
                            valid_s2,
                            filter,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep2_only,
                        );
                    } else {
                        prep2_only.clear();
                    }
                    Self::emit_rect_general_n(
                        edges1_only,
                        [prep_both, prep2_only],
                        true,
                        valid_s1,
                        filter,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                    Self::emit_rect_general_n(
                        edges_both,
                        [prep1_only, prep_both, prep2_only],
                        true,
                        valid_s1,
                        filter,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                    Self::emit_rect_general_n(
                        edges2_only,
                        [prep1_only, prep_both],
                        true,
                        valid_s1,
                        filter,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                }
            }

            if trace.cur_offset() == start {
                // Unmasked fallback (em_prob = 1.0) using unfiltered edges when all em_prob <= 0.0.
                if *all_edges {
                    Self::build_edge_prep(
                        edges_union,
                        0,
                        false,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        sn2_full,
                        prep_all,
                    );
                    Self::emit_rect_general_n(
                        edges_union,
                        [prep_all],
                        false,
                        0,
                        false,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                } else {
                    if need_p1_only {
                        Self::build_edge_prep(
                            edges1_only,
                            0,
                            false,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep1_only,
                        );
                    } else {
                        prep1_only.clear();
                    }
                    if need_p_both {
                        Self::build_edge_prep(
                            edges_both,
                            0,
                            false,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep_both,
                        );
                    } else {
                        prep_both.clear();
                    }
                    if need_p2_only {
                        Self::build_edge_prep(
                            edges2_only,
                            0,
                            false,
                            symbols,
                            cond_ep,
                            p_nodes,
                            p_probs,
                            sn2_full,
                            prep2_only,
                        );
                    } else {
                        prep2_only.clear();
                    }
                    Self::emit_rect_general_n(
                        edges1_only,
                        [prep_both, prep2_only],
                        false,
                        0,
                        false,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                    Self::emit_rect_general_n(
                        edges_both,
                        [prep1_only, prep_both, prep2_only],
                        false,
                        0,
                        false,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                    Self::emit_rect_general_n(
                        edges2_only,
                        [prep1_only, prep_both],
                        false,
                        0,
                        false,
                        symbols,
                        cond_ep,
                        p_nodes,
                        p_probs,
                        fwd_nodes,
                        gl,
                        marker,
                        sample,
                        &em_cache,
                        rec0,
                        rec1,
                        rec2_sum,
                        trace,
                        &mut value_sum,
                    );
                }
            }

            let end = trace.cur_offset();
            trace.finish_level_unnormalized(value_sum);
            fwd_nodes.clear_for_level(dag.n_child_nodes(marker));
            let c_nodes = dag.edge_child_node_slice(marker);
            if trace.is_u16() {
                fwd_nodes.normalize_and_sum_update_trace(
                    &mut trace.states16[start..end],
                    value_sum,
                    c_nodes,
                );
            } else {
                fwd_nodes.normalize_and_sum_update_trace(
                    &mut trace.states32[start..end],
                    value_sum,
                    c_nodes,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update_backward_parents<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        em_cache: &EmCache,
        level_states: &[T],
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        marker: usize,
        sample: usize,
        inv_bwd: f32,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let symbols = dag.edge_symbol_slice(marker);
        let e_probs = dag.edge_prob_slice(marker);
        let p_nodes = dag.edge_parent_node_slice(marker);

        let n_gt = gl.n_genotypes(marker);
        if scratch.gt_scratch.len() < n_gt {
            scratch.gt_scratch.resize(n_gt, 0.0);
        }
        scratch.gt_scratch[..n_gt].fill(0.0);

        let mut gt_probs_sum = 0.0f32;
        let is_hemi = gl.is_hemi_haploid(marker, sample);
        if marker == 0 {
            if n_gt == 3 && !is_hemi {
                let mut gt0 = 0.0f32;
                let mut gt1 = 0.0f32;
                let mut gt2 = 0.0f32;
                for (&ts, &bwd_raw) in level_states.iter().zip(scratch.bwd_scratch.iter()) {
                    let bv_norm = bwd_raw * inv_bwd;
                    let state_prob = ts.val() * bv_norm;
                    let idx = symbols[ts.e1()] as usize + symbols[ts.e2()] as usize;
                    match idx {
                        0 => gt0 += state_prob,
                        1 => gt1 += state_prob,
                        _ => gt2 += state_prob,
                    }
                    gt_probs_sum += state_prob;
                }
                scratch.gt_scratch[0] = gt0;
                scratch.gt_scratch[1] = gt1;
                scratch.gt_scratch[2] = gt2;
            } else {
                for (&ts, &bwd_raw) in level_states.iter().zip(scratch.bwd_scratch.iter()) {
                    let bv_norm = bwd_raw * inv_bwd;
                    let s1 = symbols[ts.e1()] as usize;
                    let s2 = symbols[ts.e2()] as usize;
                    let state_prob = ts.val() * bv_norm;
                    let gt_idx = if is_hemi {
                        genotype_index(s1, s1)
                    } else {
                        genotype_index(s1, s2)
                    };
                    scratch.gt_scratch[gt_idx] += state_prob;
                    gt_probs_sum += state_prob;
                }
            }
            gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch, is_hemi);
            return;
        }

        if bwd_nodes.is_flat() && em_cache.use_cache {
            let n_nodes = bwd_nodes.n_nodes;
            let stride = bwd_nodes.inner.stride;
            let cur_gen = bwd_nodes.inner.cur_gen;
            let len = bwd_nodes.inner.level_n_nodes * stride;
            let flat_cells = &mut bwd_nodes.inner.flat_cells[..len];
            let s1_sum = &mut bwd_nodes.sum_node1_value[..n_nodes];
            let s2_sum = &mut bwd_nodes.sum_node2_value[..n_nodes];
            let mut sum_val = bwd_nodes.sum_value;
            let mut size = bwd_nodes.inner.size;

            let mut last_e1 = u32::MAX;
            let mut pn1 = 0usize;
            let mut sym1 = 0usize;
            let mut ep1 = 0.0f32;
            let mut row_off = 0usize;
            let mut em_base = 0usize;

            if n_gt == 3 && !is_hemi {
                let mut gt0 = 0.0f32;
                let mut gt1 = 0.0f32;
                let mut gt2 = 0.0f32;
                for (&ts, &bwd_raw) in level_states.iter().zip(scratch.bwd_scratch.iter()) {
                    let e1_u32 = ts.e1_u32();
                    if e1_u32 != last_e1 {
                        last_e1 = e1_u32;
                        let e1 = e1_u32 as usize;
                        pn1 = p_nodes[e1] as usize;
                        sym1 = symbols[e1] as usize;
                        ep1 = e_probs[e1];
                        row_off = pn1 * stride;
                        em_base = (sym1 & 3) << 2;
                    }
                    let e2 = ts.e2();
                    let sym2 = symbols[e2] as usize;
                    let bv_norm = bwd_raw * inv_bwd;
                    let state_prob = ts.val() * bv_norm;
                    match sym1 + sym2 {
                        0 => gt0 += state_prob,
                        1 => gt1 += state_prob,
                        _ => gt2 += state_prob,
                    }
                    gt_probs_sum += state_prob;

                    let em_prob = em_cache.table[em_base | (sym2 & 3)];
                    let mut next_base = em_prob * bv_norm * ep1 * e_probs[e2];
                    if next_base < UNDERFLOW_FLOOR && bv_norm > 0.0 {
                        next_base = UNDERFLOW_FLOOR;
                    }
                    if next_base > 0.0 {
                        let pn2 = p_nodes[e2] as usize;
                        s1_sum[pn1] += next_base;
                        s2_sum[pn2] += next_base;
                        sum_val += next_base;
                        let cell = &mut flat_cells[row_off + pn2];
                        if cell.stamp != cur_gen {
                            cell.stamp = cur_gen;
                            cell.value = next_base;
                            size += 1;
                        } else {
                            cell.value += next_base;
                        }
                    }
                }
                scratch.gt_scratch[0] = gt0;
                scratch.gt_scratch[1] = gt1;
                scratch.gt_scratch[2] = gt2;
            } else {
                for (&ts, &bwd_raw) in level_states.iter().zip(scratch.bwd_scratch.iter()) {
                    let e1_u32 = ts.e1_u32();
                    if e1_u32 != last_e1 {
                        last_e1 = e1_u32;
                        let e1 = e1_u32 as usize;
                        pn1 = p_nodes[e1] as usize;
                        sym1 = symbols[e1] as usize;
                        ep1 = e_probs[e1];
                        row_off = pn1 * stride;
                        em_base = (sym1 & 3) << 2;
                    }
                    let e2 = ts.e2();
                    let sym2 = symbols[e2] as usize;
                    let bv_norm = bwd_raw * inv_bwd;
                    let state_prob = ts.val() * bv_norm;
                    let gt_idx = if is_hemi {
                        genotype_index(sym1, sym1)
                    } else {
                        genotype_index(sym1, sym2)
                    };
                    scratch.gt_scratch[gt_idx] += state_prob;
                    gt_probs_sum += state_prob;

                    let em_prob = em_cache.table[em_base | (sym2 & 3)];
                    let mut next_base = em_prob * bv_norm * ep1 * e_probs[e2];
                    if next_base < UNDERFLOW_FLOOR && bv_norm > 0.0 {
                        next_base = UNDERFLOW_FLOOR;
                    }
                    if next_base > 0.0 {
                        let pn2 = p_nodes[e2] as usize;
                        s1_sum[pn1] += next_base;
                        s2_sum[pn2] += next_base;
                        sum_val += next_base;
                        let cell = &mut flat_cells[row_off + pn2];
                        if cell.stamp != cur_gen {
                            cell.stamp = cur_gen;
                            cell.value = next_base;
                            size += 1;
                        } else {
                            cell.value += next_base;
                        }
                    }
                }
            }
            bwd_nodes.sum_value = sum_val;
            bwd_nodes.inner.size = size;
        } else {
            for (&ts, &bwd_raw) in level_states.iter().zip(scratch.bwd_scratch.iter()) {
                let bv_norm = bwd_raw * inv_bwd;
                let e1 = ts.e1();
                let e2 = ts.e2();
                let s1 = symbols[e1] as usize;
                let s2 = symbols[e2] as usize;
                let gt_idx = if is_hemi {
                    genotype_index(s1, s1)
                } else {
                    genotype_index(s1, s2)
                };
                let state_prob = ts.val() * bv_norm;
                scratch.gt_scratch[gt_idx] += state_prob;
                gt_probs_sum += state_prob;

                let em_prob = em_cache.get(gl, marker, sample, s1, s2);
                let mut next_base = em_prob * bv_norm * e_probs[e1] * e_probs[e2];
                if next_base < UNDERFLOW_FLOOR && bv_norm > 0.0 {
                    next_base = UNDERFLOW_FLOOR;
                }
                if next_base > 0.0 {
                    bwd_nodes.sum_update(p_nodes[e1] as usize, p_nodes[e2] as usize, next_base);
                }
            }
        }

        gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch, is_hemi);
    }

    #[allow(clippy::too_many_arguments)]
    fn set_initial_backward_values_with_em<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        em_cache: &EmCache,
        level_states: &[T],
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        last_marker: usize,
        sample: usize,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let size = level_states.len();
        let bwd_val = 1.0 / (size as f32);
        bwd_nodes.clear_for_level(dag.n_parent_nodes(last_marker));

        let symbols = dag.edge_symbol_slice(last_marker);
        let e_probs = dag.edge_prob_slice(last_marker);
        let p_nodes = dag.edge_parent_node_slice(last_marker);

        let n_gt = gl.n_genotypes(last_marker);
        if scratch.gt_scratch.len() < n_gt {
            scratch.gt_scratch.resize(n_gt, 0.0);
        }
        scratch.gt_scratch[..n_gt].fill(0.0);

        let mut gt_probs_sum = 0.0f32;
        let is_hemi = gl.is_hemi_haploid(last_marker, sample);
        for &ts in level_states {
            let e1 = ts.e1();
            let e2 = ts.e2();
            let s1 = symbols[e1] as usize;
            let s2 = symbols[e2] as usize;
            let gt_idx = if is_hemi {
                genotype_index(s1, s1)
            } else {
                genotype_index(s1, s2)
            };
            let state_prob = ts.val();
            scratch.gt_scratch[gt_idx] += state_prob;
            gt_probs_sum += state_prob;

            if last_marker > 0 {
                let em_prob = em_cache.get(gl, last_marker, sample, s1, s2);
                let mut next_base = em_prob * bwd_val * e_probs[e1] * e_probs[e2];
                if next_base < UNDERFLOW_FLOOR {
                    next_base = UNDERFLOW_FLOOR;
                }
                bwd_nodes.sum_update(p_nodes[e1] as usize, p_nodes[e2] as usize, next_base);
            }
        }

        gt_sink.write_marker(
            gl,
            last_marker,
            gt_probs_sum,
            n_gt,
            &scratch.gt_scratch,
            is_hemi,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn set_backward_values_with_em<T: TraceElem>(
        rdag: &RestrictedDag,
        gl: &GlView<'_>,
        p_recomb: &[f32],
        em_cache: &EmCache,
        level_states: &[T],
        bwd_nodes: &mut RecombSingleNodes,
        scratch: &mut BackwardScratch,
        marker: usize,
        sample: usize,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let dag = rdag.dag();
        let size = level_states.len();
        scratch.bwd_scratch.resize(size, 0.0);

        let p_rec = p_recomb[marker + 1];
        let rec0 = (1.0 - p_rec) * (1.0 - p_rec);
        let rec1 = p_rec * (1.0 - p_rec);
        let rec2 = p_rec * p_rec;

        let c_nodes = dag.edge_child_node_slice(marker);
        let inv_cp = dag.inv_parent_prob_slice(marker + 1);
        let rec2_sum = rec2 * bwd_nodes.sum_value();
        let n_child = inv_cp.len();
        scratch.bwd_scaled_s2.resize(n_child, 0.0);
        for (dst, (&s2_val, &inv2)) in scratch.bwd_scaled_s2[..n_child]
            .iter_mut()
            .zip(bwd_nodes.sum_node2_value[..n_child].iter().zip(inv_cp.iter()))
        {
            *dst = rec1 * s2_val * inv2;
        }

        let mut bwd_sum = 0.0f32;
        if bwd_nodes.is_flat() {
            let stride = bwd_nodes.inner.stride;
            let cur_gen = bwd_nodes.inner.cur_gen;
            let flat_len = bwd_nodes.inner.level_n_nodes * stride;
            let flat_cells = &bwd_nodes.inner.flat_cells[..flat_len];
            let bwd_s1 = &bwd_nodes.sum_node1_value[..n_child];
            let scaled_s2 = &scratch.bwd_scaled_s2[..n_child];

            let mut last_e1 = u32::MAX;
            let mut row_off = 0usize;
            let mut rec0_inv1 = 0.0f32;
            let mut base1 = 0.0f32;
            for (dst, &ts) in scratch.bwd_scratch[..size]
                .iter_mut()
                .zip(level_states.iter())
            {
                let e1_u32 = ts.e1_u32();
                if e1_u32 != last_e1 {
                    last_e1 = e1_u32;
                    let c1 = c_nodes[e1_u32 as usize] as usize;
                    let inv1 = inv_cp[c1];
                    row_off = c1 * stride;
                    rec0_inv1 = rec0 * inv1;
                    base1 = rec1 * bwd_s1[c1] * inv1 + rec2_sum;
                }
                let c2 = c_nodes[ts.e2()] as usize;
                let cell = flat_cells[row_off + c2];
                let cell_val = if cell.stamp == cur_gen { cell.value } else { 0.0 };
                let bv = rec0_inv1 * inv_cp[c2] * cell_val + base1 + scaled_s2[c2];
                *dst = bv;
                bwd_sum += bv;
            }
        } else {
            let scaled_s2 = &scratch.bwd_scaled_s2[..n_child];
            let mut last_e1 = u32::MAX;
            let mut c1 = 0usize;
            let mut rec0_inv1 = 0.0f32;
            let mut base1 = 0.0f32;
            for (dst, &ts) in scratch.bwd_scratch[..size]
                .iter_mut()
                .zip(level_states.iter())
            {
                let e1_u32 = ts.e1_u32();
                if e1_u32 != last_e1 {
                    last_e1 = e1_u32;
                    c1 = c_nodes[e1_u32 as usize] as usize;
                    let inv1 = inv_cp[c1];
                    rec0_inv1 = rec0 * inv1;
                    base1 = rec1 * bwd_nodes.sum_node1_value(c1) * inv1 + rec2_sum;
                }
                let c2 = c_nodes[ts.e2()] as usize;
                let bv = rec0_inv1 * inv_cp[c2] * bwd_nodes.value(c1, c2) + base1 + scaled_s2[c2];
                *dst = bv;
                bwd_sum += bv;
            }
        }
        bwd_nodes.clear_for_level(dag.n_parent_nodes(marker));

        if bwd_sum <= 0.0 {
            let n_gt = gl.n_genotypes(marker);
            if scratch.gt_scratch.len() < n_gt {
                scratch.gt_scratch.resize(n_gt, 0.0);
            }
            gt_sink.write_marker(
                gl,
                marker,
                0.0,
                n_gt,
                &scratch.gt_scratch,
                gl.is_hemi_haploid(marker, sample),
            );
            return;
        }

        Self::update_backward_parents(
            rdag,
            gl,
            em_cache,
            level_states,
            bwd_nodes,
            scratch,
            marker,
            sample,
            1.0 / bwd_sum,
            gt_sink,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{GlMatrix, MarkerTable, SampleTable};
    use crate::gl::dag::MergeableDag;
    use crate::gl::single_baum::TraceState;
    use std::sync::Arc;

    #[test]
    fn permitted_states_partition_matches_materialized_set_marker_pairs() {
        let n_markers = 60;
        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(0, ((m + 1) * 1000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(mt);
        let n_samples = 10;
        let mut rng = fastrand::Rng::with_seed(13579);
        let mut hap_pairs = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let a1: Vec<u8> = (0..n_markers).map(|_| rng.u8(0..2)).collect();
            let a2: Vec<u8> = (0..n_markers).map(|_| rng.u8(0..2)).collect();
            hap_pairs.push(HapPair::new(s, a1, a2));
        }
        let weights = vec![1.0f32; 2 * n_samples];
        let dag = MergeableDag::from_hap_pairs(markers, &hap_pairs, None, &weights, 0.8, 500, false)
            .unwrap();
        let rdag = RestrictedDag::new(dag, &hap_pairs, None, false, 0.07, 0.13);

        for sample in 0..n_samples {
            let mut p_mat = rdag.single_states(sample);
            let mut p_part = rdag.single_states(sample);
            for m in 0..n_markers {
                let mut expected = p_mat.set_marker(&rdag, m).to_vec();
                p_part.set_marker_edges(&rdag, m);
                let mut actual = Vec::with_capacity(expected.len());
                for &e1 in &p_part.edges1_only {
                    for &e2 in &p_part.edges_both {
                        actual.push((e1, e2));
                    }
                    for &e2 in &p_part.edges2_only {
                        actual.push((e1, e2));
                    }
                }
                for &e1 in &p_part.edges_both {
                    for &e2 in &p_part.edges1_only {
                        actual.push((e1, e2));
                    }
                    for &e2 in &p_part.edges_both {
                        actual.push((e1, e2));
                    }
                    for &e2 in &p_part.edges2_only {
                        actual.push((e1, e2));
                    }
                }
                for &e1 in &p_part.edges2_only {
                    for &e2 in &p_part.edges1_only {
                        actual.push((e1, e2));
                    }
                    for &e2 in &p_part.edges_both {
                        actual.push((e1, e2));
                    }
                }
                assert_eq!(actual.len(), expected.len(), "sample={sample} marker={m} count mismatch");
                expected.sort_unstable();
                actual.sort_unstable();
                actual.dedup();
                assert_eq!(actual, expected, "sample={sample} marker={m} pair set mismatch");
            }
        }
    }

    #[test]
    fn forward_trace_arena_u16_matches_u32_in_single_and_recomb_baum() {
        let n_markers = 32;
        let n_samples = 8;
        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(0, ((m + 1) * 1000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(mt);
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("T{i}")).collect()).unwrap(),
        );
        let mut rng = fastrand::Rng::with_seed(424242);
        let mut gl_builder = GlMatrix::builder(markers.clone(), samples.clone());
        let mut hap_pairs = Vec::with_capacity(n_samples);
        for _ in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            for s in 0..n_samples {
                let g = rng.usize(0..3);
                for gt in 0..3 {
                    pls[s * 3 + gt] = if gt == g { 0 } else { 20 };
                }
            }
            gl_builder.push_marker_pls(&pls).unwrap();
        }
        for s in 0..n_samples {
            let a1: Vec<u8> = (0..n_markers).map(|_| rng.u8(0..2)).collect();
            let a2: Vec<u8> = (0..n_markers).map(|_| rng.u8(0..2)).collect();
            hap_pairs.push(HapPair::new(s, a1, a2));
        }
        let gl = gl_builder.build().unwrap();
        let gl_view = GlView::new(&gl);
        let weights = vec![1.0f32; 2 * n_samples];
        let dag = MergeableDag::from_hap_pairs(markers, &hap_pairs, None, &weights, 0.8, 500, false)
            .unwrap();
        let p_recomb = vec![0.02f32; n_markers];
        let rdag = RestrictedDag::new(dag, &hap_pairs, None, false, 0.07, 0.13);

        let mut permitted = rdag.single_states(0);
        let mut state16 = RecombSamplingState::new(9876, 4, n_markers);
        let mut state32 = RecombSamplingState::new(9876, 4, n_markers);
        let mut trace16 = ForwardTraceArena::new(n_markers);
        let mut trace32 = ForwardTraceArena::new(n_markers);
        let mut fwd_nodes = RecombSingleNodes::new(rdag.dag().max_nodes());
        let mut bwd_nodes = RecombSingleNodes::new(rdag.dag().max_nodes());
        let mut bwd_scratch = BackwardScratch::default();
        let total_gt = gl_view.total_genotypes();
        let offsets: Vec<usize> = (0..=n_markers).map(|m| m * 3).collect();
        let mut gp16 = vec![0.0f64; total_gt];
        let mut gp32 = vec![0.0f64; total_gt];

        RecombSingleBaum::run_with_buffers(
            &rdag,
            &gl_view,
            &p_recomb,
            0,
            4,
            &mut permitted,
            &mut state16,
            &mut trace16,
            &mut fwd_nodes,
            &mut bwd_nodes,
            &mut bwd_scratch,
            GtProbSink::WriteF64 {
                dst: &mut gp16,
                offsets: &offsets,
            },
        );
        assert!(trace16.is_u16());

        // Compare by verifying TraceElem round-trip & identical u32-forced backward pass from trace32
        trace32.reset(n_markers, (u16::MAX as usize) + 1);
        assert!(!trace32.is_u16());
        trace32.level_offsets.clone_from(&trace16.level_offsets);
        trace32.fwd_value_sums.clone_from(&trace16.fwd_value_sums);
        trace32.states32 = trace16
            .states16
            .iter()
            .map(|&s| TraceState {
                e1: s.e1 as u32,
                e2: s.e2 as u32,
                val: s.val,
            })
            .collect();
        RecombSingleBaum::run_backward_sample_and_gp(
            &rdag,
            &gl_view,
            &p_recomb,
            0,
            4,
            &trace32,
            &mut state32,
            &mut bwd_nodes,
            &mut bwd_scratch,
            &mut GtProbSink::WriteF64 {
                dst: &mut gp32,
                offsets: &offsets,
            },
        );
        assert_eq!(state16.alleles1, state32.alleles1);
        assert_eq!(state16.alleles2, state32.alleles2);
        assert_eq!(gp16, gp32);
    }
}
