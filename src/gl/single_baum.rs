//! `SingleNodes`, `ForwardTraceArena`, and `SingleBaum`
//! matching `beagle4/sample/{SingleNodes,SingleBaumLevel,SingleBaum}.java`.

use crate::core::genotype_index;
use crate::gl::consensus::HapPair;
use crate::gl::dag::{Dag, ImmutableLevelSlices};
use crate::gl::gl_view::GlView;

const INITIAL_LEVEL_CAPACITY: usize = 400;
const UNDERFLOW_FLOOR: f32 = 100.0 * f32::MIN_POSITIVE;
const FLAT_NODE_LIMIT: usize = 768;
const HASH_INIT_CAPACITY: usize = 1usize << 10;
#[inline]
fn adaptive_beam_rel_cutoff(n_active: usize) -> f32 {
    match n_active {
        0..=1 => 0.0,
        2..=32 => 1e-12,
        33..=128 => 1e-8,
        _ => 1e-6,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FlatCell {
    pub(crate) stamp: u32,
    pub(crate) value: f32,
}

#[derive(Debug, Clone, Copy)]
struct FlatNodePair {
    node1: u16,
    node2: u16,
    idx: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct HashSlot {
    stamp: u32,
    node1: u32,
    node2: u32,
    value: f32,
}

#[derive(Debug, Clone, Copy)]
struct HashEntry {
    node1: u32,
    node2: u32,
    slot: u32,
}

/// Lookup table storing ordered DAG node pairs `(node1, node2)` and accumulated
/// probability mass (`beagle4/sample/SingleNodes.java`).
///
/// Uses a generation-stamped flat lookup table + compact active-pair list when
/// level `n_nodes <= 768`, and falls back to a generation-stamped open-addressed
/// hash table with linear probing otherwise.
#[derive(Debug, Clone)]
pub struct SingleNodes {
    pub(crate) use_flat: bool,
    pub(crate) level_n_nodes: usize,
    pub(crate) stride: usize,
    pub(crate) cur_gen: u32,
    pub(crate) flat_cells: Vec<FlatCell>,
    flat_entries: Vec<FlatNodePair>,
    pub(crate) size: usize,
    /// Running maximum cell value maintained by `SingleNodes` methods (not updated by `RecombSingleNodes` direct `flat_cells` writes).
    max_val: f32,
    hash_capacity: usize,
    rehash_threshold: usize,
    hash_gen: u32,
    hash_slots: Vec<HashSlot>,
    hash_entries: Vec<HashEntry>,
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
        let (stride, flat_cells, hash_capacity, hash_slots) = if use_flat {
            let needed = n_nodes * n_nodes;
            (
                n_nodes,
                vec![FlatCell::default(); needed],
                0usize,
                Vec::new(),
            )
        } else {
            (
                0usize,
                Vec::new(),
                HASH_INIT_CAPACITY,
                vec![HashSlot::default(); HASH_INIT_CAPACITY],
            )
        };
        let rehash_threshold = hash_capacity / 2;
        Self {
            use_flat,
            level_n_nodes: if use_flat { n_nodes } else { 0 },
            stride,
            cur_gen: 1,
            flat_cells,
            flat_entries: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
            size: 0,
            max_val: 0.0,
            hash_capacity,
            rehash_threshold,
            hash_gen: 1,
            hash_slots,
            hash_entries: Vec::with_capacity(INITIAL_LEVEL_CAPACITY),
        }
    }

    fn ensure_hash_allocated(&mut self) {
        if self.hash_capacity == 0 {
            self.hash_capacity = HASH_INIT_CAPACITY;
            self.rehash_threshold = HASH_INIT_CAPACITY / 2;
            self.hash_gen = 1;
            self.hash_slots = vec![HashSlot::default(); HASH_INIT_CAPACITY];
        }
    }

    #[inline]
    fn hash_idx(node1: u32, node2: u32, mask: usize) -> usize {
        let key = ((node1 as u64) << 32) | (node2 as u64);
        ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & mask
    }

    fn rehash(&mut self) {
        let new_cap = self.hash_capacity * 2;
        let old_slots = std::mem::replace(&mut self.hash_slots, vec![HashSlot::default(); new_cap]);
        self.hash_capacity = new_cap;
        self.rehash_threshold = new_cap / 2;
        self.hash_gen = 1;
        let mask = new_cap - 1;

        for entry in &mut self.hash_entries {
            let val = old_slots[entry.slot as usize].value;
            let mut idx = Self::hash_idx(entry.node1, entry.node2, mask);
            while self.hash_slots[idx].stamp == 1 {
                idx = (idx + 1) & mask;
            }
            self.hash_slots[idx] = HashSlot {
                stamp: 1,
                node1: entry.node1,
                node2: entry.node2,
                value: val,
            };
            entry.slot = idx as u32;
        }
    }

    #[inline]
    pub fn sum_update(&mut self, node1: usize, node2: usize, value: f32) {
        debug_assert!(value > 0.0 && value.is_finite());
        if self.use_flat {
            debug_assert!(node1 < self.level_n_nodes && node2 < self.level_n_nodes);
            let idx = node1 * self.stride + node2;
            let cell = &mut self.flat_cells[idx];
            if cell.stamp != self.cur_gen {
                cell.stamp = self.cur_gen;
                cell.value = value;
                if value > self.max_val {
                    self.max_val = value;
                }
                let entry = FlatNodePair {
                    node1: node1 as u16,
                    node2: node2 as u16,
                    idx: idx as u32,
                };
                if self.size < self.flat_entries.len() {
                    self.flat_entries[self.size] = entry;
                } else {
                    self.flat_entries.push(entry);
                }
                self.size += 1;
            } else {
                let new_val = cell.value + value;
                cell.value = new_val;
                if new_val > self.max_val {
                    self.max_val = new_val;
                }
            }
            return;
        }
        let n1 = node1 as u32;
        let n2 = node2 as u32;
        let mask = self.hash_capacity - 1;
        let cur_gen = self.hash_gen;
        let mut idx = Self::hash_idx(n1, n2, mask);
        loop {
            let s = &mut self.hash_slots[idx];
            if s.stamp != cur_gen {
                *s = HashSlot {
                    stamp: cur_gen,
                    node1: n1,
                    node2: n2,
                    value,
                };
                if value > self.max_val {
                    self.max_val = value;
                }
                self.hash_entries.push(HashEntry {
                    node1: n1,
                    node2: n2,
                    slot: idx as u32,
                });
                self.size += 1;
                if self.size >= self.rehash_threshold {
                    self.rehash();
                }
                return;
            }
            if s.node1 == n1 && s.node2 == n2 {
                let new_val = s.value + value;
                s.value = new_val;
                if new_val > self.max_val {
                    self.max_val = new_val;
                }
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub(crate) fn max_value(&self) -> f32 {
        self.max_val
    }

    #[inline]
    pub fn enum_node1(&self, idx: usize) -> usize {
        if self.use_flat {
            self.flat_entries[idx].node1 as usize
        } else {
            self.hash_entries[idx].node1 as usize
        }
    }

    #[inline]
    pub fn enum_node2(&self, idx: usize) -> usize {
        if self.use_flat {
            self.flat_entries[idx].node2 as usize
        } else {
            self.hash_entries[idx].node2 as usize
        }
    }

    #[inline]
    pub fn enum_value(&self, idx: usize) -> f32 {
        if self.use_flat {
            self.flat_cells[self.flat_entries[idx].idx as usize].value
        } else {
            self.hash_slots[self.hash_entries[idx].slot as usize].value
        }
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
        if self.use_flat {
            let stride = self.stride;
            let cur_gen = self.cur_gen;
            let len = self.level_n_nodes * stride;
            let flat_cells = &mut self.flat_cells[..len];
            let flat_entries = &mut self.flat_entries;
            let start_len = self.size;
            let needed = start_len + states.len();
            if flat_entries.len() < needed {
                flat_entries.resize(
                    needed,
                    FlatNodePair {
                        node1: 0,
                        node2: 0,
                        idx: 0,
                    },
                );
            }
            let entries_slice = &mut flat_entries[start_len..needed];
            let mut added = 0usize;
            let mut max_val = self.max_val;
            if do_norm {
                for ts in states.iter_mut() {
                    let e1 = ts.e1();
                    let e2 = ts.e2();
                    let v = ts.val() * inv;
                    ts.set_val(v);
                    let cn1 = c_nodes[e1] as usize;
                    let cn2 = c_nodes[e2] as usize;
                    let idx = cn1 * stride + cn2;
                    let cell = &mut flat_cells[idx];
                    let is_new = cell.stamp != cur_gen;
                    let prev = if is_new { 0.0 } else { cell.value };
                    let new_val = prev + v;
                    cell.stamp = cur_gen;
                    cell.value = new_val;
                    if new_val > max_val {
                        max_val = new_val;
                    }
                    entries_slice[added] = FlatNodePair {
                        node1: cn1 as u16,
                        node2: cn2 as u16,
                        idx: idx as u32,
                    };
                    added += usize::from(is_new);
                }
            } else {
                for &ts in states.iter() {
                    let v = ts.val();
                    let cn1 = c_nodes[ts.e1()] as usize;
                    let cn2 = c_nodes[ts.e2()] as usize;
                    let idx = cn1 * stride + cn2;
                    let cell = &mut flat_cells[idx];
                    let is_new = cell.stamp != cur_gen;
                    let prev = if is_new { 0.0 } else { cell.value };
                    let new_val = prev + v;
                    cell.stamp = cur_gen;
                    cell.value = new_val;
                    if new_val > max_val {
                        max_val = new_val;
                    }
                    entries_slice[added] = FlatNodePair {
                        node1: cn1 as u16,
                        node2: cn2 as u16,
                        idx: idx as u32,
                    };
                    added += usize::from(is_new);
                }
            }
            self.size = start_len + added;
            self.max_val = max_val;
        } else {
            for ts in states.iter_mut() {
                let e1 = ts.e1();
                let e2 = ts.e2();
                let v = if do_norm {
                    let nv = ts.val() * inv;
                    ts.set_val(nv);
                    nv
                } else {
                    ts.val()
                };
                self.sum_update(c_nodes[e1] as usize, c_nodes[e2] as usize, v);
            }
        }
    }

    #[inline]
    pub fn value(&self, node1: usize, node2: usize) -> f32 {
        if self.use_flat {
            if node1 >= self.level_n_nodes || node2 >= self.level_n_nodes {
                return 0.0;
            }
            let idx = node1 * self.stride + node2;
            let cell = self.flat_cells[idx];
            if cell.stamp == self.cur_gen {
                cell.value
            } else {
                0.0
            }
        } else {
            let n1 = node1 as u32;
            let n2 = node2 as u32;
            let mask = self.hash_capacity - 1;
            let cur_gen = self.hash_gen;
            let mut idx = Self::hash_idx(n1, n2, mask);
            loop {
                let s = &self.hash_slots[idx];
                if s.stamp != cur_gen {
                    return 0.0;
                }
                if s.node1 == n1 && s.node2 == n2 {
                    return s.value;
                }
                idx = (idx + 1) & mask;
            }
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.max_val = 0.0;
        if self.use_flat {
            self.size = 0;
            self.advance_flat_gen();
        } else {
            self.hash_entries.clear();
            self.size = 0;
            self.advance_hash_gen();
        }
    }

    #[inline]
    fn advance_flat_gen(&mut self) {
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for cell in &mut self.flat_cells {
                cell.stamp = 0;
            }
            self.cur_gen = 1;
        }
    }

    #[inline]
    fn advance_hash_gen(&mut self) {
        self.hash_gen = self.hash_gen.wrapping_add(1);
        if self.hash_gen == 0 {
            for slot in &mut self.hash_slots {
                slot.stamp = 0;
            }
            self.hash_gen = 1;
        }
    }

    #[inline]
    pub(crate) fn for_each_active_pair(&self, mut f: impl FnMut(usize, usize)) {
        if self.use_flat {
            for e in &self.flat_entries[..self.size] {
                f(e.node1 as usize, e.node2 as usize);
            }
        } else {
            for e in &self.hash_entries {
                f(e.node1 as usize, e.node2 as usize);
            }
        }
    }

    /// Clears all entries and configures flat-table mode when `n_nodes <= 768`,
    /// reusing allocations across levels and samples.
    #[inline]
    pub fn clear_for_level(&mut self, n_nodes: usize) {
        self.hash_entries.clear();
        self.size = 0;
        self.max_val = 0.0;

        if n_nodes <= FLAT_NODE_LIMIT {
            let stride = n_nodes.max(1);
            let needed = stride * stride;
            if self.flat_cells.len() < needed {
                self.flat_cells.resize(needed, FlatCell::default());
            }
            self.use_flat = true;
            self.level_n_nodes = stride;
            self.stride = stride;
            self.advance_flat_gen();
        } else {
            self.use_flat = false;
            self.level_n_nodes = n_nodes;
            self.ensure_hash_allocated();
            self.advance_hash_gen();
        }
    }
}

/// Stack-resident 4x4 emission likelihood cache for `<= 4` alleles.
pub(crate) struct EmCache {
    pub(crate) use_cache: bool,
    pub(crate) table: [f32; 16],
}

impl EmCache {
    #[inline]
    pub(crate) fn new(gl: &GlView<'_>, marker: usize, sample: usize) -> Self {
        let n_al = gl.n_alleles(marker);
        let mut table = [0.0f32; 16];
        if n_al == 2
            && let Some([g00, g01, g10, g11]) = gl.biallelic_gl_4(marker, sample)
        {
            table[0] = g00;
            table[1] = g01;
            table[4] = g10;
            table[5] = g11;
            return Self {
                use_cache: true,
                table,
            };
        }
        let use_cache = n_al <= 4;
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

/// Stack-resident haploid emission likelihood cache for `<= 4` alleles.
pub(crate) struct HapEmCache {
    pub(crate) use_cache: bool,
    pub(crate) table: [f32; 4],
}

impl HapEmCache {
    #[inline]
    pub(crate) fn new(gl: &GlView<'_>, marker: usize, sample: usize) -> Self {
        let n_al = gl.n_alleles(marker);
        let mut table = [0.0f32; 4];
        let use_cache = n_al <= 4;
        if use_cache {
            for (a, slot) in table.iter_mut().enumerate().take(n_al) {
                *slot = gl.haploid_gl(marker, sample, a);
            }
        }
        Self { use_cache, table }
    }

    #[inline]
    pub(crate) fn get(&self, gl: &GlView<'_>, marker: usize, sample: usize, sym: usize) -> f32 {
        if self.use_cache {
            self.table[sym]
        } else {
            gl.haploid_gl(marker, sample, sym)
        }
    }
}

/// Common interface over compact 8-byte (`u16`) and 12-byte (`u32`) trace states.
pub(crate) trait TraceElem: Copy {
    fn e1(self) -> usize;
    fn e2(self) -> usize;
    fn e1_u32(self) -> u32;
    fn val(self) -> f32;
    fn set_val(&mut self, v: f32);
    fn make(e1: u32, e2: u32, val: f32) -> Self;
}

/// Compact interleaved active state stored in [`ForwardTraceArena`] (8 bytes per state).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TraceState16 {
    pub(crate) e1: u16,
    pub(crate) e2: u16,
    pub(crate) val: f32,
}

impl TraceElem for TraceState16 {
    #[inline]
    fn e1(self) -> usize {
        self.e1 as usize
    }

    #[inline]
    fn e2(self) -> usize {
        self.e2 as usize
    }

    #[inline]
    fn e1_u32(self) -> u32 {
        self.e1 as u32
    }

    #[inline]
    fn val(self) -> f32 {
        self.val
    }

    #[inline]
    fn set_val(&mut self, v: f32) {
        self.val = v;
    }

    #[inline]
    fn make(e1: u32, e2: u32, val: f32) -> Self {
        Self {
            e1: e1 as u16,
            e2: e2 as u16,
            val,
        }
    }
}

/// Interleaved active state stored in [`ForwardTraceArena`] (12 bytes per state).
#[derive(Debug, Clone, Copy)]
pub(crate) struct TraceState {
    pub(crate) e1: u32,
    pub(crate) e2: u32,
    pub(crate) val: f32,
}

impl TraceElem for TraceState {
    #[inline]
    fn e1(self) -> usize {
        self.e1 as usize
    }

    #[inline]
    fn e2(self) -> usize {
        self.e2 as usize
    }

    #[inline]
    fn e1_u32(self) -> u32 {
        self.e1
    }

    #[inline]
    fn val(self) -> f32 {
        self.val
    }

    #[inline]
    fn set_val(&mut self, v: f32) {
        self.val = v;
    }

    #[inline]
    fn make(e1: u32, e2: u32, val: f32) -> Self {
        Self { e1, e2, val }
    }
}

/// Single-stream contiguous forward-trace arena shared immutably across
/// concurrent backward sampling and posterior GP passes.
#[derive(Debug, Clone)]
pub(crate) struct ForwardTraceArena {
    use_u16: bool,
    pub(crate) level_offsets: Vec<u32>,
    pub(crate) fwd_value_sums: Vec<f32>,
    pub(crate) states16: Vec<TraceState16>,
    pub(crate) states32: Vec<TraceState>,
}

impl ForwardTraceArena {
    pub(crate) fn new(n_markers: usize) -> Self {
        let mut level_offsets = Vec::with_capacity(n_markers + 1);
        level_offsets.push(0);
        let init_states = n_markers.saturating_mul(8);
        Self {
            use_u16: true,
            level_offsets,
            fwd_value_sums: Vec::with_capacity(n_markers),
            states16: Vec::with_capacity(init_states),
            states32: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self, n_markers: usize, max_edges: usize) {
        self.use_u16 = max_edges <= u16::MAX as usize;
        self.level_offsets.clear();
        self.level_offsets.reserve(n_markers + 1);
        self.level_offsets.push(0);
        self.fwd_value_sums.clear();
        self.fwd_value_sums.reserve(n_markers);
        self.states16.clear();
        self.states32.clear();
    }

    #[inline]
    pub(crate) fn is_u16(&self) -> bool {
        self.use_u16
    }

    #[inline]
    pub(crate) fn cur_offset(&self) -> usize {
        if self.use_u16 {
            self.states16.len()
        } else {
            self.states32.len()
        }
    }

    #[inline]
    pub(crate) fn total_states(&self) -> usize {
        self.cur_offset()
    }

    #[inline]
    pub(crate) fn reserve_states(&mut self, additional: usize) {
        if self.use_u16 {
            self.states16.reserve(additional);
        } else {
            self.states32.reserve(additional);
        }
    }

    #[inline]
    pub(crate) fn push_state(&mut self, e1: u32, e2: u32, fwd_val: f32) {
        if self.use_u16 {
            self.states16.push(TraceState16 {
                e1: e1 as u16,
                e2: e2 as u16,
                val: fwd_val,
            });
        } else {
            self.states32.push(TraceState {
                e1,
                e2,
                val: fwd_val,
            });
        }
    }

    #[inline]
    pub(crate) fn finish_level(&mut self, start: usize, value_sum: f32) -> std::ops::Range<usize> {
        let end = self.cur_offset();
        if value_sum > 0.0 {
            let inv = 1.0 / value_sum;
            if self.use_u16 {
                for st in &mut self.states16[start..end] {
                    st.val *= inv;
                }
            } else {
                for st in &mut self.states32[start..end] {
                    st.val *= inv;
                }
            }
        }
        self.fwd_value_sums.push(value_sum);
        self.level_offsets
            .push(u32::try_from(end).expect("ForwardTraceArena state count exceeds u32::MAX"));
        start..end
    }

    #[inline]
    pub(crate) fn finish_level_unnormalized(&mut self, value_sum: f32) {
        let end = self.cur_offset();
        self.fwd_value_sums.push(value_sum);
        self.level_offsets
            .push(u32::try_from(end).expect("ForwardTraceArena state count exceeds u32::MAX"));
    }
}

/// Reusable 1-marker backward pass scratch arrays.
#[derive(Debug, Clone, Default)]
pub(crate) struct BackwardScratch {
    pub(crate) bwd_scratch: Vec<f32>,
    pub(crate) gt_scratch: Vec<f32>,
    pub(crate) bwd_scaled_s2: Vec<f32>,
    pub(crate) h_fwd_vals: Vec<f32>,
    pub(crate) h_level_offsets: Vec<u32>,
    pub(crate) h_fwd_nodes: Vec<f32>,
    pub(crate) h_node_offsets: Vec<u32>,
    pub(crate) h_used_fallback: Vec<bool>,
    pub(crate) h_bwd_node: Vec<f32>,
    pub(crate) h_prev_bwd_node: Vec<f32>,
}

/// Destination for posterior genotype probabilities during the backward pass.
pub(crate) enum GtProbSink<'a> {
    None,
    WriteF64 {
        dst: &'a mut [f64],
        offsets: &'a [usize],
    },
    AddGvF32(&'a mut [f32]),
    AddGvWeightedF32 {
        dst: &'a mut [f32],
        weight: f32,
    },
}

impl GtProbSink<'_> {
    #[inline]
    pub(crate) fn write_marker(
        &mut self,
        gl: &GlView<'_>,
        marker: usize,
        gt_probs_sum: f32,
        n_gt: usize,
        gt_scratch: &[f32],
        is_hemi_haploid: bool,
    ) {
        match self {
            Self::None => {}
            Self::WriteF64 { dst, offsets } => {
                let base = offsets[marker];
                let gp_dst = &mut dst[base..base + n_gt];
                if gt_probs_sum > 0.0 {
                    let inv_gt = 1.0 / gt_probs_sum;
                    for (g_dst, &g_src) in gp_dst.iter_mut().zip(gt_scratch[..n_gt].iter()) {
                        *g_dst = (g_src * inv_gt) as f64;
                    }
                } else if is_hemi_haploid {
                    let n_al = gl.n_alleles(marker).max(1);
                    let u = (1.0 / (n_al as f32)) as f64;
                    gp_dst.fill(0.0);
                    for a in 0..n_al {
                        gp_dst[genotype_index(a, a)] = u;
                    }
                } else {
                    let u = (1.0 / (n_gt.max(1) as f32)) as f64;
                    gp_dst.fill(u);
                }
            }
            Self::AddGvF32(dst) => {
                let m_fwd = gl.phys_marker(marker);
                let base = gl.base().markers().cum_genotypes(m_fwd) as usize;
                let gv_dst = &mut dst[base..base + n_gt];
                if gt_probs_sum > 0.0 {
                    let inv_gt = 1.0 / gt_probs_sum;
                    for (g_dst, &g_src) in gv_dst.iter_mut().zip(gt_scratch[..n_gt].iter()) {
                        *g_dst += g_src * inv_gt;
                    }
                } else if is_hemi_haploid {
                    let n_al = gl.n_alleles(marker).max(1);
                    let u = 1.0f32 / (n_al as f32);
                    for a in 0..n_al {
                        gv_dst[genotype_index(a, a)] += u;
                    }
                } else {
                    let u = 1.0f32 / (n_gt.max(1) as f32);
                    for g_dst in gv_dst.iter_mut() {
                        *g_dst += u;
                    }
                }
            }
            Self::AddGvWeightedF32 { dst, weight } => {
                let m_fwd = gl.phys_marker(marker);
                let base = gl.base().markers().cum_genotypes(m_fwd) as usize;
                let gv_dst = &mut dst[base..base + n_gt];
                let w = *weight;
                if gt_probs_sum > 0.0 {
                    let inv_gt = w / gt_probs_sum;
                    for (g_dst, &g_src) in gv_dst.iter_mut().zip(gt_scratch[..n_gt].iter()) {
                        *g_dst += g_src * inv_gt;
                    }
                } else if is_hemi_haploid {
                    let n_al = gl.n_alleles(marker).max(1);
                    let u = w / (n_al as f32);
                    for a in 0..n_al {
                        gv_dst[genotype_index(a, a)] += u;
                    }
                } else {
                    let u = w / (n_gt.max(1) as f32);
                    for g_dst in gv_dst.iter_mut() {
                        *g_dst += u;
                    }
                }
            }
        }
    }
}

/// Disjoint haplotype-sampling scratch state so backward sampling and backward
/// `GP` summation can run concurrently on `&ForwardTraceArena`.
#[derive(Debug, Clone)]
pub(crate) struct SingleSamplingState {
    pub(crate) rng: fastrand::Rng,
    pub(crate) node1: Vec<usize>,
    pub(crate) node2: Vec<usize>,
    pub(crate) node_value: Vec<f64>,
    pub(crate) alleles1: Vec<Vec<u8>>,
    pub(crate) alleles2: Vec<Vec<u8>>,
    e1_mask: Vec<u8>,
    e2_mask: Vec<u8>,
}

impl SingleSamplingState {
    pub(crate) fn new(seed: u64, n_copies: usize, n_markers: usize) -> Self {
        Self {
            rng: fastrand::Rng::with_seed(seed),
            node1: vec![0; n_copies],
            node2: vec![0; n_copies],
            node_value: vec![0.0; n_copies],
            alleles1: vec![vec![0u8; n_markers]; n_copies],
            alleles2: vec![vec![0u8; n_markers]; n_copies],
            e1_mask: Vec::new(),
            e2_mask: Vec::new(),
        }
    }
}

/// Forward-backward HMM sampler without recombination (`beagle4/sample/SingleBaum.java`).
pub struct SingleBaum<'a, D: Dag> {
    dag: &'a D,
    gl: &'a GlView<'a>,
    n_samples_per_individual: usize,
    sample_state: SingleSamplingState,
    trace: ForwardTraceArena,
    fwd_nodes: SingleNodes,
    bwd_nodes: SingleNodes,
    bwd_scratch: BackwardScratch,
}

impl<'a, D: Dag> SingleBaum<'a, D> {
    pub fn new(
        dag: &'a D,
        gl: &'a GlView<'a>,
        seed: u64,
        n_samples_per_individual: usize,
    ) -> Self {
        assert_eq!(dag.n_levels(), gl.n_markers());
        assert!(n_samples_per_individual >= 1);
        let n_markers = dag.n_levels();

        Self {
            dag,
            gl,
            n_samples_per_individual,
            sample_state: SingleSamplingState::new(seed, n_samples_per_individual, n_markers),
            trace: ForwardTraceArena::new(n_markers),
            fwd_nodes: SingleNodes::new(),
            bwd_nodes: SingleNodes::new(),
            bwd_scratch: BackwardScratch::default(),
        }
    }

    /// Reseeds the RNG before reusing this scratch buffer on another sample.
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.sample_state.rng = fastrand::Rng::with_seed(seed);
    }

    /// Samples `n_samples_per_individual` phased `HapPair`s for `sample`, optionally
    /// writing posterior genotype probabilities into `gt_probs`.
    pub fn random_sample(
        &mut self,
        sample: usize,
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
            self.dag,
            self.gl,
            sample,
            self.n_samples_per_individual,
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
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        n_copies: usize,
        sample_state: &mut SingleSamplingState,
        trace: &mut ForwardTraceArena,
        fwd_nodes: &mut SingleNodes,
        bwd_nodes: &mut SingleNodes,
        bwd_scratch: &mut BackwardScratch,
        mut gt_sink: GtProbSink<'_>,
    ) -> usize {
        let n_markers = dag.n_levels();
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
            return Self::run_haploid_with_buffers(
                dag,
                gl,
                sample,
                n_copies,
                sample_state,
                bwd_scratch,
                &mut gt_sink,
            );
        }
        Self::forward_algorithm(dag, gl, sample, trace, fwd_nodes);
        let visited = trace.total_states();
        match gt_sink {
            GtProbSink::None => {
                if n_copies > 0 {
                    Self::run_backward_sample(dag, gl, sample, n_copies, trace, sample_state);
                }
            }
            _ if n_copies == 0 => {
                Self::run_backward_gp(
                    dag,
                    gl,
                    sample,
                    trace,
                    bwd_nodes,
                    bwd_scratch,
                    &mut gt_sink,
                );
            }
            _ if gl.n_samples() < 2 * rayon::current_num_threads() => {
                rayon::join(
                    || Self::run_backward_sample(dag, gl, sample, n_copies, trace, sample_state),
                    || {
                        Self::run_backward_gp(
                            dag,
                            gl,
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
                Self::run_backward_sample(dag, gl, sample, n_copies, trace, sample_state);
                Self::run_backward_gp(
                    dag,
                    gl,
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

    /// Exact 1D O(E) forward-backward HMM pass for hemizygous samples across all-haploid levels.
    fn run_haploid_with_buffers(
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        n_copies: usize,
        st: &mut SingleSamplingState,
        scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) -> usize {
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        scratch.h_fwd_vals.clear();
        scratch.h_level_offsets.clear();
        scratch.h_level_offsets.reserve(n_markers + 1);
        scratch.h_level_offsets.push(0);
        scratch.h_used_fallback.clear();
        scratch.h_used_fallback.reserve(n_markers);

        let n_init_parent = dag.n_parent_nodes(0).max(1);
        scratch.h_bwd_node.resize(n_init_parent, 0.0);
        scratch.h_bwd_node[..n_init_parent].fill(0.0);
        scratch.h_bwd_node[0] = 1.0;

        let mut visited = 0usize;
        for m in 0..n_markers {
            let start = scratch.h_fwd_vals.len();
            let mut sum = 0.0f32;
            let mut used_fb = false;
            let hap_em = HapEmCache::new(gl, m, sample);
            if let Some(lvl) = dag.immutable_level_slices(m) {
                let n_edges = lvl.edge_symbol.len();
                visited += n_edges;
                scratch.h_fwd_vals.resize(start + n_edges, 0.0);
                let out = &mut scratch.h_fwd_vals[start..start + n_edges];
                let fwd_node = &scratch.h_bwd_node[..lvl.n_parent_nodes];
                for e in 0..n_edges {
                    let pn = lvl.edge_parent_node[e] as usize;
                    let nv = fwd_node[pn];
                    let tp = lvl.cond_edge_prob[e];
                    let sym = lvl.edge_symbol[e] as usize;
                    let ep = hap_em.get(gl, m, sample, sym);
                    let mut val = nv * tp * ep;
                    if val < UNDERFLOW_FLOOR && nv > 0.0 && tp > 0.0 && ep > 0.0 {
                        val = UNDERFLOW_FLOOR;
                    }
                    out[e] = val;
                    sum += val;
                }
                if sum <= 0.0 {
                    used_fb = true;
                    sum = 0.0;
                    for e in 0..n_edges {
                        let pn = lvl.edge_parent_node[e] as usize;
                        let nv = fwd_node[pn];
                        let tp = lvl.cond_edge_prob[e];
                        let mut val = nv * tp;
                        if val < UNDERFLOW_FLOOR && nv > 0.0 && tp > 0.0 {
                            val = UNDERFLOW_FLOOR;
                        }
                        out[e] = val;
                        sum += val;
                    }
                }
                scratch.h_prev_bwd_node.resize(lvl.n_child_nodes, 0.0);
                scratch.h_prev_bwd_node[..lvl.n_child_nodes].fill(0.0);
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for e in 0..n_edges {
                        let v = out[e] * inv;
                        out[e] = v;
                        scratch.h_prev_bwd_node[lvl.edge_child_node[e] as usize] += v;
                    }
                }
            } else {
                let n_edges = dag.n_edges_at(m);
                let n_parent = dag.n_parent_nodes(m);
                let n_child = dag.n_child_nodes(m);
                visited += n_edges;
                scratch.h_fwd_vals.resize(start + n_edges, 0.0);
                let out = &mut scratch.h_fwd_vals[start..start + n_edges];
                let fwd_node = &scratch.h_bwd_node[..n_parent];
                for (e, dst) in out.iter_mut().enumerate().take(n_edges) {
                    let pn = dag.parent_node(m, e);
                    let nv = fwd_node[pn];
                    let tp = dag.cond_edge_prob(m, e);
                    let sym = dag.symbol(m, e);
                    let ep = hap_em.get(gl, m, sample, sym);
                    let mut val = nv * tp * ep;
                    if val < UNDERFLOW_FLOOR && nv > 0.0 && tp > 0.0 && ep > 0.0 {
                        val = UNDERFLOW_FLOOR;
                    }
                    *dst = val;
                    sum += val;
                }
                if sum <= 0.0 {
                    used_fb = true;
                    sum = 0.0;
                    for (e, dst) in out.iter_mut().enumerate().take(n_edges) {
                        let pn = dag.parent_node(m, e);
                        let nv = fwd_node[pn];
                        let tp = dag.cond_edge_prob(m, e);
                        let mut val = nv * tp;
                        if val < UNDERFLOW_FLOOR && nv > 0.0 && tp > 0.0 {
                            val = UNDERFLOW_FLOOR;
                        }
                        *dst = val;
                        sum += val;
                    }
                }
                scratch.h_prev_bwd_node.resize(n_child, 0.0);
                scratch.h_prev_bwd_node[..n_child].fill(0.0);
                if sum > 0.0 {
                    let inv = 1.0 / sum;
                    for e in 0..n_edges {
                        let v = out[e] * inv;
                        out[e] = v;
                        scratch.h_prev_bwd_node[dag.child_node(m, e)] += v;
                    }
                }
            }
            scratch.h_used_fallback.push(used_fb);
            scratch
                .h_level_offsets
                .push(u32::try_from(scratch.h_fwd_vals.len()).expect("haploid trace overflow"));
            std::mem::swap(&mut scratch.h_bwd_node, &mut scratch.h_prev_bwd_node);
        }

        // Backward sampling: draw one edge/allele per copy and mirror onto alleles2.
        for copy in 0..n_copies {
            let mut next_pn = 0usize;
            for m in (0..n_markers).rev() {
                let start = scratch.h_level_offsets[m] as usize;
                let end = scratch.h_level_offsets[m + 1] as usize;
                let vals = &scratch.h_fwd_vals[start..end];
                if vals.is_empty() {
                    st.alleles1[copy][m] = 0;
                    st.alleles2[copy][m] = 0;
                    continue;
                }
                let (chosen, sym, pn) = if let Some(lvl) = dag.immutable_level_slices(m) {
                    let edge = if m == last_m {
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
                        let mut total = 0.0f64;
                        let mut last_match = None;
                        for (e, &v) in vals.iter().enumerate() {
                            if lvl.edge_child_node[e] as usize == next_pn {
                                total += v as f64;
                                last_match = Some(e);
                            }
                        }
                        if total > 0.0 {
                            let d = st.rng.f64() * total;
                            let mut acc = 0.0f64;
                            let mut pick = last_match.unwrap_or(vals.len() - 1);
                            for (e, &v) in vals.iter().enumerate() {
                                if lvl.edge_child_node[e] as usize == next_pn {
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
                    };
                    (
                        edge,
                        lvl.edge_symbol[edge] as usize,
                        lvl.edge_parent_node[edge] as usize,
                    )
                } else {
                    let edge = if m == last_m {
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
                        let mut total = 0.0f64;
                        let mut last_match = None;
                        for (e, &v) in vals.iter().enumerate() {
                            if dag.child_node(m, e) == next_pn {
                                total += v as f64;
                                last_match = Some(e);
                            }
                        }
                        if total > 0.0 {
                            let d = st.rng.f64() * total;
                            let mut acc = 0.0f64;
                            let mut pick = last_match.unwrap_or(vals.len() - 1);
                            for (e, &v) in vals.iter().enumerate() {
                                if dag.child_node(m, e) == next_pn {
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
                    };
                    (edge, dag.symbol(m, edge), dag.parent_node(m, edge))
                };
                let _ = chosen;
                st.alleles1[copy][m] = sym as u8;
                st.alleles2[copy][m] = sym as u8;
                next_pn = pn;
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
            let n_gt = gl.n_genotypes(m);
            if scratch.gt_scratch.len() < n_gt {
                scratch.gt_scratch.resize(n_gt, 0.0);
            }
            scratch.gt_scratch[..n_gt].fill(0.0);
            let use_fb = scratch.h_used_fallback[m];
            let hap_em = HapEmCache::new(gl, m, sample);
            let mut gt_probs_sum = 0.0f32;
            let mut prev_bwd_sum = 0.0f32;

            if let Some(lvl) = dag.immutable_level_slices(m) {
                if m > 0 {
                    scratch.h_prev_bwd_node.resize(lvl.n_parent_nodes, 0.0);
                    scratch.h_prev_bwd_node[..lvl.n_parent_nodes].fill(0.0);
                }
                for (e, &fv) in vals.iter().enumerate() {
                    let bv = scratch.h_bwd_node[lvl.edge_child_node[e] as usize];
                    let sym = lvl.edge_symbol[e] as usize;
                    let state_prob = fv * bv;
                    scratch.gt_scratch[genotype_index(sym, sym)] += state_prob;
                    gt_probs_sum += state_prob;
                    if m > 0 {
                        let ep = if use_fb {
                            1.0
                        } else {
                            hap_em.get(gl, m, sample, sym)
                        };
                        let tp = lvl.cond_edge_prob[e];
                        let mut contrib = bv * tp * ep;
                        if contrib < UNDERFLOW_FLOOR && bv > 0.0 && tp > 0.0 && ep > 0.0 {
                            contrib = UNDERFLOW_FLOOR;
                        }
                        scratch.h_prev_bwd_node[lvl.edge_parent_node[e] as usize] += contrib;
                        prev_bwd_sum += contrib;
                    }
                }
                if m > 0 && prev_bwd_sum > 0.0 {
                    let inv = 1.0 / prev_bwd_sum;
                    for v in &mut scratch.h_prev_bwd_node[..lvl.n_parent_nodes] {
                        *v *= inv;
                    }
                }
            } else {
                let n_parent = dag.n_parent_nodes(m);
                if m > 0 {
                    scratch.h_prev_bwd_node.resize(n_parent, 0.0);
                    scratch.h_prev_bwd_node[..n_parent].fill(0.0);
                }
                for (e, &fv) in vals.iter().enumerate() {
                    let bv = scratch.h_bwd_node[dag.child_node(m, e)];
                    let sym = dag.symbol(m, e);
                    let state_prob = fv * bv;
                    scratch.gt_scratch[genotype_index(sym, sym)] += state_prob;
                    gt_probs_sum += state_prob;
                    if m > 0 {
                        let ep = if use_fb {
                            1.0
                        } else {
                            hap_em.get(gl, m, sample, sym)
                        };
                        let tp = dag.cond_edge_prob(m, e);
                        let mut contrib = bv * tp * ep;
                        if contrib < UNDERFLOW_FLOOR && bv > 0.0 && tp > 0.0 && ep > 0.0 {
                            contrib = UNDERFLOW_FLOOR;
                        }
                        scratch.h_prev_bwd_node[dag.parent_node(m, e)] += contrib;
                        prev_bwd_sum += contrib;
                    }
                }
                if m > 0 && prev_bwd_sum > 0.0 {
                    let inv = 1.0 / prev_bwd_sum;
                    for v in &mut scratch.h_prev_bwd_node[..n_parent] {
                        *v *= inv;
                    }
                }
            }
            gt_sink.write_marker(gl, m, gt_probs_sum, n_gt, &scratch.gt_scratch, true);
            if m > 0 {
                std::mem::swap(&mut scratch.h_bwd_node, &mut scratch.h_prev_bwd_node);
            }
        }
        visited
    }

    fn run_backward_sample(
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        n_copies: usize,
        trace: &ForwardTraceArena,
        st: &mut SingleSamplingState,
    ) {
        if trace.is_u16() {
            Self::run_backward_sample_typed(
                dag,
                gl,
                sample,
                n_copies,
                &trace.fwd_value_sums,
                &trace.level_offsets,
                &trace.states16,
                st,
            );
        } else {
            Self::run_backward_sample_typed(
                dag,
                gl,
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
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        n_copies: usize,
        fwd_value_sums: &[f32],
        level_offsets: &[u32],
        states_buf: &[T],
        st: &mut SingleSamplingState,
    ) {
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        for m in (0..n_markers).rev() {
            let em_cache = EmCache::new(gl, m, sample);
            let range = (level_offsets[m] as usize)..(level_offsets[m + 1] as usize);
            let level_states = &states_buf[range.clone()];
            if let Some(lvl) = dag.immutable_level_slices(m) {
                let fwd_sum = fwd_value_sums[m] as f64;
                if m < last_m && n_copies > 1 && n_copies <= 8 {
                    let last_idx = range.end - 1;
                    let n_edges = lvl.edge_child_node.len();
                    if st.e1_mask.len() < n_edges {
                        st.e1_mask.resize(n_edges, 0);
                        st.e2_mask.resize(n_edges, 0);
                    }
                    let mut d = [0.0f64; 8];
                    let mut n1s = [0usize; 8];
                    let mut n2s = [0usize; 8];
                    for copy in 0..n_copies {
                        d[copy] = st.rng.f64() * st.node_value[copy];
                        let n1 = st.node1[copy];
                        let n2 = st.node2[copy];
                        n1s[copy] = n1;
                        n2s[copy] = n2;
                        let bit = 1u8 << copy;
                        for &e in lvl.in_edges(n1) {
                            st.e1_mask[e as usize] |= bit;
                        }
                        for &e in lvl.in_edges(n2) {
                            st.e2_mask[e as usize] |= bit;
                        }
                    }
                    let mut chosen = [last_idx; 8];
                    let mut sums = [0.0f64; 8];
                    let mut active_mask: u8 = if n_copies == 8 {
                        u8::MAX
                    } else {
                        (1u8 << n_copies) - 1
                    };
                    let e1_mask = &st.e1_mask;
                    let e2_mask = &st.e2_mask;

                    for (off, &ts) in level_states.iter().enumerate() {
                        let hit = e1_mask[ts.e1()] & e2_mask[ts.e2()] & active_mask;
                        if hit == 0 {
                            continue;
                        }
                        let val = ts.val() as f64;
                        let abs_idx = range.start + off;
                        let mut bits = hit;
                        while bits != 0 {
                            let c = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            sums[c] += val;
                            if d[c] <= sums[c] {
                                chosen[c] = abs_idx;
                                active_mask &= !(1u8 << c);
                            }
                        }
                        if active_mask == 0 {
                            break;
                        }
                    }

                    for copy in 0..n_copies {
                        for &e in lvl.in_edges(n1s[copy]) {
                            st.e1_mask[e as usize] = 0;
                        }
                        for &e in lvl.in_edges(n2s[copy]) {
                            st.e2_mask[e as usize] = 0;
                        }
                    }

                    for (copy, &state) in chosen.iter().enumerate().take(n_copies) {
                        Self::apply_sampled_slices_state(
                            &lvl,
                            gl,
                            &em_cache,
                            states_buf[state],
                            st,
                            m,
                            sample,
                            copy,
                            fwd_sum,
                        );
                    }
                } else {
                    for copy in 0..n_copies {
                        let state = if m == last_m {
                            Self::initial_random_state(level_states, range.start, range.end, &mut st.rng)
                        } else {
                            Self::random_previous_state_slices(
                                &lvl,
                                level_states,
                                range.start,
                                range.end,
                                st.node1[copy],
                                st.node2[copy],
                                st.node_value[copy],
                                &mut st.rng,
                            )
                        };
                        Self::apply_sampled_slices_state(
                            &lvl,
                            gl,
                            &em_cache,
                            states_buf[state],
                            st,
                            m,
                            sample,
                            copy,
                            fwd_sum,
                        );
                    }
                }
            } else {
                for copy in 0..n_copies {
                    let state = if m == last_m {
                        Self::initial_random_state(level_states, range.start, range.end, &mut st.rng)
                    } else {
                        Self::random_previous_state(
                            dag,
                            level_states,
                            range.start,
                            range.end,
                            m,
                            st.node1[copy],
                            st.node2[copy],
                            st.node_value[copy],
                            &mut st.rng,
                        )
                    };
                    let ts = states_buf[state];
                    let e1 = ts.e1();
                    let e2 = ts.e2();
                    let s1 = dag.symbol(m, e1);
                    let s2 = dag.symbol(m, e2);
                    st.node1[copy] = dag.parent_node(m, e1);
                    st.node2[copy] = dag.parent_node(m, e2);
                    let fwd_val = (fwd_value_sums[m] as f64) * (ts.val() as f64);
                    let tp1 = dag.cond_edge_prob(m, e1) as f64;
                    let tp2 = dag.cond_edge_prob(m, e2) as f64;
                    let ep = em_cache.get(gl, m, sample, s1, s2) as f64;
                    let denom = ep * tp1 * tp2;
                    st.node_value[copy] = if denom > 0.0 {
                        fwd_val / denom
                    } else {
                        fwd_val / (tp1 * tp2)
                    };
                    st.alleles1[copy][m] = s1 as u8;
                    st.alleles2[copy][m] = if gl.is_hemi_haploid(m, sample) { s1 } else { s2 } as u8;
                }
            }
        }
    }

    fn run_backward_gp(
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        trace: &ForwardTraceArena,
        bwd_nodes: &mut SingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        if trace.is_u16() {
            Self::run_backward_gp_typed(
                dag,
                gl,
                sample,
                &trace.level_offsets,
                &trace.states16,
                bwd_nodes,
                bwd_scratch,
                gt_sink,
            );
        } else {
            Self::run_backward_gp_typed(
                dag,
                gl,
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
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        level_offsets: &[u32],
        states_buf: &[T],
        bwd_nodes: &mut SingleNodes,
        bwd_scratch: &mut BackwardScratch,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let n_markers = dag.n_levels();
        let last_m = n_markers - 1;
        bwd_nodes.clear_for_level(dag.n_child_nodes(last_m));
        let last_range = (level_offsets[last_m] as usize)..(level_offsets[last_m + 1] as usize);
        if let Some(lvl) = dag.immutable_level_slices(last_m) {
            for &ts in &states_buf[last_range] {
                let cn1 = lvl.edge_child_node[ts.e1()] as usize;
                let cn2 = lvl.edge_child_node[ts.e2()] as usize;
                bwd_nodes.sum_update(cn1, cn2, 1.0);
            }
        } else {
            for &ts in &states_buf[last_range] {
                let cn1 = dag.child_node(last_m, ts.e1());
                let cn2 = dag.child_node(last_m, ts.e2());
                bwd_nodes.sum_update(cn1, cn2, 1.0);
            }
        }
        for m in (0..n_markers).rev() {
            let range = (level_offsets[m] as usize)..(level_offsets[m + 1] as usize);
            Self::backward_step(
                dag,
                gl,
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
        let d = rng.f64();
        let mut sum = 0.0f64;
        for (off, &ts) in level_states.iter().enumerate() {
            sum += ts.val() as f64;
            if d <= sum {
                return start + off;
            }
        }
        end - 1
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn apply_sampled_slices_state<T: TraceElem>(
        lvl: &ImmutableLevelSlices<'_>,
        gl: &GlView<'_>,
        em_cache: &EmCache,
        ts: T,
        st: &mut SingleSamplingState,
        m: usize,
        sample: usize,
        copy: usize,
        fwd_sum: f64,
    ) {
        let e1 = ts.e1();
        let e2 = ts.e2();
        let tp1 = lvl.cond_edge_prob[e1] as f64;
        let tp2 = lvl.cond_edge_prob[e2] as f64;
        let s1 = lvl.edge_symbol[e1] as usize;
        let s2 = lvl.edge_symbol[e2] as usize;
        st.node1[copy] = lvl.edge_parent_node[e1] as usize;
        st.node2[copy] = lvl.edge_parent_node[e2] as usize;
        let fwd_val = fwd_sum * (ts.val() as f64);
        let ep = em_cache.get(gl, m, sample, s1, s2) as f64;
        let denom = ep * tp1 * tp2;
        st.node_value[copy] = if denom > 0.0 {
            fwd_val / denom
        } else {
            fwd_val / (tp1 * tp2)
        };
        st.alleles1[copy][m] = s1 as u8;
        st.alleles2[copy][m] = if gl.is_hemi_haploid(m, sample) { s1 } else { s2 } as u8;
    }

    #[allow(clippy::too_many_arguments)]
    fn random_previous_state_slices<T: TraceElem>(
        lvl: &ImmutableLevelSlices<'_>,
        level_states: &[T],
        start: usize,
        end: usize,
        node1: usize,
        node2: usize,
        node_val: f64,
        rng: &mut fastrand::Rng,
    ) -> usize {
        let d = rng.f64() * node_val;
        let mut sum = 0.0f64;
        let c_nodes = lvl.edge_child_node;
        let n1 = node1 as u32;
        let n2 = node2 as u32;
        for (off, &ts) in level_states.iter().enumerate() {
            if c_nodes[ts.e1()] == n1 && c_nodes[ts.e2()] == n2 {
                sum += ts.val() as f64;
                if d <= sum {
                    return start + off;
                }
            }
        }
        end - 1
    }

    #[allow(clippy::too_many_arguments)]
    fn random_previous_state<T: TraceElem>(
        dag: &D,
        level_states: &[T],
        start: usize,
        end: usize,
        marker: usize,
        node1: usize,
        node2: usize,
        node_val: f64,
        rng: &mut fastrand::Rng,
    ) -> usize {
        let d = rng.f64() * node_val;
        let mut sum = 0.0f64;
        for (off, &ts) in level_states.iter().enumerate() {
            if dag.child_node(marker, ts.e1()) == node1 && dag.child_node(marker, ts.e2()) == node2 {
                sum += ts.val() as f64;
                if d <= sum {
                    return start + off;
                }
            }
        }
        end - 1
    }

    #[cold]
    #[inline(never)]
    fn forward_slices_emit_hash_cached<T: TraceElem>(
        lvl: &ImmutableLevelSlices<'_>,
        cutoff: f32,
        valid_s1: u8,
        em_cache: &EmCache,
        fwd_nodes: &SingleNodes,
        out_states: &mut Vec<T>,
    ) -> f32 {
        let mut value_sum = 0.0f32;
        for e in &fwd_nodes.hash_entries {
            let node_val = fwd_nodes.hash_slots[e.slot as usize].value;
            if node_val < cutoff {
                continue;
            }
            let out1 = lvl.out_edges_packed(e.node1 as usize);
            let out2 = lvl.out_edges_packed(e.node2 as usize);
            for &pe1 in out1 {
                let sym1 = pe1.sym as usize;
                if (valid_s1 & (1u8 << sym1)) == 0 {
                    continue;
                }
                let nv_tp1 = node_val * pe1.cond_prob;
                let base = sym1 << 2;
                let em_row = &em_cache.table[base..base + 4];
                for &pe2 in out2 {
                    let ep = em_row[pe2.sym as usize];
                    if ep <= 0.0 {
                        continue;
                    }
                    let mut fwd_val = ep * (nv_tp1 * pe2.cond_prob);
                    if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                        fwd_val = UNDERFLOW_FLOOR;
                    }
                    out_states.push(T::make(pe1.edge, pe2.edge, fwd_val));
                    value_sum += fwd_val;
                }
            }
        }
        value_sum
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_slices_emit<T: TraceElem>(
        lvl: &ImmutableLevelSlices<'_>,
        gl: &GlView<'_>,
        sample: usize,
        marker: usize,
        cutoff: f32,
        em_cache: &EmCache,
        fwd_nodes: &SingleNodes,
        out_states: &mut Vec<T>,
    ) -> f32 {
        let start = out_states.len();
        out_states.reserve(fwd_nodes.size().saturating_mul(4));
        let mut value_sum = 0.0f32;
        if em_cache.use_cache {
            let mut valid_s1 = 0u8;
            for s1 in 0..4usize {
                let base = s1 << 2;
                if em_cache.table[base] > 0.0
                    || em_cache.table[base + 1] > 0.0
                    || em_cache.table[base + 2] > 0.0
                    || em_cache.table[base + 3] > 0.0
                {
                    valid_s1 |= 1u8 << s1;
                }
            }
            if valid_s1 != 0 {
                if fwd_nodes.use_flat {
                    let flat_cells = &fwd_nodes.flat_cells;
                    for e in &fwd_nodes.flat_entries[..fwd_nodes.size] {
                        let node_val = flat_cells[e.idx as usize].value;
                        if node_val < cutoff {
                            continue;
                        }
                        let out1 = lvl.out_edges_packed(e.node1 as usize);
                        let out2 = lvl.out_edges_packed(e.node2 as usize);
                        if out2.len() == 2 {
                            let pe2_0 = out2[0];
                            let pe2_1 = out2[1];
                            let s2_0 = pe2_0.sym as usize;
                            let s2_1 = pe2_1.sym as usize;
                            for &pe1 in out1 {
                                let sym1 = pe1.sym as usize;
                                if (valid_s1 & (1u8 << sym1)) == 0 {
                                    continue;
                                }
                                let nv_tp1 = node_val * pe1.cond_prob;
                                let base = sym1 << 2;
                                let em_row = &em_cache.table[base..base + 4];
                                let ep0 = em_row[s2_0];
                                if ep0 > 0.0 {
                                    let mut fwd_val = ep0 * (nv_tp1 * pe2_0.cond_prob);
                                    if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                                        fwd_val = UNDERFLOW_FLOOR;
                                    }
                                    out_states.push(T::make(pe1.edge, pe2_0.edge, fwd_val));
                                    value_sum += fwd_val;
                                }
                                let ep1 = em_row[s2_1];
                                if ep1 > 0.0 {
                                    let mut fwd_val = ep1 * (nv_tp1 * pe2_1.cond_prob);
                                    if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                                        fwd_val = UNDERFLOW_FLOOR;
                                    }
                                    out_states.push(T::make(pe1.edge, pe2_1.edge, fwd_val));
                                    value_sum += fwd_val;
                                }
                            }
                        } else if out2.len() == 1 {
                            let pe2_0 = out2[0];
                            let s2_0 = pe2_0.sym as usize;
                            for &pe1 in out1 {
                                let sym1 = pe1.sym as usize;
                                if (valid_s1 & (1u8 << sym1)) == 0 {
                                    continue;
                                }
                                let ep0 = em_cache.table[(sym1 << 2) + s2_0];
                                if ep0 <= 0.0 {
                                    continue;
                                }
                                let nv_tp1 = node_val * pe1.cond_prob;
                                let mut fwd_val = ep0 * (nv_tp1 * pe2_0.cond_prob);
                                if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                                    fwd_val = UNDERFLOW_FLOOR;
                                }
                                out_states.push(T::make(pe1.edge, pe2_0.edge, fwd_val));
                                value_sum += fwd_val;
                            }
                        } else {
                            for &pe1 in out1 {
                                let sym1 = pe1.sym as usize;
                                if (valid_s1 & (1u8 << sym1)) == 0 {
                                    continue;
                                }
                                let nv_tp1 = node_val * pe1.cond_prob;
                                let base = sym1 << 2;
                                let em_row = &em_cache.table[base..base + 4];
                                for &pe2 in out2 {
                                    let ep = em_row[pe2.sym as usize];
                                    if ep <= 0.0 {
                                        continue;
                                    }
                                    let mut fwd_val = ep * (nv_tp1 * pe2.cond_prob);
                                    if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                                        fwd_val = UNDERFLOW_FLOOR;
                                    }
                                    out_states.push(T::make(pe1.edge, pe2.edge, fwd_val));
                                    value_sum += fwd_val;
                                }
                            }
                        }
                    }
                } else {
                    value_sum = Self::forward_slices_emit_hash_cached(
                        lvl,
                        cutoff,
                        valid_s1,
                        em_cache,
                        fwd_nodes,
                        out_states,
                    );
                }
            }
        } else {
            for j in 0..fwd_nodes.size() {
                let node_val = fwd_nodes.enum_value(j);
                if node_val < cutoff {
                    continue;
                }
                let node1 = fwd_nodes.enum_node1(j);
                let node2 = fwd_nodes.enum_node2(j);
                let out1 = lvl.out_edges_packed(node1);
                let out2 = lvl.out_edges_packed(node2);
                for &pe1 in out1 {
                    let sym1 = pe1.sym as usize;
                    let nv_tp1 = node_val * pe1.cond_prob;
                    for &pe2 in out2 {
                        let ep = gl.gl(marker, sample, sym1, pe2.sym as usize);
                        if ep <= 0.0 {
                            continue;
                        }
                        let mut fwd_val = ep * (nv_tp1 * pe2.cond_prob);
                        if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                            fwd_val = UNDERFLOW_FLOOR;
                        }
                        out_states.push(T::make(pe1.edge, pe2.edge, fwd_val));
                        value_sum += fwd_val;
                    }
                }
            }
        }

        if out_states.len() == start {
            // Cold fallback to unmasked transition probs when no edge emits ep > 0 (`--gl-ref-dag`).
            for j in 0..fwd_nodes.size() {
                let node_val = fwd_nodes.enum_value(j);
                if node_val < cutoff {
                    continue;
                }
                let node1 = fwd_nodes.enum_node1(j);
                let node2 = fwd_nodes.enum_node2(j);
                let out1 = lvl.out_edges_packed(node1);
                let out2 = lvl.out_edges_packed(node2);
                for &pe1 in out1 {
                    let nv_tp1 = node_val * pe1.cond_prob;
                    for &pe2 in out2 {
                        let mut fwd_val = nv_tp1 * pe2.cond_prob;
                        if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                            fwd_val = UNDERFLOW_FLOOR;
                        }
                        out_states.push(T::make(pe1.edge, pe2.edge, fwd_val));
                        value_sum += fwd_val;
                    }
                }
            }
        }
        value_sum
    }

    fn forward_algorithm(
        dag: &D,
        gl: &GlView<'_>,
        sample: usize,
        trace: &mut ForwardTraceArena,
        fwd_nodes: &mut SingleNodes,
    ) {
        let n_markers = dag.n_levels();
        trace.reset(n_markers, dag.max_edges());
        fwd_nodes.clear_for_level(dag.n_parent_nodes(0));
        fwd_nodes.sum_update(0, 0, 1.0);

        for marker in 0..n_markers {
            let start = trace.cur_offset();
            let em_cache = EmCache::new(gl, marker, sample);

            let cutoff = if fwd_nodes.size() > 1 {
                adaptive_beam_rel_cutoff(fwd_nodes.size()) * fwd_nodes.max_value()
            } else {
                0.0
            };

            if let Some(lvl) = dag.immutable_level_slices(marker) {
                let value_sum = if trace.is_u16() {
                    Self::forward_slices_emit(
                        &lvl,
                        gl,
                        sample,
                        marker,
                        cutoff,
                        &em_cache,
                        fwd_nodes,
                        &mut trace.states16,
                    )
                } else {
                    Self::forward_slices_emit(
                        &lvl,
                        gl,
                        sample,
                        marker,
                        cutoff,
                        &em_cache,
                        fwd_nodes,
                        &mut trace.states32,
                    )
                };

                let end = trace.cur_offset();
                trace.finish_level_unnormalized(value_sum);
                fwd_nodes.clear_for_level(lvl.n_child_nodes);
                if trace.is_u16() {
                    fwd_nodes.normalize_and_sum_update_trace(
                        &mut trace.states16[start..end],
                        value_sum,
                        lvl.edge_child_node,
                    );
                } else {
                    fwd_nodes.normalize_and_sum_update_trace(
                        &mut trace.states32[start..end],
                        value_sum,
                        lvl.edge_child_node,
                    );
                }
            } else {
                let mut value_sum = 0.0f32;
                // Second pass falls back to unmasked transition probs when no edge emits ep > 0 (`--gl-ref-dag`).
                for check_ep in [true, false] {
                    for j in 0..fwd_nodes.size() {
                        let node_val = fwd_nodes.enum_value(j);
                        if node_val < cutoff {
                            continue;
                        }
                        let node1 = fwd_nodes.enum_node1(j);
                        let node2 = fwd_nodes.enum_node2(j);
                        let n_out1 = dag.n_out_edges(marker, node1);
                        let n_out2 = dag.n_out_edges(marker, node2);
                        for i1 in 0..n_out1 {
                            let edge1 = dag.out_edge(marker, node1, i1);
                            let sym1 = dag.symbol(marker, edge1);
                            let tp1 = dag.cond_edge_prob(marker, edge1);
                            for i2 in 0..n_out2 {
                                let edge2 = dag.out_edge(marker, node2, i2);
                                let ep = if check_ep {
                                    let sym2 = dag.symbol(marker, edge2);
                                    let ep = em_cache.get(gl, marker, sample, sym1, sym2);
                                    if ep <= 0.0 {
                                        continue;
                                    }
                                    ep
                                } else {
                                    1.0
                                };
                                let tp2 = dag.cond_edge_prob(marker, edge2);
                                let mut fwd_val = ep * node_val * (tp1 * tp2);
                                if fwd_val < UNDERFLOW_FLOOR && node_val > 0.0 {
                                    fwd_val = UNDERFLOW_FLOOR;
                                }
                                trace.push_state(edge1 as u32, edge2 as u32, fwd_val);
                                value_sum += fwd_val;
                            }
                        }
                    }
                    if trace.cur_offset() > start {
                        break;
                    }
                }

                let range = trace.finish_level(start, value_sum);
                fwd_nodes.clear_for_level(dag.n_child_nodes(marker));
                if trace.is_u16() {
                    for k in range {
                        let ts = trace.states16[k];
                        let cn1 = dag.child_node(marker, ts.e1());
                        let cn2 = dag.child_node(marker, ts.e2());
                        fwd_nodes.sum_update(cn1, cn2, ts.val());
                    }
                } else {
                    for k in range {
                        let ts = trace.states32[k];
                        let cn1 = dag.child_node(marker, ts.e1());
                        let cn2 = dag.child_node(marker, ts.e2());
                        fwd_nodes.sum_update(cn1, cn2, ts.val());
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn backward_step<T: TraceElem>(
        dag: &D,
        gl: &GlView<'_>,
        level_states: &[T],
        bwd_nodes: &mut SingleNodes,
        scratch: &mut BackwardScratch,
        marker: usize,
        sample: usize,
        gt_sink: &mut GtProbSink<'_>,
    ) {
        let size = level_states.len();
        scratch.bwd_scratch.resize(size, 0.0);

        let mut bwd_sum = 0.0f32;
        if let Some(lvl) = dag.immutable_level_slices(marker) {
            let c_nodes = lvl.edge_child_node;
            for (local_j, &ts) in level_states.iter().enumerate() {
                let cn1 = c_nodes[ts.e1()] as usize;
                let cn2 = c_nodes[ts.e2()] as usize;
                let bv = bwd_nodes.value(cn1, cn2);
                scratch.bwd_scratch[local_j] = bv;
                bwd_sum += bv;
            }
            bwd_nodes.clear_for_level(lvl.n_parent_nodes);

            let n_gt = gl.n_genotypes(marker);
            if scratch.gt_scratch.len() < n_gt {
                scratch.gt_scratch.resize(n_gt, 0.0);
            }
            let is_hemi = gl.is_hemi_haploid(marker, sample);
            if bwd_sum <= 0.0 {
                gt_sink.write_marker(gl, marker, 0.0, n_gt, &scratch.gt_scratch, is_hemi);
                return;
            }

            let em_cache = EmCache::new(gl, marker, sample);
            let inv_bwd = 1.0 / bwd_sum;
            scratch.gt_scratch[..n_gt].fill(0.0);
            let mut gt_probs_sum = 0.0f32;
            let symbols = lvl.edge_symbol;
            let cond_ep = lvl.cond_edge_prob;
            let p_nodes = lvl.edge_parent_node;

            for (local_j, &ts) in level_states.iter().enumerate() {
                let bv_norm = scratch.bwd_scratch[local_j] * inv_bwd;
                let e1 = ts.e1();
                let e2 = ts.e2();
                let s1 = symbols[e1] as usize;
                let s2 = symbols[e2] as usize;
                let tp1 = cond_ep[e1];
                let tp2 = cond_ep[e2];

                let state_prob = ts.val() * bv_norm;
                let gt_idx = if is_hemi {
                    genotype_index(s1, s1)
                } else {
                    genotype_index(s1, s2)
                };
                scratch.gt_scratch[gt_idx] += state_prob;
                gt_probs_sum += state_prob;

                let ep = em_cache.get(gl, marker, sample, s1, s2);
                let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
                if bwd_val < UNDERFLOW_FLOOR && bv_norm > 0.0 {
                    bwd_val = UNDERFLOW_FLOOR;
                }
                if bwd_val > 0.0 {
                    bwd_nodes.sum_update(p_nodes[e1] as usize, p_nodes[e2] as usize, bwd_val);
                }
            }

            gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch, is_hemi);
            return;
        }

        for (local_j, &ts) in level_states.iter().enumerate() {
            let cn1 = dag.child_node(marker, ts.e1());
            let cn2 = dag.child_node(marker, ts.e2());
            let bv = bwd_nodes.value(cn1, cn2);
            scratch.bwd_scratch[local_j] = bv;
            bwd_sum += bv;
        }
        bwd_nodes.clear_for_level(dag.n_parent_nodes(marker));

        let n_gt = gl.n_genotypes(marker);
        if scratch.gt_scratch.len() < n_gt {
            scratch.gt_scratch.resize(n_gt, 0.0);
        }
        let is_hemi = gl.is_hemi_haploid(marker, sample);
        if bwd_sum <= 0.0 {
            gt_sink.write_marker(gl, marker, 0.0, n_gt, &scratch.gt_scratch, is_hemi);
            return;
        }

        let em_cache = EmCache::new(gl, marker, sample);
        let inv_bwd = 1.0 / bwd_sum;
        scratch.gt_scratch[..n_gt].fill(0.0);
        let mut gt_probs_sum = 0.0f32;

        for (local_j, &ts) in level_states.iter().enumerate() {
            let bv_norm = scratch.bwd_scratch[local_j] * inv_bwd;
            let e1 = ts.e1();
            let e2 = ts.e2();
            let s1 = dag.symbol(marker, e1);
            let s2 = dag.symbol(marker, e2);
            let tp1 = dag.cond_edge_prob(marker, e1);
            let tp2 = dag.cond_edge_prob(marker, e2);

            let state_prob = ts.val() * bv_norm;
            let gt_idx = if is_hemi {
                genotype_index(s1, s1)
            } else {
                genotype_index(s1, s2)
            };
            scratch.gt_scratch[gt_idx] += state_prob;
            gt_probs_sum += state_prob;

            let ep = em_cache.get(gl, marker, sample, s1, s2);
            let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
            if bwd_val < UNDERFLOW_FLOOR && bv_norm > 0.0 {
                bwd_val = UNDERFLOW_FLOOR;
            }
            if bwd_val > 0.0 {
                let pn1 = dag.parent_node(marker, e1);
                let pn2 = dag.parent_node(marker, e2);
                bwd_nodes.sum_update(pn1, pn2, bwd_val);
            }
        }

        gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch, is_hemi);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{GlMatrix, MarkerTable, SampleTable};
    use crate::gl::dag::MergeableDag;
    use std::sync::Arc;

    struct NoSlicesDag<'a, D: Dag>(&'a D);

    impl<D: Dag> Dag for NoSlicesDag<'_, D> {
        fn n_levels(&self) -> usize {
            self.0.n_levels()
        }
        fn n_edges_at(&self, level: usize) -> usize {
            self.0.n_edges_at(level)
        }
        fn n_parent_nodes(&self, level: usize) -> usize {
            self.0.n_parent_nodes(level)
        }
        fn n_child_nodes(&self, level: usize) -> usize {
            self.0.n_child_nodes(level)
        }
        fn parent_node(&self, level: usize, edge: usize) -> usize {
            self.0.parent_node(level, edge)
        }
        fn child_node(&self, level: usize, edge: usize) -> usize {
            self.0.child_node(level, edge)
        }
        fn symbol(&self, level: usize, edge: usize) -> usize {
            self.0.symbol(level, edge)
        }
        fn cond_edge_prob(&self, level: usize, edge: usize) -> f32 {
            self.0.cond_edge_prob(level, edge)
        }
        fn edge_prob(&self, level: usize, edge: usize) -> f32 {
            self.0.edge_prob(level, edge)
        }
        fn parent_prob(&self, level: usize, parent_node: usize) -> f32 {
            self.0.parent_prob(level, parent_node)
        }
        fn n_nodes(&self) -> usize {
            self.0.n_nodes()
        }
        fn n_edges(&self) -> usize {
            self.0.n_edges()
        }
        fn max_nodes(&self) -> usize {
            self.0.max_nodes()
        }
        fn max_edges(&self) -> usize {
            self.0.max_edges()
        }
        fn n_out_edges(&self, level: usize, parent_node: usize) -> usize {
            self.0.n_out_edges(level, parent_node)
        }
        fn out_edge(&self, level: usize, parent_node: usize, out_edge: usize) -> usize {
            self.0.out_edge(level, parent_node, out_edge)
        }
        fn out_edge_by_symbol(&self, level: usize, parent_node: usize, symbol: usize) -> Option<usize> {
            self.0.out_edge_by_symbol(level, parent_node, symbol)
        }
        fn pos_array(&self) -> Vec<f64> {
            self.0.pos_array()
        }
    }

    #[test]
    fn single_nodes_normalize_and_sum_update_trace_matches_separate_pass() {
        let c_nodes = [0u32, 3, 7, 11, 3, 290];
        let raw_states = vec![
            TraceState16 { e1: 0, e2: 1, val: 0.25 },
            TraceState16 { e1: 2, e2: 4, val: 0.50 },
            TraceState16 { e1: 0, e2: 1, val: 0.125 },
            TraceState16 { e1: 3, e2: 2, val: 0.625 },
            TraceState16 { e1: 1, e2: 5, val: 1.0 },
        ];
        for (n_nodes, value_sum) in [(16usize, 2.5f32), (16, 0.0), (300, 2.5), (300, 0.0)] {
            let mut fused_nodes = SingleNodes::new_for_level(n_nodes);
            let mut fused_states = if n_nodes <= FLAT_NODE_LIMIT {
                raw_states[..4].to_vec()
            } else {
                raw_states.clone()
            };
            fused_nodes.normalize_and_sum_update_trace(&mut fused_states, value_sum, &c_nodes);

            let mut sep_nodes = SingleNodes::new_for_level(n_nodes);
            let mut sep_states = if n_nodes <= FLAT_NODE_LIMIT {
                raw_states[..4].to_vec()
            } else {
                raw_states.clone()
            };
            if value_sum > 0.0 {
                let inv = 1.0 / value_sum;
                for ts in &mut sep_states {
                    ts.val *= inv;
                }
            }
            for &ts in &sep_states {
                sep_nodes.sum_update(c_nodes[ts.e1()] as usize, c_nodes[ts.e2()] as usize, ts.val());
            }

            assert_eq!(fused_nodes.size(), sep_nodes.size());
            for (f, s) in fused_states.iter().zip(sep_states.iter()) {
                assert_eq!(f.val, s.val);
            }
            for n1 in [0, 3, 7, 11] {
                for n2 in [1, 3, 7, 290] {
                    if n1 < n_nodes && n2 < n_nodes {
                        assert_eq!(fused_nodes.value(n1, n2), sep_nodes.value(n1, n2));
                    }
                }
            }
        }
    }

    #[test]
    fn single_baum_n4_slice_path_matches_non_slice_reference() {
        let n_markers = 16;
        let n_samples = 6;
        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            if m == 5 {
                mt.push(0, ((m + 1) * 1000) as u32, -1, &format!("m{m}"), "A", &["G", "T"], None)
                    .unwrap();
            } else {
                mt.push(0, ((m + 1) * 1000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                    .unwrap();
            }
        }
        let markers = Arc::new(mt);
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut rng = fastrand::Rng::with_seed(13579);
        let mut gl_builder = GlMatrix::builder(markers.clone(), samples.clone());
        let hom_alt_pls = [255u8, 255, 0].repeat(n_samples);
        for m in 0..n_markers {
            if m == 10 {
                // Hard hom-alt marker where every sample has PL=[255,255,0] while DAG haps carry 0/0 -> fallback path.
                gl_builder.push_marker_pls(&hom_alt_pls).unwrap();
            } else if m == 7 {
                // Hard hom-alt marker with PL=[255,255,0] and both alleles in DAG -> active-allele valid_s1 mask.
                gl_builder.push_marker_pls(&hom_alt_pls).unwrap();
            } else if m == 5 {
                let mut pls = vec![0u8; n_samples * 6];
                for s in 0..n_samples {
                    let g = rng.usize(0..6);
                    for gt in 0..6 {
                        pls[s * 6 + gt] = if gt == g { 0 } else { 25 };
                    }
                }
                gl_builder.push_marker_pls(&pls).unwrap();
            } else {
                let mut pls = vec![0u8; n_samples * 3];
                for s in 0..n_samples {
                    let g = rng.usize(0..3);
                    for gt in 0..3 {
                        pls[s * 3 + gt] = if gt == g { 0 } else { 20 };
                    }
                }
                gl_builder.push_marker_pls(&pls).unwrap();
            }
        }
        let gl = gl_builder.build().unwrap();
        let gl_view = GlView::new(&gl);

        let mut hap_pairs = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let mut a1 = vec![0u8; n_markers];
            let mut a2 = vec![0u8; n_markers];
            for m in 0..n_markers {
                if m == 10 {
                    // Force allele 0 only so ep == 0 for every edge on GT=1/1.
                    a1[m] = 0;
                    a2[m] = 0;
                } else if m == 5 {
                    a1[m] = rng.u8(0..3);
                    a2[m] = rng.u8(0..3);
                } else {
                    a1[m] = rng.u8(0..2);
                    a2[m] = rng.u8(0..2);
                }
            }
            hap_pairs.push(HapPair::new(s, a1, a2));
        }

        let weights = vec![1.0f32; 2 * n_samples];
        let dag = MergeableDag::from_hap_pairs(markers, &hap_pairs, None, &weights, 0.8, 500, false)
            .unwrap();
        let no_slices = NoSlicesDag(&dag);
        let offsets = compute_marker_gt_offsets(&gl_view);
        let total_gt = gl_view.total_genotypes();

        let mut sb_slice = SingleBaum::new(&dag, &gl_view, 9988, 4);
        let mut sb_ref = SingleBaum::new(&no_slices, &gl_view, 9988, 4);

        for s in 0..n_samples {
            let mut gp_slice = vec![0.0f64; total_gt];
            let mut gp_ref = vec![0.0f64; total_gt];
            sb_slice.reseed(9988 + s as u64);
            sb_ref.reseed(9988 + s as u64);
            let haps_slice = sb_slice.random_sample(s, Some(&mut gp_slice));
            let haps_ref = sb_ref.random_sample(s, Some(&mut gp_ref));

            for m in 0..n_markers {
                let s_off = offsets[m];
                let e_off = offsets[m + 1];
                for gt in s_off..e_off {
                    assert!(
                        (gp_slice[gt] - gp_ref[gt]).abs() < 1e-5,
                        "GP mismatch sample={s} marker={m} gt={}: slice={} ref={}",
                        gt - s_off,
                        gp_slice[gt],
                        gp_ref[gt]
                    );
                }
            }
            assert_eq!(haps_slice.len(), 4);
            assert_eq!(haps_slice.len(), haps_ref.len());
            for (c, (hs, hr)) in haps_slice.iter().zip(haps_ref.iter()).enumerate() {
                assert_eq!(hs.alleles1, hr.alleles1, "sample={s} copy={c} alleles1 mismatch");
                assert_eq!(hs.alleles2, hr.alleles2, "sample={s} copy={c} alleles2 mismatch");
            }
        }
    }
}
