//! `SingleNodes`, `ForwardTraceArena`, and `SingleBaum`
//! matching `beagle4/sample/{SingleNodes,SingleBaumLevel,SingleBaum}.java`.

use crate::core::{BeagleRng, genotype_index};
use crate::gl::consensus::HapPair;
use crate::gl::dag::{Dag, ImmutableLevelSlices};
use crate::gl::gl_view::GlView;

const INITIAL_LEVEL_CAPACITY: usize = 400;
const MIN_VALUE: f32 = 100.0 * f32::MIN_POSITIVE;
const FLAT_NODE_LIMIT: usize = 256;
const HASH_INIT_CAPACITY: usize = 1usize << 10;
const BEAM_REL_CUTOFF: f32 = 1e-6;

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
/// level `n_nodes <= 256`, and falls back to a generation-stamped open-addressed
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
                self.flat_entries.push(FlatNodePair {
                    node1: node1 as u16,
                    node2: node2 as u16,
                    idx: idx as u32,
                });
                self.size += 1;
            } else {
                cell.value += value;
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
                s.value += value;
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
    pub(crate) fn enum_entry(&self, idx: usize) -> (usize, usize, f32) {
        if self.use_flat {
            let e = self.flat_entries[idx];
            (
                e.node1 as usize,
                e.node2 as usize,
                self.flat_cells[e.idx as usize].value,
            )
        } else {
            let e = self.hash_entries[idx];
            (
                e.node1 as usize,
                e.node2 as usize,
                self.hash_slots[e.slot as usize].value,
            )
        }
    }

    #[inline]
    pub(crate) fn sum_update_trace<T: TraceElem>(&mut self, states: &[T], c_nodes: &[u32]) {
        if self.use_flat {
            let stride = self.stride;
            let cur_gen = self.cur_gen;
            let len = self.level_n_nodes * stride;
            let flat_cells = &mut self.flat_cells[..len];
            let flat_entries = &mut self.flat_entries;
            let mut size = self.size;
            for &ts in states {
                let cn1 = c_nodes[ts.e1()] as usize;
                let cn2 = c_nodes[ts.e2()] as usize;
                let idx = cn1 * stride + cn2;
                let cell = &mut flat_cells[idx];
                if cell.stamp != cur_gen {
                    cell.stamp = cur_gen;
                    cell.value = ts.val();
                    flat_entries.push(FlatNodePair {
                        node1: cn1 as u16,
                        node2: cn2 as u16,
                        idx: idx as u32,
                    });
                    size += 1;
                } else {
                    cell.value += ts.val();
                }
            }
            self.size = size;
        } else {
            for &ts in states {
                let cn1 = c_nodes[ts.e1()] as usize;
                let cn2 = c_nodes[ts.e2()] as usize;
                self.sum_update(cn1, cn2, ts.val());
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
        if self.use_flat {
            self.flat_entries.clear();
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
            for e in &self.flat_entries {
                f(e.node1 as usize, e.node2 as usize);
            }
        } else {
            for e in &self.hash_entries {
                f(e.node1 as usize, e.node2 as usize);
            }
        }
    }

    /// Clears all entries and configures flat-table mode when `n_nodes <= 256`,
    /// reusing allocations across levels and samples.
    #[inline]
    pub fn clear_for_level(&mut self, n_nodes: usize) {
        self.flat_entries.clear();
        self.hash_entries.clear();
        self.size = 0;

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
}

/// Destination for posterior genotype probabilities during the backward pass.
pub(crate) enum GtProbSink<'a> {
    None,
    WriteF64 {
        dst: &'a mut [f64],
        offsets: &'a [usize],
    },
    AddGvF32(&'a mut [f32]),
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
                } else {
                    let u = 1.0f32 / (n_gt.max(1) as f32);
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
    pub(crate) rng: BeagleRng,
    pub(crate) node1: Vec<usize>,
    pub(crate) node2: Vec<usize>,
    pub(crate) node_value: Vec<f64>,
    pub(crate) alleles1: Vec<Vec<u8>>,
    pub(crate) alleles2: Vec<Vec<u8>>,
}

impl SingleSamplingState {
    pub(crate) fn new(seed: i64, n_copies: usize, n_markers: usize) -> Self {
        Self {
            rng: BeagleRng::new(seed),
            node1: vec![0; n_copies],
            node2: vec![0; n_copies],
            node_value: vec![0.0; n_copies],
            alleles1: vec![vec![0u8; n_markers]; n_copies],
            alleles2: vec![vec![0u8; n_markers]; n_copies],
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
        seed: i64,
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
    pub fn reseed(&mut self, seed: i64) {
        self.sample_state.rng = BeagleRng::new(seed);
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
        Self::forward_algorithm(dag, gl, sample, trace, fwd_nodes);
        let visited = trace.total_states();
        match gt_sink {
            GtProbSink::None => {
                Self::run_backward_sample(dag, gl, sample, n_copies, trace, sample_state);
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
                    let c_nodes = lvl.edge_child_node;
                    let mut d = [0.0f64; 8];
                    let mut n1s = [0u32; 8];
                    let mut n2s = [0u32; 8];
                    for copy in 0..n_copies {
                        d[copy] = st.rng.next_double() * st.node_value[copy];
                        n1s[copy] = st.node1[copy] as u32;
                        n2s[copy] = st.node2[copy] as u32;
                    }
                    let mut states = [last_idx; 8];
                    let mut sums = [0.0f64; 8];
                    let mut done_mask = 0u8;
                    let all_done_mask = if n_copies == 8 {
                        u8::MAX
                    } else {
                        (1u8 << n_copies) - 1
                    };

                    for (off, &ts) in level_states.iter().enumerate() {
                        let cn1 = c_nodes[ts.e1()];
                        let mut cand_mask = 0u8;
                        for (c, &n1) in n1s.iter().enumerate().take(n_copies) {
                            let bit = 1u8 << c;
                            if (done_mask & bit) == 0 && n1 == cn1 {
                                cand_mask |= bit;
                            }
                        }
                        if cand_mask != 0 {
                            let cn2 = c_nodes[ts.e2()];
                            let val = ts.val() as f64;
                            let abs_idx = range.start + off;
                            for c in 0..n_copies {
                                let bit = 1u8 << c;
                                if (cand_mask & bit) != 0 && n2s[c] == cn2 {
                                    sums[c] += val;
                                    if d[c] <= sums[c] {
                                        states[c] = abs_idx;
                                        done_mask |= bit;
                                    }
                                }
                            }
                            if done_mask == all_done_mask {
                                break;
                            }
                        }
                    }

                    for (copy, &state) in states.iter().enumerate().take(n_copies) {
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
                    st.alleles2[copy][m] = s2 as u8;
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
        rng: &mut BeagleRng,
    ) -> usize {
        let d = rng.next_double();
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
        st.alleles2[copy][m] = s2 as u8;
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
        rng: &mut BeagleRng,
    ) -> usize {
        let d = rng.next_double() * node_val;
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
        rng: &mut BeagleRng,
    ) -> usize {
        let d = rng.next_double() * node_val;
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
            for j in 0..fwd_nodes.size() {
                let (node1, node2, node_val) = fwd_nodes.enum_entry(j);
                if node_val < cutoff {
                    continue;
                }
                let out1 = lvl.out_edges(node1);
                let out2 = lvl.out_edges(node2);
                for &e1_u32 in out1 {
                    let edge1 = e1_u32 as usize;
                    let sym1 = lvl.edge_symbol[edge1] as usize;
                    let tp1 = lvl.cond_edge_prob[edge1];
                    let base = sym1 << 2;
                    let em_row = &em_cache.table[base..base + 4];
                    for &e2_u32 in out2 {
                        let edge2 = e2_u32 as usize;
                        let sym2 = lvl.edge_symbol[edge2] as usize;
                        let ep = em_row[sym2];
                        if ep <= 0.0 {
                            continue;
                        }
                        let tp2 = lvl.cond_edge_prob[edge2];
                        let mut fwd_val = ep * node_val * (tp1 * tp2);
                        if fwd_val < MIN_VALUE && node_val > 0.0 {
                            fwd_val = MIN_VALUE;
                        }
                        out_states.push(T::make(e1_u32, e2_u32, fwd_val));
                        value_sum += fwd_val;
                    }
                }
            }
        } else {
            for j in 0..fwd_nodes.size() {
                let (node1, node2, node_val) = fwd_nodes.enum_entry(j);
                if node_val < cutoff {
                    continue;
                }
                let out1 = lvl.out_edges(node1);
                let out2 = lvl.out_edges(node2);
                for &e1_u32 in out1 {
                    let edge1 = e1_u32 as usize;
                    let sym1 = lvl.edge_symbol[edge1] as usize;
                    let tp1 = lvl.cond_edge_prob[edge1];
                    for &e2_u32 in out2 {
                        let edge2 = e2_u32 as usize;
                        let sym2 = lvl.edge_symbol[edge2] as usize;
                        let ep = gl.gl(marker, sample, sym1, sym2);
                        if ep <= 0.0 {
                            continue;
                        }
                        let tp2 = lvl.cond_edge_prob[edge2];
                        let mut fwd_val = ep * node_val * (tp1 * tp2);
                        if fwd_val < MIN_VALUE && node_val > 0.0 {
                            fwd_val = MIN_VALUE;
                        }
                        out_states.push(T::make(e1_u32, e2_u32, fwd_val));
                        value_sum += fwd_val;
                    }
                }
            }
        }

        if out_states.len() == start {
            // Cold fallback to unmasked transition probs when no edge emits ep > 0 (`--gl-ref-dag`).
            for j in 0..fwd_nodes.size() {
                let (node1, node2, node_val) = fwd_nodes.enum_entry(j);
                if node_val < cutoff {
                    continue;
                }
                let out1 = lvl.out_edges(node1);
                let out2 = lvl.out_edges(node2);
                for &e1_u32 in out1 {
                    let edge1 = e1_u32 as usize;
                    let tp1 = lvl.cond_edge_prob[edge1];
                    for &e2_u32 in out2 {
                        let edge2 = e2_u32 as usize;
                        let tp2 = lvl.cond_edge_prob[edge2];
                        let mut fwd_val = node_val * (tp1 * tp2);
                        if fwd_val < MIN_VALUE && node_val > 0.0 {
                            fwd_val = MIN_VALUE;
                        }
                        out_states.push(T::make(e1_u32, e2_u32, fwd_val));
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
                let mut max_val = 0.0f32;
                for j in 0..fwd_nodes.size() {
                    let v = fwd_nodes.enum_value(j);
                    if v > max_val {
                        max_val = v;
                    }
                }
                BEAM_REL_CUTOFF * max_val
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

                let range = trace.finish_level(start, value_sum);
                fwd_nodes.clear_for_level(lvl.n_child_nodes);
                if trace.is_u16() {
                    fwd_nodes.sum_update_trace(&trace.states16[range], lvl.edge_child_node);
                } else {
                    fwd_nodes.sum_update_trace(&trace.states32[range], lvl.edge_child_node);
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
                                if fwd_val < MIN_VALUE && node_val > 0.0 {
                                    fwd_val = MIN_VALUE;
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
            if bwd_sum <= 0.0 {
                gt_sink.write_marker(gl, marker, 0.0, n_gt, &scratch.gt_scratch);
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
                scratch.gt_scratch[genotype_index(s1, s2)] += state_prob;
                gt_probs_sum += state_prob;

                let ep = em_cache.get(gl, marker, sample, s1, s2);
                let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
                if bwd_val < MIN_VALUE && bv_norm > 0.0 {
                    bwd_val = MIN_VALUE;
                }
                if bwd_val > 0.0 {
                    bwd_nodes.sum_update(p_nodes[e1] as usize, p_nodes[e2] as usize, bwd_val);
                }
            }

            gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch);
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
        if bwd_sum <= 0.0 {
            gt_sink.write_marker(gl, marker, 0.0, n_gt, &scratch.gt_scratch);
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
            scratch.gt_scratch[genotype_index(s1, s2)] += state_prob;
            gt_probs_sum += state_prob;

            let ep = em_cache.get(gl, marker, sample, s1, s2);
            let mut bwd_val = bv_norm * (tp1 * tp2) * ep;
            if bwd_val < MIN_VALUE && bv_norm > 0.0 {
                bwd_val = MIN_VALUE;
            }
            if bwd_val > 0.0 {
                let pn1 = dag.parent_node(marker, e1);
                let pn2 = dag.parent_node(marker, e2);
                bwd_nodes.sum_update(pn1, pn2, bwd_val);
            }
        }

        gt_sink.write_marker(gl, marker, gt_probs_sum, n_gt, &scratch.gt_scratch);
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
