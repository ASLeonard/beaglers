//! Composite pseudo-reference haplotype state construction for a target haplotype,
//! matching `beagle5/imp/ImpStates.java` and `beagle5/beagleutil/CompHapSegment.java`.

use crate::imp::coded_steps::CodedSteps;
use crate::imp::haplotype_coder::{ClusterSeqs, PackedSeqs};
use crate::imp::imp_data::ImpData;
use crate::imp::imp_ibs::ImpIbs;
use crate::core::BeagleRng;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::ops::Range;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct CompHapSegment {
    hap: u32,
    last_ibs_step: usize,
    comp_hap_index: usize,
}

impl Ord for CompHapSegment {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.last_ibs_step
            .cmp(&other.last_ibs_step)
            .then_with(|| self.comp_hap_index.cmp(&other.comp_hap_index))
            .then_with(|| self.hap.cmp(&other.hap))
    }
}

impl PartialOrd for CompHapSegment {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Reusable state builder producing mosaic composite reference states (`beagle5/imp/ImpStates.java`).
pub struct ImpStates {
    max_states: usize,
    cur_gen: u32,
    hap_gen: Vec<u32>,
    hap_last_step: Vec<u32>,
    q: BinaryHeap<Reverse<CompHapSegment>>,
    pub(crate) comp_hap_hap: Vec<Vec<u32>>,
    pub(crate) comp_hap_end: Vec<Vec<usize>>,
    comp_hap_to_list_index: Vec<usize>,
    comp_hap_to_hap: Vec<u32>,
    comp_hap_to_end: Vec<usize>,
    next_switch_cluster: usize,
    prev_q_len: usize,
}

impl ImpStates {
    pub fn new(max_states: usize) -> Self {
        Self {
            max_states,
            cur_gen: 1,
            hap_gen: Vec::new(),
            hap_last_step: Vec::new(),
            q: BinaryHeap::with_capacity(max_states),
            comp_hap_hap: vec![Vec::new(); max_states],
            comp_hap_end: vec![Vec::new(); max_states],
            comp_hap_to_list_index: vec![0; max_states],
            comp_hap_to_hap: vec![0; max_states],
            comp_hap_to_end: vec![0; max_states],
            next_switch_cluster: usize::MAX,
            prev_q_len: 0,
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
    }

    /// Populates packed 64-state `u64` `alleles_match_bits` (`n_clusters * n_states.div_ceil(64)`)
    /// without materializing `hap_indices`, keeping mosaic segments ready for forward traversal.
    pub fn ibs_states_bits(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        alleles_match_bits: &mut Vec<u64>,
    ) -> usize {
        self.ibs_states_bits_range(
            imp_data,
            ibs_haps,
            targ_hap,
            0..imp_data.n_clusters(),
            alleles_match_bits,
        )
    }

    /// Populates packed 64-state `u64` `alleles_match_bits` for `hmm_range` clusters
    /// (`hmm_range.len() * n_states.div_ceil(64)`), building full-window mosaic segments once.
    pub fn ibs_states_bits_range(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        alleles_match_bits: &mut Vec<u64>,
    ) -> usize {
        let n_states = self.build_segments(imp_data, ibs_haps, targ_hap);
        let n_words = n_states.div_ceil(64);
        alleles_match_bits.resize(hmm_range.len() * n_words, 0);
        self.copy_data_bits_range(imp_data, targ_hap, n_states, hmm_range, alleles_match_bits);
        n_states
    }

    /// Populates flat `(n_clusters * n_states)` `hap_indices` and `alleles_match` buffers
    /// for `targ_hap` and returns `n_states`.
    pub fn ibs_states(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hap_indices: &mut Vec<u32>,
        alleles_match: &mut Vec<u8>,
    ) -> usize {
        let n_states = self.build_segments(imp_data, ibs_haps, targ_hap);
        let needed = imp_data.n_clusters() * n_states;
        hap_indices.resize(needed, 0);
        alleles_match.resize(needed, 0);
        self.copy_data(imp_data, targ_hap, n_states, hap_indices, alleles_match);
        n_states
    }

    fn build_segments(&mut self, imp_data: &ImpData<'_>, ibs_haps: &ImpIbs, targ_hap: usize) -> usize {
        self.initialize_fields(imp_data.n_ref_haps());
        let coded_steps = ibs_haps.coded_steps();
        for step in 0..coded_steps.n_steps() {
            for &hap in ibs_haps.ibs_haps(targ_hap, step) {
                self.update_fields(hap, step, coded_steps);
            }
        }
        if self.q.is_empty() {
            self.fill_q_with_random_haps(imp_data, targ_hap);
        }
        let n_states = self.q.len();
        self.prev_q_len = n_states;
        let n_clusters = imp_data.n_clusters();
        for end_vec in self.comp_hap_end.iter_mut().take(n_states) {
            end_vec.push(n_clusters);
        }
        n_states
    }

    /// Resets the forward mosaic segment cursor to cluster `0` for `n_states` active states.
    #[inline]
    pub fn reset_segment_cursor(&mut self, n_states: usize) {
        let mut next_switch = usize::MAX;
        for j in 0..n_states {
            self.comp_hap_to_list_index[j] = 0;
            self.comp_hap_to_hap[j] = self.comp_hap_hap[j][0];
            let end = self.comp_hap_end[j][0];
            self.comp_hap_to_end[j] = end;
            next_switch = next_switch.min(end);
        }
        self.next_switch_cluster = next_switch;
    }

    /// Advances the forward mosaic segment cursor to cluster `m` (O(1) when no state switches).
    #[inline]
    pub fn advance_to_cluster(&mut self, m: usize, n_states: usize) {
        if m < self.next_switch_cluster {
            return;
        }
        let mut next_switch = usize::MAX;
        for j in 0..n_states {
            while m >= self.comp_hap_to_end[j] {
                self.comp_hap_to_list_index[j] += 1;
                let idx = self.comp_hap_to_list_index[j];
                self.comp_hap_to_hap[j] = self.comp_hap_hap[j][idx];
                self.comp_hap_to_end[j] = self.comp_hap_end[j][idx];
            }
            next_switch = next_switch.min(self.comp_hap_to_end[j]);
        }
        self.next_switch_cluster = next_switch;
    }

    /// Returns the active reference haplotype index for state `j` at the current cursor cluster.
    #[inline]
    pub fn current_hap(&self, j: usize) -> u32 {
        self.comp_hap_to_hap[j]
    }

    /// Returns the active reference haplotype slice for states `0..n_states` at the current cursor cluster.
    #[inline]
    pub(crate) fn active_haps(&self, n_states: usize) -> &[u32] {
        &self.comp_hap_to_hap[..n_states]
    }

    fn initialize_fields(&mut self, n_ref_haps: usize) {
        if self.hap_gen.len() < n_ref_haps {
            self.hap_gen.resize(n_ref_haps, 0);
            self.hap_last_step.resize(n_ref_haps, 0);
        }
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            self.hap_gen.fill(0);
            self.cur_gen = 1;
        }
        for j in 0..self.prev_q_len {
            self.comp_hap_hap[j].clear();
            self.comp_hap_end[j].clear();
        }
        self.q.clear();
    }

    #[inline]
    fn update_fields(&mut self, hap: u32, step: usize, coded_steps: &CodedSteps) {
        if self.max_states == 0 {
            return;
        }
        let h_idx = hap as usize;
        if self.hap_gen[h_idx] != self.cur_gen {
            self.update_head_of_q();
            if self.q.len() == self.max_states {
                let mut head = self.q.pop().expect("non-empty heap").0;
                let start_marker = coded_steps.step_start((head.last_ibs_step + step) >> 1);
                self.hap_gen[head.hap as usize] = 0;
                self.comp_hap_hap[head.comp_hap_index].push(hap);
                self.comp_hap_end[head.comp_hap_index].push(start_marker);
                head.hap = hap;
                head.last_ibs_step = step;
                self.q.push(Reverse(head));
            } else {
                let comp_hap_index = self.q.len();
                self.comp_hap_hap[comp_hap_index].push(hap);
                self.q.push(Reverse(CompHapSegment {
                    hap,
                    last_ibs_step: step,
                    comp_hap_index,
                }));
            }
            self.hap_gen[h_idx] = self.cur_gen;
        }
        self.hap_last_step[h_idx] = step as u32;
    }

    #[inline]
    fn update_head_of_q(&mut self) {
        while let Some(&Reverse(head)) = self.q.peek() {
            debug_assert_eq!(self.hap_gen[head.hap as usize], self.cur_gen);
            let last_ibs_step = self.hap_last_step[head.hap as usize] as usize;
            if head.last_ibs_step == last_ibs_step {
                break;
            }
            let mut popped = self.q.pop().unwrap().0;
            popped.last_ibs_step = last_ibs_step;
            self.q.push(Reverse(popped));
        }
    }

    fn copy_data_bits_range(
        &mut self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        n_comp_haps: usize,
        hmm_range: Range<usize>,
        alleles_match_bits: &mut [u64],
    ) {
        let n_words = n_comp_haps.div_ceil(64);
        let shifted_targ_hap = imp_data.n_ref_haps() + targ_hap;
        self.reset_segment_cursor(n_comp_haps);

        for m in 0..hmm_range.start {
            self.advance_to_cluster(m, n_comp_haps);
        }

        for m in hmm_range.clone() {
            self.advance_to_cluster(m, n_comp_haps);
            let local_m = m - hmm_range.start;
            let h2s = imp_data.hap_to_seq(m);
            let row_bits = &mut alleles_match_bits[local_m * n_words..(local_m + 1) * n_words];
            let active_haps = &self.comp_hap_to_hap[..n_comp_haps];
            match h2s {
                ClusterSeqs::SeqCodedRef {
                    ref_hap_to_seq,
                    seq1_to_seq2,
                    targ_seqs,
                    ..
                } => {
                    let targ_allele = targ_seqs.get(targ_hap) as u32;
                    pack_match_words(active_haps, row_bits, |ref_hap| {
                        seq1_to_seq2[ref_hap_to_seq[ref_hap] as usize] == targ_allele
                    });
                }
                ClusterSeqs::Direct { seqs, .. } => {
                    let targ_allele = seqs.get(shifted_targ_hap);
                    match seqs {
                        PackedSeqs::U8(d) => {
                            let ta = targ_allele as u8;
                            pack_match_words(active_haps, row_bits, |ref_hap| d[ref_hap] == ta);
                        }
                        PackedSeqs::U16(d) => {
                            let ta = targ_allele as u16;
                            pack_match_words(active_haps, row_bits, |ref_hap| d[ref_hap] == ta);
                        }
                        PackedSeqs::U32(d) => {
                            let ta = targ_allele as u32;
                            pack_match_words(active_haps, row_bits, |ref_hap| d[ref_hap] == ta);
                        }
                    }
                }
            }
        }
    }

    fn copy_data(
        &mut self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        n_comp_haps: usize,
        hap_indices: &mut [u32],
        alleles_match: &mut [u8],
    ) {
        let n_clusters = imp_data.n_clusters();
        let shifted_targ_hap = imp_data.n_ref_haps() + targ_hap;
        self.reset_segment_cursor(n_comp_haps);

        for m in 0..n_clusters {
            self.advance_to_cluster(m, n_comp_haps);
            let h2s = imp_data.hap_to_seq(m);
            let targ_allele = h2s.get(shifted_targ_hap);
            let row = m * n_comp_haps;
            for j in 0..n_comp_haps {
                let ref_hap = self.comp_hap_to_hap[j];
                hap_indices[row + j] = ref_hap;
                alleles_match[row + j] = u8::from(h2s.get(ref_hap as usize) == targ_allele);
            }
        }
    }

    fn fill_q_with_random_haps(&mut self, imp_data: &ImpData<'_>, targ_hap: usize) {
        debug_assert!(self.q.is_empty());
        let n_ref_haps = imp_data.n_ref_haps();
        let n_states = n_ref_haps.min(self.max_states);
        let mut rng = BeagleRng::new(targ_hap as i64);
        for j in 0..n_states {
            let mut h = rng.next_int(n_ref_haps as i32) as usize;
            if n_ref_haps > 1 {
                while h == targ_hap {
                    h = rng.next_int(n_ref_haps as i32) as usize;
                }
            }
            let h_u32 = h as u32;
            self.comp_hap_hap[j].push(h_u32);
            self.q.push(Reverse(CompHapSegment {
                hap: h_u32,
                last_ibs_step: 0,
                comp_hap_index: j,
            }));
        }
    }
}

#[inline(always)]
fn pack_match_words(
    active_haps: &[u32],
    row_bits: &mut [u64],
    mut is_match: impl FnMut(usize) -> bool,
) {
    let n_comp_haps = active_haps.len();
    for (w, slot) in row_bits.iter_mut().enumerate() {
        let j_start = w << 6;
        let j_end = (j_start + 64).min(n_comp_haps);
        let mut word = 0u64;
        for (bit_idx, &ref_hap) in active_haps[j_start..j_end].iter().enumerate() {
            word |= u64::from(is_match(ref_hap as usize)) << bit_idx;
        }
        *slot = word;
    }
}
