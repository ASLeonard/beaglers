//! Composite pseudo-reference haplotype state construction for a target haplotype,
//! matching `beagle5/imp/ImpStates.java` and `beagle5/beagleutil/CompHapSegment.java`.

use crate::imp::haplotype_coder::{ClusterSeqs, PackedSeqs};
use crate::imp::imp_data::ImpData;
use crate::imp::imp_ibs::ImpIbs;
use crate::imp::pbwt_ibs::{PbwtQueryScratch, PbwtTargView};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
enum CompactHapSegs {
    U16 {
        haps: Box<[u16]>,
        ends: Box<[u16]>,
    },
    U32 {
        haps: Box<[u32]>,
        ends: Box<[u32]>,
    },
}

/// Output buffers for fused bit-packing and error/weight scanning.
pub(crate) type FusedScanOut<'a> = (
    bool,
    usize,
    &'a mut Vec<u32>,
    &'a mut Vec<u64>,
    &'a mut Vec<u64>,
);

/// Compact per-haplotype mosaic state snapshot reused across multi-pass sub-window streaming.
#[derive(Debug, Clone)]
pub(crate) struct CachedHapMosaic {
    offsets: Box<[u32]>,
    segs: CompactHapSegs,
}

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
    tally_only: bool,
    distinct_tally_haps: Vec<u32>,
    active_ref_seq1: Vec<u16>,
    switched_slots: Vec<usize>,
    cached_ref_seq_ptr: usize,
    pbwt_scratch: PbwtQueryScratch,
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
            tally_only: false,
            distinct_tally_haps: Vec::with_capacity(max_states),
            active_ref_seq1: vec![0; max_states],
            switched_slots: Vec::with_capacity(max_states),
            cached_ref_seq_ptr: 0,
            pbwt_scratch: PbwtQueryScratch::default(),
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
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
        self.ibs_states_bits_range_cached(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range,
            alleles_match_bits,
            None,
        )
    }

    pub(crate) fn ibs_states_bits_range_cached(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        alleles_match_bits: &mut Vec<u64>,
        cached_mosaic: Option<&OnceLock<CachedHapMosaic>>,
    ) -> usize {
        self.ibs_states_bits_range_with_pbwt(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range,
            alleles_match_bits,
            cached_mosaic,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ibs_states_bits_range_with_pbwt(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        alleles_match_bits: &mut Vec<u64>,
        cached_mosaic: Option<&OnceLock<CachedHapMosaic>>,
        pbwt_picked: Option<&[(u32, u32)]>,
        pbwt_targ: Option<PbwtTargView<'_>>,
    ) -> usize {
        self.ibs_states_bits_only_or_scan(
            imp_data,
            ibs_haps,
            targ_hap,
            hmm_range,
            alleles_match_bits,
            cached_mosaic,
            pbwt_picked,
            pbwt_targ,
            None,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ibs_states_bits_only_or_scan(
        &mut self,
        imp_data: &ImpData<'_>,
        ibs_haps: &ImpIbs,
        targ_hap: usize,
        hmm_range: Range<usize>,
        alleles_match_bits: &mut Vec<u64>,
        cached_mosaic: Option<&OnceLock<CachedHapMosaic>>,
        pbwt_picked: Option<&[(u32, u32)]>,
        pbwt_targ: Option<PbwtTargView<'_>>,
        fused_scan: Option<FusedScanOut<'_>>,
    ) -> (usize, Option<(usize, usize)>) {
        let n_states = if let Some(cell) = cached_mosaic {
            if let Some(mosaic) = cell.get() {
                self.load_mosaic(mosaic)
            } else {
                let n = if let (Some(picked), Some(tv)) = (pbwt_picked, pbwt_targ) {
                    self.build_segments_from_pbwt_picked(
                        imp_data,
                        targ_hap,
                        picked,
                        tv.pbwt.step_cluster_starts(),
                    )
                } else {
                    self.build_segments(imp_data, ibs_haps, targ_hap)
                };
                let _ = cell.set(self.export_mosaic(
                    n,
                    imp_data.n_ref_haps(),
                    imp_data.n_clusters(),
                ));
                n
            }
        } else if let (Some(picked), Some(tv)) = (pbwt_picked, pbwt_targ) {
            self.build_segments_from_pbwt_picked(
                imp_data,
                targ_hap,
                picked,
                tv.pbwt.step_cluster_starts(),
            )
        } else {
            self.build_segments(imp_data, ibs_haps, targ_hap)
        };
        if imp_data.is_single_marker_clusters()
            && let Some(tv) = pbwt_targ
        {
            if let Some((need_err, flank, mm_counts, any_flanked, any_flanked_match)) = fused_scan
                && hmm_range.start == 0
                && hmm_range.end == tv.pbwt.n_targ_markers()
            {
                let res = tv.pbwt.fill_match_bits_and_scan_fast(
                    self,
                    n_states,
                    need_err,
                    flank,
                    tv.targ_bits,
                    tv.targ_multi_mask,
                    tv.targ_alleles,
                    alleles_match_bits,
                    mm_counts,
                    any_flanked,
                    any_flanked_match,
                );
                return (n_states, Some(res));
            }
            tv.pbwt.fill_match_bits_fast(
                self,
                n_states,
                hmm_range,
                tv.targ_bits,
                tv.targ_multi_mask,
                tv.targ_alleles,
                alleles_match_bits,
            );
        } else {
            let n_words = n_states.div_ceil(64);
            alleles_match_bits.resize(hmm_range.len() * n_words, 0);
            self.copy_data_bits_range(imp_data, targ_hap, n_states, hmm_range, alleles_match_bits);
        }
        (n_states, None)
    }

    fn export_mosaic(
        &self,
        n_states: usize,
        n_ref_haps: usize,
        n_clusters: usize,
    ) -> CachedHapMosaic {
        let mut offsets = Vec::with_capacity(n_states + 1);
        let mut total_segs = 0usize;
        offsets.push(0);
        for hap_vec in self.comp_hap_hap.iter().take(n_states) {
            total_segs += hap_vec.len();
            offsets.push(total_segs as u32);
        }
        let segs = if n_ref_haps <= (u16::MAX as usize) + 1 && n_clusters <= u16::MAX as usize {
            let mut haps = Vec::with_capacity(total_segs);
            let mut ends = Vec::with_capacity(total_segs);
            for j in 0..n_states {
                haps.extend(self.comp_hap_hap[j].iter().map(|&h| h as u16));
                ends.extend(self.comp_hap_end[j].iter().map(|&e| e as u16));
            }
            CompactHapSegs::U16 {
                haps: haps.into_boxed_slice(),
                ends: ends.into_boxed_slice(),
            }
        } else {
            let mut haps = Vec::with_capacity(total_segs);
            let mut ends = Vec::with_capacity(total_segs);
            for j in 0..n_states {
                haps.extend_from_slice(&self.comp_hap_hap[j]);
                ends.extend(self.comp_hap_end[j].iter().map(|&e| e as u32));
            }
            CompactHapSegs::U32 {
                haps: haps.into_boxed_slice(),
                ends: ends.into_boxed_slice(),
            }
        };
        CachedHapMosaic {
            offsets: offsets.into_boxed_slice(),
            segs,
        }
    }

    fn load_mosaic(&mut self, mosaic: &CachedHapMosaic) -> usize {
        for j in 0..self.prev_q_len {
            self.comp_hap_hap[j].clear();
            self.comp_hap_end[j].clear();
        }
        let n_states = mosaic.offsets.len().saturating_sub(1);
        match &mosaic.segs {
            CompactHapSegs::U16 { haps, ends } => {
                for j in 0..n_states {
                    let s = mosaic.offsets[j] as usize;
                    let e = mosaic.offsets[j + 1] as usize;
                    self.comp_hap_hap[j].extend(haps[s..e].iter().map(|&h| h as u32));
                    self.comp_hap_end[j].extend(ends[s..e].iter().map(|&c| c as usize));
                }
            }
            CompactHapSegs::U32 { haps, ends } => {
                for j in 0..n_states {
                    let s = mosaic.offsets[j] as usize;
                    let e = mosaic.offsets[j + 1] as usize;
                    self.comp_hap_hap[j].extend_from_slice(&haps[s..e]);
                    self.comp_hap_end[j].extend(ends[s..e].iter().map(|&c| c as usize));
                }
            }
        }
        self.prev_q_len = n_states;
        n_states
    }

    fn build_segments_from_pbwt_picked(
        &mut self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        picked: &[(u32, u32)],
        step_cluster_starts: &[usize],
    ) -> usize {
        let n_ref_haps = imp_data.n_ref_haps();
        let n_clusters = imp_data.n_clusters();
        if n_ref_haps <= self.max_states {
            for j in 0..self.prev_q_len {
                self.comp_hap_hap[j].clear();
                self.comp_hap_end[j].clear();
            }
            for h in 0..n_ref_haps {
                self.comp_hap_hap[h].push(h as u32);
                self.comp_hap_end[h].push(n_clusters);
            }
            self.prev_q_len = n_ref_haps;
            return n_ref_haps;
        }
        self.initialize_fields(n_ref_haps);
        if imp_data.is_all_non_recombinant() {
            self.tally_only = true;
            self.distinct_tally_haps.clear();
            for &(step, hap) in picked {
                self.update_step_hap(hap, step as usize, step_cluster_starts);
            }
            return self.finalize_intact_non_recomb_segments(imp_data, targ_hap);
        }
        for &(step, hap) in picked {
            self.update_step_hap(hap, step as usize, step_cluster_starts);
        }
        if self.q.is_empty() {
            self.fill_q_with_random_haps(imp_data, targ_hap);
        }
        let n_states = self.q.len();
        self.prev_q_len = n_states;
        for end_vec in self.comp_hap_end.iter_mut().take(n_states) {
            end_vec.push(n_clusters);
        }
        n_states
    }

    fn build_segments(&mut self, imp_data: &ImpData<'_>, ibs_haps: &ImpIbs, targ_hap: usize) -> usize {
        let n_ref_haps = imp_data.n_ref_haps();
        let n_clusters = imp_data.n_clusters();
        if matches!(
            imp_data.config().imp_ibs_mode,
            crate::core::ImpIbsMode::Pbwt
        ) && n_ref_haps <= self.max_states
        {
            for j in 0..self.prev_q_len {
                self.comp_hap_hap[j].clear();
                self.comp_hap_end[j].clear();
            }
            for h in 0..n_ref_haps {
                self.comp_hap_hap[h].push(h as u32);
                self.comp_hap_end[h].push(n_clusters);
            }
            self.prev_q_len = n_ref_haps;
            return n_ref_haps;
        }
        self.initialize_fields(n_ref_haps);
        if imp_data.is_all_non_recombinant() && n_ref_haps > self.max_states {
            self.tally_only = true;
            self.distinct_tally_haps.clear();
            let mut pbwt_scratch = std::mem::take(&mut self.pbwt_scratch);
            ibs_haps.populate_states(imp_data, targ_hap, self, &mut pbwt_scratch);
            self.pbwt_scratch = pbwt_scratch;
            return self.finalize_intact_non_recomb_segments(imp_data, targ_hap);
        }
        let mut pbwt_scratch = std::mem::take(&mut self.pbwt_scratch);
        ibs_haps.populate_states(imp_data, targ_hap, self, &mut pbwt_scratch);
        self.pbwt_scratch = pbwt_scratch;
        if self.q.is_empty() {
            self.fill_q_with_random_haps(imp_data, targ_hap);
        }
        let n_states = self.q.len();
        self.prev_q_len = n_states;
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

    /// Advances the forward mosaic segment cursor to cluster `m`, recording switched slots.
    #[inline]
    fn advance_to_cluster_tracking(&mut self, m: usize, n_states: usize) {
        self.switched_slots.clear();
        if m < self.next_switch_cluster {
            return;
        }
        let mut next_switch = usize::MAX;
        for j in 0..n_states {
            if m >= self.comp_hap_to_end[j] {
                while m >= self.comp_hap_to_end[j] {
                    self.comp_hap_to_list_index[j] += 1;
                    let idx = self.comp_hap_to_list_index[j];
                    self.comp_hap_to_hap[j] = self.comp_hap_hap[j][idx];
                    self.comp_hap_to_end[j] = self.comp_hap_end[j][idx];
                }
                self.switched_slots.push(j);
            }
            next_switch = next_switch.min(self.comp_hap_to_end[j]);
        }
        self.next_switch_cluster = next_switch;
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

    fn finalize_intact_non_recomb_segments(
        &mut self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
    ) -> usize {
        self.tally_only = false;
        let n_ref_haps = imp_data.n_ref_haps();
        let n_clusters = imp_data.n_clusters();
        let k = n_ref_haps.min(self.max_states);
        if k == 0 {
            self.prev_q_len = 0;
            return 0;
        }
        let counts = &self.hap_last_step;
        self.distinct_tally_haps
            .sort_unstable_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then_with(|| a.cmp(&b)));
        self.distinct_tally_haps.truncate(k);
        if self.distinct_tally_haps.len() < k {
            let mut rng = fastrand::Rng::with_seed(imp_data.config().seed ^ (targ_hap as u64));
            let start = rng.usize(0..n_ref_haps);
            for off in 0..n_ref_haps {
                if self.distinct_tally_haps.len() >= k {
                    break;
                }
                let h = (start + off) % n_ref_haps;
                if self.hap_gen[h] != self.cur_gen {
                    self.hap_gen[h] = self.cur_gen;
                    self.distinct_tally_haps.push(h as u32);
                }
            }
        }
        let n_states = self.distinct_tally_haps.len();
        for (j, &hap) in self.distinct_tally_haps.iter().enumerate() {
            self.comp_hap_hap[j].push(hap);
            self.comp_hap_end[j].push(n_clusters);
        }
        self.prev_q_len = n_states;
        n_states
    }

    #[inline]
    pub(crate) fn update_step_hap(&mut self, hap: u32, step: usize, step_starts: &[usize]) {
        if self.max_states == 0 {
            return;
        }
        let h_idx = hap as usize;
        if self.tally_only {
            if self.hap_gen[h_idx] != self.cur_gen {
                self.hap_gen[h_idx] = self.cur_gen;
                self.hap_last_step[h_idx] = 1;
                self.distinct_tally_haps.push(hap);
            } else {
                self.hap_last_step[h_idx] = self.hap_last_step[h_idx].saturating_add(1);
            }
            return;
        }
        if self.hap_gen[h_idx] != self.cur_gen {
            self.update_head_of_q();
            if self.q.len() == self.max_states {
                let mut head = self.q.pop().expect("non-empty heap").0;
                let start_marker = step_starts[head.last_ibs_step.midpoint(step)];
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
        while let Some(mut head) = self.q.peek_mut() {
            let h = head.0.hap as usize;
            debug_assert_eq!(self.hap_gen[h], self.cur_gen);
            let last_ibs_step = self.hap_last_step[h] as usize;
            if head.0.last_ibs_step == last_ibs_step {
                break;
            }
            head.0.last_ibs_step = last_ibs_step;
        }
    }

    #[inline]
    pub(crate) fn reset_cluster_row_cursor(&mut self, n_comp_haps: usize) {
        self.reset_segment_cursor(n_comp_haps);
        self.cached_ref_seq_ptr = 0;
    }

    #[inline]
    pub(crate) fn pack_next_cluster_row(
        &mut self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        shifted_targ_hap: usize,
        n_comp_haps: usize,
        m: usize,
        row_bits: &mut [u64],
    ) {
        self.advance_to_cluster_tracking(m, n_comp_haps);
        let h2s = imp_data.hap_to_seq(m);
        match h2s {
            ClusterSeqs::SeqCodedRef {
                ref_hap_to_seq,
                seq1_to_seq2,
                targ_seqs,
                ..
            } => {
                let ptr = std::sync::Arc::as_ptr(ref_hap_to_seq) as *const u16 as usize;
                if ptr != self.cached_ref_seq_ptr {
                    for j in 0..n_comp_haps {
                        self.active_ref_seq1[j] =
                            ref_hap_to_seq[self.comp_hap_to_hap[j] as usize];
                    }
                    self.cached_ref_seq_ptr = ptr;
                } else if !self.switched_slots.is_empty() {
                    for &j in &self.switched_slots {
                        self.active_ref_seq1[j] =
                            ref_hap_to_seq[self.comp_hap_to_hap[j] as usize];
                    }
                }
                let targ_allele = targ_seqs.get(targ_hap) as u32;
                let active_seq1 = &self.active_ref_seq1[..n_comp_haps];
                pack_match_words(active_seq1, row_bits, |seq1| {
                    seq1_to_seq2[seq1 as usize] == targ_allele
                });
            }
            ClusterSeqs::Direct { seqs, .. } => {
                self.cached_ref_seq_ptr = 0;
                let active_haps = &self.comp_hap_to_hap[..n_comp_haps];
                let targ_allele = seqs.get(shifted_targ_hap);
                match seqs {
                    PackedSeqs::U8(d) => {
                        let ta = targ_allele as u8;
                        pack_match_words(active_haps, row_bits, |ref_hap| {
                            d[ref_hap as usize] == ta
                        });
                    }
                    PackedSeqs::U16(d) => {
                        let ta = targ_allele as u16;
                        pack_match_words(active_haps, row_bits, |ref_hap| {
                            d[ref_hap as usize] == ta
                        });
                    }
                    PackedSeqs::U32(d) => {
                        let ta = targ_allele as u32;
                        pack_match_words(active_haps, row_bits, |ref_hap| {
                            d[ref_hap as usize] == ta
                        });
                    }
                }
            }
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
        self.reset_cluster_row_cursor(n_comp_haps);

        for m in 0..hmm_range.start {
            self.advance_to_cluster(m, n_comp_haps);
        }

        for m in hmm_range.clone() {
            let local_m = m - hmm_range.start;
            let row_bits = &mut alleles_match_bits[local_m * n_words..(local_m + 1) * n_words];
            self.pack_next_cluster_row(
                imp_data,
                targ_hap,
                shifted_targ_hap,
                n_comp_haps,
                m,
                row_bits,
            );
        }
    }

    fn fill_q_with_random_haps(&mut self, imp_data: &ImpData<'_>, targ_hap: usize) {
        debug_assert!(self.q.is_empty());
        let n_ref_haps = imp_data.n_ref_haps();
        let n_states = n_ref_haps.min(self.max_states);
        let mut rng = fastrand::Rng::with_seed(targ_hap as u64);
        for j in 0..n_states {
            let mut h = rng.usize(0..n_ref_haps);
            if n_ref_haps > 1 {
                while h == targ_hap {
                    h = rng.usize(0..n_ref_haps);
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
fn pack_match_words<T: Copy>(
    items: &[T],
    row_bits: &mut [u64],
    mut is_match: impl FnMut(T) -> bool,
) {
    let n_comp_haps = items.len();
    for (w, slot) in row_bits.iter_mut().enumerate() {
        let j_start = w << 6;
        let j_end = (j_start + 64).min(n_comp_haps);
        let mut word = 0u64;
        for (bit_idx, &item) in items[j_start..j_end].iter().enumerate() {
            word |= u64::from(is_match(item)) << bit_idx;
        }
        *slot = word;
    }
}
