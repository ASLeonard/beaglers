//! Composite reference haplotype state construction for Stage 1 HMM,
//! matching `beagle5/phase/BasicPhaseStates.java` and `beagle5/beagleutil/CompHapSegment.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::phase_data::{ClustType, MarkerCluster, SamplePhase};
use crate::phase::phase_ibs::PbwtPhaseIbs;
use crate::core::{HaplotypeMatrix, MarkerTable, Steps};
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

/// Composite haplotype segment entry in the min-heap (`beagle5/beagleutil/CompHapSegment.java`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompHapSegment {
    pub hap: usize,
    pub start_marker: usize,
    pub last_ibs_step: usize,
    pub comp_hap_index: usize,
}

impl Ord for CompHapSegment {
    /// Ascending ordering on `last_ibs_step`.
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.last_ibs_step
            .cmp(&other.last_ibs_step)
            .then_with(|| self.comp_hap_index.cmp(&other.comp_hap_index))
            .then_with(|| self.hap.cmp(&other.hap))
            .then_with(|| self.start_marker.cmp(&other.start_marker))
    }
}

impl PartialOrd for CompHapSegment {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Refreshes stale min-heap priorities in place via `BinaryHeap::peek_mut()`.
#[inline]
pub(crate) fn update_comp_heap_head(
    q: &mut BinaryHeap<Reverse<CompHapSegment>>,
    mut lookup_step: impl FnMut(usize) -> usize,
) {
    while let Some(mut head) = q.peek_mut() {
        let last_ibs_step = lookup_step(head.0.hap);
        if head.0.last_ibs_step == last_ibs_step {
            break;
        }
        head.0.last_ibs_step = last_ibs_step;
    }
}

/// Constructs composite reference haplotype states for a target sample
/// using word-level `&[u64]` comparisons on `BitArray` ranges
/// (`beagle5/phase/BasicPhaseStates.java`).
pub struct BasicPhaseStates<'a> {
    ibs_haps: &'a PbwtPhaseIbs,
    steps: &'a Steps,
    all_haps: &'a HaplotypeMatrix,
    markers: &'a MarkerTable,
    n_markers: usize,
    n_bits: usize,
    n_bit_words: usize,
    max_states: usize,
    min_steps: usize,
    cur_gen: u32,
    hap_state: Vec<(u32, u32)>,
    q: BinaryHeap<Reverse<CompHapSegment>>,
    comp_haps_words: Vec<u64>,
    comp_planes: Vec<u64>,
}

impl<'a> BasicPhaseStates<'a> {
    pub fn new(ibs_haps: &'a PbwtPhaseIbs, max_states: usize) -> Self {
        assert!(max_states >= 1, "max_states must be >= 1");
        let fpd = ibs_haps.fpd();
        let steps = &fpd.stage1_steps;
        let all_haps = ibs_haps.all_haps();
        let markers = all_haps.markers();
        let n_markers = all_haps.n_markers();
        let n_haps = all_haps.n_haps();
        let phase_step = fpd.ibs_step;
        let min_steps = 200usize.max((1.0f32 / phase_step).ceil() as usize);
        let n_bits = markers.total_hap_bits() as usize;
        let n_bit_words = n_bits.div_ceil(64);
        let comp_haps_words = vec![0u64; max_states * n_bit_words];
        let max_plane_words = max_states.div_ceil(64);

        Self {
            ibs_haps,
            steps,
            all_haps,
            markers,
            n_markers,
            n_bits,
            n_bit_words,
            max_states,
            min_steps,
            cur_gen: 1,
            hap_state: vec![(0u32, 0u32); n_haps],
            q: BinaryHeap::with_capacity(max_states),
            comp_haps_words,
            comp_planes: Vec::with_capacity(n_bits * max_plane_words),
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
    }

    /// Populates packed 64-state `u64` mismatch bitplanes `mismatches_0_bits`, `mismatches_1_bits`,
    /// `mismatches_2_bits` (row-major `[cluster * plane_stride + word]`), `chains_equal[cluster]`,
    /// and `ref_at_missing_gt` for `PhaseBaum2`. Returns `n_states`.
    #[allow(clippy::too_many_arguments)]
    pub fn ibs_states_for_baum(
        &mut self,
        mc: &MarkerCluster,
        sample_phase: &SamplePhase,
        ref_at_missing_gt: &mut Vec<u8>,
        mismatches_0_bits: &mut [u64],
        mismatches_1_bits: &mut [u64],
        mismatches_2_bits: &mut [u64],
        chains_equal: &mut [bool],
        plane_stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(sample_phase.sample());
        let n_miss = sample_phase.n_missing() + sample_phase.n_masked();
        ref_at_missing_gt.resize(n_miss * n_comp_haps, 0);
        self.copy_data_for_baum(
            mc,
            sample_phase,
            n_comp_haps,
            ref_at_missing_gt,
            mismatches_0_bits,
            mismatches_1_bits,
            mismatches_2_bits,
            chains_equal,
            plane_stride,
        );
        n_comp_haps
    }

    /// Populates packed 64-state `u64` mismatch bitplanes `n_mismatches_1_bits` and
    /// `n_mismatches_2_bits` (row-major `[marker * plane_stride + word]`)
    /// for `HmmParamData` EM estimation. Returns `n_states`.
    pub fn ibs_states_for_em(
        &mut self,
        sample: usize,
        n_mismatches_1_bits: &mut [u64],
        n_mismatches_2_bits: &mut [u64],
        plane_stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(sample);
        self.copy_data_for_em(
            sample,
            n_comp_haps,
            n_mismatches_1_bits,
            n_mismatches_2_bits,
            plane_stride,
        );
        n_comp_haps
    }

    fn set_comp_ref_haps(&mut self, sample: usize) -> usize {
        self.q.clear();
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for slot in &mut self.hap_state {
                slot.0 = 0;
            }
            self.cur_gen = 1;
        }
        let fpd = self.ibs_haps.fpd();
        if fpd.is_stage1_all_non_recomb() {
            let mut distinct = Vec::with_capacity(self.max_states);
            for b in 0..self.ibs_haps.n_batches() {
                let pairs = self.ibs_haps.sample_batch_pairs(b, sample);
                for pair in pairs.as_chunks::<2>().0 {
                    for &raw in pair {
                        if raw >= 0 {
                            let h = raw as usize;
                            if is_valid_template_hap(fpd, sample, h) {
                                if self.hap_state[h].0 != self.cur_gen {
                                    self.hap_state[h] = (self.cur_gen, 1);
                                    distinct.push(h);
                                } else {
                                    self.hap_state[h].1 = self.hap_state[h].1.saturating_add(1);
                                }
                            }
                        }
                    }
                }
            }
            let hap_state = &self.hap_state;
            distinct.sort_unstable_by(|&a, &b| {
                hap_state[b].1.cmp(&hap_state[a].1).then_with(|| a.cmp(&b))
            });
            distinct.truncate(self.max_states);
            let n_haps = self.all_haps.n_haps();
            if distinct.len() < self.max_states && n_haps > 0 {
                let mut rng =
                    fastrand::Rng::with_seed(self.ibs_haps.seed().wrapping_add(sample as u64));
                let start = rng.usize(0..n_haps);
                for off in 0..n_haps {
                    if distinct.len() >= self.max_states {
                        break;
                    }
                    let h = (start + off) % n_haps;
                    if self.hap_state[h].0 != self.cur_gen && is_valid_template_hap(fpd, sample, h) {
                        self.hap_state[h] = (self.cur_gen, 0);
                        distinct.push(h);
                    }
                }
            }
            let end_bit = self.markers.cum_hap_bits(self.n_markers) as usize;
            let n_comp_haps = distinct.len();
            for (j, &h) in distinct.iter().enumerate() {
                let row_off = j * self.n_bit_words;
                copy_bits_same_range(
                    &mut self.comp_haps_words[row_off..row_off + self.n_bit_words],
                    self.all_haps.hap_bits(h).words(),
                    0,
                    end_bit,
                );
            }
            self.transpose_comp_haps(n_comp_haps);
            return n_comp_haps;
        }
        let has_haploid_steps = fpd.stage1_step_haploid.is_some();
        let sample_is_hemi = has_haploid_steps && fpd.stage1_targ_gt.samples().is_hemizygous(sample);
        if !has_haploid_steps {
            for b in 0..self.ibs_haps.n_batches() {
                let base_step = self.ibs_haps.batch_start_step(b);
                let pairs = self.ibs_haps.sample_batch_pairs(b, sample);
                for (local_step, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
                    let step = base_step + local_step;
                    let ibs_hap1 = pair[0];
                    if ibs_hap1 >= 0 {
                        self.add_ibs_hap(ibs_hap1 as usize, step);
                    }
                    let ibs_hap2 = pair[1];
                    if ibs_hap2 >= 0 {
                        self.add_ibs_hap(ibs_hap2 as usize, step);
                    }
                }
            }
        } else {
            for b in 0..self.ibs_haps.n_batches() {
                let base_step = self.ibs_haps.batch_start_step(b);
                let pairs = self.ibs_haps.sample_batch_pairs(b, sample);
                for (local_step, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
                    let step = base_step + local_step;
                    let ibs_hap1 = pair[0];
                    if ibs_hap1 >= 0 {
                        self.add_ibs_hap(ibs_hap1 as usize, step);
                    }
                    let skip_pair1 = (sample_is_hemi || fpd.is_stage1_step_all_1n(step))
                        && fpd.is_stage1_step_haploid(step);
                    if !skip_pair1 {
                        let ibs_hap2 = pair[1];
                        if ibs_hap2 >= 0 {
                            self.add_ibs_hap(ibs_hap2 as usize, step);
                        }
                    }
                }
            }
        }
        if self.q.is_empty() {
            self.fill_q_with_random_haps(sample);
        }
        let n_comp_haps = self.copy_final_ref_segs();
        self.transpose_comp_haps(n_comp_haps);
        n_comp_haps
    }

    fn transpose_comp_haps(&mut self, n_comp_haps: usize) {
        let n_plane_words = n_comp_haps.div_ceil(64);
        self.comp_planes.resize(self.n_bits * n_plane_words, 0);
        if n_comp_haps == 0 || self.n_bits == 0 {
            return;
        }
        let n_bit_words = self.n_bit_words;
        for w in 0..n_plane_words {
            let j_base = w << 6;
            let block_states = (n_comp_haps - j_base).min(64);
            for word_idx in 0..n_bit_words {
                let mut tile = [0u64; 64];
                let mut row_off = j_base * n_bit_words + word_idx;
                for slot in &mut tile[..block_states] {
                    *slot = self.comp_haps_words[row_off];
                    row_off += n_bit_words;
                }
                transpose_64x64(&mut tile);
                let b_base = word_idx << 6;
                let block_bits = (self.n_bits - b_base).min(64);
                for (c, &row_word) in tile[..block_bits].iter().enumerate() {
                    self.comp_planes[(b_base + c) * n_plane_words + w] = row_word;
                }
            }
        }
    }

    #[inline]
    fn add_ibs_hap(&mut self, ibs_hap: usize, step: usize) {
        if self.hap_state[ibs_hap].0 != self.cur_gen {
            self.update_head_of_q();
            let should_evict = self.q.len() == self.max_states
                || self
                    .q
                    .peek()
                    .is_some_and(|head| step.saturating_sub(head.0.last_ibs_step) >= self.min_steps);

            if should_evict {
                let mut head = self.q.pop().unwrap().0;
                let index = head.comp_hap_index;
                let prev_hap = head.hap;
                let prev_start = head.start_marker;
                let next_start = self.steps.start(head.last_ibs_step.midpoint(step));
                self.hap_state[prev_hap].0 = 0;
                let start_bit = self.markers.cum_hap_bits(prev_start) as usize;
                let end_bit = self.markers.cum_hap_bits(next_start) as usize;
                let row_off = index * self.n_bit_words;
                copy_bits_same_range(
                    &mut self.comp_haps_words[row_off..row_off + self.n_bit_words],
                    self.all_haps.hap_bits(prev_hap).words(),
                    start_bit,
                    end_bit,
                );

                head.hap = ibs_hap;
                head.start_marker = next_start;
                head.last_ibs_step = step;
                self.q.push(Reverse(head));
            } else {
                let index = self.q.len();
                self.q.push(Reverse(CompHapSegment {
                    hap: ibs_hap,
                    start_marker: 0,
                    last_ibs_step: step,
                    comp_hap_index: index,
                }));
            }
            self.hap_state[ibs_hap].0 = self.cur_gen;
        }
        self.hap_state[ibs_hap].1 = step as u32;
    }

    #[inline]
    fn update_head_of_q(&mut self) {
        let hap_state = &self.hap_state;
        let cur_gen = self.cur_gen;
        update_comp_heap_head(&mut self.q, |hap| {
            debug_assert_eq!(hap_state[hap].0, cur_gen);
            hap_state[hap].1 as usize
        });
    }

    fn copy_final_ref_segs(&mut self) -> usize {
        let n_comp_haps = self.q.len();
        let end_bit = self.markers.cum_hap_bits(self.n_markers) as usize;
        while let Some(Reverse(head)) = self.q.pop() {
            let start_bit = self.markers.cum_hap_bits(head.start_marker) as usize;
            let row_off = head.comp_hap_index * self.n_bit_words;
            copy_bits_same_range(
                &mut self.comp_haps_words[row_off..row_off + self.n_bit_words],
                self.all_haps.hap_bits(head.hap).words(),
                start_bit,
                end_bit,
            );
        }
        n_comp_haps
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_data_for_baum(
        &self,
        mc: &MarkerCluster,
        sample_phase: &SamplePhase,
        n_comp_haps: usize,
        ref_at_missing_gt: &mut [u8],
        mismatches_0_bits: &mut [u64],
        mismatches_1_bits: &mut [u64],
        mismatches_2_bits: &mut [u64],
        chains_equal: &mut [bool],
        plane_stride: usize,
    ) {
        let n_plane_words = n_comp_haps.div_ceil(64);
        let last_word_mask = if (n_comp_haps & 63) == 0 {
            u64::MAX
        } else {
            (1u64 << (n_comp_haps & 63)) - 1
        };
        let hap1 = sample_phase.hap1();
        let hap2 = sample_phase.hap2();
        let mut miss_index = 0usize;
        let n_clusters = mc.n_clusters();

        for (c, chain_eq) in chains_equal.iter_mut().enumerate().take(n_clusters) {
            let row_off = c * plane_stride;
            let mm0 = &mut mismatches_0_bits[row_off..row_off + n_plane_words];
            let mm1 = &mut mismatches_1_bits[row_off..row_off + n_plane_words];
            let mm2 = &mut mismatches_2_bits[row_off..row_off + n_plane_words];

            let m_start = mc.cluster_start(c);
            let m_end = mc.cluster_end(c);
            let ctype = sample_phase.clust_type(c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                debug_assert_eq!(m_end - m_start, 1);
                mm0.fill(0);
                *chain_eq = true;

                let ref_alleles = &mut ref_at_missing_gt
                    [miss_index * n_comp_haps..(miss_index + 1) * n_comp_haps];
                miss_index += 1;
                let bit_start = self.markers.cum_hap_bits(m_start) as usize;
                let bpa = self.markers.bits_per_allele(m_start) as usize;
                if bpa == 0 {
                    ref_alleles.fill(0);
                } else if bpa == 1 {
                    let plane = &self.comp_planes
                        [bit_start * n_plane_words..(bit_start + 1) * n_plane_words];
                    for (w, &word_val) in plane.iter().enumerate() {
                        let base = w << 6;
                        let cnt = (n_comp_haps - base).min(64);
                        let mut word = word_val;
                        for slot in &mut ref_alleles[base..base + cnt] {
                            *slot = (word & 1) as u8;
                            word >>= 1;
                        }
                    }
                } else {
                    ref_alleles.fill(0);
                    for bit in 0..bpa {
                        let b = bit_start + bit;
                        let plane =
                            &self.comp_planes[b * n_plane_words..(b + 1) * n_plane_words];
                        for (j, slot) in ref_alleles.iter_mut().enumerate() {
                            *slot |= (((plane[j >> 6] >> (j & 63)) & 1) as u8) << bit;
                        }
                    }
                }
            } else if ctype == ClustType::HomozygousGt {
                let b_start = self.markers.cum_hap_bits(m_start) as usize;
                let b_end = self.markers.cum_hap_bits(m_end) as usize;
                *chain_eq = true;
                if b_start < b_end {
                    let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(b_start)));
                    let plane = &self.comp_planes
                        [b_start * n_plane_words..(b_start + 1) * n_plane_words];
                    for w in 0..n_plane_words {
                        mm0[w] = plane[w] ^ mask1;
                    }
                    for b in (b_start + 1)..b_end {
                        let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(b)));
                        let plane =
                            &self.comp_planes[b * n_plane_words..(b + 1) * n_plane_words];
                        for w in 0..n_plane_words {
                            mm0[w] |= plane[w] ^ mask1;
                        }
                    }
                    if n_plane_words > 0 {
                        mm0[n_plane_words - 1] &= last_word_mask;
                    }
                } else {
                    mm0.fill(0);
                }
            } else {
                let b_start = self.markers.cum_hap_bits(m_start) as usize;
                let b_end = self.markers.cum_hap_bits(m_end) as usize;
                *chain_eq = false;
                mm0.fill(0);
                if b_start < b_end {
                    let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(b_start)));
                    let mask2 = 0u64.wrapping_sub(u64::from(hap2.get(b_start)));
                    let plane = &self.comp_planes
                        [b_start * n_plane_words..(b_start + 1) * n_plane_words];
                    for w in 0..n_plane_words {
                        let p = plane[w];
                        mm1[w] = p ^ mask1;
                        mm2[w] = p ^ mask2;
                    }
                    for b in (b_start + 1)..b_end {
                        let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(b)));
                        let mask2 = 0u64.wrapping_sub(u64::from(hap2.get(b)));
                        let plane =
                            &self.comp_planes[b * n_plane_words..(b + 1) * n_plane_words];
                        for w in 0..n_plane_words {
                            let p = plane[w];
                            mm1[w] |= p ^ mask1;
                            mm2[w] |= p ^ mask2;
                        }
                    }
                    if n_plane_words > 0 {
                        mm1[n_plane_words - 1] &= last_word_mask;
                        mm2[n_plane_words - 1] &= last_word_mask;
                    }
                } else {
                    mm1.fill(0);
                    mm2.fill(0);
                }
            }
        }
    }

    fn copy_data_for_em(
        &self,
        sample: usize,
        n_comp_haps: usize,
        n_mismatches_1_bits: &mut [u64],
        n_mismatches_2_bits: &mut [u64],
        plane_stride: usize,
    ) {
        let n_plane_words = n_comp_haps.div_ceil(64);
        if n_plane_words == 0 {
            return;
        }
        let h1 = sample << 1;
        let h2 = h1 | 1;
        let hap1 = self.all_haps.hap_bits(h1);
        let hap2 = self.all_haps.hap_bits(h2);
        for m in 0..self.n_markers {
            let bit_start = self.markers.cum_hap_bits(m) as usize;
            let bpa = self.markers.bits_per_allele(m) as usize;
            let row_off = m * plane_stride;
            let mm1 = &mut n_mismatches_1_bits[row_off..row_off + n_plane_words];
            let mm2 = &mut n_mismatches_2_bits[row_off..row_off + n_plane_words];
            if bpa == 0 {
                mm1.fill(0);
                mm2.fill(0);
            } else {
                let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(bit_start)));
                let mask2 = 0u64.wrapping_sub(u64::from(hap2.get(bit_start)));
                let plane =
                    &self.comp_planes[bit_start * n_plane_words..(bit_start + 1) * n_plane_words];
                for w in 0..n_plane_words {
                    let p = plane[w];
                    mm1[w] = p ^ mask1;
                    mm2[w] = p ^ mask2;
                }
                if bpa > 1 {
                    for bit in 1..bpa {
                        let b = bit_start + bit;
                        let mask1 = 0u64.wrapping_sub(u64::from(hap1.get(b)));
                        let mask2 = 0u64.wrapping_sub(u64::from(hap2.get(b)));
                        let plane = &self.comp_planes[b * n_plane_words..(b + 1) * n_plane_words];
                        for w in 0..n_plane_words {
                            let p = plane[w];
                            mm1[w] |= p ^ mask1;
                            mm2[w] |= p ^ mask2;
                        }
                    }
                }
            }
        }
    }

    fn fill_q_with_random_haps(&mut self, sample: usize) {
        debug_assert!(self.q.is_empty());
        let n_haps = self.all_haps.n_haps();
        if n_haps == 0 {
            return;
        }
        let fpd = self.ibs_haps.fpd();
        let mut rng = fastrand::Rng::with_seed(self.ibs_haps.seed().wrapping_add(sample as u64));
        let start = rng.usize(0..n_haps);
        let mut comp_hap_index = 0usize;
        for off in 0..n_haps {
            if comp_hap_index >= self.max_states {
                break;
            }
            let h = (start + off) % n_haps;
            if !is_valid_template_hap(fpd, sample, h) {
                continue;
            }
            if self.hap_state[h].0 != self.cur_gen {
                self.q.push(Reverse(CompHapSegment {
                    hap: h,
                    start_marker: 0,
                    last_ibs_step: 0,
                    comp_hap_index,
                }));
                comp_hap_index += 1;
                self.hap_state[h] = (self.cur_gen, 0);
            }
        }
    }
}

#[inline]
pub(crate) fn is_valid_template_hap(fpd: &FixedPhaseData, sample: usize, h: usize) -> bool {
    let own = fpd.sample_hap_range_in_all_haps(sample);
    if own.contains(&h) {
        return false;
    }
    let n_targ_haps = fpd.stage1_targ_gt.n_haps();
    if h < n_targ_haps {
        let s = h >> 1;
        if fpd.stage1_all_female_absent && fpd.stage1_targ_gt.samples().is_female(s) {
            return false;
        }
        if fpd.stage1_all_haploid
            && (h & 1) == 1
            && fpd.stage1_targ_gt.samples().is_site_hemizygous_all1n(
                s,
                true,
                fpd.stage1_all_female_absent,
                fpd.stage1_all_1n,
            )
        {
            return false;
        }
    }
    true
}

/// Copies bits `[from, to)` from `src` into the same indices `[from, to)` of `dst`
/// (matching `BitArray::copy_from`).
#[inline]
fn copy_bits_same_range(dst: &mut [u64], src: &[u64], from: usize, to: usize) {
    if from == to {
        return;
    }
    let start_word = from >> 6;
    let end_word = (to - 1) >> 6;
    let start_word_mask = u64::MAX << (from & 63);
    let rem = to & 63;
    let end_word_mask = if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    };
    if start_word == end_word {
        let mask = start_word_mask & end_word_mask;
        dst[start_word] ^= (dst[start_word] ^ src[start_word]) & mask;
    } else {
        dst[start_word] ^= (dst[start_word] ^ src[start_word]) & start_word_mask;
        dst[start_word + 1..end_word].copy_from_slice(&src[start_word + 1..end_word]);
        dst[end_word] ^= (dst[end_word] ^ src[end_word]) & end_word_mask;
    }
}

/// In-place 64x64 SWAR bit-matrix transpose (Hacker's Delight).
#[inline]
pub fn transpose_64x64(a: &mut [u64; 64]) {
    let mut j = 32usize;
    let mut m = 0x0000_0000_FFFF_FFFFu64;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            for i in k..(k + j) {
                let t = ((a[i] >> j) ^ a[i + j]) & m;
                a[i + j] ^= t;
                a[i] ^= t << j;
            }
            k += j << 1;
        }
        j >>= 1;
        m ^= m << j;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_64x64_matches_naive() {
        let mut src = [0u64; 64];
        for (r, slot) in src.iter_mut().enumerate() {
            let mut v = 0u64;
            for c in 0..64 {
                if (r * 17 + c * 31 + 7) % 5 == 0 {
                    v |= 1u64 << c;
                }
            }
            *slot = v;
        }
        let mut transposed = src;
        transpose_64x64(&mut transposed);
        for (c, &row) in transposed.iter().enumerate() {
            for (r, &orig) in src.iter().enumerate() {
                let got = (row >> r) & 1;
                let exp = (orig >> c) & 1;
                assert_eq!(got, exp, "mismatch at r={r}, c={c}");
            }
        }
    }
}
