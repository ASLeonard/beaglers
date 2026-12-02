//! Composite reference haplotype state construction for Stage 1 HMM,
//! matching `beagle5/phase/BasicPhaseStates.java` and `beagle5/beagleutil/CompHapSegment.java`.

use crate::phase_data::{ClustType, MarkerCluster, SamplePhase};
use crate::phase_ibs::PbwtPhaseIbs;
use beaglers_core::{BitArray, HaplotypeMatrix, JavaRng, MarkerTable, Steps};
use rustc_hash::FxHashMap;
use std::cmp::Ordering;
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
    /// Reversed ordering so `BinaryHeap` acts as a min-heap on `last_ibs_step`.
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .last_ibs_step
            .cmp(&self.last_ibs_step)
            .then_with(|| other.comp_hap_index.cmp(&self.comp_hap_index))
    }
}

impl PartialOrd for CompHapSegment {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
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
    max_states: usize,
    min_steps: usize,
    hap_to_last_ibs_step: FxHashMap<usize, usize>,
    q: BinaryHeap<CompHapSegment>,
    comp_haps: Vec<BitArray>,
}

impl<'a> BasicPhaseStates<'a> {
    pub fn new(ibs_haps: &'a PbwtPhaseIbs, max_states: usize) -> Self {
        assert!(max_states >= 1, "max_states must be >= 1");
        let fpd = ibs_haps.fpd();
        let steps = &fpd.stage1_steps;
        let all_haps = ibs_haps.all_haps();
        let markers = all_haps.markers();
        let n_markers = all_haps.n_markers();
        let phase_step = fpd.ibs_step;
        let min_steps = 200usize.max((1.0f32 / phase_step).ceil() as usize);
        let n_bits = markers.total_hap_bits() as usize;
        let comp_haps = vec![BitArray::new(n_bits); max_states];

        Self {
            ibs_haps,
            steps,
            all_haps,
            markers,
            n_markers,
            max_states,
            min_steps,
            hap_to_last_ibs_step: FxHashMap::with_capacity_and_hasher(
                max_states * 2,
                Default::default(),
            ),
            q: BinaryHeap::with_capacity(max_states),
            comp_haps,
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
    }

    /// Populates `mismatches_0`, `mismatches_1`, `mismatches_2` (row-major `[cluster * stride + state]`)
    /// and `ref_at_missing_gt` for `PhaseBaum2`. Returns `n_states`.
    #[allow(clippy::too_many_arguments)]
    pub fn ibs_states_for_baum(
        &mut self,
        mc: &MarkerCluster,
        sample_phase: &SamplePhase,
        ref_at_missing_gt: &mut [Vec<u8>],
        mismatches_0: &mut [u8],
        mismatches_1: &mut [u8],
        mismatches_2: &mut [u8],
        stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(sample_phase.sample());
        self.copy_data_for_baum(
            mc,
            sample_phase,
            n_comp_haps,
            ref_at_missing_gt,
            mismatches_0,
            mismatches_1,
            mismatches_2,
            stride,
        );
        n_comp_haps
    }

    /// Populates `n_mismatches_1` and `n_mismatches_2` (row-major `[marker * stride + state]`)
    /// for `HmmParamData` EM estimation. Returns `n_states`.
    pub fn ibs_states_for_em(
        &mut self,
        sample: usize,
        n_mismatches_1: &mut [u8],
        n_mismatches_2: &mut [u8],
        stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(sample);
        self.copy_data_for_em(sample, n_comp_haps, n_mismatches_1, n_mismatches_2, stride);
        n_comp_haps
    }

    fn set_comp_ref_haps(&mut self, sample: usize) -> usize {
        let h1 = sample << 1;
        let h2 = h1 | 1;
        self.q.clear();
        self.hap_to_last_ibs_step.clear();
        for step in 0..self.steps.len() {
            let ibs_hap1 = self.ibs_haps.ibs_hap(h1, step);
            if ibs_hap1 >= 0 {
                self.add_ibs_hap(ibs_hap1 as usize, step);
            }
            let ibs_hap2 = self.ibs_haps.ibs_hap(h2, step);
            if ibs_hap2 >= 0 {
                self.add_ibs_hap(ibs_hap2 as usize, step);
            }
        }
        if self.q.is_empty() {
            self.fill_q_with_random_haps(sample);
        }
        self.copy_final_ref_segs()
    }

    fn add_ibs_hap(&mut self, ibs_hap: usize, step: usize) {
        if !self.hap_to_last_ibs_step.contains_key(&ibs_hap) {
            self.update_head_of_q();
            let should_evict = self.q.len() == self.max_states
                || self
                    .q
                    .peek()
                    .is_some_and(|head| step.saturating_sub(head.last_ibs_step) >= self.min_steps);

            if should_evict {
                let mut head = self.q.pop().unwrap();
                let index = head.comp_hap_index;
                let prev_hap = head.hap;
                let prev_start = head.start_marker;
                let next_start = self.steps.start((head.last_ibs_step + step) >> 1);
                self.hap_to_last_ibs_step.remove(&prev_hap);
                let start_bit = self.markers.cum_hap_bits(prev_start) as usize;
                let end_bit = self.markers.cum_hap_bits(next_start) as usize;
                self.comp_haps[index]
                    .copy_from(self.all_haps.hap_bits(prev_hap), start_bit, end_bit)
                    .expect("valid copy_from bit range");

                head.hap = ibs_hap;
                head.start_marker = next_start;
                head.last_ibs_step = step;
                self.q.push(head);
            } else {
                let index = self.q.len();
                self.q.push(CompHapSegment {
                    hap: ibs_hap,
                    start_marker: 0,
                    last_ibs_step: step,
                    comp_hap_index: index,
                });
            }
        }
        self.hap_to_last_ibs_step.insert(ibs_hap, step);
    }

    fn update_head_of_q(&mut self) {
        while let Some(&head) = self.q.peek() {
            let last_ibs_step = *self
                .hap_to_last_ibs_step
                .get(&head.hap)
                .expect("heap hap missing from map");
            if head.last_ibs_step == last_ibs_step {
                break;
            }
            let mut popped = self.q.pop().unwrap();
            popped.last_ibs_step = last_ibs_step;
            self.q.push(popped);
        }
    }

    fn copy_final_ref_segs(&mut self) -> usize {
        let n_comp_haps = self.q.len();
        let end_bit = self.markers.cum_hap_bits(self.n_markers) as usize;
        while let Some(head) = self.q.pop() {
            let start_bit = self.markers.cum_hap_bits(head.start_marker) as usize;
            self.comp_haps[head.comp_hap_index]
                .copy_from(self.all_haps.hap_bits(head.hap), start_bit, end_bit)
                .expect("valid final copy_from bit range");
        }
        n_comp_haps
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_data_for_baum(
        &self,
        mc: &MarkerCluster,
        sample_phase: &SamplePhase,
        n_comp_haps: usize,
        ref_at_missing_gt: &mut [Vec<u8>],
        mismatches_0: &mut [u8],
        mismatches_1: &mut [u8],
        mismatches_2: &mut [u8],
        stride: usize,
    ) {
        let hap1 = sample_phase.hap1();
        let hap2 = sample_phase.hap2();
        let mut miss_index = 0usize;
        let n_clusters = mc.n_clusters();

        for c in 0..n_clusters {
            let row_off = c * stride;
            mismatches_0[row_off..row_off + n_comp_haps].fill(0);
            mismatches_1[row_off..row_off + n_comp_haps].fill(0);
            mismatches_2[row_off..row_off + n_comp_haps].fill(0);

            let m_start = mc.cluster_start(c);
            let m_end = mc.cluster_end(c);
            let ctype = sample_phase.clust_type(c);
            if ctype == ClustType::MissingGt || ctype == ClustType::MaskedHet {
                debug_assert_eq!(m_end - m_start, 1);
                let ref_alleles = &mut ref_at_missing_gt[miss_index];
                miss_index += 1;
                let bit_start = self.markers.cum_hap_bits(m_start) as usize;
                let bpa = self.markers.bits_per_allele(m_start) as usize;
                for (j, slot) in ref_alleles[..n_comp_haps].iter_mut().enumerate() {
                    *slot = read_comp_allele(&self.comp_haps[j], bit_start, bpa);
                }
            } else {
                let b_start = self.markers.cum_hap_bits(m_start) as usize;
                let b_end = self.markers.cum_hap_bits(m_end) as usize;
                if hap1.words_equal_in_bit_range(hap2, b_start, b_end) {
                    for (j, comp_hap) in self.comp_haps[..n_comp_haps].iter().enumerate() {
                        if !hap1.words_equal_in_bit_range(comp_hap, b_start, b_end) {
                            mismatches_0[row_off + j] = 1;
                            mismatches_1[row_off + j] = 1;
                            mismatches_2[row_off + j] = 1;
                        }
                    }
                } else {
                    for (j, comp_hap) in self.comp_haps[..n_comp_haps].iter().enumerate() {
                        if !hap1.words_equal_in_bit_range(comp_hap, b_start, b_end) {
                            mismatches_1[row_off + j] = 1;
                        }
                        if !hap2.words_equal_in_bit_range(comp_hap, b_start, b_end) {
                            mismatches_2[row_off + j] = 1;
                        }
                    }
                }
            }
        }
    }

    fn copy_data_for_em(
        &self,
        sample: usize,
        n_comp_haps: usize,
        n_mismatches_1: &mut [u8],
        n_mismatches_2: &mut [u8],
        stride: usize,
    ) {
        let h1 = sample << 1;
        let h2 = h1 | 1;
        for m in 0..self.n_markers {
            let a1 = self.all_haps.allele(m, h1);
            let a2 = self.all_haps.allele(m, h2);
            let bit_start = self.markers.cum_hap_bits(m) as usize;
            let bpa = self.markers.bits_per_allele(m) as usize;
            let row_off = m * stride;
            for (j, comp_hap) in self.comp_haps[..n_comp_haps].iter().enumerate() {
                let ref_al = read_comp_allele(comp_hap, bit_start, bpa);
                n_mismatches_1[row_off + j] = u8::from(ref_al != a1);
                n_mismatches_2[row_off + j] = u8::from(ref_al != a2);
            }
        }
    }

    fn fill_q_with_random_haps(&mut self, sample: usize) {
        debug_assert!(self.q.is_empty());
        let n_haps = self.all_haps.n_haps();
        if n_haps <= 2 {
            return;
        }
        let n_states = (n_haps - 2).min(self.max_states);
        let mut rng = JavaRng::new(self.ibs_haps.seed().wrapping_add(sample as i64));
        let mut comp_hap_index = 0usize;
        for _ in 0..n_states {
            let mut h = rng.next_int(n_haps as i32) as usize;
            while (h >> 1) == sample {
                h = rng.next_int(n_haps as i32) as usize;
            }
            if !self.hap_to_last_ibs_step.contains_key(&h) {
                self.q.push(CompHapSegment {
                    hap: h,
                    start_marker: 0,
                    last_ibs_step: 0,
                    comp_hap_index,
                });
                comp_hap_index += 1;
                self.hap_to_last_ibs_step.insert(h, 0);
            }
        }
    }
}

#[inline]
fn read_comp_allele(ba: &BitArray, bit_start: usize, bpa: usize) -> u8 {
    if bpa == 0 {
        return 0;
    }
    if bpa == 1 {
        return ba.get_as_int(bit_start);
    }
    let mut al = 0u8;
    for bit in 0..bpa {
        if ba.get(bit_start + bit) {
            al |= 1u8 << bit;
        }
    }
    al
}
