//! Composite pseudo-reference haplotype state construction for a target haplotype,
//! matching `beagle5/imp/ImpStates.java` and `beagle5/beagleutil/CompHapSegment.java`.

use crate::coded_steps::CodedSteps;
use crate::imp_data::ImpData;
use crate::imp_ibs::ImpIbs;
use beaglers_core::{JavaMinHeap, JavaRng};
use rustc_hash::FxHashMap;
use std::cmp::Ordering;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct CompHapSegment {
    hap: u32,
    last_ibs_step: usize,
    comp_hap_index: usize,
}

impl Ord for CompHapSegment {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Ascending order for JavaMinHeap (matching java.util.PriorityQueue)
        self.last_ibs_step.cmp(&other.last_ibs_step)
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
    hap_to_last_ibs_step: FxHashMap<u32, usize>,
    q: JavaMinHeap<CompHapSegment>,
    comp_hap_hap: Vec<Vec<u32>>,
    comp_hap_end: Vec<Vec<usize>>,
    comp_hap_to_list_index: Vec<usize>,
    comp_hap_to_hap: Vec<u32>,
    comp_hap_to_end: Vec<usize>,
    prev_q_len: usize,
}

impl ImpStates {
    pub fn new(max_states: usize) -> Self {
        let mut hap_to_last_ibs_step = FxHashMap::default();
        hap_to_last_ibs_step.reserve(max_states * 2);
        Self {
            max_states,
            hap_to_last_ibs_step,
            q: JavaMinHeap::with_capacity(max_states),
            comp_hap_hap: vec![Vec::new(); max_states],
            comp_hap_end: vec![Vec::new(); max_states],
            comp_hap_to_list_index: vec![0; max_states],
            comp_hap_to_hap: vec![0; max_states],
            comp_hap_to_end: vec![0; max_states],
            prev_q_len: 0,
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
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
        self.initialize_fields();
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
        let needed = imp_data.n_clusters() * n_states;
        hap_indices.resize(needed, 0);
        alleles_match.resize(needed, 0);
        self.copy_data(imp_data, targ_hap, n_states, hap_indices, alleles_match);
        n_states
    }

    fn initialize_fields(&mut self) {
        self.hap_to_last_ibs_step.clear();
        for j in 0..self.prev_q_len {
            self.comp_hap_hap[j].clear();
            self.comp_hap_end[j].clear();
        }
        self.q.clear();
    }

    fn update_fields(&mut self, hap: u32, step: usize, coded_steps: &CodedSteps) {
        if !self.hap_to_last_ibs_step.contains_key(&hap) {
            self.update_head_of_q();
            if self.q.len() == self.max_states {
                let mut head = self.q.poll().expect("non-empty heap");
                let start_marker = coded_steps.step_start((head.last_ibs_step + step) >> 1);
                self.hap_to_last_ibs_step.remove(&head.hap);
                self.comp_hap_hap[head.comp_hap_index].push(hap);
                self.comp_hap_end[head.comp_hap_index].push(start_marker);
                head.hap = hap;
                head.last_ibs_step = step;
                self.q.offer(head);
            } else {
                let comp_hap_index = self.q.len();
                self.comp_hap_hap[comp_hap_index].push(hap);
                self.q.offer(CompHapSegment {
                    hap,
                    last_ibs_step: step,
                    comp_hap_index,
                });
            }
        }
        self.hap_to_last_ibs_step.insert(hap, step);
    }

    fn update_head_of_q(&mut self) {
        while let Some(&head) = self.q.peek() {
            let last_ibs_step = self.hap_to_last_ibs_step[&head.hap];
            if head.last_ibs_step == last_ibs_step {
                break;
            }
            let mut popped = self.q.poll().unwrap();
            popped.last_ibs_step = last_ibs_step;
            self.q.offer(popped);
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
        for j in 0..n_comp_haps {
            self.comp_hap_end[j].push(n_clusters);
            self.comp_hap_to_list_index[j] = 0;
            self.comp_hap_to_hap[j] = self.comp_hap_hap[j][0];
            self.comp_hap_to_end[j] = self.comp_hap_end[j][0];
        }

        for m in 0..n_clusters {
            let h2s = imp_data.hap_to_seq(m);
            let targ_allele = h2s.get(shifted_targ_hap);
            let row = m * n_comp_haps;
            for j in 0..n_comp_haps {
                while m >= self.comp_hap_to_end[j] {
                    self.comp_hap_to_list_index[j] += 1;
                    let idx = self.comp_hap_to_list_index[j];
                    self.comp_hap_to_hap[j] = self.comp_hap_hap[j][idx];
                    self.comp_hap_to_end[j] = self.comp_hap_end[j][idx];
                }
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
        let mut rng = JavaRng::new(targ_hap as i64);
        for j in 0..n_states {
            let mut h = rng.next_int(n_ref_haps as i32) as usize;
            if n_ref_haps > 1 {
                while h == targ_hap {
                    h = rng.next_int(n_ref_haps as i32) as usize;
                }
            }
            let h_u32 = h as u32;
            self.comp_hap_hap[j].push(h_u32);
            self.q.offer(CompHapSegment {
                hap: h_u32,
                last_ibs_step: 0,
                comp_hap_index: j,
            });
        }
    }
}
