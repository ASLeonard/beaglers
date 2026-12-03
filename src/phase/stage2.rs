//! Stage 2 low-frequency variant phasing and imputation:
//! `LowFreqPhaseIbs`, `LowFreqPbwtPhaseIbs`, `LowFreqPhaseStates`,
//! `HmmStateProbs`, `Stage2Haps`, and `Stage2Baum`,
//! matching `beagle5/phase/{LowFreqPhaseIbs,LowFreqPbwtPhaseIbs,LowFreqPhaseStates,HmmStateProbs,Stage2Haps,Stage2Baum}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::pbwt::PbwtDivUpdater;
use crate::phase::phase_data::{EstPhase, PhaseData};
use crate::phase::phase_ibs::{CodedSteps, PbwtIbsData};
use crate::phase::phase_states::CompHapSegment;
use anyhow::Result;
use crate::core::{
    BitArray, CarrierList, HaplotypeMatrix, JavaMinHeap, JavaRng, RefPanel, Steps, TargetGT,
};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex};

/// Low-frequency-enriched forward and backward PBWT IBS haplotype pairs
/// (`beagle5/phase/LowFreqPhaseIbs.java`).
pub struct LowFreqPhaseIbs {
    all_haps: Arc<HaplotypeMatrix>,
    fwd_ibs_haps: Vec<Vec<i32>>,
    bwd_ibs_haps: Vec<Vec<i32>>,
}

impl LowFreqPhaseIbs {
    pub fn new(phase_data: &PhaseData) -> Result<Self> {
        let coded_steps = CodedSteps::new(phase_data)?;
        let all_haps = coded_steps.all_haps_arc().clone();
        let fwd_ibs_haps = Self::build_pbwt_ibs(phase_data, &coded_steps, false);
        let bwd_ibs_haps = Self::build_pbwt_ibs(phase_data, &coded_steps, true);
        Ok(Self {
            all_haps,
            fwd_ibs_haps,
            bwd_ibs_haps,
        })
    }

    fn build_pbwt_ibs(
        phase_data: &PhaseData,
        coded_steps: &CodedSteps,
        use_bwd: bool,
    ) -> Vec<Vec<i32>> {
        let fpd = phase_data.fpd();
        let seed = phase_data.seed();
        let data = PbwtIbsData::new(phase_data, coded_steps);
        let batches: Vec<Vec<Vec<i32>>> = (0..data.n_batches)
            .into_par_iter()
            .map(|b| {
                if use_bwd {
                    Self::bwd_ibs_haps(fpd, seed, coded_steps, &data, b)
                } else {
                    Self::fwd_ibs_haps(fpd, seed, coded_steps, &data, b)
                }
            })
            .collect();
        let mut out = Vec::with_capacity(data.n_steps);
        for b in batches {
            out.extend(b);
        }
        out
    }

    fn bwd_ibs_haps(
        fpd: &FixedPhaseData,
        seed: i64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> Vec<Vec<i32>> {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_end_step = data.buffer_end_step(end_step);

        let mut ibs_haps = vec![Vec::new(); end_step - start_step];
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![(buffer_end_step as i32) - 1; n_haps + 1];
        let mut a_inv = vec![0usize; n_haps];
        let mut i_to_prev_i = vec![i32::MIN; n_haps];
        let mut i_to_next_i = vec![i32::MAX; n_haps];
        let mut idx_scratch = Vec::new();

        for j in (end_step..buffer_end_step).rev() {
            let cs = coded_steps.get(j);
            pbwt.bwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
        }
        for j in (start_step..end_step).rev() {
            let cs = coded_steps.get(j);
            pbwt.bwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
            set_inv(&a, &mut a_inv);
            set_i_to_prev_next_i(
                fpd,
                j,
                &a_inv,
                &mut i_to_prev_i,
                &mut i_to_next_i,
                &mut idx_scratch,
            );
            ibs_haps[j - start_step] = Self::select_bwd(
                fpd,
                seed,
                j,
                &a,
                &mut d,
                &i_to_prev_i,
                &i_to_next_i,
                data,
            );
        }
        ibs_haps
    }

    fn fwd_ibs_haps(
        fpd: &FixedPhaseData,
        seed: i64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> Vec<Vec<i32>> {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_start_step = data.buffer_start_step(start_step);

        let mut ibs_haps = Vec::with_capacity(end_step - start_step);
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![buffer_start_step as i32; n_haps + 1];
        let mut a_inv = vec![0usize; n_haps];
        let mut i_to_prev_i = vec![i32::MIN; n_haps];
        let mut i_to_next_i = vec![i32::MAX; n_haps];
        let mut idx_scratch = Vec::new();

        for j in buffer_start_step..start_step {
            let cs = coded_steps.get(j);
            pbwt.fwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
        }
        for j in start_step..end_step {
            let cs = coded_steps.get(j);
            pbwt.fwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
            set_inv(&a, &mut a_inv);
            set_i_to_prev_next_i(
                fpd,
                j,
                &a_inv,
                &mut i_to_prev_i,
                &mut i_to_next_i,
                &mut idx_scratch,
            );
            ibs_haps.push(Self::select_fwd(
                fpd,
                seed,
                j,
                &a,
                &mut d,
                &i_to_prev_i,
                &i_to_next_i,
                data,
            ));
        }
        ibs_haps
    }

    #[allow(clippy::too_many_arguments)]
    fn select_bwd(
        fpd: &FixedPhaseData,
        seed: i64,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> Vec<i32> {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let mut selected = vec![-1i32; data.n_targ_haps];
        let step_i32 = step as i32;
        d[a.len()] = step_i32 - 1;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < data.n_targ_haps {
                let best_i = Self::best_bwd_stage2_index(
                    fpd,
                    step,
                    m_start,
                    m_incl_end,
                    i,
                    a,
                    d,
                    i_to_prev_i,
                    i_to_next_i,
                    data,
                );
                if best_i >= 0 {
                    selected[hap] = a[best_i as usize] as i32;
                } else {
                    let mut u = i;
                    let mut v = i + 1;
                    let mut u_next_end = d[u];
                    let mut v_next_end = d[v];
                    while (v - u) < data.n_candidates
                        && (step_i32 <= u_next_end || step_i32 <= v_next_end)
                    {
                        if u_next_end <= v_next_end {
                            v += 1;
                            v_next_end = d[v].min(v_next_end);
                        } else {
                            u -= 1;
                            u_next_end = d[u].min(u_next_end);
                        }
                    }
                    selected[hap] = Self::get_match(fpd, m_start, m_incl_end, i, u, v, a, &mut rng);
                }
            }
        }
        selected
    }

    #[allow(clippy::too_many_arguments)]
    fn select_fwd(
        fpd: &FixedPhaseData,
        seed: i64,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> Vec<i32> {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let mut selected = vec![-1i32; data.n_targ_haps];
        let step_i32 = step as i32;
        d[a.len()] = step_i32 + 1;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < data.n_targ_haps {
                let best_i = Self::best_fwd_stage2_index(
                    fpd,
                    step,
                    m_start,
                    m_incl_end,
                    i,
                    a,
                    d,
                    i_to_prev_i,
                    i_to_next_i,
                    data,
                );
                if best_i >= 0 {
                    selected[hap] = a[best_i as usize] as i32;
                } else {
                    let mut u = i;
                    let mut v = i + 1;
                    let mut u_next_start = d[u];
                    let mut v_next_start = d[v];
                    while (v - u) < data.n_candidates
                        && (u_next_start <= step_i32 || v_next_start <= step_i32)
                    {
                        if v_next_start <= u_next_start {
                            v += 1;
                            v_next_start = d[v].max(v_next_start);
                        } else {
                            u -= 1;
                            u_next_start = d[u].max(u_next_start);
                        }
                    }
                    selected[hap] = Self::get_match(fpd, m_start, m_incl_end, i, u, v, a, &mut rng);
                }
            }
        }
        selected
    }

    #[allow(clippy::too_many_arguments)]
    fn best_fwd_stage2_index(
        fpd: &FixedPhaseData,
        step: usize,
        m_start: usize,
        m_incl_end: usize,
        i: usize,
        a: &[u32],
        d: &[i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> i32 {
        let ibs2 = &fpd.stage1_ibs2;
        let mut best_prev_match = -1i32;
        let mut best_next_match = -1i32;
        let mut prev_match_start = 0i32;
        let mut next_match_start = 0i32;

        let min_match_start = if i + 1 < a.len() {
            d[i].min(d[i + 1])
        } else {
            d[i]
        };
        let d_max = (min_match_start + (data.max_backoff_steps as i32)).min(step as i32);

        let s1 = (a[i] as usize) >> 1;
        let mut prev_i = i_to_prev_i[i];
        while prev_i > i32::MIN
            && ibs2.are_ibs2_range(s1, (a[prev_i as usize] as usize) >> 1, m_start, m_incl_end)
        {
            prev_i = i_to_prev_i[prev_i as usize];
        }
        if prev_i > i32::MIN {
            let p_usize = prev_i as usize;
            debug_assert!(p_usize < i);
            let mut u = i;
            while u - 1 != p_usize && d[u] <= d_max {
                prev_match_start = prev_match_start.max(d[u]);
                u -= 1;
            }
            if u - 1 == p_usize && d[u] <= d_max {
                prev_match_start = prev_match_start.max(d[u]);
                best_prev_match = prev_i;
            }
        }

        let mut next_i = i_to_next_i[i];
        while next_i < i32::MAX
            && ibs2.are_ibs2_range(s1, (a[next_i as usize] as usize) >> 1, m_start, m_incl_end)
        {
            next_i = i_to_next_i[next_i as usize];
        }
        if next_i < i32::MAX {
            let n_usize = next_i as usize;
            debug_assert!(i < n_usize);
            let mut v = i;
            while v + 1 != n_usize && d[v + 1] <= d_max {
                v += 1;
                next_match_start = next_match_start.max(d[v]);
            }
            if v + 1 == n_usize && d[v + 1] <= d_max {
                v += 1;
                next_match_start = next_match_start.max(d[v]);
                best_next_match = next_i;
            }
        }

        if prev_match_start < next_match_start && best_prev_match != -1 {
            best_prev_match
        } else {
            best_next_match
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn best_bwd_stage2_index(
        fpd: &FixedPhaseData,
        step: usize,
        m_start: usize,
        m_incl_end: usize,
        i: usize,
        a: &[u32],
        d: &[i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> i32 {
        let ibs2 = &fpd.stage1_ibs2;
        let n_steps_m1 = (data.n_steps as i32) - 1;
        let mut best_prev_match = -1i32;
        let mut best_next_match = -1i32;
        let mut prev_match_incl_end = n_steps_m1;
        let mut next_match_incl_end = n_steps_m1;

        let max_match_start = if i + 1 < a.len() {
            d[i].max(d[i + 1])
        } else {
            d[i]
        };
        let d_min = (max_match_start - (data.max_backoff_steps as i32)).max(step as i32);

        let s1 = (a[i] as usize) >> 1;
        let mut prev_i = i_to_prev_i[i];
        while prev_i > i32::MIN
            && ibs2.are_ibs2_range(s1, (a[prev_i as usize] as usize) >> 1, m_start, m_incl_end)
        {
            prev_i = i_to_prev_i[prev_i as usize];
        }
        if prev_i > i32::MIN {
            let p_usize = prev_i as usize;
            debug_assert!(p_usize < i);
            let mut u = i;
            while u - 1 != p_usize && d[u] >= d_min {
                prev_match_incl_end = prev_match_incl_end.min(d[u]);
                u -= 1;
            }
            if u - 1 == p_usize && d[u] >= d_min {
                prev_match_incl_end = prev_match_incl_end.min(d[u]);
                best_prev_match = prev_i;
            }
        }

        let mut next_i = i_to_next_i[i];
        while next_i < i32::MAX
            && ibs2.are_ibs2_range(s1, (a[next_i as usize] as usize) >> 1, m_start, m_incl_end)
        {
            next_i = i_to_next_i[next_i as usize];
        }
        if next_i < i32::MAX {
            let n_usize = next_i as usize;
            debug_assert!(i < n_usize);
            let mut v = i;
            while v + 1 != n_usize && d[v + 1] >= d_min {
                v += 1;
                next_match_incl_end = next_match_incl_end.min(d[v]);
            }
            if v + 1 == n_usize && d[v + 1] >= d_min {
                v += 1;
                next_match_incl_end = next_match_incl_end.min(d[v]);
                best_next_match = next_i;
            }
        }

        if prev_match_incl_end > next_match_incl_end && best_prev_match != -1 {
            best_prev_match
        } else {
            best_next_match
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_match(
        fpd: &FixedPhaseData,
        m_start: usize,
        m_incl_end: usize,
        i: usize,
        i_start: usize,
        i_end: usize,
        a: &[u32],
        rng: &mut JavaRng,
    ) -> i32 {
        let i_len = i_end - i_start;
        if i_len <= 1 {
            return -1;
        }
        let s1 = (a[i] as usize) >> 1;
        let ibs2 = &fpd.stage1_ibs2;
        let mut index = i_start + (rng.next_int(i_len as i32) as usize);
        for _ in 0..i_len {
            let cand = a[index] as usize;
            if !ibs2.are_ibs2_range(s1, cand >> 1, m_start, m_incl_end) {
                return cand as i32;
            }
            index += 1;
            if index == i_end {
                index = i_start;
            }
        }
        -1
    }

    #[inline]
    pub fn all_haps(&self) -> &HaplotypeMatrix {
        &self.all_haps
    }

    #[inline]
    pub fn fwd_ibs_hap(&self, targ_hap: usize, step: usize) -> i32 {
        self.fwd_ibs_haps[step][targ_hap]
    }

    #[inline]
    pub fn bwd_ibs_hap(&self, targ_hap: usize, step: usize) -> i32 {
        self.bwd_ibs_haps[step][targ_hap]
    }
}

#[inline]
fn set_inv(a: &[u32], a_inv: &mut [usize]) {
    for (j, &h) in a.iter().enumerate() {
        a_inv[h as usize] = j;
    }
}

fn set_i_to_prev_next_i(
    fpd: &FixedPhaseData,
    step: usize,
    inv_a: &[usize],
    i_to_prev_i: &mut [i32],
    i_to_next_i: &mut [i32],
    idx_scratch: &mut Vec<usize>,
) {
    i_to_prev_i.fill(i32::MIN);
    i_to_next_i.fill(i32::MAX);

    let steps = &fpd.stage1_steps;
    let hi_freq_indices = &fpd.stage1_to_2;
    let start = if step == 0 {
        0
    } else {
        hi_freq_indices[steps.start(step)]
    };
    let end = if step + 1 < steps.len() {
        hi_freq_indices[steps.start(step + 1)]
    } else {
        fpd.targ_gt.n_markers()
    };

    let markers = fpd.targ_gt.markers();
    for (m, marker_carriers) in fpd.carriers[start..end].iter().enumerate() {
        let n_alleles = markers.n_alleles(start + m) as usize;
        for carrier_list in &marker_carriers[..n_alleles] {
            if let CarrierList::Carriers(carriers) = carrier_list
                && carriers.len() > 1
            {
                idx_scratch.clear();
                idx_scratch.reserve(carriers.len() * 2);
                for &sample in carriers {
                    let h1 = (sample as usize) << 1;
                    idx_scratch.push(inv_a[h1]);
                    idx_scratch.push(inv_a[h1 | 1]);
                }
                idx_scratch.sort_unstable();
                for k in 1..idx_scratch.len() {
                    let i0 = idx_scratch[k - 1] as i32;
                    let i1 = idx_scratch[k] as i32;
                    if i0 > i_to_prev_i[i1 as usize] {
                        i_to_prev_i[i1 as usize] = i0;
                    }
                    if i1 < i_to_next_i[i0 as usize] {
                        i_to_next_i[i0 as usize] = i1;
                    }
                }
            }
        }
    }
}

/// Composite reference haplotype state builder for Stage 2
/// (`beagle5/phase/LowFreqPhaseStates.java`).
pub struct LowFreqPhaseStates<'a> {
    ibs_haps: &'a LowFreqPhaseIbs,
    seed: i64,
    steps: &'a Steps,
    all_haps: &'a HaplotypeMatrix,
    n_markers: usize,
    max_states: usize,
    min_steps: usize,
    hap_to_last_ibs_step: FxHashMap<usize, usize>,
    q: JavaMinHeap<CompHapSegment>,
    comp_hap_hap: Vec<Vec<usize>>,
    comp_hap_end: Vec<Vec<usize>>,
    segment_index: Vec<usize>,
    comp_hap_to_hap: Vec<usize>,
    comp_hap_to_end: Vec<usize>,
}

impl<'a> LowFreqPhaseStates<'a> {
    pub fn new(
        ibs_haps: &'a LowFreqPhaseIbs,
        fpd: &'a FixedPhaseData,
        seed: i64,
        max_states: usize,
    ) -> Self {
        assert!(max_states >= 1);
        let steps = &fpd.stage1_steps;
        let all_haps = ibs_haps.all_haps();
        let n_markers = all_haps.n_markers();
        let min_steps = 200usize.max((1.0f32 / fpd.ibs_step).ceil() as usize);
        Self {
            ibs_haps,
            seed,
            steps,
            all_haps,
            n_markers,
            max_states,
            min_steps,
            hap_to_last_ibs_step: FxHashMap::with_capacity_and_hasher(
                max_states * 2,
                Default::default(),
            ),
            q: JavaMinHeap::with_capacity(max_states),
            comp_hap_hap: vec![Vec::new(); max_states],
            comp_hap_end: vec![Vec::new(); max_states],
            segment_index: vec![0; max_states],
            comp_hap_to_hap: vec![0; max_states],
            comp_hap_to_end: vec![0; max_states],
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.max_states
    }

    /// Populates flat `[n_markers * stride + state]` `haps` and packed `u64`
    /// `[n_markers * bit_stride + word]` `n_mismatches_bits`.
    pub fn ibs_states_bits(
        &mut self,
        targ_hap: usize,
        haps: &mut [u32],
        n_mismatches_bits: &mut [u64],
        val_stride: usize,
        bit_stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(targ_hap);
        if n_comp_haps > 0 {
            self.copy_data_bits(targ_hap, n_comp_haps, haps, n_mismatches_bits, val_stride, bit_stride);
        }
        n_comp_haps
    }

    /// Populates flat `[n_markers * stride + state]` `haps` and `n_mismatches`.
    pub fn ibs_states(
        &mut self,
        targ_hap: usize,
        haps: &mut [u32],
        n_mismatches: &mut [u8],
        stride: usize,
    ) -> usize {
        let n_comp_haps = self.set_comp_ref_haps(targ_hap);
        if n_comp_haps > 0 {
            self.copy_data(targ_hap, n_comp_haps, haps, n_mismatches, stride);
        }
        n_comp_haps
    }

    fn set_comp_ref_haps(&mut self, targ_hap: usize) -> usize {
        self.q.clear();
        self.hap_to_last_ibs_step.clear();
        for j in 0..self.max_states {
            self.comp_hap_hap[j].clear();
            self.comp_hap_end[j].clear();
        }
        for step in 0..self.steps.len() {
            let fh = self.ibs_haps.fwd_ibs_hap(targ_hap, step);
            if fh >= 0 {
                self.add_ibs_hap(fh as usize, step);
            }
            let bh = self.ibs_haps.bwd_ibs_hap(targ_hap, step);
            if bh >= 0 {
                self.add_ibs_hap(bh as usize, step);
            }
        }
        if self.q.is_empty() {
            self.fill_q_with_random_haps(targ_hap);
        }
        self.set_final_ref_segs()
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
                let mut head = self.q.poll().unwrap();
                let index = head.comp_hap_index;
                let prev_hap = head.hap;
                let next_start = self.steps.start((head.last_ibs_step + step) >> 1);
                self.hap_to_last_ibs_step.remove(&prev_hap);
                self.comp_hap_hap[index].push(ibs_hap);
                self.comp_hap_end[index].push(next_start);

                head.hap = ibs_hap;
                head.start_marker = next_start;
                head.last_ibs_step = step;
                self.q.offer(head);
            } else {
                let index = self.q.len();
                self.comp_hap_hap[index].push(ibs_hap);
                self.q.offer(CompHapSegment {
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
            let mut popped = self.q.poll().unwrap();
            popped.last_ibs_step = last_ibs_step;
            self.q.offer(popped);
        }
    }

    fn set_final_ref_segs(&mut self) -> usize {
        let n_comp_haps = self.q.len();
        while let Some(head) = self.q.poll() {
            let comp_hap = head.comp_hap_index;
            self.comp_hap_end[comp_hap].push(self.n_markers);
            self.segment_index[comp_hap] = 0;
            self.comp_hap_to_hap[comp_hap] = self.comp_hap_hap[comp_hap][0];
            self.comp_hap_to_end[comp_hap] = self.comp_hap_end[comp_hap][0];
        }
        n_comp_haps
    }

    fn copy_data(
        &mut self,
        targ_hap: usize,
        n_comp_haps: usize,
        haps: &mut [u32],
        n_mismatches: &mut [u8],
        stride: usize,
    ) {
        for m in 0..self.n_markers {
            let obs_allele = self.all_haps.allele(m, targ_hap);
            let row_off = m * stride;
            for j in 0..n_comp_haps {
                if m == self.comp_hap_to_end[j] {
                    self.segment_index[j] += 1;
                    let si = self.segment_index[j];
                    self.comp_hap_to_hap[j] = self.comp_hap_hap[j][si];
                    self.comp_hap_to_end[j] = self.comp_hap_end[j][si];
                }
                let ref_hap = self.comp_hap_to_hap[j];
                haps[row_off + j] = ref_hap as u32;
                n_mismatches[row_off + j] = u8::from(self.all_haps.allele(m, ref_hap) != obs_allele);
            }
        }
    }

    fn copy_data_bits(
        &mut self,
        targ_hap: usize,
        n_comp_haps: usize,
        haps: &mut [u32],
        n_mismatches_bits: &mut [u64],
        val_stride: usize,
        bit_stride: usize,
    ) {
        let n_words = n_comp_haps.div_ceil(64);
        for m in 0..self.n_markers {
            let obs_allele = self.all_haps.allele(m, targ_hap);
            let row_off = m * val_stride;
            let bit_off = m * bit_stride;
            for w in 0..n_words {
                let j_start = w << 6;
                let j_end = (j_start + 64).min(n_comp_haps);
                let mut word = 0u64;
                for j in j_start..j_end {
                    if m == self.comp_hap_to_end[j] {
                        self.segment_index[j] += 1;
                        let si = self.segment_index[j];
                        self.comp_hap_to_hap[j] = self.comp_hap_hap[j][si];
                        self.comp_hap_to_end[j] = self.comp_hap_end[j][si];
                    }
                    let ref_hap = self.comp_hap_to_hap[j];
                    haps[row_off + j] = ref_hap as u32;
                    let is_mm = self.all_haps.allele(m, ref_hap) != obs_allele;
                    word |= u64::from(is_mm) << (j & 63);
                }
                n_mismatches_bits[bit_off + w] = word;
            }
        }
    }

    fn fill_q_with_random_haps(&mut self, hap: usize) {
        let n_haps = self.all_haps.n_haps();
        if n_haps <= 2 {
            return;
        }
        let n_states = (n_haps - 2).min(self.max_states);
        let mut rng = JavaRng::new(self.seed.wrapping_add(hap as i64));
        let sample = hap >> 1;
        for j in 0..n_states {
            let mut h = rng.next_int(n_haps as i32) as usize;
            while (h >> 1) == sample {
                h = rng.next_int(n_haps as i32) as usize;
            }
            let idx = self.q.len();
            self.comp_hap_hap[idx].push(h);
            self.q.offer(CompHapSegment {
                hap: h,
                start_marker: 0,
                last_ibs_step: 0,
                comp_hap_index: j,
            });
        }
    }
}

/// Computes forward-backward HMM state probabilities at Stage 1 markers
/// (`beagle5/phase/HmmStateProbs.java`).
pub struct HmmStateProbs<'a> {
    n_markers: usize,
    exact: bool,
    bit_stride: usize,
    states: LowFreqPhaseStates<'a>,
    p_recomb: &'a [f32],
    mismatch_bits: Vec<u64>,
    bwd: Vec<f32>,
    p_mismatch: [f32; 2],
}

impl<'a> HmmStateProbs<'a> {
    pub fn new(phase_ibs: &'a LowFreqPhaseIbs, phase_data: &'a PhaseData) -> Self {
        let fpd = phase_data.fpd();
        let n_markers = fpd.stage1_targ_gt.n_markers();
        let max_states = (fpd.config.phase_states / 2).max(1);
        let bit_stride = max_states.div_ceil(64);
        let states = LowFreqPhaseStates::new(phase_ibs, fpd, phase_data.seed(), max_states);
        let p_miss = phase_data.p_mismatch();
        Self {
            n_markers,
            exact: fpd.config.exact,
            bit_stride,
            states,
            p_recomb: phase_data.p_recomb(),
            mismatch_bits: vec![0u64; n_markers * bit_stride],
            bwd: vec![0.0f32; max_states],
            p_mismatch: [1.0f32 - p_miss, p_miss],
        }
    }

    #[inline]
    pub fn max_states(&self) -> usize {
        self.bwd.len()
    }

    pub fn run(
        &mut self,
        targ_hap: usize,
        ref_haps: &mut [u32],
        state_probs: &mut [f32],
    ) -> usize {
        let stride = self.max_states();
        let n_states = self.states.ibs_states_bits(
            targ_hap,
            ref_haps,
            &mut self.mismatch_bits,
            stride,
            self.bit_stride,
        );
        if n_states > 0 {
            if self.exact {
                self.run_fwd_exact(state_probs, n_states, stride);
                self.run_bwd_exact(state_probs, n_states, stride);
            } else {
                crate::phase::hmm::stage2_run_fwd_bits(
                    state_probs,
                    &self.mismatch_bits,
                    self.p_recomb,
                    &self.p_mismatch,
                    self.n_markers,
                    n_states,
                    stride,
                    self.bit_stride,
                );
                crate::phase::hmm::stage2_run_bwd_bits(
                    state_probs,
                    &mut self.bwd,
                    &self.mismatch_bits,
                    self.p_recomb,
                    &self.p_mismatch,
                    self.n_markers,
                    n_states,
                    stride,
                    self.bit_stride,
                );
            }
        }
        n_states
    }

    fn run_fwd_exact(&self, probs: &mut [f32], n_states: usize, stride: usize) {
        let pm0 = self.p_mismatch[0];
        let pm1 = self.p_mismatch[1];
        let mut last_sum = 0.0f32;
        for j in 0..n_states {
            let mm = (self.mismatch_bits[j >> 6] >> (j & 63)) & 1;
            let v = if mm == 0 { pm0 } else { pm1 };
            probs[j] = v;
            last_sum += v;
        }
        for m in 1..self.n_markers {
            let prev_off = (m - 1) * stride;
            let cur_off = m * stride;
            let bit_off = m * self.bit_stride;
            let p_rec = self.p_recomb[m];
            let shift = p_rec / (n_states as f32);
            let scale = (1.0f32 - p_rec) / last_sum;
            last_sum = 0.0f32;
            for j in 0..n_states {
                let mm = (self.mismatch_bits[bit_off + (j >> 6)] >> (j & 63)) & 1;
                let em = if mm == 0 { pm0 } else { pm1 };
                let v = em * (scale * probs[prev_off + j] + shift);
                probs[cur_off + j] = v;
                last_sum += v;
            }
        }
    }

    fn run_bwd_exact(&mut self, probs: &mut [f32], n_states: usize, stride: usize) {
        let pm0 = self.p_mismatch[0];
        let pm1 = self.p_mismatch[1];
        let incl_end = self.n_markers - 1;
        self.bwd[..n_states].fill(1.0f32 / (n_states as f32));
        for m in (0..incl_end).rev() {
            let m_p1 = m + 1;
            let p1_bit_off = m_p1 * self.bit_stride;
            let cur_off = m * stride;
            let mut sum = 0.0f32;
            for j in 0..n_states {
                let mm = (self.mismatch_bits[p1_bit_off + (j >> 6)] >> (j & 63)) & 1;
                let em = if mm == 0 { pm0 } else { pm1 };
                self.bwd[j] *= em;
                sum += self.bwd[j];
            }
            let p_rec = self.p_recomb[m_p1];
            let scale = (1.0f32 - p_rec) / sum;
            let shift = p_rec / (n_states as f32);
            sum = 0.0f32;
            for j in 0..n_states {
                self.bwd[j] = scale * self.bwd[j] + shift;
                probs[cur_off + j] *= self.bwd[j];
                sum += probs[cur_off + j];
            }
            for j in 0..n_states {
                probs[cur_off + j] /= sum;
            }
        }
    }
}

/// Thread-safe accumulator of Stage 1 + Stage 2 phased haplotypes (`beagle5/phase/Stage2Haps.java`).
pub struct Stage2Haps {
    fpd: Arc<FixedPhaseData>,
    rare_carriers: Vec<Option<Mutex<Vec<u32>>>>,
}

impl Stage2Haps {
    pub fn new(phase_data: &PhaseData) -> Self {
        let fpd = phase_data.est_phase().fpd_arc().clone();
        let markers = fpd.targ_gt.markers();
        let total_alleles = markers.total_alleles() as usize;
        let mut rare_carriers: Vec<Option<Mutex<Vec<u32>>>> =
            (0..total_alleles).map(|_| None).collect();

        let stage1_to_2 = &fpd.stage1_to_2;
        for index in 0..=stage1_to_2.len() {
            let start = if index == 0 {
                0
            } else {
                stage1_to_2[index - 1] + 1
            };
            let end = if index == stage1_to_2.len() {
                markers.len()
            } else {
                stage1_to_2[index]
            };
            for (m_off, marker_carriers) in fpd.carriers[start..end].iter().enumerate() {
                let m = start + m_off;
                let n_alleles = markers.n_alleles(m) as usize;
                let offset = markers.cum_alleles(m) as usize;
                for (al, cl) in marker_carriers[..n_alleles].iter().enumerate() {
                    match cl {
                        CarrierList::HighFreq => {}
                        CarrierList::ZeroFreq => {
                            rare_carriers[offset + al] = Some(Mutex::new(Vec::new()));
                        }
                        CarrierList::Carriers(c) => {
                            rare_carriers[offset + al] =
                                Some(Mutex::new(Vec::with_capacity(c.len())));
                        }
                    }
                }
            }
        }

        Self { fpd, rare_carriers }
    }

    pub fn set_phased_gt(&self, marker: usize, sample: usize, a1: usize, a2: usize) {
        let offset = self.fpd.targ_gt.markers().cum_alleles(marker) as usize;
        if let Some(ref lock) = self.rare_carriers[offset + a1] {
            lock.lock().unwrap().push((sample << 1) as u32);
        }
        if let Some(ref lock) = self.rare_carriers[offset + a2] {
            lock.lock().unwrap().push(((sample << 1) | 1) as u32);
        }
    }

    /// Combines Stage 1 `est_phase` and Stage 2 `rare_carriers` into a single
    /// full-window `HaplotypeMatrix`.
    pub fn to_haplotype_matrix(&self, est_phase: &EstPhase) -> Result<HaplotypeMatrix> {
        let markers = self.fpd.targ_gt.markers_arc().clone();
        let samples = self.fpd.targ_gt.samples_arc().clone();
        let n_samples = samples.len();
        let n_haps = n_samples * 2;
        let total_bits = markers.total_hap_bits() as usize;
        let stage1_to_2 = &self.fpd.stage1_to_2;

        // 1. Copy Stage 1 phased alleles in parallel per sample (disjoint BitArrays).
        let mut haps: Vec<BitArray> = (0..n_samples)
            .into_par_iter()
            .flat_map_iter(|s| {
                let sp = est_phase.get(s);
                let mut b1 = BitArray::new(total_bits);
                let mut b2 = BitArray::new(total_bits);
                for (m1, &m2) in stage1_to_2.iter().enumerate() {
                    let start_bit = markers.cum_hap_bits(m2) as usize;
                    let bpa = markers.bits_per_allele(m2) as usize;
                    let a1 = sp.allele1(m1);
                    let a2 = sp.allele2(m1);
                    for bit in 0..bpa {
                        if ((a1 >> bit) & 1) == 1 {
                            b1.set(start_bit + bit);
                        }
                        if ((a2 >> bit) & 1) == 1 {
                            b2.set(start_bit + bit);
                        }
                    }
                }
                [b1, b2]
            })
            .collect();

        // 2. Write Stage 2 rare-carrier alleles (sparse O(nnz) when major_allele == 0).
        for index in 0..=stage1_to_2.len() {
            let start = if index == 0 {
                0
            } else {
                stage1_to_2[index - 1] + 1
            };
            let end = if index == stage1_to_2.len() {
                markers.len()
            } else {
                stage1_to_2[index]
            };
            for m in start..end {
                let start_bit = markers.cum_hap_bits(m) as usize;
                let bpa = markers.bits_per_allele(m) as usize;
                if bpa == 0 {
                    continue;
                }
                let al_start = markers.cum_alleles(m) as usize;
                let n_al = markers.n_alleles(m) as usize;
                let mut major_allele: Option<usize> = None;
                for al in 0..n_al {
                    if self.rare_carriers[al_start + al].is_none() {
                        major_allele = Some(al);
                        break;
                    }
                }
                let maj = major_allele.unwrap_or_else(|| {
                    let mut best = 0usize;
                    let mut best_len = 0usize;
                    for al in 0..n_al {
                        if let Some(ref lock) = self.rare_carriers[al_start + al] {
                            let len = lock.lock().unwrap().len();
                            if len > best_len {
                                best_len = len;
                                best = al;
                            }
                        }
                    }
                    best
                });

                if maj != 0 {
                    for ba in &mut haps {
                        for bit in 0..bpa {
                            ba.set_to(start_bit + bit, ((maj >> bit) & 1) == 1);
                        }
                    }
                }
                for al in 0..n_al {
                    if al == maj {
                        continue;
                    }
                    if let Some(ref lock) = self.rare_carriers[al_start + al] {
                        let guard = lock.lock().unwrap();
                        for &h in guard.iter() {
                            let ba = &mut haps[h as usize];
                            for bit in 0..bpa {
                                ba.set_to(start_bit + bit, ((al >> bit) & 1) == 1);
                            }
                        }
                    }
                }
                let _ = n_haps;
            }
        }

        HaplotypeMatrix::from_haps(markers, samples, haps)
    }
}

/// Stage 2 haploid-HMM rare-variant phaser & imputer (`beagle5/phase/Stage2Baum.java`).
pub struct Stage2Baum<'a> {
    fpd: &'a FixedPhaseData,
    seed: i64,
    state_probs: HmmStateProbs<'a>,
    n_states: [usize; 2],
    states: [Vec<u32>; 2],
    probs: [Vec<f32>; 2],
    unph_targ_gt: &'a TargetGT,
    ref_gt: Option<&'a RefPanel>,
    n_targ_haps: usize,
    n_stage1_markers: usize,
    stage2_haps: &'a Stage2Haps,
    stage1_to_2: &'a [usize],
    al_probs_1: Vec<f32>,
    al_probs_2: Vec<f32>,
}

impl<'a> Stage2Baum<'a> {
    pub fn new(
        phase_ibs: &'a LowFreqPhaseIbs,
        phase_data: &'a PhaseData,
        stage2_haps: &'a Stage2Haps,
    ) -> Self {
        let fpd = phase_data.fpd();
        let n_stage1_markers = fpd.stage1_targ_gt.n_markers();
        let state_probs = HmmStateProbs::new(phase_ibs, phase_data);
        let max_states = state_probs.max_states();
        let stride_len = n_stage1_markers * max_states;
        Self {
            fpd,
            seed: phase_data.seed(),
            state_probs,
            n_states: [0, 0],
            states: [vec![0u32; stride_len], vec![0u32; stride_len]],
            probs: [vec![0.0f32; stride_len], vec![0.0f32; stride_len]],
            unph_targ_gt: &fpd.targ_gt,
            ref_gt: fpd.restricted_ref_gt.as_ref(),
            n_targ_haps: fpd.targ_gt.n_haps(),
            n_stage1_markers,
            stage2_haps,
            stage1_to_2: &fpd.stage1_to_2,
            al_probs_1: Vec::with_capacity(8),
            al_probs_2: Vec::with_capacity(8),
        }
    }

    pub fn phase(&mut self, targ_sample: usize) {
        let mut rng = JavaRng::new(self.seed.wrapping_add(targ_sample as i64));
        let h1 = targ_sample << 1;
        let h2 = h1 | 1;
        self.n_states[0] = self
            .state_probs
            .run(h1, &mut self.states[0], &mut self.probs[0]);
        self.n_states[1] = self
            .state_probs
            .run(h2, &mut self.states[1], &mut self.probs[1]);

        let mut start = 0usize;
        for j in 0..self.n_stage1_markers {
            let end = self.stage1_to_2[j];
            self.impute_interval(targ_sample, start, end, &mut rng);
            start = end + 1;
        }
        self.impute_interval(targ_sample, start, self.unph_targ_gt.n_markers(), &mut rng);
    }

    fn impute_interval(&mut self, sample: usize, start: usize, end: usize, rng: &mut JavaRng) {
        let hap1 = sample << 1;
        let hap2 = hap1 | 1;
        for m in start..end {
            let mut a1 = self.unph_targ_gt.allele(m, hap1);
            let mut a2 = self.unph_targ_gt.allele(m, hap2);
            if a1 >= 0 && a2 >= 0 {
                if a1 != a2 {
                    let u1 = a1 as usize;
                    let u2 = a2 as usize;
                    let n_al = self.unph_targ_gt.markers().n_alleles(m) as usize;
                    self.al_probs_1.clear();
                    self.al_probs_1.resize(n_al, 0.0f32);
                    self.al_probs_2.clear();
                    self.al_probs_2.resize(n_al, 0.0f32);
                    Self::unscaled_al_probs(
                        self.fpd,
                        self.n_stage1_markers,
                        self.n_targ_haps,
                        self.unph_targ_gt,
                        self.ref_gt,
                        self.state_probs.max_states(),
                        self.n_states[0],
                        &self.states[0],
                        &self.probs[0],
                        m,
                        u1,
                        u2,
                        &mut self.al_probs_1,
                    );
                    Self::unscaled_al_probs(
                        self.fpd,
                        self.n_stage1_markers,
                        self.n_targ_haps,
                        self.unph_targ_gt,
                        self.ref_gt,
                        self.state_probs.max_states(),
                        self.n_states[1],
                        &self.states[1],
                        &self.probs[1],
                        m,
                        u1,
                        u2,
                        &mut self.al_probs_2,
                    );
                    let p1 = self.al_probs_1[u1] * self.al_probs_2[u2];
                    let p2 = self.al_probs_1[u2] * self.al_probs_2[u1];
                    let switch_alleles = p1 < p2 || (p1 == p2 && rng.next_bool());
                    if switch_alleles {
                        std::mem::swap(&mut a1, &mut a2);
                    }
                }
            } else {
                a1 = self.impute_allele(m, 0) as i16;
                a2 = self.impute_allele(m, 1) as i16;
            }
            self.stage2_haps
                .set_phased_gt(m, sample, a1 as usize, a2 as usize);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unscaled_al_probs(
        fpd: &FixedPhaseData,
        n_stage1_markers: usize,
        n_targ_haps: usize,
        unph_targ_gt: &TargetGT,
        ref_gt: Option<&RefPanel>,
        stride: usize,
        n_st: usize,
        states_arr: &[u32],
        probs_arr: &[f32],
        m: usize,
        a1: usize,
        a2: usize,
        al_probs: &mut [f32],
    ) {
        let rare1 = fpd.is_low_freq(m, a1);
        let rare2 = fpd.is_low_freq(m, a2);
        let mkr_a = fpd.prev_stage1_marker[m];
        let mkr_b = (mkr_a + 1).min(n_stage1_markers - 1);
        let off_a = mkr_a * stride;
        let off_b = mkr_b * stride;
        let wt = fpd.prev_stage1_wt[m];
        let one_m_wt = 1.0f32 - wt;

        for j in 0..n_st {
            let hap = states_arr[off_a + j] as usize;
            let b1 = allele_from(unph_targ_gt, ref_gt, n_targ_haps, m, hap);
            let b2 = allele_from(unph_targ_gt, ref_gt, n_targ_haps, m, hap ^ 1);
            if b1 >= 0 && b2 >= 0 {
                let prob = wt * probs_arr[off_a + j] + one_m_wt * probs_arr[off_b + j];
                if b1 == b2 {
                    al_probs[b1 as usize] += prob;
                } else {
                    let ub1 = b1 as usize;
                    let ub2 = b2 as usize;
                    let match1 = rare1 && (a1 == ub1 || a1 == ub2);
                    let match2 = rare2 && (a2 == ub1 || a2 == ub2);
                    if match1 ^ match2 {
                        if match1 {
                            al_probs[a1] += prob;
                        } else {
                            al_probs[a2] += prob;
                        }
                    }
                }
            }
        }
    }

    fn impute_allele(&mut self, m: usize, hap_bit: usize) -> usize {
        let n_al = self.unph_targ_gt.markers().n_alleles(m) as usize;
        self.al_probs_1.clear();
        self.al_probs_1.resize(n_al, 0.0f32);
        let stride = self.state_probs.max_states();
        let mkr_a = self.fpd.prev_stage1_marker[m];
        let mkr_b = (mkr_a + 1).min(self.n_stage1_markers - 1);
        let off_a = mkr_a * stride;
        let off_b = mkr_b * stride;
        let wt = self.fpd.prev_stage1_wt[m];
        let one_m_wt = 1.0f32 - wt;

        for j in 0..self.n_states[hap_bit] {
            let prob =
                wt * self.probs[hap_bit][off_a + j] + one_m_wt * self.probs[hap_bit][off_b + j];
            let hap = self.states[hap_bit][off_a + j] as usize;
            let b1 = allele_from(self.unph_targ_gt, self.ref_gt, self.n_targ_haps, m, hap);
            let b2 = allele_from(
                self.unph_targ_gt,
                self.ref_gt,
                self.n_targ_haps,
                m,
                hap ^ 1,
            );
            if b1 >= 0 && b2 >= 0 {
                let ub1 = b1 as usize;
                let ub2 = b2 as usize;
                if b1 == b2 || hap >= self.n_targ_haps {
                    self.al_probs_1[ub1] += prob;
                } else {
                    let is_rare1 = self.fpd.is_low_freq(m, ub1);
                    let is_rare2 = self.fpd.is_low_freq(m, ub2);
                    if is_rare1 ^ is_rare2 {
                        if self.fpd.config.exact {
                            if is_rare1 {
                                self.al_probs_1[ub1] =
                                    ((self.al_probs_1[ub1] as f64) + 0.55_f64 * (prob as f64)) as f32;
                                self.al_probs_1[ub2] =
                                    ((self.al_probs_1[ub2] as f64) + 0.45_f64 * (prob as f64)) as f32;
                            } else {
                                self.al_probs_1[ub1] =
                                    ((self.al_probs_1[ub1] as f64) + 0.45_f64 * (prob as f64)) as f32;
                                self.al_probs_1[ub2] =
                                    ((self.al_probs_1[ub2] as f64) + 0.55_f64 * (prob as f64)) as f32;
                            }
                        } else if is_rare1 {
                            self.al_probs_1[ub1] += 0.55 * prob;
                            self.al_probs_1[ub2] += 0.45 * prob;
                        } else {
                            self.al_probs_1[ub1] += 0.45 * prob;
                            self.al_probs_1[ub2] += 0.55 * prob;
                        }
                    } else if self.fpd.config.exact {
                        self.al_probs_1[ub1] =
                            ((self.al_probs_1[ub1] as f64) + 0.5_f64 * (prob as f64)) as f32;
                        self.al_probs_1[ub2] =
                            ((self.al_probs_1[ub2] as f64) + 0.5_f64 * (prob as f64)) as f32;
                    } else {
                        self.al_probs_1[ub1] += 0.5 * prob;
                        self.al_probs_1[ub2] += 0.5 * prob;
                    }
                }
            }
        }
        let mut max_idx = 0usize;
        for j in 1..n_al {
            if self.al_probs_1[j] > self.al_probs_1[max_idx] {
                max_idx = j;
            }
        }
        max_idx
    }
}

#[inline]
fn allele_from(
    unph_targ_gt: &TargetGT,
    ref_gt: Option<&RefPanel>,
    n_targ_haps: usize,
    marker: usize,
    hap: usize,
) -> i16 {
    if hap < n_targ_haps {
        unph_targ_gt.allele(marker, hap)
    } else {
        ref_gt.unwrap().allele(marker, hap - n_targ_haps) as i16
    }
}
