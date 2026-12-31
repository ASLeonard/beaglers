//! Stage 2 low-frequency variant phasing and imputation:
//! `LowFreqPhaseIbs`, `LowFreqPbwtPhaseIbs`, `LowFreqPhaseStates`,
//! `HmmStateProbs`, `Stage2Haps`, and `Stage2Baum`,
//! matching `beagle5/phase/{LowFreqPhaseIbs,LowFreqPbwtPhaseIbs,LowFreqPhaseStates,HmmStateProbs,Stage2Haps,Stage2Baum}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::pbwt::PbwtDivUpdater;
use crate::phase::phase_data::{EstPhase, PhaseData};
use crate::phase::phase_ibs::{CodedSteps, PbwtIbsData};
use crate::phase::phase_states::{CompHapSegment, is_valid_template_hap, update_comp_heap_head};
use anyhow::Result;
use crate::core::{
    BitArray, CarrierList, HaplotypeMatrix, RefPanel, Steps, TargetGT,
};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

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
                    Self::ibs_haps::<false>(fpd, seed, coded_steps, &data, b)
                } else {
                    Self::ibs_haps::<true>(fpd, seed, coded_steps, &data, b)
                }
            })
            .collect();
        let mut out = Vec::with_capacity(data.n_steps);
        for b in batches {
            out.extend(b);
        }
        out
    }

    fn ibs_haps<const FWD: bool>(
        fpd: &FixedPhaseData,
        seed: u64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> Vec<Vec<i32>> {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);

        let mut ibs_haps = vec![Vec::new(); end_step - start_step];
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let d_init = if FWD {
            data.buffer_start_step(start_step) as i32
        } else {
            (data.buffer_end_step(end_step) as i32) - 1
        };
        let mut d: Vec<i32> = vec![d_init; n_haps + 1];
        let mut a_inv = vec![0usize; n_haps];
        let mut i_to_prev_i = vec![i32::MIN; n_haps];
        let mut i_to_next_i = vec![i32::MAX; n_haps];
        let mut idx_scratch = Vec::new();

        let step_step = |j: usize,
                         pbwt: &mut PbwtDivUpdater,
                         a: &mut [u32],
                         d: &mut [i32],
                         a_inv: &mut [usize],
                         i_to_prev_i: &mut [i32],
                         i_to_next_i: &mut [i32],
                         idx_scratch: &mut Vec<usize>,
                         ibs_haps: &mut [Vec<i32>]| {
            if FWD {
                coded_steps.get(j).fwd_update(pbwt, j as i32, a, d);
            } else {
                coded_steps.get(j).bwd_update(pbwt, j as i32, a, d);
            }
            set_inv(a, a_inv);
            set_i_to_prev_next_i(fpd, j, a_inv, i_to_prev_i, i_to_next_i, idx_scratch);
            ibs_haps[j - start_step] =
                Self::select::<FWD>(fpd, seed, j, a, d, i_to_prev_i, i_to_next_i, data);
        };

        if FWD {
            let buf_start = data.buffer_start_step(start_step);
            for j in buf_start..start_step {
                coded_steps
                    .get(j)
                    .fwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            }
            for j in start_step..end_step {
                step_step(
                    j,
                    &mut pbwt,
                    &mut a,
                    &mut d,
                    &mut a_inv,
                    &mut i_to_prev_i,
                    &mut i_to_next_i,
                    &mut idx_scratch,
                    &mut ibs_haps,
                );
            }
        } else {
            let buf_end = data.buffer_end_step(end_step);
            for j in (end_step..buf_end).rev() {
                coded_steps
                    .get(j)
                    .bwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            }
            for j in (start_step..end_step).rev() {
                step_step(
                    j,
                    &mut pbwt,
                    &mut a,
                    &mut d,
                    &mut a_inv,
                    &mut i_to_prev_i,
                    &mut i_to_next_i,
                    &mut idx_scratch,
                    &mut ibs_haps,
                );
            }
        }
        ibs_haps
    }

    #[allow(clippy::too_many_arguments)]
    fn select<const FWD: bool>(
        fpd: &FixedPhaseData,
        seed: u64,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> Vec<i32> {
        let mut rng = fastrand::Rng::with_seed(seed.wrapping_add(step as u64));
        let mut selected = vec![-1i32; data.n_targ_haps];
        let step_i32 = step as i32;
        d[a.len()] = if FWD { step_i32 + 1 } else { step_i32 - 1 };

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < data.n_targ_haps {
                if let Some(best_i) = Self::best_stage2_index::<FWD>(
                    fpd,
                    step,
                    i,
                    a,
                    d,
                    i_to_prev_i,
                    i_to_next_i,
                    data,
                ) {
                    selected[hap] = a[best_i] as i32;
                } else {
                    let mut u = i;
                    let mut v = i + 1;
                    let mut u_ext = d[u];
                    let mut v_ext = d[v];
                    let in_step = |val: i32| if FWD { val <= step_i32 } else { val >= step_i32 };
                    while (v - u) < data.n_candidates && (in_step(u_ext) || in_step(v_ext)) {
                        let go_right = if FWD { v_ext <= u_ext } else { u_ext <= v_ext };
                        if go_right {
                            v += 1;
                            v_ext = if FWD { d[v].max(v_ext) } else { d[v].min(v_ext) };
                        } else {
                            u -= 1;
                            u_ext = if FWD { d[u].max(u_ext) } else { d[u].min(u_ext) };
                        }
                    }
                    selected[hap] = Self::get_match(fpd, step, i, u, v, a, &mut rng);
                }
            }
        }
        selected
    }

    #[allow(clippy::too_many_arguments)]
    fn best_stage2_index<const FWD: bool>(
        fpd: &FixedPhaseData,
        step: usize,
        i: usize,
        a: &[u32],
        d: &[i32],
        i_to_prev_i: &[i32],
        i_to_next_i: &[i32],
        data: &PbwtIbsData,
    ) -> Option<usize> {
        let ibs2 = &fpd.stage1_ibs2;
        let init_ext = if FWD { 0i32 } else { (data.n_steps as i32) - 1 };
        let mut best_prev_match = None;
        let mut best_next_match = None;
        let mut prev_ext = init_ext;
        let mut next_ext = init_ext;

        let seed_ext = if i + 1 < a.len() {
            if FWD {
                d[i].min(d[i + 1])
            } else {
                d[i].max(d[i + 1])
            }
        } else {
            d[i]
        };
        let d_bound = if FWD {
            (seed_ext + (data.max_backoff_steps as i32)).min(step as i32)
        } else {
            (seed_ext - (data.max_backoff_steps as i32)).max(step as i32)
        };
        let in_bound = |dv: i32| if FWD { dv <= d_bound } else { dv >= d_bound };
        let extend = |cur: i32, dv: i32| if FWD { cur.max(dv) } else { cur.min(dv) };

        let s1 = (a[i] as usize) >> 1;
        let n_targ_haps = fpd.targ_gt.n_haps();
        let mut prev_i = i_to_prev_i[i];
        while prev_i > i32::MIN {
            let ph = a[prev_i as usize] as usize;
            if !is_cand_skipped_at_step(fpd, step, ph)
                && (ph >= n_targ_haps || !ibs2.are_ibs2_step(s1, ph >> 1, step))
            {
                break;
            }
            prev_i = i_to_prev_i[prev_i as usize];
        }
        if prev_i > i32::MIN {
            let p_usize = prev_i as usize;
            debug_assert!(p_usize < i);
            let mut u = i;
            while u - 1 != p_usize && in_bound(d[u]) {
                prev_ext = extend(prev_ext, d[u]);
                u -= 1;
            }
            if u - 1 == p_usize && in_bound(d[u]) {
                prev_ext = extend(prev_ext, d[u]);
                best_prev_match = Some(p_usize);
            }
        }

        let mut next_i = i_to_next_i[i];
        while next_i < i32::MAX {
            let nh = a[next_i as usize] as usize;
            if !is_cand_skipped_at_step(fpd, step, nh)
                && (nh >= n_targ_haps || !ibs2.are_ibs2_step(s1, nh >> 1, step))
            {
                break;
            }
            next_i = i_to_next_i[next_i as usize];
        }
        if next_i < i32::MAX {
            let n_usize = next_i as usize;
            debug_assert!(i < n_usize);
            let mut v = i;
            while v + 1 != n_usize && in_bound(d[v + 1]) {
                v += 1;
                next_ext = extend(next_ext, d[v]);
            }
            if v + 1 == n_usize && in_bound(d[v + 1]) {
                v += 1;
                next_ext = extend(next_ext, d[v]);
                best_next_match = Some(n_usize);
            }
        }

        let pick_prev = if FWD {
            prev_ext < next_ext
        } else {
            prev_ext > next_ext
        };
        if pick_prev && best_prev_match.is_some() {
            best_prev_match
        } else {
            best_next_match
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_match(
        fpd: &FixedPhaseData,
        step: usize,
        i: usize,
        i_start: usize,
        i_end: usize,
        a: &[u32],
        rng: &mut fastrand::Rng,
    ) -> i32 {
        let i_len = i_end - i_start;
        if i_len <= 1 {
            return -1;
        }
        let s1 = (a[i] as usize) >> 1;
        let n_targ_haps = fpd.targ_gt.n_haps();
        let ibs2 = &fpd.stage1_ibs2;
        let mut index = i_start + rng.usize(0..i_len);
        for _ in 0..i_len {
            let cand = a[index] as usize;
            if !is_cand_skipped_at_step(fpd, step, cand)
                && (cand >= n_targ_haps || !ibs2.are_ibs2_step(s1, cand >> 1, step))
            {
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
    let n_targ_haps = fpd.targ_gt.n_haps();
    let n_targ_samples = fpd.targ_gt.n_samples();
    let ref_gt = fpd.restricted_ref_gt.as_ref();
    for (m, marker_carriers) in fpd.carriers[start..end].iter().enumerate() {
        let m_abs = start + m;
        let m_is_haploid = fpd.is_targ_marker_haploid(m_abs);
        let m_is_fa = fpd.is_targ_marker_female_absent(m_abs);
        let m_is_all_1n = fpd.is_targ_marker_all_1n(m_abs);
        let n_alleles = markers.n_alleles(m_abs) as usize;
        for carrier_list in &marker_carriers[..n_alleles] {
            if let CarrierList::Carriers(carriers) = carrier_list
                && carriers.len() > 1
            {
                idx_scratch.clear();
                idx_scratch.reserve(carriers.len() * 2);
                for &sample in carriers {
                    let s_usize = sample as usize;
                    if m_is_fa
                        && s_usize < n_targ_samples
                        && fpd.targ_gt.samples().is_female(s_usize)
                    {
                        continue;
                    }
                    for h in fpd.sample_hap_range_in_all_haps(s_usize) {
                        if m_is_haploid {
                            if h < n_targ_haps {
                                if (h & 1) == 1
                                    && fpd.targ_gt.samples().is_site_hemizygous_all1n(
                                        s_usize,
                                        true,
                                        m_is_fa,
                                        m_is_all_1n,
                                    )
                                {
                                    continue;
                                }
                            } else if ref_gt.is_some_and(|r| {
                                r.is_hap_skipped_at_haploid(h - n_targ_haps, m_is_fa)
                            }) {
                                continue;
                            }
                        }
                        idx_scratch.push(inv_a[h]);
                    }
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
    fpd: &'a FixedPhaseData,
    seed: u64,
    steps: &'a Steps,
    all_haps: &'a HaplotypeMatrix,
    n_markers: usize,
    max_states: usize,
    min_steps: usize,
    hap_to_last_ibs_step: FxHashMap<usize, usize>,
    q: BinaryHeap<Reverse<CompHapSegment>>,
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
        seed: u64,
        max_states: usize,
    ) -> Self {
        assert!(max_states >= 1);
        let steps = &fpd.stage1_steps;
        let all_haps = ibs_haps.all_haps();
        let n_markers = all_haps.n_markers();
        let min_steps = 200usize.max((1.0f32 / fpd.ibs_step).ceil() as usize);
        Self {
            ibs_haps,
            fpd,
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
            q: BinaryHeap::with_capacity(max_states),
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

    fn set_comp_ref_haps(&mut self, targ_hap: usize) -> usize {
        self.q.clear();
        self.hap_to_last_ibs_step.clear();
        for j in 0..self.max_states {
            self.comp_hap_hap[j].clear();
            self.comp_hap_end[j].clear();
        }
        let sample = targ_hap >> 1;
        if self.fpd.is_stage1_all_non_recomb() {
            let mut counts: FxHashMap<usize, u32> = FxHashMap::default();
            for step in 0..self.steps.len() {
                for raw in [
                    self.ibs_haps.fwd_ibs_hap(targ_hap, step),
                    self.ibs_haps.bwd_ibs_hap(targ_hap, step),
                ] {
                    if raw >= 0 {
                        let h = raw as usize;
                        if is_valid_template_hap(self.fpd, sample, h) {
                            *counts.entry(h).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut ranked: Vec<(usize, u32)> = counts.into_iter().collect();
            ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(self.max_states);
            let mut selected: Vec<usize> = ranked.into_iter().map(|(h, _)| h).collect();
            let n_haps = self.all_haps.n_haps();
            if selected.len() < self.max_states && n_haps > 0 {
                let mut seen: FxHashMap<usize, ()> =
                    selected.iter().map(|&h| (h, ())).collect();
                let mut rng = fastrand::Rng::with_seed(self.seed.wrapping_add(targ_hap as u64));
                let start = rng.usize(0..n_haps);
                for off in 0..n_haps {
                    if selected.len() >= self.max_states {
                        break;
                    }
                    let h = (start + off) % n_haps;
                    if is_valid_template_hap(self.fpd, sample, h) && seen.insert(h, ()).is_none() {
                        selected.push(h);
                    }
                }
            }
            for (j, &h) in selected.iter().enumerate() {
                self.comp_hap_hap[j].push(h);
                self.comp_hap_end[j].push(self.n_markers);
                self.segment_index[j] = 0;
                self.comp_hap_to_hap[j] = h;
                self.comp_hap_to_end[j] = self.n_markers;
            }
            return selected.len();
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
                    .is_some_and(|head| step.saturating_sub(head.0.last_ibs_step) >= self.min_steps);

            if should_evict {
                let mut head = self.q.pop().unwrap().0;
                let index = head.comp_hap_index;
                let prev_hap = head.hap;
                let next_start = self.steps.start(head.last_ibs_step.midpoint(step));
                self.hap_to_last_ibs_step.remove(&prev_hap);
                self.comp_hap_hap[index].push(ibs_hap);
                self.comp_hap_end[index].push(next_start);

                head.hap = ibs_hap;
                head.start_marker = next_start;
                head.last_ibs_step = step;
                self.q.push(Reverse(head));
            } else {
                let index = self.q.len();
                self.comp_hap_hap[index].push(ibs_hap);
                self.q.push(Reverse(CompHapSegment {
                    hap: ibs_hap,
                    start_marker: 0,
                    last_ibs_step: step,
                    comp_hap_index: index,
                }));
            }
        }
        self.hap_to_last_ibs_step.insert(ibs_hap, step);
    }

    fn update_head_of_q(&mut self) {
        let map = &self.hap_to_last_ibs_step;
        update_comp_heap_head(&mut self.q, |hap| {
            *map.get(&hap).expect("heap hap missing from map")
        });
    }

    fn set_final_ref_segs(&mut self) -> usize {
        let n_comp_haps = self.q.len();
        while let Some(Reverse(head)) = self.q.pop() {
            let comp_hap = head.comp_hap_index;
            self.comp_hap_end[comp_hap].push(self.n_markers);
            self.segment_index[comp_hap] = 0;
            self.comp_hap_to_hap[comp_hap] = self.comp_hap_hap[comp_hap][0];
            self.comp_hap_to_end[comp_hap] = self.comp_hap_end[comp_hap][0];
        }
        n_comp_haps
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
        if n_haps == 0 {
            return;
        }
        let mut rng = fastrand::Rng::with_seed(self.seed.wrapping_add(hap as u64));
        let start = rng.usize(0..n_haps);
        let sample = hap >> 1;
        for off in 0..n_haps {
            if self.q.len() >= self.max_states {
                break;
            }
            let h = (start + off) % n_haps;
            if !is_valid_template_hap(self.fpd, sample, h) {
                continue;
            }
            if self.hap_to_last_ibs_step.insert(h, 0).is_none() {
                let idx = self.q.len();
                self.comp_hap_hap[idx].push(h);
                self.q.push(Reverse(CompHapSegment {
                    hap: h,
                    start_marker: 0,
                    last_ibs_step: 0,
                    comp_hap_index: idx,
                }));
            }
        }
    }
}

#[inline]
fn is_cand_skipped_at_step(fpd: &FixedPhaseData, step: usize, cand: usize) -> bool {
    let step_is_fa = fpd.is_stage1_step_female_absent(step);
    let step_is_haploid = fpd.is_stage1_step_haploid(step);
    let step_is_all_1n = fpd.is_stage1_step_all_1n(step);
    if !step_is_fa && !step_is_haploid {
        return false;
    }
    let n_targ_haps = fpd.targ_gt.n_haps();
    if cand < n_targ_haps {
        let cand_s = cand >> 1;
        if step_is_fa && fpd.targ_gt.samples().is_female(cand_s) {
            return true;
        }
        if step_is_haploid
            && (cand & 1) == 1
            && fpd.targ_gt.samples().is_site_hemizygous_all1n(
                cand_s,
                true,
                step_is_fa,
                step_is_all_1n,
            )
        {
            return true;
        }
        false
    } else {
        step_is_haploid
            && fpd
                .restricted_ref_gt
                .as_ref()
                .is_some_and(|r| r.is_hap_skipped_at_haploid(cand - n_targ_haps, step_is_fa))
    }
}

/// Computes forward-backward HMM state probabilities at Stage 1 markers
/// (`beagle5/phase/HmmStateProbs.java`).
pub struct HmmStateProbs<'a> {
    fpd: &'a FixedPhaseData,
    n_markers: usize,
    bit_stride: usize,
    states: LowFreqPhaseStates<'a>,
    p_recomb: &'a [f32],
    x_p_recomb: Option<Vec<f32>>,
    hemi_p_recomb: Option<Vec<f32>>,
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
        let p_recomb = phase_data.p_recomb();
        let x_p_recomb = if !fpd.stage1_all_haploid && fpd.stage1_female_absent_mask.is_some() {
            let mut v = p_recomb.to_vec();
            for (m, pr) in v.iter_mut().enumerate().skip(1) {
                if fpd.is_stage1_marker_female_absent(m)
                    != fpd.is_stage1_marker_female_absent(m - 1)
                {
                    *pr = 1.0f32;
                }
            }
            Some(v)
        } else {
            None
        };
        let hemi_p_recomb = if !fpd.stage1_all_haploid && fpd.stage1_haploid_mask.is_some() {
            let mut v = p_recomb.to_vec();
            for (m, pr) in v.iter_mut().enumerate().skip(1) {
                if fpd.is_stage1_marker_haploid(m) != fpd.is_stage1_marker_haploid(m - 1)
                    || fpd.is_stage1_marker_female_absent(m)
                        != fpd.is_stage1_marker_female_absent(m - 1)
                {
                    *pr = 1.0f32;
                }
            }
            Some(v)
        } else {
            None
        };
        Self {
            fpd,
            n_markers,
            bit_stride,
            states,
            p_recomb,
            x_p_recomb,
            hemi_p_recomb,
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
            let is_hemi = self.fpd.targ_gt.samples().is_hemizygous(targ_hap >> 1);
            let is_y_track = is_hemi && (targ_hap & 1) == 1;
            if is_y_track && !self.fpd.stage1_all_haploid && self.fpd.stage1_haploid_mask.is_some()
            {
                for m in 0..self.n_markers {
                    if self.fpd.is_stage1_marker_haploid(m) {
                        self.mismatch_bits[m * self.bit_stride..(m + 1) * self.bit_stride].fill(0);
                    }
                }
            }
            let p_recomb = if is_y_track {
                self.hemi_p_recomb.as_deref().unwrap_or(self.p_recomb)
            } else if is_hemi {
                self.x_p_recomb.as_deref().unwrap_or(self.p_recomb)
            } else {
                self.p_recomb
            };
            crate::phase::hmm::stage2_run_fwd_bits(
                state_probs,
                &self.mismatch_bits,
                p_recomb,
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
                p_recomb,
                &self.p_mismatch,
                self.n_markers,
                n_states,
                stride,
                self.bit_stride,
            );
        }
        n_states
    }
}

/// Stage 1 + Stage 2 phased haplotype carrier table (`beagle5/phase/Stage2Haps.java`).
pub struct Stage2Haps {
    fpd: Arc<FixedPhaseData>,
    rare_carriers: Vec<Option<Vec<u32>>>,
}

impl Stage2Haps {
    pub fn new(phase_data: &PhaseData) -> Self {
        let fpd = phase_data.est_phase().fpd_arc().clone();
        let markers = fpd.targ_gt.markers();
        let total_alleles = markers.total_alleles() as usize;
        let mut rare_carriers: Vec<Option<Vec<u32>>> = vec![None; total_alleles];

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
                            rare_carriers[offset + al] = Some(Vec::new());
                        }
                        CarrierList::Carriers(c) => {
                            rare_carriers[offset + al] = Some(Vec::with_capacity(c.len()));
                        }
                    }
                }
            }
        }

        Self { fpd, rare_carriers }
    }

    #[inline]
    pub fn is_rare_slot(&self, slot: usize) -> bool {
        self.rare_carriers[slot].is_some()
    }

    pub fn apply_carrier_entries(&mut self, entries: &[(usize, u32)]) {
        for &(slot, hap) in entries {
            if let Some(ref mut vec) = self.rare_carriers[slot] {
                vec.push(hap);
            }
        }
    }

    /// Combines Stage 1 `est_phase` and Stage 2 `rare_carriers` into a single
    /// full-window `HaplotypeMatrix`.
    pub fn to_haplotype_matrix(&self, est_phase: &EstPhase) -> Result<HaplotypeMatrix> {
        let markers = self.fpd.targ_gt.markers_arc().clone();
        let samples = self.fpd.targ_gt.samples_arc().clone();
        let n_samples = samples.len();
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
                    (0..n_al)
                        .filter_map(|al| {
                            self.rare_carriers[al_start + al]
                                .as_ref()
                                .map(|v| (v.len(), al))
                        })
                        .max_by_key(|&(len, _)| len)
                        .map_or(0, |(_, al)| al)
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
                    if let Some(ref vec) = self.rare_carriers[al_start + al] {
                        for &h in vec {
                            let ba = &mut haps[h as usize];
                            for bit in 0..bpa {
                                ba.set_to(start_bit + bit, ((al >> bit) & 1) == 1);
                            }
                        }
                    }
                }
            }
        }

        HaplotypeMatrix::from_haps(markers, samples, haps)
    }
}

/// Stage 2 haploid-HMM rare-variant phaser & imputer (`beagle5/phase/Stage2Baum.java`).
pub struct Stage2Baum<'a> {
    fpd: &'a FixedPhaseData,
    seed: u64,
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

    pub fn phase(&mut self, targ_sample: usize, out_carriers: &mut Vec<(usize, u32)>) {
        if self.fpd.stage1_all_female_absent
            && self.fpd.targ_gt.samples().is_female(targ_sample)
        {
            return;
        }
        let mut rng = fastrand::Rng::with_seed(self.seed.wrapping_add(targ_sample as u64));
        let h1 = targ_sample << 1;
        let h2 = h1 | 1;
        self.n_states[0] = self
            .state_probs
            .run(h1, &mut self.states[0], &mut self.probs[0]);
        let skip_h2 = self.fpd.targ_all_haploid
            && self.fpd.targ_gt.samples().is_site_hemizygous_all1n(
                targ_sample,
                true,
                self.fpd.stage1_all_female_absent,
                self.fpd.stage1_all_1n,
            );
        self.n_states[1] = if skip_h2 {
            0
        } else {
            self.state_probs
                .run(h2, &mut self.states[1], &mut self.probs[1])
        };

        let mut start = 0usize;
        for j in 0..self.n_stage1_markers {
            let end = self.stage1_to_2[j];
            self.impute_interval(targ_sample, start, end, &mut rng, out_carriers);
            start = end + 1;
        }
        self.impute_interval(
            targ_sample,
            start,
            self.unph_targ_gt.n_markers(),
            &mut rng,
            out_carriers,
        );
    }

    fn impute_interval(
        &mut self,
        sample: usize,
        start: usize,
        end: usize,
        rng: &mut fastrand::Rng,
        out_carriers: &mut Vec<(usize, u32)>,
    ) {
        let hap1 = sample << 1;
        let hap2 = hap1 | 1;
        let is_hemi = self.fpd.targ_gt.samples().is_hemizygous(sample);
        for m in start..end {
            if self.fpd.is_targ_sample_absent(m, sample) {
                continue;
            }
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
                        is_hemi,
                        false,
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
                        is_hemi,
                        is_hemi,
                        u1,
                        u2,
                        &mut self.al_probs_2,
                    );
                    let p1 = self.al_probs_1[u1] * self.al_probs_2[u2];
                    let p2 = self.al_probs_1[u2] * self.al_probs_2[u1];
                    let switch_alleles = p1 < p2 || (p1 == p2 && rng.bool());
                    if switch_alleles {
                        std::mem::swap(&mut a1, &mut a2);
                    }
                }
            } else if self.fpd.is_targ_hemi_haploid(m, sample) {
                let a = self.impute_hemizygous_allele(m) as i16;
                a1 = a;
                a2 = a;
            } else {
                a1 = self.impute_allele(m, 0, is_hemi) as i16;
                a2 = self.impute_allele(m, 1, is_hemi) as i16;
            }
            let offset = self.fpd.targ_gt.markers().cum_alleles(m) as usize;
            let slot1 = offset + a1 as usize;
            if self.stage2_haps.is_rare_slot(slot1) {
                out_carriers.push((slot1, (sample << 1) as u32));
            }
            let slot2 = offset + a2 as usize;
            if self.stage2_haps.is_rare_slot(slot2) {
                out_carriers.push((slot2, ((sample << 1) | 1) as u32));
            }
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
        is_hemi: bool,
        clamp_pab: bool,
        a1: usize,
        a2: usize,
        al_probs: &mut [f32],
    ) {
        let rare1 = fpd.is_low_freq(m, a1);
        let rare2 = fpd.is_low_freq(m, a2);
        let (off_a, off_b, wt, one_m_wt) =
            stage1_interp_params(fpd, n_stage1_markers, stride, m, is_hemi, clamp_pab);

        for j in 0..n_st {
            let hap = states_arr[off_a + j] as usize;
            let b1 = allele_from(unph_targ_gt, ref_gt, n_targ_haps, m, hap);
            let b2 = if hap >= n_targ_haps {
                b1
            } else {
                allele_from(unph_targ_gt, ref_gt, n_targ_haps, m, hap ^ 1)
            };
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

    fn accumulate_impute_probs(&mut self, m: usize, hap_bit: usize, is_hemi: bool) {
        let clamp_pab = is_hemi && hap_bit == 1;
        let (off_a, off_b, wt, one_m_wt) = self.stage1_interp_params(m, is_hemi, clamp_pab);
        for j in 0..self.n_states[hap_bit] {
            let prob =
                wt * self.probs[hap_bit][off_a + j] + one_m_wt * self.probs[hap_bit][off_b + j];
            let hap = self.states[hap_bit][off_a + j] as usize;
            let b1 = allele_from(self.unph_targ_gt, self.ref_gt, self.n_targ_haps, m, hap);
            let b2 = if hap >= self.n_targ_haps {
                b1
            } else {
                allele_from(
                    self.unph_targ_gt,
                    self.ref_gt,
                    self.n_targ_haps,
                    m,
                    hap ^ 1,
                )
            };
            if b1 >= 0 && b2 >= 0 {
                let ub1 = b1 as usize;
                let ub2 = b2 as usize;
                if b1 == b2 || hap >= self.n_targ_haps {
                    self.al_probs_1[ub1] += prob;
                } else {
                    let is_rare1 = self.fpd.is_low_freq(m, ub1);
                    let is_rare2 = self.fpd.is_low_freq(m, ub2);
                    if is_rare1 ^ is_rare2 {
                        if is_rare1 {
                            self.al_probs_1[ub1] += 0.55 * prob;
                            self.al_probs_1[ub2] += 0.45 * prob;
                        } else {
                            self.al_probs_1[ub1] += 0.45 * prob;
                            self.al_probs_1[ub2] += 0.55 * prob;
                        }
                    } else {
                        self.al_probs_1[ub1] += 0.5 * prob;
                        self.al_probs_1[ub2] += 0.5 * prob;
                    }
                }
            }
        }
    }

    fn impute_hemizygous_allele(&mut self, m: usize) -> usize {
        let n_al = self.unph_targ_gt.markers().n_alleles(m) as usize;
        self.al_probs_1.clear();
        self.al_probs_1.resize(n_al, 0.0f32);
        self.accumulate_impute_probs(m, 0, true);
        let mut max_idx = 0usize;
        for j in 1..n_al {
            if self.al_probs_1[j] > self.al_probs_1[max_idx] {
                max_idx = j;
            }
        }
        max_idx
    }

    fn impute_allele(&mut self, m: usize, hap_bit: usize, is_hemi: bool) -> usize {
        let n_al = self.unph_targ_gt.markers().n_alleles(m) as usize;
        self.al_probs_1.clear();
        self.al_probs_1.resize(n_al, 0.0f32);
        self.accumulate_impute_probs(m, hap_bit, is_hemi);
        let mut max_idx = 0usize;
        for j in 1..n_al {
            if self.al_probs_1[j] > self.al_probs_1[max_idx] {
                max_idx = j;
            }
        }
        max_idx
    }

    #[inline]
    fn stage1_interp_params(
        &self,
        m: usize,
        is_hemi: bool,
        clamp_pab: bool,
    ) -> (usize, usize, f32, f32) {
        stage1_interp_params(
            self.fpd,
            self.n_stage1_markers,
            self.state_probs.max_states(),
            m,
            is_hemi,
            clamp_pab,
        )
    }
}

#[inline]
fn stage1_interp_params(
    fpd: &FixedPhaseData,
    n_stage1_markers: usize,
    stride: usize,
    m: usize,
    is_hemi: bool,
    clamp_pab: bool,
) -> (usize, usize, f32, f32) {
    let mkr_a = fpd.prev_stage1_marker[m];
    let mkr_b = (mkr_a + 1).min(n_stage1_markers - 1);
    let mut wt = fpd.prev_stage1_wt[m];
    if is_hemi && mkr_a != mkr_b {
        let fa_diff = fpd.is_stage1_marker_female_absent(mkr_a)
            != fpd.is_stage1_marker_female_absent(mkr_b);
        let hap_diff =
            clamp_pab && (fpd.is_stage1_marker_haploid(mkr_a) != fpd.is_stage1_marker_haploid(mkr_b));
        if fa_diff || hap_diff {
            let match_a = if fa_diff && hap_diff {
                (
                    fpd.is_targ_marker_haploid(m),
                    fpd.is_targ_marker_female_absent(m),
                ) == (
                    fpd.is_stage1_marker_haploid(mkr_a),
                    fpd.is_stage1_marker_female_absent(mkr_a),
                )
            } else if fa_diff {
                fpd.is_targ_marker_female_absent(m) == fpd.is_stage1_marker_female_absent(mkr_a)
            } else {
                fpd.is_targ_marker_haploid(m) == fpd.is_stage1_marker_haploid(mkr_a)
            };
            wt = if match_a { 1.0f32 } else { 0.0f32 };
        }
    }
    (mkr_a * stride, mkr_b * stride, wt, 1.0f32 - wt)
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
