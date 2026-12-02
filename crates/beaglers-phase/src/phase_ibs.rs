//! Coded haplotype steps and PBWT-based IBS segment discovery,
//! matching `beagle5/phase/{CodedSteps,PbwtIbsData,PbwtPhaseIbs}.java`.

use crate::fixed_phase_data::FixedPhaseData;
use crate::pbwt::PbwtDivUpdater;
use crate::phase_data::PhaseData;
use anyhow::Result;
use beaglers_core::{HaplotypeMatrix, JavaRng, Steps};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Arc;

const BURNIN_CANDIDATES: usize = 100;
const MAX_PHASE_CANDIDATES: usize = 90;
const MIN_PHASE_CANDIDATES: usize = 5;
const STAGE2_CANDIDATES: usize = 10;
const MAX_BACKOFF_CM: f32 = 0.3;

/// Map from haplotype index to unique sequence index for a single step.
#[derive(Debug, Clone)]
pub struct CodedStep {
    pub hap_to_seq: Vec<u32>,
    pub n_seqs: usize,
}

/// Partition of phased haplotypes into deduplicated allele sequences per step
/// (`beagle5/phase/CodedSteps.java`).
#[derive(Debug, Clone)]
pub struct CodedSteps {
    all_haps: Arc<HaplotypeMatrix>,
    coded_steps: Vec<CodedStep>,
}

impl CodedSteps {
    pub fn new(phase_data: &PhaseData) -> Result<Self> {
        let fpd = phase_data.fpd();
        let targ_haps = phase_data.est_phase().phased_haps()?;
        let all_haps = match &fpd.stage1_xref_gt {
            Some(ref_haps) => Arc::new(targ_haps.combine(ref_haps)?),
            None => Arc::new(targ_haps),
        };
        let steps = &fpd.stage1_steps;
        let n_threads = fpd.config.nthreads.max(1);
        let coded_steps = Self::build_coded_steps(&all_haps, steps, n_threads);
        Ok(Self {
            all_haps,
            coded_steps,
        })
    }

    fn build_coded_steps(
        gt: &HaplotypeMatrix,
        steps: &Steps,
        n_threads: usize,
    ) -> Vec<CodedStep> {
        let n_steps = steps.len();
        if n_steps == 0 {
            return Vec::new();
        }
        let max_steps_per_batch = 512usize;
        let mut steps_per_batch = n_steps.div_ceil(n_threads).max(1);
        while steps_per_batch > max_steps_per_batch {
            steps_per_batch = steps_per_batch.div_ceil(2);
        }
        let n_batches = n_steps.div_ceil(steps_per_batch);

        let batches: Vec<Vec<CodedStep>> = (0..n_batches)
            .into_par_iter()
            .map(|batch| Self::code_batch(gt, steps, batch, steps_per_batch))
            .collect();

        let mut out = Vec::with_capacity(n_steps);
        for b in batches {
            out.extend(b);
        }
        out
    }

    fn code_batch(
        gt: &HaplotypeMatrix,
        steps: &Steps,
        batch: usize,
        batch_size: usize,
    ) -> Vec<CodedStep> {
        let start_step = batch * batch_size;
        let end_step = (start_step + batch_size).min(steps.len());
        let n_batch_steps = end_step - start_step;
        let n_haps = gt.n_haps();

        let mut hap_to_seq: Vec<Vec<u32>> =
            (0..n_batch_steps).map(|_| Vec::with_capacity(n_haps)).collect();
        let mut seq_rep_hap: Vec<Vec<usize>> = (0..n_batch_steps).map(|_| Vec::with_capacity(16)).collect();
        let mut next_same_hash: Vec<Vec<usize>> = (0..n_batch_steps).map(|_| Vec::with_capacity(16)).collect();
        let mut seq_maps: Vec<FxHashMap<u64, usize>> = (0..n_batch_steps)
            .map(|_| FxHashMap::with_capacity_and_hasher(16, Default::default()))
            .collect();

        for h in 0..n_haps {
            let mut m_start = steps.start(start_step);
            for j in 0..n_batch_steps {
                let m_end = steps.end(start_step + j);
                let key = gt.poly_hash(h, m_start, m_end);
                let seq_id = if let Some(&head_seq) = seq_maps[j].get(&key) {
                    let mut cur = head_seq;
                    let mut found = None;
                    while cur != usize::MAX {
                        if gt.words_equal(h, seq_rep_hap[j][cur], m_start, m_end) {
                            found = Some(cur);
                            break;
                        }
                        cur = next_same_hash[j][cur];
                    }
                    if let Some(id) = found {
                        id
                    } else {
                        let id = seq_rep_hap[j].len();
                        seq_rep_hap[j].push(h);
                        next_same_hash[j].push(head_seq);
                        seq_maps[j].insert(key, id);
                        id
                    }
                } else {
                    let id = seq_rep_hap[j].len();
                    seq_rep_hap[j].push(h);
                    next_same_hash[j].push(usize::MAX);
                    seq_maps[j].insert(key, id);
                    id
                };
                hap_to_seq[j].push(seq_id as u32);
                m_start = m_end;
            }
        }

        hap_to_seq
            .into_iter()
            .zip(seq_rep_hap)
            .map(|(hap_to_seq, reps)| CodedStep {
                hap_to_seq,
                n_seqs: reps.len(),
            })
            .collect()
    }

    #[inline]
    pub fn get(&self, step: usize) -> &CodedStep {
        &self.coded_steps[step]
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.coded_steps.len()
    }

    #[inline]
    pub fn all_haps(&self) -> &HaplotypeMatrix {
        &self.all_haps
    }

    #[inline]
    pub fn all_haps_arc(&self) -> &Arc<HaplotypeMatrix> {
        &self.all_haps
    }
}

/// Parameters and batch partition for PBWT IBS discovery (`beagle5/phase/PbwtIbsData.java`).
#[derive(Debug, Clone)]
pub struct PbwtIbsData {
    pub n_haps: usize,
    pub n_targ_haps: usize,
    pub n_candidates: usize,
    pub n_steps: usize,
    pub n_overlap_steps: usize,
    pub max_backoff_steps: usize,
    pub steps_per_batch: usize,
    pub n_batches: usize,
}

impl PbwtIbsData {
    pub fn new(phase_data: &PhaseData, coded_steps: &CodedSteps) -> Self {
        let fpd = phase_data.fpd();
        let cfg = &fpd.config;
        let n_threads = cfg.nthreads.max(1);
        let n_its = cfg.burnin + cfg.iterations;
        let n_haps = fpd.n_haps;
        let n_targ_haps = fpd.targ_gt.n_haps();
        let n_candidates = if phase_data.it() < n_its {
            Self::n_candidates_1(phase_data)
        } else {
            STAGE2_CANDIDATES.min(n_haps)
        };
        let n_steps = coded_steps.n_steps();
        let n_overlap_steps = (cfg.buffer / fpd.ibs_step).round() as usize;
        let max_backoff_steps = (MAX_BACKOFF_CM / fpd.ibs_step).round() as usize;
        let steps_per_batch = n_steps.div_ceil(n_threads).max(1);
        let n_batches = n_steps.div_ceil(steps_per_batch);
        Self {
            n_haps,
            n_targ_haps,
            n_candidates,
            n_steps,
            n_overlap_steps,
            max_backoff_steps,
            steps_per_batch,
            n_batches,
        }
    }

    fn n_candidates_1(phase_data: &PhaseData) -> usize {
        let mut n_candidates = BURNIN_CANDIDATES;
        let it = phase_data.it();
        let cfg = &phase_data.fpd().config;
        if it >= cfg.burnin {
            let n_its_rem = (cfg.burnin + cfg.iterations - it) as f64;
            let p = n_its_rem / (cfg.iterations as f64);
            n_candidates = (p * (MAX_PHASE_CANDIDATES as f64)).round() as usize;
            n_candidates = n_candidates.max(MIN_PHASE_CANDIDATES);
        }
        n_candidates.min(phase_data.fpd().n_haps)
    }

    #[inline]
    pub fn start_step(&self, batch: usize) -> usize {
        batch * self.steps_per_batch
    }

    #[inline]
    pub fn end_step(&self, batch: usize) -> usize {
        ((batch + 1) * self.steps_per_batch).min(self.n_steps)
    }

    #[inline]
    pub fn buffer_start_step(&self, start_step: usize) -> usize {
        start_step.saturating_sub(self.n_overlap_steps)
    }

    #[inline]
    pub fn buffer_end_step(&self, end_step: usize) -> usize {
        (end_step + self.n_overlap_steps).min(self.n_steps)
    }
}

/// PBWT-selected IBS haplotype partner per target haplotype and step
/// (`beagle5/phase/PbwtPhaseIbs.java`).
pub struct PbwtPhaseIbs {
    fpd: Arc<FixedPhaseData>,
    seed: i64,
    it: usize,
    all_haps: Arc<HaplotypeMatrix>,
    ibs_haps: Vec<Vec<i32>>,
}

impl PbwtPhaseIbs {
    pub fn new(phase_data: &PhaseData, coded_steps: &CodedSteps, use_bwd: bool) -> Self {
        let fpd = phase_data.est_phase().fpd_arc().clone();
        let seed = phase_data.seed();
        let it = phase_data.it();
        let all_haps = coded_steps.all_haps_arc().clone();
        let data = PbwtIbsData::new(phase_data, coded_steps);
        let batches: Vec<Vec<Vec<i32>>> = (0..data.n_batches)
            .into_par_iter()
            .map(|b| {
                if use_bwd {
                    Self::bwd_ibs_haps(&fpd, seed, coded_steps, &data, b)
                } else {
                    Self::fwd_ibs_haps(&fpd, seed, coded_steps, &data, b)
                }
            })
            .collect();
        let mut ibs_haps = Vec::with_capacity(data.n_steps);
        for b in batches {
            ibs_haps.extend(b);
        }
        Self {
            fpd,
            seed,
            it,
            all_haps,
            ibs_haps,
        }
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

        for j in (end_step..buffer_end_step).rev() {
            let cs = coded_steps.get(j);
            pbwt.bwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
        }
        for j in (start_step..end_step).rev() {
            let cs = coded_steps.get(j);
            pbwt.bwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
            ibs_haps[j - start_step] = Self::select_bwd(fpd, seed, data, j, &a, &mut d);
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

        for j in buffer_start_step..start_step {
            let cs = coded_steps.get(j);
            pbwt.fwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
        }
        for j in start_step..end_step {
            let cs = coded_steps.get(j);
            pbwt.fwd_update(&cs.hap_to_seq, cs.n_seqs, j as i32, &mut a, &mut d);
            ibs_haps.push(Self::select_fwd(fpd, seed, data, j, &a, &mut d));
        }
        ibs_haps
    }

    fn select_bwd(
        fpd: &FixedPhaseData,
        seed: i64,
        data: &PbwtIbsData,
        step: usize,
        a: &[u32],
        d: &mut [i32],
    ) -> Vec<i32> {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let n_targ_haps = data.n_targ_haps;
        let mut selected = vec![-1i32; n_targ_haps];
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 - 2;
        d[a.len()] = step_i32 - 2;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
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
                let n = v - u;
                if n > 1 {
                    let mut idx = u + (rng.next_int(n as i32) as usize);
                    for _ in 0..n {
                        if idx == v {
                            idx = u;
                        }
                        if idx != i {
                            let cand = a[idx] as usize;
                            if !ibs2.are_ibs2_range(s1, cand >> 1, m_start, m_incl_end) {
                                selected[hap] = cand as i32;
                                break;
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
        selected
    }

    fn select_fwd(
        fpd: &FixedPhaseData,
        seed: i64,
        data: &PbwtIbsData,
        step: usize,
        a: &[u32],
        d: &mut [i32],
    ) -> Vec<i32> {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let n_targ_haps = data.n_targ_haps;
        let mut selected = vec![-1i32; n_targ_haps];
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 + 2;
        d[a.len()] = step_i32 + 2;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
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
                let n = v - u;
                if n > 1 {
                    let mut idx = u + (rng.next_int(n as i32) as usize);
                    for _ in 0..n {
                        if idx == v {
                            idx = u;
                        }
                        if idx != i {
                            let cand = a[idx] as usize;
                            if !ibs2.are_ibs2_range(s1, cand >> 1, m_start, m_incl_end) {
                                selected[hap] = cand as i32;
                                break;
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
        selected
    }

    #[inline]
    pub fn fpd(&self) -> &FixedPhaseData {
        &self.fpd
    }

    #[inline]
    pub fn seed(&self) -> i64 {
        self.seed
    }

    #[inline]
    pub fn it(&self) -> usize {
        self.it
    }

    #[inline]
    pub fn all_haps(&self) -> &HaplotypeMatrix {
        &self.all_haps
    }

    #[inline]
    pub fn ibs_hap(&self, hap: usize, step: usize) -> i32 {
        self.ibs_haps[step][hap]
    }
}
