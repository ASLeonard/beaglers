//! Coded haplotype steps and PBWT-based IBS segment discovery,
//! matching `beagle5/phase/{CodedSteps,PbwtIbsData,PbwtPhaseIbs}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::pbwt::PbwtDivUpdater;
use crate::phase::phase_data::PhaseData;
use anyhow::Result;
use crate::core::{HaplotypeMatrix, JavaRng, Steps};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Arc;

const BURNIN_CANDIDATES: usize = 100;
const MAX_PHASE_CANDIDATES: usize = 90;
const MIN_PHASE_CANDIDATES: usize = 5;
const STAGE2_CANDIDATES: usize = 10;
const MAX_BACKOFF_CM: f32 = 0.3;

/// Compact sequence index buffer for a coded step (`u16` when `n_seqs <= 65_536`).
#[derive(Debug, Clone)]
pub enum HapToSeq {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

/// Map from haplotype index to unique sequence index for a single step.
#[derive(Debug, Clone)]
pub struct CodedStep {
    pub hap_to_seq: HapToSeq,
    pub n_seqs: usize,
}

impl CodedStep {
    #[inline]
    pub(crate) fn fwd_update(
        &self,
        pbwt: &mut PbwtDivUpdater,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        match &self.hap_to_seq {
            HapToSeq::U16(seq) => pbwt.fwd_update_u16(seq, self.n_seqs, marker, prefix, div),
            HapToSeq::U32(seq) => pbwt.fwd_update(seq, self.n_seqs, marker, prefix, div),
        }
    }

    #[inline]
    pub(crate) fn bwd_update(
        &self,
        pbwt: &mut PbwtDivUpdater,
        marker: i32,
        prefix: &mut [u32],
        div: &mut [i32],
    ) {
        match &self.hap_to_seq {
            HapToSeq::U16(seq) => pbwt.bwd_update_u16(seq, self.n_seqs, marker, prefix, div),
            HapToSeq::U32(seq) => pbwt.bwd_update(seq, self.n_seqs, marker, prefix, div),
        }
    }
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
        let all_haps = Arc::new(phase_data.est_phase().phased_haps_with_ref()?);
        let steps = &fpd.stage1_steps;
        let coded_steps = Self::build_coded_steps(&all_haps, steps);
        Ok(Self {
            all_haps,
            coded_steps,
        })
    }

    fn build_coded_steps(gt: &HaplotypeMatrix, steps: &Steps) -> Vec<CodedStep> {
        let n_steps = steps.len();
        if n_steps == 0 {
            return Vec::new();
        }
        (0..n_steps)
            .into_par_iter()
            .map_init(
                CodeStepScratch::default,
                |scratch, step| Self::code_step(gt, steps.start(step), steps.end(step), scratch),
            )
            .collect()
    }

    fn code_step(
        gt: &HaplotypeMatrix,
        m_start: usize,
        m_end: usize,
        scratch: &mut CodeStepScratch,
    ) -> CodedStep {
        let n_haps = gt.n_haps();
        let markers = gt.markers();
        let from = markers.cum_hap_bits(m_start) as usize;
        let to = markers.cum_hap_bits(m_end) as usize;
        if from == to {
            return CodedStep {
                hap_to_seq: HapToSeq::U16(vec![0u16; n_haps]),
                n_seqs: 1,
            };
        }

        let bit_len = to - from;
        if bit_len <= 12 {
            let table_len = 1usize << bit_len;
            if scratch.lut_gen.len() < table_len {
                scratch.lut_gen.resize(4096, 0);
                scratch.lut_val.resize(4096, 0);
            }
            scratch.cur_gen = scratch.cur_gen.wrapping_add(1);
            if scratch.cur_gen == 0 {
                scratch.lut_gen.fill(0);
                scratch.cur_gen = 1;
            }
            let cur_gen = scratch.cur_gen;
            let word = from >> 6;
            let shift = from & 63;
            let mask = table_len - 1;

            let mut hap_to_seq = Vec::with_capacity(n_haps);
            let mut next_id = 0u16;
            if shift + bit_len <= 64 {
                for h in 0..n_haps {
                    let idx = ((gt.hap_bits(h).words()[word] >> shift) as usize) & mask;
                    let seq = if scratch.lut_gen[idx] == cur_gen {
                        scratch.lut_val[idx]
                    } else {
                        scratch.lut_gen[idx] = cur_gen;
                        let id = next_id;
                        next_id += 1;
                        scratch.lut_val[idx] = id;
                        id
                    };
                    hap_to_seq.push(seq);
                }
            } else {
                let rshift = shift;
                let lshift = 64 - shift;
                for h in 0..n_haps {
                    let words = gt.hap_bits(h).words();
                    let raw = (words[word] >> rshift) | (words[word + 1] << lshift);
                    let idx = (raw as usize) & mask;
                    let seq = if scratch.lut_gen[idx] == cur_gen {
                        scratch.lut_val[idx]
                    } else {
                        scratch.lut_gen[idx] = cur_gen;
                        let id = next_id;
                        next_id += 1;
                        scratch.lut_val[idx] = id;
                        id
                    };
                    hap_to_seq.push(seq);
                }
            }
            return CodedStep {
                hap_to_seq: HapToSeq::U16(hap_to_seq),
                n_seqs: next_id as usize,
            };
        }

        let start_word = from >> 6;
        let end_word = (to - 1) >> 6;
        let start_mask = u64::MAX << (from & 63);
        let rem = to & 63;
        let end_mask = if rem == 0 {
            u64::MAX
        } else {
            u64::MAX >> (64 - rem)
        };

        let mut hap_to_seq = Vec::with_capacity(n_haps);
        let n_seqs = if start_word == end_word {
            let mask = start_mask & end_mask;
            scratch.map_u64.clear();
            let mut next_id = 0u32;
            for h in 0..n_haps {
                let key = gt.hap_bits(h).words()[start_word] & mask;
                let id = match scratch.map_u64.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let id = next_id;
                        next_id += 1;
                        *e.insert(id)
                    }
                };
                hap_to_seq.push(id);
            }
            next_id as usize
        } else if end_word == start_word + 1 {
            scratch.map_u128.clear();
            let mut next_id = 0u32;
            for h in 0..n_haps {
                let words = gt.hap_bits(h).words();
                let w0 = words[start_word] & start_mask;
                let w1 = words[end_word] & end_mask;
                let key = (w0 as u128) | ((w1 as u128) << 64);
                let id = match scratch.map_u128.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let id = next_id;
                        next_id += 1;
                        *e.insert(id)
                    }
                };
                hap_to_seq.push(id);
            }
            next_id as usize
        } else {
            const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
            scratch.map_poly.clear();
            scratch.rep_hap.clear();
            scratch.next_same.clear();
            for h in 0..n_haps {
                let words = gt.hap_bits(h).words();
                let mut key = (words[start_word] & start_mask).wrapping_mul(MUL);
                for &w in &words[start_word + 1..end_word] {
                    key = key.wrapping_mul(MUL).wrapping_add(w);
                }
                key = key.wrapping_mul(MUL).wrapping_add(words[end_word] & end_mask);

                let seq_id = if let Some(&head_seq) = scratch.map_poly.get(&key) {
                    let mut cur = head_seq;
                    let mut found = None;
                    while cur != usize::MAX {
                        let rep_words = gt.hap_bits(scratch.rep_hap[cur]).words();
                        if ((words[start_word] ^ rep_words[start_word]) & start_mask) == 0
                            && words[start_word + 1..end_word]
                                == rep_words[start_word + 1..end_word]
                            && ((words[end_word] ^ rep_words[end_word]) & end_mask) == 0
                        {
                            found = Some(cur);
                            break;
                        }
                        cur = scratch.next_same[cur];
                    }
                    if let Some(id) = found {
                        id
                    } else {
                        let id = scratch.rep_hap.len();
                        scratch.rep_hap.push(h);
                        scratch.next_same.push(head_seq);
                        scratch.map_poly.insert(key, id);
                        id
                    }
                } else {
                    let id = scratch.rep_hap.len();
                    scratch.rep_hap.push(h);
                    scratch.next_same.push(usize::MAX);
                    scratch.map_poly.insert(key, id);
                    id
                };
                hap_to_seq.push(seq_id as u32);
            }
            scratch.rep_hap.len()
        };

        let compact = if n_seqs <= (u16::MAX as usize) + 1 {
            HapToSeq::U16(hap_to_seq.into_iter().map(|v| v as u16).collect())
        } else {
            HapToSeq::U32(hap_to_seq)
        };
        CodedStep {
            hap_to_seq: compact,
            n_seqs,
        }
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

#[derive(Default)]
struct CodeStepScratch {
    map_u64: FxHashMap<u64, u32>,
    map_u128: FxHashMap<u128, u32>,
    map_poly: FxHashMap<u64, usize>,
    rep_hap: Vec<usize>,
    next_same: Vec<usize>,
    lut_gen: Vec<u32>,
    lut_val: Vec<u16>,
    cur_gen: u32,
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
    steps_per_batch: usize,
    n_targ_haps: usize,
    batches: Vec<Vec<i32>>,
}

impl PbwtPhaseIbs {
    pub fn new(phase_data: &PhaseData, coded_steps: &CodedSteps, use_bwd: bool) -> Self {
        let fpd = phase_data.est_phase().fpd_arc().clone();
        let seed = phase_data.seed();
        let it = phase_data.it();
        let all_haps = coded_steps.all_haps_arc().clone();
        let data = PbwtIbsData::new(phase_data, coded_steps);
        let batches: Vec<Vec<i32>> = (0..data.n_batches)
            .into_par_iter()
            .map(|b| {
                if use_bwd {
                    Self::bwd_ibs_haps(&fpd, seed, coded_steps, &data, b)
                } else {
                    Self::fwd_ibs_haps(&fpd, seed, coded_steps, &data, b)
                }
            })
            .collect();
        Self {
            fpd,
            seed,
            it,
            all_haps,
            steps_per_batch: data.steps_per_batch.max(1),
            n_targ_haps: data.n_targ_haps,
            batches,
        }
    }

    fn bwd_ibs_haps(
        fpd: &FixedPhaseData,
        seed: i64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> Vec<i32> {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_end_step = data.buffer_end_step(end_step);
        let n_local = end_step - start_step;
        let n_targ_haps = data.n_targ_haps;

        let mut ibs_haps = vec![-1i32; n_local * n_targ_haps];
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![(buffer_end_step as i32) - 1; n_haps + 1];

        for j in (end_step..buffer_end_step).rev() {
            coded_steps
                .get(j)
                .bwd_update(&mut pbwt, j as i32, &mut a, &mut d);
        }
        for j in (start_step..end_step).rev() {
            coded_steps
                .get(j)
                .bwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            let local_off = (j - start_step) * n_targ_haps;
            Self::select_bwd(
                fpd,
                seed,
                data,
                j,
                &a,
                &mut d,
                &mut ibs_haps[local_off..local_off + n_targ_haps],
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
    ) -> Vec<i32> {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_start_step = data.buffer_start_step(start_step);
        let n_local = end_step - start_step;
        let n_targ_haps = data.n_targ_haps;

        let mut ibs_haps = vec![-1i32; n_local * n_targ_haps];
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![buffer_start_step as i32; n_haps + 1];

        for j in buffer_start_step..start_step {
            coded_steps
                .get(j)
                .fwd_update(&mut pbwt, j as i32, &mut a, &mut d);
        }
        for j in start_step..end_step {
            coded_steps
                .get(j)
                .fwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            let local_off = (j - start_step) * n_targ_haps;
            Self::select_fwd(
                fpd,
                seed,
                data,
                j,
                &a,
                &mut d,
                &mut ibs_haps[local_off..local_off + n_targ_haps],
            );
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
        selected: &mut [i32],
    ) {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let n_targ_haps = data.n_targ_haps;
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 - 2;
        d[a.len()] = step_i32 - 2;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
                let s1_has_ibs2 = ibs2.has_segments(s1);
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
                            let cand_s = cand >> 1;
                            let is_ibs2 = if cand_s == s1 {
                                true
                            } else if cand >= n_targ_haps || !s1_has_ibs2 {
                                false
                            } else {
                                ibs2.are_ibs2_range(s1, cand_s, m_start, m_incl_end)
                            };
                            if !is_ibs2 {
                                selected[hap] = cand as i32;
                                break;
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
    }

    fn select_fwd(
        fpd: &FixedPhaseData,
        seed: i64,
        data: &PbwtIbsData,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        selected: &mut [i32],
    ) {
        let mut rng = JavaRng::new(seed.wrapping_add(step as i64));
        let steps = &fpd.stage1_steps;
        let m_start = steps.start(step);
        let m_incl_end = steps.end(step) - 1;
        let n_targ_haps = data.n_targ_haps;
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 + 2;
        d[a.len()] = step_i32 + 2;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
                let s1_has_ibs2 = ibs2.has_segments(s1);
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
                            let cand_s = cand >> 1;
                            let is_ibs2 = if cand_s == s1 {
                                true
                            } else if cand >= n_targ_haps || !s1_has_ibs2 {
                                false
                            } else {
                                ibs2.are_ibs2_range(s1, cand_s, m_start, m_incl_end)
                            };
                            if !is_ibs2 {
                                selected[hap] = cand as i32;
                                break;
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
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
        let b = step / self.steps_per_batch;
        let local_step = step - b * self.steps_per_batch;
        self.batches[b][local_step * self.n_targ_haps + hap]
    }
}
