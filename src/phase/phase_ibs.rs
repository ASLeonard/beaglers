//! Coded haplotype steps and PBWT-based IBS segment discovery,
//! matching `beagle5/phase/{CodedSteps,PbwtIbsData,PbwtPhaseIbs}.java`.

use crate::phase::fixed_phase_data::FixedPhaseData;
use crate::phase::pbwt::PbwtDivUpdater;
use crate::phase::phase_data::PhaseData;
use anyhow::Result;
use crate::core::{BeagleRng, HaplotypeMatrix, Steps};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Arc;

const BURNIN_CANDIDATES: usize = 100;
const MAX_PHASE_CANDIDATES: usize = 90;
const MIN_PHASE_CANDIDATES: usize = 5;
const STAGE2_CANDIDATES: usize = 10;
const MAX_BACKOFF_CM: f32 = 0.3;
const PREFETCH_DEPTH: usize = 16;
const PREFETCH_MASK: usize = PREFETCH_DEPTH - 1;

#[derive(Clone, Copy, Default)]
struct PendingSelect {
    i: u32,
    hap: u32,
    u: u32,
    v: u32,
    idx: u32,
    s1_has_ibs2: bool,
}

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
        let all_haps = {
            let _prof = crate::core::profiler::guard_pbwt_haps();
            Arc::new(phase_data.est_phase().phased_haps_with_ref()?)
        };
        let steps = &fpd.stage1_steps;
        let coded_steps = {
            let _prof = crate::core::profiler::guard_pbwt_code();
            Self::build_coded_steps(&all_haps, steps)
        };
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
        let markers = gt.markers();
        let is_single_word_lut = |step: usize| -> Option<usize> {
            let from = markers.cum_hap_bits(steps.start(step)) as usize;
            let to = markers.cum_hap_bits(steps.end(step)) as usize;
            if from < to && (to - from) <= 12 && (from >> 6) == ((to - 1) >> 6) {
                Some(from >> 6)
            } else {
                None
            }
        };

        let mut groups: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(n_steps);
        let mut s = 0usize;
        while s < n_steps {
            if let Some(w) = is_single_word_lut(s) {
                let mut e = s + 1;
                while e < n_steps && is_single_word_lut(e) == Some(w) {
                    e += 1;
                }
                groups.push((s, e, Some(w)));
                s = e;
            } else {
                groups.push((s, s + 1, None));
                s += 1;
            }
        }

        let group_results: Vec<Vec<CodedStep>> = groups
            .into_par_iter()
            .map_init(CodeStepScratch::default, |scratch, (s0, s1, word_opt)| {
                if let Some(w) = word_opt
                    && s1 - s0 > 1
                {
                    let n_haps = gt.n_haps();
                    scratch.word_buf.resize(n_haps, 0);
                    for (h, slot) in scratch.word_buf.iter_mut().enumerate() {
                        *slot = gt.hap_bits(h).words()[w];
                    }
                    let mut out = Vec::with_capacity(s1 - s0);
                    for step in s0..s1 {
                        let from = markers.cum_hap_bits(steps.start(step)) as usize;
                        let to = markers.cum_hap_bits(steps.end(step)) as usize;
                        out.push(Self::code_lut_from_word_buf(
                            from & 63,
                            to - from,
                            scratch,
                        ));
                    }
                    out
                } else {
                    (s0..s1)
                        .map(|step| Self::code_step(gt, steps.start(step), steps.end(step), scratch))
                        .collect()
                }
            })
            .collect();

        let mut coded = Vec::with_capacity(n_steps);
        for chunk in group_results {
            coded.extend(chunk);
        }
        if crate::core::profiler::is_enabled() {
            let markers = gt.markers();
            let mut lut_steps = 0u64;
            let mut large_al_steps = 0u64;
            let mut seqs_sum = 0u64;
            for (step, cs) in coded.iter().enumerate() {
                let from = markers.cum_hap_bits(steps.start(step)) as usize;
                let to = markers.cum_hap_bits(steps.end(step)) as usize;
                let bit_len = to - from;
                if (1..=12).contains(&bit_len) {
                    lut_steps += 1;
                }
                if cs.n_seqs > 16 {
                    large_al_steps += 1;
                }
                seqs_sum += cs.n_seqs as u64;
            }
            crate::core::profiler::record_coded_steps_stats(
                coded.len() as u64,
                lut_steps,
                large_al_steps,
                seqs_sum,
            );
        }
        coded
    }

    fn code_lut_from_word_buf(
        shift: usize,
        bit_len: usize,
        scratch: &mut CodeStepScratch,
    ) -> CodedStep {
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
        let mask = table_len - 1;
        let mut hap_to_seq = Vec::with_capacity(scratch.word_buf.len());
        let mut next_id = 0u16;
        for &w in &scratch.word_buf {
            let idx = ((w >> shift) as usize) & mask;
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
        CodedStep {
            hap_to_seq: HapToSeq::U16(hap_to_seq),
            n_seqs: next_id as usize,
        }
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
    word_buf: Vec<u64>,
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

#[derive(Default)]
struct BatchProf {
    warmup_ns: u64,
    update_ns: u64,
    select_ns: u64,
    targets: u64,
    probes: u64,
    ibs2_queries: u64,
    ibs2_rejects: u64,
    ref_skips: u64,
    empty_skips: u64,
}

/// PBWT-selected IBS haplotype partner per target haplotype and step
/// (`beagle5/phase/PbwtPhaseIbs.java`).
pub struct PbwtPhaseIbs {
    fpd: Arc<FixedPhaseData>,
    seed: i64,
    it: usize,
    all_haps: Arc<HaplotypeMatrix>,
    steps_per_batch: usize,
    n_steps: usize,
    batches: Vec<Vec<i32>>,
}

impl PbwtPhaseIbs {
    pub fn new(phase_data: &PhaseData, coded_steps: &CodedSteps, use_bwd: bool) -> Self {
        let fpd = phase_data.est_phase().fpd_arc().clone();
        let seed = phase_data.seed();
        let it = phase_data.it();
        let all_haps = coded_steps.all_haps_arc().clone();
        let data = PbwtIbsData::new(phase_data, coded_steps);
        let prof = crate::core::profiler::is_enabled();
        let wall_t0 = if prof {
            Some(std::time::Instant::now())
        } else {
            None
        };
        let mut batch_profs: Vec<BatchProf> = Vec::new();
        let batches: Vec<Vec<i32>> = if prof {
            let pair: Vec<(Vec<i32>, BatchProf)> = (0..data.n_batches)
                .into_par_iter()
                .map(|b| {
                    if use_bwd {
                        Self::bwd_ibs_haps::<true>(&fpd, seed, coded_steps, &data, b)
                    } else {
                        Self::fwd_ibs_haps::<true>(&fpd, seed, coded_steps, &data, b)
                    }
                })
                .collect();
            let mut res = Vec::with_capacity(pair.len());
            batch_profs.reserve(pair.len());
            for (v, bp) in pair {
                res.push(v);
                batch_profs.push(bp);
            }
            res
        } else {
            (0..data.n_batches)
                .into_par_iter()
                .map(|b| {
                    let (v, _) = if use_bwd {
                        Self::bwd_ibs_haps::<false>(&fpd, seed, coded_steps, &data, b)
                    } else {
                        Self::fwd_ibs_haps::<false>(&fpd, seed, coded_steps, &data, b)
                    };
                    v
                })
                .collect()
        };
        if let Some(t0) = wall_t0 {
            let wall_ns = t0.elapsed().as_nanos() as u64;
            let mut warmup_ns = 0u64;
            let mut update_ns = 0u64;
            let mut select_ns = 0u64;
            let mut targets = 0u64;
            let mut probes = 0u64;
            let mut ibs2_queries = 0u64;
            let mut ibs2_rejects = 0u64;
            let mut ref_skips = 0u64;
            let mut empty_skips = 0u64;
            for bp in batch_profs {
                warmup_ns += bp.warmup_ns;
                update_ns += bp.update_ns;
                select_ns += bp.select_ns;
                targets += bp.targets;
                probes += bp.probes;
                ibs2_queries += bp.ibs2_queries;
                ibs2_rejects += bp.ibs2_rejects;
                ref_skips += bp.ref_skips;
                empty_skips += bp.empty_skips;
            }
            crate::core::profiler::record_pbwt_ibs_timings(
                wall_ns, warmup_ns, update_ns, select_ns,
            );
            crate::core::profiler::record_pbwt_select_stats(
                targets,
                probes,
                ibs2_queries,
                ibs2_rejects,
                ref_skips,
                empty_skips,
            );
        }
        Self {
            fpd,
            seed,
            it,
            all_haps,
            steps_per_batch: data.steps_per_batch.max(1),
            n_steps: data.n_steps,
            batches,
        }
    }

    fn bwd_ibs_haps<const PROF: bool>(
        fpd: &FixedPhaseData,
        seed: i64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> (Vec<i32>, BatchProf) {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_end_step = data.buffer_end_step(end_step);
        let n_local = end_step - start_step;
        let n_targ_haps = data.n_targ_haps;

        let mut ibs_haps = vec![-1i32; n_local * n_targ_haps];
        let mut bp = BatchProf::default();
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![(buffer_end_step as i32) - 1; n_haps + 1];
        let mut st = SparseExtrema::default();

        let t_warm = if PROF {
            Some(std::time::Instant::now())
        } else {
            None
        };
        for j in (end_step..buffer_end_step).rev() {
            coded_steps
                .get(j)
                .bwd_update(&mut pbwt, j as i32, &mut a, &mut d);
        }
        if let Some(t) = t_warm {
            bp.warmup_ns += t.elapsed().as_nanos() as u64;
        }
        for j in (start_step..end_step).rev() {
            let t_u = if PROF {
                Some(std::time::Instant::now())
            } else {
                None
            };
            coded_steps
                .get(j)
                .bwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            if let Some(t) = t_u {
                bp.update_ns += t.elapsed().as_nanos() as u64;
            }
            let local_off = (j - start_step) * n_targ_haps;
            let t_s = if PROF {
                Some(std::time::Instant::now())
            } else {
                None
            };
            Self::select_bwd::<PROF>(
                fpd,
                seed,
                data,
                j,
                &a,
                &mut d,
                &mut st,
                &mut ibs_haps[local_off..local_off + n_targ_haps],
                &mut bp,
            );
            if let Some(t) = t_s {
                bp.select_ns += t.elapsed().as_nanos() as u64;
            }
        }
        let tiled = Self::transpose_batch_sample_major(&ibs_haps, n_local, n_targ_haps);
        (tiled, bp)
    }

    fn transpose_batch_sample_major(
        step_major: &[i32],
        n_local: usize,
        n_targ_haps: usize,
    ) -> Vec<i32> {
        let n_pairs = n_targ_haps.div_ceil(2);
        let mut tiled = vec![-1i32; n_pairs * n_local * 2];
        const STEP_TILE: usize = 16;
        const PAIR_TILE: usize = 64;
        for s0 in (0..n_pairs).step_by(PAIR_TILE) {
            let s1 = (s0 + PAIR_TILE).min(n_pairs);
            for t0 in (0..n_local).step_by(STEP_TILE) {
                let t1 = (t0 + STEP_TILE).min(n_local);
                for s in s0..s1 {
                    let h1 = s << 1;
                    let h2 = h1 | 1;
                    let dst_base = (s * n_local + t0) * 2;
                    if h2 < n_targ_haps {
                        for dt in 0..(t1 - t0) {
                            let src_off = (t0 + dt) * n_targ_haps;
                            tiled[dst_base + dt * 2] = step_major[src_off + h1];
                            tiled[dst_base + dt * 2 + 1] = step_major[src_off + h2];
                        }
                    } else {
                        for dt in 0..(t1 - t0) {
                            let src_off = (t0 + dt) * n_targ_haps;
                            tiled[dst_base + dt * 2] = step_major[src_off + h1];
                        }
                    }
                }
            }
        }
        tiled
    }

    fn fwd_ibs_haps<const PROF: bool>(
        fpd: &FixedPhaseData,
        seed: i64,
        coded_steps: &CodedSteps,
        data: &PbwtIbsData,
        batch: usize,
    ) -> (Vec<i32>, BatchProf) {
        let start_step = data.start_step(batch);
        let end_step = data.end_step(batch);
        let buffer_start_step = data.buffer_start_step(start_step);
        let n_local = end_step - start_step;
        let n_targ_haps = data.n_targ_haps;

        let mut ibs_haps = vec![-1i32; n_local * n_targ_haps];
        let mut bp = BatchProf::default();
        let n_haps = data.n_haps;
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![buffer_start_step as i32; n_haps + 1];
        let mut st = SparseExtrema::default();

        let t_warm = if PROF {
            Some(std::time::Instant::now())
        } else {
            None
        };
        for j in buffer_start_step..start_step {
            coded_steps
                .get(j)
                .fwd_update(&mut pbwt, j as i32, &mut a, &mut d);
        }
        if let Some(t) = t_warm {
            bp.warmup_ns += t.elapsed().as_nanos() as u64;
        }
        for j in start_step..end_step {
            let t_u = if PROF {
                Some(std::time::Instant::now())
            } else {
                None
            };
            coded_steps
                .get(j)
                .fwd_update(&mut pbwt, j as i32, &mut a, &mut d);
            if let Some(t) = t_u {
                bp.update_ns += t.elapsed().as_nanos() as u64;
            }
            let local_off = (j - start_step) * n_targ_haps;
            let t_s = if PROF {
                Some(std::time::Instant::now())
            } else {
                None
            };
            Self::select_fwd::<PROF>(
                fpd,
                seed,
                data,
                j,
                &a,
                &mut d,
                &mut st,
                &mut ibs_haps[local_off..local_off + n_targ_haps],
                &mut bp,
            );
            if let Some(t) = t_s {
                bp.select_ns += t.elapsed().as_nanos() as u64;
            }
        }
        let tiled = Self::transpose_batch_sample_major(&ibs_haps, n_local, n_targ_haps);
        (tiled, bp)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn resolve_pending_select<const PROF: bool>(
        p: PendingSelect,
        a: &[u32],
        ibs2: &crate::phase::ibs2::Ibs2,
        n_targ_haps: usize,
        step: usize,
        selected: &mut [i32],
        probes: &mut u64,
        ibs2_queries: &mut u64,
        ibs2_rejects: &mut u64,
        ref_skips: &mut u64,
        empty_skips: &mut u64,
    ) {
        let i = p.i as usize;
        let hap = p.hap as usize;
        let s1 = hap >> 1;
        let u = p.u as usize;
        let v = p.v as usize;
        let mut idx = p.idx as usize;
        for _ in 0..(v - u) {
            if idx == v {
                idx = u;
            }
            if idx != i {
                if PROF {
                    *probes += 1;
                }
                let cand = a[idx] as usize;
                let cand_s = cand >> 1;
                let is_ibs2 = if cand_s == s1 {
                    true
                } else if cand >= n_targ_haps {
                    if PROF {
                        *ref_skips += 1;
                    }
                    false
                } else if !p.s1_has_ibs2 {
                    if PROF {
                        *empty_skips += 1;
                    }
                    false
                } else {
                    let rej = ibs2.are_ibs2_step(s1, cand_s, step);
                    if PROF {
                        *ibs2_queries += 1;
                        if rej {
                            *ibs2_rejects += 1;
                        }
                    }
                    rej
                };
                if !is_ibs2 {
                    selected[hap] = cand as i32;
                    break;
                }
            }
            idx += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_bwd<const PROF: bool>(
        fpd: &FixedPhaseData,
        seed: i64,
        data: &PbwtIbsData,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        st: &mut SparseExtrema,
        selected: &mut [i32],
        bp: &mut BatchProf,
    ) {
        let mut rng = BeagleRng::new(seed.wrapping_add(step as i64), fpd.config.use_java_rng());
        let n_targ_haps = data.n_targ_haps;
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 - 2;
        d[a.len()] = step_i32 - 2;
        let k_max = data.n_candidates.saturating_sub(1);
        if k_max > 12 && k_max < 128 {
            st.build::<false>(d, k_max);
        }

        let mut targets = 0u64;
        let mut probes = 0u64;
        let mut ibs2_queries = 0u64;
        let mut ibs2_rejects = 0u64;
        let mut ref_skips = 0u64;
        let mut empty_skips = 0u64;
        let mut ring = [PendingSelect::default(); PREFETCH_DEPTH];
        let mut head = 0usize;
        let mut tail = 0usize;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
                let s1_has_ibs2 = ibs2.has_segments(s1);
                let (u, v) = expand_window_bwd(i, a.len(), data.n_candidates, step_i32, d, st);
                let n = v - u;
                if n > 1 {
                    if PROF {
                        targets += 1;
                    }
                    let first_idx = u + (rng.next_int(n as i32) as usize);
                    let p_idx = if first_idx == i {
                        if i + 1 == v { u } else { i + 1 }
                    } else {
                        first_idx
                    };
                    if s1_has_ibs2 {
                        let p_cand = a[p_idx] as usize;
                        if p_cand < n_targ_haps && (p_cand >> 1) != s1 {
                            ibs2.prefetch_pair(s1, p_cand >> 1);
                        }
                    }
                    if head - tail == PREFETCH_DEPTH {
                        let p = ring[tail & PREFETCH_MASK];
                        tail += 1;
                        Self::resolve_pending_select::<PROF>(
                            p,
                            a,
                            ibs2,
                            n_targ_haps,
                            step,
                            selected,
                            &mut probes,
                            &mut ibs2_queries,
                            &mut ibs2_rejects,
                            &mut ref_skips,
                            &mut empty_skips,
                        );
                    }
                    ring[head & PREFETCH_MASK] = PendingSelect {
                        i: i as u32,
                        hap: hap as u32,
                        u: u as u32,
                        v: v as u32,
                        idx: first_idx as u32,
                        s1_has_ibs2,
                    };
                    head += 1;
                }
            }
        }
        while tail < head {
            let p = ring[tail & PREFETCH_MASK];
            tail += 1;
            Self::resolve_pending_select::<PROF>(
                p,
                a,
                ibs2,
                n_targ_haps,
                step,
                selected,
                &mut probes,
                &mut ibs2_queries,
                &mut ibs2_rejects,
                &mut ref_skips,
                &mut empty_skips,
            );
        }
        if PROF {
            bp.targets += targets;
            bp.probes += probes;
            bp.ibs2_queries += ibs2_queries;
            bp.ibs2_rejects += ibs2_rejects;
            bp.ref_skips += ref_skips;
            bp.empty_skips += empty_skips;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn select_fwd<const PROF: bool>(
        fpd: &FixedPhaseData,
        seed: i64,
        data: &PbwtIbsData,
        step: usize,
        a: &[u32],
        d: &mut [i32],
        st: &mut SparseExtrema,
        selected: &mut [i32],
        bp: &mut BatchProf,
    ) {
        let mut rng = BeagleRng::new(seed.wrapping_add(step as i64), fpd.config.use_java_rng());
        let n_targ_haps = data.n_targ_haps;
        let ibs2 = &fpd.stage1_ibs2;
        let step_i32 = step as i32;
        d[0] = step_i32 + 2;
        d[a.len()] = step_i32 + 2;
        let k_max = data.n_candidates.saturating_sub(1);
        if k_max > 12 && k_max < 128 {
            st.build::<true>(d, k_max);
        }

        let mut targets = 0u64;
        let mut probes = 0u64;
        let mut ibs2_queries = 0u64;
        let mut ibs2_rejects = 0u64;
        let mut ref_skips = 0u64;
        let mut empty_skips = 0u64;
        let mut ring = [PendingSelect::default(); PREFETCH_DEPTH];
        let mut head = 0usize;
        let mut tail = 0usize;

        for i in 0..a.len() {
            let hap = a[i] as usize;
            if hap < n_targ_haps {
                let s1 = hap >> 1;
                let s1_has_ibs2 = ibs2.has_segments(s1);
                let (u, v) = expand_window_fwd(i, a.len(), data.n_candidates, step_i32, d, st);
                let n = v - u;
                if n > 1 {
                    if PROF {
                        targets += 1;
                    }
                    let first_idx = u + (rng.next_int(n as i32) as usize);
                    let p_idx = if first_idx == i {
                        if i + 1 == v { u } else { i + 1 }
                    } else {
                        first_idx
                    };
                    if s1_has_ibs2 {
                        let p_cand = a[p_idx] as usize;
                        if p_cand < n_targ_haps && (p_cand >> 1) != s1 {
                            ibs2.prefetch_pair(s1, p_cand >> 1);
                        }
                    }
                    if head - tail == PREFETCH_DEPTH {
                        let p = ring[tail & PREFETCH_MASK];
                        tail += 1;
                        Self::resolve_pending_select::<PROF>(
                            p,
                            a,
                            ibs2,
                            n_targ_haps,
                            step,
                            selected,
                            &mut probes,
                            &mut ibs2_queries,
                            &mut ibs2_rejects,
                            &mut ref_skips,
                            &mut empty_skips,
                        );
                    }
                    ring[head & PREFETCH_MASK] = PendingSelect {
                        i: i as u32,
                        hap: hap as u32,
                        u: u as u32,
                        v: v as u32,
                        idx: first_idx as u32,
                        s1_has_ibs2,
                    };
                    head += 1;
                }
            }
        }
        while tail < head {
            let p = ring[tail & PREFETCH_MASK];
            tail += 1;
            Self::resolve_pending_select::<PROF>(
                p,
                a,
                ibs2,
                n_targ_haps,
                step,
                selected,
                &mut probes,
                &mut ibs2_queries,
                &mut ibs2_rejects,
                &mut ref_skips,
                &mut empty_skips,
            );
        }
        if PROF {
            bp.targets += targets;
            bp.probes += probes;
            bp.ibs2_queries += ibs2_queries;
            bp.ibs2_rejects += ibs2_rejects;
            bp.ref_skips += ref_skips;
            bp.empty_skips += empty_skips;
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
    pub fn n_batches(&self) -> usize {
        self.batches.len()
    }

    #[inline]
    pub fn batch_start_step(&self, batch: usize) -> usize {
        batch * self.steps_per_batch
    }

    #[inline]
    pub fn sample_batch_pairs(&self, batch: usize, sample: usize) -> &[i32] {
        let start = batch * self.steps_per_batch;
        let end = (start + self.steps_per_batch).min(self.n_steps);
        let n_local = end - start;
        let off = sample * n_local * 2;
        &self.batches[batch][off..off + n_local * 2]
    }

    #[inline]
    pub fn ibs_hap(&self, hap: usize, step: usize) -> i32 {
        let b = step / self.steps_per_batch;
        let start = b * self.steps_per_batch;
        let end = (start + self.steps_per_batch).min(self.n_steps);
        let n_local = end - start;
        let local_step = step - start;
        let s = hap >> 1;
        self.batches[b][(s * n_local + local_step) * 2 + (hap & 1)]
    }
}

/// Reusable 6-level sparse table (spans 2..=64) over PBWT divergence `d[0..=n_haps]`.
#[derive(Default)]
struct SparseExtrema {
    stride: usize,
    levels: Vec<i32>,
}

impl SparseExtrema {
    fn build<const IS_MAX: bool>(&mut self, d: &[i32], k_max: usize) {
        let n = d.len();
        self.stride = n;
        let mut needed_levels = 0usize;
        while needed_levels < 6 && (2usize << needed_levels) <= k_max && (2usize << needed_levels) <= n
        {
            needed_levels += 1;
        }
        if needed_levels == 0 {
            return;
        }
        self.levels.resize(needed_levels * n, 0);

        // Level 0: span = 2 directly from `d`
        {
            let dst = &mut self.levels[..n - 1];
            for (out, (&a, &b)) in dst.iter_mut().zip(d.iter().zip(&d[1..])) {
                *out = if IS_MAX { a.max(b) } else { a.min(b) };
            }
        }

        // Levels 1..needed_levels: span = 2 << lvl_idx
        for lvl_idx in 1..needed_levels {
            let half = 1usize << lvl_idx;
            let span = half << 1;
            let len = n + 1 - span;
            let (prev_all, cur_all) = self.levels.split_at_mut(lvl_idx * n);
            let prev = &prev_all[(lvl_idx - 1) * n..];
            let dst = &mut cur_all[..len];
            for ((out, &a), &b) in dst.iter_mut().zip(&prev[..len]).zip(&prev[half..half + len]) {
                *out = if IS_MAX { a.max(b) } else { a.min(b) };
            }
        }
    }

    #[inline(always)]
    fn query<const IS_MAX: bool>(&self, d: &[i32], l: usize, r: usize) -> i32 {
        debug_assert!(l <= r && r < self.stride);
        let len = r - l + 1;
        if len == 1 {
            return d[l];
        }
        let lg = (usize::BITS - 1 - len.leading_zeros()) as usize;
        let row = &self.levels[(lg - 1) * self.stride..];
        let a = row[l];
        let b = row[r + 1 - (1 << lg)];
        if IS_MAX { a.max(b) } else { a.min(b) }
    }
}

#[inline]
fn expand_window_fwd(
    i: usize,
    n_haps: usize,
    n_candidates: usize,
    step_i32: i32,
    d: &[i32],
    st: &SparseExtrema,
) -> (usize, usize) {
    let k_max = n_candidates.saturating_sub(1);
    if k_max == 0 {
        return (i, i + 1);
    }
    if k_max <= 12 {
        let mut u = i;
        let mut v = i + 1;
        let mut u_ns = d[u];
        let mut v_ns = d[v];
        for _ in 0..k_max {
            if u_ns > step_i32 && v_ns > step_i32 {
                break;
            }
            let go_right = v_ns <= u_ns;
            v += usize::from(go_right);
            u -= usize::from(!go_right);
            v_ns = if go_right { d[v].max(v_ns) } else { v_ns };
            u_ns = if go_right { u_ns } else { d[u].max(u_ns) };
        }
        return (u, v);
    }
    if k_max >= 128 {
        let mut u = i;
        let mut v = i + 1;
        let mut u_ns = d[u];
        let mut v_ns = d[v];
        while (v - u) < n_candidates && (u_ns <= step_i32 || v_ns <= step_i32) {
            if v_ns <= u_ns {
                v += 1;
                v_ns = d[v].max(v_ns);
            } else {
                u -= 1;
                u_ns = d[u].max(u_ns);
            }
        }
        return (u, v);
    }

    let max_l = k_max.min(i);
    let n_l = if max_l == 0 || d[i] > step_i32 {
        0
    } else if st.query::<true>(d, i + 1 - max_l, i) <= step_i32 {
        max_l
    } else {
        let mut lo = 1usize;
        let mut hi = max_l - 1;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let ok = st.query::<true>(d, i + 1 - mid, i) <= step_i32;
            lo = if ok { mid } else { lo };
            hi = if ok { hi } else { mid - 1 };
        }
        lo
    };

    let max_r = k_max.min(n_haps - 1 - i);
    let n_r = if max_r == 0 || d[i + 1] > step_i32 {
        0
    } else if st.query::<true>(d, i + 1, i + max_r) <= step_i32 {
        max_r
    } else {
        let mut lo = 1usize;
        let mut hi = max_r - 1;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let ok = st.query::<true>(d, i + 1, i + mid) <= step_i32;
            lo = if ok { mid } else { lo };
            hi = if ok { hi } else { mid - 1 };
        }
        lo
    };

    if n_l + n_r <= k_max {
        (i - n_l, i + 1 + n_r)
    } else {
        let mut lo = k_max - n_r;
        let mut hi = n_l;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let left_val = st.query::<true>(d, i + 1 - mid, i);
            let right_val = st.query::<true>(d, i + 1, i + (k_max - mid + 1));
            let left_wins = left_val < right_val;
            lo = if left_wins { mid } else { lo };
            hi = if left_wins { hi } else { mid - 1 };
        }
        (i - lo, i + 1 + (k_max - lo))
    }
}

#[inline]
fn expand_window_bwd(
    i: usize,
    n_haps: usize,
    n_candidates: usize,
    step_i32: i32,
    d: &[i32],
    st: &SparseExtrema,
) -> (usize, usize) {
    let k_max = n_candidates.saturating_sub(1);
    if k_max == 0 {
        return (i, i + 1);
    }
    if k_max <= 12 {
        let mut u = i;
        let mut v = i + 1;
        let mut u_ne = d[u];
        let mut v_ne = d[v];
        for _ in 0..k_max {
            if u_ne < step_i32 && v_ne < step_i32 {
                break;
            }
            let go_right = u_ne <= v_ne;
            v += usize::from(go_right);
            u -= usize::from(!go_right);
            v_ne = if go_right { d[v].min(v_ne) } else { v_ne };
            u_ne = if go_right { u_ne } else { d[u].min(u_ne) };
        }
        return (u, v);
    }
    if k_max >= 128 {
        let mut u = i;
        let mut v = i + 1;
        let mut u_ne = d[u];
        let mut v_ne = d[v];
        while (v - u) < n_candidates && (step_i32 <= u_ne || step_i32 <= v_ne) {
            if u_ne <= v_ne {
                v += 1;
                v_ne = d[v].min(v_ne);
            } else {
                u -= 1;
                u_ne = d[u].min(u_ne);
            }
        }
        return (u, v);
    }

    let max_l = k_max.min(i);
    let n_l = if max_l == 0 || d[i] < step_i32 {
        0
    } else if st.query::<false>(d, i + 1 - max_l, i) >= step_i32 {
        max_l
    } else {
        let mut lo = 1usize;
        let mut hi = max_l - 1;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let ok = st.query::<false>(d, i + 1 - mid, i) >= step_i32;
            lo = if ok { mid } else { lo };
            hi = if ok { hi } else { mid - 1 };
        }
        lo
    };

    let max_r = k_max.min(n_haps - 1 - i);
    let n_r = if max_r == 0 || d[i + 1] < step_i32 {
        0
    } else if st.query::<false>(d, i + 1, i + max_r) >= step_i32 {
        max_r
    } else {
        let mut lo = 1usize;
        let mut hi = max_r - 1;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let ok = st.query::<false>(d, i + 1, i + mid) >= step_i32;
            lo = if ok { mid } else { lo };
            hi = if ok { hi } else { mid - 1 };
        }
        lo
    };

    if n_l + n_r <= k_max {
        (i - n_l, i + 1 + n_r)
    } else {
        let mut lo = k_max - n_r;
        let mut hi = n_l;
        while lo < hi {
            let mid = (lo + hi + 1) >> 1;
            let left_val = st.query::<false>(d, i + 1 - mid, i);
            let right_val = st.query::<false>(d, i + 1, i + (k_max - mid + 1));
            let left_wins = left_val > right_val;
            lo = if left_wins { mid } else { lo };
            hi = if left_wins { hi } else { mid - 1 };
        }
        (i - lo, i + 1 + (k_max - lo))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::JavaRng;

    fn ref_expand_fwd(i: usize, n_candidates: usize, step_i32: i32, d: &[i32]) -> (usize, usize) {
        let mut u = i;
        let mut v = i + 1;
        let mut u_next_start = d[u];
        let mut v_next_start = d[v];
        while (v - u) < n_candidates && (u_next_start <= step_i32 || v_next_start <= step_i32) {
            if v_next_start <= u_next_start {
                v += 1;
                v_next_start = d[v].max(v_next_start);
            } else {
                u -= 1;
                u_next_start = d[u].max(u_next_start);
            }
        }
        (u, v)
    }

    fn ref_expand_bwd(i: usize, n_candidates: usize, step_i32: i32, d: &[i32]) -> (usize, usize) {
        let mut u = i;
        let mut v = i + 1;
        let mut u_next_end = d[u];
        let mut v_next_end = d[v];
        while (v - u) < n_candidates && (step_i32 <= u_next_end || step_i32 <= v_next_end) {
            if u_next_end <= v_next_end {
                v += 1;
                v_next_end = d[v].min(v_next_end);
            } else {
                u -= 1;
                u_next_end = d[u].min(u_next_end);
            }
        }
        (u, v)
    }

    #[test]
    fn expand_window_matches_reference_exhaustively() {
        let mut rng = JavaRng::new(1234567);
        let mut st_fwd = SparseExtrema::default();
        let mut st_bwd = SparseExtrema::default();

        for &n_haps in &[2usize, 5, 32, 128, 300] {
            for &n_candidates in &[1usize, 2, 5, 12, 13, 14, 32, 64, 90, 100] {
                let step = 50i32;
                let mut d_fwd = vec![0i32; n_haps + 1];
                let mut d_bwd = vec![0i32; n_haps + 1];
                for mode in 0..4 {
                    for x in 1..n_haps {
                        match mode {
                            0 => {
                                d_fwd[x] = step - (rng.next_int(15) - 2);
                                d_bwd[x] = step + (rng.next_int(15) - 2);
                            }
                            1 => {
                                d_fwd[x] = step;
                                d_bwd[x] = step;
                            }
                            2 => {
                                d_fwd[x] = step + 10;
                                d_bwd[x] = step - 10;
                            }
                            _ => {
                                d_fwd[x] = if x % 7 == 0 { step + 5 } else { step - (x as i32 % 5) };
                                d_bwd[x] = if x % 7 == 0 { step - 5 } else { step + (x as i32 % 5) };
                            }
                        }
                    }
                    d_fwd[0] = step + 2;
                    d_fwd[n_haps] = step + 2;
                    d_bwd[0] = step - 2;
                    d_bwd[n_haps] = step - 2;
                    let k_max = n_candidates.saturating_sub(1);
                    if k_max > 12 && k_max < 128 {
                        st_fwd.build::<true>(&d_fwd, k_max);
                        st_bwd.build::<false>(&d_bwd, k_max);
                    }
                    for i in 0..n_haps {
                        assert_eq!(
                            expand_window_fwd(i, n_haps, n_candidates, step, &d_fwd, &st_fwd),
                            ref_expand_fwd(i, n_candidates, step, &d_fwd),
                            "fwd n_haps={n_haps} C={n_candidates} mode={mode} i={i}"
                        );
                        assert_eq!(
                            expand_window_bwd(i, n_haps, n_candidates, step, &d_bwd, &st_bwd),
                            ref_expand_bwd(i, n_candidates, step, &d_bwd),
                            "bwd n_haps={n_haps} C={n_candidates} mode={mode} i={i}"
                        );
                    }
                }
            }
        }
    }
}
