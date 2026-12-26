//! EM parameter estimation (`HmmParamData`, `ParamEstimates`) and `PhaseLS` driver,
//! matching `beagle5/phase/{HmmParamData,ParamEstimates,PhaseLS}.java`.

use crate::phase::hmm;
use crate::phase::phase_baum2::PhaseBaum2;
use crate::phase::phase_data::PhaseData;
use crate::phase::phase_ibs::{CodedSteps, PbwtPhaseIbs};
use crate::phase::phase_states::BasicPhaseStates;
use crate::phase::stage2::{LowFreqPhaseIbs, Stage2Baum, Stage2Haps};
use anyhow::Result;
use crate::core::{profiler, shuffle_prefix};
use rayon::prelude::*;

/// Accumulator for EM estimates of `p_mismatch` and `recomb_intensity`
/// (`beagle5/phase/ParamEstimates.java`).
#[derive(Debug, Default)]
pub struct ParamEstimates {
    switch_data: Vec<(f64, f64)>,
    mismatch_data: Vec<(usize, f64)>,
}

impl ParamEstimates {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_mismatch_data(&mut self, marker_cnt: usize, p_mismatch_sum: f64) {
        if marker_cnt > 0 && p_mismatch_sum > 0.0 && p_mismatch_sum.is_finite() {
            self.mismatch_data.push((marker_cnt, p_mismatch_sum));
        }
    }

    pub fn add_switch_data(&mut self, gen_distances: f64, switch_probs: f64) {
        if gen_distances > 0.0
            && switch_probs > 0.0
            && gen_distances.is_finite()
            && switch_probs.is_finite()
        {
            self.switch_data.push((gen_distances, switch_probs));
        }
    }

    pub fn merge(&mut self, mut other: Self) {
        self.switch_data.append(&mut other.switch_data);
        self.mismatch_data.append(&mut other.mismatch_data);
    }

    pub fn p_mismatch(&self) -> Option<f32> {
        let mut data = self.mismatch_data.clone();
        data.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let mut sum_markers = 0u64;
        let mut sum_p_mismatch = 0.0f64;
        for (cnt, p_sum) in data {
            sum_markers += cnt as u64;
            sum_p_mismatch += p_sum;
        }
        if sum_markers == 0 {
            None
        } else {
            Some((sum_p_mismatch / (sum_markers as f64)) as f32)
        }
    }

    pub fn recomb_intensity(&self) -> Option<f32> {
        let mut data = self.switch_data.clone();
        data.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut sum_switches = 0.0f64;
        let mut sum_distances = 0.0f64;
        for (dist, sw) in data {
            sum_switches += sw;
            sum_distances += dist;
        }
        if sum_distances == 0.0 {
            None
        } else {
            Some((sum_switches / sum_distances) as f32)
        }
    }
}

/// Per-thread EM statistics generator for a haploid Li & Stephens HMM
/// (`beagle5/phase/HmmParamData.java`).
pub struct HmmParamData<'a> {
    fpd: &'a crate::phase::fixed_phase_data::FixedPhaseData,
    use_avx512: bool,
    n_markers: usize,
    max_states: usize,
    plane_stride: usize,
    gen_dist: &'a [f32],
    p_recomb: &'a [f32],
    al_match_1_bits: Vec<u64>,
    al_match_2_bits: Vec<u64>,
    states: BasicPhaseStates<'a>,
    fwd: Vec<f32>,
    bwd: Vec<f32>,
    saved_bwd: Vec<f32>,
    em_probs: [f32; 2],

    mismatch_cnt: usize,
    sum_mismatch_prob: f64,
    sum_gen_dist: f64,
    sum_switch_prob: f64,
}

impl<'a> HmmParamData<'a> {
    pub fn new(phase_ibs: &'a PbwtPhaseIbs, p_recomb: &'a [f32], p_mismatch: f32) -> Self {
        let fpd = phase_ibs.fpd();
        let max_states = fpd.config.phase_states;
        let plane_stride = max_states.div_ceil(64);
        let n_markers = fpd.stage1_targ_gt.n_markers();
        let gen_dist = fpd.stage1_map.gen_dist();
        let states = BasicPhaseStates::new(phase_ibs, max_states);

        Self {
            fpd,
            use_avx512: hmm::has_avx512(),
            n_markers,
            max_states,
            plane_stride,
            gen_dist,
            p_recomb,
            al_match_1_bits: vec![0u64; n_markers * plane_stride],
            al_match_2_bits: vec![0u64; n_markers * plane_stride],
            states,
            fwd: vec![0.0f32; max_states],
            bwd: vec![0.0f32; max_states],
            saved_bwd: vec![0.0f32; n_markers * max_states],
            em_probs: [1.0f32 - p_mismatch, p_mismatch],
            mismatch_cnt: 0,
            sum_mismatch_prob: 0.0,
            sum_gen_dist: 0.0,
            sum_switch_prob: 0.0,
        }
    }

    fn take_estimation_sample(&mut self) -> (usize, f64, f64, f64) {
        let entry = (
            self.mismatch_cnt,
            self.sum_mismatch_prob,
            self.sum_gen_dist,
            self.sum_switch_prob,
        );
        self.mismatch_cnt = 0;
        self.sum_mismatch_prob = 0.0;
        self.sum_gen_dist = 0.0;
        self.sum_switch_prob = 0.0;
        entry
    }

    pub fn add_estimation_data(&mut self, param_est: &mut ParamEstimates) {
        let (cnt, m_sum, g_dist, sw_sum) = self.take_estimation_sample();
        param_est.add_mismatch_data(cnt, m_sum);
        param_est.add_switch_data(g_dist, sw_sum);
    }

    #[inline]
    pub fn sum_switch_probs(&self) -> f64 {
        self.sum_switch_prob
    }

    pub fn update(&mut self, sample: usize) {
        if self.fpd.stage1_all_female_absent && self.fpd.stage1_targ_gt.samples().is_female(sample) {
            return;
        }
        let n_states = self.states.ibs_states_for_em(
            sample,
            &mut self.al_match_1_bits,
            &mut self.al_match_2_bits,
            self.plane_stride,
        );
        if n_states > 1 {
            let mut al_match_1_bits = std::mem::take(&mut self.al_match_1_bits);
            let mut al_match_2_bits = std::mem::take(&mut self.al_match_2_bits);
            self.get_param_data(&al_match_1_bits, n_states);
            let skip_second = (self.fpd.stage1_haploid_mask.is_some()
                && (self.fpd.stage1_all_1n
                    || self.fpd.stage1_targ_gt.samples().is_hemizygous(sample)))
                || (self.fpd.stage1_all_female_absent
                    && !self.fpd.stage1_targ_gt.samples().is_female(sample));
            if !skip_second {
                self.get_param_data(&al_match_2_bits, n_states);
            }
            std::mem::swap(&mut self.al_match_1_bits, &mut al_match_1_bits);
            std::mem::swap(&mut self.al_match_2_bits, &mut al_match_2_bits);
        }
    }

    fn get_param_data(&mut self, al_match_bits: &[u64], n_states: usize) {
        let val_stride = self.max_states;
        let bit_stride = self.plane_stride;
        self.bwd[..n_states].fill(1.0f32);
        let last_off = (self.n_markers - 1) * val_stride;
        self.saved_bwd[last_off..last_off + n_states].fill(1.0f32);
        for m in (0..self.n_markers - 1).rev() {
            let m_p1 = m + 1;
            let p1_bit_off = m_p1 * bit_stride;
            hmm::bwd_update_bits_with_isa(
                &mut self.bwd,
                self.p_recomb[m_p1],
                &self.em_probs,
                &al_match_bits[p1_bit_off..],
                n_states,
                self.use_avx512,
            );
            let cur_off = m * val_stride;
            self.saved_bwd[cur_off..cur_off + n_states].copy_from_slice(&self.bwd[..n_states]);
        }
        let h_factor = (n_states as f32) / ((n_states as f32) - 1.0f32);
        self.fwd[..n_states].fill(1.0f32 / (n_states as f32));
        let mut sum = 1.0f32;
        for m in 0..self.n_markers {
            let off = m * bit_stride;
            sum = self.fwd_step(m, &al_match_bits[off..], n_states, sum, h_factor);
        }
    }

    fn fwd_step(
        &mut self,
        m: usize,
        al_discord_bits: &[u64],
        n_states: usize,
        last_sum: f32,
        h_factor: f32,
    ) -> f32 {
        let p_switch = self.p_recomb[m];
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / last_sum;
        let no_switch_scale = ((1.0f32 - p_switch) + shift) / last_sum;
        let bwd_m = &self.saved_bwd[m * self.max_states..];

        let (fwd_sum, joint_state_sum, state_sum, mismatch_sum) = hmm::em_fwd_step_bits_with_isa(
            &mut self.fwd,
            bwd_m,
            al_discord_bits,
            n_states,
            shift,
            scale,
            no_switch_scale,
            &self.em_probs,
            self.use_avx512,
        );

        if state_sum > 0.0 {
            self.mismatch_cnt += 1;
            self.sum_mismatch_prob += (mismatch_sum / state_sum) as f64;
            let switch_prob = (h_factor * (1.0f32 - joint_state_sum / state_sum)) as f64;
            if switch_prob > 0.0 {
                self.sum_gen_dist += self.gen_dist[m] as f64;
                self.sum_switch_prob += switch_prob;
            }
        }
        fwd_sum
    }
}

/// Top-level Li & Stephens Stage 1 & Stage 2 phasing routines (`beagle5/phase/PhaseLS.java`).
pub struct PhaseLS;

impl PhaseLS {
    /// Runs all Stage 1 burn-in (with early advance when `swap_rate <= 0.01`)
    /// and phasing iterations.
    pub fn phase_stage1_variants(pd: &mut PhaseData) -> Result<()> {
        const MAX_BURNIN_SWAP_RATE: f64 = 0.01;
        let n_burnin = pd.fpd().config.burnin;
        let n_its = n_burnin + pd.fpd().config.iterations;
        while pd.it() < n_its {
            Self::run_stage1(pd)?;
            pd.increment_it();
            let swap_rate = pd.swap_rate.get_and_reset();
            if pd.it() < n_burnin && swap_rate <= MAX_BURNIN_SWAP_RATE {
                pd.advance_to_first_phasing_it();
            }
        }
        Ok(())
    }

    /// Executes a single Stage 1 iteration (EM updates + parallel `PhaseBaum2`).
    pub fn run_stage1(pd: &mut PhaseData) -> Result<()> {
        if pd.fpd().n_haps <= 2 {
            return Ok(());
        }
        let it = pd.it();
        let n_burnin = pd.fpd().config.burnin;
        let em = pd.fpd().config.em;
        let phase_ibs = {
            let _prof = profiler::guard_phase_pbwt_ibs();
            let coded_steps = CodedSteps::new(pd)?;
            let use_bwd = it.is_multiple_of(2);
            PbwtPhaseIbs::new(pd, &coded_steps, use_bwd)
        };

        if em {
            let _prof = profiler::guard_phase_em();
            let mut rng = fastrand::Rng::with_seed(pd.seed());
            if it == 0 {
                Self::initialize_parameters(pd, &phase_ibs, &mut rng)?;
            } else if it < n_burnin {
                Self::update_parameters(pd, &phase_ibs, &mut rng)?;
            }
        }

        let (samples, swap_rate, p_recomb, p_mismatch, lr_threshold) = pd.split_for_baum();
        let prof = profiler::is_enabled();
        let par_t0 = prof.then(std::time::Instant::now);
        let (tot_unph, tot_swaps, s_cpu, b_cpu) = samples
            .par_iter_mut()
            .with_min_len(64)
            .fold(
                || PhaseBaum2::new(&phase_ibs, p_recomb, p_mismatch, lr_threshold, prof),
                |mut baum, sp| {
                    baum.phase(sp);
                    baum
                },
            )
            .map(|b| b.stats())
            .reduce(
                || (0, 0, 0, 0),
                |(u1, sw1, s1, b1), (u2, sw2, s2, b2)| (u1 + u2, sw1 + sw2, s1 + s2, b1 + b2),
            );
        swap_rate.increment(tot_unph, tot_swaps);
        if let Some(t0) = par_t0 {
            let wall_ns = t0.elapsed().as_nanos() as u64;
            let tot = s_cpu + b_cpu;
            if tot > 0 {
                let s_wall = ((wall_ns as u128 * s_cpu as u128) / (tot as u128)) as u64;
                let b_wall = wall_ns.saturating_sub(s_wall);
                profiler::add_phase_states_ns(s_wall);
                profiler::add_phase_baum_ns(b_wall);
            } else {
                profiler::add_phase_baum_ns(wall_ns);
            }
        }
        Ok(())
    }

    fn initialize_parameters(
        pd: &mut PhaseData,
        phase_ibs: &PbwtPhaseIbs,
        rng: &mut fastrand::Rng,
    ) -> Result<()> {
        let mut prev_rec_int = pd.recomb_intensity();
        let max_initial_its = 15usize;
        for _ in 0..max_initial_its {
            Self::update_parameters(pd, phase_ibs, rng)?;
            let rec_int = pd.recomb_intensity();
            if (rec_int - prev_rec_int).abs() <= 0.1 * prev_rec_int {
                break;
            }
            prev_rec_int = rec_int;
        }
        Ok(())
    }

    fn update_parameters(
        pd: &mut PhaseData,
        phase_ibs: &PbwtPhaseIbs,
        rng: &mut fastrand::Rng,
    ) -> Result<()> {
        let param_est = Self::get_param_est(pd, phase_ibs, rng);
        let prev_p_mismatch = pd.p_mismatch();
        if let Some(pm) = param_est.p_mismatch()
            && pm.is_finite()
            && pm > prev_p_mismatch
        {
            pd.update_p_mismatch(pm);
        }
        if !pd.fpd().is_stage1_all_non_recomb()
            && let Some(ri) = param_est.recomb_intensity()
            && ri.is_finite()
            && ri > 0.0
        {
            pd.update_recomb_intensity(ri)?;
        }
        Ok(())
    }

    fn get_param_est(
        pd: &PhaseData,
        phase_ibs: &PbwtPhaseIbs,
        rng: &mut fastrand::Rng,
    ) -> ParamEstimates {
        const EM_SAMPLE_CHUNK: usize = 64;
        const MAX_SWITCH_SUM: f64 = 20_000.0;
        const MIN_SAMPLES: usize = 50;

        let sample_indices = Self::samples_to_analyze(pd, rng);
        if sample_indices.is_empty() {
            return ParamEstimates::new();
        }
        let p_recomb = pd.p_recomb();
        let p_mismatch = pd.p_mismatch();

        let chunks: Vec<Vec<(usize, f64, f64, f64)>> = sample_indices
            .par_chunks(EM_SAMPLE_CHUNK)
            .map_init(
                || HmmParamData::new(phase_ibs, p_recomb, p_mismatch),
                |hpd, chunk| {
                    chunk
                        .iter()
                        .map(|&sample| {
                            hpd.update(sample);
                            hpd.take_estimation_sample()
                        })
                        .collect()
                },
            )
            .collect();

        let mut merged = ParamEstimates::new();
        let mut total_switch_sum = 0.0f64;
        let mut processed = 0usize;
        for chunk in chunks {
            for (mismatch_cnt, sum_mismatch_prob, sum_gen_dist, sum_switch_prob) in chunk {
                merged.add_mismatch_data(mismatch_cnt, sum_mismatch_prob);
                merged.add_switch_data(sum_gen_dist, sum_switch_prob);
                total_switch_sum += sum_switch_prob;
                processed += 1;
                if total_switch_sum >= MAX_SWITCH_SUM && processed >= MIN_SAMPLES {
                    return merged;
                }
            }
        }
        merged
    }

    fn samples_to_analyze(pd: &PhaseData, rng: &mut fastrand::Rng) -> Vec<usize> {
        let max_samples = 500usize;
        let n_targ_samples = pd.fpd().targ_gt.n_samples();
        let mut ia: Vec<usize> = (0..n_targ_samples).collect();
        if n_targ_samples > max_samples {
            shuffle_prefix(rng, &mut ia, max_samples);
            ia.truncate(max_samples);
        }
        ia
    }

    /// Executes Stage 2 low-frequency variant phasing and missing-allele imputation.
    pub fn run_stage2(pd: &PhaseData) -> Result<Stage2Haps> {
        let n_samples = pd.fpd().targ_gt.n_samples();
        let phase_ibs = LowFreqPhaseIbs::new(pd)?;
        let mut stage2_haps = Stage2Haps::new(pd);
        let per_worker: Vec<Vec<(usize, u32)>> = (0..n_samples)
            .into_par_iter()
            .fold(
                || (Stage2Baum::new(&phase_ibs, pd, &stage2_haps), Vec::new()),
                |(mut baum, mut local_carriers), s| {
                    baum.phase(s, &mut local_carriers);
                    (baum, local_carriers)
                },
            )
            .map(|(_, local_carriers)| local_carriers)
            .collect();
        for entries in &per_worker {
            stage2_haps.apply_carrier_entries(entries);
        }
        Ok(stage2_haps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        BitArray, Config, GeneticMap, MarkerIndices, MarkerTable, Pedigree, SampleTable, TargetGT,
        Window,
    };
    use crate::phase::pbwt::PbwtPhaser;
    use crate::phase::fixed_phase_data::FixedPhaseData;
    use std::sync::Arc;

    #[test]
    fn pbwt_init_and_em_are_thread_invariant() {
        let n_markers = 60usize;
        let n_samples = 80usize;
        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(0, ((m + 1) * 50_000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(mt);
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        let mut rng = fastrand::Rng::with_seed(2026);
        let mut alleles = vec![0i16; n_markers * n_samples * 2];
        let mut phased = BitArray::new(n_markers * n_samples);
        for m in 0..n_markers {
            for s in 0..n_samples {
                let h = s * 2;
                let a1 = if rng.i32(0..4) == 0 { 1 } else { 0 };
                let a2 = if rng.i32(0..4) == 0 { 1 } else { 0 };
                alleles[m * n_samples * 2 + h] = a1;
                alleles[m * n_samples * 2 + h + 1] = a2;
                if a1 == a2 || rng.i32(0..3) == 0 {
                    phased.set(m * n_samples + s);
                }
            }
        }
        let targ_gt = TargetGT::new(markers, samples, alleles, phased).unwrap();
        let mi = MarkerIndices::new(&vec![true; n_markers], 0, n_markers).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            mi,
            Some(targ_gt),
            None,
            None,
        )
        .unwrap();
        let ped = Pedigree::unrelated(n_samples);

        let run_for_threads = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let cfg = Config {
                    threads,
                    burnin: 2,
                    iterations: 4,
                    em: true,
                    buffer: 10.0,
                    step_scale: 1.0,
                    seed: 12345,
                    ..Config::default()
                };
                let fpd = Arc::new(FixedPhaseData::new(&cfg, &ped, &window, None).unwrap());
                let init = PbwtPhaser::init_phase(&fpd, 12345);
                let init_bits: Vec<(Vec<u64>, Vec<u64>)> = init
                    .iter()
                    .map(|sp| (sp.hap1().words().to_vec(), sp.hap2().words().to_vec()))
                    .collect();
                let pd = PhaseData::new(fpd, 777).unwrap();
                let coded = CodedSteps::new(&pd).unwrap();
                let phase_ibs = PbwtPhaseIbs::new(&pd, &coded, false);
                let est = PhaseLS::get_param_est(&pd, &phase_ibs, &mut fastrand::Rng::with_seed(999));
                (
                    init_bits,
                    est.p_mismatch().map(f32::to_bits),
                    est.recomb_intensity().map(f32::to_bits),
                )
            })
        };

        let r1 = run_for_threads(1);
        let r16 = run_for_threads(16);
        assert_eq!(r1.0, r16.0, "PbwtPhaser::init_phase differs across thread counts");
        assert_eq!(r1.1, r16.1, "EM p_mismatch differs across thread counts");
        assert_eq!(r1.2, r16.2, "EM recomb_intensity differs across thread counts");
    }
}
