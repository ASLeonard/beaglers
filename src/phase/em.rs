//! EM parameter estimation (`HmmParamData`, `ParamEstimates`) and `PhaseLS` driver,
//! matching `beagle5/phase/{HmmParamData,ParamEstimates,PhaseLS}.java`.

use crate::phase::hmm;
use crate::phase::phase_baum2::PhaseBaum2;
use crate::phase::phase_data::PhaseData;
use crate::phase::phase_ibs::{CodedSteps, PbwtPhaseIbs};
use crate::phase::phase_states::BasicPhaseStates;
use crate::phase::stage2::{LowFreqPhaseIbs, Stage2Baum, Stage2Haps};
use anyhow::Result;
use crate::core::{BeagleRng, profiler};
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

const EM_CHK_STRIDE: usize = 64;

/// Per-thread EM statistics generator for a haploid Li & Stephens HMM
/// (`beagle5/phase/HmmParamData.java`).
pub struct HmmParamData<'a> {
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
    chk_bwd: Vec<f32>,
    block_bwd: Vec<f32>,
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
        let n_chk = n_markers.div_ceil(EM_CHK_STRIDE).saturating_sub(1);
        let block_len = n_markers.min(EM_CHK_STRIDE);
        let gen_dist = fpd.stage1_map.gen_dist();
        let states = BasicPhaseStates::new(phase_ibs, max_states);

        Self {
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
            chk_bwd: vec![0.0f32; n_chk * max_states],
            block_bwd: vec![0.0f32; block_len * max_states],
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
            self.get_param_data(&al_match_2_bits, n_states);
            std::mem::swap(&mut self.al_match_1_bits, &mut al_match_1_bits);
            std::mem::swap(&mut self.al_match_2_bits, &mut al_match_2_bits);
        }
    }

    fn get_param_data(&mut self, al_match_bits: &[u64], n_states: usize) {
        if self.n_markers == 0 {
            return;
        }
        let val_stride = self.max_states;
        let bit_stride = self.plane_stride;
        let n_blocks = self.n_markers.div_ceil(EM_CHK_STRIDE);

        // Pass 1: sweep backward once to checkpoint bwd at internal block boundaries.
        if n_blocks > 1 {
            self.bwd[..n_states].fill(1.0f32);
            let mut cur_m = self.n_markers - 1;
            for b in (0..n_blocks - 1).rev() {
                let target_m = (b + 1) * EM_CHK_STRIDE - 1;
                while cur_m > target_m {
                    let p1_bit_off = cur_m * bit_stride;
                    hmm::bwd_update_bits_with_isa(
                        &mut self.bwd,
                        self.p_recomb[cur_m],
                        &self.em_probs,
                        &al_match_bits[p1_bit_off..],
                        n_states,
                        self.use_avx512,
                    );
                    cur_m -= 1;
                }
                let ck_off = b * val_stride;
                self.chk_bwd[ck_off..ck_off + n_states].copy_from_slice(&self.bwd[..n_states]);
            }
        }

        // Pass 2: replay each block's backward rows into cache-resident block_bwd, then step forward.
        let h_factor = (n_states as f32) / ((n_states as f32) - 1.0f32);
        self.fwd[..n_states].fill(1.0f32 / (n_states as f32));
        let mut sum = 1.0f32;
        let mut block_bwd = std::mem::take(&mut self.block_bwd);
        for b in 0..n_blocks {
            let b_start = b * EM_CHK_STRIDE;
            let b_end = (b_start + EM_CHK_STRIDE).min(self.n_markers);
            let b_len = b_end - b_start;

            if b + 1 < n_blocks {
                let ck_off = b * val_stride;
                self.bwd[..n_states].copy_from_slice(&self.chk_bwd[ck_off..ck_off + n_states]);
            } else {
                self.bwd[..n_states].fill(1.0f32);
            }
            let last_local_off = (b_len - 1) * val_stride;
            block_bwd[last_local_off..last_local_off + n_states]
                .copy_from_slice(&self.bwd[..n_states]);
            for local_m in (0..b_len - 1).rev() {
                let m_p1 = b_start + local_m + 1;
                let p1_bit_off = m_p1 * bit_stride;
                hmm::bwd_update_bits_with_isa(
                    &mut self.bwd,
                    self.p_recomb[m_p1],
                    &self.em_probs,
                    &al_match_bits[p1_bit_off..],
                    n_states,
                    self.use_avx512,
                );
                let cur_off = local_m * val_stride;
                block_bwd[cur_off..cur_off + n_states].copy_from_slice(&self.bwd[..n_states]);
            }

            for m in b_start..b_end {
                let off = m * bit_stride;
                let bwd_off = (m - b_start) * val_stride;
                sum = self.fwd_step(
                    m,
                    &al_match_bits[off..],
                    n_states,
                    sum,
                    h_factor,
                    &block_bwd[bwd_off..bwd_off + n_states],
                );
            }
        }
        self.block_bwd = block_bwd;
    }

    fn fwd_step(
        &mut self,
        m: usize,
        al_discord_bits: &[u64],
        n_states: usize,
        last_sum: f32,
        h_factor: f32,
        bwd_m: &[f32],
    ) -> f32 {
        let p_switch = self.p_recomb[m];
        let shift = p_switch / (n_states as f32);
        let scale = (1.0f32 - p_switch) / last_sum;
        let no_switch_scale = ((1.0f32 - p_switch) + shift) / last_sum;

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
            let mut rng = BeagleRng::new(pd.seed());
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
        rng: &mut BeagleRng,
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
        rng: &mut BeagleRng,
    ) -> Result<()> {
        let param_est = Self::get_param_est(pd, phase_ibs, rng);
        let prev_p_mismatch = pd.p_mismatch();
        if let Some(pm) = param_est.p_mismatch()
            && pm.is_finite()
            && pm > prev_p_mismatch
        {
            pd.update_p_mismatch(pm);
        }
        if let Some(ri) = param_est.recomb_intensity()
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
        rng: &mut BeagleRng,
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

    fn samples_to_analyze(pd: &PhaseData, rng: &mut BeagleRng) -> Vec<usize> {
        let max_samples = 500usize;
        let n_targ_samples = pd.fpd().targ_gt.n_samples();
        let mut ia: Vec<usize> = (0..n_targ_samples).collect();
        if n_targ_samples > max_samples {
            rng.shuffle_prefix(&mut ia, max_samples);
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

        let mut rng = BeagleRng::new(2026);
        let mut alleles = vec![0i16; n_markers * n_samples * 2];
        let mut phased = BitArray::new(n_markers * n_samples);
        for m in 0..n_markers {
            for s in 0..n_samples {
                let h = s * 2;
                let a1 = if rng.next_int(4) == 0 { 1 } else { 0 };
                let a2 = if rng.next_int(4) == 0 { 1 } else { 0 };
                alleles[m * n_samples * 2 + h] = a1;
                alleles[m * n_samples * 2 + h + 1] = a2;
                if a1 == a2 || rng.next_int(3) == 0 {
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

        let run_for_threads = |nthreads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(nthreads)
                .build()
                .unwrap();
            pool.install(|| {
                let cfg = Config {
                    nthreads,
                    burnin: 2,
                    iterations: 4,
                    em: true,
                    buffer: 10.0,
                    step_scale: 1.0,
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
                let est = PhaseLS::get_param_est(&pd, &phase_ibs, &mut BeagleRng::new(999));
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

    #[test]
    fn checkpointed_em_matches_full_matrix_bit_for_bit() {
        let use_avx512 = hmm::has_avx512();
        let p_mismatch = 0.0023f32;
        let em_probs = [1.0f32 - p_mismatch, p_mismatch];

        // Minimal dummy `PbwtPhaseIbs` (never touched by `get_param_data`).
        let mut dummy_mt = MarkerTable::new();
        for m in 0..2usize {
            dummy_mt
                .push(0, ((m + 1) * 1000) as u32, -1, &format!("d{m}"), "A", &["G"], None)
                .unwrap();
        }
        let dummy_samples =
            Arc::new(SampleTable::all_diploid(vec!["S0".into(), "S1".into()]).unwrap());
        let dummy_gt = TargetGT::new(
            Arc::new(dummy_mt),
            dummy_samples,
            vec![0i16; 8],
            BitArray::new(4),
        )
        .unwrap();
        let dummy_mi = MarkerIndices::new(&[true, true], 0, 2).unwrap();
        let dummy_window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            dummy_mi,
            Some(dummy_gt),
            None,
            None,
        )
        .unwrap();
        let dummy_ped = Pedigree::unrelated(2);
        let dummy_fpd =
            Arc::new(FixedPhaseData::new(&Config::default(), &dummy_ped, &dummy_window, None).unwrap());
        let dummy_pd = PhaseData::new(dummy_fpd, 1).unwrap();
        let dummy_coded = CodedSteps::new(&dummy_pd).unwrap();
        let dummy_phase_ibs = PbwtPhaseIbs::new(&dummy_pd, &dummy_coded, false);

        for &n_markers in &[1usize, 2, 63, 64, 65, 128, 129, 200] {
            for &n_states in &[2usize, 53, 64, 67, 280] {
                let max_states = n_states + 7; // exercise non-tight stride
                let plane_stride = max_states.div_ceil(64);
                let mut rng = BeagleRng::new(
                    (n_markers as i64) * 1009 + (n_states as i64) * 37 + 11,
                );
                let gen_dist: Vec<f32> = (0..n_markers)
                    .map(|m| if m == 0 { 0.0 } else { 0.001 + 0.0005 * ((m % 7) as f32) })
                    .collect();
                let p_recomb: Vec<f32> = (0..n_markers)
                    .map(|m| {
                        if m == 0 {
                            0.0
                        } else {
                            0.005 + 0.004 * ((m % 9) as f32)
                        }
                    })
                    .collect();
                let mut al_match_bits = vec![0u64; n_markers * plane_stride];
                for m in 0..n_markers {
                    for s in 0..n_states {
                        if rng.next_int(5) != 0 {
                            al_match_bits[m * plane_stride + (s >> 6)] |= 1u64 << (s & 63);
                        }
                    }
                }

                // Naive full-matrix reference.
                let mut ref_bwd = vec![0.0f32; max_states];
                let mut saved_bwd = vec![0.0f32; n_markers * max_states];
                ref_bwd[..n_states].fill(1.0f32);
                saved_bwd[(n_markers - 1) * max_states..(n_markers - 1) * max_states + n_states]
                    .fill(1.0f32);
                for m in (0..n_markers - 1).rev() {
                    let m_p1 = m + 1;
                    hmm::bwd_update_bits_with_isa(
                        &mut ref_bwd,
                        p_recomb[m_p1],
                        &em_probs,
                        &al_match_bits[m_p1 * plane_stride..],
                        n_states,
                        use_avx512,
                    );
                    saved_bwd[m * max_states..m * max_states + n_states]
                        .copy_from_slice(&ref_bwd[..n_states]);
                }
                let h_factor = (n_states as f32) / ((n_states as f32) - 1.0f32);
                let mut ref_fwd = vec![0.0f32; max_states];
                ref_fwd[..n_states].fill(1.0f32 / (n_states as f32));
                let mut ref_sum = 1.0f32;
                let mut ref_cnt = 0usize;
                let mut ref_mm = 0.0f64;
                let mut ref_gd = 0.0f64;
                let mut ref_sw = 0.0f64;
                for m in 0..n_markers {
                    let p_switch = p_recomb[m];
                    let shift = p_switch / (n_states as f32);
                    let scale = (1.0f32 - p_switch) / ref_sum;
                    let no_switch_scale = ((1.0f32 - p_switch) + shift) / ref_sum;
                    let (fwd_sum, joint_state_sum, state_sum, mismatch_sum) =
                        hmm::em_fwd_step_bits_with_isa(
                            &mut ref_fwd,
                            &saved_bwd[m * max_states..m * max_states + n_states],
                            &al_match_bits[m * plane_stride..],
                            n_states,
                            shift,
                            scale,
                            no_switch_scale,
                            &em_probs,
                            use_avx512,
                        );
                    if state_sum > 0.0 {
                        ref_cnt += 1;
                        ref_mm += (mismatch_sum / state_sum) as f64;
                        let sw = (h_factor * (1.0f32 - joint_state_sum / state_sum)) as f64;
                        if sw > 0.0 {
                            ref_gd += gen_dist[m] as f64;
                            ref_sw += sw;
                        }
                    }
                    ref_sum = fwd_sum;
                }

                let n_chk = n_markers.div_ceil(EM_CHK_STRIDE).saturating_sub(1);
                let block_len = n_markers.min(EM_CHK_STRIDE);
                let mut hpd = HmmParamData {
                    use_avx512,
                    n_markers,
                    max_states,
                    plane_stride,
                    gen_dist: &gen_dist,
                    p_recomb: &p_recomb,
                    al_match_1_bits: Vec::new(),
                    al_match_2_bits: Vec::new(),
                    states: BasicPhaseStates::new(&dummy_phase_ibs, max_states),
                    fwd: vec![0.0f32; max_states],
                    bwd: vec![0.0f32; max_states],
                    chk_bwd: vec![0.0f32; n_chk * max_states],
                    block_bwd: vec![0.0f32; block_len * max_states],
                    em_probs,
                    mismatch_cnt: 0,
                    sum_mismatch_prob: 0.0,
                    sum_gen_dist: 0.0,
                    sum_switch_prob: 0.0,
                };
                hpd.get_param_data(&al_match_bits, n_states);
                assert_eq!(
                    hpd.mismatch_cnt, ref_cnt,
                    "mismatch_cnt m={n_markers} k={n_states}"
                );
                assert_eq!(
                    hpd.sum_mismatch_prob.to_bits(),
                    ref_mm.to_bits(),
                    "sum_mismatch_prob m={n_markers} k={n_states}"
                );
                assert_eq!(
                    hpd.sum_gen_dist.to_bits(),
                    ref_gd.to_bits(),
                    "sum_gen_dist m={n_markers} k={n_states}"
                );
                assert_eq!(
                    hpd.sum_switch_prob.to_bits(),
                    ref_sw.to_bits(),
                    "sum_switch_prob m={n_markers} k={n_states}"
                );
            }
        }
    }
}
