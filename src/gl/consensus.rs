//! `HapPair`, `ConsensusPhaser`, `GenotypeCorrection`, and `GenotypeValues`
//! matching `beagle4/haplotype/{HapPair,ConsensusPhaser,GenotypeCorrection}.java`
//! and `beagle4/main/BasicGenotypeValues.java`.

use crate::gl::gl_view::GlView;
use anyhow::{Result, bail};
use crate::core::{
    BeagleRng, BitArray, GlMatrix, HaplotypeMatrix, MarkerTable, SampleTable, genotype_index,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

/// Sampled or consensus phased haplotype pair for one diploid sample.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HapPair {
    pub sample_index: usize,
    pub alleles1: Vec<u8>,
    pub alleles2: Vec<u8>,
}

impl HapPair {
    pub fn new(sample_index: usize, alleles1: Vec<u8>, alleles2: Vec<u8>) -> Self {
        debug_assert_eq!(alleles1.len(), alleles2.len());
        Self {
            sample_index,
            alleles1,
            alleles2,
        }
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.alleles1.len()
    }

    #[inline]
    pub fn allele1(&self, marker: usize) -> u8 {
        self.alleles1[marker]
    }

    #[inline]
    pub fn allele2(&self, marker: usize) -> u8 {
        self.alleles2[marker]
    }

    #[inline]
    pub fn allele(&self, marker: usize, copy: usize) -> u8 {
        if copy == 0 {
            self.alleles1[marker]
        } else {
            self.alleles2[marker]
        }
    }

    /// Reverses marker order in-place.
    #[inline]
    pub fn reverse_in_place(&mut self) {
        self.alleles1.reverse();
        self.alleles2.reverse();
    }
}

/// Converts sample-sorted or arbitrary-order (one per sample) `HapPair`s directly into a `HaplotypeMatrix`.
pub fn hap_pairs_to_matrix(
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    hap_pairs: &[HapPair],
) -> Result<HaplotypeMatrix> {
    let n_markers = markers.len();
    let n_samples = samples.len();
    if hap_pairs.len() != n_samples {
        bail!(
            "expected {} HapPairs (one per sample), got {}",
            n_samples,
            hap_pairs.len()
        );
    }
    let mut ordered: Vec<Option<&HapPair>> = vec![None; n_samples];
    for hp in hap_pairs {
        let s = hp.sample_index;
        if s >= n_samples {
            bail!("HapPair sample_index {s} >= n_samples ({n_samples})");
        }
        if hp.n_markers() != n_markers {
            bail!(
                "HapPair sample {s} has {} markers, expected {n_markers}",
                hp.n_markers()
            );
        }
        if ordered[s].is_some() {
            bail!("duplicate HapPair for sample_index {s}");
        }
        ordered[s] = Some(hp);
    }

    let total_bits = markers.total_hap_bits() as usize;
    let pack_pair = |hp_opt: Option<&HapPair>| -> [BitArray; 2] {
        let hp = hp_opt.unwrap();
        let mut ba1 = BitArray::new(total_bits);
        let mut ba2 = BitArray::new(total_bits);
        for m in 0..n_markers {
            let start_bit = markers.cum_hap_bits(m) as usize;
            let bpa = markers.bits_per_allele(m) as usize;
            if bpa == 0 {
                continue;
            }
            let a1 = hp.alleles1[m];
            let a2 = hp.alleles2[m];
            if bpa == 1 {
                if (a1 & 1) == 1 {
                    ba1.set(start_bit);
                }
                if (a2 & 1) == 1 {
                    ba2.set(start_bit);
                }
            } else {
                for b in 0..bpa {
                    if ((a1 >> b) & 1) != 0 {
                        ba1.set(start_bit + b);
                    }
                    if ((a2 >> b) & 1) != 0 {
                        ba2.set(start_bit + b);
                    }
                }
            }
        }
        [ba1, ba2]
    };

    let pairs: Vec<[BitArray; 2]> = if n_markers.saturating_mul(n_samples) >= 32_768
        && n_samples > 1
        && rayon::current_num_threads() > 1
    {
        ordered.into_par_iter().map(pack_pair).collect()
    } else {
        ordered.into_iter().map(pack_pair).collect()
    };
    let haps: Vec<BitArray> = pairs.into_iter().flatten().collect();
    HaplotypeMatrix::from_haps(markers, samples, haps)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Identical,
    Opposite,
    Inconsistent,
}

impl Phase {
    #[inline]
    fn flip(self) -> Self {
        match self {
            Phase::Identical => Phase::Opposite,
            Phase::Opposite => Phase::Identical,
            Phase::Inconsistent => Phase::Inconsistent,
        }
    }
}

/// Consensus phasing across multiple sampled haplotype pairs per individual
/// (`beagle4/haplotype/ConsensusPhaser.java`).
pub struct ConsensusPhaser;

impl ConsensusPhaser {
    /// Computes one consensus `HapPair` per sample, sorted by `sample_index`.
    pub fn run(markers: &MarkerTable, hap_pairs: &[HapPair]) -> Vec<HapPair> {
        if hap_pairs.is_empty() {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..hap_pairs.len()).collect();
        order.sort_by_key(|&idx| hap_pairs[idx].sample_index);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| hap_pairs[a].sample_index == hap_pairs[b].sample_index)
            .collect();

        let mut rng = BeagleRng::new(hap_pairs.len() as i64);
        if groups.len() == 1 {
            let grp = groups[0];
            if grp.len() == 1 {
                return vec![hap_pairs[grp[0]].clone()];
            }
            return vec![Self::consensus_for_sample(markers, hap_pairs, grp, &mut rng)];
        }

        let seeds: Vec<i64> = (0..groups.len()).map(|_| rng.next_long()).collect();
        let run_group = |grp: &[usize], seed: i64| -> HapPair {
            if grp.len() == 1 {
                hap_pairs[grp[0]].clone()
            } else {
                let mut local_rng = BeagleRng::new(seed);
                Self::consensus_for_sample(markers, hap_pairs, grp, &mut local_rng)
            }
        };

        if groups.len().saturating_mul(markers.len()) >= 16_384 && rayon::current_num_threads() > 1 {
            groups
                .par_iter()
                .zip(seeds.par_iter())
                .with_max_len(1)
                .map(|(&grp, &seed)| run_group(grp, seed))
                .collect()
        } else {
            groups
                .iter()
                .zip(seeds.iter())
                .map(|(&grp, &seed)| run_group(grp, seed))
                .collect()
        }
    }

    /// Computes one consensus `HapPair` per sample, sorted by `sample_index`,
    /// anchoring unphased genotypes on `gv.best_gt` (when populated) and orienting
    /// heterozygotes via exponentially lag-weighted voting over recent phased hets.
    pub fn run_with_gv(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        gv: &GenotypeValues,
    ) -> Vec<HapPair> {
        if hap_pairs.is_empty() {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..hap_pairs.len()).collect();
        order.sort_by_key(|&idx| hap_pairs[idx].sample_index);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| hap_pairs[a].sample_index == hap_pairs[b].sample_index)
            .collect();

        let mut rng = BeagleRng::new(hap_pairs.len() as i64);
        if groups.len() == 1 {
            return vec![Self::consensus_for_sample_with_gv(
                markers, hap_pairs, groups[0], gv, &mut rng,
            )];
        }

        let seeds: Vec<i64> = (0..groups.len()).map(|_| rng.next_long()).collect();
        let run_group = |grp: &[usize], seed: i64| -> HapPair {
            let mut local_rng = BeagleRng::new(seed);
            Self::consensus_for_sample_with_gv(markers, hap_pairs, grp, gv, &mut local_rng)
        };

        if groups.len().saturating_mul(markers.len()) >= 16_384 && rayon::current_num_threads() > 1 {
            groups
                .par_iter()
                .zip(seeds.par_iter())
                .with_max_len(1)
                .map(|(&grp, &seed)| run_group(grp, seed))
                .collect()
        } else {
            groups
                .iter()
                .zip(seeds.iter())
                .map(|(&grp, &seed)| run_group(grp, seed))
                .collect()
        }
    }

    fn consensus_for_sample_with_gv(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        grp: &[usize],
        gv: &GenotypeValues,
        rng: &mut BeagleRng,
    ) -> HapPair {
        const HIST_CAP: usize = 5;
        const LAG_WEIGHTS: [u32; HIST_CAP] = [16, 8, 4, 2, 1];

        let sample_index = hap_pairs[grp[0]].sample_index;
        let n_markers = markers.len();
        let n_copies = grp.len();
        let mut hist: VecDeque<(Phase, Vec<Phase>)> = VecDeque::with_capacity(HIST_CAP);
        let mut current_phase = vec![Phase::Inconsistent; n_copies];
        let mut alleles1 = vec![0u8; n_markers];
        let mut alleles2 = vec![0u8; n_markers];
        let mut gt_counts = Vec::new();

        for m in 0..n_markers {
            let raw = gv.raw_probs(m, sample_index);
            let (ba1, ba2) = if raw.iter().any(|&v| v > 0.0) {
                gv.best_gt(m, sample_index)
            } else {
                let n_gt = markers.n_genotypes(m) as usize;
                gt_counts.clear();
                gt_counts.resize(n_gt, 0usize);
                for &idx in grp {
                    let hp = &hap_pairs[idx];
                    let gt = genotype_index(hp.allele1(m) as usize, hp.allele2(m) as usize);
                    gt_counts[gt] += 1;
                }
                let start = rng.next_usize(n_gt);
                let mut best_gt = start;
                for j in 1..n_gt {
                    let mut gt = start + j;
                    if gt >= n_gt {
                        gt -= n_gt;
                    }
                    if gt_counts[gt] > gt_counts[best_gt] {
                        best_gt = gt;
                    }
                }
                let mut chosen_hp = 0usize;
                for (j, &idx) in grp.iter().enumerate() {
                    let hp = &hap_pairs[idx];
                    if genotype_index(hp.allele1(m) as usize, hp.allele2(m) as usize) == best_gt {
                        chosen_hp = j;
                        break;
                    }
                }
                let chosen = &hap_pairs[grp[chosen_hp]];
                let a1 = chosen.allele1(m);
                let a2 = chosen.allele2(m);
                if a1 <= a2 { (a1, a2) } else { (a2, a1) }
            };

            if ba1 == ba2 {
                alleles1[m] = ba1;
                alleles2[m] = ba2;
                continue;
            }

            let mut n_consistent = 0usize;
            let mut cur_ident = 0u32;
            let mut cur_opp = 0u32;
            for (j, &idx) in grp.iter().enumerate() {
                let hp = &hap_pairs[idx];
                let b1 = hp.allele1(m);
                let b2 = hp.allele2(m);
                let ph = if b1 == ba1 && b2 == ba2 {
                    n_consistent += 1;
                    cur_ident += 1;
                    Phase::Identical
                } else if b1 == ba2 && b2 == ba1 {
                    n_consistent += 1;
                    cur_opp += 1;
                    Phase::Opposite
                } else {
                    Phase::Inconsistent
                };
                current_phase[j] = ph;
            }

            let chosen = if !hist.is_empty() {
                let mut ident_score = 0u32;
                let mut opp_score = 0u32;
                for (d, (prev_consensus, prev_phases)) in hist.iter().enumerate() {
                    let w = LAG_WEIGHTS[d];
                    for (&p1, &p2) in prev_phases.iter().zip(current_phase.iter()) {
                        if p1 != Phase::Inconsistent && p2 != Phase::Inconsistent {
                            let implied = if p1 == p2 {
                                *prev_consensus
                            } else {
                                prev_consensus.flip()
                            };
                            if implied == Phase::Identical {
                                ident_score += w;
                            } else {
                                opp_score += w;
                            }
                        }
                    }
                }
                if ident_score > opp_score {
                    Phase::Identical
                } else if opp_score > ident_score {
                    Phase::Opposite
                } else if rng.next_bool() {
                    Phase::Identical
                } else {
                    Phase::Opposite
                }
            } else if cur_ident > cur_opp {
                Phase::Identical
            } else if cur_opp > cur_ident {
                Phase::Opposite
            } else if rng.next_bool() {
                Phase::Identical
            } else {
                Phase::Opposite
            };

            let (a1, a2) = if chosen == Phase::Identical {
                (ba1, ba2)
            } else {
                (ba2, ba1)
            };
            alleles1[m] = a1;
            alleles2[m] = a2;

            if n_consistent > 0 {
                let recycled = if hist.len() == HIST_CAP {
                    hist.pop_back().map(|(_, v)| v).unwrap()
                } else {
                    vec![Phase::Inconsistent; n_copies]
                };
                let pushed = std::mem::replace(&mut current_phase, recycled);
                hist.push_front((chosen, pushed));
            }
        }

        HapPair::new(sample_index, alleles1, alleles2)
    }

    fn consensus_for_sample(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        grp: &[usize],
        rng: &mut BeagleRng,
    ) -> HapPair {
        let sample_index = hap_pairs[grp[0]].sample_index;
        let n_markers = markers.len();
        let n_copies = grp.len();
        let mut last_consensus: Option<Phase> = None;
        let mut last_phase = vec![Phase::Inconsistent; n_copies];
        let mut current_phase = vec![Phase::Inconsistent; n_copies];
        let mut alleles1 = vec![0u8; n_markers];
        let mut alleles2 = vec![0u8; n_markers];
        let mut gt_counts = Vec::new();

        for m in 0..n_markers {
            let n_gt = markers.n_genotypes(m) as usize;
            gt_counts.clear();
            gt_counts.resize(n_gt, 0usize);
            for &idx in grp {
                let hp = &hap_pairs[idx];
                let gt = genotype_index(hp.allele1(m) as usize, hp.allele2(m) as usize);
                gt_counts[gt] += 1;
            }
            let start = rng.next_usize(n_gt);
            let mut best_gt = start;
            for j in 1..n_gt {
                let mut gt = start + j;
                if gt >= n_gt {
                    gt -= n_gt;
                }
                if gt_counts[gt] > gt_counts[best_gt] {
                    best_gt = gt;
                }
            }

            let mut chosen_hp = 0usize;
            for (j, &idx) in grp.iter().enumerate() {
                let hp = &hap_pairs[idx];
                if genotype_index(hp.allele1(m) as usize, hp.allele2(m) as usize) == best_gt {
                    chosen_hp = j;
                    break;
                }
            }
            let chosen = &hap_pairs[grp[chosen_hp]];
            let mut a1 = chosen.allele1(m);
            let mut a2 = chosen.allele2(m);

            if a1 != a2 {
                for (j, &idx) in grp.iter().enumerate() {
                    let hp = &hap_pairs[idx];
                    let b1 = hp.allele1(m);
                    let b2 = hp.allele2(m);
                    current_phase[j] = if (a1 == b1 && a2 == b2) || (a1 == b2 && a2 == b1) {
                        if b1 < b2 {
                            Phase::Identical
                        } else {
                            Phase::Opposite
                        }
                    } else {
                        Phase::Inconsistent
                    };
                }
                if let Some(lc) = last_consensus {
                    let rel = Self::rel_phase(&last_phase, &current_phase, rng);
                    let consensus = if rel == Phase::Identical {
                        lc
                    } else {
                        lc.flip()
                    };
                    if (consensus == Phase::Identical && a1 > a2)
                        || (consensus == Phase::Opposite && a1 < a2)
                    {
                        std::mem::swap(&mut a1, &mut a2);
                    }
                }
                last_consensus = Some(if a1 < a2 {
                    Phase::Identical
                } else {
                    Phase::Opposite
                });
                std::mem::swap(&mut current_phase, &mut last_phase);
            }

            alleles1[m] = a1;
            alleles2[m] = a2;
        }

        HapPair::new(sample_index, alleles1, alleles2)
    }

    fn rel_phase(ph1: &[Phase], ph2: &[Phase], rng: &mut BeagleRng) -> Phase {
        let mut ident_cnt = 0usize;
        let mut opp_cnt = 0usize;
        for (&p1, &p2) in ph1.iter().zip(ph2.iter()) {
            match (p1, p2) {
                (Phase::Identical, Phase::Identical) | (Phase::Opposite, Phase::Opposite) => {
                    ident_cnt += 1;
                }
                (Phase::Identical, Phase::Opposite) | (Phase::Opposite, Phase::Identical) => {
                    opp_cnt += 1;
                }
                _ => {}
            }
        }
        if ident_cnt > opp_cnt {
            Phase::Identical
        } else if opp_cnt > ident_cnt {
            Phase::Opposite
        } else if rng.next_bool() {
            Phase::Identical
        } else {
            Phase::Opposite
        }
    }
}

/// Resolves any inconsistencies between phased `HapPair`s and hard-called
/// genotypes in `gl` (masked outside active window splice boundaries via `GlView::with_mask_range`),
/// matching `beagle4/haplotype/GenotypeCorrection.java`.
pub struct GenotypeCorrection;

impl GenotypeCorrection {
    pub fn run(hap_pairs: &mut [HapPair], gl: &GlView<'_>, seed: i64) {
        if hap_pairs.is_empty() {
            return;
        }
        let n_markers = gl.n_markers();
        let correct_sample = |hp: &mut HapPair, rng: &mut BeagleRng| {
            let sample = hp.sample_index;
            for m in 0..n_markers {
                if gl.is_hemi_haploid(m, sample) {
                    let a1 = hp.alleles1[m] as usize;
                    hp.alleles2[m] = a1 as u8;
                    if gl.haploid_gl(m, sample, a1) <= 0.0 {
                        let gl_a1 = gl.allele1(m, sample);
                        let gl_a2 = gl.allele2(m, sample);
                        if gl_a1 >= 0 && gl_a1 == gl_a2 {
                            hp.alleles1[m] = gl_a1 as u8;
                            hp.alleles2[m] = gl_a1 as u8;
                        }
                    }
                    continue;
                }
                let a1 = hp.alleles1[m] as usize;
                let a2 = hp.alleles2[m] as usize;
                if gl.gl(m, sample, a1, a2) <= 0.0 {
                    let mut gl_a1 = gl.allele1(m, sample);
                    let mut gl_a2 = gl.allele2(m, sample);
                    if gl_a1 >= 0 && gl_a2 >= 0 {
                        if !gl.is_phased(m, sample) && rng.next_bool() {
                            std::mem::swap(&mut gl_a1, &mut gl_a2);
                        }
                        hp.alleles1[m] = gl_a1 as u8;
                        hp.alleles2[m] = gl_a2 as u8;
                    }
                }
            }
        };

        let mut rng = BeagleRng::new(seed);
        if hap_pairs.len() == 1 {
            correct_sample(&mut hap_pairs[0], &mut rng);
            return;
        }
        let seeds: Vec<i64> = (0..hap_pairs.len()).map(|_| rng.next_long()).collect();
        if hap_pairs.len().saturating_mul(n_markers) >= 16_384 && rayon::current_num_threads() > 1
        {
            hap_pairs
                .par_iter_mut()
                .zip(seeds.par_iter())
                .with_max_len(1)
                .for_each(|(hp, &s_seed)| {
                    let mut local_rng = BeagleRng::new(s_seed);
                    correct_sample(hp, &mut local_rng);
                });
        } else {
            for (hp, &s_seed) in hap_pairs.iter_mut().zip(seeds.iter()) {
                let mut local_rng = BeagleRng::new(s_seed);
                correct_sample(hp, &mut local_rng);
            }
        }
    }
}

/// Thread-partitioned accumulator of posterior genotype probabilities (`GP`) and
/// derived `GT` and dosage (`DS`) matching `beagle4/main/BasicGenotypeValues.java`.
#[derive(Debug, Clone)]
pub struct GenotypeValues {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    total_genotypes: usize,
    /// Sample-major flat array: `sample * total_genotypes + cum_genotypes[m] + gt`
    values: Vec<f32>,
}

impl GenotypeValues {
    pub fn new(markers: Arc<MarkerTable>, samples: Arc<SampleTable>) -> Self {
        let total_genotypes = markers.total_genotypes() as usize;
        let values = vec![0.0f32; samples.len() * total_genotypes];
        Self {
            markers,
            samples,
            total_genotypes,
            values,
        }
    }

    /// Reuses this buffer's heap allocation for a new sliding window and zeroes
    /// it in parallel across samples when large.
    pub fn reset_for_window(&mut self, markers: Arc<MarkerTable>, samples: Arc<SampleTable>) {
        let total_genotypes = markers.total_genotypes() as usize;
        let needed = samples.len() * total_genotypes;
        self.markers = markers;
        self.samples = samples;
        self.total_genotypes = total_genotypes;
        self.values.resize(needed, 0.0f32);
        if needed == 0 || total_genotypes == 0 {
            return;
        }
        if needed >= 262_144 && rayon::current_num_threads() > 1 {
            self.values
                .par_chunks_mut(total_genotypes)
                .with_max_len(1)
                .for_each(|slice| slice.fill(0.0));
        } else {
            self.values.fill(0.0);
        }
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.markers.len()
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn samples(&self) -> &SampleTable {
        &self.samples
    }

    #[inline]
    pub fn total_genotypes(&self) -> usize {
        self.total_genotypes
    }

    /// Initializes `GenotypeValues` with `1.0` at known genotypes in `gl`
    /// (`gtgl=` mode, matching `Main.java:initializeGV`).
    pub fn initialize_from_gt(&mut self, gl: &GlMatrix) {
        self.initialize_from_gt_with_haploid(gl, None);
    }

    /// Initializes `GenotypeValues` with `1.0` at known genotypes in `gl`, skipping
    /// contradictory heterozygous `GT` calls for hemizygous samples inside haploid regions.
    pub fn initialize_from_gt_with_haploid(
        &mut self,
        gl: &GlMatrix,
        haploid_mask: Option<&(BitArray, bool)>,
    ) {
        let n_markers = gl.n_markers();
        let n_samples = gl.n_samples();
        let total_gt = self.total_genotypes;
        if n_samples == 0 || n_markers == 0 || total_gt == 0 {
            return;
        }
        let markers = &self.markers;
        let samples = gl.samples();
        let init_sample = |s: usize, slice: &mut [f32]| {
            let hemi = samples.is_hemizygous(s);
            for m in 0..n_markers {
                let a1 = gl.allele1(m, s);
                let a2 = gl.allele2(m, s);
                if a1 >= 0 && a2 >= 0 {
                    if hemi
                        && a1 != a2
                        && haploid_mask.is_some_and(|(bits, all_h)| *all_h || bits.get(m))
                    {
                        continue;
                    }
                    let gt = genotype_index(a1 as usize, a2 as usize);
                    let base = markers.cum_genotypes(m) as usize;
                    slice[base + gt] += 1.0;
                }
            }
        };
        if n_samples.saturating_mul(n_markers) >= 32_768 && rayon::current_num_threads() > 1 {
            self.values
                .par_chunks_mut(total_gt)
                .enumerate()
                .with_max_len(1)
                .for_each(|(s, slice)| init_sample(s, slice));
        } else {
            for (s, slice) in self.values.chunks_mut(total_gt).enumerate() {
                init_sample(s, slice);
            }
        }
    }

    #[inline]
    pub fn raw_probs(&self, marker: usize, sample: usize) -> &[f32] {
        let n_gt = self.markers.n_genotypes(marker) as usize;
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        &self.values[base..base + n_gt]
    }

    #[inline]
    pub fn value(&self, marker: usize, sample: usize, genotype: usize) -> f32 {
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        self.values[base + genotype]
    }

    #[inline]
    pub fn add(&mut self, marker: usize, sample: usize, genotype: usize, value: f64) {
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        self.values[base + genotype] += value as f32;
    }

    /// Adds a sample's full marker-genotype array (optionally in reversed marker order,
    /// matching `RevGenotypeValues`).
    pub fn add_sample_values(&mut self, sample: usize, probs: &[f64], reversed: bool) {
        let s_off = sample * self.total_genotypes;
        add_into_sample_slice(
            &self.markers,
            &mut self.values[s_off..s_off + self.total_genotypes],
            probs,
            reversed,
        );
    }

    /// Returns mutable per-sample slices (`n_samples` chunks of length `total_genotypes`)
    /// for lock-free parallel accumulation across samples.
    pub fn sample_chunks_mut(&mut self) -> impl Iterator<Item = &mut [f32]> {
        if self.total_genotypes == 0 {
            self.values.chunks_mut(1)
        } else {
            self.values.chunks_mut(self.total_genotypes)
        }
    }

    /// Writes normalized posterior genotype probabilities `GP` for `(marker, sample)`.
    pub fn gp(&self, marker: usize, sample: usize, out_gp: &mut [f64]) {
        let n_gt = self.markers.n_genotypes(marker) as usize;
        debug_assert_eq!(out_gp.len(), n_gt);
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        let mut sum = 0.0f64;
        for (dst, &src) in out_gp.iter_mut().zip(&self.values[base..base + n_gt]) {
            let v = src as f64;
            *dst = v;
            sum += v;
        }
        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for v in out_gp.iter_mut() {
                *v *= inv;
            }
        } else {
            let u = 1.0 / (n_gt as f64);
            out_gp.fill(u);
        }
    }

    /// Returns the best unphased diploid genotype `(a1, a2)` (`a1 <= a2`) maximizing `GP`.
    pub fn best_gt(&self, marker: usize, sample: usize) -> (u8, u8) {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let n_gt = self.markers.n_genotypes(marker) as usize;
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        let slice = &self.values[base..base + n_gt];
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        let mut gt = 0usize;
        for a2 in 0..n_alleles {
            for a1 in 0..=a2 {
                if gt == best_idx {
                    return (a1 as u8, a2 as u8);
                }
                gt += 1;
            }
        }
        (0, 0)
    }

    /// Computes expected allele dosages (`0.0..=2.0`) for all alleles at `(marker, sample)`,
    /// matching `VcfRecBuilder.addSampleData(gtypeProbs)`.
    pub fn all_dosages(&self, marker: usize, sample: usize, out_dose: &mut [f64]) {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let n_gt = self.markers.n_genotypes(marker) as usize;
        debug_assert_eq!(out_dose.len(), n_alleles);
        out_dose.fill(0.0);
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        let slice = &self.values[base..base + n_gt];
        let sum: f64 = slice.iter().map(|&v| v as f64).sum();
        let inv = if sum > 0.0 && sum.is_finite() {
            1.0 / sum
        } else {
            return;
        };
        let mut gt = 0usize;
        for a2 in 0..n_alleles {
            for a1 in 0..=a2 {
                let p = (slice[gt] as f64) * inv;
                out_dose[a1] += p;
                out_dose[a2] += p;
                gt += 1;
            }
        }
    }

    /// Computes expected ALT dosage (`0.0..=2.0`) for a biallelic marker.
    pub fn alt_dosage(&self, marker: usize, sample: usize) -> f64 {
        let n_gt = self.markers.n_genotypes(marker) as usize;
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        let slice = &self.values[base..base + n_gt];
        let sum: f64 = slice.iter().map(|&v| v as f64).sum();
        if sum <= 0.0 || !sum.is_finite() {
            return 0.0;
        }
        if n_gt == 3 {
            ((slice[1] as f64) + 2.0 * (slice[2] as f64)) / sum
        } else {
            let n_alleles = self.markers.n_alleles(marker) as usize;
            let mut dose = vec![0.0f64; n_alleles];
            self.all_dosages(marker, sample, &mut dose);
            if n_alleles > 1 { dose[1] } else { 0.0 }
        }
    }
}

/// Accumulates a single sample's `gt_probs` into its pre-sliced `GenotypeValues` buffer.
pub fn add_into_sample_slice(
    markers: &MarkerTable,
    dst: &mut [f32],
    probs: &[f64],
    reversed: bool,
) {
    if !reversed {
        debug_assert_eq!(dst.len(), probs.len());
        for (d, &p) in dst.iter_mut().zip(probs.iter()) {
            *d += p as f32;
        }
    } else {
        let n_markers = markers.len();
        let mut src_off = 0usize;
        for m_rev in 0..n_markers {
            let m_fwd = n_markers - 1 - m_rev;
            let n_gt = markers.n_genotypes(m_fwd) as usize;
            let dst_off = markers.cum_genotypes(m_fwd) as usize;
            for gt in 0..n_gt {
                dst[dst_off + gt] += probs[src_off + gt] as f32;
            }
            src_off += n_gt;
        }
    }
}
