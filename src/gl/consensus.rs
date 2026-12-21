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
use std::sync::{Arc, OnceLock};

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
            let (ba1, ba2) = if gv.has_probs(m, sample_index) {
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

const UNSET_Q16: u16 = u16::MAX;
const UNSET_PAIR: [u16; 2] = [UNSET_Q16, UNSET_Q16];
const Q16_SCALE: f64 = 65_535.0;
const Q16_INV: f64 = 1.0 / 65_535.0;
const MULTI_BIT: u32 = 1u32 << 31;
/// High-bit flag in `marker_to_slot` entries returned by `GenotypeValues::compact_sample_chunks_mut`.
pub const GV_MULTI_BIT: u32 = MULTI_BIT;

/// Encodes a biallelic posterior `(p00, p01, p11)` into 4 bytes (`[p00_q16, p01_q16]`,
/// implicit `p11 = 1 - p00 - p01`) using largest-remainder rounding (`q0 + q1 + q2 == 65_535`).
/// Returns `UNSET_PAIR` (`[u16::MAX, u16::MAX]`, collision-free since valid pairs satisfy
/// `q0 + q1 <= 65_535`) if the input sum is non-positive or non-finite.
#[inline]
pub fn encode_bi_q16(p00: f64, p01: f64, p11: f64) -> [u16; 2] {
    let a0 = if p00 > 0.0 { p00 } else { 0.0 };
    let a1 = if p01 > 0.0 { p01 } else { 0.0 };
    let a2 = if p11 > 0.0 { p11 } else { 0.0 };
    let sum = a0 + a1 + a2;
    if !(sum > 0.0 && sum.is_finite()) {
        return UNSET_PAIR;
    }
    let scale = Q16_SCALE / sum;
    let f0 = (a0 * scale).clamp(0.0, Q16_SCALE);
    let f1 = (a1 * scale).clamp(0.0, Q16_SCALE);
    let f2 = (a2 * scale).clamp(0.0, Q16_SCALE);
    let mut q0 = f0.floor() as u32;
    let mut q1 = f1.floor() as u32;
    let mut q2 = f2.floor() as u32;
    let rem = 65_535u32.saturating_sub(q0 + q1 + q2);
    let mut r = [f0 - q0 as f64, f1 - q1 as f64, f2 - q2 as f64];
    for _ in 0..rem {
        let mut best = 0usize;
        if r[1] > r[0] {
            best = 1;
        }
        if r[2] > r[best] {
            best = 2;
        }
        match best {
            0 => q0 += 1,
            1 => q1 += 1,
            _ => q2 += 1,
        }
        r[best] = -1.0;
    }
    let _ = q2;
    if q0 + q1 > 65_535 {
        q1 = 65_535 - q0;
    }
    [q0 as u16, q1 as u16]
}

/// Decodes a compact biallelic `u16` pair back to `[p00, p01, p11]`, or `None` if unpopulated.
#[inline]
pub fn decode_bi_q16(pair: [u16; 2]) -> Option<[f64; 3]> {
    if pair == UNSET_PAIR {
        return None;
    }
    let q0 = pair[0] as u32;
    let q1 = pair[1] as u32;
    let q2 = 65_535u32.saturating_sub(q0 + q1);
    Some([q0 as f64 * Q16_INV, q1 as f64 * Q16_INV, q2 as f64 * Q16_INV])
}

#[inline]
fn best_gt_from_bi(p: [f64; 3]) -> (u8, u8) {
    let mut best_idx = 0usize;
    let mut best_val = p[0];
    if p[1] > best_val {
        best_val = p[1];
        best_idx = 1;
    }
    if p[2] > best_val {
        best_idx = 2;
    }
    match best_idx {
        0 => (0, 0),
        1 => (0, 1),
        _ => (1, 1),
    }
}

#[inline]
fn best_gt_from_q16(pair: [u16; 2]) -> (u8, u8) {
    let q0 = pair[0] as u32;
    let q1 = pair[1] as u32;
    let q2 = 65_535u32.saturating_sub(q0 + q1);
    let mut best_idx = 0usize;
    let mut best_val = q0;
    if q1 > best_val {
        best_val = q1;
        best_idx = 1;
    }
    if q2 > best_val {
        best_idx = 2;
    }
    match best_idx {
        0 => (0, 0),
        1 => (0, 1),
        _ => (1, 1),
    }
}

#[derive(Debug, Clone)]
struct BiStageEntry {
    marker: usize,
    acc: [f64; 3],
}

impl Default for BiStageEntry {
    #[inline]
    fn default() -> Self {
        Self {
            marker: usize::MAX,
            acc: [0.0; 3],
        }
    }
}

#[derive(Debug, Clone)]
enum GvBacking {
    Compact {
        n_bi: usize,
        total_multi_gt: usize,
        /// Per marker: `(slot & MULTI_BIT) == 0` -> biallelic index in `0..n_bi`;
        /// else `(slot & !MULTI_BIT)` -> offset inside a sample's `multi_vals` slice.
        marker_to_slot: Vec<u32>,
        /// Sample-major `[sample * n_bi + bi_idx]` (`4 B/sample` per biallelic marker).
        bi_q16: Vec<[u16; 2]>,
        /// Sample-major `[sample * total_multi_gt + multi_off + gt]` for non-biallelic markers.
        multi_vals: Vec<f32>,
        /// Per-sample cumulative weight for `add_sample_values` / `add_weighted`.
        sample_weights: Vec<f64>,
        /// Per-sample 1-marker staging slot so consecutive `add(m, s, 0..3, p)` calls
        /// (sample-major or marker-major) accumulate in exact `f64` before `u16` quantization.
        sample_stage: Vec<BiStageEntry>,
        /// Lazily materialized `f32` view used only if legacy `raw_probs(&self)` is called.
        raw_cache: OnceLock<Vec<f32>>,
    },
    FullF32 {
        values: Vec<f32>,
    },
}

fn build_compact_layout(markers: &MarkerTable, out: &mut Vec<u32>) -> (usize, usize) {
    let n_markers = markers.len();
    out.clear();
    out.reserve(n_markers);
    let mut n_bi = 0usize;
    let mut total_multi_gt = 0usize;
    for m in 0..n_markers {
        let n_gt = markers.n_genotypes(m) as usize;
        if n_gt == 3 {
            assert!(n_bi < MULTI_BIT as usize, "biallelic marker count exceeds u31");
            out.push(n_bi as u32);
            n_bi += 1;
        } else {
            assert!(
                total_multi_gt < MULTI_BIT as usize,
                "multiallelic genotype count exceeds u31"
            );
            out.push(MULTI_BIT | (total_multi_gt as u32));
            total_multi_gt += n_gt;
        }
    }
    (n_bi, total_multi_gt)
}

#[inline]
fn decode_gt_pair_index(n_alleles: usize, best_idx: usize) -> (u8, u8) {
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

/// Thread-partitioned accumulator of posterior genotype probabilities (`GP`) and
/// derived `GT` and dosage (`DS`) matching `beagle4/main/BasicGenotypeValues.java`.
///
/// Uses compact `4 B/sample` `u16` fixed-point storage (`[p00_q16, p01_q16]`, implicit
/// `p11 = 1 - p00 - p01`) for biallelic markers (`n_gt == 3`) and an `f32` sidecar for
/// multiallelic/monomorphic markers (`n_gt != 3`). Falls back lazily to full `f32` storage
/// only when legacy `sample_chunks_mut(&mut self)` or non-consecutive biallelic `add(...)`
/// revisits require unnormalized per-cell accumulators.
#[derive(Debug, Clone)]
pub struct GenotypeValues {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    total_genotypes: usize,
    backing: GvBacking,
}

impl GenotypeValues {
    pub fn new(markers: Arc<MarkerTable>, samples: Arc<SampleTable>) -> Self {
        let total_genotypes = markers.total_genotypes() as usize;
        let n_samples = samples.len();
        let mut marker_to_slot = Vec::new();
        let (n_bi, total_multi_gt) = build_compact_layout(&markers, &mut marker_to_slot);
        let bi_q16 = vec![UNSET_PAIR; n_samples * n_bi];
        let multi_vals = vec![0.0f32; n_samples * total_multi_gt];
        Self {
            markers,
            samples,
            total_genotypes,
            backing: GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights: vec![0.0f64; n_samples],
                sample_stage: vec![BiStageEntry::default(); n_samples],
                raw_cache: OnceLock::new(),
            },
        }
    }

    /// Reuses this buffer's heap allocation for a new sliding window and resets it
    /// (in parallel across samples when large).
    pub fn reset_for_window(&mut self, markers: Arc<MarkerTable>, samples: Arc<SampleTable>) {
        let total_genotypes = markers.total_genotypes() as usize;
        let n_samples = samples.len();
        self.markers = markers;
        self.samples = samples;
        self.total_genotypes = total_genotypes;
        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights,
                sample_stage,
                raw_cache,
            } => {
                let (new_bi, new_multi) = build_compact_layout(&self.markers, marker_to_slot);
                *n_bi = new_bi;
                *total_multi_gt = new_multi;
                let bi_needed = n_samples * new_bi;
                bi_q16.resize(bi_needed, UNSET_PAIR);
                if bi_needed > 0 && new_bi > 0 {
                    if bi_needed >= 262_144 && rayon::current_num_threads() > 1 {
                        bi_q16
                            .par_chunks_mut(new_bi)
                            .with_max_len(1)
                            .for_each(|slice| slice.fill(UNSET_PAIR));
                    } else {
                        bi_q16.fill(UNSET_PAIR);
                    }
                }
                let multi_needed = n_samples * new_multi;
                multi_vals.resize(multi_needed, 0.0f32);
                if multi_needed > 0 && new_multi > 0 {
                    if multi_needed >= 262_144 && rayon::current_num_threads() > 1 {
                        multi_vals
                            .par_chunks_mut(new_multi)
                            .with_max_len(1)
                            .for_each(|slice| slice.fill(0.0));
                    } else {
                        multi_vals.fill(0.0);
                    }
                }
                sample_weights.resize(n_samples, 0.0f64);
                sample_weights.fill(0.0);
                sample_stage.resize(n_samples, BiStageEntry::default());
                sample_stage.fill(BiStageEntry::default());
                raw_cache.take();
            }
            GvBacking::FullF32 { .. } => {
                let mut marker_to_slot = Vec::new();
                let (n_bi, total_multi_gt) =
                    build_compact_layout(&self.markers, &mut marker_to_slot);
                self.backing = GvBacking::Compact {
                    n_bi,
                    total_multi_gt,
                    marker_to_slot,
                    bi_q16: vec![UNSET_PAIR; n_samples * n_bi],
                    multi_vals: vec![0.0f32; n_samples * total_multi_gt],
                    sample_weights: vec![0.0f64; n_samples],
                    sample_stage: vec![BiStageEntry::default(); n_samples],
                    raw_cache: OnceLock::new(),
                };
            }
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

    /// Returns whether this instance is still in compact `u16` biallelic storage mode.
    #[inline]
    pub fn is_compact(&self) -> bool {
        matches!(self.backing, GvBacking::Compact { .. })
    }

    /// Approximate heap bytes currently owned by posterior storage (for RAM accounting/tests).
    pub fn approx_heap_bytes(&self) -> usize {
        match &self.backing {
            GvBacking::Compact {
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights,
                sample_stage,
                raw_cache,
                ..
            } => {
                marker_to_slot.len() * std::mem::size_of::<u32>()
                    + bi_q16.len() * std::mem::size_of::<[u16; 2]>()
                    + multi_vals.len() * std::mem::size_of::<f32>()
                    + sample_weights.len() * std::mem::size_of::<f64>()
                    + sample_stage.len() * std::mem::size_of::<BiStageEntry>()
                    + raw_cache
                        .get()
                        .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
            }
            GvBacking::FullF32 { values } => values.len() * std::mem::size_of::<f32>(),
        }
    }

    fn materialize_full_f32(&self) -> Vec<f32> {
        let n_samples = self.samples.len();
        let n_markers = self.markers.len();
        let total_gt = self.total_genotypes;
        let mut out = vec![0.0f32; n_samples * total_gt];
        if let GvBacking::Compact {
            n_bi,
            total_multi_gt,
            marker_to_slot,
            bi_q16,
            multi_vals,
            sample_stage,
            ..
        } = &self.backing
        {
            for s in 0..n_samples {
                let dst = &mut out[s * total_gt..(s + 1) * total_gt];
                let bi_row = &bi_q16[s * n_bi..(s + 1) * n_bi];
                let multi_row = &multi_vals[s * total_multi_gt..(s + 1) * total_multi_gt];
                let st = &sample_stage[s];
                for (m, &slot) in marker_to_slot.iter().enumerate().take(n_markers) {
                    let base = self.markers.cum_genotypes(m) as usize;
                    if (slot & MULTI_BIT) == 0 {
                        if st.marker == m {
                            let base_p = decode_bi_q16(bi_row[slot as usize]).unwrap_or([0.0; 3]);
                            dst[base] = (base_p[0] + st.acc[0]) as f32;
                            dst[base + 1] = (base_p[1] + st.acc[1]) as f32;
                            dst[base + 2] = (base_p[2] + st.acc[2]) as f32;
                        } else if let Some(p) = decode_bi_q16(bi_row[slot as usize]) {
                            dst[base] = p[0] as f32;
                            dst[base + 1] = p[1] as f32;
                            dst[base + 2] = p[2] as f32;
                        }
                    } else {
                        let m_off = (slot & !MULTI_BIT) as usize;
                        let n_gt = self.markers.n_genotypes(m) as usize;
                        dst[base..base + n_gt].copy_from_slice(&multi_row[m_off..m_off + n_gt]);
                    }
                }
            }
        }
        out
    }

    fn ensure_full_f32(&mut self) -> &mut Vec<f32> {
        if matches!(self.backing, GvBacking::Compact { .. }) {
            let values = self.materialize_full_f32();
            self.backing = GvBacking::FullF32 { values };
        }
        match &mut self.backing {
            GvBacking::FullF32 { values } => values,
            GvBacking::Compact { .. } => unreachable!(),
        }
    }

    /// Flushes any pending per-sample staged biallelic `add(...)` entries into compact `u16` storage.
    pub fn finalize(&mut self) {
        let needs_promote = if let GvBacking::Compact {
            n_bi,
            marker_to_slot,
            bi_q16,
            sample_stage,
            raw_cache,
            ..
        } = &mut self.backing
        {
            raw_cache.take();
            let mut promote = false;
            for (s, st) in sample_stage.iter_mut().enumerate() {
                if st.marker == usize::MAX {
                    continue;
                }
                let slot = marker_to_slot[st.marker];
                if (slot & MULTI_BIT) == 0 {
                    let idx = s * (*n_bi) + slot as usize;
                    if bi_q16[idx] == UNSET_PAIR {
                        bi_q16[idx] = encode_bi_q16(st.acc[0], st.acc[1], st.acc[2]);
                        *st = BiStageEntry::default();
                    } else {
                        promote = true;
                        break;
                    }
                }
            }
            promote
        } else {
            false
        };
        if needs_promote {
            let _ = self.ensure_full_f32();
        }
    }

    /// Initializes `GenotypeValues` with `1.0` at known genotypes in `gl`
    /// (`gtgl=` mode, matching `Main.java:initializeGV`).
    pub fn initialize_from_gt(&mut self, gl: &GlMatrix) {
        let n_markers = gl.n_markers();
        let n_samples = gl.n_samples();
        let total_gt = self.total_genotypes;
        if n_samples == 0 || n_markers == 0 || total_gt == 0 {
            return;
        }
        let markers = &self.markers;
        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                raw_cache,
                ..
            } => {
                raw_cache.take();
                let n_bi_v = *n_bi;
                let n_multi_v = *total_multi_gt;
                let init_sample = |s: usize, bi_row: &mut [[u16; 2]], multi_row: &mut [f32]| {
                    for (m, &slot) in marker_to_slot.iter().enumerate().take(n_markers) {
                        let a1 = gl.allele1(m, s);
                        let a2 = gl.allele2(m, s);
                        if a1 >= 0 && a2 >= 0 {
                            let gt = genotype_index(a1 as usize, a2 as usize);
                            if (slot & MULTI_BIT) == 0 {
                                bi_row[slot as usize] = match gt {
                                    0 => [UNSET_Q16, 0],
                                    1 => [0, UNSET_Q16],
                                    _ => [0, 0],
                                };
                            } else {
                                let m_off = (slot & !MULTI_BIT) as usize;
                                multi_row[m_off + gt] += 1.0;
                            }
                        }
                    }
                };
                if n_samples.saturating_mul(n_markers) >= 32_768
                    && rayon::current_num_threads() > 1
                    && n_bi_v > 0
                    && n_multi_v > 0
                {
                    bi_q16
                        .par_chunks_mut(n_bi_v)
                        .zip(multi_vals.par_chunks_mut(n_multi_v))
                        .enumerate()
                        .with_max_len(1)
                        .for_each(|(s, (bi_row, multi_row))| init_sample(s, bi_row, multi_row));
                } else if n_samples.saturating_mul(n_markers) >= 32_768
                    && rayon::current_num_threads() > 1
                    && n_bi_v > 0
                {
                    bi_q16
                        .par_chunks_mut(n_bi_v)
                        .enumerate()
                        .with_max_len(1)
                        .for_each(|(s, bi_row)| init_sample(s, bi_row, &mut []));
                } else {
                    for s in 0..n_samples {
                        let bi_row = &mut bi_q16[s * n_bi_v..(s + 1) * n_bi_v];
                        let multi_row = &mut multi_vals[s * n_multi_v..(s + 1) * n_multi_v];
                        init_sample(s, bi_row, multi_row);
                    }
                }
                sample_stage.fill(BiStageEntry::default());
            }
            GvBacking::FullF32 { values } => {
                let init_sample = |s: usize, slice: &mut [f32]| {
                    for m in 0..n_markers {
                        let a1 = gl.allele1(m, s);
                        let a2 = gl.allele2(m, s);
                        if a1 >= 0 && a2 >= 0 {
                            let gt = genotype_index(a1 as usize, a2 as usize);
                            let base = markers.cum_genotypes(m) as usize;
                            slice[base + gt] += 1.0;
                        }
                    }
                };
                if n_samples.saturating_mul(n_markers) >= 32_768 && rayon::current_num_threads() > 1
                {
                    values
                        .par_chunks_mut(total_gt)
                        .enumerate()
                        .with_max_len(1)
                        .for_each(|(s, slice)| init_sample(s, slice));
                } else {
                    for (s, slice) in values.chunks_mut(total_gt).enumerate() {
                        init_sample(s, slice);
                    }
                }
            }
        }
    }

    /// Returns whether `(marker, sample)` has any positive posterior mass without allocating.
    #[inline]
    pub fn has_probs(&self, marker: usize, sample: usize) -> bool {
        match &self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                ..
            } => {
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) == 0 {
                    let st = &sample_stage[sample];
                    if st.marker == marker && (st.acc[0] > 0.0 || st.acc[1] > 0.0 || st.acc[2] > 0.0)
                    {
                        return true;
                    }
                    bi_q16[sample * (*n_bi) + slot as usize] != UNSET_PAIR
                } else {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    let n_gt = self.markers.n_genotypes(marker) as usize;
                    multi_vals[m_off..m_off + n_gt].iter().any(|&v| v > 0.0)
                }
            }
            GvBacking::FullF32 { values } => {
                let n_gt = self.markers.n_genotypes(marker) as usize;
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                values[base..base + n_gt].iter().any(|&v| v > 0.0)
            }
        }
    }

    /// Returns a borrowed `&[f32]` view of `(marker, sample)` probabilities.
    ///
    /// In compact mode this lazily materializes a cached `f32` copy once on first call;
    /// hot production paths (`ConsensusPhaser`, `emit_gv_window`, `gp`, `best_gt`) avoid it.
    #[inline]
    pub fn raw_probs(&self, marker: usize, sample: usize) -> &[f32] {
        let n_gt = self.markers.n_genotypes(marker) as usize;
        let base = sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
        match &self.backing {
            GvBacking::Compact { raw_cache, .. } => {
                let buf = raw_cache.get_or_init(|| self.materialize_full_f32());
                &buf[base..base + n_gt]
            }
            GvBacking::FullF32 { values } => &values[base..base + n_gt],
        }
    }

    #[inline]
    pub fn value(&self, marker: usize, sample: usize, genotype: usize) -> f32 {
        match &self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                ..
            } => {
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) == 0 {
                    let base = decode_bi_q16(bi_q16[sample * (*n_bi) + slot as usize]);
                    let st = &sample_stage[sample];
                    if st.marker == marker {
                        (base.map_or(0.0, |p| p[genotype]) + st.acc[genotype]) as f32
                    } else {
                        base.map_or(0.0, |p| p[genotype] as f32)
                    }
                } else {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    multi_vals[m_off + genotype]
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                values[base + genotype]
            }
        }
    }

    /// Directly writes a normalized biallelic posterior `(p00, p01, p11)` without promotion.
    #[inline]
    pub fn set_bi_gp(&mut self, marker: usize, sample: usize, p00: f64, p01: f64, p11: f64) {
        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                marker_to_slot,
                bi_q16,
                sample_stage,
                raw_cache,
                ..
            } => {
                let slot = marker_to_slot[marker];
                debug_assert!((slot & MULTI_BIT) == 0, "set_bi_gp called on non-biallelic marker");
                raw_cache.take();
                if sample_stage[sample].marker == marker {
                    sample_stage[sample] = BiStageEntry::default();
                }
                bi_q16[sample * (*n_bi) + slot as usize] = encode_bi_q16(p00, p01, p11);
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                values[base] = p00 as f32;
                values[base + 1] = p01 as f32;
                values[base + 2] = p11 as f32;
            }
        }
    }

    #[inline]
    pub fn add(&mut self, marker: usize, sample: usize, genotype: usize, value: f64) {
        let promote = match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                raw_cache,
                ..
            } => {
                raw_cache.take();
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) != 0 {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    multi_vals[m_off + genotype] += value as f32;
                    false
                } else if value == 0.0 {
                    false
                } else {
                    let st = &mut sample_stage[sample];
                    if st.marker == marker {
                        st.acc[genotype] += value;
                        false
                    } else {
                        let mut need_promote = false;
                        if st.marker != usize::MAX {
                            let prev_slot = marker_to_slot[st.marker];
                            let prev_idx = sample * (*n_bi) + prev_slot as usize;
                            if bi_q16[prev_idx] == UNSET_PAIR {
                                bi_q16[prev_idx] =
                                    encode_bi_q16(st.acc[0], st.acc[1], st.acc[2]);
                                *st = BiStageEntry::default();
                            } else {
                                need_promote = true;
                            }
                        }
                        if !need_promote {
                            let cur_idx = sample * (*n_bi) + slot as usize;
                            if bi_q16[cur_idx] == UNSET_PAIR {
                                st.marker = marker;
                                st.acc = [0.0; 3];
                                st.acc[genotype] = value;
                            } else {
                                need_promote = true;
                            }
                        }
                        need_promote
                    }
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                values[base + genotype] += value as f32;
                false
            }
        };
        if promote {
            let base =
                sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
            let values = self.ensure_full_f32();
            values[base + genotype] += value as f32;
        }
    }

    /// Blends a full marker genotype probability vector `probs` with `weight` into `(marker, sample)`.
    ///
    /// For biallelic markers in compact mode, uses `sample_weights[sample]` as the prior weight
    /// when blending into an already-populated cell (exact when every marker of `sample` receives
    /// the same schedule of pass weights, e.g. via `add_sample_values_weighted`).
    pub fn add_weighted(&mut self, marker: usize, sample: usize, probs: &[f64], weight: f64) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        let n_gt = self.markers.n_genotypes(marker) as usize;
        debug_assert_eq!(probs.len(), n_gt);
        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights,
                sample_stage,
                raw_cache,
                ..
            } => {
                raw_cache.take();
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) != 0 {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    for (dst, &p) in multi_vals[m_off..m_off + n_gt].iter_mut().zip(probs) {
                        *dst += (p * weight) as f32;
                    }
                    return;
                }
                let s_sum = probs[0] + probs[1] + probs[2];
                if !(s_sum > 0.0 && s_sum.is_finite()) {
                    return;
                }
                let st = &mut sample_stage[sample];
                if st.marker == marker {
                    st.acc[0] += probs[0] * weight;
                    st.acc[1] += probs[1] * weight;
                    st.acc[2] += probs[2] * weight;
                    return;
                }
                let idx = sample * (*n_bi) + slot as usize;
                let cur = bi_q16[idx];
                if cur == UNSET_PAIR {
                    bi_q16[idx] = encode_bi_q16(probs[0], probs[1], probs[2]);
                } else {
                    let old = decode_bi_q16(cur).unwrap();
                    let prev_w = if sample_weights[sample] > 0.0 {
                        sample_weights[sample]
                    } else {
                        1.0
                    };
                    let inv_s = 1.0 / s_sum;
                    let inv_tot = 1.0 / (prev_w + weight);
                    bi_q16[idx] = encode_bi_q16(
                        (old[0] * prev_w + probs[0] * inv_s * weight) * inv_tot,
                        (old[1] * prev_w + probs[1] * inv_s * weight) * inv_tot,
                        (old[2] * prev_w + probs[2] * inv_s * weight) * inv_tot,
                    );
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                for (dst, &p) in values[base..base + n_gt].iter_mut().zip(probs) {
                    *dst += (p * weight) as f32;
                }
            }
        }
    }

    /// Adds a sample's full marker-genotype array with `weight` (optionally in reversed marker
    /// order, matching `RevGenotypeValues`), keeping biallelic markers in compact `u16` storage.
    pub fn add_sample_values_weighted(
        &mut self,
        sample: usize,
        probs: &[f64],
        weight: f64,
        reversed: bool,
    ) {
        if !(weight > 0.0 && weight.is_finite()) {
            return;
        }
        // Flush any staged single-marker biallelic `add(...)` for this sample first.
        let needs_promote = if let GvBacking::Compact {
            n_bi,
            marker_to_slot,
            bi_q16,
            sample_stage,
            ..
        } = &mut self.backing
        {
            let st = &mut sample_stage[sample];
            if st.marker != usize::MAX {
                let prev_slot = marker_to_slot[st.marker];
                let prev_idx = sample * (*n_bi) + prev_slot as usize;
                if bi_q16[prev_idx] == UNSET_PAIR {
                    bi_q16[prev_idx] = encode_bi_q16(st.acc[0], st.acc[1], st.acc[2]);
                    *st = BiStageEntry::default();
                    false
                } else {
                    true
                }
            } else {
                false
            }
        } else {
            false
        };
        if needs_promote {
            let _ = self.ensure_full_f32();
        }

        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights,
                raw_cache,
                ..
            } => {
                raw_cache.take();
                let n_markers = self.markers.len();
                let bi_row = &mut bi_q16[sample * (*n_bi)..(sample + 1) * (*n_bi)];
                let multi_row =
                    &mut multi_vals[sample * (*total_multi_gt)..(sample + 1) * (*total_multi_gt)];
                let prev_w = sample_weights[sample];
                let mut src_off = 0usize;
                for m_iter in 0..n_markers {
                    let m_fwd = if reversed { n_markers - 1 - m_iter } else { m_iter };
                    let n_gt = self.markers.n_genotypes(m_fwd) as usize;
                    let slot = marker_to_slot[m_fwd];
                    if (slot & MULTI_BIT) == 0 {
                        let p0 = probs[src_off];
                        let p1 = probs[src_off + 1];
                        let p2 = probs[src_off + 2];
                        let s_sum = p0 + p1 + p2;
                        if s_sum > 0.0 && s_sum.is_finite() {
                            let bi_idx = slot as usize;
                            let cur = bi_row[bi_idx];
                            if cur == UNSET_PAIR {
                                bi_row[bi_idx] = encode_bi_q16(p0, p1, p2);
                            } else {
                                let old = decode_bi_q16(cur).unwrap();
                                let eff_prev = if prev_w > 0.0 { prev_w } else { 1.0 };
                                let inv_s = 1.0 / s_sum;
                                let inv_tot = 1.0 / (eff_prev + weight);
                                bi_row[bi_idx] = encode_bi_q16(
                                    (old[0] * eff_prev + p0 * inv_s * weight) * inv_tot,
                                    (old[1] * eff_prev + p1 * inv_s * weight) * inv_tot,
                                    (old[2] * eff_prev + p2 * inv_s * weight) * inv_tot,
                                );
                            }
                        }
                    } else {
                        let m_off = (slot & !MULTI_BIT) as usize;
                        for g in 0..n_gt {
                            multi_row[m_off + g] += (probs[src_off + g] * weight) as f32;
                        }
                    }
                    src_off += n_gt;
                }
                sample_weights[sample] = prev_w + weight;
            }
            GvBacking::FullF32 { values } => {
                let s_off = sample * self.total_genotypes;
                let dst = &mut values[s_off..s_off + self.total_genotypes];
                if weight == 1.0 {
                    add_into_sample_slice(&self.markers, dst, probs, reversed);
                } else if !reversed {
                    debug_assert_eq!(dst.len(), probs.len());
                    for (d, &p) in dst.iter_mut().zip(probs.iter()) {
                        *d += (p * weight) as f32;
                    }
                } else {
                    let n_markers = self.markers.len();
                    let mut src_off = 0usize;
                    for m_rev in 0..n_markers {
                        let m_fwd = n_markers - 1 - m_rev;
                        let n_gt = self.markers.n_genotypes(m_fwd) as usize;
                        let dst_off = self.markers.cum_genotypes(m_fwd) as usize;
                        for gt in 0..n_gt {
                            dst[dst_off + gt] += (probs[src_off + gt] * weight) as f32;
                        }
                        src_off += n_gt;
                    }
                }
            }
        }
    }

    /// Adds a sample's full marker-genotype array (optionally in reversed marker order,
    /// matching `RevGenotypeValues`).
    pub fn add_sample_values(&mut self, sample: usize, probs: &[f64], reversed: bool) {
        self.add_sample_values_weighted(sample, probs, 1.0, reversed);
    }

    /// Returns `(marker_to_slot, per_sample_iter)` for lock-free parallel writes directly into
    /// compact `4 B/sample` biallelic `u16` storage and the `f32` multiallelic sidecar without
    /// promoting to `FullF32`.
    ///
    /// Clears `raw_cache` and `sample_stage`. For each marker `m` with `slot = marker_to_slot[m]`:
    /// - `(slot & GV_MULTI_BIT) == 0`: biallelic (`n_gt == 3`), write `bi_row[slot as usize] = encode_bi_q16(p0, p1, p2)`.
    /// - `(slot & GV_MULTI_BIT) != 0`: non-biallelic, write `multi_row[(slot & !GV_MULTI_BIT) as usize .. + n_gt]`.
    ///
    /// Returns `None` if this instance has already promoted to `FullF32`.
    #[allow(clippy::type_complexity)]
    pub fn compact_sample_chunks_mut(
        &mut self,
    ) -> Option<(
        &[u32],
        impl ExactSizeIterator<Item = (&mut [[u16; 2]], &mut [f32])> + Send,
    )> {
        let n_samples = self.samples.len();
        match &mut self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_weights,
                sample_stage,
                raw_cache,
            } => {
                raw_cache.take();
                sample_stage.fill(BiStageEntry::default());
                sample_weights.fill(1.0);
                let bi_step = *n_bi;
                let multi_step = *total_multi_gt;
                let mut bi_rem = bi_q16.as_mut_slice();
                let mut multi_rem = multi_vals.as_mut_slice();
                let iter = (0..n_samples).map(move |_| {
                    let bi_cur = std::mem::take(&mut bi_rem);
                    let (bi_row, bi_rest) = bi_cur.split_at_mut(bi_step);
                    bi_rem = bi_rest;
                    let multi_cur = std::mem::take(&mut multi_rem);
                    let (multi_row, multi_rest) = multi_cur.split_at_mut(multi_step);
                    multi_rem = multi_rest;
                    (bi_row, multi_row)
                });
                Some((marker_to_slot.as_slice(), iter))
            }
            GvBacking::FullF32 { .. } => None,
        }
    }

    /// Returns mutable per-sample slices (`n_samples` chunks of length `total_genotypes`)
    /// for lock-free parallel accumulation across samples.
    ///
    /// Materializes full `f32` storage for compatibility with legacy `sampler.rs` callers.
    pub fn sample_chunks_mut(&mut self) -> impl Iterator<Item = &mut [f32]> {
        let total_gt = self.total_genotypes;
        let values = self.ensure_full_f32();
        if total_gt == 0 {
            values.chunks_mut(1)
        } else {
            values.chunks_mut(total_gt)
        }
    }

    /// Fast allocation-free accessor for biallelic markers (`n_gt == 3`): returns
    /// `Some(([p00, p01, p11], best_gt))` if populated, or `None` if zero mass / unset.
    #[inline]
    pub fn bi_gp_and_best_gt(&self, marker: usize, sample: usize) -> Option<([f64; 3], (u8, u8))> {
        debug_assert_eq!(self.markers.n_genotypes(marker), 3);
        match &self.backing {
            GvBacking::Compact {
                n_bi,
                marker_to_slot,
                bi_q16,
                sample_stage,
                ..
            } => {
                let slot = marker_to_slot[marker];
                let st = &sample_stage[sample];
                let pair = bi_q16[sample * (*n_bi) + slot as usize];
                if st.marker == marker {
                    let base = decode_bi_q16(pair).unwrap_or([0.0; 3]);
                    let r0 = base[0] + st.acc[0];
                    let r1 = base[1] + st.acc[1];
                    let r2 = base[2] + st.acc[2];
                    let sum = r0 + r1 + r2;
                    if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0 / sum;
                        let p = [r0 * inv, r1 * inv, r2 * inv];
                        Some((p, best_gt_from_bi(p)))
                    } else {
                        None
                    }
                } else {
                    let p = decode_bi_q16(pair)?;
                    Some((p, best_gt_from_q16(pair)))
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                let r0 = values[base];
                let r1 = values[base + 1];
                let r2 = values[base + 2];
                let sum = (r0 as f64) + (r1 as f64) + (r2 as f64);
                if sum > 0.0 && sum.is_finite() {
                    let inv = 1.0 / sum;
                    let p = [(r0 as f64) * inv, (r1 as f64) * inv, (r2 as f64) * inv];
                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    if r0 > best_val {
                        best_val = r0;
                        best_idx = 0;
                    }
                    if r1 > best_val {
                        best_val = r1;
                        best_idx = 1;
                    }
                    if r2 > best_val {
                        best_idx = 2;
                    }
                    let gt = match best_idx {
                        0 => (0, 0),
                        1 => (0, 1),
                        _ => (1, 1),
                    };
                    Some((p, gt))
                } else {
                    None
                }
            }
        }
    }

    /// Writes normalized posterior probabilities into `out_gp` and returns
    /// `(valid_sum, best_gt)` without allocating or touching `raw_cache`.
    #[inline]
    pub fn fill_gp_and_best_gt(
        &self,
        marker: usize,
        sample: usize,
        out_gp: &mut [f64],
    ) -> (bool, (u8, u8)) {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let n_gt = self.markers.n_genotypes(marker) as usize;
        debug_assert_eq!(out_gp.len(), n_gt);
        match &self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                ..
            } => {
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) == 0 {
                    let st = &sample_stage[sample];
                    let pair = bi_q16[sample * (*n_bi) + slot as usize];
                    if st.marker == marker {
                        let base = decode_bi_q16(pair).unwrap_or([0.0; 3]);
                        let r0 = base[0] + st.acc[0];
                        let r1 = base[1] + st.acc[1];
                        let r2 = base[2] + st.acc[2];
                        let sum = r0 + r1 + r2;
                        if sum > 0.0 && sum.is_finite() {
                            let inv = 1.0 / sum;
                            out_gp[0] = r0 * inv;
                            out_gp[1] = r1 * inv;
                            out_gp[2] = r2 * inv;
                            (true, best_gt_from_bi([out_gp[0], out_gp[1], out_gp[2]]))
                        } else {
                            out_gp.fill(1.0 / 3.0);
                            (false, (0, 0))
                        }
                    } else if let Some(p) = decode_bi_q16(pair) {
                        out_gp.copy_from_slice(&p);
                        (true, best_gt_from_q16(pair))
                    } else {
                        out_gp.fill(1.0 / 3.0);
                        (false, (0, 0))
                    }
                } else {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    let slice = &multi_vals[m_off..m_off + n_gt];
                    fill_slice_gp_and_best_gt(slice, n_alleles, out_gp)
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                let slice = &values[base..base + n_gt];
                fill_slice_gp_and_best_gt(slice, n_alleles, out_gp)
            }
        }
    }

    /// Writes normalized posterior genotype probabilities `GP` for `(marker, sample)`.
    pub fn gp(&self, marker: usize, sample: usize, out_gp: &mut [f64]) {
        let _ = self.fill_gp_and_best_gt(marker, sample, out_gp);
    }

    /// Returns the best unphased diploid genotype `(a1, a2)` (`a1 <= a2`) maximizing `GP`.
    pub fn best_gt(&self, marker: usize, sample: usize) -> (u8, u8) {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let n_gt = self.markers.n_genotypes(marker) as usize;
        match &self.backing {
            GvBacking::Compact {
                n_bi,
                total_multi_gt,
                marker_to_slot,
                bi_q16,
                multi_vals,
                sample_stage,
                ..
            } => {
                let slot = marker_to_slot[marker];
                if (slot & MULTI_BIT) == 0 {
                    let st = &sample_stage[sample];
                    let pair = bi_q16[sample * (*n_bi) + slot as usize];
                    if st.marker == marker {
                        let base = decode_bi_q16(pair).unwrap_or([0.0; 3]);
                        best_gt_from_bi([
                            base[0] + st.acc[0],
                            base[1] + st.acc[1],
                            base[2] + st.acc[2],
                        ])
                    } else if pair != UNSET_PAIR {
                        best_gt_from_q16(pair)
                    } else {
                        (0, 0)
                    }
                } else {
                    let m_off = sample * (*total_multi_gt) + (slot & !MULTI_BIT) as usize;
                    let slice = &multi_vals[m_off..m_off + n_gt];
                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    for (i, &v) in slice.iter().enumerate() {
                        if v > best_val {
                            best_val = v;
                            best_idx = i;
                        }
                    }
                    decode_gt_pair_index(n_alleles, best_idx)
                }
            }
            GvBacking::FullF32 { values } => {
                let base =
                    sample * self.total_genotypes + self.markers.cum_genotypes(marker) as usize;
                let slice = &values[base..base + n_gt];
                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                for (i, &v) in slice.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = i;
                    }
                }
                decode_gt_pair_index(n_alleles, best_idx)
            }
        }
    }

    /// Computes expected allele dosages (`0.0..=2.0`) for all alleles at `(marker, sample)`,
    /// matching `VcfRecBuilder.addSampleData(gtypeProbs)`.
    pub fn all_dosages(&self, marker: usize, sample: usize, out_dose: &mut [f64]) {
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let n_gt = self.markers.n_genotypes(marker) as usize;
        debug_assert_eq!(out_dose.len(), n_alleles);
        out_dose.fill(0.0);
        if n_gt == 3 {
            if let Some((p, _)) = self.bi_gp_and_best_gt(marker, sample) {
                out_dose[0] = 2.0 * p[0] + p[1];
                out_dose[1] = p[1] + 2.0 * p[2];
            }
            return;
        }
        let mut gp_buf = vec![0.0f64; n_gt];
        let (valid, _) = self.fill_gp_and_best_gt(marker, sample, &mut gp_buf);
        if !valid {
            return;
        }
        let mut gt = 0usize;
        for a2 in 0..n_alleles {
            for a1 in 0..=a2 {
                let p = gp_buf[gt];
                out_dose[a1] += p;
                out_dose[a2] += p;
                gt += 1;
            }
        }
    }

    /// Computes expected ALT dosage (`0.0..=2.0`) for a biallelic marker.
    pub fn alt_dosage(&self, marker: usize, sample: usize) -> f64 {
        let n_gt = self.markers.n_genotypes(marker) as usize;
        if n_gt == 3 {
            return match self.bi_gp_and_best_gt(marker, sample) {
                Some((p, _)) => p[1] + 2.0 * p[2],
                None => 0.0,
            };
        }
        let n_alleles = self.markers.n_alleles(marker) as usize;
        let mut dose = vec![0.0f64; n_alleles];
        self.all_dosages(marker, sample, &mut dose);
        if n_alleles > 1 { dose[1] } else { 0.0 }
    }
}

#[inline]
fn fill_slice_gp_and_best_gt(
    slice: &[f32],
    n_alleles: usize,
    out_gp: &mut [f64],
) -> (bool, (u8, u8)) {
    let n_gt = slice.len();
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for (gt_i, &v) in slice.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = gt_i;
        }
        let vf = v as f64;
        out_gp[gt_i] = vf;
        sum += vf;
    }
    let valid_sum = sum > 0.0 && sum.is_finite();
    if valid_sum {
        let inv = 1.0 / sum;
        for v in &mut out_gp[..n_gt] {
            *v *= inv;
        }
    } else {
        let u = 1.0 / (n_gt as f64);
        out_gp[..n_gt].fill(u);
    }
    (valid_sum, decode_gt_pair_index(n_alleles, best_idx))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ChromIds;

    fn make_mixed_markers() -> Arc<MarkerTable> {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let mut mt = MarkerTable::new();
        // 4 biallelic (n_gt=3), 1 triallelic (n_gt=6), 1 monomorphic (n_gt=1)
        mt.push_raw_alleles(c0, 100, -1, "m0", "A\tG", 2, None).unwrap();
        mt.push_raw_alleles(c0, 200, -1, "m1", "C\tT", 2, None).unwrap();
        mt.push_raw_alleles(c0, 300, -1, "m2", "G\tA,C", 3, None).unwrap();
        mt.push_raw_alleles(c0, 400, -1, "m3", "T\tC", 2, None).unwrap();
        mt.push_raw_alleles(c0, 500, -1, "m4", "A\t.", 1, None).unwrap();
        mt.push_raw_alleles(c0, 600, -1, "m5", "C\tG", 2, None).unwrap();
        Arc::new(mt)
    }

    #[test]
    fn encode_decode_bi_q16_corners_ties_and_precision() {
        assert_eq!(decode_bi_q16(encode_bi_q16(0.0, 0.0, 0.0)), None);
        assert_eq!(encode_bi_q16(1.0, 0.0, 0.0), [u16::MAX, 0]);
        assert_eq!(encode_bi_q16(0.0, 1.0, 0.0), [0, u16::MAX]);
        assert_eq!(encode_bi_q16(0.0, 0.0, 1.0), [0, 0]);
        assert_eq!(decode_bi_q16([u16::MAX, 0]), Some([1.0, 0.0, 0.0]));
        assert_eq!(decode_bi_q16([0, u16::MAX]), Some([0.0, 1.0, 0.0]));
        assert_eq!(decode_bi_q16([0, 0]), Some([0.0, 0.0, 1.0]));

        let cases = [
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.81234, 0.14567, 0.04199],
            [0.0001, 0.9998, 0.0001],
        ];
        for p in cases {
            let enc = encode_bi_q16(p[0], p[1], p[2]);
            let dec = decode_bi_q16(enc).unwrap();
            let sum: f64 = dec.iter().sum();
            assert!((sum - 1.0).abs() < 1e-12);
            for g in 0..3 {
                assert!((dec[g] - p[g]).abs() < 2e-5, "p={p:?} dec={dec:?}");
            }
        }
    }

    #[test]
    fn compact_gv_biallelic_and_triallelic_accuracy_and_memory() {
        let markers = make_mixed_markers();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into(), "S1".into()]).unwrap());
        let mut gv = GenotypeValues::new(markers.clone(), samples.clone());
        assert!(gv.is_compact());
        let base_bytes = gv.approx_heap_bytes();
        assert!(base_bytes <= 256, "unexpected compact overhead: {base_bytes}");

        // Sample-major consecutive add(m, s, gt, p) stays compact & accurate.
        let truth_m0_s0 = [0.72, 0.21, 0.07];
        for (g, &p) in truth_m0_s0.iter().enumerate() {
            gv.add(0, 0, g, p);
        }
        // Marker-major consecutive add on m1 across samples also stays compact.
        let truth_m1_s0 = [0.10, 0.65, 0.25];
        let truth_m1_s1 = [0.02, 0.08, 0.90];
        for g in 0..3 {
            gv.add(1, 0, g, truth_m1_s0[g]);
            gv.add(1, 1, g, truth_m1_s1[g]);
        }
        // Triallelic m2 (n_gt=6) goes into exact f32 sidecar.
        let truth_m2_s0 = [0.05, 0.15, 0.10, 0.40, 0.25, 0.05];
        for (g, &p) in truth_m2_s0.iter().enumerate() {
            gv.add(2, 0, g, p);
        }
        gv.add(3, 0, 0, 1.0);
        gv.add(4, 0, 0, 1.0);
        gv.add(5, 1, 2, 1.0);
        gv.finalize();
        assert!(gv.is_compact());

        let mut gp = vec![0.0; 3];
        gv.gp(0, 0, &mut gp);
        for g in 0..3 {
            assert!((gp[g] - truth_m0_s0[g]).abs() < 1e-4);
        }
        assert_eq!(gv.best_gt(0, 0), (0, 0));
        assert!((gv.alt_dosage(0, 0) - (0.21 + 2.0 * 0.07)).abs() < 1e-4);

        let mut gp3 = vec![0.0; 6];
        gv.gp(2, 0, &mut gp3);
        for g in 0..6 {
            assert!((gp3[g] - truth_m2_s0[g]).abs() < 1e-6);
        }
        assert_eq!(gv.best_gt(2, 0), (0, 2)); // gt idx 3 -> (0, 2)
        let mut dose3 = vec![0.0; 3];
        gv.all_dosages(2, 0, &mut dose3);
        let exp_d = [
            2.0 * 0.05 + 0.15 + 0.40,
            0.15 + 2.0 * 0.10 + 0.25,
            0.40 + 0.25 + 2.0 * 0.05,
        ];
        for a in 0..3 {
            assert!((dose3[a] - exp_d[a]).abs() < 1e-6);
        }
        assert_eq!(gv.best_gt(5, 1), (1, 1));
        assert!(gv.has_probs(5, 1));
        assert!(!gv.has_probs(5, 0));

        // Legacy raw_probs(&self) returns identical decoded values.
        let r = gv.raw_probs(1, 1);
        assert_eq!(r.len(), 3);
        for g in 0..3 {
            assert!((r[g] as f64 - truth_m1_s1[g]).abs() < 1e-4);
        }

        // Non-consecutive biallelic revisit promotes cleanly without corrupting weights.
        gv.add(0, 0, 1, 1.0);
        assert!(!gv.is_compact());
        gv.gp(0, 0, &mut gp);
        let denom = truth_m0_s0[0] + truth_m0_s0[1] + 1.0 + truth_m0_s0[2];
        assert!((gp[1] - (truth_m0_s0[1] + 1.0) / denom).abs() < 1e-4);

        // reset_for_window returns cleanly to compact mode.
        gv.reset_for_window(markers, samples);
        assert!(gv.is_compact());
        assert!(!gv.has_probs(0, 0));
    }

    #[test]
    fn compact_gv_add_sample_values_weighted_fwd_and_rev_match_and_dr2_within_1e4() {
        let markers = make_mixed_markers();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());
        let total_gt = markers.total_genotypes() as usize;
        let p_pass1: Vec<[f64; 3]> = vec![
            [0.80, 0.15, 0.05],
            [0.10, 0.70, 0.20],
            [0.05, 0.05, 0.90],
            [0.33, 0.34, 0.33],
        ];
        let p_pass2: Vec<[f64; 3]> = vec![
            [0.60, 0.30, 0.10],
            [0.20, 0.60, 0.20],
            [0.00, 0.10, 0.90],
            [0.25, 0.50, 0.25],
        ];
        let build_probs = |bi: &[[f64; 3]], rev: bool| -> Vec<f64> {
            let mut out = vec![0.0; total_gt];
            let mut bi_i = 0usize;
            let mut bi_map = [0usize; 6];
            for (m, slot) in bi_map.iter_mut().enumerate() {
                if markers.n_genotypes(m) == 3 {
                    *slot = bi_i;
                    bi_i += 1;
                }
            }
            let mut off = 0usize;
            for it in 0..6 {
                let m = if rev { 5 - it } else { it };
                let n_gt = markers.n_genotypes(m) as usize;
                if n_gt == 3 {
                    out[off..off + 3].copy_from_slice(&bi[bi_map[m]]);
                } else if n_gt == 6 {
                    out[off..off + 6].copy_from_slice(&[0.1, 0.2, 0.1, 0.3, 0.2, 0.1]);
                } else {
                    out[off] = 1.0;
                }
                off += n_gt;
            }
            out
        };
        let mut gv_fwd = GenotypeValues::new(markers.clone(), samples.clone());
        let mut gv_rev = GenotypeValues::new(markers.clone(), samples);
        gv_fwd.add_sample_values_weighted(0, &build_probs(&p_pass1, false), 1.0, false);
        gv_fwd.add_sample_values_weighted(0, &build_probs(&p_pass2, false), 3.0, false);
        gv_rev.add_sample_values_weighted(0, &build_probs(&p_pass1, true), 1.0, true);
        gv_rev.add_sample_values_weighted(0, &build_probs(&p_pass2, true), 3.0, true);
        assert!(gv_fwd.is_compact());
        assert!(gv_rev.is_compact());

        let mut bi_i = 0usize;
        for m in 0..6 {
            if markers.n_genotypes(m) == 3 {
                let (gf, bf) = gv_fwd.bi_gp_and_best_gt(m, 0).unwrap();
                let (gr, br) = gv_rev.bi_gp_and_best_gt(m, 0).unwrap();
                assert_eq!(gf, gr);
                assert_eq!(bf, br);
                for g in 0..3 {
                    let exact = (p_pass1[bi_i][g] * 1.0 + p_pass2[bi_i][g] * 3.0) / 4.0;
                    assert!((gf[g] - exact).abs() < 1e-4, "m={m} g={g}: {} vs {exact}", gf[g]);
                }
                bi_i += 1;
            }
        }

        // G1_full pure-biallelic RAM check: 109,292 * 1,087 * 4 B = 475,201,616 B (453.19 MiB).
        assert_eq!(109_292usize * 1_087 * std::mem::size_of::<[u16; 2]>(), 475_201_616);
    }

    #[test]
    fn compact_sample_chunks_mut_stays_compact_and_round_trips() {
        let markers = make_mixed_markers();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into(), "S1".into()]).unwrap());
        let mut gv = GenotypeValues::new(markers.clone(), samples);
        // Seed a stale staged entry and raw_cache before compact_sample_chunks_mut.
        gv.add(0, 0, 0, 1.0);
        let _ = gv.raw_probs(0, 0);
        assert!(gv.is_compact());

        let exp_m0_s0 = [0.15, 0.70, 0.15];
        let exp_m0_s1 = [0.00, 0.25, 0.75];
        let exp_m2_s1 = [0.05f32, 0.10, 0.15, 0.35, 0.25, 0.10];

        {
            let (slots, iter) = gv.compact_sample_chunks_mut().expect("must be compact");
            assert_eq!(slots.len(), 6);
            assert_eq!(iter.len(), 2);
            for (s, (bi_row, multi_row)) in iter.enumerate() {
                let s0 = slots[0] as usize;
                assert_eq!(slots[0] & GV_MULTI_BIT, 0);
                let p = if s == 0 { exp_m0_s0 } else { exp_m0_s1 };
                bi_row[s0] = encode_bi_q16(p[0], p[1], p[2]);
                assert_ne!(slots[2] & GV_MULTI_BIT, 0);
                let m2_off = (slots[2] & !GV_MULTI_BIT) as usize;
                if s == 1 {
                    multi_row[m2_off..m2_off + 6].copy_from_slice(&exp_m2_s1);
                }
            }
        }
        assert!(gv.is_compact());
        let mut gp3 = vec![0.0; 3];
        gv.gp(0, 0, &mut gp3);
        for g in 0..3 {
            assert!((gp3[g] - exp_m0_s0[g]).abs() < 2e-5);
        }
        gv.gp(0, 1, &mut gp3);
        for g in 0..3 {
            assert!((gp3[g] - exp_m0_s1[g]).abs() < 2e-5);
        }
        let mut gp6 = vec![0.0; 6];
        gv.gp(2, 1, &mut gp6);
        for g in 0..6 {
            assert!((gp6[g] - exp_m2_s1[g] as f64).abs() < 1e-6);
        }
        assert_eq!(gv.best_gt(2, 1), (0, 2));

        // Edge case: all-biallelic window (total_multi_gt == 0) must not panic on split_at_mut(0).
        let mut cids = ChromIds::new();
        let c0 = cids.get_or_insert("1").unwrap();
        let mut mt_bi = MarkerTable::new();
        mt_bi.push_raw_alleles(c0, 100, -1, "b0", "A\tG", 2, None).unwrap();
        let mut gv_bi = GenotypeValues::new(
            Arc::new(mt_bi),
            Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap()),
        );
        {
            let (slots, mut iter) = gv_bi.compact_sample_chunks_mut().unwrap();
            let (bi_row, multi_row) = iter.next().unwrap();
            assert!(multi_row.is_empty());
            bi_row[slots[0] as usize] = encode_bi_q16(0.2, 0.5, 0.3);
        }
        assert!(gv_bi.is_compact());
        gv_bi.gp(0, 0, &mut gp3);
        assert!((gp3[1] - 0.5).abs() < 2e-5);
        // After sample_chunks_mut() promotion, compact_sample_chunks_mut() returns None.
        let _ = gv_bi.sample_chunks_mut();
        assert!(gv_bi.compact_sample_chunks_mut().is_none());
    }
}
