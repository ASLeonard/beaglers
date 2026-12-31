//! `HapPair`, `ConsensusPhaser`, and `GenotypeValues`
//! matching `beagle4/haplotype/{HapPair,ConsensusPhaser}.java`
//! and `beagle4/main/BasicGenotypeValues.java`.

use anyhow::{Result, bail};
use crate::core::{
    BitArray, HaplotypeMatrix, MarkerTable, SampleTable, genotype_index,
};
use crate::io::ImputedSiteSummary;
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

fn draw_consensus_seeds(
    groups: &[&[usize]],
    hap_pairs: &[HapPair],
    base_seed: u64,
    sample_offset: usize,
) -> Vec<u64> {
    let max_idx = groups
        .iter()
        .map(|&grp| sample_offset + hap_pairs[grp[0]].sample_index)
        .max()
        .unwrap_or(0);
    let mut rng = fastrand::Rng::with_seed(base_seed);
    let all_seeds: Vec<u64> = (0..=max_idx).map(|_| rng.u64(..)).collect();
    groups
        .iter()
        .map(|&grp| all_seeds[sample_offset + hap_pairs[grp[0]].sample_index])
        .collect()
}

impl ConsensusPhaser {
    /// Computes one consensus `HapPair` per sample, sorted by `sample_index`.
    pub fn run(markers: &MarkerTable, hap_pairs: &[HapPair]) -> Vec<HapPair> {
        Self::run_with_sample_offset(markers, hap_pairs, hap_pairs.len() as u64, 0)
    }

    /// Computes one consensus `HapPair` per sample with deterministic per-sample
    /// seeding indexed by `sample_offset + sample_index` for chunk invariance.
    pub fn run_with_sample_offset(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        base_seed: u64,
        sample_offset: usize,
    ) -> Vec<HapPair> {
        if hap_pairs.is_empty() {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..hap_pairs.len()).collect();
        order.sort_by_key(|&idx| hap_pairs[idx].sample_index);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| hap_pairs[a].sample_index == hap_pairs[b].sample_index)
            .collect();

        let seeds = draw_consensus_seeds(&groups, hap_pairs, base_seed, sample_offset);
        if groups.len() == 1 {
            let grp = groups[0];
            if grp.len() == 1 {
                return vec![hap_pairs[grp[0]].clone()];
            }
            let mut local_rng = fastrand::Rng::with_seed(seeds[0]);
            return vec![Self::consensus_for_sample(markers, hap_pairs, grp, &mut local_rng)];
        }

        let run_group = |grp: &[usize], seed: u64| -> HapPair {
            if grp.len() == 1 {
                hap_pairs[grp[0]].clone()
            } else {
                let mut local_rng = fastrand::Rng::with_seed(seed);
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
        Self::run_with_gv_and_sample_offset(markers, hap_pairs, gv, hap_pairs.len() as u64, 0)
    }

    /// Like [`Self::run_with_gv`], with deterministic per-sample seeding indexed by
    /// `sample_offset + sample_index` for chunk invariance.
    pub fn run_with_gv_and_sample_offset(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        gv: &GenotypeValues,
        base_seed: u64,
        sample_offset: usize,
    ) -> Vec<HapPair> {
        if hap_pairs.is_empty() {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..hap_pairs.len()).collect();
        order.sort_by_key(|&idx| hap_pairs[idx].sample_index);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| hap_pairs[a].sample_index == hap_pairs[b].sample_index)
            .collect();

        let seeds = draw_consensus_seeds(&groups, hap_pairs, base_seed, sample_offset);
        if groups.len() == 1 {
            let grp = groups[0];
            let mut local_rng = fastrand::Rng::with_seed(seeds[0]);
            return vec![Self::consensus_for_sample_with_gv(
                markers, hap_pairs, grp, gv, &mut local_rng,
            )];
        }

        let run_group = |grp: &[usize], seed: u64| -> HapPair {
            let mut local_rng = fastrand::Rng::with_seed(seed);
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

    /// Like [`Self::run_with_sample_offset`], anchoring male PAR heterozygotes outward from the
    /// pseudoautosomal boundary (PAB) so `hap1` tracks maternal `hap_X` whenever `haploid_mask` is mixed.
    pub fn run_with_haploid_mask(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        base_seed: u64,
        sample_offset: usize,
        haploid_mask: Option<&BitArray>,
        samples: &SampleTable,
    ) -> Vec<HapPair> {
        let Some(hm) = haploid_mask else {
            return Self::run_with_sample_offset(markers, hap_pairs, base_seed, sample_offset);
        };
        if !samples.any_hemizygous() || hap_pairs.is_empty() {
            return Self::run_with_sample_offset(markers, hap_pairs, base_seed, sample_offset);
        }
        Self::run_grouped(markers, hap_pairs, base_seed, sample_offset, |grp, rng| {
            let s = hap_pairs[grp[0]].sample_index;
            if samples.is_hemizygous(s) {
                Self::consensus_for_male_pab(markers, hap_pairs, grp, None, hm, rng)
            } else if grp.len() == 1 {
                hap_pairs[grp[0]].clone()
            } else {
                Self::consensus_for_sample(markers, hap_pairs, grp, rng)
            }
        })
    }

    /// Like [`Self::run_with_gv_and_sample_offset`], anchoring male PAR heterozygotes outward from
    /// the pseudoautosomal boundary (PAB) so `hap1` tracks maternal `hap_X`.
    pub fn run_with_gv_and_haploid_mask(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        gv: &GenotypeValues,
        base_seed: u64,
        sample_offset: usize,
        haploid_mask: Option<&BitArray>,
        samples: &SampleTable,
    ) -> Vec<HapPair> {
        let Some(hm) = haploid_mask else {
            return Self::run_with_gv_and_sample_offset(
                markers,
                hap_pairs,
                gv,
                base_seed,
                sample_offset,
            );
        };
        if !samples.any_hemizygous() || hap_pairs.is_empty() {
            return Self::run_with_gv_and_sample_offset(
                markers,
                hap_pairs,
                gv,
                base_seed,
                sample_offset,
            );
        }
        Self::run_grouped(markers, hap_pairs, base_seed, sample_offset, |grp, rng| {
            let s = hap_pairs[grp[0]].sample_index;
            if samples.is_hemizygous(s) {
                Self::consensus_for_male_pab(markers, hap_pairs, grp, Some(gv), hm, rng)
            } else {
                Self::consensus_for_sample_with_gv(markers, hap_pairs, grp, gv, rng)
            }
        })
    }

    fn run_grouped(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        base_seed: u64,
        sample_offset: usize,
        run_one: impl Fn(&[usize], &mut fastrand::Rng) -> HapPair + Sync,
    ) -> Vec<HapPair> {
        let mut order: Vec<usize> = (0..hap_pairs.len()).collect();
        order.sort_by_key(|&idx| hap_pairs[idx].sample_index);
        let groups: Vec<&[usize]> = order
            .chunk_by(|&a, &b| hap_pairs[a].sample_index == hap_pairs[b].sample_index)
            .collect();
        let seeds = draw_consensus_seeds(&groups, hap_pairs, base_seed, sample_offset);
        if groups.len() == 1 {
            let mut rng = fastrand::Rng::with_seed(seeds[0]);
            return vec![run_one(groups[0], &mut rng)];
        }
        if groups.len().saturating_mul(markers.len()) >= 16_384 && rayon::current_num_threads() > 1 {
            groups
                .par_iter()
                .zip(seeds.par_iter())
                .with_max_len(1)
                .map(|(&grp, &seed)| {
                    let mut rng = fastrand::Rng::with_seed(seed);
                    run_one(grp, &mut rng)
                })
                .collect()
        } else {
            groups
                .iter()
                .zip(seeds.iter())
                .map(|(&grp, &seed)| {
                    let mut rng = fastrand::Rng::with_seed(seed);
                    run_one(grp, &mut rng)
                })
                .collect()
        }
    }

    fn consensus_for_male_pab(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        grp: &[usize],
        gv: Option<&GenotypeValues>,
        haploid_mask: &BitArray,
        rng: &mut fastrand::Rng,
    ) -> HapPair {
        const HIST_CAP: usize = 5;
        const LAG_WEIGHTS: [u32; HIST_CAP] = [16, 8, 4, 2, 1];

        let sample_index = hap_pairs[grp[0]].sample_index;
        let n_markers = markers.len();
        let n_copies = grp.len();
        let mut alleles1 = vec![0u8; n_markers];
        let mut alleles2 = vec![0u8; n_markers];
        let mut gt_counts = Vec::new();

        let pick_best = |m: usize, gt_counts: &mut Vec<usize>, rng: &mut fastrand::Rng| -> (u8, u8) {
            if let Some(gv_ref) = gv {
                let raw = gv_ref.raw_probs(m, sample_index);
                if raw.iter().any(|&v| v > 0.0) {
                    return gv_ref.best_gt(m, sample_index);
                }
            }
            let n_gt = markers.n_genotypes(m) as usize;
            gt_counts.clear();
            gt_counts.resize(n_gt, 0usize);
            for &idx in grp {
                let hp = &hap_pairs[idx];
                let gt = genotype_index(hp.allele1(m) as usize, hp.allele2(m) as usize);
                gt_counts[gt] += 1;
            }
            let start = rng.usize(0..n_gt);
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

        let mut m = 0usize;
        while m < n_markers {
            if haploid_mask.get(m) {
                let (ba1, _) = pick_best(m, &mut gt_counts, rng);
                alleles1[m] = ba1;
                alleles2[m] = ba1;
                m += 1;
                continue;
            }
            let seg_start = m;
            while m < n_markers && !haploid_mask.get(m) {
                m += 1;
            }
            let seg_end = m;
            let anchor_from_right = seg_end < n_markers && haploid_mask.get(seg_end);
            let mut hist: VecDeque<(Phase, Vec<Phase>)> = VecDeque::with_capacity(HIST_CAP);
            let mut current_phase = vec![Phase::Inconsistent; n_copies];

            let mut visit = |mi: usize| {
                let (ba1, ba2) = pick_best(mi, &mut gt_counts, rng);
                if ba1 == ba2 {
                    alleles1[mi] = ba1;
                    alleles2[mi] = ba2;
                    return;
                }
                let mut n_consistent = 0usize;
                let mut cur_ident = 0u32;
                let mut cur_opp = 0u32;
                for (j, &idx) in grp.iter().enumerate() {
                    let hp = &hap_pairs[idx];
                    let b1 = hp.allele1(mi);
                    let b2 = hp.allele2(mi);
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
                    } else if rng.bool() {
                        Phase::Identical
                    } else {
                        Phase::Opposite
                    }
                } else if cur_ident > cur_opp {
                    Phase::Identical
                } else if cur_opp > cur_ident {
                    Phase::Opposite
                } else if rng.bool() {
                    Phase::Identical
                } else {
                    Phase::Opposite
                };
                let (a1, a2) = if chosen == Phase::Identical {
                    (ba1, ba2)
                } else {
                    (ba2, ba1)
                };
                alleles1[mi] = a1;
                alleles2[mi] = a2;
                if n_consistent > 0 {
                    let recycled = if hist.len() == HIST_CAP {
                        hist.pop_back().map(|(_, v)| v).unwrap()
                    } else {
                        vec![Phase::Inconsistent; n_copies]
                    };
                    let pushed = std::mem::replace(&mut current_phase, recycled);
                    hist.push_front((chosen, pushed));
                }
            };
            if anchor_from_right {
                for mi in (seg_start..seg_end).rev() {
                    visit(mi);
                }
            } else {
                for mi in seg_start..seg_end {
                    visit(mi);
                }
            }
        }
        HapPair::new(sample_index, alleles1, alleles2)
    }

    fn consensus_for_sample_with_gv(
        markers: &MarkerTable,
        hap_pairs: &[HapPair],
        grp: &[usize],
        gv: &GenotypeValues,
        rng: &mut fastrand::Rng,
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
                let start = rng.usize(0..n_gt);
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
                } else if rng.bool() {
                    Phase::Identical
                } else {
                    Phase::Opposite
                }
            } else if cur_ident > cur_opp {
                Phase::Identical
            } else if cur_opp > cur_ident {
                Phase::Opposite
            } else if rng.bool() {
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
        rng: &mut fastrand::Rng,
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
            let start = rng.usize(0..n_gt);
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
                if a1 > a2 {
                    std::mem::swap(&mut a1, &mut a2);
                }
                let mut cur_ident = 0usize;
                let mut cur_opp = 0usize;
                for (j, &idx) in grp.iter().enumerate() {
                    let hp = &hap_pairs[idx];
                    let b1 = hp.allele1(m);
                    let b2 = hp.allele2(m);
                    current_phase[j] = if a1 == b1 && a2 == b2 {
                        cur_ident += 1;
                        Phase::Identical
                    } else if a1 == b2 && a2 == b1 {
                        cur_opp += 1;
                        Phase::Opposite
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
                    if consensus == Phase::Opposite {
                        std::mem::swap(&mut a1, &mut a2);
                    }
                } else if cur_opp > cur_ident || (cur_opp == cur_ident && rng.bool()) {
                    std::mem::swap(&mut a1, &mut a2);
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

    fn rel_phase(ph1: &[Phase], ph2: &[Phase], rng: &mut fastrand::Rng) -> Phase {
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
        } else if rng.bool() {
            Phase::Identical
        } else {
            Phase::Opposite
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

    /// Computes marker-level Beagle 4.1 `R2Estimator` DR2, max MAF, and `af_sums` without
    /// allocating per-sample output vectors.
    pub fn compute_marker_qc_stats(
        &self,
        marker: usize,
        is_haploid_site: bool,
        is_female_absent: bool,
        n_bio_haps: usize,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        self.process_marker(
            marker,
            is_haploid_site,
            is_female_absent,
            false,
            n_bio_haps,
            None,
            scratch,
        )
    }

    pub fn compute_marker_qc_stats_all1n(
        &self,
        marker: usize,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
        n_bio_haps: usize,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        self.process_marker(
            marker,
            is_haploid_site,
            is_female_absent,
            is_all_1n,
            n_bio_haps,
            None,
            scratch,
        )
    }

    /// Populates `site.hap_alleles`, optional `dosages`/`genotype_probs`/`hap_allele_probs`,
    /// `af`, `dr2`, and `allele_dr2` from posterior `GenotypeValues` and phased target haplotypes,
    /// leaving `scratch.af_sums[0..n_al]` populated for chunked accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_site_summary(
        &self,
        marker: usize,
        phased_targ: &HaplotypeMatrix,
        is_haploid_site: bool,
        is_female_absent: bool,
        n_bio_haps: usize,
        site: &mut ImputedSiteSummary,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        self.process_marker(
            marker,
            is_haploid_site,
            is_female_absent,
            false,
            n_bio_haps,
            Some((Some(phased_targ), site)),
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn populate_site_summary_all1n(
        &self,
        marker: usize,
        phased_targ: &HaplotypeMatrix,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
        n_bio_haps: usize,
        site: &mut ImputedSiteSummary,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        self.process_marker(
            marker,
            is_haploid_site,
            is_female_absent,
            is_all_1n,
            n_bio_haps,
            Some((Some(phased_targ), site)),
            scratch,
        )
    }

    /// Like [`Self::populate_site_summary_all1n`], emitting unphased best-guess `(ba1, ba2)`
    /// alleles directly when `phased_targ` is `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn populate_site_summary_opt_phase(
        &self,
        marker: usize,
        phased_targ: Option<&HaplotypeMatrix>,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
        n_bio_haps: usize,
        site: &mut ImputedSiteSummary,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        self.process_marker(
            marker,
            is_haploid_site,
            is_female_absent,
            is_all_1n,
            n_bio_haps,
            Some((phased_targ, site)),
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn process_marker(
        &self,
        marker: usize,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
        n_bio_haps: usize,
        mut out: Option<(Option<&HaplotypeMatrix>, &mut ImputedSiteSummary)>,
        scratch: &mut GvSiteScratch,
    ) -> GvSiteStats {
        let n_samples = self.n_samples();
        let n_al = self.markers.n_alleles(marker) as usize;
        let n_alt = n_al.saturating_sub(1);
        let n_gt = self.markers.n_genotypes(marker) as usize;
        let gv_samples = &self.samples;

        scratch.af_sums.clear();
        scratch.af_sums.resize(n_al, 0.0);
        let mut sum_expected = 0.0f64;
        let mut sum_expected_sq = 0.0f64;
        let mut sum_sq_expected = 0.0f64;

        if let Some((_, ref mut site)) = out {
            site.hap_alleles.clear();
            site.hap_alleles.reserve(2 * n_samples);
            if let Some(ref mut ds) = site.dosages {
                ds.clear();
                ds.reserve(n_samples * n_alt);
            }
            if let Some(ref mut gp) = site.genotype_probs {
                gp.clear();
                gp.reserve(n_samples * n_gt);
            }
            if let Some(ref mut ap) = site.hap_allele_probs {
                ap.clear();
                ap.resize(2 * n_samples * n_al, 0.0);
            }
        }

        if n_al == 2 && n_gt == 3 {
            let mut af0_sum = 0.0f64;
            let mut af1_sum = 0.0f64;
            for s in 0..n_samples {
                if is_female_absent && gv_samples.is_female(s) {
                    if let Some((_, ref mut site)) = out {
                        site.hap_alleles.push(u8::MAX);
                        site.hap_alleles.push(u8::MAX);
                        if let Some(ref mut ds) = site.dosages {
                            ds.push(crate::core::MISSING_F32);
                        }
                        if let Some(ref mut gp) = site.genotype_probs {
                            gp.extend_from_slice(&[crate::core::MISSING_F32; 3]);
                        }
                        if let Some(ref mut ap) = site.hap_allele_probs {
                            let h1 = s << 1;
                            ap[h1 * 2..h1 * 2 + 4].fill(crate::core::MISSING_F32);
                        }
                    }
                    continue;
                }
                let raw = self.raw_probs(marker, s);
                let r0 = raw[0];
                let r1 = raw[1];
                let r2 = raw[2];
                let is_hemi = gv_samples.is_site_hemizygous_all1n(
                    s,
                    is_haploid_site,
                    is_female_absent,
                    is_all_1n,
                );

                if is_hemi {
                    let ba = if r2 > r0 { 1u8 } else { 0u8 };
                    let sum = (r0 as f64) + (r2 as f64);
                    let (p0, p2) = if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0 / sum;
                        ((r0 as f64) * inv, (r2 as f64) * inv)
                    } else {
                        (0.5, 0.5)
                    };
                    af0_sum += p0;
                    af1_sum += p2;
                    sum_expected += p2;
                    sum_expected_sq += p2;
                    sum_sq_expected += p2 * p2;
                    if let Some((_, ref mut site)) = out {
                        site.hap_alleles.push(ba);
                        site.hap_alleles.push(ba);
                        if let Some(ref mut ds) = site.dosages {
                            ds.push((2.0 * p2) as f32);
                        }
                        if let Some(ref mut gp) = site.genotype_probs {
                            gp.push(p0 as f32);
                            gp.push(0.0);
                            gp.push(p2 as f32);
                        }
                        if let Some(ref mut ap) = site.hap_allele_probs {
                            let h1 = s << 1;
                            ap[h1 * 2] = p0 as f32;
                            ap[h1 * 2 + 1] = p2 as f32;
                            ap[(h1 + 1) * 2] = p0 as f32;
                            ap[(h1 + 1) * 2 + 1] = p2 as f32;
                        }
                    }
                    continue;
                }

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
                let (ba1, ba2) = match best_idx {
                    0 => (0u8, 0u8),
                    1 => (0u8, 1u8),
                    _ => (1u8, 1u8),
                };

                let sum = (r0 as f64) + (r1 as f64) + (r2 as f64);
                let (p0, p1, p2) = if sum > 0.0 && sum.is_finite() {
                    let inv = 1.0 / sum;
                    ((r0 as f64) * inv, (r1 as f64) * inv, (r2 as f64) * inv)
                } else {
                    let u = 1.0 / 3.0;
                    (u, u, u)
                };
                let alt_dose = p1 + 2.0 * p2;
                af0_sum += 2.0 * p0 + p1;
                af1_sum += alt_dose;
                let exp2 = p1 + 4.0 * p2;
                sum_expected += alt_dose;
                sum_expected_sq += 0.5 * exp2;
                sum_sq_expected += 0.5 * alt_dose * alt_dose;

                if let Some((phased_targ_opt, ref mut site)) = out {
                    let (oa1, oa2) = if let Some(phased_targ) = phased_targ_opt {
                        let pa1 = phased_targ.allele(marker, 2 * s);
                        let pa2 = phased_targ.allele(marker, 2 * s + 1);
                        if (pa1 == ba1 && pa2 == ba2) || (pa1 == ba2 && pa2 == ba1) {
                            (pa1, pa2)
                        } else {
                            (ba1, ba2)
                        }
                    } else {
                        (ba1, ba2)
                    };
                    site.hap_alleles.push(oa1);
                    site.hap_alleles.push(oa2);
                    if let Some(ref mut ds) = site.dosages {
                        ds.push(alt_dose as f32);
                    }
                    if let Some(ref mut gp) = site.genotype_probs {
                        gp.push(p0 as f32);
                        gp.push(p1 as f32);
                        gp.push(p2 as f32);
                    }
                    if let Some(ref mut ap) = site.hap_allele_probs {
                        let (ap1_1, ap2_1) = match (oa1, oa2) {
                            (0, 1) => (p2, p1 + p2),
                            (1, 0) => (p1 + p2, p2),
                            _ => {
                                let half_het = 0.5 * p1 + p2;
                                (half_het, half_het)
                            }
                        };
                        let h1 = s << 1;
                        ap[h1 * 2] = (1.0 - ap1_1).max(0.0) as f32;
                        ap[h1 * 2 + 1] = ap1_1 as f32;
                        ap[(h1 + 1) * 2] = (1.0 - ap2_1).max(0.0) as f32;
                        ap[(h1 + 1) * 2 + 1] = ap2_1 as f32;
                    }
                }
            }
            scratch.af_sums[0] = af0_sum;
            scratch.af_sums[1] = af1_sum;
        } else {
            scratch.gp_buf.resize(n_gt, 0.0);
            scratch.dose_buf.resize(n_al, 0.0);
            for s in 0..n_samples {
                if is_female_absent && gv_samples.is_female(s) {
                    if let Some((_, ref mut site)) = out {
                        site.hap_alleles.push(u8::MAX);
                        site.hap_alleles.push(u8::MAX);
                        if let Some(ref mut ds) = site.dosages {
                            ds.extend(std::iter::repeat_n(crate::core::MISSING_F32, n_alt));
                        }
                        if let Some(ref mut gp) = site.genotype_probs {
                            gp.extend(std::iter::repeat_n(crate::core::MISSING_F32, n_gt));
                        }
                        if let Some(ref mut ap) = site.hap_allele_probs {
                            let h1 = s << 1;
                            ap[h1 * n_al..(h1 + 2) * n_al].fill(crate::core::MISSING_F32);
                        }
                    }
                    continue;
                }
                let raw = self.raw_probs(marker, s);
                let is_hemi = gv_samples.is_site_hemizygous_all1n(
                    s,
                    is_haploid_site,
                    is_female_absent,
                    is_all_1n,
                );
                if is_hemi {
                    scratch.gp_buf[..n_gt].fill(0.0);
                    let mut best_a = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    let mut sum = 0.0f64;
                    for a in 0..n_al {
                        let gi = genotype_index(a, a);
                        let v = raw[gi];
                        if v > best_val {
                            best_val = v;
                            best_a = a;
                        }
                        let vf = v as f64;
                        scratch.gp_buf[gi] = vf;
                        sum += vf;
                    }
                    if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0 / sum;
                        for a in 0..n_al {
                            scratch.gp_buf[genotype_index(a, a)] *= inv;
                        }
                    } else {
                        let u = 1.0 / (n_al.max(1) as f64);
                        for a in 0..n_al {
                            scratch.gp_buf[genotype_index(a, a)] = u;
                        }
                    }
                    let mut alt_p = 0.0f64;
                    for a in 0..n_al {
                        let p = scratch.gp_buf[genotype_index(a, a)];
                        scratch.dose_buf[a] = 2.0 * p;
                        scratch.af_sums[a] += p;
                        if a > 0 {
                            alt_p += p;
                        }
                    }
                    sum_expected += alt_p;
                    sum_expected_sq += alt_p;
                    sum_sq_expected += alt_p * alt_p;
                    if let Some((_, ref mut site)) = out {
                        let ba = best_a as u8;
                        site.hap_alleles.push(ba);
                        site.hap_alleles.push(ba);
                        if let Some(ref mut ds) = site.dosages {
                            for &d in &scratch.dose_buf[1..n_al] {
                                ds.push(d as f32);
                            }
                        }
                        if let Some(ref mut gp) = site.genotype_probs {
                            for &p in &scratch.gp_buf[..n_gt] {
                                gp.push(p as f32);
                            }
                        }
                        if let Some(ref mut ap) = site.hap_allele_probs {
                            let h1 = s << 1;
                            let h2 = h1 | 1;
                            for a in 0..n_al {
                                let p = scratch.gp_buf[genotype_index(a, a)] as f32;
                                ap[h1 * n_al + a] = p;
                                ap[h2 * n_al + a] = p;
                            }
                        }
                    }
                    continue;
                }

                let mut best_idx = 0usize;
                let mut best_val = f32::NEG_INFINITY;
                let mut sum = 0.0f64;
                for (gt_i, &v) in raw.iter().enumerate() {
                    if v > best_val {
                        best_val = v;
                        best_idx = gt_i;
                    }
                    let vf = v as f64;
                    scratch.gp_buf[gt_i] = vf;
                    sum += vf;
                }
                scratch.dose_buf[..n_al].fill(0.0);
                if sum > 0.0 && sum.is_finite() {
                    let inv = 1.0 / sum;
                    for v in &mut scratch.gp_buf[..n_gt] {
                        *v *= inv;
                    }
                } else {
                    let u = 1.0 / (n_gt as f64);
                    scratch.gp_buf[..n_gt].fill(u);
                }

                let mut gt3_1 = 0.0f64;
                let mut gt3_2 = 0.0f64;
                let mut gt = 0usize;
                let mut ba1 = 0u8;
                let mut ba2 = 0u8;
                for a2 in 0..n_al {
                    for a1 in 0..=a2 {
                        let p = scratch.gp_buf[gt];
                        scratch.dose_buf[a1] += p;
                        scratch.dose_buf[a2] += p;
                        if gt == best_idx {
                            ba1 = a1 as u8;
                            ba2 = a2 as u8;
                        }
                        if a2 > 0 {
                            if a1 == 0 {
                                gt3_1 += p;
                            } else {
                                gt3_2 += p;
                            }
                        }
                        gt += 1;
                    }
                }
                for a in 0..n_al {
                    scratch.af_sums[a] += scratch.dose_buf[a];
                }
                let exp = gt3_1 + 2.0 * gt3_2;
                let exp2 = gt3_1 + 4.0 * gt3_2;
                sum_expected += exp;
                sum_expected_sq += 0.5 * exp2;
                sum_sq_expected += 0.5 * exp * exp;

                if let Some((phased_targ_opt, ref mut site)) = out {
                    let (oa1, oa2) = if let Some(phased_targ) = phased_targ_opt {
                        let pa1 = phased_targ.allele(marker, 2 * s);
                        let pa2 = phased_targ.allele(marker, 2 * s + 1);
                        if (pa1 == ba1 && pa2 == ba2) || (pa1 == ba2 && pa2 == ba1) {
                            (pa1, pa2)
                        } else {
                            (ba1, ba2)
                        }
                    } else {
                        (ba1, ba2)
                    };
                    site.hap_alleles.push(oa1);
                    site.hap_alleles.push(oa2);
                    if let Some(ref mut ds) = site.dosages {
                        for &d in &scratch.dose_buf[1..n_al] {
                            ds.push(d as f32);
                        }
                    }
                    if let Some(ref mut gp) = site.genotype_probs {
                        for &p in &scratch.gp_buf[..n_gt] {
                            gp.push(p as f32);
                        }
                    }
                    if let Some(ref mut ap) = site.hap_allele_probs {
                        let h1 = s << 1;
                        let h2 = h1 | 1;
                        let ap1_base = h1 * n_al;
                        let ap2_base = h2 * n_al;
                        let oa1u = oa1 as usize;
                        let oa2u = oa2 as usize;
                        let mut gt_ap = 0usize;
                        for a2 in 0..n_al {
                            for a1 in 0..=a2 {
                                let p = scratch.gp_buf[gt_ap] as f32;
                                if a1 == a2 {
                                    ap[ap1_base + a1] += p;
                                    ap[ap2_base + a1] += p;
                                } else if a1 == oa1u && a2 == oa2u {
                                    ap[ap1_base + a1] += p;
                                    ap[ap2_base + a2] += p;
                                } else if a2 == oa1u && a1 == oa2u {
                                    ap[ap1_base + a2] += p;
                                    ap[ap2_base + a1] += p;
                                } else {
                                    let half = 0.5 * p;
                                    ap[ap1_base + a1] += half;
                                    ap[ap1_base + a2] += half;
                                    ap[ap2_base + a1] += half;
                                    ap[ap2_base + a2] += half;
                                }
                                gt_ap += 1;
                            }
                        }
                    }
                }
            }
        }

        let dr2_sums = [sum_expected, sum_expected_sq, sum_sq_expected];
        let dr2 = r2_estimator_dr2(dr2_sums, n_bio_haps as f64, n_alt > 0);
        let mut max_maf = 0.0f32;
        if let Some((_, ref mut site)) = out {
            site.af.clear();
            if n_bio_haps == 0 {
                site.af.resize(n_alt, 0.0);
            } else {
                let inv = 1.0 / (n_bio_haps as f64);
                for &af_sum in &scratch.af_sums[1..n_al] {
                    let f = (af_sum * inv) as f32;
                    site.af.push(f);
                    let maf = f.min(1.0 - f);
                    if maf > max_maf {
                        max_maf = maf;
                    }
                }
            }
            site.dr2 = dr2;
            site.allele_dr2.clear();
            site.allele_dr2.resize(n_alt, dr2);
        } else if n_bio_haps > 0 {
            let inv = 1.0 / (n_bio_haps as f64);
            for &af_sum in &scratch.af_sums[1..n_al] {
                let f = (af_sum * inv) as f32;
                let maf = f.min(1.0 - f);
                if maf > max_maf {
                    max_maf = maf;
                }
            }
        }

        GvSiteStats {
            dr2,
            max_maf,
            dr2_sums,
        }
    }
}

/// Reusable scratch buffers for [`GenotypeValues::compute_marker_qc_stats`] and
/// [`GenotypeValues::populate_site_summary`].
#[derive(Debug, Default)]
pub struct GvSiteScratch {
    pub gp_buf: Vec<f64>,
    pub dose_buf: Vec<f64>,
    pub af_sums: Vec<f64>,
}

/// Summary QC metrics and raw Beagle 4.1 `R2Estimator` accumulators returned by `GenotypeValues`.
#[derive(Debug, Clone, Copy)]
pub struct GvSiteStats {
    pub dr2: f32,
    pub max_maf: f32,
    pub dr2_sums: [f64; 3],
}

/// Computes Beagle 4.1 `R2Estimator` DR2 from `[sum_expected, sum_expected_sq, sum_sq_expected]`.
#[inline]
pub fn r2_estimator_dr2(dr2_sums: [f64; 3], n_bio_haps: f64, has_alt: bool) -> f32 {
    if n_bio_haps <= 0.0 || !has_alt {
        return 0.0;
    }
    let [sum_expected, sum_expected_sq, sum_sq_expected] = dr2_sums;
    let f = 1.0 / n_bio_haps;
    let num = (sum_sq_expected - sum_expected * sum_expected * f).max(0.0);
    let den = sum_expected_sq - sum_expected * sum_expected * f;
    if den < 1e-8 {
        0.0
    } else {
        (num / den).clamp(0.0, 1.0) as f32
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
