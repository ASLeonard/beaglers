//! Partitioning clusters into cM steps and indexing per-step haplotype sequences,
//! matching `beagle5/imp/CodedSteps.java`.

use crate::imp::haplotype_coder::PackedSeqs;
use crate::imp::imp_data::ImpData;
use rayon::prelude::*;

/// Sequence indices for all haplotypes across one step (`0..n_seqs`).
#[derive(Debug, Clone)]
pub struct StepSeqs {
    seqs: PackedSeqs,
    n_seqs: usize,
}

impl StepSeqs {
    #[inline]
    pub fn get(&self, hap: usize) -> usize {
        self.seqs.get(hap)
    }

    #[inline]
    pub fn n_seqs(&self) -> usize {
        self.n_seqs
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }
}

#[derive(Default)]
struct CodeStepScratch {
    hap_to_seq: Vec<u32>,
    seq_map: Vec<u32>,
}

/// Non-overlapping cM steps and haplotype sequence indices (`beagle5/imp/CodedSteps.java`).
pub struct CodedSteps {
    step_starts: Vec<usize>,
    coded_steps: Vec<StepSeqs>,
}

impl CodedSteps {
    /// Builds `CodedSteps` for `imp_data` in parallel across steps.
    pub fn new(imp_data: &ImpData<'_>) -> Self {
        let step_starts = compute_step_starts(imp_data);
        let n_steps = step_starts.len();
        let coded_steps: Vec<StepSeqs> = (0..n_steps)
            .into_par_iter()
            .map_init(CodeStepScratch::default, |scratch, step_idx| {
                code_step(imp_data, &step_starts, step_idx, scratch)
            })
            .collect();
        Self {
            step_starts,
            coded_steps,
        }
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.step_starts.len()
    }

    #[inline]
    pub fn step_start(&self, step: usize) -> usize {
        self.step_starts[step]
    }

    #[inline]
    pub fn step_starts(&self) -> &[usize] {
        &self.step_starts
    }

    #[inline]
    pub fn get(&self, step: usize) -> &StepSeqs {
        &self.coded_steps[step]
    }
}

fn compute_step_starts(imp_data: &ImpData<'_>) -> Vec<usize> {
    let pos = imp_data.positions();
    let step = imp_data.config().imp_step as f64;
    let mut indices = Vec::with_capacity((pos.len() / 10).max(1));
    indices.push(0usize);
    if pos.is_empty() {
        return indices;
    }
    let mut next_pos = pos[0] + step * 0.5;
    let mut index = next_index(pos, 0, next_pos);
    while index < pos.len() {
        indices.push(index);
        next_pos = pos[index] + step;
        index = next_index(pos, index, next_pos);
    }
    indices
}

#[inline]
fn next_index(pos: &[f64], start: usize, target_pos: f64) -> usize {
    let rel = pos[start..].partition_point(|&p| p < target_pos);
    (start + rel).max(start + 1)
}

fn code_step(
    imp_data: &ImpData<'_>,
    starts: &[usize],
    start_index: usize,
    scratch: &mut CodeStepScratch,
) -> StepSeqs {
    let n_ref_haps = imp_data.n_ref_haps();
    let n_haps = imp_data.n_haps();
    scratch.hap_to_seq.clear();
    scratch.hap_to_seq.resize(n_haps, 1);

    let start = starts[start_index];
    let end = if start_index + 1 < starts.len() {
        starts[start_index + 1]
    } else {
        imp_data.n_clusters()
    };

    let mut seq_cnt = 2usize; // seq 0 is reserved for sequences not found in target
    for m in start..end {
        let h2s = imp_data.hap_to_seq(m);
        let n_alleles = h2s.n_seqs();
        scratch.seq_map.clear();
        scratch.seq_map.resize(seq_cnt * n_alleles, 0);

        seq_cnt = 1;
        for h in n_ref_haps..n_haps {
            let index = n_alleles * (scratch.hap_to_seq[h] as usize) + h2s.get(h);
            if scratch.seq_map[index] == 0 {
                scratch.seq_map[index] = seq_cnt as u32;
                seq_cnt += 1;
            }
            scratch.hap_to_seq[h] = scratch.seq_map[index];
        }
        for h in 0..n_ref_haps {
            let cur = scratch.hap_to_seq[h];
            if cur != 0 {
                let index = (cur as usize) * n_alleles + h2s.get(h);
                scratch.hap_to_seq[h] = scratch.seq_map[index];
            }
        }
    }

    StepSeqs {
        seqs: PackedSeqs::from_u32_slice(&scratch.hap_to_seq, seq_cnt),
        n_seqs: seq_cnt,
    }
}
