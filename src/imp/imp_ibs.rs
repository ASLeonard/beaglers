//! Composite haplotype segment IBS matching,
//! matching `beagle5/imp/ImpIbs.java`.

use crate::imp::coded_steps::{CodedSteps, StepSeqs};
use crate::imp::imp_data::ImpData;
use crate::core::JavaRng;
use rayon::prelude::*;

/// CSR-deduplicated IBS reference haplotype lists for a single step.
struct StepIbsData {
    pool: Vec<u32>,
    offsets: Vec<u32>,
    targ_hap_to_set: Vec<u32>,
}

impl StepIbsData {
    #[inline]
    fn get(&self, targ_hap: usize) -> &[u32] {
        let set_id = self.targ_hap_to_set[targ_hap] as usize;
        let s = self.offsets[set_id] as usize;
        let e = self.offsets[set_id + 1] as usize;
        &self.pool[s..e]
    }
}

/// Identifies reference haplotypes sharing long IBS segments with each target haplotype
/// (`beagle5/imp/ImpIbs.java`).
pub struct ImpIbs {
    coded_steps: CodedSteps,
    ibs_haps: Vec<StepIbsData>,
}

impl ImpIbs {
    /// Builds `CodedSteps` and computes per-step IBS reference haplotype sets in parallel.
    pub fn new(imp_data: &ImpData<'_>) -> Self {
        let cfg = imp_data.config();
        let seed = cfg.seed;
        let java_rng = cfg.java_rng;
        let n_ref_haps = imp_data.n_ref_haps();
        let n_targ_haps = imp_data.n_targ_haps();
        let n_steps_limit = cfg.imp_nsteps;
        let n_steps_per_segment = ((cfg.imp_segment / cfg.imp_step).round() as usize).max(1);
        let n_haps_per_step = cfg.imp_states / n_steps_per_segment;

        let coded_steps = CodedSteps::new(imp_data);
        let ibs_haps: Vec<StepIbsData> = (0..coded_steps.n_steps())
            .into_par_iter()
            .map(|step_idx| {
                get_ibs_haps(
                    &coded_steps,
                    step_idx,
                    n_ref_haps,
                    n_targ_haps,
                    n_steps_limit,
                    n_haps_per_step,
                    seed,
                    java_rng,
                )
            })
            .collect();

        Self {
            coded_steps,
            ibs_haps,
        }
    }

    /// Returns reference haplotype indices IBS with `targ_hap` starting at `step`.
    #[inline]
    pub fn ibs_haps(&self, targ_hap: usize, step: usize) -> &[u32] {
        self.ibs_haps[step].get(targ_hap)
    }

    #[inline]
    pub fn coded_steps(&self) -> &CodedSteps {
        &self.coded_steps
    }
}

#[allow(clippy::too_many_arguments)]
fn get_ibs_haps(
    coded_steps: &CodedSteps,
    index: usize,
    n_ref_haps: usize,
    n_targ_haps: usize,
    n_steps_limit: usize,
    n_haps_per_step: usize,
    seed: i64,
    java_rng: bool,
) -> StepIbsData {
    let mut pool = Vec::new();
    let mut offsets = Vec::new();
    offsets.push(0);
    let mut targ_hap_to_set = vec![0u32; n_targ_haps];

    let n_steps_to_merge = n_steps_limit.min(coded_steps.n_steps() - index);
    let mut seq_to_bucket: Vec<usize> = Vec::new();

    let children = init_partition(coded_steps.get(index), n_ref_haps, &mut seq_to_bucket);
    let mut next_parents = Vec::with_capacity(children.len());
    let mut scratch_ibs = Vec::with_capacity(n_haps_per_step);
    let mut scratch_uniq = Vec::new();

    for hap_list in children {
        let n_ref = partition_ref_count(&hap_list, n_ref_haps);
        if n_ref <= n_haps_per_step {
            push_ibs_set(
                &hap_list,
                n_ref,
                &hap_list[..n_ref],
                n_ref_haps,
                &mut pool,
                &mut offsets,
                &mut targ_hap_to_set,
            );
        } else {
            next_parents.push(hap_list);
        }
    }

    for i in 1..n_steps_to_merge {
        if next_parents.is_empty() {
            break;
        }
        let init_cap = n_targ_haps.min(2 * next_parents.len());
        let parents = std::mem::take(&mut next_parents);
        next_parents.reserve(init_cap);
        let coded_step = coded_steps.get(index + i);

        for parent in parents {
            let children = partition(&parent, coded_step, n_ref_haps, &mut seq_to_bucket);
            for child in children {
                let n_child_ref = partition_ref_count(&child, n_ref_haps);
                if n_child_ref <= n_haps_per_step {
                    build_ibs_haps(
                        &parent,
                        &child,
                        n_child_ref,
                        n_ref_haps,
                        n_haps_per_step,
                        seed,
                        java_rng,
                        &mut scratch_uniq,
                        &mut scratch_ibs,
                    );
                    push_ibs_set(
                        &child,
                        n_child_ref,
                        &scratch_ibs,
                        n_ref_haps,
                        &mut pool,
                        &mut offsets,
                        &mut targ_hap_to_set,
                    );
                } else {
                    next_parents.push(child);
                }
            }
        }
    }

    for mut child in next_parents {
        let n_ref = partition_ref_count(&child, n_ref_haps);
        if n_haps_per_step < n_ref {
            let child0 = child[0] as i64;
            let (ref_slice, targ_slice) = child.split_at_mut(n_ref);
            shuffle_prefix(ref_slice, n_haps_per_step, seed.wrapping_add(child0), java_rng);
            let selected = &mut ref_slice[..n_haps_per_step];
            selected.sort_unstable();
            push_ibs_set(
                targ_slice,
                0,
                selected,
                n_ref_haps,
                &mut pool,
                &mut offsets,
                &mut targ_hap_to_set,
            );
        } else {
            push_ibs_set(
                &child,
                n_ref,
                &child[..n_ref],
                n_ref_haps,
                &mut pool,
                &mut offsets,
                &mut targ_hap_to_set,
            );
        }
    }

    StepIbsData {
        pool,
        offsets,
        targ_hap_to_set,
    }
}

fn push_ibs_set(
    child: &[u32],
    first_targ_idx: usize,
    ibs_list: &[u32],
    n_ref_haps: usize,
    pool: &mut Vec<u32>,
    offsets: &mut Vec<u32>,
    targ_hap_to_set: &mut [u32],
) {
    let set_id = (offsets.len() - 1) as u32;
    pool.extend_from_slice(ibs_list);
    offsets.push(pool.len() as u32);
    for &hap in &child[first_targ_idx..] {
        targ_hap_to_set[(hap as usize) - n_ref_haps] = set_id;
    }
}

#[inline]
fn partition_ref_count(haps: &[u32], n_ref_haps: usize) -> usize {
    let nr = n_ref_haps as u32;
    haps.partition_point(|&h| h < nr)
}

fn init_partition(
    coded_step: &StepSeqs,
    n_ref_haps: usize,
    seq_to_bucket: &mut Vec<usize>,
) -> Vec<Vec<u32>> {
    seq_to_bucket.clear();
    seq_to_bucket.resize(coded_step.n_seqs(), usize::MAX);
    let n_haps = coded_step.len();
    let mut children: Vec<Vec<u32>> = Vec::new();
    for h in n_ref_haps..n_haps {
        let seq = coded_step.get(h);
        if seq_to_bucket[seq] == usize::MAX {
            seq_to_bucket[seq] = children.len();
            children.push(Vec::new());
        }
    }
    for h in 0..n_haps {
        let seq = coded_step.get(h);
        let b = seq_to_bucket[seq];
        if b != usize::MAX {
            children[b].push(h as u32);
        }
    }
    children
}

fn partition(
    parent: &[u32],
    coded_step: &StepSeqs,
    n_ref_haps: usize,
    seq_to_bucket: &mut Vec<usize>,
) -> Vec<Vec<u32>> {
    seq_to_bucket.clear();
    seq_to_bucket.resize(coded_step.n_seqs(), usize::MAX);
    let mut children: Vec<Vec<u32>> = Vec::new();
    let targ_start = partition_ref_count(parent, n_ref_haps);
    for &hap in &parent[targ_start..] {
        let seq = coded_step.get(hap as usize);
        if seq_to_bucket[seq] == usize::MAX {
            seq_to_bucket[seq] = children.len();
            children.push(Vec::new());
        }
    }
    for &hap in parent {
        let seq = coded_step.get(hap as usize);
        let b = seq_to_bucket[seq];
        if b != usize::MAX {
            children[b].push(hap);
        }
    }
    children
}

#[allow(clippy::too_many_arguments)]
fn build_ibs_haps(
    parent: &[u32],
    child: &[u32],
    n_child_ref: usize,
    n_ref_haps: usize,
    n_haps_per_step: usize,
    seed: i64,
    java_rng: bool,
    scratch_uniq: &mut Vec<u32>,
    out: &mut Vec<u32>,
) {
    out.clear();
    out.extend_from_slice(&child[..n_child_ref]);
    let needed = n_haps_per_step - n_child_ref;
    if needed > 0 {
        let n_parent_ref = partition_ref_count(parent, n_ref_haps);
        uniq_to_parent(
            &parent[..n_parent_ref],
            &child[..n_child_ref],
            scratch_uniq,
        );
        let n_pick = needed.min(scratch_uniq.len());
        if n_pick > 0 {
            let rng_seed = seed.wrapping_add(parent[0] as i64);
            shuffle_prefix(scratch_uniq, n_pick, rng_seed, java_rng);
            out.extend_from_slice(&scratch_uniq[..n_pick]);
        }
    }
    out.sort_unstable();
}

fn uniq_to_parent(parent_refs: &[u32], child_refs: &[u32], out: &mut Vec<u32>) {
    out.clear();
    if child_refs.is_empty() {
        out.extend_from_slice(parent_refs);
        return;
    }
    let last_c = child_refs.len() - 1;
    let mut c = 0usize;
    let mut c_val = child_refs[0];
    for &p_val in parent_refs {
        while c_val < p_val && c < last_c {
            c += 1;
            c_val = child_refs[c];
        }
        if p_val != c_val {
            out.push(p_val);
        }
    }
}

fn shuffle_prefix(slice: &mut [u32], n_elements: usize, seed: i64, java_rng: bool) {
    if n_elements == 0 || slice.is_empty() {
        return;
    }
    let k = n_elements.min(slice.len());
    if java_rng {
        let mut rng = JavaRng::new(seed);
        rng.shuffle_prefix(slice, k);
    } else {
        let mut state = (seed as u64) ^ 0x9E37_79B9_7F4A_7C15;
        let len = slice.len();
        for j in 0..k {
            state = splitmix64_next(state);
            let bound = (len - j) as u64;
            let x = ((state as u128 * bound as u128) >> 64) as usize;
            slice.swap(j, j + x);
        }
    }
}

#[inline]
fn splitmix64_next(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
