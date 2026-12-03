//! IBS2 segment discovery and homozygosity-mismatch constraints,
//! matching `beagle5/phase/{Ibs2,Ibs2Markers,Ibs2Sets,SampleSeg}.java`.

use beaglers_core::{MarkerMap, TargetGT};
use rayon::prelude::*;
use std::cmp::Ordering;

const MAX_MISS_FREQ: f32 = 0.1;
const MIN_MINOR_FREQ: f32 = 0.1;
const MIN_MARKER_CNT: usize = 50;
const MIN_INTERMARKER_CM: f64 = 0.02;
const MAX_MISS_STEP_FREQ: f32 = 0.1;
const MIN_IBS2_CM: f64 = 2.0;
const MAX_IBD_GAP_CM: f64 = 4.0;

/// A genotype segment shared with `sample` across `[start, incl_end]`
/// (`beagle5/phase/SampleSeg.java`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleSeg {
    pub sample: usize,
    pub start: usize,
    pub incl_end: usize,
}

impl SampleSeg {
    pub fn new(sample: usize, start: usize, incl_end: usize) -> Self {
        assert!(start <= incl_end, "SampleSeg: start ({start}) > incl_end ({incl_end})");
        Self {
            sample,
            start,
            incl_end,
        }
    }

    #[inline]
    pub fn cmp_by_sample(a: &Self, b: &Self) -> Ordering {
        a.sample
            .cmp(&b.sample)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.incl_end.cmp(&b.incl_end))
    }
}

impl Ord for SampleSeg {
    fn cmp(&self, other: &Self) -> Ordering {
        self.start
            .cmp(&other.start)
            .then_with(|| self.incl_end.cmp(&other.incl_end))
            .then_with(|| self.sample.cmp(&other.sample))
    }
}

impl PartialOrd for SampleSeg {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Markers and step intervals used to detect IBS2 segments
/// (`beagle5/phase/Ibs2Markers.java`).
#[derive(Debug, Clone)]
pub struct Ibs2Markers {
    use_marker: Vec<bool>,
    step_starts: Vec<usize>,
}

impl Ibs2Markers {
    pub fn new(targ_gt: &TargetGT, map: &MarkerMap, maf: &[f32]) -> Self {
        assert_eq!(map.len(), targ_gt.n_markers());
        assert_eq!(maf.len(), targ_gt.n_markers());

        let n_markers = targ_gt.n_markers();
        let n_haps = targ_gt.n_haps();
        let max_miss = (MAX_MISS_FREQ * (n_haps as f32)).ceil() as usize;

        let mut use_marker: Vec<bool> = (0..n_markers)
            .into_par_iter()
            .map(|m| {
                if maf[m] >= MIN_MINOR_FREQ {
                    let mut miss_cnt = 0usize;
                    for h in 0..n_haps {
                        if targ_gt.allele(m, h) < 0 {
                            miss_cnt += 1;
                        }
                    }
                    miss_cnt <= max_miss
                } else {
                    false
                }
            })
            .collect();

        let step_starts = Self::compute_step_starts(&mut use_marker, map.gen_pos());
        Self {
            use_marker,
            step_starts,
        }
    }

    fn compute_step_starts(use_marker: &mut [bool], gen_pos: &[f64]) -> Vec<usize> {
        let n_markers = gen_pos.len();
        let mut indices = Vec::with_capacity((n_markers >> 6).max(1));
        if n_markers == 0 {
            return indices;
        }
        let mut last_start = 0usize;
        let mut next = Self::next_start(gen_pos, last_start, use_marker);
        // Combines the last two steps, matching Java Ibs2Markers.java
        while next < n_markers {
            indices.push(last_start);
            last_start = next;
            next = Self::next_start(gen_pos, next, use_marker);
        }
        indices
    }

    fn next_start(gen_pos: &[f64], start: usize, use_marker: &mut [bool]) -> usize {
        let cm_pos = gen_pos[start];
        let mut min_cm_pos = cm_pos + MIN_INTERMARKER_CM;
        let mut next = start + 1;
        let mut mkr_cnt = 0usize;
        while next < use_marker.len() && mkr_cnt < MIN_MARKER_CNT {
            if use_marker[next] {
                let pos = gen_pos[next];
                if pos < min_cm_pos {
                    use_marker[next] = false;
                } else {
                    mkr_cnt += 1;
                    min_cm_pos = pos + MIN_INTERMARKER_CM;
                }
            }
            next += 1;
        }
        next
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.use_marker.len()
    }

    pub fn markers(&self, start: usize, end: usize) -> Vec<usize> {
        assert!(start <= end && end <= self.use_marker.len());
        let mut out = Vec::with_capacity(end - start);
        for (m, &use_m) in self.use_marker[start..end].iter().enumerate() {
            if use_m {
                out.push(start + m);
            }
        }
        out
    }

    #[inline]
    pub fn step_starts(&self) -> &[usize] {
        &self.step_starts
    }
}

#[derive(Clone)]
struct SampClust {
    samples: Vec<usize>,
    is_homozygous: bool,
}

/// Partition of samples into IBS2-consistent clusters per step
/// (`beagle5/phase/Ibs2Sets.java`).
#[derive(Debug, Clone)]
pub struct Ibs2Sets {
    n_targ_samples: usize,
    n_markers_m1: usize,
    window_starts: Vec<usize>,
    /// `[window][targ_sample] -> Vec<other_sample>`
    ibs2_sets: Vec<Vec<Vec<usize>>>,
}

impl Ibs2Sets {
    pub fn new(targ_gt: &TargetGT, ibs2_markers: &Ibs2Markers) -> Self {
        assert_eq!(targ_gt.n_markers(), ibs2_markers.n_markers());
        let n_markers = targ_gt.n_markers();
        let n_markers_m1 = n_markers.saturating_sub(1);
        let n_targ_samples = targ_gt.n_samples();
        let window_starts = ibs2_markers.step_starts().to_vec();

        let ibs2_sets: Vec<Vec<Vec<usize>>> = (0..window_starts.len())
            .into_par_iter()
            .map(|w| Self::compute_window_sets(targ_gt, ibs2_markers, &window_starts, w))
            .collect();

        Self {
            n_targ_samples,
            n_markers_m1,
            window_starts,
            ibs2_sets,
        }
    }

    fn compute_window_sets(
        targ_gt: &TargetGT,
        ibs2_markers: &Ibs2Markers,
        w_starts: &[usize],
        w: usize,
    ) -> Vec<Vec<usize>> {
        let start = w_starts[w];
        let end = if w + 1 < w_starts.len() {
            w_starts[w + 1]
        } else {
            targ_gt.n_markers()
        };
        let step_markers = ibs2_markers.markers(start, end);
        let mut partition = vec![Self::init_cluster(targ_gt, &step_markers)];
        for &m in &step_markers {
            let mut next_partition = Vec::with_capacity(partition.len() * 2);
            for clust in &partition {
                Self::partition_cluster(targ_gt, clust, m, &mut next_partition);
            }
            partition = next_partition;
        }
        Self::collect_results(&partition, targ_gt.n_samples())
    }

    fn init_cluster(targ_gt: &TargetGT, step_markers: &[usize]) -> SampClust {
        let n_targ_samples = targ_gt.n_samples();
        let mut miss_cnt = vec![0usize; n_targ_samples];
        for &m in step_markers {
            for (s, cnt) in miss_cnt.iter_mut().enumerate() {
                let h1 = s << 1;
                if targ_gt.allele(m, h1) < 0 || targ_gt.allele(m, h1 | 1) < 0 {
                    *cnt += 1;
                }
            }
        }
        let max_miss = (MAX_MISS_STEP_FREQ * (step_markers.len() as f32)).floor() as usize;
        let samples = (0..n_targ_samples)
            .filter(|&s| miss_cnt[s] <= max_miss)
            .collect();
        SampClust {
            samples,
            is_homozygous: true,
        }
    }

    fn partition_cluster(
        targ_gt: &TargetGT,
        parent: &SampClust,
        m: usize,
        out: &mut Vec<SampClust>,
    ) {
        let n_alleles = targ_gt.markers().n_alleles(m) as usize;
        let n_gt = (n_alleles * (n_alleles + 1)) >> 1;
        let mut gt_to_list: Vec<Option<Vec<usize>>> = vec![None; n_gt];
        let mut missing: Vec<usize> = Vec::with_capacity(32);

        for &s in &parent.samples {
            let h1 = s << 1;
            let a1 = targ_gt.allele(m, h1);
            let a2 = targ_gt.allele(m, h1 | 1);
            if a1 < 0 || a2 < 0 {
                missing.push(s);
                for slot in gt_to_list.iter_mut().flatten() {
                    slot.push(s);
                }
            } else {
                let (lo, hi) = if a1 <= a2 {
                    (a1 as usize, a2 as usize)
                } else {
                    (a2 as usize, a1 as usize)
                };
                let gt_idx = ((hi * (hi + 1)) >> 1) + lo;
                let list = gt_to_list[gt_idx].get_or_insert_with(|| missing.clone());
                list.push(s);
            }
        }

        for (gt_idx, list_opt) in gt_to_list.into_iter().enumerate() {
            if let Some(list) = list_opt
                && list.len() > 1
            {
                let is_hom = parent.is_homozygous && is_hom_gt_index(gt_idx, n_alleles);
                out.push(SampClust {
                    samples: list,
                    is_homozygous: is_hom,
                });
            }
        }
    }

    fn collect_results(ibd2_lists: &[SampClust], n_targ_samples: usize) -> Vec<Vec<usize>> {
        let mut results: Vec<Vec<usize>> = vec![Vec::new(); n_targ_samples];
        for clust in ibd2_lists {
            if !clust.is_homozygous {
                let ia = &clust.samples;
                debug_assert!(ia.len() > 1);
                for &s in ia {
                    if results[s].is_empty() {
                        results[s] = ia.clone();
                    } else {
                        results[s].extend_from_slice(ia);
                        results[s].sort_unstable();
                        results[s].dedup();
                    }
                }
            }
        }
        results
    }

    #[inline]
    pub fn n_targ_samples(&self) -> usize {
        self.n_targ_samples
    }

    pub fn seg_list(&self, sample: usize) -> Vec<SampleSeg> {
        let mut list = Vec::new();
        for (w, w_sets) in self.ibs2_sets.iter().enumerate() {
            let ia = &w_sets[sample];
            if !ia.is_empty() {
                let start = self.window_starts[w];
                let incl_end = if w + 1 < self.window_starts.len() {
                    self.window_starts[w + 1] - 1
                } else {
                    self.n_markers_m1
                };
                for &s2 in ia {
                    if s2 != sample {
                        list.push(SampleSeg::new(s2, start, incl_end));
                    }
                }
            }
        }
        list
    }
}

#[inline]
fn is_hom_gt_index(gt_idx: usize, n_alleles: usize) -> bool {
    for a in 0..n_alleles {
        if ((a * (a + 1)) >> 1) + a == gt_idx {
            return true;
        }
    }
    false
}

/// Immutable IBS2 segments shared between pairs of target samples
/// (`beagle5/phase/Ibs2.java`).
#[derive(Debug, Clone)]
pub struct Ibs2 {
    n_markers: usize,
    sample_segs: Vec<Vec<SampleSeg>>,
}

impl Ibs2 {
    pub fn new(targ_gt: &TargetGT, map: &MarkerMap, maf: &[f32]) -> Self {
        let ibs2_markers = Ibs2Markers::new(targ_gt, map, maf);
        let ibs2_sets = Ibs2Sets::new(targ_gt, &ibs2_markers);
        let gen_pos = map.gen_pos();
        let n_markers = targ_gt.n_markers();
        let sample_segs: Vec<Vec<SampleSeg>> = (0..targ_gt.n_samples())
            .into_par_iter()
            .map(|s| Self::ibs2_segments(targ_gt, gen_pos, &ibs2_sets, s))
            .collect();
        Self {
            n_markers,
            sample_segs,
        }
    }

    fn ibs2_segments(
        targ_gt: &TargetGT,
        gen_pos: &[f64],
        ibs2_sets: &Ibs2Sets,
        sample: usize,
    ) -> Vec<SampleSeg> {
        let mut seg_list = ibs2_sets.seg_list(sample);
        seg_list.sort_by(SampleSeg::cmp_by_sample);
        seg_list = Self::merge_segments(seg_list, gen_pos);
        for ss in &mut seg_list {
            *ss = Self::extend(targ_gt, sample, *ss);
        }
        seg_list = Self::merge_segments(seg_list, gen_pos);
        seg_list.retain(|ss| (gen_pos[ss.incl_end] - gen_pos[ss.start]) >= MIN_IBS2_CM);
        seg_list
    }

    fn merge_segments(list: Vec<SampleSeg>, gen_pos: &[f64]) -> Vec<SampleSeg> {
        if list.len() < 2 {
            return list;
        }
        let mut merged = Vec::with_capacity(list.len());
        let mut prev = list[0];
        for &next in &list[1..] {
            let gap_cm = gen_pos[next.start] - gen_pos[prev.incl_end];
            if prev.sample == next.sample && gap_cm <= MAX_IBD_GAP_CM {
                debug_assert!(prev.incl_end <= next.incl_end);
                prev = SampleSeg::new(prev.sample, prev.start, next.incl_end);
            } else {
                merged.push(prev);
                prev = next;
            }
        }
        merged.push(prev);
        merged
    }

    fn extend(targ_gt: &TargetGT, sample: usize, ss: SampleSeg) -> SampleSeg {
        let n_markers = targ_gt.n_markers();
        let sample2 = ss.sample;
        let mut incl_start = ss.start;
        let mut excl_end = ss.incl_end + 1;
        while incl_start > 0 && Self::is_ibs2_at(targ_gt, incl_start - 1, sample, sample2) {
            incl_start -= 1;
        }
        while excl_end < n_markers && Self::is_ibs2_at(targ_gt, excl_end, sample, sample2) {
            excl_end += 1;
        }
        SampleSeg::new(sample2, incl_start, excl_end - 1)
    }

    #[inline]
    fn is_ibs2_at(targ_gt: &TargetGT, m: usize, s1: usize, s2: usize) -> bool {
        let hap1 = s1 << 1;
        let hap2 = s2 << 1;
        let a1 = targ_gt.allele(m, hap1);
        let a2 = targ_gt.allele(m, hap1 | 1);
        let b1 = targ_gt.allele(m, hap2);
        let b2 = targ_gt.allele(m, hap2 | 1);
        Self::are_phase_consistent(a1, a2, b1, b2) || Self::are_phase_consistent(a1, a2, b2, b1)
    }

    #[inline]
    fn are_phase_consistent(a1: i16, a2: i16, b1: i16, b2: i16) -> bool {
        (a1 < 0 || b1 < 0 || a1 == b1) && (a2 < 0 || b2 < 0 || a2 == b2)
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.n_markers
    }

    #[inline]
    pub fn n_targ_samples(&self) -> usize {
        self.sample_segs.len()
    }

    #[inline]
    pub fn n_ibs2_segments(&self, targ_sample: usize) -> usize {
        self.sample_segs[targ_sample].len()
    }

    #[inline]
    pub fn are_ibs2(&self, targ_sample: usize, other_sample: usize, marker: usize) -> bool {
        assert!(targ_sample < self.sample_segs.len());
        assert!(marker < self.n_markers);
        if targ_sample == other_sample {
            return true;
        }
        let segs = &self.sample_segs[targ_sample];
        if segs.is_empty() || other_sample >= self.sample_segs.len() {
            return false;
        }
        segs.iter()
            .any(|ss| ss.sample == other_sample && ss.start <= marker && marker <= ss.incl_end)
    }

    #[inline]
    pub fn are_ibs2_range(
        &self,
        targ_sample: usize,
        other_sample: usize,
        start: usize,
        incl_end: usize,
    ) -> bool {
        debug_assert!(start <= incl_end);
        if targ_sample == other_sample {
            return true;
        }
        if other_sample >= self.sample_segs.len() {
            return false;
        }
        let segs = &self.sample_segs[targ_sample];
        if segs.is_empty() {
            return false;
        }
        if segs.len() <= 8 {
            segs.iter()
                .any(|ss| ss.sample == other_sample && start <= ss.incl_end && ss.start <= incl_end)
        } else {
            let pos = segs.partition_point(|ss| ss.sample < other_sample);
            for ss in &segs[pos..] {
                if ss.sample != other_sample {
                    break;
                }
                if start <= ss.incl_end && ss.start <= incl_end {
                    return true;
                }
            }
            false
        }
    }
}
