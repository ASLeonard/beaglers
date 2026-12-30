//! IBS2 segment discovery and homozygosity-mismatch constraints,
//! matching `beagle5/phase/{Ibs2,Ibs2Markers,Ibs2Sets,SampleSeg}.java`.

use crate::core::{MarkerMap, Steps, TargetGT, TargetRow};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering as AtomicOrdering};

const BED_MISSING_HAPS_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut m = 0u8;
        if (b & 0b11) == 0b01 {
            m += 2;
        }
        if ((b >> 2) & 0b11) == 0b01 {
            m += 2;
        }
        if ((b >> 4) & 0b11) == 0b01 {
            m += 2;
        }
        if ((b >> 6) & 0b11) == 0b01 {
            m += 2;
        }
        lut[b] = m;
        b += 1;
    }
    lut
};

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
    pub sample: u32,
    pub start: u32,
    pub incl_end: u32,
}

impl SampleSeg {
    pub fn new(sample: usize, start: usize, incl_end: usize) -> Self {
        assert!(start <= incl_end, "SampleSeg: start ({start}) > incl_end ({incl_end})");
        Self {
            sample: u32::try_from(sample).expect("SampleSeg sample index exceeds u32::MAX"),
            start: u32::try_from(start).expect("SampleSeg start index exceeds u32::MAX"),
            incl_end: u32::try_from(incl_end).expect("SampleSeg incl_end index exceeds u32::MAX"),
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
        let n_samples = targ_gt.n_samples();
        let spliced_ov = targ_gt.spliced_overlap_markers();
        let max_miss = (MAX_MISS_FREQ * (n_haps as f32)).ceil() as usize;

        let mut use_marker: Vec<bool> = (0..n_markers)
            .into_par_iter()
            .map(|m| {
                if maf[m] >= MIN_MINOR_FREQ {
                    if m >= spliced_ov
                        && let TargetRow::PackedBed(bytes) = targ_gt.row(m)
                    {
                        let full_bytes = n_samples >> 2;
                        let mut miss_cnt = 0usize;
                        for &b in &bytes[..full_bytes] {
                            miss_cnt += BED_MISSING_HAPS_LUT[b as usize] as usize;
                            if miss_cnt > max_miss {
                                return false;
                            }
                        }
                        let rem = n_samples & 3;
                        if rem > 0 {
                            let last = bytes[full_bytes];
                            for k in 0..rem {
                                if ((last >> (k << 1)) & 0b11) == 0b01 {
                                    miss_cnt += 2;
                                }
                            }
                        }
                        miss_cnt <= max_miss
                    } else {
                        let mut miss_cnt = 0usize;
                        for h in 0..n_haps {
                            if targ_gt.allele(m, h) < 0 {
                                miss_cnt += 1;
                                if miss_cnt > max_miss {
                                    return false;
                                }
                            }
                        }
                        miss_cnt <= max_miss
                    }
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
    samples: Vec<u32>,
    is_homozygous: bool,
}

#[derive(Debug, Clone, Default)]
enum SampleClusterRef {
    #[default]
    Empty,
    Single(Arc<[u32]>),
    Multi(Vec<Arc<[u32]>>),
}

/// Partition of samples into IBS2-consistent clusters per step
/// (`beagle5/phase/Ibs2Sets.java`).
#[derive(Debug, Clone)]
pub struct Ibs2Sets {
    n_targ_samples: usize,
    n_markers_m1: usize,
    window_starts: Vec<usize>,
    /// `[window][targ_sample] -> shared Arc<[u32]> cluster slice(s)`
    ibs2_sets: Vec<Vec<SampleClusterRef>>,
}

impl Ibs2Sets {
    pub fn new(targ_gt: &TargetGT, ibs2_markers: &Ibs2Markers) -> Self {
        Self::new_filtered(targ_gt, ibs2_markers, None)
    }

    pub fn new_filtered(
        targ_gt: &TargetGT,
        ibs2_markers: &Ibs2Markers,
        exclude_sample: Option<&[bool]>,
    ) -> Self {
        assert_eq!(targ_gt.n_markers(), ibs2_markers.n_markers());
        let n_markers = targ_gt.n_markers();
        let n_markers_m1 = n_markers.saturating_sub(1);
        let n_targ_samples = targ_gt.n_samples();
        let window_starts = ibs2_markers.step_starts().to_vec();

        let ibs2_sets: Vec<Vec<SampleClusterRef>> = (0..window_starts.len())
            .into_par_iter()
            .map(|w| {
                Self::compute_window_sets(
                    targ_gt,
                    ibs2_markers,
                    &window_starts,
                    w,
                    exclude_sample,
                )
            })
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
        exclude_sample: Option<&[bool]>,
    ) -> Vec<SampleClusterRef> {
        let start = w_starts[w];
        let end = if w + 1 < w_starts.len() {
            w_starts[w + 1]
        } else {
            targ_gt.n_markers()
        };
        let step_markers = ibs2_markers.markers(start, end);
        let mut partition = vec![Self::init_cluster(targ_gt, &step_markers, exclude_sample)];
        for &m in &step_markers {
            let mut next_partition = Vec::with_capacity(partition.len() * 2);
            for clust in &partition {
                Self::partition_cluster(targ_gt, clust, m, &mut next_partition);
            }
            partition = next_partition;
        }
        Self::collect_results(partition, targ_gt.n_samples())
    }

    fn init_cluster(
        targ_gt: &TargetGT,
        step_markers: &[usize],
        exclude_sample: Option<&[bool]>,
    ) -> SampClust {
        let n_targ_samples = targ_gt.n_samples();
        let mut miss_cnt = vec![0u32; n_targ_samples];
        for &m in step_markers {
            for (s, cnt) in miss_cnt.iter_mut().enumerate() {
                if exclude_sample.is_some_and(|ex| ex[s]) {
                    continue;
                }
                let h1 = s << 1;
                if targ_gt.allele(m, h1) < 0 || targ_gt.allele(m, h1 | 1) < 0 {
                    *cnt += 1;
                }
            }
        }
        let max_miss = (MAX_MISS_STEP_FREQ * (step_markers.len() as f32)).floor() as u32;
        let samples = (0..n_targ_samples)
            .filter(|&s| !exclude_sample.is_some_and(|ex| ex[s]) && miss_cnt[s] <= max_miss)
            .map(|s| u32::try_from(s).expect("sample index exceeds u32::MAX"))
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
        let mut gt_to_list: Vec<Option<Vec<u32>>> = vec![None; n_gt];
        let mut missing: Vec<u32> = Vec::with_capacity(32);

        for &s_u32 in &parent.samples {
            let s = s_u32 as usize;
            let h1 = s << 1;
            let a1 = targ_gt.allele(m, h1);
            let a2 = targ_gt.allele(m, h1 | 1);
            if a1 < 0 || a2 < 0 {
                missing.push(s_u32);
                for slot in gt_to_list.iter_mut().flatten() {
                    slot.push(s_u32);
                }
            } else {
                let (lo, hi) = if a1 <= a2 {
                    (a1 as usize, a2 as usize)
                } else {
                    (a2 as usize, a1 as usize)
                };
                let gt_idx = ((hi * (hi + 1)) >> 1) + lo;
                let list = gt_to_list[gt_idx].get_or_insert_with(|| missing.clone());
                list.push(s_u32);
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

    fn collect_results(
        ibd2_lists: Vec<SampClust>,
        n_targ_samples: usize,
    ) -> Vec<SampleClusterRef> {
        let mut results: Vec<SampleClusterRef> = vec![SampleClusterRef::Empty; n_targ_samples];
        for clust in ibd2_lists {
            if !clust.is_homozygous {
                debug_assert!(clust.samples.len() > 1);
                let shared: Arc<[u32]> = Arc::from(clust.samples);
                for &s_u32 in shared.iter() {
                    let s = s_u32 as usize;
                    let slot = &mut results[s];
                    match slot {
                        SampleClusterRef::Empty => {
                            *slot = SampleClusterRef::Single(Arc::clone(&shared));
                        }
                        SampleClusterRef::Single(first) => {
                            let first_arc = Arc::clone(first);
                            *slot = SampleClusterRef::Multi(vec![first_arc, Arc::clone(&shared)]);
                        }
                        SampleClusterRef::Multi(vec) => {
                            vec.push(Arc::clone(&shared));
                        }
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
        self.seg_list_filtered(sample, 0)
    }

    fn seg_list_upper(&self, sample: usize) -> Vec<SampleSeg> {
        self.seg_list_filtered(sample, sample + 1)
    }

    fn seg_list_filtered(&self, sample: usize, min_other: usize) -> Vec<SampleSeg> {
        let mut list = Vec::new();
        let mut merged_scratch: Vec<u32> = Vec::new();
        for (w, w_sets) in self.ibs2_sets.iter().enumerate() {
            let start = self.window_starts[w];
            let incl_end = if w + 1 < self.window_starts.len() {
                self.window_starts[w + 1] - 1
            } else {
                self.n_markers_m1
            };
            match &w_sets[sample] {
                SampleClusterRef::Empty => {}
                SampleClusterRef::Single(ia) => {
                    for &s2 in ia.iter() {
                        let s2_usize = s2 as usize;
                        if s2_usize >= min_other && s2_usize != sample {
                            list.push(SampleSeg::new(s2_usize, start, incl_end));
                        }
                    }
                }
                SampleClusterRef::Multi(clusters) => {
                    merged_scratch.clear();
                    for c in clusters.iter() {
                        merged_scratch.extend_from_slice(c);
                    }
                    merged_scratch.sort_unstable();
                    merged_scratch.dedup();
                    for &s2 in &merged_scratch {
                        let s2_usize = s2 as usize;
                        if s2_usize >= min_other && s2_usize != sample {
                            list.push(SampleSeg::new(s2_usize, start, incl_end));
                        }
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

struct BiallelicGenotypePlanes {
    n_markers: usize,
    words_per_sample: usize,
    last_word_mask: u64,
    b0: Vec<u64>,
    b1: Vec<u64>,
}

impl BiallelicGenotypePlanes {
    fn try_build(targ_gt: &TargetGT) -> Option<Self> {
        let n_markers = targ_gt.n_markers();
        let n_samples = targ_gt.n_samples();
        if n_markers == 0 || n_samples == 0 {
            return None;
        }
        let spliced_ov = targ_gt.spliced_overlap_markers();
        let markers = targ_gt.markers();
        for m in 0..n_markers {
            if markers.n_alleles(m) > 2 {
                return None;
            }
            if m >= spliced_ov && matches!(targ_gt.row(m), TargetRow::Dense { .. }) {
                return None;
            }
        }

        let words_per_sample = n_markers.div_ceil(64);
        let tail_bits = n_markers & 63;
        let last_word_mask = if tail_bits == 0 {
            u64::MAX
        } else {
            (1u64 << tail_bits) - 1
        };

        let total_words = n_samples * words_per_sample;
        let mut b0 = vec![0u64; total_words];
        let mut b1 = vec![0u64; total_words];

        const SAMPLE_BLOCK: usize = 256;
        let block_words = SAMPLE_BLOCK * words_per_sample;

        let fill_block = |(block_idx, (b0_blk, b1_blk)): (usize, (&mut [u64], &mut [u64]))| {
            let s_start = block_idx * SAMPLE_BLOCK;
            let block_samples = b0_blk.len() / words_per_sample;
            let mut w_b0 = [0u64; SAMPLE_BLOCK];
            let mut w_b1 = [0u64; SAMPLE_BLOCK];

            for w in 0..words_per_sample {
                let m_start = w << 6;
                let m_end = (m_start + 64).min(n_markers);
                w_b0[..block_samples].fill(0);
                w_b1[..block_samples].fill(0);

                for (bit, m) in (m_start..m_end).enumerate() {
                    let bit_mask = 1u64 << bit;
                    if m < spliced_ov {
                        for ls in 0..block_samples {
                            let s = s_start + ls;
                            let h1 = s << 1;
                            let a1 = targ_gt.allele(m, h1);
                            let a2 = targ_gt.allele(m, h1 | 1);
                            if a1 < 0 || a2 < 0 {
                                w_b0[ls] |= bit_mask;
                                w_b1[ls] |= bit_mask;
                            } else {
                                if a1 != a2 {
                                    w_b0[ls] |= bit_mask;
                                }
                                if (a1 & a2) != 0 {
                                    w_b1[ls] |= bit_mask;
                                }
                            }
                        }
                    } else {
                        match targ_gt.row(m) {
                            TargetRow::PackedBed(bytes) => {
                                for ls in 0..block_samples {
                                    let s = s_start + ls;
                                    let code = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                                    if ((code ^ (code >> 1)) & 1) != 0 {
                                        w_b0[ls] |= bit_mask;
                                    }
                                    if (code & 2) == 0 {
                                        w_b1[ls] |= bit_mask;
                                    }
                                }
                            }
                            TargetRow::PhasedBiallelic(bytes) => {
                                for ls in 0..block_samples {
                                    let s = s_start + ls;
                                    let code = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                                    if code == 1 || code == 2 {
                                        w_b0[ls] |= bit_mask;
                                    } else if code == 3 {
                                        w_b1[ls] |= bit_mask;
                                    }
                                }
                            }
                            TargetRow::Biallelic4Bit { data, .. } => {
                                for ls in 0..block_samples {
                                    let s = s_start + ls;
                                    let code = (data[s >> 1] >> ((s & 1) << 2)) & 0x0F;
                                    if code >= 8 {
                                        w_b0[ls] |= bit_mask;
                                        w_b1[ls] |= bit_mask;
                                    } else {
                                        let c2 = code & 0b11;
                                        if c2 == 1 || c2 == 2 {
                                            w_b0[ls] |= bit_mask;
                                        } else if c2 == 3 {
                                            w_b1[ls] |= bit_mask;
                                        }
                                    }
                                }
                            }
                            TargetRow::Dense { .. } => unreachable!(),
                        }
                    }
                }

                for ls in 0..block_samples {
                    let dst = ls * words_per_sample + w;
                    b0_blk[dst] = w_b0[ls];
                    b1_blk[dst] = w_b1[ls];
                }
            }
        };

        if n_samples * words_per_sample >= 4096 {
            b0.par_chunks_mut(block_words)
                .zip(b1.par_chunks_mut(block_words))
                .enumerate()
                .for_each(fill_block);
        } else {
            b0.chunks_mut(block_words)
                .zip(b1.chunks_mut(block_words))
                .enumerate()
                .for_each(fill_block);
        }

        Some(Self {
            n_markers,
            words_per_sample,
            last_word_mask,
            b0,
            b1,
        })
    }

    #[inline(always)]
    fn mismatch_word(&self, base1: usize, base2: usize, w: usize) -> u64 {
        let a0 = self.b0[base1 + w];
        let a1 = self.b1[base1 + w];
        let c0 = self.b0[base2 + w];
        let c1 = self.b1[base2 + w];
        ((a0 ^ c0) | (a1 ^ c1)) & !((a0 & a1) | (c0 & c1))
    }

    fn extend(&self, s1: usize, ss: SampleSeg) -> SampleSeg {
        let s2 = ss.sample as usize;
        let base1 = s1 * self.words_per_sample;
        let base2 = s2 * self.words_per_sample;

        let mut incl_start = ss.start as usize;
        while incl_start > 0 {
            let prev = incl_start - 1;
            let w = prev >> 6;
            let bit = prev & 63;
            let mask = u64::MAX >> (63 - bit);
            let mm = self.mismatch_word(base1, base2, w) & mask;
            if mm == 0 {
                incl_start = w << 6;
            } else {
                let high_bit = 63 - (mm.leading_zeros() as usize);
                incl_start = (w << 6) + high_bit + 1;
                break;
            }
        }

        let mut excl_end = ss.incl_end as usize + 1;
        while excl_end < self.n_markers {
            let w = excl_end >> 6;
            let bit = excl_end & 63;
            let mut mask = u64::MAX << bit;
            if w + 1 == self.words_per_sample {
                mask &= self.last_word_mask;
            }
            let mm = self.mismatch_word(base1, base2, w) & mask;
            if mm == 0 {
                excl_end = ((w + 1) << 6).min(self.n_markers);
            } else {
                let low_bit = mm.trailing_zeros() as usize;
                excl_end = (w << 6) + low_bit;
                break;
            }
        }

        SampleSeg::new(s2, incl_start, excl_end - 1)
    }
}

const COMPACT_SAMPLE_BITS: u32 = 18;
const COMPACT_MAX_SAMPLES: usize = 1 << COMPACT_SAMPLE_BITS;
const COMPACT_MARKER_BITS: u32 = 13;
const COMPACT_MAX_MARKERS: usize = 1 << COMPACT_MARKER_BITS;
const COMPACT_OV_OFF_BITS: u32 = 27;
const COMPACT_MAX_OV_LEN: usize = 1 << COMPACT_OV_OFF_BITS;

const COMPACT21_SAMPLE_BITS: u32 = 21;
const COMPACT21_MAX_SAMPLES: usize = 1 << COMPACT21_SAMPLE_BITS;
const COMPACT21_MARKER_BITS: u32 = 10;
const COMPACT21_MAX_MARKERS: usize = 1 << COMPACT21_MARKER_BITS;
const COMPACT21_OV_OFF_BITS: u32 = 21;
const COMPACT21_MAX_OV_LEN: usize = 1 << COMPACT21_OV_OFF_BITS;

const COMPACT_OV_FLAG: u64 = 1u64 << 63;

const WIDE_VAL_MASK: u64 = 0x7FFF_FFFF;
const WIDE_OV_FLAG: u64 = 1u64 << 31;
const OV_LAST_FLAG: u64 = 1u64 << 63;

const _: () = {
    assert!(COMPACT_SAMPLE_BITS * 2 + COMPACT_MARKER_BITS * 2 <= 63);
    assert!(COMPACT_SAMPLE_BITS * 2 + COMPACT_OV_OFF_BITS <= 63);
    assert!(COMPACT21_SAMPLE_BITS * 2 + COMPACT21_MARKER_BITS * 2 <= 63);
    assert!(COMPACT21_SAMPLE_BITS * 2 + COMPACT21_OV_OFF_BITS <= 63);
};

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct CompactBucket {
    slots: [u64; 8],
}

impl CompactBucket {
    const ZERO: Self = Self { slots: [0u64; 8] };
}

#[repr(C, align(64))]
struct AtomicCompactBucket {
    slots: [AtomicU64; 8],
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct WideBucket {
    keys: [u64; 4],
    spans: [u64; 4],
}

impl WideBucket {
    const ZERO: Self = Self {
        keys: [0u64; 4],
        spans: [0u64; 4],
    };
}

#[repr(C, align(64))]
struct AtomicWideBucket {
    keys: [AtomicU64; 4],
    spans: [AtomicU64; 4],
}

const _: () = {
    assert!(std::mem::size_of::<CompactBucket>() == 64);
    assert!(std::mem::align_of::<CompactBucket>() == 64);
    assert!(std::mem::size_of::<AtomicCompactBucket>() == 64);
    assert!(std::mem::align_of::<AtomicCompactBucket>() == 64);
    assert!(std::mem::size_of::<WideBucket>() == 64);
    assert!(std::mem::align_of::<WideBucket>() == 64);
    assert!(std::mem::size_of::<AtomicWideBucket>() == 64);
    assert!(std::mem::align_of::<AtomicWideBucket>() == 64);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompactTier {
    Compact8,
    Compact21,
    Wide16,
}

enum AtomicTableView<'a> {
    Empty,
    Compact8(&'a [AtomicCompactBucket]),
    Compact21(&'a [AtomicCompactBucket]),
    Wide16(&'a [AtomicWideBucket]),
}

struct EpochInsertView<'a> {
    table: AtomicTableView<'a>,
    overflow: &'a [AtomicU64],
    has_segs: &'a [AtomicU64],
}

impl<'a> EpochInsertView<'a> {
    fn new(table: &'a mut Ibs2Table, overflow: &'a mut [u64], has_segs: &'a mut [u64]) -> Self {
        let ov_len = overflow.len();
        // SAFETY: `overflow` and `has_segs` are uniquely borrowed for `'a`, and `AtomicU64`
        // shares identical size and alignment with `u64`.
        let atomic_ov = unsafe {
            std::slice::from_raw_parts(
                overflow
                    .as_mut_ptr()
                    .try_cast_aligned::<AtomicU64>()
                    .expect("aligned AtomicU64 overflow slice"),
                ov_len,
            )
        };
        let atomic_has = if has_segs.is_empty() {
            &[]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    has_segs
                        .as_mut_ptr()
                        .try_cast_aligned::<AtomicU64>()
                        .expect("aligned AtomicU64 has_segs slice"),
                    has_segs.len(),
                )
            }
        };
        // SAFETY: `CompactBucket`/`AtomicCompactBucket` and `WideBucket`/`AtomicWideBucket`
        // share identical 64-byte C layouts (`u64` / `AtomicU64`).
        let tv = match table {
            Ibs2Table::Empty => AtomicTableView::Empty,
            Ibs2Table::Compact8(b) => AtomicTableView::Compact8(unsafe {
                std::slice::from_raw_parts(
                    b.as_mut_ptr()
                        .try_cast_aligned::<AtomicCompactBucket>()
                        .expect("aligned AtomicCompactBucket slice"),
                    b.len(),
                )
            }),
            Ibs2Table::Compact21(b) => AtomicTableView::Compact21(unsafe {
                std::slice::from_raw_parts(
                    b.as_mut_ptr()
                        .try_cast_aligned::<AtomicCompactBucket>()
                        .expect("aligned AtomicCompactBucket slice"),
                    b.len(),
                )
            }),
            Ibs2Table::Wide16(b) => AtomicTableView::Wide16(unsafe {
                std::slice::from_raw_parts(
                    b.as_mut_ptr()
                        .try_cast_aligned::<AtomicWideBucket>()
                        .expect("aligned AtomicWideBucket slice"),
                    b.len(),
                )
            }),
        };
        Self {
            table: tv,
            overflow: atomic_ov,
            has_segs: atomic_has,
        }
    }
}

#[derive(Debug, Clone)]
enum Ibs2Table {
    Empty,
    Compact8(Vec<CompactBucket>),
    Compact21(Vec<CompactBucket>),
    Wide16(Vec<WideBucket>),
}

static EMPTY_TABLE: Ibs2Table = Ibs2Table::Empty;

/// Hoisted per-step view of `Ibs2` that resolves the epoch slice once per PBWT step,
/// eliminating integer divisions from the inner haplotype query loop.
#[derive(Clone, Copy)]
pub struct Ibs2StepView<'a> {
    seg_counts: &'a [u32],
    epoch_has_segs: Option<&'a [u64]>,
    table: &'a Ibs2Table,
    overflow: &'a [u64],
    local_step: u32,
    n_targ: usize,
}

impl<'a> Ibs2StepView<'a> {
    #[inline(always)]
    pub fn has_segments(&self, targ_sample: usize) -> bool {
        if let Some(bits) = self.epoch_has_segs {
            !bits.is_empty() && ((bits[targ_sample >> 6] >> (targ_sample & 63)) & 1) != 0
        } else {
            self.seg_counts[targ_sample] > 0
        }
    }

    #[inline(always)]
    pub fn prefetch_pair(&self, s1: usize, s2: usize) {
        if s1 == s2 || s1 >= self.n_targ || s2 >= self.n_targ {
            return;
        }
        let (lo, hi) = if s1 < s2 {
            (s1 as u32, s2 as u32)
        } else {
            (s2 as u32, s1 as u32)
        };
        prefetch_table(self.table, lo, hi);
    }

    #[inline(always)]
    pub fn are_ibs2(&self, s1: usize, s2: usize) -> bool {
        if s1 == s2 {
            return true;
        }
        if s2 >= self.n_targ {
            return false;
        }
        let (lo, hi) = if s1 < s2 {
            (s1 as u32, s2 as u32)
        } else {
            (s2 as u32, s1 as u32)
        };
        query_table_range(
            self.table,
            self.overflow,
            lo,
            hi,
            self.local_step,
            self.local_step,
        )
    }
}

#[inline(always)]
fn hash_pair(lo: u32, hi: u32) -> u64 {
    let mut x = ((lo as u64) << 32) | (hi as u64);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn fast_range(h: u64, n: usize) -> usize {
    (((h as u128) * (n as u128)) >> 64) as usize
}

#[inline(always)]
fn pack_span(start: u32, incl_end: u32, is_last: bool) -> u64 {
    (start as u64) | ((incl_end as u64) << 32) | if is_last { OV_LAST_FLAG } else { 0 }
}

#[inline(always)]
fn check_overflow_until_last(
    slice: &[u64],
    ov_off: usize,
    start_u32: u32,
    incl_end_u32: u32,
) -> bool {
    let mut i = ov_off;
    loop {
        let packed = slice[i];
        let seg_start = packed as u32;
        let seg_end = ((packed >> 32) & WIDE_VAL_MASK) as u32;
        if start_u32 <= seg_end && seg_start <= incl_end_u32 {
            return true;
        }
        if (packed & OV_LAST_FLAG) != 0 {
            return false;
        }
        i += 1;
    }
}

#[inline(always)]
fn prefetch_table(table: &Ibs2Table, lo: u32, hi: u32) {
    let h = hash_pair(lo, hi);
    match table {
        Ibs2Table::Empty => {}
        Ibs2Table::Compact8(buckets) | Ibs2Table::Compact21(buckets) => {
            let b = fast_range(h, buckets.len());
            prefetch_read(&buckets[b]);
        }
        Ibs2Table::Wide16(buckets) => {
            let b = fast_range(h, buckets.len());
            prefetch_read(&buckets[b]);
        }
    }
}

#[inline(always)]
fn query_compact_range<const SAMPLE_BITS: u32, const MARKER_BITS: u32, const OV_BITS: u32>(
    buckets: &[CompactBucket],
    overflow: &[u64],
    h: u64,
    lo: u32,
    hi: u32,
    start_u32: u32,
    incl_end_u32: u32,
) -> bool {
    let key_mask = (1u64 << (SAMPLE_BITS * 2)) - 1;
    let marker_mask = (1u64 << MARKER_BITS) - 1;
    let ov_mask = (1u64 << OV_BITS) - 1;
    let n_buckets = buckets.len();
    let mut b = fast_range(h, n_buckets);
    let pair_key = ((lo as u64) << SAMPLE_BITS) | (hi as u64);
    loop {
        for &slot in &buckets[b].slots {
            if slot == 0 {
                return false;
            }
            if (slot & key_mask) == pair_key {
                if (slot & COMPACT_OV_FLAG) == 0 {
                    let seg_start = ((slot >> (SAMPLE_BITS * 2)) & marker_mask) as u32;
                    let seg_end =
                        ((slot >> (SAMPLE_BITS * 2 + MARKER_BITS)) & marker_mask) as u32;
                    return start_u32 <= seg_end && seg_start <= incl_end_u32;
                }
                let ov_off = ((slot >> (SAMPLE_BITS * 2)) & ov_mask) as usize;
                return check_overflow_until_last(overflow, ov_off, start_u32, incl_end_u32);
            }
        }
        b += 1;
        if b == n_buckets {
            b = 0;
        }
    }
}

#[inline(always)]
fn query_table_range(
    table: &Ibs2Table,
    overflow: &[u64],
    lo: u32,
    hi: u32,
    start_u32: u32,
    incl_end_u32: u32,
) -> bool {
    let h = hash_pair(lo, hi);
    match table {
        Ibs2Table::Empty => false,
        Ibs2Table::Compact8(buckets) => query_compact_range::<
            COMPACT_SAMPLE_BITS,
            COMPACT_MARKER_BITS,
            COMPACT_OV_OFF_BITS,
        >(buckets, overflow, h, lo, hi, start_u32, incl_end_u32),
        Ibs2Table::Compact21(buckets) => query_compact_range::<
            COMPACT21_SAMPLE_BITS,
            COMPACT21_MARKER_BITS,
            COMPACT21_OV_OFF_BITS,
        >(buckets, overflow, h, lo, hi, start_u32, incl_end_u32),
        Ibs2Table::Wide16(buckets) => {
            let n_buckets = buckets.len();
            let mut b = fast_range(h, n_buckets);
            let pair_key = ((lo as u64) << 32) | (hi as u64);
            loop {
                let bucket = &buckets[b];
                for k in 0..4 {
                    let key = bucket.keys[k];
                    if key == 0 {
                        return false;
                    }
                    if key == pair_key {
                        let span = bucket.spans[k];
                        if (span & WIDE_OV_FLAG) == 0 {
                            let seg_start = (span & WIDE_VAL_MASK) as u32;
                            let seg_end = (span >> 32) as u32;
                            return start_u32 <= seg_end && seg_start <= incl_end_u32;
                        }
                        let ov_off = (span & WIDE_VAL_MASK) as usize;
                        return check_overflow_until_last(overflow, ov_off, start_u32, incl_end_u32);
                    }
                }
                b += 1;
                if b == n_buckets {
                    b = 0;
                }
            }
        }
    }
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a pure hardware hint; valid pointer comes from a live slice element.
    unsafe {
        std::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm pldl1keep` is a pure hardware read-prefetch hint on a valid slice pointer.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = ptr;
}

#[derive(Debug, Clone)]
struct EpochTable {
    has_segs: Vec<u64>,
    table: Ibs2Table,
    overflow: Vec<u64>,
}

#[derive(Debug, Clone)]
enum Ibs2Storage {
    Empty,
    Single {
        table: Ibs2Table,
        overflow: Vec<u64>,
    },
    Epoched {
        epoch_len: usize,
        epochs: Vec<EpochTable>,
    },
}

/// Immutable IBS2 segments shared between pairs of target samples
/// (`beagle5/phase/Ibs2.java`), stored in a canonical `(lo < hi)` 64-byte
/// cache-line-bucketed open-addressed hash table.
#[derive(Debug, Clone)]
pub struct Ibs2 {
    n_markers: usize,
    seg_counts: Vec<u32>,
    storage: Ibs2Storage,
}

#[inline]
fn linear_probe_insert(n_buckets: usize, lo: u32, hi: u32, mut try_claim: impl FnMut(usize) -> bool) {
    let mut b = fast_range(hash_pair(lo, hi), n_buckets);
    while !try_claim(b) {
        b += 1;
        if b == n_buckets {
            b = 0;
        }
    }
}

impl Ibs2 {
    fn empty(n_samples: usize) -> Self {
        Self {
            n_markers: 0,
            seg_counts: vec![0u32; n_samples],
            storage: Ibs2Storage::Empty,
        }
    }

    fn build_upper_segs(
        targ_gt: &TargetGT,
        map: &MarkerMap,
        maf: &[f32],
        exclude_sample: Option<&[bool]>,
    ) -> Vec<Vec<SampleSeg>> {
        let ibs2_markers = Ibs2Markers::new(targ_gt, map, maf);
        let ibs2_sets = Ibs2Sets::new_filtered(targ_gt, &ibs2_markers, exclude_sample);
        let gen_pos = map.gen_pos();
        let n_samples = targ_gt.n_samples();
        let planes = BiallelicGenotypePlanes::try_build(targ_gt);
        (0..n_samples)
            .into_par_iter()
            .map(|s| {
                if exclude_sample.is_some_and(|ex| ex[s]) {
                    Vec::new()
                } else {
                    Self::ibs2_upper_segments(targ_gt, gen_pos, &ibs2_sets, planes.as_ref(), s)
                }
            })
            .collect()
    }

    pub fn new(targ_gt: &TargetGT, map: &MarkerMap, maf: &[f32]) -> Self {
        let _prof = crate::core::profiler::guard_ibs2_build();
        let n_markers = targ_gt.n_markers();
        let n_samples = targ_gt.n_samples();
        let upper_segs = Self::build_upper_segs(targ_gt, map, maf, None);

        let (ibs2, total_directed_segs) =
            Self::from_upper_segs_impl(n_markers, n_samples, &upper_segs, false);
        crate::core::profiler::record_ibs2_stats(ibs2.n_targ_samples(), total_directed_segs);
        ibs2
    }

    /// Builds an IBS2 lookup table indexed directly by PBWT `Steps` coordinates
    /// instead of raw marker indices, shrinking coordinate ranges ~3x for `Compact8`.
    pub fn new_for_steps(targ_gt: &TargetGT, map: &MarkerMap, maf: &[f32], steps: &Steps) -> Self {
        Self::new_for_steps_filtered(targ_gt, map, maf, steps, None)
    }

    /// Like [`Self::new_for_steps`], omitting samples flagged in `exclude_sample` (e.g. `1n`/`0n`
    /// individuals on haploid windows) and short-circuiting to empty when `< 2` diploid samples remain.
    pub fn new_for_steps_filtered(
        targ_gt: &TargetGT,
        map: &MarkerMap,
        maf: &[f32],
        steps: &Steps,
        exclude_sample: Option<&[bool]>,
    ) -> Self {
        let _prof = crate::core::profiler::guard_ibs2_build();
        let n_markers = targ_gt.n_markers();
        let n_samples = targ_gt.n_samples();
        if exclude_sample.is_some_and(|ex| ex.iter().filter(|&&b| !b).count() < 2) {
            let ibs2 = Self::empty(n_samples);
            crate::core::profiler::record_ibs2_stats(ibs2.n_targ_samples(), 0);
            return ibs2;
        }
        let mut upper_segs = Self::build_upper_segs(targ_gt, map, maf, exclude_sample);

        let total_directed_segs = upper_segs.iter().map(|v| v.len()).sum::<usize>() * 2;
        if steps.is_empty() {
            let ibs2 = Self {
                n_markers: 0,
                seg_counts: vec![0u32; n_samples],
                storage: Ibs2Storage::Empty,
            };
            crate::core::profiler::record_ibs2_stats(ibs2.n_targ_samples(), total_directed_segs);
            return ibs2;
        }

        let mut marker_to_step = vec![0u32; n_markers];
        for (step, step_u32) in (0..steps.len()).map(|s| (s, s as u32)) {
            marker_to_step[steps.start(step)..steps.end(step)].fill(step_u32);
        }

        upper_segs.par_iter_mut().for_each(|segs| {
            if segs.is_empty() {
                return;
            }
            let mut write = 0usize;
            for read in 0..segs.len() {
                let ss = segs[read];
                let mapped_start = marker_to_step[ss.start as usize];
                let mapped_end = marker_to_step[ss.incl_end as usize];
                if write > 0 {
                    let prev = &mut segs[write - 1];
                    if prev.sample == ss.sample && mapped_start <= prev.incl_end + 1 {
                        if mapped_end > prev.incl_end {
                            prev.incl_end = mapped_end;
                        }
                        continue;
                    }
                }
                segs[write] = SampleSeg {
                    sample: ss.sample,
                    start: mapped_start,
                    incl_end: mapped_end,
                };
                write += 1;
            }
            segs.truncate(write);
            if segs.capacity() > segs.len() + 32 {
                segs.shrink_to_fit();
            }
        });

        let (ibs2, _) = Self::from_upper_segs_impl(steps.len(), n_samples, &upper_segs, false);
        crate::core::profiler::record_ibs2_stats(ibs2.n_targ_samples(), total_directed_segs);
        ibs2
    }

    #[cfg(test)]
    fn from_upper_segs(n_markers: usize, n_samples: usize, upper_segs: &[Vec<SampleSeg>]) -> Self {
        Self::from_upper_segs_impl(n_markers, n_samples, upper_segs, false).0
    }

    fn choose_compact_tier(
        n_coords: usize,
        n_samples: usize,
        total_ov: usize,
        force_wide: bool,
    ) -> CompactTier {
        if force_wide {
            CompactTier::Wide16
        } else if n_samples <= COMPACT_MAX_SAMPLES
            && n_coords <= COMPACT_MAX_MARKERS
            && total_ov < COMPACT_MAX_OV_LEN
        {
            CompactTier::Compact8
        } else if n_samples <= COMPACT21_MAX_SAMPLES
            && n_coords <= COMPACT21_MAX_MARKERS
            && total_ov < COMPACT21_MAX_OV_LEN
        {
            CompactTier::Compact21
        } else {
            CompactTier::Wide16
        }
    }

    fn alloc_empty_epoch(
        n_coords: usize,
        n_samples: usize,
        n_unique_pairs: usize,
        total_ov: usize,
        force_wide: bool,
        track_has_segs: bool,
    ) -> (Ibs2Table, Vec<u64>, Vec<u64>, CompactTier) {
        if n_unique_pairs == 0 {
            return (Ibs2Table::Empty, Vec::new(), Vec::new(), CompactTier::Wide16);
        }
        let overflow = vec![0u64; total_ov];
        let has_segs = if track_has_segs {
            vec![0u64; n_samples.div_ceil(64)]
        } else {
            Vec::new()
        };
        let tier = Self::choose_compact_tier(n_coords, n_samples, total_ov, force_wide);
        let table = match tier {
            CompactTier::Compact8 => {
                let n_buckets = (n_unique_pairs / 4) + 1;
                Ibs2Table::Compact8(vec![CompactBucket::ZERO; n_buckets])
            }
            CompactTier::Compact21 => {
                let n_buckets = (n_unique_pairs / 4) + 1;
                Ibs2Table::Compact21(vec![CompactBucket::ZERO; n_buckets])
            }
            CompactTier::Wide16 => {
                assert!(
                    n_coords <= WIDE_VAL_MASK as usize,
                    "Ibs2 Wide16 marker count {n_coords} exceeds 31-bit limit"
                );
                assert!(
                    total_ov <= WIDE_VAL_MASK as usize,
                    "Ibs2 Wide16 overflow length {total_ov} exceeds 31-bit limit"
                );
                let n_buckets = (n_unique_pairs / 2) + 1;
                Ibs2Table::Wide16(vec![WideBucket::ZERO; n_buckets])
            }
        };
        (table, overflow, has_segs, tier)
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_compact_run<const SAMPLE_BITS: u32, const MARKER_BITS: u32>(
        atomic_buckets: &[AtomicCompactBucket],
        atomic_ov: &[AtomicU64],
        lo_u32: u32,
        hi: u32,
        run: &[SampleSeg],
        start_sub: u32,
        end_sub: u32,
        ov_cursor: &mut usize,
    ) {
        let n_buckets = atomic_buckets.len();
        let run_len = run.len();
        let pair_key = ((lo_u32 as u64) << SAMPLE_BITS) | (hi as u64);
        let slot_val = if run_len == 1 {
            let ss = run[0];
            let ls = ss.start.max(start_sub) - start_sub;
            let le = ss.incl_end.min(end_sub) - start_sub;
            pair_key
                | ((ls as u64) << (SAMPLE_BITS * 2))
                | ((le as u64) << (SAMPLE_BITS * 2 + MARKER_BITS))
        } else {
            let ov_off = *ov_cursor;
            for (idx, ss) in run.iter().enumerate() {
                let ls = ss.start.max(start_sub) - start_sub;
                let le = ss.incl_end.min(end_sub) - start_sub;
                atomic_ov[*ov_cursor].store(
                    pack_span(ls, le, idx + 1 == run_len),
                    AtomicOrdering::Relaxed,
                );
                *ov_cursor += 1;
            }
            COMPACT_OV_FLAG | pair_key | ((ov_off as u64) << (SAMPLE_BITS * 2))
        };
        linear_probe_insert(n_buckets, lo_u32, hi, |b| {
            atomic_buckets[b].slots.iter().any(|slot| {
                slot.compare_exchange(
                    0,
                    slot_val,
                    AtomicOrdering::Relaxed,
                    AtomicOrdering::Relaxed,
                )
                .is_ok()
            })
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_run_into_view(
        view: &EpochInsertView<'_>,
        lo: usize,
        hi: u32,
        run: &[SampleSeg],
        start_sub: u32,
        end_sub: u32,
        ov_cursor: &mut usize,
    ) {
        if !view.has_segs.is_empty() {
            view.has_segs[lo >> 6].fetch_or(1u64 << (lo & 63), AtomicOrdering::Relaxed);
            let h = hi as usize;
            view.has_segs[h >> 6].fetch_or(1u64 << (h & 63), AtomicOrdering::Relaxed);
        }
        let lo_u32 = lo as u32;
        match view.table {
            AtomicTableView::Empty => {}
            AtomicTableView::Compact8(atomic_buckets) => {
                Self::insert_compact_run::<COMPACT_SAMPLE_BITS, COMPACT_MARKER_BITS>(
                    atomic_buckets,
                    view.overflow,
                    lo_u32,
                    hi,
                    run,
                    start_sub,
                    end_sub,
                    ov_cursor,
                );
            }
            AtomicTableView::Compact21(atomic_buckets) => {
                Self::insert_compact_run::<COMPACT21_SAMPLE_BITS, COMPACT21_MARKER_BITS>(
                    atomic_buckets,
                    view.overflow,
                    lo_u32,
                    hi,
                    run,
                    start_sub,
                    end_sub,
                    ov_cursor,
                );
            }
            AtomicTableView::Wide16(atomic_buckets) => {
                let n_buckets = atomic_buckets.len();
                let run_len = run.len();
                let pair_key = ((lo_u32 as u64) << 32) | (hi as u64);
                let span_val = if run_len == 1 {
                    let ss = run[0];
                    let ls = ss.start.max(start_sub) - start_sub;
                    let le = ss.incl_end.min(end_sub) - start_sub;
                    pack_span(ls, le, true) & !(OV_LAST_FLAG)
                } else {
                    let ov_off = *ov_cursor;
                    for (idx, ss) in run.iter().enumerate() {
                        let ls = ss.start.max(start_sub) - start_sub;
                        let le = ss.incl_end.min(end_sub) - start_sub;
                        view.overflow[*ov_cursor].store(
                            pack_span(ls, le, idx + 1 == run_len),
                            AtomicOrdering::Relaxed,
                        );
                        *ov_cursor += 1;
                    }
                    (ov_off as u64) | WIDE_OV_FLAG
                };
                linear_probe_insert(n_buckets, lo_u32, hi, |b| {
                    for k in 0..4 {
                        if atomic_buckets[b].keys[k]
                            .compare_exchange(
                                0,
                                pair_key,
                                AtomicOrdering::Relaxed,
                                AtomicOrdering::Relaxed,
                            )
                            .is_ok()
                        {
                            atomic_buckets[b].spans[k]
                                .store(span_val, AtomicOrdering::Relaxed);
                            return true;
                        }
                    }
                    false
                });
            }
        }
    }

    fn build_table_from_upper_segs(
        n_coords: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
        force_wide: bool,
        track_has_segs: bool,
    ) -> (Ibs2Table, Vec<u64>, Vec<u64>) {
        let per_lo: Vec<(usize, usize)> = upper_segs
            .par_iter()
            .map(|segs| {
                let mut n_pairs = 0usize;
                let mut ov_len = 0usize;
                for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                    let run_len = run.len();
                    n_pairs += 1;
                    if run_len >= 2 {
                        ov_len += run_len;
                    }
                }
                (n_pairs, ov_len)
            })
            .collect();

        let mut n_unique_pairs = 0usize;
        let mut total_ov = 0usize;
        let mut ov_base = Vec::with_capacity(n_samples);
        for &(n_pairs, ov_len) in &per_lo {
            ov_base.push(total_ov);
            n_unique_pairs += n_pairs;
            total_ov += ov_len;
        }

        let (mut table, mut overflow, mut has_segs, _tier) = Self::alloc_empty_epoch(
            n_coords,
            n_samples,
            n_unique_pairs,
            total_ov,
            force_wide,
            track_has_segs,
        );
        if matches!(table, Ibs2Table::Empty) {
            return (table, overflow, has_segs);
        }

        {
            let view = EpochInsertView::new(&mut table, &mut overflow, &mut has_segs);
            upper_segs.par_iter().enumerate().for_each(|(lo, segs)| {
                if segs.is_empty() {
                    return;
                }
                let mut ov_cursor = ov_base[lo];
                for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                    Self::insert_run_into_view(
                        &view,
                        lo,
                        run[0].sample,
                        run,
                        0,
                        u32::MAX,
                        &mut ov_cursor,
                    );
                }
            });
        }
        (table, overflow, has_segs)
    }

    fn choose_epoch_count(
        n_markers: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
        n_unique_pairs: usize,
    ) -> usize {
        if n_markers < 128 || n_unique_pairs == 0 {
            return 1;
        }
        let need_compact21 =
            n_samples > COMPACT_MAX_SAMPLES && n_samples <= COMPACT21_MAX_SAMPLES;
        let max_k = if need_compact21 || n_markers >= 16_384 { 5 } else { 3 };
        const CANDIDATES: [usize; 5] = [2, 4, 8, 16, 32];
        let lens = CANDIDATES.map(|e| n_markers.div_ceil(e));
        let enabled = [
            true,
            n_markers >= 64 * 4,
            n_markers >= 64 * 8,
            max_k > 3 && n_markers >= 64 * 16,
            max_k > 4 && n_markers >= 64 * 32,
        ];
        let counts = upper_segs
            .par_iter()
            .map(|segs| {
                let mut c = [0usize; 5];
                for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                    let mut masks = [0u32; 5];
                    for ss in run {
                        let s = ss.start as usize;
                        let e = ss.incl_end as usize;
                        for k in 0..max_k {
                            if enabled[k] {
                                let ak = s / lens[k];
                                let bk = e / lens[k];
                                let span = bk - ak + 1;
                                let bits = if span >= 32 {
                                    u32::MAX
                                } else {
                                    ((1u32 << span) - 1) << ak
                                };
                                masks[k] |= bits;
                            }
                        }
                    }
                    for k in 0..max_k {
                        c[k] += masks[k].count_ones() as usize;
                    }
                }
                c
            })
            .reduce(
                || [0usize; 5],
                |mut a, b| {
                    for k in 0..max_k {
                        a[k] += b[k];
                    }
                    a
                },
            );

        let limit = (n_unique_pairs * 3) / 2;
        if need_compact21 {
            // Prefer the smallest epoch count that fits Compact21's 1,024-coord limit.
            for k in 0..max_k {
                if enabled[k] && lens[k] <= COMPACT21_MAX_MARKERS && counts[k] <= limit * 2 {
                    return CANDIDATES[k];
                }
            }
        }
        for k in (0..max_k).rev() {
            if enabled[k] && counts[k] <= limit {
                return CANDIDATES[k];
            }
        }
        1
    }

    fn from_upper_segs_impl(
        n_markers: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
        force_wide: bool,
    ) -> (Self, usize) {
        Self::from_upper_segs_with_epochs(n_markers, n_samples, upper_segs, force_wide, None)
    }

    fn from_upper_segs_with_epochs(
        n_markers: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
        force_wide: bool,
        epoch_override: Option<usize>,
    ) -> (Self, usize) {
        let mut seg_counts = vec![0u32; n_samples];
        let (total_upper_segs, n_unique_pairs) = {
            // SAFETY: `seg_counts` has unique ownership here and `AtomicU32` has identical
            // size and alignment to `u32`.
            let atomic_counts = unsafe {
                std::slice::from_raw_parts(
                    seg_counts
                        .as_mut_ptr()
                        .try_cast_aligned::<AtomicU32>()
                        .expect("aligned AtomicU32 seg_counts slice"),
                    n_samples,
                )
            };
            upper_segs
                .par_iter()
                .enumerate()
                .map(|(lo, segs)| {
                    if segs.is_empty() {
                        return (0usize, 0usize);
                    }
                    atomic_counts[lo].fetch_add(segs.len() as u32, AtomicOrdering::Relaxed);
                    let mut pairs = 0usize;
                    for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                        pairs += 1;
                        atomic_counts[run[0].sample as usize]
                            .fetch_add(run.len() as u32, AtomicOrdering::Relaxed);
                    }
                    (segs.len(), pairs)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        };

        let total_directed_segs = total_upper_segs * 2;
        if total_upper_segs == 0 {
            return (
                Self {
                    n_markers,
                    seg_counts,
                    storage: Ibs2Storage::Empty,
                },
                0,
            );
        }

        let n_epochs = epoch_override.unwrap_or_else(|| {
            if force_wide {
                1
            } else {
                Self::choose_epoch_count(n_markers, n_samples, upper_segs, n_unique_pairs)
            }
        });

        let storage = if n_epochs <= 1 {
            let (table, overflow, _) =
                Self::build_table_from_upper_segs(n_markers, n_samples, upper_segs, force_wide, false);
            Ibs2Storage::Single { table, overflow }
        } else {
            let epoch_len = n_markers.div_ceil(n_epochs);
            let mut ep_bounds: Vec<(u32, u32)> = Vec::with_capacity(n_epochs);
            for e in 0..n_epochs {
                let e_start = (e * epoch_len) as u32;
                let e_end = (((e + 1) * epoch_len).min(n_markers) - 1) as u32;
                ep_bounds.push((e_start, e_end));
            }
            // Single parallel pass counting (n_pairs, ov_len) for all epochs at once.
            let per_lo_ep: Vec<Vec<(u32, u32)>> = if n_epochs <= 8 {
                let ep_len_u32 = epoch_len as u32;
                let flat: Vec<[(u32, u32); 8]> = upper_segs
                    .par_iter()
                    .map(|segs| {
                        let mut counts = [(0u32, 0u32); 8];
                        if segs.is_empty() {
                            return counts;
                        }
                        for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                            if run.len() == 1 {
                                let ss = run[0];
                                let ea = (ss.start / ep_len_u32) as usize;
                                let eb = ((ss.incl_end / ep_len_u32) as usize).min(n_epochs - 1);
                                for c in &mut counts[ea..=eb] {
                                    c.0 += 1;
                                }
                            } else {
                                let mut per_e = [0u32; 8];
                                let mut touched = 0u8;
                                for ss in run {
                                    let ea = (ss.start / ep_len_u32) as usize;
                                    let eb =
                                        ((ss.incl_end / ep_len_u32) as usize).min(n_epochs - 1);
                                    for (e, slot) in per_e.iter_mut().enumerate().take(eb + 1).skip(ea)
                                    {
                                        *slot += 1;
                                        touched |= 1u8 << e;
                                    }
                                }
                                let mut m = touched;
                                while m != 0 {
                                    let e = m.trailing_zeros() as usize;
                                    let cnt = per_e[e];
                                    counts[e].0 += 1;
                                    if cnt >= 2 {
                                        counts[e].1 += cnt;
                                    }
                                    m &= m - 1;
                                }
                            }
                        }
                        counts
                    })
                    .collect();
                let mut ep_pairs = vec![0usize; n_epochs];
                let mut ep_ov = vec![0usize; n_epochs];
                let mut ep_ov_base: Vec<Vec<usize>> = vec![vec![0usize; n_samples]; n_epochs];
                for (lo, counts) in flat.iter().enumerate() {
                    for e in 0..n_epochs {
                        ep_ov_base[e][lo] = ep_ov[e];
                        ep_pairs[e] += counts[e].0 as usize;
                        ep_ov[e] += counts[e].1 as usize;
                    }
                }
                drop(flat);
                return Self::finish_epoched(
                    n_markers,
                    n_samples,
                    upper_segs,
                    force_wide,
                    epoch_len,
                    &ep_bounds,
                    &ep_pairs,
                    &ep_ov,
                    &ep_ov_base,
                    seg_counts,
                    total_directed_segs,
                );
            } else if n_epochs <= 32 {
                let flat: Vec<[(u32, u32); 32]> = upper_segs
                    .par_iter()
                    .map(|segs| {
                    let mut counts = [(0u32, 0u32); 32];
                    if segs.is_empty() {
                        return counts;
                    }
                    let ep_len_u32 = epoch_len as u32;
                    for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                        let mut per_e = [0u32; 32];
                        let mut touched = 0u32;
                        for ss in run {
                            let ea = (ss.start / ep_len_u32) as usize;
                            let eb = ((ss.incl_end / ep_len_u32) as usize).min(n_epochs - 1);
                                    for (e, slot) in
                                        per_e.iter_mut().enumerate().take(eb + 1).skip(ea)
                                    {
                                        *slot += 1;
                                        touched |= 1u32 << e;
                                    }
                        }
                        let mut m = touched;
                        while m != 0 {
                            let e = m.trailing_zeros() as usize;
                            let cnt = per_e[e];
                            counts[e].0 += 1;
                            if cnt >= 2 {
                                counts[e].1 += cnt;
                            }
                            m &= m - 1;
                        }
                    }
                    counts
                    })
                    .collect();
                let mut ep_pairs = vec![0usize; n_epochs];
                let mut ep_ov = vec![0usize; n_epochs];
                let mut ep_ov_base: Vec<Vec<usize>> = vec![vec![0usize; n_samples]; n_epochs];
                for (lo, counts) in flat.iter().enumerate() {
                    for e in 0..n_epochs {
                        ep_ov_base[e][lo] = ep_ov[e];
                        ep_pairs[e] += counts[e].0 as usize;
                        ep_ov[e] += counts[e].1 as usize;
                    }
                }
                drop(flat);
                return Self::finish_epoched(
                    n_markers,
                    n_samples,
                    upper_segs,
                    force_wide,
                    epoch_len,
                    &ep_bounds,
                    &ep_pairs,
                    &ep_ov,
                    &ep_ov_base,
                    seg_counts,
                    total_directed_segs,
                );
            } else {
                upper_segs
                    .par_iter()
                    .map(|segs| {
                        let mut counts = vec![(0u32, 0u32); n_epochs];
                        if segs.is_empty() {
                            return counts;
                        }
                        for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                            for (e, &(e_start, e_end)) in ep_bounds.iter().enumerate() {
                                let mut cnt = 0u32;
                                for ss in run {
                                    if ss.incl_end >= e_start && ss.start <= e_end {
                                        cnt += 1;
                                    }
                                }
                                if cnt > 0 {
                                    counts[e].0 += 1;
                                    if cnt >= 2 {
                                        counts[e].1 += cnt;
                                    }
                                }
                            }
                        }
                        counts
                    })
                    .collect()
            };

            let mut ep_pairs = vec![0usize; n_epochs];
            let mut ep_ov = vec![0usize; n_epochs];
            let mut ep_ov_base: Vec<Vec<usize>> = vec![vec![0usize; n_samples]; n_epochs];
            for (lo, counts) in per_lo_ep.iter().enumerate() {
                for e in 0..n_epochs {
                    ep_ov_base[e][lo] = ep_ov[e];
                    ep_pairs[e] += counts[e].0 as usize;
                    ep_ov[e] += counts[e].1 as usize;
                }
            }
            drop(per_lo_ep);

            return Self::finish_epoched(
                n_markers,
                n_samples,
                upper_segs,
                force_wide,
                epoch_len,
                &ep_bounds,
                &ep_pairs,
                &ep_ov,
                &ep_ov_base,
                seg_counts,
                total_directed_segs,
            );
        };

        (
            Self {
                n_markers,
                seg_counts,
                storage,
            },
            total_directed_segs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_epoched(
        n_markers: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
        force_wide: bool,
        epoch_len: usize,
        ep_bounds: &[(u32, u32)],
        ep_pairs: &[usize],
        ep_ov: &[usize],
        ep_ov_base: &[Vec<usize>],
        seg_counts: Vec<u32>,
        total_directed_segs: usize,
    ) -> (Self, usize) {
        let n_epochs = ep_bounds.len();
        let mut epochs: Vec<EpochTable> = (0..n_epochs)
            .map(|e| {
                let e_start = e * epoch_len;
                let e_end = ((e + 1) * epoch_len).min(n_markers);
                let e_len = e_end.saturating_sub(e_start);
                let (table, overflow, has_segs, _) = Self::alloc_empty_epoch(
                    e_len,
                    n_samples,
                    ep_pairs[e],
                    ep_ov[e],
                    force_wide,
                    true,
                );
                EpochTable {
                    has_segs,
                    table,
                    overflow,
                }
            })
            .collect();

        // Populate one epoch at a time so each hash table stays hot in cache/TLB
        // without materializing filtered `epoch_upper` copies.
        for (e, ep) in epochs.iter_mut().enumerate() {
            let (e_start, e_end) = ep_bounds[e];
            let ov_base = &ep_ov_base[e];
            let view = EpochInsertView::new(&mut ep.table, &mut ep.overflow, &mut ep.has_segs);
            upper_segs.par_iter().enumerate().for_each_init(
                || Vec::<SampleSeg>::with_capacity(8),
                |sub_run, (lo, segs)| {
                    if segs.is_empty() {
                        return;
                    }
                    let mut ov_cursor = ov_base[lo];
                    for run in segs.chunk_by(|a, b| a.sample == b.sample) {
                        let hi = run[0].sample;
                        if run.len() == 1 {
                            let ss = run[0];
                            if ss.incl_end >= e_start && ss.start <= e_end {
                                Self::insert_run_into_view(
                                    &view,
                                    lo,
                                    hi,
                                    run,
                                    e_start,
                                    e_end,
                                    &mut ov_cursor,
                                );
                            }
                        } else {
                            sub_run.clear();
                            for &ss in run {
                                if ss.incl_end >= e_start && ss.start <= e_end {
                                    sub_run.push(ss);
                                }
                            }
                            if !sub_run.is_empty() {
                                Self::insert_run_into_view(
                                    &view,
                                    lo,
                                    hi,
                                    sub_run,
                                    e_start,
                                    e_end,
                                    &mut ov_cursor,
                                );
                            }
                        }
                    }
                },
            );
        }
        (
            Self {
                n_markers,
                seg_counts,
                storage: Ibs2Storage::Epoched { epoch_len, epochs },
            },
            total_directed_segs,
        )
    }

    fn ibs2_upper_segments(
        targ_gt: &TargetGT,
        gen_pos: &[f64],
        ibs2_sets: &Ibs2Sets,
        planes: Option<&BiallelicGenotypePlanes>,
        sample: usize,
    ) -> Vec<SampleSeg> {
        let mut seg_list = ibs2_sets.seg_list_upper(sample);
        seg_list.sort_unstable_by(SampleSeg::cmp_by_sample);
        seg_list = Self::merge_segments(seg_list, gen_pos);
        if let Some(p) = planes {
            for ss in &mut seg_list {
                *ss = p.extend(sample, *ss);
            }
        } else {
            for ss in &mut seg_list {
                *ss = Self::extend(targ_gt, sample, *ss);
            }
        }
        seg_list = Self::merge_segments(seg_list, gen_pos);
        seg_list
            .retain(|ss| (gen_pos[ss.incl_end as usize] - gen_pos[ss.start as usize]) >= MIN_IBS2_CM);
        if seg_list.capacity() > seg_list.len() + 32 {
            seg_list.shrink_to_fit();
        }
        seg_list
    }

    fn merge_segments(list: Vec<SampleSeg>, gen_pos: &[f64]) -> Vec<SampleSeg> {
        if list.len() < 2 {
            return list;
        }
        let mut merged = Vec::with_capacity(list.len());
        let mut prev = list[0];
        for &next in &list[1..] {
            let gap_cm = gen_pos[next.start as usize] - gen_pos[prev.incl_end as usize];
            if prev.sample == next.sample && gap_cm <= MAX_IBD_GAP_CM {
                debug_assert!(prev.incl_end <= next.incl_end);
                prev = SampleSeg {
                    sample: prev.sample,
                    start: prev.start,
                    incl_end: next.incl_end,
                };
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
        let sample2 = ss.sample as usize;
        let mut incl_start = ss.start as usize;
        let mut excl_end = ss.incl_end as usize + 1;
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
        self.seg_counts.len()
    }

    #[inline]
    pub fn n_ibs2_segments(&self, targ_sample: usize) -> usize {
        self.seg_counts[targ_sample] as usize
    }

    #[inline]
    pub fn has_segments(&self, targ_sample: usize) -> bool {
        self.seg_counts[targ_sample] > 0
    }

    #[inline]
    pub fn step_view(&self, step: usize) -> Ibs2StepView<'_> {
        let n_targ = self.seg_counts.len();
        let Ok(step_u32) = u32::try_from(step) else {
            return Ibs2StepView {
                seg_counts: &self.seg_counts,
                epoch_has_segs: Some(&[]),
                table: &EMPTY_TABLE,
                overflow: &[],
                local_step: 0,
                n_targ,
            };
        };
        match &self.storage {
            Ibs2Storage::Empty => Ibs2StepView {
                seg_counts: &self.seg_counts,
                epoch_has_segs: Some(&[]),
                table: &EMPTY_TABLE,
                overflow: &[],
                local_step: 0,
                n_targ,
            },
            Ibs2Storage::Single { table, overflow } => Ibs2StepView {
                seg_counts: &self.seg_counts,
                epoch_has_segs: None,
                table,
                overflow,
                local_step: step_u32,
                n_targ,
            },
            Ibs2Storage::Epoched { epoch_len, epochs } => {
                if step >= self.n_markers {
                    return Ibs2StepView {
                        seg_counts: &self.seg_counts,
                        epoch_has_segs: Some(&[]),
                        table: &EMPTY_TABLE,
                        overflow: &[],
                        local_step: 0,
                        n_targ,
                    };
                }
                let e = step / epoch_len;
                let ep = &epochs[e];
                let local_step = (step - e * epoch_len) as u32;
                Ibs2StepView {
                    seg_counts: &self.seg_counts,
                    epoch_has_segs: Some(&ep.has_segs),
                    table: &ep.table,
                    overflow: &ep.overflow,
                    local_step,
                    n_targ,
                }
            }
        }
    }

    #[inline]
    pub fn has_segments_at_step(&self, targ_sample: usize, step: usize) -> bool {
        if self.seg_counts[targ_sample] == 0 {
            return false;
        }
        match &self.storage {
            Ibs2Storage::Empty => false,
            Ibs2Storage::Single { .. } => true,
            Ibs2Storage::Epoched { epoch_len, epochs } => {
                let e = step / epoch_len;
                if let Some(ep) = epochs.get(e) {
                    if ep.has_segs.is_empty() {
                        false
                    } else {
                        ((ep.has_segs[targ_sample >> 6] >> (targ_sample & 63)) & 1) != 0
                    }
                } else {
                    false
                }
            }
        }
    }

    #[inline]
    pub fn prefetch_pair(&self, s1: usize, s2: usize) {
        self.prefetch_pair_step(s1, s2, 0);
    }

    #[inline]
    pub fn prefetch_pair_step(&self, s1: usize, s2: usize, step: usize) {
        let n_targ = self.seg_counts.len();
        if s1 == s2 || s1 >= n_targ || s2 >= n_targ {
            return;
        }
        let (lo, hi) = if s1 < s2 {
            (s1 as u32, s2 as u32)
        } else {
            (s2 as u32, s1 as u32)
        };
        match &self.storage {
            Ibs2Storage::Empty => {}
            Ibs2Storage::Single { table, .. } => prefetch_table(table, lo, hi),
            Ibs2Storage::Epoched { epoch_len, epochs } => {
                if let Some(ep) = epochs.get(step / epoch_len) {
                    prefetch_table(&ep.table, lo, hi);
                }
            }
        }
    }

    #[inline]
    pub fn are_ibs2(&self, targ_sample: usize, other_sample: usize, marker: usize) -> bool {
        let n_targ = self.n_targ_samples();
        assert!(targ_sample < n_targ);
        assert!(marker < self.n_markers);
        if targ_sample == other_sample {
            return true;
        }
        if other_sample >= n_targ {
            return false;
        }
        self.are_ibs2_range_unchecked(targ_sample, other_sample, marker, marker)
    }

    #[inline]
    pub fn are_ibs2_step(&self, targ_sample: usize, other_sample: usize, step: usize) -> bool {
        if targ_sample == other_sample {
            return true;
        }
        if other_sample >= self.n_targ_samples() {
            return false;
        }
        self.are_ibs2_range_unchecked(targ_sample, other_sample, step, step)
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
        if other_sample >= self.n_targ_samples() {
            return false;
        }
        self.are_ibs2_range_unchecked(targ_sample, other_sample, start, incl_end)
    }

    #[inline]
    fn are_ibs2_range_unchecked(
        &self,
        s1: usize,
        s2: usize,
        start: usize,
        incl_end: usize,
    ) -> bool {
        let Ok(start_u32) = u32::try_from(start) else {
            return false;
        };
        let incl_end_u32 = u32::try_from(incl_end).unwrap_or(u32::MAX);
        let (lo, hi) = if s1 < s2 {
            (s1 as u32, s2 as u32)
        } else {
            (s2 as u32, s1 as u32)
        };

        match &self.storage {
            Ibs2Storage::Empty => false,
            Ibs2Storage::Single { table, overflow } => {
                query_table_range(table, overflow, lo, hi, start_u32, incl_end_u32)
            }
            Ibs2Storage::Epoched { epoch_len, epochs } => {
                if start >= self.n_markers {
                    return false;
                }
                let capped_end = incl_end.min(self.n_markers - 1);
                let e_start = start / epoch_len;
                let e_end = capped_end / epoch_len;
                for (e, ep) in epochs.iter().enumerate().take(e_end + 1).skip(e_start) {
                    let base = e * epoch_len;
                    let local_s = start.saturating_sub(base) as u32;
                    let local_e = (capped_end - base).min(epoch_len - 1) as u32;
                    if query_table_range(&ep.table, &ep.overflow, lo, hi, local_s, local_e) {
                        return true;
                    }
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BitArray, ChromIds, GeneticMap, MarkerMap, MarkerTable, SampleTable};

    #[test]
    fn sample_seg_is_12_bytes() {
        assert_eq!(std::mem::size_of::<SampleSeg>(), 12);
    }

    #[test]
    fn ibs2_sets_shares_cluster_arc_and_dedups_missing_multi_clusters() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let n_markers = 120usize;
        let n_samples = 20usize;

        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(
                c0,
                (m as u32 + 1) * 50_000,
                -1,
                &format!("m{m}"),
                "A",
                &["G"],
                None,
            )
            .unwrap();
        }
        let mt = Arc::new(mt);
        let map = MarkerMap::create(&GeneticMap::default(), &mt).unwrap();
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        // S0, S1, S2: 0/1 across all markers (identical non-homozygous cluster).
        // S3, S4: 0/0 at marker 0, 0/1 everywhere else (distinct non-homozygous cluster).
        // S5, S6: missing (-1/-1) at marker 0, 0/1 everywhere else -> pushed into both clusters
        //         at marker 0, producing Multi clusters with duplicate peer entries.
        // S7..S19: alternating homozygous 0/0 or 1/1 across markers to keep MAF >= 0.1 and
        //          miss_cnt <= ceil(0.1 * 40) = 4.
        let mut alleles = vec![0i16; n_markers * n_samples * 2];
        for m in 0..n_markers {
            let base = m * n_samples * 2;
            for s in 0..3 {
                alleles[base + 2 * s] = 0;
                alleles[base + 2 * s + 1] = 1;
            }
            for s in 3..5 {
                if m == 0 {
                    alleles[base + 2 * s] = 0;
                    alleles[base + 2 * s + 1] = 0;
                } else {
                    alleles[base + 2 * s] = 0;
                    alleles[base + 2 * s + 1] = 1;
                }
            }
            for s in 5..7 {
                if m == 0 {
                    alleles[base + 2 * s] = -1;
                    alleles[base + 2 * s + 1] = -1;
                } else {
                    alleles[base + 2 * s] = 0;
                    alleles[base + 2 * s + 1] = 1;
                }
            }
            for s in 7..n_samples {
                let a = if (s + m) % 2 == 0 { 0 } else { 1 };
                alleles[base + 2 * s] = a;
                alleles[base + 2 * s + 1] = a;
            }
        }

        let targ_gt =
            TargetGT::new(mt, samples, alleles, BitArray::new(n_markers * n_samples))
                .unwrap();
        let maf = vec![0.4f32; n_markers];
        let ibs2_markers = Ibs2Markers::new(&targ_gt, &map, &maf);
        let sets = Ibs2Sets::new(&targ_gt, &ibs2_markers);

        // Window 0 (markers 0..51) separates S0/S1/S2 from S3/S4 while S5/S6 join both.
        match (&sets.ibs2_sets[0][0], &sets.ibs2_sets[0][1]) {
            (SampleClusterRef::Single(a0), SampleClusterRef::Single(a1)) => {
                assert!(
                    Arc::ptr_eq(a0, a1),
                    "samples in same cluster must share a single Arc<[u32]>"
                );
            }
            other => panic!("expected Single shared cluster for S0 and S1, got {other:?}"),
        }

        match &sets.ibs2_sets[0][5] {
            SampleClusterRef::Multi(clusters) => {
                // S5 (-1/-1 at m0, 0/1 thereafter) enters 3 non-homozygous clusters:
                // {S0,S1,S2,S5,S6}, {S3,S4,S5,S6}, and {S5,S6} (via 1/1 at m0 then 0/1 at m1..50).
                assert_eq!(clusters.len(), 3);
            }
            other => panic!("expected Multi cluster for missing-at-m0 S5, got {other:?}"),
        }

        // seg_list(5) in window 0 must yield S0,S1,S2,S3,S4,S6 once per window without duplicating S6.
        let segs_w0: Vec<u32> = sets
            .seg_list(5)
            .into_iter()
            .filter(|ss| ss.start == 0)
            .map(|ss| ss.sample)
            .collect();
        let mut dedup_check = segs_w0.clone();
        dedup_check.sort_unstable();
        dedup_check.dedup();
        assert_eq!(
            segs_w0.len(),
            dedup_check.len(),
            "seg_list must deduplicate samples across Multi clusters: {segs_w0:?}"
        );
        assert_eq!(dedup_check, vec![0, 1, 2, 3, 4, 6]);

        let ibs2 = Ibs2::new(&targ_gt, &map, &maf);
        assert!(ibs2.are_ibs2(0, 1, 10));
        assert!(ibs2.are_ibs2(5, 0, 10));
        assert!(ibs2.are_ibs2(5, 6, 10));
        assert!(!ibs2.are_ibs2(0, 7, 10));
    }

    #[test]
    fn bit_parallel_planes_and_symmetric_csr_match_scalar_across_row_types() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let n_markers = 150usize; // > 2 u64 words (150 = 64 + 64 + 22)
        let n_samples = 22usize;

        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(
                c0,
                (m as u32 + 1) * 50_000,
                -1,
                &format!("m{m}"),
                "A",
                &["G"],
                None,
            )
            .unwrap();
        }
        let mt = Arc::new(mt);
        let map = MarkerMap::create(&GeneticMap::default(), &mt).unwrap();
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        // Construct mixed TargetRow representations: PackedBed, Biallelic4Bit, PhasedBiallelic.
        let mut rows: Vec<Arc<TargetRow>> = Vec::with_capacity(n_markers);
        let bytes_4 = n_samples.div_ceil(4);
        let bytes_8 = n_samples.div_ceil(2);
        for m in 0..n_markers {
            // Two breaks for S0/S1 at m=64 and m=135 so they share two separate IBS2 segments,
            // plus missingness across word boundaries (63, 64, 65).
            let mut calls = vec![(0i16, 0i16, false); n_samples];
            calls[0] = (0, 1, false);
            calls[1] = if m == 64 || m == 135 {
                (1, 1, false)
            } else {
                (0, 1, false)
            };
            calls[2] = if m == 63 || m == 64 {
                (-1, -1, false)
            } else {
                (0, 1, false)
            };
            for (s, slot) in calls.iter_mut().enumerate().skip(3) {
                let a = if (s + m) % 2 == 0 { 0 } else { 1 };
                *slot = (a, a, true);
            }

            let row = match m % 3 {
                0 => {
                    let mut packed = vec![0u8; bytes_4];
                    for (s, &(a1, a2, _)) in calls.iter().enumerate() {
                        let code = if a1 < 0 || a2 < 0 {
                            0b01
                        } else if a1 == 1 && a2 == 1 {
                            0b00
                        } else if a1 == 0 && a2 == 0 {
                            0b11
                        } else {
                            0b10
                        };
                        packed[s >> 2] |= code << ((s & 3) << 1);
                    }
                    TargetRow::PackedBed(packed.into_boxed_slice())
                }
                1 => {
                    let mut data = vec![0u8; bytes_8];
                    let mut has_missing = false;
                    let mut all_phased = true;
                    for (s, &(a1, a2, p)) in calls.iter().enumerate() {
                        let code = if a1 < 0 || a2 < 0 {
                            has_missing = true;
                            all_phased = false;
                            8u8
                        } else {
                            if !p {
                                all_phased = false;
                            }
                            (if p { 0 } else { 4 }) | ((a1 as u8) & 1) | (((a2 as u8) & 1) << 1)
                        };
                        data[s >> 1] |= code << ((s & 1) << 2);
                    }
                    TargetRow::Biallelic4Bit {
                        data: data.into_boxed_slice(),
                        all_phased,
                        has_missing,
                    }
                }
                _ => {
                    let mut b = crate::core::BiallelicRowBuilder::new(n_samples);
                    for (s, &(a1, a2, _)) in calls.iter().enumerate() {
                        if a1 < 0 || a2 < 0 {
                            b.push(s, a1, a2, false);
                        } else {
                            b.push(s, a1, a2, true);
                        }
                    }
                    b.finish()
                }
            };
            rows.push(Arc::new(row));
        }

        let targ_gt = TargetGT::from_rows(mt, samples, rows).unwrap();
        let maf = vec![0.4f32; n_markers];
        let ibs2 = Ibs2::new(&targ_gt, &map, &maf);
        let planes = BiallelicGenotypePlanes::try_build(&targ_gt).expect("all biallelic non-dense");
        let ibs2_markers = Ibs2Markers::new(&targ_gt, &map, &maf);
        let sets = Ibs2Sets::new(&targ_gt, &ibs2_markers);

        // Build reference per-sample segments using scalar `extend` on all pairs.
        let scalar_segs: Vec<Vec<SampleSeg>> = (0..n_samples)
            .map(|s| {
                let mut seg_list = sets.seg_list(s);
                seg_list.sort_by(SampleSeg::cmp_by_sample);
                seg_list = Ibs2::merge_segments(seg_list, map.gen_pos());
                for ss in &mut seg_list {
                    let scalar_ext = Ibs2::extend(&targ_gt, s, *ss);
                    let fast_ext = planes.extend(s, *ss);
                    assert_eq!(scalar_ext, fast_ext);
                    *ss = scalar_ext;
                }
                seg_list = Ibs2::merge_segments(seg_list, map.gen_pos());
                seg_list.retain(|ss| {
                    (map.gen_pos()[ss.incl_end as usize] - map.gen_pos()[ss.start as usize])
                        >= MIN_IBS2_CM
                });
                seg_list
            })
            .collect();

        for (s1, exp_segs) in scalar_segs.iter().enumerate() {
            assert_eq!(ibs2.n_ibs2_segments(s1), exp_segs.len());
            for s2 in 0..n_samples {
                for m in [0usize, 10, 62, 63, 64, 65, 127, 128, 134, 135, 136, 149] {
                    let exp = s1 == s2
                        || exp_segs
                            .iter()
                            .any(|ss| ss.sample as usize == s2 && ss.start as usize <= m && m <= ss.incl_end as usize);
                    assert_eq!(ibs2.are_ibs2(s1, s2, m), exp, "s1={s1} s2={s2} m={m}");
                }
                for (a, b) in [(0, 63), (64, 64), (60, 70), (130, 149)] {
                    let exp = s1 == s2
                        || exp_segs.iter().any(|ss| {
                            ss.sample as usize == s2 && a <= ss.incl_end as usize && ss.start as usize <= b
                        });
                    assert_eq!(
                        ibs2.are_ibs2_range(s1, s2, a, b),
                        exp,
                        "range s1={s1} s2={s2} [{a},{b}]"
                    );
                }
            }
        }
    }

    #[test]
    fn ibs2_compact8_and_wide16_multi_segment_collision_and_prefetch() {
        // Test Empty table and prefetch safety
        let empty = Ibs2::from_upper_segs(100, 4, &[vec![], vec![], vec![], vec![]]);
        assert!(!empty.has_segments(0));
        assert_eq!(empty.n_ibs2_segments(0), 0);
        assert!(!empty.are_ibs2_range(0, 1, 0, 50));
        empty.prefetch_pair(0, 1);
        empty.prefetch_pair(0, 0);
        empty.prefetch_pair(0, 999);

        // Multi-segment pair (0, 5) with 2 disjoint segments + single-segment pairs + many pairs
        // to exercise hash collisions, bucket wrap-around, overflow slice lookup, and boundary checks.
        let n_samples = 64usize;
        let n_markers = 500usize;
        let mut upper_segs: Vec<Vec<SampleSeg>> = vec![Vec::new(); n_samples];
        // Pair (0, 5) has 2 disjoint segments: [10, 40] and [200, 260]
        upper_segs[0].push(SampleSeg::new(5, 10, 40));
        upper_segs[0].push(SampleSeg::new(5, 200, 260));
        // Pair (0, 9) has 3 disjoint segments
        upper_segs[0].push(SampleSeg::new(9, 0, 5));
        upper_segs[0].push(SampleSeg::new(9, 100, 100));
        upper_segs[0].push(SampleSeg::new(9, 450, 499));
        // Add many single-segment pairs across buckets to induce hash collisions / multi-probe
        for (lo, lo_segs) in upper_segs.iter_mut().enumerate().take(40).skip(1) {
            for hi in (lo + 1)..60 {
                if (lo + hi) % 3 == 0 {
                    lo_segs.push(SampleSeg::new(hi, lo * 2, hi * 3));
                }
            }
        }

        let (compact, total_dir_c) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, false, Some(1));
        let (wide, total_dir_w) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, true, Some(1));
        assert_eq!(total_dir_c, total_dir_w);
        assert!(matches!(
            compact.storage,
            Ibs2Storage::Single {
                table: Ibs2Table::Compact8(_),
                ..
            }
        ));
        assert!(matches!(
            wide.storage,
            Ibs2Storage::Single {
                table: Ibs2Table::Wide16(_),
                ..
            }
        ));

        for s in 0..n_samples {
            assert_eq!(compact.n_ibs2_segments(s), wide.n_ibs2_segments(s));
            assert_eq!(compact.has_segments(s), wide.has_segments(s));
        }

        // Check multi-segment overflow pair (0, 5) symmetrically and across boundaries
        for (a, b, exp) in [
            (0, 9, false),
            (5, 10, true),
            (40, 45, true),
            (41, 199, false),
            (150, 200, true),
            (210, 250, true),
            (260, 300, true),
            (261, 499, false),
        ] {
            assert_eq!(compact.are_ibs2_range(0, 5, a, b), exp);
            assert_eq!(compact.are_ibs2_range(5, 0, a, b), exp);
            assert_eq!(wide.are_ibs2_range(0, 5, a, b), exp);
            assert_eq!(wide.are_ibs2_range(5, 0, a, b), exp);
        }

        // Verify all pairs and both Compact8 / Wide16 agree exhaustively on selected ranges
        for s1 in 0..n_samples {
            compact.prefetch_pair(s1, (s1 + 7) % n_samples);
            wide.prefetch_pair(s1, (s1 + 7) % n_samples);
            for s2 in 0..n_samples {
                for &(a, b) in &[(0, 5), (20, 30), (99, 101), (400, 499), (0, 499)] {
                    let c_res = compact.are_ibs2_range(s1, s2, a, b);
                    let w_res = wide.are_ibs2_range(s1, s2, a, b);
                    assert_eq!(c_res, w_res, "Compact8 vs Wide16 s1={s1} s2={s2} [{a},{b}]");
                }
            }
        }
    }

    #[test]
    fn ibs2_step_indexed_matches_marker_range_queries() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("1").unwrap();
        let n_markers = 600usize;
        let n_samples = 18usize;

        let mut mt = MarkerTable::new();
        for m in 0..n_markers {
            mt.push(
                c0,
                (m as u32 + 1) * 50_000,
                -1,
                &format!("m{m}"),
                "A",
                &["G"],
                None,
            )
            .unwrap();
        }
        let mt = Arc::new(mt);
        let map = MarkerMap::create(&GeneticMap::default(), &mt).unwrap();
        let steps = Steps::new(map.clone(), 0.14).unwrap();
        let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        // Construct multi-segment IBS2 pairs across the 30 cM window (0.05 cM/marker).
        let mut alleles = vec![0i16; n_markers * n_samples * 2];
        for m in 0..n_markers {
            let base = m * n_samples * 2;
            // S0 and S1 match on [0, 120] and [280, 420] and [500, 599] (broken at 121..279 and 421..499)
            alleles[base] = 0;
            alleles[base + 1] = 1;
            let s1_alt = if (121..=279).contains(&m) || (421..=499).contains(&m) {
                0
            } else {
                1
            };
            alleles[base + 2] = 0;
            alleles[base + 3] = s1_alt;
            // S2 matches S0 only on [200, 350]
            let s2_alt = if (200..=350).contains(&m) { 1 } else { 0 };
            alleles[base + 4] = 0;
            alleles[base + 5] = s2_alt;
            for s in 3..n_samples {
                let a = if (s + m) % 2 == 0 { 0 } else { 1 };
                alleles[base + 2 * s] = a;
                alleles[base + 2 * s + 1] = a;
            }
        }

        let targ_gt =
            TargetGT::new(mt, samples, alleles, BitArray::new(n_markers * n_samples)).unwrap();
        let maf = vec![0.4f32; n_markers];
        let ibs2_mkr = Ibs2::new(&targ_gt, &map, &maf);
        let ibs2_step = Ibs2::new_for_steps(&targ_gt, &map, &maf, &steps);

        for s1 in 0..n_samples {
            for s2 in 0..n_samples {
                for step in 0..steps.len() {
                    let expected =
                        ibs2_mkr.are_ibs2_range(s1, s2, steps.start(step), steps.end(step) - 1);
                    let actual = ibs2_step.are_ibs2_step(s1, s2, step);
                    assert_eq!(
                        actual, expected,
                        "mismatch at s1={s1} s2={s2} step={step} (m={}..{})",
                        steps.start(step),
                        steps.end(step)
                    );
                }
            }
        }
    }

    #[test]
    fn ibs2_epoched_and_compact8_unbounded_overflow_match_wide16() {
        let n_samples = 32usize;
        let n_markers = 600usize;
        let mut upper_segs: Vec<Vec<SampleSeg>> = vec![Vec::new(); n_samples];
        // Pair (0, 3) has 25 disjoint segments (> old 4-bit max of 17).
        for k in 0..25 {
            let s = k * 20;
            upper_segs[0].push(SampleSeg::new(3, s, s + 8));
        }
        // Pair (1, 7) spans across epoch boundaries.
        upper_segs[1].push(SampleSeg::new(7, 40, 190));
        upper_segs[1].push(SampleSeg::new(7, 310, 520));
        // Local pair only in middle epoch
        upper_segs[4].push(SampleSeg::new(9, 250, 290));

        let (single, dir_s) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, false, Some(1));
        assert!(matches!(
            single.storage,
            Ibs2Storage::Single {
                table: Ibs2Table::Compact8(_),
                ..
            }
        ));
        let (wide, dir_w) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, true, Some(1));
        assert_eq!(dir_s, dir_w);

        for e in [2usize, 4, 8] {
            let (epoched, dir_e) =
                Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, false, Some(e));
            assert_eq!(dir_e, dir_s);
            assert!(matches!(
                epoched.storage,
                Ibs2Storage::Epoched { ref epochs, .. } if epochs.len() == e
            ));
            // Sample 4 only has a segment overlapping step 250..=290.
            assert!(epoched.has_segments_at_step(4, 260));
            assert!(epoched.step_view(260).has_segments(4));
            if e >= 4 {
                assert!(!epoched.has_segments_at_step(4, 0));
                assert!(!epoched.step_view(0).has_segments(4));
                assert!(!epoched.has_segments_at_step(4, 590));
                assert!(!epoched.step_view(590).has_segments(4));
            }
            for step in (0..n_markers).step_by(17) {
                let view_e = epoched.step_view(step);
                let view_s = single.step_view(step);
                for s1 in 0..10 {
                    assert_eq!(view_e.has_segments(s1), epoched.has_segments_at_step(s1, step));
                    assert_eq!(view_s.has_segments(s1), single.has_segments(s1));
                    for s2 in 0..10 {
                        view_e.prefetch_pair(s1, s2);
                        view_s.prefetch_pair(s1, s2);
                        assert_eq!(
                            view_e.are_ibs2(s1, s2),
                            wide.are_ibs2_step(s1, s2, step),
                            "step_view epoch={e} s1={s1} s2={s2} step={step}"
                        );
                        assert_eq!(
                            view_s.are_ibs2(s1, s2),
                            wide.are_ibs2_step(s1, s2, step),
                            "step_view single s1={s1} s2={s2} step={step}"
                        );
                    }
                }
            }
            for s1 in 0..10 {
                for s2 in 0..10 {
                    epoched.prefetch_pair_step(s1, s2, 260);
                    for step in (0..n_markers).step_by(17) {
                        assert_eq!(
                            epoched.are_ibs2_step(s1, s2, step),
                            wide.are_ibs2_step(s1, s2, step),
                            "epoch={e} s1={s1} s2={s2} step={step}"
                        );
                    }
                    for &(a, b) in &[(0, 60), (50, 200), (140, 320), (240, 599), (0, 599)] {
                        assert_eq!(
                            epoched.are_ibs2_range(s1, s2, a, b),
                            wide.are_ibs2_range(s1, s2, a, b),
                            "epoch={e} s1={s1} s2={s2} [{a},{b}]"
                        );
                    }
                    assert_eq!(
                        single.are_ibs2_range(s1, s2, 0, n_markers - 1),
                        wide.are_ibs2_range(s1, s2, 0, n_markers - 1)
                    );
                }
            }
        }
        let empty = Ibs2::from_upper_segs(100, 12, &vec![Vec::new(); 12]);
        let ev = empty.step_view(10);
        assert!(!ev.has_segments(0));
        ev.prefetch_pair(0, 1);
        assert!(ev.are_ibs2(0, 0));
        assert!(!ev.are_ibs2(0, 1));
    }

    #[test]
    fn ibs2_compact21_supports_over_262k_samples_and_matches_wide16() {
        let n_samples = 300_000usize;
        let n_markers = 4_096usize;
        // Sparse upper_segs so test uses minimal memory while exercising sample IDs > 262,144.
        let mut upper_segs: Vec<Vec<SampleSeg>> = vec![Vec::new(); n_samples];
        upper_segs[5].push(SampleSeg::new(299_999, 100, 900));
        upper_segs[262_144].push(SampleSeg::new(299_500, 500, 2_500));
        // Multi-segment overflow on >262k IDs.
        for k in 0..10 {
            let s = k * 350;
            upper_segs[270_000].push(SampleSeg::new(280_000, s, s + 120));
        }

        let (epoched, dir_e) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, false, None);
        let (wide, dir_w) =
            Ibs2::from_upper_segs_with_epochs(n_markers, n_samples, &upper_segs, true, Some(1));
        assert_eq!(dir_e, dir_w);
        match &epoched.storage {
            Ibs2Storage::Epoched { epochs, .. } => {
                assert!(epochs.len() >= 4, "expected >=4 epochs for 4096 markers");
                assert!(
                    epochs
                        .iter()
                        .any(|ep| matches!(ep.table, Ibs2Table::Compact21(_))),
                    "expected Compact21 tier for 300k samples"
                );
            }
            other => panic!("expected Epoched Compact21 storage, got {other:?}"),
        }

        for &(a, b) in &[
            (5, 299_999),
            (262_144, 299_500),
            (270_000, 280_000),
            (5, 280_000),
        ] {
            for step in (0..n_markers).step_by(97) {
                assert_eq!(
                    epoched.are_ibs2_step(a, b, step),
                    wide.are_ibs2_step(a, b, step),
                    "pair=({a},{b}) step={step}"
                );
                assert_eq!(
                    epoched.are_ibs2_step(b, a, step),
                    wide.are_ibs2_step(b, a, step),
                    "rev pair=({b},{a}) step={step}"
                );
            }
            for &(lo, hi) in &[(0, 99), (100, 101), (899, 905), (0, 4_095)] {
                assert_eq!(
                    epoched.are_ibs2_range(a, b, lo, hi),
                    wide.are_ibs2_range(a, b, lo, hi),
                    "range pair=({a},{b}) [{lo},{hi}]"
                );
            }
        }
    }
}
