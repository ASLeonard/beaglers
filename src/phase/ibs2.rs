//! IBS2 segment discovery and homozygosity-mismatch constraints,
//! matching `beagle5/phase/{Ibs2,Ibs2Markers,Ibs2Sets,SampleSeg}.java`.

use crate::core::{MarkerMap, TargetGT, TargetRow};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::Arc;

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
        assert_eq!(targ_gt.n_markers(), ibs2_markers.n_markers());
        let n_markers = targ_gt.n_markers();
        let n_markers_m1 = n_markers.saturating_sub(1);
        let n_targ_samples = targ_gt.n_samples();
        let window_starts = ibs2_markers.step_starts().to_vec();

        let ibs2_sets: Vec<Vec<SampleClusterRef>> = (0..window_starts.len())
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
    ) -> Vec<SampleClusterRef> {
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
        Self::collect_results(partition, targ_gt.n_samples())
    }

    fn init_cluster(targ_gt: &TargetGT, step_markers: &[usize]) -> SampClust {
        let n_targ_samples = targ_gt.n_samples();
        let mut miss_cnt = vec![0u32; n_targ_samples];
        for &m in step_markers {
            for (s, cnt) in miss_cnt.iter_mut().enumerate() {
                let h1 = s << 1;
                if targ_gt.allele(m, h1) < 0 || targ_gt.allele(m, h1 | 1) < 0 {
                    *cnt += 1;
                }
            }
        }
        let max_miss = (MAX_MISS_STEP_FREQ * (step_markers.len() as f32)).floor() as u32;
        let samples = (0..n_targ_samples)
            .filter(|&s| miss_cnt[s] <= max_miss)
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
            let s_end = s_start + block_samples;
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

                let _ = s_end;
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

/// Immutable IBS2 segments shared between pairs of target samples
/// (`beagle5/phase/Ibs2.java`), stored in symmetric flat CSR SoA arrays.
#[derive(Debug, Clone)]
pub struct Ibs2 {
    n_markers: usize,
    offsets: Vec<usize>,
    seg_sample: Vec<u32>,
    seg_span: Vec<u64>,
}

impl Ibs2 {
    pub fn new(targ_gt: &TargetGT, map: &MarkerMap, maf: &[f32]) -> Self {
        let _prof = crate::core::profiler::guard_ibs2_build();
        let ibs2_markers = Ibs2Markers::new(targ_gt, map, maf);
        let ibs2_sets = Ibs2Sets::new(targ_gt, &ibs2_markers);
        let gen_pos = map.gen_pos();
        let n_markers = targ_gt.n_markers();
        let n_samples = targ_gt.n_samples();
        let planes = BiallelicGenotypePlanes::try_build(targ_gt);

        let upper_segs: Vec<Vec<SampleSeg>> = (0..n_samples)
            .into_par_iter()
            .map(|s| Self::ibs2_upper_segments(targ_gt, gen_pos, &ibs2_sets, planes.as_ref(), s))
            .collect();

        let ibs2 = Self::from_upper_segs(n_markers, n_samples, &upper_segs);
        crate::core::profiler::record_ibs2_stats(ibs2.n_targ_samples(), ibs2.seg_sample.len());
        ibs2
    }

    fn from_upper_segs(
        n_markers: usize,
        n_samples: usize,
        upper_segs: &[Vec<SampleSeg>],
    ) -> Self {
        let mut lower_cnt = vec![0usize; n_samples];
        for segs in upper_segs {
            for ss in segs {
                lower_cnt[ss.sample as usize] += 1;
            }
        }

        let mut offsets = Vec::with_capacity(n_samples + 1);
        let mut acc = 0usize;
        offsets.push(0);
        for s in 0..n_samples {
            acc += lower_cnt[s] + upper_segs[s].len();
            offsets.push(acc);
        }

        let mut seg_sample = vec![0u32; acc];
        let mut seg_span = vec![0u64; acc];
        let mut lower_cursor = offsets[..n_samples].to_vec();

        for (s1, segs) in upper_segs.iter().enumerate() {
            let s1_u32 = s1 as u32;
            for ss in segs {
                let s2 = ss.sample as usize;
                let dst = lower_cursor[s2];
                lower_cursor[s2] = dst + 1;
                seg_sample[dst] = s1_u32;
                seg_span[dst] = ((ss.start as u64) & 0xFFFF_FFFF) | ((ss.incl_end as u64) << 32);
            }
            let upper_start = offsets[s1] + lower_cnt[s1];
            for (k, ss) in segs.iter().enumerate() {
                let dst = upper_start + k;
                seg_sample[dst] = ss.sample;
                seg_span[dst] = ((ss.start as u64) & 0xFFFF_FFFF) | ((ss.incl_end as u64) << 32);
            }
        }

        Self {
            n_markers,
            offsets,
            seg_sample,
            seg_span,
        }
    }

    fn ibs2_upper_segments(
        targ_gt: &TargetGT,
        gen_pos: &[f64],
        ibs2_sets: &Ibs2Sets,
        planes: Option<&BiallelicGenotypePlanes>,
        sample: usize,
    ) -> Vec<SampleSeg> {
        let mut seg_list = ibs2_sets.seg_list_upper(sample);
        seg_list.sort_by(SampleSeg::cmp_by_sample);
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
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn n_ibs2_segments(&self, targ_sample: usize) -> usize {
        self.offsets[targ_sample + 1] - self.offsets[targ_sample]
    }

    #[inline]
    pub fn has_segments(&self, targ_sample: usize) -> bool {
        self.offsets[targ_sample] < self.offsets[targ_sample + 1]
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
        let lo1 = self.offsets[s1];
        let hi1 = self.offsets[s1 + 1];
        let lo2 = self.offsets[s2];
        let hi2 = self.offsets[s2 + 1];
        if lo1 == hi1 || lo2 == hi2 {
            return false;
        }
        let (lo, hi, target_u32) = if (hi1 - lo1) <= (hi2 - lo2) {
            (lo1, hi1, s2 as u32)
        } else {
            (lo2, hi2, s1 as u32)
        };
        let Ok(start_u32) = u32::try_from(start) else {
            return false;
        };
        let incl_end_u32 = u32::try_from(incl_end).unwrap_or(u32::MAX);

        let samples = &self.seg_sample[lo..hi];
        let spans = &self.seg_span[lo..hi];
        if samples.len() <= 16 {
            for (idx, &cand) in samples.iter().enumerate() {
                if cand == target_u32 {
                    let packed = spans[idx];
                    let seg_start = packed as u32;
                    let seg_end = (packed >> 32) as u32;
                    if start_u32 <= seg_end && seg_start <= incl_end_u32 {
                        return true;
                    }
                }
            }
            false
        } else {
            let pos = samples.partition_point(|&cand| cand < target_u32);
            for idx in pos..samples.len() {
                if samples[idx] != target_u32 {
                    break;
                }
                let packed = spans[idx];
                let seg_start = packed as u32;
                let seg_end = (packed >> 32) as u32;
                if start_u32 <= seg_end && seg_start <= incl_end_u32 {
                    return true;
                }
            }
            false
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
}
