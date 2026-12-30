//! Reference-only bidirectional PBWT FM-index and exact longest-match neighbor
//! selector for Stage 2 imputation (`--imp-ibs pbwt`).

use crate::core::{BitArray, HaplotypeMatrix};
use crate::imp::imp_data::ImpData;
use crate::imp::imp_states::ImpStates;
use crate::phase::pbwt::PbwtDivUpdater;
use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Contiguous 16-byte interleaved rank block for biallelic FM-index queries.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RankWord {
    bits: u64,
    prefix_ones: u32,
    _pad: u32,
}

/// Multiallelic rank layer storing allele array and 64-entry prefix counts.
#[derive(Debug, Clone)]
struct MultiRankLayer {
    alleles: Box<[u8]>,
    offsets: Box<[u32]>,
    block_counts: Box<[u32]>,
    n_alleles: u16,
}

impl MultiRankLayer {
    fn from_order(a: &[u32], raw_alleles: &[u8], n_alleles: usize) -> Self {
        let n_haps = a.len();
        let n_words = n_haps.div_ceil(64);
        let na = n_alleles;
        let mut alleles = Vec::with_capacity(n_haps);
        let mut block_counts = vec![0u32; n_words * na].into_boxed_slice();
        let mut running = vec![0u32; na];
        for w in 0..n_words {
            let dst = &mut block_counts[w * na..(w + 1) * na];
            dst.copy_from_slice(&running);
            let base = w << 6;
            let end = (base + 64).min(n_haps);
            for &hap in &a[base..end] {
                let al = raw_alleles[hap as usize];
                alleles.push(al);
                running[al as usize] += 1;
            }
        }
        let mut offsets = vec![0u32; na].into_boxed_slice();
        let mut acc = 0u32;
        for (dst, &cnt) in offsets.iter_mut().zip(running.iter()) {
            *dst = acc;
            acc += cnt;
        }
        Self {
            alleles: alleles.into_boxed_slice(),
            offsets,
            block_counts,
            n_alleles: na as u16,
        }
    }

    #[inline(always)]
    fn advance(&self, allele: u8, p: usize) -> usize {
        let na = self.n_alleles as usize;
        let al = allele as usize;
        let n_haps = self.alleles.len();
        if al >= na {
            return n_haps;
        }
        if p == 0 {
            return self.offsets[al] as usize;
        }
        if p >= n_haps {
            return if al + 1 < na {
                self.offsets[al + 1] as usize
            } else {
                n_haps
            };
        }
        let w = p >> 6;
        let start = w << 6;
        let mut cnt = self.block_counts[w * na + al];
        for &x in &self.alleles[start..p] {
            if x == allele {
                cnt += 1;
            }
        }
        (self.offsets[al] + cnt) as usize
    }
}

/// Flat contiguous FM-index rank table across all target markers, eliminating per-marker
/// heap allocations and pointer chasing during batched PBWT cursor walks.
#[derive(Debug, Clone)]
struct FlatRankIndex {
    n_haps: usize,
    rank_stride: usize,
    words: Box<[RankWord]>,
    total_zeros: Box<[u32]>,
    multi_rank_idx: Box<[u32]>,
    multi_layers: Vec<MultiRankLayer>,
}

impl FlatRankIndex {
    fn new(n_haps: usize, n_targ_markers: usize) -> Self {
        let rank_stride = (n_haps >> 6) + 1;
        Self {
            n_haps,
            rank_stride,
            words: vec![RankWord::default(); n_targ_markers * rank_stride].into_boxed_slice(),
            total_zeros: vec![0u32; n_targ_markers].into_boxed_slice(),
            multi_rank_idx: vec![u32::MAX; n_targ_markers].into_boxed_slice(),
            multi_layers: Vec::new(),
        }
    }

    fn set_marker(&mut self, tm: usize, a: &[u32], raw_alleles: &[u8], n_alleles: usize) {
        if n_alleles <= 2 {
            let n_haps = self.n_haps;
            let n_words = n_haps.div_ceil(64);
            let row = &mut self.words[tm * self.rank_stride..(tm + 1) * self.rank_stride];
            let mut ones = 0u32;
            for (w, row_slot) in row.iter_mut().enumerate().take(n_words) {
                let base = w << 6;
                let end = (base + 64).min(n_haps);
                let mut word = 0u64;
                for (bit, &hap) in a[base..end].iter().enumerate() {
                    if raw_alleles[hap as usize] != 0 {
                        word |= 1u64 << bit;
                    }
                }
                *row_slot = RankWord {
                    bits: word,
                    prefix_ones: ones,
                    _pad: 0,
                };
                ones += word.count_ones();
            }
            if (n_haps & 63) == 0 {
                row[n_haps >> 6] = RankWord {
                    bits: 0,
                    prefix_ones: ones,
                    _pad: 0,
                };
            }
            self.total_zeros[tm] = (n_haps as u32) - ones;
            self.multi_rank_idx[tm] = u32::MAX;
        } else {
            let idx = self.multi_layers.len() as u32;
            self.multi_layers
                .push(MultiRankLayer::from_order(a, raw_alleles, n_alleles));
            self.multi_rank_idx[tm] = idx;
        }
    }

    #[inline(always)]
    fn is_biallelic(&self, tm: usize) -> bool {
        self.multi_rank_idx[tm] == u32::MAX
    }

    #[inline(always)]
    fn biallelic_row(&self, tm: usize) -> &[RankWord] {
        let off = tm * self.rank_stride;
        &self.words[off..off + self.rank_stride]
    }

    #[inline(always)]
    fn advance(&self, tm: usize, allele: u8, p: usize) -> usize {
        let midx = self.multi_rank_idx[tm];
        if midx == u32::MAX {
            advance_biallelic_row(
                self.biallelic_row(tm),
                self.total_zeros[tm] as usize,
                self.n_haps,
                allele,
                p,
            )
        } else {
            self.multi_layers[midx as usize].advance(allele, p)
        }
    }
}

#[inline(always)]
fn advance_biallelic_row(
    row: &[RankWord],
    total_zeros: usize,
    n_haps: usize,
    allele: u8,
    p: usize,
) -> usize {
    if allele >= 2 {
        return n_haps;
    }
    if n_haps == 0 {
        return 0;
    }
    let p = p.min(n_haps);
    let rw = row[p >> 6];
    let r1 = (rw.prefix_ones + (rw.bits & ((1u64 << (p & 63)) - 1)).count_ones()) as usize;
    if allele == 0 {
        p - r1
    } else {
        total_zeros + r1
    }
}

#[inline(always)]
fn range_mask(lo: usize, hi: usize) -> u64 {
    let len = hi.saturating_sub(lo);
    if len == 0 {
        0
    } else if len >= 64 {
        !0u64
    } else {
        ((1u64 << len) - 1) << lo
    }
}

/// In-place 64x64 boolean matrix transpose (Hacker's Delight 7-3).
#[inline]
pub(crate) fn transpose_64x64_bits(a: &mut [u64; 64]) {
    const MASKS: [(u64, usize); 6] = [
        (0x0000_0000_FFFF_FFFF, 32),
        (0x0000_FFFF_0000_FFFF, 16),
        (0x00FF_00FF_00FF_00FF, 8),
        (0x0F0F_0F0F_0F0F_0F0F, 4),
        (0x3333_3333_3333_3333, 2),
        (0x5555_5555_5555_5555, 1),
    ];
    for &(m, j) in &MASKS {
        let mut i = 0usize;
        while i < 64 {
            for k in 0..j {
                let idx = i + k;
                let t = ((a[idx] >> j) ^ a[idx + j]) & m;
                a[idx + j] ^= t;
                a[idx] ^= t << j;
            }
            i += 2 * j;
        }
    }
}

#[derive(Debug, Clone)]
struct PbwtCheckpoint {
    a: Box<[u32]>,
    d: Box<[i32]>,
}

/// Reusable per-worker scratch buffers for [`RefPbwtIbs`] single-haplotype queries.
#[derive(Default)]
pub struct PbwtQueryScratch {
    targ_alleles: Vec<u8>,
    targ_bits: Vec<u64>,
    targ_multi_mask: Vec<u64>,
    fwd_pos: Vec<usize>,
    bwd_pos: Vec<usize>,
    tie_haps: Vec<u32>,
    fwd_picked: Vec<u32>,
    eligible: Vec<u32>,
    tie_scored: Vec<(i32, u64, u32)>,
}

/// Reusable per-worker scratch buffers for block-batched [`RefPbwtIbs`] queries across a
/// haplotype block (`hap_block_size`, typically 128 haps).
#[derive(Default)]
pub struct PbwtBatchScratch {
    block_haps: usize,
    has_picked: bool,
    targ_bits: Vec<u64>,
    targ_multi_mask: Vec<u64>,
    targ_alleles: Vec<u8>,
    word_tile: Vec<u64>,
    multi_tile: Vec<u64>,
    cur_pos: Vec<usize>,
    fwd_pos: Vec<u32>,
    bwd_pos: Vec<u32>,
    hap_picked: Vec<Vec<(u32, u32)>>,
    fwd_picked: Vec<u32>,
    tie_haps: Vec<u32>,
    eligible: Vec<u32>,
    tie_scored: Vec<(i32, u64, u32)>,
}

/// Borrowed target-haplotype slices and reference PBWT index passed from batch preparation
/// into HMM state-bit construction and full-window error/weight scanning.
#[derive(Clone, Copy)]
pub(crate) struct PbwtTargView<'a> {
    pub(crate) pbwt: &'a RefPbwtIbs,
    pub(crate) targ_bits: &'a [u64],
    pub(crate) targ_multi_mask: &'a [u64],
    pub(crate) targ_alleles: &'a [u8],
}

impl PbwtBatchScratch {
    #[inline]
    pub(crate) fn has_picked(&self) -> bool {
        self.has_picked
    }

    #[inline]
    pub(crate) fn picked_for(&self, lh: usize) -> &[(u32, u32)] {
        &self.hap_picked[lh]
    }

    #[inline]
    pub(crate) fn targ_slices(
        &self,
        lh: usize,
        n_words: usize,
        m_tot: usize,
        targ_is_1bit_per_marker: bool,
    ) -> (&[u64], &[u64], &[u8]) {
        let bits = &self.targ_bits[lh * n_words..(lh + 1) * n_words];
        let mm = &self.targ_multi_mask[lh * n_words..(lh + 1) * n_words];
        let al = if targ_is_1bit_per_marker {
            &[]
        } else {
            &self.targ_alleles[lh * m_tot..(lh + 1) * m_tot]
        };
        (bits, mm, al)
    }

    #[inline]
    pub(crate) fn targ_view<'a>(&'a self, pbwt: &'a RefPbwtIbs, lh: usize) -> PbwtTargView<'a> {
        let (targ_bits, targ_multi_mask, targ_alleles) = self.targ_slices(
            lh,
            pbwt.n_words(),
            pbwt.n_targ_markers(),
            pbwt.targ_is_1bit_per_marker(),
        );
        PbwtTargView {
            pbwt,
            targ_bits,
            targ_multi_mask,
            targ_alleles,
        }
    }
}

/// Reference-only bidirectional PBWT FM-index and checkpointed divergence arrays for
/// Stage 2 imputation state selection.
pub struct RefPbwtIbs {
    n_ref_haps: usize,
    n_targ_markers: usize,
    n_words: usize,
    last_word_mask: u64,
    targ_is_1bit_per_marker: bool,
    n_haps_per_step: usize,
    seed: u64,
    step_cluster_starts: Vec<usize>,
    step_m_start: Vec<usize>,
    step_m_end: Vec<usize>,
    step_skip_masks: Vec<Option<Arc<BitArray>>>,
    ref_hap_bits: Vec<u64>,
    multi_mask: Vec<u64>,
    multi_slot: Vec<u32>,
    multi_ref_alleles: Vec<Box<[u8]>>,
    fwd_index: FlatRankIndex,
    bwd_index: FlatRankIndex,
    fwd_ckpts: Vec<PbwtCheckpoint>,
    bwd_ckpts: Vec<PbwtCheckpoint>,
}

impl RefPbwtIbs {
    /// Builds forward and backward PBWT FM-index layers and step checkpoints strictly
    /// from the reference panel restricted to typed target markers.
    pub fn new(imp_data: &ImpData<'_>) -> Self {
        let cfg = imp_data.config();
        let n_ref_haps = imp_data.n_ref_haps();
        let n_targ_markers = imp_data.targ_gt().n_markers();
        let n_clusters = imp_data.n_clusters();
        let n_words = n_targ_markers.div_ceil(64);
        let rem_bits = n_targ_markers & 63;
        let last_word_mask = if rem_bits == 0 {
            !0u64
        } else {
            (1u64 << rem_bits) - 1
        };

        const MIN_STEP_CLUSTERS: usize = 8;
        let step_cluster_starts =
            compute_step_cluster_starts(imp_data.positions(), cfg.imp_step as f64, MIN_STEP_CLUSTERS);
        let n_steps = step_cluster_starts.len();
        let span_cm = imp_data.positions().last().copied().unwrap_or(0.0)
            - imp_data.positions().first().copied().unwrap_or(0.0);
        let actual_step_cm = if n_steps > 1 && span_cm > 0.0 {
            (span_cm / ((n_steps - 1) as f64)).max(cfg.imp_step as f64)
        } else {
            cfg.imp_step as f64
        };
        let n_steps_per_segment = ((cfg.imp_segment as f64 / actual_step_cm).round() as usize)
            .max(1)
            .min(n_steps.max(1));
        let n_haps_per_step = (cfg.imp_states / n_steps_per_segment)
            .max(1)
            .min(n_ref_haps);
        let mut step_m_start = Vec::with_capacity(n_steps);
        let mut step_m_end = Vec::with_capacity(n_steps);
        for s in 0..n_steps {
            let cs = step_cluster_starts[s];
            let ce = if s + 1 < n_steps {
                step_cluster_starts[s + 1]
            } else {
                n_clusters
            };
            step_m_start.push(imp_data.targ_cluster_start(cs));
            step_m_end.push(if ce < n_clusters {
                imp_data.targ_cluster_start(ce)
            } else {
                n_targ_markers
            });
        }

        let ref_gt = imp_data.ref_gt();
        let ref_markers = ref_gt.markers();
        let targ_to_ref = &imp_data.marker_indices().targ_to_marker;
        let step_skip_masks = if ref_gt.has_haploid_skip_mask(false)
            || ref_gt.has_haploid_skip_mask(true)
        {
            (0..n_steps)
                .map(|s| {
                    let cs = step_cluster_starts[s];
                    let ce = step_cluster_starts.get(s + 1).copied().unwrap_or(n_clusters);
                    let mut step_is_haploid = cs < ce;
                    let mut step_is_fa = cs < ce;
                    for c in cs..ce {
                        if !imp_data.is_cluster_haploid(c) {
                            step_is_haploid = false;
                            step_is_fa = false;
                            break;
                        }
                        if !imp_data.is_ref_marker_female_absent(imp_data.ref_cluster_start(c)) {
                            step_is_fa = false;
                        }
                    }
                    if step_is_haploid {
                        ref_gt.haploid_skip_mask_arc(step_is_fa).cloned()
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut raw_marker_alleles: Vec<Box<[u8]>> = Vec::with_capacity(n_targ_markers);
        let mut n_alleles_per_m: Vec<u16> = Vec::with_capacity(n_targ_markers);
        let mut ref_hap_bits = vec![0u64; n_ref_haps * n_words];
        let mut multi_mask = vec![0u64; n_words];
        let mut multi_slot = vec![u32::MAX; n_targ_markers];
        let mut multi_ref_alleles: Vec<Box<[u8]>> = Vec::new();
        let mut buf = vec![0u8; n_ref_haps];

        for tm in 0..n_targ_markers {
            let rm = targ_to_ref[tm];
            let na = ref_markers.n_alleles(rm).max(1);
            ref_gt.record(rm).fill_alleles(&mut buf);
            n_alleles_per_m.push(na);
            let boxed = buf.clone().into_boxed_slice();
            let w = tm >> 6;
            let bit = 1u64 << (tm & 63);
            if na <= 2 {
                for (h, &al) in boxed.iter().enumerate() {
                    if al != 0 {
                        ref_hap_bits[h * n_words + w] |= bit;
                    }
                }
            } else {
                multi_mask[w] |= bit;
                multi_slot[tm] = multi_ref_alleles.len() as u32;
                multi_ref_alleles.push(boxed.clone());
                for (h, &al) in boxed.iter().enumerate() {
                    if al == 1 {
                        ref_hap_bits[h * n_words + w] |= bit;
                    }
                }
            }
            raw_marker_alleles.push(boxed);
        }

        let tm_table = imp_data.targ_gt().markers();
        let targ_is_1bit_per_marker = (tm_table.total_hap_bits() as usize == n_targ_markers)
            && (0..n_targ_markers).all(|m| tm_table.cum_hap_bits(m) as usize == m);

        let (
            (fwd_index, fwd_ckpts),
            (bwd_index, bwd_ckpts),
        ) = rayon::join(
            || {
                build_fwd_index(
                    n_ref_haps,
                    n_targ_markers,
                    &raw_marker_alleles,
                    &n_alleles_per_m,
                    &step_m_end,
                )
            },
            || {
                build_bwd_index(
                    n_ref_haps,
                    n_targ_markers,
                    &raw_marker_alleles,
                    &n_alleles_per_m,
                    &step_m_start,
                )
            },
        );

        Self {
            n_ref_haps,
            n_targ_markers,
            n_words,
            last_word_mask,
            targ_is_1bit_per_marker,
            n_haps_per_step,
            seed: cfg.seed,
            step_cluster_starts,
            step_m_start,
            step_m_end,
            step_skip_masks,
            ref_hap_bits,
            multi_mask,
            multi_slot,
            multi_ref_alleles,
            fwd_index,
            bwd_index,
            fwd_ckpts,
            bwd_ckpts,
        }
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.step_cluster_starts.len()
    }

    #[inline]
    pub fn step_cluster_starts(&self) -> &[usize] {
        &self.step_cluster_starts
    }

    #[inline]
    pub(crate) fn n_words(&self) -> usize {
        self.n_words
    }

    #[inline]
    pub(crate) fn n_targ_markers(&self) -> usize {
        self.n_targ_markers
    }

    #[inline]
    pub(crate) fn targ_is_1bit_per_marker(&self) -> bool {
        self.targ_is_1bit_per_marker
    }

    /// Extracts `(targ_bits, targ_multi_mask, targ_alleles)` for a single target haplotype.
    pub(crate) fn extract_targ_hap(
        &self,
        targ_gt: &HaplotypeMatrix,
        targ_hap: usize,
        targ_alleles: &mut Vec<u8>,
        targ_bits: &mut Vec<u64>,
        targ_multi_mask: &mut Vec<u64>,
    ) {
        let m_tot = self.n_targ_markers;
        let nw = self.n_words;
        targ_bits.resize(nw, 0);
        targ_multi_mask.resize(nw, 0);
        if self.targ_is_1bit_per_marker {
            targ_alleles.clear();
            if nw > 0 {
                let src = targ_gt.hap_bits(targ_hap).words();
                targ_bits[..nw].copy_from_slice(&src[..nw]);
                targ_bits[nw - 1] &= self.last_word_mask;
                targ_multi_mask[..nw].copy_from_slice(&self.multi_mask[..nw]);
            }
        } else {
            targ_alleles.resize(m_tot, 0);
            targ_bits.fill(0);
            targ_multi_mask[..nw].copy_from_slice(&self.multi_mask[..nw]);
            for (tm, slot) in targ_alleles.iter_mut().enumerate().take(m_tot) {
                let al = targ_gt.allele(tm, targ_hap);
                *slot = al;
                let w = tm >> 6;
                let bit = 1u64 << (tm & 63);
                if al == 1 {
                    targ_bits[w] |= bit;
                } else if al >= 2 {
                    targ_multi_mask[w] |= bit;
                }
            }
        }
    }

    /// Populates `targ_bits`, `targ_multi_mask`, and `targ_alleles` for a block `hap_range`.
    pub(crate) fn extract_batch_targs(
        &self,
        imp_data: &ImpData<'_>,
        hap_range: Range<usize>,
        scratch: &mut PbwtBatchScratch,
    ) {
        let block_haps = hap_range.len();
        let nw = self.n_words;
        let m_tot = self.n_targ_markers;
        scratch.block_haps = block_haps;
        scratch.has_picked = false;
        scratch.targ_bits.resize(block_haps * nw, 0);
        scratch.targ_multi_mask.resize(block_haps * nw, 0);

        let targ_gt = imp_data.targ_gt();
        if self.targ_is_1bit_per_marker {
            scratch.targ_alleles.clear();
            if nw > 0 {
                for lh in 0..block_haps {
                    let h = hap_range.start + lh;
                    let src = targ_gt.hap_bits(h).words();
                    let dst_b = &mut scratch.targ_bits[lh * nw..(lh + 1) * nw];
                    dst_b.copy_from_slice(&src[..nw]);
                    dst_b[nw - 1] &= self.last_word_mask;
                    let dst_m = &mut scratch.targ_multi_mask[lh * nw..(lh + 1) * nw];
                    dst_m.copy_from_slice(&self.multi_mask[..nw]);
                }
            }
        } else {
            scratch.targ_alleles.resize(block_haps * m_tot, 0);
            scratch.targ_bits.fill(0);
            for lh in 0..block_haps {
                let h = hap_range.start + lh;
                let dst_b = &mut scratch.targ_bits[lh * nw..(lh + 1) * nw];
                let dst_m = &mut scratch.targ_multi_mask[lh * nw..(lh + 1) * nw];
                dst_m.copy_from_slice(&self.multi_mask[..nw]);
                let dst_a = &mut scratch.targ_alleles[lh * m_tot..(lh + 1) * m_tot];
                for (tm, slot) in dst_a.iter_mut().enumerate().take(m_tot) {
                    let al = targ_gt.allele(tm, h);
                    *slot = al;
                    let w = tm >> 6;
                    let bit = 1u64 << (tm & 63);
                    if al == 1 {
                        dst_b[w] |= bit;
                    } else if al >= 2 {
                        dst_m[w] |= bit;
                    }
                }
            }
        }
    }

    /// Runs block-batched forward/backward PBWT cursor sweeps and step neighbor selection
    /// for all haplotypes in `hap_range`, storing per-haplotype `(step, ref_hap)` selections
    /// bit-for-bit identical to [`Self::populate_states_for_hap`].
    pub(crate) fn run_batch(
        &self,
        imp_data: &ImpData<'_>,
        hap_range: Range<usize>,
        scratch: &mut PbwtBatchScratch,
    ) {
        self.extract_batch_targs(imp_data, hap_range, scratch);
        let block_haps = scratch.block_haps;
        if scratch.hap_picked.len() < block_haps {
            scratch.hap_picked.resize_with(block_haps, Vec::new);
        }
        for picked in scratch.hap_picked.iter_mut().take(block_haps) {
            picked.clear();
        }
        let m_tot = self.n_targ_markers;
        let n_steps = self.step_cluster_starts.len();
        if block_haps == 0 || m_tot == 0 || self.n_ref_haps == 0 || n_steps == 0 {
            scratch.has_picked = true;
            return;
        }

        let nw = self.n_words;
        let n_haps = self.n_ref_haps;
        scratch.word_tile.resize(block_haps, 0);
        scratch.multi_tile.resize(block_haps, 0);
        scratch.cur_pos.resize(block_haps, 0);
        scratch.fwd_pos.resize(n_steps * block_haps, 0);
        scratch.bwd_pos.resize(n_steps * block_haps, 0);

        // 1. Batched forward sweep across 64-marker words.
        scratch.cur_pos[..block_haps].fill(0);
        let mut s_f = 0usize;
        for w in 0..nw {
            for lh in 0..block_haps {
                scratch.word_tile[lh] = scratch.targ_bits[lh * nw + w];
            }
            if !self.targ_is_1bit_per_marker {
                for lh in 0..block_haps {
                    scratch.multi_tile[lh] = scratch.targ_multi_mask[lh * nw + w];
                }
            }
            let w_lo = w << 6;
            let bit_end = (m_tot - w_lo).min(64);
            for bit in 0..bit_end {
                let tm = w_lo + bit;
                if self.fwd_index.is_biallelic(tm) {
                    let row = self.fwd_index.biallelic_row(tm);
                    let tz = self.fwd_index.total_zeros[tm] as usize;
                    if self.targ_is_1bit_per_marker {
                        for lh in 0..block_haps {
                            let al = ((scratch.word_tile[lh] >> bit) & 1) as u8;
                            scratch.cur_pos[lh] =
                                advance_biallelic_row(row, tz, n_haps, al, scratch.cur_pos[lh]);
                        }
                    } else {
                        for lh in 0..block_haps {
                            let al = ((((scratch.multi_tile[lh] >> bit) & 1) << 1)
                                | ((scratch.word_tile[lh] >> bit) & 1))
                                as u8;
                            scratch.cur_pos[lh] =
                                advance_biallelic_row(row, tz, n_haps, al, scratch.cur_pos[lh]);
                        }
                    }
                } else {
                    for lh in 0..block_haps {
                        let al = if self.targ_is_1bit_per_marker {
                            ((scratch.word_tile[lh] >> bit) & 1) as u8
                        } else {
                            scratch.targ_alleles[lh * m_tot + tm]
                        };
                        scratch.cur_pos[lh] = self.fwd_index.advance(tm, al, scratch.cur_pos[lh]);
                    }
                }
                if s_f < n_steps && tm + 1 == self.step_m_end[s_f] {
                    let dst = &mut scratch.fwd_pos[s_f * block_haps..(s_f + 1) * block_haps];
                    for lh in 0..block_haps {
                        dst[lh] = scratch.cur_pos[lh] as u32;
                    }
                    s_f += 1;
                }
            }
        }

        // 2. Batched backward sweep across 64-marker words.
        scratch.cur_pos[..block_haps].fill(0);
        let mut s_b = n_steps;
        for w in (0..nw).rev() {
            for lh in 0..block_haps {
                scratch.word_tile[lh] = scratch.targ_bits[lh * nw + w];
            }
            if !self.targ_is_1bit_per_marker {
                for lh in 0..block_haps {
                    scratch.multi_tile[lh] = scratch.targ_multi_mask[lh * nw + w];
                }
            }
            let w_lo = w << 6;
            let bit_end = (m_tot - w_lo).min(64);
            for bit in (0..bit_end).rev() {
                let tm = w_lo + bit;
                if self.bwd_index.is_biallelic(tm) {
                    let row = self.bwd_index.biallelic_row(tm);
                    let tz = self.bwd_index.total_zeros[tm] as usize;
                    if self.targ_is_1bit_per_marker {
                        for lh in 0..block_haps {
                            let al = ((scratch.word_tile[lh] >> bit) & 1) as u8;
                            scratch.cur_pos[lh] =
                                advance_biallelic_row(row, tz, n_haps, al, scratch.cur_pos[lh]);
                        }
                    } else {
                        for lh in 0..block_haps {
                            let al = ((((scratch.multi_tile[lh] >> bit) & 1) << 1)
                                | ((scratch.word_tile[lh] >> bit) & 1))
                                as u8;
                            scratch.cur_pos[lh] =
                                advance_biallelic_row(row, tz, n_haps, al, scratch.cur_pos[lh]);
                        }
                    }
                } else {
                    for lh in 0..block_haps {
                        let al = if self.targ_is_1bit_per_marker {
                            ((scratch.word_tile[lh] >> bit) & 1) as u8
                        } else {
                            scratch.targ_alleles[lh * m_tot + tm]
                        };
                        scratch.cur_pos[lh] = self.bwd_index.advance(tm, al, scratch.cur_pos[lh]);
                    }
                }
                if s_b > 0 && tm == self.step_m_start[s_b - 1] {
                    s_b -= 1;
                    let dst = &mut scratch.bwd_pos[s_b * block_haps..(s_b + 1) * block_haps];
                    for lh in 0..block_haps {
                        dst[lh] = scratch.cur_pos[lh] as u32;
                    }
                }
            }
        }

        // 3. Step-outer neighbor selection so checkpoints stay hot in L1/L2 across the block.
        for s in 0..n_steps {
            let fwd_quota = (self.n_haps_per_step / 2) + ((self.n_haps_per_step & 1) & (s ^ 1));
            let bwd_quota = self.n_haps_per_step - fwd_quota;
            let tm_start = self.step_m_start[s];
            let tm_end = self.step_m_end[s] - 1;
            let step_len = self.step_m_end[s] - tm_start;
            let min_match_len = if step_len >= 4 { step_len / 2 } else { 1 };
            let fwd_ckpt = &self.fwd_ckpts[s];
            let bwd_ckpt = &self.bwd_ckpts[s];
            let skip_mask = self.step_skip_masks.get(s).and_then(|o| o.as_deref());

            for lh in 0..block_haps {
                let tb = &scratch.targ_bits[lh * nw..(lh + 1) * nw];
                let tmm = &scratch.targ_multi_mask[lh * nw..(lh + 1) * nw];
                let ta: &[u8] = if self.targ_is_1bit_per_marker {
                    &[]
                } else {
                    &scratch.targ_alleles[lh * m_tot..(lh + 1) * m_tot]
                };
                let out_picked = &mut scratch.hap_picked[lh];

                scratch.fwd_picked.clear();
                if fwd_quota > 0 {
                    let p = scratch.fwd_pos[s * block_haps + lh] as usize;
                    let u_div = if p > 0 {
                        self.exact_fwd_match_start(tm_end, ta, tb, tmm, fwd_ckpt.a[p - 1])
                    } else {
                        i32::MAX
                    };
                    let v_div = if p < n_haps {
                        self.exact_fwd_match_start(tm_end, ta, tb, tmm, fwd_ckpt.a[p])
                    } else {
                        i32::MAX
                    };
                    select_neighbors::<true>(
                        fwd_ckpt,
                        p,
                        u_div,
                        v_div,
                        tm_end as i32,
                        min_match_len,
                        fwd_quota,
                        self.seed,
                        s,
                        &[],
                        skip_mask,
                        |hap| {
                            let opp_start = tm_end + 1;
                            if opp_start >= m_tot {
                                0
                            } else {
                                let end_inc =
                                    self.exact_bwd_match_end(opp_start, ta, tb, tmm, hap);
                                (end_inc - (tm_end as i32)).max(0)
                            }
                        },
                        &mut scratch.eligible,
                        &mut scratch.tie_scored,
                        &mut scratch.fwd_picked,
                    );
                    for &hap in &scratch.fwd_picked {
                        out_picked.push((s as u32, hap));
                    }
                }

                if bwd_quota > 0 {
                    let p = scratch.bwd_pos[s * block_haps + lh] as usize;
                    let u_div = if p > 0 {
                        self.exact_bwd_match_end(tm_start, ta, tb, tmm, bwd_ckpt.a[p - 1])
                    } else {
                        i32::MIN
                    };
                    let v_div = if p < n_haps {
                        self.exact_bwd_match_end(tm_start, ta, tb, tmm, bwd_ckpt.a[p])
                    } else {
                        i32::MIN
                    };
                    select_neighbors::<false>(
                        bwd_ckpt,
                        p,
                        u_div,
                        v_div,
                        tm_start as i32,
                        min_match_len,
                        bwd_quota,
                        self.seed,
                        s,
                        &scratch.fwd_picked,
                        skip_mask,
                        |hap| {
                            if tm_start == 0 {
                                0
                            } else {
                                let start_inc =
                                    self.exact_fwd_match_start(tm_start - 1, ta, tb, tmm, hap);
                                ((tm_start as i32) - start_inc).max(0)
                            }
                        },
                        &mut scratch.eligible,
                        &mut scratch.tie_scored,
                        &mut scratch.tie_haps,
                    );
                    for &hap in &scratch.tie_haps {
                        out_picked.push((s as u32, hap));
                    }
                }
            }
        }
        scratch.has_picked = true;
    }

    #[inline(always)]
    fn single_hap_match_word(
        &self,
        ref_hap: u32,
        w: usize,
        valid_mask: u64,
        targ_bits_w: u64,
        targ_multi_mask_w: u64,
        targ_alleles: &[u8],
    ) -> u64 {
        let h = ref_hap as usize;
        let ref_bits_w = self.ref_hap_bits[h * self.n_words + w];
        let mut word = !(targ_bits_w ^ ref_bits_w) & valid_mask;
        let mut multi = targ_multi_mask_w & valid_mask;
        if multi != 0 {
            let w_lo = w << 6;
            while multi != 0 {
                let bit = multi.trailing_zeros() as usize;
                let al_bit = 1u64 << bit;
                let tm = w_lo + bit;
                let targ_al = if targ_alleles.is_empty() {
                    u8::from((targ_bits_w & al_bit) != 0)
                } else {
                    targ_alleles[tm]
                };
                let ref_al = self.ref_allele_at(tm, h);
                if targ_al == ref_al {
                    word |= al_bit;
                } else {
                    word &= !al_bit;
                }
                multi &= multi - 1;
            }
        }
        word
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn state_match_word(
        &self,
        comp_haps: &[u32],
        comp_ends: &[usize],
        seg_idx: &mut usize,
        w: usize,
        m_lo: usize,
        m_hi: usize,
        targ_bits_w: u64,
        targ_multi_mask_w: u64,
        targ_alleles: &[u8],
    ) -> u64 {
        let w_lo = w << 6;
        let valid_mask = range_mask(m_lo - w_lo, m_hi - w_lo);
        while *seg_idx + 1 < comp_ends.len() && comp_ends[*seg_idx] <= m_lo {
            *seg_idx += 1;
        }
        if comp_ends[*seg_idx] >= m_hi {
            return self.single_hap_match_word(
                comp_haps[*seg_idx],
                w,
                valid_mask,
                targ_bits_w,
                targ_multi_mask_w,
                targ_alleles,
            );
        }
        let mut acc = 0u64;
        let mut cur_m = m_lo;
        loop {
            let seg_end_m = comp_ends[*seg_idx];
            let seg_hi = seg_end_m.min(m_hi);
            let seg_mask = range_mask(cur_m - w_lo, seg_hi - w_lo);
            acc |= self.single_hap_match_word(
                comp_haps[*seg_idx],
                w,
                seg_mask,
                targ_bits_w,
                targ_multi_mask_w,
                targ_alleles,
            );
            if seg_end_m >= m_hi || *seg_idx + 1 >= comp_ends.len() {
                break;
            }
            *seg_idx += 1;
            cur_m = seg_end_m;
        }
        acc
    }

    /// Bit-parallel replacement for `ImpStates::copy_data_bits_range` when each cluster is a
    /// single target marker (`imp_data.is_single_marker_clusters()`): computes 64 markers at once
    /// from `ref_hap_bits` XOR `targ_bits` and transposes 64x64 tiles into `alleles_match_bits`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_match_bits_fast(
        &self,
        states: &ImpStates,
        n_states: usize,
        hmm_range: Range<usize>,
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        targ_alleles: &[u8],
        alleles_match_bits: &mut Vec<u64>,
    ) {
        let hmm_len = hmm_range.len();
        let n_words_states = n_states.div_ceil(64);
        alleles_match_bits.resize(hmm_len * n_words_states, 0);
        if hmm_len == 0 || n_states == 0 {
            return;
        }
        let w_start = hmm_range.start >> 6;
        let w_end = (hmm_range.end - 1) >> 6;
        for sw in 0..n_words_states {
            let j0 = sw * 64;
            let j_cnt = (n_states - j0).min(64);
            let mut seg_indices = [0usize; 64];
            for w in w_start..=w_end {
                let w_lo = w << 6;
                let m_lo = hmm_range.start.max(w_lo);
                let m_hi = hmm_range.end.min(w_lo + 64);
                let tb_w = targ_bits[w];
                let tmm_w = targ_multi_mask[w];
                let mut rows = [0u64; 64];
                for (lj, seg_idx) in seg_indices.iter_mut().enumerate().take(j_cnt) {
                    let j = j0 + lj;
                    rows[lj] = self.state_match_word(
                        &states.comp_hap_hap[j],
                        &states.comp_hap_end[j],
                        seg_idx,
                        w,
                        m_lo,
                        m_hi,
                        tb_w,
                        tmm_w,
                        targ_alleles,
                    );
                }
                transpose_64x64_bits(&mut rows);
                for m in m_lo..m_hi {
                    let local_m = m - hmm_range.start;
                    alleles_match_bits[local_m * n_words_states + sw] = rows[m - w_lo];
                }
            }
        }
    }

    /// Fused bit-parallel match-bit transpose and full-window mismatch/isolated-error scan
    /// over `0..n_targ_markers`, computing each 64-marker `state_match_word` once instead of twice.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_match_bits_and_scan_fast(
        &self,
        states: &ImpStates,
        n_states: usize,
        need_err: bool,
        flank: usize,
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        targ_alleles: &[u8],
        alleles_match_bits: &mut Vec<u64>,
        mismatch_counts: &mut Vec<u32>,
        any_flanked: &mut Vec<u64>,
        any_flanked_match: &mut Vec<u64>,
    ) -> (usize, usize) {
        let m_tot = self.n_targ_markers;
        let nw = self.n_words;
        let n_words_states = n_states.div_ceil(64);
        alleles_match_bits.resize(m_tot * n_words_states, 0);
        mismatch_counts.clear();
        mismatch_counts.resize(n_states, 0);
        if n_states == 0 || m_tot == 0 || nw == 0 {
            return (0, 0);
        }
        let eval_err = need_err && m_tot > 2 * flank;
        if eval_err {
            any_flanked.clear();
            any_flanked.resize(nw, 0);
            any_flanked_match.clear();
            any_flanked_match.resize(nw, 0);
        }

        for sw in 0..n_words_states {
            let j0 = sw * 64;
            let j_cnt = (n_states - j0).min(64);
            let mut seg_indices = [0usize; 64];
            let mut prev_words = [0u64; 64];
            let mut cur_words = [0u64; 64];
            let m_hi0 = m_tot.min(64);
            let tb0 = targ_bits[0];
            let tmm0 = targ_multi_mask[0];
            for (lj, seg_idx) in seg_indices.iter_mut().enumerate().take(j_cnt) {
                let j = j0 + lj;
                cur_words[lj] = self.state_match_word(
                    &states.comp_hap_hap[j],
                    &states.comp_hap_end[j],
                    seg_idx,
                    0,
                    0,
                    m_hi0,
                    tb0,
                    tmm0,
                    targ_alleles,
                );
            }
            for w in 0..nw {
                let w_lo = w << 6;
                let m_hi = m_tot.min(w_lo + 64);
                let valid_mask = range_mask(0, m_hi - w_lo);
                let mut tile = cur_words;
                let mut flanked_acc = 0u64;
                let mut flanked_match_acc = 0u64;
                if w + 1 < nw {
                    let nw_lo = (w + 1) << 6;
                    let nm_hi = m_tot.min(nw_lo + 64);
                    let tb_n = targ_bits[w + 1];
                    let tmm_n = targ_multi_mask[w + 1];
                    for (lj, seg_idx) in seg_indices.iter_mut().enumerate().take(j_cnt) {
                        let j = j0 + lj;
                        let cw = cur_words[lj];
                        mismatch_counts[j] += (!cw & valid_mask).count_ones();
                        let next_w = self.state_match_word(
                            &states.comp_hap_hap[j],
                            &states.comp_hap_end[j],
                            seg_idx,
                            w + 1,
                            nw_lo,
                            nm_hi,
                            tb_n,
                            tmm_n,
                            targ_alleles,
                        );
                        if eval_err {
                            let pw = prev_words[lj];
                            let mut flanked = valid_mask;
                            for k in 1..=flank {
                                let shift = k as u32;
                                flanked &= cw.funnel_shl(pw, shift) & next_w.funnel_shr(cw, shift);
                            }
                            flanked_acc |= flanked;
                            flanked_match_acc |= flanked & cw;
                        }
                        prev_words[lj] = cw;
                        cur_words[lj] = next_w;
                    }
                } else {
                    for lj in 0..j_cnt {
                        let j = j0 + lj;
                        let cw = cur_words[lj];
                        mismatch_counts[j] += (!cw & valid_mask).count_ones();
                        if eval_err {
                            let pw = prev_words[lj];
                            let mut flanked = valid_mask;
                            for k in 1..=flank {
                                let shift = k as u32;
                                flanked &= cw.funnel_shl(pw, shift) & 0u64.funnel_shr(cw, shift);
                            }
                            flanked_acc |= flanked;
                            flanked_match_acc |= flanked & cw;
                        }
                        prev_words[lj] = cw;
                        cur_words[lj] = 0u64;
                    }
                }
                if eval_err {
                    any_flanked[w] |= flanked_acc;
                    any_flanked_match[w] |= flanked_match_acc;
                }
                transpose_64x64_bits(&mut tile);
                for m in w_lo..m_hi {
                    alleles_match_bits[m * n_words_states + sw] = tile[m - w_lo];
                }
            }
        }

        if !eval_err {
            return (0, 0);
        }
        let valid_lo = flank;
        let valid_hi = m_tot - flank;
        let mut flanked_sites = 0usize;
        let mut isolated_errs = 0usize;
        for w in 0..nw {
            let w_lo = w << 6;
            let w_hi = (w_lo + 64).min(m_tot);
            let lo = w_lo.max(valid_lo);
            let hi = w_hi.min(valid_hi);
            if lo < hi {
                let cmask = range_mask(lo - w_lo, hi - w_lo);
                let f = any_flanked[w] & cmask;
                let fm = any_flanked_match[w] & cmask;
                flanked_sites += f.count_ones() as usize;
                isolated_errs += (f & !fm).count_ones() as usize;
            }
        }
        (flanked_sites, isolated_errs)
    }

    /// Bit-parallel full-window mismatch count and isolated-error scan across all
    /// `0..n_targ_markers` when clusters are 1-to-1 with target markers, matching
    /// `estimate_hap_err_with_counts` + `compute_prior_weights_from_bits` bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scan_err_and_weights_fast(
        &self,
        states: &ImpStates,
        n_states: usize,
        need_err: bool,
        flank: usize,
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        targ_alleles: &[u8],
        mismatch_counts: &mut Vec<u32>,
        any_flanked: &mut Vec<u64>,
        any_flanked_match: &mut Vec<u64>,
    ) -> (usize, usize) {
        mismatch_counts.clear();
        mismatch_counts.resize(n_states, 0);
        let m_tot = self.n_targ_markers;
        let nw = self.n_words;
        if n_states == 0 || m_tot == 0 || nw == 0 {
            return (0, 0);
        }
        let eval_err = need_err && m_tot > 2 * flank;
        if eval_err {
            any_flanked.clear();
            any_flanked.resize(nw, 0);
            any_flanked_match.clear();
            any_flanked_match.resize(nw, 0);
        }

        for (j, mm_slot) in mismatch_counts.iter_mut().enumerate().take(n_states) {
            let comp_haps = &states.comp_hap_hap[j];
            let comp_ends = &states.comp_hap_end[j];
            let mut seg_idx = 0usize;
            let mut mm = 0u32;
            let mut prev_w = 0u64;
            let m_hi0 = m_tot.min(64);
            let mut cur_w = self.state_match_word(
                comp_haps,
                comp_ends,
                &mut seg_idx,
                0,
                0,
                m_hi0,
                targ_bits[0],
                targ_multi_mask[0],
                targ_alleles,
            );
            for w in 0..nw {
                let w_lo = w << 6;
                let m_hi = m_tot.min(w_lo + 64);
                let valid_mask = range_mask(0, m_hi - w_lo);
                mm += (!cur_w & valid_mask).count_ones();
                let next_w = if w + 1 < nw {
                    let nw_lo = (w + 1) << 6;
                    let nm_hi = m_tot.min(nw_lo + 64);
                    self.state_match_word(
                        comp_haps,
                        comp_ends,
                        &mut seg_idx,
                        w + 1,
                        nw_lo,
                        nm_hi,
                        targ_bits[w + 1],
                        targ_multi_mask[w + 1],
                        targ_alleles,
                    )
                } else {
                    0u64
                };
                if eval_err {
                    let mut flanked = valid_mask;
                    for k in 1..=flank {
                        let shift = k as u32;
                        let shl = cur_w.funnel_shl(prev_w, shift);
                        let shr = next_w.funnel_shr(cur_w, shift);
                        flanked &= shl & shr;
                    }
                    any_flanked[w] |= flanked;
                    any_flanked_match[w] |= flanked & cur_w;
                }
                prev_w = cur_w;
                cur_w = next_w;
            }
            *mm_slot = mm;
        }

        if !eval_err {
            return (0, 0);
        }
        let valid_lo = flank;
        let valid_hi = m_tot - flank;
        let mut flanked_sites = 0usize;
        let mut isolated_errs = 0usize;
        for w in 0..nw {
            let w_lo = w << 6;
            let w_hi = (w_lo + 64).min(m_tot);
            let lo = w_lo.max(valid_lo);
            let hi = w_hi.min(valid_hi);
            if lo < hi {
                let cmask = range_mask(lo - w_lo, hi - w_lo);
                let f = any_flanked[w] & cmask;
                let fm = any_flanked_match[w] & cmask;
                flanked_sites += f.count_ones() as usize;
                isolated_errs += (f & !fm).count_ones() as usize;
            }
        }
        (flanked_sites, isolated_errs)
    }

    /// Queries the forward/backward PBWT checkpoints across all steps for `targ_hap` and feeds
    /// the longest-matching reference haplotypes into `states`.
    pub fn populate_states_for_hap(
        &self,
        imp_data: &ImpData<'_>,
        targ_hap: usize,
        states: &mut ImpStates,
        scratch: &mut PbwtQueryScratch,
    ) {
        let m_tot = self.n_targ_markers;
        let n_steps = self.step_cluster_starts.len();
        if m_tot == 0 || self.n_ref_haps == 0 || n_steps == 0 {
            return;
        }

        self.extract_targ_hap(
            imp_data.targ_gt(),
            targ_hap,
            &mut scratch.targ_alleles,
            &mut scratch.targ_bits,
            &mut scratch.targ_multi_mask,
        );
        scratch.fwd_pos.clear();
        scratch.fwd_pos.resize(n_steps, 0);
        scratch.bwd_pos.clear();
        scratch.bwd_pos.resize(n_steps, 0);

        // Forward cursor walk
        let mut pf = 0usize;
        let mut s_f = 0usize;
        for tm in 0..m_tot {
            let al = if self.targ_is_1bit_per_marker {
                ((scratch.targ_bits[tm >> 6] >> (tm & 63)) & 1) as u8
            } else {
                scratch.targ_alleles[tm]
            };
            pf = self.fwd_index.advance(tm, al, pf);
            if s_f < n_steps && tm + 1 == self.step_m_end[s_f] {
                scratch.fwd_pos[s_f] = pf;
                s_f += 1;
            }
        }

        // Backward cursor walk
        let mut pb = 0usize;
        let mut s_b = n_steps;
        for tm in (0..m_tot).rev() {
            let al = if self.targ_is_1bit_per_marker {
                ((scratch.targ_bits[tm >> 6] >> (tm & 63)) & 1) as u8
            } else {
                scratch.targ_alleles[tm]
            };
            pb = self.bwd_index.advance(tm, al, pb);
            if s_b > 0 && tm == self.step_m_start[s_b - 1] {
                s_b -= 1;
                scratch.bwd_pos[s_b] = pb;
            }
        }

        for s in 0..n_steps {
            let fwd_quota = (self.n_haps_per_step / 2) + ((self.n_haps_per_step & 1) & (s ^ 1));
            let bwd_quota = self.n_haps_per_step - fwd_quota;
            let tm_start = self.step_m_start[s];
            let tm_end = self.step_m_end[s] - 1;
            let step_len = self.step_m_end[s] - tm_start;
            let min_match_len = if step_len >= 4 { step_len / 2 } else { 1 };

            scratch.fwd_picked.clear();
            let skip_mask = self.step_skip_masks.get(s).and_then(|o| o.as_deref());
            if fwd_quota > 0 {
                let p = scratch.fwd_pos[s];
                let ckpt = &self.fwd_ckpts[s];
                let u_div = if p > 0 {
                    self.exact_fwd_match_start(
                        tm_end,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p - 1],
                    )
                } else {
                    i32::MAX
                };
                let v_div = if p < self.n_ref_haps {
                    self.exact_fwd_match_start(
                        tm_end,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p],
                    )
                } else {
                    i32::MAX
                };
                select_neighbors::<true>(
                    ckpt,
                    p,
                    u_div,
                    v_div,
                    tm_end as i32,
                    min_match_len,
                    fwd_quota,
                    self.seed,
                    s,
                    &[],
                    skip_mask,
                    |hap| {
                        let opp_start = tm_end + 1;
                        if opp_start >= self.n_targ_markers {
                            0
                        } else {
                            let end_inc = self.exact_bwd_match_end(
                                opp_start,
                                &scratch.targ_alleles,
                                &scratch.targ_bits,
                                &scratch.targ_multi_mask,
                                hap,
                            );
                            (end_inc - (tm_end as i32)).max(0)
                        }
                    },
                    &mut scratch.eligible,
                    &mut scratch.tie_scored,
                    &mut scratch.fwd_picked,
                );
                for &hap in &scratch.fwd_picked {
                    states.update_step_hap(hap, s, &self.step_cluster_starts);
                }
            }

            if bwd_quota > 0 {
                let p = scratch.bwd_pos[s];
                let ckpt = &self.bwd_ckpts[s];
                let u_div = if p > 0 {
                    self.exact_bwd_match_end(
                        tm_start,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p - 1],
                    )
                } else {
                    i32::MIN
                };
                let v_div = if p < self.n_ref_haps {
                    self.exact_bwd_match_end(
                        tm_start,
                        &scratch.targ_alleles,
                        &scratch.targ_bits,
                        &scratch.targ_multi_mask,
                        ckpt.a[p],
                    )
                } else {
                    i32::MIN
                };
                select_neighbors::<false>(
                    ckpt,
                    p,
                    u_div,
                    v_div,
                    tm_start as i32,
                    min_match_len,
                    bwd_quota,
                    self.seed,
                    s,
                    &scratch.fwd_picked,
                    skip_mask,
                    |hap| {
                        if tm_start == 0 {
                            0
                        } else {
                            let start_inc = self.exact_fwd_match_start(
                                tm_start - 1,
                                &scratch.targ_alleles,
                                &scratch.targ_bits,
                                &scratch.targ_multi_mask,
                                hap,
                            );
                            ((tm_start as i32) - start_inc).max(0)
                        }
                    },
                    &mut scratch.eligible,
                    &mut scratch.tie_scored,
                    &mut scratch.tie_haps,
                );
                for &hap in &scratch.tie_haps {
                    states.update_step_hap(hap, s, &self.step_cluster_starts);
                }
            }
        }
    }

    #[inline]
    fn ref_allele_at(&self, tm: usize, hap: usize) -> u8 {
        let slot = self.multi_slot[tm];
        if slot == u32::MAX {
            let w = tm >> 6;
            let bit = 1u64 << (tm & 63);
            u8::from((self.ref_hap_bits[hap * self.n_words + w] & bit) != 0)
        } else {
            self.multi_ref_alleles[slot as usize][hap]
        }
    }

    /// Returns smallest `start in 0..=tm_end+1` such that `ref_hap` matches target on `start..=tm_end`.
    fn exact_fwd_match_start(
        &self,
        tm_end: usize,
        targ_alleles: &[u8],
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        ref_hap: u32,
    ) -> i32 {
        let h = ref_hap as usize;
        let ref_bits = &self.ref_hap_bits[h * self.n_words..(h + 1) * self.n_words];
        let mut w = tm_end >> 6;
        let mut mask = !0u64 >> (63 - (tm_end & 63));
        loop {
            let mut diff = ((targ_bits[w] ^ ref_bits[w]) | targ_multi_mask[w]) & mask;
            while diff != 0 {
                let top_bit = 63 - (diff.leading_zeros() as usize);
                let tm = (w << 6) + top_bit;
                let al_bit = 1u64 << top_bit;
                let ref_al = if (targ_multi_mask[w] & al_bit) == 0 {
                    u8::from((ref_bits[w] & al_bit) != 0)
                } else {
                    self.ref_allele_at(tm, h)
                };
                let targ_al = if targ_alleles.is_empty() {
                    u8::from((targ_bits[w] & al_bit) != 0)
                } else {
                    targ_alleles[tm]
                };
                if targ_al != ref_al {
                    return (tm + 1) as i32;
                }
                diff &= !al_bit;
            }
            if w == 0 {
                break;
            }
            w -= 1;
            mask = !0u64;
        }
        0
    }

    /// Returns largest `end_inc in tm_start-1..=n_targ_markers-1` such that `ref_hap` matches
    /// target on `tm_start..=end_inc`.
    fn exact_bwd_match_end(
        &self,
        tm_start: usize,
        targ_alleles: &[u8],
        targ_bits: &[u64],
        targ_multi_mask: &[u64],
        ref_hap: u32,
    ) -> i32 {
        let h = ref_hap as usize;
        let ref_bits = &self.ref_hap_bits[h * self.n_words..(h + 1) * self.n_words];
        let start_w = tm_start >> 6;
        let mut mask = !0u64 << (tm_start & 63);
        for w in start_w..self.n_words {
            if w + 1 == self.n_words {
                mask &= self.last_word_mask;
            }
            let mut diff = ((targ_bits[w] ^ ref_bits[w]) | targ_multi_mask[w]) & mask;
            while diff != 0 {
                let bot_bit = diff.trailing_zeros() as usize;
                let tm = (w << 6) + bot_bit;
                let al_bit = 1u64 << bot_bit;
                let ref_al = if (targ_multi_mask[w] & al_bit) == 0 {
                    u8::from((ref_bits[w] & al_bit) != 0)
                } else {
                    self.ref_allele_at(tm, h)
                };
                let targ_al = if targ_alleles.is_empty() {
                    u8::from((targ_bits[w] & al_bit) != 0)
                } else {
                    targ_alleles[tm]
                };
                if targ_al != ref_al {
                    return (tm as i32) - 1;
                }
                diff &= diff - 1;
            }
            mask = !0u64;
        }
        (self.n_targ_markers as i32) - 1
    }
}

#[inline(always)]
fn better_cmp<const FWD: bool>(a: i32, b: i32) -> Ordering {
    if FWD { a.cmp(&b) } else { b.cmp(&a) }
}

#[inline(always)]
fn combine_div<const FWD: bool>(cur: i32, edge: i32) -> i32 {
    if FWD { cur.max(edge) } else { cur.min(edge) }
}

/// Emits up to `quota` haplotypes from `ckpt` around insertion position `p` in strictly
/// non-increasing match-length order while skipping `skip` and stopping once match length
/// drops below `min_match_len`. Tied plateaus larger than remaining quota sample up to 64
/// strided candidates and rank them by opposite-direction match length to prefer two-sided IBD.
#[allow(clippy::too_many_arguments)]
fn select_neighbors<const FWD: bool>(
    ckpt: &PbwtCheckpoint,
    p: usize,
    u_div: i32,
    v_div: i32,
    ckpt_marker: i32,
    min_match_len: usize,
    quota: usize,
    seed: u64,
    step: usize,
    skip: &[u32],
    skip_mask: Option<&BitArray>,
    score_opp: impl Fn(u32) -> i32,
    eligible: &mut Vec<u32>,
    tie_scored: &mut Vec<(i32, u64, u32)>,
    out: &mut Vec<u32>,
) {
    const TIE_SCORE_CAP: usize = 64;
    out.clear();
    let n_haps = ckpt.a.len();
    if quota == 0 || n_haps == 0 {
        return;
    }
    let a = &ckpt.a;
    let d = &ckpt.d;
    let mut u = (p as isize) - 1;
    let mut v = p;
    let mut cur_u = u_div;
    let mut cur_v = v_div;

    while out.len() < quota && (u >= 0 || v < n_haps) {
        let best_d = match (u >= 0, v < n_haps) {
            (true, true) => {
                if better_cmp::<FWD>(cur_u, cur_v) != Ordering::Greater {
                    cur_u
                } else {
                    cur_v
                }
            }
            (true, false) => cur_u,
            (false, true) => cur_v,
            (false, false) => unreachable!(),
        };

        let match_len = if FWD {
            (ckpt_marker + 1 - best_d).max(0) as usize
        } else {
            (best_d - ckpt_marker + 1).max(0) as usize
        };
        if match_len < min_match_len {
            break;
        }

        let u_end = (u + 1) as usize;
        while u >= 0 && cur_u == best_d {
            let ui = u as usize;
            u -= 1;
            if u >= 0 {
                cur_u = combine_div::<FWD>(cur_u, d[ui]);
            }
        }
        let u_start = (u + 1) as usize;

        let v_start = v;
        while v < n_haps && cur_v == best_d {
            v += 1;
            if v < n_haps {
                cur_v = combine_div::<FWD>(cur_v, d[v]);
            }
        }
        let v_end = v;

        let remaining = quota - out.len();
        eligible.clear();
        if skip.is_empty() && skip_mask.is_none() {
            eligible.extend_from_slice(&a[u_start..u_end]);
            eligible.extend_from_slice(&a[v_start..v_end]);
        } else {
            for &h in &a[u_start..u_end] {
                if !skip.contains(&h) && !skip_mask.is_some_and(|m| m.get(h as usize)) {
                    eligible.push(h);
                }
            }
            for &h in &a[v_start..v_end] {
                if !skip.contains(&h) && !skip_mask.is_some_and(|m| m.get(h as usize)) {
                    eligible.push(h);
                }
            }
        }
        let block_len = eligible.len();
        if block_len == 0 {
            continue;
        }
        if block_len <= remaining {
            out.extend_from_slice(eligible);
        } else {
            let n_cands = block_len.min(TIE_SCORE_CAP.max(remaining));
            let offset = plateau_offset(seed, step, p, best_d, !FWD, block_len);
            tie_scored.clear();
            for k in 0..n_cands {
                let idx = (offset + (k * block_len) / n_cands) % block_len;
                let h = eligible[idx];
                let opp = score_opp(h);
                let tie_h = splitmix64(seed ^ ((step as u64) << 32) ^ (h as u64));
                tie_scored.push((opp, tie_h, h));
            }
            tie_scored.sort_unstable_by(|x, y| {
                y.0.cmp(&x.0)
                    .then_with(|| x.1.cmp(&y.1))
                    .then_with(|| x.2.cmp(&y.2))
            });
            for &(_, _, h) in tie_scored.iter().take(remaining) {
                out.push(h);
            }
            break;
        }
    }
}

#[inline]
fn plateau_offset(
    seed: u64,
    step: usize,
    p: usize,
    best_d: i32,
    is_bwd: bool,
    block_len: usize,
) -> usize {
    let h = splitmix64(
        seed
            ^ ((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ (((best_d as i64) as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ u64::from(is_bwd),
    );
    (h as usize) % block_len
}

fn compute_step_cluster_starts(
    pos: &[f64],
    step: f64,
    min_step_clusters: usize,
) -> Vec<usize> {
    let mut indices = Vec::with_capacity((pos.len() / 10).max(1));
    indices.push(0usize);
    if pos.is_empty() {
        return indices;
    }
    let max_step_cm = 0.5_f64.max(step);
    let min_first = if min_step_clusters > 0 {
        min_step_clusters.div_ceil(2)
    } else {
        0
    };
    let mut next_pos = pos[0] + step * 0.5;
    let mut index = next_index_bounded(pos, 0, next_pos, min_first, max_step_cm);
    while index < pos.len() {
        indices.push(index);
        next_pos = pos[index] + step;
        index = next_index_bounded(pos, index, next_pos, min_step_clusters, max_step_cm);
    }
    indices
}

#[inline]
fn next_index_bounded(
    pos: &[f64],
    start: usize,
    target_pos: f64,
    min_step_clusters: usize,
    max_step_cm: f64,
) -> usize {
    let rel = pos[start..].partition_point(|&p| p < target_pos);
    let mut step_rel = rel.max(1);
    if min_step_clusters > step_rel {
        let cap_rel = pos[start..].partition_point(|&p| p <= pos[start] + max_step_cm).max(1);
        step_rel = step_rel.max(min_step_clusters.min(cap_rel));
    }
    (start + step_rel).min(pos.len())
}

fn build_fwd_index(
    n_ref_haps: usize,
    n_targ_markers: usize,
    raw_marker_alleles: &[Box<[u8]>],
    n_alleles_per_m: &[u16],
    step_m_end: &[usize],
) -> (FlatRankIndex, Vec<PbwtCheckpoint>) {
    let mut index = FlatRankIndex::new(n_ref_haps, n_targ_markers);
    let mut ckpts = Vec::with_capacity(step_m_end.len());
    let mut pbwt = PbwtDivUpdater::new(n_ref_haps);
    let mut a: Vec<u32> = (0..n_ref_haps as u32).collect();
    let mut d: Vec<i32> = vec![0; n_ref_haps + 1];
    let mut raw_u32 = vec![0u32; n_ref_haps];
    let mut step_cur = 0usize;

    for tm in 0..n_targ_markers {
        let raw = &raw_marker_alleles[tm];
        let na = n_alleles_per_m[tm] as usize;
        index.set_marker(tm, &a, raw, na);
        for (dst, &src) in raw_u32.iter_mut().zip(raw.iter()) {
            *dst = src as u32;
        }
        pbwt.fwd_update(&raw_u32, na, tm as i32, &mut a, &mut d);
        if step_cur < step_m_end.len() && tm + 1 == step_m_end[step_cur] {
            ckpts.push(PbwtCheckpoint {
                a: a.clone().into_boxed_slice(),
                d: d[..n_ref_haps].to_vec().into_boxed_slice(),
            });
            step_cur += 1;
        }
    }
    (index, ckpts)
}

fn build_bwd_index(
    n_ref_haps: usize,
    n_targ_markers: usize,
    raw_marker_alleles: &[Box<[u8]>],
    n_alleles_per_m: &[u16],
    step_m_start: &[usize],
) -> (FlatRankIndex, Vec<PbwtCheckpoint>) {
    let mut index = FlatRankIndex::new(n_ref_haps, n_targ_markers);
    let mut ckpts: Vec<Option<PbwtCheckpoint>> = vec![None; step_m_start.len()];
    let mut pbwt = PbwtDivUpdater::new(n_ref_haps);
    let mut a: Vec<u32> = (0..n_ref_haps as u32).collect();
    let d_init = if n_targ_markers > 0 {
        (n_targ_markers as i32) - 1
    } else {
        0
    };
    let mut d: Vec<i32> = vec![d_init; n_ref_haps + 1];
    let mut raw_u32 = vec![0u32; n_ref_haps];
    let mut step_cur = step_m_start.len();

    for tm in (0..n_targ_markers).rev() {
        let raw = &raw_marker_alleles[tm];
        let na = n_alleles_per_m[tm] as usize;
        index.set_marker(tm, &a, raw, na);
        for (dst, &src) in raw_u32.iter_mut().zip(raw.iter()) {
            *dst = src as u32;
        }
        pbwt.bwd_update(&raw_u32, na, tm as i32, &mut a, &mut d);
        if step_cur > 0 && tm == step_m_start[step_cur - 1] {
            step_cur -= 1;
            ckpts[step_cur] = Some(PbwtCheckpoint {
                a: a.clone().into_boxed_slice(),
                d: d[..n_ref_haps].to_vec().into_boxed_slice(),
            });
        }
    }
    let ckpts = ckpts
        .into_iter()
        .map(|c| c.expect("backward checkpoint initialized"))
        .collect();
    (index, ckpts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imp::imp_ibs::ImpIbs;
    use crate::core::{
        ChromIds, Config, GeneticMap, HaplotypeMatrix, ImpIbsMode, MarkerIndices,
        MarkerTable, RefPanel, RefRecord, SampleTable, Window,
    };
    use std::sync::Arc;

    #[test]
    fn fm_index_cursor_matches_bruteforce_pbwt_order_biallelic_and_multiallelic() {
        let mut rng = fastrand::Rng::with_seed(12345);
        for &n_ref in &[63usize, 64, 65, 128, 150] {
            let n_markers = 135; // spans multiple 64-marker words + tail
            let mut ref_alleles = Vec::with_capacity(n_markers);
            let mut n_alleles = Vec::with_capacity(n_markers);
            for m in 0..n_markers {
                let na = if m % 17 == 5 {
                    4
                } else if m % 29 == 3 {
                    3
                } else {
                    2
                };
                n_alleles.push(na as u16);
                let col: Vec<u8> = (0..n_ref).map(|_| rng.usize(0..na) as u8).collect();
                ref_alleles.push(col.into_boxed_slice());
            }

            let step_ends = [30, 75, n_markers];
            let step_starts = [0, 30, 75];
            let (fwd_index, fwd_ckpts) =
                build_fwd_index(n_ref, n_markers, &ref_alleles, &n_alleles, &step_ends);
            let (bwd_index, bwd_ckpts) =
                build_bwd_index(n_ref, n_markers, &ref_alleles, &n_alleles, &step_starts);

            for trial in 0..8 {
                let targ: Vec<u8> = (0..n_markers)
                    .map(|m| {
                        if trial % 3 == 0 && m % 23 == 0 {
                            n_alleles[m] as u8 // unseen out-of-range allele
                        } else {
                            rng.usize(0..n_alleles[m] as usize) as u8
                        }
                    })
                    .collect();

                // Brute-force reversed prefix key comparison against every ref hap after m = 74
                let mut pf = 0usize;
                for (tm, &al) in targ.iter().enumerate().take(75) {
                    pf = fwd_index.advance(tm, al, pf);
                }
                let ck_f = &fwd_ckpts[1];
                let cmp_fwd = |h: u32| -> bool {
                    for m in (0..75).rev() {
                        let ra = ref_alleles[m][h as usize];
                        let ta = targ[m];
                        if ra != ta {
                            return ra < ta;
                        }
                    }
                    true
                };
                for (i, &h) in ck_f.a.iter().enumerate() {
                    assert_eq!(
                        cmp_fwd(h),
                        i < pf,
                        "fwd mismatch n_ref={n_ref} trial={trial} pos={i} pf={pf}"
                    );
                }

                // Brute-force suffix key comparison against every ref hap at m = 30..n_markers
                let mut pb = 0usize;
                for tm in (30..n_markers).rev() {
                    pb = bwd_index.advance(tm, targ[tm], pb);
                }
                let ck_b = &bwd_ckpts[1];
                let cmp_bwd = |h: u32| -> bool {
                    for m in 30..n_markers {
                        let ra = ref_alleles[m][h as usize];
                        let ta = targ[m];
                        if ra != ta {
                            return ra < ta;
                        }
                    }
                    true
                };
                for (i, &h) in ck_b.a.iter().enumerate() {
                    assert_eq!(
                        cmp_bwd(h),
                        i < pb,
                        "bwd mismatch n_ref={n_ref} trial={trial} pos={i} pb={pb}"
                    );
                }
            }
        }
    }

    fn build_error_bridge_fixture(n_extra_targs: usize) -> (Config, Window, HaplotypeMatrix, usize) {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let n_markers = 200usize;
        let mut markers = MarkerTable::new();
        for m in 0..n_markers {
            // 200 markers spaced by 1500 bp = 0.0015 cM => 0.30 cM total (~3 steps of 0.1 cM)
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(markers);

        // 40 reference haplotypes (20 samples): haps 0..38 differ from target; hap 39 is true IBD donor
        // with a single genotyping error at marker 100 (right in the middle of step 1).
        let n_ref_samples = 20usize;
        let n_ref_haps = n_ref_samples * 2;
        let true_donor = 39usize;
        let mut rng = fastrand::Rng::with_seed(77);
        let targ0_alleles: Vec<u8> = (0..n_markers).map(|_| rng.usize(0..2) as u8).collect();
        let mut records = Vec::with_capacity(n_markers);
        for (m, &t0) in targ0_alleles.iter().enumerate() {
            let mut col: Vec<u8> = (0..n_ref_haps).map(|_| rng.usize(0..2) as u8).collect();
            col[true_donor] = if m == 100 { 1 - t0 } else { t0 };
            records.push(RefRecord::dense_from_alleles(2, &col));
        }

        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("R{i}")).collect())
                .unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        let n_targ_samples = 1 + n_extra_targs;
        let targ_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect())
                .unwrap(),
        );
        let mut flat_targ = Vec::with_capacity(n_markers * n_targ_samples * 2);
        for &t0 in &targ0_alleles {
            flat_targ.push(t0);
            flat_targ.push(1 - t0);
            for _ in 1..n_targ_samples {
                flat_targ.push(rng.usize(0..2) as u8);
                flat_targ.push(rng.usize(0..2) as u8);
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let in_targ = vec![true; n_markers];
        let indices = MarkerIndices::new(&in_targ, n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();
        let cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 8, // 4 steps -> n_haps_per_step = 2 (tight quota: 1 fwd + 1 bwd)
            imp_segment: 6.0,
            imp_step: 0.1,
            seed: 12345,
            ..Default::default()
        };
        (cfg, window, phased_targ, true_donor)
    }

    #[test]
    fn pbwt_neighbor_selection_recovers_longest_matches_across_genotyping_error() {
        let (cfg, window, targ, true_donor) = build_error_bridge_fixture(0);
        let imp_data = ImpData::new(&cfg, &window, &targ).unwrap();
        let ibs = ImpIbs::new(&imp_data);
        let n_clusters = imp_data.n_clusters();
        let mut states = ImpStates::new(4);
        let mut match_bits = Vec::new();
        let n_states = states.ibs_states_bits_range(
            &imp_data,
            &ibs,
            0,
            0..n_clusters,
            &mut match_bits,
        );
        assert!((1..=4).contains(&n_states));

        // Short-window (< imp_segment) scaling: verify a 0.30 cM window (4 steps: 0, 0.05, 0.15, 0.25 cM)
        // with imp_states=24 uses n_haps_per_step = 24/4 = 6 rather than 24/60 = 1.
        let mut short_cfg = cfg.clone();
        short_cfg.imp_states = 24;
        let short_imp = ImpData::new(&short_cfg, &window, &targ).unwrap();
        let short_pbwt = RefPbwtIbs::new(&short_imp);
        assert_eq!(short_pbwt.n_steps(), 4);
        assert_eq!(short_pbwt.n_haps_per_step, 6);

        states.reset_segment_cursor(n_states);
        let mut donor_covered = 0usize;
        for m in 0..n_clusters {
            states.advance_to_cluster(m, n_states);
            if states.active_haps(n_states).contains(&(true_donor as u32)) {
                donor_covered += 1;
            }
        }
        assert_eq!(
            donor_covered, n_clusters,
            "true IBD donor with a single mid-step error must cover the full window"
        );
    }

    #[test]
    fn pbwt_state_selection_is_batch_invariant() {
        let (cfg1, w1, targ1, _) = build_error_bridge_fixture(0);
        let imp1 = ImpData::new(&cfg1, &w1, &targ1).unwrap();
        let ibs1 = ImpIbs::new(&imp1);
        let mut st1 = ImpStates::new(8);
        let mut bits1 = Vec::new();
        let ns1 = st1.ibs_states_bits_range(&imp1, &ibs1, 0, 0..imp1.n_clusters(), &mut bits1);

        let (cfg2, w2, targ2, _) = build_error_bridge_fixture(19);
        let imp2 = ImpData::new(&cfg2, &w2, &targ2).unwrap();
        let ibs2 = ImpIbs::new(&imp2);
        let mut st2 = ImpStates::new(8);
        let mut bits2 = Vec::new();
        let ns2 = st2.ibs_states_bits_range(&imp2, &ibs2, 0, 0..imp2.n_clusters(), &mut bits2);

        assert_eq!(ns1, ns2);
        assert_eq!(bits1, bits2);
        st1.reset_segment_cursor(ns1);
        st2.reset_segment_cursor(ns2);
        for m in 0..imp1.n_clusters() {
            st1.advance_to_cluster(m, ns1);
            st2.advance_to_cluster(m, ns2);
            assert_eq!(st1.active_haps(ns1), st2.active_haps(ns2));
        }
    }

    #[test]
    fn fused_fill_match_bits_and_scan_matches_separate_bit_exact() {
        let (cfg, w, targ) = build_fixture(200, 64, 4, true);
        let imp_data = ImpData::new(&cfg, &w, &targ).unwrap();
        let ibs = ImpIbs::new(&imp_data);
        let pbwt = ibs.pbwt_ref().expect("pbwt ref");
        let n_clusters = imp_data.n_clusters();
        let mut st = ImpStates::new(24);
        let mut bits_sep = Vec::new();
        let ns = st.ibs_states_bits_range(&imp_data, &ibs, 0, 0..n_clusters, &mut bits_sep);
        let mut ta = Vec::new();
        let mut tb = Vec::new();
        let mut tmm = Vec::new();
        pbwt.extract_targ_hap(imp_data.targ_gt(), 0, &mut ta, &mut tb, &mut tmm);

        let mut mm_sep = Vec::new();
        let mut af_sep = Vec::new();
        let mut afm_sep = Vec::new();
        let (fl_sep, err_sep) = pbwt.scan_err_and_weights_fast(
            &st, ns, true, 3, &tb, &tmm, &ta, &mut mm_sep, &mut af_sep, &mut afm_sep,
        );

        let mut bits_fused = Vec::new();
        let mut mm_fused = Vec::new();
        let mut af_fused = Vec::new();
        let mut afm_fused = Vec::new();
        let (fl_fused, err_fused) = pbwt.fill_match_bits_and_scan_fast(
            &st, ns, true, 3, &tb, &tmm, &ta, &mut bits_fused, &mut mm_fused, &mut af_fused,
            &mut afm_fused,
        );

        assert_eq!(bits_fused, bits_sep);
        assert_eq!(mm_fused, mm_sep);
        assert_eq!(af_fused, af_sep);
        assert_eq!(afm_fused, afm_sep);
        assert_eq!((fl_fused, err_fused), (fl_sep, err_sep));
    }

    #[test]
    fn pbwt_dedup_and_boundary_error_resilience() {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let n_markers = 200usize;
        let mut markers = MarkerTable::new();
        for m in 0..n_markers {
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(markers);

        // 16 ref haps (8 samples):
        // - donor 14 matches target everywhere EXCEPT at step 0's forward checkpoint tm_end!
        // - donor 15 matches target everywhere cleanly
        // - haps 0..13 have opposite alleles everywhere EXCEPT matching at tm_end (1-SNP distractor!)
        let mut rng = fastrand::Rng::with_seed(91);
        let targ0: Vec<u8> = (0..n_markers).map(|_| rng.usize(0..2) as u8).collect();
        let mut records = Vec::with_capacity(n_markers);
        let tmp_cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 120,
            ..Default::default()
        };
        let n_ref_haps = 16usize;
        // Identify tm_end of step 0 (~34 markers for 0.05 cM at 0.0015 cM/marker)
        let boundary_m = 33usize;
        for (m, &t0) in targ0.iter().enumerate() {
            let mut col = vec![if m == boundary_m { t0 } else { 1 - t0 }; n_ref_haps];
            col[15] = t0;
            col[14] = if m == boundary_m { 1 - t0 } else { t0 };
            records.push(RefRecord::dense_from_alleles(2, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..8).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();
        let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
        let mut flat_targ = Vec::with_capacity(n_markers * 2);
        for &t0 in &targ0 {
            flat_targ.push(t0);
            flat_targ.push(1 - t0);
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let indices = MarkerIndices::new(&vec![true; n_markers], n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();

        let imp_data = ImpData::new(&tmp_cfg, &window, &phased_targ).unwrap();
        let pbwt = RefPbwtIbs::new(&imp_data);

        // (a) Check min_match_len guard: at step 0 fwd checkpoint (tm_end == boundary_m),
        // random 1-SNP distractors (0..14) must NOT be admitted, leaving only clean donor 15.
        let tm_end0 = pbwt.step_m_end[0] - 1;
        assert_eq!(tm_end0, boundary_m);
        let mut out_fwd = Vec::new();
        let mut elig = Vec::new();
        let ck_f = &pbwt.fwd_ckpts[0];
        let mut pf = 0usize;
        for (tm, &al) in targ0.iter().enumerate().take(tm_end0 + 1) {
            pf = pbwt.fwd_index.advance(tm, al, pf);
        }
        let mut tb = vec![0u64; pbwt.n_words];
        for (tm, &al) in targ0.iter().enumerate() {
            if al == 1 {
                tb[tm >> 6] |= 1u64 << (tm & 63);
            }
        }
        let tmm = vec![0u64; pbwt.n_words];
        let u_div = pbwt.exact_fwd_match_start(tm_end0, &targ0, &tb, &tmm, ck_f.a[pf - 1]);
        let v_div = if pf < n_ref_haps {
            pbwt.exact_fwd_match_start(tm_end0, &targ0, &tb, &tmm, ck_f.a[pf])
        } else {
            i32::MAX
        };
        let step0_len = pbwt.step_m_end[0] - pbwt.step_m_start[0];
        let mut tie_scored = Vec::new();
        select_neighbors::<true>(
            ck_f,
            pf,
            u_div,
            v_div,
            tm_end0 as i32,
            step0_len / 2,
            4,
            42,
            0,
            &[],
            None,
            |_| 0,
            &mut elig,
            &mut tie_scored,
            &mut out_fwd,
        );
        assert_eq!(out_fwd, vec![15]);

        // (b) Check deduplication between fwd and bwd: when both haps 14 and 15 match across
        // step 1 cleanly and fwd picks [14] (quota=1), bwd with skip=[14] must pick 15 rather than 14.
        let mut out_bwd = Vec::new();
        let ck_b1 = &pbwt.bwd_ckpts[1];
        let mut pb = 0usize;
        for tm in (pbwt.step_m_start[1]..n_markers).rev() {
            pb = pbwt.bwd_index.advance(tm, targ0[tm], pb);
        }
        let u_b = pbwt.exact_bwd_match_end(pbwt.step_m_start[1], &targ0, &tb, &tmm, ck_b1.a[pb - 1]);
        let v_b = if pb < n_ref_haps {
            pbwt.exact_bwd_match_end(pbwt.step_m_start[1], &targ0, &tb, &tmm, ck_b1.a[pb])
        } else {
            i32::MIN
        };
        select_neighbors::<false>(
            ck_b1,
            pb,
            u_b,
            v_b,
            pbwt.step_m_start[1] as i32,
            1,
            1,
            42,
            1,
            &[15],
            None,
            |_| 0,
            &mut elig,
            &mut tie_scored,
            &mut out_bwd,
        );
        assert_eq!(out_bwd, vec![14]);

        // (c) Verify bidirectional tie-breaking selects candidates with longer opposite-direction match.
        let mut tied_out = Vec::new();
        let ck_tie = PbwtCheckpoint {
            a: vec![10, 11, 12, 13, 14, 15].into_boxed_slice(),
            d: vec![0, 0, 0, 0, 0, 0].into_boxed_slice(),
        };
        select_neighbors::<true>(
            &ck_tie,
            3,
            0,
            0,
            10,
            1,
            2,
            42,
            0,
            &[],
            None,
            |h| match h {
                10 => 25,
                14 => 40,
                _ => 2,
            },
            &mut elig,
            &mut tie_scored,
            &mut tied_out,
        );
        assert_eq!(tied_out, vec![14, 10]);

        // (d) Density-aware step floor matches standard spacing on dense regions and enforces bounded floor on sparse steps.
        let dense_pos: Vec<f64> = (0..40).map(|i| i as f64 * 0.01).collect();
        let dense_starts = compute_step_cluster_starts(&dense_pos, 0.1, 8);
        assert_eq!(dense_starts, compute_step_cluster_starts(&dense_pos, 0.1, 0));

        let sparse_pos: Vec<f64> = (0..30).map(|i| i as f64 * 0.04).collect();
        let sparse_starts = compute_step_cluster_starts(&sparse_pos, 0.1, 8);
        // First step min_first=4 -> idx 4 (0.16 cM), then +8 -> idx 12 (0.48 cM), +8 -> idx 20, +8 -> idx 28.
        assert_eq!(sparse_starts, vec![0, 4, 12, 20, 28]);

        let ultra_sparse: Vec<f64> = (0..10).map(|i| i as f64 * 0.25).collect();
        let ultra_starts = compute_step_cluster_starts(&ultra_sparse, 0.1, 8);
        // Bounded by <= pos[start] + 0.5 cM -> advances to first cluster > +0.5 cM (+3 indices = 0.75 cM).
        assert_eq!(ultra_starts, vec![0, 3, 6, 9]);
    }

    #[test]
    fn transpose_64x64_matches_naive() {
        let mut rng = fastrand::Rng::with_seed(2026);
        let mut mat = [0u64; 64];
        for row in &mut mat {
            let lo = rng.u32(..) as u64;
            let hi = rng.u32(..) as u64;
            *row = lo | (hi << 32);
        }
        let orig = mat;
        transpose_64x64_bits(&mut mat);
        for (r, &row) in mat.iter().enumerate() {
            for (c, &orig_row) in orig.iter().enumerate() {
                assert_eq!((row >> c) & 1, (orig_row >> r) & 1);
            }
        }
    }

    fn build_fixture(
        n_markers: usize,
        n_ref_haps: usize,
        n_targ_samples: usize,
        multiallelic: bool,
    ) -> (Config, Window, HaplotypeMatrix) {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let mut markers = MarkerTable::new();
        let mut n_als = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let alts: &[&str] = if multiallelic && m % 13 == 4 {
                n_als.push(3usize);
                &["G", "T"]
            } else if multiallelic && m % 29 == 7 {
                n_als.push(4usize);
                &["G", "T", "C"]
            } else {
                n_als.push(2usize);
                &["G"]
            };
            markers
                .push(chr, ((m + 1) * 1_500) as u32, -1, &format!("m{m}"), "A", alts, None)
                .unwrap();
        }
        let markers = Arc::new(markers);
        let mut rng = fastrand::Rng::with_seed(31415 + (n_markers as u64) + u64::from(multiallelic));
        let mut records = Vec::with_capacity(n_markers);
        for (m, &na) in n_als.iter().enumerate() {
            let col: Vec<u8> = (0..n_ref_haps).map(|_| rng.usize(0..na) as u8).collect();
            let _ = m;
            records.push(RefRecord::dense_from_alleles(na as u16, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_haps / 2).map(|i| format!("R{i}")).collect())
                .unwrap(),
        );
        let ref_gt = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        let n_targ_haps = n_targ_samples * 2;
        let targ_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect())
                .unwrap(),
        );
        let mut flat_targ = Vec::with_capacity(n_markers * n_targ_haps);
        for (m, &na) in n_als.iter().enumerate() {
            for h in 0..n_targ_haps {
                let mut val = rng.usize(0..na) as u8;
                // Copy chunks from matching ref haps so PBWT has non-trivial long matches + ties.
                if (m / 30 + h) % 3 != 0 {
                    let donor = h % n_ref_haps;
                    val = ref_gt.allele(m, donor);
                }
                flat_targ.push(val);
            }
        }
        let phased_targ =
            HaplotypeMatrix::from_phased_alleles(markers, targ_samples, &flat_targ).unwrap();
        let in_targ = vec![true; n_markers];
        let indices = MarkerIndices::new(&in_targ, n_markers, 0).unwrap();
        let window = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            true,
            indices,
            None,
            None,
            Some(ref_gt),
        )
        .unwrap();
        let cfg = Config {
            imp_ibs_mode: ImpIbsMode::Pbwt,
            imp_states: 24,
            imp_segment: 6.0,
            imp_step: 0.05,
            seed: 12345,
            ..Default::default()
        };
        (cfg, window, phased_targ)
    }

    #[test]
    fn batched_pbwt_matches_single_hap_bit_for_bit() {
        for &multiallelic in &[false, true] {
            let (cfg, window, targ) = build_fixture(210, 64, 66, multiallelic);
            let imp_data = ImpData::new(&cfg, &window, &targ).unwrap();
            let ibs = ImpIbs::new(&imp_data);
            let pbwt = ibs.pbwt_ref().unwrap();
            assert_eq!(pbwt.targ_is_1bit_per_marker(), !multiallelic);

            let n_targ_haps = imp_data.n_targ_haps();
            let n_clusters = imp_data.n_clusters();
            let mut single_states = Vec::with_capacity(n_targ_haps);
            for h in 0..n_targ_haps {
                let mut st = ImpStates::new(cfg.imp_states);
                let mut bits = Vec::new();
                let ns = st.ibs_states_bits_range(&imp_data, &ibs, h, 0..n_clusters, &mut bits);
                single_states.push((st, ns, bits));
            }

            let mut batch_scratch = PbwtBatchScratch::default();
            for &batch_size in &[1usize, 7, 64, 128, 131] {
                for start in (0..n_targ_haps).step_by(batch_size) {
                    let end = (start + batch_size).min(n_targ_haps);
                    pbwt.run_batch(&imp_data, start..end, &mut batch_scratch);
                    assert!(batch_scratch.has_picked());
                    for lh in 0..(end - start) {
                        let h = start + lh;
                        let mut bst = ImpStates::new(cfg.imp_states);
                        let mut b_bits = Vec::new();
                        let b_ns = bst.ibs_states_bits_range_with_pbwt(
                            &imp_data,
                            &ibs,
                            h,
                            0..n_clusters,
                            &mut b_bits,
                            None,
                            Some(batch_scratch.picked_for(lh)),
                            Some(batch_scratch.targ_view(pbwt, lh)),
                        );
                        let (ref sst, sns, ref s_bits) = single_states[h];
                        assert_eq!(b_ns, sns, "multiallelic={multiallelic} bs={batch_size} h={h}");
                        assert_eq!(
                            b_bits, *s_bits,
                            "bits mismatch multiallelic={multiallelic} bs={batch_size} h={h}"
                        );
                        assert_eq!(bst.comp_hap_hap[..b_ns], sst.comp_hap_hap[..sns]);
                        assert_eq!(bst.comp_hap_end[..b_ns], sst.comp_hap_end[..sns]);
                    }
                }
            }
        }
    }

    #[test]
    fn fast_match_bits_and_err_weights_match_scalar_bit_for_bit() {
        for &n_markers in &[5usize, 6, 7, 63, 64, 65, 128, 195] {
            for &multiallelic in &[false, true] {
                let mut cfg = Config {
                    imp_ibs_mode: ImpIbsMode::Pbwt,
                    imp_states: 80,
                    imp_segment: 6.0,
                    imp_step: 0.05,
                    cluster: 0.0,
                    seed: 12345,
                    ..Default::default()
                };
                if n_markers <= 20 {
                    cfg.imp_states = 70;
                }
                let (base_cfg, window, targ) = build_fixture(n_markers, 100, 4, multiallelic);
                let _ = base_cfg;
                let imp_data = ImpData::new(&cfg, &window, &targ).unwrap();
                assert!(imp_data.is_single_marker_clusters());
                let ibs = ImpIbs::new(&imp_data);
                let pbwt = ibs.pbwt_ref().unwrap();

                let mut ranges = Vec::with_capacity(4);
                ranges.push(0..n_markers);
                if n_markers >= 70 {
                    ranges.push(3..n_markers - 2);
                    ranges.push(64..n_markers.min(128));
                }
                if n_markers >= 140 {
                    ranges.push(61..131);
                }

                let mut batch_scratch = PbwtBatchScratch::default();
                pbwt.run_batch(&imp_data, 0..imp_data.n_targ_haps(), &mut batch_scratch);
                for lh in 0..imp_data.n_targ_haps() {
                    let tv = batch_scratch.targ_view(pbwt, lh);
                    let (tb, tmm, ta) = (tv.targ_bits, tv.targ_multi_mask, tv.targ_alleles);
                    for rng in &ranges {
                        let mut st_slow = ImpStates::new(cfg.imp_states);
                        let mut bits_slow = Vec::new();
                        let ns_slow =
                            st_slow.ibs_states_bits_range(&imp_data, &ibs, lh, rng.clone(), &mut bits_slow);

                        let mut st_fast = ImpStates::new(cfg.imp_states);
                        let mut bits_fast = Vec::new();
                        let ns_fast = st_fast.ibs_states_bits_range_with_pbwt(
                            &imp_data,
                            &ibs,
                            lh,
                            rng.clone(),
                            &mut bits_fast,
                            None,
                            Some(batch_scratch.picked_for(lh)),
                            Some(tv),
                        );
                        assert_eq!(ns_fast, ns_slow);
                        assert_eq!(
                            bits_fast, bits_slow,
                            "match bits mismatch n_markers={n_markers} ma={multiallelic} rng={rng:?} lh={lh}"
                        );
                    }

                    // Verify scan_err_and_weights_fast matches scalar full-window mismatch + auto_err counts.
                    let mut st = ImpStates::new(cfg.imp_states);
                    let mut full_bits = Vec::new();
                    let ns = st.ibs_states_bits_range(&imp_data, &ibs, lh, 0..n_markers, &mut full_bits);
                    let (err_ref, flanked_ref, iso_ref) =
                        crate::imp::imp_ls_baum::estimate_hap_err_with_counts(
                            &full_bits,
                            n_markers,
                            ns,
                            0.0001,
                        );
                    let mut mm_fast = Vec::new();
                    let mut af = Vec::new();
                    let mut afm = Vec::new();
                    let (flanked_fast, iso_fast) = pbwt.scan_err_and_weights_fast(
                        &st,
                        ns,
                        true,
                        3,
                        tb,
                        tmm,
                        ta,
                        &mut mm_fast,
                        &mut af,
                        &mut afm,
                    );
                    assert_eq!(flanked_fast, flanked_ref, "n_markers={n_markers} ma={multiallelic}");
                    assert_eq!(iso_fast, iso_ref, "n_markers={n_markers} ma={multiallelic}");
                    let _ = err_ref;

                    let n_words_s = ns.div_ceil(64);
                    for j in 0..ns {
                        let mut expected_mm = 0u32;
                        for m in 0..n_markers {
                            if ((full_bits[m * n_words_s + (j >> 6)] >> (j & 63)) & 1) == 0 {
                                expected_mm += 1;
                            }
                        }
                        assert_eq!(mm_fast[j], expected_mm, "mm mismatch j={j}");
                    }
                }
            }
        }
    }
}
