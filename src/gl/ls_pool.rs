#![allow(
    clippy::collapsible_if,
    clippy::field_reassign_with_default,
    clippy::manual_checked_ops,
    clippy::manual_div_ceil,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_sort_by
)]
//! Bit-packed haplotype pools, bidirectional PBWT donor selection, and fast
//! PBWT-assisted GL haplotype initialization for continuous-GL Li & Stephens
//! phasing and calling (`src/gl/ls_gl.rs`).

use crate::core::{BeagleRng, MarkerTable, Pedigree, RefPanel};
use crate::gl::consensus::HapPair;
use crate::gl::gl_view::GlView;
use crate::phase::pbwt::PbwtDivUpdater;
use crate::phase::phase_states::{CompHapSegment, update_comp_heap_head};
use rayon::prelude::*;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::ops::Range;

const TIE_SCORE_CAP: usize = 64;
const MIN_INFO_MARKERS: usize = 32;
const INFO_MAF_FRAC: f64 = 0.01;
const MAX_PBWT_STEPS: usize = 64;
const MAX_PBWT_STEPS_LARGE_PANEL: usize = 64;
const LARGE_PANEL_HAPS: usize = 16_384;
const MIN_PBWT_STEPS: usize = 4;
const INFO_MARKERS_PER_STEP: usize = 128;
const NON_REF_GL00_THRESH: f32 = 0.10; // PL(0,0) >= 10 (10^-1 = 0.10)
const RARE_STRONG_GL_REF_MAX: f32 = 0.0105; // PL(ref,ref) >= 20 (~10^-2 = 0.01)
const CONF_GQ10_RATIO: f32 = 0.1; // PL_2nd - PL_1st >= 10 (10^-1 = 0.10)
const INIT_PHASE_VOTE_SCAN: usize = 4;
const INIT_PRIOR_NEIGHBOR_SCAN: usize = 16;
const INIT_PBWT_PRIOR_WEIGHT: f64 = 0.85;
const INIT_HWE_EM_ITERS: usize = 6;
const MAX_RARE_CARRIERS_PER_SITE: usize = 2;
const MOSAIC_INFO_PER_STEP: usize = 100;
const MOSAIC_STEP_CM: f32 = 0.25;
const MIN_MOSAIC_STEPS: usize = 4;
const MAX_MOSAIC_STEPS: usize = 256;
const TOP_STEP_NEIGHBORS: usize = 4;
const MOSAIC_FULL_POOL_MAX: usize = 96;

const GAPPED_EXT_MIN_INFO: i32 = 8;
const GAPPED_MISMATCH_PENALTY: i32 = 4;

/// Policy controlling PBWT neighbor span scoring and target-vs-reference weighting.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PbwtSpanPolicy {
    pub targ_mult: f32,
    pub max_plateaus: usize,
}

impl PbwtSpanPolicy {
    pub(crate) const fn default_exact() -> Self {
        Self {
            targ_mult: 1.0,
            max_plateaus: 2,
        }
    }

    pub(crate) fn from_targ_weight(targ_info_weight: f32) -> Self {
        Self {
            targ_mult: targ_info_weight.clamp(0.0, 1.0),
            max_plateaus: 2,
        }
    }

    pub(crate) fn for_cohort(has_ref_and_targ: bool, f_obs: f32) -> Self {
        let f = f_obs.clamp(0.10, 1.0);
        let targ_mult = if has_ref_and_targ { f } else { 1.0 };
        let max_plateaus = if has_ref_and_targ || f >= 0.5 { 2 } else { 1 };
        Self {
            targ_mult,
            max_plateaus,
        }
    }
}

/// Deterministic 64-bit mixing hash (SplitMix64) for tie-breaking and plateau sampling.
#[inline(always)]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn tail_mask_u64(len: usize) -> u64 {
    let rem = len & 63;
    if rem == 0 {
        !0u64
    } else {
        (1u64 << rem) - 1
    }
}

/// Marker-major bit-packed haplotype pool for biallelic sites with a compact
/// byte sidecar for multiallelic markers (`n_alleles > 2`).
#[derive(Debug, Clone)]
pub struct BitHapPool {
    n_markers: usize,
    n_haps: usize,
    /// Number of leading haplotypes originating from target samples (`0..n_targ_haps`);
    /// haplotypes `n_targ_haps..n_haps` originate from the phased reference panel.
    n_targ_haps: usize,
    words_per_marker: usize,
    /// Marker-major packed alleles `[bi_idx * words_per_marker + word]`; bit `h` is 1 iff allele == 1.
    bi_bits: Vec<u64>,
    /// Marker-major byte alleles `[multi_idx * n_haps + hap]` for markers with `n_alleles > 2`.
    multi_alleles: Vec<u8>,
    /// Maps global marker index to biallelic row index, or `-1` if non-biallelic.
    marker_to_bi: Vec<i32>,
    /// Maps global marker index to multiallelic sidecar row index, or `-1` if `n_alleles <= 2`.
    marker_to_multi: Vec<i32>,
    /// Number of alleles at each global marker.
    n_alleles: Vec<u16>,
    /// Global marker indices for all biallelic markers, in ascending order.
    bi_markers: Vec<usize>,
    /// Global marker indices for all multiallelic markers, in ascending order.
    multi_markers: Vec<usize>,
}

impl BitHapPool {
    fn init_layout(markers: &MarkerTable, n_haps: usize, n_targ_haps: usize) -> Self {
        let n_markers = markers.len();
        let words_per_marker = n_haps.div_ceil(64);
        let mut marker_to_bi = vec![-1i32; n_markers];
        let mut marker_to_multi = vec![-1i32; n_markers];
        let mut n_alleles = Vec::with_capacity(n_markers);
        let mut bi_markers = Vec::with_capacity(n_markers);
        let mut multi_markers = Vec::new();

        for m in 0..n_markers {
            let na = markers.n_alleles(m);
            n_alleles.push(na);
            if na == 2 {
                marker_to_bi[m] = bi_markers.len() as i32;
                bi_markers.push(m);
            } else if na > 2 {
                marker_to_multi[m] = multi_markers.len() as i32;
                multi_markers.push(m);
            }
        }

        let bi_bits = vec![0u64; bi_markers.len().saturating_mul(words_per_marker)];
        let multi_alleles = vec![0u8; multi_markers.len().saturating_mul(n_haps)];

        Self {
            n_markers,
            n_haps,
            n_targ_haps: n_targ_haps.min(n_haps),
            words_per_marker,
            bi_bits,
            multi_alleles,
            marker_to_bi,
            marker_to_multi,
            n_alleles,
            bi_markers,
            multi_markers,
        }
    }

    /// Constructs a `BitHapPool` directly from a phased [`RefPanel`].
    pub fn from_ref_panel(panel: &RefPanel) -> Self {
        let n_haps = panel.n_haps();
        let mut pool = Self::init_layout(panel.markers(), n_haps, 0);
        let words_per_marker = pool.words_per_marker;
        let marker_to_bi = &pool.marker_to_bi;
        let marker_to_multi = &pool.marker_to_multi;
        let n_markers = pool.n_markers;

        if n_markers == 0 || n_haps == 0 {
            return pool;
        }

        if words_per_marker > 0 && !pool.bi_markers.is_empty() {
            pool.bi_bits
                .par_chunks_mut(words_per_marker)
                .zip(pool.bi_markers.par_iter())
                .for_each_init(
                    || vec![0u8; n_haps],
                    |buf, (dst_words, &m)| {
                        panel.fill_marker_alleles(m, buf);
                        pack_u8_to_bits(buf, dst_words);
                    },
                );
        }

        if !pool.multi_markers.is_empty() {
            pool.multi_alleles
                .par_chunks_mut(n_haps)
                .zip(pool.multi_markers.par_iter())
                .for_each(|(dst_row, &m)| {
                    debug_assert!(marker_to_bi[m] < 0 && marker_to_multi[m] >= 0);
                    panel.fill_marker_alleles(m, dst_row);
                });
        }

        pool
    }

    /// Constructs a `BitHapPool` from a cohort of phased [`HapPair`]s (`2 * pairs.len()` haplotypes).
    ///
    /// Pairs are placed at haplotypes `2 * hp.sample_index` and `2 * hp.sample_index + 1`
    /// when `hp.sample_index < pairs.len()`, matching [`crate::gl::consensus::hap_pairs_to_matrix`].
    pub fn from_hap_pairs(markers: &MarkerTable, pairs: &[HapPair]) -> Self {
        let n_samples = pairs.len();
        let n_haps = n_samples.saturating_mul(2);
        let mut pool = Self::init_layout(markers, n_haps, n_haps);
        if pool.n_markers == 0 || n_haps == 0 {
            return pool;
        }

        let mut ordered: Vec<&HapPair> = Vec::with_capacity(n_samples);
        let all_in_bounds = pairs.iter().all(|hp| hp.sample_index < n_samples);
        if all_in_bounds {
            let mut slots: Vec<Option<&HapPair>> = vec![None; n_samples];
            for hp in pairs {
                let s = hp.sample_index;
                assert!(slots[s].is_none(), "duplicate HapPair for sample_index {s}");
                slots[s] = Some(hp);
            }
            for slot in slots {
                ordered.push(slot.expect("missing HapPair sample_index in 0..pairs.len()"));
            }
        } else {
            ordered.extend(pairs.iter());
        }

        let words_per_marker = pool.words_per_marker;
        if words_per_marker > 0 && !pool.bi_markers.is_empty() {
            let pack_bi = |dst_words: &mut [u64], m: usize| {
                dst_words.fill(0);
                for (s, hp) in ordered.iter().enumerate() {
                    let h0 = s << 1;
                    let a0 = hp.alleles1[m];
                    let a1 = hp.alleles2[m];
                    if a0 != 0 {
                        dst_words[h0 >> 6] |= 1u64 << (h0 & 63);
                    }
                    let h1 = h0 | 1;
                    if a1 != 0 {
                        dst_words[h1 >> 6] |= 1u64 << (h1 & 63);
                    }
                }
            };
            if pool.bi_markers.len().saturating_mul(n_haps) >= 32_768
                && rayon::current_num_threads() > 1
            {
                pool.bi_bits
                    .par_chunks_mut(words_per_marker)
                    .zip(pool.bi_markers.par_iter())
                    .for_each(|(dst_words, &m)| pack_bi(dst_words, m));
            } else {
                for (dst_words, &m) in pool
                    .bi_bits
                    .chunks_mut(words_per_marker)
                    .zip(pool.bi_markers.iter())
                {
                    pack_bi(dst_words, m);
                }
            }
        }

        if !pool.multi_markers.is_empty() {
            pool.multi_alleles
                .par_chunks_mut(n_haps)
                .zip(pool.multi_markers.par_iter())
                .for_each(|(dst_row, &m)| {
                    for (s, hp) in ordered.iter().enumerate() {
                        let h0 = s << 1;
                        dst_row[h0] = hp.alleles1[m];
                        dst_row[h0 | 1] = hp.alleles2[m];
                    }
                });
        }

        pool
    }

    /// Constructs a combined `BitHapPool` placing target `pairs` at haplotypes
    /// `0..2 * pairs.len()` and `ref_panel` haplotypes at
    /// `2 * pairs.len()..2 * pairs.len() + ref_panel.n_haps()`.
    pub fn from_hap_pairs_and_ref(
        markers: &MarkerTable,
        pairs: &[HapPair],
        ref_panel: &RefPanel,
    ) -> Self {
        assert_eq!(
            markers.len(),
            ref_panel.n_markers(),
            "markers.len() ({}) != ref_panel.n_markers() ({})",
            markers.len(),
            ref_panel.n_markers()
        );
        let n_samples = pairs.len();
        let n_targ_haps = n_samples.saturating_mul(2);
        let n_ref_haps = ref_panel.n_haps();
        let n_haps = n_targ_haps.saturating_add(n_ref_haps);
        let mut pool = Self::init_layout(markers, n_haps, n_targ_haps);
        if pool.n_markers == 0 || n_haps == 0 {
            return pool;
        }

        let mut ordered: Vec<&HapPair> = Vec::with_capacity(n_samples);
        let all_in_bounds = pairs.iter().all(|hp| hp.sample_index < n_samples);
        if all_in_bounds {
            let mut slots: Vec<Option<&HapPair>> = vec![None; n_samples];
            for hp in pairs {
                let s = hp.sample_index;
                assert!(slots[s].is_none(), "duplicate HapPair for sample_index {s}");
                slots[s] = Some(hp);
            }
            for slot in slots {
                ordered.push(slot.expect("missing HapPair sample_index in 0..pairs.len()"));
            }
        } else {
            ordered.extend(pairs.iter());
        }

        let words_per_marker = pool.words_per_marker;
        if words_per_marker > 0 && !pool.bi_markers.is_empty() {
            let pack_bi = |dst_words: &mut [u64], m: usize, ref_buf: &mut [u8]| {
                dst_words.fill(0);
                for (s, hp) in ordered.iter().enumerate() {
                    let h0 = s << 1;
                    if hp.alleles1[m] != 0 {
                        dst_words[h0 >> 6] |= 1u64 << (h0 & 63);
                    }
                    let h1 = h0 | 1;
                    if hp.alleles2[m] != 0 {
                        dst_words[h1 >> 6] |= 1u64 << (h1 & 63);
                    }
                }
                if n_ref_haps > 0 {
                    ref_panel.fill_marker_alleles(m, ref_buf);
                    for (rh, &al) in ref_buf.iter().enumerate() {
                        if al != 0 {
                            let h = n_targ_haps + rh;
                            dst_words[h >> 6] |= 1u64 << (h & 63);
                        }
                    }
                }
            };
            if pool.bi_markers.len().saturating_mul(n_haps) >= 32_768
                && rayon::current_num_threads() > 1
            {
                pool.bi_bits
                    .par_chunks_mut(words_per_marker)
                    .zip(pool.bi_markers.par_iter())
                    .for_each_init(
                        || vec![0u8; n_ref_haps],
                        |ref_buf, (dst_words, &m)| pack_bi(dst_words, m, ref_buf),
                    );
            } else {
                let mut ref_buf = vec![0u8; n_ref_haps];
                for (dst_words, &m) in pool
                    .bi_bits
                    .chunks_mut(words_per_marker)
                    .zip(pool.bi_markers.iter())
                {
                    pack_bi(dst_words, m, &mut ref_buf);
                }
            }
        }

        if !pool.multi_markers.is_empty() {
            pool.multi_alleles
                .par_chunks_mut(n_haps)
                .zip(pool.multi_markers.par_iter())
                .for_each(|(dst_row, &m)| {
                    for (s, hp) in ordered.iter().enumerate() {
                        let h0 = s << 1;
                        dst_row[h0] = hp.alleles1[m];
                        dst_row[h0 | 1] = hp.alleles2[m];
                    }
                    if n_ref_haps > 0 {
                        ref_panel.fill_marker_alleles(m, &mut dst_row[n_targ_haps..]);
                    }
                });
        }

        pool
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.n_markers
    }

    #[inline]
    pub fn n_haps(&self) -> usize {
        self.n_haps
    }

    #[inline]
    pub fn is_ref_hap(&self, h: usize) -> bool {
        h >= self.n_targ_haps
    }

    #[inline]
    pub fn n_ref_haps(&self) -> usize {
        self.n_haps.saturating_sub(self.n_targ_haps)
    }

    #[inline]
    pub fn n_alleles(&self, m: usize) -> u16 {
        self.n_alleles[m]
    }

    #[inline]
    pub fn is_biallelic(&self, m: usize) -> bool {
        self.marker_to_bi[m] >= 0
    }

    #[inline]
    pub(crate) fn bi_row_words(&self, m: usize) -> Option<&[u64]> {
        let bi = self.marker_to_bi[m];
        if bi < 0 {
            None
        } else {
            let off = (bi as usize) * self.words_per_marker;
            Some(&self.bi_bits[off..off + self.words_per_marker])
        }
    }

    #[inline]
    pub(crate) fn multi_row(&self, m: usize) -> Option<&[u8]> {
        let mi = self.marker_to_multi[m];
        if mi < 0 {
            None
        } else {
            let off = (mi as usize) * self.n_haps;
            Some(&self.multi_alleles[off..off + self.n_haps])
        }
    }

    /// Returns the allele code for haplotype `h` at marker `m`.
    #[inline]
    pub fn allele(&self, m: usize, h: usize) -> u8 {
        debug_assert!(m < self.n_markers && h < self.n_haps);
        let bi = self.marker_to_bi[m];
        if bi >= 0 {
            let off = (bi as usize) * self.words_per_marker + (h >> 6);
            ((self.bi_bits[off] >> (h & 63)) & 1) as u8
        } else {
            let mi = self.marker_to_multi[m];
            if mi >= 0 {
                self.multi_alleles[(mi as usize) * self.n_haps + h]
            } else {
                0
            }
        }
    }

    /// Gathers alleles at marker `m` for the given `donors` slice into `out`.
    #[inline]
    pub fn fill_marker_alleles(&self, m: usize, donors: &[u32], out: &mut [u8]) {
        debug_assert!(out.len() >= donors.len());
        let dst = &mut out[..donors.len()];
        let bi = self.marker_to_bi[m];
        if bi >= 0 {
            let row = &self.bi_bits
                [(bi as usize) * self.words_per_marker..(bi as usize + 1) * self.words_per_marker];
            for (d_out, &h) in dst.iter_mut().zip(donors.iter()) {
                let hu = h as usize;
                *d_out = ((row[hu >> 6] >> (hu & 63)) & 1) as u8;
            }
        } else {
            let mi = self.marker_to_multi[m];
            if mi >= 0 {
                let row = &self.multi_alleles[(mi as usize) * self.n_haps..(mi as usize + 1) * self.n_haps];
                for (d_out, &h) in dst.iter_mut().zip(donors.iter()) {
                    *d_out = row[h as usize];
                }
            } else {
                dst.fill(0);
            }
        }
    }

    /// Packs donor match flags at marker `m` against `targ_allele` into `out_words`
    /// (`bit j == 1` iff `self.allele(m, donors[j]) == targ_allele`, trailing bits zeroed).
    #[inline]
    pub fn fill_marker_match_bits(
        &self,
        m: usize,
        donors: &[u32],
        targ_allele: u8,
        out_words: &mut [u64],
    ) {
        let k = donors.len();
        let n_words = k.div_ceil(64);
        debug_assert!(out_words.len() >= n_words);
        if k == 0 {
            return;
        }
        let words = &mut out_words[..n_words];
        let bi = self.marker_to_bi[m];
        if bi >= 0 {
            if targ_allele >= 2 {
                words.fill(0);
                return;
            }
            let row = &self.bi_bits
                [(bi as usize) * self.words_per_marker..(bi as usize + 1) * self.words_per_marker];
            let target_bit = u64::from(targ_allele);
            for (w_idx, w_out) in words.iter_mut().enumerate() {
                let base = w_idx << 6;
                let end = (base + 64).min(k);
                let mut w = 0u64;
                for (bit, &h) in donors[base..end].iter().enumerate() {
                    let hu = h as usize;
                    let al = (row[hu >> 6] >> (hu & 63)) & 1;
                    if al == target_bit {
                        w |= 1u64 << bit;
                    }
                }
                *w_out = w;
            }
            return;
        }

        let mi = self.marker_to_multi[m];
        if mi >= 0 {
            let row =
                &self.multi_alleles[(mi as usize) * self.n_haps..(mi as usize + 1) * self.n_haps];
            for (w_idx, w_out) in words.iter_mut().enumerate() {
                let base = w_idx << 6;
                let end = (base + 64).min(k);
                let mut w = 0u64;
                for (bit, &h) in donors[base..end].iter().enumerate() {
                    if row[h as usize] == targ_allele {
                        w |= 1u64 << bit;
                    }
                }
                *w_out = w;
            }
            return;
        }

        // Monomorphic marker (only allele 0 exists).
        if targ_allele == 0 {
            words.fill(!0u64);
            words[n_words - 1] &= tail_mask_u64(k);
        } else {
            words.fill(0);
        }
    }

    /// Transposes biallelic allele bits for `donors` into marker-major rows
    /// `out_words[m * n_words + w]`, where `bit j == 1` iff `self.allele(m, donors[j]) == 1`.
    /// Trailing bits `>= donors.len()` and non-biallelic rows remain `0`.
    pub fn pack_donor_bi_bits(&self, donors: &[u32], out_words: &mut Vec<u64>) {
        let k = donors.len();
        let n_words = k.div_ceil(64);
        let total = self.n_markers.saturating_mul(n_words);
        out_words.clear();
        out_words.resize(total, 0u64);
        if k == 0 || self.bi_markers.is_empty() {
            return;
        }
        let locs: Vec<(usize, u64)> = donors
            .iter()
            .map(|&h| {
                let hu = h as usize;
                (hu >> 6, 1u64 << (hu & 63))
            })
            .collect();
        let wpm = self.words_per_marker;
        for (bi_idx, &m) in self.bi_markers.iter().enumerate() {
            let src = &self.bi_bits[bi_idx * wpm..(bi_idx + 1) * wpm];
            let dst = &mut out_words[m * n_words..(m + 1) * n_words];
            for (j, &(wi, mask)) in locs.iter().enumerate() {
                if (src[wi] & mask) != 0 {
                    dst[j >> 6] |= 1u64 << (j & 63);
                }
            }
        }
    }
}

#[inline]
fn pack_u8_to_bits(alleles: &[u8], dst_words: &mut [u64]) {
    dst_words.fill(0);
    for (h, &al) in alleles.iter().enumerate() {
        if al != 0 {
            dst_words[h >> 6] |= 1u64 << (h & 63);
        }
    }
}

/// Contiguous 16-byte interleaved rank block for biallelic FM-index queries.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct BiRankWord {
    bits: u64,
    prefix_ones: u32,
    _pad: u32,
}

/// Flat forward or backward biallelic FM-index restricted to informative markers.
struct FlatBiRankIndex {
    n_haps: usize,
    stride: usize,
    words: Vec<BiRankWord>,
    total_zeros: Vec<u32>,
}

impl FlatBiRankIndex {
    fn new(n_haps: usize, n_info: usize) -> Self {
        let stride = (n_haps >> 6) + 1;
        Self {
            n_haps,
            stride,
            words: vec![BiRankWord::default(); n_info.saturating_mul(stride)],
            total_zeros: vec![0u32; n_info],
        }
    }

    fn set_layer(&mut self, idx: usize, a: &[u32], raw_words: &[u64]) {
        let n_haps = self.n_haps;
        let n_words = n_haps.div_ceil(64);
        let row = &mut self.words[idx * self.stride..(idx + 1) * self.stride];
        let mut ones = 0u32;
        for (w, slot) in row.iter_mut().enumerate().take(n_words) {
            let base = w << 6;
            let end = (base + 64).min(n_haps);
            let mut bits = 0u64;
            for (bit, &hap) in a[base..end].iter().enumerate() {
                let hu = hap as usize;
                if ((raw_words[hu >> 6] >> (hu & 63)) & 1) != 0 {
                    bits |= 1u64 << bit;
                }
            }
            *slot = BiRankWord {
                bits,
                prefix_ones: ones,
                _pad: 0,
            };
            ones += bits.count_ones();
        }
        if (n_haps & 63) == 0 {
            row[n_haps >> 6] = BiRankWord {
                bits: 0,
                prefix_ones: ones,
                _pad: 0,
            };
        }
        self.total_zeros[idx] = (n_haps as u32) - ones;
    }

    #[inline(always)]
    fn advance(&self, idx: usize, allele: u8, p: usize) -> usize {
        if self.n_haps == 0 {
            return 0;
        }
        if allele >= 2 {
            return self.n_haps;
        }
        let p = p.min(self.n_haps);
        let row = &self.words[idx * self.stride..(idx + 1) * self.stride];
        let rw = row[p >> 6];
        let r1 = (rw.prefix_ones + (rw.bits & ((1u64 << (p & 63)) - 1)).count_ones()) as usize;
        if allele == 0 {
            p - r1
        } else {
            (self.total_zeros[idx] as usize) + r1
        }
    }
}

#[derive(Debug, Clone)]
struct BiCheckpoint {
    m_info: usize,
    a: Vec<u32>,
    d: Vec<i32>,
    /// Maps haplotype -> position in `a` (populated only for ref-free cohort sweeps).
    inv_a: Vec<u32>,
}

#[derive(Debug, Clone)]
struct RareSite {
    marker: usize,
    info_pos: usize,
    rare_allele: u8,
    /// `true` when checking `PL(0,0) >= 10`; `false` when checking `PL(1,1) >= 10` (rare REF).
    check_non_ref: bool,
    carriers: Vec<u32>,
}

#[derive(Debug, Clone)]
struct InfoFeatures {
    info_markers: Vec<usize>,
    info_alleles: Vec<u8>,
    /// `u32::MAX` for biallelic markers; otherwise packed slot index in `multi_col_words`.
    col_multi_slot: Vec<u32>,
    multi_col_words: Vec<u64>,
    n_info_words: usize,
    last_info_mask: u64,
    /// Haplotype-major bit matrix `[h * n_info_words + w]` over `info_markers`.
    hap_info_bits: Vec<u64>,
    rare_sites: Vec<RareSite>,
}

impl InfoFeatures {
    #[inline]
    fn col_row_words<'a>(&'a self, pool: &'a BitHapPool, im: usize) -> &'a [u64] {
        let slot = self.col_multi_slot[im];
        if slot == u32::MAX {
            pool.bi_row_words(self.info_markers[im]).unwrap()
        } else {
            let w = pool.words_per_marker;
            let off = (slot as usize) * w;
            &self.multi_col_words[off..off + w]
        }
    }

    fn build_in_range(pool: &BitHapPool, marker_range: Range<usize>) -> Self {
        let n_haps = pool.n_haps;
        let r_start = marker_range.start.min(pool.n_markers);
        let r_end = marker_range.end.min(pool.n_markers);
        if n_haps == 0 || r_start >= r_end {
            return Self {
                info_markers: Vec::new(),
                info_alleles: Vec::new(),
                col_multi_slot: Vec::new(),
                multi_col_words: Vec::new(),
                n_info_words: 0,
                last_info_mask: !0u64,
                hap_info_bits: Vec::new(),
                rare_sites: Vec::new(),
            };
        }

        let words_per_m = pool.words_per_marker;
        let tmask = tail_mask_u64(n_haps);
        let min_mac = (INFO_MAF_FRAC * (n_haps as f64)).ceil() as usize;
        let min_mac = min_mac.max(1);
        let rare_mac_cap = min_mac.max(5);

        let bi_lo = pool.bi_markers.partition_point(|&m| m < r_start);
        let bi_hi = pool.bi_markers.partition_point(|&m| m < r_end);
        let bi_slice = &pool.bi_markers[bi_lo..bi_hi];

        let mut info_cols: Vec<(usize, u8)> = Vec::with_capacity(bi_slice.len());
        let mut fallback_cols: Vec<(usize, u8)> = Vec::new();
        let mut raw_rare: Vec<(usize, u8, bool, Vec<u32>)> = Vec::new();

        for &m in bi_slice {
            let row = pool.bi_row_words(m).unwrap();
            let mut alt_cnt = 0usize;
            for (wi, &w) in row.iter().enumerate() {
                let mw = if wi + 1 == words_per_m { w & tmask } else { w };
                alt_cnt += mw.count_ones() as usize;
            }
            let ref_cnt = n_haps - alt_cnt;
            let mac = alt_cnt.min(ref_cnt);
            if mac == 0 {
                continue;
            }
            fallback_cols.push((m, 1u8));
            if mac >= min_mac {
                info_cols.push((m, 1u8));
            }
            if alt_cnt <= rare_mac_cap {
                let mut carriers = Vec::with_capacity(alt_cnt);
                collect_bit_carriers(row, words_per_m, tmask, true, &mut carriers);
                raw_rare.push((m, 1, true, carriers));
            } else if ref_cnt <= rare_mac_cap {
                let mut carriers = Vec::with_capacity(ref_cnt);
                collect_bit_carriers(row, words_per_m, tmask, false, &mut carriers);
                raw_rare.push((m, 0, false, carriers));
            }
        }

        let multi_lo = pool.multi_markers.partition_point(|&m| m < r_start);
        let multi_hi = pool.multi_markers.partition_point(|&m| m < r_end);
        let multi_mac_cap = ((0.03 * (n_haps as f64)).ceil() as usize).max(rare_mac_cap);
        for &m in &pool.multi_markers[multi_lo..multi_hi] {
            let na = pool.n_alleles[m] as usize;
            let row = pool.multi_row(m).unwrap();
            let mut cnts = vec![0usize; na];
            for &al in row {
                let ai = al as usize;
                if ai < na {
                    cnts[ai] += 1;
                }
            }
            for (a, &cnt) in cnts.iter().enumerate() {
                if a >= 1 {
                    let amac = cnt.min(n_haps.saturating_sub(cnt));
                    if amac >= 1 {
                        fallback_cols.push((m, a as u8));
                    }
                    if amac >= min_mac {
                        info_cols.push((m, a as u8));
                    }
                }
                if cnt >= 1 && cnt <= multi_mac_cap {
                    let mut carriers = Vec::with_capacity(cnt);
                    let ab = a as u8;
                    for (h, &al) in row.iter().enumerate() {
                        if al == ab {
                            carriers.push(h as u32);
                        }
                    }
                    raw_rare.push((m, ab, a != 0, carriers));
                }
            }
        }
        if info_cols.len() < MIN_INFO_MARKERS {
            info_cols = fallback_cols;
        }
        info_cols.sort_unstable();
        raw_rare.sort_unstable_by_key(|(m, a, _, _)| (*m, *a));

        let mut info_markers = Vec::with_capacity(info_cols.len());
        let mut info_alleles = Vec::with_capacity(info_cols.len());
        let mut col_multi_slot = Vec::with_capacity(info_cols.len());
        let mut multi_col_words: Vec<u64> = Vec::new();
        for &(m, al) in &info_cols {
            info_markers.push(m);
            info_alleles.push(al);
            if pool.is_biallelic(m) {
                col_multi_slot.push(u32::MAX);
            } else {
                let slot = (multi_col_words.len() / words_per_m) as u32;
                col_multi_slot.push(slot);
                let start = multi_col_words.len();
                multi_col_words.resize(start + words_per_m, 0u64);
                let dst = &mut multi_col_words[start..start + words_per_m];
                let row = pool.multi_row(m).unwrap();
                for (h, &v) in row.iter().enumerate() {
                    if v == al {
                        dst[h >> 6] |= 1u64 << (h & 63);
                    }
                }
            }
        }

        let mut rare_sites = Vec::with_capacity(raw_rare.len());
        for (marker, rare_allele, check_non_ref, carriers) in raw_rare {
            let info_pos = info_markers.partition_point(|&im| im < marker);
            rare_sites.push(RareSite {
                marker,
                info_pos,
                rare_allele,
                check_non_ref,
                carriers,
            });
        }

        let n_info = info_markers.len();
        let n_info_words = n_info.div_ceil(64);
        let last_info_mask = tail_mask_u64(n_info);
        let mut hap_info_bits = vec![0u64; n_haps.saturating_mul(n_info_words)];
        if n_info_words > 0 {
            let info_ref = &info_markers;
            let slot_ref = &col_multi_slot;
            let multi_ref = &multi_col_words;
            hap_info_bits
                .par_chunks_mut(n_info_words)
                .enumerate()
                .for_each(|(h, dst_words)| {
                    let hw = h >> 6;
                    let hbit = 1u64 << (h & 63);
                    for (w_idx, slot) in dst_words.iter_mut().enumerate() {
                        let base = w_idx << 6;
                        let end = (base + 64).min(n_info);
                        let mut out = 0u64;
                        for (bit, im) in (base..end).enumerate() {
                            let ms = slot_ref[im];
                            let row = if ms == u32::MAX {
                                pool.bi_row_words(info_ref[im]).unwrap()
                            } else {
                                let off = (ms as usize) * words_per_m;
                                &multi_ref[off..off + words_per_m]
                            };
                            if (row[hw] & hbit) != 0 {
                                out |= 1u64 << bit;
                            }
                        }
                        *slot = out;
                    }
                });
        }

        Self {
            info_markers,
            info_alleles,
            col_multi_slot,
            multi_col_words,
            n_info_words,
            last_info_mask,
            hap_info_bits,
            rare_sites,
        }
    }

    #[inline]
    fn n_info(&self) -> usize {
        self.info_markers.len()
    }

    #[inline]
    fn step_count(&self, n_haps: usize) -> usize {
        let n_info = self.n_info();
        if n_info == 0 {
            return 0;
        }
        let max_steps = if n_haps > LARGE_PANEL_HAPS {
            MAX_PBWT_STEPS_LARGE_PANEL
        } else {
            MAX_PBWT_STEPS
        };
        (n_info / INFO_MARKERS_PER_STEP)
            .clamp(MIN_PBWT_STEPS, max_steps)
            .min(n_info)
    }

    #[inline]
    fn exact_fwd_match_start(&self, m_end: usize, q_bits: &[u64], ref_hap: u32) -> i32 {
        let h = ref_hap as usize;
        let r_bits = &self.hap_info_bits[h * self.n_info_words..(h + 1) * self.n_info_words];
        let mut w = m_end >> 6;
        let mut mask = !0u64 >> (63 - (m_end & 63));
        loop {
            let diff = (q_bits[w] ^ r_bits[w]) & mask;
            if diff != 0 {
                let top_bit = 63 - (diff.leading_zeros() as usize);
                return ((w << 6) + top_bit + 1) as i32;
            }
            if w == 0 {
                break;
            }
            w -= 1;
            mask = !0u64;
        }
        0
    }

    #[inline]
    fn exact_bwd_match_end(&self, m_start: usize, q_bits: &[u64], ref_hap: u32) -> i32 {
        let n_info = self.n_info();
        let h = ref_hap as usize;
        let r_bits = &self.hap_info_bits[h * self.n_info_words..(h + 1) * self.n_info_words];
        let start_w = m_start >> 6;
        let mut mask = !0u64 << (m_start & 63);
        for w in start_w..self.n_info_words {
            if w + 1 == self.n_info_words {
                mask &= self.last_info_mask;
            }
            let diff = (q_bits[w] ^ r_bits[w]) & mask;
            if diff != 0 {
                let bot_bit = diff.trailing_zeros() as usize;
                return ((w << 6) + bot_bit) as i32 - 1;
            }
            mask = !0u64;
        }
        (n_info as i32) - 1
    }

    #[inline]
    fn gapped1_fwd_span(&self, m_end: usize, q_bits: &[u64], ref_hap: u32) -> i32 {
        let st1 = self.exact_fwd_match_start(m_end, q_bits, ref_hap);
        let len0 = ((m_end as i32) - st1 + 1).max(0);
        if st1 >= 2 {
            let st2 = self.exact_fwd_match_start((st1 - 2) as usize, q_bits, ref_hap);
            let len1 = ((st1 - 1) - st2).max(0);
            if len1 >= GAPPED_EXT_MIN_INFO {
                return len0 + len1 - GAPPED_MISMATCH_PENALTY;
            }
        }
        len0
    }

    #[inline]
    fn gapped1_bwd_span(&self, m_start: usize, q_bits: &[u64], ref_hap: u32) -> i32 {
        let n_info = self.n_info();
        let e1 = self.exact_bwd_match_end(m_start, q_bits, ref_hap);
        let len0 = (e1 - (m_start as i32) + 1).max(0);
        let next_start = (e1 + 2) as usize;
        if e1 >= (m_start as i32) - 1 && next_start < n_info {
            let e2 = self.exact_bwd_match_end(next_start, q_bits, ref_hap);
            let len1 = (e2 - (next_start as i32) + 1).max(0);
            if len1 >= GAPPED_EXT_MIN_INFO {
                return len0 + len1 - GAPPED_MISMATCH_PENALTY;
            }
        }
        len0
    }

    #[inline]
    fn flanking_match_len(&self, info_pos: usize, q_bits: &[u64], ref_hap: u32) -> i32 {
        let n_info = self.n_info();
        if n_info == 0 {
            return 0;
        }
        let left = if info_pos > 0 {
            self.gapped1_fwd_span(info_pos - 1, q_bits, ref_hap)
        } else {
            0
        };
        let right = if info_pos < n_info {
            self.gapped1_bwd_span(info_pos, q_bits, ref_hap)
        } else {
            0
        };
        left + right
    }
}

fn collect_bit_carriers(
    row: &[u64],
    words_per_m: usize,
    tmask: u64,
    want_one: bool,
    out: &mut Vec<u32>,
) {
    for (wi, &raw) in row.iter().enumerate() {
        let valid = if wi + 1 == words_per_m { tmask } else { !0u64 };
        let mut bits = if want_one { raw } else { !raw } & valid;
        let base = wi << 6;
        while bits != 0 {
            let b = bits.trailing_zeros() as usize;
            out.push((base + b) as u32);
            bits &= bits - 1;
        }
    }
}

/// Flat bidirectional PBWT donor plan per `(target_sample, copy)`, ordered best-first
/// so callers may slice any prefix (`K_gibbs` or `K_dip`) from the same plan.
#[derive(Debug, Clone)]
pub struct PbwtDonorPlan {
    n_targ: usize,
    k_cap: usize,
    /// Length `2 * n_targ + 1`, indexed by `2 * targ_s + copy`.
    offsets: Vec<u32>,
    /// Flat donor haplotype indices into the corresponding [`BitHapPool`].
    donors: Vec<u32>,
}

impl PbwtDonorPlan {
    /// Builds a donor plan for `n_targ` target samples against `pool`.
    ///
    /// - When `!is_ref_pool`, `pool` must contain the `2 * n_targ` target haplotypes;
    ///   strict leave-self-out excludes `2 * s`, `2 * s + 1`, and any offspring `o`
    ///   with `ped.father(o) == Some(s) || ped.mother(o) == Some(s)`.
    /// - When `is_ref_pool`, `pool` is a disjoint reference panel and query alleles
    ///   are derived directly from `targ_gl` via a biallelic FM-index.
    pub fn build(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        seed: i64,
    ) -> Self {
        Self::build_range_with_weight(
            pool,
            0..pool.n_markers,
            n_targ,
            targ_gl,
            is_ref_pool,
            ped,
            k_max,
            1.0,
            seed,
        )
    }

    /// Builds a donor plan with optional target-haplotype information weighting in `targ ∪ ref`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_weight(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        targ_info_weight: f32,
        seed: i64,
    ) -> Self {
        Self::build_range_with_policy(
            pool,
            0..pool.n_markers,
            n_targ,
            targ_gl,
            is_ref_pool,
            ped,
            k_max,
            PbwtSpanPolicy::from_targ_weight(targ_info_weight),
            seed,
        )
    }

    /// Builds a donor plan using an explicit [`PbwtSpanPolicy`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_policy(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        policy: PbwtSpanPolicy,
        seed: i64,
    ) -> Self {
        Self::build_range_with_policy(
            pool,
            0..pool.n_markers,
            n_targ,
            targ_gl,
            is_ref_pool,
            ped,
            k_max,
            policy,
            seed,
        )
    }

    /// Builds a donor plan for `n_targ` target samples against `pool`, restricting
    /// PBWT informative markers and rare-carrier injection strictly to `marker_range`
    /// (clamped to `0..pool.n_markers()`). Global marker indices are preserved.
    #[allow(clippy::too_many_arguments)]
    pub fn build_range(
        pool: &BitHapPool,
        marker_range: Range<usize>,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        seed: i64,
    ) -> Self {
        Self::build_range_with_weight(
            pool,
            marker_range,
            n_targ,
            targ_gl,
            is_ref_pool,
            ped,
            k_max,
            1.0,
            seed,
        )
    }

    /// Builds a range-restricted donor plan with optional target-haplotype information weighting.
    #[allow(clippy::too_many_arguments)]
    pub fn build_range_with_weight(
        pool: &BitHapPool,
        marker_range: Range<usize>,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        targ_info_weight: f32,
        seed: i64,
    ) -> Self {
        Self::build_range_with_policy(
            pool,
            marker_range,
            n_targ,
            targ_gl,
            is_ref_pool,
            ped,
            k_max,
            PbwtSpanPolicy::from_targ_weight(targ_info_weight),
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_range_with_policy(
        pool: &BitHapPool,
        marker_range: Range<usize>,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        k_max: usize,
        policy: PbwtSpanPolicy,
        seed: i64,
    ) -> Self {
        let n_queries = n_targ.saturating_mul(2);
        if n_targ == 0 || k_max == 0 || pool.n_haps == 0 {
            return Self::empty(n_targ, k_max);
        }
        if !is_ref_pool {
            assert!(
                pool.n_haps >= n_queries,
                "combined/cohort BitHapPool haps ({}) < 2 * n_targ ({n_queries})",
                pool.n_haps
            );
        }

        let info = InfoFeatures::build_in_range(pool, marker_range);
        let n_info = info.n_info();
        let n_steps = info.step_count(pool.n_haps);

        let per_query: Vec<Vec<u32>> = if !is_ref_pool {
            let (fwd_ckpts, bwd_ckpts) = if n_steps > 0 {
                rayon::join(
                    || build_fwd_sweep(pool, &info, n_steps, true),
                    || build_bwd_sweep(pool, &info, n_steps, true),
                )
            } else {
                (Vec::new(), Vec::new())
            };

            (0..n_queries)
                .into_par_iter()
                .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                    let targ_s = q_idx >> 1;
                    let copy = q_idx & 1;
                    build_excluded(targ_s, false, ped, &mut scratch.excluded);
                    let q_bits = if info.n_info_words > 0 {
                        &info.hap_info_bits[q_idx * info.n_info_words..(q_idx + 1) * info.n_info_words]
                    } else {
                        &[]
                    };
                    select_donors_from_sweeps(
                        pool,
                        &info,
                        targ_gl,
                        targ_s,
                        copy,
                        q_bits,
                        Some(q_idx),
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &[],
                        &[],
                        k_max,
                        policy,
                        seed,
                        scratch,
                    )
                })
                .collect()
        } else {
            let (fwd_pair, bwd_pair) = if n_steps > 0 {
                rayon::join(
                    || build_fwd_index_and_ckpts(pool, &info, n_steps),
                    || build_bwd_index_and_ckpts(pool, &info, n_steps),
                )
            } else {
                (
                    (FlatBiRankIndex::new(pool.n_haps, 0), Vec::new()),
                    (FlatBiRankIndex::new(pool.n_haps, 0), Vec::new()),
                )
            };
            let (fwd_idx, fwd_ckpts) = fwd_pair;
            let (bwd_idx, bwd_ckpts) = bwd_pair;

            let q_bits_all = build_gl_query_bits(targ_gl, 0..n_targ, &info);
            (0..n_queries)
                .into_par_iter()
                .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                    let targ_s = q_idx >> 1;
                    let copy = q_idx & 1;
                    scratch.excluded.clear();
                    let q_bits = if info.n_info_words > 0 {
                        &q_bits_all[q_idx * info.n_info_words..(q_idx + 1) * info.n_info_words]
                    } else {
                        &[]
                    };
                    let mut fwd_pos = Vec::new();
                    let mut bwd_pos = Vec::new();
                    if n_steps > 0 {
                        trace_fm_positions(
                            q_bits,
                            n_info,
                            &fwd_idx,
                            &bwd_idx,
                            &fwd_ckpts,
                            &bwd_ckpts,
                            &mut fwd_pos,
                            &mut bwd_pos,
                        );
                    }
                    select_donors_from_sweeps(
                        pool,
                        &info,
                        targ_gl,
                        targ_s,
                        copy,
                        q_bits,
                        None,
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &fwd_pos,
                        &bwd_pos,
                        k_max,
                        PbwtSpanPolicy::default_exact(),
                        seed,
                        scratch,
                    )
                })
                .collect()
        };

        Self::from_per_query(n_targ, k_max, per_query)
    }

    /// Builds a donor plan for target chunk `chunk_range` (`chunk_haps` aligned with `chunk_range`)
    /// strictly against the disjoint reference pool `ref_pool`.
    pub fn build_for_ref_chunk(
        ref_pool: &BitHapPool,
        chunk_haps: &[HapPair],
        chunk_range: Range<usize>,
        targ_gl: &GlView<'_>,
        k_max: usize,
        seed: i64,
    ) -> Self {
        Self::build_for_ref_chunk_range(
            ref_pool,
            0..ref_pool.n_markers,
            chunk_haps,
            chunk_range,
            targ_gl,
            k_max,
            seed,
        )
    }

    /// Builds a donor plan for target chunk `chunk_range` (`chunk_haps` aligned with `chunk_range`)
    /// strictly against the disjoint reference pool `ref_pool`, restricting PBWT informative
    /// markers and rare-carrier injection strictly to `marker_range` (clamped to `0..ref_pool.n_markers()`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_for_ref_chunk_range(
        ref_pool: &BitHapPool,
        marker_range: Range<usize>,
        chunk_haps: &[HapPair],
        chunk_range: Range<usize>,
        targ_gl: &GlView<'_>,
        k_max: usize,
        seed: i64,
    ) -> Self {
        let n_chunk = chunk_range.len();
        assert_eq!(
            chunk_haps.len(),
            n_chunk,
            "chunk_haps.len() ({}) != chunk_range.len() ({n_chunk})",
            chunk_haps.len()
        );
        if n_chunk == 0 || k_max == 0 || ref_pool.n_haps == 0 {
            return Self::empty(n_chunk, k_max);
        }

        let info = InfoFeatures::build_in_range(ref_pool, marker_range);
        let n_info = info.n_info();
        let n_steps = info.step_count(ref_pool.n_haps);

        let (fwd_pair, bwd_pair) = if n_steps > 0 {
            rayon::join(
                || build_fwd_index_and_ckpts(ref_pool, &info, n_steps),
                || build_bwd_index_and_ckpts(ref_pool, &info, n_steps),
            )
        } else {
            (
                (FlatBiRankIndex::new(ref_pool.n_haps, 0), Vec::new()),
                (FlatBiRankIndex::new(ref_pool.n_haps, 0), Vec::new()),
            )
        };
        let (fwd_idx, fwd_ckpts) = fwd_pair;
        let (bwd_idx, bwd_ckpts) = bwd_pair;

        let n_queries = n_chunk.saturating_mul(2);
        let per_query: Vec<Vec<u32>> = (0..n_queries)
            .into_par_iter()
            .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                let local_s = q_idx >> 1;
                let copy = q_idx & 1;
                let global_s = chunk_range.start + local_s;
                let hp = &chunk_haps[local_s];
                let q_alleles = if copy == 0 {
                    &hp.alleles1
                } else {
                    &hp.alleles2
                };
                pack_query_info_bits(q_alleles, &info, &mut scratch.q_bits);
                scratch.excluded.clear();

                let mut fwd_pos = std::mem::take(&mut scratch.fwd_pos);
                let mut bwd_pos = std::mem::take(&mut scratch.bwd_pos);
                if n_steps > 0 {
                    trace_fm_positions(
                        &scratch.q_bits,
                        n_info,
                        &fwd_idx,
                        &bwd_idx,
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &mut fwd_pos,
                        &mut bwd_pos,
                    );
                }
                let q_bits = std::mem::take(&mut scratch.q_bits);
                let chosen = select_donors_from_sweeps(
                    ref_pool,
                    &info,
                    targ_gl,
                    global_s,
                    copy,
                    &q_bits,
                    None,
                    &fwd_ckpts,
                    &bwd_ckpts,
                    &fwd_pos,
                    &bwd_pos,
                    k_max,
                    PbwtSpanPolicy::default_exact(),
                    seed,
                    scratch,
                );
                scratch.q_bits = q_bits;
                scratch.fwd_pos = fwd_pos;
                scratch.bwd_pos = bwd_pos;
                chosen
            })
            .collect();

        Self::from_per_query(n_chunk, k_max, per_query)
    }

    fn empty(n_targ: usize, k_cap: usize) -> Self {
        Self {
            n_targ,
            k_cap,
            offsets: vec![0u32; n_targ.saturating_mul(2) + 1],
            donors: Vec::new(),
        }
    }

    fn from_per_query(n_targ: usize, k_cap: usize, per_query: Vec<Vec<u32>>) -> Self {
        let total: usize = per_query.iter().map(Vec::len).sum();
        let mut offsets = Vec::with_capacity(per_query.len() + 1);
        let mut donors = Vec::with_capacity(total);
        offsets.push(0);
        for list in per_query {
            donors.extend_from_slice(&list);
            offsets.push(donors.len() as u32);
        }
        Self {
            n_targ,
            k_cap,
            offsets,
            donors,
        }
    }

    #[inline]
    pub fn n_targ(&self) -> usize {
        self.n_targ
    }

    #[inline]
    pub fn k_cap(&self) -> usize {
        self.k_cap
    }

    /// Returns the best-first ordered donor haplotype indices for `(targ_s, copy)`.
    #[inline]
    pub fn donors(&self, targ_s: usize, copy: usize) -> &[u32] {
        let idx = (targ_s << 1) | (copy & 1);
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        &self.donors[s..e]
    }
}

#[derive(Default)]
struct DonorQueryScratch {
    excluded: Vec<u32>,
    q_bits: Vec<u64>,
    fwd_pos: Vec<u32>,
    bwd_pos: Vec<u32>,
    eligible: Vec<u32>,
    tie_scored: Vec<(i32, i32, u64, u32)>,
    picked: Vec<(u32, i32)>, // (hap, match_len)
    /// Candidate table keyed densely by hap index? Use generation-stamped array or vec+sort!
    cand_stamp: Vec<u32>,
    cand_gen: u32,
    cand_idx: Vec<u32>,
    cands: Vec<DonorCand>,
    rare_stamp: Vec<u32>,
    rare_gen: u32,
    rare_cands: Vec<(i32, u64, u32)>,
}

#[derive(Clone, Copy)]
struct DonorCand {
    hap: u32,
    best_step_rank: u16,
    hits: u16,
    best_span: i32,
    tie_hash: u64,
}

fn build_excluded(targ_s: usize, is_ref_pool: bool, ped: &Pedigree, out: &mut Vec<u32>) {
    out.clear();
    if is_ref_pool {
        return;
    }
    let h0 = (targ_s << 1) as u32;
    out.push(h0);
    out.push(h0 | 1);
    if targ_s < ped.n_samples() {
        for &child in ped.offspring(targ_s) {
            let ch0 = (child << 1) as u32;
            out.push(ch0);
            out.push(ch0 | 1);
        }
    }
    if out.len() > 2 {
        out.sort_unstable();
        out.dedup();
    }
}

#[inline(always)]
fn is_excluded(excluded: &[u32], h: u32) -> bool {
    if excluded.is_empty() {
        false
    } else if excluded.len() <= 8 {
        excluded.contains(&h)
    } else {
        excluded.binary_search(&h).is_ok()
    }
}

fn pack_query_info_bits(q_alleles: &[u8], info: &InfoFeatures, out: &mut Vec<u64>) {
    let n_info = info.n_info();
    let nw = n_info.div_ceil(64);
    out.clear();
    out.resize(nw, 0);
    for (w_idx, slot) in out.iter_mut().enumerate() {
        let base = w_idx << 6;
        let end = (base + 64).min(n_info);
        let mut word = 0u64;
        for (bit, im) in (base..end).enumerate() {
            if q_alleles[info.info_markers[im]] == info.info_alleles[im] {
                word |= 1u64 << bit;
            }
        }
        *slot = word;
    }
}

fn build_gl_query_bits(targ_gl: &GlView<'_>, sample_range: Range<usize>, info: &InfoFeatures) -> Vec<u64> {
    let n_s = sample_range.len();
    let nw = info.n_info_words;
    let n_info = info.n_info();
    let mut out = vec![0u64; n_s.saturating_mul(2).saturating_mul(nw)];
    if nw == 0 || n_s == 0 {
        return out;
    }
    let info_markers = &info.info_markers;
    let info_alleles = &info.info_alleles;
    out.par_chunks_mut(2 * nw)
        .enumerate()
        .for_each(|(ls, pair_buf)| {
            let s = sample_range.start + ls;
            let (b0, b1) = pair_buf.split_at_mut(nw);
            let mut prev_m = usize::MAX;
            let mut cached = (0u8, 0u8);
            for w_idx in 0..nw {
                let base = w_idx << 6;
                let end = (base + 64).min(n_info);
                let mut w0 = 0u64;
                let mut w1 = 0u64;
                for (bit, im) in (base..end).enumerate() {
                    let m = info_markers[im];
                    if m != prev_m {
                        cached = best_ordered_gl(targ_gl, m, s);
                        prev_m = m;
                    }
                    let al = info_alleles[im];
                    if cached.0 == al {
                        w0 |= 1u64 << bit;
                    }
                    if cached.1 == al {
                        w1 |= 1u64 << bit;
                    }
                }
                b0[w_idx] = w0;
                b1[w_idx] = w1;
            }
        });
    out
}

#[inline]
fn best_ordered_gl(gl: &GlView<'_>, m: usize, s: usize) -> (u8, u8) {
    let n_al = gl.n_alleles(m);
    if n_al <= 2 {
        return best_ordered_biallelic_gl(gl, m, s);
    }
    let obs1 = gl.allele1(m, s);
    let obs2 = gl.allele2(m, s);
    if obs1 >= 0 && obs2 >= 0 {
        return (obs1 as u8, obs2 as u8);
    }
    let mut best_l = f32::NEG_INFINITY;
    let mut best = (0u8, 0u8);
    for a2 in 0..n_al {
        for a1 in 0..=a2 {
            let l = gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1));
            if l > best_l {
                best_l = l;
                best = (a1 as u8, a2 as u8);
            }
        }
    }
    best
}

#[inline]
fn best_ordered_biallelic_gl(gl: &GlView<'_>, m: usize, s: usize) -> (u8, u8) {
    let obs1 = gl.allele1(m, s);
    let obs2 = gl.allele2(m, s);
    if obs1 >= 0 && obs2 >= 0 {
        return (u8::from(obs1 != 0), u8::from(obs2 != 0));
    }
    let [l00, l01, l10, l11] = gl
        .biallelic_gl_4(m, s)
        .unwrap_or_else(|| {
            [
                gl.gl(m, s, 0, 0),
                gl.gl(m, s, 0, 1),
                gl.gl(m, s, 1, 0),
                gl.gl(m, s, 1, 1),
            ]
        });
    let lhet = l01.max(l10);
    if l00 >= lhet && l00 >= l11 {
        (0, 0)
    } else if lhet >= l11 {
        (0, 1)
    } else {
        (1, 1)
    }
}

fn fwd_ckpt_markers(n_info: usize, n_steps: usize) -> Vec<usize> {
    (0..n_steps)
        .map(|s| (((s + 1) * n_info) / n_steps) - 1)
        .collect()
}

fn bwd_ckpt_markers(n_info: usize, n_steps: usize) -> Vec<usize> {
    (0..n_steps).map(|s| (s * n_info) / n_steps).collect()
}

fn build_inv_a(a: &[u32]) -> Vec<u32> {
    let mut inv = vec![0u32; a.len()];
    for (pos, &h) in a.iter().enumerate() {
        inv[h as usize] = pos as u32;
    }
    inv
}

fn unpack_bi_row_u32(row: &[u64], n_haps: usize, out: &mut [u32]) {
    for (h, slot) in out.iter_mut().enumerate().take(n_haps) {
        *slot = ((row[h >> 6] >> (h & 63)) & 1) as u32;
    }
}

fn build_fwd_sweep(
    pool: &BitHapPool,
    info: &InfoFeatures,
    n_steps: usize,
    with_inv: bool,
) -> Vec<BiCheckpoint> {
    let targets = fwd_ckpt_markers(info.n_info(), n_steps);
    build_fwd_sweep_with_targets(pool, info, &targets, with_inv)
}

fn build_fwd_sweep_with_targets(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targets: &[usize],
    with_inv: bool,
) -> Vec<BiCheckpoint> {
    let n_haps = pool.n_haps;
    let n_steps = targets.len();
    let mut pbwt = PbwtDivUpdater::new(n_haps);
    let mut a: Vec<u32> = (0..n_haps as u32).collect();
    let mut d: Vec<i32> = vec![0; n_haps + 1];
    let mut rec = vec![0u32; n_haps];
    let mut ckpts = Vec::with_capacity(n_steps);
    let mut next_s = 0usize;

    for im in 0..info.n_info() {
        let row = info.col_row_words(pool, im);
        unpack_bi_row_u32(row, n_haps, &mut rec);
        pbwt.fwd_update(&rec, 2, im as i32, &mut a, &mut d);
        if next_s < n_steps && im == targets[next_s] {
            let inv_a = if with_inv { build_inv_a(&a) } else { Vec::new() };
            ckpts.push(BiCheckpoint {
                m_info: im,
                a: a.clone(),
                d: d[..n_haps].to_vec(),
                inv_a,
            });
            next_s += 1;
        }
    }
    ckpts
}

fn build_bwd_sweep(
    pool: &BitHapPool,
    info: &InfoFeatures,
    n_steps: usize,
    with_inv: bool,
) -> Vec<BiCheckpoint> {
    let targets = bwd_ckpt_markers(info.n_info(), n_steps);
    build_bwd_sweep_with_targets(pool, info, &targets, with_inv)
}

fn build_bwd_sweep_with_targets(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targets: &[usize],
    with_inv: bool,
) -> Vec<BiCheckpoint> {
    let n_haps = pool.n_haps;
    let n_info = info.n_info();
    let n_steps = targets.len();
    let mut pbwt = PbwtDivUpdater::new(n_haps);
    let mut a: Vec<u32> = (0..n_haps as u32).collect();
    let d_init = if n_info > 0 { (n_info as i32) - 1 } else { 0 };
    let mut d: Vec<i32> = vec![d_init; n_haps + 1];
    let mut rec = vec![0u32; n_haps];
    let mut ckpts: Vec<Option<BiCheckpoint>> = vec![None; n_steps];
    let mut next_s = n_steps;

    for im in (0..info.n_info()).rev() {
        let row = info.col_row_words(pool, im);
        unpack_bi_row_u32(row, n_haps, &mut rec);
        pbwt.bwd_update(&rec, 2, im as i32, &mut a, &mut d);
        if next_s > 0 && im == targets[next_s - 1] {
            next_s -= 1;
            let inv_a = if with_inv { build_inv_a(&a) } else { Vec::new() };
            ckpts[next_s] = Some(BiCheckpoint {
                m_info: im,
                a: a.clone(),
                d: d[..n_haps].to_vec(),
                inv_a,
            });
        }
    }
    ckpts
        .into_iter()
        .map(|c| c.expect("backward checkpoint populated"))
        .collect()
}

fn build_fwd_index_and_ckpts(
    pool: &BitHapPool,
    info: &InfoFeatures,
    n_steps: usize,
) -> (FlatBiRankIndex, Vec<BiCheckpoint>) {
    let targets = fwd_ckpt_markers(info.n_info(), n_steps);
    build_fwd_index_and_ckpts_with_targets(pool, info, &targets)
}

fn build_fwd_index_and_ckpts_with_targets(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targets: &[usize],
) -> (FlatBiRankIndex, Vec<BiCheckpoint>) {
    let n_haps = pool.n_haps;
    let n_info = info.n_info();
    let n_steps = targets.len();
    let mut idx = FlatBiRankIndex::new(n_haps, n_info);
    let mut pbwt = PbwtDivUpdater::new(n_haps);
    let mut a: Vec<u32> = (0..n_haps as u32).collect();
    let mut d: Vec<i32> = vec![0; n_haps + 1];
    let mut rec = vec![0u32; n_haps];
    let mut ckpts = Vec::with_capacity(n_steps);
    let mut next_s = 0usize;

    for im in 0..info.n_info() {
        let row = info.col_row_words(pool, im);
        idx.set_layer(im, &a, row);
        unpack_bi_row_u32(row, n_haps, &mut rec);
        pbwt.fwd_update(&rec, 2, im as i32, &mut a, &mut d);
        if next_s < n_steps && im == targets[next_s] {
            ckpts.push(BiCheckpoint {
                m_info: im,
                a: a.clone(),
                d: d[..n_haps].to_vec(),
                inv_a: Vec::new(),
            });
            next_s += 1;
        }
    }
    (idx, ckpts)
}

fn build_bwd_index_and_ckpts(
    pool: &BitHapPool,
    info: &InfoFeatures,
    n_steps: usize,
) -> (FlatBiRankIndex, Vec<BiCheckpoint>) {
    let targets = bwd_ckpt_markers(info.n_info(), n_steps);
    build_bwd_index_and_ckpts_with_targets(pool, info, &targets)
}

fn build_bwd_index_and_ckpts_with_targets(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targets: &[usize],
) -> (FlatBiRankIndex, Vec<BiCheckpoint>) {
    let n_haps = pool.n_haps;
    let n_info = info.n_info();
    let n_steps = targets.len();
    let mut idx = FlatBiRankIndex::new(n_haps, n_info);
    let mut pbwt = PbwtDivUpdater::new(n_haps);
    let mut a: Vec<u32> = (0..n_haps as u32).collect();
    let d_init = if n_info > 0 { (n_info as i32) - 1 } else { 0 };
    let mut d: Vec<i32> = vec![d_init; n_haps + 1];
    let mut rec = vec![0u32; n_haps];
    let mut ckpts: Vec<Option<BiCheckpoint>> = vec![None; n_steps];
    let mut next_s = n_steps;

    for im in (0..info.n_info()).rev() {
        let row = info.col_row_words(pool, im);
        idx.set_layer(im, &a, row);
        unpack_bi_row_u32(row, n_haps, &mut rec);
        pbwt.bwd_update(&rec, 2, im as i32, &mut a, &mut d);
        if next_s > 0 && im == targets[next_s - 1] {
            next_s -= 1;
            ckpts[next_s] = Some(BiCheckpoint {
                m_info: im,
                a: a.clone(),
                d: d[..n_haps].to_vec(),
                inv_a: Vec::new(),
            });
        }
    }
    let ckpts = ckpts
        .into_iter()
        .map(|c| c.expect("backward checkpoint populated"))
        .collect();
    (idx, ckpts)
}

#[allow(clippy::too_many_arguments)]
fn trace_fm_positions(
    q_bits: &[u64],
    n_info: usize,
    fwd_idx: &FlatBiRankIndex,
    bwd_idx: &FlatBiRankIndex,
    fwd_ckpts: &[BiCheckpoint],
    bwd_ckpts: &[BiCheckpoint],
    fwd_pos: &mut Vec<u32>,
    bwd_pos: &mut Vec<u32>,
) {
    let n_steps = fwd_ckpts.len();
    fwd_pos.clear();
    fwd_pos.resize(n_steps, 0);
    bwd_pos.clear();
    bwd_pos.resize(n_steps, 0);

    let mut pf = 0usize;
    let mut s_f = 0usize;
    for im in 0..n_info {
        let al = ((q_bits[im >> 6] >> (im & 63)) & 1) as u8;
        pf = fwd_idx.advance(im, al, pf);
        if s_f < n_steps && im == fwd_ckpts[s_f].m_info {
            fwd_pos[s_f] = pf as u32;
            s_f += 1;
        }
    }

    let mut pb = 0usize;
    let mut s_b = n_steps;
    for im in (0..n_info).rev() {
        let al = ((q_bits[im >> 6] >> (im & 63)) & 1) as u8;
        pb = bwd_idx.advance(im, al, pb);
        if s_b > 0 && im == bwd_ckpts[s_b - 1].m_info {
            s_b -= 1;
            bwd_pos[s_b] = pb as u32;
        }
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

#[inline]
fn plateau_offset(
    seed: i64,
    step: usize,
    pos: usize,
    best_d: i32,
    is_bwd: bool,
    block_len: usize,
) -> usize {
    let h = splitmix64(
        (seed as u64)
            ^ ((step as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((pos as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ (((best_d as i64) as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ u64::from(is_bwd),
    );
    (h as usize) % block_len
}

/// Erdős–Rényi minimum informative-marker span above which a PBWT tie is
/// statistically distinguishable from accidental IBS (`max(16, ceil(2 log2 H))`).
#[inline]
fn erdos_renyi_ibd_min_info(n_haps: usize) -> i32 {
    ((2.0 * (n_haps.max(4) as f64).log2()).ceil() as i32).max(16)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn select_step_neighbors<const FWD: bool>(
    ckpt: &BiCheckpoint,
    u_start_idx: isize,
    v_start_idx: usize,
    u_div: i32,
    v_div: i32,
    quota: usize,
    seed: i64,
    step: usize,
    targ_s: usize,
    copy: usize,
    n_targ_haps: usize,
    policy: PbwtSpanPolicy,
    excluded: &[u32],
    score_span: impl Fn(u32, i32, i32) -> i32,
    eligible: &mut Vec<u32>,
    tie_scored: &mut Vec<(i32, i32, u64, u32)>,
    out: &mut Vec<(u32, i32)>,
) {
    out.clear();
    eligible.clear();
    let n_haps = ckpt.a.len();
    if quota == 0 || n_haps == 0 {
        return;
    }
    let scale_len = |val: i32, h: u32| -> i32 {
        if n_targ_haps > 0
            && n_targ_haps < n_haps
            && policy.targ_mult < 1.0
            && (h as usize) < n_targ_haps
        {
            ((val as f32) * policy.targ_mult).round() as i32
        } else {
            val
        }
    };
    let a = &ckpt.a;
    let d = &ckpt.d;
    let cm = ckpt.m_info as i32;
    let mut u = u_start_idx;
    let mut v = v_start_idx;
    let mut cur_u = u_div;
    let mut cur_v = v_div;
    let anchor_pos = v_start_idx;

    let max_plats = policy.max_plateaus.clamp(1, 2);
    let mut plats = [(0usize, 0usize, 0i32, 0i32); 2];
    let mut n_plats = 0usize;
    let elig_cap = quota.saturating_mul(3);

    while (u >= 0 || v < n_haps) && n_plats < max_plats && eligible.len() < elig_cap {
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

        let primary_len = if FWD {
            (cm + 1 - best_d).max(0)
        } else {
            (best_d - cm + 1).max(0)
        };

        let u_end = (u + 1) as usize;
        while u >= 0 && cur_u == best_d {
            let ui = u as usize;
            u -= 1;
            if u >= 0 {
                cur_u = combine_div::<FWD>(cur_u, d[ui]);
            }
        }
        let u_begin = (u + 1) as usize;

        let v_begin = v;
        while v < n_haps && cur_v == best_d {
            v += 1;
            if v < n_haps {
                cur_v = combine_div::<FWD>(cur_v, d[v]);
            }
        }
        let v_end = v;

        let p_start = eligible.len();
        for &h in &a[u_begin..u_end] {
            if !is_excluded(excluded, h) {
                eligible.push(h);
            }
        }
        for &h in &a[v_begin..v_end] {
            if !is_excluded(excluded, h) {
                eligible.push(h);
            }
        }
        if eligible.len() > p_start {
            plats[n_plats] = (p_start, eligible.len(), best_d, primary_len);
            n_plats += 1;
        }
    }

    if eligible.is_empty() {
        return;
    }

    if eligible.len() <= quota {
        for &(ps, pe, bd, pl) in &plats[..n_plats] {
            for &h in &eligible[ps..pe] {
                let raw = score_span(h, bd, pl);
                out.push((h, scale_len(raw, h)));
            }
        }
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        return;
    }

    let cap_cands = TIE_SCORE_CAP.max(quota);
    let q_mix = (seed as u64)
        ^ ((targ_s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((copy as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
        ^ ((step as u64) << 32);
    tie_scored.clear();
    for &(ps, pe, bd, pl) in &plats[..n_plats] {
        let blen = pe - ps;
        let rem_cap = cap_cands.saturating_sub(tie_scored.len());
        if rem_cap == 0 || blen == 0 {
            break;
        }
        let take_n = blen.min(rem_cap);
        let offset = if take_n == blen {
            0
        } else {
            plateau_offset(seed, step, anchor_pos, bd, !FWD, blen)
        };
        for k in 0..take_n {
            let h = eligible[ps + ((offset + (k * blen) / take_n) % blen)];
            let raw = score_span(h, bd, pl);
            let scaled = scale_len(raw, h);
            let tie_h = splitmix64(q_mix ^ (h as u64));
            tie_scored.push((scaled, raw, tie_h, h));
        }
    }
    let l_ibd = erdos_renyi_ibd_min_info(n_haps);
    let has_mixed_ref = n_targ_haps > 0 && n_targ_haps < n_haps;
    let cmp_tie = |x: &(i32, i32, u64, u32), y: &(i32, i32, u64, u32)| -> Ordering {
        y.0.cmp(&x.0)
            .then_with(|| {
                if has_mixed_ref && x.1.min(y.1) < l_ibd {
                    let x_ref = (x.3 as usize) >= n_targ_haps;
                    let y_ref = (y.3 as usize) >= n_targ_haps;
                    y_ref.cmp(&x_ref)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| x.2.cmp(&y.2))
            .then_with(|| x.3.cmp(&y.3))
    };
    tie_scored.sort_unstable_by(cmp_tie);
    for &(scaled, _, _, h) in tie_scored.iter().take(quota) {
        out.push((h, scaled));
    }
}

#[allow(clippy::too_many_arguments)]
fn select_donors_from_sweeps(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targ_gl: &GlView<'_>,
    targ_s: usize,
    copy: usize,
    q_bits: &[u64],
    self_hap: Option<usize>,
    fwd_ckpts: &[BiCheckpoint],
    bwd_ckpts: &[BiCheckpoint],
    fwd_pos: &[u32],
    bwd_pos: &[u32],
    k_max: usize,
    policy: PbwtSpanPolicy,
    seed: i64,
    scratch: &mut DonorQueryScratch,
) -> Vec<u32> {
    let n_haps = pool.n_haps;
    if scratch.cand_stamp.len() < n_haps {
        scratch.cand_stamp.resize(n_haps, 0);
        scratch.cand_idx.resize(n_haps, 0);
        scratch.rare_stamp.resize(n_haps, 0);
    }
    scratch.cand_gen = scratch.cand_gen.wrapping_add(1);
    if scratch.cand_gen == 0 {
        scratch.cand_stamp[..n_haps].fill(0);
        scratch.cand_gen = 1;
    }
    let cgen = scratch.cand_gen;
    scratch.cands.clear();

    let n_steps = fwd_ckpts.len();
    let n_info = info.n_info();
    let q_mix = (seed as u64)
        ^ ((targ_s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ ((copy as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));

    let record_cand = |h: u32,
                       rank: usize,
                       span: i32,
                       cand_stamp: &mut [u32],
                       cand_idx: &mut [u32],
                       cands: &mut Vec<DonorCand>| {
        let hu = h as usize;
        let r16 = rank.min(u16::MAX as usize) as u16;
        if cand_stamp[hu] != cgen {
            cand_stamp[hu] = cgen;
            cand_idx[hu] = cands.len() as u32;
            cands.push(DonorCand {
                hap: h,
                best_step_rank: r16,
                hits: 1,
                best_span: span,
                tie_hash: splitmix64(q_mix ^ (h as u64)),
            });
        } else {
            let c = &mut cands[cand_idx[hu] as usize];
            c.hits = c.hits.saturating_add(1);
            if r16 < c.best_step_rank {
                c.best_step_rank = r16;
            }
            if span > c.best_span {
                c.best_span = span;
            }
        }
    };

    if n_steps > 0 {
        let per_dir_quota = (k_max.saturating_mul(2) / n_steps).clamp(4, 16).min(k_max);
        let mut eligible = std::mem::take(&mut scratch.eligible);
        let mut tie_scored = std::mem::take(&mut scratch.tie_scored);
        let mut picked = std::mem::take(&mut scratch.picked);
        let excluded = &scratch.excluded;

        for s in 0..n_steps {
            // Forward checkpoint
            let fc = &fwd_ckpts[s];
            let (fu, fv, fu_div, fv_div) = match self_hap {
                Some(sh) => {
                    let i = fc.inv_a[sh] as usize;
                    let ud = if i > 0 { fc.d[i] } else { i32::MAX };
                    let vd = if i + 1 < n_haps { fc.d[i + 1] } else { i32::MAX };
                    ((i as isize) - 1, i + 1, ud, vd)
                }
                None => {
                    let p = fwd_pos[s] as usize;
                    let ud = if p > 0 {
                        info.exact_fwd_match_start(fc.m_info, q_bits, fc.a[p - 1])
                    } else {
                        i32::MAX
                    };
                    let vd = if p < n_haps {
                        info.exact_fwd_match_start(fc.m_info, q_bits, fc.a[p])
                    } else {
                        i32::MAX
                    };
                    ((p as isize) - 1, p, ud, vd)
                }
            };
            select_step_neighbors::<true>(
                fc,
                fu,
                fv,
                fu_div,
                fv_div,
                per_dir_quota,
                seed,
                s,
                targ_s,
                copy,
                pool.n_targ_haps,
                policy,
                excluded,
                |h, best_d, primary_len| {
                    let opp_s = fc.m_info + 1;
                    if policy.max_plateaus <= 1 {
                        let opp = if opp_s >= n_info {
                            0
                        } else {
                            (info.exact_bwd_match_end(opp_s, q_bits, h) - (opp_s as i32) + 1).max(0)
                        };
                        return primary_len + opp;
                    }
                    let prim = if best_d >= 2 {
                        let st2 = info.exact_fwd_match_start((best_d - 2) as usize, q_bits, h);
                        let ext = ((best_d - 1) - st2).max(0);
                        if ext >= GAPPED_EXT_MIN_INFO {
                            primary_len + ext - GAPPED_MISMATCH_PENALTY
                        } else {
                            primary_len
                        }
                    } else {
                        primary_len
                    };
                    let opp = if opp_s >= n_info {
                        0
                    } else {
                        info.gapped1_bwd_span(opp_s, q_bits, h)
                    };
                    prim + opp
                },
                &mut eligible,
                &mut tie_scored,
                &mut picked,
            );
            for (rank, &(h, span)) in picked.iter().enumerate() {
                record_cand(
                    h,
                    rank,
                    span,
                    &mut scratch.cand_stamp,
                    &mut scratch.cand_idx,
                    &mut scratch.cands,
                );
            }

            // Backward checkpoint
            let bc = &bwd_ckpts[s];
            let (bu, bv, bu_div, bv_div) = match self_hap {
                Some(sh) => {
                    let i = bc.inv_a[sh] as usize;
                    let ud = if i > 0 { bc.d[i] } else { i32::MIN };
                    let vd = if i + 1 < n_haps { bc.d[i + 1] } else { i32::MIN };
                    ((i as isize) - 1, i + 1, ud, vd)
                }
                None => {
                    let p = bwd_pos[s] as usize;
                    let ud = if p > 0 {
                        info.exact_bwd_match_end(bc.m_info, q_bits, bc.a[p - 1])
                    } else {
                        i32::MIN
                    };
                    let vd = if p < n_haps {
                        info.exact_bwd_match_end(bc.m_info, q_bits, bc.a[p])
                    } else {
                        i32::MIN
                    };
                    ((p as isize) - 1, p, ud, vd)
                }
            };
            select_step_neighbors::<false>(
                bc,
                bu,
                bv,
                bu_div,
                bv_div,
                per_dir_quota,
                seed,
                s,
                targ_s,
                copy,
                pool.n_targ_haps,
                policy,
                excluded,
                |h, best_d, primary_len| {
                    let prev_opp = bc.m_info.checked_sub(1);
                    if policy.max_plateaus <= 1 {
                        let opp = match prev_opp {
                            Some(p) => {
                                ((p as i32) - info.exact_fwd_match_start(p, q_bits, h) + 1).max(0)
                            }
                            None => 0,
                        };
                        return primary_len + opp;
                    }
                    let next_s = (best_d + 2) as usize;
                    let prim = if best_d >= -1 && next_s < n_info {
                        let e2 = info.exact_bwd_match_end(next_s, q_bits, h);
                        let ext = (e2 - (next_s as i32) + 1).max(0);
                        if ext >= GAPPED_EXT_MIN_INFO {
                            primary_len + ext - GAPPED_MISMATCH_PENALTY
                        } else {
                            primary_len
                        }
                    } else {
                        primary_len
                    };
                    let opp = match prev_opp {
                        Some(p) => info.gapped1_fwd_span(p, q_bits, h),
                        None => 0,
                    };
                    prim + opp
                },
                &mut eligible,
                &mut tie_scored,
                &mut picked,
            );
            for (rank, &(h, span)) in picked.iter().enumerate() {
                record_cand(
                    h,
                    rank,
                    span,
                    &mut scratch.cand_stamp,
                    &mut scratch.cand_idx,
                    &mut scratch.cands,
                );
            }
        }

        scratch.eligible = eligible;
        scratch.tie_scored = tie_scored;
        scratch.picked = picked;
    }

    // Best-step-rank-first ordering prevents an ROH half-window from crowding out
    // donors covering the opposite half in prefixes like `K_dip = 32`.
    let l_ibd = erdos_renyi_ibd_min_info(n_haps);
    let n_targ_haps = pool.n_targ_haps;
    let has_mixed_ref = n_targ_haps > 0 && n_targ_haps < n_haps;
    scratch.cands.sort_unstable_by(|a, b| {
        a.best_step_rank
            .cmp(&b.best_step_rank)
            .then_with(|| b.best_span.cmp(&a.best_span))
            .then_with(|| {
                if has_mixed_ref && a.best_span < l_ibd {
                    let a_ref = (a.hap as usize) >= n_targ_haps;
                    let b_ref = (b.hap as usize) >= n_targ_haps;
                    b_ref.cmp(&a_ref)
                } else {
                    Ordering::Equal
                }
            })
            .then_with(|| b.hits.cmp(&a.hits))
            .then_with(|| a.tie_hash.cmp(&b.tie_hash))
            .then_with(|| a.hap.cmp(&b.hap))
    });

    let mut out = Vec::with_capacity(k_max.min(n_haps));
    for c in scratch.cands.iter().take(k_max) {
        out.push(c.hap);
    }

    // Deterministic backfill if PBWT produced fewer than `k_max` unique eligible donors.
    if out.len() < k_max {
        let mut fill_cands = Vec::new();
        for h in 0..n_haps as u32 {
            if !is_excluded(&scratch.excluded, h) && scratch.cand_stamp[h as usize] != cgen {
                fill_cands.push((splitmix64(q_mix ^ (h as u64)), h));
            }
        }
        let need = k_max - out.len();
        if fill_cands.len() > need {
            fill_cands.select_nth_unstable(need - 1);
            fill_cands.truncate(need);
        }
        fill_cands.sort_unstable();
        for (_, h) in fill_cands {
            out.push(h);
        }
    }

    // Deterministic rare-carrier injection for sites where `targ_gl` shows non-ref support.
    if !info.rare_sites.is_empty() && k_max > 0 {
        inject_rare_carriers(
            pool,
            info,
            targ_gl,
            targ_s,
            q_bits,
            q_mix,
            k_max,
            scratch,
            &mut out,
        );
    }

    out
}

/// Returns `Some(true)` for strong rare-site support (`PL >= 20`),
/// `Some(false)` for weak support (`10 <= PL < 20`, requiring flanking IBD match),
/// or `None` if the site is not triggered.
#[inline]
fn rare_site_trigger_strength(
    pool: &BitHapPool,
    rs: &RareSite,
    targ_gl: &GlView<'_>,
    targ_s: usize,
) -> Option<bool> {
    let m = rs.marker;
    if pool.is_biallelic(m) {
        let gl_ref = if rs.check_non_ref {
            targ_gl.gl(m, targ_s, 0, 0)
        } else {
            targ_gl.gl(m, targ_s, 1, 1)
        };
        if gl_ref <= RARE_STRONG_GL_REF_MAX {
            Some(true)
        } else if gl_ref < NON_REF_GL00_THRESH {
            Some(false)
        } else {
            None
        }
    } else {
        let n_al = targ_gl.n_alleles(m);
        let ra = rs.rare_allele as usize;
        if ra >= n_al {
            return None;
        }
        let mut best_ra = 0.0f32;
        let mut best_without_ra = 0.0f32;
        for a2 in 0..n_al {
            for a1 in 0..=a2 {
                let g = if a1 == a2 {
                    targ_gl.gl(m, targ_s, a1, a2)
                } else {
                    targ_gl
                        .gl(m, targ_s, a1, a2)
                        .max(targ_gl.gl(m, targ_s, a2, a1))
                };
                if a1 == ra || a2 == ra {
                    if g > best_ra {
                        best_ra = g;
                    }
                } else if g > best_without_ra {
                    best_without_ra = g;
                }
            }
        }
        if best_ra <= 0.0 || best_without_ra >= NON_REF_GL00_THRESH * best_ra {
            None
        } else if best_without_ra <= RARE_STRONG_GL_REF_MAX * best_ra {
            Some(true)
        } else {
            Some(false)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn inject_rare_carriers(
    pool: &BitHapPool,
    info: &InfoFeatures,
    targ_gl: &GlView<'_>,
    targ_s: usize,
    q_bits: &[u64],
    q_mix: u64,
    k_max: usize,
    scratch: &mut DonorQueryScratch,
    out: &mut Vec<u32>,
) {
    let rare_budget = if k_max >= 16 {
        (k_max / 16).clamp(1, 8)
    } else {
        usize::from(k_max >= 4)
    };
    if rare_budget == 0 {
        return;
    }

    scratch.rare_gen = scratch.rare_gen.wrapping_add(1);
    if scratch.rare_gen == 0 {
        scratch.rare_stamp[..pool.n_haps].fill(0);
        scratch.rare_gen = 1;
    }
    let rgen = scratch.rare_gen;
    for &h in out.iter() {
        scratch.rare_stamp[h as usize] = rgen;
    }

    let weak_fl_min = (info.n_info() / 64).clamp(4, 24) as i32;
    scratch.rare_cands.clear();
    let mut site_buf = Vec::new();
    for rs in &info.rare_sites {
        let m = rs.marker;
        let Some(is_strong) = rare_site_trigger_strength(pool, rs, targ_gl, targ_s) else {
            continue;
        };

        // Track both any matching-allele donor and any flanked matching-allele donor so
        // we still avoid replacing good PBWT donors with duplicate unflanked carriers.
        let mut has_any_carrier = false;
        let mut has_flanked_carrier = false;
        for &h in out.iter() {
            if pool.allele(m, h as usize) == rs.rare_allele {
                has_any_carrier = true;
                if info.n_info_words == 0
                    || info.flanking_match_len(rs.info_pos, q_bits, h) >= weak_fl_min
                {
                    has_flanked_carrier = true;
                    break;
                }
            }
        }
        if has_flanked_carrier {
            continue;
        }

        site_buf.clear();
        for &ch in &rs.carriers {
            if !is_excluded(&scratch.excluded, ch) && scratch.rare_stamp[ch as usize] != rgen {
                let fl = info.flanking_match_len(rs.info_pos, q_bits, ch);
                let th = splitmix64(q_mix ^ ((m as u64) << 32) ^ (ch as u64));
                site_buf.push((fl, th, ch));
            }
        }
        if site_buf.is_empty() {
            continue;
        }
        site_buf.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        if (!is_strong || has_any_carrier) && site_buf[0].0 < weak_fl_min {
            continue;
        }
        for &(fl, th, ch) in site_buf.iter().take(MAX_RARE_CARRIERS_PER_SITE) {
            if has_any_carrier && fl < weak_fl_min {
                break;
            }
            scratch.rare_stamp[ch as usize] = rgen;
            scratch.rare_cands.push((fl, th, ch));
        }
    }

    if scratch.rare_cands.is_empty() {
        return;
    }

    scratch.rare_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut r_idx = 0usize;
    while out.len() < k_max && r_idx < scratch.rare_cands.len() {
        out.push(scratch.rare_cands[r_idx].2);
        r_idx += 1;
    }
    let remain = scratch.rare_cands.len() - r_idx;
    if remain > 0 {
        let replace_cnt = remain.min(rare_budget).min(out.len());
        let start = out.len() - replace_cnt;
        for (k, slot) in out[start..].iter_mut().enumerate() {
            *slot = scratch.rare_cands[r_idx + k].2;
        }
    }
}

/// Per-step bidirectional PBWT neighbor plan for Beagle-5-style composite
/// haplotype mosaic construction (`MosaicBuffer`).
#[derive(Debug, Clone)]
pub struct PbwtStepMosaicPlan {
    n_targ: usize,
    n_markers: usize,
    n_steps: usize,
    min_steps: usize,
    step_starts: Vec<usize>,
    /// Flat neighbor haplotype IDs grouped by `(local_s, copy, step)`.
    neighbor_offsets: Vec<u32>,
    neighbors: Vec<u32>,
    /// Whole-window PBWT backfill donors interleaved & deduplicated per target sample (`<= 128`).
    init_donor_offsets: Vec<u32>,
    init_donors: Vec<u32>,
    /// Per-copy whole-window PBWT backfill donors indexed by `q_idx = (local_s << 1) | copy`.
    copy_init_donor_offsets: Vec<u32>,
    copy_init_donors: Vec<u32>,
    /// Partitions `info.rare_sites` into `[step_starts[s]..step_end(s))`.
    step_rare_offsets: Vec<u32>,
    info: InfoFeatures,
    /// Query bits over `info.info_markers` when queries are disjoint from `pool`
    /// (`is_ref_pool = true` or `build_for_ref_chunk`). Empty when `!is_ref_pool`.
    query_info_bits: Vec<u64>,
}

impl PbwtStepMosaicPlan {
    fn empty(n_targ: usize, n_markers: usize) -> Self {
        Self {
            n_targ,
            n_markers,
            n_steps: 0,
            min_steps: 4,
            step_starts: Vec::new(),
            neighbor_offsets: Vec::new(),
            neighbors: Vec::new(),
            init_donor_offsets: vec![0u32; n_targ + 1],
            init_donors: Vec::new(),
            copy_init_donor_offsets: vec![0u32; n_targ.saturating_mul(2) + 1],
            copy_init_donors: Vec::new(),
            step_rare_offsets: vec![0u32],
            info: InfoFeatures {
                info_markers: Vec::new(),
                info_alleles: Vec::new(),
                col_multi_slot: Vec::new(),
                multi_col_words: Vec::new(),
                n_info_words: 0,
                last_info_mask: !0u64,
                hap_info_bits: Vec::new(),
                rare_sites: Vec::new(),
            },
            query_info_bits: Vec::new(),
        }
    }

    #[allow(clippy::type_complexity)]
    fn compute_steps(
        info: &InfoFeatures,
        gen_dist: &[f32],
    ) -> (usize, Vec<usize>, Vec<u32>, Vec<usize>, Vec<usize>, usize, usize) {
        let n_info = info.n_info();
        if n_info == 0 {
            return (0, Vec::new(), vec![0u32], Vec::new(), Vec::new(), 4, 2);
        }
        let total_cm: f32 = gen_dist
            .iter()
            .copied()
            .filter(|x| x.is_finite() && *x > 0.0)
            .sum();
        let (step_info_starts, min_steps, per_dir_quota) =
            if !gen_dist.is_empty() && total_cm >= 0.05 {
                let mut cum_cm = Vec::with_capacity(gen_dist.len());
                let mut acc = 0.0f32;
                for &gd in gen_dist {
                    if gd.is_finite() && gd > 0.0 {
                        acc += gd;
                    }
                    cum_cm.push(acc);
                }
                let by_cm = (total_cm / MOSAIC_STEP_CM).round() as usize;
                let by_info = (n_info / 192).min(64);
                let n_steps_target = by_cm
                    .max(by_info)
                    .clamp(MIN_MOSAIC_STEPS, MAX_MOSAIC_STEPS)
                    .min(n_info);
                let last_cm_idx = cum_cm.len() - 1;
                let mut starts = Vec::with_capacity(n_steps_target);
                starts.push(0usize);
                for s in 1..n_steps_target {
                    let target_cm = (s as f32 * total_cm) / (n_steps_target as f32);
                    let idx = info
                        .info_markers
                        .partition_point(|&m| cum_cm[m.min(last_cm_idx)] < target_cm);
                    let chosen = match (idx > 0, idx < n_info) {
                        (true, true) => {
                            let d_lo = (target_cm
                                - cum_cm[info.info_markers[idx - 1].min(last_cm_idx)])
                            .abs();
                            let d_hi =
                                (cum_cm[info.info_markers[idx].min(last_cm_idx)] - target_cm).abs();
                            if d_lo <= d_hi { idx - 1 } else { idx }
                        }
                        (true, false) => idx - 1,
                        (false, true) => idx,
                        (false, false) => 0,
                    };
                    if info.info_markers[chosen] > info.info_markers[*starts.last().unwrap()] {
                        starts.push(chosen);
                    }
                }
                let ns = starts.len();
                let step_cm = total_cm / (ns as f32);
                let min_st = if total_cm <= 1.25_f32 || n_info <= 320 {
                    (ns + 1).max(5)
                } else {
                    ((1.25_f32 / step_cm).ceil() as usize).max(5)
                };
                let quota = (32usize / ns.max(1)).clamp(4, 6);
                (starts, min_st, quota)
            } else {
                let ns_target = (n_info / MOSAIC_INFO_PER_STEP)
                    .clamp(MIN_MOSAIC_STEPS, MAX_MOSAIC_STEPS)
                    .min(n_info);
                let mut starts: Vec<usize> = Vec::with_capacity(ns_target);
                starts.push(0usize);
                for s in 1..ns_target {
                    let chosen = (s * n_info) / ns_target;
                    if info.info_markers[chosen] > info.info_markers[*starts.last().unwrap()] {
                        starts.push(chosen);
                    }
                }
                let ns = starts.len();
                let min_st = (ns / 3).clamp(2, 5);
                let quota = (32usize / ns.max(1)).clamp(TOP_STEP_NEIGHBORS / 2, 8);
                (starts, min_st, quota)
            };

        let n_steps = step_info_starts.len();
        let step_starts: Vec<usize> = (0..n_steps)
            .map(|s| {
                if s == 0 {
                    0
                } else {
                    info.info_markers[step_info_starts[s]]
                }
            })
            .collect();
        let fwd_targets: Vec<usize> = (0..n_steps)
            .map(|s| {
                if s + 1 < n_steps {
                    step_info_starts[s + 1] - 1
                } else {
                    n_info - 1
                }
            })
            .collect();
        let bwd_targets = step_info_starts;
        let mut step_rare_offsets = Vec::with_capacity(n_steps + 1);
        for &lo in &step_starts {
            step_rare_offsets.push(info.rare_sites.partition_point(|rs| rs.marker < lo) as u32);
        }
        step_rare_offsets.push(info.rare_sites.len() as u32);
        (
            n_steps,
            step_starts,
            step_rare_offsets,
            fwd_targets,
            bwd_targets,
            min_steps,
            per_dir_quota,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_per_query(
        n_targ: usize,
        n_markers: usize,
        n_steps: usize,
        min_steps: usize,
        step_starts: Vec<usize>,
        step_rare_offsets: Vec<u32>,
        info: InfoFeatures,
        query_info_bits: Vec<u64>,
        per_query: Vec<Vec<Vec<u32>>>,
        per_query_init: Vec<Vec<u32>>,
    ) -> Self {
        let n_queries = n_targ.saturating_mul(2);
        let mut neighbor_offsets = Vec::with_capacity(n_queries * n_steps + 1);
        let total: usize = per_query
            .iter()
            .flat_map(|steps| steps.iter())
            .map(Vec::len)
            .sum();
        let mut neighbors = Vec::with_capacity(total);
        neighbor_offsets.push(0);
        for q_steps in per_query {
            debug_assert_eq!(q_steps.len(), n_steps);
            for st in q_steps {
                neighbors.extend_from_slice(&st);
                neighbor_offsets.push(neighbors.len() as u32);
            }
        }
        debug_assert_eq!(per_query_init.len(), n_queries);
        let total_copy_init: usize = per_query_init.iter().map(Vec::len).sum();
        let mut copy_init_donor_offsets = Vec::with_capacity(n_queries + 1);
        let mut copy_init_donors = Vec::with_capacity(total_copy_init);
        copy_init_donor_offsets.push(0);
        for d in &per_query_init {
            copy_init_donors.extend_from_slice(d);
            copy_init_donor_offsets.push(copy_init_donors.len() as u32);
        }
        let mut init_donor_offsets = Vec::with_capacity(n_targ + 1);
        let mut init_donors = Vec::with_capacity(n_targ.saturating_mul(64));
        init_donor_offsets.push(0);
        for local_s in 0..n_targ {
            let d0 = &per_query_init[local_s << 1];
            let d1 = &per_query_init[(local_s << 1) | 1];
            let max_len = d0.len().max(d1.len());
            let start_len = init_donors.len();
            for i in 0..max_len {
                if let Some(&h) = d0.get(i) {
                    if !init_donors[start_len..].contains(&h) {
                        init_donors.push(h);
                    }
                }
                if let Some(&h) = d1.get(i) {
                    if !init_donors[start_len..].contains(&h) {
                        init_donors.push(h);
                    }
                }
            }
            init_donor_offsets.push(init_donors.len() as u32);
        }
        Self {
            n_targ,
            n_markers,
            n_steps,
            min_steps,
            step_starts,
            neighbor_offsets,
            neighbors,
            init_donor_offsets,
            init_donors,
            copy_init_donor_offsets,
            copy_init_donors,
            step_rare_offsets,
            info,
            query_info_bits,
        }
    }

    /// Builds a step-wise PBWT mosaic neighbor plan over `pool` (uniform informative-marker steps).
    pub fn build(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        is_ref_pool: bool,
        ped: &Pedigree,
        seed: i64,
    ) -> Self {
        Self::build_with_gen_dist(pool, n_targ, targ_gl, &[], is_ref_pool, ped, seed)
    }

    /// Builds a step-wise PBWT mosaic neighbor plan over `pool` using genetic-distance quantiles
    /// when `gen_dist` is non-empty and spans `>= 0.05 cM`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_gen_dist(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        gen_dist: &[f32],
        is_ref_pool: bool,
        ped: &Pedigree,
        seed: i64,
    ) -> Self {
        Self::build_with_gen_dist_and_weight(
            pool,
            n_targ,
            targ_gl,
            gen_dist,
            is_ref_pool,
            ped,
            1.0,
            seed,
        )
    }

    /// Builds a step-wise PBWT mosaic neighbor plan with genetic-distance quantiles and
    /// optional target-haplotype information weighting in `targ ∪ ref`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_gen_dist_and_weight(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        gen_dist: &[f32],
        is_ref_pool: bool,
        ped: &Pedigree,
        targ_info_weight: f32,
        seed: i64,
    ) -> Self {
        Self::build_with_gen_dist_and_policy(
            pool,
            n_targ,
            targ_gl,
            gen_dist,
            is_ref_pool,
            ped,
            PbwtSpanPolicy::from_targ_weight(targ_info_weight),
            seed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_gen_dist_and_policy(
        pool: &BitHapPool,
        n_targ: usize,
        targ_gl: &GlView<'_>,
        gen_dist: &[f32],
        is_ref_pool: bool,
        ped: &Pedigree,
        policy: PbwtSpanPolicy,
        seed: i64,
    ) -> Self {
        if n_targ == 0 || pool.n_haps == 0 || pool.n_markers == 0 {
            return Self::empty(n_targ, pool.n_markers);
        }
        if !is_ref_pool {
            let n_queries = n_targ.saturating_mul(2);
            assert!(
                pool.n_haps >= n_queries,
                "combined/cohort BitHapPool haps ({}) < 2 * n_targ ({n_queries})",
                pool.n_haps
            );
        }

        let info = InfoFeatures::build_in_range(pool, 0..pool.n_markers);
        let n_info = info.n_info();
        let (n_steps, step_starts, step_rare_offsets, fwd_targets, bwd_targets, min_steps, per_dir_quota) =
            Self::compute_steps(&info, gen_dist);
        if n_steps == 0 {
            return Self::empty(n_targ, pool.n_markers);
        }

        let n_queries = n_targ.saturating_mul(2);
        let tie_n_targ_haps = if is_ref_pool { 0 } else { pool.n_targ_haps };
        let (query_info_bits, per_query, per_query_init) = if !is_ref_pool {
            let (fwd_ckpts, bwd_ckpts) = rayon::join(
                || build_fwd_sweep_with_targets(pool, &info, &fwd_targets, true),
                || build_bwd_sweep_with_targets(pool, &info, &bwd_targets, true),
            );
            let pairs: Vec<(Vec<Vec<u32>>, Vec<u32>)> = (0..n_queries)
                .into_par_iter()
                .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                    let targ_s = q_idx >> 1;
                    let copy = q_idx & 1;
                    build_excluded(targ_s, false, ped, &mut scratch.excluded);
                    let q_bits = if info.n_info_words > 0 {
                        &info.hap_info_bits
                            [q_idx * info.n_info_words..(q_idx + 1) * info.n_info_words]
                    } else {
                        &[]
                    };
                    let q_steps = collect_query_step_neighbors(
                        pool.n_haps,
                        tie_n_targ_haps,
                        policy,
                        per_dir_quota,
                        &info,
                        targ_s,
                        copy,
                        q_bits,
                        Some(q_idx),
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &[],
                        &[],
                        seed,
                        scratch,
                    );
                    let init_d = select_donors_from_sweeps(
                        pool,
                        &info,
                        targ_gl,
                        targ_s,
                        copy,
                        q_bits,
                        Some(q_idx),
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &[],
                        &[],
                        64,
                        policy,
                        seed,
                        scratch,
                    );
                    (q_steps, init_d)
                })
                .collect();
            let mut pq = Vec::with_capacity(n_queries);
            let mut pqi = Vec::with_capacity(n_queries);
            for (s, i) in pairs {
                pq.push(s);
                pqi.push(i);
            }
            (Vec::new(), pq, pqi)
        } else {
            let (fwd_pair, bwd_pair) = rayon::join(
                || build_fwd_index_and_ckpts_with_targets(pool, &info, &fwd_targets),
                || build_bwd_index_and_ckpts_with_targets(pool, &info, &bwd_targets),
            );
            let (fwd_idx, fwd_ckpts) = fwd_pair;
            let (bwd_idx, bwd_ckpts) = bwd_pair;
            let q_bits_all = build_gl_query_bits(targ_gl, 0..n_targ, &info);
            let pairs: Vec<(Vec<Vec<u32>>, Vec<u32>)> = (0..n_queries)
                .into_par_iter()
                .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                    let targ_s = q_idx >> 1;
                    let copy = q_idx & 1;
                    scratch.excluded.clear();
                    let q_bits = if info.n_info_words > 0 {
                        &q_bits_all[q_idx * info.n_info_words..(q_idx + 1) * info.n_info_words]
                    } else {
                        &[]
                    };
                    let mut fwd_pos = std::mem::take(&mut scratch.fwd_pos);
                    let mut bwd_pos = std::mem::take(&mut scratch.bwd_pos);
                    trace_fm_positions(
                        q_bits,
                        n_info,
                        &fwd_idx,
                        &bwd_idx,
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &mut fwd_pos,
                        &mut bwd_pos,
                    );
                    let q_res = collect_query_step_neighbors(
                        pool.n_haps,
                        tie_n_targ_haps,
                        PbwtSpanPolicy::default_exact(),
                        per_dir_quota,
                        &info,
                        targ_s,
                        copy,
                        q_bits,
                        None,
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &fwd_pos,
                        &bwd_pos,
                        seed,
                        scratch,
                    );
                    let init_d = select_donors_from_sweeps(
                        pool,
                        &info,
                        targ_gl,
                        targ_s,
                        copy,
                        q_bits,
                        None,
                        &fwd_ckpts,
                        &bwd_ckpts,
                        &fwd_pos,
                        &bwd_pos,
                        64,
                        PbwtSpanPolicy::default_exact(),
                        seed,
                        scratch,
                    );
                    scratch.fwd_pos = fwd_pos;
                    scratch.bwd_pos = bwd_pos;
                    (q_res, init_d)
                })
                .collect();
            let mut pq = Vec::with_capacity(n_queries);
            let mut pqi = Vec::with_capacity(n_queries);
            for (s, i) in pairs {
                pq.push(s);
                pqi.push(i);
            }
            (q_bits_all, pq, pqi)
        };

        Self::pack_per_query(
            n_targ,
            pool.n_markers,
            n_steps,
            min_steps,
            step_starts,
            step_rare_offsets,
            info,
            query_info_bits,
            per_query,
            per_query_init,
        )
    }

    /// Builds a step-wise PBWT mosaic neighbor plan for target chunk `chunk_range`
    /// (`chunk_haps` aligned with `chunk_range`) strictly against disjoint `ref_pool`.
    pub fn build_for_ref_chunk(
        ref_pool: &BitHapPool,
        chunk_haps: &[HapPair],
        chunk_range: Range<usize>,
        targ_gl: &GlView<'_>,
        seed: i64,
    ) -> Self {
        Self::build_for_ref_chunk_with_gen_dist(
            ref_pool,
            chunk_haps,
            chunk_range,
            targ_gl,
            &[],
            seed,
        )
    }

    /// Builds a genetic-distance-aware step-wise PBWT mosaic neighbor plan for target chunk
    /// `chunk_range` strictly against disjoint `ref_pool`.
    pub fn build_for_ref_chunk_with_gen_dist(
        ref_pool: &BitHapPool,
        chunk_haps: &[HapPair],
        chunk_range: Range<usize>,
        targ_gl: &GlView<'_>,
        gen_dist: &[f32],
        seed: i64,
    ) -> Self {
        let n_chunk = chunk_range.len();
        assert_eq!(
            chunk_haps.len(),
            n_chunk,
            "chunk_haps.len() ({}) != chunk_range.len() ({n_chunk})",
            chunk_haps.len()
        );
        if n_chunk == 0 || ref_pool.n_haps == 0 || ref_pool.n_markers == 0 {
            return Self::empty(n_chunk, ref_pool.n_markers);
        }

        let info = InfoFeatures::build_in_range(ref_pool, 0..ref_pool.n_markers);
        let n_info = info.n_info();
        let (n_steps, step_starts, step_rare_offsets, fwd_targets, bwd_targets, min_steps, per_dir_quota) =
            Self::compute_steps(&info, gen_dist);
        if n_steps == 0 {
            return Self::empty(n_chunk, ref_pool.n_markers);
        }

        let (fwd_pair, bwd_pair) = rayon::join(
            || build_fwd_index_and_ckpts_with_targets(ref_pool, &info, &fwd_targets),
            || build_bwd_index_and_ckpts_with_targets(ref_pool, &info, &bwd_targets),
        );
        let (fwd_idx, fwd_ckpts) = fwd_pair;
        let (bwd_idx, bwd_ckpts) = bwd_pair;

        let n_queries = n_chunk.saturating_mul(2);
        let n_info_words = info.n_info_words;
        let results: Vec<(Vec<u64>, Vec<Vec<u32>>, Vec<u32>)> = (0..n_queries)
            .into_par_iter()
            .map_init(DonorQueryScratch::default, |scratch, q_idx| {
                let local_s = q_idx >> 1;
                let copy = q_idx & 1;
                let global_s = chunk_range.start + local_s;
                let hp = &chunk_haps[local_s];
                let q_alleles = if copy == 0 {
                    &hp.alleles1
                } else {
                    &hp.alleles2
                };
                let mut q_bits = std::mem::take(&mut scratch.q_bits);
                pack_query_info_bits(q_alleles, &info, &mut q_bits);
                scratch.excluded.clear();

                let mut fwd_pos = std::mem::take(&mut scratch.fwd_pos);
                let mut bwd_pos = std::mem::take(&mut scratch.bwd_pos);
                trace_fm_positions(
                    &q_bits,
                    n_info,
                    &fwd_idx,
                    &bwd_idx,
                    &fwd_ckpts,
                    &bwd_ckpts,
                    &mut fwd_pos,
                    &mut bwd_pos,
                );
                let q_steps = collect_query_step_neighbors(
                    ref_pool.n_haps,
                    0,
                    PbwtSpanPolicy::default_exact(),
                    per_dir_quota,
                    &info,
                    global_s,
                    copy,
                    &q_bits,
                    None,
                    &fwd_ckpts,
                    &bwd_ckpts,
                    &fwd_pos,
                    &bwd_pos,
                    seed,
                    scratch,
                );
                let init_d = select_donors_from_sweeps(
                    ref_pool,
                    &info,
                    targ_gl,
                    global_s,
                    copy,
                    &q_bits,
                    None,
                    &fwd_ckpts,
                    &bwd_ckpts,
                    &fwd_pos,
                    &bwd_pos,
                    64,
                    PbwtSpanPolicy::default_exact(),
                    seed,
                    scratch,
                );
                let saved_q_bits = q_bits.clone();
                scratch.q_bits = q_bits;
                scratch.fwd_pos = fwd_pos;
                scratch.bwd_pos = bwd_pos;
                (saved_q_bits, q_steps, init_d)
            })
            .collect();

        let mut query_info_bits = Vec::with_capacity(n_queries.saturating_mul(n_info_words));
        let mut per_query = Vec::with_capacity(n_queries);
        let mut per_query_init = Vec::with_capacity(n_queries);
        for (qb, qs, id) in results {
            debug_assert_eq!(qb.len(), n_info_words);
            query_info_bits.extend_from_slice(&qb);
            per_query.push(qs);
            per_query_init.push(id);
        }

        Self::pack_per_query(
            n_chunk,
            ref_pool.n_markers,
            n_steps,
            min_steps,
            step_starts,
            step_rare_offsets,
            info,
            query_info_bits,
            per_query,
            per_query_init,
        )
    }

    #[inline]
    pub fn n_targ(&self) -> usize {
        self.n_targ
    }

    #[inline]
    pub fn n_markers(&self) -> usize {
        self.n_markers
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.n_steps
    }

    #[inline]
    pub fn min_steps(&self) -> usize {
        self.min_steps
    }

    #[inline]
    pub fn step_starts(&self) -> &[usize] {
        &self.step_starts
    }

    #[inline]
    pub fn init_donors(&self, local_s: usize) -> &[u32] {
        debug_assert!(local_s < self.n_targ);
        let s = self.init_donor_offsets[local_s] as usize;
        let e = self.init_donor_offsets[local_s + 1] as usize;
        &self.init_donors[s..e]
    }

    #[inline]
    pub fn copy_init_donors(&self, local_s: usize, copy: usize) -> &[u32] {
        debug_assert!(local_s < self.n_targ && copy < 2);
        let q_idx = (local_s << 1) | copy;
        let s = self.copy_init_donor_offsets[q_idx] as usize;
        let e = self.copy_init_donor_offsets[q_idx + 1] as usize;
        &self.copy_init_donors[s..e]
    }

    #[inline]
    pub fn step_neighbors(&self, local_s: usize, copy: usize, step: usize) -> &[u32] {
        debug_assert!(local_s < self.n_targ && copy < 2 && step < self.n_steps);
        let q_idx = (local_s << 1) | copy;
        let idx = q_idx * self.n_steps + step;
        let s = self.neighbor_offsets[idx] as usize;
        let e = self.neighbor_offsets[idx + 1] as usize;
        &self.neighbors[s..e]
    }

    #[inline]
    fn step_rare_sites(&self, step: usize) -> &[RareSite] {
        let lo = self.step_rare_offsets[step] as usize;
        let hi = self.step_rare_offsets[step + 1] as usize;
        &self.info.rare_sites[lo..hi]
    }

    #[inline]
    fn query_bits(&self, local_s: usize, copy: usize) -> &[u64] {
        let w = self.info.n_info_words;
        if w == 0 {
            return &[];
        }
        let q_idx = (local_s << 1) | copy;
        let src = if self.query_info_bits.is_empty() {
            &self.info.hap_info_bits
        } else {
            &self.query_info_bits
        };
        &src[q_idx * w..(q_idx + 1) * w]
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_query_step_neighbors(
    n_haps: usize,
    n_targ_haps: usize,
    policy: PbwtSpanPolicy,
    per_dir_quota: usize,
    info: &InfoFeatures,
    targ_s: usize,
    copy: usize,
    q_bits: &[u64],
    self_hap: Option<usize>,
    fwd_ckpts: &[BiCheckpoint],
    bwd_ckpts: &[BiCheckpoint],
    fwd_pos: &[u32],
    bwd_pos: &[u32],
    seed: i64,
    scratch: &mut DonorQueryScratch,
) -> Vec<Vec<u32>> {
    let n_steps = fwd_ckpts.len();
    let n_info = info.n_info();
    let mut eligible = std::mem::take(&mut scratch.eligible);
    let mut tie_scored = std::mem::take(&mut scratch.tie_scored);
    let mut picked = std::mem::take(&mut scratch.picked);
    let mut bwd_picked = Vec::with_capacity(per_dir_quota);
    let excluded = &scratch.excluded;
    let mut out = Vec::with_capacity(n_steps);

    for s in 0..n_steps {
        let mut step_list = Vec::with_capacity(2 * per_dir_quota);

        let fc = &fwd_ckpts[s];
        let (fu, fv, fu_div, fv_div) = match self_hap {
            Some(sh) => {
                let i = fc.inv_a[sh] as usize;
                let ud = if i > 0 { fc.d[i] } else { i32::MAX };
                let vd = if i + 1 < n_haps { fc.d[i + 1] } else { i32::MAX };
                ((i as isize) - 1, i + 1, ud, vd)
            }
            None => {
                let p = fwd_pos[s] as usize;
                let ud = if p > 0 {
                    info.exact_fwd_match_start(fc.m_info, q_bits, fc.a[p - 1])
                } else {
                    i32::MAX
                };
                let vd = if p < n_haps {
                    info.exact_fwd_match_start(fc.m_info, q_bits, fc.a[p])
                } else {
                    i32::MAX
                };
                ((p as isize) - 1, p, ud, vd)
            }
        };
        select_step_neighbors::<true>(
            fc,
            fu,
            fv,
            fu_div,
            fv_div,
            per_dir_quota,
            seed,
            s,
            targ_s,
            copy,
            n_targ_haps,
            policy,
            excluded,
            |h, best_d, primary_len| {
                let opp_s = fc.m_info + 1;
                if policy.max_plateaus <= 1 {
                    let opp = if opp_s >= n_info {
                        0
                    } else {
                        (info.exact_bwd_match_end(opp_s, q_bits, h) - (opp_s as i32) + 1).max(0)
                    };
                    return primary_len + opp;
                }
                let prim = if best_d >= 2 {
                    let st2 = info.exact_fwd_match_start((best_d - 2) as usize, q_bits, h);
                    let ext = ((best_d - 1) - st2).max(0);
                    if ext >= GAPPED_EXT_MIN_INFO {
                        primary_len + ext - GAPPED_MISMATCH_PENALTY
                    } else {
                        primary_len
                    }
                } else {
                    primary_len
                };
                let opp = if opp_s >= n_info {
                    0
                } else {
                    info.gapped1_bwd_span(opp_s, q_bits, h)
                };
                prim + opp
            },
            &mut eligible,
            &mut tie_scored,
            &mut picked,
        );

        let bc = &bwd_ckpts[s];
        let (bu, bv, bu_div, bv_div) = match self_hap {
            Some(sh) => {
                let i = bc.inv_a[sh] as usize;
                let ud = if i > 0 { bc.d[i] } else { i32::MIN };
                let vd = if i + 1 < n_haps { bc.d[i + 1] } else { i32::MIN };
                ((i as isize) - 1, i + 1, ud, vd)
            }
            None => {
                let p = bwd_pos[s] as usize;
                let ud = if p > 0 {
                    info.exact_bwd_match_end(bc.m_info, q_bits, bc.a[p - 1])
                } else {
                    i32::MIN
                };
                let vd = if p < n_haps {
                    info.exact_bwd_match_end(bc.m_info, q_bits, bc.a[p])
                } else {
                    i32::MIN
                };
                ((p as isize) - 1, p, ud, vd)
            }
        };
        select_step_neighbors::<false>(
            bc,
            bu,
            bv,
            bu_div,
            bv_div,
            per_dir_quota,
            seed,
            s,
            targ_s,
            copy,
            n_targ_haps,
            policy,
            excluded,
            |h, best_d, primary_len| {
                let prev_opp = bc.m_info.checked_sub(1);
                if policy.max_plateaus <= 1 {
                    let opp = match prev_opp {
                        Some(p) => {
                            ((p as i32) - info.exact_fwd_match_start(p, q_bits, h) + 1).max(0)
                        }
                        None => 0,
                    };
                    return primary_len + opp;
                }
                let next_s = (best_d + 2) as usize;
                let prim = if best_d >= -1 && next_s < n_info {
                    let e2 = info.exact_bwd_match_end(next_s, q_bits, h);
                    let ext = (e2 - (next_s as i32) + 1).max(0);
                    if ext >= GAPPED_EXT_MIN_INFO {
                        primary_len + ext - GAPPED_MISMATCH_PENALTY
                    } else {
                        primary_len
                    }
                } else {
                    primary_len
                };
                let opp = match prev_opp {
                    Some(p) => info.gapped1_fwd_span(p, q_bits, h),
                    None => 0,
                };
                prim + opp
            },
            &mut eligible,
            &mut tie_scored,
            &mut bwd_picked,
        );
        let max_p = picked.len().max(bwd_picked.len());
        for r in 0..max_p {
            if let Some(&(h, _)) = picked.get(r)
                && !step_list.contains(&h)
            {
                step_list.push(h);
            }
            if let Some(&(h, _)) = bwd_picked.get(r)
                && !step_list.contains(&h)
            {
                step_list.push(h);
            }
        }

        out.push(step_list);
    }

    scratch.eligible = eligible;
    scratch.tie_scored = tie_scored;
    scratch.picked = picked;
    out
}

/// Reusable per-worker composite reference haplotype mosaic builder using
/// Beagle 5's `CompHapSegment` min-heap splicing over a `PbwtStepMosaicPlan`.
pub struct MosaicBuffer {
    hap_state: Vec<(u32, u32)>,
    cur_gen: u32,
    q: BinaryHeap<Reverse<CompHapSegment>>,
    seg_buf: Vec<(usize, usize, usize, usize)>,
    alleles: Vec<u8>,
    is_ref_flags: Vec<u8>,
    seams: Vec<(u32, u128)>,
    stride: usize,
    max_states: usize,
    n_markers: usize,
    excluded: Vec<u32>,
    fill_buf: Vec<u32>,
    ref_row_buf: Vec<u8>,
}

impl MosaicBuffer {
    pub fn new(max_states: usize, n_markers: usize, n_haps: usize) -> Self {
        let stride = max_states;
        Self {
            hap_state: vec![(0u32, 0u32); n_haps],
            cur_gen: 1,
            q: BinaryHeap::with_capacity(max_states),
            seg_buf: Vec::with_capacity(max_states.saturating_mul(2)),
            alleles: vec![0u8; n_markers.saturating_mul(stride)],
            is_ref_flags: vec![0u8; n_markers.saturating_mul(stride)],
            seams: Vec::new(),
            stride,
            max_states,
            n_markers,
            excluded: Vec::new(),
            fill_buf: Vec::with_capacity(max_states),
            ref_row_buf: Vec::with_capacity(max_states),
        }
    }

    #[inline]
    pub fn marker_alleles(&self, m: usize, n_comp: usize) -> &[u8] {
        debug_assert!(m < self.n_markers && n_comp <= self.stride);
        let off = m * self.stride;
        &self.alleles[off..off + n_comp]
    }

    #[inline]
    pub fn marker_is_ref(&self, m: usize, n_comp: usize) -> &[u8] {
        debug_assert!(m < self.n_markers && n_comp <= self.stride);
        let off = m * self.stride;
        &self.is_ref_flags[off..off + n_comp]
    }

    /// Returns the bitmask of mosaic tracks (`idx < 128`) that spliced at marker `m`
    /// (`0` if `m == 0` or no track switched donors at `m`).
    #[inline]
    pub fn splice_mask_at(&self, m: usize) -> u128 {
        if m == 0 || self.seams.is_empty() {
            return 0;
        }
        let target = m as u32;
        match self.seams.binary_search_by_key(&target, |&(sm, _)| sm) {
            Ok(idx) => self.seams[idx].1,
            Err(_) => 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_sample_mosaic(
        &mut self,
        pool: &BitHapPool,
        plan: &PbwtStepMosaicPlan,
        targ_gl: &GlView<'_>,
        local_s: usize,
        global_s: usize,
        ped: &Pedigree,
        is_ref_pool: bool,
        max_states: usize,
    ) -> usize {
        let cap = max_states.min(self.max_states);
        let n_markers = pool.n_markers;
        let n_haps = pool.n_haps;
        if cap == 0 || n_haps == 0 || n_markers == 0 {
            self.seams.clear();
            return 0;
        }
        if n_markers > self.n_markers {
            self.n_markers = n_markers;
            self.alleles.resize(n_markers.saturating_mul(self.stride), 0);
            self.is_ref_flags
                .resize(n_markers.saturating_mul(self.stride), 0);
        }
        if n_haps > self.hap_state.len() {
            self.hap_state.resize(n_haps, (0u32, 0u32));
        }

        build_excluded(global_s, is_ref_pool, ped, &mut self.excluded);
        let excl_in_pool = self
            .excluded
            .iter()
            .filter(|&&h| (h as usize) < n_haps)
            .count();
        let eligible_cnt = n_haps.saturating_sub(excl_in_pool);

        if eligible_cnt <= MOSAIC_FULL_POOL_MAX || plan.n_steps == 0 {
            return self.fill_direct_eligible(pool, cap);
        }

        self.q.clear();
        self.seg_buf.clear();
        self.seams.clear();
        self.cur_gen = self.cur_gen.wrapping_add(1);
        if self.cur_gen == 0 {
            for slot in &mut self.hap_state[..n_haps] {
                slot.0 = 0;
            }
            self.cur_gen = 1;
        }

        let weak_fl_min = (plan.info.n_info() / 64).clamp(4, 24) as i32;
        let q_bits_0 = plan.query_bits(local_s, 0);
        let q_bits_1 = plan.query_bits(local_s, 1);
        let q_mix = (global_s as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);

        if plan.n_steps <= plan.min_steps {
            // Short window (e.g. <= 1.25 cM): strictly 0 seams; fill whole-window IBD donors first,
            // then inject uncovered rare carriers at the tail.
            if self.q.len() < cap {
                for &h in plan.init_donors(local_s) {
                    let hu = h as usize;
                    if hu < n_haps
                        && !is_excluded(&self.excluded, h)
                        && self.hap_state[hu].0 != self.cur_gen
                    {
                        let index = self.q.len();
                        self.q.push(Reverse(CompHapSegment {
                            hap: hu,
                            start_marker: 0,
                            last_ibs_step: 0,
                            comp_hap_index: index,
                        }));
                        self.hap_state[hu] = (self.cur_gen, 0);
                        if self.q.len() == cap {
                            break;
                        }
                    }
                }
            }
            if self.q.len() < cap {
                'fill_short: for step in 0..plan.n_steps {
                    let n0 = plan.step_neighbors(local_s, 0, step);
                    let n1 = plan.step_neighbors(local_s, 1, step);
                    let max_len = n0.len().max(n1.len());
                    for r in 0..max_len {
                        for h_opt in [n0.get(r).copied(), n1.get(r).copied()] {
                            let Some(h) = h_opt else {
                                continue;
                            };
                            let hu = h as usize;
                            if hu < n_haps
                                && !is_excluded(&self.excluded, h)
                                && self.hap_state[hu].0 != self.cur_gen
                            {
                                let index = self.q.len();
                                self.q.push(Reverse(CompHapSegment {
                                    hap: hu,
                                    start_marker: 0,
                                    last_ibs_step: step,
                                    comp_hap_index: index,
                                }));
                                self.hap_state[hu] = (self.cur_gen, step as u32);
                                if self.q.len() == cap {
                                    break 'fill_short;
                                }
                            }
                        }
                    }
                }
            }
            let rare_cap = (cap / 8).clamp(1, 6).min(cap);
            let mut rare_inject: Vec<(i32, u64, usize, usize)> = Vec::new();
            for step in 0..plan.n_steps {
                for rs in plan.step_rare_sites(step) {
                    if rare_site_trigger_strength(pool, rs, targ_gl, global_s).is_none() {
                        continue;
                    }
                    let already_covered = self.q.iter().any(|Reverse(seg)| {
                        pool.allele(rs.marker, seg.hap) == rs.rare_allele
                            && (plan.info.n_info_words == 0
                                || plan
                                    .info
                                    .flanking_match_len(rs.info_pos, q_bits_0, seg.hap as u32)
                                    .max(plan.info.flanking_match_len(
                                        rs.info_pos,
                                        q_bits_1,
                                        seg.hap as u32,
                                    ))
                                    >= weak_fl_min)
                    }) || rare_inject
                        .iter()
                        .any(|&(_, _, _, qh)| pool.allele(rs.marker, qh) == rs.rare_allele);
                    if already_covered {
                        continue;
                    }
                    let mut best: Option<(i32, u64, u32)> = None;
                    for &ch in &rs.carriers {
                        if is_excluded(&self.excluded, ch) {
                            continue;
                        }
                        let fl = if plan.info.n_info_words > 0 {
                            plan.info
                                .flanking_match_len(rs.info_pos, q_bits_0, ch)
                                .max(plan.info.flanking_match_len(rs.info_pos, q_bits_1, ch))
                        } else {
                            0
                        };
                        let th = splitmix64(q_mix ^ ((rs.marker as u64) << 32) ^ (ch as u64));
                        let better = match best {
                            None => true,
                            Some((bfl, bth, bch)) => {
                                fl > bfl || (fl == bfl && (th < bth || (th == bth && ch < bch)))
                            }
                        };
                        if better {
                            best = Some((fl, th, ch));
                        }
                    }
                    if let Some((best_fl, th, carrier)) = best
                        && best_fl >= weak_fl_min
                    {
                        let hu = carrier as usize;
                        if hu < n_haps
                            && self.hap_state[hu].0 != self.cur_gen
                            && !rare_inject.iter().any(|&(_, _, _, qh)| qh == hu)
                        {
                            rare_inject.push((best_fl, th, step, hu));
                        }
                    }
                }
            }
            if !rare_inject.is_empty() && rare_cap > 0 {
                rare_inject.sort_unstable_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.3.cmp(&b.3))
                });
                let take_cnt = rare_inject.len().min(rare_cap);
                let mut r_idx = 0usize;
                while self.q.len() < cap && r_idx < take_cnt {
                    let (_, _, step, hu) = rare_inject[r_idx];
                    if self.hap_state[hu].0 != self.cur_gen {
                        let index = self.q.len();
                        self.q.push(Reverse(CompHapSegment {
                            hap: hu,
                            start_marker: 0,
                            last_ibs_step: step,
                            comp_hap_index: index,
                        }));
                        self.hap_state[hu] = (self.cur_gen, step as u32);
                    }
                    r_idx += 1;
                }
                let remain = take_cnt - r_idx;
                if remain > 0 && !self.q.is_empty() {
                    let mut segs: Vec<CompHapSegment> =
                        self.q.drain().map(|Reverse(seg)| seg).collect();
                    segs.sort_unstable_by_key(|seg| seg.comp_hap_index);
                    let replace_cnt = remain.min(segs.len());
                    let start = segs.len() - replace_cnt;
                    for (k, seg) in segs[start..].iter_mut().enumerate() {
                        let (_, _, step, hu) = rare_inject[r_idx + k];
                        if self.hap_state[hu].0 != self.cur_gen {
                            self.hap_state[seg.hap].0 = 0;
                            seg.hap = hu;
                            seg.start_marker = 0;
                            seg.last_ibs_step = step;
                            self.hap_state[hu] = (self.cur_gen, step as u32);
                        }
                    }
                    for seg in segs {
                        self.q.push(Reverse(seg));
                    }
                }
            }
        } else {
            for step in 0..plan.n_steps {
                // Inject flanked rare carriers before general step neighbors so
                // `step_neighbors` cannot refresh every track before `min_steps` checks run.
                for rs in plan.step_rare_sites(step) {
                    if rare_site_trigger_strength(pool, rs, targ_gl, global_s).is_none() {
                        continue;
                    }
                    let mut already_covered = false;
                    for Reverse(seg) in &self.q {
                        if pool.allele(rs.marker, seg.hap) == rs.rare_allele {
                            let fl = if plan.info.n_info_words > 0 {
                                plan.info
                                    .flanking_match_len(rs.info_pos, q_bits_0, seg.hap as u32)
                                    .max(plan.info.flanking_match_len(
                                        rs.info_pos,
                                        q_bits_1,
                                        seg.hap as u32,
                                    ))
                            } else {
                                weak_fl_min
                            };
                            if fl >= weak_fl_min {
                                if self.hap_state[seg.hap].1 < step as u32 {
                                    self.hap_state[seg.hap].1 = step as u32;
                                }
                                already_covered = true;
                            }
                        }
                    }
                    if already_covered {
                        continue;
                    }
                    let mut best: Option<(i32, u64, u32)> = None;
                    for &ch in &rs.carriers {
                        if is_excluded(&self.excluded, ch) {
                            continue;
                        }
                        let fl = if plan.info.n_info_words > 0 {
                            plan.info
                                .flanking_match_len(rs.info_pos, q_bits_0, ch)
                                .max(plan.info.flanking_match_len(rs.info_pos, q_bits_1, ch))
                        } else {
                            0
                        };
                        let th = splitmix64(q_mix ^ ((rs.marker as u64) << 32) ^ (ch as u64));
                        let better = match best {
                            None => true,
                            Some((bfl, bth, bch)) => {
                                fl > bfl || (fl == bfl && (th < bth || (th == bth && ch < bch)))
                            }
                        };
                        if better {
                            best = Some((fl, th, ch));
                        }
                    }
                    if let Some((best_fl, _, carrier)) = best {
                        if best_fl >= weak_fl_min {
                            self.add_ibs_hap(
                                carrier as usize,
                                step,
                                cap,
                                plan.min_steps,
                                &plan.step_starts,
                            );
                        }
                    }
                }
                let n0 = plan.step_neighbors(local_s, 0, step);
                let n1 = plan.step_neighbors(local_s, 1, step);
                let max_len = n0.len().max(n1.len());
                for r in 0..max_len {
                    if let Some(&h) = n0.get(r) {
                        self.add_ibs_hap(
                            h as usize,
                            step,
                            cap,
                            plan.min_steps,
                            &plan.step_starts,
                        );
                    }
                    if let Some(&h) = n1.get(r) {
                        self.add_ibs_hap(
                            h as usize,
                            step,
                            cap,
                            plan.min_steps,
                            &plan.step_starts,
                        );
                    }
                }
            }
        }

        // Backfill remaining empty tracks from whole-window PBWT donors (zero seams).
        if self.q.len() < cap {
            for &h in plan.init_donors(local_s) {
                let hu = h as usize;
                if hu < n_haps
                    && !is_excluded(&self.excluded, h)
                    && self.hap_state[hu].0 != self.cur_gen
                {
                    let index = self.q.len();
                    self.q.push(Reverse(CompHapSegment {
                        hap: hu,
                        start_marker: 0,
                        last_ibs_step: 0,
                        comp_hap_index: index,
                    }));
                    self.hap_state[hu] = (self.cur_gen, 0);
                    if self.q.len() == cap {
                        break;
                    }
                }
            }
        }
        let target_n = cap.min(eligible_cnt);
        if self.q.len() < target_n {
            for hu in (pool.n_targ_haps..n_haps).chain(0..pool.n_targ_haps) {
                let h = hu as u32;
                if !is_excluded(&self.excluded, h) && self.hap_state[hu].0 != self.cur_gen {
                    let index = self.q.len();
                    self.q.push(Reverse(CompHapSegment {
                        hap: hu,
                        start_marker: 0,
                        last_ibs_step: 0,
                        comp_hap_index: index,
                    }));
                    self.hap_state[hu] = (self.cur_gen, 0);
                    if self.q.len() == target_n {
                        break;
                    }
                }
            }
        }

        if self.q.is_empty() {
            return self.fill_direct_eligible(pool, cap);
        }

        let n_comp = self.q.len();
        while let Some(Reverse(head)) = self.q.pop() {
            if n_markers > head.start_marker {
                self.seg_buf
                    .push((head.comp_hap_index, head.hap, head.start_marker, n_markers));
            }
        }
        self.seg_buf
            .sort_unstable_by_key(|&(idx, _, start, _)| (start, idx));

        for &(idx, _, start, _) in &self.seg_buf {
            if start > 0 && idx < 128 {
                let su = start as u32;
                let bit = 1u128 << idx;
                if let Some(last) = self.seams.last_mut() {
                    if last.0 == su {
                        last.1 |= bit;
                        continue;
                    }
                }
                self.seams.push((su, bit));
            }
        }

        self.fill_buf.clear();
        self.fill_buf.resize(n_comp, 0u32);
        self.ref_row_buf.clear();
        self.ref_row_buf.resize(n_comp, 0u8);
        let mut seg_pos = 0usize;
        let seg_len = self.seg_buf.len();
        for m in 0..n_markers {
            while seg_pos < seg_len && self.seg_buf[seg_pos].2 == m {
                let (idx, hap, _, _) = self.seg_buf[seg_pos];
                self.fill_buf[idx] = hap as u32;
                self.ref_row_buf[idx] = u8::from(pool.is_ref_hap(hap));
                seg_pos += 1;
            }
            let off = m * self.stride;
            pool.fill_marker_alleles(m, &self.fill_buf[..n_comp], &mut self.alleles[off..off + n_comp]);
            self.is_ref_flags[off..off + n_comp].copy_from_slice(&self.ref_row_buf[..n_comp]);
        }
        debug_assert_eq!(seg_pos, seg_len);
        n_comp
    }

    fn fill_direct_eligible(&mut self, pool: &BitHapPool, cap: usize) -> usize {
        self.seams.clear();
        self.fill_buf.clear();
        self.ref_row_buf.clear();
        for h in 0..pool.n_haps {
            let hu = h as u32;
            if !is_excluded(&self.excluded, hu) {
                self.fill_buf.push(hu);
                self.ref_row_buf.push(u8::from(pool.is_ref_hap(h)));
                if self.fill_buf.len() == cap {
                    break;
                }
            }
        }
        let n_comp = self.fill_buf.len();
        if n_comp == 0 {
            return 0;
        }
        for m in 0..pool.n_markers {
            let off = m * self.stride;
            pool.fill_marker_alleles(
                m,
                &self.fill_buf[..n_comp],
                &mut self.alleles[off..off + n_comp],
            );
            self.is_ref_flags[off..off + n_comp].copy_from_slice(&self.ref_row_buf[..n_comp]);
        }
        n_comp
    }

    #[inline]
    fn add_ibs_hap(
        &mut self,
        ibs_hap: usize,
        step: usize,
        cap: usize,
        min_steps: usize,
        step_starts: &[usize],
    ) {
        if self.hap_state[ibs_hap].0 == self.cur_gen {
            self.hap_state[ibs_hap].1 = step as u32;
            return;
        }
        if self.q.len() < cap {
            let index = self.q.len();
            self.q.push(Reverse(CompHapSegment {
                hap: ibs_hap,
                start_marker: 0,
                last_ibs_step: step,
                comp_hap_index: index,
            }));
            self.hap_state[ibs_hap] = (self.cur_gen, step as u32);
            return;
        }
        let hap_state = &self.hap_state;
        let cur_gen = self.cur_gen;
        update_comp_heap_head(&mut self.q, |hap| {
            debug_assert_eq!(hap_state[hap].0, cur_gen);
            hap_state[hap].1 as usize
        });
        let head_last = self.q.peek().unwrap().0.last_ibs_step;
        let can_evict = step >= head_last.saturating_add(min_steps);
        if !can_evict {
            return;
        }
        let mut head = self.q.pop().unwrap().0;
        let index = head.comp_hap_index;
        let prev_hap = head.hap;
        let prev_start = head.start_marker;
        let next_start = step_starts[head.last_ibs_step.midpoint(step)];
        self.hap_state[prev_hap].0 = 0;
        if next_start > prev_start {
            self.seg_buf.push((index, prev_hap, prev_start, next_start));
        }
        head.hap = ibs_hap;
        head.start_marker = next_start;
        head.last_ibs_step = step;
        self.q.push(Reverse(head));
        self.hap_state[ibs_hap] = (self.cur_gen, step as u32);
    }
}

/// Fast linear-time iteration-0 haplotype initialization from confident `PL` (`GQ >= 10`),
/// `gtgl=`, and `overlap_haps`, using bidirectional `PbwtDivUpdater` passes for phasing
/// and flat-site imputation followed by Bayesian `GL * PBWT-prior` resolution on `GQ < 10` sites.
///
/// Strictly honors exact `overlap_haps` phased haplotypes and `gtgl=` hard-called genotypes.
/// Estimates the data-derived fraction of informative genotype observations in `gl`,
/// clamped to `[0.02, 1.0]`, for missing-information Baum-Welch `lambda` correction.
pub fn gl_observation_info_fraction(gl: &GlView<'_>) -> f32 {
    let n_markers = gl.n_markers();
    let n_samples = gl.n_samples();
    let total_cells = n_markers.saturating_mul(n_samples);
    if total_cells == 0 {
        return 1.0;
    }
    let mut sum = 0.0_f64;
    for m in 0..n_markers {
        let na = gl.n_alleles(m).max(1);
        for s in 0..n_samples {
            if gl.allele1(m, s) >= 0 && gl.allele2(m, s) >= 0 {
                sum += 1.0;
                continue;
            }
            let mut best_l = 0.0_f32;
            let mut second_l = 0.0_f32;
            let mut min_l = f32::INFINITY;
            for a2 in 0..na {
                for a1 in 0..=a2 {
                    let like = if a1 == a2 {
                        gl.gl(m, s, a1, a2)
                    } else {
                        gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1))
                    };
                    if like < min_l {
                        min_l = like;
                    }
                    if like > best_l {
                        second_l = best_l;
                        best_l = like;
                    } else if like > second_l {
                        second_l = like;
                    }
                }
            }
            if best_l > min_l && best_l > 0.0 {
                let frac = (1.0_f64 - (second_l as f64) / (best_l as f64)).clamp(0.0, 1.0);
                sum += frac * frac;
            }
        }
    }
    (sum / (total_cells as f64)).clamp(0.02, 1.0) as f32
}

pub fn init_haps_from_gl_pbwt(
    gl: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    ped: &Pedigree,
    seed: i64,
) -> Vec<HapPair> {
    init_haps_from_gl_pbwt_with_stats(gl, ref_panel, ped, seed).0
}

/// Runs [`init_haps_from_gl_pbwt`] using 6-iteration HWE-EM allele frequencies and
/// soft-HWE PBWT neighbor priors, also returning `(mean_e_single, f_obs)`.
pub fn init_haps_from_gl_pbwt_with_stats(
    gl: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    ped: &Pedigree,
    seed: i64,
) -> (Vec<HapPair>, f32, f32) {
    let n_markers = gl.n_markers();
    let n_targ_samples = gl.n_samples();
    let n_targ_haps = n_targ_samples.saturating_mul(2);
    let n_ref_haps = ref_panel.map_or(0, |r| r.n_haps());
    let n_haps = n_targ_haps + n_ref_haps;

    if n_targ_samples == 0 {
        return (Vec::new(), 0.0, 1.0);
    }
    if n_markers == 0 {
        return (
            (0..n_targ_samples)
                .map(|s| HapPair::new(s, Vec::new(), Vec::new()))
                .collect(),
            0.0,
            1.0,
        );
    }

    let markers = gl.base().markers();
    let n_al_per_m: Vec<usize> = (0..n_markers).map(|m| gl.n_alleles(m).max(1)).collect();
    let freq_floor = (0.5_f64 / (n_haps as f64 + 1.0)).min(1e-4);

    // 1. 6-iteration HWE-EM allele frequencies over (gl, ref_panel) + `mean_e_single`.
    let mut allele_freqs: Vec<Vec<f32>> = Vec::with_capacity(n_markers);
    let mut soft_samples: Vec<usize> = Vec::with_capacity(n_targ_samples);
    let mut fixed_cnt: Vec<f64> = Vec::new();
    let mut em_cnt: Vec<f64> = Vec::new();
    let mut freq64: Vec<f64> = Vec::new();
    let mut tmp_marg: Vec<f64> = Vec::new();
    let mut e_single_sum = 0.0f64;
    let mut e_single_cnt = 0usize;
    let mut fixed_obs_cells = 0usize;
    let mut f_obs_gain_sum = 0.0f64;

    for m in 0..n_markers {
        let na = n_al_per_m[m];
        fixed_cnt.clear();
        fixed_cnt.resize(na, 0.0);
        soft_samples.clear();

        for s in 0..n_targ_samples {
            let obs1 = gl.allele1(m, s);
            let obs2 = gl.allele2(m, s);
            if obs1 >= 0 && obs2 >= 0 {
                fixed_obs_cells += 1;
                if (obs1 as usize) < na {
                    fixed_cnt[obs1 as usize] += 1.0;
                }
                if (obs2 as usize) < na {
                    fixed_cnt[obs2 as usize] += 1.0;
                }
                continue;
            }
            if !is_flat_gl(gl, m, s, na) {
                soft_samples.push(s);
            }
        }

        if let Some(rp) = ref_panel {
            let pm = gl.phys_marker(m);
            for h in 0..n_ref_haps {
                let al = rp.allele(pm, h) as usize;
                if al < na {
                    fixed_cnt[al] += 1.0;
                }
            }
        }

        let fixed_tot: f64 = fixed_cnt.iter().sum();
        freq64.clear();
        freq64.resize(na, 0.0);
        if fixed_tot > 0.0 && fixed_tot.is_finite() {
            let denom = fixed_tot + 0.5 * (na as f64);
            for a in 0..na {
                freq64[a] = (fixed_cnt[a] + 0.5) / denom;
            }
        } else {
            freq64.fill(1.0 / (na as f64));
        }

        if !soft_samples.is_empty() && na > 1 {
            em_cnt.clear();
            em_cnt.resize(na, 0.0);
            tmp_marg.clear();
            tmp_marg.resize(na, 0.0);
            for _ in 0..INIT_HWE_EM_ITERS {
                em_cnt.copy_from_slice(&fixed_cnt);
                if na == 2 {
                    let q = freq64[0];
                    let p = freq64[1];
                    let qq = q * q;
                    let two_pq = 2.0 * p * q;
                    let pp = p * p;
                    for &s in &soft_samples {
                        let l00 = gl.gl(m, s, 0, 0) as f64;
                        let l01 = gl.gl(m, s, 0, 1).max(gl.gl(m, s, 1, 0)) as f64;
                        let l11 = gl.gl(m, s, 1, 1) as f64;
                        let w00 = l00 * qq;
                        let w01 = l01 * two_pq;
                        let w11 = l11 * pp;
                        let tot = w00 + w01 + w11;
                        if tot > 0.0 && tot.is_finite() {
                            let inv = 1.0 / tot;
                            em_cnt[0] += (2.0 * w00 + w01) * inv;
                            em_cnt[1] += (2.0 * w11 + w01) * inv;
                        }
                    }
                } else {
                    for &s in &soft_samples {
                        tmp_marg.fill(0.0);
                        let mut tot = 0.0f64;
                        for a2 in 0..na {
                            let f2 = freq64[a2];
                            for a1 in 0..=a2 {
                                let like = if a1 == a2 {
                                    gl.gl(m, s, a1, a2)
                                } else {
                                    gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1))
                                } as f64;
                                let w = like * freq64[a1] * f2 * if a1 == a2 { 1.0 } else { 2.0 };
                                tot += w;
                                tmp_marg[a1] += w;
                                tmp_marg[a2] += w;
                            }
                        }
                        if tot > 0.0 && tot.is_finite() {
                            let inv = 1.0 / tot;
                            for a in 0..na {
                                em_cnt[a] += tmp_marg[a] * inv;
                            }
                        }
                    }
                }
                let csum: f64 = em_cnt.iter().sum();
                if csum > 0.0 && csum.is_finite() {
                    let inv = 1.0 / csum;
                    for a in 0..na {
                        freq64[a] = em_cnt[a] * inv;
                    }
                }
            }
        }

        let fsum: f64 = freq64.iter().sum();
        if fsum > 0.0 && fsum.is_finite() {
            let inv = 1.0 / fsum;
            for v in &mut freq64 {
                *v = (*v * inv).max(freq_floor);
            }
            let nsum: f64 = freq64.iter().sum();
            let inv2 = 1.0 / nsum;
            for v in &mut freq64 {
                *v *= inv2;
            }
        } else {
            freq64.fill(1.0 / (na as f64));
        }

        // Accumulate single-site HWE posterior uncertainty over soft-GL cells.
        if !soft_samples.is_empty() {
            if na == 2 {
                let q = freq64[0];
                let p = freq64[1];
                let qq = q * q;
                let two_pq = 2.0 * p * q;
                let pp = p * p;
                let e_prior_m = 0.5 * (1.0 - qq.max(two_pq).max(pp));
                for &s in &soft_samples {
                    let l00 = gl.gl(m, s, 0, 0) as f64;
                    let l01 = gl.gl(m, s, 0, 1).max(gl.gl(m, s, 1, 0)) as f64;
                    let l11 = gl.gl(m, s, 1, 1) as f64;
                    let w00 = l00 * qq;
                    let w01 = l01 * two_pq;
                    let w11 = l11 * pp;
                    let tot = w00 + w01 + w11;
                    if tot > 0.0 && tot.is_finite() {
                        let max_w = w00.max(w01).max(w11);
                        let e_cell = 0.5 * (1.0 - max_w / tot);
                        e_single_sum += e_cell;
                        e_single_cnt += 1;
                        if e_prior_m > 1e-12 {
                            f_obs_gain_sum += (1.0 - e_cell / e_prior_m).clamp(0.0, 1.0);
                        }
                    }
                }
            } else {
                let mut max_prior = 0.0f64;
                for a2 in 0..na {
                    let f2 = freq64[a2];
                    for a1 in 0..=a2 {
                        let wp = freq64[a1] * f2 * if a1 == a2 { 1.0 } else { 2.0 };
                        if wp > max_prior {
                            max_prior = wp;
                        }
                    }
                }
                let e_prior_m = 0.5 * (1.0 - max_prior);
                for &s in &soft_samples {
                    let mut tot = 0.0f64;
                    let mut max_w = 0.0f64;
                    for a2 in 0..na {
                        let f2 = freq64[a2];
                        for a1 in 0..=a2 {
                            let like = if a1 == a2 {
                                gl.gl(m, s, a1, a2)
                            } else {
                                gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1))
                            } as f64;
                            let w = like * freq64[a1] * f2 * if a1 == a2 { 1.0 } else { 2.0 };
                            tot += w;
                            if w > max_w {
                                max_w = w;
                            }
                        }
                    }
                    if tot > 0.0 && tot.is_finite() {
                        let e_cell = 0.5 * (1.0 - max_w / tot);
                        e_single_sum += e_cell;
                        e_single_cnt += 1;
                        if e_prior_m > 1e-12 {
                            f_obs_gain_sum += (1.0 - e_cell / e_prior_m).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }

        allele_freqs.push(freq64.iter().map(|&v| v as f32).collect());
    }
    let mean_e_single = if e_single_cnt > 0 {
        (e_single_sum / (e_single_cnt as f64)) as f32
    } else {
        0.0
    };
    let f_obs = ((fixed_obs_cells as f64 + f_obs_gain_sum)
        / ((n_markers.saturating_mul(n_targ_samples)).max(1) as f64))
        .clamp(0.02, 1.0) as f32;

    // 2. Seeding pass: hard calls (locked if phased) and confident GQ >= 10 genotypes.
    let mut init_a1 = vec![-1i16; n_markers * n_targ_samples];
    let mut init_a2 = vec![-1i16; n_markers * n_targ_samples];
    let mut init_locked = vec![false; n_markers * n_targ_samples];
    for m in 0..n_markers {
        let na = n_al_per_m[m];
        let row_off = m * n_targ_samples;

        for s in 0..n_targ_samples {
            let obs1 = gl.allele1(m, s);
            let obs2 = gl.allele2(m, s);
            if obs1 >= 0 && obs2 >= 0 {
                init_a1[row_off + s] = obs1;
                init_a2[row_off + s] = obs2;
                init_locked[row_off + s] = gl.is_phased(m, s);
                continue;
            }

            let mut best_l = 0.0f32;
            let mut second_l = 0.0f32;
            let mut min_l = f32::INFINITY;
            let mut best_g = (0usize, 0usize);
            for a2 in 0..na {
                for a1 in 0..=a2 {
                    let like = if a1 == a2 {
                        gl.gl(m, s, a1, a2)
                    } else {
                        gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1))
                    };
                    if like < min_l {
                        min_l = like;
                    }
                    if like > best_l {
                        second_l = best_l;
                        best_l = like;
                        best_g = (a1, a2);
                    } else if like > second_l {
                        second_l = like;
                    }
                }
            }
            // Seed only confident GQ >= 10 calls; defer flat and weak informative sites to PBWT.
            if best_l > min_l && best_l > 0.0 && second_l <= CONF_GQ10_RATIO * best_l {
                init_a1[row_off + s] = best_g.0 as i16;
                init_a2[row_off + s] = best_g.1 as i16;
            }
        }
    }

    // Build per-sample deterministic RNGs for unresolved het tie orientation in reverse pass.
    let mut master_rng = BeagleRng::new(seed);
    let sample_seeds: Vec<i64> = (0..n_targ_samples).map(|_| master_rng.next_long()).collect();

    // 3. Reverse PBWT pass (mirrors RevPbwtPhaser) producing complete phased guide haplotypes.
    let mut rev_a1 = vec![0u8; n_markers * n_targ_samples];
    let mut rev_a2 = vec![0u8; n_markers * n_targ_samples];
    {
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![(n_markers - 1) as i32; n_haps];
        let mut rec_u32 = vec![0u32; n_haps];
        let mut inv_a = vec![0usize; n_haps];
        let mut alleles = vec![0i32; n_haps];
        let mut seeded_alleles = vec![0i32; n_haps];
        let mut unph_het = vec![false; n_targ_samples];
        let mut active = Vec::with_capacity(n_targ_samples);
        let mut next_active = Vec::with_capacity(n_targ_samples);
        let mut ref_buf = vec![0u8; n_ref_haps];
        let mut prior0 = Vec::new();
        let mut prior1 = Vec::new();
        let mut p_prev = Vec::new();
        let mut p_next = Vec::new();
        let mut p_cand = Vec::new();

        for m in (0..n_markers).rev() {
            load_init_marker_alleles(
                m,
                gl,
                ref_panel,
                &init_a1,
                &init_a2,
                &init_locked,
                &mut ref_buf,
                &mut alleles,
                &mut unph_het,
                &mut active,
            );
            let freqs = &allele_freqs[m];
            let na = n_al_per_m[m];
            resolve_pbwt_active(
                &a,
                &mut inv_a,
                &mut alleles,
                &mut unph_het,
                &mut active,
                &mut next_active,
                ped,
            );
            let row_off = m * n_targ_samples;
            // Phase A: orient all remaining unphased hets before imputing any flat/weak sites.
            for s in 0..n_targ_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if unph_het[s] {
                    let mut rng = BeagleRng::new(sample_seeds[s] ^ ((m as i64) << 1) ^ 1);
                    if rng.next_bool() {
                        alleles.swap(h1, h2);
                    }
                    unph_het[s] = false;
                }
            }
            seeded_alleles.copy_from_slice(&alleles);
            // Phase B: impute flat & weak sites strictly from frozen `seeded_alleles`.
            for s in 0..n_targ_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if seeded_alleles[h1] < 0 || seeded_alleles[h2] < 0 {
                    if is_flat_gl(gl, m, s, na) {
                        for copy in 0..2 {
                            let h = h1 | copy;
                            if seeded_alleles[h] < 0 {
                                let g = resolve_flat_pbwt_copy::<false>(
                                    &a,
                                    &d,
                                    &inv_a,
                                    &seeded_alleles,
                                    &unph_het,
                                    gl,
                                    m,
                                    s,
                                    na,
                                    freqs,
                                    f_obs,
                                    ped,
                                    copy,
                                    None,
                                    sample_seeds[s] ^ ((m as i64) << 2) ^ (copy as i64) ^ 3,
                                    &mut p_prev,
                                    &mut p_next,
                                    &mut p_cand,
                                );
                                alleles[h] = g as i32;
                            }
                        }
                    } else {
                        let (g1, g2, _) = resolve_bayesian_gl_pbwt::<false>(
                            &a,
                            &d,
                            &inv_a,
                            &seeded_alleles,
                            &unph_het,
                            gl,
                            m,
                            n_markers,
                            s,
                            na,
                            freqs,
                            f_obs,
                            ped,
                            seeded_alleles[h1],
                            seeded_alleles[h2],
                            &mut prior0,
                            &mut prior1,
                            &mut p_prev,
                            &mut p_next,
                            &mut p_cand,
                        );
                        alleles[h1] = g1 as i32;
                        alleles[h2] = g2 as i32;
                    }
                }
                rev_a1[row_off + s] = alleles[h1] as u8;
                rev_a2[row_off + s] = alleles[h2] as u8;
            }
            if m > 0 {
                for (dst, &al) in rec_u32.iter_mut().zip(alleles.iter()) {
                    *dst = al as u32;
                }
                pbwt.bwd_update(&rec_u32, n_al_per_m[m], m as i32, &mut a, &mut d);
            }
        }
    }

    // 4. Forward PBWT pass (mirrors FwdPbwtPhaser) aligned to reverse guide across hets.
    let mut out_a1: Vec<Vec<u8>> = (0..n_targ_samples).map(|_| vec![0u8; n_markers]).collect();
    let mut out_a2: Vec<Vec<u8>> = (0..n_targ_samples).map(|_| vec![0u8; n_markers]).collect();
    {
        let mut pbwt = PbwtDivUpdater::new(n_haps);
        let mut a: Vec<u32> = (0..n_haps as u32).collect();
        let mut d: Vec<i32> = vec![0i32; n_haps];
        let mut rec_u32 = vec![0u32; n_haps];
        let mut inv_a = vec![0usize; n_haps];
        let mut alleles = vec![0i32; n_haps];
        let mut seeded_alleles = vec![0i32; n_haps];
        let mut unph_het = vec![false; n_targ_samples];
        let mut active = Vec::with_capacity(n_targ_samples);
        let mut next_active = Vec::with_capacity(n_targ_samples);
        let mut last_het: Vec<Option<usize>> = vec![None; n_targ_samples];
        let mut ref_buf = vec![0u8; n_ref_haps];
        let mut prior0 = Vec::new();
        let mut prior1 = Vec::new();
        let mut p_prev = Vec::new();
        let mut p_next = Vec::new();
        let mut p_cand = Vec::new();

        for m in 0..n_markers {
            load_init_marker_alleles(
                m,
                gl,
                ref_panel,
                &init_a1,
                &init_a2,
                &init_locked,
                &mut ref_buf,
                &mut alleles,
                &mut unph_het,
                &mut active,
            );
            let freqs = &allele_freqs[m];
            let na = n_al_per_m[m];
            resolve_pbwt_active(
                &a,
                &mut inv_a,
                &mut alleles,
                &mut unph_het,
                &mut active,
                &mut next_active,
                ped,
            );
            let row_off = m * n_targ_samples;
            // Phase A: lock/orient all confident & unphased het sites before any flat/weak imputation.
            for s in 0..n_targ_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if init_locked[row_off + s] {
                    // Preserve exact overlap / phased GT orientation.
                    alleles[h1] = init_a1[row_off + s] as i32;
                    alleles[h2] = init_a2[row_off + s] as i32;
                } else if unph_het[s] {
                    if let Some(lh) = last_het[s] {
                        let l_off = lh * n_targ_samples + s;
                        let rev_same = (rev_a1[l_off] < rev_a2[l_off])
                            == (rev_a1[row_off + s] < rev_a2[row_off + s]);
                        let fwd_same = (out_a1[s][lh] < out_a2[s][lh])
                            == (alleles[h1] < alleles[h2]);
                        if rev_same != fwd_same {
                            alleles.swap(h1, h2);
                        }
                    }
                    unph_het[s] = false;
                }
            }
            seeded_alleles.copy_from_slice(&alleles);
            // Phase B: impute flat & weak sites strictly from frozen `seeded_alleles`.
            for s in 0..n_targ_samples {
                let h1 = s << 1;
                let h2 = h1 | 1;
                if !init_locked[row_off + s] && (seeded_alleles[h1] < 0 || seeded_alleles[h2] < 0) {
                    if is_flat_gl(gl, m, s, na) {
                        let (ra1, ra2) = (rev_a1[row_off + s], rev_a2[row_off + s]);
                        let flipped = last_het[s].is_some_and(|lh| {
                            let l_off = lh * n_targ_samples + s;
                            (rev_a1[l_off] < rev_a2[l_off]) != (out_a1[s][lh] < out_a2[s][lh])
                        });
                        let rev_g = if flipped { [ra2, ra1] } else { [ra1, ra2] };
                        for copy in 0..2 {
                            let h = h1 | copy;
                            if seeded_alleles[h] < 0 {
                                let g = resolve_flat_pbwt_copy::<true>(
                                    &a,
                                    &d,
                                    &inv_a,
                                    &seeded_alleles,
                                    &unph_het,
                                    gl,
                                    m,
                                    s,
                                    na,
                                    freqs,
                                    f_obs,
                                    ped,
                                    copy,
                                    Some(rev_g[copy]),
                                    0,
                                    &mut p_prev,
                                    &mut p_next,
                                    &mut p_cand,
                                );
                                alleles[h] = g as i32;
                            }
                        }
                    } else {
                        let both_open = seeded_alleles[h1] < 0 && seeded_alleles[h2] < 0;
                        let (mut g1, mut g2, sym_tie) = resolve_bayesian_gl_pbwt::<true>(
                            &a,
                            &d,
                            &inv_a,
                            &seeded_alleles,
                            &unph_het,
                            gl,
                            m,
                            n_markers,
                            s,
                            na,
                            freqs,
                            f_obs,
                            ped,
                            seeded_alleles[h1],
                            seeded_alleles[h2],
                            &mut prior0,
                            &mut prior1,
                            &mut p_prev,
                            &mut p_next,
                            &mut p_cand,
                        );
                        if both_open
                            && g1 != g2
                            && sym_tie
                            && rev_a1[row_off + s] != rev_a2[row_off + s]
                        {
                            if let Some(lh) = last_het[s] {
                                let l_off = lh * n_targ_samples + s;
                                let rev_same = (rev_a1[l_off] < rev_a2[l_off])
                                    == (rev_a1[row_off + s] < rev_a2[row_off + s]);
                                let fwd_same = (out_a1[s][lh] < out_a2[s][lh]) == (g1 < g2);
                                if rev_same != fwd_same {
                                    std::mem::swap(&mut g1, &mut g2);
                                }
                            }
                        }
                        alleles[h1] = g1 as i32;
                        alleles[h2] = g2 as i32;
                    }
                }
                let a1 = alleles[h1] as u8;
                let a2 = alleles[h2] as u8;
                out_a1[s][m] = a1;
                out_a2[s][m] = a2;
                if a1 != a2 {
                    last_het[s] = Some(m);
                }
            }
            if m + 1 < n_markers {
                for (dst, &al) in rec_u32.iter_mut().zip(alleles.iter()) {
                    *dst = al as u32;
                }
                pbwt.fwd_update(&rec_u32, n_al_per_m[m], m as i32, &mut a, &mut d);
            }
        }
    }

    let _ = markers;
    let haps = out_a1
        .into_iter()
        .zip(out_a2)
        .enumerate()
        .map(|(s, (a1, a2))| HapPair::new(s, a1, a2))
        .collect();
    (haps, mean_e_single, f_obs)
}

#[allow(clippy::too_many_arguments)]
fn load_init_marker_alleles(
    m: usize,
    gl: &GlView<'_>,
    ref_panel: Option<&RefPanel>,
    init_a1: &[i16],
    init_a2: &[i16],
    init_locked: &[bool],
    ref_buf: &mut [u8],
    alleles: &mut [i32],
    unph_het: &mut [bool],
    active: &mut Vec<u32>,
) {
    let n_targ_samples = unph_het.len();
    let n_targ_haps = n_targ_samples << 1;
    let row_off = m * n_targ_samples;
    active.clear();

    for s in 0..n_targ_samples {
        let h1 = s << 1;
        let h2 = h1 | 1;
        let a1 = init_a1[row_off + s] as i32;
        let a2 = init_a2[row_off + s] as i32;
        alleles[h1] = a1;
        alleles[h2] = a2;
        let is_miss = a1 < 0 || a2 < 0;
        let is_het = !is_miss && a1 != a2 && !init_locked[row_off + s];
        unph_het[s] = is_het;
        if is_het || is_miss {
            active.push(s as u32);
        }
    }

    if let Some(rp) = ref_panel {
        let pm = gl.phys_marker(m);
        rp.fill_marker_alleles(pm, ref_buf);
        for (rh, &al) in ref_buf.iter().enumerate() {
            alleles[n_targ_haps + rh] = al as i32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_pbwt_active(
    a: &[u32],
    inv_a: &mut [usize],
    alleles: &mut [i32],
    unph_het: &mut [bool],
    active: &mut Vec<u32>,
    next_active: &mut Vec<u32>,
    ped: &Pedigree,
) {
    if active.is_empty() {
        return;
    }
    for (pos, &h) in a.iter().enumerate() {
        inv_a[h as usize] = pos;
    }
    let n_targ_samples = unph_het.len();
    let mut threshold: i32 = 2;
    let mut change_made = true;

    while (threshold > 0 || change_made) && !active.is_empty() {
        change_made = false;
        next_active.clear();
        for &s_u32 in active.iter() {
            let s = s_u32 as usize;
            let h1 = s << 1;
            let h2 = h1 | 1;
            let still_active = if unph_het[s] {
                let a1 = alleles[h1];
                let a2 = alleles[h2];
                let c1 = neighbor_phase_vote(a, alleles, unph_het, inv_a[h1], s, a1, a2, n_targ_samples, ped);
                let c2 = neighbor_phase_vote(a, alleles, unph_het, inv_a[h2], s, a2, a1, n_targ_samples, ped);
                let cnt = c1 + c2;
                if cnt >= threshold {
                    unph_het[s] = false;
                    change_made = true;
                    false
                } else if cnt <= -threshold {
                    alleles.swap(h1, h2);
                    unph_het[s] = false;
                    change_made = true;
                    false
                } else {
                    true
                }
            } else {
                // Defer all missing/weak sites to frozen-seed PBWT imputation.
                false
            };
            if still_active {
                next_active.push(s_u32);
            }
        }
        std::mem::swap(active, next_active);
        if !change_made {
            threshold -= 1;
        }
    }
}

#[inline]
fn is_usable_init_neighbor(
    h: usize,
    self_s: usize,
    n_targ_samples: usize,
    unph_het: &[bool],
    alleles: &[i32],
    ped: &Pedigree,
) -> bool {
    if alleles[h] < 0 {
        return false;
    }
    let s = h >> 1;
    if s < n_targ_samples {
        if s == self_s || unph_het[s] {
            return false;
        }
        if self_s < ped.n_samples() && ped.offspring(self_s).contains(&s) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn neighbor_phase_vote(
    a: &[u32],
    alleles: &[i32],
    unph_het: &[bool],
    ai: usize,
    self_s: usize,
    a1: i32,
    a2: i32,
    n_targ_samples: usize,
    ped: &Pedigree,
) -> i32 {
    let mut cnt = 0i32;
    let mut i = ai;
    let mut steps = 0usize;
    while i > 0 && steps < INIT_PHASE_VOTE_SCAN {
        i -= 1;
        steps += 1;
        let h = a[i] as usize;
        if is_usable_init_neighbor(h, self_s, n_targ_samples, unph_het, alleles, ped) {
            let al = alleles[h];
            if al == a1 {
                cnt += 1;
            } else if al == a2 {
                cnt -= 1;
            }
            break;
        }
    }
    let mut j = ai + 1;
    let mut rsteps = 0usize;
    while j < a.len() && rsteps < INIT_PHASE_VOTE_SCAN {
        let h = a[j] as usize;
        j += 1;
        rsteps += 1;
        if is_usable_init_neighbor(h, self_s, n_targ_samples, unph_het, alleles, ped) {
            let al = alleles[h];
            if al == a1 {
                cnt += 1;
            } else if al == a2 {
                cnt -= 1;
            }
            break;
        }
    }
    cnt
}

#[inline]
fn is_flat_gl(gl: &GlView<'_>, m: usize, s: usize, na: usize) -> bool {
    let mut min_l = f32::INFINITY;
    let mut best_l = 0.0f32;
    for a2 in 0..na {
        for a1 in 0..=a2 {
            let like = if a1 == a2 {
                gl.gl(m, s, a1, a2)
            } else {
                gl.gl(m, s, a1, a2).max(gl.gl(m, s, a2, a1))
            };
            if like < min_l {
                min_l = like;
            }
            if like > best_l {
                best_l = like;
            }
        }
    }
    best_l <= (1.0 + 1e-5) * min_l
}

#[inline]
fn is_usable_prior_neighbor(
    h: usize,
    self_s: usize,
    n_targ_samples: usize,
    alleles: &[i32],
    gl: &GlView<'_>,
    m: usize,
    na: usize,
    ped: &Pedigree,
) -> bool {
    let n_targ_haps = n_targ_samples << 1;
    if h >= n_targ_haps {
        return true;
    }
    let s_nb = h >> 1;
    if s_nb == self_s {
        return false;
    }
    if self_s < ped.n_samples() && ped.offspring(self_s).contains(&s_nb) {
        return false;
    }
    // Never skip informative 0 < GQ < 10 target neighbors; skip only strictly flat GLs.
    alleles[h] >= 0 || !is_flat_gl(gl, m, s_nb, na)
}

#[allow(clippy::too_many_arguments)]
fn fill_neighbor_allele_dist(
    h: usize,
    n_targ_samples: usize,
    alleles: &[i32],
    unph_het: &[bool],
    gl: &GlView<'_>,
    m: usize,
    na: usize,
    freqs: &[f32],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(na, 0.0);
    let n_targ_haps = n_targ_samples << 1;
    if h >= n_targ_haps {
        let al = alleles[h] as usize;
        if al < na {
            out[al] = 1.0;
        }
        return;
    }
    let s_nb = h >> 1;
    if alleles[h] >= 0 {
        if !unph_het[s_nb] {
            let al = alleles[h] as usize;
            if al < na {
                out[al] = 1.0;
            }
        } else {
            let a1 = alleles[s_nb << 1] as usize;
            let a2 = alleles[(s_nb << 1) | 1] as usize;
            if a1 < na {
                out[a1] += 0.5;
            }
            if a2 < na {
                out[a2] += 0.5;
            }
        }
        return;
    }
    if na == 2 {
        let f0 = freqs[0] as f64;
        let f1 = freqs[1] as f64;
        let l00 = gl.gl(m, s_nb, 0, 0) as f64;
        let l01 = gl.gl(m, s_nb, 0, 1).max(gl.gl(m, s_nb, 1, 0)) as f64;
        let l11 = gl.gl(m, s_nb, 1, 1) as f64;
        let w00 = l00 * f0 * f0;
        let w01 = 2.0 * l01 * f0 * f1;
        let w11 = l11 * f1 * f1;
        let tot = w00 + w01 + w11;
        if tot > 0.0 && tot.is_finite() {
            let inv = 0.5 / tot;
            out[0] = (2.0 * w00 + w01) * inv;
            out[1] = (2.0 * w11 + w01) * inv;
        } else {
            out[0] = f0;
            out[1] = f1;
        }
        return;
    }
    let mut tot = 0.0f64;
    for a2 in 0..na {
        let f2 = freqs[a2] as f64;
        for a1 in 0..=a2 {
            let like = if a1 == a2 {
                gl.gl(m, s_nb, a1, a2)
            } else {
                gl.gl(m, s_nb, a1, a2).max(gl.gl(m, s_nb, a2, a1))
            } as f64;
            let w = like * (freqs[a1] as f64) * f2 * if a1 == a2 { 1.0 } else { 2.0 };
            tot += w;
            out[a1] += w;
            out[a2] += w;
        }
    }
    if tot > 0.0 && tot.is_finite() {
        let inv = 0.5 / tot;
        for v in out.iter_mut() {
            *v *= inv;
        }
    } else {
        for (dst, &f) in out.iter_mut().zip(freqs.iter().take(na)) {
            *dst = f as f64;
        }
    }
}

/// Prior-free symmetric allele likelihood certainty in `[0, 1]`.
/// Returns `0.0` on flat GLs and unphased heterozygotes (`PL=[30,0,30]`), and
/// identical certainty for 1 REF read vs 1 ALT read regardless of allele frequency.
#[inline]
fn prior_free_allele_certainty(
    gl: &GlView<'_>,
    m: usize,
    s_nb: usize,
    na: usize,
    p_cand: &mut Vec<f64>,
) -> f64 {
    if na == 2 {
        let l00 = gl.gl(m, s_nb, 0, 0) as f64;
        let l01 = gl.gl(m, s_nb, 0, 1).max(gl.gl(m, s_nb, 1, 0)) as f64;
        let l11 = gl.gl(m, s_nb, 1, 1) as f64;
        let denom = l00 + 2.0 * l01 + l11;
        if denom > 0.0 && denom.is_finite() {
            ((l00 - l11).abs() / denom).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else if na > 2 {
        p_cand.clear();
        p_cand.resize(na, 0.0);
        let mut tot = 0.0_f64;
        for a2 in 0..na {
            for a1 in 0..=a2 {
                let like = if a1 == a2 {
                    gl.gl(m, s_nb, a1, a2)
                } else {
                    gl.gl(m, s_nb, a1, a2).max(gl.gl(m, s_nb, a2, a1))
                } as f64;
                let w = if a1 == a2 { like } else { 2.0 * like };
                p_cand[a1] += w;
                p_cand[a2] += w;
                tot += 2.0 * w;
            }
        }
        if tot > 0.0 && tot.is_finite() {
            let max_p = p_cand.iter().copied().fold(0.0_f64, f64::max) / tot;
            (((na as f64) * max_p - 1.0) / ((na - 1) as f64)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn find_usable_pbwt_neighbors<const FWD: bool>(
    a: &[u32],
    d: &[i32],
    seeded_alleles: &[i32],
    ai: usize,
    self_s: usize,
    n_targ_samples: usize,
    gl: &GlView<'_>,
    m: usize,
    na: usize,
    f_obs: f32,
    ped: &Pedigree,
    p_cand: &mut Vec<f64>,
) -> (isize, f64, bool, isize, f64, bool) {
    let n_targ_haps = n_targ_samples << 1;
    let targ_w_obs = if a.len() > n_targ_haps {
        (f_obs as f64).clamp(0.10, 1.0)
    } else {
        1.0
    };
    let mut prev_h = -1isize;
    let mut prev_eff_len = -1.0_f64;
    let mut prev_qual = 0.0_f64;
    let mut prev_is_ref = false;
    let mut cur_div = if FWD { i32::MIN } else { i32::MAX };
    let mut i = ai;
    let mut steps = 0usize;
    while i > 0 && steps < INIT_PRIOR_NEIGHBOR_SCAN {
        let step_d = d[i];
        cur_div = if FWD {
            cur_div.max(step_d)
        } else {
            cur_div.min(step_d)
        };
        let raw_len = (if FWD {
            (m as i32 - cur_div).max(0)
        } else {
            (cur_div - m as i32).max(0)
        }) as f64;
        if prev_h >= 0 && (raw_len < prev_eff_len || (raw_len == 0.0 && prev_qual >= 1.0 - 1e-9)) {
            break;
        }
        i -= 1;
        steps += 1;
        let h = a[i] as usize;
        if is_usable_prior_neighbor(h, self_s, n_targ_samples, seeded_alleles, gl, m, na, ped) {
            let is_ref = h >= n_targ_haps;
            let w_obs = if is_ref { 1.0 } else { targ_w_obs };
            let c_site = if seeded_alleles[h] >= 0 {
                1.0
            } else {
                prior_free_allele_certainty(gl, m, h >> 1, na, p_cand)
            };
            let quality = w_obs * c_site;
            if quality <= 1e-6 {
                continue;
            }
            let eff_len = raw_len * quality;
            let better = prev_h < 0
                || eff_len > prev_eff_len
                || (eff_len == prev_eff_len
                    && (quality > prev_qual || (quality == prev_qual && is_ref && !prev_is_ref)));
            if better {
                prev_h = h as isize;
                prev_eff_len = eff_len;
                prev_qual = quality;
                prev_is_ref = is_ref;
            }
        }
    }
    let mut next_h = -1isize;
    let mut next_eff_len = -1.0_f64;
    let mut next_qual = 0.0_f64;
    let mut next_is_ref = false;
    let mut rcur_div = if FWD { i32::MIN } else { i32::MAX };
    let mut j = ai + 1;
    let mut rsteps = 0usize;
    while j < a.len() && rsteps < INIT_PRIOR_NEIGHBOR_SCAN {
        let step_d = d[j];
        rcur_div = if FWD {
            rcur_div.max(step_d)
        } else {
            rcur_div.min(step_d)
        };
        let raw_len = (if FWD {
            (m as i32 - rcur_div).max(0)
        } else {
            (rcur_div - m as i32).max(0)
        }) as f64;
        if next_h >= 0 && (raw_len < next_eff_len || (raw_len == 0.0 && next_qual >= 1.0 - 1e-9)) {
            break;
        }
        let h = a[j] as usize;
        j += 1;
        rsteps += 1;
        if is_usable_prior_neighbor(h, self_s, n_targ_samples, seeded_alleles, gl, m, na, ped) {
            let is_ref = h >= n_targ_haps;
            let w_obs = if is_ref { 1.0 } else { targ_w_obs };
            let c_site = if seeded_alleles[h] >= 0 {
                1.0
            } else {
                prior_free_allele_certainty(gl, m, h >> 1, na, p_cand)
            };
            let quality = w_obs * c_site;
            if quality <= 1e-6 {
                continue;
            }
            let eff_len = raw_len * quality;
            let better = next_h < 0
                || eff_len > next_eff_len
                || (eff_len == next_eff_len
                    && (quality > next_qual || (quality == next_qual && is_ref && !next_is_ref)));
            if better {
                next_h = h as isize;
                next_eff_len = eff_len;
                next_qual = quality;
                next_is_ref = is_ref;
            }
        }
    }
    let prev_len = if prev_h >= 0 { prev_eff_len } else { 0.0 };
    let next_len = if next_h >= 0 { next_eff_len } else { 0.0 };
    let (prev_better, next_better) = if prev_h >= 0 && next_h >= 0 {
        if prev_len > next_len {
            (true, false)
        } else if next_len > prev_len {
            (false, true)
        } else {
            (prev_is_ref && !next_is_ref, next_is_ref && !prev_is_ref)
        }
    } else {
        (false, false)
    };
    (prev_h, prev_len, prev_better, next_h, next_len, next_better)
}

#[allow(clippy::too_many_arguments)]
fn resolve_flat_pbwt_copy<const FWD: bool>(
    a: &[u32],
    d: &[i32],
    inv_a: &[usize],
    alleles: &[i32],
    unph_het: &[bool],
    gl: &GlView<'_>,
    m: usize,
    s: usize,
    na: usize,
    freqs: &[f32],
    f_obs: f32,
    ped: &Pedigree,
    copy: usize,
    rev_guide: Option<u8>,
    fallback_seed: i64,
    p_prev: &mut Vec<f64>,
    p_next: &mut Vec<f64>,
    p_cand: &mut Vec<f64>,
) -> u8 {
    let n_targ_samples = unph_het.len();
    let h = (s << 1) | copy;
    let (prev_h, prev_len, prev_better, next_h, next_len, next_better) =
        find_usable_pbwt_neighbors::<FWD>(
            a,
            d,
            alleles,
            inv_a[h],
            s,
            n_targ_samples,
            gl,
            m,
            na,
            f_obs,
            ped,
            p_cand,
        );
    if (prev_h < 0 && next_h < 0) || prev_len.max(next_len) == 0.0 {
        if FWD {
            return rev_guide.unwrap_or(0);
        }
        if a.len() > (n_targ_samples << 1) {
            return freqs
                .iter()
                .take(na)
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .map_or(0, |(al, _)| al as u8);
        }
        let mut rng = BeagleRng::new(fallback_seed);
        let u = rng.next_double();
        let mut acc = 0.0_f64;
        for (al, &f) in freqs.iter().take(na).enumerate() {
            acc += f as f64;
            if u <= acc {
                return al as u8;
            }
        }
        return na.saturating_sub(1) as u8;
    }
    if prev_h >= 0 {
        fill_neighbor_allele_dist(
            prev_h as usize,
            n_targ_samples,
            alleles,
            unph_het,
            gl,
            m,
            na,
            freqs,
            p_prev,
        );
    }
    if next_h >= 0 {
        fill_neighbor_allele_dist(
            next_h as usize,
            n_targ_samples,
            alleles,
            unph_het,
            gl,
            m,
            na,
            freqs,
            p_next,
        );
    }
    let rg = rev_guide.map(usize::from);
    let mut best_al = 0usize;
    let mut best_p = -1.0f64;
    let wp = prev_len + 0.5;
    let wn = next_len + 0.5;
    let inv = 1.0 / (wp + wn);
    for al in 0..na {
        let p_nb = if prev_h >= 0 && (next_h < 0 || prev_better) {
            p_prev[al]
        } else if next_h >= 0 && (prev_h < 0 || next_better) {
            p_next[al]
        } else {
            (wp * p_prev[al] + wn * p_next[al]) * inv
        };
        let is_better = if p_nb > best_p + 1e-9 {
            true
        } else if (p_nb - best_p).abs() <= 1e-9 {
            let cur_rg = FWD && rg == Some(al);
            let best_rg = FWD && rg == Some(best_al);
            if cur_rg != best_rg {
                cur_rg
            } else {
                freqs[al] > freqs[best_al]
            }
        } else {
            false
        };
        if is_better {
            best_p = p_nb;
            best_al = al;
        }
    }
    best_al as u8
}

#[allow(clippy::too_many_arguments)]
fn fill_pbwt_allele_prior<const FWD: bool>(
    a: &[u32],
    d: &[i32],
    alleles: &[i32],
    unph_het: &[bool],
    ai: usize,
    self_s: usize,
    n_targ_samples: usize,
    gl: &GlView<'_>,
    m: usize,
    n_markers: usize,
    na: usize,
    freqs: &[f32],
    f_obs: f32,
    ped: &Pedigree,
    out: &mut Vec<f64>,
    p_prev: &mut Vec<f64>,
    p_next: &mut Vec<f64>,
    p_cand: &mut Vec<f64>,
) -> bool {
    out.clear();
    out.resize(na, 0.0);
    let (prev_h, prev_len, prev_better, next_h, next_len, next_better) =
        find_usable_pbwt_neighbors::<FWD>(
            a,
            d,
            alleles,
            ai,
            self_s,
            n_targ_samples,
            gl,
            m,
            na,
            f_obs,
            ped,
            p_cand,
        );
    if prev_h < 0 && next_h < 0 {
        for (dst, &f) in out.iter_mut().zip(freqs.iter().take(na)) {
            *dst = f as f64;
        }
        return false;
    }
    let best_len = prev_len.max(next_len);
    let l_half = ((n_markers as f64) * 0.02).clamp(1.0, 24.0);
    let w_ibd = INIT_PBWT_PRIOR_WEIGHT * (best_len / (best_len + l_half));
    let pop_w = 1.0 - w_ibd;

    if prev_h >= 0 {
        fill_neighbor_allele_dist(
            prev_h as usize,
            n_targ_samples,
            alleles,
            unph_het,
            gl,
            m,
            na,
            freqs,
            p_prev,
        );
    }
    if next_h >= 0 {
        fill_neighbor_allele_dist(
            next_h as usize,
            n_targ_samples,
            alleles,
            unph_het,
            gl,
            m,
            na,
            freqs,
            p_next,
        );
    }

    if prev_h >= 0 && (next_h < 0 || prev_better) {
        for al in 0..na {
            out[al] = pop_w * (freqs[al] as f64) + w_ibd * p_prev[al];
        }
    } else if next_h >= 0 && (prev_h < 0 || next_better) {
        for al in 0..na {
            out[al] = pop_w * (freqs[al] as f64) + w_ibd * p_next[al];
        }
    } else {
        let wp = prev_len + 0.5;
        let wn = next_len + 0.5;
        let inv = 1.0 / (wp + wn);
        for al in 0..na {
            let p_comb = (wp * p_prev[al] + wn * p_next[al]) * inv;
            out[al] = pop_w * (freqs[al] as f64) + w_ibd * p_comb;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn resolve_bayesian_gl_pbwt<const FWD: bool>(
    a: &[u32],
    d: &[i32],
    inv_a: &[usize],
    alleles: &[i32],
    unph_het: &[bool],
    gl: &GlView<'_>,
    m: usize,
    n_markers: usize,
    s: usize,
    na: usize,
    freqs: &[f32],
    f_obs: f32,
    ped: &Pedigree,
    cur_a1: i32,
    cur_a2: i32,
    prior0: &mut Vec<f64>,
    prior1: &mut Vec<f64>,
    p_prev: &mut Vec<f64>,
    p_next: &mut Vec<f64>,
    p_cand: &mut Vec<f64>,
) -> (u8, u8, bool) {
    let h1 = s << 1;
    let h2 = h1 | 1;
    fill_pbwt_allele_prior::<FWD>(
        a,
        d,
        alleles,
        unph_het,
        inv_a[h1],
        s,
        unph_het.len(),
        gl,
        m,
        n_markers,
        na,
        freqs,
        f_obs,
        ped,
        prior0,
        p_prev,
        p_next,
        p_cand,
    );
    fill_pbwt_allele_prior::<FWD>(
        a,
        d,
        alleles,
        unph_het,
        inv_a[h2],
        s,
        unph_het.len(),
        gl,
        m,
        n_markers,
        na,
        freqs,
        f_obs,
        ped,
        prior1,
        p_prev,
        p_next,
        p_cand,
    );

    let a1_lo = if cur_a1 >= 0 { cur_a1 as usize } else { 0 };
    let a1_hi = if cur_a1 >= 0 { cur_a1 as usize + 1 } else { na };
    let a2_lo = if cur_a2 >= 0 { cur_a2 as usize } else { 0 };
    let a2_hi = if cur_a2 >= 0 { cur_a2 as usize + 1 } else { na };

    let mut total = 0.0f64;
    let mut best_p = -1.0f64;
    let mut best = (a1_lo, a2_lo);
    for a1 in a1_lo..a1_hi {
        let p0 = prior0[a1];
        for a2 in a2_lo..a2_hi {
            let p = (gl.gl(m, s, a1, a2) as f64) * p0 * prior1[a2];
            total += p;
            if p > best_p {
                best_p = p;
                best = (a1, a2);
            }
        }
    }
    if total <= 0.0 || !total.is_finite() {
        let mode0 = prior0
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1).then_with(|| y.0.cmp(&x.0)))
            .map_or(0u8, |(idx, _)| idx as u8);
        let mode1 = prior1
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1).then_with(|| y.0.cmp(&x.0)))
            .map_or(0u8, |(idx, _)| idx as u8);
        let d1 = if cur_a1 >= 0 { cur_a1 as u8 } else { mode0 };
        let d2 = if cur_a2 >= 0 { cur_a2 as u8 } else { mode1 };
        let sym_tie = (prior0[d1 as usize] * prior1[d2 as usize]
            - prior0[d2 as usize] * prior1[d1 as usize])
        .abs()
            <= 1e-6;
        return (d1, d2, sym_tie);
    }
    let sym_tie = (prior0[best.0] * prior1[best.1] - prior0[best.1] * prior1[best.0]).abs() <= 1e-6;
    (best.0 as u8, best.1 as u8, sym_tie)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{ChromIds, GlMatrix, HaplotypeMatrix, RefRecord, SampleTable};
    use std::io::Cursor;
    use std::sync::Arc;

    fn make_markers(specs: &[&[&str]]) -> Arc<MarkerTable> {
        let mut cids = ChromIds::new();
        let chr = cids.get_or_insert("1").unwrap();
        let mut mt = MarkerTable::new();
        for (m, alts) in specs.iter().enumerate() {
            mt.push(
                chr,
                ((m + 1) * 1_000) as u32,
                -1,
                &format!("m{m}"),
                "A",
                alts,
                None,
            )
            .unwrap();
        }
        Arc::new(mt)
    }

    fn make_uniform_gl(markers: Arc<MarkerTable>, n_samples: usize) -> GlMatrix {
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..markers.len() {
            let n_gt = markers.n_genotypes(m) as usize;
            let pls = vec![0u8; n_samples * n_gt];
            b.push_marker_pls(Some(&pls)).unwrap();
        }
        b.build().unwrap()
    }

    #[test]
    fn bit_hap_pool_roundtrip_and_match_bits() {
        // Mix mono (1), biallelic (2), triallelic (3), quadallelic (4), with >64 haps (70).
        let specs: [&[&str]; 4] = [&[], &["G"], &["G", "T"], &["G", "T", "C"]];
        let markers = make_markers(&specs);
        let n_samples = 35usize;
        let n_haps = n_samples * 2;
        let mut rng = BeagleRng::new(777);

        let mut raw = vec![vec![0u8; n_haps]; specs.len()];
        let mut records = Vec::with_capacity(specs.len());
        for (m, row) in raw.iter_mut().enumerate() {
            let na = markers.n_alleles(m) as usize;
            for v in row.iter_mut() {
                *v = if na == 1 { 0 } else { rng.next_usize(na) as u8 };
            }
            records.push(RefRecord::dense_from_alleles(na as u16, row));
        }
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let panel = RefPanel::new(markers.clone(), samples, records).unwrap();
        let ref_pool = BitHapPool::from_ref_panel(&panel);

        let pairs: Vec<HapPair> = (0..n_samples)
            .map(|s| {
                let a1: Vec<u8> = (0..specs.len()).map(|m| raw[m][2 * s]).collect();
                let a2: Vec<u8> = (0..specs.len()).map(|m| raw[m][2 * s + 1]).collect();
                HapPair::new(s, a1, a2)
            })
            .collect();
        let hap_pool = BitHapPool::from_hap_pairs(&markers, &pairs);

        let donors: Vec<u32> = (0..n_haps as u32).rev().collect();
        let mut out_ref = vec![0u8; n_haps];
        let mut out_hap = vec![0u8; n_haps];
        let mut bits_ref = vec![0u64; n_haps.div_ceil(64)];
        let mut bits_hap = vec![0u64; n_haps.div_ceil(64)];

        for m in 0..specs.len() {
            assert_eq!(ref_pool.n_alleles(m), hap_pool.n_alleles(m));
            assert_eq!(ref_pool.is_biallelic(m), m == 1);
            ref_pool.fill_marker_alleles(m, &donors, &mut out_ref);
            hap_pool.fill_marker_alleles(m, &donors, &mut out_hap);
            assert_eq!(out_ref, out_hap);
            for (j, &h) in donors.iter().enumerate() {
                assert_eq!(out_ref[j], raw[m][h as usize]);
                assert_eq!(ref_pool.allele(m, h as usize), raw[m][h as usize]);
            }
            for target_al in 0..=(markers.n_alleles(m) as u8) {
                ref_pool.fill_marker_match_bits(m, &donors, target_al, &mut bits_ref);
                hap_pool.fill_marker_match_bits(m, &donors, target_al, &mut bits_hap);
                assert_eq!(bits_ref, bits_hap);
                for (j, &h) in donors.iter().enumerate() {
                    let got = (bits_ref[j >> 6] >> (j & 63)) & 1;
                    let exp = u64::from(raw[m][h as usize] == target_al);
                    assert_eq!(got, exp, "m={m} al={target_al} j={j}");
                }
                // Trailing bits above n_haps must be zero.
                let tail_unused = bits_ref[bits_ref.len() - 1] & !tail_mask_u64(n_haps);
                assert_eq!(tail_unused, 0);
            }
        }
    }

    #[test]
    fn donor_plan_excludes_self_and_offspring_and_is_thread_deterministic() {
        let specs: Vec<&[&str]> = vec![&["G"]; 160];
        let markers = make_markers(&specs);
        let n_samples = 24usize;
        let mut rng = BeagleRng::new(1234);

        let pairs: Vec<HapPair> = (0..n_samples)
            .map(|s| {
                let a1: Vec<u8> = (0..specs.len()).map(|_| rng.next_usize(2) as u8).collect();
                let a2: Vec<u8> = (0..specs.len()).map(|_| rng.next_usize(2) as u8).collect();
                HapPair::new(s, a1, a2)
            })
            .collect();
        // Make offspring S1 and S2 exact copies of father S0 so PBWT puts them at rank 1!
        let mut pairs = pairs;
        pairs[1] = HapPair::new(1, pairs[0].alleles1.clone(), pairs[0].alleles2.clone());
        pairs[2] = HapPair::new(2, pairs[0].alleles1.clone(), pairs[0].alleles2.clone());

        let gl = make_uniform_gl(markers.clone(), n_samples);
        let gl_view = GlView::new(&gl);
        let ped = Pedigree::from_reader(
            gl.samples(),
            Cursor::new("F1 S1 S0 0\nF1 S2 0 S0\n"),
        )
        .unwrap();
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);

        let p1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| PbwtDonorPlan::build(&pool, n_samples, &gl_view, false, &ped, 16, 42));
        let p4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| PbwtDonorPlan::build(&pool, n_samples, &gl_view, false, &ped, 16, 42));
        assert_eq!(p1.offsets, p4.offsets);
        assert_eq!(p1.donors, p4.donors);

        for c in 0..2 {
            let d0 = p1.donors(0, c);
            assert_eq!(d0.len(), 16);
            for &h in d0 {
                let s = (h as usize) >> 1;
                assert!(s != 0 && s != 1 && s != 2, "leaked self/offspring hap {h}");
            }
        }
        // Edge case: n_targ == 1 ref-free yields empty donors.
        let gl1 = make_uniform_gl(markers.clone(), 1);
        let p_solo = PbwtDonorPlan::build(
            &BitHapPool::from_hap_pairs(&markers, &[pairs[0].clone()]),
            1,
            &GlView::new(&gl1),
            false,
            &Pedigree::unrelated(1),
            16,
            42,
        );
        assert!(p_solo.donors(0, 0).is_empty());
        assert!(p_solo.donors(0, 1).is_empty());
    }

    #[test]
    fn donor_plan_two_sided_tie_break_and_rare_injection() {
        let n_markers = 200usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 90usize; // 180 haps -> rare_mac_cap = max(ceil(1.8), 5) = 5
        let mut rng = BeagleRng::new(999);

        let base_hap: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut pairs: Vec<HapPair> = Vec::with_capacity(n_samples);
        // Sample 0 copy 0 is query; copy 1 is random background.
        let s0_a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        pairs.push(HapPair::new(0, base_hap.clone(), s0_a2));

        // Samples 1..85: match base_hap on 0..100 (ROH plateau) and diverge on 100..200.
        for s in 1..85 {
            let mut h1 = base_hap.clone();
            let mut h2 = base_hap.clone();
            for m in 100..n_markers {
                h1[m] = 1 - base_hap[m];
                h2[m] = 1 - base_hap[m];
            }
            pairs.push(HapPair::new(s, h1, h2));
        }
        // Sample 85 copy 0: true two-sided IBD donor matching all 200 markers!
        let rand_other: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        pairs.push(HapPair::new(85, base_hap.clone(), rand_other.clone()));

        // Make marker 150 a rare ALT site (MAC=1 carried only by sample 89 copy 0,
        // who is unrelated everywhere else).
        for s in 86..n_samples {
            let mut h1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            let mut h2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            h1[150] = 0;
            h2[150] = 0;
            pairs.push(HapPair::new(s, h1, h2));
        }
        for s in 0..86 {
            pairs[s].alleles1[150] = 0;
            pairs[s].alleles2[150] = 0;
        }
        pairs[89].alleles1[150] = 1;

        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            if m == 150 {
                // Give sample 0 non-ref support: PL = [20, 0, 40] -> PL(0,0) = 20 > 3.
                pls[0] = 20;
                pls[1] = 0;
                pls[2] = 40;
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = gl_b.build().unwrap();
        let gl_view = GlView::new(&gl);
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let plan = PbwtDonorPlan::build(
            &pool,
            n_samples,
            &gl_view,
            false,
            &Pedigree::unrelated(n_samples),
            16,
            -99999,
        );
        let d0 = plan.donors(0, 0);
        assert_eq!(d0.len(), 16);
        assert_eq!(d0[0], 85 * 2, "two-sided IBD donor must rank first, got {d0:?}");
        assert!(
            d0.contains(&(89 * 2)),
            "rare ALT carrier must be injected when PL(0,0) > 3, got {d0:?}"
        );
    }

    #[test]
    fn ref_chunk_donor_plan_matches_full_ref_and_handles_edges() {
        let n_markers = 120usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_ref_samples = 40usize; // 80 haps (> 64 words boundary)
        let n_ref_haps = n_ref_samples * 2;
        let mut rng = BeagleRng::new(555);
        let mut records = Vec::with_capacity(n_markers);
        let mut ref_cols = vec![vec![0u8; n_ref_haps]; n_markers];
        for col in ref_cols.iter_mut() {
            for v in col.iter_mut() {
                *v = rng.next_usize(2) as u8;
            }
            records.push(RefRecord::dense_from_alleles(2, col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let ref_panel = RefPanel::new(markers.clone(), ref_samples, records).unwrap();
        let ref_pool = BitHapPool::from_ref_panel(&ref_panel);

        let n_targ = 6usize;
        let mut targ_haps: Vec<HapPair> = Vec::with_capacity(n_targ);
        for s in 0..n_targ {
            // Exact match to ref hap (s * 5) with 1 error at marker 60.
            let donor = (s * 5) % n_ref_haps;
            let a1: Vec<u8> = (0..n_markers)
                .map(|m| {
                    let a = ref_cols[m][donor];
                    if m == 60 { 1 - a } else { a }
                })
                .collect();
            let a2: Vec<u8> = (0..n_markers).map(|m| ref_cols[m][(donor + 1) % n_ref_haps]).collect();
            targ_haps.push(HapPair::new(s, a1, a2));
        }
        let gl = make_uniform_gl(markers.clone(), n_targ);
        let gl_view = GlView::new(&gl);

        let full = PbwtDonorPlan::build_for_ref_chunk(&ref_pool, &targ_haps, 0..n_targ, &gl_view, 12, 17);
        let chunk = PbwtDonorPlan::build_for_ref_chunk(
            &ref_pool,
            &targ_haps[2..5],
            2..5,
            &gl_view,
            12,
            17,
        );
        for ls in 0..3 {
            let gs = 2 + ls;
            assert_eq!(chunk.donors(ls, 0), full.donors(gs, 0));
            assert_eq!(chunk.donors(ls, 1), full.donors(gs, 1));
            let expected_donor = ((gs * 5) % n_ref_haps) as u32;
            assert!(
                chunk.donors(ls, 0).contains(&expected_donor),
                "missing error-bridged ref donor {expected_donor} in {:?}",
                chunk.donors(ls, 0)
            );
        }

        // Empty edge cases
        let empty = PbwtDonorPlan::build_for_ref_chunk(&ref_pool, &[], 0..0, &gl_view, 8, 17);
        assert_eq!(empty.n_targ(), 0);
        let zero_k = PbwtDonorPlan::build_for_ref_chunk(&ref_pool, &targ_haps, 0..n_targ, &gl_view, 0, 17);
        assert!(zero_k.donors(0, 0).is_empty());
    }

    #[test]
    fn init_haps_from_gl_pbwt_preserves_overlap_and_gtgl() {
        let n_markers = 20usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 8usize;
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples.clone(), true);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            for s in 0..n_samples {
                // Confident hom calls for s >= 1; ambiguous for s == 0 at m >= 12.
                if s == 0 && m >= 12 {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 0;
                } else if (m + s) % 2 == 0 {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 60;
                } else {
                    pls[s * 3] = 60;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 0;
                }
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
            if m == 8 {
                // Unphased gtgl het on sample 0: must preserve unordered {0, 1}.
                gl_b.set_gt(m, 0, 0, 1, false);
            }
        }
        let gl = gl_b.build().unwrap();

        // Overlap on markers 0..4 with fixed phased het (1|0) for sample 0 at marker 2.
        let ov_markers = make_markers(&specs[..4]);
        let mut ov_alleles = vec![0u8; 4 * n_samples * 2];
        for m in 0..4 {
            for s in 0..n_samples {
                ov_alleles[m * 2 * n_samples + 2 * s] = u8::from(m == 2 && s == 0);
                ov_alleles[m * 2 * n_samples + 2 * s + 1] = 0;
            }
        }
        let ov = HaplotypeMatrix::from_phased_alleles(ov_markers, samples, &ov_alleles).unwrap();
        let gl_view = GlView::new(&gl).with_overlap(Some(&ov));

        let init = init_haps_from_gl_pbwt(&gl_view, None, &Pedigree::unrelated(n_samples), 99);
        assert_eq!(init.len(), n_samples);
        assert_eq!((init[0].alleles1[2], init[0].alleles2[2]), (1, 0));
        assert_ne!(init[0].alleles1[8], init[0].alleles2[8]);
        // Confident homs at m=5 for s=1..n_samples must be exact.
        for s in 1..n_samples {
            let exp = u8::from((5 + s) % 2 != 0);
            assert_eq!((init[s].alleles1[5], init[s].alleles2[5]), (exp, exp));
        }
    }

    #[test]
    fn from_hap_pairs_and_ref_pools_target_and_ref_with_lso() {
        let n_markers = 160usize;
        let specs: Vec<&[&str]> = (0..n_markers)
            .map(|m| if m % 37 == 0 { &["G", "T"][..] } else { &["G"][..] })
            .collect();
        let markers = make_markers(&specs);
        let n_targ = 10usize;
        let n_ref = 20usize;
        let mut rng = BeagleRng::new(202612);

        let mut pairs: Vec<HapPair> = (0..n_targ)
            .map(|s| {
                let a1: Vec<u8> = (0..n_markers)
                    .map(|m| rng.next_usize(markers.n_alleles(m) as usize) as u8)
                    .collect();
                let a2: Vec<u8> = (0..n_markers)
                    .map(|m| rng.next_usize(markers.n_alleles(m) as usize) as u8)
                    .collect();
                HapPair::new(s, a1, a2)
            })
            .collect();

        // Offspring S1 matches parent S0 (must be excluded); target S2 matches S0 (allowed);
        // ref hap 5 (global hap 2*n_targ + 5) matches S0 copy 1 identically (must be selected!).
        pairs[1] = HapPair::new(1, pairs[0].alleles1.clone(), pairs[0].alleles2.clone());
        pairs[2] = HapPair::new(2, pairs[0].alleles1.clone(), pairs[2].alleles2.clone());

        let n_ref_haps = n_ref * 2;
        let mut records = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let na = markers.n_alleles(m) as usize;
            let mut col: Vec<u8> = (0..n_ref_haps).map(|_| rng.next_usize(na) as u8).collect();
            col[5] = pairs[0].alleles2[m];
            records.push(RefRecord::dense_from_alleles(na as u16, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let ref_panel = RefPanel::new(markers.clone(), ref_samples, records).unwrap();

        let combined = BitHapPool::from_hap_pairs_and_ref(&markers, &pairs, &ref_panel);
        assert_eq!(combined.n_haps(), 2 * n_targ + n_ref_haps);
        for m in 0..n_markers {
            assert_eq!(combined.allele(m, 0), pairs[0].alleles1[m]);
            assert_eq!(combined.allele(m, 1), pairs[0].alleles2[m]);
            assert_eq!(combined.allele(m, 2 * n_targ + 5), ref_panel.allele(m, 5));
        }

        let gl = make_uniform_gl(markers.clone(), n_targ);
        let ped = Pedigree::from_reader(gl.samples(), Cursor::new("F1 S1 S0 0\n")).unwrap();
        let plan = PbwtDonorPlan::build(&combined, n_targ, &GlView::new(&gl), false, &ped, 16, 7);
        assert_eq!(plan.n_targ(), n_targ);

        let d0 = plan.donors(0, 0);
        let d1 = plan.donors(0, 1);
        assert!(d0.contains(&(2 * 2)), "target peer hap 4 missing from {d0:?}");
        assert!(
            d1.contains(&((2 * n_targ + 5) as u32)),
            "ref donor hap missing from {d1:?}"
        );
        for &h in d0.iter().chain(d1.iter()) {
            let hu = h as usize;
            assert!(hu != 0 && hu != 1 && hu != 2 && hu != 3, "leaked self/offspring {h}");
        }
    }

    #[test]
    fn donor_plan_build_range_restricts_info_and_rare_sites() {
        let n_markers = 300usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 40usize;
        let mut rng = BeagleRng::new(314159);

        let base_a: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut pairs: Vec<HapPair> = Vec::with_capacity(n_samples);
        pairs.push(HapPair::new(0, base_a.clone(), base_a.clone()));
        // Sample 1 copy 0 matches sample 0 strictly on [0..150) (opposite on [150..300)).
        let s1_a1: Vec<u8> = (0..n_markers)
            .map(|m| if m < 150 { base_a[m] } else { 1 - base_a[m] })
            .collect();
        let rand_b: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        pairs.push(HapPair::new(1, s1_a1, rand_b.clone()));
        // Sample 2 copy 0 matches sample 0 strictly on [150..300) (opposite on [0..150)).
        let s2_a1: Vec<u8> = (0..n_markers)
            .map(|m| if m >= 150 { base_a[m] } else { 1 - base_a[m] })
            .collect();
        pairs.push(HapPair::new(2, s2_a1, rand_b));

        for s in 3..n_samples {
            let a1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            let a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            pairs.push(HapPair::new(s, a1, a2));
        }

        // Rare ALT (MAC=1) strictly at marker 250 on sample 39 copy 0.
        for hp in &mut pairs {
            hp.alleles1[250] = 0;
            hp.alleles2[250] = 0;
        }
        pairs[39].alleles1[250] = 1;

        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            if m == 250 {
                pls[0] = 20;
                pls[1] = 0;
                pls[2] = 40;
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = gl_b.build().unwrap();
        let gl_view = GlView::new(&gl);
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let ped = Pedigree::unrelated(n_samples);

        let left = PbwtDonorPlan::build_range(&pool, 0..150, n_samples, &gl_view, false, &ped, 16, 11);
        assert_eq!(left.donors(0, 0)[0], 2, "left range must rank S1h0 first");
        assert!(
            !left.donors(0, 0).contains(&(39 * 2)),
            "marker 250 outside 0..150 must not inject S39h0"
        );

        let right =
            PbwtDonorPlan::build_range(&pool, 150..300, n_samples, &gl_view, false, &ped, 16, 11);
        assert_eq!(right.donors(0, 0)[0], 4, "right range must rank S2h0 first");
        assert!(
            right.donors(0, 0).contains(&(39 * 2)),
            "marker 250 inside 150..300 must inject S39h0"
        );

        // Out-of-bounds end clamps safely; empty range yields deterministic backfill without panic.
        let empty = PbwtDonorPlan::build_range(&pool, 200..200, n_samples, &gl_view, false, &ped, 8, 11);
        assert_eq!(empty.donors(0, 0).len(), 8);
    }

    #[test]
    fn ref_chunk_donor_plan_range_restricts_markers() {
        let n_markers = 240usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_ref = 36usize;
        let n_ref_haps = n_ref * 2;
        let mut rng = BeagleRng::new(271828);

        let query_a: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let query_b: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut records = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let mut col: Vec<u8> = (0..n_ref_haps).map(|_| rng.next_usize(2) as u8).collect();
            // Ref hap 3 matches strictly on [60..180); ref hap 7 matches strictly outside [60..180).
            col[3] = if (60..180).contains(&m) {
                query_a[m]
            } else {
                1 - query_a[m]
            };
            col[7] = if (60..180).contains(&m) {
                1 - query_a[m]
            } else {
                query_a[m]
            };
            // Rare ALT strictly at marker 20 (outside [60..180)) on ref hap 71; force hap 71
            // opposite to query_a inside [60..180) so it cannot enter via random PBWT matches.
            if m == 20 {
                col.fill(0);
                col[71] = 1;
            } else if (60..180).contains(&m) {
                col[71] = 1 - query_a[m];
            }
            records.push(RefRecord::dense_from_alleles(2, &col));
        }
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let ref_panel = RefPanel::new(markers.clone(), ref_samples, records).unwrap();
        let ref_pool = BitHapPool::from_ref_panel(&ref_panel);

        let n_targ = 3usize;
        let targ_haps = vec![
            HapPair::new(0, query_b.clone(), query_b.clone()),
            HapPair::new(1, query_a.clone(), query_b.clone()),
            HapPair::new(2, query_b.clone(), query_b),
        ];
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_targ).map(|i| format!("T{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_targ * 3];
            if m == 20 {
                // Sample 1 has PL(0,0) = 20 > 10 at m=20 (outside 60..180).
                pls[3] = 20;
                pls[4] = 0;
                pls[5] = 40;
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = gl_b.build().unwrap();
        let gl_view = GlView::new(&gl);

        let plan_sub = PbwtDonorPlan::build_for_ref_chunk_range(
            &ref_pool,
            60..180,
            &targ_haps[1..2],
            1..2,
            &gl_view,
            16,
            23,
        );
        let plan_full = PbwtDonorPlan::build_for_ref_chunk_range(
            &ref_pool,
            60..180,
            &targ_haps,
            0..n_targ,
            &gl_view,
            16,
            23,
        );
        assert_eq!(plan_sub.donors(0, 0), plan_full.donors(1, 0));
        assert_eq!(plan_sub.donors(0, 0)[0], 3, "range 60..180 must rank ref hap 3 first");
        assert!(
            !plan_sub.donors(0, 0).contains(&71),
            "rare carrier at m=20 outside 60..180 must not be injected"
        );
        let plan_all = PbwtDonorPlan::build_for_ref_chunk_range(
            &ref_pool,
            0..n_markers,
            &targ_haps[1..2],
            1..2,
            &gl_view,
            16,
            23,
        );
        assert!(
            plan_all.donors(0, 0).contains(&71),
            "rare carrier at m=20 inside 0..n_markers must be injected"
        );
    }

    #[test]
    fn init_haps_from_gl_pbwt_bayesian_gl_prior_and_flat_pbwt() {
        // 1) Solo sample with flat PL=[0,0,0] uses deterministic-per-seed HWE draw in the
        //    reverse pass (preventing all-REF collapse when no PBWT neighbors exist).
        let specs: Vec<&[&str]> = vec![&["G"]; 6];
        let markers = make_markers(&specs);
        let gl1 = make_uniform_gl(markers.clone(), 1);
        let ped1 = Pedigree::unrelated(1);
        let a = init_haps_from_gl_pbwt(&GlView::new(&gl1), None, &ped1, 1);
        let a2 = init_haps_from_gl_pbwt(&GlView::new(&gl1), None, &ped1, 1);
        let b = init_haps_from_gl_pbwt(&GlView::new(&gl1), None, &ped1, 987654321);
        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert!(a[0].alleles1.iter().chain(a[0].alleles2.iter()).all(|&v| v <= 1));
        assert!(b[0].alleles1.iter().chain(b[0].alleles2.iter()).all(|&v| v <= 1));

        // 2) Informative weak PL=[0, 5, 30] (GQ=5 < 10) at skewed freq combines GL * PBWT-prior
        //    to yield het {0,1} rather than blindly overriding with HWE (0,0) or flat neighbor (1,1),
        //    whereas strictly flat PL=[0,0,0] is imputed as (1,1) from the longer PBWT match.
        let n_markers = 8usize;
        let specs8: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers8 = make_markers(&specs8);
        let n_samples = 20usize;
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers8.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            for s in 0..n_samples {
                if s == 0 && m == 4 {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 0;
                } else if s == 0 && m == 5 {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 5;
                    pls[s * 3 + 2] = 30;
                } else if s <= 4 {
                    pls[s * 3] = 60;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 0;
                } else {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 60;
                }
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl8 = gl_b.build().unwrap();
        let init = init_haps_from_gl_pbwt(
            &GlView::new(&gl8),
            None,
            &Pedigree::unrelated(n_samples),
            42,
        );
        // Flat PL=[0,0,0] at m=4 imputed from longer matching PBWT neighbors (1/1).
        assert_eq!((init[0].alleles1[4], init[0].alleles2[4]), (1, 1));
        // Informative GQ<10 PL=[0,5,30] at m=5 yields het {0,1} via Bayesian GL * PBWT-prior.
        let mut gt5 = [init[0].alleles1[5], init[0].alleles2[5]];
        gt5.sort_unstable();
        assert_eq!(gt5, [0, 1]);
    }

    #[test]
    fn step_mosaic_plan_and_buffer_exclude_self_offspring_splice_inject_rare_and_are_deterministic() {
        let n_markers = 600usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 60usize; // 120 haps > MOSAIC_FULL_POOL_MAX (96)
        let mut rng = BeagleRng::new(161803);

        let base_a: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let base_b: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut pairs: Vec<HapPair> = Vec::with_capacity(n_samples);
        pairs.push(HapPair::new(0, base_a.clone(), base_b.clone()));
        // Sample 1 is pedigree offspring of sample 0, sharing exact base_a/base_b.
        pairs.push(HapPair::new(1, base_a.clone(), base_b.clone()));
        // Sample 2 copy 0 matches base_a strictly on [0..300) (opposite on [300..600)).
        let s2_a1: Vec<u8> = (0..n_markers)
            .map(|m| if m < 300 { base_a[m] } else { 1 - base_a[m] })
            .collect();
        let s2_a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        pairs.push(HapPair::new(2, s2_a1.clone(), s2_a2));
        // Sample 3 copy 0 matches base_a strictly on [300..600) (opposite on [0..300)).
        let s3_a1: Vec<u8> = (0..n_markers)
            .map(|m| if m >= 300 { base_a[m] } else { 1 - base_a[m] })
            .collect();
        let s3_a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        pairs.push(HapPair::new(3, s3_a1.clone(), s3_a2));

        for s in 4..n_samples {
            let a1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            let a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            pairs.push(HapPair::new(s, a1, a2));
        }

        // Rare MAC=1 ALT at m=400 on sample 59 copy 0, sharing a local flank with base_a
        // so it satisfies `best_fl >= weak_fl_min` instead of splicing an unrelated haplotype.
        for hp in &mut pairs {
            hp.alleles1[400] = 0;
            hp.alleles2[400] = 0;
        }
        for m in 380..420 {
            pairs[59].alleles1[m] = base_a[m];
        }
        pairs[59].alleles1[400] = 1;

        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            if m == 400 {
                // Sample 0 has PL(0,0)=20 >= 10 -> triggers rare carrier injection.
                pls[0] = 20;
                pls[1] = 0;
                pls[2] = 40;
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = gl_b.build().unwrap();
        let gl_view = GlView::new(&gl);
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let ped = Pedigree::from_reader(gl.samples(), Cursor::new("F1 S1 S0 0\n")).unwrap();

        let build_and_sample = |threads: usize| {
            let tp = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            tp.install(|| {
                let plan = PbwtStepMosaicPlan::build(&pool, n_samples, &gl_view, false, &ped, 42);
                let mut mb = MosaicBuffer::new(16, n_markers, pool.n_haps);
                let n_comp =
                    mb.build_sample_mosaic(&pool, &plan, &gl_view, 0, 0, &ped, false, 16);
                let flat: Vec<Vec<u8>> = (0..n_markers)
                    .map(|m| mb.marker_alleles(m, n_comp).to_vec())
                    .collect();
                (plan, n_comp, flat)
            })
        };

        let (plan1, n_comp1, mat1) = build_and_sample(1);
        let (plan4, n_comp4, mat4) = build_and_sample(4);
        assert_eq!(n_comp1, n_comp4);
        assert_eq!(n_comp1, 16);
        assert_eq!(plan1.step_starts(), plan4.step_starts());
        assert_eq!(mat1, mat4, "t=1 vs t=4 mosaic must be bit-exact");

        // Self (0, 1) and pedigree offspring (2, 3) must be excluded at every step.
        assert!(plan1.n_steps() >= 4);
        for step in 0..plan1.n_steps() {
            for copy in 0..2 {
                for &h in plan1.step_neighbors(0, copy, step) {
                    assert!(
                        h > 3,
                        "self/offspring hap {h} leaked at copy={copy} step={step}"
                    );
                }
            }
        }
        // Sample 2 (left match) and sample 3 (right match) must appear in the composite mosaic.
        assert!(
            (0..n_comp1).any(|j| (0..120).all(|m| mat1[m][j] == s2_a1[m])),
            "left match (sample 2 copy 0) must be present on [0..120)"
        );
        assert!(
            (0..n_comp1).any(|j| (480..n_markers).all(|m| mat1[m][j] == s3_a1[m])),
            "right match (sample 3 copy 0) must be present on [480..600)"
        );
        // Rare ALT carrier at m=400 must be injected.
        assert!(
            mat1[400].contains(&1),
            "rare ALT carrier at m=400 must be injected into mosaic"
        );
    }

    #[test]
    fn step_mosaic_plan_ref_chunk_full_pool_and_parity() {
        let n_markers = 400usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let mut rng = BeagleRng::new(98765);

        // 1) Small ref panel (60 haps <= MOSAIC_FULL_POOL_MAX) uses direct full eligible pool.
        let n_ref_small = 30usize;
        let recs_small: Vec<RefRecord> = (0..n_markers)
            .map(|_| {
                let col: Vec<u8> = (0..n_ref_small * 2)
                    .map(|_| rng.next_usize(2) as u8)
                    .collect();
                RefRecord::dense_from_alleles(2, &col)
            })
            .collect();
        let ref_s_small = Arc::new(
            SampleTable::all_diploid((0..n_ref_small).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let rp_small = RefPanel::new(markers.clone(), ref_s_small, recs_small).unwrap();
        let pool_small = BitHapPool::from_ref_panel(&rp_small);

        let n_targ = 3usize;
        let targ_haps: Vec<HapPair> = (0..n_targ)
            .map(|s| {
                let a1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
                let a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
                HapPair::new(s, a1, a2)
            })
            .collect();
        let t_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ).map(|i| format!("T{i}")).collect()).unwrap(),
        );
        let gl = make_uniform_gl_with_samples(markers.clone(), t_samples);
        let gl_view = GlView::new(&gl);
        let ped = Pedigree::unrelated(n_targ);

        let plan_small =
            PbwtStepMosaicPlan::build_for_ref_chunk(&pool_small, &targ_haps, 0..n_targ, &gl_view, 7);
        let mut mb_small = MosaicBuffer::new(64, n_markers, pool_small.n_haps);
        let n_comp_small =
            mb_small.build_sample_mosaic(&pool_small, &plan_small, &gl_view, 1, 1, &ped, true, 64);
        assert_eq!(n_comp_small, n_ref_small * 2);
        for m in [0, 100, 399] {
            let row = mb_small.marker_alleles(m, n_comp_small);
            for (h, &al) in row.iter().enumerate() {
                assert_eq!(al, pool_small.allele(m, h));
            }
        }

        // 2) Larger ref panel (120 haps > 96): chunk slice matches full build_for_ref_chunk.
        let n_ref_lg = 60usize;
        let recs_lg: Vec<RefRecord> = (0..n_markers)
            .map(|_| {
                let col: Vec<u8> = (0..n_ref_lg * 2)
                    .map(|_| rng.next_usize(2) as u8)
                    .collect();
                RefRecord::dense_from_alleles(2, &col)
            })
            .collect();
        let ref_s_lg = Arc::new(
            SampleTable::all_diploid((0..n_ref_lg).map(|i| format!("L{i}")).collect()).unwrap(),
        );
        let rp_lg = RefPanel::new(markers, ref_s_lg, recs_lg).unwrap();
        let pool_lg = BitHapPool::from_ref_panel(&rp_lg);

        let plan_full =
            PbwtStepMosaicPlan::build_for_ref_chunk(&pool_lg, &targ_haps, 0..n_targ, &gl_view, 19);
        let plan_sub = PbwtStepMosaicPlan::build_for_ref_chunk(
            &pool_lg,
            &targ_haps[1..2],
            1..2,
            &gl_view,
            19,
        );
        assert_eq!(plan_full.n_steps(), plan_sub.n_steps());
        for step in 0..plan_full.n_steps() {
            for copy in 0..2 {
                assert_eq!(
                    plan_full.step_neighbors(1, copy, step),
                    plan_sub.step_neighbors(0, copy, step)
                );
            }
        }
    }

    fn make_uniform_gl_with_samples(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
    ) -> GlMatrix {
        let n_samples = samples.len();
        let mut b = GlMatrix::builder(markers.clone(), samples, false);
        let pls = vec![0u8; n_samples * 3];
        for _ in 0..markers.len() {
            b.push_marker_pls(Some(&pls)).unwrap();
        }
        b.build().unwrap()
    }

    #[test]
    fn bit_hap_pool_ref_flags_and_tie_break_prefers_ref() {
        let n_markers = 64usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let mut rng = BeagleRng::new(4242);
        let base: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let pairs = vec![
            HapPair::new(0, base.clone(), base.clone()),
            HapPair::new(1, base.clone(), base.clone()),
        ];
        let recs: Vec<RefRecord> = (0..n_markers)
            .map(|m| RefRecord::dense_from_alleles(2, &[base[m], base[m]]))
            .collect();
        let ref_s = Arc::new(SampleTable::all_diploid(vec!["R0".into()]).unwrap());
        let rp = RefPanel::new(markers.clone(), ref_s, recs).unwrap();
        let pool = BitHapPool::from_hap_pairs_and_ref(&markers, &pairs, &rp);
        assert_eq!(pool.n_haps(), 6);
        assert_eq!(pool.n_ref_haps(), 2);
        for h in 0..4 {
            assert!(!pool.is_ref_hap(h));
        }
        for h in 4..6 {
            assert!(pool.is_ref_hap(h));
        }

        // Short accidental IBS ties (< Erdős–Rényi L_IBD = 16) prefer ref haps (4,5);
        // long IBD plateaus (>= L_IBD) are exchangeable and step-invariant across steps 0 and 5.
        let ckpt = BiCheckpoint {
            m_info: 0,
            a: vec![0, 2, 3, 4, 5],
            d: vec![0, 0, 0, 0, 0],
            inv_a: vec![],
        };
        let mut eligible = Vec::new();
        let mut tie_scored = Vec::new();
        let mut picked_short = Vec::new();
        select_step_neighbors::<true>(
            &ckpt,
            -1,
            1,
            i32::MAX,
            0,
            2,
            7,
            0,
            0,
            0,
            4,
            PbwtSpanPolicy::default_exact(),
            &[0, 1],
            |_, _, prim| prim + 5,
            &mut eligible,
            &mut tie_scored,
            &mut picked_short,
        );
        assert_eq!(picked_short.len(), 2);
        assert!(
            picked_short.iter().all(|&(h, _)| h >= 4),
            "short match below L_IBD should prefer ref haps, got {picked_short:?}"
        );

        let mut picked_a = Vec::new();
        let mut picked_b = Vec::new();
        select_step_neighbors::<true>(
            &ckpt,
            -1,
            1,
            i32::MAX,
            0,
            2,
            7,
            5,
            0,
            0,
            4,
            PbwtSpanPolicy::default_exact(),
            &[0, 1],
            |_, _, prim| prim + 30,
            &mut eligible,
            &mut tie_scored,
            &mut picked_a,
        );
        select_step_neighbors::<true>(
            &ckpt,
            -1,
            1,
            i32::MAX,
            0,
            2,
            7,
            5,
            0,
            0,
            4,
            PbwtSpanPolicy::default_exact(),
            &[0, 1],
            |_, _, prim| prim + 30,
            &mut eligible,
            &mut tie_scored,
            &mut picked_b,
        );
        assert_eq!(picked_a.len(), 2);
        assert_eq!(picked_a, picked_b, "same step must be deterministic");
        let mut saw_targ = false;
        let mut saw_ref = false;
        for step in 0..8 {
            let mut picked_s = Vec::new();
            select_step_neighbors::<true>(
                &ckpt,
                -1,
                1,
                i32::MAX,
                0,
                2,
                7,
                step,
                0,
                0,
                4,
                PbwtSpanPolicy::default_exact(),
                &[0, 1],
                |_, _, prim| prim + 30,
                &mut eligible,
                &mut tie_scored,
                &mut picked_s,
            );
            for &(h, _) in &picked_s {
                assert!((2..=5).contains(&h));
                if h < 4 {
                    saw_targ = true;
                } else {
                    saw_ref = true;
                }
            }
        }
        assert!(
            saw_targ && saw_ref,
            "rotating step on long IBD plateau must sample both target and ref haps"
        );
    }

    #[test]
    fn gapped1_spans_and_two_plateau_subclade_recover_homopolymer_founder_branch() {
        // 40 informative markers in 1 u64 word.
        let n_info = 40usize;
        let info = InfoFeatures {
            info_markers: (0..n_info).collect(),
            info_alleles: vec![1u8; n_info],
            col_multi_slot: vec![u32::MAX; n_info],
            multi_col_words: Vec::new(),
            n_info_words: 1,
            last_info_mask: tail_mask_u64(n_info),
            // Hap 0: all 0s (clean exact clone)
            // Hap 1: single homopolymer/homoplasy flip at m=25 (matches 0..24 and 26..39)
            // Hap 2: unrelated (flips every marker >= 20)
            hap_info_bits: vec![
                0u64,
                1u64 << 25,
                ((1u64 << 20) - 1) << 20,
            ],
            rare_sites: Vec::new(),
        };
        let q_bits = [0u64];
        // Forward from m_end=39: hap 1 has len0=14 (26..39) + len1=25 (0..24) - 4 = 35
        assert_eq!(info.gapped1_fwd_span(39, &q_bits, 0), 40);
        assert_eq!(info.gapped1_fwd_span(39, &q_bits, 1), 35);
        assert_eq!(info.gapped1_fwd_span(39, &q_bits, 2), 0);
        // Backward from m_start=0: hap 1 has len0=25 (0..24) + len1=14 (26..39) - 4 = 35
        assert_eq!(info.gapped1_bwd_span(0, &q_bits, 0), 40);
        assert_eq!(info.gapped1_bwd_span(0, &q_bits, 1), 35);
        assert_eq!(info.gapped1_bwd_span(0, &q_bits, 2), 20);
        // Flanking match across m=30 bridges the blip at m=25 for hap 1:
        // left = 4 (26..29) + 25 (0..24) - 4 = 25, right = 10 (30..39), total = 35.
        assert_eq!(info.flanking_match_len(30, &q_bits, 1), 35);

        // Two-plateau pooling: at fwd checkpoint m_info=30, target clones (0, 1) sit in
        // plateau 0 (d=2, primary_len=29), while clean ref founder branch (hap 2, 1 mismatch
        // at m=20) sits in plateau 1 (d=21, primary_len=10). With quota=2 and targ_info_weight=0.335,
        // ref branch (hap 2) outranks short 1x target clones once scored across both plateaus!
        let ckpt = BiCheckpoint {
            m_info: 30,
            a: vec![0, 1, 2],
            d: vec![21, 2, 2],
            inv_a: vec![],
        };
        let mut eligible = Vec::new();
        let mut tie_scored = Vec::new();
        let mut picked = Vec::new();
        select_step_neighbors::<true>(
            &ckpt,
            0,
            1,
            21,
            2,
            2,
            17,
            0,
            0,
            0,
            2,
            PbwtSpanPolicy::from_targ_weight(0.335),
            &[],
            |h, _bd, prim| if h == 2 { prim + 20 } else { prim + 1 },
            &mut eligible,
            &mut tie_scored,
            &mut picked,
        );
        assert_eq!(picked.len(), 2);
        assert!(
            picked.iter().any(|&(h, _)| h == 2),
            "two-plateau pooling must recover ref founder branch (hap 2), got {picked:?}"
        );
        assert_eq!(picked[0].0, 2, "ref founder branch should outrank weighted 1x target clones");
    }

    #[test]
    fn init_haps_hwe_em_1x_af_and_uses_weak_gq_neighbors() {
        // 1) Biased 1x PLs: 70 samples PL=[0,3,255] (1x REF read), 20 samples PL=[255,3,0] (1x ALT),
        //    10 samples PL=[255,0,255] (het). 6-iter HWE-EM must recover lower ALT weight & e_single > 0.
        let n_markers = 6usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 100usize;
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for _ in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            for s in 0..n_samples {
                if s < 70 {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 3;
                    pls[s * 3 + 2] = 255;
                } else if s < 90 {
                    pls[s * 3] = 255;
                    pls[s * 3 + 1] = 3;
                    pls[s * 3 + 2] = 0;
                } else {
                    pls[s * 3] = 255;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 255;
                }
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl1x = gl_b.build().unwrap();
        let (haps1x, mean_e, f_obs) = init_haps_from_gl_pbwt_with_stats(
            &GlView::new(&gl1x),
            None,
            &Pedigree::unrelated(n_samples),
            13,
        );
        assert!(f_obs > 0.02 && f_obs < 0.9, "unexpected 1x f_obs={f_obs}");
        assert!(mean_e > 0.01 && mean_e < 0.25, "unexpected mean_e_single={mean_e}");
        let alt_cnt: usize = haps1x
            .iter()
            .map(|hp| (hp.alleles1[2] as usize) + (hp.alleles2[2] as usize))
            .sum();
        let af_called = (alt_cnt as f64) / ((n_samples * 2) as f64);
        assert!(af_called < 0.35, "1x HWE-EM init should not inflate ALT AF: {af_called}");

        // 2) Weak 0<GQ<10 neighbors must NOT be skipped in favor of distant GQ>=10 ALT homs.
        let n_m = 8usize;
        let specs8: Vec<&[&str]> = vec![&["G"]; n_m];
        let markers8 = make_markers(&specs8);
        let n_s = 20usize;
        let s8 = Arc::new(SampleTable::all_diploid((0..n_s).map(|i| format!("T{i}")).collect()).unwrap());
        let mut gb = GlMatrix::builder(markers8, s8, false);
        for m in 0..n_m {
            let mut pls = vec![0u8; n_s * 3];
            for s in 0..n_s {
                if s == 0 && m == 4 {
                    // Strictly flat site on sample 0.
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 0;
                } else if m == 4 && (1..=10).contains(&s) {
                    // Weak 1x REF read (GQ=3 < 10) matching sample 0's flanks: must NOT be skipped!
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 3;
                    pls[s * 3 + 2] = 255;
                } else if s <= 10 {
                    // Flanking haplotype matches sample 0 (`0/0`); distant samples 11..19 are `1/1`.
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 60;
                } else {
                    pls[s * 3] = 60;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 0;
                }
            }
            gb.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl8 = gb.build().unwrap();
        let init = init_haps_from_gl_pbwt(&GlView::new(&gl8), None, &Pedigree::unrelated(n_s), 5);
        assert_eq!(
            (init[0].alleles1[4], init[0].alleles2[4]),
            (0, 0),
            "flat site must use matching 0<GQ<10 REF-read neighbors instead of skipping to 1/1"
        );
    }

    #[test]
    fn step_mosaic_gen_dist_min_steps_is_ref_and_seams() {
        let n_markers = 600usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_targ = 50usize; // 100 target haps
        let n_ref = 20usize; // 40 ref haps -> 140 combined haps > 96
        let mut rng = BeagleRng::new(202505);

        let base_a: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
        let mut pairs: Vec<HapPair> = Vec::with_capacity(n_targ);
        pairs.push(HapPair::new(0, base_a.clone(), base_a.clone()));
        for s in 1..n_targ {
            let a1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            let a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
            pairs.push(HapPair::new(s, a1, a2));
        }
        let recs: Vec<RefRecord> = (0..n_markers)
            .map(|m| {
                let mut col: Vec<u8> = (0..n_ref * 2).map(|_| rng.next_usize(2) as u8).collect();
                // Ref hap 0 matches first half; ref hap 1 matches second half.
                col[0] = if m < 300 { base_a[m] } else { 1 - base_a[m] };
                col[1] = if m >= 300 { base_a[m] } else { 1 - base_a[m] };
                RefRecord::dense_from_alleles(2, &col)
            })
            .collect();
        let ref_s = Arc::new(
            SampleTable::all_diploid((0..n_ref).map(|i| format!("R{i}")).collect()).unwrap(),
        );
        let rp = RefPanel::new(markers.clone(), ref_s, recs).unwrap();
        let pool = BitHapPool::from_hap_pairs_and_ref(&markers, &pairs, &rp);
        let t_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ).map(|i| format!("T{i}")).collect()).unwrap(),
        );
        let gl = make_uniform_gl_with_samples(markers, t_samples);
        let gl_view = GlView::new(&gl);
        let ped = Pedigree::unrelated(n_targ);

        // 1.0 cM window -> 4 steps at 0.25 cM/step and >= 1.25 cM minimum residence (`min_steps >= 5`).
        let mut gd_1cm = vec![1.0_f32 / ((n_markers - 1) as f32); n_markers];
        gd_1cm[0] = 0.0;
        let plan_1cm =
            PbwtStepMosaicPlan::build_with_gen_dist(&pool, n_targ, &gl_view, &gd_1cm, false, &ped, 11);
        assert!((4..=8).contains(&plan_1cm.n_steps()), "n_steps={}", plan_1cm.n_steps());
        assert!(plan_1cm.min_steps() >= 5, "min_steps={}", plan_1cm.min_steps());

        // 1.0 cM mosaic backfills from whole-window `init_donors` to fill `max_states = 56` with 0 seams.
        let mut mb_1cm = MosaicBuffer::new(56, n_markers, pool.n_haps());
        let n_comp_1cm = mb_1cm.build_sample_mosaic(&pool, &plan_1cm, &gl_view, 0, 0, &ped, false, 56);
        assert_eq!(n_comp_1cm, 56, "1.0 cM mosaic must backfill to 56");
        let seams_1cm: usize = (0..n_markers).filter(|&m| mb_1cm.splice_mask_at(m) != 0).count();
        assert_eq!(seams_1cm, 0, "backfilled 1.0 cM mosaic must have 0 seams");

        // 4.0 cM window -> ~16 steps, forcing genuine splices across `[0..600)`.
        let mut gd_4cm = vec![4.0_f32 / ((n_markers - 1) as f32); n_markers];
        gd_4cm[0] = 0.0;
        let plan_4cm =
            PbwtStepMosaicPlan::build_with_gen_dist(&pool, n_targ, &gl_view, &gd_4cm, false, &ped, 11);
        assert!(plan_4cm.min_steps() >= 5);
        let mut mb = MosaicBuffer::new(16, n_markers, pool.n_haps());
        let n_comp = mb.build_sample_mosaic(&pool, &plan_4cm, &gl_view, 0, 0, &ped, false, 16);
        assert_eq!(n_comp, 16);
        assert_eq!(mb.splice_mask_at(0), 0);

        let mut seam_count = 0usize;
        let mut any_ref = false;
        let mut any_targ = false;
        for m in 0..n_markers {
            if mb.splice_mask_at(m) != 0 {
                seam_count += 1;
            }
            for &fl in mb.marker_is_ref(m, n_comp) {
                assert!(fl == 0 || fl == 1);
                if fl == 1 {
                    any_ref = true;
                } else {
                    any_targ = true;
                }
            }
        }
        assert!(any_ref && any_targ, "combined mosaic should contain both ref and targ tracks");
        assert!(seam_count > 0, "4.0 cM mosaic should emit at least one splice seam");
    }

    #[test]
    fn mosaic_buffer_enforces_min_steps_zero_seams_on_1cm_window() {
        let n_markers = 600usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_targ = 60usize; // 120 haps > MOSAIC_FULL_POOL_MAX (96)
        let mut rng = BeagleRng::new(7171);
        let pairs: Vec<HapPair> = (0..n_targ)
            .map(|s| {
                let a1: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
                let a2: Vec<u8> = (0..n_markers).map(|_| rng.next_usize(2) as u8).collect();
                HapPair::new(s, a1, a2)
            })
            .collect();
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let t_samples = Arc::new(
            SampleTable::all_diploid((0..n_targ).map(|i| format!("T{i}")).collect()).unwrap(),
        );
        let gl = make_uniform_gl_with_samples(markers, t_samples);
        let gl_view = GlView::new(&gl);
        let ped = Pedigree::unrelated(n_targ);
        let mut gd = vec![1.0_f32 / ((n_markers - 1) as f32); n_markers];
        gd[0] = 0.0;
        let plan = PbwtStepMosaicPlan::build_with_gen_dist(&pool, n_targ, &gl_view, &gd, false, &ped, 5);
        // Even with tight cap=16 (smaller than total step neighbors), min_steps prevents eviction.
        let mut mb = MosaicBuffer::new(16, n_markers, pool.n_haps());
        let n_comp = mb.build_sample_mosaic(&pool, &plan, &gl_view, 0, 0, &ped, false, 16);
        assert_eq!(n_comp, 16);
        let seams: usize = (0..n_markers).filter(|&m| mb.splice_mask_at(m) != 0).count();
        assert_eq!(seams, 0, "1.0 cM window must produce 0 seams even at cap=16");
    }

    #[test]
    fn multiallelic_rare_trigger_ignores_hom_alt1_without_alt2_support() {
        let specs: [&[&str]; 1] = [&["G", "T"]];
        let markers = make_markers(&specs);
        let n_samples = 4usize;
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut b = GlMatrix::builder(markers.clone(), samples, false);
        // 3 alleles -> 6 genotypes: (0,0), (0,1), (1,1), (0,2), (1,2), (2,2).
        let mut pls = vec![0u8; n_samples * 6];
        // S0: hom 1/1 with PL(0,0)=25, PL(1,1)=0, PL(1,2)=3, PL(2,2)=25 (no allele 2 advantage over 1/1).
        crate::core::gl::quantize_pl_values(&[25, 10, 0, 30, 3, 25], 5000.0, &mut pls[0..6]);
        // S1: clear allele-2 support: PL(1,2)=0, PL(0,0)=30, PL(0,1)=25, PL(1,1)=25.
        crate::core::gl::quantize_pl_values(&[30, 25, 25, 15, 0, 12], 5000.0, &mut pls[6..12]);
        // S2: weak allele-2 support: PL(1,2)=0, PL(1,1)=12, others 25.
        crate::core::gl::quantize_pl_values(&[25, 25, 12, 25, 0, 25], 5000.0, &mut pls[12..18]);
        // S3: hom 0/0.
        crate::core::gl::quantize_pl_values(&[0, 30, 50, 30, 50, 50], 5000.0, &mut pls[18..24]);
        b.push_marker_pls(Some(&pls)).unwrap();
        let gl_mat = b.build().unwrap();
        let gl_view = GlView::new(&gl_mat);
        let pairs = vec![
            HapPair::new(0, vec![1], vec![1]),
            HapPair::new(1, vec![1], vec![2]),
            HapPair::new(2, vec![1], vec![1]),
            HapPair::new(3, vec![0], vec![0]),
        ];
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let rs = RareSite {
            marker: 0,
            info_pos: 0,
            rare_allele: 2,
            check_non_ref: true,
            carriers: vec![3],
        };
        assert_eq!(rare_site_trigger_strength(&pool, &rs, &gl_view, 0), None);
        assert_eq!(rare_site_trigger_strength(&pool, &rs, &gl_view, 1), Some(true));
        assert_eq!(rare_site_trigger_strength(&pool, &rs, &gl_view, 2), Some(false));
        assert_eq!(rare_site_trigger_strength(&pool, &rs, &gl_view, 3), None);
    }

    #[test]
    fn pack_donor_bi_bits_matches_fill_marker_match_bits() {
        let specs: [&[&str]; 5] = [&[], &["G"], &["G", "T"], &["G"], &["G", "T", "C"]];
        let markers = make_markers(&specs);
        let n_samples = 70usize;
        let n_haps = n_samples * 2;
        let mut rng = BeagleRng::new(202613);
        let mut pairs = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let a1: Vec<u8> = (0..specs.len())
                .map(|m| rng.next_usize(markers.n_alleles(m) as usize) as u8)
                .collect();
            let a2: Vec<u8> = (0..specs.len())
                .map(|m| rng.next_usize(markers.n_alleles(m) as usize) as u8)
                .collect();
            pairs.push(HapPair::new(s, a1, a2));
        }
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let mut packed = Vec::new();
        let mut expected = Vec::new();
        for k in [1usize, 63, 64, 65, 128] {
            let donors: Vec<u32> = (0..k).map(|i| ((i * 7 + 3) % n_haps) as u32).collect();
            let n_words = k.div_ceil(64);
            expected.resize(n_words, 0u64);
            pool.pack_donor_bi_bits(&donors, &mut packed);
            assert_eq!(packed.len(), specs.len() * n_words);
            for m in 0..specs.len() {
                let row = &packed[m * n_words..(m + 1) * n_words];
                if pool.is_biallelic(m) {
                    pool.fill_marker_match_bits(m, &donors, 1, &mut expected);
                    assert_eq!(row, &expected[..n_words], "k={k} m={m}");
                } else {
                    assert!(row.iter().all(|&w| w == 0), "non-bi row must be 0: k={k} m={m}");
                }
                let unused = row[n_words - 1] & !tail_mask_u64(k);
                assert_eq!(unused, 0, "trailing bits must be 0: k={k} m={m}");
            }
        }
    }

    #[test]
    fn init_haps_flat_masked_minor_clade_does_not_collapse_to_ref() {
        // 30 samples (60 haps): 3 samples (6 haps -> MAF = 0.10) carry allele 1 everywhere.
        // Mask every 4th marker on sample 0 as flat PL=[0,0,0] so PBWT match length is <= 3 < 24.
        let n_markers = 64usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_markers];
        let markers = make_markers(&specs);
        let n_samples = 30usize;
        let samples = Arc::new(
            SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gl_b = GlMatrix::builder(markers.clone(), samples, false);
        for m in 0..n_markers {
            let mut pls = vec![0u8; n_samples * 3];
            for s in 0..n_samples {
                let raw = if s == 0 && (m % 4 == 2) {
                    [0, 0, 0]
                } else if s < 3 {
                    [60, 30, 0]
                } else {
                    [0, 30, 60]
                };
                crate::core::gl::quantize_pl_values(&raw, 5000.0, &mut pls[s * 3..s * 3 + 3]);
            }
            gl_b.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = gl_b.build().unwrap();
        let gl_view = GlView::new(&gl);
        let (init, _, _) =
            init_haps_from_gl_pbwt_with_stats(&gl_view, None, &Pedigree::unrelated(n_samples), 17);
        for m in (2..n_markers).step_by(4) {
            assert_eq!(
                (init[0].alleles1[m], init[0].alleles2[m]),
                (1, 1),
                "flat masked site m={m} collapsed to REF instead of minor-clade allele 1"
            );
        }
    }

    #[test]
    fn init_haps_is_sample_order_independent_and_skips_unphased_50_50_blockers() {
        // 1) A weak `0 < GQ < 10` blocker with near-[0.5, 0.5] posterior must not mask a
        //    confident phased `1/1` neighbor 1 slot further away in the PBWT order.
        let n_m = 6usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_m];
        let markers = make_markers(&specs);
        let n_s = 12usize;
        let samp = Arc::new(
            SampleTable::all_diploid((0..n_s).map(|i| format!("S{i}")).collect()).unwrap(),
        );
        let mut gb = GlMatrix::builder(markers.clone(), samp.clone(), false);
        for m in 0..n_m {
            let mut pls = vec![0u8; n_s * 3];
            for s in 0..n_s {
                if m == 4 && s == 0 {
                    // Target sample 0 is flat at m=4.
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 0;
                } else if m == 4 && s == 1 {
                    // Blocker sample 1 matches flanks but has near-50/50 informative PL at m=4.
                    pls[s * 3] = 1;
                    pls[s * 3 + 1] = 0;
                    pls[s * 3 + 2] = 1;
                } else if s <= 5 {
                    // Confident `1/1` neighbors sharing the same flanks as sample 0.
                    pls[s * 3] = 60;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 0;
                } else {
                    pls[s * 3] = 0;
                    pls[s * 3 + 1] = 30;
                    pls[s * 3 + 2] = 60;
                }
            }
            gb.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl_blk = gb.build().unwrap();
        let haps_blk = init_haps_from_gl_pbwt(
            &GlView::new(&gl_blk),
            None,
            &Pedigree::unrelated(n_s),
            17,
        );
        assert_eq!(
            (haps_blk[0].alleles1[4], haps_blk[0].alleles2[4]),
            (1, 1),
            "near-[0.5,0.5] blocker must not mask confident 1/1 neighbor"
        );

        // 2) Frozen-seed Phase B must make flat-site imputation identical regardless of
        //    whether flat samples appear before or after one another.
        let n_s2 = 6usize;
        let samp2 = Arc::new(
            SampleTable::all_diploid((0..n_s2).map(|i| format!("P{i}")).collect()).unwrap(),
        );
        let build_order = |perm: &[usize]| -> GlMatrix {
            let mut b = GlMatrix::builder(markers.clone(), samp2.clone(), false);
            for m in 0..n_m {
                let mut pls = vec![0u8; n_s2 * 3];
                for (pos, &orig) in perm.iter().enumerate() {
                    if m == 3 && (orig == 0 || orig == 1) {
                        pls[pos * 3] = 0;
                        pls[pos * 3 + 1] = 0;
                        pls[pos * 3 + 2] = 0;
                    } else if orig <= 2 {
                        pls[pos * 3] = 60;
                        pls[pos * 3 + 1] = 30;
                        pls[pos * 3 + 2] = 0;
                    } else {
                        pls[pos * 3] = 0;
                        pls[pos * 3 + 1] = 30;
                        pls[pos * 3 + 2] = 60;
                    }
                }
                b.push_marker_pls(Some(&pls)).unwrap();
            }
            b.build().unwrap()
        };
        let gl_a = build_order(&[0, 1, 2, 3, 4, 5]);
        let gl_b = build_order(&[1, 0, 2, 3, 4, 5]);
        let ha = init_haps_from_gl_pbwt(&GlView::new(&gl_a), None, &Pedigree::unrelated(n_s2), 23);
        let hb = init_haps_from_gl_pbwt(&GlView::new(&gl_b), None, &Pedigree::unrelated(n_s2), 23);
        assert_eq!(
            (ha[0].alleles1[3], ha[0].alleles2[3]),
            (hb[1].alleles1[3], hb[1].alleles2[3])
        );
        assert_eq!(
            (ha[1].alleles1[3], ha[1].alleles2[3]),
            (hb[0].alleles1[3], hb[0].alleles2[3])
        );
    }

    #[test]
    fn multiallelic_info_columns_separate_pbwt_clades() {
        // 34 markers: biallelic flanks are identical (0) across all samples, while
        // a 3-allele marker at m=16 carries allele 2 on samples 0..20 and allele 1
        // on samples 20..40 (and allele 0 on 40..60).
        let n_markers = 34usize;
        let specs: Vec<&[&str]> = (0..n_markers)
            .map(|m| if m == 16 { &["C", "G"][..] } else { &["G"][..] })
            .collect();
        let markers = make_markers(&specs);
        let n_samples = 60usize;
        let mut pairs = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let mut a1 = vec![0u8; n_markers];
            let mut a2 = vec![0u8; n_markers];
            // Make biallelic sites polymorphic so `info_cols` includes both bi and multi.
            for m in 0..n_markers {
                if m != 16 {
                    a1[m] = ((s + m) & 1) as u8;
                    a2[m] = ((s + m) & 1) as u8;
                }
            }
            // Overwrite identical biallelic flanks around m=16 across all samples.
            for m in 0..n_markers {
                if m != 16 {
                    a1[m] = (m & 1) as u8;
                    a2[m] = (m & 1) as u8;
                }
            }
            let al = if s < 20 {
                2u8
            } else if s < 40 {
                1u8
            } else {
                0u8
            };
            a1[16] = al;
            a2[16] = al;
            pairs.push(HapPair::new(s, a1, a2));
        }
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let info = InfoFeatures::build_in_range(&pool, 0..n_markers);
        let multi_cols: Vec<u8> = info
            .info_markers
            .iter()
            .zip(info.info_alleles.iter())
            .filter_map(|(&m, &a)| (m == 16).then_some(a))
            .collect();
        assert_eq!(multi_cols, vec![1, 2], "expected indicator columns for alleles 1 and 2");

        let gl = make_uniform_gl(markers, n_samples);
        let gl_view = GlView::new(&gl);
        let plan = PbwtDonorPlan::build(&pool, n_samples, &gl_view, false, &Pedigree::unrelated(n_samples), 6, 42);
        let donors = plan.donors(0, 0);
        assert_eq!(donors.len(), 6);
        for &d in donors {
            assert_eq!(
                pool.allele(16, d as usize),
                2,
                "multiallelic PBWT column should select same-allele clade donors, got {donors:?}"
            );
        }
    }

    #[test]
    fn wave2l_flanked_rare_coverage_and_overhang_policy() {
        // 1) Cohort policy & plats[0] true-IBD protection against total eviction by plats[1].
        let pol = PbwtSpanPolicy::for_cohort(true, 0.335);
        assert!((pol.targ_mult - 0.335).abs() < 1e-6);
        assert_eq!(pol.max_plateaus, 2);
        let rf_pol = PbwtSpanPolicy::for_cohort(false, 0.335);
        assert_eq!(rf_pol.targ_mult, 1.0);
        assert_eq!(rf_pol.max_plateaus, 1);

        // Two plateaus: plats[0] holds 2 target haps (0,1) with raw=150 (scaled=50);
        // plats[1] holds 6 ref haps (2..8) with raw=60 (scaled=60). With quota=4 and
        // n_targ_haps=2, `cmp_tie` ranks strictly by observed-information `scaled` span
        // so all 4 slots go to the higher-information ref haps without `p0_keep` eviction.
        let ckpt_p0 = BiCheckpoint {
            m_info: 150,
            a: vec![0, 1, 2, 3, 4, 5, 6, 7],
            d: vec![0, 1, 91, 91, 91, 91, 91, 91],
            inv_a: Vec::new(),
        };
        let mut elig_p0 = Vec::new();
        let mut ts_p0 = Vec::new();
        let mut picked_p0 = Vec::new();
        select_step_neighbors::<true>(
            &ckpt_p0,
            1,
            2,
            1,
            91,
            4,
            7,
            0,
            0,
            0,
            2,
            pol,
            &[],
            |h, _bd, _pl| if h < 2 { 150 } else { 60 },
            &mut elig_p0,
            &mut ts_p0,
            &mut picked_p0,
        );
        assert_eq!(picked_p0.len(), 4);
        assert_eq!(
            picked_p0.iter().filter(|&&(h, _)| h >= 2).count(),
            4,
            "got {picked_p0:?}"
        );
        assert!(picked_p0.iter().all(|&(_, sc)| sc == 60), "got {picked_p0:?}");

        // 2) Unflanked (fl == 0) rare carrier in `out` must NOT block injection of a locally-flanked carrier.
        let n_m = 48usize;
        let specs: Vec<&[&str]> = vec![&["G"]; n_m];
        let markers = make_markers(&specs);
        let n_s = 12usize; // 24 haps: S0=query, S1=unflanked carrier (mismatches all flanks), S2=flanked carrier, S3..S11=ref-allele flanks
        let mut pairs = Vec::with_capacity(n_s);
        for s in 0..n_s {
            let mut a1 = vec![0u8; n_m];
            let mut a2 = vec![0u8; n_m];
            if s == 0 {
                for m in 0..n_m {
                    a1[m] = (m & 1) as u8;
                    a2[m] = (m & 1) as u8;
                }
            } else if s == 1 {
                for m in 0..n_m {
                    a1[m] = ((m + 1) & 1) as u8;
                    a2[m] = ((m + 1) & 1) as u8;
                }
                a1[24] = 1;
            } else if s == 2 {
                for m in 0..n_m {
                    a1[m] = (m & 1) as u8;
                    a2[m] = (m & 1) as u8;
                }
                a1[24] = 1;
            } else {
                for m in 0..n_m {
                    a1[m] = (m & 1) as u8;
                    a2[m] = (m & 1) as u8;
                }
                a1[24] = 0;
                a2[24] = 0;
            }
            pairs.push(HapPair::new(s, a1, a2));
        }
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let info = InfoFeatures::build_in_range(&pool, 0..n_m);
        let mut gb = GlMatrix::builder(
            markers.clone(),
            Arc::new(SampleTable::all_diploid((0..n_s).map(|i| format!("S{i}")).collect()).unwrap()),
            false,
        );
        for m in 0..n_m {
            let mut pls = vec![0u8; n_s * 3];
            if m == 24 {
                pls[0] = 30;
                pls[1] = 0;
                pls[2] = 30;
            }
            gb.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl_mat = gb.build().unwrap();
        let gl_view = GlView::new(&gl_mat);
        let q_bits = &info.hap_info_bits[0..info.n_info_words];
        let mut scratch = DonorQueryScratch::default();
        scratch.excluded = vec![0, 1];
        scratch.rare_stamp.resize(pool.n_haps, 0);
        // Seed `out` with the unflanked carrier (hap 2 = S1 copy 0) and three non-carriers (haps 6,7,8).
        let mut out = vec![2u32, 6, 7, 8];
        inject_rare_carriers(&pool, &info, &gl_view, 0, q_bits, 0, 4, &mut scratch, &mut out);
        assert!(
            out.contains(&4),
            "flanked carrier hap 4 (S2 copy 0) must be injected despite unflanked carrier hap 2, got {out:?}"
        );

        // 3) In MosaicBuffer (multi-step), an unflanked rare carrier must NOT refresh its stale hap_state.
        let plan = PbwtStepMosaicPlan::build(&pool, n_s, &gl_view, false, &Pedigree::unrelated(n_s), 7);
        let mut mb = MosaicBuffer::new(4, n_m, pool.n_haps);
        mb.hap_state[2] = (mb.cur_gen, 0);
        let _ = mb.build_sample_mosaic(&pool, &plan, &gl_view, 0, 0, &Pedigree::unrelated(n_s), false, 4);
        assert!(
            mb.hap_state[2].0 != mb.cur_gen || mb.hap_state[2].1 == 0,
            "unflanked carrier hap 2 must not be refreshed to a later step"
        );
    }

    #[test]
    fn wave2s_multiallelic_gapped1_does_not_bridge_distinct_alt_columns() {
        // 10 flanking biallelic markers on each side of a triallelic marker at index 10.
        // Haps: 0..2 carry allele 0, 2..5 carry ALT1 (1), 5..8 carry ALT2 (2) at marker 10.
        // On flanking biallelic markers, haps 0,2,5 carry 0 (so 0, 2, 5 match on all flanks),
        // while remaining haps carry 1 so every flanking marker is polymorphic.
        let mut specs: Vec<&[&str]> = Vec::with_capacity(21);
        for m in 0..21 {
            if m == 10 {
                specs.push(&["G", "T"]);
            } else {
                specs.push(&["G"]);
            }
        }
        let markers = make_markers(&specs);
        let pairs: Vec<HapPair> = (0..4)
            .map(|s| {
                let h0 = 2 * s;
                let h1 = 2 * s + 1;
                let flank = |h: usize| u8::from(!matches!(h, 0 | 2 | 5));
                let tri = |h: usize| if h < 2 { 0 } else if h < 5 { 1 } else { 2 };
                let a1: Vec<u8> = (0..21)
                    .map(|m| if m == 10 { tri(h0) } else { flank(h0) })
                    .collect();
                let a2: Vec<u8> = (0..21)
                    .map(|m| if m == 10 { tri(h1) } else { flank(h1) })
                    .collect();
                HapPair::new(s, a1, a2)
            })
            .collect();
        let pool = BitHapPool::from_hap_pairs(&markers, &pairs);
        let info = InfoFeatures::build_in_range(&pool, 0..21);
        assert_eq!(info.n_info(), 22, "20 biallelic + 2 triallelic indicator columns");

        let nw = info.n_info_words;
        let q0 = &info.hap_info_bits[0..nw]; // hap 0 (REF at m=10)
        let q2 = &info.hap_info_bits[2 * nw..3 * nw]; // hap 2 (ALT1 at m=10)

        // ALT1 (hap 2) vs ALT2 (hap 5) differ on BOTH indicator columns (10 and 11),
        // so 1-bit gapped spans must NOT bridge across marker 10.
        let fwd_alt1_alt2 = info.gapped1_fwd_span(21, q2, 5);
        let bwd_alt1_alt2 = info.gapped1_bwd_span(0, q2, 5);
        assert_eq!(fwd_alt1_alt2, 10, "fwd gapped1 must stop at ALT1 vs ALT2 (got {fwd_alt1_alt2})");
        assert_eq!(bwd_alt1_alt2, 10, "bwd gapped1 must stop at ALT1 vs ALT2 (got {bwd_alt1_alt2})");

        // Control: REF (hap 0) vs ALT1 (hap 2) differ by 1 indicator bit (column 10 only),
        // so 1-bit gapped spans bridge across the 1-bit mismatch.
        let fwd_ref_alt1 = info.gapped1_fwd_span(21, q0, 2);
        let bwd_ref_alt1 = info.gapped1_bwd_span(0, q0, 2);
        assert!(
            fwd_ref_alt1 > 10 && bwd_ref_alt1 > 10,
            "fwd/bwd gapped1 should bridge 1-bit REF vs ALT1 difference (got {fwd_ref_alt1}, {bwd_ref_alt1})"
        );
    }
}
