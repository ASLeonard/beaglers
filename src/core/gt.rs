//! Compact genotype and haplotype representations:
//! - `BitArray` (`beagle5/blbutil/BitArray.java`)
//! - `HaplotypeMatrix` (`beagle5/vcf/XRefGT.java`)
//! - `TargetGT` (`beagle5/vcf/BasicGT.java` / `SplicedGT.java`)
//! - `RefRecord` & `RefPanel` (`beagle5/vcf/RefGTRec.java` / `RefGT.java`)

use crate::core::marker::MarkerTable;
use crate::core::sample::SampleTable;
use anyhow::{Result, bail};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::ops::Range;
use std::sync::Arc;

const LOG2_BITS_PER_WORD: usize = 6;
const BIT_INDEX_MASK: usize = 63;

/// Mutable bit sequence backed by `Vec<u64>` words, matching `beagle5/blbutil/BitArray.java`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitArray {
    words: Vec<u64>,
    size: usize,
}

impl BitArray {
    /// Constructs a zero-initialized `BitArray` with `size` bits.
    pub fn new(size: usize) -> Self {
        let n_words = size.div_ceil(64);
        Self {
            words: vec![0u64; n_words],
            size,
        }
    }

    /// Constructs a `BitArray` with all `size` bits initialized to `1`.
    pub fn new_all_set(size: usize) -> Self {
        let n_words = size.div_ceil(64);
        let mut words = vec![u64::MAX; n_words];
        if let Some(last) = words.last_mut() {
            *last = end_mask(size);
        }
        Self { words, size }
    }

    /// Constructs a `BitArray` from pre-populated words and bit length `size`.
    pub fn from_words(words: Vec<u64>, size: usize) -> Result<Self> {
        let n_words = size.div_ceil(64);
        if words.len() != n_words {
            bail!(
                "BitArray words.len() ({}) != expected ({n_words}) for size {size}",
                words.len()
            );
        }
        Ok(Self { words, size })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.size
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    #[inline]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    #[inline]
    pub fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    #[inline]
    pub fn get(&self, index: usize) -> bool {
        debug_assert!(index < self.size);
        let word_idx = index >> LOG2_BITS_PER_WORD;
        let bit = index & BIT_INDEX_MASK;
        (self.words[word_idx] & (1u64 << bit)) != 0
    }

    #[inline]
    pub fn set(&mut self, index: usize) {
        debug_assert!(index < self.size);
        let word_idx = index >> LOG2_BITS_PER_WORD;
        let bit = index & BIT_INDEX_MASK;
        self.words[word_idx] |= 1u64 << bit;
    }

    #[inline]
    pub fn clear(&mut self, index: usize) {
        debug_assert!(index < self.size);
        let word_idx = index >> LOG2_BITS_PER_WORD;
        let bit = index & BIT_INDEX_MASK;
        self.words[word_idx] &= !(1u64 << bit);
    }

    #[inline]
    pub fn set_to(&mut self, index: usize, val: bool) {
        if val {
            self.set(index);
        } else {
            self.clear(index);
        }
    }

    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    pub fn or_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.size, other.size);
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    /// Reads 8 consecutive bits starting at `bit_start` as a little-endian `u8`.
    #[inline]
    pub fn read_u8(&self, bit_start: usize) -> u8 {
        debug_assert!(bit_start + 8 <= self.size);
        let word_idx = bit_start >> LOG2_BITS_PER_WORD;
        let bit_off = bit_start & BIT_INDEX_MASK;
        if bit_off <= 56 {
            ((self.words[word_idx] >> bit_off) & 0xFF) as u8
        } else {
            let lo = self.words[word_idx] >> bit_off;
            let hi = self.words[word_idx + 1] << (64 - bit_off);
            ((lo | hi) & 0xFF) as u8
        }
    }

    /// Overwrites 8 consecutive bits starting at `bit_start` from a little-endian `u8`.
    #[inline]
    pub fn write_u8(&mut self, bit_start: usize, byte: u8) {
        debug_assert!(bit_start + 8 <= self.size);
        let word_idx = bit_start >> LOG2_BITS_PER_WORD;
        let bit_off = bit_start & BIT_INDEX_MASK;
        let val = u64::from(byte);
        if bit_off <= 56 {
            let mask = 0xFFu64 << bit_off;
            self.words[word_idx] = (self.words[word_idx] & !mask) | (val << bit_off);
        } else {
            let lo_mask = u64::MAX << bit_off;
            let lo_bits = 64 - bit_off;
            let hi_mask = (1u64 << (8 - lo_bits)) - 1;
            self.words[word_idx] = (self.words[word_idx] & !lo_mask) | (val << bit_off);
            self.words[word_idx + 1] = (self.words[word_idx + 1] & !hi_mask) | (val >> lo_bits);
        }
    }

    /// Returns `true` if every bit in `0..self.size` is `1`.
    pub fn is_all_set(&self) -> bool {
        if self.size == 0 {
            return true;
        }
        let last = self.words.len() - 1;
        if !self.words[..last].iter().all(|&w| w == u64::MAX) {
            return false;
        }
        let tail_mask = end_mask(self.size);
        (self.words[last] & tail_mask) == tail_mask
    }

    /// Returns a new `BitArray` of length `to - from` copying bits `[from, to)`,
    /// matching `BitArray.restrict(from, to)`.
    pub fn restrict(&self, from: usize, to: usize) -> Result<Self> {
        if from > to || to > self.size {
            bail!("invalid bit range {from}..{to} for size {}", self.size);
        }
        if from == to {
            return Ok(Self::new(0));
        }
        let mut result = Self::new(to - from);
        let n_result_words_m1 = result.words.len() - 1;
        let from_bit = from & BIT_INDEX_MASK;
        let to_m1_bit = (to - 1) & BIT_INDEX_MASK;
        let end_word_mask = end_mask(to);
        let mut src_word = from >> LOG2_BITS_PER_WORD;

        if from_bit == 0 {
            result.words[..n_result_words_m1]
                .copy_from_slice(&self.words[src_word..src_word + n_result_words_m1]);
            src_word += n_result_words_m1;
            result.words[n_result_words_m1] = self.words[src_word] & end_word_mask;
        } else {
            let rshift = from_bit;
            let lshift = 64 - from_bit;
            for dst in &mut result.words[..n_result_words_m1] {
                *dst = (self.words[src_word] >> rshift) | (self.words[src_word + 1] << lshift);
                src_word += 1;
            }
            result.words[n_result_words_m1] = if to_m1_bit < from_bit {
                (self.words[src_word] >> rshift)
                    | ((self.words[src_word + 1] & end_word_mask) << lshift)
            } else {
                (self.words[src_word] & end_word_mask) >> rshift
            };
        }
        Ok(result)
    }

    /// Copies bits `[from, to)` from `src` into the same indices `[from, to)` of `self`,
    /// matching `BitArray.copyFrom(src, from, to)`.
    pub fn copy_from(&mut self, src: &Self, from: usize, to: usize) -> Result<()> {
        if from > to || to > self.size || to > src.size {
            bail!(
                "invalid copy_from range {from}..{to} (self.len={}, src.len={})",
                self.size,
                src.size
            );
        }
        if from == to {
            return Ok(());
        }
        let start_word = from >> LOG2_BITS_PER_WORD;
        let end_word = (to - 1) >> LOG2_BITS_PER_WORD;
        let start_word_mask = u64::MAX << (from & BIT_INDEX_MASK);
        let end_word_mask = end_mask(to);
        if start_word == end_word {
            let mask = start_word_mask & end_word_mask;
            self.words[start_word] ^= (self.words[start_word] ^ src.words[start_word]) & mask;
        } else {
            self.words[start_word] ^=
                (self.words[start_word] ^ src.words[start_word]) & start_word_mask;
            self.words[start_word + 1..end_word]
                .copy_from_slice(&src.words[start_word + 1..end_word]);
            self.words[end_word] ^= (self.words[end_word] ^ src.words[end_word]) & end_word_mask;
        }
        Ok(())
    }

    /// Swaps bits `[from, to)` between `a` and `b`, matching `BitArray.swapBits`.
    pub fn swap_bits(a: &mut Self, b: &mut Self, from: usize, to: usize) -> Result<()> {
        if a.size != b.size {
            bail!("BitArray sizes differ: {} vs {}", a.size, b.size);
        }
        if from > to || to > a.size {
            bail!("invalid swap_bits range {from}..{to} for size {}", a.size);
        }
        if from == to {
            return Ok(());
        }
        let start_word = from >> LOG2_BITS_PER_WORD;
        let end_word = (to - 1) >> LOG2_BITS_PER_WORD;
        let start_word_mask = u64::MAX << (from & BIT_INDEX_MASK);
        let end_word_mask = end_mask(to);
        if start_word == end_word {
            let mask = start_word_mask & end_word_mask;
            let diff = (a.words[start_word] ^ b.words[start_word]) & mask;
            a.words[start_word] ^= diff;
            b.words[start_word] ^= diff;
        } else {
            let diff_start = (a.words[start_word] ^ b.words[start_word]) & start_word_mask;
            a.words[start_word] ^= diff_start;
            b.words[start_word] ^= diff_start;
            a.words[start_word + 1..end_word]
                .swap_with_slice(&mut b.words[start_word + 1..end_word]);
            let diff_end = (a.words[end_word] ^ b.words[end_word]) & end_word_mask;
            a.words[end_word] ^= diff_end;
            b.words[end_word] ^= diff_end;
        }
        Ok(())
    }
}

#[inline]
fn set_allele_bits(dst: &mut BitArray, start_bit: usize, bpa: usize, al: u32) {
    for bit in 0..bpa {
        if ((al >> bit) & 1) == 1 {
            dst.set(start_bit + bit);
        }
    }
}

#[inline]
fn end_mask(to: usize) -> u64 {
    let rem = to & BIT_INDEX_MASK;
    if rem == 0 {
        u64::MAX
    } else {
        u64::MAX >> (64 - rem)
    }
}

/// Phased, non-missing haplotype-major genotype matrix (`beagle5/vcf/XRefGT.java`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaplotypeMatrix {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    haps: Vec<BitArray>,
}

impl HaplotypeMatrix {
    /// Constructs a `HaplotypeMatrix` from pre-packed haplotype `BitArray`s.
    pub fn from_haps(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        haps: Vec<BitArray>,
    ) -> Result<Self> {
        let expected_haps = 2 * samples.len();
        if haps.len() != expected_haps {
            bail!("haps.len() ({}) != 2*samples.len() ({expected_haps})", haps.len());
        }
        Self::from_ref_haps(markers, samples, haps)
    }

    /// Constructs a `HaplotypeMatrix` from variable-ploidy reference haplotypes (`haps.len() <= 2 * samples.len()`).
    pub fn from_ref_haps(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        haps: Vec<BitArray>,
    ) -> Result<Self> {
        let max_haps = 2 * samples.len();
        if haps.len() > max_haps {
            bail!("haps.len() ({}) > 2*samples.len() ({max_haps})", haps.len());
        }
        let expected_bits = markers.total_hap_bits() as usize;
        for (h, ba) in haps.iter().enumerate() {
            if ba.len() != expected_bits {
                bail!(
                    "hap {h} bit len ({}) != expected ({expected_bits})",
                    ba.len()
                );
            }
        }
        Ok(Self {
            markers,
            samples,
            haps,
        })
    }

    /// Packs phased, non-missing `TargetGT` into a `HaplotypeMatrix` in parallel.
    ///
    /// Returns an error if `gt` contains any unphased sample or missing allele (`< 0`).
    pub fn from_unphased_or_phased(gt: &TargetGT) -> Result<Self> {
        let n_markers = gt.n_markers();
        let n_samples = gt.n_samples();
        let n_haps = 2 * n_samples;
        let markers = gt.markers();
        let total_bits = markers.total_hap_bits() as usize;
        let ov = gt.spliced.as_ref().map_or(0, |sp| sp.overlap_markers).min(n_markers);

        if !gt.is_all_phased() {
            for m in ov..n_markers {
                for s in 0..n_samples {
                    if !gt.is_phased(m, s) {
                        bail!("cannot pack unphased genotype at marker {m}, sample {s}");
                    }
                }
            }
        }

        let mut haps: Vec<BitArray> = if n_haps >= 1024 {
            (0..n_haps)
                .into_par_iter()
                .map(|_| BitArray::new(total_bits))
                .collect()
        } else {
            vec![BitArray::new(total_bits); n_haps]
        };

        let fill_hap_chunk = |h0: usize, hap_chunk: &mut [BitArray]| -> Result<()> {
            if let Some(ref sp) = gt.spliced
                && ov > 0
            {
                let ov_bits = markers.cum_hap_bits(ov) as usize;
                for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                    ba.copy_from(&sp.phased_overlap.haps[h0 + local_h], 0, ov_bits)?;
                }
            }
            let h1 = h0 + hap_chunk.len();
            for (m, target_row) in gt.rows.iter().enumerate().take(n_markers).skip(ov) {
                let start_bit = markers.cum_hap_bits(m) as usize;
                let bpa = markers.bits_per_allele(m) as usize;
                match target_row.as_ref() {
                    TargetRow::PhasedBiallelic(bytes) => {
                        if bpa == 0 {
                            continue;
                        }
                        for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                            let h = h0 + local_h;
                            if ((bytes[h >> 3] >> (h & 7)) & 1) != 0 {
                                ba.set(start_bit);
                            }
                        }
                    }
                    TargetRow::Biallelic4Bit { data, .. } => {
                        for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                            let h = h0 + local_h;
                            let s = h >> 1;
                            let nibble = (data[s >> 1] >> ((s & 1) << 2)) & 0x0F;
                            if nibble >= 8 {
                                bail!("cannot pack missing allele at marker {m}, hap {h}");
                            }
                            if bpa > 0 && ((nibble >> (h & 1)) & 1) != 0 {
                                ba.set(start_bit);
                            }
                        }
                    }
                    TargetRow::PackedBed(_) => {
                        for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                            let h = h0 + local_h;
                            let a = target_row.allele(h);
                            if a < 0 {
                                bail!("cannot pack missing allele at marker {m}, hap {h}");
                            }
                            set_allele_bits(ba, start_bit, bpa, a as u32);
                        }
                    }
                    TargetRow::Dense { alleles, .. } => {
                        let row = &alleles[h0..h1];
                        if bpa == 1 {
                            for (local_h, (ba, &a)) in
                                hap_chunk.iter_mut().zip(row.iter()).enumerate()
                            {
                                if a < 0 {
                                    bail!(
                                        "cannot pack missing allele at marker {m}, hap {}",
                                        h0 + local_h
                                    );
                                }
                                if (a & 1) == 1 {
                                    ba.set(start_bit);
                                }
                            }
                        } else {
                            for (local_h, (ba, &a)) in
                                hap_chunk.iter_mut().zip(row.iter()).enumerate()
                            {
                                if a < 0 {
                                    bail!(
                                        "cannot pack missing allele at marker {m}, hap {}",
                                        h0 + local_h
                                    );
                                }
                                set_allele_bits(ba, start_bit, bpa, a as u32);
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        const H_BLOCK: usize = 64;
        if n_markers.saturating_mul(n_haps) >= 65_536 && n_haps > H_BLOCK {
            haps.par_chunks_mut(H_BLOCK)
                .enumerate()
                .try_for_each(|(chunk_idx, hap_chunk)| fill_hap_chunk(chunk_idx * H_BLOCK, hap_chunk))?;
        } else if !haps.is_empty() {
            fill_hap_chunk(0, &mut haps)?;
        }

        Ok(Self {
            markers: gt.markers_arc().clone(),
            samples: gt.samples_arc().clone(),
            haps,
        })
    }

    /// Packs marker-major non-missing phased alleles (`m * n_haps + h`) into a `HaplotypeMatrix`.
    pub fn from_phased_alleles(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        marker_major_alleles: &[u8],
    ) -> Result<Self> {
        let n_markers = markers.len();
        let n_haps = 2 * samples.len();
        if marker_major_alleles.len() != n_markers * n_haps {
            bail!(
                "expected {} alleles, got {}",
                n_markers * n_haps,
                marker_major_alleles.len()
            );
        }
        let total_bits = markers.total_hap_bits() as usize;
        let mut haps = if n_haps >= 1024 {
            (0..n_haps)
                .into_par_iter()
                .map(|_| BitArray::new(total_bits))
                .collect()
        } else {
            vec![BitArray::new(total_bits); n_haps]
        };
        let fill_hap_chunk = |h0: usize, hap_chunk: &mut [BitArray]| {
            for m in 0..n_markers {
                let start_bit = markers.cum_hap_bits(m) as usize;
                let bpa = markers.bits_per_allele(m) as usize;
                if bpa == 0 {
                    continue;
                }
                let row = &marker_major_alleles[m * n_haps..(m + 1) * n_haps];
                if bpa == 1 {
                    for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                        if (row[h0 + local_h] & 1) == 1 {
                            ba.set(start_bit);
                        }
                    }
                } else {
                    for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                        set_allele_bits(ba, start_bit, bpa, u32::from(row[h0 + local_h]));
                    }
                }
            }
        };
        const H_BLOCK: usize = 64;
        if n_markers.saturating_mul(n_haps) >= 65_536 && n_haps > H_BLOCK {
            haps.par_chunks_mut(H_BLOCK)
                .enumerate()
                .for_each(|(chunk_idx, hap_chunk)| fill_hap_chunk(chunk_idx * H_BLOCK, hap_chunk));
        } else if !haps.is_empty() {
            fill_hap_chunk(0, &mut haps);
        }
        Ok(Self {
            markers,
            samples,
            haps,
        })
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
    pub fn n_haps(&self) -> usize {
        self.haps.len()
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn markers_arc(&self) -> &Arc<MarkerTable> {
        &self.markers
    }

    #[inline]
    pub fn samples(&self) -> &SampleTable {
        &self.samples
    }

    #[inline]
    pub fn samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    #[inline]
    pub fn hap_bits(&self, hap: usize) -> &BitArray {
        &self.haps[hap]
    }

    /// Reads the allele at `(marker, hap)` matching `Markers.allele(BitArray, marker)`.
    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> u8 {
        let start = self.markers.cum_hap_bits(marker) as usize;
        let end = self.markers.cum_hap_bits(marker + 1) as usize;
        let ba = &self.haps[hap];
        if end == start {
            return 0;
        }
        if end == start + 1 {
            return u8::from(ba.get(start));
        }
        let mut allele = 0u8;
        for (i, bit) in (start..end).enumerate() {
            if ba.get(bit) {
                allele |= 1u8 << i;
            }
        }
        allele
    }

    /// Slices a contiguous sample range `start..end` directly from haplotype-major `BitArray`s.
    pub fn slice_samples(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.n_samples() {
            bail!(
                "invalid sample slice {start}..{end} for {} samples",
                self.n_samples()
            );
        }
        let sub_samples = Arc::new(self.samples.restrict_range(start..end)?);
        let sub_haps = self.haps[(start * 2)..(end * 2)].to_vec();
        Self::from_haps(self.markers.clone(), sub_samples, sub_haps)
    }

    /// Restricts markers to a contiguous range `start..end` (`XRefGT.restrict(start, end)`).
    pub fn restrict_markers(&self, range: Range<usize>) -> Result<Self> {
        let restrict_markers = Arc::new(self.markers.restrict_range(range.clone())?);
        let start_bit = self.markers.cum_hap_bits(range.start) as usize;
        let end_bit = self.markers.cum_hap_bits(range.end) as usize;
        let restrict_haps: Result<Vec<BitArray>> = if self.haps.len() >= 1024 {
            self.haps
                .par_iter()
                .map(|h| h.restrict(start_bit, end_bit))
                .collect()
        } else {
            self.haps
                .iter()
                .map(|h| h.restrict(start_bit, end_bit))
                .collect()
        };
        Ok(Self {
            markers: restrict_markers,
            samples: self.samples.clone(),
            haps: restrict_haps?,
        })
    }

    /// Restricts markers to arbitrary strictly increasing `indices`.
    pub fn restrict_marker_indices(&self, indices: &[usize]) -> Result<Self> {
        let restrict_markers = Arc::new(self.markers.restrict(indices)?);
        let total_bits = restrict_markers.total_hap_bits() as usize;
        let mut restrict_haps = vec![BitArray::new(total_bits); self.haps.len()];
        for (new_m, &old_m) in indices.iter().enumerate() {
            let new_start = restrict_markers.cum_hap_bits(new_m) as usize;
            let bpa = restrict_markers.bits_per_allele(new_m) as usize;
            for (h, dst) in restrict_haps.iter_mut().enumerate() {
                let al = self.allele(old_m, h);
                set_allele_bits(dst, new_start, bpa, u32::from(al));
            }
        }
        Ok(Self {
            markers: restrict_markers,
            samples: self.samples.clone(),
            haps: restrict_haps,
        })
    }

    /// Combines two `HaplotypeMatrix` instances with identical markers and disjoint samples
    /// (`XRefGT.combine`).
    pub fn combine(&self, other: &Self) -> Result<Self> {
        if !self.markers.same_markers(&other.markers) {
            bail!("cannot combine HaplotypeMatrix with differing markers");
        }
        let samples = Arc::new(self.samples.combine(&other.samples)?);
        let mut haps = Vec::with_capacity(self.haps.len() + other.haps.len());
        haps.extend(self.haps.iter().cloned());
        haps.extend(other.haps.iter().cloned());
        Ok(Self {
            markers: self.markers.clone(),
            samples,
            haps,
        })
    }

    /// Combines `self` (moved) with `other` without cloning `self.haps`.
    pub fn combine_owned(mut self, other: &Self) -> Result<Self> {
        if !self.markers.same_markers(&other.markers) {
            bail!("cannot combine HaplotypeMatrix with differing markers");
        }
        let samples = Arc::new(self.samples.combine(&other.samples)?);
        self.haps.reserve(other.haps.len());
        self.haps.extend(other.haps.iter().cloned());
        Ok(Self {
            markers: self.markers,
            samples,
            haps: self.haps,
        })
    }
}

/// Carrier list result matching `beagle5/vcf/Window.java` (`ZERO_FREQ_ARRAY`, `HIGH_FREQ_ARRAY`,
/// or explicit list of sample indices).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CarrierList {
    ZeroFreq,
    HighFreq,
    Carriers(Vec<u32>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SplicedOverlap {
    overlap_markers: usize,
    phased_overlap: Arc<HaplotypeMatrix>,
}

const fn build_bed_missing_lut() -> [bool; 256] {
    let mut lut = [false; 256];
    let mut b = 0usize;
    while b < 256 {
        let m0 = (b & 0b11) == 0b01;
        let m1 = ((b >> 2) & 0b11) == 0b01;
        let m2 = ((b >> 4) & 0b11) == 0b01;
        let m3 = ((b >> 6) & 0b11) == 0b01;
        lut[b] = m0 | m1 | m2 | m3;
        b += 1;
    }
    lut
}

const BED_MISSING_LUT: [bool; 256] = build_bed_missing_lut();

const fn build_bed_flip_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut out = 0usize;
        let mut k = 0usize;
        while k < 4 {
            let code = (b >> (k * 2)) & 0b11;
            let flipped = match code {
                0b00 => 0b11,
                0b11 => 0b00,
                _ => code,
            };
            out |= flipped << (k * 2);
            k += 1;
        }
        lut[b] = out as u8;
        b += 1;
    }
    lut
}

const BED_ROW_FLIP_LUT: [u8; 256] = build_bed_flip_lut();

/// Compact per-marker target genotype storage shared via `Arc<TargetRow>` across sliding windows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetRow {
    /// All-phased non-missing biallelic calls: 1 bit per hap (2 bits/sample, LSB-first, 4 samples/byte).
    PhasedBiallelic(Box<[u8]>),
    /// General biallelic calls with phase/missing: 4 bits/sample (low nibble even `s`, high nibble odd `s`).
    /// Codes: `0..=3` phased `(a1 | (a2 << 1))`, `4..=7` unphased `(4 | a1 | (a2 << 1))`, `8` missing `./.`.
    Biallelic4Bit {
        data: Box<[u8]>,
        all_phased: bool,
        has_missing: bool,
    },
    /// Unphased biallelic PLINK1 `.bed` 2-bit SNP-major row (`0b00=1/1, 0b01=./., 0b10=0/1, 0b11=0/0`).
    PackedBed(Box<[u8]>),
    /// Fallback dense storage for multiallelic (`n_alleles > 2`) sites (`-1` = missing).
    Dense {
        alleles: Box<[i16]>,
        phased: BitArray,
        all_phased: bool,
        has_missing: bool,
    },
}

impl TargetRow {
    /// Builds a `TargetRow::Dense` row, computing cached `all_phased` and `has_missing` flags.
    pub fn dense(alleles: Vec<i16>, phased: BitArray) -> Self {
        let all_phased = phased.is_all_set();
        let has_missing = alleles.iter().any(|&a| a < 0);
        Self::Dense {
            alleles: alleles.into_boxed_slice(),
            phased,
            all_phased,
            has_missing,
        }
    }

    #[inline]
    pub fn allele(&self, hap: usize) -> i16 {
        match self {
            Self::PhasedBiallelic(bytes) => ((bytes[hap >> 3] >> (hap & 7)) & 1) as i16,
            Self::Biallelic4Bit { data, .. } => {
                let s = hap >> 1;
                let code = (data[s >> 1] >> ((s & 1) << 2)) & 0x0F;
                if code >= 8 {
                    -1
                } else {
                    ((code >> (hap & 1)) & 1) as i16
                }
            }
            Self::PackedBed(bytes) => {
                const H0: [i16; 4] = [1, -1, 0, 0];
                const H1: [i16; 4] = [1, -1, 1, 0];
                let s = hap >> 1;
                let code = ((bytes[s >> 2] >> ((s & 3) << 1)) & 0b11) as usize;
                if (hap & 1) == 0 { H0[code] } else { H1[code] }
            }
            Self::Dense { alleles, .. } => alleles[hap],
        }
    }

    #[inline]
    pub fn is_phased(&self, sample: usize) -> bool {
        match self {
            Self::PhasedBiallelic(_) => true,
            Self::Biallelic4Bit { data, .. } => {
                let code = (data[sample >> 1] >> ((sample & 1) << 2)) & 0x0F;
                code < 4
            }
            Self::PackedBed(_) => false,
            Self::Dense { phased, .. } => phased.get(sample),
        }
    }

    #[inline]
    pub fn is_all_phased(&self) -> bool {
        match self {
            Self::PhasedBiallelic(_) => true,
            Self::Biallelic4Bit { all_phased, .. } | Self::Dense { all_phased, .. } => *all_phased,
            Self::PackedBed(_) => false,
        }
    }

    /// Masks any contradictory heterozygous calls (`a1 >= 0 && a2 >= 0 && a1 != a2`) for
    /// hemizygous samples (all samples when `is_all_1n`; and, when `is_female_absent`, any
    /// non-missing call for female samples) to missing (`-1, -1`).
    /// Returns `(new_row, het_masked_count)` or `None` if nothing changed.
    pub fn sanitize_hemizygous_hets(
        &self,
        samples: &SampleTable,
        is_female_absent: bool,
    ) -> Option<(Self, usize)> {
        self.sanitize_hemizygous_hets_all1n(samples, is_female_absent, false)
    }

    pub fn sanitize_hemizygous_hets_all1n(
        &self,
        samples: &SampleTable,
        is_female_absent: bool,
        is_all_1n: bool,
    ) -> Option<(Self, usize)> {
        if !samples.any_hemizygous() && !is_female_absent && !is_all_1n {
            return None;
        }
        let n_samples = samples.len();
        match self {
            Self::PhasedBiallelic(bytes) => {
                let mut needs_change = false;
                for s in 0..n_samples {
                    if is_female_absent && samples.is_female(s) {
                        needs_change = true;
                        break;
                    }
                    if samples.is_site_hemizygous_all1n(s, true, is_female_absent, is_all_1n) {
                        let code = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                        if code == 1 || code == 2 {
                            needs_change = true;
                            break;
                        }
                    }
                }
                if !needs_change {
                    return None;
                }
                let mut data = vec![0u8; n_samples.div_ceil(2)];
                let mut count = 0usize;
                for s in 0..n_samples {
                    let mut code = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                    if is_female_absent && samples.is_female(s) {
                        code = 8;
                    } else if samples.is_site_hemizygous_all1n(s, true, is_female_absent, is_all_1n)
                        && (code == 1 || code == 2)
                    {
                        code = 8;
                        count += 1;
                    }
                    data[s >> 1] |= code << ((s & 1) << 2);
                }
                Some((
                    Self::Biallelic4Bit {
                        data: data.into_boxed_slice(),
                        all_phased: false,
                        has_missing: true,
                    },
                    count,
                ))
            }
            Self::Biallelic4Bit { data, .. } => {
                let mut count = 0usize;
                let mut new_data: Option<Box<[u8]>> = None;
                for s in 0..n_samples {
                    let shift = (s & 1) << 2;
                    let code = (data[s >> 1] >> shift) & 0x0F;
                    if is_female_absent && samples.is_female(s) {
                        if code != 8 {
                            let buf = new_data.get_or_insert_with(|| data.clone());
                            buf[s >> 1] = (buf[s >> 1] & !(0x0F << shift)) | (8 << shift);
                        }
                    } else if samples.is_site_hemizygous_all1n(s, true, is_female_absent, is_all_1n)
                        && matches!(code, 1 | 2 | 5 | 6)
                    {
                        let buf = new_data.get_or_insert_with(|| data.clone());
                        buf[s >> 1] = (buf[s >> 1] & !(0x0F << shift)) | (8 << shift);
                        count += 1;
                    }
                }
                new_data.map(|d| {
                    (
                        Self::Biallelic4Bit {
                            data: d,
                            all_phased: false,
                            has_missing: true,
                        },
                        count,
                    )
                })
            }
            Self::PackedBed(bytes) => {
                let mut count = 0usize;
                let mut new_bytes: Option<Box<[u8]>> = None;
                for s in 0..n_samples {
                    let shift = (s & 3) << 1;
                    let code = (bytes[s >> 2] >> shift) & 0b11;
                    if is_female_absent && samples.is_female(s) {
                        if code != 0b01 {
                            let buf = new_bytes.get_or_insert_with(|| bytes.clone());
                            buf[s >> 2] = (buf[s >> 2] & !(0b11 << shift)) | (0b01 << shift);
                        }
                    } else if samples.is_site_hemizygous_all1n(s, true, is_female_absent, is_all_1n)
                        && code == 0b10
                    {
                        let buf = new_bytes.get_or_insert_with(|| bytes.clone());
                        buf[s >> 2] = (buf[s >> 2] & !(0b11 << shift)) | (0b01 << shift);
                        count += 1;
                    }
                }
                new_bytes.map(|b| (Self::PackedBed(b), count))
            }
            Self::Dense {
                alleles, phased, ..
            } => {
                let mut count = 0usize;
                let mut new_alleles: Option<Vec<i16>> = None;
                let mut new_phased: Option<BitArray> = None;
                for s in 0..n_samples {
                    let h = s << 1;
                    let a1 = alleles[h];
                    let a2 = alleles[h | 1];
                    if is_female_absent && samples.is_female(s) {
                        if a1 >= 0 || a2 >= 0 {
                            let al_buf = new_alleles.get_or_insert_with(|| alleles.to_vec());
                            let ph_buf = new_phased.get_or_insert_with(|| phased.clone());
                            al_buf[h] = -1;
                            al_buf[h | 1] = -1;
                            ph_buf.clear(s);
                        }
                    } else if samples.is_site_hemizygous_all1n(s, true, is_female_absent, is_all_1n)
                        && a1 >= 0
                        && a2 >= 0
                        && a1 != a2
                    {
                        let al_buf = new_alleles.get_or_insert_with(|| alleles.to_vec());
                        let ph_buf = new_phased.get_or_insert_with(|| phased.clone());
                        al_buf[h] = -1;
                        al_buf[h | 1] = -1;
                        ph_buf.clear(s);
                        count += 1;
                    }
                }
                match (new_alleles, new_phased) {
                    (Some(al), Some(ph)) => Some((Self::dense(al, ph), count)),
                    _ => None,
                }
            }
        }
    }

    #[inline]
    pub fn has_missing(&self, n_samples: usize) -> bool {
        match self {
            Self::PhasedBiallelic(_) => false,
            Self::Biallelic4Bit { has_missing, .. } | Self::Dense { has_missing, .. } => {
                *has_missing
            }
            Self::PackedBed(bytes) => {
                if n_samples == 0 {
                    return false;
                }
                let full = n_samples >> 2;
                if bytes[..full].iter().any(|&b| BED_MISSING_LUT[b as usize]) {
                    return true;
                }
                let rem = n_samples & 3;
                if rem > 0 {
                    let last = bytes[full];
                    for k in 0..rem {
                        if ((last >> (k << 1)) & 0b11) == 0b01 {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }

    #[inline]
    pub fn packed_bed_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::PackedBed(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Returns a copy of this row with biallelic alleles swapped (`0 <-> 1`), preserving phase & missingness.
    pub fn flip_biallelic(&self, n_samples: usize) -> Self {
        match self {
            Self::PhasedBiallelic(bytes) => {
                let mut flipped = bytes.to_vec();
                for b in &mut flipped {
                    *b = !*b;
                }
                mask_2bit_tail(&mut flipped, n_samples);
                Self::PhasedBiallelic(flipped.into_boxed_slice())
            }
            Self::Biallelic4Bit {
                data,
                all_phased,
                has_missing,
            } => {
                let mut flipped = vec![0u8; data.len()];
                for (byte_idx, &b) in data.iter().enumerate() {
                    let c0 = b & 0x0F;
                    let f0 = if c0 >= 8 { 8 } else { c0 ^ 0b11 };
                    let f1 = if byte_idx * 2 + 1 < n_samples {
                        let c1 = (b >> 4) & 0x0F;
                        if c1 >= 8 { 8 } else { c1 ^ 0b11 }
                    } else {
                        0
                    };
                    flipped[byte_idx] = f0 | (f1 << 4);
                }
                Self::Biallelic4Bit {
                    data: flipped.into_boxed_slice(),
                    all_phased: *all_phased,
                    has_missing: *has_missing,
                }
            }
            Self::PackedBed(bytes) => {
                let mut flipped: Vec<u8> = bytes.iter().map(|&b| BED_ROW_FLIP_LUT[b as usize]).collect();
                mask_2bit_tail(&mut flipped, n_samples);
                Self::PackedBed(flipped.into_boxed_slice())
            }
            Self::Dense {
                alleles,
                phased,
                all_phased,
                has_missing,
            } => {
                let flipped: Vec<i16> = alleles
                    .iter()
                    .map(|&a| if a < 0 { a } else { 1 - a })
                    .collect();
                Self::Dense {
                    alleles: flipped.into_boxed_slice(),
                    phased: phased.clone(),
                    all_phased: *all_phased,
                    has_missing: *has_missing,
                }
            }
        }
    }

    /// Slices sample range `start..end`, preserving compact representation.
    pub fn slice_samples(&self, start: usize, end: usize) -> Self {
        let chunk_n = end - start;
        match self {
            Self::PhasedBiallelic(bytes) => {
                Self::PhasedBiallelic(slice_2bit_samples(bytes, start, end))
            }
            Self::Biallelic4Bit { data, .. } => {
                let out_len = chunk_n.div_ceil(2);
                let mut out = vec![0u8; out_len];
                let mut all_phased = true;
                let mut has_missing = false;
                for (local_s, s) in (start..end).enumerate() {
                    let code = (data[s >> 1] >> ((s & 1) << 2)) & 0x0F;
                    if code >= 8 {
                        all_phased = false;
                        has_missing = true;
                    } else if code >= 4 {
                        all_phased = false;
                    }
                    out[local_s >> 1] |= code << ((local_s & 1) << 2);
                }
                Self::Biallelic4Bit {
                    data: out.into_boxed_slice(),
                    all_phased,
                    has_missing,
                }
            }
            Self::PackedBed(bytes) => Self::PackedBed(slice_2bit_samples(bytes, start, end)),
            Self::Dense { alleles, phased, .. } => {
                let sub_alleles = alleles[2 * start..2 * end].to_vec();
                let sub_phased = phased.restrict(start, end).expect("valid sample slice");
                Self::dense(sub_alleles, sub_phased)
            }
        }
    }
}

#[inline]
fn mask_2bit_tail(bytes: &mut [u8], n_samples: usize) {
    let rem = n_samples & 3;
    if rem > 0
        && let Some(last) = bytes.last_mut()
    {
        *last &= (1u8 << (rem << 1)) - 1;
    }
}

fn slice_2bit_samples(bytes: &[u8], start: usize, end: usize) -> Box<[u8]> {
    let chunk_n = end - start;
    let out_len = chunk_n.div_ceil(4);
    let mut out = vec![0u8; out_len];
    if out_len > 0 {
        if (start & 3) == 0 {
            let b0 = start >> 2;
            out.copy_from_slice(&bytes[b0..b0 + out_len]);
        } else {
            for (local_s, s) in (start..end).enumerate() {
                let code = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                out[local_s >> 2] |= code << ((local_s & 3) << 1);
            }
        }
        mask_2bit_tail(&mut out, chunk_n);
    }
    out.into_boxed_slice()
}

#[inline]
fn encode_4bit_gt(a1: i16, a2: i16, is_phased: bool) -> (u8, bool, bool) {
    if a1 < 0 || a2 < 0 {
        (8u8, false, true)
    } else {
        let c = ((a1 as u8) & 1) | (((a2 as u8) & 1) << 1);
        if is_phased {
            (c, true, false)
        } else {
            (4 | c, false, false)
        }
    }
}

/// Incremental builder for biallelic target rows: uses 2-bit phased storage by default and
/// promotes in-place to 4-bit storage only if an unphased or missing sample is encountered.
pub struct BiallelicRowBuilder {
    n_samples: usize,
    storage: BiallelicBuilderState,
}

enum BiallelicBuilderState {
    Phased2Bit(Vec<u8>),
    General4Bit {
        data: Vec<u8>,
        all_phased: bool,
        has_missing: bool,
    },
}

impl BiallelicRowBuilder {
    #[inline]
    pub fn new(n_samples: usize) -> Self {
        Self {
            n_samples,
            storage: BiallelicBuilderState::Phased2Bit(vec![0u8; n_samples.div_ceil(4)]),
        }
    }

    #[inline]
    pub fn push(&mut self, sample: usize, a1: i16, a2: i16, is_phased: bool) {
        debug_assert!(sample < self.n_samples);
        match self.storage {
            BiallelicBuilderState::Phased2Bit(ref mut bytes) => {
                if is_phased && (a1 == 0 || a1 == 1) && (a2 == 0 || a2 == 1) {
                    let code = (a1 as u8) | ((a2 as u8) << 1);
                    bytes[sample >> 2] |= code << ((sample & 3) << 1);
                    return;
                }
                // Promote 0..sample into 4-bit nibble representation.
                let mut data = vec![0u8; self.n_samples.div_ceil(2)];
                for s in 0..sample {
                    let c = (bytes[s >> 2] >> ((s & 3) << 1)) & 0b11;
                    data[s >> 1] |= c << ((s & 1) << 2);
                }
                let (code, all_phased, has_missing) = encode_4bit_gt(a1, a2, is_phased);
                data[sample >> 1] |= code << ((sample & 1) << 2);
                self.storage = BiallelicBuilderState::General4Bit {
                    data,
                    all_phased,
                    has_missing,
                };
            }
            BiallelicBuilderState::General4Bit {
                ref mut data,
                ref mut all_phased,
                ref mut has_missing,
            } => {
                let (code, phased, missing) = encode_4bit_gt(a1, a2, is_phased);
                *all_phased &= phased;
                *has_missing |= missing;
                data[sample >> 1] |= code << ((sample & 1) << 2);
            }
        }
    }

    #[inline]
    pub fn finish(self) -> TargetRow {
        match self.storage {
            BiallelicBuilderState::Phased2Bit(bytes) => {
                TargetRow::PhasedBiallelic(bytes.into_boxed_slice())
            }
            BiallelicBuilderState::General4Bit {
                data,
                all_phased,
                has_missing,
            } => TargetRow::Biallelic4Bit {
                data: data.into_boxed_slice(),
                all_phased,
                has_missing,
            },
        }
    }
}

/// Unphased or partially phased target genotypes (`BasicGT` + `SplicedGT` equivalent),
/// backed per-marker by shared [`TargetRow`] representations and optional overlap prefix override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetGT {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    rows: Vec<Arc<TargetRow>>,
    all_phased: bool,
    spliced: Option<SplicedOverlap>,
}

impl TargetGT {
    /// Creates a `TargetGT` from pre-built per-marker [`TargetRow`]s (zero sample data copies).
    pub fn from_rows(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        rows: Vec<Arc<TargetRow>>,
    ) -> Result<Self> {
        let n_markers = markers.len();
        let n_samples = samples.len();
        if rows.len() != n_markers {
            bail!(
                "TargetGT rows.len() ({}) != markers.len() ({n_markers})",
                rows.len()
            );
        }
        let all_phased = n_markers == 0 || n_samples == 0 || rows.iter().all(|r| r.is_all_phased());
        Ok(Self {
            markers,
            samples,
            rows,
            all_phased,
            spliced: None,
        })
    }

    /// Creates a `TargetGT` from marker-major alleles and per-(marker, sample) phase flags,
    /// automatically bit-packing biallelic markers.
    pub fn new(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        alleles: Vec<i16>,
        phased: BitArray,
    ) -> Result<Self> {
        let n_markers = markers.len();
        let n_samples = samples.len();
        let n_haps = 2 * n_samples;
        if alleles.len() != n_markers * n_haps {
            bail!(
                "TargetGT alleles.len() ({}) != n_markers*n_haps ({})",
                alleles.len(),
                n_markers * n_haps
            );
        }
        if phased.len() != n_markers * n_samples {
            bail!(
                "TargetGT phased.len() ({}) != n_markers*n_samples ({})",
                phased.len(),
                n_markers * n_samples
            );
        }
        let mut rows = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            let a_row = &alleles[m * n_haps..(m + 1) * n_haps];
            if markers.n_alleles(m) <= 2 {
                let mut builder = BiallelicRowBuilder::new(n_samples);
                for (s, &[a1, a2]) in a_row.as_chunks::<2>().0.iter().enumerate() {
                    builder.push(s, a1, a2, phased.get(m * n_samples + s));
                }
                rows.push(Arc::new(builder.finish()));
            } else {
                let row_phased = phased.restrict(m * n_samples, (m + 1) * n_samples)?;
                rows.push(Arc::new(TargetRow::dense(a_row.to_vec(), row_phased)));
            }
        }
        Self::from_rows(markers, samples, rows)
    }

    /// Creates an unphased `TargetGT` backed directly by packed 2-bit PLINK1 `.bed` SNP-major rows.
    pub fn from_packed_bed(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        rows: Vec<u8>,
    ) -> Result<Self> {
        let n_markers = markers.len();
        let n_samples = samples.len();
        let bytes_per_snp = n_samples.div_ceil(4);
        let expected_len = n_markers
            .checked_mul(bytes_per_snp)
            .ok_or_else(|| anyhow::anyhow!("packed BED buffer size overflow"))?;
        if rows.len() != expected_len {
            bail!(
                "TargetGT packed BED rows.len() ({}) != n_markers*bytes_per_snp ({expected_len})",
                rows.len()
            );
        }
        let mut target_rows = Vec::with_capacity(n_markers);
        for m in 0..n_markers {
            if markers.n_alleles(m) > 2 {
                bail!(
                    "TargetGT packed BED requires <= 2 alleles at marker {m}, got {}",
                    markers.n_alleles(m)
                );
            }
            let base = m * bytes_per_snp;
            target_rows.push(Arc::new(TargetRow::PackedBed(
                rows[base..base + bytes_per_snp].to_vec().into_boxed_slice(),
            )));
        }
        Self::from_rows(markers, samples, target_rows)
    }

    /// Creates a `SplicedGT`-equivalent `TargetGT` overriding the initial
    /// `phased_overlap.n_markers()` markers with `phased_overlap`.
    pub fn with_spliced_overlap(mut self, phased_overlap: Arc<HaplotypeMatrix>) -> Result<Self> {
        let ov = phased_overlap.n_markers();
        if ov >= self.n_markers() {
            bail!(
                "spliced overlap markers ({ov}) must be < target markers ({})",
                self.n_markers()
            );
        }
        if self.samples.ids() != phased_overlap.samples().ids() {
            bail!("spliced overlap samples do not match target samples");
        }
        for m in 0..ov {
            if self.markers.chrom_idx(m) != phased_overlap.markers().chrom_idx(m)
                || self.markers.pos(m) != phased_overlap.markers().pos(m)
                || self.markers.alleles_raw(m) != phased_overlap.markers().alleles_raw(m)
            {
                bail!("spliced overlap marker {m} does not match target marker");
            }
        }
        self.spliced = Some(SplicedOverlap {
            overlap_markers: ov,
            phased_overlap,
        });
        Ok(self)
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
    pub fn n_haps(&self) -> usize {
        2 * self.samples.len()
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn markers_arc(&self) -> &Arc<MarkerTable> {
        &self.markers
    }

    #[inline]
    pub fn samples(&self) -> &SampleTable {
        &self.samples
    }

    #[inline]
    pub fn samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    #[inline]
    pub fn is_all_phased(&self) -> bool {
        self.all_phased
    }

    /// Returns `true` if any active (post-spliced-overlap) haplotype allele is missing (`< 0`).
    pub fn has_missing_alleles(&self) -> bool {
        let n_markers = self.n_markers();
        let n_samples = self.n_samples();
        let start_m = self
            .spliced
            .as_ref()
            .map_or(0, |sp| sp.overlap_markers)
            .min(n_markers);
        if start_m >= n_markers || n_samples == 0 {
            return false;
        }
        let tail = &self.rows[start_m..];
        if (n_markers - start_m).saturating_mul(n_samples) >= (1 << 18) {
            tail.par_iter().any(|r| r.has_missing(n_samples))
        } else {
            tail.iter().any(|r| r.has_missing(n_samples))
        }
    }

    /// Masks contradictory heterozygous input genotypes for hemizygous samples (and any
    /// non-missing input genotypes for female samples on `female_absent` MSY markers) to missing.
    /// Returns the count of contradictory heterozygous genotypes masked.
    pub fn sanitize_haploid_regions(&mut self, regions: &crate::core::HaploidRegions) -> usize {
        if regions.is_empty() {
            return 0;
        }
        let ov = self.spliced_overlap_markers();
        let mut replaced = 0usize;
        let mut any_row_changed = false;
        for m in ov..self.n_markers() {
            if let Some(props) = regions.props_at(self.markers.chrom_idx(m), self.markers.pos(m))
                && let Some((new_row, cnt)) = self.rows[m].sanitize_hemizygous_hets_all1n(
                    &self.samples,
                    props.is_female_absent(),
                    props.is_all_1n(),
                )
            {
                self.rows[m] = Arc::new(new_row);
                replaced += cnt;
                any_row_changed = true;
            }
        }
        if any_row_changed {
            self.all_phased = self.rows.iter().all(|r| r.is_all_phased());
            if replaced > 0 {
                log::warn!(
                    "Masked {replaced} contradictory heterozygous input genotype(s) for hemizygous samples in haploid region(s) to missing"
                );
            }
        }
        replaced
    }

    #[inline]
    pub fn row(&self, marker: usize) -> &TargetRow {
        &self.rows[marker]
    }

    #[inline]
    pub fn spliced_overlap_markers(&self) -> usize {
        self.spliced.as_ref().map_or(0, |sp| sp.overlap_markers)
    }

    /// Returns whether `sample` is phased at `marker`.
    #[inline]
    pub fn is_phased(&self, marker: usize, sample: usize) -> bool {
        if let Some(ref sp) = self.spliced
            && marker < sp.overlap_markers
        {
            return true;
        }
        self.rows[marker].is_phased(sample)
    }

    /// Returns the allele at `(marker, hap)`, or `-1` if missing.
    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> i16 {
        if let Some(ref sp) = self.spliced
            && marker < sp.overlap_markers
        {
            return sp.phased_overlap.allele(marker, hap) as i16;
        }
        self.rows[marker].allele(hap)
    }

    /// Restricts `TargetGT` to `range`, preserving `SplicedGT` semantics without copying sample rows.
    pub fn restrict_range(&self, range: Range<usize>) -> Result<Self> {
        let sub_markers = Arc::new(self.markers.restrict_range(range.clone())?);
        let n_haps = self.n_haps();
        let n_samples = self.n_samples();

        if let Some(ref sp) = self.spliced
            && range.end <= sp.overlap_markers
        {
            let mut ov_rows = Vec::with_capacity(range.len());
            for (new_m, old_m) in range.enumerate() {
                if sub_markers.n_alleles(new_m) <= 2 {
                    let mut bytes = vec![0u8; n_samples.div_ceil(4)];
                    for h in 0..n_haps {
                        if sp.phased_overlap.allele(old_m, h) != 0 {
                            bytes[h >> 3] |= 1u8 << (h & 7);
                        }
                    }
                    ov_rows.push(Arc::new(TargetRow::PhasedBiallelic(bytes.into_boxed_slice())));
                } else {
                    let mut ov_alleles = Vec::with_capacity(n_haps);
                    for h in 0..n_haps {
                        ov_alleles.push(sp.phased_overlap.allele(old_m, h) as i16);
                    }
                    let phased = BitArray::new_all_set(n_samples);
                    ov_rows.push(Arc::new(TargetRow::dense(ov_alleles, phased)));
                }
            }
            return Self::from_rows(sub_markers, self.samples.clone(), ov_rows);
        }

        let sub_rows = self.rows[range.clone()].to_vec();
        let mut out = Self::from_rows(sub_markers, self.samples.clone(), sub_rows)?;

        if let Some(ref sp) = self.spliced
            && range.start < sp.overlap_markers
            && range.end > sp.overlap_markers
        {
            let ov = Arc::new(sp.phased_overlap.restrict_markers(range.start..sp.overlap_markers)?);
            out = out.with_spliced_overlap(ov)?;
        }
        Ok(out)
    }

    /// Slices a contiguous sample range `start..end`, preserving compact per-marker representations.
    pub fn slice_samples(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.n_samples() {
            bail!(
                "invalid sample slice {start}..{end} for n_samples={}",
                self.n_samples()
            );
        }
        let sub_samples = Arc::new(self.samples.restrict_range(start..end)?);
        let n_markers = self.n_markers();
        let chunk_n = end - start;

        let sub_rows: Vec<Arc<TargetRow>> = if n_markers.saturating_mul(chunk_n) >= (1 << 18) {
            self.rows
                .par_iter()
                .map(|r| Arc::new(r.slice_samples(start, end)))
                .collect()
        } else {
            self.rows
                .iter()
                .map(|r| Arc::new(r.slice_samples(start, end)))
                .collect()
        };
        let mut out = Self::from_rows(self.markers.clone(), sub_samples, sub_rows)?;
        if let Some(ref sp) = self.spliced {
            let mut ov_hm = sp.phased_overlap.slice_samples(start, end)?;
            if sp.overlap_markers < ov_hm.n_markers() {
                ov_hm = ov_hm.restrict_markers(0..sp.overlap_markers)?;
            }
            out = out.with_spliced_overlap(Arc::new(ov_hm))?;
        }
        Ok(out)
    }

    /// Restricts markers to arbitrary strictly increasing `indices`, preserving compact `Arc<TargetRow>` storage.
    pub fn restrict_markers(
        &self,
        restricted_markers: Arc<MarkerTable>,
        indices: &[usize],
    ) -> Result<Self> {
        let sub_rows: Vec<Arc<TargetRow>> =
            indices.iter().map(|&old_m| Arc::clone(&self.rows[old_m])).collect();
        Self::from_rows(restricted_markers, self.samples.clone(), sub_rows)
    }

    /// Computes per-marker, per-allele carrier sample lists matching `beagle5/vcf/Window.java:carriers`.
    ///
    /// Target samples occupy indices `0..n_targ_samples`, and reference samples (if provided)
    /// occupy `n_targ_samples..(n_targ_samples + n_ref_samples)`.
    pub fn carriers(
        &self,
        max_carriers: usize,
        restrict_ref_gt: Option<&RefPanel>,
    ) -> Vec<Vec<CarrierList>> {
        self.carriers_with_mask(max_carriers, restrict_ref_gt, None)
    }

    /// Computes per-marker, per-allele carrier sample lists, optionally excluding known female
    /// target samples at `female_absent` (MSY) sites and respecting compacted reference ploidy.
    pub fn carriers_with_mask(
        &self,
        max_carriers: usize,
        restrict_ref_gt: Option<&RefPanel>,
        female_absent_mask: Option<&BitArray>,
    ) -> Vec<Vec<CarrierList>> {
        let n_markers = self.n_markers();
        let n_targ_samples = self.n_samples();
        let n_ref_samples = restrict_ref_gt.map_or(0, |r| r.n_samples());
        let spliced_ov = self.spliced_overlap_markers();

        let compute_marker = |m: usize| -> Vec<CarrierList> {
            let n_alleles = self.markers.n_alleles(m) as usize;
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_alleles];
            let mut hi_freq_alleles = 0usize;
            let is_fa = female_absent_mask.is_some_and(|bm| bm.get(m));

            #[inline(always)]
            fn push_carrier(
                lists: &mut [Vec<u32>],
                al: usize,
                sample: u32,
                max_carriers: usize,
                hi_freq_alleles: &mut usize,
            ) {
                let l = &mut lists[al];
                if l.len() <= max_carriers {
                    l.push(sample);
                    if l.len() > max_carriers {
                        *hi_freq_alleles += 1;
                    }
                }
            }

            if n_alleles == 2
                && m >= spliced_ov
                && !is_fa
                && let TargetRow::PackedBed(bytes) = self.rows[m].as_ref()
            {
                let full_bytes = n_targ_samples >> 2;
                let rem = n_targ_samples & 3;
                for (byte_idx, &b) in bytes.iter().enumerate() {
                    let count = if byte_idx < full_bytes { 4 } else { rem };
                    let base_s = (byte_idx << 2) as u32;
                    let mut raw = b;
                    for k in 0..(count as u32) {
                        let code = raw & 0b11;
                        let s = base_s + k;
                        match code {
                            0b00 => push_carrier(&mut lists, 1, s, max_carriers, &mut hi_freq_alleles),
                            0b10 => {
                                push_carrier(&mut lists, 0, s, max_carriers, &mut hi_freq_alleles);
                                push_carrier(&mut lists, 1, s, max_carriers, &mut hi_freq_alleles);
                            }
                            0b11 => push_carrier(&mut lists, 0, s, max_carriers, &mut hi_freq_alleles),
                            _ => {}
                        }
                        if hi_freq_alleles == 2 {
                            break;
                        }
                        raw >>= 2;
                    }
                    if hi_freq_alleles == 2 {
                        break;
                    }
                }
            } else if n_alleles > 0 {
                for s in 0..n_targ_samples {
                    if is_fa && self.samples.is_female(s) {
                        continue;
                    }
                    let h1 = s << 1;
                    let a1 = self.allele(m, h1);
                    let a2 = self.allele(m, h1 | 1);
                    if a1 >= 0 {
                        push_carrier(
                            &mut lists,
                            a1 as usize,
                            s as u32,
                            max_carriers,
                            &mut hi_freq_alleles,
                        );
                    }
                    if a2 >= 0 && a2 != a1 {
                        push_carrier(
                            &mut lists,
                            a2 as usize,
                            s as u32,
                            max_carriers,
                            &mut hi_freq_alleles,
                        );
                    }
                    if hi_freq_alleles == n_alleles {
                        break;
                    }
                }
            }

            if hi_freq_alleles < n_alleles
                && let Some(ref_gt) = restrict_ref_gt
            {
                for s in 0..n_ref_samples {
                    let h_range = ref_gt.sample_hap_range(s);
                    if h_range.is_empty() {
                        continue;
                    }
                    if is_fa && ref_gt.is_hap_skipped_at_haploid(h_range.start, true) {
                        continue;
                    }
                    let shifted = (n_targ_samples + s) as u32;
                    let mut prev_al: Option<usize> = None;
                    for h in h_range {
                        if is_fa && ref_gt.is_hap_skipped_at_haploid(h, true) {
                            continue;
                        }
                        let a = ref_gt.allele(m, h) as usize;
                        if prev_al != Some(a) {
                            push_carrier(&mut lists, a, shifted, max_carriers, &mut hi_freq_alleles);
                            prev_al = Some(a);
                        }
                    }
                    if hi_freq_alleles == n_alleles {
                        break;
                    }
                }
            }

            lists
                .into_iter()
                .map(|l| {
                    if l.is_empty() {
                        CarrierList::ZeroFreq
                    } else if l.len() <= max_carriers {
                        CarrierList::Carriers(l)
                    } else {
                        CarrierList::HighFreq
                    }
                })
                .collect()
        };

        if n_markers.saturating_mul(n_targ_samples + n_ref_samples) >= (1 << 16) {
            (0..n_markers).into_par_iter().map(compute_marker).collect()
        } else {
            (0..n_markers).map(compute_marker).collect()
        }
    }
}

/// Compact per-marker reference panel storage (`beagle5/vcf/RefGTRec.java` variants).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefRecord {
    SeqCoded {
        block_id: u32,
        hap_to_seq: Arc<[u16]>,
        seq_to_allele: Box<[u8]>,
    },
    AlleleCoded {
        major_allele: u8,
        minor_haps: Vec<Box<[u32]>>,
    },
    DenseBits {
        bits_per_allele: u8,
        words: Box<[u64]>,
    },
}

impl RefRecord {
    /// Packs `hap_alleles` (`0..n_alleles`) into a `DenseBits` record.
    pub fn dense_from_alleles(n_alleles: u16, hap_alleles: &[u8]) -> Self {
        let bpa = crate::core::marker::bits_per_allele(n_alleles);
        if bpa == 0 {
            return Self::DenseBits {
                bits_per_allele: 0,
                words: Box::new([]),
            };
        }
        let total_bits = hap_alleles.len() * (bpa as usize);
        let n_words = total_bits.div_ceil(64);
        let mut words = vec![0u64; n_words];
        for (h, &al) in hap_alleles.iter().enumerate() {
            let start = h * (bpa as usize);
            for b in 0..(bpa as usize) {
                if ((al >> b) & 1) == 1 {
                    let bit_idx = start + b;
                    words[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
                }
            }
        }
        Self::DenseBits {
            bits_per_allele: bpa,
            words: words.into_boxed_slice(),
        }
    }

    /// Returns `true` when both records are `SeqCoded` and share the same haplotype-to-sequence mapping.
    #[inline]
    pub fn same_seq_block(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::SeqCoded {
                    block_id: b0,
                    hap_to_seq: h0,
                    ..
                },
                Self::SeqCoded {
                    block_id: b1,
                    hap_to_seq: h1,
                    ..
                },
            ) => *b0 == *b1 && (Arc::ptr_eq(h0, h1) || h0.as_ref() == h1.as_ref()),
            _ => false,
        }
    }

    /// Returns the allele carried by `hap` at this marker.
    #[inline]
    pub fn allele(&self, hap: usize) -> u8 {
        match self {
            RefRecord::SeqCoded {
                hap_to_seq,
                seq_to_allele,
                ..
            } => {
                let seq = hap_to_seq[hap] as usize;
                seq_to_allele[seq]
            }
            RefRecord::AlleleCoded {
                major_allele,
                minor_haps,
            } => {
                let hap_u32 = hap as u32;
                for (al, haps) in minor_haps.iter().enumerate() {
                    if al != (*major_allele as usize) && haps.binary_search(&hap_u32).is_ok() {
                        return al as u8;
                    }
                }
                *major_allele
            }
            RefRecord::DenseBits {
                bits_per_allele,
                words,
            } => {
                let bpa = *bits_per_allele as usize;
                if bpa == 0 {
                    return 0;
                }
                if bpa == 1 {
                    return ((words[hap >> 6] >> (hap & 63)) & 1) as u8;
                }
                let start = hap * bpa;
                let word_idx = start >> 6;
                let bit_off = start & 63;
                let mask = (1u64 << bpa) - 1;
                if bit_off + bpa <= 64 {
                    ((words[word_idx] >> bit_off) & mask) as u8
                } else {
                    let lo = words[word_idx] >> bit_off;
                    let hi = words[word_idx + 1] << (64 - bit_off);
                    ((lo | hi) & mask) as u8
                }
            }
        }
    }

    /// Unpacks all haplotype alleles for this marker into `out` (`len == n_haps`).
    pub fn fill_alleles(&self, out: &mut [u8]) {
        match self {
            RefRecord::SeqCoded {
                hap_to_seq,
                seq_to_allele,
                ..
            } => {
                assert_eq!(out.len(), hap_to_seq.len());
                for (dst, &seq) in out.iter_mut().zip(hap_to_seq.iter()) {
                    *dst = seq_to_allele[seq as usize];
                }
            }
            RefRecord::AlleleCoded {
                major_allele,
                minor_haps,
            } => {
                let maj = *major_allele;
                out.fill(maj);
                for (al, haps) in minor_haps.iter().enumerate() {
                    if al != (maj as usize) {
                        let a_u8 = al as u8;
                        for &h in haps {
                            out[h as usize] = a_u8;
                        }
                    }
                }
            }
            RefRecord::DenseBits {
                bits_per_allele,
                words,
            } => {
                let bpa = *bits_per_allele as usize;
                if bpa == 0 {
                    out.fill(0);
                } else if bpa == 1 {
                    for (chunk_idx, dst_chunk) in out.chunks_mut(64).enumerate() {
                        let mut w = words[chunk_idx];
                        for dst in dst_chunk {
                            *dst = (w & 1) as u8;
                            w >>= 1;
                        }
                    }
                } else {
                    for (h, dst) in out.iter_mut().enumerate() {
                        *dst = self.allele(h);
                    }
                }
            }
        }
    }
}

/// Phased reference panel (`beagle5/vcf/RefGT.java`), supporting variable-ploidy
/// (`0n`/`1n`/`2n`) compaction on all-haploid windows and skip masks on mixed PAR+haploid windows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefPanel {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    records: Vec<RefRecord>,
    n_haps: usize,
    hap_offsets: Option<Arc<[u32]>>,
    msy_missing_samples: Option<Arc<BitArray>>,
    haploid_gt_samples: Option<Arc<BitArray>>,
    haploid_skip_haps: Option<Arc<BitArray>>,
    msy_skip_haps: Option<Arc<BitArray>>,
    haploid_prepared: bool,
}

impl RefPanel {
    pub fn new(
        markers: Arc<MarkerTable>,
        samples: Arc<SampleTable>,
        records: Vec<RefRecord>,
    ) -> Result<Self> {
        if markers.len() != records.len() {
            bail!(
                "markers.len() ({}) != records.len() ({})",
                markers.len(),
                records.len()
            );
        }
        let n_haps = 2 * samples.len();
        Ok(Self {
            markers,
            samples,
            records,
            n_haps,
            hap_offsets: None,
            msy_missing_samples: None,
            haploid_gt_samples: None,
            haploid_skip_haps: None,
            msy_skip_haps: None,
            haploid_prepared: false,
        })
    }

    pub fn set_msy_missing_samples(&mut self, mask: Arc<BitArray>) {
        self.msy_missing_samples = Some(mask);
    }

    pub fn set_haploid_gt_samples(&mut self, mask: Arc<BitArray>) {
        self.haploid_gt_samples = Some(mask);
    }

    #[inline]
    pub fn is_msy_missing_sample(&self, sample: usize) -> bool {
        self.msy_missing_samples
            .as_ref()
            .is_some_and(|m| m.get(sample))
    }

    #[inline]
    pub fn has_haploid_gt_samples(&self) -> bool {
        self.haploid_gt_samples.is_some()
    }

    #[inline]
    pub fn is_haploid_gt_sample(&self, sample: usize) -> bool {
        self.haploid_gt_samples
            .as_ref()
            .is_some_and(|m| m.get(sample))
    }

    #[inline]
    pub fn is_compacted(&self) -> bool {
        self.hap_offsets.is_some()
    }

    #[inline]
    pub fn has_haploid_skip_mask(&self, is_female_absent: bool) -> bool {
        if is_female_absent {
            self.msy_skip_haps.is_some()
        } else {
            self.haploid_skip_haps.is_some()
        }
    }

    #[inline]
    pub fn haploid_skip_mask(&self, is_female_absent: bool) -> Option<&BitArray> {
        if is_female_absent {
            self.msy_skip_haps.as_deref()
        } else {
            self.haploid_skip_haps.as_deref()
        }
    }

    #[inline]
    pub fn haploid_skip_mask_arc(&self, is_female_absent: bool) -> Option<&Arc<BitArray>> {
        if is_female_absent {
            self.msy_skip_haps.as_ref()
        } else {
            self.haploid_skip_haps.as_ref()
        }
    }

    #[inline]
    pub fn is_hap_skipped_at_haploid(&self, hap: usize, is_female_absent: bool) -> bool {
        if is_female_absent {
            self.msy_skip_haps.as_ref().is_some_and(|m| m.get(hap))
        } else {
            self.haploid_skip_haps.as_ref().is_some_and(|m| m.get(hap))
        }
    }

    #[inline]
    pub fn sample_hap_range(&self, sample: usize) -> Range<usize> {
        if let Some(ref off) = self.hap_offsets {
            (off[sample] as usize)..(off[sample + 1] as usize)
        } else {
            (sample << 1)..((sample << 1) + 2)
        }
    }

    /// Deduplicates `1n` male reference haplotypes and removes `0n` MSY female/missing columns on
    /// all-haploid windows, or populates per-haplotype skip masks on mixed PAR+haploid windows.
    /// Idempotent across repeated calls.
    pub fn prepare_for_haploid(&mut self, regions: &crate::core::marker::HaploidRegions) -> Result<()> {
        if self.haploid_prepared || !regions.has_any_configured() {
            return Ok(());
        }
        let masks = regions.marker_masks(&self.markers);
        let Some((_, all_haploid)) = masks.haploid else {
            self.haploid_prepared = true;
            return Ok(());
        };
        let n_samples = self.samples.len();
        let all_female_absent = masks.female_absent.as_ref().is_some_and(|&(_, all)| all);
        let any_female_absent = masks.female_absent.is_some();
        let all_1n = masks.all_1n.as_ref().is_some_and(|&(_, all)| all);
        let any_all_1n = masks.all_1n.is_some();

        if all_haploid && (all_female_absent || all_1n || (!any_female_absent && !any_all_1n)) {
            let mut offsets = Vec::with_capacity(n_samples + 1);
            let mut kept_old_haps = Vec::with_capacity(n_samples * 2);
            let mut old_to_new = vec![u32::MAX; n_samples * 2];
            offsets.push(0u32);
            for s in 0..n_samples {
                let msy_abs = all_female_absent
                    && (self.samples.is_female(s)
                        || self.msy_missing_samples.as_ref().is_some_and(|b| b.get(s)));
                let copies = if msy_abs {
                    0usize
                } else if all_female_absent
                    || all_1n
                    || !self.samples.is_diploid(s)
                    || self.samples.is_hemizygous(s)
                    || self.haploid_gt_samples.as_ref().is_some_and(|b| b.get(s))
                {
                    1usize
                } else {
                    2usize
                };
                for c in 0..copies {
                    let old_h = (s << 1) + c;
                    let new_h = kept_old_haps.len() as u32;
                    kept_old_haps.push(old_h);
                    old_to_new[old_h] = new_h;
                }
                offsets.push(kept_old_haps.len() as u32);
            }

            if kept_old_haps.len() == n_samples * 2 {
                self.haploid_prepared = true;
                return Ok(());
            }
            if kept_old_haps.is_empty() {
                bail!(
                    "reference panel has 0 biological haplotypes after excluding female/missing samples in MSY region"
                );
            }

            let new_n_haps = kept_old_haps.len();
            let mut seq_cache: FxHashMap<usize, Arc<[u16]>> = FxHashMap::default();
            let mut new_records = Vec::with_capacity(self.records.len());
            for rec in &self.records {
                let compacted = match rec {
                    RefRecord::SeqCoded {
                        block_id,
                        hap_to_seq,
                        seq_to_allele,
                    } => {
                        let key = Arc::as_ptr(hap_to_seq) as *const () as usize;
                        let new_h2s = if let Some(cached) = seq_cache.get(&key) {
                            Arc::clone(cached)
                        } else {
                            let mapped: Arc<[u16]> = kept_old_haps
                                .iter()
                                .map(|&old_h| hap_to_seq[old_h])
                                .collect::<Vec<_>>()
                                .into();
                            seq_cache.insert(key, Arc::clone(&mapped));
                            mapped
                        };
                        RefRecord::SeqCoded {
                            block_id: *block_id,
                            hap_to_seq: new_h2s,
                            seq_to_allele: seq_to_allele.clone(),
                        }
                    }
                    RefRecord::AlleleCoded {
                        major_allele,
                        minor_haps,
                    } => {
                        let new_minor: Vec<Box<[u32]>> = minor_haps
                            .iter()
                            .map(|list| {
                                list.iter()
                                    .filter_map(|&old_h| {
                                        let nh = old_to_new[old_h as usize];
                                        (nh != u32::MAX).then_some(nh)
                                    })
                                    .collect::<Vec<_>>()
                                    .into_boxed_slice()
                            })
                            .collect();
                        RefRecord::AlleleCoded {
                            major_allele: *major_allele,
                            minor_haps: new_minor,
                        }
                    }
                    RefRecord::DenseBits {
                        bits_per_allele,
                        words,
                    } => {
                        let bpa = *bits_per_allele as usize;
                        if bpa == 0 {
                            RefRecord::DenseBits {
                                bits_per_allele: 0,
                                words: Box::new([]),
                            }
                        } else {
                            let total_bits = new_n_haps * bpa;
                            let mut new_words = vec![0u64; total_bits.div_ceil(64)];
                            let mask = (1u64 << bpa) - 1;
                            for (new_h, &old_h) in kept_old_haps.iter().enumerate() {
                                let al = if bpa == 1 {
                                    (words[old_h >> 6] >> (old_h & 63)) & 1
                                } else {
                                    let start = old_h * bpa;
                                    let wi = start >> 6;
                                    let bo = start & 63;
                                    if bo + bpa <= 64 {
                                        (words[wi] >> bo) & mask
                                    } else {
                                        ((words[wi] >> bo) | (words[wi + 1] << (64 - bo))) & mask
                                    }
                                };
                                if al != 0 {
                                    let dst = new_h * bpa;
                                    let wi = dst >> 6;
                                    let bo = dst & 63;
                                    new_words[wi] |= al << bo;
                                    if bo + bpa > 64 {
                                        new_words[wi + 1] |= al >> (64 - bo);
                                    }
                                }
                            }
                            RefRecord::DenseBits {
                                bits_per_allele: *bits_per_allele,
                                words: new_words.into_boxed_slice(),
                            }
                        }
                    }
                };
                new_records.push(compacted);
            }
            self.records = new_records;
            self.n_haps = new_n_haps;
            self.hap_offsets = Some(Arc::from(offsets));
            self.haploid_skip_haps = None;
            self.msy_skip_haps = None;
            self.haploid_prepared = true;
            return Ok(());
        }

        // Mixed PAR+haploid (or mixed X+MSY) window: retain 2 slots/sample and flag skipped haps.
        let mut hap_skip: Option<BitArray> = None;
        let mut msy_skip: Option<BitArray> = None;
        for s in 0..n_samples {
            if all_1n
                || !self.samples.is_diploid(s)
                || self.samples.is_hemizygous(s)
                || self.haploid_gt_samples.as_ref().is_some_and(|b| b.get(s))
            {
                hap_skip
                    .get_or_insert_with(|| BitArray::new(n_samples * 2))
                    .set((s << 1) | 1);
            }
            if any_female_absent {
                let m = msy_skip.get_or_insert_with(|| BitArray::new(n_samples * 2));
                let msy_abs = self.samples.is_female(s)
                    || self.msy_missing_samples.as_ref().is_some_and(|b| b.get(s));
                if msy_abs {
                    m.set(s << 1);
                }
                m.set((s << 1) | 1);
            }
        }
        self.haploid_skip_haps = hap_skip.map(Arc::new);
        self.msy_skip_haps = msy_skip.map(Arc::new);
        self.haploid_prepared = true;
        Ok(())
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
    pub fn n_haps(&self) -> usize {
        self.n_haps
    }

    #[inline]
    pub fn markers(&self) -> &MarkerTable {
        &self.markers
    }

    #[inline]
    pub fn markers_arc(&self) -> &Arc<MarkerTable> {
        &self.markers
    }

    #[inline]
    pub fn samples(&self) -> &SampleTable {
        &self.samples
    }

    #[inline]
    pub fn samples_arc(&self) -> &Arc<SampleTable> {
        &self.samples
    }

    #[inline]
    pub fn record(&self, marker: usize) -> &RefRecord {
        &self.records[marker]
    }

    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> u8 {
        self.records[marker].allele(hap)
    }

    /// Unpacks all haplotype alleles at `marker` into `out` (`len == n_haps`).
    #[inline]
    pub fn fill_marker_alleles(&self, marker: usize, out: &mut [u8]) {
        self.records[marker].fill_alleles(out);
    }

    /// Returns a restricted `RefPanel` using caller-supplied restricted `MarkerTable`
    /// and strictly increasing marker `indices`, matching `RefGT.restrict(Markers, int[])`.
    pub fn restrict(&self, restricted_markers: Arc<MarkerTable>, indices: &[usize]) -> Result<Self> {
        if restricted_markers.len() != indices.len() {
            bail!(
                "restricted_markers.len() ({}) != indices.len() ({})",
                restricted_markers.len(),
                indices.len()
            );
        }
        let mut recs = Vec::with_capacity(indices.len());
        let mut prev: Option<usize> = None;
        for &idx in indices {
            if let Some(p) = prev
                && idx <= p
            {
                bail!("restrict indices must be strictly increasing: {p} then {idx}");
            }
            if idx >= self.records.len() {
                bail!("marker index {idx} out of bounds");
            }
            prev = Some(idx);
            recs.push(self.records[idx].clone());
        }
        Ok(Self {
            markers: restricted_markers,
            samples: self.samples.clone(),
            records: recs,
            n_haps: self.n_haps,
            hap_offsets: self.hap_offsets.clone(),
            msy_missing_samples: self.msy_missing_samples.clone(),
            haploid_gt_samples: self.haploid_gt_samples.clone(),
            haploid_skip_haps: self.haploid_skip_haps.clone(),
            msy_skip_haps: self.msy_skip_haps.clone(),
            haploid_prepared: self.haploid_prepared,
        })
    }

    /// Restricts `RefPanel` to a contiguous marker range `range`.
    pub fn restrict_range(&self, range: Range<usize>) -> Result<Self> {
        let sub_markers = Arc::new(self.markers.restrict_range(range.clone())?);
        let recs = self.records[range].to_vec();
        Ok(Self {
            markers: sub_markers,
            samples: self.samples.clone(),
            records: recs,
            n_haps: self.n_haps,
            hap_offsets: self.hap_offsets.clone(),
            msy_missing_samples: self.msy_missing_samples.clone(),
            haploid_gt_samples: self.haploid_gt_samples.clone(),
            haploid_skip_haps: self.haploid_skip_haps.clone(),
            msy_skip_haps: self.msy_skip_haps.clone(),
            haploid_prepared: self.haploid_prepared,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bit_array_ops_across_word_boundaries() {
        let mut a = BitArray::new(150);
        for i in [0, 3, 63, 64, 65, 127, 128, 149] {
            a.set(i);
        }
        assert!(a.get(63));
        assert!(a.get(64));
        assert!(!a.get(62));

        let sub = a.restrict(60, 130).unwrap();
        assert_eq!(sub.len(), 70);
        assert!(sub.get(3)); // 63 - 60
        assert!(sub.get(4)); // 64 - 60
        assert!(sub.get(5)); // 65 - 60
        assert!(sub.get(67)); // 127 - 60
        assert!(sub.get(68)); // 128 - 60
        assert!(!sub.get(69)); // 129 - 60

        let mut b = BitArray::new(150);
        b.copy_from(&a, 63, 129).unwrap();
        assert!(!b.get(0));
        assert!(b.get(63));
        assert!(b.get(128));
        assert!(!b.get(149));

        // Word-aligned restrict
        let sub_aligned = a.restrict(64, 129).unwrap();
        assert_eq!(sub_aligned.len(), 65);
        assert!(sub_aligned.get(0));
        assert!(sub_aligned.get(1));
        assert!(sub_aligned.get(64));
    }

    #[test]
    fn haplotype_matrix_and_spliced_target_gt() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "C", &["T", "G"], None).unwrap();
        mt.push(0, 300, -1, "m2", "G", &["A"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["S1".into(), "S2".into()]).unwrap());

        // 3 markers, 4 haps
        let alleles_phased = vec![
            0, 1, 1, 0, // m0
            2, 1, 0, 2, // m1 (triallelic)
            1, 1, 0, 0, // m2
        ];
        let hm = HaplotypeMatrix::from_phased_alleles(
            markers.clone(),
            samples.clone(),
            &alleles_phased,
        )
        .unwrap();
        assert_eq!(hm.allele(1, 0), 2);
        assert_eq!(hm.allele(1, 1), 1);
        assert_eq!(hm.allele(2, 0), 1);

        let ov = Arc::new(hm.restrict_markers(0..1).unwrap());
        let mut target_alleles = vec![0i16; 3 * 4];
        target_alleles[0] = -1; // missing at m0 before splicing
        target_alleles[4] = 0;
        target_alleles[4 + 1] = 2;
        target_alleles[8 + 2] = 1;
        let phased = BitArray::new(3 * 2);
        let tgt = TargetGT::new(markers.clone(), samples.clone(), target_alleles, phased)
            .unwrap()
            .with_spliced_overlap(ov)
            .unwrap();

        assert!(tgt.is_phased(0, 0));
        assert!(!tgt.is_phased(1, 0));
        assert_eq!(tgt.allele(0, 0), 0);
        assert_eq!(tgt.allele(0, 1), 1);
        assert_eq!(tgt.allele(1, 1), 2);
    }

    #[test]
    fn ref_panel_variants_and_restrict() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "r0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "r1", "C", &["T"], None).unwrap();
        mt.push(0, 300, -1, "r2", "G", &["A", "T"], None).unwrap();
        let markers = Arc::new(mt);
        let samples = Arc::new(SampleTable::all_diploid(vec!["R1".into(), "R2".into()]).unwrap());

        let hap_to_seq: Arc<[u16]> = Arc::from([0u16, 1, 1, 0]);
        let r0 = RefRecord::SeqCoded {
            block_id: 0,
            hap_to_seq,
            seq_to_allele: Box::new([0, 1]),
        };
        let r1 = RefRecord::AlleleCoded {
            major_allele: 0,
            minor_haps: vec![Box::new([]), Box::new([2])],
        };
        let r2 = RefRecord::dense_from_alleles(3, &[0, 2, 1, 2]);
        let panel = RefPanel::new(markers.clone(), samples, vec![r0, r1, r2]).unwrap();

        assert_eq!(panel.allele(0, 1), 1);
        assert_eq!(panel.allele(1, 2), 1);
        assert_eq!(panel.allele(1, 3), 0);
        assert_eq!(panel.allele(2, 1), 2);
        assert_eq!(panel.allele(2, 2), 1);

        let sub_markers = Arc::new(markers.restrict(&[0, 2]).unwrap());
        let sub_panel = panel.restrict(sub_markers, &[0, 2]).unwrap();
        assert_eq!(sub_panel.n_markers(), 2);
        assert_eq!(sub_panel.allele(1, 1), 2);
    }

    #[test]
    fn bit_array_swap_bits_and_target_carriers() {
        let mut x = BitArray::new(100);
        let mut y = BitArray::new(100);
        x.set(5);
        x.set(70);
        y.set(10);
        y.set(71);
        BitArray::swap_bits(&mut x, &mut y, 60, 80).unwrap();
        assert!(x.get(5));
        assert!(!x.get(70));
        assert!(x.get(71));
        assert!(y.get(10));
        assert!(y.get(70));
        assert!(!y.get(71));

        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "c0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "c1", "C", &["T"], None).unwrap();
        let markers = Arc::new(mt);
        let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into(), "T1".into()]).unwrap());
        let ref_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into()]).unwrap());

        // m0: T0=0/1, T1=0/0, R0=1|0; m1: T0=0/0, T1=0/0, R0=0|0
        let tgt = TargetGT::new(
            markers.clone(),
            targ_samples,
            vec![0, 1, 0, 0, 0, 0, 0, 0],
            BitArray::new(4),
        )
        .unwrap();
        let ref_p = RefPanel::new(
            markers,
            ref_samples,
            vec![
                RefRecord::dense_from_alleles(2, &[1, 0]),
                RefRecord::dense_from_alleles(2, &[0, 0]),
            ],
        )
        .unwrap();

        let carriers = tgt.carriers(1, Some(&ref_p));
        // m0 allele 0 has 3 carriers (>1 -> HighFreq), allele 1 has 2 carriers (T0=0, R0=2 -> >1 -> HighFreq)
        assert_eq!(carriers[0][0], CarrierList::HighFreq);
        assert_eq!(carriers[0][1], CarrierList::HighFreq);
        // m1 allele 1 has 0 carriers -> ZeroFreq
        assert_eq!(carriers[1][1], CarrierList::ZeroFreq);

        let carriers2 = tgt.carriers(2, Some(&ref_p));
        assert_eq!(carriers2[0][1], CarrierList::Carriers(vec![0, 2]));
    }

    #[test]
    fn haplotype_matrix_combine_and_from_phased_target() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "C", &["T"], None).unwrap();
        let markers = Arc::new(mt);
        let s1 = Arc::new(SampleTable::all_diploid(vec!["S1".into()]).unwrap());
        let s2 = Arc::new(SampleTable::all_diploid(vec!["S2".into()]).unwrap());

        let mut p1 = BitArray::new(2);
        p1.set(0);
        p1.set(1);
        let tgt1 = TargetGT::new(markers.clone(), s1, vec![0, 1, 1, 0], p1).unwrap();
        let hm1 = HaplotypeMatrix::from_unphased_or_phased(&tgt1).unwrap();
        let hm2 = HaplotypeMatrix::from_phased_alleles(markers, s2, &[0, 1, 1, 0]).unwrap();
        let combined = hm1.combine(&hm2).unwrap();
        assert_eq!(combined.n_samples(), 2);
        assert_eq!(combined.n_haps(), 4);
        let r_idx = combined.restrict_marker_indices(&[1]).unwrap();
        assert_eq!(r_idx.n_markers(), 1);
        assert_eq!(r_idx.allele(0, 0), 1);
    }

    #[test]
    fn packed_bed_target_gt_matches_dense_and_slices_cleanly() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "C", &["T"], None).unwrap();
        mt.push(0, 300, -1, "m2", "G", &["A"], None).unwrap();
        let markers = Arc::new(mt);
        let ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(ids).unwrap());

        // 2 bytes per SNP (ceil(6/4)=2).
        // byte0: S0=00(1/1), S1=01(-1/-1), S2=10(0/1), S3=11(0/0) -> 0b11_10_01_00 = 0xE4
        // byte1: S4=10(0/1), S5=00(1/1) -> 0b00_10 = 0x02
        let rows = vec![
            0b11_10_01_00, 0b00_10, // m0
            0b00_11_10_01, 0b11_01, // m1: S0=-1/-1, S1=0/1, S2=0/0, S3=1/1, S4=-1/-1, S5=0/0
            0b10_01_00_11, 0b10_11, // m2: S0=0/0, S1=1/1, S2=-1/-1, S3=0/1, S4=0/0, S5=0/1
        ];
        let packed = TargetGT::from_packed_bed(markers.clone(), samples.clone(), rows).unwrap();

        assert!(!packed.is_all_phased());
        assert!(!packed.is_phased(0, 0));
        assert_eq!(packed.allele(0, 0), 1);
        assert_eq!(packed.allele(0, 1), 1);
        assert_eq!(packed.allele(0, 2), -1);
        assert_eq!(packed.allele(0, 3), -1);
        assert_eq!(packed.allele(0, 4), 0);
        assert_eq!(packed.allele(0, 5), 1);
        assert_eq!(packed.allele(0, 6), 0);
        assert_eq!(packed.allele(0, 7), 0);
        assert_eq!(packed.allele(0, 8), 0);
        assert_eq!(packed.allele(0, 9), 1);
        assert_eq!(packed.allele(0, 10), 1);
        assert_eq!(packed.allele(0, 11), 1);

        // Slice aligned (0..4) and unaligned (1..5)
        let s_aligned = packed.slice_samples(0, 4).unwrap();
        assert_eq!(s_aligned.n_samples(), 4);
        for m in 0..3 {
            for h in 0..8 {
                assert_eq!(s_aligned.allele(m, h), packed.allele(m, h));
            }
        }
        let s_unaligned = packed.slice_samples(1, 5).unwrap();
        assert_eq!(s_unaligned.n_samples(), 4);
        for m in 0..3 {
            for h in 0..8 {
                assert_eq!(s_unaligned.allele(m, h), packed.allele(m, 2 + h));
            }
        }

        // Restrict range & markers
        let r_range = packed.restrict_range(1..3).unwrap();
        assert_eq!(r_range.n_markers(), 2);
        assert_eq!(r_range.allele(0, 4), packed.allele(1, 4));
        assert_eq!(r_range.allele(1, 11), packed.allele(2, 11));

        let sub_m = Arc::new(markers.restrict(&[0, 2]).unwrap());
        let r_mkrs = packed.restrict_markers(sub_m.clone(), &[0, 2]).unwrap();
        assert_eq!(r_mkrs.allele(1, 6), packed.allele(2, 6));

        // With spliced overlap
        let ov_samples = samples.clone();
        let ov_markers = Arc::new(markers.restrict_range(0..1).unwrap());
        let ov = Arc::new(
            HaplotypeMatrix::from_phased_alleles(
                ov_markers,
                ov_samples,
                &[0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0],
            )
            .unwrap(),
        );
        let spliced = packed.with_spliced_overlap(ov).unwrap();
        assert!(spliced.is_phased(0, 1));
        assert!(!spliced.is_phased(1, 1));
        assert_eq!(spliced.allele(0, 2), 0);
        let sr = spliced.restrict_range(0..2).unwrap();
        assert!(sr.is_phased(0, 0));
        assert!(!sr.is_phased(1, 0));
    }

    #[test]
    fn biallelic_row_builder_and_target_row_preserve_compact_encodings_across_slice_and_flip() {
        let n_samples = 11usize; // odd tail sample

        // 1. All-phased biallelic -> PhasedBiallelic (ceil(11 / 4) = 3 bytes)
        let mut b_phased = BiallelicRowBuilder::new(n_samples);
        let phased_calls = [
            (0i16, 0i16, true),
            (0, 1, true),
            (1, 0, true),
            (1, 1, true),
            (0, 0, true),
            (1, 0, true),
            (0, 1, true),
            (1, 1, true),
            (1, 0, true),
            (0, 0, true),
            (1, 1, true),
        ];
        for (s, &(a1, a2, p)) in phased_calls.iter().enumerate() {
            b_phased.push(s, a1, a2, p);
        }
        let r_phased = b_phased.finish();
        assert!(matches!(r_phased, TargetRow::PhasedBiallelic(ref b) if b.len() == 3));
        assert!(r_phased.is_all_phased());
        assert!(!r_phased.has_missing(n_samples));
        for (s, &(a1, a2, _)) in phased_calls.iter().enumerate() {
            assert_eq!(r_phased.allele(2 * s), a1);
            assert_eq!(r_phased.allele(2 * s + 1), a2);
            assert!(r_phased.is_phased(s));
        }

        let flipped_phased = r_phased.flip_biallelic(n_samples);
        assert!(matches!(flipped_phased, TargetRow::PhasedBiallelic(_)));
        for (s, &(a1, a2, _)) in phased_calls.iter().enumerate() {
            assert_eq!(flipped_phased.allele(2 * s), 1 - a1);
            assert_eq!(flipped_phased.allele(2 * s + 1), 1 - a2);
            assert!(flipped_phased.is_phased(s));
        }
        // Double flip must restore exact bytes (including masked tail bits)
        assert_eq!(flipped_phased.flip_biallelic(n_samples), r_phased);

        let sliced_phased = r_phased.slice_samples(1, 9);
        assert!(matches!(sliced_phased, TargetRow::PhasedBiallelic(ref b) if b.len() == 2));
        for (ls, s) in (1..9).enumerate() {
            assert_eq!(sliced_phased.allele(2 * ls), r_phased.allele(2 * s));
            assert_eq!(sliced_phased.allele(2 * ls + 1), r_phased.allele(2 * s + 1));
        }

        // 2. Promotion Phased2Bit -> General4Bit at sample 0, mid-byte sample 3, and odd tail sample 10
        for (trigger_idx, trigger) in [
            (0usize, (0i16, 1i16, false)),
            (3usize, (-1i16, -1i16, false)),
            (10usize, (1i16, 0i16, false)),
        ] {
            let mut b = BiallelicRowBuilder::new(n_samples);
            let mut expected = phased_calls;
            expected[trigger_idx] = trigger;
            if trigger_idx == 3 {
                expected[8] = (0, 1, false);
            } else {
                expected[7] = (-1, -1, false);
            }
            for (s, &(a1, a2, p)) in expected.iter().enumerate() {
                b.push(s, a1, a2, p);
            }
            let r4 = b.finish();
            assert!(
                matches!(r4, TargetRow::Biallelic4Bit { ref data, all_phased: false, .. } if data.len() == 6)
            );
            assert!(!r4.is_all_phased());
            assert!(r4.has_missing(n_samples));
            for (s, &(a1, a2, p)) in expected.iter().enumerate() {
                assert_eq!(r4.allele(2 * s), a1, "s={s} trigger={trigger_idx}");
                assert_eq!(r4.allele(2 * s + 1), a2, "s={s} trigger={trigger_idx}");
                assert_eq!(r4.is_phased(s), p, "s={s} trigger={trigger_idx}");
            }

            let fl4 = r4.flip_biallelic(n_samples);
            for (s, &(a1, a2, p)) in expected.iter().enumerate() {
                assert_eq!(fl4.allele(2 * s), if a1 < 0 { -1 } else { 1 - a1 });
                assert_eq!(fl4.allele(2 * s + 1), if a2 < 0 { -1 } else { 1 - a2 });
                assert_eq!(fl4.is_phased(s), p);
            }
            assert_eq!(fl4.flip_biallelic(n_samples), r4);

            // Slice a clean phased window if trigger_idx == 10 && missing at 7 -> 0..7 is all phased, no missing!
            let s0_7 = r4.slice_samples(0, 7);
            if trigger_idx == 10 {
                assert!(s0_7.is_all_phased());
                assert!(!s0_7.has_missing(7));
            }
            let s3_10 = r4.slice_samples(3, 10);
            for (ls, s) in (3..10).enumerate() {
                assert_eq!(s3_10.allele(2 * ls), r4.allele(2 * s));
                assert_eq!(s3_10.allele(2 * ls + 1), r4.allele(2 * s + 1));
                assert_eq!(s3_10.is_phased(ls), r4.is_phased(s));
            }
        }

        // 3. Zero-copy TargetGT::from_rows + restrict_range + restrict_markers + HaplotypeMatrix packing
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "m0", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "m1", "C", &["T"], None).unwrap();
        let markers = Arc::new(mt);
        let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(ids).unwrap());
        let row0 = Arc::new(r_phased);
        let row1 = Arc::new(row0.flip_biallelic(n_samples));
        let tgt = TargetGT::from_rows(markers.clone(), samples.clone(), vec![row0.clone(), row1.clone()])
            .unwrap();
        assert!(tgt.is_all_phased());
        assert!(!tgt.has_missing_alleles());

        let r_rng = tgt.restrict_range(1..2).unwrap();
        assert!(Arc::ptr_eq(&r_rng.rows[0], &row1));
        let sub_m = Arc::new(markers.restrict(&[0]).unwrap());
        let r_idx = tgt.restrict_markers(sub_m, &[0]).unwrap();
        assert!(Arc::ptr_eq(&r_idx.rows[0], &row0));

        let hm = HaplotypeMatrix::from_unphased_or_phased(&tgt).unwrap();
        for s in 0..n_samples {
            assert_eq!(hm.allele(0, 2 * s) as i16, tgt.allele(0, 2 * s));
            assert_eq!(hm.allele(1, 2 * s + 1) as i16, tgt.allele(1, 2 * s + 1));
        }
    }

    #[test]
    fn carriers_packed_bed_parallel_early_exit_matches_naive() {
        let mut mt = MarkerTable::new();
        // m0: both high freq; m1: allele 1 rare + missing + ref carriers; m2: monomorphic ref
        for (m, pos) in [(0usize, 100u32), (1, 200), (2, 300)] {
            mt.push(0, pos, -1, &format!("m{m}"), "A", &["G"], None).unwrap();
        }
        let markers = Arc::new(mt);
        let n_targ = 21usize; // non-multiple of 4
        let targ_ids: Vec<String> = (0..n_targ).map(|i| format!("T{i}")).collect();
        let targ_samples = Arc::new(SampleTable::all_diploid(targ_ids).unwrap());
        let bytes_per_snp = n_targ.div_ceil(4);
        let mut bed = vec![0xFFu8; 3 * bytes_per_snp]; // 0b11 = 0/0 (A2/A2)

        let set_bed = |row: &mut [u8], s: usize, code: u8| {
            row[s >> 2] &= !(0b11 << ((s & 3) << 1));
            row[s >> 2] |= (code & 0b11) << ((s & 3) << 1);
        };
        // m0: many 1/1 (0b00), 0/1 (0b10), and 0/0 (0b11) -> both alleles > max_carriers=3
        for s in 0..6 {
            set_bed(&mut bed[0..bytes_per_snp], s, 0b00);
        }
        set_bed(&mut bed[0..bytes_per_snp], 6, 0b10);
        // m1: sample 2 missing (0b01), samples 5 and 20 het (0b10), rest 0/0 (0b11)
        set_bed(&mut bed[bytes_per_snp..2 * bytes_per_snp], 2, 0b01);
        set_bed(&mut bed[bytes_per_snp..2 * bytes_per_snp], 5, 0b10);
        set_bed(&mut bed[bytes_per_snp..2 * bytes_per_snp], 20, 0b10);

        let tgt = TargetGT::from_packed_bed(markers.clone(), targ_samples, bed).unwrap();

        let ref_ids: Vec<String> = (0..4).map(|i| format!("R{i}")).collect();
        let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());
        let ref_recs = vec![
            RefRecord::dense_from_alleles(2, &[0, 0, 1, 1, 0, 0, 0, 0]),
            RefRecord::dense_from_alleles(2, &[0, 1, 0, 0, 0, 0, 0, 0]), // ref sample 0 carries alt
            RefRecord::dense_from_alleles(2, &[0; 8]),
        ];
        let ref_panel = RefPanel::new(markers, ref_samples, ref_recs).unwrap();

        let naive = |max_c: usize, rpanel: Option<&RefPanel>| -> Vec<Vec<CarrierList>> {
            (0..tgt.n_markers())
                .map(|m| {
                    let mut lists = vec![Vec::new(); 2];
                    for s in 0..tgt.n_samples() {
                        let a1 = tgt.allele(m, 2 * s);
                        let a2 = tgt.allele(m, 2 * s + 1);
                        if a1 >= 0 && lists[a1 as usize].len() <= max_c {
                            lists[a1 as usize].push(s as u32);
                        }
                        if a2 >= 0 && a2 != a1 && lists[a2 as usize].len() <= max_c {
                            lists[a2 as usize].push(s as u32);
                        }
                    }
                    if let Some(rp) = rpanel {
                        for s in 0..rp.n_samples() {
                            let a1 = rp.allele(m, 2 * s) as usize;
                            let a2 = rp.allele(m, 2 * s + 1) as usize;
                            let sh = (tgt.n_samples() + s) as u32;
                            if lists[a1].len() <= max_c {
                                lists[a1].push(sh);
                            }
                            if a2 != a1 && lists[a2].len() <= max_c {
                                lists[a2].push(sh);
                            }
                        }
                    }
                    lists
                        .into_iter()
                        .map(|l| {
                            if l.is_empty() {
                                CarrierList::ZeroFreq
                            } else if l.len() <= max_c {
                                CarrierList::Carriers(l)
                            } else {
                                CarrierList::HighFreq
                            }
                        })
                        .collect()
                })
                .collect()
        };

        assert_eq!(tgt.carriers(3, None), naive(3, None));
        assert_eq!(tgt.carriers(3, Some(&ref_panel)), naive(3, Some(&ref_panel)));
        assert_eq!(tgt.carriers(1, Some(&ref_panel)), naive(1, Some(&ref_panel)));
    }

    #[test]
    fn haplotype_matrix_and_target_gt_slice_samples_preserve_overlap_alleles() {
        let mut markers = MarkerTable::new();
        for m in 0..4u32 {
            markers
                .push(0, (m + 1) * 1000, -1, &format!("rs{m}"), "A", &["G"], None)
                .unwrap();
        }
        let markers = Arc::new(markers);
        let sample_ids: Vec<String> = (0..5).map(|i| format!("S{i}")).collect();
        let samples = Arc::new(SampleTable::all_diploid(sample_ids).unwrap());

        let mut alleles = Vec::with_capacity(4 * 10);
        for m in 0..4 {
            for h in 0..10 {
                alleles.push(((m + h) & 1) as u8);
            }
        }
        let hm = HaplotypeMatrix::from_phased_alleles(markers.clone(), samples.clone(), &alleles)
            .unwrap();
        let hm_sub = hm.slice_samples(1, 4).unwrap();
        assert_eq!(hm_sub.n_samples(), 3);
        for m in 0..4 {
            for h in 0..6 {
                assert_eq!(hm_sub.allele(m, h), hm.allele(m, 2 + h));
            }
        }

        let ov_hm = hm.restrict_markers(0..2).unwrap();
        let mut tgt_alleles = Vec::with_capacity(4 * 10);
        for m in 0..4 {
            for h in 0..10 {
                tgt_alleles.push((((m * 3) + h) & 1) as i16);
            }
        }
        let tgt = TargetGT::new(markers, samples, tgt_alleles, BitArray::new(4 * 5))
            .unwrap()
            .with_spliced_overlap(Arc::new(ov_hm))
            .unwrap();
        let tgt_sub = tgt.slice_samples(1, 4).unwrap();
        assert_eq!(tgt_sub.n_samples(), 3);
        for m in 0..4 {
            for h in 0..6 {
                assert_eq!(tgt_sub.allele(m, h), tgt.allele(m, 2 + h));
            }
        }
    }

    #[test]
    fn ref_record_fill_alleles_matches_per_hap_lookup() {
        let n_haps = 135;
        let alleles_bi: Vec<u8> = (0..n_haps).map(|h| ((h * 7 + 3) % 11 == 0) as u8).collect();
        let alleles_tri: Vec<u8> = (0..n_haps).map(|h| ((h * 5 + 1) % 3) as u8).collect();

        let rec_dense1 = RefRecord::dense_from_alleles(2, &alleles_bi);
        let rec_dense2 = RefRecord::dense_from_alleles(3, &alleles_tri);
        let mut minor_bi = vec![Vec::new(), Vec::new()];
        for (h, &a) in alleles_bi.iter().enumerate() {
            if a == 1 {
                minor_bi[1].push(h as u32);
            }
        }
        let rec_allele = RefRecord::AlleleCoded {
            major_allele: 0,
            minor_haps: minor_bi.into_iter().map(Vec::into_boxed_slice).collect(),
        };
        let rec_seq = RefRecord::SeqCoded {
            block_id: 0,
            hap_to_seq: Arc::from(
                alleles_tri
                    .iter()
                    .map(|&a| a as u16)
                    .collect::<Vec<u16>>()
                    .into_boxed_slice(),
            ),
            seq_to_allele: Box::from([0u8, 1, 2]),
        };

        let mut buf = vec![0u8; n_haps];
        for (rec, expected) in [
            (&rec_dense1, &alleles_bi),
            (&rec_dense2, &alleles_tri),
            (&rec_allele, &alleles_bi),
            (&rec_seq, &alleles_tri),
        ] {
            rec.fill_alleles(&mut buf);
            for (h, &got) in buf.iter().enumerate() {
                assert_eq!(got, rec.allele(h));
                assert_eq!(got, expected[h]);
            }
        }
    }
}
