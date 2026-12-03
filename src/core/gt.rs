//! Compact genotype and haplotype representations:
//! - `BitArray` (`beagle5/blbutil/BitArray.java`)
//! - `HaplotypeMatrix` (`beagle5/vcf/XRefGT.java`)
//! - `TargetGT` (`beagle5/vcf/BasicGT.java` / `SplicedGT.java`)
//! - `RefRecord` & `RefPanel` (`beagle5/vcf/RefGTRec.java` / `RefGT.java`)

use crate::core::marker::MarkerTable;
use crate::core::sample::SampleTable;
use anyhow::{Result, bail};
use rayon::prelude::*;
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
    pub fn get_as_int(&self, index: usize) -> u8 {
        u8::from(self.get(index))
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
            for j in (start_word + 1)..end_word {
                std::mem::swap(&mut a.words[j], &mut b.words[j]);
            }
            let diff_end = (a.words[end_word] ^ b.words[end_word]) & end_word_mask;
            a.words[end_word] ^= diff_end;
            b.words[end_word] ^= diff_end;
        }
        Ok(())
    }

    /// Word-level equality check on bit range `[from, to)`, matching `BitArray.equal(other, from, to)`.
    pub fn words_equal_in_bit_range(&self, other: &Self, from: usize, to: usize) -> bool {
        assert!(from <= to && to <= self.size && to <= other.size);
        if from == to {
            return true;
        }
        let start_word = from >> LOG2_BITS_PER_WORD;
        let end_word = (to - 1) >> LOG2_BITS_PER_WORD;
        let start_word_mask = u64::MAX << (from & BIT_INDEX_MASK);
        let end_word_mask = end_mask(to);
        if start_word == end_word {
            let mask = start_word_mask & end_word_mask;
            ((self.words[start_word] ^ other.words[start_word]) & mask) == 0
        } else {
            if ((self.words[start_word] ^ other.words[start_word]) & start_word_mask) != 0 {
                return false;
            }
            if self.words[start_word + 1..end_word] != other.words[start_word + 1..end_word] {
                return false;
            }
            ((self.words[end_word] ^ other.words[end_word]) & end_word_mask) == 0
        }
    }

    /// Hash code over bits `[from, to)` matching `BitArray.hash(from, to)` (XOR-fold + `Long.hashCode`).
    pub fn hash_range(&self, from: usize, to: usize) -> i32 {
        assert!(from <= to && to <= self.size);
        if from == to {
            return 0;
        }
        let start_word = from >> LOG2_BITS_PER_WORD;
        let end_word = (to - 1) >> LOG2_BITS_PER_WORD;
        let start_word_mask = u64::MAX << (from & BIT_INDEX_MASK);
        let end_word_mask = end_mask(to);
        let long_hash = if start_word == end_word {
            let mask = start_word_mask & end_word_mask;
            self.words[start_word] & mask
        } else {
            let mut h = self.words[start_word] & start_word_mask;
            for &w in &self.words[start_word + 1..end_word] {
                h ^= w;
            }
            h ^ (self.words[end_word] & end_word_mask)
        };
        (long_hash ^ (long_hash >> 32)) as i32
    }

    /// Order-sensitive 64-bit polynomial hash over masked words in bit range `[from, to)`
    /// for `XRefGT` / `RefHapHash` sequence deduplication.
    pub fn poly_hash_range(&self, from: usize, to: usize) -> u64 {
        assert!(from <= to && to <= self.size);
        if from == to {
            return 0;
        }
        const MUL: u64 = 0x9E37_79B9_7F4A_7C15;
        let start_word = from >> LOG2_BITS_PER_WORD;
        let end_word = (to - 1) >> LOG2_BITS_PER_WORD;
        let start_word_mask = u64::MAX << (from & BIT_INDEX_MASK);
        let end_word_mask = end_mask(to);
        if start_word == end_word {
            let w = self.words[start_word] & (start_word_mask & end_word_mask);
            w.wrapping_mul(MUL)
        } else {
            let mut h = (self.words[start_word] & start_word_mask).wrapping_mul(MUL);
            for &w in &self.words[start_word + 1..end_word] {
                h = h.wrapping_mul(MUL).wrapping_add(w);
            }
            let last = self.words[end_word] & end_word_mask;
            h.wrapping_mul(MUL).wrapping_add(last)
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
            match &gt.storage {
                TargetStorage::Dense { alleles, .. } => {
                    let h1 = h0 + hap_chunk.len();
                    for m in ov..n_markers {
                        let start_bit = markers.cum_hap_bits(m) as usize;
                        let bpa = markers.bits_per_allele(m) as usize;
                        let base = m * n_haps;
                        let row = &alleles[base + h0..base + h1];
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
                                let au = a as u16;
                                for bit in 0..bpa {
                                    if ((au >> bit) & 1) == 1 {
                                        ba.set(start_bit + bit);
                                    }
                                }
                            }
                        }
                    }
                }
                TargetStorage::PackedBed { .. } => {
                    for m in ov..n_markers {
                        let start_bit = markers.cum_hap_bits(m) as usize;
                        let bpa = markers.bits_per_allele(m) as usize;
                        for (local_h, ba) in hap_chunk.iter_mut().enumerate() {
                            let h = h0 + local_h;
                            let a = gt.allele(m, h);
                            if a < 0 {
                                bail!("cannot pack missing allele at marker {m}, hap {h}");
                            }
                            let au = a as u16;
                            for bit in 0..bpa {
                                if ((au >> bit) & 1) == 1 {
                                    ba.set(start_bit + bit);
                                }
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
        let mut haps = vec![BitArray::new(total_bits); n_haps];
        for m in 0..n_markers {
            let start_bit = markers.cum_hap_bits(m) as usize;
            let bpa = markers.bits_per_allele(m) as usize;
            let row = &marker_major_alleles[m * n_haps..(m + 1) * n_haps];
            for (h, &al) in row.iter().enumerate() {
                for bit in 0..bpa {
                    if ((al >> bit) & 1) == 1 {
                        haps[h].set(start_bit + bit);
                    }
                }
            }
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
            return ba.get_as_int(start);
        }
        let mut allele = 0u8;
        for (i, bit) in (start..end).enumerate() {
            if ba.get(bit) {
                allele |= 1u8 << i;
            }
        }
        allele
    }

    #[inline]
    pub fn hash(&self, hap: usize, start_marker: usize, end_marker: usize) -> i32 {
        let start_bit = self.markers.cum_hap_bits(start_marker) as usize;
        let end_bit = self.markers.cum_hap_bits(end_marker) as usize;
        self.haps[hap].hash_range(start_bit, end_bit)
    }

    #[inline]
    pub fn poly_hash(&self, hap: usize, start_marker: usize, end_marker: usize) -> u64 {
        let start_bit = self.markers.cum_hap_bits(start_marker) as usize;
        let end_bit = self.markers.cum_hap_bits(end_marker) as usize;
        self.haps[hap].poly_hash_range(start_bit, end_bit)
    }

    #[inline]
    pub fn words_equal(
        &self,
        hap1: usize,
        hap2: usize,
        start_marker: usize,
        end_marker: usize,
    ) -> bool {
        let start_bit = self.markers.cum_hap_bits(start_marker) as usize;
        let end_bit = self.markers.cum_hap_bits(end_marker) as usize;
        self.haps[hap1].words_equal_in_bit_range(&self.haps[hap2], start_bit, end_bit)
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
                for bit in 0..bpa {
                    if ((al >> bit) & 1) == 1 {
                        dst.set(new_start + bit);
                    }
                }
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum TargetStorage {
    Dense {
        /// Marker-major alleles (`m * 2 * n_samples + hap`), `-1` for missing.
        alleles: Vec<i16>,
        /// Per-(marker, sample) phase flag (`m * n_samples + s`).
        phased: BitArray,
    },
    /// Unphased biallelic PLINK1 `.bed` 2-bit SNP-major rows (`0b00`=1/1, `0b01`=-1/-1, `0b10`=0/1, `0b11`=0/0).
    PackedBed {
        bytes_per_snp: usize,
        rows: Vec<u8>,
    },
}

/// Unphased or partially phased target genotypes (`BasicGT` + `SplicedGT` equivalent),
/// supporting missing alleles (`-1`), per-sample phase flags, and overlap prefix override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetGT {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    storage: TargetStorage,
    all_phased: bool,
    spliced: Option<SplicedOverlap>,
}

impl TargetGT {
    /// Creates a `TargetGT` from marker-major alleles and per-(marker, sample) phase flags.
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
        let all_phased = phased.is_all_set();
        Ok(Self {
            markers,
            samples,
            storage: TargetStorage::Dense { alleles, phased },
            all_phased,
            spliced: None,
        })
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
        for m in 0..n_markers {
            if markers.n_alleles(m) > 2 {
                bail!(
                    "TargetGT packed BED requires <= 2 alleles at marker {m}, got {}",
                    markers.n_alleles(m)
                );
            }
        }
        let all_phased = n_markers == 0 || n_samples == 0;
        Ok(Self {
            markers,
            samples,
            storage: TargetStorage::PackedBed {
                bytes_per_snp,
                rows,
            },
            all_phased,
            spliced: None,
        })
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
        let n_haps = self.n_haps();
        let start_m = self
            .spliced
            .as_ref()
            .map_or(0, |sp| sp.overlap_markers)
            .min(n_markers);
        if start_m >= n_markers || n_haps == 0 {
            return false;
        }
        match &self.storage {
            TargetStorage::Dense { alleles, .. } => {
                let tail = &alleles[start_m * n_haps..];
                if tail.len() >= (1 << 20) {
                    tail.par_chunks(1 << 20).any(|c| c.iter().any(|&a| a < 0))
                } else {
                    tail.iter().any(|&a| a < 0)
                }
            }
            TargetStorage::PackedBed { .. } => (start_m..n_markers)
                .into_par_iter()
                .any(|m| (0..n_haps).any(|h| self.allele(m, h) < 0)),
        }
    }

    /// Returns whether `sample` is phased at `marker`.
    #[inline]
    pub fn is_phased(&self, marker: usize, sample: usize) -> bool {
        if let Some(ref sp) = self.spliced
            && marker < sp.overlap_markers
        {
            return true;
        }
        match &self.storage {
            TargetStorage::Dense { phased, .. } => phased.get(marker * self.samples.len() + sample),
            TargetStorage::PackedBed { .. } => false,
        }
    }

    /// Returns the allele at `(marker, hap)`, or `-1` if missing.
    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> i16 {
        if let Some(ref sp) = self.spliced
            && marker < sp.overlap_markers
        {
            return sp.phased_overlap.allele(marker, hap) as i16;
        }
        match &self.storage {
            TargetStorage::Dense { alleles, .. } => alleles[marker * self.n_haps() + hap],
            TargetStorage::PackedBed {
                bytes_per_snp,
                rows,
            } => {
                const H0: [i16; 4] = [1, -1, 0, 0];
                const H1: [i16; 4] = [1, -1, 1, 0];
                let s = hap >> 1;
                let code = ((rows[marker * *bytes_per_snp + (s >> 2)] >> ((s & 3) << 1)) & 0b11) as usize;
                if (hap & 1) == 0 { H0[code] } else { H1[code] }
            }
        }
    }

    /// Restricts `TargetGT` to `range`, preserving `SplicedGT` semantics.
    pub fn restrict_range(&self, range: Range<usize>) -> Result<Self> {
        let sub_markers = Arc::new(self.markers.restrict_range(range.clone())?);
        let n_haps = self.n_haps();
        let n_samples = self.n_samples();

        if let Some(ref sp) = self.spliced
            && range.end <= sp.overlap_markers
        {
            let mut ov_alleles = Vec::with_capacity(range.len() * n_haps);
            let mut phased = BitArray::new(range.len() * n_samples);
            for old_m in range {
                for h in 0..n_haps {
                    ov_alleles.push(sp.phased_overlap.allele(old_m, h) as i16);
                }
            }
            for i in 0..phased.len() {
                phased.set(i);
            }
            return Self::new(sub_markers, self.samples.clone(), ov_alleles, phased);
        }

        let mut out = match &self.storage {
            TargetStorage::Dense { alleles, .. } => {
                let mut sub_alleles = Vec::with_capacity(range.len() * n_haps);
                let mut phased = BitArray::new(range.len() * n_samples);
                for (new_m, old_m) in range.clone().enumerate() {
                    let base = old_m * n_haps;
                    sub_alleles.extend_from_slice(&alleles[base..base + n_haps]);
                    for s in 0..n_samples {
                        if self.is_phased(old_m, s) {
                            phased.set(new_m * n_samples + s);
                        }
                    }
                }
                Self::new(sub_markers, self.samples.clone(), sub_alleles, phased)?
            }
            TargetStorage::PackedBed {
                bytes_per_snp,
                rows,
            } => {
                let start_off = range.start * *bytes_per_snp;
                let end_off = range.end * *bytes_per_snp;
                Self::from_packed_bed(
                    sub_markers,
                    self.samples.clone(),
                    rows[start_off..end_off].to_vec(),
                )?
            }
        };

        if let Some(ref sp) = self.spliced
            && range.start < sp.overlap_markers
            && range.end > sp.overlap_markers
        {
            let ov = Arc::new(sp.phased_overlap.restrict_markers(range.start..sp.overlap_markers)?);
            out = out.with_spliced_overlap(ov)?;
        }
        Ok(out)
    }

    /// Slices a contiguous sample range `start..end`, keeping `PackedBed` storage compact.
    pub fn slice_samples(&self, start: usize, end: usize) -> Result<Self> {
        let indices: Vec<usize> = (start..end).collect();
        let sub_samples = Arc::new(self.samples.restrict(&indices)?);
        let n_markers = self.n_markers();
        let chunk_n = end - start;

        if self.spliced.is_none()
            && let TargetStorage::PackedBed {
                bytes_per_snp,
                rows,
            } = &self.storage
        {
            let chunk_bytes = chunk_n.div_ceil(4);
            let mut sub_rows = vec![0u8; n_markers * chunk_bytes];
            let rem = chunk_n & 3;
            let tail_mask = if rem == 0 { 0xFFu8 } else { (1u8 << (rem << 1)) - 1 };

            if (start & 3) == 0 && chunk_bytes > 0 {
                let byte_start = start >> 2;
                for m in 0..n_markers {
                    let src = &rows[m * *bytes_per_snp + byte_start
                        ..m * *bytes_per_snp + byte_start + chunk_bytes];
                    let dst = &mut sub_rows[m * chunk_bytes..(m + 1) * chunk_bytes];
                    dst.copy_from_slice(src);
                    dst[chunk_bytes - 1] &= tail_mask;
                }
            } else {
                for m in 0..n_markers {
                    let src_row = &rows[m * *bytes_per_snp..(m + 1) * *bytes_per_snp];
                    let dst_row = &mut sub_rows[m * chunk_bytes..(m + 1) * chunk_bytes];
                    for (local_s, s) in (start..end).enumerate() {
                        let code = (src_row[s >> 2] >> ((s & 3) << 1)) & 0b11;
                        dst_row[local_s >> 2] |= code << ((local_s & 3) << 1);
                    }
                }
            }
            return Self::from_packed_bed(self.markers.clone(), sub_samples, sub_rows);
        }

        let mut alleles = Vec::with_capacity(n_markers * chunk_n * 2);
        let mut phased = BitArray::new(n_markers * chunk_n);
        for m in 0..n_markers {
            for (local_s, s) in (start..end).enumerate() {
                let h = s << 1;
                alleles.push(self.allele(m, h));
                alleles.push(self.allele(m, h + 1));
                if self.is_phased(m, s) {
                    phased.set(m * chunk_n + local_s);
                }
            }
        }
        let mut out = Self::new(self.markers.clone(), sub_samples, alleles, phased)?;
        if let Some(ref sp) = self.spliced {
            let n_ov_m = sp.overlap_markers;
            let mut ov_alleles = Vec::with_capacity(n_ov_m * chunk_n * 2);
            for m in 0..n_ov_m {
                for h in (start * 2)..(end * 2) {
                    ov_alleles.push(sp.phased_overlap.allele(m, h));
                }
            }
            let ov_samples = Arc::new(sp.phased_overlap.samples().restrict(&indices)?);
            let ov_hm = HaplotypeMatrix::from_phased_alleles(
                sp.phased_overlap.markers_arc().clone(),
                ov_samples,
                &ov_alleles,
            )?;
            out = out.with_spliced_overlap(Arc::new(ov_hm))?;
        }
        Ok(out)
    }

    /// Restricts markers to arbitrary strictly increasing `indices`, preserving `PackedBed` storage.
    pub fn restrict_markers(
        &self,
        restricted_markers: Arc<MarkerTable>,
        indices: &[usize],
    ) -> Result<Self> {
        let n_new = indices.len();
        let n_samples = self.n_samples();
        let n_haps = self.n_haps();

        if self.spliced.is_none()
            && let TargetStorage::PackedBed {
                bytes_per_snp,
                rows,
            } = &self.storage
        {
            let mut sub_rows = Vec::with_capacity(n_new * *bytes_per_snp);
            for &old_m in indices {
                let base = old_m * *bytes_per_snp;
                sub_rows.extend_from_slice(&rows[base..base + *bytes_per_snp]);
            }
            return Self::from_packed_bed(restricted_markers, self.samples.clone(), sub_rows);
        }

        let mut alleles = Vec::with_capacity(n_new * n_haps);
        let mut phased = BitArray::new(n_new * n_samples);
        for (new_m, &old_m) in indices.iter().enumerate() {
            for h in 0..n_haps {
                alleles.push(self.allele(old_m, h));
            }
            for s in 0..n_samples {
                if self.is_phased(old_m, s) {
                    phased.set(new_m * n_samples + s);
                }
            }
        }
        Self::new(restricted_markers, self.samples.clone(), alleles, phased)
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
        let n_markers = self.n_markers();
        let n_targ_samples = self.n_samples();
        let n_ref_samples = restrict_ref_gt.map_or(0, |r| r.n_samples());
        let mut result = Vec::with_capacity(n_markers);

        for m in 0..n_markers {
            let n_alleles = self.markers.n_alleles(m) as usize;
            let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_alleles];
            for s in 0..n_targ_samples {
                let h1 = s << 1;
                let a1 = self.allele(m, h1);
                let a2 = self.allele(m, h1 | 1);
                if a1 >= 0 {
                    let al = a1 as usize;
                    if lists[al].len() <= max_carriers {
                        lists[al].push(s as u32);
                    }
                }
                if a2 >= 0 && a2 != a1 {
                    let al = a2 as usize;
                    if lists[al].len() <= max_carriers {
                        lists[al].push(s as u32);
                    }
                }
            }
            if let Some(ref_gt) = restrict_ref_gt {
                for s in 0..n_ref_samples {
                    let h1 = s << 1;
                    let a1 = ref_gt.allele(m, h1) as usize;
                    let a2 = ref_gt.allele(m, h1 | 1) as usize;
                    let shifted = (n_targ_samples + s) as u32;
                    if lists[a1].len() <= max_carriers {
                        lists[a1].push(shifted);
                    }
                    if a2 != a1 && lists[a2].len() <= max_carriers {
                        lists[a2].push(shifted);
                    }
                }
            }
            let marker_carriers = lists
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
                .collect();
            result.push(marker_carriers);
        }
        result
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
}

/// Phased, non-missing reference panel (`beagle5/vcf/RefGT.java`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefPanel {
    markers: Arc<MarkerTable>,
    samples: Arc<SampleTable>,
    records: Vec<RefRecord>,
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
        Ok(Self {
            markers,
            samples,
            records,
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
    pub fn record(&self, marker: usize) -> &RefRecord {
        &self.records[marker]
    }

    #[inline]
    pub fn allele(&self, marker: usize, hap: usize) -> u8 {
        self.records[marker].allele(hap)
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
        Self::new(restricted_markers, self.samples.clone(), recs)
    }

    /// Restricts `RefPanel` to a contiguous marker range `range`.
    pub fn restrict_range(&self, range: Range<usize>) -> Result<Self> {
        let sub_markers = Arc::new(self.markers.restrict_range(range.clone())?);
        let recs = self.records[range].to_vec();
        Self::new(sub_markers, self.samples.clone(), recs)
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
        assert!(a.words_equal_in_bit_range(&b, 63, 129));
        assert!(!a.words_equal_in_bit_range(&b, 0, 150));
        assert_eq!(a.hash_range(63, 129), b.hash_range(63, 129));
        assert_eq!(a.poly_hash_range(63, 129), b.poly_hash_range(63, 129));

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
        assert!(hm1.words_equal(0, 1, 0, 0));
        let combined = hm1.combine(&hm2).unwrap();
        assert_eq!(combined.n_samples(), 2);
        assert_eq!(combined.n_haps(), 4);
        assert!(combined.words_equal(0, 2, 0, 2));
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
}
