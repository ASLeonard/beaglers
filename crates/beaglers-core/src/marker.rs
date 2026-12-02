//! Chromosome interner, chromosome intervals, and SoA `MarkerTable`.

use anyhow::{Result, bail};
use rustc_hash::FxHashMap;
use std::ops::Range;

/// Interns chromosome names to compact `u16` indices in order of first appearance.
#[derive(Debug, Clone, Default)]
pub struct ChromIds {
    ids: Vec<String>,
    map: FxHashMap<String, u16>,
}

impl ChromIds {
    /// Creates an empty chromosome interner.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the `u16` index for `chrom`, inserting it if not yet present.
    pub fn get_or_insert(&mut self, chrom: &str) -> Result<u16> {
        if let Some(&idx) = self.map.get(chrom) {
            return Ok(idx);
        }
        if chrom.is_empty() || chrom == "." || chrom.chars().any(char::is_whitespace) {
            bail!("invalid chromosome identifier: {:?}", chrom);
        }
        let idx = u16::try_from(self.ids.len())
            .map_err(|_| anyhow::anyhow!("too many chromosomes (> u16::MAX)"))?;
        self.ids.push(chrom.to_owned());
        self.map.insert(chrom.to_owned(), idx);
        Ok(idx)
    }

    /// Returns the index for `chrom` if already interned.
    pub fn get(&self, chrom: &str) -> Option<u16> {
        self.map.get(chrom).copied()
    }

    /// Returns the chromosome name for `idx`.
    pub fn id(&self, idx: u16) -> &str {
        &self.ids[idx as usize]
    }

    /// Returns the number of interned chromosomes.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Returns `true` if no chromosomes have been interned.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A chromosome interval (`[chrom]:[start]-[end]`), matching `beagleutil.ChromInterval`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChromInterval {
    pub chrom_idx: u16,
    pub start: i32,
    pub end: i32,
}

impl ChromInterval {
    /// Creates a new `ChromInterval`, validating `start <= end`.
    pub fn new(chrom_idx: u16, start: i32, end: i32) -> Result<Self> {
        if start > end {
            bail!("invalid chromosome interval: start ({start}) > end ({end})");
        }
        Ok(Self {
            chrom_idx,
            start,
            end,
        })
    }

    /// Parses a chromosome interval string in Beagle's format:
    /// `[chrom]`, `[chrom]:`, `[chrom]:[start]-[end]`, `[chrom]:[start]-`, `[chrom]:-[end]`.
    pub fn parse(s: &str, chrom_ids: &mut ChromIds) -> Result<Self> {
        let s = s.trim();
        if s.is_empty() {
            bail!("empty chromosome interval");
        }
        let Some(chr_delim) = s.rfind(':') else {
            let chrom_idx = chrom_ids.get_or_insert(s)?;
            return Ok(Self {
                chrom_idx,
                start: i32::MIN,
                end: i32::MAX,
            });
        };
        if chr_delim == s.len() - 1 {
            let chrom = &s[..chr_delim];
            let chrom_idx = chrom_ids.get_or_insert(chrom)?;
            return Ok(Self {
                chrom_idx,
                start: i32::MIN,
                end: i32::MAX,
            });
        }
        let pos_delim = s
            .rfind('-')
            .ok_or_else(|| anyhow::anyhow!("invalid chrom interval: {s}"))?;
        if pos_delim <= chr_delim || chr_delim + 2 == s.len() {
            bail!("invalid chrom interval: {s}");
        }
        let start_str = &s[chr_delim + 1..pos_delim];
        let end_str = &s[pos_delim + 1..];
        let start = if start_str.is_empty() {
            i32::MIN
        } else {
            start_str
                .parse::<i32>()
                .map_err(|_| anyhow::anyhow!("invalid interval start in {s}"))?
        };
        let end = if end_str.is_empty() {
            i32::MAX
        } else {
            end_str
                .parse::<i32>()
                .map_err(|_| anyhow::anyhow!("invalid interval end in {s}"))?
        };
        if start > end {
            bail!("invalid chrom interval (start > end): {s}");
        }
        let chrom = &s[..chr_delim];
        let chrom_idx = chrom_ids.get_or_insert(chrom)?;
        Ok(Self {
            chrom_idx,
            start,
            end,
        })
    }

    /// Returns `true` if `chrom_idx` matches and `pos` is within `[start, end]`.
    #[inline]
    pub fn contains(&self, chrom_idx: u16, pos: u32) -> bool {
        if self.chrom_idx != chrom_idx {
            return false;
        }
        let p = pos as i64;
        p >= (self.start as i64) && p <= (self.end as i64)
    }
}

/// Computes `bits_per_allele` matching `Marker.bitsPerAllele()` in Java Beagle:
/// `32 - numberOfLeadingZeros(n_alleles - 1)` (returns `0` for `n_alleles == 1`).
#[inline]
pub fn bits_per_allele(n_alleles: u16) -> u8 {
    debug_assert!(n_alleles >= 1);
    (u16::BITS - (n_alleles - 1).leading_zeros()) as u8
}

/// Computes number of unordered diploid genotypes `n * (n + 1) / 2`.
#[inline]
pub fn n_genotypes(n_alleles: u16) -> u32 {
    let n = n_alleles as u32;
    (n * (n + 1)) >> 1
}

/// Structure-of-Arrays marker table with a single contiguous `Vec<u8>` string arena.
///
/// Within `str_arena`, each marker `m` stores:
/// - `id` bytes at `id_offsets[m] .. allele_offsets[m]`
/// - `alleles` bytes (`REF\tALT1,ALT2` or `REF\t.`) at `allele_offsets[m] .. meta_offsets[m]`
/// - optional `QUAL\tFILTER\tINFO` bytes at `meta_offsets[m] .. id_offsets[m + 1]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerTable {
    str_arena: Vec<u8>,
    chrom_idx: Vec<u16>,
    pos: Vec<u32>,
    end_pos: Vec<i32>,
    n_alleles: Vec<u16>,
    bits_per_allele: Vec<u8>,
    cum_hap_bits: Vec<u32>,
    cum_alleles: Vec<u32>,
    cum_genotypes: Vec<u32>,
    id_offsets: Vec<u32>,
    allele_offsets: Vec<u32>,
    meta_offsets: Vec<u32>,
    chrom_ranges: FxHashMap<u16, Range<usize>>,
}

impl Default for MarkerTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MarkerTable {
    /// Creates an empty `MarkerTable`.
    pub fn new() -> Self {
        Self {
            str_arena: Vec::new(),
            chrom_idx: Vec::new(),
            pos: Vec::new(),
            end_pos: Vec::new(),
            n_alleles: Vec::new(),
            bits_per_allele: Vec::new(),
            cum_hap_bits: vec![0],
            cum_alleles: vec![0],
            cum_genotypes: vec![0],
            id_offsets: vec![0],
            allele_offsets: Vec::new(),
            meta_offsets: Vec::new(),
            chrom_ranges: FxHashMap::default(),
        }
    }

    /// Creates an empty `MarkerTable` preallocated for `capacity` markers.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut cum_hap_bits = Vec::with_capacity(capacity + 1);
        cum_hap_bits.push(0);
        let mut cum_alleles = Vec::with_capacity(capacity + 1);
        cum_alleles.push(0);
        let mut cum_genotypes = Vec::with_capacity(capacity + 1);
        cum_genotypes.push(0);
        let mut id_offsets = Vec::with_capacity(capacity + 1);
        id_offsets.push(0);
        Self {
            str_arena: Vec::with_capacity(capacity * 16),
            chrom_idx: Vec::with_capacity(capacity),
            pos: Vec::with_capacity(capacity),
            end_pos: Vec::with_capacity(capacity),
            n_alleles: Vec::with_capacity(capacity),
            bits_per_allele: Vec::with_capacity(capacity),
            cum_hap_bits,
            cum_alleles,
            cum_genotypes,
            id_offsets,
            allele_offsets: Vec::with_capacity(capacity),
            meta_offsets: Vec::with_capacity(capacity),
            chrom_ranges: FxHashMap::default(),
        }
    }

    /// Appends a marker. Markers on each chromosome must be contiguous and
    /// sorted in non-decreasing `pos` order, and duplicate `(chrom_idx, pos, alleles)`
    /// entries are rejected.
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        chrom_idx: u16,
        pos: u32,
        end_pos: i32,
        id: &str,
        ref_allele: &str,
        alt_alleles: &[&str],
        meta: Option<&str>,
    ) -> Result<usize> {
        let n_al = if alt_alleles.is_empty() || (alt_alleles.len() == 1 && alt_alleles[0] == ".") {
            1u16
        } else {
            u16::try_from(1 + alt_alleles.len())
                .map_err(|_| anyhow::anyhow!("too many alleles"))?
        };
        let mut alleles_buf = String::with_capacity(ref_allele.len() + 8);
        alleles_buf.push_str(ref_allele);
        alleles_buf.push('\t');
        if alt_alleles.is_empty() {
            alleles_buf.push('.');
        } else {
            for (i, alt) in alt_alleles.iter().enumerate() {
                if i > 0 {
                    alleles_buf.push(',');
                }
                alleles_buf.push_str(alt);
            }
        }
        self.push_raw_alleles(chrom_idx, pos, end_pos, id, &alleles_buf, n_al, meta)
    }

    /// Appends a marker using pre-formatted `REF\tALT1,ALT2` string and allele count.
    #[allow(clippy::too_many_arguments)]
    pub fn push_raw_alleles(
        &mut self,
        chrom_idx: u16,
        pos: u32,
        end_pos: i32,
        id: &str,
        alleles: &str,
        n_alleles: u16,
        meta: Option<&str>,
    ) -> Result<usize> {
        if n_alleles == 0 {
            bail!("marker must have at least 1 allele");
        }
        let idx = self.chrom_idx.len();
        if let Some(&prev_chr) = self.chrom_idx.last() {
            if prev_chr == chrom_idx {
                let prev_pos = *self.pos.last().unwrap();
                if pos < prev_pos {
                    bail!(
                        "markers not in chromosomal order on chrom_idx={chrom_idx}: {prev_pos} > {pos}"
                    );
                }
                if pos == prev_pos {
                    // Check backwards across same-pos markers for duplicates
                    let mut k = idx;
                    while k > 0 && self.chrom_idx[k - 1] == chrom_idx && self.pos[k - 1] == pos {
                        if self.alleles_raw(k - 1) == alleles {
                            bail!("duplicate marker at chrom_idx={chrom_idx} pos={pos} {alleles}");
                        }
                        k -= 1;
                    }
                }
                if let Some(r) = self.chrom_ranges.get_mut(&chrom_idx) {
                    r.end = idx + 1;
                }
            } else {
                if self.chrom_ranges.contains_key(&chrom_idx) {
                    bail!("markers on chromosome idx {chrom_idx} are not contiguous");
                }
                self.chrom_ranges.insert(chrom_idx, idx..idx + 1);
            }
        } else {
            self.chrom_ranges.insert(chrom_idx, 0..1);
        }

        let bpa = bits_per_allele(n_alleles);
        let ngt = n_genotypes(n_alleles);

        let id_bytes = if id.is_empty() { b"." } else { id.as_bytes() };
        self.str_arena.extend_from_slice(id_bytes);
        let allele_off = u32::try_from(self.str_arena.len())
            .map_err(|_| anyhow::anyhow!("marker string arena exceeded 4 GiB"))?;

        self.str_arena.extend_from_slice(alleles.as_bytes());
        let meta_off = u32::try_from(self.str_arena.len())
            .map_err(|_| anyhow::anyhow!("marker string arena exceeded 4 GiB"))?;

        if let Some(m) = meta {
            self.str_arena.extend_from_slice(m.as_bytes());
        }
        let next_id_off = u32::try_from(self.str_arena.len())
            .map_err(|_| anyhow::anyhow!("marker string arena exceeded 4 GiB"))?;

        self.chrom_idx.push(chrom_idx);
        self.pos.push(pos);
        self.end_pos.push(end_pos);
        self.n_alleles.push(n_alleles);
        self.bits_per_allele.push(bpa);

        let last_hb = *self.cum_hap_bits.last().unwrap();
        self.cum_hap_bits.push(last_hb + bpa as u32);

        let last_al = *self.cum_alleles.last().unwrap();
        self.cum_alleles.push(last_al + n_alleles as u32);

        let last_gt = *self.cum_genotypes.last().unwrap();
        self.cum_genotypes.push(last_gt + ngt);

        self.allele_offsets.push(allele_off);
        self.meta_offsets.push(meta_off);
        self.id_offsets.push(next_id_off);

        Ok(idx)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.chrom_idx.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chrom_idx.is_empty()
    }

    #[inline]
    pub fn chrom_idx(&self, m: usize) -> u16 {
        self.chrom_idx[m]
    }

    #[inline]
    pub fn chrom_indices(&self) -> &[u16] {
        &self.chrom_idx
    }

    #[inline]
    pub fn pos(&self, m: usize) -> u32 {
        self.pos[m]
    }

    #[inline]
    pub fn positions(&self) -> &[u32] {
        &self.pos
    }

    #[inline]
    pub fn end_pos(&self, m: usize) -> i32 {
        self.end_pos[m]
    }

    #[inline]
    pub fn has_end_value(&self, m: usize) -> bool {
        self.end_pos[m] >= 0
    }

    #[inline]
    pub fn n_alleles(&self, m: usize) -> u16 {
        self.n_alleles[m]
    }

    #[inline]
    pub fn n_genotypes(&self, m: usize) -> u32 {
        n_genotypes(self.n_alleles[m])
    }

    #[inline]
    pub fn bits_per_allele(&self, m: usize) -> u8 {
        self.bits_per_allele[m]
    }

    #[inline]
    pub fn cum_hap_bits(&self, m: usize) -> u32 {
        self.cum_hap_bits[m]
    }

    #[inline]
    pub fn total_hap_bits(&self) -> u32 {
        *self.cum_hap_bits.last().unwrap()
    }

    #[inline]
    pub fn cum_alleles(&self, m: usize) -> u32 {
        self.cum_alleles[m]
    }

    #[inline]
    pub fn total_alleles(&self) -> u32 {
        *self.cum_alleles.last().unwrap()
    }

    #[inline]
    pub fn cum_genotypes(&self, m: usize) -> u32 {
        self.cum_genotypes[m]
    }

    #[inline]
    pub fn total_genotypes(&self) -> u32 {
        *self.cum_genotypes.last().unwrap()
    }

    #[inline]
    pub fn id(&self, m: usize) -> &str {
        let s = self.id_offsets[m] as usize;
        let e = self.allele_offsets[m] as usize;
        // SAFETY: pushed from valid &str slices.
        unsafe { std::str::from_utf8_unchecked(&self.str_arena[s..e]) }
    }

    /// Returns tab-separated `REF\tALT1,ALT2` string matching `Marker.alleles()`.
    #[inline]
    pub fn alleles_raw(&self, m: usize) -> &str {
        let s = self.allele_offsets[m] as usize;
        let e = self.meta_offsets[m] as usize;
        unsafe { std::str::from_utf8_unchecked(&self.str_arena[s..e]) }
    }

    /// Returns the REF allele for marker `m`.
    #[inline]
    pub fn ref_allele(&self, m: usize) -> &str {
        let raw = self.alleles_raw(m);
        match raw.find('\t') {
            Some(i) => &raw[..i],
            None => raw,
        }
    }

    /// Returns the ALT field (comma-separated, or `"."` if monomorphic).
    #[inline]
    pub fn alt_raw(&self, m: usize) -> &str {
        let raw = self.alleles_raw(m);
        match raw.find('\t') {
            Some(i) => &raw[i + 1..],
            None => ".",
        }
    }

    /// Returns the `allele_idx`-th allele string (`0` = REF, `1..` = ALT).
    pub fn allele_str(&self, m: usize, allele_idx: usize) -> Option<&str> {
        if allele_idx == 0 {
            return Some(self.ref_allele(m));
        }
        let alt = self.alt_raw(m);
        if alt == "." {
            return None;
        }
        alt.split(',').nth(allele_idx - 1)
    }

    /// Returns optional `QUAL\tFILTER\tINFO` string if stored.
    #[inline]
    pub fn meta_raw(&self, m: usize) -> Option<&str> {
        let s = self.meta_offsets[m] as usize;
        let e = self.id_offsets[m + 1] as usize;
        if s == e {
            None
        } else {
            Some(unsafe { std::str::from_utf8_unchecked(&self.str_arena[s..e]) })
        }
    }

    /// Returns the contiguous marker range for `chrom_idx`.
    #[inline]
    pub fn chrom_range(&self, chrom_idx: u16) -> Option<Range<usize>> {
        self.chrom_ranges.get(&chrom_idx).cloned()
    }

    /// Binary-searches markers at `(chrom_idx, pos)` and returns the range of matching
    /// marker indices (empty range if none).
    pub fn find_pos_range(&self, chrom_idx: u16, pos: u32) -> Range<usize> {
        let Some(cr) = self.chrom_ranges.get(&chrom_idx) else {
            return 0..0;
        };
        let slice = &self.pos[cr.clone()];
        let lo = slice.partition_point(|&p| p < pos);
        if lo == slice.len() || slice[lo] != pos {
            return 0..0;
        }
        let hi = lo + slice[lo..].partition_point(|&p| p == pos);
        (cr.start + lo)..(cr.start + hi)
    }

    /// Finds the exact marker index matching `(chrom_idx, pos, alleles_raw)`.
    pub fn find_exact(&self, chrom_idx: u16, pos: u32, alleles_raw: &str) -> Option<usize> {
        let r = self.find_pos_range(chrom_idx, pos);
        r.into_iter().find(|&m| self.alleles_raw(m) == alleles_raw)
    }

    /// Returns `true` if another `MarkerTable` has identical `(chrom_idx, pos, alleles_raw)`
    /// at every index.
    pub fn same_markers(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        if self.chrom_idx != other.chrom_idx || self.pos != other.pos {
            return false;
        }
        (0..self.len()).all(|m| self.alleles_raw(m) == other.alleles_raw(m))
    }

    /// Returns a new `MarkerTable` restricted to the specified strictly increasing `indices`.
    pub fn restrict(&self, indices: &[usize]) -> Result<Self> {
        let mut out = Self::with_capacity(indices.len());
        let mut prev: Option<usize> = None;
        for &idx in indices {
            if let Some(p) = prev
                && idx <= p
            {
                bail!("restrict indices must be strictly increasing: {p} then {idx}");
            }
            if idx >= self.len() {
                bail!("marker index {idx} out of bounds (len={})", self.len());
            }
            prev = Some(idx);
            out.push_raw_alleles(
                self.chrom_idx[idx],
                self.pos[idx],
                self.end_pos[idx],
                self.id(idx),
                self.alleles_raw(idx),
                self.n_alleles[idx],
                self.meta_raw(idx),
            )?;
        }
        Ok(out)
    }

    /// Returns a new `MarkerTable` restricted to `range`.
    pub fn restrict_range(&self, range: Range<usize>) -> Result<Self> {
        if range.start > range.end || range.end > self.len() {
            bail!("invalid marker range {:?} for len {}", range, self.len());
        }
        let mut out = Self::with_capacity(range.len());
        for idx in range {
            out.push_raw_alleles(
                self.chrom_idx[idx],
                self.pos[idx],
                self.end_pos[idx],
                self.id(idx),
                self.alleles_raw(idx),
                self.n_alleles[idx],
                self.meta_raw(idx),
            )?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrom_ids_and_interval() {
        let mut ids = ChromIds::new();
        assert_eq!(ids.get_or_insert("chr22").unwrap(), 0);
        assert_eq!(ids.get_or_insert("chr22").unwrap(), 0);
        assert_eq!(ids.get_or_insert("chr1").unwrap(), 1);
        assert_eq!(ids.id(0), "chr22");

        let ci1 = ChromInterval::parse("chr22:1000-2000", &mut ids).unwrap();
        assert_eq!(ci1.chrom_idx, 0);
        assert_eq!(ci1.start, 1000);
        assert_eq!(ci1.end, 2000);
        assert!(ci1.contains(0, 1500));
        assert!(!ci1.contains(0, 2001));
        assert!(!ci1.contains(1, 1500));

        let ci2 = ChromInterval::parse("chr22:500-", &mut ids).unwrap();
        assert_eq!(ci2.start, 500);
        assert_eq!(ci2.end, i32::MAX);

        let ci3 = ChromInterval::parse("chr22:-800", &mut ids).unwrap();
        assert_eq!(ci3.start, i32::MIN);
        assert_eq!(ci3.end, 800);

        let ci4 = ChromInterval::parse("chr22", &mut ids).unwrap();
        assert_eq!(ci4.start, i32::MIN);
        assert_eq!(ci4.end, i32::MAX);
    }

    #[test]
    fn marker_table_soa_lookup_and_restrict() {
        let mut mt = MarkerTable::new();
        mt.push(0, 100, -1, "rs1", "A", &["G"], None).unwrap();
        mt.push(0, 200, -1, "rs2", "C", &["T", "G"], Some(".\tPASS\t."))
            .unwrap();
        mt.push(0, 200, -1, "rs2_indel", "CA", &["C"], None)
            .unwrap();
        mt.push(1, 50, 75, "rs3", "G", &["."], None).unwrap();

        assert_eq!(mt.len(), 4);
        assert_eq!(mt.bits_per_allele(0), 1);
        assert_eq!(mt.bits_per_allele(1), 2);
        assert_eq!(mt.bits_per_allele(3), 0);
        assert_eq!(mt.cum_hap_bits(0), 0);
        assert_eq!(mt.cum_hap_bits(1), 1);
        assert_eq!(mt.cum_hap_bits(2), 3);
        assert_eq!(mt.cum_hap_bits(3), 4);
        assert_eq!(mt.cum_hap_bits(4), 4);
        assert_eq!(mt.cum_alleles(4), 2 + 3 + 2 + 1);
        assert_eq!(mt.cum_genotypes(4), 3 + 6 + 3 + 1);

        assert_eq!(mt.id(1), "rs2");
        assert_eq!(mt.ref_allele(1), "C");
        assert_eq!(mt.alt_raw(1), "T,G");
        assert_eq!(mt.allele_str(1, 2), Some("G"));
        assert_eq!(mt.meta_raw(1), Some(".\tPASS\t."));
        assert!(mt.has_end_value(3));
        assert_eq!(mt.end_pos(3), 75);

        assert_eq!(mt.find_pos_range(0, 200), 1..3);
        assert_eq!(mt.find_exact(0, 200, "CA\tC"), Some(2));
        assert_eq!(mt.find_exact(0, 200, "A\tT"), None);

        let sub = mt.restrict(&[0, 2, 3]).unwrap();
        assert_eq!(sub.len(), 3);
        assert_eq!(sub.id(1), "rs2_indel");
        assert_eq!(sub.total_hap_bits(), 2);

        let rng = mt.restrict_range(1..3).unwrap();
        assert_eq!(rng.len(), 2);
        assert_eq!(rng.id(0), "rs2");
        assert_eq!(rng.id(1), "rs2_indel");
    }

    #[test]
    fn marker_table_rejects_unsorted_or_noncontiguous() {
        let mut mt = MarkerTable::new();
        mt.push(0, 200, -1, "a", "A", &["G"], None).unwrap();
        assert!(mt.push(0, 100, -1, "b", "A", &["G"], None).is_err());
        mt.push(1, 100, -1, "c", "A", &["G"], None).unwrap();
        assert!(mt.push(0, 300, -1, "d", "A", &["G"], None).is_err());
    }
}
