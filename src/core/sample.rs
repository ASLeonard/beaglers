//! `SampleTable` and `Pedigree` / `NuclearFamilies` matching `beagle5/vcf/Samples.java`
//! and `beagle5/main/Pedigree.java`.

use anyhow::{Result, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::BufRead;

/// Ordered list of sample identifiers and ploidy flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleTable {
    ids: Vec<String>,
    is_diploid: Vec<bool>,
    all_diploid: bool,
    id_to_idx: FxHashMap<String, usize>,
}

impl SampleTable {
    /// Constructs a `SampleTable`, checking matching lengths and non-empty IDs.
    pub fn new(ids: Vec<String>, is_diploid: Vec<bool>) -> Result<Self> {
        if ids.len() != is_diploid.len() {
            bail!(
                "ids.len() ({}) != is_diploid.len() ({})",
                ids.len(),
                is_diploid.len()
            );
        }
        let mut id_to_idx = FxHashMap::with_capacity_and_hasher(ids.len(), Default::default());
        for (i, id) in ids.iter().enumerate() {
            if id.is_empty() {
                bail!("empty sample identifier at index {i}");
            }
            if id_to_idx.contains_key(id) {
                log::warn!("duplicate sample identifier: {id}");
            } else {
                id_to_idx.insert(id.clone(), i);
            }
        }
        let all_diploid = is_diploid.iter().all(|&d| d);
        Ok(Self {
            ids,
            is_diploid,
            all_diploid,
            id_to_idx,
        })
    }

    /// Creates a `SampleTable` where every sample is diploid.
    pub fn all_diploid(ids: Vec<String>) -> Result<Self> {
        let is_diploid = vec![true; ids.len()];
        Self::new(ids, is_diploid)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn id(&self, index: usize) -> &str {
        &self.ids[index]
    }

    #[inline]
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    #[inline]
    pub fn is_diploid(&self, sample: usize) -> bool {
        self.is_diploid[sample]
    }

    #[inline]
    pub fn is_all_diploid(&self) -> bool {
        self.all_diploid
    }

    #[inline]
    pub fn is_diploid_slice(&self) -> &[bool] {
        &self.is_diploid
    }

    #[inline]
    pub fn index_of(&self, id: &str) -> Option<usize> {
        self.id_to_idx.get(id).copied()
    }

    /// Combines two disjoint `SampleTable` instances in order (`Samples.combine`).
    pub fn combine(&self, other: &Self) -> Result<Self> {
        for id in &other.ids {
            if self.id_to_idx.contains_key(id) {
                bail!("cannot combine non-disjoint SampleTable: duplicate sample '{id}'");
            }
        }
        let mut ids = Vec::with_capacity(self.len() + other.len());
        ids.extend(self.ids.iter().cloned());
        ids.extend(other.ids.iter().cloned());

        let mut is_diploid = Vec::with_capacity(self.len() + other.len());
        is_diploid.extend_from_slice(&self.is_diploid);
        is_diploid.extend_from_slice(&other.is_diploid);
        Self::new(ids, is_diploid)
    }

    /// Subsets samples to the given indices.
    pub fn restrict(&self, indices: &[usize]) -> Result<Self> {
        let mut ids = Vec::with_capacity(indices.len());
        let mut is_diploid = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= self.len() {
                bail!("sample index {idx} out of bounds (len={})", self.len());
            }
            ids.push(self.ids[idx].clone());
            is_diploid.push(self.is_diploid[idx]);
        }
        Self::new(ids, is_diploid)
    }

    /// Subsets samples to the contiguous range `range`.
    pub fn restrict_range(&self, range: std::ops::Range<usize>) -> Result<Self> {
        if range.start > range.end || range.end > self.len() {
            bail!(
                "sample range {}..{} out of bounds (len={})",
                range.start,
                range.end,
                self.len()
            );
        }
        Self::new(
            self.ids[range.clone()].to_vec(),
            self.is_diploid[range].to_vec(),
        )
    }
}

/// Parent-offspring pedigree relationships (`beagle5/main/Pedigree.java`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pedigree {
    n_samples: usize,
    singles: Vec<usize>,
    relateds: Vec<usize>,
    duo_offspring: Vec<usize>,
    trio_offspring: Vec<usize>,
    fathers: Vec<i32>,
    mothers: Vec<i32>,
    offspring: Vec<Vec<usize>>,
}

impl Pedigree {
    /// Creates an unrelated pedigree (all samples are singles).
    pub fn unrelated(n_samples: usize) -> Self {
        let singles: Vec<usize> = (0..n_samples).collect();
        Self {
            n_samples,
            singles,
            relateds: Vec::new(),
            duo_offspring: Vec::new(),
            trio_offspring: Vec::new(),
            fathers: vec![-1; n_samples],
            mothers: vec![-1; n_samples],
            offspring: vec![Vec::new(); n_samples],
        }
    }

    /// Parses pedigree relationships from a `.ped` or `.fam` reader.
    ///
    /// Expects at least 4 whitespace-delimited columns: `FID IID PAT MAT ...`
    /// where `"0"` denotes a missing parent.
    pub fn from_reader<R: BufRead>(samples: &SampleTable, reader: R) -> Result<Self> {
        let n_samples = samples.len();
        let mut fathers = vec![-1i32; n_samples];
        let mut mothers = vec![-1i32; n_samples];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n_samples];
        let mut processed = FxHashSet::default();

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut fields = trimmed.split_whitespace();
            let (Some(_fid), Some(child_id), Some(father_id), Some(mother_id)) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                bail!(
                    "invalid line {} in pedigree/fam file (expected >= 4 fields): {}",
                    line_no + 1,
                    trimmed
                );
            };
            let Some(child) = samples.index_of(child_id) else {
                continue;
            };
            if !processed.insert(child) {
                bail!("duplicate sample in pedigree file: {child_id}");
            }
            if father_id != "0"
                && let Some(f) = samples.index_of(father_id)
            {
                fathers[child] = f as i32;
                children[f].push(child);
            }
            if mother_id != "0"
                && let Some(m) = samples.index_of(mother_id)
            {
                mothers[child] = m as i32;
                children[m].push(child);
            }
        }

        for list in &mut children {
            list.sort_unstable();
            list.dedup();
        }

        let (singles, relateds, duo_offspring, trio_offspring) =
            Self::classify(&fathers, &mothers, &children);

        Ok(Self {
            n_samples,
            singles,
            relateds,
            duo_offspring,
            trio_offspring,
            fathers,
            mothers,
            offspring: children,
        })
    }

    /// Slices a contiguous sample range `start..end`, retaining only parent-offspring
    /// links where both parent and child fall inside `start..end`.
    pub fn slice_samples(&self, start: usize, end: usize) -> Result<Self> {
        if start > end || end > self.n_samples {
            bail!(
                "invalid sample slice {start}..{end} for {} samples",
                self.n_samples
            );
        }
        let chunk_n = end - start;
        if self.n_relateds() == 0 {
            return Ok(Self::unrelated(chunk_n));
        }
        let mut fathers = vec![-1i32; chunk_n];
        let mut mothers = vec![-1i32; chunk_n];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); chunk_n];
        let mut has_links = false;
        for (local_s, s) in (start..end).enumerate() {
            if let Some(f) = self.father(s)
                && f >= start
                && f < end
            {
                let lf = f - start;
                fathers[local_s] = lf as i32;
                children[lf].push(local_s);
                has_links = true;
            }
            if let Some(m) = self.mother(s)
                && m >= start
                && m < end
            {
                let lm = m - start;
                mothers[local_s] = lm as i32;
                children[lm].push(local_s);
                has_links = true;
            }
        }
        if !has_links {
            return Ok(Self::unrelated(chunk_n));
        }
        for list in &mut children {
            list.dedup();
        }
        let (singles, relateds, duo_offspring, trio_offspring) =
            Self::classify(&fathers, &mothers, &children);
        Ok(Self {
            n_samples: chunk_n,
            singles,
            relateds,
            duo_offspring,
            trio_offspring,
            fathers,
            mothers,
            offspring: children,
        })
    }

    fn classify(
        fathers: &[i32],
        mothers: &[i32],
        children: &[Vec<usize>],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let n_samples = fathers.len();
        let mut singles = Vec::new();
        let mut relateds = Vec::new();
        let mut duo_offspring = Vec::new();
        let mut trio_offspring = Vec::new();
        for s in 0..n_samples {
            let n_parents = usize::from(fathers[s] >= 0) + usize::from(mothers[s] >= 0);
            match n_parents {
                0 => {
                    if children[s].is_empty() {
                        singles.push(s);
                    } else {
                        relateds.push(s);
                    }
                }
                1 => {
                    duo_offspring.push(s);
                    relateds.push(s);
                }
                2 => {
                    trio_offspring.push(s);
                    relateds.push(s);
                }
                _ => unreachable!(),
            }
        }
        (singles, relateds, duo_offspring, trio_offspring)
    }

    #[inline]
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    #[inline]
    pub fn n_singles(&self) -> usize {
        self.singles.len()
    }

    #[inline]
    pub fn n_relateds(&self) -> usize {
        self.relateds.len()
    }

    #[inline]
    pub fn n_duos(&self) -> usize {
        self.duo_offspring.len()
    }

    #[inline]
    pub fn n_trios(&self) -> usize {
        self.trio_offspring.len()
    }

    #[inline]
    pub fn singles(&self) -> &[usize] {
        &self.singles
    }

    #[inline]
    pub fn relateds(&self) -> &[usize] {
        &self.relateds
    }

    #[inline]
    pub fn duo_offspring_list(&self) -> &[usize] {
        &self.duo_offspring
    }

    #[inline]
    pub fn trio_offspring_list(&self) -> &[usize] {
        &self.trio_offspring
    }

    #[inline]
    pub fn father(&self, sample: usize) -> Option<usize> {
        let f = self.fathers[sample];
        if f >= 0 { Some(f as usize) } else { None }
    }

    #[inline]
    pub fn mother(&self, sample: usize) -> Option<usize> {
        let m = self.mothers[sample];
        if m >= 0 { Some(m as usize) } else { None }
    }

    #[inline]
    pub fn offspring(&self, sample: usize) -> &[usize] {
        &self.offspring[sample]
    }

    #[inline]
    pub fn is_single(&self, sample: usize) -> bool {
        self.fathers[sample] < 0 && self.mothers[sample] < 0 && self.offspring[sample].is_empty()
    }

    #[inline]
    pub fn is_duo_offspring(&self, sample: usize) -> bool {
        (self.fathers[sample] >= 0) ^ (self.mothers[sample] >= 0)
    }

    #[inline]
    pub fn is_trio_offspring(&self, sample: usize) -> bool {
        self.fathers[sample] >= 0 && self.mothers[sample] >= 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn sample_table_combine_and_restrict() {
        let s1 = SampleTable::all_diploid(vec!["A".into(), "B".into()]).unwrap();
        let s2 = SampleTable::all_diploid(vec!["C".into()]).unwrap();
        let comb = s1.combine(&s2).unwrap();
        assert_eq!(comb.len(), 3);
        assert_eq!(comb.index_of("C"), Some(2));
        assert!(s1.combine(&s1).is_err());
        let sub = comb.restrict(&[0, 2]).unwrap();
        assert_eq!(sub.ids(), &["A", "C"]);
    }

    #[test]
    fn pedigree_singles_duos_trios() {
        let samples = SampleTable::all_diploid(vec![
            "F1".into(),
            "M1".into(),
            "C1".into(),
            "P2".into(),
            "C2".into(),
            "S1".into(),
        ])
        .unwrap();
        let fam = "\
FAM1 F1 0 0 1 1
FAM1 M1 0 0 2 1
FAM1 C1 F1 M1 1 2
FAM2 P2 0 0 1 1
FAM2 C2 P2 0 2 1
FAM3 S1 0 0 1 1
";
        let ped = Pedigree::from_reader(&samples, Cursor::new(fam)).unwrap();
        assert_eq!(ped.n_singles(), 1);
        assert_eq!(ped.singles(), &[5]);
        assert_eq!(ped.n_duos(), 1);
        assert_eq!(ped.duo_offspring_list(), &[4]);
        assert_eq!(ped.n_trios(), 1);
        assert_eq!(ped.trio_offspring_list(), &[2]);
        assert_eq!(ped.father(2), Some(0));
        assert_eq!(ped.mother(2), Some(1));
        assert_eq!(ped.offspring(0), &[2]);
        assert!(ped.is_trio_offspring(2));
        assert!(ped.is_duo_offspring(4));
        assert!(ped.is_single(5));

        let sub_trio = ped.slice_samples(0, 3).unwrap();
        assert_eq!(sub_trio.n_samples(), 3);
        assert_eq!(sub_trio.n_trios(), 1);
        assert_eq!(sub_trio.father(2), Some(0));
        assert_eq!(sub_trio.mother(2), Some(1));
        assert_eq!(sub_trio.offspring(0), &[2]);

        let sub_split = ped.slice_samples(1, 5).unwrap();
        assert_eq!(sub_split.n_samples(), 4);
        assert_eq!(sub_split.n_duos(), 2); // C1 (mother M1 at 0) and C2 (parent P2 at 2)
        assert_eq!(sub_split.n_trios(), 0);
        assert_eq!(sub_split.mother(1), Some(0));
        assert_eq!(sub_split.father(3), Some(2));
    }
}
