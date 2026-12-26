//! `SampleTable` and `Pedigree` / `NuclearFamilies` matching `beagle5/vcf/Samples.java`
//! and `beagle5/main/Pedigree.java`.

use anyhow::{Result, bail};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::BufRead;

/// Biological sample sex matching PLINK `.fam`/`.ped`/`.psam` conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum SampleSex {
    #[default]
    Unknown = 0,
    Male = 1,
    Female = 2,
}

impl SampleSex {
    /// Parses case-insensitive PLINK/text sex tokens (`1`/`M`/`male`, `2`/`F`/`female`, `0`/`-9`/`.`/`NA`/`U`/`unknown`).
    pub fn parse(tok: &str) -> Result<Self> {
        match tok.trim().to_ascii_lowercase().as_str() {
            "1" | "m" | "male" => Ok(Self::Male),
            "2" | "f" | "female" => Ok(Self::Female),
            "0" | "-9" | "." | "na" | "u" | "unknown" => Ok(Self::Unknown),
            other => bail!("invalid sample sex token {other:?} (expected 1/M/male, 2/F/female, or 0/-9/./NA/U/unknown)"),
        }
    }

    /// Returns PLINK numeric sex code (`0` = unknown, `1` = male, `2` = female).
    #[inline]
    pub fn plink_code(self) -> u8 {
        self as u8
    }
}

/// Ordered list of sample identifiers, ploidy flags, and sex/hemizygosity metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleTable {
    ids: Vec<String>,
    is_diploid: Vec<bool>,
    all_diploid: bool,
    sex: Vec<SampleSex>,
    is_hemizygous: Vec<bool>,
    any_hemizygous: bool,
    is_female: Vec<bool>,
    any_female: bool,
    has_explicit_sex_or_ploidy: bool,
    id_to_idx: FxHashMap<String, usize>,
}

impl SampleTable {
    /// Constructs a `SampleTable`, checking matching lengths and non-empty IDs.
    pub fn new(ids: Vec<String>, is_diploid: Vec<bool>) -> Result<Self> {
        let sex = vec![SampleSex::Unknown; ids.len()];
        Self::with_sex(ids, is_diploid, sex)
    }

    /// Constructs a `SampleTable` with explicit per-sample biological sex.
    pub fn with_sex(
        ids: Vec<String>,
        is_diploid: Vec<bool>,
        sex: Vec<SampleSex>,
    ) -> Result<Self> {
        if ids.len() != is_diploid.len() {
            bail!(
                "ids.len() ({}) != is_diploid.len() ({})",
                ids.len(),
                is_diploid.len()
            );
        }
        if ids.len() != sex.len() {
            bail!("ids.len() ({}) != sex.len() ({})", ids.len(), sex.len());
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
        let is_hemizygous: Vec<bool> = sex.iter().map(|&x| x == SampleSex::Male).collect();
        let any_hemizygous = is_hemizygous.iter().any(|&h| h);
        let is_female: Vec<bool> = sex.iter().map(|&x| x == SampleSex::Female).collect();
        let any_female = is_female.iter().any(|&f| f);
        let has_explicit_sex_or_ploidy = sex.iter().any(|&x| x != SampleSex::Unknown);
        Ok(Self {
            ids,
            is_diploid,
            all_diploid,
            sex,
            is_hemizygous,
            any_hemizygous,
            is_female,
            any_female,
            has_explicit_sex_or_ploidy,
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
    pub fn sex(&self, sample: usize) -> SampleSex {
        self.sex[sample]
    }

    #[inline]
    pub fn is_hemizygous(&self, sample: usize) -> bool {
        self.is_hemizygous[sample]
    }

    #[inline]
    pub fn is_hemizygous_slice(&self) -> &[bool] {
        &self.is_hemizygous
    }

    #[inline]
    pub fn any_hemizygous(&self) -> bool {
        self.any_hemizygous
    }

    #[inline]
    pub fn is_female(&self, sample: usize) -> bool {
        self.is_female[sample]
    }

    #[inline]
    pub fn is_female_slice(&self) -> &[bool] {
        &self.is_female
    }

    #[inline]
    pub fn any_female(&self) -> bool {
        self.any_female
    }

    #[inline]
    pub fn is_msy_absent(&self, sample: usize) -> bool {
        self.is_female[sample]
    }

    #[inline]
    pub fn is_site_absent(&self, sample: usize, is_female_absent: bool) -> bool {
        is_female_absent && self.is_female[sample]
    }

    /// Returns indices of diploid-encoded samples whose biological sex is `Unknown`.
    pub fn unknown_diploid_samples(&self) -> Vec<usize> {
        self.is_diploid
            .iter()
            .zip(self.sex.iter())
            .enumerate()
            .filter_map(|(s, (&dip, &sex))| (dip && sex == SampleSex::Unknown).then_some(s))
            .collect()
    }

    #[inline]
    pub fn is_site_hemizygous(
        &self,
        sample: usize,
        is_haploid_site: bool,
        is_female_absent: bool,
    ) -> bool {
        self.is_site_hemizygous_all1n(sample, is_haploid_site, is_female_absent, false)
    }

    #[inline]
    pub fn is_site_hemizygous_all1n(
        &self,
        sample: usize,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
    ) -> bool {
        is_haploid_site
            && !self.is_site_absent(sample, is_female_absent)
            && (is_all_1n || is_female_absent || !self.is_diploid[sample] || self.is_hemizygous[sample])
    }

    #[inline]
    pub fn has_explicit_sex_or_ploidy(&self) -> bool {
        self.has_explicit_sex_or_ploidy
    }

    #[inline]
    pub fn n_input_haps(&self) -> usize {
        self.is_diploid
            .iter()
            .map(|&d| if d { 2usize } else { 1usize })
            .sum()
    }

    #[inline]
    pub fn n_bio_haps(&self, is_haploid_site: bool) -> usize {
        if !is_haploid_site || !self.any_hemizygous {
            self.n_input_haps()
        } else {
            self.is_diploid
                .iter()
                .zip(self.is_hemizygous.iter())
                .map(|(&dip, &hemi)| if !dip || hemi { 1usize } else { 2usize })
                .sum()
        }
    }

    #[inline]
    pub fn n_bio_haps_for_site(&self, is_haploid_site: bool, is_female_absent: bool) -> usize {
        self.n_bio_haps_for_site_all1n(is_haploid_site, is_female_absent, false)
    }

    #[inline]
    pub fn n_bio_haps_for_site_all1n(
        &self,
        is_haploid_site: bool,
        is_female_absent: bool,
        is_all_1n: bool,
    ) -> usize {
        if !is_haploid_site {
            self.n_input_haps()
        } else if is_all_1n {
            self.ids.len()
        } else if !is_female_absent {
            self.n_bio_haps(true)
        } else {
            self.is_female.iter().filter(|&&f| !f).count()
        }
    }

    /// Updates biological sex (and corresponding hemizygous/female flags) for `sample`.
    pub fn set_sample_sex(&mut self, sample: usize, sex: SampleSex) {
        self.sex[sample] = sex;
        let hemi = sex == SampleSex::Male;
        self.is_hemizygous[sample] = hemi;
        if hemi {
            self.any_hemizygous = true;
        } else {
            self.any_hemizygous = self.is_hemizygous.iter().any(|&h| h);
        }
        let fem = sex == SampleSex::Female;
        self.is_female[sample] = fem;
        if fem {
            self.any_female = true;
        } else {
            self.any_female = self.is_female.iter().any(|&f| f);
        }
        if sex != SampleSex::Unknown {
            self.has_explicit_sex_or_ploidy = true;
        }
    }

    /// Applies per-sample sex assignments from a whitespace- or comma-delimited reader.
    ///
    /// Supported row layouts:
    /// - 2 columns: `IID SEX`
    /// - 3 columns: `IID SEX ...` (when col 0 matches a sample ID and col 1 parses as sex), else `FID IID SEX`
    /// - >=5 columns: `FID IID PAT MAT SEX ...`
    ///
    /// Unknown sample IDs (e.g. excluded samples) are ignored. Returns the count of matched samples.
    pub fn apply_sex_map_reader<R: BufRead>(
        &mut self,
        reader: R,
        source_label: &str,
    ) -> Result<usize> {
        self.apply_sex_map_reader_opts(reader, source_label, false)
    }

    /// Like [`Self::apply_sex_map_reader`], optionally permitting zero matched sample IDs
    /// (e.g. when leniently matching target `--sex-map` against `--ref` samples).
    pub fn apply_sex_map_reader_opts<R: BufRead>(
        &mut self,
        reader: R,
        source_label: &str,
        allow_zero_matches: bool,
    ) -> Result<usize> {
        let mut matched = 0usize;
        let mut saw_data_line = false;
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = if trimmed.contains(',') {
                trimmed
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                trimmed.split_whitespace().collect()
            };
            let is_first = !saw_data_line;
            saw_data_line = true;

            let (id_tok, sex_tok) = match fields.len() {
                2 => (fields[0], fields[1]),
                3 => {
                    if is_first
                        && (fields[1].eq_ignore_ascii_case("sex")
                            || fields[2].eq_ignore_ascii_case("sex"))
                    {
                        continue;
                    }
                    if self.index_of(fields[0]).is_some() && SampleSex::parse(fields[1]).is_ok() {
                        (fields[0], fields[1])
                    } else {
                        (fields[1], fields[2])
                    }
                }
                n if n >= 5 => {
                    if is_first && fields[4].eq_ignore_ascii_case("sex") {
                        continue;
                    }
                    (fields[1], fields[4])
                }
                n => {
                    bail!(
                        "invalid sex map line {} in {source_label}: expected 2, 3, or >=5 columns, got {n}",
                        line_no + 1
                    );
                }
            };
            if is_first && sex_tok.eq_ignore_ascii_case("sex") {
                continue;
            }
            let sex = SampleSex::parse(sex_tok).map_err(|e| {
                anyhow::anyhow!("invalid sex value in {source_label} line {}: {e}", line_no + 1)
            })?;
            if let Some(s) = self.index_of(id_tok) {
                self.set_sample_sex(s, sex);
                matched += 1;
            }
        }
        if matched == 0 && !allow_zero_matches {
            bail!("no sample IDs matched in sex map {source_label}");
        }
        Ok(matched)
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

        let mut sex = Vec::with_capacity(self.len() + other.len());
        sex.extend_from_slice(&self.sex);
        sex.extend_from_slice(&other.sex);

        let mut is_hemizygous = Vec::with_capacity(self.len() + other.len());
        is_hemizygous.extend_from_slice(&self.is_hemizygous);
        is_hemizygous.extend_from_slice(&other.is_hemizygous);

        let mut out = Self::with_sex(ids, is_diploid, sex)?;
        out.is_hemizygous = is_hemizygous;
        out.any_hemizygous = out.is_hemizygous.iter().any(|&h| h);
        out.has_explicit_sex_or_ploidy =
            self.has_explicit_sex_or_ploidy || other.has_explicit_sex_or_ploidy;
        Ok(out)
    }

    /// Subsets samples to the given indices.
    pub fn restrict(&self, indices: &[usize]) -> Result<Self> {
        let mut ids = Vec::with_capacity(indices.len());
        let mut is_diploid = Vec::with_capacity(indices.len());
        let mut sex = Vec::with_capacity(indices.len());
        let mut is_hemizygous = Vec::with_capacity(indices.len());
        for &idx in indices {
            if idx >= self.len() {
                bail!("sample index {idx} out of bounds (len={})", self.len());
            }
            ids.push(self.ids[idx].clone());
            is_diploid.push(self.is_diploid[idx]);
            sex.push(self.sex[idx]);
            is_hemizygous.push(self.is_hemizygous[idx]);
        }
        let mut out = Self::with_sex(ids, is_diploid, sex)?;
        out.is_hemizygous = is_hemizygous;
        out.any_hemizygous = out.is_hemizygous.iter().any(|&h| h);
        out.has_explicit_sex_or_ploidy = self.has_explicit_sex_or_ploidy;
        Ok(out)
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
        let mut out = Self::with_sex(
            self.ids[range.clone()].to_vec(),
            self.is_diploid[range.clone()].to_vec(),
            self.sex[range.clone()].to_vec(),
        )?;
        out.is_hemizygous = self.is_hemizygous[range].to_vec();
        out.any_hemizygous = out.is_hemizygous.iter().any(|&h| h);
        out.has_explicit_sex_or_ploidy = self.has_explicit_sex_or_ploidy;
        Ok(out)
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
        Self::from_reader_inner(samples, None, reader)
    }

    /// Parses pedigree relationships from a `.ped` or `.fam` reader and updates
    /// non-unknown biological sex (column 5) on matching samples in `samples`.
    pub fn from_reader_updating_sex<R: BufRead>(
        samples: &mut SampleTable,
        reader: R,
    ) -> Result<Self> {
        let snapshot = samples.clone();
        Self::from_reader_inner(&snapshot, Some(samples), reader)
    }

    fn from_reader_inner<R: BufRead>(
        samples: &SampleTable,
        mut sex_target: Option<&mut SampleTable>,
        reader: R,
    ) -> Result<Self> {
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
            let sex_tok = fields.next();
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
            if let (Some(target), Some(tok)) = (sex_target.as_deref_mut(), sex_tok) {
                let sex = SampleSex::parse(tok)?;
                if sex != SampleSex::Unknown {
                    target.set_sample_sex(child, sex);
                }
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

    #[test]
    fn sample_sex_parsing_and_plink_codes() {
        assert_eq!(SampleSex::parse("1").unwrap(), SampleSex::Male);
        assert_eq!(SampleSex::parse("M").unwrap(), SampleSex::Male);
        assert_eq!(SampleSex::parse("male").unwrap(), SampleSex::Male);
        assert_eq!(SampleSex::parse("2").unwrap(), SampleSex::Female);
        assert_eq!(SampleSex::parse("F").unwrap(), SampleSex::Female);
        assert_eq!(SampleSex::parse("female").unwrap(), SampleSex::Female);
        assert_eq!(SampleSex::parse("0").unwrap(), SampleSex::Unknown);
        assert_eq!(SampleSex::parse("-9").unwrap(), SampleSex::Unknown);
        assert_eq!(SampleSex::parse(".").unwrap(), SampleSex::Unknown);
        assert_eq!(SampleSex::parse("NA").unwrap(), SampleSex::Unknown);
        assert_eq!(SampleSex::parse("U").unwrap(), SampleSex::Unknown);
        assert_eq!(SampleSex::parse("unknown").unwrap(), SampleSex::Unknown);
        assert!(SampleSex::parse("bogus").is_err());

        assert_eq!(SampleSex::Male.plink_code(), 1);
        assert_eq!(SampleSex::Female.plink_code(), 2);
        assert_eq!(SampleSex::Unknown.plink_code(), 0);
    }

    #[test]
    fn sex_map_and_pedigree_sex() {
        // 2-col with header and superset IDs.
        let mut s = SampleTable::all_diploid(vec!["M1".into(), "F1".into(), "U1".into()]).unwrap();
        assert!(!s.has_explicit_sex_or_ploidy());
        let map2 = "IID\tSEX\nEXTRA 1\nM1 male\nF1 2\nU1 NA\n";
        let matched = s.apply_sex_map_reader(Cursor::new(map2), "map2").unwrap();
        assert_eq!(matched, 3);
        assert!(s.has_explicit_sex_or_ploidy());
        assert!(s.is_hemizygous(0));
        assert!(!s.is_hemizygous(1));
        assert!(!s.is_hemizygous(2));
        assert_eq!(s.sex(0), SampleSex::Male);
        assert_eq!(s.sex(1), SampleSex::Female);
        assert_eq!(s.sex(2), SampleSex::Unknown);
        assert_eq!(s.n_bio_haps(false), 6);
        assert_eq!(s.n_bio_haps(true), 5);

        // 3-col FID IID SEX with header.
        let mut s3 = SampleTable::all_diploid(vec!["A".into(), "B".into()]).unwrap();
        let map3 = "FID IID SEX\nFAM1 A M\nFAM2 B F\n";
        assert_eq!(
            s3.apply_sex_map_reader(Cursor::new(map3), "map3").unwrap(),
            2
        );
        assert!(s3.is_hemizygous(0));
        assert!(!s3.is_hemizygous(1));

        // Zero-match sex map errors.
        let mut s_none = SampleTable::all_diploid(vec!["X1".into()]).unwrap();
        assert!(
            s_none
                .apply_sex_map_reader(Cursor::new("OTHER 1\n"), "nomatch")
                .is_err()
        );

        // Pedigree::from_reader_updating_sex populates column 5 sex.
        let mut sp = SampleTable::all_diploid(vec!["DAD".into(), "MOM".into(), "KID".into()]).unwrap();
        let fam = "F1 DAD 0 0 1 -9\nF1 MOM 0 0 2 -9\nF1 KID DAD MOM 1 -9\n";
        let ped = Pedigree::from_reader_updating_sex(&mut sp, Cursor::new(fam)).unwrap();
        assert_eq!(ped.n_trios(), 1);
        assert!(sp.has_explicit_sex_or_ploidy());
        assert_eq!(sp.sex(0), SampleSex::Male);
        assert_eq!(sp.sex(1), SampleSex::Female);
        assert_eq!(sp.sex(2), SampleSex::Male);
        assert!(sp.is_hemizygous(0));
        assert!(!sp.is_hemizygous(1));
        assert!(sp.is_hemizygous(2));
        assert_eq!(sp.n_bio_haps(true), 4);
    }
}
