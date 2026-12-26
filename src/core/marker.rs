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
}

/// Parses `[chrom]`, `[chrom]:`, `[chrom]:[start]-[end]`, `[chrom]:[start]-`, `[chrom]:-[end]`
/// into `(chrom, start, end)`.
fn parse_chrom_interval_parts(s: &str) -> Result<(&str, i32, i32)> {
    let s = s.trim();
    if s.is_empty() {
        bail!("empty chromosome interval");
    }
    let Some(chr_delim) = s.rfind(':') else {
        if s == "." || s.chars().any(char::is_whitespace) {
            bail!("invalid chromosome identifier: {s:?}");
        }
        return Ok((s, i32::MIN, i32::MAX));
    };
    let chrom = &s[..chr_delim];
    if chrom.is_empty() || chrom == "." || chrom.chars().any(char::is_whitespace) {
        bail!("invalid chromosome identifier: {chrom:?}");
    }
    if chr_delim == s.len() - 1 {
        return Ok((chrom, i32::MIN, i32::MAX));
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
    Ok((chrom, start, end))
}

/// Chromosome interval keyed by chromosome name prior to read-only resolution against `ChromIds`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NamedChromInterval {
    pub chrom: String,
    pub start: i32,
    pub end: i32,
}

impl NamedChromInterval {
    /// Parses a named interval string (`[chrom]`, `[chrom]:`, `[chrom]:[start]-[end]`, `[chrom]:[start]-`, `[chrom]:-[end]`).
    pub fn parse(s: &str) -> Result<Self> {
        let (chrom, start, end) = parse_chrom_interval_parts(s)?;
        Ok(Self {
            chrom: chrom.to_owned(),
            start,
            end,
        })
    }
}

/// Biological female ploidy inside a haploid (non-PAR) genomic region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FemalePloidy {
    /// Females carry `2` homologous copies (e.g. non-PAR `X`).
    Diploid2n,
    /// Both sexes carry `1` haploid copy (e.g. `MT`, `:mt`, `:1n`).
    Haploid1n,
    /// Females carry `0` biological copies (e.g. `MSY`/`Y`).
    Absent0n,
}

/// Biological properties for a haploid genomic region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HaploidRegionProps {
    /// Biological ploidy of female samples inside the region.
    pub female_ploidy: FemalePloidy,
    /// `true` when the region recombines across generations (e.g. non-PAR X via female meiosis);
    /// `false` on clonal/non-recombining regions (e.g. MSY/Y, MT) where HMM `p_recomb = 0.0`.
    pub recombinant: bool,
}

impl Default for HaploidRegionProps {
    fn default() -> Self {
        Self {
            female_ploidy: FemalePloidy::Diploid2n,
            recombinant: true,
        }
    }
}

impl HaploidRegionProps {
    /// Returns `true` on male-specific regions (`MSY`/`Y`) where females carry `0` biological copies.
    #[inline]
    pub fn is_female_absent(self) -> bool {
        self.female_ploidy == FemalePloidy::Absent0n
    }

    /// Returns `true` when both sexes carry `1` haploid copy (e.g. `MT`, `:mt`, `:1n`).
    #[inline]
    pub fn is_all_1n(self) -> bool {
        self.female_ploidy == FemalePloidy::Haploid1n
    }

    /// Returns `true` when sample sex metadata is required (`non-PAR X` and `MSY`/`Y`).
    #[inline]
    pub fn requires_sample_sex(self) -> bool {
        self.female_ploidy != FemalePloidy::Haploid1n
    }

    /// Returns mammalian/human XY biological defaults for `chrom` without assuming species-specific
    /// bp PAR coordinates:
    /// - `Y` / `chrY` -> `Absent0n, recombinant = false`
    /// - `M` / `MT` / `chrM` / `chrMT` -> `Haploid1n, recombinant = false`
    /// - `X` / `chrX` / other contigs -> `Diploid2n, recombinant = true`
    pub fn default_for_chrom(chrom: &str) -> Self {
        let bare = if chrom.len() >= 3 && chrom.as_bytes()[..3].eq_ignore_ascii_case(b"chr") {
            &chrom[3..]
        } else {
            chrom
        };
        if bare.eq_ignore_ascii_case("y") {
            Self {
                female_ploidy: FemalePloidy::Absent0n,
                recombinant: false,
            }
        } else if bare.eq_ignore_ascii_case("m") || bare.eq_ignore_ascii_case("mt") {
            Self {
                female_ploidy: FemalePloidy::Haploid1n,
                recombinant: false,
            }
        } else {
            Self {
                female_ploidy: FemalePloidy::Diploid2n,
                recombinant: true,
            }
        }
    }

    /// Applies a `+`-separated list of region mode override tokens.
    pub fn apply_mode_spec(mut self, spec: &str) -> Result<Self> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            bail!("empty haploid region mode override");
        }
        for raw_tok in trimmed.split('+') {
            let tok = raw_tok.trim();
            if tok.is_empty() {
                bail!("empty mode token in haploid region override {spec:?}");
            }
            match tok.to_ascii_lowercase().as_str() {
                "x" | "haploid" | "hemizygous" => {
                    self.female_ploidy = FemalePloidy::Diploid2n;
                    self.recombinant = true;
                }
                "y" | "msy" => {
                    self.female_ploidy = FemalePloidy::Absent0n;
                    self.recombinant = false;
                }
                "mt" | "mito" => {
                    self.female_ploidy = FemalePloidy::Haploid1n;
                    self.recombinant = false;
                }
                "1n" | "all-haploid" | "uniparental" | "female-1n" => {
                    self.female_ploidy = FemalePloidy::Haploid1n;
                }
                "recomb" | "recombinant" => {
                    self.recombinant = true;
                }
                "nonrecomb" | "non-recomb" | "nr" | "clonal" => {
                    self.recombinant = false;
                }
                "male-only" | "female-absent" => {
                    self.female_ploidy = FemalePloidy::Absent0n;
                }
                "both-sexes" | "female-present" | "female-2n" => {
                    self.female_ploidy = FemalePloidy::Diploid2n;
                }
                other => {
                    bail!(
                        "unknown haploid region mode token {other:?} in {spec:?} (expected par/x/haploid/1n/y/msy/mt/recomb/nonrecomb/male-only/both-sexes)"
                    );
                }
            }
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NamedHaploidInterval {
    interval: NamedChromInterval,
    props: HaploidRegionProps,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ResolvedHaploidInterval {
    interval: ChromInterval,
    props: HaploidRegionProps,
}

/// Per-marker sex-chromosome classification bitmasks returned by [`HaploidRegions::marker_masks`].
#[derive(Debug, Clone, Default)]
pub struct HaploidMarkerMasks {
    pub haploid: Option<(crate::core::gt::BitArray, bool)>,
    pub female_absent: Option<(crate::core::gt::BitArray, bool)>,
    pub all_1n: Option<(crate::core::gt::BitArray, bool)>,
    pub non_recombinant: Option<(crate::core::gt::BitArray, bool)>,
}

enum ParsedRegionSpec {
    Haploid(NamedHaploidInterval),
    Par(NamedChromInterval),
}

fn is_par_token(tok: &str) -> bool {
    matches!(
        tok.trim().to_ascii_lowercase().as_str(),
        "par" | "diploid" | "autosomal" | "2n"
    )
}

fn apply_mode_or_par(chrom: &str, spec: &str) -> Result<Option<HaploidRegionProps>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("empty haploid region mode override");
    }
    let tokens: Vec<&str> = trimmed.split('+').map(str::trim).collect();
    if tokens.iter().any(|t| is_par_token(t)) {
        if tokens.len() > 1 {
            bail!("PAR/diploid mode cannot be combined with other mode tokens in {spec:?}");
        }
        return Ok(None);
    }
    HaploidRegionProps::default_for_chrom(chrom)
        .apply_mode_spec(trimmed)
        .map(Some)
}

fn parse_region_spec(s: &str) -> Result<ParsedRegionSpec> {
    let trimmed = s.trim();
    if let Some((iv_str, mode_str)) = trimmed.rsplit_once("::") {
        let interval = NamedChromInterval::parse(iv_str)?;
        return match apply_mode_or_par(&interval.chrom, mode_str)? {
            Some(props) => Ok(ParsedRegionSpec::Haploid(NamedHaploidInterval {
                interval,
                props,
            })),
            None => Ok(ParsedRegionSpec::Par(interval)),
        };
    }
    if let Some((iv_str, suffix)) = trimmed.rsplit_once(':')
        && !iv_str.is_empty()
        && !suffix.is_empty()
    {
        let has_par_plus = suffix.contains('+') && suffix.split('+').any(is_par_token);
        if has_par_plus {
            bail!("PAR/diploid mode cannot be combined with other mode tokens in {s:?}");
        }
        if apply_mode_or_par("X", suffix).is_ok() {
            let interval = NamedChromInterval::parse(iv_str)?;
            return match apply_mode_or_par(&interval.chrom, suffix)? {
                Some(props) => Ok(ParsedRegionSpec::Haploid(NamedHaploidInterval {
                    interval,
                    props,
                })),
                None => Ok(ParsedRegionSpec::Par(interval)),
            };
        }
    }
    let interval = NamedChromInterval::parse(trimmed)?;
    let props = HaploidRegionProps::default_for_chrom(&interval.chrom);
    Ok(ParsedRegionSpec::Haploid(NamedHaploidInterval {
        interval,
        props,
    }))
}

fn is_explicit_region_file_token(t: &str) -> bool {
    if t.starts_with('@') || t.contains('/') || t.contains('\\') {
        return true;
    }
    if t.contains(':') {
        return false;
    }
    std::path::Path::new(t)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "bed" | "tsv" | "tab" | "txt" | "csv" | "regions"
            )
        })
}

fn is_standard_sex_contig_name(t: &str) -> bool {
    matches!(
        t.to_ascii_lowercase().as_str(),
        "x" | "y" | "m" | "mt" | "chrx" | "chry" | "chrm" | "chrmt"
    )
}

fn parse_recomb_flag(tok: &str, source_label: &str, line_no: usize) -> Result<Option<bool>> {
    match tok.trim().to_ascii_lowercase().as_str() {
        "." | "default" | "auto" => Ok(None),
        "true" | "1" | "yes" | "y" | "recomb" | "recombinant" => Ok(Some(true)),
        "false" | "0" | "no" | "n" | "nonrecomb" | "non-recomb" | "nr" | "clonal" => {
            Ok(Some(false))
        }
        other => bail!(
            "invalid recombination flag {other:?} in {source_label} line {} (expected true/false/1/0/recomb/nonrecomb)",
            line_no + 1
        ),
    }
}

/// Haploid genomic regions (e.g., `Y`, non-PAR `X`, `MT`) with optional diploid PAR carve-outs and
/// per-region biological properties (`female_ploidy`, `recombinant`).
///
/// Named intervals are kept unresolved until read-only lookup against `ChromIds`, ensuring
/// VCF/BCF `##contig` headers are never polluted with unused contig names.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HaploidRegions {
    named_include: Vec<NamedHaploidInterval>,
    named_par: Vec<NamedChromInterval>,
    include: Vec<ResolvedHaploidInterval>,
    exclude_par: Vec<ChromInterval>,
}

impl HaploidRegions {
    /// Parses comma-separated or repeated haploid/PAR interval specs and optional region file paths.
    pub fn from_specs(specs: &[String]) -> Result<Self> {
        Self::from_specs_with_files(specs).map(|(r, _)| r)
    }

    /// Parses haploid/PAR interval specs and region file paths passed via `--haploid-contigs`,
    /// returning the loaded file paths alongside the unresolved [`HaploidRegions`].
    pub fn from_specs_with_files(specs: &[String]) -> Result<(Self, Vec<std::path::PathBuf>)> {
        let mut regions = Self::default();
        let mut loaded_files = Vec::new();
        for spec in specs {
            for tok in spec.split(',') {
                let t = tok.trim();
                if t.is_empty() {
                    bail!("empty interval token in --haploid-contigs specification: {spec:?}");
                }
                let (is_file, path_str) = if let Some(rest) = t.strip_prefix('@') {
                    let rest = rest.trim();
                    if rest.is_empty() {
                        bail!("empty file path after '@' in --haploid-contigs: {spec:?}");
                    }
                    (true, rest)
                } else if is_explicit_region_file_token(t)
                    || (!t.contains(':')
                        && !is_standard_sex_contig_name(t)
                        && std::path::Path::new(t).is_file())
                {
                    (true, t)
                } else {
                    (false, t)
                };
                if is_file {
                    let file = std::fs::File::open(path_str).map_err(|e| {
                        anyhow::anyhow!(
                            "failed to open --haploid-contigs region file '{path_str}': {e}"
                        )
                    })?;
                    regions.load_file(std::io::BufReader::new(file), path_str)?;
                    loaded_files.push(std::path::PathBuf::from(path_str));
                } else {
                    match parse_region_spec(t)? {
                        ParsedRegionSpec::Haploid(nhi) => regions.named_include.push(nhi),
                        ParsedRegionSpec::Par(iv) => regions.named_par.push(iv),
                    }
                }
            }
        }
        if !regions.named_par.is_empty() && regions.named_include.is_empty() {
            bail!(
                "PAR/diploid carve-out interval(s) in --haploid-contigs require at least one haploid contig or interval (e.g. X,X:10001-2781479:par)"
            );
        }
        Ok((regions, loaded_files))
    }

    /// Loads haploid and PAR intervals from a whitespace- or comma-delimited reader.
    ///
    /// Supported row formats:
    /// - `CHROM START END [REGION] [RECOMB]` (BED-like; `0` start is clamped to `1`, `.`/`*` are unbounded)
    /// - `CHROM[:START-END][::MODE] [REGION] [RECOMB]`
    pub fn load_file<R: std::io::BufRead>(&mut self, reader: R, source_label: &str) -> Result<()> {
        let mut saw_data_line = false;
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = if trimmed.contains(',')
                && !trimmed.contains('\t')
                && !trimmed.contains(' ')
            {
                trimmed
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            } else {
                trimmed.split_whitespace().collect()
            };
            if fields.is_empty() {
                continue;
            }
            let is_first = !saw_data_line;
            saw_data_line = true;
            if is_first
                && fields.len() >= 2
                && (fields[0].eq_ignore_ascii_case("chrom")
                    || fields[0].eq_ignore_ascii_case("chr"))
                && matches!(
                    fields[1].to_ascii_lowercase().as_str(),
                    "start" | "region" | "type" | "mode"
                )
            {
                continue;
            }

            let is_bed_layout = fields.len() >= 3
                && (fields[1] == "." || fields[1] == "*" || fields[1].parse::<i64>().is_ok())
                && (fields[2] == "." || fields[2] == "*" || fields[2].parse::<i64>().is_ok());

            let (interval, mut props, region_col, recomb_col) = if is_bed_layout {
                if fields.len() > 5 {
                    bail!(
                        "invalid line {} in {source_label}: expected 3..=5 columns, got {}",
                        line_no + 1,
                        fields.len()
                    );
                }
                let chrom = fields[0];
                if chrom.is_empty() || chrom == "." || chrom.chars().any(char::is_whitespace) {
                    bail!(
                        "invalid chromosome identifier {chrom:?} in {source_label} line {}",
                        line_no + 1
                    );
                }
                let start = if fields[1] == "." || fields[1] == "*" {
                    i32::MIN
                } else {
                    fields[1]
                        .parse::<i32>()
                        .map_err(|_| {
                            anyhow::anyhow!(
                                "invalid interval start {:?} in {source_label} line {}",
                                fields[1],
                                line_no + 1
                            )
                        })?
                        .max(1)
                };
                let end = if fields[2] == "." || fields[2] == "*" {
                    i32::MAX
                } else {
                    fields[2].parse::<i32>().map_err(|_| {
                        anyhow::anyhow!(
                            "invalid interval end {:?} in {source_label} line {}",
                            fields[2],
                            line_no + 1
                        )
                    })?
                };
                if start > end {
                    bail!(
                        "invalid interval (start {start} > end {end}) in {source_label} line {}",
                        line_no + 1
                    );
                }
                (
                    NamedChromInterval {
                        chrom: chrom.to_owned(),
                        start,
                        end,
                    },
                    HaploidRegionProps::default_for_chrom(chrom),
                    fields.get(3).copied(),
                    fields.get(4).copied(),
                )
            } else {
                if fields.len() > 3 {
                    bail!(
                        "invalid line {} in {source_label}: expected 1..=3 columns (or CHROM START END [REGION] [RECOMB]), got {}",
                        line_no + 1,
                        fields.len()
                    );
                }
                let parsed = parse_region_spec(fields[0]).map_err(|e| {
                    anyhow::anyhow!("invalid interval in {source_label} line {}: {e}", line_no + 1)
                })?;
                let region_col = fields.get(1).copied();
                let recomb_col = fields.get(2).copied();
                match parsed {
                    ParsedRegionSpec::Par(interval) => {
                        let recomb_override = match recomb_col {
                            Some(tok) => parse_recomb_flag(tok, source_label, line_no)?,
                            None => None,
                        };
                        if recomb_override == Some(false) {
                            bail!(
                                "PAR/diploid region cannot be marked non-recombinant in {source_label} line {}",
                                line_no + 1
                            );
                        }
                        if let Some(r) = region_col {
                            match r.trim().to_ascii_lowercase().as_str() {
                                "." | "default" | "auto" | "par" | "diploid" | "autosomal"
                                | "2n" => {}
                                other => {
                                    bail!(
                                        "invalid region column {other:?} for PAR/diploid interval in {source_label} line {}",
                                        line_no + 1
                                    );
                                }
                            }
                        }
                        self.named_par.push(interval);
                        continue;
                    }
                    ParsedRegionSpec::Haploid(nhi) => {
                        (nhi.interval, nhi.props, region_col, recomb_col)
                    }
                }
            };

            let recomb_override = match recomb_col {
                Some(tok) => parse_recomb_flag(tok, source_label, line_no)?,
                None => None,
            };

            if let Some(r) = region_col {
                match r.trim().to_ascii_lowercase().as_str() {
                    "par" | "diploid" | "autosomal" | "2n" => {
                        if recomb_override == Some(false) {
                            bail!(
                                "PAR/diploid region cannot be marked non-recombinant in {source_label} line {}",
                                line_no + 1
                            );
                        }
                        self.named_par.push(interval);
                        continue;
                    }
                    "." | "default" | "auto" => {}
                    other => {
                        props = props.apply_mode_spec(other).map_err(|e| {
                            anyhow::anyhow!(
                                "invalid region column in {source_label} line {}: {e}",
                                line_no + 1
                            )
                        })?;
                    }
                }
            }
            if let Some(recomb) = recomb_override {
                props.recombinant = recomb;
            }
            self.named_include.push(NamedHaploidInterval {
                interval,
                props,
            });
        }
        Ok(())
    }

    /// Constructs directly from already-resolved `ChromInterval` lists (default X-like props).
    pub fn from_intervals(include: Vec<ChromInterval>, exclude_par: Vec<ChromInterval>) -> Self {
        Self {
            named_include: Vec::new(),
            named_par: Vec::new(),
            include: include
                .into_iter()
                .map(|interval| ResolvedHaploidInterval {
                    interval,
                    props: HaploidRegionProps::default(),
                })
                .collect(),
            exclude_par,
        }
    }

    /// Constructs directly from already-resolved `(ChromInterval, HaploidRegionProps)` pairs.
    pub fn from_intervals_with_props(
        include: Vec<(ChromInterval, HaploidRegionProps)>,
        exclude_par: Vec<ChromInterval>,
    ) -> Self {
        Self {
            named_include: Vec::new(),
            named_par: Vec::new(),
            include: include
                .into_iter()
                .map(|(interval, props)| ResolvedHaploidInterval { interval, props })
                .collect(),
            exclude_par,
        }
    }

    /// Returns `true` if any haploid regions are configured (named or resolved).
    #[inline]
    pub fn has_any_configured(&self) -> bool {
        !self.named_include.is_empty() || !self.include.is_empty()
    }

    /// Returns `true` if no resolved haploid intervals match any active chromosome.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.include.is_empty()
    }

    /// Resolves named intervals read-only against `chrom_ids` without mutating `chrom_ids`.
    pub fn resolve_with_chrom_ids(&self, chrom_ids: &ChromIds) -> Self {
        let mut include = self.include.clone();
        for entry in &self.named_include {
            if let Some(chrom_idx) = chrom_ids.get(&entry.interval.chrom) {
                let item = ResolvedHaploidInterval {
                    interval: ChromInterval {
                        chrom_idx,
                        start: entry.interval.start,
                        end: entry.interval.end,
                    },
                    props: entry.props,
                };
                if let Some(pos) = include.iter().position(|e| e.interval == item.interval) {
                    include[pos] = item;
                } else {
                    include.push(item);
                }
            }
        }
        let mut exclude_par = self.exclude_par.clone();
        for iv in &self.named_par {
            if let Some(chrom_idx) = chrom_ids.get(&iv.chrom) {
                let ci = ChromInterval {
                    chrom_idx,
                    start: iv.start,
                    end: iv.end,
                };
                if !exclude_par.contains(&ci) {
                    exclude_par.push(ci);
                }
            }
        }
        Self {
            named_include: Vec::new(),
            named_par: Vec::new(),
            include,
            exclude_par,
        }
    }

    /// Returns region properties at `(chrom_idx, pos)` if inside a haploid (non-PAR) region.
    /// When multiple haploid intervals overlap, the last specified interval wins so specific
    /// sub-intervals override whole-contig defaults.
    #[inline]
    pub fn props_at(&self, chrom_idx: u16, pos: u32) -> Option<HaploidRegionProps> {
        if self.include.is_empty() || self.exclude_par.iter().any(|iv| iv.contains(chrom_idx, pos))
        {
            return None;
        }
        self.include
            .iter()
            .rev()
            .find(|e| e.interval.contains(chrom_idx, pos))
            .map(|e| e.props)
    }

    /// Returns `true` if `(chrom_idx, pos)` falls in an included haploid interval and not in PAR.
    #[inline]
    pub fn contains(&self, chrom_idx: u16, pos: u32) -> bool {
        self.props_at(chrom_idx, pos).is_some()
    }

    /// Computes haploid, female-absent (MSY), all-1n (MT), and non-recombinant bitmasks in a single pass.
    pub fn marker_masks(&self, markers: &MarkerTable) -> HaploidMarkerMasks {
        let n = markers.len();
        if self.include.is_empty() || n == 0 {
            return HaploidMarkerMasks::default();
        }
        let mut hap_mask: Option<crate::core::gt::BitArray> = None;
        let mut hap_cnt = 0usize;
        let mut fa_mask: Option<crate::core::gt::BitArray> = None;
        let mut fa_cnt = 0usize;
        let mut all_1n_mask: Option<crate::core::gt::BitArray> = None;
        let mut all_1n_cnt = 0usize;
        let mut nr_mask: Option<crate::core::gt::BitArray> = None;
        let mut nr_cnt = 0usize;

        for m in 0..n {
            if let Some(props) = self.props_at(markers.chrom_idx(m), markers.pos(m)) {
                hap_mask
                    .get_or_insert_with(|| crate::core::gt::BitArray::new(n))
                    .set(m);
                hap_cnt += 1;
                if props.is_female_absent() {
                    fa_mask
                        .get_or_insert_with(|| crate::core::gt::BitArray::new(n))
                        .set(m);
                    fa_cnt += 1;
                }
                if props.is_all_1n() {
                    all_1n_mask
                        .get_or_insert_with(|| crate::core::gt::BitArray::new(n))
                        .set(m);
                    all_1n_cnt += 1;
                }
                if !props.recombinant {
                    nr_mask
                        .get_or_insert_with(|| crate::core::gt::BitArray::new(n))
                        .set(m);
                    nr_cnt += 1;
                }
            }
        }
        HaploidMarkerMasks {
            haploid: hap_mask.map(|m| (m, hap_cnt == n)),
            female_absent: fa_mask.map(|m| (m, fa_cnt == n)),
            all_1n: all_1n_mask.map(|m| (m, all_1n_cnt == n)),
            non_recombinant: nr_mask.map(|m| (m, nr_cnt == n)),
        }
    }

    /// Builds a per-marker bitmask over `markers`.
    /// Returns `None` if zero markers fall in haploid regions; otherwise `Some((mask, all_haploid))`.
    pub fn marker_mask(&self, markers: &MarkerTable) -> Option<(crate::core::gt::BitArray, bool)> {
        self.marker_masks(markers).haploid
    }
}

/// Parses a chromosome interval string in Beagle's format:
/// `[chrom]`, `[chrom]:`, `[chrom]:[start]-[end]`, `[chrom]:[start]-`, `[chrom]:-[end]`.
impl ChromInterval {
    pub fn parse(s: &str, chrom_ids: &mut ChromIds) -> Result<Self> {
        let (chrom, start, end) = parse_chrom_interval_parts(s)?;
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

/// Structure-of-Arrays marker table with a single contiguous UTF-8 string arena.
///
/// Within `str_arena`, each marker `m` stores:
/// - `id` bytes at `id_offsets[m] .. allele_offsets[m]`
/// - `alleles` bytes (`REF\tALT1,ALT2` or `REF\t.`) at `allele_offsets[m] .. meta_offsets[m]`
/// - optional `QUAL\tFILTER\tINFO` bytes at `meta_offsets[m] .. id_offsets[m + 1]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkerTable {
    str_arena: String,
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
            str_arena: String::new(),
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
            str_arena: String::with_capacity(capacity * 16),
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

        let id_str = if id.is_empty() { "." } else { id };
        self.str_arena.push_str(id_str);
        let allele_off = u32::try_from(self.str_arena.len())
            .map_err(|_| anyhow::anyhow!("marker string arena exceeded 4 GiB"))?;

        self.str_arena.push_str(alleles);
        let meta_off = u32::try_from(self.str_arena.len())
            .map_err(|_| anyhow::anyhow!("marker string arena exceeded 4 GiB"))?;

        if let Some(m) = meta {
            self.str_arena.push_str(m);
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
        &self.str_arena[self.id_offsets[m] as usize..self.allele_offsets[m] as usize]
    }

    /// Returns tab-separated `REF\tALT1,ALT2` string matching `Marker.alleles()`.
    #[inline]
    pub fn alleles_raw(&self, m: usize) -> &str {
        &self.str_arena[self.allele_offsets[m] as usize..self.meta_offsets[m] as usize]
    }

    /// Returns the REF allele for marker `m`.
    #[inline]
    pub fn ref_allele(&self, m: usize) -> &str {
        let raw = self.alleles_raw(m);
        raw.split_once('\t').map_or(raw, |(r, _)| r)
    }

    /// Returns the ALT field (comma-separated, or `"."` if monomorphic).
    #[inline]
    pub fn alt_raw(&self, m: usize) -> &str {
        self.alleles_raw(m).split_once('\t').map_or(".", |(_, a)| a)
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
        (s != e).then(|| &self.str_arena[s..e])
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

    #[test]
    fn haploid_regions_parse_par_and_no_chrom_pollution() {
        // PAR without haploid contigs must fail.
        assert!(HaploidRegions::from_specs(&["X:1-200000:par".into()]).is_err());

        let hr = HaploidRegions::from_specs(&[
            "Y,X,X:10001-2781479:par,X:155701383-156030895:par".into(),
            "chrX:2781480-155701382".into(),
            "chr1:100-".into(),
            "chr2:-50".into(),
        ])
        .unwrap();
        assert!(hr.has_any_configured());
        assert!(hr.is_empty());

        // Resolving against ChromIds containing only chr22 must NOT insert X, Y, chrX, etc.
        let mut ids = ChromIds::new();
        let c22 = ids.get_or_insert("chr22").unwrap();
        assert_eq!(ids.len(), 1);
        let resolved_22 = hr.resolve_with_chrom_ids(&ids);
        assert_eq!(ids.len(), 1);
        assert!(resolved_22.is_empty());
        assert!(!resolved_22.contains(c22, 500_000));

        // Now resolve against ChromIds containing X and Y.
        let cx = ids.get_or_insert("X").unwrap();
        let cy = ids.get_or_insert("Y").unwrap();
        let resolved = hr.resolve_with_chrom_ids(&ids);
        assert_eq!(ids.len(), 3); // chr22, X, Y — chrX/chr1/chr2 not polluted
        assert!(!resolved.is_empty());
        assert!(resolved.contains(cy, 100));
        assert!(!resolved.contains(cx, 10_001)); // PAR1 start
        assert!(!resolved.contains(cx, 2_781_479)); // PAR1 end
        assert!(resolved.contains(cx, 2_781_480)); // non-PAR
        assert!(resolved.contains(cx, 155_701_382)); // non-PAR end
        assert!(!resolved.contains(cx, 155_701_383)); // PAR2 start
        assert!(!resolved.contains(cx, 156_030_895)); // PAR2 end
        assert!(resolved.contains(cx, 156_030_896)); // beyond PAR2
        assert!(!resolved.contains(c22, 500_000));

        let mut mt = MarkerTable::new();
        mt.push(cx, 50_000, -1, "par1", "A", &["G"], None).unwrap();
        mt.push(cx, 5_000_000, -1, "nonpar", "A", &["G"], None).unwrap();
        mt.push(cx, 155_800_000, -1, "par2", "A", &["G"], None).unwrap();
        let (mask, all_hap) = resolved.marker_mask(&mt).unwrap();
        assert!(!all_hap);
        assert!(!mask.get(0));
        assert!(mask.get(1));
        assert!(!mask.get(2));
    }
}
