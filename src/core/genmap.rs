//! Genetic maps (`PlinkGenMap`, `PositionMap`), `MarkerMap`, and `Steps`,
//! matching `beagle5/vcf/{GeneticMap,PlinkGenMap,PositionMap,MarkerMap,Steps}.java`.

use crate::core::marker::{ChromIds, MarkerTable};
use anyhow::{Result, bail, ensure};
use crate::io::bgzip::MultiGzReader;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Linear physical-to-genetic map (`1e-6` cM/bp default), matching `PositionMap.java`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionMap {
    scale_factor: f64,
    inv_scale_factor: f64,
}

impl Default for PositionMap {
    fn default() -> Self {
        Self::new(1e-6).expect("default 1e-6 scale_factor is valid")
    }
}

impl PositionMap {
    pub fn new(scale_factor: f64) -> Result<Self> {
        if !scale_factor.is_finite() || scale_factor <= 0.0 {
            bail!("invalid scale_factor: {scale_factor}");
        }
        Ok(Self {
            scale_factor,
            inv_scale_factor: 1.0 / scale_factor,
        })
    }

    #[inline]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    #[inline]
    pub fn gen_pos(&self, _chrom_idx: u16, base_pos: u32) -> f64 {
        self.scale_factor * (base_pos as f64)
    }

    #[inline]
    pub fn base_pos(&self, _chrom_idx: u16, genetic_pos: f64) -> Result<i32> {
        let pos = (genetic_pos * self.inv_scale_factor).round();
        if !pos.is_finite() {
            bail!("estimated base position is non-finite: {pos}");
        }
        Ok(pos.clamp(i32::MIN as f64, i32::MAX as f64) as i32)
    }
}

/// Piecewise-linear genetic map loaded from a 4-column PLINK `.map` file (cM units),
/// matching `beagle5/vcf/PlinkGenMap.java`.
#[derive(Debug, Clone, PartialEq)]
pub struct PlinkGenMap {
    base_pos: Vec<Vec<i32>>,
    gen_pos: Vec<Vec<f64>>,
}

impl PlinkGenMap {
    /// Loads a PLINK `.map` file (optionally gzip-compressed, optionally filtered to one chrom).
    pub fn from_file(
        path: &Path,
        chrom_ids: &mut ChromIds,
        chrom_filter: Option<&str>,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let is_gz = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
        if is_gz {
            let reader = BufReader::new(MultiGzReader::new(file));
            Self::from_reader(reader, chrom_ids, chrom_filter)
        } else {
            let reader = BufReader::new(file);
            Self::from_reader(reader, chrom_ids, chrom_filter)
        }
    }

    /// Parses a PLINK `.map` file from a `BufRead` stream (`CHROM ID cM BP`).
    pub fn from_reader<R: BufRead>(
        reader: R,
        chrom_ids: &mut ChromIds,
        chrom_filter: Option<&str>,
    ) -> Result<Self> {
        let filter_trimmed = chrom_filter.map(str::trim);
        let mut base_pos: Vec<Vec<i32>> = Vec::new();
        let mut gen_pos: Vec<Vec<f64>> = Vec::new();

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut fields = trimmed.split_whitespace();
            let (Some(chrom), Some(_id), Some(cm_str), Some(bp_str), None) = (
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
                fields.next(),
            ) else {
                bail!(
                    "PLINK map line {} format error (expected 4 fields): {}",
                    line_no + 1,
                    trimmed
                );
            };
            if let Some(cf) = filter_trimmed
                && cf != chrom
            {
                continue;
            }
            let cm: f64 = cm_str.parse().map_err(|_| {
                anyhow::anyhow!("invalid cM on map line {}: {cm_str}", line_no + 1)
            })?;
            if !cm.is_finite() {
                bail!("non-finite map position: {cm}");
            }
            let bp: i32 = bp_str.parse().map_err(|_| {
                anyhow::anyhow!("invalid bp on map line {}: {bp_str}", line_no + 1)
            })?;
            let cidx = chrom_ids.get_or_insert(chrom)? as usize;
            if cidx >= base_pos.len() {
                base_pos.resize_with(cidx + 1, Vec::new);
                gen_pos.resize_with(cidx + 1, Vec::new);
            }
            let bps = &mut base_pos[cidx];
            let cms = &mut gen_pos[cidx];
            if let Some(&prev_bp) = bps.last() {
                let prev_cm = *cms.last().unwrap();
                if bp == prev_bp {
                    bail!("duplicate map base position {bp} on chrom {chrom}");
                }
                if bp < prev_bp || cm < prev_cm {
                    bail!("map positions not in ascending order on chrom {chrom}: {trimmed}");
                }
            }
            bps.push(bp);
            cms.push(cm);
        }

        for (cidx, cms) in gen_pos.iter().enumerate() {
            if !cms.is_empty() && cms[0] == cms[cms.len() - 1] {
                bail!(
                    "all loci on chromosome index {cidx} have identical genetic position {}",
                    cms[0]
                );
            }
        }

        Ok(Self { base_pos, gen_pos })
    }

    /// Constructs a `PlinkGenMap` directly from pre-grouped per-chromosome `(bp, cM)` vectors,
    /// validating finiteness, strictly ascending base positions, non-decreasing genetic
    /// positions, and non-constant cM span per non-empty chromosome.
    pub fn from_chrom_maps(base_pos: Vec<Vec<i32>>, gen_pos: Vec<Vec<f64>>) -> Result<Self> {
        if base_pos.len() != gen_pos.len() {
            bail!(
                "chrom map length mismatch: {} vs {}",
                base_pos.len(),
                gen_pos.len()
            );
        }
        for (cidx, (bps, cms)) in base_pos.iter().zip(gen_pos.iter()).enumerate() {
            if bps.len() != cms.len() {
                bail!(
                    "chrom {cidx} length mismatch: {} bps vs {} cms",
                    bps.len(),
                    cms.len()
                );
            }
            if bps.is_empty() {
                continue;
            }
            for [c0, c1] in cms.array_windows::<2>() {
                if !c0.is_finite() || !c1.is_finite() || c1 < c0 {
                    bail!("invalid genetic map order on chrom index {cidx}");
                }
            }
            if !cms[0].is_finite() {
                bail!("non-finite map position on chrom index {cidx}");
            }
            for [b0, b1] in bps.array_windows::<2>() {
                if b1 <= b0 {
                    bail!("base positions not strictly ascending on chrom index {cidx}");
                }
            }
            if cms[0] == cms[cms.len() - 1] {
                bail!(
                    "all loci on chromosome index {cidx} have identical genetic position {}",
                    cms[0]
                );
            }
        }
        Ok(Self { base_pos, gen_pos })
    }

    fn check_chrom(&self, chrom_idx: u16) -> Result<usize> {
        let c = chrom_idx as usize;
        if c >= self.base_pos.len() || self.base_pos[c].len() < 2 {
            bail!("missing or single-point genetic map for chromosome index {chrom_idx}");
        }
        Ok(c)
    }

    /// Returns the number of mapped positions on `chrom_idx`.
    pub fn n_map_positions(&self, chrom_idx: u16) -> Result<usize> {
        let c = self.check_chrom(chrom_idx)?;
        Ok(self.base_pos[c].len())
    }

    /// Piecewise-linear interpolation (with 5.0 cM boundary-slope extrapolation)
    /// matching `PlinkGenMap.genPos(int chrom, int basePosition)`.
    pub fn gen_pos(&self, chrom_idx: u16, base_position: u32) -> Result<f64> {
        let c = self.check_chrom(chrom_idx)?;
        let bps = &self.base_pos[c];
        let cms = &self.gen_pos[c];
        let bp = base_position as i32;
        let min_end_cm_dist = 5.0_f64;

        match bps.binary_search(&bp) {
            Ok(idx) => Ok(cms[idx]),
            Err(ins_pt) => {
                let (a_index, b_index) = interp_indices(cms, ins_pt, min_end_cm_dist);
                let a = bps[a_index] as f64;
                let b = bps[b_index] as f64;
                let fa = cms[a_index];
                let fb = cms[b_index];
                Ok(fa + (((bp as f64) - a) / (b - a)) * (fb - fa))
            }
        }
    }

    /// Inverse piecewise-linear interpolation (`PlinkGenMap.basePos`).
    pub fn base_pos(&self, chrom_idx: u16, genetic_position: f64) -> Result<i32> {
        ensure!(
            genetic_position.is_finite(),
            "genetic position must be finite: {genetic_position}"
        );
        let c = self.check_chrom(chrom_idx)?;
        let bps = &self.base_pos[c];
        let cms = &self.gen_pos[c];

        match cms.binary_search_by(|v| v.total_cmp(&genetic_position)) {
            Ok(idx) => Ok(bps[idx]),
            Err(ins_pt) => {
                let (a_index, b_index) = interp_indices(cms, ins_pt, 5.0_f64);
                let a = cms[a_index];
                let b = cms[b_index];
                let fa = bps[a_index] as f64;
                let fb = bps[b_index] as f64;
                let interp = fa + ((genetic_position - a) / (b - a)) * (fb - fa);
                ensure!(
                    interp.is_finite(),
                    "estimated base position is non-finite: {interp}"
                );
                Ok(interp.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32)
            }
        }
    }
}

#[inline]
fn interp_indices(cms: &[f64], ins_pt: usize, min_end_cm_dist: f64) -> (usize, usize) {
    let map_size_m1 = cms.len() - 1;
    if ins_pt > map_size_m1 {
        let target = cms[map_size_m1] - min_end_cm_dist;
        let a_index = match cms.binary_search_by(|v| v.total_cmp(&target)) {
            Ok(idx) => idx,
            Err(ins) => ins.saturating_sub(1),
        };
        (a_index, map_size_m1)
    } else if ins_pt == 0 {
        let target = cms[0] + min_end_cm_dist;
        let b_index = cms
            .binary_search_by(|v| v.total_cmp(&target))
            .unwrap_or_else(|e| e)
            .min(map_size_m1);
        (0, b_index)
    } else {
        (ins_pt - 1, ins_pt)
    }
}

/// Unified genetic map: either a `PlinkGenMap` or a `PositionMap` fallback (`1e-6` cM/bp).
#[derive(Debug, Clone, PartialEq)]
pub enum GeneticMap {
    Plink(PlinkGenMap),
    Position(PositionMap),
}

impl Default for GeneticMap {
    fn default() -> Self {
        Self::Position(PositionMap::default())
    }
}

impl GeneticMap {
    /// Creates a `GeneticMap` from an optional PLINK `.map` file (or `PositionMap(1e-6)`).
    pub fn from_optional_file(
        file: Option<&Path>,
        chrom_ids: &mut ChromIds,
        chrom_filter: Option<&str>,
    ) -> Result<Self> {
        match file {
            None => Ok(Self::Position(PositionMap::default())),
            Some(p) => Ok(Self::Plink(PlinkGenMap::from_file(p, chrom_ids, chrom_filter)?)),
        }
    }

    #[inline]
    pub fn gen_pos(&self, chrom_idx: u16, base_pos: u32) -> Result<f64> {
        match self {
            Self::Plink(m) => m.gen_pos(chrom_idx, base_pos),
            Self::Position(m) => Ok(m.gen_pos(chrom_idx, base_pos)),
        }
    }

    #[inline]
    pub fn base_pos(&self, chrom_idx: u16, genetic_pos: f64) -> Result<i32> {
        match self {
            Self::Plink(m) => m.base_pos(chrom_idx, genetic_pos),
            Self::Position(m) => m.base_pos(chrom_idx, genetic_pos),
        }
    }

    /// Computes genetic positions for all markers on a single chromosome, enforcing
    /// minimum inter-marker distance `min_gen_dist` (`GeneticMap.genPos(genMap, minGenDist, markers)`).
    pub fn markers_gen_pos(
        &self,
        min_gen_dist: f64,
        markers: &MarkerTable,
    ) -> Result<Vec<f64>> {
        if markers.is_empty() {
            bail!("markers cannot be empty");
        }
        if !min_gen_dist.is_finite() {
            bail!("min_gen_dist must be finite: {min_gen_dist}");
        }
        let first_chr = markers.chrom_idx(0);
        let last_chr = markers.chrom_idx(markers.len() - 1);
        if first_chr != last_chr {
            bail!("markers span multiple chromosomes ({first_chr} != {last_chr})");
        }
        let mut gen_pos = Vec::with_capacity(markers.len());
        let p0 = self.gen_pos(markers.chrom_idx(0), markers.pos(0))?;
        gen_pos.push(p0);
        let mut last_map_pos = p0;
        for m in 1..markers.len() {
            let map_pos = self.gen_pos(markers.chrom_idx(m), markers.pos(m))?;
            let dist = (map_pos - last_map_pos).max(min_gen_dist);
            let prev = *gen_pos.last().unwrap();
            gen_pos.push(prev + dist);
            last_map_pos = map_pos;
        }
        Ok(gen_pos)
    }
}

/// Strictly increasing genetic positions and inter-marker cM distances for a window
/// (`beagle5/vcf/MarkerMap.java`).
#[derive(Debug, Clone, PartialEq)]
pub struct MarkerMap {
    gen_pos: Vec<f64>,
    gen_dist: Vec<f32>,
}

impl MarkerMap {
    /// Creates a `MarkerMap` using `mean_single_base_gen_dist` as the minimum cM step.
    pub fn create(gen_map: &GeneticMap, markers: &MarkerTable) -> Result<Self> {
        let min_dist = Self::mean_single_base_gen_dist(gen_map, markers)?;
        Self::create_with_min_dist(gen_map, min_dist, markers)
    }

    /// Creates a `MarkerMap` with explicit `min_gen_dist`.
    pub fn create_with_min_dist(
        gen_map: &GeneticMap,
        min_gen_dist: f64,
        markers: &MarkerTable,
    ) -> Result<Self> {
        let gpos = gen_map.markers_gen_pos(min_gen_dist, markers)?;
        Self::from_gen_pos(gpos)
    }

    /// `MarkerMap.meanSingleBaseGenDist`:
    /// `max(|genPos(last) - genPos(first)| / |pos(last) - pos(first)|, 1e-8)`.
    pub fn mean_single_base_gen_dist(gen_map: &GeneticMap, markers: &MarkerTable) -> Result<f64> {
        if markers.len() < 2 {
            bail!("need at least 2 markers for mean_single_base_gen_dist");
        }
        let n = markers.len();
        let chr_a = markers.chrom_idx(0);
        let chr_b = markers.chrom_idx(n - 1);
        if chr_a != chr_b {
            bail!("markers span multiple chromosomes");
        }
        let pos_a = markers.pos(0);
        let pos_b = markers.pos(n - 1);
        if pos_a == pos_b {
            bail!("window has only one physical position: {pos_a}");
        }
        let ga = gen_map.gen_pos(chr_a, pos_a)?;
        let gb = gen_map.gen_pos(chr_b, pos_b)?;
        let mean_dist = (gb - ga).abs() / ((pos_b as f64 - pos_a as f64).abs());
        Ok(mean_dist.max(1e-8))
    }

    fn from_gen_pos(gen_pos: Vec<f64>) -> Result<Self> {
        let mut gen_dist = Vec::with_capacity(gen_pos.len());
        if !gen_pos.is_empty() {
            gen_dist.push(0.0f32);
            for j in 1..gen_pos.len() {
                let d = (gen_pos[j] - gen_pos[j - 1]) as f32;
                if d <= 0.0 {
                    bail!("non-positive genetic distance at index {j}: {d}");
                }
                gen_dist.push(d);
            }
        }
        Ok(Self { gen_pos, gen_dist })
    }

    /// Restricts `MarkerMap` to strictly increasing `indices`.
    pub fn restrict(&self, indices: &[usize]) -> Result<Self> {
        if indices.is_empty() {
            return Self::from_gen_pos(Vec::new());
        }
        ensure!(
            indices[0] < self.gen_pos.len(),
            "restrict index {} out of bounds (len={})",
            indices[0],
            self.gen_pos.len()
        );
        let mut gpos = Vec::with_capacity(indices.len());
        gpos.push(self.gen_pos[indices[0]]);
        for &[prev, next] in indices.array_windows::<2>() {
            if next <= prev {
                bail!("restrict indices must be strictly increasing");
            }
            ensure!(
                next < self.gen_pos.len(),
                "restrict index {} out of bounds (len={})",
                next,
                self.gen_pos.len()
            );
            gpos.push(self.gen_pos[next]);
        }
        Self::from_gen_pos(gpos)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.gen_pos.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.gen_pos.is_empty()
    }

    #[inline]
    pub fn gen_pos(&self) -> &[f64] {
        &self.gen_pos
    }

    #[inline]
    pub fn gen_dist(&self) -> &[f32] {
        &self.gen_dist
    }

    /// Probability of recombination in each interval `(m-1 -> m)`:
    /// `-expm1(-recomb_intensity * gen_dist[m])` matching `MarkerMap.pRecomb`.
    pub fn p_recomb(&self, recomb_intensity: f32) -> Result<Vec<f32>> {
        if !recomb_intensity.is_finite() || recomb_intensity <= 0.0 {
            bail!("invalid recomb_intensity: {recomb_intensity}");
        }
        let c = -(recomb_intensity as f64);
        Ok(self
            .gen_dist
            .iter()
            .map(|&d| -(c * (d as f64)).exp_m1() as f32)
            .collect())
    }
}

/// Partition of a `MarkerMap` into consecutive cM steps (`beagle5/vcf/Steps.java`).
#[derive(Debug, Clone)]
pub struct Steps {
    map: MarkerMap,
    step_ends: Vec<usize>,
}

impl Steps {
    pub fn new(map: MarkerMap, min_step: f32) -> Result<Self> {
        if !min_step.is_finite() || min_step <= 0.0 {
            bail!("invalid min_step: {min_step}");
        }
        let gpos = map.gen_pos();
        let n = gpos.len();
        let mut step_ends = Vec::with_capacity((n >> 1).max(1));
        let mut end = 0usize;
        let min_step_f64 = min_step as f64;
        while end < n {
            let min_gpos = gpos[end] + min_step_f64;
            end += 1;
            while end < n && gpos[end] < min_gpos {
                end += 1;
            }
            step_ends.push(end);
        }
        Ok(Self { map, step_ends })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.step_ends.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.step_ends.is_empty()
    }

    #[inline]
    pub fn start(&self, step: usize) -> usize {
        if step == 0 {
            0
        } else {
            self.step_ends[step - 1]
        }
    }

    #[inline]
    pub fn end(&self, step: usize) -> usize {
        self.step_ends[step]
    }

    #[inline]
    pub fn map(&self) -> &MarkerMap {
        &self.map
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn position_map_fallback() {
        let pm = PositionMap::default();
        assert!((pm.gen_pos(0, 1_000_000) - 1.0).abs() < 1e-12);
        assert_eq!(pm.base_pos(0, 2.5).unwrap(), 2_500_000);
    }

    #[test]
    fn plink_gen_map_interpolation_and_extrapolation() {
        let mut chrom_ids = ChromIds::new();
        let data = "\
22 rs1 0.0 1000000
22 rs2 5.0 6000000
22 rs3 10.0 11000000
";
        let map = PlinkGenMap::from_reader(Cursor::new(data), &mut chrom_ids, None).unwrap();
        let c = chrom_ids.get("22").unwrap();
        // Exact
        assert!((map.gen_pos(c, 6_000_000).unwrap() - 5.0).abs() < 1e-12);
        // Interior interpolation
        assert!((map.gen_pos(c, 3_500_000).unwrap() - 2.5).abs() < 1e-12);
        // Extrapolation past end (slope over last 5 cM: 5.0 -> 10.0 over 5 Mb => 1 cM/Mb)
        assert!((map.gen_pos(c, 13_000_000).unwrap() - 12.0).abs() < 1e-12);
        // Extrapolation before start
        assert!((map.gen_pos(c, 0).unwrap() - (-1.0)).abs() < 1e-12);
        // Inverse
        assert_eq!(map.base_pos(c, 7.5).unwrap(), 8_500_000);
        // Far extrapolation past chromosome end saturates to i32::MAX instead of erroring
        assert_eq!(map.base_pos(c, 5000.0).unwrap(), i32::MAX);
        assert_eq!(PositionMap::default().base_pos(0, 5000.0).unwrap(), i32::MAX);
    }

    #[test]
    fn marker_map_and_steps() {
        let gm = GeneticMap::default();
        let mut mt = MarkerTable::new();
        for i in 0..5u32 {
            mt.push(0, (i + 1) * 100_000, -1, "rs", "A", &["G"], None)
                .unwrap();
        }
        let mm = MarkerMap::create(&gm, &mt).unwrap();
        assert_eq!(mm.len(), 5);
        assert_eq!(mm.gen_dist()[0], 0.0);
        assert!((mm.gen_dist()[1] - 0.1).abs() < 1e-6);

        let precomb = mm.p_recomb(4.0).unwrap();
        let expected = -(-0.4_f64).exp_m1() as f32;
        assert!((precomb[1] - expected).abs() < 1e-7);

        let steps = Steps::new(mm, 0.15).unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(steps.start(0), 0);
        assert_eq!(steps.end(0), 2);
        assert_eq!(steps.start(1), 2);
        assert_eq!(steps.end(1), 4);
        assert_eq!(steps.start(2), 4);
        assert_eq!(steps.end(2), 5);
    }
}
