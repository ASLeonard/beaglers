//! Accuracy of a run against truth genotypes: concordance, aggregate dosage r², switch error,
//! and INFO/DR2 calibration bins.

use anyhow::Result;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::path::Path;

use crate::genotype::Cell;
use crate::join::{Samples, join};
use crate::record::{Format, Record, cell_ranges};
use crate::stats::{Accuracy, Grid, Merge, Moments, Phase, maf_bin};

pub const CAL_LABELS: [&str; 5] = ["[0.0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Ref,
    Test,
    /// Every marker the test emits (not restricted to markers shared with the reference).
    TestAll,
}

impl Role {
    pub fn label(self) -> &'static str {
        match self {
            Role::Ref => "reference",
            Role::Test => "beaglers",
            Role::TestAll => "beaglers-all",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CalibrationBin {
    pub markers: u64,
    pub dr2_sum: f64,
    pub marker_r2_sum: f64,
    pub marker_r2_n: u64,
    pub dose: Moments,
}

impl CalibrationBin {
    pub fn mean_dr2(&self) -> Option<f64> {
        (self.markers > 0).then_some(self.dr2_sum / self.markers as f64)
    }

    pub fn mean_marker_r2(&self) -> Option<f64> {
        (self.marker_r2_n > 0).then_some(self.marker_r2_sum / self.marker_r2_n as f64)
    }
}

pub struct TruthRun {
    pub role: Role,
    pub grid: Grid<Accuracy>,
    pub phase: Phase,
    pub markers: u64,
    pub calibration: [CalibrationBin; 5],
}

struct MarkerAccuracy {
    class: usize,
    bin: usize,
    dr2: Option<f32>,
    acc: Accuracy,
    phase_codes: Vec<i8>,
}

#[derive(Default)]
struct Scratch {
    ranges_pred: Vec<(u32, u32)>,
    ranges_truth: Vec<(u32, u32)>,
}

fn analyze(lp: &[u8], lt: &[u8], samples: &Samples, s: &mut Scratch) -> Option<MarkerAccuracy> {
    let (rp, rt) = (Record::parse(lp)?, Record::parse(lt)?);
    let (fp, ft) = (Format::parse(rp.format), Format::parse(rt.format));
    cell_ranges(lp, rp.samples_at, &mut s.ranges_pred);
    cell_ranges(lt, rt.samples_at, &mut s.ranges_truth);

    let n = samples.pairs.len();
    let mut alt = 0.0f32;
    let mut called = 0.0f32;
    let mut acc = Accuracy::default();
    let mut phase_codes = Vec::new();

    for (j, &(ip, it)) in samples.pairs.iter().enumerate() {
        let (Some(&(p0, p1)), Some(&(t0, t1))) =
            (s.ranges_pred.get(ip as usize), s.ranges_truth.get(it as usize))
        else {
            continue;
        };
        let cp = Cell::parse(&lp[p0 as usize..p1 as usize], &fp);
        let ct = Cell::parse(&lt[t0 as usize..t1 as usize], &ft);
        let Some(gt) = ct.gt else { continue };
        alt += gt.alt_count();
        called += 2.0;

        let Some(gp) = cp.gt else { continue };
        let same = gp.same_unphased(gt);
        acc.n += 1;
        acc.concordant += u64::from(same);
        if gp.has_alt() || gt.has_alt() {
            acc.nonref_n += 1;
            acc.nonref_concordant += u64::from(same);
        }
        if let Some(d) = cp.dosage() {
            acc.dose.add(f64::from(gt.alt_count()), f64::from(d));
        }
        if gp.phased && gt.phased && gt.is_het() && same {
            if phase_codes.is_empty() {
                phase_codes = vec![-1i8; n];
            }
            phase_codes[j] = i8::from(gp.a1 != gt.a1);
        }
    }

    let maf = if called > 0.0 {
        (alt / called).min(1.0 - alt / called)
    } else {
        f32::NAN
    };
    Some(MarkerAccuracy {
        class: usize::from(rp.is_imputed()),
        bin: maf_bin(maf),
        dr2: rp.info_first("DR2").filter(|v| v.is_finite()),
        acc,
        phase_codes,
    })
}

/// Scores `pred` against `truth`, optionally restricted to a set of marker key hashes.
pub fn run_truth(
    role: Role,
    pred: &Path,
    truth: &Path,
    batch: usize,
    restrict: Option<&FxHashSet<u64>>,
) -> Result<TruthRun> {
    let mut grid = Grid::<Accuracy>::default();
    let mut phase = Phase::default();
    let mut calibration = [CalibrationBin::default(); 5];
    let joined = join(pred, truth, batch, restrict, None, |samples, pairs| {
        let results: Vec<Option<MarkerAccuracy>> = pairs
            .par_iter()
            .map_init(Scratch::default, |s, (lp, lt)| analyze(lp.bytes(), lt.bytes(), samples, s))
            .collect();
        for m in results.into_iter().flatten() {
            grid.at(m.class, m.bin).merge(&m.acc);
            phase.absorb(&m.phase_codes, |_| {});
            if let Some(dr2) = m.dr2 {
                let d = f64::from(dr2).clamp(0.0, 1.0);
                let idx = ((d * 5.0).floor() as usize).min(4);
                let cb = &mut calibration[idx];
                cb.markers += 1;
                cb.dr2_sum += d;
                cb.dose.merge(&m.acc.dose);
                if let Some(r2) = m.acc.dose.r2() {
                    cb.marker_r2_sum += r2;
                    cb.marker_r2_n += 1;
                }
            }
        }
        Ok(())
    })?;
    Ok(TruthRun {
        role,
        grid,
        phase,
        markers: joined.stats.matched,
        calibration,
    })
}
