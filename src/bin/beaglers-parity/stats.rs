//! Streaming accumulators and the (class x MAF-bin) stratification grid.

use crate::genotype::{FIELDS, Tier};

pub const CLASSES: [&str; 2] = ["genotyped", "imputed"];
const MAF_EDGES: [f32; 6] = [0.0, 0.001, 0.005, 0.01, 0.05, 0.2];
pub const MAF_LABELS: [&str; 7] = [
    "[0,0.001)",
    "[0.001,0.005)",
    "[0.005,0.01)",
    "[0.01,0.05)",
    "[0.05,0.2)",
    "[0.2,0.5]",
    "unknown",
];
pub const NBINS: usize = MAF_LABELS.len();

pub fn maf_bin(maf: f32) -> usize {
    if !maf.is_finite() {
        return NBINS - 1;
    }
    MAF_EDGES.iter().rposition(|&edge| maf >= edge).unwrap_or(0)
}

pub trait Merge: Default + Clone {
    fn merge(&mut self, other: &Self);
}

/// Accumulators indexed by marker class (genotyped / imputed) and MAF bin.
#[derive(Clone)]
pub struct Grid<T: Merge> {
    cells: Vec<T>,
}

impl<T: Merge> Default for Grid<T> {
    fn default() -> Self {
        Self {
            cells: vec![T::default(); CLASSES.len() * NBINS],
        }
    }
}

impl<T: Merge> Grid<T> {
    pub fn at(&mut self, class: usize, bin: usize) -> &mut T {
        &mut self.cells[class * NBINS + bin]
    }

    /// Sum over an optional class and an optional MAF bin.
    pub fn sum(&self, class: Option<usize>, bin: Option<usize>) -> T {
        let mut out = T::default();
        for c in 0..CLASSES.len() {
            for b in 0..NBINS {
                if class.is_none_or(|x| x == c) && bin.is_none_or(|x| x == b) {
                    out.merge(&self.cells[c * NBINS + b]);
                }
            }
        }
        out
    }
}

/// Paired moments of `(x = reference value, y = test value)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Moments {
    pub n: u64,
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
    sabs: f64,
    sd2: f64,
    maxabs: f64,
}

impl Moments {
    #[inline]
    pub fn add(&mut self, x: f64, y: f64) {
        let diff = y - x;
        let abs = diff.abs();
        self.n += 1;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.syy += y * y;
        self.sxy += x * y;
        self.sabs += abs;
        self.sd2 += diff * diff;
        self.maxabs = self.maxabs.max(abs);
    }

    fn some<F: FnOnce(f64) -> f64>(&self, f: F) -> Option<f64> {
        (self.n > 0).then(|| f(self.n as f64))
    }

    pub fn mae(&self) -> Option<f64> {
        self.some(|n| self.sabs / n)
    }

    pub fn rmse(&self) -> Option<f64> {
        self.some(|n| (self.sd2 / n).sqrt())
    }

    pub fn bias(&self) -> Option<f64> {
        self.some(|n| (self.sy - self.sx) / n)
    }

    pub fn max_abs(&self) -> Option<f64> {
        self.some(|_| self.maxabs)
    }

    /// `(mean_x, mean_y, var_x, var_y, cov_xy)`
    fn cov(&self) -> Option<(f64, f64, f64, f64, f64)> {
        self.some(|_| 0.0)?;
        let n = self.n as f64;
        let (mx, my) = (self.sx / n, self.sy / n);
        Some((mx, my, self.sxx / n - mx * mx, self.syy / n - my * my, self.sxy / n - mx * my))
    }

    pub fn pearson_r(&self) -> Option<f64> {
        let (_, _, vx, vy, c) = self.cov()?;
        (vx > 1e-12 && vy > 1e-12).then(|| (c / (vx * vy).sqrt()).clamp(-1.0, 1.0))
    }

    pub fn r2(&self) -> Option<f64> {
        self.pearson_r().map(|r| (r * r).min(1.0))
    }

    /// OLS slope of y on x (< 1: test is shrunk toward the mean relative to reference).
    pub fn slope(&self) -> Option<f64> {
        let (_, _, vx, _, c) = self.cov()?;
        (vx > 1e-12).then_some(c / vx)
    }

    pub fn intercept(&self) -> Option<f64> {
        let (mx, my, vx, _, c) = self.cov()?;
        (vx > 1e-12).then_some(my - (c / vx) * mx)
    }
}

impl Merge for Moments {
    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.sx += o.sx;
        self.sy += o.sy;
        self.sxx += o.sxx;
        self.syy += o.syy;
        self.sxy += o.sxy;
        self.sabs += o.sabs;
        self.sd2 += o.sd2;
        self.maxabs = self.maxabs.max(o.maxabs);
    }
}

/// Mean and standard error of a stream of values.
#[derive(Debug, Clone, Copy, Default)]
pub struct Welford {
    pub n: u64,
    pub mean: f64,
    m2: f64,
}

impl Welford {
    pub fn add(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
    }

    /// z-score of the mean against zero.
    pub fn z(&self) -> Option<f64> {
        (self.n >= 2).then(|| {
            let se = (self.m2 / (self.n - 1) as f64 / self.n as f64).sqrt();
            if se > 1e-15 { self.mean / se } else { 0.0 }
        })
    }
}

/// Genotype-level agreement counts, confusion matrix, and dosage moments for one stratum.
#[derive(Debug, Clone, Default)]
pub struct Agreement {
    pub tiers: [u64; Tier::COUNT],
    pub both_missing: u64,
    pub nonref_compared: u64,
    pub nonref_concordant: u64,
    pub confident_het_hom: u64,
    pub confident_opp_hom: u64,
    /// Biallelic GT confusion matrix: `[ref_bucket][test_bucket]` with `0=0/0, 1=0/1, 2=1/1, 3=./.`.
    pub confusion_2al: [[u64; 4]; 4],
    pub exact_same_phase: u64,
    pub exact_phase_flip: u64,
    pub dose: Moments,
    field_abs: [f64; FIELDS.len()],
    field_max: [f32; FIELDS.len()],
    field_n: [u64; FIELDS.len()],
}

impl Agreement {
    #[inline]
    pub fn add_fields(&mut self, diffs: &[Option<f32>; 3]) {
        for (f, d) in diffs.iter().enumerate() {
            if let Some(d) = d {
                self.field_abs[f] += f64::from(*d);
                self.field_max[f] = self.field_max[f].max(*d);
                self.field_n[f] += 1;
            }
        }
    }

    /// All non-both-missing pairs (`compared + missing_mismatch`).
    pub fn total(&self) -> u64 {
        self.tiers.iter().sum()
    }

    /// Pairs called (`GT` non-missing) in both files.
    pub fn compared(&self) -> u64 {
        self.total() - self.tiers[Tier::MissingMismatch as usize]
    }

    fn rate(&self, keep: impl Fn(Tier) -> bool) -> Option<f64> {
        let c = self.compared();
        let k: u64 = Tier::ALL
            .iter()
            .filter(|&&t| t != Tier::MissingMismatch && keep(t))
            .map(|&t| self.tiers[t as usize])
            .sum();
        (c > 0).then_some(k as f64 / c as f64)
    }

    pub fn gt_concordance(&self) -> Option<f64> {
        self.rate(Tier::same_gt)
    }

    pub fn nonref_concordance(&self) -> Option<f64> {
        (self.nonref_compared > 0).then_some(self.nonref_concordant as f64 / self.nonref_compared as f64)
    }

    pub fn float_equivalent(&self) -> Option<f64> {
        self.rate(Tier::float_equivalent)
    }

    pub fn field_mean_abs(&self, f: usize) -> Option<f64> {
        (self.field_n[f] > 0).then(|| self.field_abs[f] / self.field_n[f] as f64)
    }

    pub fn field_max_abs(&self, f: usize) -> Option<f32> {
        (self.field_n[f] > 0).then(|| self.field_max[f])
    }

    pub fn has_field(&self, f: usize) -> bool {
        self.field_n[f] > 0
    }
}

impl Merge for Agreement {
    fn merge(&mut self, o: &Self) {
        for (a, b) in self.tiers.iter_mut().zip(o.tiers) {
            *a += b;
        }
        self.both_missing += o.both_missing;
        self.nonref_compared += o.nonref_compared;
        self.nonref_concordant += o.nonref_concordant;
        self.confident_het_hom += o.confident_het_hom;
        self.confident_opp_hom += o.confident_opp_hom;
        for (r_dst, r_src) in self.confusion_2al.iter_mut().zip(o.confusion_2al) {
            for (d, s) in r_dst.iter_mut().zip(r_src) {
                *d += s;
            }
        }
        self.exact_same_phase += o.exact_same_phase;
        self.exact_phase_flip += o.exact_phase_flip;
        self.dose.merge(&o.dose);
        for f in 0..FIELDS.len() {
            self.field_abs[f] += o.field_abs[f];
            self.field_max[f] = self.field_max[f].max(o.field_max[f]);
            self.field_n[f] += o.field_n[f];
        }
    }
}

/// Accuracy against truth for one stratum.
#[derive(Debug, Clone, Copy, Default)]
pub struct Accuracy {
    pub n: u64,
    pub concordant: u64,
    pub nonref_n: u64,
    pub nonref_concordant: u64,
    pub dose: Moments,
}

impl Accuracy {
    pub fn concordance(&self) -> Option<f64> {
        (self.n > 0).then_some(self.concordant as f64 / self.n as f64)
    }

    pub fn nonref_concordance(&self) -> Option<f64> {
        (self.nonref_n > 0).then_some(self.nonref_concordant as f64 / self.nonref_n as f64)
    }
}

impl Merge for Accuracy {
    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.concordant += o.concordant;
        self.nonref_n += o.nonref_n;
        self.nonref_concordant += o.nonref_concordant;
        self.dose.merge(&o.dose);
    }
}

/// Switch-rate accumulator over per-sample heterozygote orientation codes
/// (-1 = not informative, 0 = same orientation, 1 = flipped), fed marker by marker.
#[derive(Debug, Default)]
pub struct Phase {
    pub switches: u64,
    pub opportunities: u64,
    last: Vec<i8>,
}

impl Phase {
    pub fn absorb(&mut self, codes: &[i8], mut on_switch: impl FnMut(usize)) {
        if codes.is_empty() {
            return;
        }
        if self.last.len() < codes.len() {
            self.last.resize(codes.len(), -1);
        }
        for (j, (prev, &c)) in self.last.iter_mut().zip(codes).enumerate() {
            if c < 0 {
                continue;
            }
            if *prev >= 0 {
                self.opportunities += 1;
                if *prev != c {
                    self.switches += 1;
                    on_switch(j);
                }
            }
            *prev = c;
        }
    }

    pub fn rate(&self) -> Option<f64> {
        (self.opportunities > 0).then_some(self.switches as f64 / self.opportunities as f64)
    }
}
