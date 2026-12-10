//! Per-sample genotype cells (`GT`, `DS`, `GP`, `AP1`/`AP2`), fast float parsing,
//! and the 8-tier difference classification of a pair of cells.

use memchr::memchr;

use crate::record::Format;

/// Up to 4 alleles' worth of GP values; larger multiallelic cells are treated as absent.
const MAX_VALUES: usize = 10;
const EPS: f64 = 1e-6;

/// Fast decimal parser for short non-negative VCF floats (`"0"`, `"1"`, `"0.01"`, `"0.1750"`),
/// falling back to `lexical_core` for anything else.
#[inline]
pub fn parse_fast_f32(bytes: &[u8]) -> Option<f32> {
    if bytes.is_empty() || bytes == b"." {
        return None;
    }
    let n = bytes.len();
    if n <= 7 && bytes[0].is_ascii_digit() {
        let mut i = 0usize;
        let mut int_part = 0u32;
        while i < n && bytes[i].is_ascii_digit() {
            int_part = int_part * 10 + u32::from(bytes[i] - b'0');
            i += 1;
        }
        if i == n {
            return Some(int_part as f32);
        }
        if bytes[i] == b'.' && i + 1 < n {
            i += 1;
            let mut frac = 0u32;
            let mut scale = 1.0f64;
            let mut ok = true;
            while i < n {
                let b = bytes[i];
                if !b.is_ascii_digit() {
                    ok = false;
                    break;
                }
                frac = frac * 10 + u32::from(b - b'0');
                scale *= 10.0;
                i += 1;
            }
            if ok {
                return Some((f64::from(int_part) + f64::from(frac) / scale) as f32);
            }
        }
    }
    lexical_core::parse::<f32>(bytes).ok().filter(|v| v.is_finite())
}

/// Agreement tier of one called `(marker, sample)` genotype pair (or missing mismatch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Exact,
    UlpRounding,
    SmallPosterior,
    LargePosterior,
    BoundaryTie,
    UncertainFlip,
    ConfidentFlip,
    MissingMismatch,
}

impl Tier {
    pub const COUNT: usize = 8;
    pub const ALL: [Tier; Tier::COUNT] = [
        Tier::Exact,
        Tier::UlpRounding,
        Tier::SmallPosterior,
        Tier::LargePosterior,
        Tier::BoundaryTie,
        Tier::UncertainFlip,
        Tier::ConfidentFlip,
        Tier::MissingMismatch,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Tier::Exact => "exact",
            Tier::UlpRounding => "ulp_rounding",
            Tier::SmallPosterior => "small_posterior",
            Tier::LargePosterior => "large_posterior",
            Tier::BoundaryTie => "boundary_tie",
            Tier::UncertainFlip => "uncertain_flip",
            Tier::ConfidentFlip => "confident_flip",
            Tier::MissingMismatch => "missing_mismatch",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Tier::Exact => "same GT, all numeric fields identical",
            Tier::UlpRounding => "same GT, numeric delta <= 1 printed ULP quantum",
            Tier::SmallPosterior => "same GT, numeric delta <= small_tol",
            Tier::LargePosterior => "same GT, numeric delta > small_tol",
            Tier::BoundaryTie => "GT differs, both posteriors within tie_tol of boundary",
            Tier::UncertainFlip => "GT differs, neither side confident (< confident_gp)",
            Tier::ConfidentFlip => "GT differs, at least one side confident (>= confident_gp)",
            Tier::MissingMismatch => "called in one file, missing (./.) in the other",
        }
    }

    /// Same unphased genotype call (only meaningful when not `MissingMismatch`).
    pub fn same_gt(self) -> bool {
        matches!(
            self,
            Tier::Exact | Tier::UlpRounding | Tier::SmallPosterior | Tier::LargePosterior
        )
    }

    /// Identical up to output rounding.
    pub fn float_equivalent(self) -> bool {
        matches!(self, Tier::Exact | Tier::UlpRounding)
    }
}

/// Numeric FORMAT fields compared between files.
pub const FIELDS: [&str; 3] = ["DS", "GP", "AP"];

/// Thresholds that drive classification.
#[derive(Debug, Clone, Copy)]
pub struct Tolerances {
    pub quantum: f64,
    pub af_quantum: f64,
    pub small: f64,
    pub tie: f64,
    pub confident_gp: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gt {
    pub a1: u16,
    pub a2: u16,
    pub phased: bool,
}

impl Gt {
    #[inline]
    fn parse(tok: &[u8]) -> Option<Self> {
        match tok.iter().position(|&b| b == b'|' || b == b'/') {
            Some(i) => Some(Self {
                a1: parse_allele(&tok[..i])?,
                a2: parse_allele(&tok[i + 1..])?,
                phased: tok[i] == b'|',
            }),
            None => parse_allele(tok).map(|a| Self {
                a1: a,
                a2: a,
                phased: false,
            }),
        }
    }

    #[inline]
    pub fn same_unphased(self, o: Gt) -> bool {
        (self.a1 == o.a1 && self.a2 == o.a2) || (self.a1 == o.a2 && self.a2 == o.a1)
    }

    #[inline]
    pub fn shares_allele(self, o: Gt) -> bool {
        self.a1 == o.a1 || self.a1 == o.a2 || self.a2 == o.a1 || self.a2 == o.a2
    }

    #[inline]
    pub fn is_het(self) -> bool {
        self.a1 != self.a2
    }

    #[inline]
    pub fn has_alt(self) -> bool {
        self.a1 > 0 || self.a2 > 0
    }

    #[inline]
    pub fn alt_count(self) -> f32 {
        f32::from(u8::from(self.a1 > 0) + u8::from(self.a2 > 0))
    }

    /// VCF genotype index (`GP` order) of the unordered genotype.
    #[inline]
    pub fn index(self) -> usize {
        let (j, k) = (self.a1.min(self.a2) as usize, self.a1.max(self.a2) as usize);
        k * (k + 1) / 2 + j
    }

    /// Biallelic confusion-matrix bucket (`0=0/0, 1=0/1, 2=1/1`, `None` if multiallelic allele > 1).
    #[inline]
    pub fn biallelic_bucket(self) -> Option<usize> {
        (self.a1 <= 1 && self.a2 <= 1).then(|| usize::from(self.a1 + self.a2))
    }
}

#[inline]
fn parse_allele(tok: &[u8]) -> Option<u16> {
    if tok.is_empty() || tok == b"." {
        return None;
    }
    tok.iter().try_fold(0u16, |v, &c| {
        c.is_ascii_digit().then_some(())?;
        v.checked_mul(10)?.checked_add(u16::from(c - b'0'))
    })
}

/// A fixed-capacity list of floats (empty = field absent or unparsable).
#[derive(Clone, Copy, Default)]
pub struct Vals {
    n: u8,
    v: [f32; MAX_VALUES],
}

impl Vals {
    #[inline]
    fn parse(tok: &[u8]) -> Self {
        let mut out = Self::default();
        if tok.is_empty() || tok == b"." {
            return out;
        }
        for x in tok.split(|&b| b == b',') {
            if out.n as usize == MAX_VALUES {
                return Self::default();
            }
            match parse_fast_f32(x) {
                Some(v) => out.v[out.n as usize] = v,
                None => return Self::default(),
            }
            out.n += 1;
        }
        out
    }

    #[inline]
    pub fn get(&self) -> &[f32] {
        &self.v[..self.n as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n as usize
    }

    #[inline]
    pub fn is_present(&self) -> bool {
        self.n > 0
    }

    #[inline]
    pub fn sum(&self) -> f32 {
        self.get().iter().sum()
    }

    #[inline]
    pub fn max(&self) -> f32 {
        self.get().iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }

    #[inline]
    fn max_abs_diff(&self, o: &Vals) -> Option<f32> {
        (self.n > 0 && self.n == o.n)
            .then(|| self.get().iter().zip(o.get()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max))
    }
}

/// Parsed FORMAT values for one sample.
#[derive(Clone, Copy, Default)]
pub struct Cell {
    pub gt: Option<Gt>,
    pub ds: Vals,
    pub gp: Vals,
    pub ap1: Vals,
    pub ap2: Vals,
}

impl Cell {
    #[inline]
    pub fn parse(cell: &[u8], f: &Format) -> Self {
        let mut c = Self::default();
        if f.last < 0 {
            return c;
        }
        let mut start = 0usize;
        let mut idx: i8 = 0;
        loop {
            let end = memchr(b':', &cell[start..]).map_or(cell.len(), |p| start + p);
            let tok = &cell[start..end];
            if idx == f.gt {
                c.gt = Gt::parse(tok);
            } else if idx == f.ds {
                c.ds = Vals::parse(tok);
            } else if idx == f.gp {
                c.gp = Vals::parse(tok);
            } else if idx == f.ap1 {
                c.ap1 = Vals::parse(tok);
            } else if idx == f.ap2 {
                c.ap2 = Vals::parse(tok);
            }
            if end >= cell.len() || idx >= f.last {
                return c;
            }
            start = end + 1;
            idx += 1;
        }
    }

    /// Total ALT dosage: `DS`, else biallelic `GP`, else `AP1+AP2`, else hard `GT`.
    #[inline]
    pub fn dosage(&self) -> Option<f32> {
        if self.ds.is_present() {
            Some(self.ds.sum())
        } else if self.gp.n == 3 {
            Some(self.gp.v[1] + 2.0 * self.gp.v[2])
        } else if self.ap1.is_present() && self.ap1.n == self.ap2.n {
            Some(self.ap1.sum() + self.ap2.sum())
        } else {
            self.gt.map(Gt::alt_count)
        }
    }

    /// Genotype posteriors: `GP`, else derived from biallelic `AP1`/`AP2` (as Beagle 5 does).
    #[inline]
    pub fn posteriors(&self) -> Option<Vals> {
        if self.gp.is_present() {
            return Some(self.gp);
        }
        if self.ap1.n != 1 || self.ap2.n != 1 {
            return None;
        }
        let (a1, a2) = (self.ap1.v[0], self.ap2.v[0]);
        let mut p = Vals {
            n: 3,
            ..Default::default()
        };
        p.v[0] = (1.0 - a1) * (1.0 - a2);
        p.v[1] = a1 * (1.0 - a2) + a2 * (1.0 - a1);
        p.v[2] = a1 * a2;
        Some(p)
    }

    /// True when the cell's `GT` is not (within `slack`) the most probable genotype.
    #[inline]
    pub fn gt_not_argmax(&self, slack: f32) -> Option<bool> {
        let (gt, p) = (self.gt?, self.posteriors()?);
        let i = gt.index();
        let max = p.max();
        Some(i < p.len() && p.v[i] + slack < max)
    }

    #[inline]
    pub fn gp_sum_err(&self, tol: f32) -> Option<bool> {
        self.gp.is_present().then(|| (self.gp.sum() - 1.0).abs() > tol)
    }

    #[inline]
    pub fn ds_vs_ap_err(&self, tol: f32) -> Option<bool> {
        (self.ds.is_present() && self.ap1.is_present() && self.ap1.n == self.ap2.n && self.ds.n == self.ap1.n)
            .then(|| (self.ds.sum() - (self.ap1.sum() + self.ap2.sum())).abs() > tol)
    }

    #[inline]
    pub fn ds_vs_gp_err(&self, tol: f32) -> Option<bool> {
        (self.ds.n == 1 && self.gp.n == 3)
            .then(|| (self.ds.v[0] - (self.gp.v[1] + 2.0 * self.gp.v[2])).abs() > tol)
    }

    /// Per-field max |delta| (`DS`, `GP`, phase-invariant `AP`).
    #[inline]
    pub fn field_diffs(&self, o: &Cell) -> [Option<f32>; 3] {
        let ap = || {
            let straight = self.ap1.max_abs_diff(&o.ap1)?.max(self.ap2.max_abs_diff(&o.ap2)?);
            let swapped = self.ap1.max_abs_diff(&o.ap2)?.max(self.ap2.max_abs_diff(&o.ap1)?);
            Some(straight.min(swapped))
        };
        [self.ds.max_abs_diff(&o.ds), self.gp.max_abs_diff(&o.gp), ap()]
    }

    /// Fields present (zero diff) when both cells are byte-identical.
    #[inline]
    pub fn present_fields(&self) -> [Option<f32>; 3] {
        let z = |p: bool| p.then_some(0.0f32);
        [
            z(self.ds.is_present()),
            z(self.gp.is_present()),
            z(self.ap1.is_present() && self.ap2.is_present()),
        ]
    }
}

pub enum CellOutcome {
    BothMissing,
    Classified {
        tier: Tier,
        maxd: f32,
        diffs: [Option<f32>; 3],
    },
}

/// Classifies a pair of cells into one of the 8 genotype difference tiers (or `BothMissing`).
#[inline]
pub fn classify(a: &Cell, b: &Cell, tol: &Tolerances) -> CellOutcome {
    let (ga, gb) = match (a.gt, b.gt) {
        (Some(x), Some(y)) => (x, y),
        (None, None) => return CellOutcome::BothMissing,
        _ => {
            return CellOutcome::Classified {
                tier: Tier::MissingMismatch,
                maxd: 0.0,
                diffs: [None; 3],
            };
        }
    };
    let fd = a.field_diffs(b);
    let maxd = fd.iter().flatten().copied().fold(0.0f32, f32::max);
    if ga.same_unphased(gb) {
        let m = f64::from(maxd);
        let tier = if m <= EPS {
            Tier::Exact
        } else {
            let gp_ok = fd[1].is_none_or(|d| f64::from(d) <= tol.quantum + EPS);
            let ap_ok = fd[2].is_none_or(|d| f64::from(d) <= tol.quantum + EPS);
            let ds_lim = if (fd[1].is_some() || fd[2].is_some()) && gp_ok && ap_ok {
                2.0 * tol.quantum + EPS
            } else {
                tol.quantum + EPS
            };
            let ds_ok = fd[0].is_none_or(|d| f64::from(d) <= ds_lim);
            if gp_ok && ap_ok && ds_ok {
                Tier::UlpRounding
            } else if m <= tol.small + EPS {
                Tier::SmallPosterior
            } else {
                Tier::LargePosterior
            }
        };
        return CellOutcome::Classified {
            tier,
            maxd,
            diffs: fd,
        };
    }

    let t = (tol.tie + EPS) as f32;
    let conf = tol.confident_gp as f32;
    let (ia, ib) = (ga.index(), gb.index());
    let (pa, pb) = (a.posteriors(), b.posteriors());
    let tier = match (pa, pb) {
        (Some(pa), Some(pb)) if ia.max(ib) < pa.len().min(pb.len()) => {
            if pa.v[ia] - pa.v[ib] <= t && pb.v[ib] - pb.v[ia] <= t {
                Tier::BoundaryTie
            } else if pa.max() < conf && pb.max() < conf {
                Tier::UncertainFlip
            } else {
                Tier::ConfidentFlip
            }
        }
        _ if a.ds.is_present() && b.ds.is_present() => {
            let (da, db) = (a.ds.sum(), b.ds.sum());
            let adjacent = (ga.alt_count() - gb.alt_count()).abs() == 1.0;
            let boundary = 0.5 * (ga.alt_count() + gb.alt_count());
            if adjacent && (da - boundary).abs() <= t && (db - boundary).abs() <= t {
                Tier::BoundaryTie
            } else if (da - db).abs() < 0.80 {
                Tier::UncertainFlip
            } else {
                Tier::ConfidentFlip
            }
        }
        _ => Tier::ConfidentFlip,
    };
    CellOutcome::Classified {
        tier,
        maxd,
        diffs: fd,
    }
}
