//! Reference-vs-test parity analysis: single-pass genotype classification, per-sample
//! breakdown, FORMAT/INFO numerical precision audit, 9-category marker attribution,
//! and spatial segment clustering.

use anyhow::Result;
use memchr::memchr;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::genotype::{Cell, CellOutcome, Tier, Tolerances, classify};
use crate::join::{Joined, Samples, join};
use crate::record::{Format, Record, cell_ranges};
use crate::stats::{Agreement, CLASSES, Grid, Merge, Moments, Phase, Welford, maf_bin};

pub const INFO_KEYS: [&str; 3] = ["DR2", "AR2", "AF"];
const EXAMPLES_PER_MARKER: usize = 2;
const DR2_OUTLIER: f32 = 0.2;
const CLUSTER_MAX_BP: u64 = 250_000;
const CLUSTER_MAX_GAP_MARKERS: u64 = 5;

/// Thresholds for flagging and attributing individual markers.
#[derive(Debug, Clone, Copy)]
pub struct MarkerFlags {
    pub bias_tol: f64,
    pub t: f64,
    pub disc_tol: f64,
    pub min_n: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub tol: Tolerances,
    pub flags: MarkerFlags,
    /// Size of the top-N listings (0 disables example capture).
    pub top: usize,
}

/// Keeps the `k` highest-scoring items.
pub struct TopK<T> {
    k: usize,
    items: Vec<(f64, T)>,
}

impl<T> TopK<T> {
    fn new(k: usize) -> Self {
        Self { k, items: Vec::new() }
    }

    fn push(&mut self, score: f64, item: T) {
        if self.k == 0 {
            return;
        }
        self.items.push((score, item));
        if self.items.len() > 4 * self.k.max(16) {
            self.shrink();
        }
    }

    fn shrink(&mut self) {
        self.items.sort_by(|a, b| b.0.total_cmp(&a.0));
        self.items.truncate(self.k);
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.items.iter().map(|(_, t)| t)
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Primary cause assigned to each matched marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerCategory {
    ImpFlagMismatch,
    Exact,
    FloatRoundingOnly,
    InfoF32Precision,
    InfoDr2Formula,
    RareVariantNoise,
    SystematicDosageBias,
    ConfidentDiscordance,
    PosteriorMonteCarloJitter,
}

impl MarkerCategory {
    pub const COUNT: usize = 9;
    pub const ALL: [MarkerCategory; MarkerCategory::COUNT] = [
        MarkerCategory::Exact,
        MarkerCategory::FloatRoundingOnly,
        MarkerCategory::InfoF32Precision,
        MarkerCategory::InfoDr2Formula,
        MarkerCategory::ImpFlagMismatch,
        MarkerCategory::RareVariantNoise,
        MarkerCategory::SystematicDosageBias,
        MarkerCategory::ConfidentDiscordance,
        MarkerCategory::PosteriorMonteCarloJitter,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MarkerCategory::ImpFlagMismatch => "imp_flag_mismatch",
            MarkerCategory::Exact => "exact",
            MarkerCategory::FloatRoundingOnly => "float_rounding_only",
            MarkerCategory::InfoF32Precision => "info_f32_precision",
            MarkerCategory::InfoDr2Formula => "info_dr2_formula",
            MarkerCategory::RareVariantNoise => "rare_variant_noise",
            MarkerCategory::SystematicDosageBias => "systematic_dosage_bias",
            MarkerCategory::ConfidentDiscordance => "confident_discordance",
            MarkerCategory::PosteriorMonteCarloJitter => "posterior_mc_jitter",
        }
    }

    pub fn interpretation(self) -> &'static str {
        match self {
            MarkerCategory::Exact => "bit-identical GT, DS/GP/AP, and INFO/DR2, AF",
            MarkerCategory::FloatRoundingOnly => "differs only by printed ULP rounding or boundary ties",
            MarkerCategory::InfoF32Precision => "exact/ULP genotypes, INFO DR2/AF differs via f32 vs f64 accumulation",
            MarkerCategory::InfoDr2Formula => "close dosages, DR2 differs by estimator (R2Estimator vs hard/ImpLS)",
            MarkerCategory::ImpFlagMismatch => "genotyped in one file but IMP in the other (dropped/reconciled site)",
            MarkerCategory::RareVariantNoise => "MAF < 0.005 or <= 5 ALT copies (singleton sampling variance)",
            MarkerCategory::SystematicDosageBias => "|mean dDS| >= bias_tol and |t| >= marker_t",
            MarkerCategory::ConfidentDiscordance => "confident GT flips above disc_tol",
            MarkerCategory::PosteriorMonteCarloJitter => "minor/moderate zero-mean posterior or uncertain-GT jitter",
        }
    }

    pub fn is_divergent(self) -> bool {
        matches!(
            self,
            MarkerCategory::SystematicDosageBias | MarkerCategory::ConfidentDiscordance
        )
    }
}

/// Per-marker summary; one row of `--markers-tsv`.
#[derive(Clone)]
pub struct MarkerSummary {
    pub chrom: String,
    pub pos: u64,
    pub refa: String,
    pub alt: String,
    pub class: usize,
    pub multiallelic: bool,
    pub maf: f32,
    pub n: u64,
    pub mean_d: f64,
    pub t: f64,
    pub mae: f64,
    pub float_eq_rate: f64,
    pub tie_rate: f64,
    pub disc_rate: f64,
    pub info: [Option<(f32, f32)>; 3],
    pub category: MarkerCategory,
}

impl MarkerSummary {
    pub fn label(&self) -> String {
        format!("{}:{} {}>{}", self.chrom, self.pos, self.refa, self.alt)
    }
}

/// A large genotype-level difference, kept verbatim for inspection.
pub struct Example {
    pub marker: String,
    pub sample: String,
    pub tier: Tier,
    pub ref_cell: String,
    pub test_cell: String,
}

/// Compact 24-byte per-sample accumulator merged across rayon workers.
#[derive(Debug, Clone, Copy, Default)]
pub struct SampleAcc {
    pub compared: u32,
    pub discordant_gt: u32,
    pub confident_flip: u32,
    pub switches: u32,
    pub dose_diff_sum: f32,
    pub dose_abs_sum: f32,
}

impl SampleAcc {
    #[inline]
    fn merge(&mut self, o: &Self) {
        self.compared += o.compared;
        self.discordant_gt += o.discordant_gt;
        self.confident_flip += o.confident_flip;
        self.switches += o.switches;
        self.dose_diff_sum += o.dose_diff_sum;
        self.dose_abs_sum += o.dose_abs_sum;
    }

    pub fn discordance_rate(&self) -> f64 {
        if self.compared > 0 {
            f64::from(self.discordant_gt) / f64::from(self.compared)
        } else {
            0.0
        }
    }

    pub fn mae(&self) -> f64 {
        if self.compared > 0 {
            f64::from(self.dose_abs_sum) / f64::from(self.compared)
        } else {
            0.0
        }
    }

    pub fn bias(&self) -> f64 {
        if self.compared > 0 {
            f64::from(self.dose_diff_sum) / f64::from(self.compared)
        } else {
            0.0
        }
    }
}

/// Per-file FORMAT internal consistency counts.
#[derive(Debug, Clone, Copy, Default)]
pub struct FormatAudit {
    pub gt_not_argmax: u64,
    pub gt_argmax_n: u64,
    pub gp_sum_err: u64,
    pub gp_sum_n: u64,
    pub ds_vs_ap_err: u64,
    pub ds_vs_ap_n: u64,
    pub ds_vs_gp_err: u64,
    pub ds_vs_gp_n: u64,
}

impl Merge for FormatAudit {
    fn merge(&mut self, o: &Self) {
        self.gt_not_argmax += o.gt_not_argmax;
        self.gt_argmax_n += o.gt_argmax_n;
        self.gp_sum_err += o.gp_sum_err;
        self.gp_sum_n += o.gp_sum_n;
        self.ds_vs_ap_err += o.ds_vs_ap_err;
        self.ds_vs_ap_n += o.ds_vs_ap_n;
        self.ds_vs_gp_err += o.ds_vs_gp_err;
        self.ds_vs_gp_n += o.ds_vs_gp_n;
    }
}

/// Aggregate INFO `DR2`/`AF` precision & estimator comparison counts.
#[derive(Debug, Clone, Copy, Default)]
pub struct InfoAudit {
    pub dr2_diff_markers: u64,
    pub af_diff_markers: u64,
    pub f32_ap_proven: u64,
    pub f32_high_ulp: u64,
    pub estimator_regime: u64,
}

/// A contiguous run of divergent markers on a chromosome.
#[derive(Clone)]
pub struct ClusterSeg {
    pub chrom: String,
    pub start_pos: u64,
    pub end_pos: u64,
    pub n_divergent: u64,
    pub span_markers: u64,
    pub max_mae: f64,
    pub sum_abs_bias: f64,
}

#[derive(Default)]
struct ActiveCluster {
    open: bool,
    chrom: String,
    start_pos: u64,
    end_pos: u64,
    start_idx: u64,
    last_idx: u64,
    n_divergent: u64,
    max_mae: f64,
    sum_abs_bias: f64,
}

/// Signed ALT-dosage differences `(test - ref)` for one marker.
#[derive(Default)]
struct DoseDiff {
    n: u64,
    sum: f64,
    sum2: f64,
    sum_abs: f64,
}

impl DoseDiff {
    #[inline]
    fn add(&mut self, d: f64) {
        self.n += 1;
        self.sum += d;
        self.sum2 += d * d;
        self.sum_abs += d.abs();
    }

    fn mean(&self) -> f64 {
        if self.n > 0 { self.sum / self.n as f64 } else { 0.0 }
    }

    fn t(&self) -> f64 {
        if self.n < 2 {
            return 0.0;
        }
        let n = self.n as f64;
        let mean = self.sum / n;
        let se = ((self.sum2 / n - mean * mean) * n / (n - 1.0)).max(0.0).sqrt() / n.sqrt();
        if se > 1e-12 {
            mean / se
        } else if mean.abs() < 1e-12 {
            0.0
        } else {
            f64::INFINITY.copysign(mean)
        }
    }
}

/// Per-file per-marker accumulators for `f32` vs `f64` `DR2`/`AF` audit (ALT allele 1).
#[derive(Default)]
struct SideSums {
    n_called: u64,
    ap_n: u64,
    ap_sum_f64: f64,
    ap_sum2_f64: f64,
    ap_sum_f32: f32,
    ap_sum2_f32: f32,
    gp_n: u64,
    gp_sum_d_f64: f64,
    gp_sum_d2_f64: f64,
    gp_sum_eg2_f64: f64,
    ds_n: u64,
    ds_sum_f64: f64,
    ds_sum_f32: f32,
}

impl SideSums {
    #[inline]
    fn add(&mut self, c: &Cell) {
        if c.gt.is_some() {
            self.n_called += 1;
        }
        if c.ap1.is_present() && c.ap2.is_present() {
            let p1 = c.ap1.get()[0];
            let p2 = c.ap2.get()[0];
            self.ap_n += 2;
            self.ap_sum_f64 += f64::from(p1) + f64::from(p2);
            self.ap_sum2_f64 += f64::from(p1) * f64::from(p1) + f64::from(p2) * f64::from(p2);
            self.ap_sum_f32 += p1;
            self.ap_sum_f32 += p2;
            self.ap_sum2_f32 += p1 * p1;
            self.ap_sum2_f32 += p2 * p2;
        }
        if c.gp.len() == 3 {
            let g = c.gp.get();
            let p01 = f64::from(g[1]);
            let p11 = f64::from(g[2]);
            let d = p01 + 2.0 * p11;
            let eg2 = p01 + 4.0 * p11;
            self.gp_n += 1;
            self.gp_sum_d_f64 += d;
            self.gp_sum_d2_f64 += d * d;
            self.gp_sum_eg2_f64 += eg2;
        }
        if c.ds.is_present() {
            let d = c.ds.get()[0];
            self.ds_n += 1;
            self.ds_sum_f64 += f64::from(d);
            self.ds_sum_f32 += d;
        }
    }

    fn dr2_b5_f64(&self) -> Option<f64> {
        if self.ap_n == 0 {
            return None;
        }
        if self.ap_sum_f64 <= 0.0 {
            return Some(0.0);
        }
        let nh = self.ap_n as f64;
        let mean_term = (self.ap_sum_f64 * self.ap_sum_f64) / nh;
        let num = self.ap_sum2_f64 - mean_term;
        let den = self.ap_sum_f64 - mean_term;
        Some(if num <= 0.0 || den <= 0.0 { 0.0 } else { (num / den).min(1.0) })
    }

    fn dr2_b5_f32(&self) -> Option<f64> {
        if self.ap_n == 0 {
            return None;
        }
        if self.ap_sum_f32 == 0.0 {
            return Some(0.0);
        }
        let nh = self.ap_n as f32;
        let mean_term = self.ap_sum_f32 * self.ap_sum_f32 / nh;
        let num = self.ap_sum2_f32 - mean_term;
        let den = self.ap_sum_f32 - mean_term;
        Some(if num <= 0.0 || den <= 0.0 { 0.0 } else { f64::from((num / den).min(1.0)) })
    }

    fn dr2_b4_f64(&self) -> Option<f64> {
        if self.gp_n == 0 {
            return None;
        }
        let f = 1.0 / (self.gp_n as f64);
        let num = (self.gp_sum_d2_f64 - self.gp_sum_d_f64 * self.gp_sum_d_f64 * f).max(0.0);
        let den = self.gp_sum_eg2_f64 - self.gp_sum_d_f64 * self.gp_sum_d_f64 * f;
        Some(if den < 1e-8 { 0.0 } else { (num / den).clamp(0.0, 1.0) })
    }

    fn af_ds_f64(&self) -> Option<f64> {
        (self.ds_n > 0).then(|| self.ds_sum_f64 / (2 * self.ds_n) as f64)
    }

    fn af_ds_f32(&self) -> Option<f64> {
        (self.ds_n > 0).then(|| f64::from(self.ds_sum_f32 / (2 * self.ds_n) as f32))
    }
}

#[inline]
fn f32_ulp(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        0.0
    } else {
        f32::from_bits(x.to_bits() + 1) - x
    }
}

#[inline]
fn is_hard_01(v: f64) -> bool {
    v.abs() < 1e-4 || (v - 1.0).abs() < 1e-4
}

/// Lockstep tab-separated cell iterator (zero allocations on identity sample layout).
struct TabCells<'a> {
    bytes: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> TabCells<'a> {
    #[inline]
    fn new(line: &'a [u8], start: usize) -> Self {
        Self {
            bytes: line,
            pos: start,
            done: start >= line.len(),
        }
    }

    #[inline]
    fn next_cell(&mut self) -> Option<&'a [u8]> {
        if self.done {
            return None;
        }
        match memchr(b'\t', &self.bytes[self.pos..]) {
            Some(off) => {
                let end = self.pos + off;
                let s = &self.bytes[self.pos..end];
                self.pos = end + 1;
                Some(s)
            }
            None => {
                self.done = true;
                Some(&self.bytes[self.pos..])
            }
        }
    }
}

/// Result of analysing one matched marker (computed in parallel).
struct MarkerResult {
    bin: usize,
    multiallelic: bool,
    agreement: Agreement,
    summary: MarkerSummary,
    format_audit: [FormatAudit; 2],
    dr2_diff_gt_q: bool,
    af_diff_gt_q: bool,
    f32_ap_proven: bool,
    f32_high_ulp: bool,
    estimator_regime: bool,
    phase_codes: Vec<i8>,
    flips: u64,
    het_pairs: u64,
    examples: Vec<(f32, Example)>,
}

#[derive(Default)]
struct Scratch {
    ranges_ref: Vec<(u32, u32)>,
    ranges_test: Vec<(u32, u32)>,
}

#[inline]
fn utf8(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

#[inline]
fn audit_cell(c: &Cell, slack: f32, sum_tol: f32, out: &mut FormatAudit) {
    if let Some(err) = c.gt_not_argmax(slack) {
        out.gt_argmax_n += 1;
        out.gt_not_argmax += u64::from(err);
    }
    if let Some(err) = c.gp_sum_err(sum_tol) {
        out.gp_sum_n += 1;
        out.gp_sum_err += u64::from(err);
    }
    if let Some(err) = c.ds_vs_ap_err(sum_tol) {
        out.ds_vs_ap_n += 1;
        out.ds_vs_ap_err += u64::from(err);
    }
    if let Some(err) = c.ds_vs_gp_err(sum_tol) {
        out.ds_vs_gp_n += 1;
        out.ds_vs_gp_err += u64::from(err);
    }
}

fn analyze(
    lr: &[u8],
    lt: &[u8],
    samples: &Samples,
    cfg: &Config,
    s: &mut Scratch,
    s_acc: &mut [SampleAcc],
) -> Option<MarkerResult> {
    let (rr, rt) = (Record::parse(lr)?, Record::parse(lt)?);
    let (fr, ft) = (Format::parse(rr.format), Format::parse(rt.format));
    let same_format = rr.format == rt.format;
    let multiallelic = rr.is_multiallelic() || rt.is_multiallelic();
    let imputed = (rr.is_imputed(), rt.is_imputed());
    let class = usize::from(imputed.0 || imputed.1);
    let n_samples = samples.pairs.len();

    let mut agreement = Agreement::default();
    let mut dose = DoseDiff::default();
    let mut format_audit = [FormatAudit::default(); 2];
    let mut side_ref = SideSums::default();
    let mut side_test = SideSums::default();
    let mut phase_codes = Vec::new();
    let (mut flips, mut het_pairs) = (0u64, 0u64);
    let mut examples: Vec<(f32, Example)> = Vec::new();
    let mut dose_sum_ref = 0.0f64;
    let mut dose_sum_test = 0.0f64;
    let mut dose_n = 0u64;

    let slack = cfg.tol.quantum as f32 + 1e-6;
    let sum_tol = 2.0 * (cfg.tol.quantum as f32) + 1e-5;

    let mut tab_r = TabCells::new(lr, rr.samples_at);
    let mut tab_t = TabCells::new(lt, rt.samples_at);
    if !samples.is_identity {
        cell_ranges(lr, rr.samples_at, &mut s.ranges_ref);
        cell_ranges(lt, rt.samples_at, &mut s.ranges_test);
    }

    for j in 0..n_samples {
        let (br, bt) = if samples.is_identity {
            match (tab_r.next_cell(), tab_t.next_cell()) {
                (Some(r), Some(t)) => (r, t),
                _ => break,
            }
        } else {
            let (ir, it) = samples.pairs[j];
            let (Some(&(r0, r1)), Some(&(t0, t1))) =
                (s.ranges_ref.get(ir as usize), s.ranges_test.get(it as usize))
            else {
                continue;
            };
            (&lr[r0 as usize..r1 as usize], &lt[t0 as usize..t1 as usize])
        };

        let same_bytes = same_format && br == bt;
        let cr = Cell::parse(br, &fr);
        let ct = if same_bytes { cr } else { Cell::parse(bt, &ft) };

        side_ref.add(&cr);
        side_test.add(&ct);
        if same_bytes {
            let mut a = FormatAudit::default();
            audit_cell(&cr, slack, sum_tol, &mut a);
            format_audit[0].merge(&a);
            format_audit[1].merge(&a);
        } else {
            audit_cell(&cr, slack, sum_tol, &mut format_audit[0]);
            audit_cell(&ct, slack, sum_tol, &mut format_audit[1]);
        }

        if let (Some(dr), Some(dt)) = (cr.dosage(), ct.dosage()) {
            dose_sum_ref += f64::from(dr);
            dose_sum_test += f64::from(dt);
            dose_n += 1;
        } else if let Some(d) = cr.dosage() {
            dose_sum_ref += f64::from(d);
            dose_n += 1;
        }

        if !multiallelic {
            let br_idx = cr.gt.and_then(|g| g.biallelic_bucket()).unwrap_or(3);
            let bt_idx = ct.gt.and_then(|g| g.biallelic_bucket()).unwrap_or(3);
            agreement.confusion_2al[br_idx][bt_idx] += 1;
        }

        if same_bytes {
            let Some(gr) = cr.gt else {
                agreement.both_missing += 1;
                continue;
            };
            agreement.tiers[Tier::Exact as usize] += 1;
            agreement.add_fields(&cr.present_fields());
            if gr.has_alt() {
                agreement.nonref_compared += 1;
                agreement.nonref_concordant += 1;
            }
            if let Some(d) = cr.dosage() {
                let df = f64::from(d);
                agreement.dose.add(df, df);
                dose.add(0.0);
            }
            s_acc[j].compared += 1;
            if gr.phased && gr.is_het() {
                if phase_codes.is_empty() {
                    phase_codes = vec![-1i8; n_samples];
                }
                phase_codes[j] = 0;
                het_pairs += 1;
                agreement.exact_same_phase += 1;
            }
            continue;
        }

        let outcome = classify(&cr, &ct, &cfg.tol);
        let (tier, maxd, diffs) = match outcome {
            CellOutcome::BothMissing => {
                agreement.both_missing += 1;
                continue;
            }
            CellOutcome::Classified { tier, maxd, diffs } => (tier, maxd, diffs),
        };
        agreement.tiers[tier as usize] += 1;
        agreement.add_fields(&diffs);

        if tier != Tier::MissingMismatch {
            s_acc[j].compared += 1;
            let (ga, gb) = (cr.gt.unwrap(), ct.gt.unwrap());
            if ga.has_alt() || gb.has_alt() {
                agreement.nonref_compared += 1;
                if tier.same_gt() {
                    agreement.nonref_concordant += 1;
                }
            }
            if !tier.same_gt() {
                s_acc[j].discordant_gt += 1;
                if tier == Tier::ConfidentFlip {
                    s_acc[j].confident_flip += 1;
                    if ga.shares_allele(gb) {
                        agreement.confident_het_hom += 1;
                    } else {
                        agreement.confident_opp_hom += 1;
                    }
                }
            }
        }

        if let (Some(xr), Some(xt)) = (cr.dosage(), ct.dosage()) {
            agreement.dose.add(f64::from(xr), f64::from(xt));
            let d = xt - xr;
            dose.add(f64::from(d));
            s_acc[j].dose_diff_sum += d;
            s_acc[j].dose_abs_sum += d.abs();
        }

        if cfg.top > 0 && matches!(tier, Tier::ConfidentFlip | Tier::LargePosterior | Tier::UncertainFlip) {
            let worst = examples.iter().map(|e| e.0).fold(f32::INFINITY, f32::min);
            if examples.len() < EXAMPLES_PER_MARKER || maxd > worst {
                let marker = format!("{}:{} {}>{}", utf8(rr.chrom), rr.pos, utf8(rr.refa), utf8(rr.alt));
                examples.push((
                    maxd,
                    Example {
                        marker,
                        sample: samples.names[j].clone(),
                        tier,
                        ref_cell: utf8(br),
                        test_cell: utf8(bt),
                    },
                ));
                examples.sort_by(|a, b| b.0.total_cmp(&a.0));
                examples.truncate(EXAMPLES_PER_MARKER);
            }
        }

        if let (Some(gr), Some(gt)) = (cr.gt, ct.gt)
            && gr.phased
            && gt.phased
            && gr.is_het()
            && gr.same_unphased(gt)
        {
            if phase_codes.is_empty() {
                phase_codes = vec![-1i8; n_samples];
            }
            let flipped = gr.a1 != gt.a1;
            phase_codes[j] = i8::from(flipped);
            het_pairs += 1;
            flips += u64::from(flipped);
            if tier == Tier::Exact {
                if flipped {
                    agreement.exact_phase_flip += 1;
                } else {
                    agreement.exact_same_phase += 1;
                }
            }
        }
    }

    let maf_of = |rec: &Record<'_>, sum: &SideSums, fallback_sum: f64| -> Option<f32> {
        let af = rec
            .info_sum("AF")
            .or_else(|| (sum.ds_n > 0).then(|| (sum.ds_sum_f64 / (2 * sum.ds_n) as f64) as f32))
            .or_else(|| (dose_n > 0).then(|| (fallback_sum / (2 * dose_n) as f64) as f32))?;
        Some(af.min(1.0 - af).max(0.0))
    };
    let maf_ref = maf_of(&rr, &side_ref, dose_sum_ref);
    let maf_test = maf_of(&rt, &side_test, dose_sum_test);
    let (maf, maf_max) = match (maf_ref, maf_test) {
        (Some(a), Some(b)) => (0.5 * (a + b), a.max(b)),
        (Some(a), None) | (None, Some(a)) => (a, a),
        (None, None) => (f32::NAN, f32::NAN),
    };
    let info = INFO_KEYS.map(|k| rr.info_first(k).zip(rt.info_first(k)));

    // INFO numerical precision & estimator audit
    let q = cfg.tol.quantum;
    let af_q = cfg.tol.af_quantum;
    let dr2_diff = info[0].map(|(r, t)| f64::from(r - t).abs());
    let af_diff = info[2].map(|(r, t)| f64::from(r - t).abs());
    let dr2_diff_gt_q = dr2_diff.is_some_and(|d| d > q + 1e-6);
    let af_diff_gt_q = af_diff.is_some_and(|d| d > af_q + 1e-6);

    let (b5_64_r, b5_32_r, b4_64_r, af64_r, af32_r) = (
        side_ref.dr2_b5_f64(),
        side_ref.dr2_b5_f32(),
        side_ref.dr2_b4_f64(),
        side_ref.af_ds_f64(),
        side_ref.af_ds_f32(),
    );
    let (b5_64_t, b5_32_t, b4_64_t, af64_t, af32_t) = (
        side_test.dr2_b5_f64(),
        side_test.dr2_b5_f32(),
        side_test.dr2_b4_f64(),
        side_test.af_ds_f64(),
        side_test.af_ds_f32(),
    );

    let f32_ap_diff = b5_32_r.zip(b5_64_r).is_some_and(|(a, b)| (a - b).abs() >= 0.005)
        || b5_32_t.zip(b5_64_t).is_some_and(|(a, b)| (a - b).abs() >= 0.005);
    let f32_af_diff = af32_r.zip(af64_r).is_some_and(|(a, b)| (a - b).abs() >= 0.5 * af_q)
        || af32_t.zip(af64_t).is_some_and(|(a, b)| (a - b).abs() >= 0.5 * af_q);

    let n_haps = (2 * side_ref.n_called.max(side_test.n_called).max(dose_n)) as f64;
    let af_est = rr
        .info_first("AF")
        .map(f64::from)
        .or(af64_r)
        .or(af64_t)
        .unwrap_or(0.0);
    let sum_est = (n_haps * af_est) as f32;
    let mean_est = if n_haps > 0.0 {
        (sum_est * sum_est) / (n_haps as f32)
    } else {
        0.0
    };
    let den_est = n_haps * af_est * (1.0 - af_est);
    let f32_dr2_ulp_step = if den_est > 1e-9 {
        f64::from(f32_ulp(mean_est)) / den_est
    } else {
        0.0
    };
    let f32_sum_ulp = f64::from(f32_ulp(sum_est));
    let high_ulp = f32_dr2_ulp_step >= 0.005 || f32_sum_ulp >= 0.005;

    let f32_ap_proven = dr2_diff_gt_q && f32_ap_diff;
    let f32_high_ulp = (dr2_diff_gt_q || af_diff_gt_q) && high_ulp;

    let estimator_regime = info[0].is_some_and(|(ir, it)| {
        let (dr, dt) = (f64::from(ir), f64::from(it));
        if (dr - dt).abs() < 0.02 {
            return false;
        }
        let ref_uses_b5 = side_ref.ap_n > 0 && b5_64_r.is_some_and(|e| (dr - e).abs() <= 0.02);
        let test_uses_b5 = side_test.ap_n > 0 && b5_64_t.is_some_and(|e| (dt - e).abs() <= 0.02);
        if ref_uses_b5 && test_uses_b5 {
            return false;
        }
        let ref_uses_b4 = side_ref.ap_n == 0 && b4_64_r.is_some_and(|e| (dr - e).abs() <= 0.02);
        let test_uses_b4 = side_test.ap_n == 0 && b4_64_t.is_some_and(|e| (dt - e).abs() <= 0.02);
        let other_is_hard_or_b5 =
            |d_other: f64, d_b4: f64, b4_other: Option<f64>, b5_other: Option<f64>, other_b5: bool| {
                let hard_diff = is_hard_01(d_other) && !is_hard_01(d_b4) && (d_b4 - d_other).abs() >= 0.02;
                let b5_diff = other_b5 && b5_other.is_some() && b4_other.is_some_and(|e| (d_other - e).abs() >= 0.02);
                hard_diff || b5_diff
            };
        (ref_uses_b4 && other_is_hard_or_b5(dt, dr, b4_64_t.or(b4_64_r), b5_64_t, test_uses_b5))
            || (test_uses_b4 && other_is_hard_or_b5(dr, dt, b4_64_r.or(b4_64_t), b5_64_r, ref_uses_b5))
    });

    // 9-category primary marker attribution
    let counts = agreement.tiers;
    let n = dose.n;
    let compared = agreement.compared();
    let mae = if n > 0 { dose.sum_abs / n as f64 } else { 0.0 };
    let mean_d = dose.mean();
    let t = dose.t();
    let conf_flips = counts[Tier::ConfidentFlip as usize];
    let disc_rate = if compared > 0 {
        conf_flips as f64 / compared as f64
    } else {
        0.0
    };
    let tie_rate = if compared > 0 {
        counts[Tier::BoundaryTie as usize] as f64 / compared as f64
    } else {
        0.0
    };
    let float_eq_rate = if compared > 0 {
        (counts[Tier::Exact as usize] + counts[Tier::UlpRounding as usize]) as f64 / compared as f64
    } else {
        0.0
    };

    let only_exact_cells = counts[Tier::MissingMismatch as usize] == 0
        && counts[Tier::UlpRounding as usize] == 0
        && counts[Tier::SmallPosterior as usize] == 0
        && counts[Tier::LargePosterior as usize] == 0
        && counts[Tier::BoundaryTie as usize] == 0
        && counts[Tier::UncertainFlip as usize] == 0
        && conf_flips == 0;
    let only_round_cells = counts[Tier::MissingMismatch as usize] == 0
        && counts[Tier::SmallPosterior as usize] == 0
        && counts[Tier::LargePosterior as usize] == 0
        && counts[Tier::UncertainFlip as usize] == 0
        && conf_flips == 0;

    let category = if imputed.0 != imputed.1 {
        MarkerCategory::ImpFlagMismatch
    } else if only_exact_cells
        && info[0].is_none_or(|(r, t)| f64::from(r - t).abs() <= 0.5 * q)
        && info[2].is_none_or(|(r, t)| f64::from(r - t).abs() <= 0.5 * af_q)
    {
        MarkerCategory::Exact
    } else if only_round_cells && !dr2_diff_gt_q && !af_diff_gt_q {
        MarkerCategory::FloatRoundingOnly
    } else if counts[Tier::MissingMismatch as usize] == 0
        && conf_flips == 0
        && mae <= q + 1e-6
        && (dr2_diff_gt_q || af_diff_gt_q)
        && (f32_ap_diff || f32_af_diff || high_ulp)
    {
        MarkerCategory::InfoF32Precision
    } else if mae <= cfg.tol.small
        && disc_rate < cfg.flags.disc_tol
        && estimator_regime
    {
        MarkerCategory::InfoDr2Formula
    } else if maf_max.is_finite() && (maf_max < 0.005 || 2.0 * (n as f64) * f64::from(maf_max) <= 5.0) {
        MarkerCategory::RareVariantNoise
    } else if n >= cfg.flags.min_n && mean_d.abs() >= cfg.flags.bias_tol && t.abs() >= cfg.flags.t {
        MarkerCategory::SystematicDosageBias
    } else if n >= cfg.flags.min_n
        && (disc_rate >= cfg.flags.disc_tol || (conf_flips >= 2 && disc_rate >= 0.01))
    {
        MarkerCategory::ConfidentDiscordance
    } else {
        MarkerCategory::PosteriorMonteCarloJitter
    };

    let summary = MarkerSummary {
        chrom: utf8(rr.chrom),
        pos: rr.pos,
        refa: utf8(rr.refa),
        alt: utf8(rr.alt),
        class,
        multiallelic,
        maf,
        n,
        mean_d,
        t,
        mae,
        float_eq_rate,
        tie_rate,
        disc_rate,
        info,
        category,
    };

    Some(MarkerResult {
        bin: maf_bin(maf),
        multiallelic,
        agreement,
        summary,
        format_audit,
        dr2_diff_gt_q,
        af_diff_gt_q,
        f32_ap_proven,
        f32_high_ulp,
        estimator_regime,
        phase_codes,
        flips,
        het_pairs,
        examples,
    })
}

/// Aggregated ref-vs-test comparison.
pub struct Parity {
    pub cfg: Config,
    pub grid: Grid<Agreement>,
    pub multiallelic: Agreement,
    pub multiallelic_markers: u64,
    /// `[class][INFO key]` paired moments of `(ref, test)` INFO values (all markers).
    pub info: [[Moments; 3]; 2],
    /// `[class][INFO key]` paired moments of `(ref, test)` INFO values for `MAF >= 0.01`.
    pub info_common: [[Moments; 3]; 2],
    pub info_within_quantum: [[u64; 3]; 2],
    pub format_audit: [FormatAudit; 2],
    pub info_audit: InfoAudit,
    pub categories: [u64; MarkerCategory::COUNT],
    pub phase: Phase,
    pub het_pairs: [u64; 2],
    pub flips: [u64; 2],
    pub marker_bias: Welford,
    pub samples: Vec<SampleAcc>,
    pub sample_names: Vec<String>,
    pub isolated_divergent: u64,
    pub clustered_markers_ge2: u64,
    pub clustered_markers_ge5: u64,
    pub cluster_count_ge2: u64,
    pub top_clusters: TopK<ClusterSeg>,
    pub top_flagged: TopK<MarkerSummary>,
    pub top_dr2: TopK<MarkerSummary>,
    pub dr2_outlier_count: u64,
    pub examples: TopK<Example>,
    active_cluster: ActiveCluster,
    marker_seq: u64,
    markers_tsv: Option<BufWriter<File>>,
}

impl Parity {
    fn new(cfg: Config, markers_tsv: Option<&Path>) -> Result<Self> {
        let markers_tsv = match markers_tsv {
            Some(path) => {
                let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
                writeln!(
                    w,
                    "chrom\tpos\tref\talt\tclass\tmultiallelic\tmaf\tn\tmean_dDS\tt\tmae\tfloat_eq_rate\t\
                     tie_rate\tdisc_rate\tdr2_ref\tdr2_test\tar2_ref\tar2_test\taf_ref\taf_test\tcategory"
                )?;
                Some(w)
            }
            None => None,
        };
        Ok(Self {
            cfg,
            grid: Grid::default(),
            multiallelic: Agreement::default(),
            multiallelic_markers: 0,
            info: [[Moments::default(); 3]; 2],
            info_common: [[Moments::default(); 3]; 2],
            info_within_quantum: [[0; 3]; 2],
            format_audit: [FormatAudit::default(); 2],
            info_audit: InfoAudit::default(),
            categories: [0; MarkerCategory::COUNT],
            phase: Phase::default(),
            het_pairs: [0; 2],
            flips: [0; 2],
            marker_bias: Welford::default(),
            samples: Vec::new(),
            sample_names: Vec::new(),
            isolated_divergent: 0,
            clustered_markers_ge2: 0,
            clustered_markers_ge5: 0,
            cluster_count_ge2: 0,
            top_clusters: TopK::new(cfg.top),
            top_flagged: TopK::new(cfg.top),
            top_dr2: TopK::new(cfg.top),
            dr2_outlier_count: 0,
            examples: TopK::new(cfg.top),
            active_cluster: ActiveCluster::default(),
            marker_seq: 0,
            markers_tsv,
        })
    }

    fn flush_cluster(&mut self) {
        if !self.active_cluster.open {
            return;
        }
        let c = std::mem::take(&mut self.active_cluster);
        if c.n_divergent == 1 {
            self.isolated_divergent += 1;
        } else if c.n_divergent >= 2 {
            self.cluster_count_ge2 += 1;
            self.clustered_markers_ge2 += c.n_divergent;
            if c.n_divergent >= 5 {
                self.clustered_markers_ge5 += c.n_divergent;
            }
            self.top_clusters.push(
                c.n_divergent as f64,
                ClusterSeg {
                    chrom: c.chrom,
                    start_pos: c.start_pos,
                    end_pos: c.end_pos,
                    n_divergent: c.n_divergent,
                    span_markers: c.last_idx - c.start_idx + 1,
                    max_mae: c.max_mae,
                    sum_abs_bias: c.sum_abs_bias,
                },
            );
        }
    }

    fn absorb(&mut self, r: MarkerResult) -> Result<()> {
        let m = r.summary;
        let class = m.class;
        self.grid.at(class, r.bin).merge(&r.agreement);
        if r.multiallelic {
            self.multiallelic.merge(&r.agreement);
            self.multiallelic_markers += 1;
        }
        let is_common = m.maf.is_finite() && m.maf >= 0.01;
        for (k, v) in m.info.iter().enumerate() {
            if let Some((x, y)) = *v {
                let q = if k == 2 { self.cfg.tol.af_quantum } else { self.cfg.tol.quantum };
                self.info[class][k].add(f64::from(x), f64::from(y));
                if is_common {
                    self.info_common[class][k].add(f64::from(x), f64::from(y));
                }
                if f64::from((x - y).abs()) <= q + 1e-6 {
                    self.info_within_quantum[class][k] += 1;
                }
            }
        }
        self.format_audit[0].merge(&r.format_audit[0]);
        self.format_audit[1].merge(&r.format_audit[1]);
        self.info_audit.dr2_diff_markers += u64::from(r.dr2_diff_gt_q);
        self.info_audit.af_diff_markers += u64::from(r.af_diff_gt_q);
        self.info_audit.f32_ap_proven += u64::from(r.f32_ap_proven);
        self.info_audit.f32_high_ulp += u64::from(r.f32_high_ulp);
        self.info_audit.estimator_regime += u64::from(r.estimator_regime);

        let samples = &mut self.samples;
        self.phase.absorb(&r.phase_codes, |j| {
            if let Some(sa) = samples.get_mut(j) {
                sa.switches += 1;
            }
        });
        self.het_pairs[class] += r.het_pairs;
        self.flips[class] += r.flips;
        if m.n > 0 {
            self.marker_bias.add(m.mean_d);
        }

        self.categories[m.category as usize] += 1;
        if m.category.is_divergent() {
            let cont = self.active_cluster.open
                && self.active_cluster.chrom == m.chrom
                && m.pos.saturating_sub(self.active_cluster.end_pos) <= CLUSTER_MAX_BP
                && self.marker_seq - self.active_cluster.last_idx <= CLUSTER_MAX_GAP_MARKERS + 1;
            if cont {
                self.active_cluster.end_pos = m.pos;
                self.active_cluster.last_idx = self.marker_seq;
                self.active_cluster.n_divergent += 1;
                self.active_cluster.max_mae = self.active_cluster.max_mae.max(m.mae);
                self.active_cluster.sum_abs_bias += m.mean_d.abs();
            } else {
                self.flush_cluster();
                self.active_cluster = ActiveCluster {
                    open: true,
                    chrom: m.chrom.clone(),
                    start_pos: m.pos,
                    end_pos: m.pos,
                    start_idx: self.marker_seq,
                    last_idx: self.marker_seq,
                    n_divergent: 1,
                    max_mae: m.mae,
                    sum_abs_bias: m.mean_d.abs(),
                };
            }
        }
        self.marker_seq += 1;

        if let Some(w) = self.markers_tsv.as_mut() {
            write_marker_tsv_row(w, &m)?;
        }
        for (score, e) in r.examples {
            self.examples.push(f64::from(score), e);
        }
        if let Some(d) = m.info[0].map(|(x, y)| (x - y).abs()).filter(|&d| d >= DR2_OUTLIER) {
            self.dr2_outlier_count += 1;
            self.top_dr2.push(f64::from(d), m.clone());
        }
        if m.category.is_divergent() || m.category == MarkerCategory::RareVariantNoise {
            self.top_flagged.push(m.mean_d.abs() + m.disc_rate, m);
        }
        Ok(())
    }

    fn finish(&mut self, samples_tsv: Option<&Path>) -> Result<()> {
        self.flush_cluster();
        self.top_clusters.shrink();
        self.top_flagged.shrink();
        self.top_dr2.shrink();
        self.examples.shrink();
        if let Some(w) = self.markers_tsv.as_mut() {
            w.flush()?;
        }
        if let Some(path) = samples_tsv {
            let mut w = BufWriter::with_capacity(1 << 20, File::create(path)?);
            writeln!(w, "sample\tcompared\tdiscordant_gt\tconfident_flip\tdisc_rate\tbias\tmae\tswitches")?;
            for (name, sa) in self.sample_names.iter().zip(&self.samples) {
                writeln!(
                    w,
                    "{name}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}",
                    sa.compared,
                    sa.discordant_gt,
                    sa.confident_flip,
                    sa.discordance_rate(),
                    sa.bias(),
                    sa.mae(),
                    sa.switches
                )?;
            }
            w.flush()?;
        }
        Ok(())
    }

    pub fn agreement(&self, class: Option<usize>, bin: Option<usize>) -> Agreement {
        self.grid.sum(class, bin)
    }

    /// INFO moments over both classes, plus the count within one quantum.
    pub fn info_all(&self, k: usize) -> (Moments, u64) {
        let mut m = self.info[0][k];
        m.merge(&self.info[1][k]);
        (m, self.info_within_quantum[0][k] + self.info_within_quantum[1][k])
    }

    /// INFO moments over both classes restricted to `MAF >= 0.01`.
    pub fn info_common_all(&self, k: usize) -> Moments {
        let mut m = self.info_common[0][k];
        m.merge(&self.info_common[1][k]);
        m
    }

    pub fn divergent_markers(&self) -> u64 {
        self.categories[MarkerCategory::SystematicDosageBias as usize]
            + self.categories[MarkerCategory::ConfidentDiscordance as usize]
    }

    pub fn dr2_outliers(&self) -> u64 {
        self.dr2_outlier_count
    }
}

fn write_marker_tsv_row(w: &mut impl Write, m: &MarkerSummary) -> Result<()> {
    let side = |v: Option<(f32, f32)>, test: bool| {
        v.map_or_else(|| "NA".to_owned(), |(r, t)| format!("{:.4}", if test { t } else { r }))
    };
    writeln!(
        w,
        "{}\t{}\t{}\t{}\t{}\t{}\t{:.5}\t{}\t{:.6}\t{:.3}\t{:.6}\t{:.5}\t{:.5}\t{:.5}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        m.chrom,
        m.pos,
        m.refa,
        m.alt,
        CLASSES[m.class],
        u8::from(m.multiallelic),
        m.maf,
        m.n,
        m.mean_d,
        m.t,
        m.mae,
        m.float_eq_rate,
        m.tie_rate,
        m.disc_rate,
        side(m.info[0], false),
        side(m.info[0], true),
        side(m.info[1], false),
        side(m.info[1], true),
        side(m.info[2], false),
        side(m.info[2], true),
        m.category.name()
    )?;
    Ok(())
}

/// Where a pass reads markers from and what it records.
#[derive(Default)]
pub struct PassOptions<'a> {
    pub batch: usize,
    pub markers_tsv: Option<&'a Path>,
    pub samples_tsv: Option<&'a Path>,
    pub restrict: Option<&'a FxHashSet<u64>>,
    pub keys_out: Option<&'a mut FxHashSet<u64>>,
}

pub struct ParityRun {
    pub ref_path: PathBuf,
    pub test_path: PathBuf,
    pub joined: Joined,
    pub parity: Parity,
    pub seconds: f64,
}

pub fn run_parity(
    ref_path: &Path,
    test_path: &Path,
    cfg: Config,
    opts: PassOptions<'_>,
) -> Result<ParityRun> {
    let start = Instant::now();
    let mut parity = Parity::new(cfg, opts.markers_tsv)?;
    let joined = join(ref_path, test_path, opts.batch, opts.restrict, opts.keys_out, |samples, pairs| {
        let n_shared = samples.pairs.len();
        if parity.samples.is_empty() {
            parity.samples.resize(n_shared, SampleAcc::default());
            parity.sample_names = samples.names.clone();
        }
        let (results, batch_samples) = pairs
            .par_iter()
            .fold(
                || (Scratch::default(), Vec::new(), vec![SampleAcc::default(); n_shared]),
                |(mut scratch, mut out, mut s_acc), (lr, lt)| {
                    if let Some(m) = analyze(lr.bytes(), lt.bytes(), samples, &cfg, &mut scratch, &mut s_acc) {
                        out.push(m);
                    }
                    (scratch, out, s_acc)
                },
            )
            .map(|(_, out, s_acc)| (out, s_acc))
            .reduce(
                || (Vec::new(), Vec::new()),
                |(mut o1, mut s1), (o2, mut s2)| {
                    if o1.is_empty() && s1.is_empty() {
                        return (o2, s2);
                    }
                    o1.extend(o2);
                    if s1.is_empty() {
                        s1 = std::mem::take(&mut s2);
                    } else {
                        for (a, b) in s1.iter_mut().zip(&s2) {
                            a.merge(b);
                        }
                    }
                    (o1, s1)
                },
            );
        for (a, b) in parity.samples.iter_mut().zip(&batch_samples) {
            a.merge(b);
        }
        results.into_iter().try_for_each(|r| parity.absorb(r))
    })?;
    parity.finish(opts.samples_tsv)?;
    Ok(ParityRun {
        ref_path: ref_path.to_owned(),
        test_path: test_path.to_owned(),
        joined,
        parity,
        seconds: start.elapsed().as_secs_f64(),
    })
}
