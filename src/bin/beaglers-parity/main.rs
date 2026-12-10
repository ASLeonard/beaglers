//! `beaglers-parity`: fast, streaming two-file accuracy & difference-attribution tool comparing
//! a Java Beagle 4.1 or 5.5 output VCF/BCF against a `beaglers` output VCF/BCF.
//!
//! ```text
//! beaglers-parity REF.vcf.gz TEST.vcf.gz \
//!     [--truth TRUTH.vcf.gz] [--markers-tsv markers.tsv] [--samples-tsv samples.tsv] [--json report.json]
//! ```

mod genotype;
mod input;
mod join;
mod json;
mod parity;
mod record;
mod report;
mod stats;
mod truth;

use anyhow::Result;
use clap::Parser;
use mimalloc::MiMalloc;
use rustc_hash::FxHashSet;
use std::path::PathBuf;

use genotype::Tolerances;
use parity::{Config, MarkerFlags, PassOptions, run_parity};
use truth::{Role, run_truth};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "beaglers-parity",
    about = "Quantify accuracy and categorise differences between Java Beagle 4/5 and beaglers VCF/BCF outputs"
)]
struct Cli {
    /// Reference-implementation output (Java Beagle 4.1 or 5.5; VCF, VCF.GZ, or BCF)
    reference: PathBuf,
    /// beaglers output to validate
    test: PathBuf,
    /// Optional ground-truth genotypes (phased GT enables switch error & DR2 calibration)
    #[arg(long)]
    truth: Option<PathBuf>,

    /// Write per-marker metrics and attribution category TSV
    #[arg(long, help_heading = "Output")]
    markers_tsv: Option<PathBuf>,
    /// Write per-sample concordance, bias, MAE, and switch counts TSV
    #[arg(long, help_heading = "Output")]
    samples_tsv: Option<PathBuf>,
    /// Write the full structured report as JSON
    #[arg(long, help_heading = "Output")]
    json: Option<PathBuf>,
    /// Rows in top-N listings (0 disables them)
    #[arg(long, default_value_t = 15, help_heading = "Output")]
    top: usize,

    /// Output rounding quantum of DS/GP/AP [default: auto-detected from printed decimals]
    #[arg(long, help_heading = "Classification")]
    quantum: Option<f64>,
    /// Max |delta| (same GT) counted as small_posterior
    #[arg(long, default_value_t = 0.05, help_heading = "Classification")]
    small_tol: f64,
    /// Posterior margin treated as a boundary tie when GTs differ
    #[arg(long, default_value_t = 0.05, help_heading = "Classification")]
    tie_tol: f64,
    /// Max genotype posterior above which a GT flip is classified as confident_flip
    #[arg(long, default_value_t = 0.90, help_heading = "Classification")]
    confident_gp: f64,

    /// |mean dDS| that attributes a marker to systematic_dosage_bias
    #[arg(long, default_value_t = 0.02, help_heading = "Attribution")]
    bias_tol: f64,
    /// |t| that attributes a marker to systematic_dosage_bias
    #[arg(long, default_value_t = 4.0, help_heading = "Attribution")]
    marker_t: f64,
    /// Confident flip rate that attributes a marker to confident_discordance
    #[arg(long, default_value_t = 0.02, help_heading = "Attribution")]
    disc_tol: f64,
    /// Minimum called genotypes per marker for bias / discordance attribution
    #[arg(long, default_value_t = 10, help_heading = "Attribution")]
    min_marker_n: u64,

    /// Worker threads (0 = all cores)
    #[arg(short = 't', long, default_value_t = 0, help_heading = "Performance")]
    threads: usize,
    /// Markers per parallel work batch
    #[arg(long, default_value_t = 1024, help_heading = "Performance")]
    batch: usize,
}

/// Auto-detects `(format_quantum, af_quantum)` as the coarsest printed precision across both files.
fn detect_quanta(cli: &Cli) -> Result<(f64, f64)> {
    let (fr, ar) = record::printed_decimals(&cli.reference)?;
    let (ft, at) = record::printed_decimals(&cli.test)?;
    let q = match cli.quantum {
        Some(q) => q,
        None => {
            let d = [fr, ft].into_iter().flatten().min().unwrap_or(2).clamp(1, 8);
            10f64.powi(-(d as i32))
        }
    };
    let af_d = [ar, at].into_iter().flatten().min().unwrap_or(4).clamp(1, 8);
    let af_q = 10f64.powi(-(af_d as i32));
    Ok((q, af_q))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(cli.threads).build_global()?;
    }
    let (quantum, af_quantum) = detect_quanta(&cli)?;
    let cfg = Config {
        tol: Tolerances {
            quantum,
            af_quantum,
            small: cli.small_tol,
            tie: cli.tie_tol,
            confident_gp: cli.confident_gp,
        },
        flags: MarkerFlags {
            bias_tol: cli.bias_tol,
            t: cli.marker_t,
            disc_tol: cli.disc_tol,
            min_n: cli.min_marker_n,
        },
        top: cli.top,
    };

    let mut shared = FxHashSet::default();
    let main_run = run_parity(
        &cli.reference,
        &cli.test,
        cfg,
        PassOptions {
            batch: cli.batch,
            markers_tsv: cli.markers_tsv.as_deref(),
            samples_tsv: cli.samples_tsv.as_deref(),
            keys_out: Some(&mut shared),
            ..Default::default()
        },
    )?;
    report::print_parity(&main_run);

    let mut truth_runs = Vec::new();
    if let Some(truth) = &cli.truth {
        truth_runs.push(run_truth(Role::Ref, &cli.reference, truth, cli.batch, Some(&shared))?);
        truth_runs.push(run_truth(Role::Test, &cli.test, truth, cli.batch, Some(&shared))?);
        if main_run.joined.stats.only_test > 0 {
            truth_runs.push(run_truth(Role::TestAll, &cli.test, truth, cli.batch, None)?);
        }
        report::print_truth(&truth_runs);
    }

    if let Some(path) = &cli.json {
        std::fs::write(path, json::document(&cfg, &main_run, &truth_runs))?;
    }
    Ok(())
}
