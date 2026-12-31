//! Structured `clap` v4 derive CLI definition and validation for `beaglers`.

use anyhow::Result;
use crate::core::{
    BedMultiallelic, ChromIds, ChromInterval, Config, HaploidRegions, ImpIbsMode, OutFormat,
};
use clap::{Parser, ValueEnum};
use std::path::PathBuf;

/// CLI output format choices.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliOutFormat {
    /// BGZF-compressed VCF (`<out>.vcf.gz`).
    #[value(name = "vcf", alias = "vcf.gz")]
    Vcf,
    /// BGZF-compressed binary BCF (`<out>.bcf`).
    #[value(name = "bcf")]
    Bcf,
    /// Uncompressed PLINK1 binary `.bed` + `.bim` + `.fam` + `.dr2.tsv`.
    #[value(name = "bed")]
    Bed,
    /// Uncompressed PLINK2 mode `0x02` hardcall-only `.pgen` + `.pvar` + `.psam`.
    #[value(name = "pgen")]
    Pgen,
    /// Uncompressed PLINK2 mode `0x10` `.pgen` with 16-bit dosages + `.pvar` + `.psam`.
    #[value(name = "pgen-dosages", aliases = ["pgen-dosage", "pgen-ds"])]
    PgenDosages,
}

impl From<CliOutFormat> for OutFormat {
    fn from(fmt: CliOutFormat) -> Self {
        match fmt {
            CliOutFormat::Vcf => OutFormat::Vcf,
            CliOutFormat::Bcf => OutFormat::Bcf,
            CliOutFormat::Bed => OutFormat::Bed,
            CliOutFormat::Pgen => OutFormat::Pgen,
            CliOutFormat::PgenDosages => OutFormat::PgenDosage,
        }
    }
}

/// Multiallelic site policy for PLINK1 `.bed` and `.pgen` output.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliBedMultiallelic {
    /// Skip sites with more than one ALT allele.
    Skip,
    /// Split multiallelic sites into one biallelic record per ALT allele.
    Split,
}

impl From<CliBedMultiallelic> for BedMultiallelic {
    fn from(policy: CliBedMultiallelic) -> Self {
        match policy {
            CliBedMultiallelic::Skip => BedMultiallelic::Skip,
            CliBedMultiallelic::Split => BedMultiallelic::Split,
        }
    }
}

/// Stage 2 imputation IBS state selection mode.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliImpIbsMode {
    /// Legacy Beagle 5.5 fixed cM step-hashing selection.
    Step,
    /// Reference-only bidirectional PBWT longest-match selection.
    Pbwt,
}

impl From<CliImpIbsMode> for ImpIbsMode {
    fn from(mode: CliImpIbsMode) -> Self {
        match mode {
            CliImpIbsMode::Step => ImpIbsMode::Step,
            CliImpIbsMode::Pbwt => ImpIbsMode::Pbwt,
        }
    }
}

fn parse_f32_checked(
    s: &str,
    constraint: &str,
    ok: impl FnOnce(f32) -> bool,
) -> std::result::Result<f32, String> {
    let v: f32 = s
        .parse()
        .map_err(|_| format!("invalid floating-point number '{s}'"))?;
    if !v.is_finite() || !ok(v) {
        return Err(format!("value must be {constraint}, got {v}"));
    }
    Ok(v)
}

fn parse_pos_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, "> 0", |v| v > 0.0)
}

fn parse_nonneg_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, ">= 0", |v| v >= 0.0)
}

fn parse_prob_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, "in [0.0, 1.0]", |v| (0.0..=1.0).contains(&v))
}

fn parse_maf_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, "in [0.0, 0.5]", |v| (0.0..=0.5).contains(&v))
}

fn parse_rare_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, "in (0.0, 0.5]", |v| v > 0.0 && v <= 0.5)
}

fn parse_ge_1_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, ">= 1.0", |v| v >= 1.0)
}

fn parse_maxlr_f32(s: &str) -> std::result::Result<f32, String> {
    parse_f32_checked(s, ">= 1.1", |v| v >= 1.1)
}

fn parse_usize_range(
    s: &str,
    min: usize,
    max: usize,
    msg: &str,
) -> std::result::Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("invalid integer '{s}'"))?;
    if !(min..=max).contains(&v) {
        return Err(format!("{msg}, got {v}"));
    }
    Ok(v)
}

fn parse_pos_usize(s: &str) -> std::result::Result<usize, String> {
    parse_usize_range(s, 1, usize::MAX, "value must be >= 1")
}

fn parse_window_markers(s: &str) -> std::result::Result<usize, String> {
    parse_usize_range(s, 100_000, usize::MAX, "window-markers must be >= 100000")
}

fn parse_io_buffer_mb(s: &str) -> std::result::Result<usize, String> {
    parse_usize_range(s, 1, 256, "io-buffer-mb must be in [1, 256]")
}

/// High-throughput Rust genotype phasing, GL calling, and imputation engine.
#[derive(Parser, Debug, Clone)]
#[command(
    name = "beaglers",
    version,
    about = "High-throughput Rust genotype phasing, calling, and imputation",
    arg_required_else_help = true,
    group(
        clap::ArgGroup::new("target_input")
            .required(true)
            .multiple(false)
            .args(["gt", "bed", "gl"])
    )
)]
pub struct CliArgs {
    // ── Input / Output ───────────────────────────────────────────────────────
    /// Target hard-call genotypes (.vcf, .vcf.gz, or .bcf)
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub gt: Option<PathBuf>,

    /// Target PLINK1 binary genotypes (.bed or prefix)
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub bed: Option<PathBuf>,

    /// Target genotype likelihoods (GL/PL in .vcf/.vcf.gz/.bcf)
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub gl: Option<PathBuf>,

    /// Phased reference panel (.bref3, .vcf, .vcf.gz, or .bcf)
    #[arg(
        short = 'r',
        long = "ref",
        value_name = "PATH",
        help_heading = "Input / Output"
    )]
    pub ref_panel: Option<PathBuf>,

    /// PLINK genetic map file (cM)
    #[arg(short = 'm', long, value_name = "PATH", help_heading = "Input / Output")]
    pub map: Option<PathBuf>,

    /// Output file prefix
    #[arg(
        short = 'o',
        long,
        required = true,
        value_name = "PREFIX",
        help_heading = "Input / Output"
    )]
    pub out: String,

    /// Output format (inferred from --out extension if present; else `bed` with --bed, `vcf` otherwise)
    #[arg(
        short = 'F',
        long,
        value_enum,
        value_name = "FORMAT",
        help_heading = "Input / Output"
    )]
    pub out_format: Option<CliOutFormat>,

    /// Emit PLINK2 mode 0x10 .pgen with 16-bit dosages (default .pgen output is hardcall-only mode 0x02)
    #[arg(long, help_heading = "Input / Output")]
    pub pgen_dosages: bool,

    /// Pedigree file for duos/trios and output .fam/.psam parent IDs
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub ped: Option<PathBuf>,

    /// Haploid contig(s), 1-based interval(s) with optional :MODE (par/x/msy/mt/recomb/nonrecomb), or 3-5 col region file (defaults: X recombining 2n/1n, Y MSY 0n/1n, MT clonal)
    #[arg(
        long = "haploid-contigs",
        value_delimiter = ',',
        value_name = "SPEC|FILE",
        help_heading = "Input / Output"
    )]
    pub haploid_contigs: Vec<String>,

    /// Sample sex file(s) matched against target and --ref (IID SEX, FID IID SEX, or .fam/.ped; comma-separated or repeatable)
    #[arg(
        long = "sex-map",
        value_delimiter = ',',
        value_name = "PATH",
        help_heading = "Input / Output"
    )]
    pub sex_map: Vec<PathBuf>,

    /// Restrict analysis to a chromosome or 1-based closed interval (chrom[:start-end])
    #[arg(long, value_name = "CHROM[:START-END]", help_heading = "Input / Output")]
    pub chrom: Option<String>,

    /// File of sample IDs to exclude (one ID per line)
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub exclude_samples: Option<PathBuf>,

    /// File of markers or rsIDs to exclude
    #[arg(long, value_name = "PATH", help_heading = "Input / Output")]
    pub exclude_markers: Option<PathBuf>,

    /// Emit haplotype allele probabilities (AP1, AP2) in VCF output
    #[arg(long, help_heading = "Input / Output")]
    pub ap: bool,

    /// Emit genotype posterior probabilities (GP) in VCF output
    #[arg(
        long,
        visible_alias = "gprobs",
        help_heading = "Input / Output"
    )]
    pub gp: bool,

    /// Propagate variant ID, QUAL, FILTER, and non-misleading INFO annotations from VCF/BCF inputs (prefixing conflicting reference panel tags with Panel_)
    #[arg(
        long = "keep-info",
        visible_alias = "propagate-info",
        help_heading = "Input / Output"
    )]
    pub keep_info: bool,

    // ── Population & Model ───────────────────────────────────────────────────
    /// Li & Stephens recombination scaling parameter Ne (not literal recent pedigree Ne; keep >= 10000 even for low-Ne livestock panels unless explicitly tuned)
    #[arg(
        long,
        default_value_t = 100_000.0,
        value_parser = parse_pos_f32,
        value_name = "FLOAT",
        help_heading = "Population & Model"
    )]
    pub ne: f32,

    /// Allele mismatch probability for HMM emissions (default: batch-invariant per-haplotype estimate)
    #[arg(
        long,
        value_parser = parse_nonneg_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Population & Model"
    )]
    pub err: Option<f32>,

    /// Disable EM estimation of model parameters during phasing
    #[arg(long, hide = true, help_heading = "Population & Model")]
    pub no_em: bool,

    /// Sliding window length in cM
    #[arg(
        short = 'w',
        long,
        default_value_t = 40.0,
        value_parser = parse_pos_f32,
        value_name = "cM",
        help_heading = "Population & Model"
    )]
    pub window: f32,

    /// Window overlap length in cM
    #[arg(
        long,
        default_value_t = 2.0,
        value_parser = parse_pos_f32,
        value_name = "cM",
        help_heading = "Population & Model"
    )]
    pub overlap: f32,

    /// Maximum markers loaded into a single sliding window
    #[arg(
        long,
        default_value_t = 4_000_000,
        value_parser = parse_window_markers,
        value_name = "INT",
        hide = true,
        help_heading = "Population & Model"
    )]
    pub window_markers: usize,

    /// IBD overlap buffer length in cM
    #[arg(
        long,
        default_value_t = 1.0,
        value_parser = parse_pos_f32,
        value_name = "cM",
        hide = true,
        help_heading = "Population & Model"
    )]
    pub buffer: f32,

    /// Random seed for phasing/sampling RNG (defaults to random 64-bit device seed)
    #[arg(
        long,
        value_name = "UINT",
        help_heading = "Population & Model"
    )]
    pub seed: Option<u64>,

    // ── Phasing ──────────────────────────────────────────────────────────────
    /// Number of burn-in phasing iterations
    #[arg(
        long,
        default_value_t = 3,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub burnin: usize,

    /// Number of main phasing iterations after burn-in
    #[arg(
        long,
        default_value_t = 12,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub iterations: usize,

    /// Number of reference model states per target haplotype during phasing
    #[arg(
        long,
        default_value_t = 280,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub phase_states: usize,

    /// Minor allele frequency threshold separating Stage 1 common and Stage 2 rare variants
    #[arg(
        long,
        default_value_t = 0.002,
        value_parser = parse_rare_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub rare: f32,

    /// Step scale factor for PBWT IBS phasing intervals
    #[arg(
        long,
        default_value_t = 3.0,
        value_parser = parse_pos_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub step_scale: f32,

    /// Initial learning rate weight scale in early burn-in phasing iterations
    #[arg(
        long,
        default_value_t = 100_000.0,
        value_parser = parse_ge_1_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Phasing"
    )]
    pub initial_lr: f32,

    // ── Imputation ───────────────────────────────────────────────────────────
    /// Disable imputation of ungenotyped reference markers (phase target sites only)
    #[arg(long, help_heading = "Imputation")]
    pub no_impute: bool,

    /// Maximum model states per haplotype for Li & Stephens imputation
    #[arg(
        long,
        default_value_t = 250,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide_short_help = true,
        help_heading = "Imputation"
    )]
    pub imp_states: usize,

    /// Minimum IBS segment length in cM for imputation state selection
    #[arg(
        long,
        default_value_t = 6.0,
        value_parser = parse_pos_f32,
        value_name = "cM",
        hide = true,
        help_heading = "Imputation"
    )]
    pub imp_segment: f32,

    /// Step length in cM between imputation state selection checkpoints
    #[arg(
        long,
        default_value_t = 0.1,
        value_parser = parse_pos_f32,
        value_name = "cM",
        hide = true,
        help_heading = "Imputation"
    )]
    pub imp_step: f32,

    /// Number of consecutive steps sharing identical imputation reference segments
    #[arg(
        long,
        default_value_t = 7,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Imputation"
    )]
    pub imp_nsteps: usize,

    /// Stage 2 imputation IBS state selection algorithm (`step` or `pbwt`)
    #[arg(
        long,
        value_enum,
        default_value_t = CliImpIbsMode::Pbwt,
        value_name = "MODE",
        hide = true,
        help_heading = "Imputation"
    )]
    pub imp_ibs: CliImpIbsMode,

    /// Maximum cluster diameter in cM for reference marker clustering (0 = exact per-marker HMM)
    #[arg(
        long,
        default_value_t = 0.0,
        value_parser = parse_nonneg_f32,
        value_name = "cM",
        hide = true,
        help_heading = "Imputation"
    )]
    pub cluster: f32,

    // ── Genotype Likelihoods (GL) ────────────────────────────────────────────
    /// Build reference-guided haplotype-cluster DAG in --gl mode
    #[arg(long, help_heading = "Genotype Likelihoods (GL)")]
    pub gl_ref_dag: bool,

    /// Allele miscall error rate for GL HMM emission probabilities
    #[arg(
        long,
        default_value_t = 0.0001,
        value_parser = parse_nonneg_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_err: f32,

    /// Maximum genotype likelihood ratio clamp for input PL/GL fields
    #[arg(
        long,
        default_value_t = 5000.0,
        value_parser = parse_maxlr_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub maxlr: f32,

    /// GL sliding window length in markers
    #[arg(
        long,
        default_value_t = 100_000,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_window: usize,

    /// GL window overlap length in markers
    #[arg(
        long,
        default_value_t = 3_000,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_overlap: usize,

    /// Number of GL DAG burn-in iterations
    #[arg(
        long,
        default_value_t = 5,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_burnin_its: usize,

    /// Number of GL DAG phasing iterations
    #[arg(
        long,
        default_value_t = 5,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_phase_its: usize,

    /// Number of GL recombination HMM iterations
    #[arg(
        long,
        alias = "niterations",
        default_value_t = 5,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub gl_niterations: usize,

    /// Number of haplotype pairs sampled per GL iteration
    #[arg(
        long,
        default_value_t = 4,
        value_parser = parse_pos_usize,
        value_name = "INT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub nsamples: usize,

    /// Haplotype-cluster DAG merge scale parameter
    #[arg(
        long,
        default_value_t = 0.8,
        value_parser = parse_pos_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub modelscale: f32,

    /// Genetic map scale factor for GL recombination rate
    #[arg(
        long,
        default_value_t = 1.0,
        value_parser = parse_pos_f32,
        value_name = "FLOAT",
        hide = true,
        help_heading = "Genotype Likelihoods (GL)"
    )]
    pub mapscale: f32,

    // ── Filtering & PLINK ────────────────────────────────────────────────────
    /// Minimum dosage R-squared (DR2) filter for output sites
    #[arg(
        long,
        default_value_t = 0.0,
        value_parser = parse_prob_f32,
        value_name = "FLOAT",
        help_heading = "Filtering & PLINK"
    )]
    pub min_dr2: f32,

    /// Minimum minor allele frequency (MAF) filter for output sites
    #[arg(
        long,
        default_value_t = 0.0,
        value_parser = parse_maf_f32,
        value_name = "FLOAT",
        help_heading = "Filtering & PLINK"
    )]
    pub min_maf: f32,

    /// Minimum posterior genotype probability for PLINK hardcalls (below -> missing)
    #[arg(
        long,
        default_value_t = 0.0,
        value_parser = parse_prob_f32,
        value_name = "FLOAT",
        help_heading = "Filtering & PLINK"
    )]
    pub hardcall_thresh: f32,

    /// Allow unambiguous strand flips during PLINK .bim allele reconciliation
    #[arg(long, help_heading = "Filtering & PLINK")]
    pub allow_strand_flip: bool,

    /// Multiallelic marker policy when emitting PLINK .bed/.pgen output
    #[arg(
        long,
        value_enum,
        default_value_t = CliBedMultiallelic::Skip,
        value_name = "POLICY",
        help_heading = "Filtering & PLINK"
    )]
    pub bed_multiallelic: CliBedMultiallelic,

    // ── Performance & HPC I/O ────────────────────────────────────────────────
    /// Worker thread count (defaults to available logical cores)
    #[arg(
        short = 't',
        long,
        visible_alias = "nthreads",
        value_parser = parse_pos_usize,
        value_name = "INT",
        help_heading = "Performance & HPC I/O"
    )]
    pub threads: Option<usize>,

    /// Process target samples in chunks of N for bounded memory at biobank scale (0 = disable chunking)
    #[arg(
        long,
        default_value_t = crate::core::DEFAULT_SAMPLE_CHUNK,
        value_name = "INT",
        help_heading = "Performance & HPC I/O"
    )]
    pub sample_chunk: usize,

    /// Node-local scratch directory (e.g. $TMPDIR) for chunk shards and PGEN staging
    #[arg(long, value_name = "DIR", help_heading = "Performance & HPC I/O")]
    pub tmp_dir: Option<PathBuf>,

    /// Use Linux O_DIRECT (macOS F_NOCACHE) for large sequential/positional I/O
    #[arg(long, help_heading = "Performance & HPC I/O")]
    pub direct_io: bool,

    /// Page/stripe-aligned I/O buffer size in MiB (1..=256)
    #[arg(
        long,
        default_value_t = 4,
        value_parser = parse_io_buffer_mb,
        value_name = "MiB",
        help_heading = "Performance & HPC I/O"
    )]
    pub io_buffer_mb: usize,

    /// BGZF compression level (1..=9) for .vcf.gz and .bcf output
    #[arg(
        long,
        default_value_t = 4,
        value_parser = clap::value_parser!(u8).range(1..=9),
        value_name = "INT",
        help_heading = "Performance & HPC I/O"
    )]
    pub bgzf_level: u8,

    /// Disable on-the-fly .tbi/.csi index writing alongside .vcf.gz/.bcf output
    #[arg(long, help_heading = "Input / Output")]
    pub no_index: bool,

    /// Write a .csi index (instead of .tbi) for .vcf.gz output
    #[arg(long, conflicts_with = "no_index", help_heading = "Input / Output")]
    pub csi: bool,

    /// Optional per-cluster retained state cap in CsrStateProbs (0 = uncapped)
    #[arg(long, value_name = "INT", hide = true, help_heading = "Performance & HPC I/O")]
    pub max_state_probs: Option<usize>,

    /// Target WindowStateProbs memory budget in GiB for zero-shard sub-window streaming
    /// (default: ~65% of SLURM/cgroup job RAM or ~50% of host RAM, min 4 GiB; 0 = unlimited)
    #[arg(
        long,
        value_parser = parse_nonneg_f32,
        value_name = "FLOAT",
        help_heading = "Performance & HPC I/O"
    )]
    pub imp_state_mem_gb: Option<f32>,

    // ── Diagnostics ──────────────────────────────────────────────────────────
    /// Enable verbose debug logging (per-chunk, seek, and I/O details)
    #[arg(short = 'v', long, conflicts_with = "quiet", help_heading = "Diagnostics")]
    pub verbose: bool,

    /// Suppress informational progress logs (warnings and errors only)
    #[arg(short = 'q', long, conflicts_with = "verbose", help_heading = "Diagnostics")]
    pub quiet: bool,

    /// Emit subsystem wall-clock profile JSON and summary to stderr
    #[arg(long, help_heading = "Diagnostics")]
    pub profile: bool,
}

impl CliArgs {
    /// Converts parsed `CliArgs` into a validated [`Config`], interning `--chrom` if present.
    #[optimize(size)]
    pub fn into_config(self, chrom_ids: &mut ChromIds) -> Result<Config> {
        let mut cfg = Config::default();

        cfg.threads = self.threads.unwrap_or(cfg.threads);

        cfg.gt = self.gt;
        cfg.bed = self.bed;
        cfg.gl = self.gl;
        cfg.ref_panel = self.ref_panel;
        cfg.map = self.map;
        cfg.out = self.out;
        cfg.out_format = match self.out_format {
            Some(fmt) => fmt.into(),
            None => {
                let lower = cfg.out.to_ascii_lowercase();
                if lower.ends_with(".pgen") {
                    OutFormat::Pgen
                } else if lower.ends_with(".bed") {
                    OutFormat::Bed
                } else if lower.ends_with(".bcf") {
                    OutFormat::Bcf
                } else if lower.ends_with(".vcf.gz")
                    || lower.ends_with(".vcf.bgz")
                    || lower.ends_with(".vcf")
                {
                    OutFormat::Vcf
                } else if cfg.bed.is_some() {
                    OutFormat::Bed
                } else {
                    OutFormat::Vcf
                }
            }
        };
        if self.pgen_dosages && cfg.out_format == OutFormat::Pgen {
            cfg.out_format = OutFormat::PgenDosage;
        }

        cfg.ped = self.ped;
        let (haploid_regions, haploid_region_files) =
            HaploidRegions::from_specs_with_files(&self.haploid_contigs)?;
        cfg.haploid_regions = haploid_regions;
        cfg.haploid_region_files = haploid_region_files;
        cfg.sex_map = self.sex_map;
        if let Some(chrom_str) = self.chrom {
            cfg.chrom_int = Some(ChromInterval::parse(&chrom_str, chrom_ids)?);
        }
        cfg.exclude_samples = self.exclude_samples;
        cfg.exclude_markers = self.exclude_markers;
        cfg.ap = self.ap;
        cfg.gp = self.gp;
        cfg.keep_info = self.keep_info;

        cfg.ne = self.ne;
        cfg.err = self.err;
        cfg.em = !self.no_em;
        cfg.window = self.window;
        cfg.overlap = self.overlap;
        cfg.window_markers = self.window_markers;
        cfg.buffer = self.buffer;
        cfg.seed = self.seed.unwrap_or(cfg.seed);

        cfg.burnin = self.burnin;
        cfg.iterations = self.iterations;
        cfg.phase_states = self.phase_states;
        cfg.rare = self.rare;
        cfg.step_scale = self.step_scale;
        cfg.initial_lr = self.initial_lr;

        cfg.impute = !self.no_impute;
        cfg.imp_states = self.imp_states;
        cfg.imp_segment = self.imp_segment;
        cfg.imp_step = self.imp_step;
        cfg.imp_nsteps = self.imp_nsteps;
        cfg.imp_ibs_mode = self.imp_ibs.into();
        cfg.cluster = self.cluster;

        cfg.gl_ref_dag = self.gl_ref_dag;
        cfg.gl_err = self.gl_err;
        cfg.maxlr = self.maxlr;
        cfg.gl_window = self.gl_window;
        cfg.gl_overlap = self.gl_overlap;
        cfg.gl_burnin_its = self.gl_burnin_its;
        cfg.gl_phase_its = self.gl_phase_its;
        cfg.gl_niterations = self.gl_niterations;
        cfg.nsamples = self.nsamples;
        cfg.modelscale = self.modelscale;
        cfg.mapscale = self.mapscale;

        cfg.min_dr2 = self.min_dr2;
        cfg.min_maf = self.min_maf;
        cfg.hardcall_thresh = self.hardcall_thresh;
        cfg.allow_strand_flip = self.allow_strand_flip;
        cfg.bed_multiallelic = self.bed_multiallelic.into();

        cfg.sample_chunk = (self.sample_chunk > 0).then_some(self.sample_chunk);
        cfg.tmp_dir = self.tmp_dir;
        cfg.direct_io = self.direct_io;
        cfg.io_buffer_mb = self.io_buffer_mb;
        cfg.bgzf_level = self.bgzf_level;
        cfg.write_index = !self.no_index;
        cfg.csi_index = self.csi;
        cfg.max_state_probs = self.max_state_probs.filter(|&v| v > 0);
        cfg.imp_state_mem_gb = self
            .imp_state_mem_gb
            .unwrap_or_else(|| crate::core::auto_imp_state_mem_gb(cfg.threads));

        cfg.profile = self.profile;

        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    fn parse(args: &[&str]) -> Result<Config> {
        let mut chrom_ids = ChromIds::new();
        let parsed = CliArgs::try_parse_from(std::iter::once("beaglers").chain(args.iter().copied()))?;
        parsed.into_config(&mut chrom_ids)
    }

    #[test]
    fn verify_cli_command_invariants() {
        CliArgs::command().debug_assert();
    }

    #[test]
    fn parses_core_and_hpc_flags_including_ne() {
        let cfg = parse(&[
            "--bed",
            "cohort",
            "--ref",
            "panel.bref3",
            "-o",
            "imputed",
            "--ne",
            "500",
            "-w",
            "1.5",
            "--overlap",
            "0.4",
            "-t",
            "8",
            "--seed",
            "12345",
            "--min-dr2",
            "0.8",
            "--allow-strand-flip",
            "--sample-chunk",
            "10000",
            "--bed-multiallelic",
            "split",
            "--chrom",
            "22:100-5000",
            "--direct-io",
            "--io-buffer-mb",
            "16",
            "--max-state-probs",
            "64",
            "--no-impute",
            "--no-em",
            "--profile",
        ])
        .unwrap();

        assert_eq!(cfg.bed.as_deref(), Some(std::path::Path::new("cohort")));
        assert_eq!(
            cfg.ref_panel.as_deref(),
            Some(std::path::Path::new("panel.bref3"))
        );
        assert_eq!(cfg.out, "imputed");
        assert_eq!(cfg.out_format, OutFormat::Bed);
        assert_eq!(cfg.ne, 500.0);
        assert_eq!(cfg.window, 1.5);
        assert_eq!(cfg.overlap, 0.4);
        assert_eq!(cfg.threads, 8);
        assert_eq!(cfg.seed, 12345);
        assert_eq!(cfg.min_dr2, 0.8);
        assert!(cfg.allow_strand_flip);
        assert_eq!(cfg.sample_chunk, Some(10000));
        assert_eq!(cfg.bed_multiallelic, BedMultiallelic::Split);
        assert_eq!(cfg.chrom_int.unwrap().start, 100);
        assert!(cfg.direct_io);
        assert_eq!(cfg.io_buffer_mb, 16);
        assert_eq!(cfg.max_state_probs, Some(64));
        assert!(!cfg.impute);
        assert!(!cfg.em);
        assert!(cfg.profile);

        let uncapped_cfg = parse(&[
            "--gt",
            "in.vcf.gz",
            "--out",
            "out",
            "--max-state-probs",
            "0",
        ])
        .unwrap();
        assert_eq!(uncapped_cfg.max_state_probs, None);
        assert_eq!(uncapped_cfg.cluster, 0.0);

        let override_cfg = parse(&[
            "--gt",
            "in.vcf.gz",
            "-o",
            "out",
            "--cluster",
            "0.005",
            "--no-em",
        ])
        .unwrap();
        assert_eq!(override_cfg.cluster, 0.005);
        assert!(!override_cfg.em);

        let pbwt_cfg = parse(&[
            "--gt",
            "in.vcf.gz",
            "-o",
            "out",
            "--imp-ibs",
            "pbwt",
        ])
        .unwrap();
        assert_eq!(pbwt_cfg.imp_ibs_mode, ImpIbsMode::Pbwt);
    }

    #[test]
    fn logging_flags_and_out_extension_inference() {
        let mut chrom_ids = ChromIds::new();

        let v = CliArgs::try_parse_from([
            "beaglers", "--gt", "in.vcf", "-o", "out.bed", "--verbose",
        ])
        .unwrap();
        assert!(v.verbose);
        assert!(!v.quiet);
        assert_eq!(v.into_config(&mut chrom_ids).unwrap().out_format, OutFormat::Bed);

        let q = CliArgs::try_parse_from([
            "beaglers", "--bed", "in", "-o", "out.pgen", "--quiet",
        ])
        .unwrap();
        assert!(q.quiet);
        assert!(!q.verbose);
        let q_cfg = q.into_config(&mut chrom_ids).unwrap();
        assert_eq!(q_cfg.out_format, OutFormat::Pgen);

        let pgen_ds = CliArgs::try_parse_from([
            "beaglers", "--bed", "in", "-o", "out.pgen", "--pgen-dosages",
        ])
        .unwrap();
        let ds_cfg = pgen_ds.into_config(&mut chrom_ids).unwrap();
        assert_eq!(ds_cfg.out_format, OutFormat::PgenDosage);

        for fmt_flag in ["pgen-dosages", "pgen-dosage", "pgen-ds"] {
            let f_cfg = parse(&["--bed", "in", "-o", "out", "-F", fmt_flag]).unwrap();
            assert_eq!(f_cfg.out_format, OutFormat::PgenDosage);
        }

        assert!(parse(&["--bed", "in", "-o", "out.pgen", "--pgen-hardcall"]).is_err());
        assert!(parse(&["--bed", "in", "-o", "out", "-F", "pgen-gt"]).is_err());

        let vcf_gz = parse(&["--bed", "in", "-o", "out.vcf.gz"]).unwrap();
        assert_eq!(vcf_gz.out_format, OutFormat::Vcf);
        let vcf_plain = parse(&["--bed", "in", "-o", "out.vcf"]).unwrap();
        assert_eq!(vcf_plain.out_format, OutFormat::Vcf);

        assert_eq!(
            crate::cli::vcf_output_path("out"),
            std::path::PathBuf::from("out.vcf.gz")
        );
        assert_eq!(
            crate::cli::vcf_output_path("out.vcf.gz"),
            std::path::PathBuf::from("out.vcf.gz")
        );
        assert_eq!(
            crate::cli::vcf_output_path("out.vcf"),
            std::path::PathBuf::from("out.vcf")
        );

        assert!(parse(&["--gt", "in.vcf", "-o", "out", "-v", "-q"]).is_err());
    }

    #[test]
    fn seed_defaults_to_device_random_and_respects_explicit_choice() {
        let seeds: std::collections::HashSet<u64> = (0..8)
            .map(|_| parse(&["--gt", "in.vcf.gz", "--out", "imputed"]).unwrap().seed)
            .collect();
        assert!(seeds.len() > 1, "expected device-random seeds across default parses");

        for &explicit in &[0u64, 12345, u64::MAX] {
            let s = explicit.to_string();
            let cfg = parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--seed", &s]).unwrap();
            assert_eq!(cfg.seed, explicit);
        }
    }

    #[test]
    fn rejects_missing_or_conflicting_inputs() {
        assert!(parse(&["--gt", "in.vcf.gz"]).is_err());
        assert!(parse(&["--out", "imputed"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--bed", "cohort", "--out", "imputed"]).is_err());
        assert!(parse(&["--gtgl", "in.vcf.gz", "--out", "out"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--seed", "-1"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--ne", "0"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--io-buffer-mb", "512"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--bgzf-level", "0"]).is_err());
        assert!(parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--bgzf-level", "10"]).is_err());
    }

    #[test]
    fn bgzf_level_defaults_and_bounds() {
        let def = parse(&["--gt", "in.vcf.gz", "--out", "imputed"]).unwrap();
        assert_eq!(def.bgzf_level, 4);
        assert_eq!(def.sample_chunk, Some(crate::core::DEFAULT_SAMPLE_CHUNK));
        let off = parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--sample-chunk", "0"]).unwrap();
        assert_eq!(off.sample_chunk, None);
        let custom = parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--sample-chunk", "50000"]).unwrap();
        assert_eq!(custom.sample_chunk, Some(50_000));
        let low = parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--bgzf-level", "1"]).unwrap();
        assert_eq!(low.bgzf_level, 1);
        let high = parse(&["--gt", "in.vcf.gz", "--out", "imputed", "--bgzf-level", "9"]).unwrap();
        assert_eq!(high.bgzf_level, 9);
    }

    #[test]
    fn haploid_flags_parse_without_polluting_chrom_ids() {
        let mut chrom_ids = ChromIds::new();
        let parsed = CliArgs::try_parse_from([
            "beaglers",
            "--gt",
            "in.vcf.gz",
            "--out",
            "out",
            "--haploid-contigs",
            "Y,X,X:1-200000:par",
            "--sex-map",
            "targ.sex,ref.sex",
        ])
        .unwrap();
        let cfg = parsed.into_config(&mut chrom_ids).unwrap();
        assert!(chrom_ids.is_empty());
        assert!(cfg.haploid_regions.has_any_configured());
        assert!(cfg.haploid_regions.is_empty());
        assert_eq!(
            cfg.sex_map,
            vec![PathBuf::from("targ.sex"), PathBuf::from("ref.sex")]
        );

        assert!(
            parse(&[
                "--gt",
                "in.vcf.gz",
                "--out",
                "out",
                "--haploid-contigs",
                "X:1-1000:par",
            ])
            .is_err()
        );
        assert!(
            parse(&[
                "--gt",
                "in.vcf.gz",
                "--out",
                "out",
                "--haploid-contigs",
                "missing_regions.tsv",
            ])
            .is_err()
        );
        for removed in [
            ["--par", "X:1-1000"],
            ["--par-regions", "X:1-1000"],
            ["--haploid-file", "regions.tsv"],
            ["--haploid-bed", "regions.tsv"],
            ["--haploid-regions", "X"],
            ["--ref-sex-map", "ref.sex"],
            ["--haploid-samples", "males.txt"],
        ] {
            assert!(
                parse(&["--gt", "in.vcf.gz", "--out", "out", removed[0], removed[1]]).is_err(),
                "removed flag {} should be rejected",
                removed[0]
            );
        }
    }

    #[test]
    fn keep_info_flag_and_alias_parse() {
        let def = parse(&["--gt", "in.vcf.gz", "--out", "out"]).unwrap();
        assert!(!def.keep_info);
        let on = parse(&["--gt", "in.vcf.gz", "--out", "out", "--keep-info"]).unwrap();
        assert!(on.keep_info);
        let alias = parse(&["--gt", "in.vcf.gz", "--out", "out", "--propagate-info"]).unwrap();
        assert!(alias.keep_info);
    }
}
