//! Configuration and CLI parameter parsing supporting both Beagle `key=value`
//! syntax and standard `--flag value` CLI syntax.

use crate::marker::{ChromIds, ChromInterval};
use anyhow::{Result, bail};
use std::path::PathBuf;

/// Output file format for imputed/phased genotypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutFormat {
    Vcf,
    Bed,
    Pgen,
    PgenHardcall,
}

impl OutFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "vcf" | "vcf.gz" => Ok(Self::Vcf),
            "bed" => Ok(Self::Bed),
            "pgen" => Ok(Self::Pgen),
            "pgen-gt" | "pgen-hardcall" | "pgen-hc" | "pgen_gt" | "pgen_hardcall" | "pgen_hc" => {
                Ok(Self::PgenHardcall)
            }
            _ => bail!("invalid out-format '{s}': expected bed, vcf, pgen, or pgen-gt"),
        }
    }
}

/// Policy for handling multiallelic sites when writing PLINK1 `.bed` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BedMultiallelic {
    Skip,
    Split,
}

impl BedMultiallelic {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "skip" => Ok(Self::Skip),
            "split" => Ok(Self::Split),
            _ => bail!("invalid bed-multiallelic '{s}': expected skip or split"),
        }
    }
}

/// Unified Beagle 5.5 + Beagle 4.1 GL + `beaglers` configuration parameters.
#[derive(Debug, Clone)]
pub struct Config {
    pub raw_args: Vec<String>,
    pub no_nthreads: bool,

    // Data input/output parameters
    pub gt: Option<PathBuf>,
    pub bed: Option<PathBuf>,
    pub gl: Option<PathBuf>,
    pub gtgl: Option<PathBuf>,
    pub ref_panel: Option<PathBuf>,
    pub dag: Option<PathBuf>,
    pub out: String,
    pub out_format: OutFormat,
    pub ped: Option<PathBuf>,
    pub map: Option<PathBuf>,
    pub chrom: Option<String>,
    pub chrom_int: Option<ChromInterval>,
    pub exclude_samples: Option<PathBuf>,
    pub exclude_markers: Option<PathBuf>,
    pub truth: Option<PathBuf>,

    // Beagle 5.5 phasing parameters
    pub burnin: usize,
    pub iterations: usize,
    pub initial_lr: f32,
    pub phase_states: usize,
    pub step_scale: f32,
    pub rare: f32,

    // Beagle 5.5 imputation parameters
    pub impute: bool,
    pub imp_states: usize,
    pub imp_segment: f32,
    pub imp_step: f32,
    pub imp_nsteps: usize,
    pub cluster: f32,
    pub ap: bool,
    pub gp: bool,

    // General Beagle 5.5 parameters
    pub em: bool,
    pub ne: f32,
    /// `None` means data-dependent `li_stephens_p_mismatch(n_haps)`.
    pub err: Option<f32>,
    pub window: f32,
    pub window_markers: usize,
    pub overlap: f32,
    pub buffer: f32,
    pub seed: i64,
    pub nthreads: usize,

    // Beagle 4.1 GL parameters
    pub maxlr: f32,
    pub lowmem: bool,
    pub gl_burnin_its: usize,
    pub gl_phase_its: usize,
    pub gl_niterations: usize,
    pub nsamples: usize,
    pub modelscale: f32,
    pub gl_ne: f32,
    pub gl_err: f32,
    pub gprobs: bool,
    pub mapscale: f32,
    pub gl_window: usize,
    pub gl_overlap: usize,

    // beaglers-specific QC, PLINK, scaling & testing parameters
    pub min_dr2: f32,
    pub min_maf: f32,
    pub hardcall_thresh: f32,
    pub allow_strand_flip: bool,
    pub bed_multiallelic: BedMultiallelic,
    pub gl_ref_dag: bool,
    pub sample_chunk: Option<usize>,
    pub tmp_dir: Option<PathBuf>,
    pub max_state_probs: Option<usize>,
    pub pgen_hardcall: bool,
    pub direct_io: bool,
    pub io_buffer_mb: usize,
    pub java_rng: bool,
    pub exact: bool,
    pub profile: bool,
}

/// Alias matching Beagle Java's `Par` class name.
pub type Par = Config;

impl Default for Config {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            raw_args: Vec::new(),
            no_nthreads: true,
            gt: None,
            bed: None,
            gl: None,
            gtgl: None,
            ref_panel: None,
            dag: None,
            out: String::new(),
            out_format: OutFormat::Vcf,
            ped: None,
            map: None,
            chrom: None,
            chrom_int: None,
            exclude_samples: None,
            exclude_markers: None,
            truth: None,

            // Exact Beagle 5.5 defaults
            burnin: 3,
            iterations: 12,
            initial_lr: 100_000.0,
            phase_states: 280,
            step_scale: 3.0,
            rare: 0.002,
            impute: true,
            imp_states: 1600,
            imp_segment: 6.0,
            imp_step: 0.1,
            imp_nsteps: 7,
            cluster: 0.005,
            ap: false,
            gp: false,
            em: true,
            ne: 100_000.0,
            err: None,
            window: 40.0,
            window_markers: 4_000_000,
            overlap: 2.0,
            buffer: 1.0,
            seed: -99999,
            nthreads: default_threads,

            // Exact Beagle 4.1 GL defaults
            maxlr: 5000.0,
            lowmem: true,
            gl_burnin_its: 5,
            gl_phase_its: 5,
            gl_niterations: 5,
            nsamples: 4,
            modelscale: 0.8,
            gl_ne: 1_000_000.0,
            gl_err: 0.0001,
            gprobs: false,
            mapscale: 1.0,
            gl_window: 50_000,
            gl_overlap: 3_000,

            // beaglers extensions
            min_dr2: 0.0,
            min_maf: 0.0,
            hardcall_thresh: 0.0,
            allow_strand_flip: false,
            bed_multiallelic: BedMultiallelic::Skip,
            gl_ref_dag: false,
            sample_chunk: None,
            tmp_dir: None,
            max_state_probs: None,
            pgen_hardcall: false,
            direct_io: false,
            io_buffer_mb: 4,
            java_rng: true,
            exact: false,
            profile: false,
        }
    }
}

impl Config {
    /// Exact Li & Stephens mismatch probability approximation from
    /// `beagle5/main/Par.java:liStephensPMismatch`.
    #[inline]
    pub fn li_stephens_p_mismatch(n_haps: usize) -> f32 {
        assert!(n_haps > 0, "n_haps must be positive");
        let theta = 1.0_f64 / ((n_haps as f64).ln() + 0.5);
        (theta / (2.0 * (theta + n_haps as f64))) as f32
    }

    /// Returns configured `err` if explicitly set, otherwise `li_stephens_p_mismatch(n_haps)`.
    #[inline]
    pub fn err(&self, n_haps: usize) -> f32 {
        match self.err {
            Some(e) if e >= 0.0 => e,
            _ => Self::li_stephens_p_mismatch(n_haps),
        }
    }

    /// Parses mixed Beagle `key=value` and `--flag [value]` CLI arguments.
    pub fn parse_args<S: AsRef<str>>(args: &[S], chrom_ids: &mut ChromIds) -> Result<Self> {
        let mut cfg = Self {
            raw_args: args.iter().map(|s| s.as_ref().to_owned()).collect(),
            ..Self::default()
        };
        let mut out_format_explicit = false;
        let mut i = 0;
        while i < args.len() {
            let arg = args[i].as_ref();
            let (key, val_opt) = if let Some(rest) = arg.strip_prefix("--") {
                if let Some((k, v)) = rest.split_once('=') {
                    (k, Some(v))
                } else if Self::is_bool_flag_without_value(rest, args.get(i + 1).map(|s| s.as_ref()))
                {
                    (rest, Some("true"))
                } else {
                    i += 1;
                    let v = args
                        .get(i)
                        .ok_or_else(|| anyhow::anyhow!("missing value for --{rest}"))?
                        .as_ref();
                    (rest, Some(v))
                }
            } else if let Some((k, v)) = arg.split_once('=') {
                (k, Some(v))
            } else {
                bail!("unrecognized CLI argument (expected key=value or --flag): {arg}");
            };

            let val = val_opt.unwrap();
            cfg.apply_kv(key, val, chrom_ids, &mut out_format_explicit)?;
            i += 1;
        }
        if !out_format_explicit && cfg.bed.is_some() {
            cfg.out_format = OutFormat::Bed;
        }
        if cfg.pgen_hardcall && cfg.out_format == OutFormat::Pgen {
            cfg.out_format = OutFormat::PgenHardcall;
        }
        if cfg.out_format == OutFormat::PgenHardcall {
            cfg.pgen_hardcall = true;
        }
        if cfg.exact {
            cfg.java_rng = true;
        }
        Ok(cfg)
    }

    fn is_bool_flag_without_value(key: &str, next: Option<&str>) -> bool {
        let is_bool_key = matches!(
            key,
            "impute"
                | "ap"
                | "gp"
                | "em"
                | "lowmem"
                | "gprobs"
                | "allow-strand-flip"
                | "allow_strand_flip"
                | "gl-ref-dag"
                | "gl_ref_dag"
                | "pgen-hardcall"
                | "pgen_hardcall"
                | "direct-io"
                | "direct_io"
                | "java-rng"
                | "java_rng"
                | "exact"
                | "profile"
        );
        if !is_bool_key {
            return false;
        }
        match next {
            None => true,
            Some(n) => {
                let lower = n.to_ascii_lowercase();
                lower != "true" && lower != "false"
            }
        }
    }

    fn apply_kv(
        &mut self,
        key: &str,
        val: &str,
        chrom_ids: &mut ChromIds,
        out_format_explicit: &mut bool,
    ) -> Result<()> {
        match key {
            "gt" => self.gt = Some(PathBuf::from(val)),
            "bed" => self.bed = Some(PathBuf::from(val)),
            "gl" => self.gl = Some(PathBuf::from(val)),
            "gtgl" => self.gtgl = Some(PathBuf::from(val)),
            "ref" => self.ref_panel = Some(PathBuf::from(val)),
            "dag" => self.dag = Some(PathBuf::from(val)),
            "out" => self.out = val.to_owned(),
            "out-format" | "out_format" => {
                self.out_format = OutFormat::parse(val)?;
                *out_format_explicit = true;
            }
            "ped" => self.ped = Some(PathBuf::from(val)),
            "map" => self.map = Some(PathBuf::from(val)),
            "chrom" => {
                self.chrom = Some(val.to_owned());
                self.chrom_int = Some(ChromInterval::parse(val, chrom_ids)?);
            }
            "excludesamples" | "exclude-samples" | "exclude_samples" => {
                self.exclude_samples = Some(PathBuf::from(val))
            }
            "excludemarkers" | "exclude-markers" | "exclude_markers" => {
                self.exclude_markers = Some(PathBuf::from(val))
            }
            "truth" => self.truth = Some(PathBuf::from(val)),

            "burnin" => self.burnin = parse_usize_min(key, val, 1)?,
            "iterations" => self.iterations = parse_usize_min(key, val, 1)?,
            "initial-lr" | "initial_lr" => self.initial_lr = parse_f32_range(key, val, 1.0, f32::MAX)?,
            "phase-states" | "phase_states" => self.phase_states = parse_usize_min(key, val, 1)?,
            "step-scale" | "step_scale" => {
                self.step_scale = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?
            }
            "rare" => self.rare = parse_f32_range(key, val, f32::MIN_POSITIVE, 0.5)?,

            "impute" => self.impute = parse_bool(key, val)?,
            "imp-states" | "imp_states" => self.imp_states = parse_usize_min(key, val, 1)?,
            "imp-segment" | "imp_segment" => {
                self.imp_segment = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?
            }
            "imp-step" | "imp_step" => {
                self.imp_step = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?
            }
            "imp-nsteps" | "imp_nsteps" => self.imp_nsteps = parse_usize_min(key, val, 1)?,
            "cluster" => self.cluster = parse_f32_range(key, val, 0.0, f32::MAX)?,
            "ap" => self.ap = parse_bool(key, val)?,
            "gp" => self.gp = parse_bool(key, val)?,

            "em" => self.em = parse_bool(key, val)?,
            "ne" => self.ne = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?,
            "err" => {
                let v = parse_f32_range(key, val, 0.0, f32::MAX)?;
                self.err = Some(v);
            }
            "window" => self.window = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?,
            "window-markers" | "window_markers" => {
                self.window_markers = parse_usize_min(key, val, 100_000)?
            }
            "overlap" => self.overlap = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?,
            "buffer" => self.buffer = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?,
            "seed" => {
                self.seed = val
                    .parse::<i64>()
                    .map_err(|_| anyhow::anyhow!("invalid {key}='{val}'"))?;
            }
            "nthreads" => {
                let n = parse_usize_min(key, val, 1)?;
                self.nthreads = n;
                self.no_nthreads = false;
            }

            // Beagle 4.1 GL parameters
            "maxlr" => self.maxlr = parse_f32_range(key, val, 1.1, f32::MAX)?,
            "lowmem" => self.lowmem = parse_bool(key, val)?,
            "gl-burnin-its" | "gl_burnin_its" => {
                self.gl_burnin_its = parse_usize_min(key, val, 1)?
            }
            "gl-phase-its" | "gl_phase_its" => {
                self.gl_phase_its = parse_usize_min(key, val, 1)?
            }
            "niterations" | "gl-niterations" | "gl_niterations" => {
                self.gl_niterations = parse_usize_min(key, val, 0)?
            }
            "nsamples" => self.nsamples = parse_usize_min(key, val, 1)?,
            "modelscale" => {
                self.modelscale = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?
            }
            "gl-ne" | "gl_ne" => {
                self.gl_ne = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?
            }
            "gl-err" | "gl_err" => self.gl_err = parse_f32_range(key, val, 0.0, f32::MAX)?,
            "gprobs" => self.gprobs = parse_bool(key, val)?,
            "mapscale" => self.mapscale = parse_f32_range(key, val, f32::MIN_POSITIVE, f32::MAX)?,
            "gl-window" | "gl_window" => self.gl_window = parse_usize_min(key, val, 1)?,
            "gl-overlap" | "gl_overlap" => self.gl_overlap = parse_usize_min(key, val, 0)?,

            // beaglers extensions
            "min-dr2" | "min_dr2" => self.min_dr2 = parse_f32_range(key, val, 0.0, 1.0)?,
            "min-maf" | "min_maf" => self.min_maf = parse_f32_range(key, val, 0.0, 0.5)?,
            "hardcall-thresh" | "hardcall_thresh" => {
                self.hardcall_thresh = parse_f32_range(key, val, 0.0, 1.0)?
            }
            "allow-strand-flip" | "allow_strand_flip" => {
                self.allow_strand_flip = parse_bool(key, val)?
            }
            "bed-multiallelic" | "bed_multiallelic" => {
                self.bed_multiallelic = BedMultiallelic::parse(val)?
            }
            "gl-ref-dag" | "gl_ref_dag" => self.gl_ref_dag = parse_bool(key, val)?,
            "sample-chunk" | "sample_chunk" => {
                self.sample_chunk = Some(parse_usize_min(key, val, 1)?)
            }
            "tmp-dir" | "tmp_dir" => self.tmp_dir = Some(PathBuf::from(val)),
            "max-state-probs" | "max_state_probs" => {
                self.max_state_probs = parse_opt_cap(key, val)?;
            }
            "pgen-hardcall" | "pgen_hardcall" => self.pgen_hardcall = parse_bool(key, val)?,
            "direct-io" | "direct_io" => self.direct_io = parse_bool(key, val)?,
            "io-buffer-mb" | "io_buffer_mb" => {
                let v = parse_usize_min(key, val, 1)?;
                if v > 256 {
                    bail!("{key} must be in [1, 256] MiB, got {v}");
                }
                self.io_buffer_mb = v;
            }
            "java-rng" | "java_rng" => self.java_rng = parse_bool(key, val)?,
            "exact" => self.exact = parse_bool(key, val)?,
            "profile" => self.profile = parse_bool(key, val)?,

            other => bail!("unknown parameter: {other}"),
        }
        Ok(())
    }
}

fn parse_bool(key: &str, val: &str) -> Result<bool> {
    match val.to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => bail!("invalid boolean for {key}: '{val}'"),
    }
}

fn parse_usize_min(key: &str, val: &str, min: usize) -> Result<usize> {
    let v = val
        .parse::<usize>()
        .map_err(|_| anyhow::anyhow!("invalid integer for {key}: '{val}'"))?;
    if v < min {
        bail!("{key} must be >= {min}, got {v}");
    }
    Ok(v)
}

fn parse_opt_cap(key: &str, val: &str) -> Result<Option<usize>> {
    if val.eq_ignore_ascii_case("none") {
        return Ok(None);
    }
    let v = val
        .parse::<usize>()
        .map_err(|_| anyhow::anyhow!("invalid integer for {key}: '{val}'"))?;
    Ok(if v == 0 { None } else { Some(v) })
}

fn parse_f32_range(key: &str, val: &str, min: f32, max: f32) -> Result<f32> {
    let v = val
        .parse::<f32>()
        .map_err(|_| anyhow::anyhow!("invalid float for {key}: '{val}'"))?;
    if !v.is_finite() || v < min || v > max {
        bail!("{key} must be in [{min}, {max}], got {v}");
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_values_match_beagle5_and_beagle4() {
        let cfg = Config::default();
        assert_eq!(cfg.burnin, 3);
        assert_eq!(cfg.iterations, 12);
        assert_eq!(cfg.initial_lr, 100_000.0);
        assert_eq!(cfg.phase_states, 280);
        assert_eq!(cfg.step_scale, 3.0);
        assert_eq!(cfg.rare, 0.002);
        assert!(cfg.impute);
        assert_eq!(cfg.imp_states, 1600);
        assert_eq!(cfg.imp_segment, 6.0);
        assert_eq!(cfg.imp_step, 0.1);
        assert_eq!(cfg.imp_nsteps, 7);
        assert_eq!(cfg.cluster, 0.005);
        assert!(cfg.em);
        assert_eq!(cfg.ne, 100_000.0);
        assert_eq!(cfg.window, 40.0);
        assert_eq!(cfg.window_markers, 4_000_000);
        assert_eq!(cfg.overlap, 2.0);
        assert_eq!(cfg.buffer, 1.0);
        assert_eq!(cfg.seed, -99999);

        assert_eq!(cfg.maxlr, 5000.0);
        assert!(cfg.lowmem);
        assert_eq!(cfg.gl_burnin_its, 5);
        assert_eq!(cfg.gl_phase_its, 5);
        assert_eq!(cfg.gl_niterations, 5);
        assert_eq!(cfg.nsamples, 4);
        assert_eq!(cfg.modelscale, 0.8);
        assert_eq!(cfg.gl_ne, 1_000_000.0);
        assert_eq!(cfg.gl_err, 0.0001);
        assert_eq!(cfg.bed_multiallelic, BedMultiallelic::Skip);
        assert!(cfg.java_rng);
        assert!(!cfg.exact);
        assert_eq!(cfg.max_state_probs, None);
    }

    #[test]
    fn li_stephens_mismatch_formula() {
        let p = Config::li_stephens_p_mismatch(1000);
        let expected = {
            let theta = 1.0 / (1000.0f64.ln() + 0.5);
            (theta / (2.0 * (theta + 1000.0))) as f32
        };
        assert!((p - expected).abs() < 1e-9);
    }

    #[test]
    fn parses_mixed_beagle_kv_and_gnu_flags() {
        let mut chrom_ids = ChromIds::new();
        let args = [
            "bed=cohort",
            "--ref",
            "panel.bref3",
            "--out=imputed",
            "window=1.5",
            "overlap=0.4",
            "--min-dr2",
            "0.8",
            "--allow-strand-flip",
            "--java-rng",
            "--sample-chunk",
            "10000",
            "--bed-multiallelic",
            "split",
            "chrom=22:100-5000",
        ];
        let cfg = Config::parse_args(&args, &mut chrom_ids).unwrap();
        assert_eq!(cfg.bed.as_deref(), Some(std::path::Path::new("cohort")));
        assert_eq!(
            cfg.ref_panel.as_deref(),
            Some(std::path::Path::new("panel.bref3"))
        );
        assert_eq!(cfg.out, "imputed");
        assert_eq!(cfg.out_format, OutFormat::Bed);
        assert_eq!(cfg.window, 1.5);
        assert_eq!(cfg.overlap, 0.4);
        assert_eq!(cfg.min_dr2, 0.8);
        assert!(cfg.allow_strand_flip);
        assert!(cfg.java_rng);
        assert_eq!(cfg.sample_chunk, Some(10000));
        assert_eq!(cfg.bed_multiallelic, BedMultiallelic::Split);
        assert_eq!(cfg.chrom_int.unwrap().start, 100);

        let exact_cfg = Config::parse_args(&["--java-rng", "false", "--exact", "--profile"], &mut chrom_ids).unwrap();
        assert!(exact_cfg.exact);
        assert!(exact_cfg.java_rng);
        assert!(exact_cfg.profile);
        let prof_kv = Config::parse_args(&["profile=true"], &mut chrom_ids).unwrap();
        assert!(prof_kv.profile);
        let prof_false = Config::parse_args(&["--profile", "false"], &mut chrom_ids).unwrap();
        assert!(!prof_false.profile);

        let cap_cfg = Config::parse_args(&["--max-state-probs", "64"], &mut chrom_ids).unwrap();
        assert_eq!(cap_cfg.max_state_probs, Some(64));
        let uncap_zero = Config::parse_args(&["max-state-probs=0"], &mut chrom_ids).unwrap();
        assert_eq!(uncap_zero.max_state_probs, None);
        let uncap_none = Config::parse_args(&["max_state_probs=none"], &mut chrom_ids).unwrap();
        assert_eq!(uncap_none.max_state_probs, None);

        assert!(!uncap_none.direct_io);
        assert_eq!(uncap_none.io_buffer_mb, 4);
        let dio = Config::parse_args(&["--direct-io", "--io-buffer-mb", "8"], &mut chrom_ids).unwrap();
        assert!(dio.direct_io);
        assert_eq!(dio.io_buffer_mb, 8);
    }
}
