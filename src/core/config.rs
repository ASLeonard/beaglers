//! Pure configuration domain types (`Config`, `OutFormat`, `BedMultiallelic`, `ImpIbsMode`)
//! for `beaglers`. CLI flag parsing lives in `crate::cli`.

use crate::core::marker::{ChromInterval, HaploidRegions};
use anyhow::{Result, bail};
use std::path::PathBuf;

/// Default `--sample-chunk` size to keep biobank-scale unphased phasing and sharding bounded.
pub const DEFAULT_SAMPLE_CHUNK: usize = 100_000;

/// Combines SLURM allocation env limits, container cgroup limit, and host physical RAM
/// to determine the tightest positive memory cap in bytes and whether it comes from an explicit
/// job/container allocation (`true`) vs shared host physical RAM (`false`).
fn detect_mem_limit_bytes_from(
    slurm_mem_per_node_mb: Option<u64>,
    slurm_mem_per_cpu_mb: Option<u64>,
    slurm_cpus: Option<u64>,
    cgroup_bytes: Option<u64>,
    host_bytes: Option<u64>,
    threads: usize,
) -> (Option<u64>, bool) {
    let slurm_bytes = slurm_mem_per_node_mb
        .filter(|&mb| mb > 0)
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .or_else(|| {
            slurm_mem_per_cpu_mb.filter(|&mb| mb > 0).map(|mb| {
                let cpus = slurm_cpus.filter(|&c| c > 0).unwrap_or(threads.max(1) as u64);
                mb.saturating_mul(cpus).saturating_mul(1024 * 1024)
            })
        });
    let chosen = [
        slurm_bytes.map(|b| (b, true)),
        cgroup_bytes.map(|b| (b, true)),
        host_bytes.map(|b| (b, false)),
    ]
    .into_iter()
    .flatten()
    .filter(|&(b, _)| b > 0)
    .min_by_key(|&(b, is_job)| (b, !is_job));
    match chosen {
        Some((b, is_job)) => (Some(b), is_job),
        None => (None, false),
    }
}

fn budget_gb_from_limit(limit_bytes: Option<u64>, is_job_alloc: bool) -> f32 {
    match limit_bytes {
        Some(bytes) => {
            let gb = (bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            let frac = if is_job_alloc { 0.65 } else { 0.50 };
            ((gb * frac).min((gb - 6.0).max(4.0)).max(4.0)) as f32
        }
        None => 4.0,
    }
}

fn read_cgroup_mem_limit_bytes() -> Option<u64> {
    if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let s = raw.trim();
        if s != "max"
            && let Ok(v) = s.parse::<u64>()
            && v > 0
        {
            return Some(v);
        }
    }
    if let Ok(raw) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        && let Ok(v) = raw.trim().parse::<u64>()
        && v > 0
        && v < (1u64 << 60)
    {
        return Some(v);
    }
    None
}

fn read_host_phys_mem_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        // SAFETY: sysconf with standard POSIX constants does not dereference pointers.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page_size > 0 {
            return (pages as u64).checked_mul(page_size as u64);
        }
    }
    None
}

fn parse_slurm_u64(raw: &str) -> Option<u64> {
    raw.trim().split('(').next()?.trim().parse::<u64>().ok()
}

/// Auto-sizes the Stage 2 `WindowStateProbs` memory budget (~65% of SLURM/cgroup job RAM or
/// ~50% of host RAM, minimum `4.0` GiB; falls back to `4.0` GiB if memory cannot be detected).
pub fn auto_imp_state_mem_gb(threads: usize) -> f32 {
    let env_u64 = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|s| parse_slurm_u64(&s))
    };
    let slurm_cpus = env_u64("SLURM_CPUS_PER_TASK").or_else(|| env_u64("SLURM_CPUS_ON_NODE"));
    let (limit, is_job_alloc) = detect_mem_limit_bytes_from(
        env_u64("SLURM_MEM_PER_NODE"),
        env_u64("SLURM_MEM_PER_CPU"),
        slurm_cpus,
        read_cgroup_mem_limit_bytes(),
        read_host_phys_mem_bytes(),
        threads,
    );
    budget_gb_from_limit(limit, is_job_alloc)
}

/// Output file format for imputed/phased genotypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutFormat {
    Vcf,
    Bcf,
    Bed,
    Pgen,
    PgenDosage,
}

impl OutFormat {
    /// Returns `true` if this output format encodes phased alleles (`0|1` vs `1|0`).
    /// PLINK1 `.bed` and PLINK2 `.pgen` / `.pgen-dosages` (modes `0x02` and `0x10`) encode
    /// unphased 2-bit genotypes and optional diploid dosages (`DS`) without phase bits.
    #[inline]
    pub const fn stores_phase(self) -> bool {
        matches!(self, Self::Vcf | Self::Bcf)
    }
}

impl std::str::FromStr for OutFormat {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "vcf" | "vcf.gz" => Ok(Self::Vcf),
            "bcf" => Ok(Self::Bcf),
            "bed" => Ok(Self::Bed),
            "pgen" => Ok(Self::Pgen),
            "pgen-dosages" | "pgen-dosage" | "pgen-ds" | "pgen_dosages" | "pgen_dosage"
            | "pgen_ds" => Ok(Self::PgenDosage),
            _ => bail!("invalid out-format '{s}': expected bed, vcf, bcf, pgen, or pgen-dosages"),
        }
    }
}

/// Policy for handling multiallelic sites when writing PLINK1 `.bed` output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BedMultiallelic {
    Skip,
    Split,
}

impl std::str::FromStr for BedMultiallelic {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "skip" => Ok(Self::Skip),
            "split" => Ok(Self::Split),
            _ => bail!("invalid bed-multiallelic '{s}': expected skip or split"),
        }
    }
}

/// Stage 2 imputation IBS state selection algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpIbsMode {
    /// Legacy Beagle 5.5 fixed cM step-hashing selection (`CodedSteps` + `ImpIbs`).
    Step,
    /// Reference-only bidirectional PBWT longest-match selection (`RefPbwtIbs`).
    Pbwt,
}

impl std::str::FromStr for ImpIbsMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "step" => Ok(Self::Step),
            "pbwt" => Ok(Self::Pbwt),
            _ => bail!("invalid imp-ibs '{s}': expected step or pbwt"),
        }
    }
}

/// Unified Beagle 5.5 + Beagle 4.1 GL + `beaglers` configuration parameters.
#[derive(Debug, Clone)]
pub struct Config {
    // Data input/output parameters
    pub gt: Option<PathBuf>,
    pub bed: Option<PathBuf>,
    pub gl: Option<PathBuf>,
    pub ref_panel: Option<PathBuf>,
    pub out: String,
    pub out_format: OutFormat,
    pub ped: Option<PathBuf>,
    pub map: Option<PathBuf>,
    pub chrom_int: Option<ChromInterval>,
    pub haploid_regions: HaploidRegions,
    pub haploid_region_files: Vec<PathBuf>,
    pub sex_map: Vec<PathBuf>,
    pub exclude_samples: Option<PathBuf>,
    pub exclude_markers: Option<PathBuf>,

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
    pub imp_ibs_mode: ImpIbsMode,
    pub cluster: f32,
    pub ap: bool,
    pub gp: bool,
    pub keep_info: bool,

    // General Beagle 5.5 parameters
    pub em: bool,
    pub ne: f32,
    /// `None` means data-dependent `li_stephens_p_mismatch(n_ref_haps)`.
    pub err: Option<f32>,
    pub window: f32,
    pub window_markers: usize,
    pub overlap: f32,
    pub buffer: f32,
    pub seed: u64,
    pub threads: usize,

    // GL calling parameters
    pub maxlr: f32,
    pub gl_burnin_its: usize,
    pub gl_phase_its: usize,
    pub gl_niterations: usize,
    pub nsamples: usize,
    pub modelscale: f32,
    pub gl_err: f32,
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
    pub imp_state_mem_gb: f32,
    pub direct_io: bool,
    pub io_buffer_mb: usize,
    pub bgzf_level: u8,
    pub write_index: bool,
    pub csi_index: bool,
    pub profile: bool,
}

impl Default for Config {
    fn default() -> Self {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            gt: None,
            bed: None,
            gl: None,
            ref_panel: None,
            out: String::new(),
            out_format: OutFormat::Vcf,
            ped: None,
            map: None,
            chrom_int: None,
            haploid_regions: HaploidRegions::default(),
            haploid_region_files: Vec::new(),
            sex_map: Vec::new(),
            exclude_samples: None,
            exclude_markers: None,

            // Tuned defaults (PBWT-IBS composite selection + auto-error)
            burnin: 3,
            iterations: 12,
            initial_lr: 100_000.0,
            phase_states: 280,
            step_scale: 3.0,
            rare: 0.002,
            impute: true,
            imp_states: 250,
            imp_segment: 6.0,
            imp_step: 0.1,
            imp_nsteps: 7,
            imp_ibs_mode: ImpIbsMode::Pbwt,
            cluster: 0.0,
            ap: false,
            gp: false,
            keep_info: false,
            em: true,
            ne: 100_000.0,
            err: None,
            window: 40.0,
            window_markers: 4_000_000,
            overlap: 2.0,
            buffer: 1.0,
            seed: crate::core::rng::device_seed(),
            threads: default_threads,

            // GL calling defaults
            maxlr: 5000.0,
            gl_burnin_its: 5,
            gl_phase_its: 5,
            gl_niterations: 5,
            nsamples: 4,
            modelscale: 0.8,
            gl_err: 0.0001,
            mapscale: 1.0,
            gl_window: 100_000,
            gl_overlap: 3_000,

            // beaglers extensions
            min_dr2: 0.0,
            min_maf: 0.0,
            hardcall_thresh: 0.0,
            allow_strand_flip: false,
            bed_multiallelic: BedMultiallelic::Skip,
            gl_ref_dag: false,
            sample_chunk: Some(DEFAULT_SAMPLE_CHUNK),
            tmp_dir: None,
            max_state_probs: None,
            imp_state_mem_gb: auto_imp_state_mem_gb(default_threads),
            direct_io: false,
            io_buffer_mb: 4,
            bgzf_level: 4,
            write_index: true,
            csi_index: false,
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

    /// Returns `true` when target haplotype phasing is required — either because the output
    /// format stores phase (`VCF`/`BCF` or `--ap`), or because Stage 2 haploid imputation (`ImpLS`)
    /// will impute untyped reference markers onto phased target haplotypes.
    #[inline]
    pub fn needs_phased_haps(&self) -> bool {
        self.out_format.stores_phase()
            || self.ap
            || (self.ref_panel.is_some() && self.impute)
    }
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
        assert_eq!(cfg.imp_states, 250);
        assert_eq!(cfg.imp_segment, 6.0);
        assert_eq!(cfg.imp_step, 0.1);
        assert_eq!(cfg.imp_nsteps, 7);
        assert_eq!(cfg.imp_ibs_mode, ImpIbsMode::Pbwt);
        assert_eq!(cfg.err, None);
        assert_eq!(cfg.cluster, 0.0);
        assert!(cfg.em);
        assert_eq!(cfg.ne, 100_000.0);
        assert_eq!(cfg.window, 40.0);
        assert_eq!(cfg.window_markers, 4_000_000);
        assert_eq!(cfg.overlap, 2.0);
        assert_eq!(cfg.buffer, 1.0);
        let default_seeds: std::collections::HashSet<u64> =
            (0..8).map(|_| Config::default().seed).collect();
        assert!(default_seeds.len() > 1);

        assert_eq!(cfg.maxlr, 5000.0);
        assert_eq!(cfg.gl_window, 100_000);
        assert_eq!(cfg.gl_burnin_its, 5);
        assert_eq!(cfg.gl_phase_its, 5);
        assert_eq!(cfg.gl_niterations, 5);
        assert_eq!(cfg.nsamples, 4);
        assert_eq!(cfg.modelscale, 0.8);
        assert_eq!(cfg.gl_err, 0.0001);
        assert_eq!(cfg.bed_multiallelic, BedMultiallelic::Skip);
        assert_eq!(cfg.bgzf_level, 4);
        assert!(cfg.write_index);
        assert!(!cfg.csi_index);
        assert_eq!(cfg.sample_chunk, Some(DEFAULT_SAMPLE_CHUNK));
        assert_eq!(cfg.max_state_probs, None);
        assert!(!cfg.keep_info);
        assert!(cfg.imp_state_mem_gb >= 4.0);
    }

    #[test]
    fn mem_limit_detection_and_budget_clamping() {
        let gib = 1024 * 1024 * 1024_u64;
        // Euler HPC: --cpus-per-task=32, --mem-per-cpu=6144 MB (192 GiB allocation) on 512 GiB host.
        let (lim, is_job) =
            detect_mem_limit_bytes_from(None, Some(6144), Some(32), None, Some(512 * gib), 32);
        assert_eq!((lim, is_job), (Some(192 * gib), true));
        assert!((budget_gb_from_limit(lim, is_job) - 124.8).abs() < 1e-4);

        // Large SLURM allocation scales without artificial 64 GiB cap.
        assert!((budget_gb_from_limit(Some(512 * gib), true) - 332.8).abs() < 1e-4);

        // SLURM_MEM_PER_NODE takes precedence over SLURM_MEM_PER_CPU when both exist.
        assert_eq!(
            detect_mem_limit_bytes_from(
                Some(32 * 1024),
                Some(6144),
                Some(32),
                None,
                Some(512 * gib),
                32
            ),
            (Some(32 * gib), true)
        );
        // Tight container cgroup below host RAM wins and counts as job allocation.
        assert_eq!(
            detect_mem_limit_bytes_from(None, None, None, Some(16 * gib), Some(128 * gib), 8),
            (Some(16 * gib), true)
        );
        // Bare host RAM uses 50% share; small hosts stay >= 4.0 GiB; None falls back to 4.0 GiB.
        assert!((budget_gb_from_limit(Some(24 * gib), false) - 12.0).abs() < 1e-4);
        assert!((budget_gb_from_limit(Some(16 * gib), false) - 8.0).abs() < 1e-4);
        assert_eq!(budget_gb_from_limit(Some(8 * gib), false), 4.0);
        assert_eq!(budget_gb_from_limit(None, false), 4.0);
        assert_eq!(parse_slurm_u64("32(x1)"), Some(32));
        assert_eq!(parse_slurm_u64(" 6144 "), Some(6144));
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
    fn out_format_stores_phase_and_needs_phased_haps() {
        assert!(OutFormat::Vcf.stores_phase());
        assert!(OutFormat::Bcf.stores_phase());
        assert!(!OutFormat::Bed.stores_phase());
        assert!(!OutFormat::Pgen.stores_phase());
        assert!(!OutFormat::PgenDosage.stores_phase());

        for fmt in [OutFormat::Vcf, OutFormat::Bcf] {
            let cfg = Config {
                out_format: fmt,
                ..Config::default()
            };
            assert!(cfg.needs_phased_haps());
        }
        for fmt in [OutFormat::Bed, OutFormat::Pgen, OutFormat::PgenDosage] {
            let mut cfg = Config {
                out_format: fmt,
                ..Config::default()
            };
            assert!(!cfg.needs_phased_haps());
            cfg.ap = true;
            assert!(cfg.needs_phased_haps());
            cfg.ap = false;
            cfg.ref_panel = Some(PathBuf::from("panel.bcf"));
            cfg.impute = true;
            assert!(cfg.needs_phased_haps());
            cfg.impute = false;
            assert!(!cfg.needs_phased_haps());
        }
    }
}
