//! CLI pipeline orchestration for `beaglers`.

pub mod chunked;
#[allow(clippy::module_inception)]
pub mod cli;

pub use cli::CliArgs;

use anyhow::{Context, Result, bail};
use crate::cli::chunked::ChunkAssemblyWriter;
use crate::core::{
    ChromIds, Config, GeneticMap, HaplotypeMatrix, OutFormat, Pedigree, SampleTable, TargetGT,
    Window, genotype_index, profiler,
};
use crate::gl::{
    GenotypeValues, GlPipelineContext, GvSiteScratch, gl_call_unphased_window_with_ctx,
    gl_phase_window_with_ctx,
};
use crate::imp::{EmitStats, impute_window, impute_window_with_gv};
use crate::io::{
    BcfGlReader, BcfRefReader, BcfTargetReader, Bref3Reader, ExcludeFilters, GlRecordIter,
    GlSlidingWindow, ImputedSiteSummary, ImputedWriter, IoOptions, PlinkBedReader, RefGlSlidingWindow,
    RefRecordIter, RefTargSlidingWindow, SharedChromIds, TargSlidingWindow, TargetRecordIter,
    VcfGlReader, VcfHeaderMeta, VcfRefReader, VcfTargetReader, is_bcf_path, load_optional_pedigree,
    new_shared_chrom_ids,
};
use crate::phase::phase_window;
use clap::Parser;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Summary counters returned by a completed `beaglers` pipeline run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunSummary {
    pub windows: usize,
    pub cum_targ_markers: usize,
    pub cum_ref_markers: usize,
    pub stats: EmitStats,
}

/// Parses CLI arguments into a `(Config, SharedChromIds)` pair.
pub fn parse_cli_args<S: AsRef<str>>(args: &[S]) -> Result<(Config, SharedChromIds)> {
    let chrom_ids = new_shared_chrom_ids();
    let parsed =
        CliArgs::try_parse_from(std::iter::once("beaglers").chain(args.iter().map(|s| s.as_ref())))?;
    let cfg = {
        let mut ids = chrom_ids
            .write()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        parsed.into_config(&mut ids)?
    };
    Ok((cfg, chrom_ids))
}

/// Convenience entry point that parses `args` and executes the pipeline.
pub fn run_from_args<S: AsRef<str>>(args: &[S]) -> Result<RunSummary> {
    let (cfg, chrom_ids) = parse_cli_args(args)?;
    run_with_config(cfg, chrom_ids)
}

#[inline]
fn io_options_from_config(cfg: &Config) -> IoOptions {
    IoOptions::new(cfg.direct_io, cfg.io_buffer_mb * 1024 * 1024).with_io_threads(cfg.threads)
}

/// Executes the `beaglers` pipeline for a parsed `Config` and shared `ChromIds`.
pub fn run_with_config(cfg: Config, chrom_ids: SharedChromIds) -> Result<RunSummary> {
    validate_config(&cfg)?;
    let mut prof_session = profiler::ProfileSession::start_with_threads(cfg.profile, cfg.threads);
    let io_opts = io_options_from_config(&cfg);

    let (filters, explicit_map) = {
        let _prof = profiler::guard_window_read();
        let mut filters = ExcludeFilters::from_paths(
            cfg.exclude_samples.as_deref(),
            cfg.exclude_markers.as_deref(),
            cfg.chrom_int,
        )?;
        filters.keep_info = cfg.keep_info;
        let explicit_map = load_explicit_genetic_map(&cfg, &chrom_ids)?;
        (filters, explicit_map)
    };

    let summary = if let Some(ref gt_path) = cfg.gt {
        let gen_map = Arc::new(explicit_map.unwrap_or_default());
        if is_bcf_path(gt_path) {
            let (targ_it, ped, targ_sex_matches) = {
                let _prof = profiler::guard_window_read();
                let mut targ_it = BcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                let targ_sex_matches = apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped, targ_sex_matches)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, &targ_sex_matches, targ_it)?
        } else {
            let (targ_it, ped, targ_sex_matches) = {
                let _prof = profiler::guard_window_read();
                let mut targ_it = VcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                let targ_sex_matches = apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped, targ_sex_matches)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, &targ_sex_matches, targ_it)?
        }
    } else if let Some(ref bed_path) = cfg.bed {
        let (targ_it, gen_map, ped, targ_sex_matches) = {
            let _prof = profiler::guard_window_read();
            let mut targ_it = PlinkBedReader::open_with_io(
                bed_path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                io_opts,
            )?;
            let gen_map = Arc::new(match explicit_map {
                Some(gm) => gm,
                None => targ_it.genetic_map_fallback().unwrap_or_default(),
            });
            let loaded_ped = load_optional_pedigree(cfg.ped.as_deref(), targ_it.samples_mut())?;
            let targ_sex_matches = apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
            let ped = loaded_ped.or_else(|| Some(targ_it.pedigree().clone()));
            (targ_it, gen_map, ped, targ_sex_matches)
        };
        dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, &targ_sex_matches, targ_it)?
    } else if let Some(ref gl_path) = cfg.gl {
        open_gl_reader_and_dispatch(
            &cfg,
            chrom_ids,
            filters,
            explicit_map,
            gl_path,
            io_opts,
        )?
    } else {
        unreachable!("validated in validate_config")
    };
    prof_session.finish();
    Ok(summary)
}

fn validate_config(cfg: &Config) -> Result<()> {
    if cfg.out.is_empty() {
        bail!("missing required --out output prefix");
    }
    let out_path = Path::new(&cfg.out);
    if out_path.is_dir() {
        bail!("--out cannot be a directory: '{}'", cfg.out);
    }
    let n_inputs = usize::from(cfg.gt.is_some())
        + usize::from(cfg.bed.is_some())
        + usize::from(cfg.gl.is_some());
    if n_inputs == 0 {
        bail!("missing target input: specify --gt, --bed, or --gl");
    }
    if n_inputs > 1 {
        bail!("specify only one target input among --gt, --bed, and --gl");
    }
    let is_gl_only = cfg.gl.is_some() && cfg.ref_panel.is_none();
    if is_gl_only {
        if cfg.gl_window == 0 || cfg.gl_overlap >= cfg.gl_window {
            bail!(
                "invalid GL window parameters: gl-window ({}) must be > 0 and > gl-overlap ({})",
                cfg.gl_window,
                cfg.gl_overlap
            );
        }
    } else if cfg.window < 1.1 * cfg.overlap {
        bail!(
            "window ({}) must be at least 1.1 times overlap ({})",
            cfg.window,
            cfg.overlap
        );
    }

    let mut input_paths: Vec<PathBuf> = [
        &cfg.gt,
        &cfg.gl,
        &cfg.ref_panel,
        &cfg.ped,
        &cfg.map,
    ]
    .into_iter()
    .flatten()
    .cloned()
    .collect();
    input_paths.extend(cfg.sex_map.iter().cloned());
    input_paths.extend(cfg.haploid_region_files.iter().cloned());
    if let Some(ref bed_in) = cfg.bed {
        let (bed_p, bim_p, fam_p) = crate::io::plink_bed::resolve_plink_input_paths(bed_in);
        input_paths.push(bed_p);
        input_paths.push(bim_p);
        input_paths.push(fam_p);
    }
    let output_paths: Vec<(&str, PathBuf)> = match cfg.out_format {
        OutFormat::Vcf => vec![("VCF", vcf_output_path(&cfg.out))],
        OutFormat::Bcf => vec![("BCF", bcf_output_path(&cfg.out))],
        OutFormat::Bed => {
            let (bed_out, bim_out, fam_out, _) =
                crate::io::plink_bed::resolve_plink_output_paths(out_path);
            vec![("BED", bed_out), ("BIM", bim_out), ("FAM", fam_out)]
        }
        OutFormat::Pgen | OutFormat::PgenDosage => {
            let (pgen_out, pvar_out, psam_out) =
                crate::io::plink_pgen::resolve_pgen_output_paths(out_path);
            vec![("PGEN", pgen_out), ("PVAR", pvar_out), ("PSAM", psam_out)]
        }
    };
    for (fmt_label, out_file) in &output_paths {
        for input in &input_paths {
            if input == out_file {
                bail!(
                    "{fmt_label} output file equals input file: {}",
                    out_file.display()
                );
            }
        }
    }
    Ok(())
}

fn load_explicit_genetic_map(
    cfg: &Config,
    chrom_ids: &SharedChromIds,
) -> Result<Option<GeneticMap>> {
    let Some(ref map_path) = cfg.map else {
        return Ok(None);
    };
    let mut ids = chrom_ids
        .write()
        .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
    let chrom_filter = cfg.chrom_int.map(|ci| ids.id(ci.chrom_idx).to_owned());
    let gm = GeneticMap::from_optional_file(Some(map_path), &mut ids, chrom_filter.as_deref())?;
    Ok(Some(gm))
}

fn is_bref3_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("bref3"))
}

enum AnyRefReader {
    Bref3(Box<Bref3Reader>),
    Bcf(Box<BcfRefReader>),
    Vcf(Box<VcfRefReader>),
}

impl RefRecordIter for AnyRefReader {
    fn samples(&self) -> &Arc<SampleTable> {
        match self {
            Self::Bref3(r) => r.samples(),
            Self::Bcf(r) => r.samples(),
            Self::Vcf(r) => r.samples(),
        }
    }

    fn samples_mut(&mut self) -> &mut Arc<SampleTable> {
        match self {
            Self::Bref3(r) => r.samples_mut(),
            Self::Bcf(r) => r.samples_mut(),
            Self::Vcf(r) => r.samples_mut(),
        }
    }

    fn set_haploid_regions(&mut self, regions: crate::core::HaploidRegions) {
        match self {
            Self::Bref3(r) => r.set_haploid_regions(regions),
            Self::Bcf(r) => r.set_haploid_regions(regions),
            Self::Vcf(r) => r.set_haploid_regions(regions),
        }
    }

    fn chrom_ids(&self) -> &SharedChromIds {
        match self {
            Self::Bref3(r) => r.chrom_ids(),
            Self::Bcf(r) => r.chrom_ids(),
            Self::Vcf(r) => r.chrom_ids(),
        }
    }

    fn header_meta(&self) -> Option<&VcfHeaderMeta> {
        match self {
            Self::Bref3(r) => r.header_meta(),
            Self::Bcf(r) => r.header_meta(),
            Self::Vcf(r) => r.header_meta(),
        }
    }

    fn next_record(&mut self) -> Result<Option<crate::io::RefMarkerRecord>> {
        match self {
            Self::Bref3(r) => r.next_record(),
            Self::Bcf(r) => r.next_record(),
            Self::Vcf(r) => r.next_record(),
        }
    }
}

fn open_ref_reader(
    ref_path: &Path,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    io_opts: IoOptions,
) -> Result<AnyRefReader> {
    let _prof = profiler::guard_window_read();
    if is_bref3_path(ref_path) {
        Ok(AnyRefReader::Bref3(Box::new(Bref3Reader::open_with_io(
            ref_path, chrom_ids, filters, io_opts,
        )?)))
    } else if is_bcf_path(ref_path) {
        Ok(AnyRefReader::Bcf(Box::new(BcfRefReader::open_with_io(
            ref_path, chrom_ids, filters, io_opts,
        )?)))
    } else {
        Ok(AnyRefReader::Vcf(Box::new(VcfRefReader::open_with_io(
            ref_path, chrom_ids, filters, io_opts,
        )?)))
    }
}

pub(crate) fn apply_config_sex_metadata(
    cfg: &Config,
    samples: &mut Arc<SampleTable>,
) -> Result<Vec<usize>> {
    let allow_zero_on_target = cfg.ref_panel.is_some();
    let mut targ_matches = Vec::with_capacity(cfg.sex_map.len());
    for path in &cfg.sex_map {
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open --sex-map file: {}", path.display()))?;
        let label = path.display().to_string();
        let matched = Arc::make_mut(samples)
            .apply_sex_map_reader_opts(std::io::BufReader::new(file), &label, allow_zero_on_target)
            .with_context(|| format!("failed to parse --sex-map file: {label}"))?;
        targ_matches.push(matched);
    }
    if samples.any_hemizygous() {
        let n_hemi = (0..samples.len())
            .filter(|&s| samples.is_hemizygous(s))
            .count();
        log::info!(
            "Resolved {n_hemi} hemizygous sample(s) out of {} total",
            samples.len()
        );
    }
    Ok(targ_matches)
}

pub(crate) fn apply_ref_config_sex_metadata(
    cfg: &Config,
    ref_it: &mut dyn RefRecordIter,
    targ_sex_matches: &[usize],
) -> Result<()> {
    if cfg.haploid_regions.has_any_configured() {
        ref_it.set_haploid_regions(cfg.haploid_regions.clone());
    }
    let samples = ref_it.samples_mut();
    for (i, path) in cfg.sex_map.iter().enumerate() {
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open --sex-map file: {}", path.display()))?;
        let label = path.display().to_string();
        let ref_matched = Arc::make_mut(samples)
            .apply_sex_map_reader_opts(std::io::BufReader::new(file), &label, true)
            .with_context(|| format!("failed to parse --sex-map file: {label}"))?;
        let targ_matched = targ_sex_matches.get(i).copied().unwrap_or(0);
        if targ_matched + ref_matched == 0 {
            bail!("no target or reference sample IDs matched in --sex-map file {label}");
        }
        if ref_matched > 0 {
            log::info!("Matched {ref_matched} reference sample(s) from --sex-map {label}");
        }
    }
    Ok(())
}

pub(crate) fn resolve_window_config(
    base_cfg: &Config,
    window: &mut Window,
    full_samples: &SampleTable,
    chrom_ids: &ChromIds,
) -> Result<Config> {
    if !base_cfg.haploid_regions.has_any_configured() {
        return Ok(base_cfg.clone());
    }
    let mut win_cfg = base_cfg.clone();
    win_cfg.haploid_regions = base_cfg.haploid_regions.resolve_with_chrom_ids(chrom_ids);
    window.align_pab_splices(&win_cfg.haploid_regions);
    window.prepare_haploid_ref(&win_cfg.haploid_regions)?;
    let (has_haploid_marker, all_fa, all_1n, all_nr, has_x_ref_without_sex) =
        if let Some(ref r) = window.ref_gt {
            let masks = win_cfg.haploid_regions.marker_masks(r.markers());
            let has_hap = masks.haploid.is_some();
            let all_fa = masks.female_absent.as_ref().is_some_and(|&(_, all)| all);
            let all_1n = masks.all_1n.as_ref().is_some_and(|&(_, all)| all);
            let all_nr = masks.non_recombinant.as_ref().is_some_and(|&(_, all)| all);
            let x_unsexed = has_hap
                && !all_fa
                && !all_1n
                && !r.samples().has_explicit_sex_or_ploidy()
                && !r.has_haploid_gt_samples()
                && !r.is_compacted();
            (has_hap, all_fa, all_1n, all_nr, x_unsexed)
        } else if let Some(ref t) = window.targ_gt {
            let masks = win_cfg.haploid_regions.marker_masks(t.markers());
            (
                masks.haploid.is_some(),
                masks.female_absent.as_ref().is_some_and(|&(_, all)| all),
                masks.all_1n.as_ref().is_some_and(|&(_, all)| all),
                masks.non_recombinant.as_ref().is_some_and(|&(_, all)| all),
                false,
            )
        } else if let Some(ref g) = window.targ_gl {
            let masks = win_cfg
                .haploid_regions
                .marker_masks(g.markers_arc().as_ref());
            (
                masks.haploid.is_some(),
                masks.female_absent.as_ref().is_some_and(|&(_, all)| all),
                masks.all_1n.as_ref().is_some_and(|&(_, all)| all),
                masks.non_recombinant.as_ref().is_some_and(|&(_, all)| all),
                false,
            )
        } else {
            (false, false, false, false, false)
        };
    if all_nr {
        window.gen_map = Arc::new(GeneticMap::default());
    }
    if has_x_ref_without_sex {
        static WARNED_UNSEXED_X_REF: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !WARNED_UNSEXED_X_REF.swap(true, std::sync::atomic::Ordering::Relaxed) {
            log::warn!(
                "Reference panel has no matched sex metadata on non-PAR haploid contig(s) (include reference sample IDs in --sex-map); treating reference samples as 2n diploid"
            );
        }
    }
    let requires_sex = has_haploid_marker && !all_1n;
    if requires_sex {
        let span = format_window_span(window, chrom_ids);
        if !full_samples.has_explicit_sex_or_ploidy() && full_samples.is_all_diploid() {
            bail!(
                "--haploid-contigs matched markers in window {span}, but no sample sex metadata was provided (--sex-map or SEX column in --ped / .fam)"
            );
        }
        let unk_targ = full_samples.unknown_diploid_samples();
        if !unk_targ.is_empty() {
            let preview: Vec<&str> = unk_targ.iter().take(5).map(|&s| full_samples.id(s)).collect();
            let suffix = if unk_targ.len() > 5 { ", ..." } else { "" };
            bail!(
                "--haploid-contigs matched sex-differential markers in window {span}, but {} target sample(s) have unknown sex (SEX=0 or unmatched in --sex-map): {}{suffix}; provide their sex in --sex-map or exclude them with --exclude-samples",
                unk_targ.len(),
                preview.join(", ")
            );
        }
        if let Some(ref r) = window.ref_gt
            && r.samples().has_explicit_sex_or_ploidy()
        {
            let unk_ref: Vec<usize> = r
                .samples()
                .unknown_diploid_samples()
                .into_iter()
                .filter(|&s| {
                    if all_fa {
                        !r.is_msy_missing_sample(s)
                    } else {
                        !r.is_haploid_gt_sample(s)
                    }
                })
                .collect();
            if !unk_ref.is_empty() {
                let preview: Vec<&str> = unk_ref
                    .iter()
                    .take(5)
                    .map(|&s| r.samples().id(s))
                    .collect();
                let suffix = if unk_ref.len() > 5 { ", ..." } else { "" };
                bail!(
                    "--haploid-contigs matched sex-differential markers in window {span}, but {} reference sample(s) have unknown sex in a partially matched --sex-map: {}{suffix}; provide all reference sexes in --sex-map or exclude them",
                    unk_ref.len(),
                    preview.join(", ")
                );
            }
        }
    }
    Ok(win_cfg)
}

fn open_gl_reader_and_dispatch(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    explicit_map: Option<GeneticMap>,
    path: &Path,
    io_opts: IoOptions,
) -> Result<RunSummary> {
    let gen_map = Arc::new(explicit_map.unwrap_or_default());
    if is_bcf_path(path) {
        let (gl_it, ped, targ_sex_matches) = {
            let _prof = profiler::guard_window_read();
            let mut gl_it = BcfGlReader::open_with_io(
                path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                cfg.ped.as_deref(),
                cfg.maxlr,
                io_opts,
            )?;
            let targ_sex_matches = apply_config_sex_metadata(cfg, gl_it.samples_mut())?;
            let ped = gl_it.pedigree().cloned();
            (gl_it, ped, targ_sex_matches)
        };
        dispatch_ref_and_run_gl(cfg, chrom_ids, filters, gen_map, ped, &targ_sex_matches, gl_it)
    } else {
        let (gl_it, ped, targ_sex_matches) = {
            let _prof = profiler::guard_window_read();
            let mut gl_it = VcfGlReader::open_with_io(
                path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                cfg.ped.as_deref(),
                cfg.maxlr,
                io_opts,
            )?;
            let targ_sex_matches = apply_config_sex_metadata(cfg, gl_it.samples_mut())?;
            let ped = gl_it.pedigree().cloned();
            (gl_it, ped, targ_sex_matches)
        };
        dispatch_ref_and_run_gl(cfg, chrom_ids, filters, gen_map, ped, &targ_sex_matches, gl_it)
    }
}

fn build_output_header_meta(
    cfg: &Config,
    ref_path: Option<&Path>,
    ref_hdr: Option<&VcfHeaderMeta>,
    targ_hdr: Option<&VcfHeaderMeta>,
) -> Option<Arc<VcfHeaderMeta>> {
    if !cfg.keep_info {
        return None;
    }
    if let Some(p) = ref_path
        && is_bref3_path(p)
    {
        log::warn!(
            "--keep-info is enabled with .bref3 reference panel {}; .bref3 stores only ID and END, so other reference INFO/FILTER/QUAL metadata cannot be propagated (use .vcf.gz or .bcf for full propagation)",
            p.display()
        );
    }
    Some(Arc::new(VcfHeaderMeta::merge_for_output(
        ref_hdr,
        targ_hdr,
        ref_path.is_some(),
    )))
}

fn dispatch_ref_and_run_gt<T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    targ_sex_matches: &[usize],
    targ_it: T,
) -> Result<RunSummary> {
    let io_opts = io_options_from_config(cfg);
    if let Some(ref ref_path) = cfg.ref_panel {
        let mut ref_it = open_ref_reader(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?;
        apply_ref_config_sex_metadata(cfg, &mut ref_it, targ_sex_matches)?;
        let header_meta = build_output_header_meta(
            cfg,
            Some(ref_path),
            ref_it.header_meta(),
            targ_it.header_meta(),
        );
        run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, header_meta, ref_it, targ_it)
    } else {
        let header_meta = build_output_header_meta(cfg, None, None, targ_it.header_meta());
        run_targ_only_pipeline(cfg, chrom_ids, gen_map, ped, header_meta, targ_it)
    }
}

fn dispatch_ref_and_run_gl<G: GlRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    targ_sex_matches: &[usize],
    gl_it: G,
) -> Result<RunSummary> {
    let io_opts = io_options_from_config(cfg);
    if let Some(ref ref_path) = cfg.ref_panel {
        let mut ref_it = open_ref_reader(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?;
        apply_ref_config_sex_metadata(cfg, &mut ref_it, targ_sex_matches)?;
        let header_meta = build_output_header_meta(
            cfg,
            Some(ref_path),
            ref_it.header_meta(),
            gl_it.header_meta(),
        );
        run_ref_gl_pipeline(cfg, chrom_ids, gen_map, ped, header_meta, ref_it, gl_it)
    } else {
        let header_meta = build_output_header_meta(cfg, None, None, gl_it.header_meta());
        run_gl_only_pipeline(cfg, chrom_ids, gen_map, ped, header_meta, gl_it)
    }
}

fn run_window_loop<F>(
    chrom_ids: &SharedChromIds,
    targ_samples: &crate::core::SampleTable,
    mut writer: Box<dyn ImputedWriter>,
    mut next_window: impl FnMut() -> Result<Option<Window>>,
    mut process_window: F,
) -> Result<RunSummary>
where
    F: FnMut(&mut Window, &ChromIds, &mut dyn ImputedWriter) -> Result<EmitStats>,
{
    let mut first_win = next_window()?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(targ_samples, &ids)?;
    }

    let mut summary = RunSummary::default();
    while let Some(mut window) = first_win {
        summary.windows += 1;
        let w_stats = {
            let ids = chrom_ids
                .read()
                .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
            process_window(&mut window, &ids, writer.as_mut())?
        };
        summary.stats.merge(&w_stats);
        first_win = next_window()?;
    }

    writer.finish()?;
    Ok(summary)
}

fn run_ref_targ_pipeline<R: RefRecordIter + 'static, T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    header_meta: Option<Arc<VcfHeaderMeta>>,
    ref_it: R,
    targ_it: T,
) -> Result<RunSummary> {
    let haploid_ctx = cfg
        .haploid_regions
        .has_any_configured()
        .then(|| (cfg.haploid_regions.clone(), Arc::clone(&chrom_ids)));
    let mut sw = {
        let _prof = profiler::guard_window_read();
        RefTargSlidingWindow::new_with_haploid(
            ref_it,
            targ_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
            cfg.impute,
            cfg.allow_strand_flip,
            haploid_ctx,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_ref_targ_chunked(
            cfg,
            &chrom_ids,
            &gen_map,
            header_meta,
            sw,
            chunk_size,
        );
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, false, header_meta)?;
    let mut phased_overlap: Option<Arc<HaplotypeMatrix>> = None;

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            if !win_cfg.haploid_regions.is_empty()
                && let Some(ref mut targ_gt) = window.targ_gt
            {
                targ_gt.sanitize_haploid_regions(&win_cfg.haploid_regions);
            }
            let (phased_targ, next_overlap) =
                phase_or_extract_haps(&win_cfg, &ped_owned, window, phased_overlap.take())?;
            phased_overlap = next_overlap;
            let span = format_window_span(window, ids);
            let do_impute =
                win_cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
            let w_stats = if do_impute {
                impute_window(&win_cfg, window, &phased_targ, ids, w)?
            } else {
                emit_phased_target_window(&win_cfg, window, &phased_targ, win_cfg.impute, ids, w)?
            };
            log::info!(
                "Window {} ({span}): {} target markers, {} reference markers, {} emitted sites",
                window.window_index,
                window.indices.n_targ_markers(),
                window.indices.n_markers(),
                w_stats.emitted_sites
            );
            Ok(w_stats)
        },
    )?;

    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    log::info!(
        "Completed {} window(s): {} target markers, {} reference markers, {} emitted / {} total sites",
        summary.windows,
        summary.cum_targ_markers,
        summary.cum_ref_markers,
        summary.stats.emitted_sites,
        summary.stats.total_sites
    );
    Ok(summary)
}

fn run_targ_only_pipeline<T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    header_meta: Option<Arc<VcfHeaderMeta>>,
    targ_it: T,
) -> Result<RunSummary> {
    let haploid_ctx = cfg
        .haploid_regions
        .has_any_configured()
        .then(|| (cfg.haploid_regions.clone(), Arc::clone(&chrom_ids)));
    let mut sw = {
        let _prof = profiler::guard_window_read();
        TargSlidingWindow::new_with_haploid(
            targ_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
            haploid_ctx,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_targ_only_chunked(
            cfg,
            &chrom_ids,
            &gen_map,
            header_meta,
            sw,
            chunk_size,
        );
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, false, header_meta)?;
    let mut phased_overlap: Option<Arc<HaplotypeMatrix>> = None;

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            if !win_cfg.haploid_regions.is_empty()
                && let Some(ref mut targ_gt) = window.targ_gt
            {
                targ_gt.sanitize_haploid_regions(&win_cfg.haploid_regions);
            }
            let (phased_targ, next_overlap) =
                phase_or_extract_haps(&win_cfg, &ped_owned, window, phased_overlap.take())?;
            phased_overlap = next_overlap;
            let span = format_window_span(window, ids);
            let w_stats = emit_phased_target_window(&win_cfg, window, &phased_targ, false, ids, w)?;
            log::info!(
                "Target-only window {} ({span}): {} target markers, {} emitted sites",
                window.window_index,
                window.indices.n_targ_markers(),
                w_stats.emitted_sites
            );
            Ok(w_stats)
        },
    )?;

    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    log::info!(
        "Completed {} target-only window(s): {} target markers, {} emitted / {} total sites",
        summary.windows,
        summary.cum_targ_markers,
        summary.stats.emitted_sites,
        summary.stats.total_sites
    );
    Ok(summary)
}

fn run_ref_gl_pipeline<R: RefRecordIter + 'static, G: GlRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    header_meta: Option<Arc<VcfHeaderMeta>>,
    ref_it: R,
    gl_it: G,
) -> Result<RunSummary> {
    let haploid_ctx = cfg
        .haploid_regions
        .has_any_configured()
        .then(|| (cfg.haploid_regions.clone(), Arc::clone(&chrom_ids)));
    let mut sw = {
        let _prof = profiler::guard_window_read();
        RefGlSlidingWindow::new_with_haploid(
            ref_it,
            gl_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
            cfg.impute,
            haploid_ctx,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_ref_gl_chunked(
            cfg,
            &chrom_ids,
            &gen_map,
            header_meta,
            sw,
            chunk_size,
        );
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, !cfg.impute, header_meta)?;
    let mut overlap_haps: Option<HaplotypeMatrix> = None;
    let mut gl_ctx = GlPipelineContext::default();

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            let span = format_window_span(window, ids);
            let do_impute =
                win_cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
            let w_stats = if win_cfg.needs_phased_haps() {
                let (phased_targ, gv, next_overlap) = gl_phase_window_with_ctx(
                    &win_cfg,
                    &ped_owned,
                    window,
                    overlap_haps.as_ref(),
                    &mut gl_ctx,
                )?;
                overlap_haps = next_overlap;
                if do_impute {
                    impute_window_with_gv(&win_cfg, window, &phased_targ, Some(gv), ids, w)?
                } else {
                    emit_gv_window(&win_cfg, window, Some(&phased_targ), gv, ids, w)?
                }
            } else {
                overlap_haps = None;
                let gv = gl_call_unphased_window_with_ctx(
                    &win_cfg,
                    &ped_owned,
                    window,
                    &mut gl_ctx,
                )?;
                emit_gv_window(&win_cfg, window, None, gv, ids, w)?
            };
            log::info!(
                "GL window {} ({span}): {} target markers, {} reference markers, {} emitted sites",
                window.window_index,
                window.indices.n_targ_markers(),
                window.indices.n_markers(),
                w_stats.emitted_sites
            );
            Ok(w_stats)
        },
    )?;

    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    log::info!(
        "Completed {} GL window(s): {} target markers, {} reference markers, {} emitted / {} total sites",
        summary.windows,
        summary.cum_targ_markers,
        summary.cum_ref_markers,
        summary.stats.emitted_sites,
        summary.stats.total_sites
    );
    Ok(summary)
}

fn run_gl_only_pipeline<G: GlRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    header_meta: Option<Arc<VcfHeaderMeta>>,
    gl_it: G,
) -> Result<RunSummary> {
    let haploid_ctx = cfg
        .haploid_regions
        .has_any_configured()
        .then(|| (cfg.haploid_regions.clone(), Arc::clone(&chrom_ids)));
    let mut sw = {
        let _prof = profiler::guard_window_read();
        GlSlidingWindow::new_with_haploid(
            gl_it,
            Arc::clone(&gen_map),
            ped,
            cfg.gl_window,
            cfg.gl_overlap,
            haploid_ctx,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_gl_only_chunked(
            cfg,
            &chrom_ids,
            &gen_map,
            header_meta,
            sw,
            chunk_size,
        );
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, true, header_meta)?;
    let mut overlap_haps: Option<HaplotypeMatrix> = None;
    let mut gl_ctx = GlPipelineContext::default();

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            let span = format_window_span(window, ids);
            let w_stats = if win_cfg.needs_phased_haps() {
                let (phased_targ, gv, next_overlap) = gl_phase_window_with_ctx(
                    &win_cfg,
                    &ped_owned,
                    window,
                    overlap_haps.as_ref(),
                    &mut gl_ctx,
                )?;
                overlap_haps = next_overlap;
                emit_gv_window(&win_cfg, window, Some(&phased_targ), gv, ids, w)?
            } else {
                overlap_haps = None;
                let gv = gl_call_unphased_window_with_ctx(
                    &win_cfg,
                    &ped_owned,
                    window,
                    &mut gl_ctx,
                )?;
                emit_gv_window(&win_cfg, window, None, gv, ids, w)?
            };
            log::info!(
                "Ref-free GL window {} ({span}): {} markers, {} emitted sites",
                window.window_index,
                window.indices.n_markers(),
                w_stats.emitted_sites
            );
            Ok(w_stats)
        },
    )?;

    summary.cum_targ_markers = sw.cum_markers();
    summary.cum_ref_markers = sw.cum_markers();
    log::info!(
        "Completed {} ref-free GL window(s): {} markers, {} emitted / {} total sites",
        summary.windows,
        summary.cum_targ_markers,
        summary.stats.emitted_sites,
        summary.stats.total_sites
    );
    Ok(summary)
}

pub(crate) fn phase_or_extract_haps(
    cfg: &Config,
    ped: &Pedigree,
    window: &Window,
    phased_overlap: Option<Arc<HaplotypeMatrix>>,
) -> Result<(HaplotypeMatrix, Option<Arc<HaplotypeMatrix>>)> {
    let targ_gt = window
        .targ_gt
        .as_ref()
        .context("sliding window missing targ_gt")?;

    let needs_phased = cfg.needs_phased_haps();
    if (targ_gt.is_all_phased() || !needs_phased) && !targ_gt.has_missing_alleles() {
        let _prof = profiler::guard_phase_init();
        let phased_targ = HaplotypeMatrix::from_unphased_or_phased(targ_gt)?;
        let mi = &window.indices;
        let next_overlap = if needs_phased && mi.targ_next_splice > mi.targ_overlap_start {
            Some(Arc::new(
                phased_targ.restrict_markers(mi.targ_overlap_start..mi.targ_next_splice)?,
            ))
        } else {
            None
        };
        return Ok((phased_targ, next_overlap));
    }

    phase_window(cfg, ped, window, phased_overlap, None)
}

pub(crate) fn has_missing_alleles(gt: &TargetGT) -> bool {
    gt.has_missing_alleles()
}

#[allow(clippy::large_enum_variant)]
enum SiteBuildOutcome {
    FilteredDr2,
    FilteredMaf,
    Emit(ImputedSiteSummary),
}

fn emit_sites_in_batches<S: Default>(
    start: usize,
    end: usize,
    batch_markers: usize,
    writer: &mut dyn ImputedWriter,
    build_site: impl Fn(usize, &mut S) -> SiteBuildOutcome + Sync,
) -> Result<EmitStats> {
    let mut stats = EmitStats::default();
    let mut batch_sites = Vec::with_capacity(batch_markers.min(end.saturating_sub(start)));
    let use_par = rayon::current_num_threads() > 1;

    for b_start in (start..end).step_by(batch_markers) {
        let b_end = (b_start + batch_markers).min(end);
        let outcomes: Vec<SiteBuildOutcome> = if use_par && (b_end - b_start) > 1 {
            (b_start..b_end)
                .into_par_iter()
                .map_init(S::default, |scratch, m| build_site(m, scratch))
                .collect()
        } else {
            let mut scratch = S::default();
            (b_start..b_end)
                .map(|m| build_site(m, &mut scratch))
                .collect()
        };

        batch_sites.clear();
        for outcome in outcomes {
            stats.total_sites += 1;
            match outcome {
                SiteBuildOutcome::FilteredDr2 => stats.filtered_dr2 += 1,
                SiteBuildOutcome::FilteredMaf => stats.filtered_maf += 1,
                SiteBuildOutcome::Emit(site) => {
                    stats.emitted_sites += 1;
                    batch_sites.push(site);
                }
            }
        }
        if !batch_sites.is_empty() {
            writer.write_sites_batch(&batch_sites)?;
        }
    }

    Ok(stats)
}

pub(crate) fn emit_gv_window(
    cfg: &Config,
    window: &Window,
    phased_targ: Option<&HaplotypeMatrix>,
    gv: &GenotypeValues,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let _prof = profiler::guard_output_write();
    let start = window.indices.targ_prev_splice;
    let end = window.indices.targ_next_splice;
    let mt = gv.markers();
    let n_samples = gv.n_samples();
    let default_write_gp = !cfg.impute || cfg.ref_panel.is_none();
    let include_ap = cfg.ap;
    let include_gp = cfg.gp
        || cfg.hardcall_thresh > 0.0
        || (default_write_gp && matches!(cfg.out_format, OutFormat::Vcf | OutFormat::Bcf));

    let est_site_bytes = 256 + n_samples * if include_gp { 20 } else { 8 };
    let batch_markers = ((32 * 1024 * 1024) / est_site_bytes.max(1)).clamp(64, 2048);

    emit_sites_in_batches(
        start,
        end,
        batch_markers,
        writer,
        |m, scratch: &mut GvSiteScratch| {
            let chrom_idx = mt.chrom_idx(m);
            let chrom = chrom_ids.id(chrom_idx).to_owned();
            let pos = mt.pos(m);
            let id = mt.id(m).to_owned();
            let ref_allele = mt.ref_allele(m).to_owned();
            let alt_raw = mt.alt_raw(m);
            let alt_alleles: Vec<String> = if alt_raw == "." {
                Vec::new()
            } else {
                alt_raw.split(',').map(str::to_owned).collect()
            };
            let n_al = 1 + alt_alleles.len();
            let n_alt = alt_alleles.len();
            let n_gt = mt.n_genotypes(m) as usize;
            let gv_samples = gv.samples();
            let hap_props = cfg.haploid_regions.props_at(chrom_idx, pos);
            let is_haploid_site = hap_props.is_some();
            let is_female_absent = hap_props.is_some_and(|p| p.is_female_absent());
            let is_all_1n = hap_props.is_some_and(|p| p.is_all_1n());
            let n_bio_haps =
                gv_samples.n_bio_haps_for_site_all1n(is_haploid_site, is_female_absent, is_all_1n);
            let has_alt = n_alt > 0;
            let mut site = ImputedSiteSummary {
                chrom_idx,
                chrom,
                pos,
                end_pos: mt.end_pos(m),
                id,
                ref_allele,
                alt_alleles,
                af: Vec::with_capacity(n_alt),
                dr2: 0.0,
                allele_dr2: Vec::with_capacity(n_alt),
                imputed: false,
                raw_meta: mt.meta_raw(m).map(str::to_owned),
                hap_alleles: Vec::new(),
                dosages: has_alt.then(|| Vec::with_capacity(n_samples * n_alt)),
                hap_allele_probs: (include_ap && has_alt)
                    .then(|| Vec::with_capacity(2 * n_samples * n_al)),
                genotype_probs: (include_gp && has_alt)
                    .then(|| Vec::with_capacity(n_samples * n_gt)),
            };
            let gst = gv.populate_site_summary_opt_phase(
                m,
                phased_targ,
                is_haploid_site,
                is_female_absent,
                is_all_1n,
                n_bio_haps,
                &mut site,
                scratch,
            );
            if gst.dr2 < cfg.min_dr2 {
                return SiteBuildOutcome::FilteredDr2;
            }
            if cfg.min_maf > 0.0 && (!has_alt || gst.max_maf < cfg.min_maf) {
                return SiteBuildOutcome::FilteredMaf;
            }
            SiteBuildOutcome::Emit(site)
        },
    )
}

pub(crate) fn hardcall_dosages(hap_alleles: &[u8], n_samples: usize, n_al: usize) -> Vec<f32> {
    let n_alt = n_al.saturating_sub(1);
    let mut ds = vec![0.0f32; n_samples * n_alt];
    for s in 0..n_samples {
        let a1 = hap_alleles[s << 1];
        let a2 = hap_alleles[(s << 1) | 1];
        let base = s * n_alt;
        if a1 == u8::MAX || a2 == u8::MAX {
            ds[base..base + n_alt].fill(crate::core::MISSING_F32);
            continue;
        }
        let u1 = a1 as usize;
        let u2 = a2 as usize;
        if u1 > 0 && u1 < n_al {
            ds[base + (u1 - 1)] += 1.0;
        }
        if u2 > 0 && u2 < n_al {
            ds[base + (u2 - 1)] += 1.0;
        }
    }
    ds
}

pub(crate) fn hardcall_posteriors(
    hap_alleles: &[u8],
    n_samples: usize,
    n_al: usize,
    n_gt: usize,
    emit_ap: bool,
    emit_gp: bool,
) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
    let ds = hardcall_dosages(hap_alleles, n_samples, n_al);
    let ap = emit_ap.then(|| {
        let mut buf = vec![0.0f32; 2 * n_samples * n_al];
        for s in 0..n_samples {
            let h1 = s << 1;
            let a1 = hap_alleles[h1];
            let a2 = hap_alleles[h1 | 1];
            if a1 == u8::MAX || a2 == u8::MAX {
                buf[h1 * n_al..(h1 + 2) * n_al].fill(crate::core::MISSING_F32);
            } else {
                if (a1 as usize) < n_al {
                    buf[h1 * n_al + a1 as usize] = 1.0;
                }
                if (a2 as usize) < n_al {
                    buf[(h1 | 1) * n_al + a2 as usize] = 1.0;
                }
            }
        }
        buf
    });
    let gp = emit_gp.then(|| {
        let mut buf = vec![0.0f32; n_samples * n_gt];
        for s in 0..n_samples {
            let a1 = hap_alleles[s << 1];
            let a2 = hap_alleles[(s << 1) | 1];
            if a1 == u8::MAX || a2 == u8::MAX {
                buf[s * n_gt..(s + 1) * n_gt].fill(crate::core::MISSING_F32);
            } else if (a1 as usize) < n_al && (a2 as usize) < n_al {
                buf[s * n_gt + genotype_index(a1 as usize, a2 as usize)] = 1.0;
            }
        }
        buf
    });
    (ds, ap, gp)
}

fn emit_phased_target_window(
    cfg: &Config,
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    emit_imp_tags: bool,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let _prof = profiler::guard_output_write();
    let start = window.indices.targ_prev_splice;
    let end = window.indices.targ_next_splice;
    let n_samples = phased_targ.n_samples();
    let n_haps = phased_targ.n_haps();
    let mt = phased_targ.markers();
    let est_site_bytes = 256 + n_haps * 2;
    let batch_markers = ((32 * 1024 * 1024) / est_site_bytes.max(1)).clamp(64, 2048);
    let emit_ap = emit_imp_tags && cfg.ap;
    let emit_gp = emit_imp_tags && (cfg.gp || cfg.hardcall_thresh > 0.0);

    emit_sites_in_batches(
        start,
        end,
        batch_markers,
        writer,
        |m, counts: &mut Vec<usize>| {
            let chrom_idx = mt.chrom_idx(m);
            let chrom = chrom_ids.id(chrom_idx).to_owned();
            let pos = mt.pos(m);
            let id = mt.id(m).to_owned();
            let ref_allele = mt.ref_allele(m).to_owned();
            let alt_raw = mt.alt_raw(m);
            let alt_alleles: Vec<String> = if alt_raw == "." {
                Vec::new()
            } else {
                alt_raw.split(',').map(str::to_owned).collect()
            };
            let n_al = 1 + alt_alleles.len();
            let n_gt = mt.n_genotypes(m) as usize;
            counts.clear();
            counts.resize(n_al, 0);
            let targ_samples = phased_targ.samples();
            let hap_props = cfg.haploid_regions.props_at(chrom_idx, pos);
            let is_haploid_site = hap_props.is_some();
            let is_female_absent = hap_props.is_some_and(|p| p.is_female_absent());
            let is_all_1n = hap_props.is_some_and(|p| p.is_all_1n());
            let n_bio_haps = targ_samples.n_bio_haps_for_site_all1n(
                is_haploid_site,
                is_female_absent,
                is_all_1n,
            );
            let mut hap_alleles = Vec::with_capacity(n_haps);
            for h in 0..n_haps {
                let s = h >> 1;
                if is_female_absent && targ_samples.is_female(s) {
                    hap_alleles.push(u8::MAX);
                    continue;
                }
                let a = phased_targ.allele(m, h);
                if (a as usize) < n_al
                    && !((h & 1) == 1
                        && targ_samples.is_site_hemizygous_all1n(
                            s,
                            is_haploid_site,
                            is_female_absent,
                            is_all_1n,
                        ))
                {
                    counts[a as usize] += 1;
                }
                hap_alleles.push(a);
            }
            let af: Vec<f32> = if n_bio_haps == 0 {
                vec![0.0; alt_alleles.len()]
            } else {
                (1..n_al)
                    .map(|a| counts[a] as f32 / n_bio_haps as f32)
                    .collect()
            };
            if cfg.min_maf > 0.0 {
                let max_maf = af
                    .iter()
                    .map(|&f| f.min(1.0 - f))
                    .fold(0.0f32, f32::max);
                if alt_alleles.is_empty() || max_maf < cfg.min_maf {
                    return SiteBuildOutcome::FilteredMaf;
                }
            }
            if 1.0 < cfg.min_dr2 {
                return SiteBuildOutcome::FilteredDr2;
            }
            let allele_dr2 = vec![1.0; alt_alleles.len()];
            let (dosages, hap_allele_probs, genotype_probs) = if emit_imp_tags && !alt_alleles.is_empty() {
                let (ds, ap, gp) = hardcall_posteriors(
                    &hap_alleles,
                    n_samples,
                    n_al,
                    n_gt,
                    emit_ap,
                    emit_gp,
                );
                (Some(ds), ap, gp)
            } else {
                (None, None, None)
            };
            SiteBuildOutcome::Emit(ImputedSiteSummary {
                chrom_idx,
                chrom,
                pos,
                end_pos: mt.end_pos(m),
                id,
                ref_allele,
                alt_alleles,
                af,
                dr2: 1.0,
                allele_dr2,
                imputed: false,
                raw_meta: mt.meta_raw(m).map(str::to_owned),
                hap_alleles,
                dosages,
                hap_allele_probs,
                genotype_probs,
            })
        },
    )
}

fn create_writer(
    cfg: &Config,
    pedigree: &Pedigree,
    gen_map: &GeneticMap,
    default_write_gp: bool,
    header_meta: Option<Arc<VcfHeaderMeta>>,
) -> Result<Box<dyn ImputedWriter>> {
    Ok(
        ChunkAssemblyWriter::from_config(cfg, pedigree, gen_map, default_write_gp, header_meta)
            .into_writer(),
    )
}

pub(crate) fn format_window_span(window: &Window, chrom_ids: &ChromIds) -> String {
    let markers = if let Some(ref r) = window.ref_gt {
        r.markers()
    } else if let Some(ref t) = window.targ_gt {
        t.markers()
    } else if let Some(ref g) = window.targ_gl {
        g.markers_arc().as_ref()
    } else {
        return "empty".to_owned();
    };
    let n = markers.len();
    if n == 0 {
        return "empty".to_owned();
    }
    let first_chrom = chrom_ids.id(markers.chrom_idx(0));
    let last_chrom = chrom_ids.id(markers.chrom_idx(n - 1));
    let start_pos = markers.pos(0);
    let end_pos = markers.pos(n - 1);
    if first_chrom == last_chrom {
        format!("{first_chrom}:{start_pos}-{end_pos}")
    } else {
        format!("{first_chrom}:{start_pos}-{last_chrom}:{end_pos}")
    }
}

pub(crate) fn vcf_output_path(out_prefix: &str) -> PathBuf {
    let lower = out_prefix.to_ascii_lowercase();
    if lower.ends_with(".vcf.gz") || lower.ends_with(".vcf.bgz") || lower.ends_with(".vcf") {
        return PathBuf::from(out_prefix);
    }
    let mut os = Path::new(out_prefix).as_os_str().to_os_string();
    os.push(".vcf.gz");
    PathBuf::from(os)
}

pub(crate) fn bcf_output_path(out_prefix: &str) -> PathBuf {
    let lower = out_prefix.to_ascii_lowercase();
    if lower.ends_with(".bcf") {
        return PathBuf::from(out_prefix);
    }
    let mut os = Path::new(out_prefix).as_os_str().to_os_string();
    os.push(".bcf");
    PathBuf::from(os)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        BitArray, GeneticMap, MarkerIndices, MarkerTable, SampleTable, TargetGT,
    };

    #[test]
    fn format_window_span_renders_chrom_range() {
        let mut chrom_ids = ChromIds::new();
        let c0 = chrom_ids.get_or_insert("chr22").unwrap();
        let samples = Arc::new(SampleTable::all_diploid(vec!["S1".into()]).unwrap());
        let mut mt = MarkerTable::new();
        mt.push_raw_alleles(c0, 16_000_100, -1, "rs1", "A\tG", 2, None)
            .unwrap();
        mt.push_raw_alleles(c0, 24_500_900, -1, "rs2", "C\tT", 2, None)
            .unwrap();
        let targ_gt = TargetGT::new(
            Arc::new(mt),
            samples,
            vec![0, 1, 1, 0],
            BitArray::new(2),
        )
        .unwrap();
        let indices = MarkerIndices::target_only(0, 2, 2).unwrap();
        let win = Window::new(
            Arc::new(GeneticMap::default()),
            1,
            true,
            indices,
            Some(targ_gt),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            format_window_span(&win, &chrom_ids),
            "chr22:16000100-24500900"
        );
    }
}
