//! CLI pipeline orchestration for `beaglers`.

pub mod chunked;
#[allow(clippy::module_inception)]
pub mod cli;
pub mod ref_gl_window;

pub use cli::CliArgs;

use anyhow::{Context, Result, bail};
use crate::cli::chunked::ChunkAssemblyWriter;
use crate::core::{
    ChromIds, Config, GeneticMap, HaplotypeMatrix, OutFormat, Pedigree, SampleTable, TargetGT,
    Window, genotype_index, profiler,
};
use crate::gl::{GenotypeValues, GlPipelineContext, gl_phase_window_with_ctx};
use crate::imp::{EmitStats, impute_window};
use crate::io::{
    BcfGlReader, BcfRefReader, BcfTargetReader, Bref3Reader, ExcludeFilters, GlRecordIter,
    GlSlidingWindow, ImputedSiteSummary, ImputedWriter, IoOptions, PlinkBedReader, RefRecordIter,
    RefTargSlidingWindow, SharedChromIds, TargSlidingWindow, TargetRecordIter, VcfGlReader,
    VcfRefReader, VcfTargetReader, is_bcf_path, load_optional_pedigree, new_shared_chrom_ids,
};
use crate::phase::phase_window;
use clap::Parser;
use rayon::prelude::*;
use ref_gl_window::RefGlSlidingWindow;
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
    IoOptions::new(cfg.direct_io, cfg.io_buffer_mb * 1024 * 1024).with_io_threads(cfg.nthreads)
}

/// Executes the `beaglers` pipeline for a parsed `Config` and shared `ChromIds`.
pub fn run_with_config(cfg: Config, chrom_ids: SharedChromIds) -> Result<RunSummary> {
    validate_config(&cfg)?;
    let mut prof_session = profiler::ProfileSession::start_with_threads(cfg.profile, cfg.nthreads);
    let io_opts = io_options_from_config(&cfg);

    let (filters, explicit_map) = {
        let _prof = profiler::guard_window_read();
        let filters = ExcludeFilters::from_paths(
            cfg.exclude_samples.as_deref(),
            cfg.exclude_markers.as_deref(),
            cfg.chrom_int,
        )?;
        let explicit_map = load_explicit_genetic_map(&cfg, &chrom_ids)?;
        (filters, explicit_map)
    };

    let summary = if let Some(ref gt_path) = cfg.gt {
        let gen_map = Arc::new(explicit_map.unwrap_or_default());
        if is_bcf_path(gt_path) {
            let (targ_it, ped) = {
                let _prof = profiler::guard_window_read();
                let mut targ_it = BcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
        } else {
            let (targ_it, ped) = {
                let _prof = profiler::guard_window_read();
                let mut targ_it = VcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
        }
    } else if let Some(ref bed_path) = cfg.bed {
        let (targ_it, gen_map, ped) = {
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
            apply_config_sex_metadata(&cfg, targ_it.samples_mut())?;
            let ped = loaded_ped.or_else(|| Some(targ_it.pedigree().clone()));
            (targ_it, gen_map, ped)
        };
        dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
    } else if let Some(ref gl_path) = cfg.gl {
        open_gl_reader_and_dispatch(
            &cfg,
            chrom_ids,
            filters,
            explicit_map,
            gl_path,
            false,
            io_opts,
        )?
    } else if let Some(ref gtgl_path) = cfg.gtgl {
        open_gl_reader_and_dispatch(
            &cfg,
            chrom_ids,
            filters,
            explicit_map,
            gtgl_path,
            true,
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
        + usize::from(cfg.gl.is_some())
        + usize::from(cfg.gtgl.is_some());
    if n_inputs == 0 {
        bail!("missing target input: specify --gt, --bed, --gl, or --gtgl");
    }
    if n_inputs > 1 {
        bail!("specify only one target input among --gt, --bed, --gl, and --gtgl");
    }
    if cfg.window < 1.1 * cfg.overlap {
        bail!(
            "window ({}) must be at least 1.1 times overlap ({})",
            cfg.window,
            cfg.overlap
        );
    }
    let seq_out = match cfg.out_format {
        OutFormat::Vcf => Some(("VCF", vcf_output_path(&cfg.out))),
        OutFormat::Bcf => Some(("BCF", bcf_output_path(&cfg.out))),
        _ => None,
    };
    if let Some((fmt_label, out_file)) = seq_out {
        for input in [&cfg.gt, &cfg.gl, &cfg.gtgl, &cfg.ref_panel]
            .into_iter()
            .flatten()
        {
            if input == &out_file {
                bail!("{fmt_label} output file equals input file: {}", out_file.display());
            }
        }
    } else if cfg.out_format == OutFormat::Bed {
        let (bed_out, _, _, _) = crate::io::plink_bed::resolve_plink_output_paths(out_path);
        if let Some(ref bed_in) = cfg.bed {
            let (bed_in_path, _, _) = crate::io::plink_bed::resolve_plink_input_paths(bed_in);
            if bed_in_path == bed_out {
                bail!("BED output file equals input bed file: {}", bed_out.display());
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

    fn chrom_ids(&self) -> &SharedChromIds {
        match self {
            Self::Bref3(r) => r.chrom_ids(),
            Self::Bcf(r) => r.chrom_ids(),
            Self::Vcf(r) => r.chrom_ids(),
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
) -> Result<()> {
    if let Some(ref path) = cfg.sex_map {
        let file = std::fs::File::open(path)
            .with_context(|| format!("failed to open --sex-map file: {}", path.display()))?;
        let label = path.display().to_string();
        Arc::make_mut(samples)
            .apply_sex_map_reader(std::io::BufReader::new(file), &label)
            .with_context(|| format!("failed to parse --sex-map file: {label}"))?;
    }
    if let Some(ref path) = cfg.haploid_samples {
        let file = std::fs::File::open(path).with_context(|| {
            format!("failed to open --haploid-samples file: {}", path.display())
        })?;
        let label = path.display().to_string();
        Arc::make_mut(samples)
            .apply_haploid_samples_reader(std::io::BufReader::new(file), &label)
            .with_context(|| format!("failed to parse --haploid-samples file: {label}"))?;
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
    Ok(())
}

pub(crate) fn resolve_window_config(
    base_cfg: &Config,
    window: &Window,
    full_samples: &SampleTable,
    chrom_ids: &ChromIds,
) -> Result<Config> {
    if !base_cfg.haploid_regions.has_any_configured() {
        return Ok(base_cfg.clone());
    }
    let mut win_cfg = base_cfg.clone();
    win_cfg.haploid_regions = base_cfg.haploid_regions.resolve_with_chrom_ids(chrom_ids);
    let has_haploid_marker = if let Some(ref r) = window.ref_gt {
        win_cfg.haploid_regions.marker_mask(r.markers()).is_some()
    } else if let Some(ref t) = window.targ_gt {
        win_cfg.haploid_regions.marker_mask(t.markers()).is_some()
    } else if let Some(ref g) = window.targ_gl {
        win_cfg
            .haploid_regions
            .marker_mask(g.markers_arc().as_ref())
            .is_some()
    } else {
        false
    };
    if has_haploid_marker && !full_samples.has_explicit_sex_or_ploidy() {
        let span = format_window_span(window, chrom_ids);
        bail!(
            "--haploid-contigs matched markers in window {span}, but no sample sex/ploidy metadata was provided (--sex-map, --haploid-samples, or SEX column in --ped / .fam)"
        );
    }
    Ok(win_cfg)
}

fn open_gl_reader_and_dispatch(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    explicit_map: Option<GeneticMap>,
    path: &Path,
    with_gt: bool,
    io_opts: IoOptions,
) -> Result<RunSummary> {
    let gen_map = Arc::new(explicit_map.unwrap_or_default());
    if is_bcf_path(path) {
        let (gl_it, ped) = {
            let _prof = profiler::guard_window_read();
            let mut gl_it = BcfGlReader::open_with_io(
                path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                cfg.ped.as_deref(),
                with_gt,
                true,
                cfg.maxlr,
                io_opts,
            )?;
            apply_config_sex_metadata(cfg, gl_it.samples_mut())?;
            let ped = gl_it.pedigree().cloned();
            (gl_it, ped)
        };
        dispatch_ref_and_run_gl(cfg, chrom_ids, filters, gen_map, ped, gl_it)
    } else {
        let (gl_it, ped) = {
            let _prof = profiler::guard_window_read();
            let mut gl_it = VcfGlReader::open_with_io(
                path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                cfg.ped.as_deref(),
                with_gt,
                true,
                cfg.maxlr,
                io_opts,
            )?;
            apply_config_sex_metadata(cfg, gl_it.samples_mut())?;
            let ped = gl_it.pedigree().cloned();
            (gl_it, ped)
        };
        dispatch_ref_and_run_gl(cfg, chrom_ids, filters, gen_map, ped, gl_it)
    }
}

fn dispatch_ref_and_run_gt<T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    targ_it: T,
) -> Result<RunSummary> {
    let io_opts = io_options_from_config(cfg);
    if let Some(ref ref_path) = cfg.ref_panel {
        let ref_it = open_ref_reader(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?;
        run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it)
    } else {
        run_targ_only_pipeline(cfg, chrom_ids, gen_map, ped, targ_it)
    }
}

fn dispatch_ref_and_run_gl<G: GlRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    gl_it: G,
) -> Result<RunSummary> {
    let io_opts = io_options_from_config(cfg);
    if let Some(ref ref_path) = cfg.ref_panel {
        let ref_it = open_ref_reader(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?;
        run_ref_gl_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, gl_it)
    } else {
        run_gl_only_pipeline(cfg, chrom_ids, gen_map, ped, gl_it)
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
    ref_it: R,
    targ_it: T,
) -> Result<RunSummary> {
    let mut sw = {
        let _prof = profiler::guard_window_read();
        RefTargSlidingWindow::new(
            ref_it,
            targ_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
            cfg.impute,
            cfg.allow_strand_flip,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_ref_targ_chunked(cfg, &chrom_ids, &gen_map, sw, chunk_size);
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, false)?;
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
                emit_phased_target_window(&win_cfg, window, &phased_targ, ids, w)?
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
    targ_it: T,
) -> Result<RunSummary> {
    let mut sw = {
        let _prof = profiler::guard_window_read();
        TargSlidingWindow::new(
            targ_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_targ_only_chunked(cfg, &chrom_ids, &gen_map, sw, chunk_size);
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, false)?;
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
            let w_stats = emit_phased_target_window(&win_cfg, window, &phased_targ, ids, w)?;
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
    ref_it: R,
    gl_it: G,
) -> Result<RunSummary> {
    let mut sw = {
        let _prof = profiler::guard_window_read();
        RefGlSlidingWindow::new(
            ref_it,
            gl_it,
            Arc::clone(&gen_map),
            ped,
            cfg.window,
            cfg.window_markers,
            cfg.overlap,
            cfg.impute,
        )?
    };

    if let Some(chunk_size) = cfg.sample_chunk
        && chunk_size < sw.targ_samples().len()
    {
        return chunked::run_ref_gl_chunked(cfg, &chrom_ids, &gen_map, sw, chunk_size);
    }

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, !cfg.impute)?;
    let mut overlap_haps: Option<HaplotypeMatrix> = None;
    let mut gl_ctx = GlPipelineContext::default();

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            let (phased_targ, gv, next_overlap) = gl_phase_window_with_ctx(
                &win_cfg,
                &ped_owned,
                window,
                overlap_haps.as_ref(),
                &mut gl_ctx,
            )?;
            overlap_haps = next_overlap;
            let span = format_window_span(window, ids);
            let do_impute =
                win_cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
            let w_stats = if do_impute {
                impute_window(&win_cfg, window, &phased_targ, ids, w)?
            } else {
                emit_gv_window(&win_cfg, window, &phased_targ, gv, ids, w)?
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
    gl_it: G,
) -> Result<RunSummary> {
    let mut sw = {
        let _prof = profiler::guard_window_read();
        GlSlidingWindow::new(
            gl_it,
            Arc::clone(&gen_map),
            ped,
            cfg.gl_window,
            cfg.gl_overlap,
        )?
    };

    let ped_owned = sw.ped().clone();
    let targ_samples = Arc::clone(sw.targ_samples_arc());
    let writer = create_writer(cfg, &ped_owned, &gen_map, true)?;
    let mut overlap_haps: Option<HaplotypeMatrix> = None;
    let mut gl_ctx = GlPipelineContext::default();

    let mut summary = run_window_loop(
        &chrom_ids,
        &targ_samples,
        writer,
        || sw.next_window(),
        |window, ids, w| {
            let win_cfg = resolve_window_config(cfg, window, &targ_samples, ids)?;
            let (phased_targ, gv, next_overlap) = gl_phase_window_with_ctx(
                &win_cfg,
                &ped_owned,
                window,
                overlap_haps.as_ref(),
                &mut gl_ctx,
            )?;
            overlap_haps = next_overlap;
            let span = format_window_span(window, ids);
            let w_stats = emit_gv_window(&win_cfg, window, &phased_targ, gv, ids, w)?;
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

    if targ_gt.is_all_phased() && !targ_gt.has_missing_alleles() {
        let _prof = profiler::guard_phase_init();
        let phased_targ = HaplotypeMatrix::from_unphased_or_phased(targ_gt)?;
        let mi = &window.indices;
        let next_overlap = if mi.targ_next_splice > mi.targ_overlap_start {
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

#[derive(Default)]
struct GvEmitScratch {
    gp_buf: Vec<f64>,
    dose_buf: Vec<f64>,
    af_sums: Vec<f64>,
}

pub(crate) fn emit_gv_window(
    cfg: &Config,
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    gv: &GenotypeValues,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let _prof = profiler::guard_output_write();
    let start = window.indices.targ_prev_splice;
    let end = window.indices.targ_next_splice;
    let mt = gv.markers();
    let n_samples = gv.n_samples();
    let n_haps = 2 * n_samples;
    let include_gp = cfg.gp
        || cfg.gprobs
        || cfg.hardcall_thresh > 0.0
        || matches!(cfg.out_format, OutFormat::Vcf | OutFormat::Bcf);

    let est_site_bytes = 256 + n_samples * if include_gp { 20 } else { 8 };
    let batch_markers = ((32 * 1024 * 1024) / est_site_bytes.max(1)).clamp(64, 2048);

    emit_sites_in_batches(
        start,
        end,
        batch_markers,
        writer,
        |m, scratch: &mut GvEmitScratch| {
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
            scratch.af_sums.clear();
            scratch.af_sums.resize(n_al, 0.0);

            let mut sum_expected = 0.0f64;
            let mut sum_expected_sq = 0.0f64;
            let mut sum_sq_expected = 0.0f64;

            let mut hap_alleles = Vec::with_capacity(n_haps);
            let mut dosages = Vec::with_capacity(n_samples * alt_alleles.len());
            let mut all_gp = if include_gp {
                Vec::with_capacity(n_samples * n_gt)
            } else {
                Vec::new()
            };
            let gv_samples = gv.samples();
            let is_haploid_site = cfg.haploid_regions.contains(chrom_idx, pos);
            let n_bio_haps = gv_samples.n_bio_haps(is_haploid_site);

            if n_al == 2 && n_gt == 3 {
                let mut af1_sum = 0.0f64;
                for s in 0..n_samples {
                    let raw = gv.raw_probs(m, s);
                    let r0 = raw[0];
                    let r1 = raw[1];
                    let r2 = raw[2];
                    let is_hemi = is_haploid_site && gv_samples.is_hemizygous(s);

                    if is_hemi {
                        let (ba, p0, p2) = {
                            let ba = if r2 > r0 { 1u8 } else { 0u8 };
                            let sum = (r0 as f64) + (r2 as f64);
                            if sum > 0.0 && sum.is_finite() {
                                let inv = 1.0 / sum;
                                (ba, (r0 as f64) * inv, (r2 as f64) * inv)
                            } else {
                                (0u8, 0.5, 0.5)
                            }
                        };
                        af1_sum += p2;
                        dosages.push((2.0 * p2) as f32);
                        if include_gp {
                            all_gp.push(p0 as f32);
                            all_gp.push(0.0);
                            all_gp.push(p2 as f32);
                        }
                        sum_expected += p2;
                        sum_expected_sq += p2;
                        sum_sq_expected += p2 * p2;
                        hap_alleles.push(ba);
                        hap_alleles.push(ba);
                        continue;
                    }

                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    if r0 > best_val {
                        best_val = r0;
                        best_idx = 0;
                    }
                    if r1 > best_val {
                        best_val = r1;
                        best_idx = 1;
                    }
                    if r2 > best_val {
                        best_idx = 2;
                    }
                    let (ba1, ba2) = match best_idx {
                        0 => (0u8, 0u8),
                        1 => (0u8, 1u8),
                        _ => (1u8, 1u8),
                    };

                    let sum = (r0 as f64) + (r1 as f64) + (r2 as f64);
                    let (p0, p1, p2, alt_dose) = if sum > 0.0 && sum.is_finite() {
                        let inv = 1.0 / sum;
                        let p0 = (r0 as f64) * inv;
                        let p1 = (r1 as f64) * inv;
                        let p2 = (r2 as f64) * inv;
                        (p0, p1, p2, p1 + 2.0 * p2)
                    } else {
                        let u = 1.0 / 3.0;
                        (u, u, u, 0.0)
                    };
                    af1_sum += alt_dose;
                    dosages.push(alt_dose as f32);
                    if include_gp {
                        all_gp.push(p0 as f32);
                        all_gp.push(p1 as f32);
                        all_gp.push(p2 as f32);
                    }
                    let exp = p1 + 2.0 * p2;
                    let exp2 = p1 + 4.0 * p2;
                    sum_expected += exp;
                    sum_expected_sq += 0.5 * exp2;
                    sum_sq_expected += 0.5 * exp * exp;

                    let pa1 = phased_targ.allele(m, 2 * s);
                    let pa2 = phased_targ.allele(m, 2 * s + 1);
                    if (pa1 == ba1 && pa2 == ba2) || (pa1 == ba2 && pa2 == ba1) {
                        hap_alleles.push(pa1);
                        hap_alleles.push(pa2);
                    } else {
                        hap_alleles.push(ba1);
                        hap_alleles.push(ba2);
                    }
                }
                scratch.af_sums[1] = af1_sum;
            } else {
                scratch.gp_buf.resize(n_gt, 0.0);
                scratch.dose_buf.resize(n_al, 0.0);
                for s in 0..n_samples {
                    let raw = gv.raw_probs(m, s);
                    let is_hemi = is_haploid_site && gv_samples.is_hemizygous(s);
                    if is_hemi {
                        scratch.gp_buf[..n_gt].fill(0.0);
                        scratch.dose_buf[..n_al].fill(0.0);
                        let mut best_a = 0usize;
                        let mut best_val = f32::NEG_INFINITY;
                        let mut sum = 0.0f64;
                        for a in 0..n_al {
                            let gi = genotype_index(a, a);
                            let v = raw[gi];
                            if v > best_val {
                                best_val = v;
                                best_a = a;
                            }
                            let vf = v as f64;
                            scratch.gp_buf[gi] = vf;
                            sum += vf;
                        }
                        let valid_sum = sum > 0.0 && sum.is_finite();
                        if valid_sum {
                            let inv = 1.0 / sum;
                            for a in 0..n_al {
                                let gi = genotype_index(a, a);
                                scratch.gp_buf[gi] *= inv;
                            }
                        } else {
                            let u = 1.0 / (n_al.max(1) as f64);
                            for a in 0..n_al {
                                scratch.gp_buf[genotype_index(a, a)] = u;
                            }
                        }
                        let mut alt_p = 0.0f64;
                        for a in 0..n_al {
                            let p = scratch.gp_buf[genotype_index(a, a)];
                            scratch.dose_buf[a] = 2.0 * p;
                            scratch.af_sums[a] += p;
                            if a > 0 {
                                alt_p += p;
                            }
                        }
                        for &d in &scratch.dose_buf[1..n_al] {
                            dosages.push(d as f32);
                        }
                        if include_gp {
                            for &p in &scratch.gp_buf[..n_gt] {
                                all_gp.push(p as f32);
                            }
                        }
                        sum_expected += alt_p;
                        sum_expected_sq += alt_p;
                        sum_sq_expected += alt_p * alt_p;
                        let ba = best_a as u8;
                        hap_alleles.push(ba);
                        hap_alleles.push(ba);
                        continue;
                    }

                    let mut best_idx = 0usize;
                    let mut best_val = f32::NEG_INFINITY;
                    let mut sum = 0.0f64;
                    for (gt_i, &v) in raw.iter().enumerate() {
                        if v > best_val {
                            best_val = v;
                            best_idx = gt_i;
                        }
                        let vf = v as f64;
                        scratch.gp_buf[gt_i] = vf;
                        sum += vf;
                    }
                    scratch.dose_buf[..n_al].fill(0.0);
                    let valid_sum = sum > 0.0 && sum.is_finite();
                    if valid_sum {
                        let inv = 1.0 / sum;
                        for v in &mut scratch.gp_buf[..n_gt] {
                            *v *= inv;
                        }
                    } else {
                        let u = 1.0 / (n_gt as f64);
                        scratch.gp_buf[..n_gt].fill(u);
                    }

                    let mut gt3_1 = 0.0f64;
                    let mut gt3_2 = 0.0f64;
                    let mut gt = 0usize;
                    let mut ba1 = 0u8;
                    let mut ba2 = 0u8;
                    for a2 in 0..n_al {
                        for a1 in 0..=a2 {
                            let p = scratch.gp_buf[gt];
                            if valid_sum {
                                scratch.dose_buf[a1] += p;
                                scratch.dose_buf[a2] += p;
                            }
                            if gt == best_idx {
                                ba1 = a1 as u8;
                                ba2 = a2 as u8;
                            }
                            if a2 > 0 {
                                if a1 == 0 {
                                    gt3_1 += p;
                                } else {
                                    gt3_2 += p;
                                }
                            }
                            if include_gp {
                                all_gp.push(p as f32);
                            }
                            gt += 1;
                        }
                    }
                    for a in 0..n_al {
                        scratch.af_sums[a] += scratch.dose_buf[a];
                    }
                    for &d in &scratch.dose_buf[1..n_al] {
                        dosages.push(d as f32);
                    }
                    let exp = gt3_1 + 2.0 * gt3_2;
                    let exp2 = gt3_1 + 4.0 * gt3_2;
                    sum_expected += exp;
                    sum_expected_sq += 0.5 * exp2;
                    sum_sq_expected += 0.5 * exp * exp;

                    let pa1 = phased_targ.allele(m, 2 * s);
                    let pa2 = phased_targ.allele(m, 2 * s + 1);
                    if (pa1 == ba1 && pa2 == ba2) || (pa1 == ba2 && pa2 == ba1) {
                        hap_alleles.push(pa1);
                        hap_alleles.push(pa2);
                    } else {
                        hap_alleles.push(ba1);
                        hap_alleles.push(ba2);
                    }
                }
            }

            let af: Vec<f32> = if n_bio_haps == 0 {
                vec![0.0; alt_alleles.len()]
            } else {
                (1..n_al)
                    .map(|a| (scratch.af_sums[a] / (n_bio_haps as f64)) as f32)
                    .collect()
            };

            let dr2 = if n_bio_haps == 0 || alt_alleles.is_empty() {
                0.0
            } else {
                let f = 1.0 / (n_bio_haps as f64);
                let num = (sum_sq_expected - sum_expected * sum_expected * f).max(0.0);
                let den = sum_expected_sq - sum_expected * sum_expected * f;
                if den < 1e-8 {
                    0.0
                } else {
                    (num / den).clamp(0.0, 1.0) as f32
                }
            };

            if dr2 < cfg.min_dr2 {
                return SiteBuildOutcome::FilteredDr2;
            }
            if cfg.min_maf > 0.0 {
                let max_maf = af
                    .iter()
                    .map(|&f| f.min(1.0 - f))
                    .fold(0.0f32, f32::max);
                if alt_alleles.is_empty() || max_maf < cfg.min_maf {
                    return SiteBuildOutcome::FilteredMaf;
                }
            }

            let allele_dr2 = vec![dr2; alt_alleles.len()];
            SiteBuildOutcome::Emit(ImputedSiteSummary {
                chrom_idx,
                chrom,
                pos,
                end_pos: mt.end_pos(m),
                id,
                ref_allele,
                alt_alleles,
                af,
                dr2,
                allele_dr2,
                imputed: false,
                hap_alleles,
                dosages: Some(dosages),
                hap_allele_probs: None,
                genotype_probs: if include_gp { Some(all_gp) } else { None },
            })
        },
    )
}

fn emit_phased_target_window(
    cfg: &Config,
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
    let _prof = profiler::guard_output_write();
    let start = window.indices.targ_prev_splice;
    let end = window.indices.targ_next_splice;
    let n_haps = phased_targ.n_haps();
    let mt = phased_targ.markers();
    let est_site_bytes = 256 + n_haps * 2;
    let batch_markers = ((32 * 1024 * 1024) / est_site_bytes.max(1)).clamp(64, 2048);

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
            counts.clear();
            counts.resize(n_al, 0);
            let targ_samples = phased_targ.samples();
            let is_haploid_site = cfg.haploid_regions.contains(chrom_idx, pos);
            let n_bio_haps = targ_samples.n_bio_haps(is_haploid_site);
            let mut hap_alleles = Vec::with_capacity(n_haps);
            for h in 0..n_haps {
                let a = phased_targ.allele(m, h);
                if (a as usize) < n_al
                    && !(is_haploid_site && (h & 1) == 1 && targ_samples.is_hemizygous(h >> 1))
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
                hap_alleles,
                dosages: None,
                hap_allele_probs: None,
                genotype_probs: None,
            })
        },
    )
}

fn create_writer(
    cfg: &Config,
    pedigree: &Pedigree,
    gen_map: &GeneticMap,
    default_write_gp: bool,
) -> Result<Box<dyn ImputedWriter>> {
    Ok(ChunkAssemblyWriter::from_config(cfg, pedigree, gen_map, default_write_gp).into_writer())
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
