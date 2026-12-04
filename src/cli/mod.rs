//! CLI pipeline orchestration for `beaglers`.

pub mod chunked;
#[allow(clippy::module_inception)]
pub mod cli;
pub mod ref_gl_window;

pub use cli::CliArgs;

use anyhow::{Context, Result, bail};
use crate::core::{
    ChromIds, Config, GeneticMap, HaplotypeMatrix, OutFormat, Pedigree, TargetGT, Window,
    profiler,
};
use crate::gl::{GenotypeValues, gl_phase_window};
use crate::imp::{EmitStats, impute_window};
use crate::io::{
    BcfGlReader, BcfImputedWriter, BcfRefReader, BcfTargetReader, Bref3Reader, ExcludeFilters,
    GlRecordIter, GlSlidingWindow, ImputedSiteSummary, ImputedWriter, IoOptions, PgenWriteMode,
    PlinkBedReader, PlinkBedWriter, PlinkPgenWriter, RefRecordIter, RefTargSlidingWindow,
    SharedChromIds, TargSlidingWindow, TargetRecordIter, VcfGlReader, VcfImputedWriter,
    VcfRefReader, VcfTargetReader, is_bcf_path, new_shared_chrom_ids,
};
use crate::phase::phase_window;
use clap::Parser;
use ref_gl_window::RefGlSlidingWindow;
use std::fs::File;
use std::io::BufReader;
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
                let targ_it = BcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
        } else {
            let (targ_it, ped) = {
                let _prof = profiler::guard_window_read();
                let targ_it = VcfTargetReader::open_with_io(
                    gt_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    io_opts,
                )?;
                let ped = targ_it.pedigree().cloned();
                (targ_it, ped)
            };
            dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
        }
    } else if let Some(ref bed_path) = cfg.bed {
        let (targ_it, gen_map, ped) = {
            let _prof = profiler::guard_window_read();
            let targ_it = PlinkBedReader::open_with_io(
                bed_path,
                Arc::clone(&chrom_ids),
                filters.clone(),
                io_opts,
            )?;
            let gen_map = Arc::new(match explicit_map {
                Some(gm) => gm,
                None => targ_it.genetic_map_fallback().unwrap_or_default(),
            });
            let ped = match cfg.ped.as_deref() {
                Some(ped_path) => {
                    let f = File::open(ped_path).with_context(|| {
                        format!("failed to open pedigree file: {}", ped_path.display())
                    })?;
                    Some(Pedigree::from_reader(targ_it.samples(), BufReader::new(f))?)
                }
                None => Some(targ_it.pedigree().clone()),
            };
            (targ_it, gen_map, ped)
        };
        dispatch_ref_and_run_gt(&cfg, chrom_ids, filters, gen_map, ped, targ_it)?
    } else if let Some(ref gl_path) = cfg.gl {
        let gen_map = Arc::new(explicit_map.unwrap_or_default());
        if is_bcf_path(gl_path) {
            let (gl_it, ped) = {
                let _prof = profiler::guard_window_read();
                let gl_it = BcfGlReader::open_with_io(
                    gl_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    false,
                    true,
                    cfg.maxlr,
                    io_opts,
                )?;
                let ped = gl_it.pedigree().cloned();
                (gl_it, ped)
            };
            dispatch_ref_and_run_gl(&cfg, chrom_ids, filters, gen_map, ped, gl_it)?
        } else {
            let (gl_it, ped) = {
                let _prof = profiler::guard_window_read();
                let gl_it = VcfGlReader::open_with_io(
                    gl_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    false,
                    true,
                    cfg.maxlr,
                    io_opts,
                )?;
                let ped = gl_it.pedigree().cloned();
                (gl_it, ped)
            };
            dispatch_ref_and_run_gl(&cfg, chrom_ids, filters, gen_map, ped, gl_it)?
        }
    } else if let Some(ref gtgl_path) = cfg.gtgl {
        let gen_map = Arc::new(explicit_map.unwrap_or_default());
        if is_bcf_path(gtgl_path) {
            let (gl_it, ped) = {
                let _prof = profiler::guard_window_read();
                let gl_it = BcfGlReader::open_with_io(
                    gtgl_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    true,
                    true,
                    cfg.maxlr,
                    io_opts,
                )?;
                let ped = gl_it.pedigree().cloned();
                (gl_it, ped)
            };
            dispatch_ref_and_run_gl(&cfg, chrom_ids, filters, gen_map, ped, gl_it)?
        } else {
            let (gl_it, ped) = {
                let _prof = profiler::guard_window_read();
                let gl_it = VcfGlReader::open_with_io(
                    gtgl_path,
                    Arc::clone(&chrom_ids),
                    filters.clone(),
                    cfg.ped.as_deref(),
                    true,
                    true,
                    cfg.maxlr,
                    io_opts,
                )?;
                let ped = gl_it.pedigree().cloned();
                (gl_it, ped)
            };
            dispatch_ref_and_run_gl(&cfg, chrom_ids, filters, gen_map, ped, gl_it)?
        }
    } else {
        unreachable!("validated in validate_config")
    };
    prof_session.finish();
    Ok(summary)
}

fn validate_config(cfg: &Config) -> Result<()> {
    if cfg.out.is_empty() {
        bail!("missing required out= / --out output prefix");
    }
    let out_path = Path::new(&cfg.out);
    if out_path.is_dir() {
        bail!("out parameter cannot be a directory: '{}'", cfg.out);
    }
    let n_inputs = usize::from(cfg.gt.is_some())
        + usize::from(cfg.bed.is_some())
        + usize::from(cfg.gl.is_some())
        + usize::from(cfg.gtgl.is_some());
    if n_inputs == 0 {
        bail!("missing target input: specify gt=/--gt, bed=/--bed, gl=/--gl, or gtgl=/--gtgl");
    }
    if n_inputs > 1 {
        bail!("specify only one target input among gt=, bed=, gl=, and gtgl=");
    }
    if cfg.window < 1.1 * cfg.overlap {
        bail!(
            "window ({}) must be at least 1.1 times overlap ({})",
            cfg.window,
            cfg.overlap
        );
    }
    match cfg.out_format {
        OutFormat::Vcf => {
            let vcf_out = vcf_output_path(&cfg.out);
            for input in [
                cfg.gt.as_deref(),
                cfg.gl.as_deref(),
                cfg.gtgl.as_deref(),
                cfg.ref_panel.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                if input == vcf_out.as_path() {
                    bail!("VCF output file equals input file: {}", vcf_out.display());
                }
            }
        }
        OutFormat::Bcf => {
            let bcf_out = bcf_output_path(&cfg.out);
            for input in [
                cfg.gt.as_deref(),
                cfg.gl.as_deref(),
                cfg.gtgl.as_deref(),
                cfg.ref_panel.as_deref(),
            ]
            .into_iter()
            .flatten()
            {
                if input == bcf_out.as_path() {
                    bail!("BCF output file equals input file: {}", bcf_out.display());
                }
            }
        }
        OutFormat::Bed => {
            let (bed_out, _, _, _) = crate::io::plink_bed::resolve_plink_output_paths(out_path);
            if let Some(ref bed_in) = cfg.bed {
                let (bed_in_path, _, _) =
                    crate::io::plink_bed::resolve_plink_input_paths(bed_in);
                if bed_in_path == bed_out {
                    bail!("BED output file equals input bed file: {}", bed_out.display());
                }
            }
        }
        OutFormat::Pgen | OutFormat::PgenDosage => {
            let _ = crate::io::resolve_pgen_output_paths(out_path);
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
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bref3"))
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
        if is_bref3_path(ref_path) {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                Bref3Reader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it)
        } else if is_bcf_path(ref_path) {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                BcfRefReader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it)
        } else {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                VcfRefReader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it)
        }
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
        if is_bref3_path(ref_path) {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                Bref3Reader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_gl_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, gl_it)
        } else if is_bcf_path(ref_path) {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                BcfRefReader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_gl_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, gl_it)
        } else {
            let ref_it = {
                let _prof = profiler::guard_window_read();
                VcfRefReader::open_with_io(ref_path, Arc::clone(&chrom_ids), filters, io_opts)?
            };
            run_ref_gl_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, gl_it)
        }
    } else {
        run_gl_only_pipeline(cfg, chrom_ids, gen_map, ped, gl_it)
    }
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
    let mut writer = create_writer(cfg, &ped_owned, &gen_map, false)?;
    // Pull first window before writing VCF/BCF header so its contigs are registered in ChromIds.
    let mut next_window = sw.next_window()?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut phased_overlap: Option<Arc<HaplotypeMatrix>> = None;

    while let Some(window) = next_window {
        summary.windows += 1;
        let (phased_targ, next_overlap) =
            phase_or_extract_haps(cfg, &ped_owned, &window, phased_overlap)?;
        phased_overlap = next_overlap;

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        let span = format_window_span(&window, &ids);

        let do_impute =
            cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
        let w_stats = if do_impute {
            impute_window(cfg, &window, &phased_targ, &ids, writer.as_mut())?
        } else {
            emit_phased_target_window(cfg, &window, &phased_targ, &ids, writer.as_mut())?
        };
        summary.stats.merge(&w_stats);
        log::info!(
            "Window {} ({span}): {} target markers, {} reference markers, {} emitted sites",
            window.window_index,
            window.indices.n_targ_markers(),
            window.indices.n_markers(),
            w_stats.emitted_sites
        );
        drop(ids);
        next_window = sw.next_window()?;
    }

    writer.finish()?;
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
    let sw = {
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

    let mut sw = sw;
    let ped_owned = sw.ped().clone();
    let mut writer = create_writer(cfg, &ped_owned, &gen_map, false)?;
    let mut next_window = sw.next_window()?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut phased_overlap: Option<Arc<HaplotypeMatrix>> = None;

    while let Some(window) = next_window {
        summary.windows += 1;
        let (phased_targ, next_overlap) =
            phase_or_extract_haps(cfg, &ped_owned, &window, phased_overlap)?;
        phased_overlap = next_overlap;

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        let span = format_window_span(&window, &ids);
        let w_stats =
            emit_phased_target_window(cfg, &window, &phased_targ, &ids, writer.as_mut())?;
        summary.stats.merge(&w_stats);
        log::info!(
            "Target-only window {} ({span}): {} target markers, {} emitted sites",
            window.window_index,
            window.indices.n_targ_markers(),
            w_stats.emitted_sites
        );
        drop(ids);
        next_window = sw.next_window()?;
    }

    writer.finish()?;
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
    let mut writer = create_writer(cfg, &ped_owned, &gen_map, !cfg.impute)?;
    let mut next_window = sw.next_window()?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut overlap_haps: Option<HaplotypeMatrix> = None;

    while let Some(window) = next_window {
        summary.windows += 1;
        let (phased_targ, gv, next_overlap) =
            gl_phase_window(cfg, &ped_owned, &window, overlap_haps.as_ref())?;
        overlap_haps = next_overlap;

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        let span = format_window_span(&window, &ids);

        let do_impute =
            cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
        let w_stats = if do_impute {
            impute_window(cfg, &window, &phased_targ, &ids, writer.as_mut())?
        } else {
            emit_gv_window(cfg, &window, &phased_targ, &gv, &ids, writer.as_mut())?
        };
        summary.stats.merge(&w_stats);
        log::info!(
            "GL window {} ({span}): {} target markers, {} reference markers, {} emitted sites",
            window.window_index,
            window.indices.n_targ_markers(),
            window.indices.n_markers(),
            w_stats.emitted_sites
        );
        drop(ids);
        next_window = sw.next_window()?;
    }

    writer.finish()?;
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
    let mut writer = create_writer(cfg, &ped_owned, &gen_map, true)?;
    let mut next_window = sw.next_window()?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut overlap_haps: Option<HaplotypeMatrix> = None;

    while let Some(window) = next_window {
        summary.windows += 1;
        let (phased_targ, gv, next_overlap) =
            gl_phase_window(cfg, &ped_owned, &window, overlap_haps.as_ref())?;
        overlap_haps = next_overlap;

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        let span = format_window_span(&window, &ids);
        let w_stats =
            emit_gv_window(cfg, &window, &phased_targ, &gv, &ids, writer.as_mut())?;
        summary.stats.merge(&w_stats);
        log::info!(
            "Ref-free GL window {} ({span}): {} markers, {} emitted sites",
            window.window_index,
            window.indices.n_markers(),
            w_stats.emitted_sites
        );
        drop(ids);
        next_window = sw.next_window()?;
    }

    writer.finish()?;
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
    let mut stats = EmitStats::default();
    let include_gp = cfg.gp
        || cfg.gprobs
        || cfg.hardcall_thresh > 0.0
        || matches!(cfg.out_format, OutFormat::Vcf | OutFormat::Bcf);

    let mut gp_buf = Vec::new();
    let mut dose_buf = Vec::new();

    for m in start..end {
        stats.total_sites += 1;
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
        gp_buf.resize(n_gt, 0.0);
        dose_buf.resize(n_al, 0.0);

        let mut af_sums = vec![0.0f64; n_al];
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

        for s in 0..n_samples {
            gv.gp(m, s, &mut gp_buf[..n_gt]);
            gv.all_dosages(m, s, &mut dose_buf[..n_al]);

            for a in 0..n_al {
                af_sums[a] += dose_buf[a];
            }

            let mut gt3_1 = 0.0f64;
            let mut gt3_2 = 0.0f64;
            let mut gt = 0usize;
            for a2 in 0..n_al {
                for a1 in 0..=a2 {
                    let p = gp_buf[gt];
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
            let exp = gt3_1 + 2.0 * gt3_2;
            let exp2 = gt3_1 + 4.0 * gt3_2;
            sum_expected += exp;
            sum_expected_sq += exp2;
            sum_sq_expected += exp * exp;

            for &d in &dose_buf[1..n_al] {
                dosages.push(d as f32);
            }

            let pa1 = phased_targ.allele(m, 2 * s);
            let pa2 = phased_targ.allele(m, 2 * s + 1);
            let (ba1, ba2) = gv.best_gt(m, s);
            // Preserve ConsensusPhaser's phase orientation when genotype matches best_gt;
            // otherwise use best_gt so GT matches GP/DS calls.
            if (pa1 == ba1 && pa2 == ba2) || (pa1 == ba2 && pa2 == ba1) {
                hap_alleles.push(pa1);
                hap_alleles.push(pa2);
            } else {
                hap_alleles.push(ba1);
                hap_alleles.push(ba2);
            }
        }

        let af: Vec<f32> = if n_haps == 0 {
            vec![0.0; alt_alleles.len()]
        } else {
            (1..n_al)
                .map(|a| (af_sums[a] / (n_haps as f64)) as f32)
                .collect()
        };

        let dr2 = if n_samples == 0 || alt_alleles.is_empty() {
            0.0
        } else {
            let f = 1.0 / (n_samples as f64);
            let num = (sum_sq_expected - sum_expected * sum_expected * f).max(0.0);
            let den = sum_expected_sq - sum_expected * sum_expected * f;
            if den < 1e-8 {
                0.0
            } else {
                (num / den).clamp(0.0, 1.0) as f32
            }
        };

        if dr2 < cfg.min_dr2 {
            stats.filtered_dr2 += 1;
            continue;
        }
        if cfg.min_maf > 0.0 {
            let max_maf = af
                .iter()
                .map(|&f| f.min(1.0 - f))
                .fold(0.0f32, f32::max);
            if alt_alleles.is_empty() || max_maf < cfg.min_maf {
                stats.filtered_maf += 1;
                continue;
            }
        }

        let site = ImputedSiteSummary {
            chrom_idx,
            chrom,
            pos,
            end_pos: mt.end_pos(m),
            id,
            ref_allele,
            alt_alleles: alt_alleles.clone(),
            af,
            dr2,
            allele_dr2: vec![dr2; alt_alleles.len()],
            imputed: false,
            hap_alleles,
            dosages: Some(dosages),
            hap_allele_probs: None,
            genotype_probs: if include_gp { Some(all_gp) } else { None },
        };
        writer.write_site(&site)?;
        stats.emitted_sites += 1;
    }

    Ok(stats)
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
    let mut stats = EmitStats::default();

    for m in start..end {
        stats.total_sites += 1;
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
        let mut counts = vec![0usize; n_al];
        let mut hap_alleles = Vec::with_capacity(n_haps);
        for h in 0..n_haps {
            let a = phased_targ.allele(m, h);
            if (a as usize) < n_al {
                counts[a as usize] += 1;
            }
            hap_alleles.push(a);
        }
        let af: Vec<f32> = if n_haps == 0 {
            vec![0.0; alt_alleles.len()]
        } else {
            (1..n_al)
                .map(|a| counts[a] as f32 / n_haps as f32)
                .collect()
        };
        if cfg.min_maf > 0.0 {
            let max_maf = af
                .iter()
                .map(|&f| f.min(1.0 - f))
                .fold(0.0f32, f32::max);
            if alt_alleles.is_empty() || max_maf < cfg.min_maf {
                stats.filtered_maf += 1;
                continue;
            }
        }
        if 1.0 < cfg.min_dr2 {
            stats.filtered_dr2 += 1;
            continue;
        }
        let site = ImputedSiteSummary {
            chrom_idx,
            chrom,
            pos,
            end_pos: mt.end_pos(m),
            id,
            ref_allele,
            alt_alleles: alt_alleles.clone(),
            af,
            dr2: 1.0,
            allele_dr2: vec![1.0; alt_alleles.len()],
            imputed: false,
            hap_alleles,
            dosages: None,
            hap_allele_probs: None,
            genotype_probs: None,
        };
        writer.write_site(&site)?;
        stats.emitted_sites += 1;
    }

    Ok(stats)
}

fn create_writer(
    cfg: &Config,
    pedigree: &Pedigree,
    gen_map: &GeneticMap,
    default_write_gp: bool,
) -> Result<Box<dyn ImputedWriter>> {
    let io_opts = io_options_from_config(cfg);
    match cfg.out_format {
        OutFormat::Vcf => {
            let out_path = vcf_output_path(&cfg.out);
            let write_gp = cfg.gp || cfg.gprobs || default_write_gp;
            Ok(Box::new(
                VcfImputedWriter::with_options(
                    &out_path,
                    true,
                    cfg.ap,
                    write_gp,
                    cfg.min_dr2,
                    cfg.min_maf,
                    cfg.nthreads,
                )
                .with_bgzf_level(cfg.bgzf_level)
                .with_indexing(cfg.write_index, cfg.csi_index)
                .with_io_options(io_opts),
            ))
        }
        OutFormat::Bcf => {
            let out_path = bcf_output_path(&cfg.out);
            let write_gp = cfg.gp || cfg.gprobs || default_write_gp;
            Ok(Box::new(
                BcfImputedWriter::with_options(
                    &out_path,
                    true,
                    cfg.ap,
                    write_gp,
                    cfg.min_dr2,
                    cfg.min_maf,
                    cfg.nthreads,
                )
                .with_bgzf_level(cfg.bgzf_level)
                .with_indexing(cfg.write_index)
                .with_io_options(io_opts),
            ))
        }
        OutFormat::Bed => Ok(Box::new(
            PlinkBedWriter::with_options(
                Path::new(&cfg.out),
                cfg.hardcall_thresh,
                cfg.bed_multiallelic,
                cfg.min_dr2,
                cfg.min_maf,
            )
            .with_pedigree(pedigree.clone())
            .with_genetic_map(gen_map.clone())
            .with_io_options(io_opts),
        )),
        OutFormat::Pgen => Ok(Box::new(
            PlinkPgenWriter::with_options(
                Path::new(&cfg.out),
                PgenWriteMode::HardcallOnly,
                cfg.hardcall_thresh,
                cfg.bed_multiallelic,
                cfg.min_dr2,
                cfg.min_maf,
            )
            .with_pedigree(pedigree.clone())
            .with_genetic_map(gen_map.clone())
            .with_tmp_dir(cfg.tmp_dir.clone())
            .with_io_options(io_opts),
        )),
        OutFormat::PgenDosage => Ok(Box::new(
            PlinkPgenWriter::with_options(
                Path::new(&cfg.out),
                PgenWriteMode::HardcallAndDosage,
                cfg.hardcall_thresh,
                cfg.bed_multiallelic,
                cfg.min_dr2,
                cfg.min_maf,
            )
            .with_pedigree(pedigree.clone())
            .with_genetic_map(gen_map.clone())
            .with_tmp_dir(cfg.tmp_dir.clone())
            .with_io_options(io_opts),
        )),
    }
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
