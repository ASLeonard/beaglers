//! Bounded-RSS `--sample-chunk` execution and bit-aligned shard assembly
//! for reference-panel imputation, phasing, and `--gl-ref-dag` pipelines.

use anyhow::{Context, Result};
use rayon::prelude::*;
use crate::core::{
    BedMultiallelic, ChromIds, Config, GeneticMap, HaplotypeMatrix, MarkerTable, Pedigree,
    SampleTable, TargetGT, Window, profiler,
};
use crate::gl::gl_phase_window;
use crate::imp::{
    EmitOptions, EmitStats, ImpData, ImpIbs, ImpLS, ShardSiteRaw, ShardTaskOutput,
    beagle_dr2, cluster_ref_bounds, compute_site_dr2_and_maf, plan_imp_subwindows,
    stream_imputed_window_shard,
};
use crate::io::{
    BcfImputedWriter, ImputedSiteSummary, ImputedWriter, PlinkBedWriter, PlinkPgenWriter,
    TargSlidingWindow, VcfImputedWriter, bit_interleave_2bit_rows, encode_pgen_biallelic_row,
    encode_raw_pgen_biallelic_row, format_raw_vcf_sample_cells, format_vcf_record_prefix,
    format_vcf_sample_cells, push_f32_le_slice,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::TempDir;

use crate::cli::{
    RefGlSlidingWindow, bcf_output_path, has_missing_alleles, io_options_from_config,
    phase_or_extract_haps, vcf_output_path,
};
use crate::io::RefTargSlidingWindow;

const MAX_OPEN_SHARDS: usize = 256;
const SHARD_WRITE_BUF_BYTES: usize = 8 * 1024 * 1024;
const SHARD_READ_BUF_BYTES: usize = 1024 * 1024;

/// Concrete writer wrapper supporting both unchunked streaming and chunked prebuilt-row assembly.
pub enum ChunkAssemblyWriter {
    Vcf {
        writer: Box<VcfImputedWriter>,
        write_ds: bool,
        write_ap: bool,
        write_gp: bool,
        min_dr2: f32,
        min_maf: f32,
    },
    Bcf {
        writer: Box<BcfImputedWriter>,
        min_dr2: f32,
        min_maf: f32,
    },
    Bed {
        writer: Box<PlinkBedWriter>,
        hardcall_thresh: f32,
        multiallelic: BedMultiallelic,
        min_dr2: f32,
        min_maf: f32,
    },
    Pgen {
        writer: Box<PlinkPgenWriter>,
        hardcall_only: bool,
        hardcall_thresh: f32,
        multiallelic: BedMultiallelic,
        min_dr2: f32,
        min_maf: f32,
    },
}

impl ChunkAssemblyWriter {
    pub fn from_config(
        cfg: &Config,
        pedigree: &Pedigree,
        gen_map: &GeneticMap,
        default_write_gp: bool,
    ) -> Self {
        let io_opts = io_options_from_config(cfg);
        match cfg.out_format {
            crate::core::OutFormat::Vcf => {
                let out_path = vcf_output_path(&cfg.out);
                let write_gp = cfg.gp || cfg.gprobs || default_write_gp;
                Self::Vcf {
                    writer: Box::new(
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
                    ),
                    write_ds: true,
                    write_ap: cfg.ap,
                    write_gp,
                    min_dr2: cfg.min_dr2,
                    min_maf: cfg.min_maf,
                }
            }
            crate::core::OutFormat::Bcf => {
                let out_path = bcf_output_path(&cfg.out);
                let write_gp = cfg.gp || cfg.gprobs || default_write_gp;
                Self::Bcf {
                    writer: Box::new(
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
                    ),
                    min_dr2: cfg.min_dr2,
                    min_maf: cfg.min_maf,
                }
            }
            crate::core::OutFormat::Bed => Self::Bed {
                writer: Box::new(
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
                ),
                hardcall_thresh: cfg.hardcall_thresh,
                multiallelic: cfg.bed_multiallelic,
                min_dr2: cfg.min_dr2,
                min_maf: cfg.min_maf,
            },
            crate::core::OutFormat::Pgen | crate::core::OutFormat::PgenDosage => {
                let hardcall_only = cfg.out_format == crate::core::OutFormat::Pgen;
                let mode = if hardcall_only {
                    crate::io::PgenWriteMode::HardcallOnly
                } else {
                    crate::io::PgenWriteMode::HardcallAndDosage
                };
                Self::Pgen {
                    writer: Box::new(
                        PlinkPgenWriter::with_options(
                            Path::new(&cfg.out),
                            mode,
                            cfg.hardcall_thresh,
                            cfg.bed_multiallelic,
                            cfg.min_dr2,
                            cfg.min_maf,
                        )
                        .with_pedigree(pedigree.clone())
                        .with_tmp_dir(cfg.tmp_dir.clone())
                        .with_io_options(io_opts),
                    ),
                    hardcall_only,
                    hardcall_thresh: cfg.hardcall_thresh,
                    multiallelic: cfg.bed_multiallelic,
                    min_dr2: cfg.min_dr2,
                    min_maf: cfg.min_maf,
                }
            }
        }
    }

    pub(crate) fn into_writer(self) -> Box<dyn ImputedWriter> {
        match self {
            Self::Vcf { writer, .. } => writer,
            Self::Bcf { writer, .. } => writer,
            Self::Bed { writer, .. } => writer,
            Self::Pgen { writer, .. } => writer,
        }
    }

    fn as_writer_mut(&mut self) -> &mut dyn ImputedWriter {
        match self {
            Self::Vcf { writer, .. } => writer.as_mut(),
            Self::Bcf { writer, .. } => writer.as_mut(),
            Self::Bed { writer, .. } => writer.as_mut(),
            Self::Pgen { writer, .. } => writer.as_mut(),
        }
    }

    fn write_header(&mut self, samples: &SampleTable, chrom_ids: &ChromIds) -> Result<()> {
        self.as_writer_mut().write_header(samples, chrom_ids)
    }

    fn finish(&mut self) -> Result<()> {
        self.as_writer_mut().finish()
    }

    fn shard_format(&self) -> ChunkShardFormat {
        match self {
            Self::Bed {
                hardcall_thresh,
                multiallelic,
                ..
            } => ChunkShardFormat::Bed {
                hardcall_thresh: *hardcall_thresh,
                multiallelic: *multiallelic,
            },
            Self::Pgen {
                hardcall_only,
                hardcall_thresh,
                multiallelic,
                ..
            } => ChunkShardFormat::Pgen {
                hardcall_only: *hardcall_only,
                hardcall_thresh: *hardcall_thresh,
                multiallelic: *multiallelic,
            },
            Self::Vcf {
                write_ds,
                write_ap,
                write_gp,
                ..
            } => ChunkShardFormat::Vcf {
                write_ds: *write_ds,
                write_ap: *write_ap,
                write_gp: *write_gp,
            },
            Self::Bcf { .. } => ChunkShardFormat::Bcf,
        }
    }
}

#[derive(Clone, Copy)]
enum ChunkShardFormat {
    Bed {
        hardcall_thresh: f32,
        multiallelic: BedMultiallelic,
    },
    Pgen {
        hardcall_only: bool,
        hardcall_thresh: f32,
        multiallelic: BedMultiallelic,
    },
    Vcf {
        write_ds: bool,
        write_ap: bool,
        write_gp: bool,
    },
    Bcf,
}

impl ChunkShardFormat {
    #[inline]
    fn hardcall_thresh(self) -> f32 {
        match self {
            Self::Bed {
                hardcall_thresh, ..
            }
            | Self::Pgen {
                hardcall_thresh, ..
            } => hardcall_thresh,
            Self::Vcf { .. } | Self::Bcf => 0.0,
        }
    }

    #[inline]
    fn supports_raw_hardcalls(self) -> bool {
        !matches!(
            self,
            Self::Vcf {
                write_ap: true, ..
            } | Self::Vcf {
                write_gp: true, ..
            }
        )
    }
}

#[derive(Default)]
struct ChunkShardWorkerBufs {
    row_buf: Vec<u8>,
    cell_buf: Vec<u8>,
    sample_scratch: Vec<u8>,
}

struct WindowSiteMeta {
    chrom_idx: u16,
    chrom: String,
    pos: u32,
    end_pos: i32,
    id: String,
    ref_allele: String,
    alt_alleles: Vec<String>,
    imputed: bool,
    has_dosage: bool,
    has_ap: bool,
    has_gp: bool,
    has_dr2_stats: bool,
    sum_al_probs: Vec<f64>,
    sum_al_probs2: Vec<f64>,
}

fn create_chunk_temp_dir(cfg: &Config) -> Result<TempDir> {
    let tmp_dir = if let Some(ref dir) = cfg.tmp_dir {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("failed to create --tmp-dir directory: {}", dir.display()))?;
        tempfile::Builder::new()
            .prefix("beaglers_chunks_")
            .tempdir_in(dir)
            .with_context(|| format!("failed to create scratch directory in {}", dir.display()))?
    } else {
        TempDir::new().context("failed to create temporary directory for sample chunks")?
    };
    log::info!(
        "Using sample-chunk scratch directory: {}",
        tmp_dir.path().display()
    );
    Ok(tmp_dir)
}

/// Runs reference-target phasing/imputation in `--sample-chunk` batches (`O(N_ref + N_chunk)` RAM).
fn read_chrom_ids(
    chrom_ids: &crate::io::SharedChromIds,
) -> Result<std::sync::RwLockReadGuard<'_, ChromIds>> {
    chrom_ids
        .read()
        .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))
}

fn init_chunk_layout(full_samples: &SampleTable, chunk_size: usize) -> (usize, usize, usize) {
    let n_samples = full_samples.len();
    let total_targ_haps: usize = full_samples
        .is_diploid_slice()
        .iter()
        .map(|&d| if d { 2 } else { 1 })
        .sum();
    let n_chunks = n_samples.div_ceil(chunk_size);
    (n_samples, total_targ_haps, n_chunks)
}

#[allow(clippy::too_many_arguments)]
fn prepare_gt_chunk_haps(
    cfg: &Config,
    ped_owned: &Pedigree,
    full_targ_gt: &mut Option<TargetGT>,
    is_last_chunk: bool,
    start: usize,
    end: usize,
    window: &mut Window,
    include_ref: bool,
    all_phased: bool,
    overlap_slot: &mut Option<Arc<HaplotypeMatrix>>,
) -> Result<(Window, HaplotypeMatrix)> {
    let (chunk_targ_gt, chunk_ped) = {
        let _prof = profiler::guard_phase_init();
        let chunk_targ_gt = full_targ_gt.as_ref().unwrap().slice_samples(start, end)?;
        if is_last_chunk {
            *full_targ_gt = None;
        }
        let chunk_ped = ped_owned.slice_samples(start, end)?;
        (chunk_targ_gt, chunk_ped)
    };

    let chunk_window = Window {
        gen_map: Arc::clone(&window.gen_map),
        window_index: window.window_index,
        last_window: window.last_window,
        indices: window.indices.clone(),
        targ_gt: Some(chunk_targ_gt),
        targ_gl: None,
        ref_gt: if include_ref {
            window.ref_gt.take()
        } else {
            None
        },
        restrict_ref_gt: if include_ref {
            window.restrict_ref_gt.take()
        } else {
            None
        },
    };

    let (phased_targ, next_ov) = if all_phased {
        let _prof = profiler::guard_phase_init();
        let mi = &chunk_window.indices;
        let hm = HaplotypeMatrix::from_unphased_or_phased(chunk_window.targ_gt.as_ref().unwrap())?;
        let nov = if mi.targ_next_splice > mi.targ_overlap_start {
            Some(Arc::new(
                hm.restrict_markers(mi.targ_overlap_start..mi.targ_next_splice)?,
            ))
        } else {
            None
        };
        (hm, nov)
    } else {
        phase_or_extract_haps(cfg, &chunk_ped, &chunk_window, overlap_slot.take())?
    };
    *overlap_slot = next_ov;

    Ok((chunk_window, phased_targ))
}

struct PendingWindowShards {
    window_index: usize,
    n_targ_markers: usize,
    n_markers: usize,
    shard_paths: Vec<PathBuf>,
    chunk_counts: Vec<usize>,
    total_targ_haps: usize,
    site_metas: Vec<WindowSiteMeta>,
    log_prefix: Option<&'static str>,
}

#[allow(clippy::too_many_arguments)]
fn run_gt_chunked_windows(
    cfg: &Config,
    chrom_ids: &crate::io::SharedChromIds,
    gen_map: &Arc<GeneticMap>,
    ped_owned: &Pedigree,
    full_samples: &Arc<SampleTable>,
    chunk_size: usize,
    has_ref: bool,
    mut next_win: impl FnMut() -> Result<Option<Window>>,
) -> Result<crate::cli::RunSummary> {
    let (n_samples, total_targ_haps, n_chunks) = init_chunk_layout(full_samples, chunk_size);
    let mut out_writer = ChunkAssemblyWriter::from_config(cfg, ped_owned, gen_map, false);
    let mut next_window = next_win()?;
    out_writer.write_header(full_samples, &*read_chrom_ids(chrom_ids)?)?;
    let shard_fmt = out_writer.shard_format();

    let tmp_dir = create_chunk_temp_dir(cfg)?;
    let tmp_path = tmp_dir.path().to_path_buf();
    let mut summary = crate::cli::RunSummary::default();
    let mut chunk_overlaps: Vec<Option<Arc<HaplotypeMatrix>>> = vec![None; n_chunks];
    let log_prefix = if has_ref { Some("window") } else { None };

    let asm_stats: Result<EmitStats> = std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PendingWindowShards>(0);
        let writer_ref = &mut out_writer;
        let tmp_ref = &tmp_path;
        let asm_handle = scope.spawn(move || -> Result<EmitStats> {
            let mut total_stats = EmitStats::default();
            while let Ok(job) = rx.recv() {
                let w_stats = assemble_window_shards(
                    tmp_ref,
                    job.window_index,
                    &job.shard_paths,
                    &job.chunk_counts,
                    job.total_targ_haps as f64,
                    &job.site_metas,
                    writer_ref,
                )?;
                total_stats.merge(&w_stats);
                match job.log_prefix {
                    Some(prefix) => log::info!(
                        "Processed {prefix} {}: {} target markers, {} reference markers, {} emitted / {} total sites",
                        job.window_index,
                        job.n_targ_markers,
                        job.n_markers,
                        w_stats.emitted_sites,
                        w_stats.total_sites
                    ),
                    None => log::info!(
                        "Processed target-only window {}: {} target markers, {} emitted / {} total sites",
                        job.window_index,
                        job.n_targ_markers,
                        w_stats.emitted_sites,
                        w_stats.total_sites
                    ),
                }
                for p in job.shard_paths {
                    let _ = std::fs::remove_file(p);
                }
            }
            Ok(total_stats)
        });

        let compute_res: Result<()> = (|| {
            while let Some(mut window) = next_window {
                summary.windows += 1;
                let span = crate::cli::format_window_span(&window, &*read_chrom_ids(chrom_ids)?);
                let label = if has_ref {
                    "window"
                } else {
                    "target-only window"
                };
                log::info!("Processing {label} {} ({span})", window.window_index);
                let do_impute = has_ref
                    && cfg.impute
                    && window.indices.n_markers() > window.indices.n_targ_markers();

                let mut full_targ_gt = Some(
                    window
                        .targ_gt
                        .take()
                        .context("sliding window missing targ_gt")?,
                );
                let all_phased = {
                    let gt = full_targ_gt.as_ref().unwrap();
                    gt.is_all_phased() && !has_missing_alleles(gt)
                };

                let mut shard_paths = Vec::with_capacity(n_chunks);
                let mut chunk_counts = Vec::with_capacity(n_chunks);
                let mut site_metas: Vec<WindowSiteMeta> = Vec::new();

                for (c_idx, overlap_slot) in chunk_overlaps.iter_mut().enumerate() {
                    let start = c_idx * chunk_size;
                    let end = (start + chunk_size).min(n_samples);
                    let n_c = end - start;
                    log::info!(
                        "processing chunk {}/{} (samples {}..{}, n={n_c})",
                        c_idx + 1,
                        n_chunks,
                        start,
                        end
                    );
                    chunk_counts.push(n_c);

                    let (mut chunk_window, phased_targ) = prepare_gt_chunk_haps(
                        cfg,
                        ped_owned,
                        &mut full_targ_gt,
                        c_idx + 1 == n_chunks,
                        start,
                        end,
                        &mut window,
                        has_ref,
                        all_phased,
                        overlap_slot,
                    )?;

                    let shard_tag = if has_ref { "" } else { "_targ" };
                    let shard_path = tmp_path
                        .join(format!("w{}{shard_tag}_c{c_idx}.shard", window.window_index));
                    {
                        let mut shard_w = BufWriter::with_capacity(
                            SHARD_WRITE_BUF_BYTES,
                            File::create(&shard_path)?,
                        );
                        let ids = read_chrom_ids(chrom_ids)?;
                        if do_impute {
                            impute_chunk_to_shard(
                                cfg,
                                &chunk_window,
                                &phased_targ,
                                total_targ_haps,
                                &ids,
                                shard_fmt,
                                phased_targ.samples(),
                                n_c,
                                &mut site_metas,
                                &mut shard_w,
                            )?;
                        } else {
                            emit_phased_chunk_to_shard(
                                &chunk_window,
                                &phased_targ,
                                &ids,
                                shard_fmt,
                                &mut site_metas,
                                &mut shard_w,
                            )?;
                        }
                        shard_w.flush()?;
                    }
                    if has_ref {
                        window.ref_gt = chunk_window.ref_gt.take();
                        window.restrict_ref_gt = chunk_window.restrict_ref_gt.take();
                    }
                    shard_paths.push(shard_path);
                }

                let job = PendingWindowShards {
                    window_index: window.window_index,
                    n_targ_markers: window.indices.n_targ_markers(),
                    n_markers: window.indices.n_markers(),
                    shard_paths,
                    chunk_counts,
                    total_targ_haps,
                    site_metas,
                    log_prefix,
                };
                if tx.send(job).is_err() {
                    break;
                }
                next_window = next_win()?;
            }
            Ok(())
        })();

        drop(tx);
        let asm_res = asm_handle
            .join()
            .map_err(|_| anyhow::anyhow!("background shard assembly thread panicked"))?;
        compute_res?;
        asm_res
    });
    summary.stats.merge(&asm_stats?);

    out_writer.finish()?;
    Ok(summary)
}

/// Runs reference-panel phasing + imputation in `--sample-chunk` sample batches (`O(N_ref + N_chunk)` RAM).
pub fn run_ref_targ_chunked(
    cfg: &Config,
    chrom_ids: &crate::io::SharedChromIds,
    gen_map: &Arc<GeneticMap>,
    mut sw: RefTargSlidingWindow,
    chunk_size: usize,
) -> Result<crate::cli::RunSummary> {
    let ped_owned = sw.ped().clone();
    let full_samples = Arc::clone(sw.targ_samples_arc());
    let mut summary = run_gt_chunked_windows(
        cfg,
        chrom_ids,
        gen_map,
        &ped_owned,
        &full_samples,
        chunk_size,
        true,
        || sw.next_window(),
    )?;
    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    Ok(summary)
}

/// Runs reference-panel GL calling + chunked imputation (`--sample-chunk`) with `O(N_ref + N_chunk)` `CsrStateProbs`.
pub fn run_ref_gl_chunked(
    cfg: &Config,
    chrom_ids: &crate::io::SharedChromIds,
    gen_map: &Arc<GeneticMap>,
    mut sw: RefGlSlidingWindow,
    chunk_size: usize,
) -> Result<crate::cli::RunSummary> {
    let ped_owned = sw.ped().clone();
    let full_samples = Arc::clone(sw.targ_samples_arc());
    let (n_samples, total_targ_haps, n_chunks) = init_chunk_layout(&full_samples, chunk_size);

    let mut out_writer =
        ChunkAssemblyWriter::from_config(cfg, &ped_owned, gen_map, !cfg.impute);
    let mut next_window = sw.next_window()?;
    out_writer.write_header(&full_samples, &*read_chrom_ids(chrom_ids)?)?;

    let tmp_dir = create_chunk_temp_dir(cfg)?;
    let mut summary = crate::cli::RunSummary::default();
    let mut overlap_haps: Option<HaplotypeMatrix> = None;

    while let Some(mut window) = next_window {
        summary.windows += 1;
        let span = crate::cli::format_window_span(&window, &*read_chrom_ids(chrom_ids)?);
        log::info!("Processing GL window {} ({span})", window.window_index);
        let (phased_targ, gv, next_overlap) =
            gl_phase_window(cfg, &ped_owned, &window, overlap_haps.as_ref())?;
        overlap_haps = next_overlap;

        let do_impute =
            cfg.impute && window.indices.n_markers() > window.indices.n_targ_markers();
        if !do_impute {
            let ids = read_chrom_ids(chrom_ids)?;
            let w_stats = crate::cli::emit_gv_window(
                cfg,
                &window,
                &phased_targ,
                &gv,
                &ids,
                out_writer.as_writer_mut(),
            )?;
            summary.stats.merge(&w_stats);
            log::info!(
                "Processed GL window {}: {} target markers, {} reference markers, {} emitted / {} total sites",
                window.window_index,
                window.indices.n_targ_markers(),
                window.indices.n_markers(),
                w_stats.emitted_sites,
                w_stats.total_sites
            );
            drop(ids);
            next_window = sw.next_window()?;
            continue;
        }

        let mut shard_paths = Vec::with_capacity(n_chunks);
        let mut chunk_counts = Vec::with_capacity(n_chunks);
        let mut site_metas: Vec<WindowSiteMeta> = Vec::new();

        for c_idx in 0..n_chunks {
            let start = c_idx * chunk_size;
            let end = (start + chunk_size).min(n_samples);
            let n_c = end - start;
            log::info!(
                "processing chunk {}/{} (samples {}..{}, n={n_c})",
                c_idx + 1,
                n_chunks,
                start,
                end
            );
            chunk_counts.push(n_c);

            let (chunk_phased, chunk_samples) = {
                let _prof = profiler::guard_imp_setup();
                let chunk_phased = phased_targ.slice_samples(start, end)?;
                let chunk_samples = chunk_phased.samples_arc().clone();
                (chunk_phased, chunk_samples)
            };
            let mut chunk_window = Window {
                gen_map: Arc::clone(&window.gen_map),
                window_index: window.window_index,
                last_window: window.last_window,
                indices: window.indices.clone(),
                targ_gt: None,
                targ_gl: None,
                ref_gt: window.ref_gt.take(),
                restrict_ref_gt: window.restrict_ref_gt.take(),
            };

            let shard_path = tmp_dir
                .path()
                .join(format!("w{}_gl_c{c_idx}.shard", window.window_index));
            {
                let mut shard_w =
                    BufWriter::with_capacity(SHARD_WRITE_BUF_BYTES, File::create(&shard_path)?);
                let ids = read_chrom_ids(chrom_ids)?;
                impute_chunk_to_shard(
                    cfg,
                    &chunk_window,
                    &chunk_phased,
                    total_targ_haps,
                    &ids,
                    out_writer.shard_format(),
                    &chunk_samples,
                    n_c,
                    &mut site_metas,
                    &mut shard_w,
                )?;
                shard_w.flush()?;
            }
            window.ref_gt = chunk_window.ref_gt.take();
            window.restrict_ref_gt = chunk_window.restrict_ref_gt.take();
            shard_paths.push(shard_path);
        }

        let gl_w_stats = assemble_window_shards(
            tmp_dir.path(),
            window.window_index,
            &shard_paths,
            &chunk_counts,
            total_targ_haps as f64,
            &site_metas,
            &mut out_writer,
        )?;
        summary.stats.merge(&gl_w_stats);
        log::info!(
            "Processed GL window {}: {} target markers, {} reference markers, {} emitted / {} total sites",
            window.window_index,
            window.indices.n_targ_markers(),
            window.indices.n_markers(),
            gl_w_stats.emitted_sites,
            gl_w_stats.total_sites
        );
        for p in shard_paths {
            let _ = std::fs::remove_file(p);
        }
        next_window = sw.next_window()?;
    }

    out_writer.finish()?;
    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    Ok(summary)
}

/// Runs target-only phasing in `--sample-chunk` batches (`O(N_chunk)` RAM).
pub fn run_targ_only_chunked(
    cfg: &Config,
    chrom_ids: &crate::io::SharedChromIds,
    gen_map: &Arc<GeneticMap>,
    mut sw: TargSlidingWindow,
    chunk_size: usize,
) -> Result<crate::cli::RunSummary> {
    let ped_owned = sw.ped().clone();
    let full_samples = Arc::clone(sw.targ_samples_arc());
    let mut summary = run_gt_chunked_windows(
        cfg,
        chrom_ids,
        gen_map,
        &ped_owned,
        &full_samples,
        chunk_size,
        false,
        || sw.next_window(),
    )?;
    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn impute_chunk_to_shard(
    cfg: &Config,
    chunk_window: &Window,
    phased_targ: &HaplotypeMatrix,
    total_targ_haps: usize,
    chrom_ids: &ChromIds,
    fmt: ChunkShardFormat,
    chunk_samples: &SampleTable,
    n_c: usize,
    site_metas: &mut Vec<WindowSiteMeta>,
    shard_w: &mut BufWriter<File>,
) -> Result<()> {
    let imp_data =
        ImpData::new_with_total_targ_haps(cfg, chunk_window, phased_targ, total_targ_haps)?;
    let win_start = chunk_window.indices.prev_splice;
    let win_end = chunk_window.indices.next_splice;
    let active = crate::imp::active_cluster_range(&imp_data, win_start, win_end);
    if active.is_empty() {
        return Ok(());
    }
    let ibs_haps = {
        let _prof = profiler::guard_imp_setup();
        ImpIbs::new(&imp_data)
    };
    let subwindows = plan_imp_subwindows(&imp_data, &ibs_haps, active);
    let options = EmitOptions::from_config(cfg);
    let ref_markers = imp_data.ref_gt().markers();
    let mut site_cursor = 0usize;

    for (hmm_range, emit_range) in subwindows {
        let sub_ref_start = cluster_ref_bounds(&imp_data, win_start, win_end, emit_range.start).0;
        let sub_ref_end =
            cluster_ref_bounds(&imp_data, win_start, win_end, emit_range.end - 1).2;
        let state_probs =
            ImpLS::window_state_probs_with_ibs(&imp_data, &ibs_haps, hmm_range, emit_range);
        stream_imputed_window_shard(
            &imp_data,
            &state_probs,
            chrom_ids,
            sub_ref_start,
            sub_ref_end,
            options,
            fmt.hardcall_thresh(),
            ChunkShardWorkerBufs::default,
            |raw, bufs, out| {
                encode_raw_site_to_buf(
                    fmt,
                    ref_markers,
                    chrom_ids,
                    chunk_samples,
                    n_c,
                    raw,
                    bufs,
                    out,
                )
            },
            |site, bufs, out| {
                encode_summary_site_to_buf(fmt, chunk_samples, n_c, site, bufs, out)
            },
            |task_out: ShardTaskOutput| {
                let _prof = profiler::guard_output_write();
                shard_w.write_all(&task_out.shard_bytes)?;
                for i in 0..task_out.ref_markers.len() {
                    let m = task_out.ref_markers[i] as usize;
                    let (off, na) = task_out.al_spans[i];
                    let off = off as usize;
                    let na = na as usize;
                    let s_probs = &task_out.sum_al_probs[off..off + na];
                    let s_probs2 = &task_out.sum_al_probs2[off..off + na];
                    record_or_accum_marker_meta(
                        site_metas,
                        site_cursor,
                        ref_markers,
                        chrom_ids,
                        m,
                        task_out.imputed_flags[i] != 0,
                        task_out.has_dosage_flags[i] != 0,
                        task_out.has_ap,
                        task_out.has_gp,
                        true,
                        s_probs,
                        s_probs2,
                    );
                    site_cursor += 1;
                }
                Ok(())
            },
        )?;
    }
    Ok(())
}

fn emit_phased_chunk_to_shard(
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    chrom_ids: &ChromIds,
    fmt: ChunkShardFormat,
    site_metas: &mut Vec<WindowSiteMeta>,
    shard_w: &mut BufWriter<File>,
) -> Result<()> {
    const PHASED_SHARD_BATCH: usize = 256;

    let _prof = profiler::guard_output_write();
    let start = window.indices.targ_prev_splice;
    let end = window.indices.targ_next_splice;
    let n_samples = phased_targ.n_samples();
    let n_haps = phased_targ.n_haps();
    let mt = phased_targ.markers();
    let targ_samples = phased_targ.samples();
    let has_ap_flag = matches!(fmt, ChunkShardFormat::Vcf { write_ap: true, .. });
    let has_gp_flag = matches!(
        fmt,
        ChunkShardFormat::Vcf {
            write_ap: true,
            ..
        } | ChunkShardFormat::Vcf {
            write_gp: true,
            ..
        }
    );
    let mut site_cursor = 0usize;

    for batch_start in (start..end).step_by(PHASED_SHARD_BATCH) {
        let batch_end = (batch_start + PHASED_SHARD_BATCH).min(end);
        let batch: Vec<(usize, Vec<f64>, Vec<u8>)> = (batch_start..batch_end)
            .into_par_iter()
            .map_init(ChunkShardWorkerBufs::default, |bufs, m| {
                let alt_raw = mt.alt_raw(m);
                let n_alt = if alt_raw == "." {
                    0
                } else {
                    alt_raw.split(',').count()
                };
                let n_al = 1 + n_alt;
                let mut counts = vec![0.0f64; n_al];
                let mut hap_alleles = Vec::with_capacity(n_haps);
                for h in 0..n_haps {
                    let a = phased_targ.allele(m, h);
                    if (a as usize) < n_al {
                        counts[a as usize] += 1.0;
                    }
                    hap_alleles.push(a);
                }
                let mut encoded = Vec::with_capacity(n_samples / 4 + 32);
                if fmt.supports_raw_hardcalls() {
                    let raw = ShardSiteRaw {
                        ref_marker: m,
                        n_alleles: n_al,
                        imputed: false,
                        hap_alleles: &hap_alleles,
                        dosages: None,
                    };
                    encode_raw_site_to_buf(
                        fmt,
                        mt,
                        chrom_ids,
                        targ_samples,
                        n_samples,
                        &raw,
                        bufs,
                        &mut encoded,
                    )?;
                } else {
                    let chrom_idx = mt.chrom_idx(m);
                    let alt_alleles: Vec<String> = if alt_raw == "." {
                        Vec::new()
                    } else {
                        alt_raw.split(',').map(str::to_owned).collect()
                    };
                    let af: Vec<f32> = if n_haps == 0 {
                        vec![0.0; alt_alleles.len()]
                    } else {
                        (1..n_al)
                            .map(|a| (counts[a] / n_haps as f64) as f32)
                            .collect()
                    };
                    let site = ImputedSiteSummary {
                        chrom_idx,
                        chrom: chrom_ids.id(chrom_idx).to_owned(),
                        pos: mt.pos(m),
                        end_pos: mt.end_pos(m),
                        id: mt.id(m).to_owned(),
                        ref_allele: mt.ref_allele(m).to_owned(),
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
                    encode_summary_site_to_buf(
                        fmt,
                        targ_samples,
                        n_samples,
                        &site,
                        bufs,
                        &mut encoded,
                    )?;
                }
                Ok((m, counts, encoded))
            })
            .collect::<Result<Vec<_>>>()?;

        for (m, counts, encoded) in batch {
            // Counts also act as exact sum_al_probs / sum_al_probs2 for hard-called alleles (p=1 -> p^2=1).
            record_or_accum_marker_meta(
                site_metas,
                site_cursor,
                mt,
                chrom_ids,
                m,
                false,
                false,
                has_ap_flag,
                has_gp_flag,
                false,
                &counts,
                &counts,
            );
            site_cursor += 1;
            shard_w.write_all(&encoded)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_or_accum_marker_meta(
    site_metas: &mut Vec<WindowSiteMeta>,
    site_cursor: usize,
    markers: &MarkerTable,
    chrom_ids: &ChromIds,
    m: usize,
    imputed: bool,
    has_dosage: bool,
    has_ap: bool,
    has_gp: bool,
    has_dr2_stats: bool,
    sum_al_probs: &[f64],
    sum_al_probs2: &[f64],
) {
    if site_cursor == site_metas.len() {
        let chrom_idx = markers.chrom_idx(m);
        let alt_raw = markers.alt_raw(m);
        let alt_alleles: Vec<String> = if alt_raw == "." {
            Vec::new()
        } else {
            alt_raw.split(',').map(str::to_owned).collect()
        };
        site_metas.push(WindowSiteMeta {
            chrom_idx,
            chrom: chrom_ids.id(chrom_idx).to_owned(),
            pos: markers.pos(m),
            end_pos: markers.end_pos(m),
            id: markers.id(m).to_owned(),
            ref_allele: markers.ref_allele(m).to_owned(),
            alt_alleles,
            imputed,
            has_dosage,
            has_ap,
            has_gp,
            has_dr2_stats,
            sum_al_probs: sum_al_probs.to_vec(),
            sum_al_probs2: sum_al_probs2.to_vec(),
        });
    } else {
        let acc = &mut site_metas[site_cursor];
        for (dst, &src) in acc.sum_al_probs.iter_mut().zip(sum_al_probs.iter()) {
            *dst += src;
        }
        for (dst, &src) in acc.sum_al_probs2.iter_mut().zip(sum_al_probs2.iter()) {
            *dst += src;
        }
    }
}

#[inline]
fn plink_alt_indices(
    n_alt: usize,
    multiallelic: BedMultiallelic,
) -> Option<std::ops::RangeInclusive<usize>> {
    if n_alt <= 1 {
        Some(1..=1)
    } else if multiallelic == BedMultiallelic::Split {
        Some(1..=n_alt)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_raw_site_to_buf(
    fmt: ChunkShardFormat,
    markers: &MarkerTable,
    chrom_ids: &ChromIds,
    chunk_samples: &SampleTable,
    n_c: usize,
    site: &ShardSiteRaw<'_>,
    bufs: &mut ChunkShardWorkerBufs,
    out: &mut Vec<u8>,
) -> Result<()> {
    match fmt {
        ChunkShardFormat::Bed { multiallelic, .. } => {
            let Some(range) = plink_alt_indices(site.n_alleles.saturating_sub(1), multiallelic)
            else {
                return Ok(());
            };
            bufs.row_buf.resize(n_c.div_ceil(4), 0);
            for alt_idx in range {
                PlinkBedWriter::encode_raw_biallelic_row_from_haps(
                    site.hap_alleles,
                    n_c,
                    alt_idx,
                    site.n_alleles,
                    &mut bufs.row_buf,
                );
                out.extend_from_slice(&bufs.row_buf);
            }
        }
        ChunkShardFormat::Pgen {
            hardcall_only,
            multiallelic,
            ..
        } => {
            let n_al = site.n_alleles;
            let Some(range) = plink_alt_indices(n_al.saturating_sub(1), multiallelic) else {
                return Ok(());
            };
            let row_bytes = n_c.div_ceil(4);
            let has_ds = !hardcall_only && site.dosages.is_some();
            for alt_idx in range {
                bufs.row_buf.resize(row_bytes, 0);
                encode_raw_pgen_biallelic_row(
                    site.hap_alleles,
                    site.dosages,
                    n_c,
                    alt_idx,
                    n_al,
                    has_ds,
                    &mut bufs.row_buf,
                    &mut bufs.cell_buf,
                );
                out.extend_from_slice(&bufs.row_buf);
                if has_ds {
                    out.extend_from_slice(&bufs.cell_buf);
                }
            }
        }
        ChunkShardFormat::Vcf { write_ds, .. } => {
            bufs.cell_buf.clear();
            let m = site.ref_marker;
            let chrom = chrom_ids.id(markers.chrom_idx(m));
            let pos = markers.pos(m);
            let has_alt = markers.alt_raw(m) != ".";
            format_raw_vcf_sample_cells(
                chrom,
                pos,
                site.n_alleles,
                has_alt,
                chunk_samples,
                site.hap_alleles,
                site.dosages,
                write_ds,
                &mut bufs.sample_scratch,
                &mut bufs.cell_buf,
            )?;
            let len = u32::try_from(bufs.cell_buf.len())
                .context("VCF chunk sample cell row exceeds u32::MAX")?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&bufs.cell_buf);
        }
        ChunkShardFormat::Bcf => {
            let flags = u8::from(site.dosages.is_some());
            out.push(flags);
            out.extend_from_slice(site.hap_alleles);
            if let Some(ds) = site.dosages {
                push_f32_le_slice(out, ds);
            }
        }
    }
    Ok(())
}

fn encode_summary_site_to_buf(
    fmt: ChunkShardFormat,
    chunk_samples: &SampleTable,
    n_c: usize,
    site: &ImputedSiteSummary,
    bufs: &mut ChunkShardWorkerBufs,
    out: &mut Vec<u8>,
) -> Result<()> {
    match fmt {
        ChunkShardFormat::Bed {
            hardcall_thresh,
            multiallelic,
        } => {
            let Some(range) = plink_alt_indices(site.alt_alleles.len(), multiallelic) else {
                return Ok(());
            };
            bufs.row_buf.resize(n_c.div_ceil(4), 0);
            for alt_idx in range {
                PlinkBedWriter::encode_biallelic_row(
                    site,
                    n_c,
                    alt_idx,
                    hardcall_thresh,
                    &mut bufs.row_buf,
                );
                out.extend_from_slice(&bufs.row_buf);
            }
        }
        ChunkShardFormat::Pgen {
            hardcall_only,
            hardcall_thresh,
            multiallelic,
        } => {
            let Some(range) = plink_alt_indices(site.alt_alleles.len(), multiallelic) else {
                return Ok(());
            };
            let row_bytes = n_c.div_ceil(4);
            let n_al = 1 + site.alt_alleles.len();
            let has_ds = !hardcall_only
                && (site.dosages.is_some()
                    || site.hap_allele_probs.is_some()
                    || (site.genotype_probs.is_some() && n_al == 2));
            for alt_idx in range {
                bufs.row_buf.resize(row_bytes, 0);
                encode_pgen_biallelic_row(
                    site,
                    n_c,
                    alt_idx,
                    hardcall_thresh,
                    has_ds,
                    &mut bufs.row_buf,
                    &mut bufs.cell_buf,
                );
                out.extend_from_slice(&bufs.row_buf);
                if has_ds {
                    out.extend_from_slice(&bufs.cell_buf);
                }
            }
        }
        ChunkShardFormat::Vcf {
            write_ds,
            write_ap,
            write_gp,
        } => {
            bufs.cell_buf.clear();
            format_vcf_sample_cells(
                site,
                chunk_samples,
                write_ds,
                write_ap,
                write_gp,
                &mut bufs.cell_buf,
            )?;
            let len = u32::try_from(bufs.cell_buf.len())
                .context("VCF chunk sample cell row exceeds u32::MAX")?;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&bufs.cell_buf);
        }
        ChunkShardFormat::Bcf => {
            let flags = u8::from(site.dosages.is_some())
                | (u8::from(site.hap_allele_probs.is_some()) << 1)
                | (u8::from(site.genotype_probs.is_some()) << 2);
            out.push(flags);
            out.extend_from_slice(&site.hap_alleles);
            if let Some(ref ds) = site.dosages {
                push_f32_le_slice(out, ds);
            }
            if let Some(ref ap) = site.hap_allele_probs {
                push_f32_le_slice(out, ap);
            }
            if let Some(ref gp) = site.genotype_probs {
                push_f32_le_slice(out, gp);
            }
        }
    }
    Ok(())
}

fn assemble_window_shards(
    tmp_dir: &Path,
    win_idx: usize,
    shard_paths: &[PathBuf],
    chunk_counts: &[usize],
    n_input_targ_haps_total: f64,
    site_metas: &[WindowSiteMeta],
    out_writer: &mut ChunkAssemblyWriter,
) -> Result<EmitStats> {
    let _prof = profiler::guard_output_write();
    if shard_paths.len() > MAX_OPEN_SHARDS {
        let (coalesced_paths, coalesced_counts) = coalesce_shards(
            tmp_dir,
            win_idx,
            shard_paths,
            chunk_counts,
            site_metas,
            out_writer,
        )?;
        let res = assemble_open_shards(
            &coalesced_paths,
            &coalesced_counts,
            n_input_targ_haps_total,
            site_metas,
            out_writer,
        );
        for p in coalesced_paths {
            let _ = std::fs::remove_file(p);
        }
        return res;
    }

    assemble_open_shards(
        shard_paths,
        chunk_counts,
        n_input_targ_haps_total,
        site_metas,
        out_writer,
    )
}

fn coalesce_shards(
    tmp_dir: &Path,
    win_idx: usize,
    shard_paths: &[PathBuf],
    chunk_counts: &[usize],
    site_metas: &[WindowSiteMeta],
    out_writer: &ChunkAssemblyWriter,
) -> Result<(Vec<PathBuf>, Vec<usize>)> {
    let mut cur_paths = shard_paths.to_vec();
    let mut cur_counts = chunk_counts.to_vec();
    let mut level = 0usize;

    while cur_paths.len() > MAX_OPEN_SHARDS {
        let mut next_paths = Vec::new();
        let mut next_counts = Vec::new();
        for (batch_idx, (paths_b, counts_b)) in cur_paths
            .chunks(MAX_OPEN_SHARDS)
            .zip(cur_counts.chunks(MAX_OPEN_SHARDS))
            .enumerate()
        {
            let super_path = tmp_dir
                .path_join_super(win_idx, level, batch_idx);
            let total_c: usize = counts_b.iter().sum();
            let mut readers: Vec<BufReader<File>> = paths_b
                .iter()
                .map(|p| Ok(BufReader::with_capacity(256 * 1024, File::open(p)?)))
                .collect::<Result<Vec<_>>>()?;
            let mut super_w = BufWriter::with_capacity(1024 * 1024, File::create(&super_path)?);

            match out_writer {
                ChunkAssemblyWriter::Bed { multiallelic, .. } => {
                    let mut bufs: Vec<Vec<u8>> =
                        counts_b.iter().map(|&n| vec![0u8; n.div_ceil(4)]).collect();
                    let mut merged = vec![0u8; total_c.div_ceil(4)];
                    for meta in site_metas {
                        let n_rows = if meta.alt_alleles.len() <= 1 {
                            1
                        } else if *multiallelic == BedMultiallelic::Split {
                            meta.alt_alleles.len()
                        } else {
                            0
                        };
                        for _ in 0..n_rows {
                            for (r, buf) in readers.iter_mut().zip(bufs.iter_mut()) {
                                r.read_exact(buf)?;
                            }
                            let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
                            bit_interleave_2bit_rows(&refs, counts_b, &mut merged);
                            super_w.write_all(&merged)?;
                        }
                    }
                }
                ChunkAssemblyWriter::Pgen {
                    hardcall_only,
                    multiallelic,
                    ..
                } => {
                    let mut gt_bufs: Vec<Vec<u8>> =
                        counts_b.iter().map(|&n| vec![0u8; n.div_ceil(4)]).collect();
                    let mut ds_bufs: Vec<Vec<u8>> = if *hardcall_only {
                        Vec::new()
                    } else {
                        counts_b.iter().map(|&n| vec![0u8; n * 2]).collect()
                    };
                    let mut merged_gt = vec![0u8; total_c.div_ceil(4)];
                    for meta in site_metas {
                        let n_rows = if meta.alt_alleles.len() <= 1 {
                            1
                        } else if *multiallelic == BedMultiallelic::Split {
                            meta.alt_alleles.len()
                        } else {
                            0
                        };
                        let has_ds = !*hardcall_only && meta.has_dosage;
                        for _ in 0..n_rows {
                            for (i, r) in readers.iter_mut().enumerate() {
                                r.read_exact(&mut gt_bufs[i])?;
                                if has_ds {
                                    r.read_exact(&mut ds_bufs[i])?;
                                }
                            }
                            let refs: Vec<&[u8]> = gt_bufs.iter().map(Vec::as_slice).collect();
                            bit_interleave_2bit_rows(&refs, counts_b, &mut merged_gt);
                            super_w.write_all(&merged_gt)?;
                            if has_ds {
                                for ds in &ds_bufs {
                                    super_w.write_all(ds)?;
                                }
                            }
                        }
                    }
                }
                ChunkAssemblyWriter::Vcf { .. } => {
                    let mut merged_cells = Vec::new();
                    let mut cell_tmp = Vec::new();
                    for _ in site_metas {
                        merged_cells.clear();
                        for r in &mut readers {
                            let mut len_b = [0u8; 4];
                            r.read_exact(&mut len_b)?;
                            let len = u32::from_le_bytes(len_b) as usize;
                            cell_tmp.resize(len, 0);
                            r.read_exact(&mut cell_tmp)?;
                            merged_cells.extend_from_slice(&cell_tmp);
                        }
                        let total_len = u32::try_from(merged_cells.len())?;
                        super_w.write_all(&total_len.to_le_bytes())?;
                        super_w.write_all(&merged_cells)?;
                    }
                }
                ChunkAssemblyWriter::Bcf { .. } => {
                    let mut merged_hap = Vec::new();
                    let mut merged_ds = Vec::new();
                    let mut merged_ap = Vec::new();
                    let mut merged_gp = Vec::new();
                    let mut tmp = Vec::new();
                    for meta in site_metas {
                        let n_alt = meta.alt_alleles.len();
                        let n_al = 1 + n_alt;
                        let n_gt = (n_al * (n_al + 1)) >> 1;
                        merged_hap.clear();
                        merged_ds.clear();
                        merged_ap.clear();
                        merged_gp.clear();
                        let mut combined_flags = 0u8;
                        for (i, r) in readers.iter_mut().enumerate() {
                            let n_c = counts_b[i];
                            let mut f = [0u8; 1];
                            r.read_exact(&mut f)?;
                            if i == 0 {
                                combined_flags = f[0];
                            }
                            let hap_len = 2 * n_c;
                            tmp.resize(hap_len, 0);
                            r.read_exact(&mut tmp)?;
                            merged_hap.extend_from_slice(&tmp);
                            if (f[0] & 1) != 0 {
                                let len = n_c * n_alt * 4;
                                tmp.resize(len, 0);
                                r.read_exact(&mut tmp)?;
                                merged_ds.extend_from_slice(&tmp);
                            }
                            if (f[0] & 2) != 0 {
                                let len = 2 * n_c * n_al * 4;
                                tmp.resize(len, 0);
                                r.read_exact(&mut tmp)?;
                                merged_ap.extend_from_slice(&tmp);
                            }
                            if (f[0] & 4) != 0 {
                                let len = n_c * n_gt * 4;
                                tmp.resize(len, 0);
                                r.read_exact(&mut tmp)?;
                                merged_gp.extend_from_slice(&tmp);
                            }
                        }
                        super_w.write_all(&[combined_flags])?;
                        super_w.write_all(&merged_hap)?;
                        super_w.write_all(&merged_ds)?;
                        super_w.write_all(&merged_ap)?;
                        super_w.write_all(&merged_gp)?;
                    }
                }
            }
            super_w.flush()?;
            next_paths.push(super_path);
            next_counts.push(total_c);
        }
        if level > 0 {
            for p in cur_paths {
                let _ = std::fs::remove_file(p);
            }
        }
        cur_paths = next_paths;
        cur_counts = next_counts;
        level += 1;
    }

    Ok((cur_paths, cur_counts))
}

trait PathJoinSuper {
    fn path_join_super(&self, win_idx: usize, level: usize, batch_idx: usize) -> PathBuf;
}

impl PathJoinSuper for Path {
    fn path_join_super(&self, win_idx: usize, level: usize, batch_idx: usize) -> PathBuf {
        self.join(format!("w{win_idx}_super_l{level}_b{batch_idx}.shard"))
    }
}

fn evaluate_site_qc(
    meta: &WindowSiteMeta,
    n_input_targ_haps_total: f64,
    min_dr2: f32,
    min_maf: f32,
    stats: &mut EmitStats,
) -> Option<(f32, Vec<f32>, Vec<f32>)> {
    stats.total_sites += 1;
    let (dr2, max_maf, af, allele_dr2) = finalize_site_stats(meta, n_input_targ_haps_total);
    let pass_dr2 = dr2 >= min_dr2;
    let pass_maf = max_maf >= min_maf;
    if !pass_dr2 || !pass_maf {
        if !pass_dr2 {
            stats.filtered_dr2 += 1;
        }
        if !pass_maf {
            stats.filtered_maf += 1;
        }
        None
    } else {
        Some((dr2, af, allele_dr2))
    }
}

#[allow(clippy::too_many_arguments)]
fn assemble_2bit_shards<State, FReadRow, FWriteMerged>(
    site_metas: &[WindowSiteMeta],
    readers: &mut [BufReader<File>],
    multiallelic: BedMultiallelic,
    min_dr2: f32,
    min_maf: f32,
    read_dosage: bool,
    n_input_targ_haps_total: f64,
    stats: &mut EmitStats,
    state: &mut State,
    mut read_row: FReadRow,
    mut write_merged: FWriteMerged,
) -> Result<()>
where
    FReadRow: FnMut(&mut State, &mut [BufReader<File>], bool) -> Result<()>,
    FWriteMerged: FnMut(&mut State, &WindowSiteMeta, &str, f32, f32, bool) -> Result<()>,
{
    for meta in site_metas {
        let has_ds = read_dosage && meta.has_dosage;
        let Some((dr2, af, allele_dr2)) =
            evaluate_site_qc(meta, n_input_targ_haps_total, min_dr2, min_maf, stats)
        else {
            let n_shard_rows = if meta.alt_alleles.len() <= 1 {
                1
            } else if multiallelic == BedMultiallelic::Split {
                meta.alt_alleles.len()
            } else {
                0
            };
            for _ in 0..n_shard_rows {
                read_row(state, readers, has_ds)?;
            }
            continue;
        };

        let mut wrote_any = false;
        if meta.alt_alleles.is_empty() {
            read_row(state, readers, has_ds)?;
            write_merged(state, meta, ".", 0.0, dr2, has_ds)?;
            wrote_any = true;
        } else if meta.alt_alleles.len() == 1 {
            read_row(state, readers, has_ds)?;
            let af_val = af[0];
            if af_val.min(1.0 - af_val) >= min_maf {
                write_merged(state, meta, &meta.alt_alleles[0], af_val, allele_dr2[0], has_ds)?;
                wrote_any = true;
            }
        } else if multiallelic == BedMultiallelic::Split {
            for (k, alt) in meta.alt_alleles.iter().enumerate() {
                read_row(state, readers, has_ds)?;
                let af_val = af[k];
                if af_val.min(1.0 - af_val) < min_maf {
                    continue;
                }
                write_merged(state, meta, alt, af_val, allele_dr2[k], has_ds)?;
                wrote_any = true;
            }
        }
        if wrote_any {
            stats.emitted_sites += 1;
        }
    }
    Ok(())
}

fn assemble_open_shards(
    shard_paths: &[PathBuf],
    chunk_counts: &[usize],
    n_input_targ_haps_total: f64,
    site_metas: &[WindowSiteMeta],
    out_writer: &mut ChunkAssemblyWriter,
) -> Result<EmitStats> {
    struct Pending2BitRow {
        chrom_idx: u16,
        chrom: String,
        pos: u32,
        id: String,
        ref_allele: String,
        alt: String,
        af: f32,
        dr2: f32,
        imputed: bool,
        ds_off: usize,
    }

    let mut readers: Vec<BufReader<File>> = shard_paths
        .iter()
        .map(|p| Ok(BufReader::with_capacity(SHARD_READ_BUF_BYTES, File::open(p)?)))
        .collect::<Result<Vec<_>>>()?;
    let n_total_samples: usize = chunk_counts.iter().sum();
    let mut stats = EmitStats::default();

    match out_writer {
        ChunkAssemblyWriter::Bed {
            writer,
            multiallelic,
            min_dr2,
            min_maf,
            ..
        } => {
            let chunk_gt_lens: Vec<usize> =
                chunk_counts.iter().map(|&n| n.div_ceil(4)).collect();
            let row_shard_gt_bytes: usize = chunk_gt_lens.iter().sum();
            let merged_gt_len = n_total_samples.div_ceil(4);
            let batch_cap = (32 * 1024 * 1024 / merged_gt_len.max(1)).clamp(8, 256);

            let mut cur_row_gt = vec![0u8; row_shard_gt_bytes];
            let mut gt_batch_slab = Vec::with_capacity(batch_cap * row_shard_gt_bytes);
            let mut merged_gt_slab = Vec::with_capacity(batch_cap * merged_gt_len);
            let mut pending: Vec<Pending2BitRow> = Vec::with_capacity(batch_cap);

            let flush_bed_batch = |pending: &mut Vec<Pending2BitRow>,
                                   gt_batch_slab: &mut Vec<u8>,
                                   merged_gt_slab: &mut Vec<u8>,
                                   w: &mut Box<PlinkBedWriter>|
             -> Result<()> {
                if pending.is_empty() {
                    return Ok(());
                }
                let n_rows = pending.len();
                merged_gt_slab.resize(n_rows * merged_gt_len, 0);
                merged_gt_slab
                    .par_chunks_exact_mut(merged_gt_len)
                    .zip(gt_batch_slab.par_chunks_exact(row_shard_gt_bytes))
                    .for_each_init(
                        || Vec::with_capacity(chunk_gt_lens.len()),
                        |refs, (out, src)| {
                            refs.clear();
                            let mut off = 0usize;
                            for &c_len in &chunk_gt_lens {
                                refs.push(&src[off..off + c_len]);
                                off += c_len;
                            }
                            bit_interleave_2bit_rows(refs, chunk_counts, out);
                        },
                    );
                for (p, merged) in pending
                    .iter()
                    .zip(merged_gt_slab.chunks_exact(merged_gt_len))
                {
                    w.write_prebuilt_biallelic_row(
                        p.chrom_idx,
                        &p.chrom,
                        p.pos,
                        &p.id,
                        &p.ref_allele,
                        &p.alt,
                        p.af,
                        p.dr2,
                        p.imputed,
                        merged,
                    )?;
                }
                pending.clear();
                gt_batch_slab.clear();
                Ok(())
            };

            let mut state = (
                &mut cur_row_gt,
                &mut pending,
                &mut gt_batch_slab,
                &mut merged_gt_slab,
                writer,
            );
            assemble_2bit_shards(
                site_metas,
                &mut readers,
                *multiallelic,
                *min_dr2,
                *min_maf,
                false,
                n_input_targ_haps_total,
                &mut stats,
                &mut state,
                |(cur_gt, _, _, _, _), rds, _| {
                    let mut off = 0usize;
                    for (r, &c_len) in rds.iter_mut().zip(chunk_gt_lens.iter()) {
                        r.read_exact(&mut cur_gt[off..off + c_len])?;
                        off += c_len;
                    }
                    Ok(())
                },
                |(cur_gt, pending, gt_slab, m_slab, w), meta, alt, af_val, dr2_val, _| {
                    gt_slab.extend_from_slice(cur_gt);
                    pending.push(Pending2BitRow {
                        chrom_idx: meta.chrom_idx,
                        chrom: meta.chrom.clone(),
                        pos: meta.pos,
                        id: meta.id.clone(),
                        ref_allele: meta.ref_allele.clone(),
                        alt: alt.to_owned(),
                        af: af_val,
                        dr2: dr2_val,
                        imputed: meta.imputed,
                        ds_off: usize::MAX,
                    });
                    if pending.len() >= batch_cap {
                        flush_bed_batch(pending, gt_slab, m_slab, w)?;
                    }
                    Ok(())
                },
            )?;
            let (_, pending, gt_slab, m_slab, w) = state;
            flush_bed_batch(pending, gt_slab, m_slab, w)?;
        }
        ChunkAssemblyWriter::Pgen {
            writer,
            hardcall_only,
            multiallelic,
            min_dr2,
            min_maf,
            ..
        } => {
            let chunk_gt_lens: Vec<usize> =
                chunk_counts.iter().map(|&n| n.div_ceil(4)).collect();
            let chunk_ds_lens: Vec<usize> = chunk_counts.iter().map(|&n| n * 2).collect();
            let row_shard_gt_bytes: usize = chunk_gt_lens.iter().sum();
            let merged_gt_len = n_total_samples.div_ceil(4);
            let merged_ds_len = n_total_samples * 2;
            let row_bytes = merged_gt_len + if *hardcall_only { 0 } else { merged_ds_len };
            let batch_cap = (32 * 1024 * 1024 / row_bytes.max(1)).clamp(8, 256);

            let mut cur_row_gt = vec![0u8; row_shard_gt_bytes];
            let mut cur_row_ds = if *hardcall_only {
                Vec::new()
            } else {
                vec![0u8; merged_ds_len]
            };
            let mut gt_batch_slab = Vec::with_capacity(batch_cap * row_shard_gt_bytes);
            let mut ds_batch_slab = if *hardcall_only {
                Vec::new()
            } else {
                Vec::with_capacity(batch_cap * merged_ds_len)
            };
            let mut merged_gt_slab = Vec::with_capacity(batch_cap * merged_gt_len);
            let mut pending: Vec<Pending2BitRow> = Vec::with_capacity(batch_cap);

            let flush_pgen_batch = |pending: &mut Vec<Pending2BitRow>,
                                    gt_batch_slab: &mut Vec<u8>,
                                    ds_batch_slab: &mut Vec<u8>,
                                    merged_gt_slab: &mut Vec<u8>,
                                    w: &mut Box<PlinkPgenWriter>|
             -> Result<()> {
                if pending.is_empty() {
                    return Ok(());
                }
                let n_rows = pending.len();
                merged_gt_slab.resize(n_rows * merged_gt_len, 0);
                merged_gt_slab
                    .par_chunks_exact_mut(merged_gt_len)
                    .zip(gt_batch_slab.par_chunks_exact(row_shard_gt_bytes))
                    .for_each_init(
                        || Vec::with_capacity(chunk_gt_lens.len()),
                        |refs, (out, src)| {
                            refs.clear();
                            let mut off = 0usize;
                            for &c_len in &chunk_gt_lens {
                                refs.push(&src[off..off + c_len]);
                                off += c_len;
                            }
                            bit_interleave_2bit_rows(refs, chunk_counts, out);
                        },
                    );
                for (p, merged) in pending
                    .iter()
                    .zip(merged_gt_slab.chunks_exact(merged_gt_len))
                {
                    let ds_slice = if p.ds_off == usize::MAX {
                        None
                    } else {
                        Some(&ds_batch_slab[p.ds_off..p.ds_off + merged_ds_len])
                    };
                    w.write_prebuilt_biallelic_row(
                        &p.chrom,
                        p.pos,
                        &p.id,
                        &p.ref_allele,
                        &p.alt,
                        p.af,
                        p.dr2,
                        p.imputed,
                        merged,
                        ds_slice,
                    )?;
                }
                pending.clear();
                gt_batch_slab.clear();
                ds_batch_slab.clear();
                Ok(())
            };

            let mut state = (
                &mut cur_row_gt,
                &mut cur_row_ds,
                &mut pending,
                &mut gt_batch_slab,
                &mut ds_batch_slab,
                &mut merged_gt_slab,
                writer,
            );
            assemble_2bit_shards(
                site_metas,
                &mut readers,
                *multiallelic,
                *min_dr2,
                *min_maf,
                !*hardcall_only,
                n_input_targ_haps_total,
                &mut stats,
                &mut state,
                |(cur_gt, cur_ds, _, _, _, _, _), rds, has_ds| {
                    let mut gt_off = 0usize;
                    let mut ds_off = 0usize;
                    for (i, r) in rds.iter_mut().enumerate() {
                        let g_len = chunk_gt_lens[i];
                        r.read_exact(&mut cur_gt[gt_off..gt_off + g_len])?;
                        gt_off += g_len;
                        if has_ds {
                            let d_len = chunk_ds_lens[i];
                            r.read_exact(&mut cur_ds[ds_off..ds_off + d_len])?;
                            ds_off += d_len;
                        }
                    }
                    Ok(())
                },
                |(cur_gt, cur_ds, pending, gt_slab, ds_slab, m_slab, w),
                 meta,
                 alt,
                 af_val,
                 dr2_val,
                 has_ds| {
                    gt_slab.extend_from_slice(cur_gt);
                    let ds_off = if has_ds {
                        let off = ds_slab.len();
                        ds_slab.extend_from_slice(cur_ds);
                        off
                    } else {
                        usize::MAX
                    };
                    pending.push(Pending2BitRow {
                        chrom_idx: meta.chrom_idx,
                        chrom: meta.chrom.clone(),
                        pos: meta.pos,
                        id: meta.id.clone(),
                        ref_allele: meta.ref_allele.clone(),
                        alt: alt.to_owned(),
                        af: af_val,
                        dr2: dr2_val,
                        imputed: meta.imputed,
                        ds_off,
                    });
                    if pending.len() >= batch_cap {
                        flush_pgen_batch(pending, gt_slab, ds_slab, m_slab, w)?;
                    }
                    Ok(())
                },
            )?;
            let (_, _, pending, gt_slab, ds_slab, m_slab, w) = state;
            flush_pgen_batch(pending, gt_slab, ds_slab, m_slab, w)?;
        }
        ChunkAssemblyWriter::Vcf {
            writer,
            write_ds,
            write_ap,
            write_gp,
            min_dr2,
            min_maf,
        } => {
            const VCF_BATCH: usize = 64;
            let mut batch_lines: Vec<Vec<u8>> = Vec::with_capacity(VCF_BATCH);
            let mut cell_tmp = Vec::new();
            let mut len_b = [0u8; 4];

            for meta in site_metas {
                let Some((dr2, af, allele_dr2)) =
                    evaluate_site_qc(meta, n_input_targ_haps_total, *min_dr2, *min_maf, &mut stats)
                else {
                    for r in &mut readers {
                        r.read_exact(&mut len_b)?;
                        let len = u32::from_le_bytes(len_b) as usize;
                        cell_tmp.resize(len, 0);
                        r.read_exact(&mut cell_tmp)?;
                    }
                    continue;
                };
                stats.emitted_sites += 1;

                let stub_site = ImputedSiteSummary {
                    chrom_idx: meta.chrom_idx,
                    chrom: meta.chrom.clone(),
                    pos: meta.pos,
                    end_pos: meta.end_pos,
                    id: meta.id.clone(),
                    ref_allele: meta.ref_allele.clone(),
                    alt_alleles: meta.alt_alleles.clone(),
                    af,
                    dr2,
                    allele_dr2,
                    imputed: meta.imputed,
                    hap_alleles: Vec::new(),
                    dosages: if meta.has_dosage { Some(Vec::new()) } else { None },
                    hap_allele_probs: if meta.has_ap { Some(Vec::new()) } else { None },
                    genotype_probs: if meta.has_gp { Some(Vec::new()) } else { None },
                };

                let mut line = Vec::with_capacity(256 + n_total_samples * 8);
                format_vcf_record_prefix(&stub_site, *write_ds, *write_ap, *write_gp, &mut line);
                for r in &mut readers {
                    r.read_exact(&mut len_b)?;
                    let len = u32::from_le_bytes(len_b) as usize;
                    let old_len = line.len();
                    line.resize(old_len + len, 0);
                    r.read_exact(&mut line[old_len..old_len + len])?;
                }
                line.push(b'\n');
                batch_lines.push(line);

                if batch_lines.len() >= VCF_BATCH {
                    let refs: Vec<&[u8]> = batch_lines.iter().map(Vec::as_slice).collect();
                    writer.write_raw_lines_batch(&refs)?;
                    batch_lines.clear();
                }
            }
            if !batch_lines.is_empty() {
                let refs: Vec<&[u8]> = batch_lines.iter().map(Vec::as_slice).collect();
                writer.write_raw_lines_batch(&refs)?;
            }
        }
        ChunkAssemblyWriter::Bcf {
            writer,
            min_dr2,
            min_maf,
        } => {
            const BCF_BATCH: usize = 64;
            let mut batch_sites: Vec<ImputedSiteSummary> = Vec::with_capacity(BCF_BATCH);
            let mut tmp = Vec::new();
            let read_f32_vec =
                |r: &mut BufReader<File>, tmp: &mut Vec<u8>, len_f32: usize, dst: &mut Vec<f32>| -> Result<()> {
                    tmp.resize(len_f32 * 4, 0);
                    r.read_exact(tmp)?;
                    for b in tmp.as_chunks::<4>().0 {
                        dst.push(f32::from_le_bytes(*b));
                    }
                    Ok(())
                };

            for meta in site_metas {
                let n_alt = meta.alt_alleles.len();
                let n_al = 1 + n_alt;
                let n_gt = (n_al * (n_al + 1)) >> 1;
                let Some((dr2, af, allele_dr2)) =
                    evaluate_site_qc(meta, n_input_targ_haps_total, *min_dr2, *min_maf, &mut stats)
                else {
                    for (i, r) in readers.iter_mut().enumerate() {
                        let n_c = chunk_counts[i];
                        let mut f = [0u8; 1];
                        r.read_exact(&mut f)?;
                        let skip_bytes = 2 * n_c
                            + if (f[0] & 1) != 0 { n_c * n_alt * 4 } else { 0 }
                            + if (f[0] & 2) != 0 { 2 * n_c * n_al * 4 } else { 0 }
                            + if (f[0] & 4) != 0 { n_c * n_gt * 4 } else { 0 };
                        tmp.resize(skip_bytes, 0);
                        r.read_exact(&mut tmp)?;
                    }
                    continue;
                };
                stats.emitted_sites += 1;

                let mut hap_alleles = Vec::with_capacity(2 * n_total_samples);
                let mut dosages = Vec::new();
                let mut hap_allele_probs = Vec::new();
                let mut genotype_probs = Vec::new();
                let mut combined_flags = 0u8;

                for (i, r) in readers.iter_mut().enumerate() {
                    let n_c = chunk_counts[i];
                    let mut f = [0u8; 1];
                    r.read_exact(&mut f)?;
                    if i == 0 {
                        combined_flags = f[0];
                        if (combined_flags & 1) != 0 {
                            dosages.reserve(n_total_samples * n_alt);
                        }
                        if (combined_flags & 2) != 0 {
                            hap_allele_probs.reserve(2 * n_total_samples * n_al);
                        }
                        if (combined_flags & 4) != 0 {
                            genotype_probs.reserve(n_total_samples * n_gt);
                        }
                    }
                    tmp.resize(2 * n_c, 0);
                    r.read_exact(&mut tmp)?;
                    hap_alleles.extend_from_slice(&tmp);
                    if (f[0] & 1) != 0 {
                        read_f32_vec(r, &mut tmp, n_c * n_alt, &mut dosages)?;
                    }
                    if (f[0] & 2) != 0 {
                        read_f32_vec(r, &mut tmp, 2 * n_c * n_al, &mut hap_allele_probs)?;
                    }
                    if (f[0] & 4) != 0 {
                        read_f32_vec(r, &mut tmp, n_c * n_gt, &mut genotype_probs)?;
                    }
                }

                batch_sites.push(ImputedSiteSummary {
                    chrom_idx: meta.chrom_idx,
                    chrom: meta.chrom.clone(),
                    pos: meta.pos,
                    end_pos: meta.end_pos,
                    id: meta.id.clone(),
                    ref_allele: meta.ref_allele.clone(),
                    alt_alleles: meta.alt_alleles.clone(),
                    af,
                    dr2,
                    allele_dr2,
                    imputed: meta.imputed,
                    hap_alleles,
                    dosages: ((combined_flags & 1) != 0).then_some(dosages),
                    hap_allele_probs: ((combined_flags & 2) != 0).then_some(hap_allele_probs),
                    genotype_probs: ((combined_flags & 4) != 0).then_some(genotype_probs),
                });

                if batch_sites.len() >= BCF_BATCH {
                    writer.write_sites_batch(&batch_sites)?;
                    batch_sites.clear();
                }
            }
            if !batch_sites.is_empty() {
                writer.write_sites_batch(&batch_sites)?;
            }
        }
    }

    Ok(stats)
}

fn finalize_site_stats(
    meta: &WindowSiteMeta,
    n_input_targ_haps_total: f64,
) -> (f32, f32, Vec<f32>, Vec<f32>) {
    let na = 1 + meta.alt_alleles.len();
    if na <= 1 {
        return (
            if meta.imputed { 0.0 } else { 1.0 },
            0.0,
            Vec::new(),
            Vec::new(),
        );
    }
    if !meta.imputed && !meta.has_dr2_stats {
        let mut af = Vec::with_capacity(na - 1);
        let mut af_sum = 0.0f32;
        let mut first = 0.0f32;
        let mut second = 0.0f32;
        for &sum_p in meta.sum_al_probs.iter().take(na).skip(1) {
            let f = if n_input_targ_haps_total > 0.0 {
                ((sum_p / n_input_targ_haps_total).max(0.0)) as f32
            } else {
                0.0
            };
            af.push(f);
            af_sum += f;
            if f >= first {
                second = first;
                first = f;
            } else if f > second {
                second = f;
            }
        }
        let p0 = (1.0 - af_sum).max(0.0);
        let maf = if p0 >= first {
            first
        } else if p0 > second {
            p0
        } else {
            second
        };
        return (1.0, maf, af, vec![1.0; na - 1]);
    }

    let (dr2, maf) = compute_site_dr2_and_maf(
        &meta.sum_al_probs,
        &meta.sum_al_probs2,
        n_input_targ_haps_total,
    );
    let mut af = Vec::with_capacity(na - 1);
    let mut allele_dr2 = Vec::with_capacity(na - 1);
    for a in 1..na {
        af.push((meta.sum_al_probs[a] / n_input_targ_haps_total) as f32);
        let d = beagle_dr2(
            meta.sum_al_probs[a],
            meta.sum_al_probs2[a],
            n_input_targ_haps_total,
        );
        allele_dr2.push(d);
    }
    (dr2, maf, af, allele_dr2)
}
