//! CLI pipeline orchestration for `beaglers`.

use anyhow::{Context, Result, bail};
use beaglers_core::{
    ChromIds, Config, GeneticMap, HaplotypeMatrix, JavaRng, OutFormat, Pedigree, TargetGT, Window,
};
use beaglers_imp::{EmitStats, impute_window};
use beaglers_io::{
    Bref3Reader, ExcludeFilters, ImputedSiteSummary, ImputedWriter, PlinkBedReader, PlinkBedWriter,
    RefRecordIter, RefTargSlidingWindow, SharedChromIds, TargSlidingWindow, TargetRecordIter,
    VcfImputedWriter, VcfRefReader, VcfTargetReader, new_shared_chrom_ids,
};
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
    let cfg = {
        let mut ids = chrom_ids
            .write()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        Config::parse_args(args, &mut ids)?
    };
    Ok((cfg, chrom_ids))
}

/// Convenience entry point that parses `args` and executes the pipeline.
pub fn run_from_args<S: AsRef<str>>(args: &[S]) -> Result<RunSummary> {
    let (cfg, chrom_ids) = parse_cli_args(args)?;
    run_with_config(cfg, chrom_ids)
}

/// Executes the `beaglers` pipeline for a parsed `Config` and shared `ChromIds`.
pub fn run_with_config(cfg: Config, chrom_ids: SharedChromIds) -> Result<RunSummary> {
    validate_config(&cfg)?;

    let filters = ExcludeFilters::from_paths(
        cfg.exclude_samples.as_deref(),
        cfg.exclude_markers.as_deref(),
        cfg.chrom_int,
    )?;

    let explicit_map = load_explicit_genetic_map(&cfg, &chrom_ids)?;

    if let Some(ref gt_path) = cfg.gt {
        let targ_it = VcfTargetReader::open_with(
            gt_path,
            Arc::clone(&chrom_ids),
            filters.clone(),
            cfg.ped.as_deref(),
        )?;
        let gen_map = Arc::new(explicit_map.unwrap_or_default());
        let ped = targ_it.pedigree().cloned();
        dispatch_ref_and_run(
            &cfg,
            chrom_ids,
            filters,
            gen_map,
            ped,
            targ_it,
            false,
        )
    } else if let Some(ref bed_path) = cfg.bed {
        let targ_it = PlinkBedReader::open_with(bed_path, Arc::clone(&chrom_ids), filters.clone())?;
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
            None => TargetRecordIter::pedigree(&targ_it).cloned(),
        };
        dispatch_ref_and_run(
            &cfg,
            chrom_ids,
            filters,
            gen_map,
            ped,
            targ_it,
            true,
        )
    } else {
        unreachable!("validated in validate_config")
    }
}

fn validate_config(cfg: &Config) -> Result<()> {
    if cfg.out.is_empty() {
        bail!("missing required out= / --out output prefix");
    }
    let out_path = Path::new(&cfg.out);
    if out_path.is_dir() {
        bail!("out parameter cannot be a directory: '{}'", cfg.out);
    }
    if cfg.gl.is_some() || cfg.gtgl.is_some() {
        bail!("GL/PL calling (gl=/gtgl=) is not yet wired in Stage 2 (planned for Stage 4)");
    }
    match (&cfg.gt, &cfg.bed) {
        (None, None) => bail!("missing target input: specify gt=/--gt or bed=/--bed"),
        (Some(_), Some(_)) => bail!("cannot specify both gt= and bed= simultaneously"),
        _ => {}
    }
    if cfg.impute && cfg.ref_panel.is_none() {
        bail!("pre-phased imputation requires ref=/--ref (phasing-only without ref arrives in Stage 3)");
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
            if cfg.gt.as_deref() == Some(vcf_out.as_path()) {
                bail!("VCF output file equals input gt file: {}", vcf_out.display());
            }
            if cfg.ref_panel.as_deref() == Some(vcf_out.as_path()) {
                bail!("VCF output file equals input ref file: {}", vcf_out.display());
            }
        }
        OutFormat::Bed => {
            let (bed_out, _, _, _) = beaglers_io::plink_bed::resolve_plink_output_paths(out_path);
            if let Some(ref bed_in) = cfg.bed {
                let (bed_in_path, _, _) =
                    beaglers_io::plink_bed::resolve_plink_input_paths(bed_in);
                if bed_in_path == bed_out {
                    bail!("BED output file equals input bed file: {}", bed_out.display());
                }
            }
        }
        OutFormat::Pgen => {
            bail!("--out-format pgen is not yet implemented (planned for Milestone 5); use vcf or bed");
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

fn dispatch_ref_and_run<T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    filters: ExcludeFilters,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    targ_it: T,
    is_bed: bool,
) -> Result<RunSummary> {
    if let Some(ref ref_path) = cfg.ref_panel {
        let is_bref3 = ref_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("bref3"));
        if is_bref3 {
            let ref_it = Bref3Reader::open_with(ref_path, Arc::clone(&chrom_ids), filters)?;
            run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it, is_bed)
        } else {
            let ref_it = VcfRefReader::open_with(ref_path, Arc::clone(&chrom_ids), filters)?;
            run_ref_targ_pipeline(cfg, chrom_ids, gen_map, ped, ref_it, targ_it, is_bed)
        }
    } else {
        run_targ_only_pipeline(cfg, chrom_ids, gen_map, ped, targ_it, is_bed)
    }
}

fn run_ref_targ_pipeline<R: RefRecordIter + 'static, T: TargetRecordIter + 'static>(
    cfg: &Config,
    chrom_ids: SharedChromIds,
    gen_map: Arc<GeneticMap>,
    ped: Option<Pedigree>,
    ref_it: R,
    targ_it: T,
    is_bed: bool,
) -> Result<RunSummary> {
    let mut sw = RefTargSlidingWindow::new(
        ref_it,
        targ_it,
        Arc::clone(&gen_map),
        ped,
        cfg.window,
        cfg.window_markers,
        cfg.overlap,
        cfg.impute,
        cfg.allow_strand_flip,
    )?;

    let mut writer = create_writer(cfg, sw.ped(), &gen_map)?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut win_rng = JavaRng::new(cfg.seed);
    let mut warned_bed_unphased = false;

    while let Some(window) = sw.next_window()? {
        summary.windows += 1;
        let targ_gt = window
            .targ_gt
            .as_ref()
            .context("sliding window missing targ_gt")?;
        let phased_targ = pack_target_haps(targ_gt, is_bed, &mut warned_bed_unphased)?;

        let mut win_cfg = cfg.clone();
        win_cfg.seed = win_rng.next_long();

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;

        let w_stats = if window.indices.n_markers() == window.indices.n_targ_markers() {
            emit_phased_target_window(&win_cfg, &window, &phased_targ, &ids, writer.as_mut())?
        } else {
            impute_window(&win_cfg, &window, &phased_targ, &ids, writer.as_mut())?
        };
        summary.stats.merge(&w_stats);
    }

    writer.finish()?;
    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    log::info!(
        "Completed {} window(s): {} target markers, {} ref markers, {} emitted / {} total sites",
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
    is_bed: bool,
) -> Result<RunSummary> {
    let mut sw = TargSlidingWindow::new(
        targ_it,
        Arc::clone(&gen_map),
        ped,
        cfg.window,
        cfg.window_markers,
        cfg.overlap,
    )?;

    let mut writer = create_writer(cfg, sw.ped(), &gen_map)?;
    {
        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        writer.write_header(sw.targ_samples(), &ids)?;
    }

    let mut summary = RunSummary::default();
    let mut warned_bed_unphased = false;

    while let Some(window) = sw.next_window()? {
        summary.windows += 1;
        let targ_gt = window
            .targ_gt
            .as_ref()
            .context("sliding window missing targ_gt")?;
        let phased_targ = pack_target_haps(targ_gt, is_bed, &mut warned_bed_unphased)?;

        let ids = chrom_ids
            .read()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        let w_stats = emit_phased_target_window(cfg, &window, &phased_targ, &ids, writer.as_mut())?;
        summary.stats.merge(&w_stats);
    }

    writer.finish()?;
    summary.cum_targ_markers = sw.cum_targ_markers();
    summary.cum_ref_markers = sw.cum_markers();
    Ok(summary)
}

fn pack_target_haps(
    targ_gt: &TargetGT,
    is_bed: bool,
    warned_bed_unphased: &mut bool,
) -> Result<HaplotypeMatrix> {
    if targ_gt.is_all_phased() && !has_missing_alleles(targ_gt) {
        return HaplotypeMatrix::from_unphased_or_phased(targ_gt);
    }
    if !is_bed {
        bail!(
            "target VCF contains unphased or missing genotypes; Stage 2 supports pre-phased non-missing VCFs (unphased phasing arrives in Stage 3)"
        );
    }
    if !*warned_bed_unphased {
        log::warn!(
            "Stage 2 pre-phased mode: treating PLINK .bed genotypes as pre-phased (missing alleles set to REF); full phasing arrives in Stage 3"
        );
        *warned_bed_unphased = true;
    }
    let n_markers = targ_gt.n_markers();
    let n_haps = targ_gt.n_haps();
    let mut packed = Vec::with_capacity(n_markers * n_haps);
    for m in 0..n_markers {
        for h in 0..n_haps {
            let a = targ_gt.allele(m, h);
            packed.push(if a < 0 { 0u8 } else { a as u8 });
        }
    }
    HaplotypeMatrix::from_phased_alleles(
        targ_gt.markers_arc().clone(),
        targ_gt.samples_arc().clone(),
        &packed,
    )
}

fn has_missing_alleles(gt: &TargetGT) -> bool {
    let n_markers = gt.n_markers();
    let n_haps = gt.n_haps();
    for m in 0..n_markers {
        for h in 0..n_haps {
            if gt.allele(m, h) < 0 {
                return true;
            }
        }
    }
    false
}

fn emit_phased_target_window(
    cfg: &Config,
    window: &Window,
    phased_targ: &HaplotypeMatrix,
    chrom_ids: &ChromIds,
    writer: &mut dyn ImputedWriter,
) -> Result<EmitStats> {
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
            id,
            ref_allele,
            alt_alleles,
            af,
            dr2: 1.0,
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
) -> Result<Box<dyn ImputedWriter>> {
    match cfg.out_format {
        OutFormat::Vcf => {
            let out_path = vcf_output_path(&cfg.out);
            Ok(Box::new(VcfImputedWriter::with_options(
                &out_path,
                true,
                cfg.ap,
                cfg.gp,
                cfg.min_dr2,
                cfg.min_maf,
                cfg.nthreads,
            )))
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
            .with_genetic_map(gen_map.clone()),
        )),
        OutFormat::Pgen => {
            bail!("--out-format pgen is not yet implemented (planned for Milestone 5)")
        }
    }
}

fn vcf_output_path(out_prefix: &str) -> PathBuf {
    let mut os = Path::new(out_prefix).as_os_str().to_os_string();
    os.push(".vcf.gz");
    PathBuf::from(os)
}
