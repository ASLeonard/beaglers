use anyhow::{Context, Result};
use beaglers::io::new_shared_chrom_ids;
use clap::Parser;
use mimalloc::MiMalloc;
use std::time::Instant;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() -> Result<()> {
    let t0 = Instant::now();
    let cli = beaglers::cli::CliArgs::parse();

    let log_level = if cli.quiet {
        log::LevelFilter::Warn
    } else if cli.verbose {
        log::LevelFilter::Debug
    } else {
        log::LevelFilter::Info
    };
    env_logger::Builder::new()
        .filter_level(log_level)
        .format_timestamp_secs()
        .format_target(false)
        .init();

    let chrom_ids = new_shared_chrom_ids();
    let cfg = {
        let mut ids = chrom_ids
            .write()
            .map_err(|_| anyhow::anyhow!("ChromIds lock poisoned"))?;
        cli.into_config(&mut ids)?
    };

    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.nthreads)
        .build_global()
        .context("failed to initialize global rayon thread pool")?;

    let imp_mem_desc = if cfg.imp_state_mem_gb <= 0.0 {
        "unlimited".to_owned()
    } else {
        format!("{:.1} GiB", cfg.imp_state_mem_gb)
    };
    log::info!(
        "Starting beaglers: out='{}', format={:?}, threads={}, sample_chunk={}, imp_mem={}, ne={}, cluster={}, window={} cM, overlap={} cM, bgzf_level={}, direct_io={}",
        cfg.out,
        cfg.out_format,
        cfg.nthreads,
        cfg.sample_chunk
            .map_or_else(|| "off".to_owned(), |n| n.to_string()),
        imp_mem_desc,
        cfg.ne,
        cfg.cluster,
        cfg.window,
        cfg.overlap,
        cfg.bgzf_level,
        cfg.direct_io
    );

    let summary = beaglers::cli::run_with_config(cfg, chrom_ids)?;
    log::info!(
        "Finished in {:.2}s: {} window(s), {} emitted / {} total sites",
        t0.elapsed().as_secs_f64(),
        summary.windows,
        summary.stats.emitted_sites,
        summary.stats.total_sites
    );
    Ok(())
}
