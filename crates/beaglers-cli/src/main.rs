use anyhow::{Context, Result};
use beaglers_io::new_shared_chrom_ids;
use clap::Parser;
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() -> Result<()> {
    env_logger::init();
    let cli = beaglers_cli::CliArgs::parse();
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

    log::info!(
        "Starting beaglers: out='{}', format={:?}, threads={}, ne={}, window={} cM, overlap={} cM",
        cfg.out,
        cfg.out_format,
        cfg.nthreads,
        cfg.ne,
        cfg.window,
        cfg.overlap
    );

    beaglers_cli::run_with_config(cfg, chrom_ids)?;
    Ok(())
}
