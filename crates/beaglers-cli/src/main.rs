use anyhow::Result;
use beaglers_core::{ChromIds, Config};
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() -> Result<()> {
    env_logger::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "beaglers 0.1.0 (Beagle 5.5 GT + Beagle 4.1 GL + Native BED)\n\
             Usage: beaglers [key=value | --flag value]..."
        );
        return Ok(());
    }
    let mut chrom_ids = ChromIds::new();
    let cfg = Config::parse_args(&args, &mut chrom_ids)?;
    log::info!(
        "Initialized beaglers config: out='{}', nthreads={}, window={} cM",
        cfg.out,
        cfg.nthreads,
        cfg.window
    );
    Ok(())
}
