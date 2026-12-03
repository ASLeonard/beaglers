use anyhow::{Context, Result};
use mimalloc::MiMalloc;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn print_usage() {
    println!(
        "beaglers 0.1.0 (Beagle 5.5 GT + Beagle 4.1 GL + Native BED)\n\
         Usage: beaglers [key=value | --flag value]...\n\
         \n\
         Common options:\n\
           gt=<vcf/vcf.gz/bcf> | --gt <path>      Target genotypes (phased or unphased)\n\
           bed=<prefix/.bed> | --bed <path>       PLINK1 .bed/.bim/.fam target genotypes\n\
           gl=<vcf/vcf.gz/bcf> | --gl <path>      Target genotype likelihoods (GL/PL)\n\
           gtgl=<vcf/vcf.gz/bcf> | --gtgl <path>  Target GT+GL/PL hybrid genotypes\n\
           ref=<bref3/vcf.gz/bcf> | --ref <path>  Phased reference panel\n\
           map=<plink.map> | --map <path>         PLINK genetic map (cM)\n\
           chrom=<chrom[:start-end]>              Chromosome/interval filter\n\
           out=<prefix> | --out <prefix>          Output prefix\n\
           --out-format <vcf|bed|pgen|pgen-gt>    Output format (default: vcf, or bed with --bed)\n\
           --pgen-hardcall                        Write mode 0x02 hardcall-only PGEN without temp copy\n\
           --gl-ref-dag                           Reference-guided DAG construction for gl=/gtgl=\n\
           --sample-chunk <int>                   Target sample chunk size for bounded RSS\n\
           --tmp-dir <dir>                        Scratch directory for --sample-chunk shard files\n\
           --direct-io                            Use Linux O_DIRECT (macOS F_NOCACHE) for large I/O\n\
           --io-buffer-mb <int>                   Aligned I/O buffer size in MiB (default: 4)\n\
           --max-state-probs <int>                Optional per-cluster retained state cap (default: uncapped)\n\
           --min-dr2 <float>                      Minimum DR2 filter (default: 0.0)\n\
           --min-maf <float>                      Minimum MAF filter (default: 0.0)\n\
           --hardcall-thresh <float>              Minimum posterior GP for BED calls (default: 0.0)\n\
           --allow-strand-flip                    Allow strand flips during BED reconciliation\n\
           --bed-multiallelic <skip|split>        Multiallelic handling for BED output (default: skip)\n\
           --ap / ap=<bool>                       Emit AP1/AP2 in VCF\n\
           --gp / gp=<bool> | --gprobs            Emit GP in VCF\n\
           --exact / exact=<bool>                 Strict IEEE-754 scalar Beagle 5.5 parity mode\n\
           --profile / profile=<bool>             Emit subsystem wall-clock profile to stderr\n\
           nthreads=<int> | --nthreads <int>      Worker threads"
    );
}

fn main() -> Result<()> {
    env_logger::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    let (cfg, chrom_ids) = beaglers_cli::parse_cli_args(&args)?;

    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.nthreads)
        .build_global()
        .context("failed to initialize global rayon thread pool")?;

    log::info!(
        "Starting beaglers: out='{}', format={:?}, nthreads={}, window={} cM, overlap={} cM",
        cfg.out,
        cfg.out_format,
        cfg.nthreads,
        cfg.window,
        cfg.overlap
    );

    beaglers_cli::run_with_config(cfg, chrom_ids)?;
    Ok(())
}
