//! Pure-Rust synthetic founder-mosaic cohort generator for large-scale benchmarks.
//!
//! Writes:
//!   - `genetic.map`
//!   - `ref.vcf.gz` (phased BGZIP VCF)
//!   - `targ_unphased.vcf.gz` (unphased BGZIP VCF at typed markers with ~1% `./.`)
//!   - `targ_plink.{bed,bim,fam}` (PLINK1 binary genotypes at typed biallelic markers)
//!   - optional `targ_gl.vcf.gz` (when `--gl-cov > 0`, simulated low-coverage `PL:GL`)

use anyhow::{Context, Result, bail};
use beaglers::io::bgzip::{BGZF_MAX_BLOCK_SIZE, BgzipWriter};
use mimalloc::MiMalloc;
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

const CHROM: &str = "22";
const BASES: [u8; 4] = *b"ACGT";

#[derive(Debug, Clone)]
struct Opts {
    n_ref: usize,
    n_targ: usize,
    n_markers: usize,
    n_typed: usize,
    cm_len: f64,
    gl_cov: Option<f64>,
    seed: u64,
    out_dir: PathBuf,
    nthreads: usize,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            n_ref: 1000,
            n_targ: 1000,
            n_markers: 2000,
            n_typed: 400,
            cm_len: 5.0,
            gl_cov: None,
            seed: 20250227,
            out_dir: PathBuf::from("synth_cohort"),
            nthreads: 2,
        }
    }
}

fn parse_opts() -> Result<Opts> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: gen_synth_cohort [--n-ref N] [--n-targ N] [--n-markers N] [--n-typed N] [--cm-len F] [--gl-cov F] [--seed N] [--out-dir DIR] [--nthreads N]"
        );
        std::process::exit(0);
    }
    let mut opts = Opts::default();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let (k, v) = if let Some(rest) = a.strip_prefix("--") {
            if let Some((k, v)) = rest.split_once('=') {
                (k, v)
            } else {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| anyhow::anyhow!("missing value for --{rest}"))?;
                (rest, v.as_str())
            }
        } else if let Some((k, v)) = a.split_once('=') {
            (k, v)
        } else {
            bail!("unrecognized argument: {a}");
        };
        match k {
            "n-ref" | "n_ref" => opts.n_ref = v.parse()?,
            "n-targ" | "n_targ" => opts.n_targ = v.parse()?,
            "n-markers" | "n_markers" => opts.n_markers = v.parse()?,
            "n-typed" | "n_typed" => opts.n_typed = v.parse()?,
            "cm-len" | "cm_len" => opts.cm_len = v.parse()?,
            "gl-cov" | "gl_cov" => {
                let cov: f64 = v.parse()?;
                opts.gl_cov = if cov > 0.0 { Some(cov) } else { None };
            }
            "seed" => opts.seed = v.parse()?,
            "out-dir" | "out_dir" => opts.out_dir = PathBuf::from(v),
            "nthreads" => opts.nthreads = v.parse::<usize>()?.max(1),
            other => bail!("unknown option: {other}"),
        }
        i += 1;
    }
    if opts.n_ref == 0 || opts.n_targ == 0 || opts.n_markers == 0 || opts.n_typed == 0 {
        bail!("n-ref, n-targ, n-markers, and n-typed must be positive");
    }
    if opts.n_typed > opts.n_markers {
        bail!("n-typed ({}) cannot exceed n-markers ({})", opts.n_typed, opts.n_markers);
    }
    Ok(opts)
}

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    fn randrange(&mut self, bound: usize) -> usize {
        ((self.next_u64() as u128 * bound as u128) >> 64) as usize
    }
}

struct MarkerMeta {
    pos: u32,
    cm: f64,
    id: String,
    ref_b: String,
    alt_str: String,
    alts: Vec<String>,
    n_alleles: u8,
    is_rare: bool,
    is_typed: bool,
}

/// Compact mosaic segment list for one haplotype (`start_marker`, `founder_idx`).
struct MosaicHap {
    seg_starts: Vec<u32>,
    seg_founders: Vec<u8>,
}

impl MosaicHap {
    fn simulate(
        rng: &mut SplitMix64,
        n_founders: usize,
        marker_cms: &[f64],
        switch_per_cm: f64,
    ) -> Self {
        let mut seg_starts = Vec::with_capacity(32);
        let mut seg_founders = Vec::with_capacity(32);
        let mut cur_src = rng.randrange(n_founders) as u8;
        seg_starts.push(0);
        seg_founders.push(cur_src);
        for m in 1..marker_cms.len() {
            let dcm = (marker_cms[m] - marker_cms[m - 1]).max(0.0);
            let p_switch = 1.0 - (-switch_per_cm * dcm).exp();
            if rng.next_f64() < p_switch {
                cur_src = rng.randrange(n_founders) as u8;
                seg_starts.push(m as u32);
                seg_founders.push(cur_src);
            }
        }
        Self {
            seg_starts,
            seg_founders,
        }
    }

    #[inline]
    fn founder_at(&self, m: usize) -> usize {
        let m32 = m as u32;
        let idx = self.seg_starts.partition_point(|&s| s <= m32);
        self.seg_founders[idx - 1] as usize
    }
}

fn build_markers(opts: &Opts, rng: &mut SplitMix64) -> Vec<MarkerMeta> {
    let n = opts.n_markers;
    let bp_span = (opts.cm_len * 1_000_000.0).max(n as f64 * 200.0);
    let mean_step = (bp_span / (n as f64)).max(50.0);

    // Pick evenly spaced typed markers (all biallelic so BED & VCF match marker-for-marker).
    let mut is_typed = vec![false; n];
    for t in 0..opts.n_typed {
        let idx = (t * n) / opts.n_typed;
        is_typed[idx] = true;
    }

    let mut out = Vec::with_capacity(n);
    let mut pos: u64 = 16_000_000;
    let total_bp = bp_span;
    let start_bp = pos;

    for (m, &typed) in is_typed.iter().enumerate().take(n) {
        if m > 0 {
            let jitter = 0.6 + 0.8 * rng.next_f64();
            let step = (mean_step * jitter).round().max(10.0) as u64;
            pos += step;
        }
        let cm = ((pos - start_bp) as f64 / total_bp) * opts.cm_len;

        // Every ~50th non-typed marker is triallelic; ~8% of non-typed markers are rare (MAF < 0.005).
        let is_rare = !typed && (m % 13 == 5);
        let is_multi = !typed && !is_rare && (m % 50 == 17);

        let (ref_b, alts, n_alleles) = if is_multi {
            let i0 = rng.randrange(4);
            let i1 = (i0 + 1 + rng.randrange(3)) % 4;
            let mut i2 = (i0 + 1 + rng.randrange(3)) % 4;
            if i2 == i1 {
                i2 = (i1 + 1) % 4;
                if i2 == i0 {
                    i2 = (i0 + 1) % 4;
                }
            }
            (
                (BASES[i0] as char).to_string(),
                vec![
                    (BASES[i1] as char).to_string(),
                    (BASES[i2] as char).to_string(),
                ],
                3u8,
            )
        } else {
            let i0 = rng.randrange(4);
            let i1 = (i0 + 1 + rng.randrange(3)) % 4;
            (
                (BASES[i0] as char).to_string(),
                vec![(BASES[i1] as char).to_string()],
                2u8,
            )
        };
        let alt_str = alts.join(",");
        out.push(MarkerMeta {
            pos: pos as u32,
            cm,
            id: format!("rs22_{pos}"),
            ref_b,
            alt_str,
            alts,
            n_alleles,
            is_rare,
            is_typed: typed,
        });
    }
    out
}

fn write_bgzf_lines(
    writer: &mut BgzipWriter<BufWriter<File>>,
    lines: &[Vec<u8>],
) -> Result<()> {
    let mut chunks: Vec<Vec<u8>> = Vec::new();
    let mut cur = Vec::with_capacity(BGZF_MAX_BLOCK_SIZE);
    for row in lines {
        if row.len() > BGZF_MAX_BLOCK_SIZE {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
            for sub in row.chunks(BGZF_MAX_BLOCK_SIZE) {
                chunks.push(sub.to_vec());
            }
            continue;
        }
        if cur.len() + row.len() > BGZF_MAX_BLOCK_SIZE {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.extend_from_slice(row);
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    let refs: Vec<&[u8]> = chunks.iter().map(Vec::as_slice).collect();
    writer.write_parallel_chunks(&refs)
}

fn main() -> Result<()> {
    let opts = parse_opts()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(opts.nthreads)
        .build_global()
        .context("failed to initialize rayon thread pool")?;

    fs::create_dir_all(&opts.out_dir)?;
    let mut rng = SplitMix64(opts.seed);
    let markers = build_markers(&opts, &mut rng);
    let marker_cms: Vec<f64> = markers.iter().map(|m| m.cm).collect();

    // 1. Write genetic.map (1000-point piecewise grid + endpoints)
    {
        let map_path = opts.out_dir.join("genetic.map");
        let mut w = BufWriter::new(File::create(&map_path)?);
        let first_bp = markers.first().unwrap().pos.saturating_sub(1000);
        let last_bp = markers.last().unwrap().pos + 1000;
        let span_bp = (last_bp - first_bp).max(1) as f64;
        let steps = 500usize.min(markers.len()).max(2);
        for i in 0..=steps {
            let frac = i as f64 / steps as f64;
            let bp = first_bp + (frac * span_bp).round() as u32;
            let cm = frac * opts.cm_len;
            writeln!(w, "{CHROM}\tmap_{i}\t{cm:.6}\t{bp}")?;
        }
        w.flush()?;
    }

    // 2. Build 32 ref founders + 16 targ founders derived from 8 deep ancestral haps
    const N_ANC: usize = 8;
    const N_REF_FOUNDERS: usize = 32;
    const N_TARG_FOUNDERS: usize = 16;

    // Ancestral alleles: [marker * N_ANC + anc]
    let mut ancestral = vec![0u8; markers.len() * N_ANC];
    for (m, meta) in markers.iter().enumerate() {
        if meta.is_rare {
            continue;
        }
        let base = m * N_ANC;
        if meta.n_alleles == 2 {
            let k_alt = 1 + rng.randrange(4);
            for _ in 0..k_alt {
                let h = rng.randrange(N_ANC);
                ancestral[base + h] = 1;
            }
            // Ensure polymorphic
            if ancestral[base..base + N_ANC].iter().all(|&a| a == 0) {
                ancestral[base] = 1;
            }
        } else {
            ancestral[base] = 0;
            ancestral[base + 1] = 1;
            ancestral[base + 2] = 2;
            for h in 3..N_ANC {
                let r = rng.next_f64();
                ancestral[base + h] = if r < 0.55 { 0 } else if r < 0.85 { 1 } else { 2 };
            }
        }
    }

    let mut ref_founders = vec![0u8; markers.len() * N_REF_FOUNDERS];
    for f in 0..N_REF_FOUNDERS {
        let mos = MosaicHap::simulate(&mut rng, N_ANC, &marker_cms, 2.0);
        for (m, meta) in markers.iter().enumerate() {
            if meta.is_rare {
                continue;
            }
            let mut al = ancestral[m * N_ANC + mos.founder_at(m)];
            if rng.next_f64() < 0.005 {
                al = (al + 1 + rng.randrange(meta.n_alleles as usize - 1) as u8) % meta.n_alleles;
            }
            ref_founders[m * N_REF_FOUNDERS + f] = al;
        }
    }
    // Guarantee all alleles represented in ref_founders for non-rare sites
    for (m, meta) in markers.iter().enumerate() {
        if meta.is_rare {
            continue;
        }
        let base = m * N_REF_FOUNDERS;
        for al in 0..meta.n_alleles {
            if !ref_founders[base..base + N_REF_FOUNDERS].contains(&al) {
                let f = rng.randrange(N_REF_FOUNDERS);
                ref_founders[base + f] = al;
            }
        }
    }

    let mut targ_founders = vec![0u8; markers.len() * N_TARG_FOUNDERS];
    for f in 0..N_TARG_FOUNDERS {
        let mos = MosaicHap::simulate(&mut rng, N_ANC, &marker_cms, 2.0);
        for (m, meta) in markers.iter().enumerate() {
            if meta.is_rare {
                continue;
            }
            let mut al = ancestral[m * N_ANC + mos.founder_at(m)];
            if rng.next_f64() < 0.005 {
                al = (al + 1 + rng.randrange(meta.n_alleles as usize - 1) as u8) % meta.n_alleles;
            }
            targ_founders[m * N_TARG_FOUNDERS + f] = al;
        }
    }

    // 3. Simulate compact mosaic haplotypes for 2 * n_ref and 2 * n_targ
    let n_ref_haps = opts.n_ref * 2;
    let n_targ_haps = opts.n_targ * 2;
    let ref_mosaics: Vec<MosaicHap> = (0..n_ref_haps)
        .map(|_| MosaicHap::simulate(&mut rng, N_REF_FOUNDERS, &marker_cms, 0.5))
        .collect();
    let targ_mosaics: Vec<MosaicHap> = (0..n_targ_haps)
        .map(|_| MosaicHap::simulate(&mut rng, N_TARG_FOUNDERS, &marker_cms, 0.5))
        .collect();

    // Pre-assign rare carrier haplotypes (1..=3 copies in ref so MAF < 0.005 when n_ref >= 500)
    let rare_ref_carriers: Vec<Vec<usize>> = markers
        .iter()
        .map(|meta| {
            if meta.is_rare {
                let k = 1 + rng.randrange((n_ref_haps / 250).clamp(1, 3));
                (0..k).map(|_| rng.randrange(n_ref_haps)).collect()
            } else {
                Vec::new()
            }
        })
        .collect();

    // 4. Stream ref.vcf.gz in parallel marker batches
    {
        let ref_path = opts.out_dir.join("ref.vcf.gz");
        let bw = BufWriter::with_capacity(256 * 1024, File::create(&ref_path)?);
        let mut gz = BgzipWriter::with_options(bw, 6, opts.nthreads);
        let mut hdr = String::with_capacity(256 + opts.n_ref * 12);
        hdr.push_str("##fileformat=VCFv4.2\n##source=gen_synth_cohort\n");
        hdr.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        hdr.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for s in 0..opts.n_ref {
            hdr.push_str(&format!("\tREF_{s:05}"));
        }
        hdr.push('\n');
        gz.write_parallel_chunks(&[hdr.as_bytes()])?;

        let batch_sz = 64usize;
        for b_start in (0..markers.len()).step_by(batch_sz) {
            let b_end = (b_start + batch_sz).min(markers.len());
            let lines: Vec<Vec<u8>> = (b_start..b_end)
                .into_par_iter()
                .map(|m| {
                    let meta = &markers[m];
                    let f_base = m * N_REF_FOUNDERS;
                    let mut line = Vec::with_capacity(64 + opts.n_ref * 4);
                    use std::io::Write as _;
                    let _ = write!(
                        line,
                        "{CHROM}\t{}\t{}\t{}\t{}\t.\tPASS\t.\tGT",
                        meta.pos, meta.id, meta.ref_b, meta.alt_str
                    );
                    if meta.is_rare {
                        let carriers = &rare_ref_carriers[m];
                        for s in 0..opts.n_ref {
                            let a1 = u8::from(carriers.contains(&(2 * s)));
                            let a2 = u8::from(carriers.contains(&(2 * s + 1)));
                            line.push(b'\t');
                            line.push(b'0' + a1);
                            line.push(b'|');
                            line.push(b'0' + a2);
                        }
                    } else {
                        for s in 0..opts.n_ref {
                            let h1 = 2 * s;
                            let h2 = h1 + 1;
                            let mut a1 = ref_founders[f_base + ref_mosaics[h1].founder_at(m)];
                            let mut a2 = ref_founders[f_base + ref_mosaics[h2].founder_at(m)];
                            // Deterministic low mutation rate
                            let hash1 = (opts.seed ^ ((m as u64) << 32) ^ (h1 as u64))
                                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                            if (hash1 & 1023) == 0 {
                                a1 = (a1 + 1) % meta.n_alleles;
                            }
                            let hash2 = (opts.seed ^ ((m as u64) << 32) ^ (h2 as u64))
                                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                            if (hash2 & 1023) == 0 {
                                a2 = (a2 + 1) % meta.n_alleles;
                            }
                            line.push(b'\t');
                            line.push(b'0' + a1);
                            line.push(b'|');
                            line.push(b'0' + a2);
                        }
                    }
                    line.push(b'\n');
                    line
                })
                .collect();
            write_bgzf_lines(&mut gz, &lines)?;
        }
        gz.finish()?;
    }

    // 5. Stream targ_unphased.vcf.gz + targ_plink.{bed,bim,fam} for typed markers
    let typed_indices: Vec<usize> = markers
        .iter()
        .enumerate()
        .filter_map(|(m, meta)| meta.is_typed.then_some(m))
        .collect();

    {
        let fam_path = opts.out_dir.join("targ_plink.fam");
        let mut fam = BufWriter::new(File::create(&fam_path)?);
        for s in 0..opts.n_targ {
            let sex = if s % 2 == 0 { 1 } else { 2 };
            writeln!(fam, "TARG_{s:05}\tTARG_{s:05}\t0\t0\t{sex}\t-9")?;
        }
        fam.flush()?;
    }

    {
        let vcf_path = opts.out_dir.join("targ_unphased.vcf.gz");
        let bed_path = opts.out_dir.join("targ_plink.bed");
        let bim_path = opts.out_dir.join("targ_plink.bim");

        let mut gz = BgzipWriter::with_options(
            BufWriter::with_capacity(256 * 1024, File::create(&vcf_path)?),
            6,
            opts.nthreads,
        );
        let mut bed = BufWriter::with_capacity(256 * 1024, File::create(&bed_path)?);
        let mut bim = BufWriter::with_capacity(64 * 1024, File::create(&bim_path)?);
        bed.write_all(&[0x6c, 0x1b, 0x01])?;

        let mut hdr = String::with_capacity(256 + opts.n_targ * 12);
        hdr.push_str("##fileformat=VCFv4.2\n##source=gen_synth_cohort\n");
        hdr.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        hdr.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for s in 0..opts.n_targ {
            hdr.push_str(&format!("\tTARG_{s:05}"));
        }
        hdr.push('\n');
        gz.write_parallel_chunks(&[hdr.as_bytes()])?;

        let n_bed_bytes = opts.n_targ.div_ceil(4);
        let batch_sz = 64usize;
        for b_start in (0..typed_indices.len()).step_by(batch_sz) {
            let b_end = (b_start + batch_sz).min(typed_indices.len());
            let batch_out: Vec<(Vec<u8>, Vec<u8>, String)> = (b_start..b_end)
                .into_par_iter()
                .map(|ti| {
                    let m = typed_indices[ti];
                    let meta = &markers[m];
                    let f_base = m * N_TARG_FOUNDERS;
                    let mut vline = Vec::with_capacity(64 + opts.n_targ * 4);
                    let mut bed_row = vec![0u8; n_bed_bytes];
                    use std::io::Write as _;
                    let _ = write!(
                        vline,
                        "{CHROM}\t{}\t{}\t{}\t{}\t.\tPASS\t.\tGT",
                        meta.pos, meta.id, meta.ref_b, meta.alt_str
                    );
                    for s in 0..opts.n_targ {
                        let h1 = 2 * s;
                        let h2 = h1 + 1;
                        let mut a1 = targ_founders[f_base + targ_mosaics[h1].founder_at(m)];
                        let mut a2 = targ_founders[f_base + targ_mosaics[h2].founder_at(m)];
                        let h_seed = (opts.seed ^ ((m as u64) << 32) ^ (s as u64))
                            .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        if (h_seed & 1023) == 0 {
                            a1 = (a1 + 1) % meta.n_alleles;
                        }
                        if ((h_seed >> 16) & 1023) == 0 {
                            a2 = (a2 + 1) % meta.n_alleles;
                        }
                        let is_miss = (h_seed >> 32).is_multiple_of(100);
                        vline.push(b'\t');
                        let bed_code = if is_miss {
                            vline.extend_from_slice(b"./.");
                            0b01u8
                        } else {
                            let swap_disp = a1 != a2 && ((h_seed >> 40) & 1) == 1;
                            if swap_disp {
                                vline.push(b'0' + a2);
                                vline.push(b'/');
                                vline.push(b'0' + a1);
                            } else {
                                vline.push(b'0' + a1);
                                vline.push(b'/');
                                vline.push(b'0' + a2);
                            }
                            match a1 + a2 {
                                0 => 0b11u8,
                                1 => 0b10u8,
                                _ => 0b00u8,
                            }
                        };
                        bed_row[s >> 2] |= bed_code << ((s & 3) << 1);
                    }
                    vline.push(b'\n');
                    let bim_line = format!(
                        "{CHROM}\t{}\t{:.6}\t{}\t{}\t{}\n",
                        meta.id, meta.cm, meta.pos, meta.alts[0], meta.ref_b
                    );
                    (vline, bed_row, bim_line)
                })
                .collect();

            let vcf_lines: Vec<Vec<u8>> = batch_out.iter().map(|(v, _, _)| v.clone()).collect();
            write_bgzf_lines(&mut gz, &vcf_lines)?;
            for (_, bed_row, bim_line) in &batch_out {
                bed.write_all(bed_row)?;
                bim.write_all(bim_line.as_bytes())?;
            }
        }
        gz.finish()?;
        bed.flush()?;
        bim.flush()?;
    }

    // 6. Optional targ_gl.vcf.gz when --gl-cov > 0
    if let Some(cov) = opts.gl_cov {
        let gl_path = opts.out_dir.join("targ_gl.vcf.gz");
        let mut gz = BgzipWriter::with_options(
            BufWriter::with_capacity(256 * 1024, File::create(&gl_path)?),
            6,
            opts.nthreads,
        );
        let mut hdr = String::with_capacity(512 + opts.n_targ * 12);
        hdr.push_str("##fileformat=VCFv4.2\n##source=gen_synth_cohort\n");
        hdr.push_str("##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled genotype likelihoods\">\n");
        hdr.push_str("##FORMAT=<ID=GL,Number=G,Type=Float,Description=\"Log10-scaled genotype likelihoods\">\n");
        hdr.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for s in 0..opts.n_targ {
            hdr.push_str(&format!("\tTARG_{s:05}"));
        }
        hdr.push('\n');
        gz.write_parallel_chunks(&[hdr.as_bytes()])?;

        let gl_indices: Vec<usize> = typed_indices;
        let batch_sz = 32usize;
        for b_start in (0..gl_indices.len()).step_by(batch_sz) {
            let b_end = (b_start + batch_sz).min(gl_indices.len());
            let lines: Vec<Vec<u8>> = (b_start..b_end)
                .into_par_iter()
                .map(|ti| {
                    let m = gl_indices[ti];
                    let meta = &markers[m];
                    let na = meta.n_alleles as usize;
                    let f_base = m * N_TARG_FOUNDERS;
                    let mut line = Vec::with_capacity(128 + opts.n_targ * 24);
                    use std::io::Write as _;
                    let _ = write!(
                        line,
                        "{CHROM}\t{}\t{}\t{}\t{}\t.\tPASS\t.\tPL:GL",
                        meta.pos, meta.id, meta.ref_b, meta.alt_str
                    );
                    let seq_err = 0.015_f64;
                    let p_hit = 1.0 - seq_err;
                    let p_miss = seq_err / ((na - 1).max(1) as f64);
                    let mut srng = SplitMix64(
                        opts.seed ^ ((m as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)),
                    );
                    for s in 0..opts.n_targ {
                        let h1 = 2 * s;
                        let h2 = h1 + 1;
                        let a1 = targ_founders[f_base + targ_mosaics[h1].founder_at(m)] as usize;
                        let a2 = targ_founders[f_base + targ_mosaics[h2].founder_at(m)] as usize;
                        // Poisson(cov) approximate read count via Knuth algorithm
                        let l = (-cov).exp();
                        let mut k = 0usize;
                        let mut p = 1.0_f64;
                        loop {
                            p *= srng.next_f64().max(1e-12);
                            if p <= l {
                                break;
                            }
                            k += 1;
                        }
                        if k == 0 {
                            line.extend_from_slice(b"\t.:.");
                            continue;
                        }
                        let mut counts = [0u32; 4];
                        for _ in 0..k {
                            let true_al = if srng.next_f64() < 0.5 { a1 } else { a2 };
                            let obs = if srng.next_f64() < seq_err {
                                (true_al + 1 + srng.randrange(na - 1)) % na
                            } else {
                                true_al
                            };
                            counts[obs] += 1;
                        }
                        let mut log10_likes = Vec::with_capacity((na * (na + 1)) / 2);
                        let mut max_ll = f64::NEG_INFINITY;
                        for g2 in 0..na {
                            for g1 in 0..=g2 {
                                let mut ll = 0.0_f64;
                                for (r, &cnt) in counts.iter().enumerate().take(na) {
                                    if cnt > 0 {
                                        let p1 = if r == g1 { p_hit } else { p_miss };
                                        let p2 = if r == g2 { p_hit } else { p_miss };
                                        ll += (cnt as f64) * (0.5 * (p1 + p2)).log10();
                                    }
                                }
                                if ll > max_ll {
                                    max_ll = ll;
                                }
                                log10_likes.push(ll);
                            }
                        }
                        let pls: Vec<i32> = log10_likes
                            .iter()
                            .map(|&ll| (-10.0 * (ll - max_ll)).round() as i32)
                            .collect();
                        let min_pl = *pls.iter().min().unwrap_or(&0);
                        line.push(b'\t');
                        for (idx, &pl) in pls.iter().enumerate() {
                            if idx > 0 {
                                line.push(b',');
                            }
                            let _ = write!(line, "{}", (pl - min_pl).min(999));
                        }
                        line.push(b':');
                        for (idx, &ll) in log10_likes.iter().enumerate() {
                            if idx > 0 {
                                line.push(b',');
                            }
                            let _ = write!(line, "{:.2}", ll - max_ll);
                        }
                    }
                    line.push(b'\n');
                    line
                })
                .collect();
            write_bgzf_lines(&mut gz, &lines)?;
        }
        gz.finish()?;
    }

    println!(
        "Generated cohort in {}: ref={} targ={} markers={} typed={} span={:.2}cM gl={}",
        opts.out_dir.display(),
        opts.n_ref,
        opts.n_targ,
        opts.n_markers,
        opts.n_typed,
        opts.cm_len,
        opts.gl_cov.map_or("none".into(), |c| format!("{c:.1}x"))
    );
    Ok(())
}
