use beaglers::core::BeagleRng;
use beaglers::io::bgzip::open_maybe_gzip;
use noodles_bcf as bcf;
use noodles_vcf::variant::record::Ids as _;
use noodles_vcf::variant::record::info::field::Value as InfoValue;
use noodles_vcf::variant::record::samples::Series as _;
use noodles_vcf::variant::record::samples::series::Value as SampleValue;
use noodles_vcf::variant::record::samples::series::value::Array as SampleArray;
use std::fs;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

const PAR1_END: u32 = 200_000;
const PAR2_START: u32 = 3_000_001;

fn beaglers_bin() -> &'static str {
    env!("CARGO_BIN_EXE_beaglers")
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn run_beaglers(args: &[&str]) -> std::process::Output {
    Command::new(beaglers_bin())
        .args(args)
        .output()
        .expect("failed to spawn beaglers binary")
}

#[derive(Clone, Copy)]
struct MarkerSpec {
    pos: u32,
    id: &'static str,
    ref_al: &'static str,
    alt_al: &'static str,
    typed: bool,
}

fn x_markers() -> Vec<MarkerSpec> {
    vec![
        // PAR1 (1..=200_000)
        MarkerSpec { pos: 10_000, id: "p1_t1", ref_al: "A", alt_al: "G", typed: true },
        MarkerSpec { pos: 50_000, id: "p1_u1", ref_al: "C", alt_al: "T", typed: false },
        MarkerSpec { pos: 100_000, id: "p1_t2", ref_al: "G", alt_al: "A", typed: true },
        MarkerSpec { pos: 190_000, id: "p1_t3", ref_al: "T", alt_al: "C", typed: true },
        // Non-PAR (200_001..=3_000_000)
        MarkerSpec { pos: 250_000, id: "np_af", ref_al: "A", alt_al: "G", typed: true },
        MarkerSpec { pos: 400_000, id: "np_t1", ref_al: "C", alt_al: "T", typed: true },
        MarkerSpec { pos: 500_000, id: "np_san", ref_al: "G", alt_al: "A", typed: true },
        MarkerSpec { pos: 700_000, id: "np_t2", ref_al: "T", alt_al: "C", typed: true },
        MarkerSpec { pos: 800_000, id: "np_miss_s1", ref_al: "A", alt_al: "T", typed: true },
        MarkerSpec { pos: 1_000_000, id: "np_u_50", ref_al: "C", alt_al: "G", typed: false },
        MarkerSpec { pos: 1_200_000, id: "np_flank_l", ref_al: "G", alt_al: "T", typed: true },
        MarkerSpec { pos: 1_300_000, id: "np_rare", ref_al: "T", alt_al: "A", typed: true },
        MarkerSpec { pos: 1_400_000, id: "np_flank_r", ref_al: "A", alt_al: "C", typed: true },
        MarkerSpec { pos: 1_600_000, id: "np_u2", ref_al: "G", alt_al: "C", typed: false },
        MarkerSpec { pos: 2_000_000, id: "np_miss_m2", ref_al: "C", alt_al: "A", typed: true },
        MarkerSpec { pos: 2_500_000, id: "np_t3", ref_al: "T", alt_al: "G", typed: true },
        MarkerSpec { pos: 2_900_000, id: "np_t4", ref_al: "A", alt_al: "G", typed: true },
        // PAR2 (3_000_001..=3_500_000)
        MarkerSpec { pos: 3_050_000, id: "p2_u1", ref_al: "C", alt_al: "T", typed: false },
        MarkerSpec { pos: 3_100_000, id: "p2_t1", ref_al: "G", alt_al: "A", typed: true },
        MarkerSpec { pos: 3_250_000, id: "p2_t2", ref_al: "T", alt_al: "C", typed: true },
    ]
}

fn is_non_par(pos: u32) -> bool {
    pos > PAR1_END && pos < PAR2_START
}

/// Deterministic pseudo-random ref panel with 40 diploid samples (80 haplotypes).
/// Ensures:
/// - `np_rare` (1_300_000) has exact ALT frequency 4/80 = 0.05
/// - `np_u_50` (1_000_000) is balanced 50/50 within both haplotype backgrounds
/// - `np_flank_l` / `np_flank_r` are orthogonal to `np_rare`
fn write_ref_vcf(path: &Path) {
    let n_ref = 40usize;
    let n_haps = n_ref * 2;
    let mut out = String::new();
    out.push_str("##fileformat=VCFv4.2\n");
    out.push_str("##contig=<ID=X,length=4000000>\n");
    out.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for i in 0..n_ref {
        out.push_str(&format!("\tREF{i}"));
    }
    out.push('\n');

    for (mi, m) in x_markers().iter().enumerate() {
        out.push_str(&format!(
            "X\t{}\t{}\t{}\t{}\t.\tPASS\t.\tGT",
            m.pos, m.id, m.ref_al, m.alt_al
        ));
        for s in 0..n_ref {
            let h1 = 2 * s;
            let h2 = 2 * s + 1;
            let bit = |h: usize| -> u8 {
                match m.id {
                    "np_rare" => u8::from(h < 4), // 4/80 = 0.05 exact
                    "np_u_50" => u8::from((h % 2) == 1), // balanced 50/50 regardless of group
                    "np_flank_l" => u8::from((h / 4) % 2 == 1),
                    "np_flank_r" => u8::from((h / 8) % 2 == 1),
                    _ => {
                        let cluster = if h < n_haps / 2 { 0 } else { 1 };
                        let flip = (h.wrapping_mul(17) ^ mi.wrapping_mul(31)).is_multiple_of(7);
                        let base = u8::from((cluster + (mi % 2)) % 2 == 1);
                        if flip { base ^ 1 } else { base }
                    }
                }
            };
            out.push_str(&format!("\t{}|{}", bit(h1), bit(h2)));
        }
        out.push('\n');
    }
    fs::write(path, out).unwrap();
}

/// Target samples ordered [F1, F2, M1, M2] so `--sample-chunk 2` puts
/// chunk 0 = all-female and chunk 1 = all-male.
fn write_gt_target_vcf(path: &Path) {
    let mut out = String::new();
    out.push_str("##fileformat=VCFv4.2\n");
    out.push_str("##contig=<ID=X,length=4000000>\n");
    out.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\n");

    for m in x_markers().iter().filter(|m| m.typed) {
        let gts: [&str; 4] = match m.id {
            "p1_t1" => ["0/1", "0/0", "0/1", "0/0"], // male M1 het in PAR1 must survive
            "p1_t2" => ["0/0", "1/1", "0/0", "1/1"],
            "p1_t3" => ["0/1", "1/1", "0/0", "1/1"],
            "np_af" => ["0/1", "0/0", "1/1", "0/0"], // bio AF = (1+0+1+0)/6 = 1/3 (not 3/8)
            "np_t1" => ["0/1", "1/1", "0/0", "1/1"],
            "np_san" => ["0/0", "0/1", "0/1", "0/0"], // accidental male M1 het in non-PAR!
            "np_t2" => ["1/1", "0/0", "1/1", "0/0"],
            "np_miss_s1" => ["0/1", "0/0", "./.", "./."], // common Stage-1 missing males
            "np_flank_l" => ["0/1", "1/1", "0/0", "0/0"],
            "np_rare" => ["0/0", "0/0", "./.", "0/0"], // low-MAF Stage-2 missing male
            "np_flank_r" => ["0/0", "0/1", "0/0", "0/0"],
            "np_miss_m2" => ["0/1", "1/1", "1/1", "./."],
            "np_t3" => ["0/0", "1/1", "0/0", "1/1"],
            "np_t4" => ["1/1", "0/1", "1/1", "0/0"],
            "p2_t1" => ["0/0", "0/1", "0/0", "0/1"], // male M2 het in PAR2 must survive
            "p2_t2" => ["0/1", "0/0", "1/1", "0/0"],
            _ => unreachable!(),
        };
        out.push_str(&format!(
            "X\t{}\t{}\t{}\t{}\t.\tPASS\t.\tGT\t{}\t{}\t{}\t{}\n",
            m.pos, m.id, m.ref_al, m.alt_al, gts[0], gts[1], gts[2], gts[3]
        ));
    }
    fs::write(path, out).unwrap();
}

fn write_sex_map(path: &Path) {
    fs::write(path, "IID\tSEX\nF1\t2\nF2\t2\nM1\t1\nM2\t1\n").unwrap();
}

fn write_gl_target_vcf(path: &Path, include_gt: bool) {
    let mut out = String::new();
    out.push_str("##fileformat=VCFv4.2\n");
    out.push_str("##contig=<ID=X,length=4000000>\n");
    if include_gt {
        out.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
    }
    out.push_str("##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n");
    out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\n");

    for m in x_markers().iter().filter(|m| m.typed) {
        let fmt = if include_gt { "GT:PL" } else { "PL" };
        let (gts, pls): ([&str; 4], [&str; 4]) = match m.id {
            "p1_t1" => (
                ["0/1", "0/0", "0/1", "0/0"],
                ["90,0,90", "0,90,180", "90,0,90", "0,90,180"],
            ),
            "np_san" => (
                ["0/0", "0/1", "0/1", "0/1"],
                ["0,90,180", "90,0,90", "0,5,10", "10,5,0"], // weak het penalty + bad 0/1 GT
            ),
            "np_miss_s1" => (
                ["0/1", "0/0", "./.", "./."],
                ["90,0,90", "0,90,180", ".", "0,0,0"], // missing & flat PL
            ),
            "np_flank_l" | "np_flank_r" => (
                ["0/0", "0/0", "./.", "./."],
                ["0,0,0", "0,0,0", "0,0,0", "0,0,0"], // uninformative flanking sites for rare prior test
            ),
            "np_rare" => (
                ["0/0", "0/0", "0/1", "1/1"],
                ["0,90,180", "0,90,180", "20,25,0", "180,255,0"], // M1 tests linear p=0.05 prior vs p^2=0.0025
            ),
            "np_miss_m2" => (
                ["0/1", "1/1", "1/1", "0/1"],
                ["90,0,90", "180,90,0", "180,255,0", "0,5,10"],
            ),
            "p2_t1" => (
                ["0/0", "0/1", "0/0", "0/1"],
                ["0,90,180", "90,0,90", "0,90,180", "90,0,90"],
            ),
            _ => (
                ["0/0", "0/1", "0/0", "1/1"],
                ["0,90,180", "90,0,90", "0,90,180", "180,90,0"],
            ),
        };
        out.push_str(&format!(
            "X\t{}\t{}\t{}\t{}\t.\tPASS\t.\t{fmt}",
            m.pos, m.id, m.ref_al, m.alt_al
        ));
        for s in 0..4 {
            if include_gt {
                out.push_str(&format!("\t{}:{}", gts[s], pls[s]));
            } else {
                out.push_str(&format!("\t{}", pls[s]));
            }
        }
        out.push('\n');
    }
    fs::write(path, out).unwrap();
}

/// Writes a PLINK1 `.bed`/`.bim`/`.fam` target dataset matching `x_markers` (typed only).
/// `.fam` column 5 encodes sex: F1=2, F2=2, M1=1, M2=1 (or all 0 when `zero_sex == true`).
fn write_bed_target(prefix: &Path, zero_sex: bool) {
    let (s_f, s_m) = if zero_sex { (0, 0) } else { (2, 1) };
    let fam = format!(
        "FAM1 F1 0 0 {s_f} -9\nFAM1 F2 0 0 {s_f} -9\nFAM1 M1 0 0 {s_m} -9\nFAM1 M2 0 0 {s_m} -9\n"
    );
    fs::write(prefix.with_extension("fam"), fam).unwrap();

    let mut bim = String::new();
    let mut bed = vec![0x6cu8, 0x1b, 0x01]; // SNP-major
    for m in x_markers().iter().filter(|m| m.typed) {
        // BIM: chrom id cm pos A1(alt) A2(ref)
        bim.push_str(&format!(
            "X\t{}\t{}\t{}\t{}\t{}\n",
            m.id,
            m.pos as f64 / 1_000_000.0,
            m.pos,
            m.alt_al,
            m.ref_al
        ));
        // PLINK1 2-bit: 00 = hom A1 (1/1), 10 = het (0/1), 11 = hom A2 (0/0), 01 = missing
        let codes: [u8; 4] = match m.id {
            "p1_t1" => [0b10, 0b11, 0b10, 0b11],
            "np_af" => [0b10, 0b11, 0b00, 0b11],
            "np_san" => [0b11, 0b10, 0b10, 0b11], // M1 het in non-PAR
            "np_miss_s1" => [0b10, 0b11, 0b01, 0b01],
            "np_rare" => [0b11, 0b11, 0b01, 0b11],
            "np_miss_m2" => [0b10, 0b00, 0b00, 0b01],
            "p2_t1" => [0b11, 0b10, 0b11, 0b10],
            _ => [0b10, 0b11, 0b00, 0b11],
        };
        let byte = codes[0] | (codes[1] << 2) | (codes[2] << 4) | (codes[3] << 6);
        bed.push(byte);
    }
    fs::write(prefix.with_extension("bim"), bim).unwrap();
    fs::write(prefix.with_extension("bed"), bed).unwrap();
}

#[derive(Debug, Clone)]
struct ParsedSample {
    gt: String,
    ds: Option<f64>,
    ap1: Option<Vec<f64>>,
    ap2: Option<Vec<f64>>,
    gp: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
struct ParsedSite {
    pos: u32,
    id: String,
    af: Option<f64>,
    samples: Vec<ParsedSample>,
}

fn parse_vcf_output(path: &Path) -> (Vec<String>, Vec<ParsedSite>) {
    let reader = open_maybe_gzip(path).expect("open vcf output");
    let mut contigs = Vec::new();
    let mut sites = Vec::new();
    for line_res in reader.lines() {
        let line = line_res.expect("read vcf line");
        if line.starts_with("##contig=") {
            contigs.push(line);
            continue;
        }
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let pos: u32 = cols[1].parse().unwrap();
        let id = cols[2].to_owned();
        let info = cols[7];
        let af = info.split(';').find_map(|kv| {
            kv.strip_prefix("AF=")
                .and_then(|v| v.split(',').next())
                .and_then(|v| v.parse::<f64>().ok())
        });
        let fmt_keys: Vec<&str> = cols[8].split(':').collect();
        let idx_of = |k: &str| fmt_keys.iter().position(|&x| x == k);
        let gt_i = idx_of("GT").expect("missing GT");
        let ds_i = idx_of("DS");
        let ap1_i = idx_of("AP1");
        let ap2_i = idx_of("AP2");
        let gp_i = idx_of("GP");

        let mut samples = Vec::new();
        for &tok in &cols[9..] {
            let parts: Vec<&str> = tok.split(':').collect();
            let parse_vec = |i: Option<usize>| -> Option<Vec<f64>> {
                i.and_then(|ix| parts.get(ix)).map(|s| {
                    s.split(',')
                        .map(|v| v.parse::<f64>().expect("parse float vec"))
                        .collect()
                })
            };
            samples.push(ParsedSample {
                gt: parts[gt_i].to_owned(),
                ds: ds_i.and_then(|ix| parts.get(ix)).and_then(|v| v.parse().ok()),
                ap1: parse_vec(ap1_i),
                ap2: parse_vec(ap2_i),
                gp: parse_vec(gp_i),
            });
        }
        sites.push(ParsedSite {
            pos,
            id,
            af,
            samples,
        });
    }
    (contigs, sites)
}

fn parse_bcf_output(path: &Path) -> (Vec<String>, Vec<ParsedSite>) {
    let f = fs::File::open(path).expect("open bcf");
    let gz = beaglers::io::bgzip::MultiGzReader::new(f);
    let mut reader = bcf::io::Reader::from(gz);
    let header = reader.read_header().expect("read bcf header");
    let contigs: Vec<String> = header
        .contigs()
        .keys()
        .map(|k| format!("##contig=<ID={k}>"))
        .collect();
    let mut rec = bcf::Record::default();
    let mut sites = Vec::new();
    while reader.read_record(&mut rec).expect("read bcf record") > 0 {
        let pos = usize::from(rec.variant_start().expect("pos").unwrap()) as u32;
        let id = rec
            .ids()
            .iter()
            .next()
            .unwrap_or(".")
            .to_owned();
        let info = rec.info();
        let af = info.get(&header, "AF").and_then(|r| match r.ok()? {
            Some(InfoValue::Float(v)) => Some(v as f64),
            Some(InfoValue::Array(noodles_vcf::variant::record::info::field::value::Array::Float(a))) => {
                a.iter().next().and_then(|x| x.ok().flatten()).map(|v| v as f64)
            }
            _ => None,
        });
        let smp = rec.samples().expect("bcf samples");
        let n_s = header.sample_names().len();
        let mut gts = Vec::with_capacity(n_s);
        for v in smp.select(&header, "GT").expect("GT").expect("GT ok").iter(&header) {
            let Some(SampleValue::Genotype(gt)) = v.expect("gt item") else {
                panic!("expected genotype");
            };
            let mut al = Vec::new();
            for entry in gt.iter() {
                let (pos_opt, _ph) = entry.expect("allele");
                al.push(pos_opt.map(|p| p.to_string()).unwrap_or_else(|| ".".into()));
            }
            gts.push(al.join("|"));
        }
        let read_floats = |key: &str| -> Option<Vec<Option<Vec<f64>>>> {
            let ser = smp.select(&header, key)?.ok()?;
            let mut out = Vec::with_capacity(n_s);
            for v in ser.iter(&header) {
                let item = match v.ok()? {
                    Some(SampleValue::Float(x)) => Some(vec![x as f64]),
                    Some(SampleValue::Array(SampleArray::Float(a))) => {
                        let vals: Vec<f64> = a
                            .iter()
                            .map(|x| x.ok().flatten().unwrap_or(f32::NAN) as f64)
                            .collect();
                        Some(vals)
                    }
                    _ => None,
                };
                out.push(item);
            }
            Some(out)
        };
        let ds_all = read_floats("DS");
        let ap1_all = read_floats("AP1");
        let ap2_all = read_floats("AP2");
        let gp_all = read_floats("GP");
        let mut samples = Vec::with_capacity(n_s);
        for s in 0..n_s {
            samples.push(ParsedSample {
                gt: gts[s].clone(),
                ds: ds_all.as_ref().and_then(|v| v[s].as_ref().map(|x| x[0])),
                ap1: ap1_all.as_ref().and_then(|v| v[s].clone()),
                ap2: ap2_all.as_ref().and_then(|v| v[s].clone()),
                gp: gp_all.as_ref().and_then(|v| v[s].clone()),
            });
        }
        sites.push(ParsedSite {
            pos,
            id,
            af,
            samples,
        });
    }
    (contigs, sites)
}

fn is_het_gt(gt: &str) -> bool {
    let mut it = gt.split(['|', '/']);
    let (Some(a), Some(b)) = (it.next(), it.next()) else {
        return false;
    };
    a != b
}

fn assert_nonpar_male_invariants(
    sites: &[ParsedSite],
    check_ap: bool,
    check_gp: bool,
    label: &str,
) {
    assert!(!sites.is_empty(), "{label}: no output sites");
    let mut saw_male_par1_het = false;
    let mut saw_male_par2_het = false;
    let mut saw_female_nonpar_het = false;
    for site in sites {
        if is_non_par(site.pos) {
            for smp in site.samples.iter().take(2) {
                if is_het_gt(&smp.gt) {
                    saw_female_nonpar_het = true;
                }
            }
            for s in 2..4 {
                let smp = &site.samples[s];
                assert!(
                    !is_het_gt(&smp.gt),
                    "{label}: male s={s} got het GT {} at non-PAR pos {} ({})",
                    smp.gt,
                    site.pos,
                    site.id
                );
                assert!(
                    smp.gt == "0|0" || smp.gt == "1|1",
                    "{label}: male s={s} got non-homozygous/unphased GT {} at non-PAR pos {} ({})",
                    smp.gt,
                    site.pos,
                    site.id
                );
                if check_gp {
                    let gp = smp.gp.as_ref().expect("missing GP");
                    assert_eq!(gp.len(), 3);
                    assert_eq!(
                        gp[1], 0.0,
                        "{label}: male s={s} got non-zero GP(0/1)={} at pos {} ({})",
                        gp[1], site.pos, site.id
                    );
                    assert!(
                        (gp[0] + gp[2] - 1.0).abs() < 1e-3,
                        "{label}: male s={s} GP sum != 1 ({gp:?}) at pos {}",
                        site.pos
                    );
                    if let Some(ds) = smp.ds {
                        assert!(
                            (ds - 2.0 * gp[2]).abs() < 0.02,
                            "{label}: male s={s} DS={ds} != 2*GP(1/1)={} at pos {}",
                            2.0 * gp[2],
                            site.pos
                        );
                    }
                    if check_ap {
                        let ap1 = smp.ap1.as_ref().expect("missing AP1");
                        let ap2 = smp.ap2.as_ref().expect("missing AP2");
                        assert!(
                            (ap1[0] - ap2[0]).abs() < 1e-3 && (ap1[0] - gp[2]).abs() < 1e-3,
                            "{label}: male s={s} AP1={ap1:?} AP2={ap2:?} GP={gp:?} at pos {}",
                            site.pos
                        );
                    }
                }
            }
        } else if site.id == "p1_t1" && is_het_gt(&site.samples[2].gt) {
            saw_male_par1_het = true;
        } else if site.id == "p2_t1" && is_het_gt(&site.samples[3].gt) {
            saw_male_par2_het = true;
        }
    }
    assert!(saw_male_par1_het, "{label}: male PAR1 het was not preserved");
    assert!(saw_male_par2_het, "{label}: male PAR2 het was not preserved");
    assert!(
        saw_female_nonpar_het,
        "{label}: female non-PAR het was not preserved"
    );
}

#[test]
fn gt_ref_mixed_par_nonpar_vcf_bcf_and_chunk_parity() {
    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("ref.vcf");
    let targ_vcf = tmp.path().join("targ.vcf");
    let sex_map = tmp.path().join("sex.tsv");
    write_ref_vcf(&ref_vcf);
    write_gt_target_vcf(&targ_vcf);
    write_sex_map(&sex_map);

    let mut pbwt_full_sites = None;
    for alg in ["pbwt", "step"] {
        let out_vcf = tmp.path().join(format!("gt_{alg}.vcf.gz"));
        let res = run_beaglers(&[
            "--gt", targ_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--sex-map", sex_map.to_str().unwrap(),
            "--haploid-contigs", "X",
            "--par", "X:1-200000,X:3000001-3500000",
            "--imp-ibs", alg,
            "--window", "100",
            "--overlap", "1",
            "--ap", "--gp",
            "--sample-chunk", "0",
            "--seed", "42",
            "--threads", "1",
            "--out", out_vcf.to_str().unwrap(),
        ]);
        assert!(res.status.success(), "{alg} vcf failed: {}", String::from_utf8_lossy(&res.stderr));
        let (_, sites) = parse_vcf_output(&out_vcf);
        assert_eq!(sites.len(), x_markers().len());
        assert_nonpar_male_invariants(&sites, true, true, &format!("gt_{alg}_vcf"));

        let af_site = sites.iter().find(|s| s.id == "np_af").unwrap();
        let af = af_site.af.expect("INFO/AF missing");
        assert!(
            (af - (2.0 / 6.0)).abs() < 1e-3,
            "{alg}: expected biological AF=0.3333 at np_af, got {af}"
        );
        if alg == "pbwt" {
            pbwt_full_sites = Some(sites);
        }
    }

    // --sample-chunk 2 puts [F1,F2] in chunk 0 and [M1,M2] in chunk 1 (female-only first chunk!)
    let out_vcf_chunk = tmp.path().join("gt_pbwt_chunk.vcf.gz");
    let res_vc = run_beaglers(&[
        "--gt", targ_vcf.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--sex-map", sex_map.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--par", "X:1-200000,X:3000001-3500000",
        "--imp-ibs", "pbwt",
        "--window", "100",
        "--overlap", "1",
        "--ap", "--gp",
        "--sample-chunk", "2",
        "--seed", "42",
        "--threads", "1",
        "--out", out_vcf_chunk.to_str().unwrap(),
    ]);
    assert!(res_vc.status.success(), "chunk vcf failed: {}", String::from_utf8_lossy(&res_vc.stderr));
    let (_, chunk_sites) = parse_vcf_output(&out_vcf_chunk);
    assert_nonpar_male_invariants(&chunk_sites, true, true, "gt_pbwt_chunk_vcf");
    let full_sites = pbwt_full_sites.unwrap();
    assert_eq!(chunk_sites.len(), full_sites.len());
    for (a, b) in full_sites.iter().zip(chunk_sites.iter()) {
        assert_eq!(a.pos, b.pos);
        if a.id == "np_af" {
            assert!(
                (a.af.unwrap() - b.af.unwrap()).abs() < 1e-4,
                "AF mismatch at {}: {:?} vs {:?}",
                a.id, a.af, b.af
            );
        }
        for (s, bsmp) in b.samples.iter().enumerate().take(4) {
            if is_non_par(a.pos) && s >= 2 {
                assert_eq!(bsmp.gp.as_ref().unwrap()[1], 0.0);
            }
        }
    }

    // Phased, complete input: exact GT/DS/AP/GP/AF parity between unchunked and --sample-chunk 2
    // (chunk 0 = [F1, F2] female-only, chunk 1 = [M1, M2] male-only).
    let phased_vcf = tmp.path().join("targ_phased.vcf");
    {
        let mut out = String::new();
        out.push_str("##fileformat=VCFv4.2\n");
        out.push_str("##contig=<ID=X,length=4000000>\n");
        out.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\n");
        for m in x_markers().iter().filter(|m| m.typed) {
            let gts: [&str; 4] = match m.id {
                "p1_t1" => ["0|1", "0|0", "0|1", "0|0"],
                "np_af" => ["0|1", "0|0", "1|1", "0|0"],
                "p2_t1" => ["0|0", "0|1", "0|0", "0|1"],
                _ => ["0|1", "1|1", "1|1", "0|0"],
            };
            out.push_str(&format!(
                "X\t{}\t{}\t{}\t{}\t.\tPASS\t.\tGT\t{}\t{}\t{}\t{}\n",
                m.pos, m.id, m.ref_al, m.alt_al, gts[0], gts[1], gts[2], gts[3]
            ));
        }
        fs::write(&phased_vcf, out).unwrap();
    }
    for ext in ["vcf.gz", "bcf"] {
        let out_full = tmp.path().join(format!("phased_full.{ext}"));
        let out_ch = tmp.path().join(format!("phased_ch2.{ext}"));
        for (out, sc) in [(&out_full, "0"), (&out_ch, "2")] {
            let r = run_beaglers(&[
                "--gt", phased_vcf.to_str().unwrap(),
                "--ref", ref_vcf.to_str().unwrap(),
                "--sex-map", sex_map.to_str().unwrap(),
                "--haploid-contigs", "X",
                "--par", "X:1-200000,X:3000001-3500000",
                "--window", "100",
                "--overlap", "1",
                "--ap", "--gp",
                "--sample-chunk", sc,
                "--seed", "42",
                "--threads", "1",
                "--out", out.to_str().unwrap(),
            ]);
            assert!(r.status.success(), "phased {ext} {sc} failed: {}", String::from_utf8_lossy(&r.stderr));
        }
        let s_full = if ext == "bcf" { parse_bcf_output(&out_full).1 } else { parse_vcf_output(&out_full).1 };
        let s_ch = if ext == "bcf" { parse_bcf_output(&out_ch).1 } else { parse_vcf_output(&out_ch).1 };
        assert_nonpar_male_invariants(&s_full, true, true, &format!("phased_full_{ext}"));
        assert_nonpar_male_invariants(&s_ch, true, true, &format!("phased_ch2_{ext}"));
        assert_eq!(s_full.len(), s_ch.len());
        for (a, b) in s_full.iter().zip(s_ch.iter()) {
            assert_eq!(a.pos, b.pos);
            assert!((a.af.unwrap() - b.af.unwrap()).abs() < 1e-6, "phased {ext} AF mismatch at {}", a.id);
            for s in 0..4 {
                assert_eq!(a.samples[s].gt, b.samples[s].gt, "phased {ext} GT mismatch at {} s={s}", a.id);
                assert_eq!(a.samples[s].ds, b.samples[s].ds, "phased {ext} DS mismatch at {} s={s}", a.id);
                assert_eq!(a.samples[s].ap1, b.samples[s].ap1, "phased {ext} AP1 mismatch at {} s={s}", a.id);
                assert_eq!(a.samples[s].ap2, b.samples[s].ap2, "phased {ext} AP2 mismatch at {} s={s}", a.id);
                assert_eq!(a.samples[s].gp, b.samples[s].gp, "phased {ext} GP mismatch at {} s={s}", a.id);
            }
        }
    }

    // BCF output (full vs --sample-chunk 2 with --ap ONLY — tests chunked BCF combined_flags!)
    for (tag, sc) in [("full", "0"), ("chunk2", "2")] {
        let out_bcf = tmp.path().join(format!("gt_{tag}.bcf"));
        let res_b = run_beaglers(&[
            "--gt", targ_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--sex-map", sex_map.to_str().unwrap(),
            "--haploid-contigs", "X",
            "--par", "X:1-200000,X:3000001-3500000",
            "--window", "100",
            "--overlap", "1",
            "--ap", "--gp",
            "--sample-chunk", sc,
            "--seed", "42",
            "--threads", "1",
            "--out", out_bcf.to_str().unwrap(),
        ]);
        assert!(res_b.status.success(), "bcf {tag} failed: {}", String::from_utf8_lossy(&res_b.stderr));
        let (_, b_sites) = parse_bcf_output(&out_bcf);
        assert_nonpar_male_invariants(&b_sites, true, true, &format!("gt_bcf_{tag}"));
    }

    let out_bcf_ap_only_full = tmp.path().join("gt_ap_only_full.bcf");
    let out_bcf_ap_only_chunk = tmp.path().join("gt_ap_only_chunk.bcf");
    for (out, sc) in [(&out_bcf_ap_only_full, "0"), (&out_bcf_ap_only_chunk, "2")] {
        let r = run_beaglers(&[
            "--gt", targ_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--sex-map", sex_map.to_str().unwrap(),
            "--haploid-contigs", "X",
            "--par", "X:1-200000,X:3000001-3500000",
            "--window", "100",
            "--overlap", "1",
            "--ap",
            "--sample-chunk", sc,
            "--seed", "42",
            "--threads", "1",
            "--out", out.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "bcf ap-only {sc} failed: {}", String::from_utf8_lossy(&r.stderr));
        let (_, sites) = parse_bcf_output(out);
        assert_nonpar_male_invariants(&sites, true, false, &format!("bcf_ap_only_{sc}"));
    }
}

#[test]
fn bed_input_preserves_fam_sex_and_emits_zero_nonpar_male_hets() {
    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("ref.vcf");
    let bed_in = tmp.path().join("targ");
    write_ref_vcf(&ref_vcf);
    write_bed_target(&bed_in, false);

    // 1. BED output with --ap (no --gp) and --hardcall-thresh 0.1
    let out_bed = tmp.path().join("out_bed");
    let r_bed = run_beaglers(&[
        "--bed", bed_in.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--par", "X:1-200000,X:3000001-3500000",
        "--window", "100",
        "--overlap", "1",
        "--ap",
        "--hardcall-thresh", "0.1",
        "--out-format", "bed",
        "--seed", "7",
        "--threads", "1",
        "--out", out_bed.to_str().unwrap(),
    ]);
    assert!(r_bed.status.success(), "bed out failed: {}", String::from_utf8_lossy(&r_bed.stderr));
    let fam_text = fs::read_to_string(out_bed.with_extension("fam")).unwrap();
    let sexes: Vec<&str> = fam_text
        .lines()
        .map(|l| l.split_whitespace().nth(4).unwrap())
        .collect();
    assert_eq!(sexes, vec!["2", "2", "1", "1"]);

    let bim_pos: Vec<u32> = fs::read_to_string(out_bed.with_extension("bim"))
        .unwrap()
        .lines()
        .map(|l| l.split_whitespace().nth(3).unwrap().parse().unwrap())
        .collect();
    let bed_bytes = fs::read(out_bed.with_extension("bed")).unwrap();
    assert_eq!(&bed_bytes[0..3], &[0x6c, 0x1b, 0x01]);
    assert_eq!(bed_bytes.len(), 3 + bim_pos.len());
    for (mi, &pos) in bim_pos.iter().enumerate() {
        if is_non_par(pos) {
            let byte = bed_bytes[3 + mi];
            for s in 2..4 {
                let code = (byte >> (2 * s)) & 0x03;
                assert_ne!(code, 0b10, "BED male s={s} got het at non-PAR pos {pos}");
            }
        }
    }

    // 2. PGEN (mode 0x02) and PGEN-dosages (mode 0x10) with --gp
    for (fmt, out_name, expect_mode) in [
        ("pgen", "out_pgen", 0x02u8),
        ("pgen-dosages", "out_pgen_ds", 0x10u8),
    ] {
        let out_p = tmp.path().join(out_name);
        let r = run_beaglers(&[
            "--bed", bed_in.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--haploid-contigs", "X",
            "--par", "X:1-200000,X:3000001-3500000",
            "--window", "100",
            "--overlap", "1",
            "--gp",
            "--hardcall-thresh", "0.1",
            "--out-format", fmt,
            "--seed", "7",
            "--threads", "1",
            "--out", out_p.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "{fmt} failed: {}", String::from_utf8_lossy(&r.stderr));
        let psam = fs::read_to_string(out_p.with_extension("psam")).unwrap();
        let psam_sexes: Vec<&str> = psam
            .lines()
            .skip(1)
            .map(|l| l.split_whitespace().nth(4).unwrap())
            .collect();
        assert_eq!(psam_sexes, vec!["2", "2", "1", "1"]);
        let bytes = fs::read(out_p.with_extension("pgen")).unwrap();
        assert_eq!(&bytes[0..3], &[0x6c, 0x1b, expect_mode]);
        let n_vars = u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as usize;
        assert_eq!(n_vars, x_markers().len());
        if expect_mode == 0x02 {
            for (mi, m) in x_markers().iter().enumerate() {
                if is_non_par(m.pos) {
                    let row_byte = bytes[12 + mi];
                    for s in 2..4 {
                        let code = (row_byte >> (2 * s)) & 0x03;
                        assert_ne!(code, 0b01, "PGEN male s={s} got het at non-PAR pos {}", m.pos);
                    }
                }
            }
        } else {
            // Mode 0x10 header: 12 bytes, block_offset[8], vrtype[n_vars], vrec_len[4*n_vars], then records.
            assert_eq!(bytes[11], 0x07);
            let mut off = 20 + n_vars * 5;
            for (mi, m) in x_markers().iter().enumerate() {
                let vrtype = bytes[20 + mi];
                let vlen = u32::from_le_bytes(
                    bytes[20 + n_vars + mi * 4..20 + n_vars + (mi + 1) * 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let rec = &bytes[off..off + vlen];
                off += vlen;
                let main_type = vrtype & 0x0f;
                if is_non_par(m.pos) && main_type == 0x00 {
                    for s in 2..4 {
                        let code = (rec[0] >> (2 * s)) & 0x03;
                        assert_ne!(code, 0b01, "PGEN-DS male s={s} got het at non-PAR pos {}", m.pos);
                    }
                }
                if (vrtype & 0x60) == 0x40 {
                    // Dense 16-bit LE dosage track follows main track (8 bytes for 4 samples).
                    let ds_start = vlen - 8;
                    for s in 2..4 {
                        let q = u16::from_le_bytes(rec[ds_start + s * 2..ds_start + s * 2 + 2].try_into().unwrap());
                        if q != 0xffff {
                            let ds = q as f64 / 16384.0;
                            assert!((0.0..=2.0).contains(&ds), "dosage out of range: {ds}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gl_and_gtgl_zero_nonpar_male_hets_and_linear_haploid_prior() {
    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("ref.vcf");
    let gl_vcf = tmp.path().join("targ_gl.vcf");
    let gtgl_vcf = tmp.path().join("targ_gtgl.vcf");
    let sex_map = tmp.path().join("sex.tsv");
    write_ref_vcf(&ref_vcf);
    write_gl_target_vcf(&gl_vcf, false);
    write_gl_target_vcf(&gtgl_vcf, true);
    write_sex_map(&sex_map);

    let cases: &[(&str, &str, &Path, &[&str], bool)] = &[
        ("gl_reffree", "--gl", &gl_vcf, &[], false),
        ("gtgl_reffree", "--gtgl", &gtgl_vcf, &[], false),
        ("gl_ref", "--gl", &gl_vcf, &["--ref", ref_vcf.to_str().unwrap()], true),
        ("gtgl_ref", "--gtgl", &gtgl_vcf, &["--ref", ref_vcf.to_str().unwrap()], true),
        (
            "gl_ref_dag",
            "--gl",
            &gl_vcf,
            &["--ref", ref_vcf.to_str().unwrap(), "--gl-ref-dag"],
            true,
        ),
        (
            "gtgl_ref_dag",
            "--gtgl",
            &gtgl_vcf,
            &["--ref", ref_vcf.to_str().unwrap(), "--gl-ref-dag"],
            true,
        ),
    ];

    for &(label, in_flag, in_path, extra, check_rare_prior) in cases {
        let out_vcf = tmp.path().join(format!("{label}.vcf.gz"));
        let mut args = vec![
            in_flag, in_path.to_str().unwrap(),
            "--sex-map", sex_map.to_str().unwrap(),
            "--haploid-contigs", "X",
            "--par", "X:1-200000,X:3000001-3500000",
            "--window", "100",
            "--overlap", "1",
            "--gp",
            "--sample-chunk", "0",
            "--seed", "19",
            "--threads", "1",
            "--out", out_vcf.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = run_beaglers(&args);
        assert!(res.status.success(), "{label} failed: {}", String::from_utf8_lossy(&res.stderr));
        let (_, sites) = parse_vcf_output(&out_vcf);
        assert_nonpar_male_invariants(&sites, false, true, label);

        if check_rare_prior {
            // At np_rare (ref ALT freq = 4/80 = 0.05), M1 has PL=20,25,0 (L0=0.01, L1=1.0).
            // Linear haploid prior -> P(1) = 0.05 / (0.05 + 0.95*0.01) = 0.840 > 0.8 -> 1|1.
            let rare = sites.iter().find(|s| s.id == "np_rare").unwrap();
            let m1 = &rare.samples[2];
            let gp = m1.gp.as_ref().unwrap();
            assert_eq!(m1.gt, "1|1", "{label}: expected 1|1 at np_rare (linear prior), got {} GP={gp:?}", m1.gt);
            assert!(gp[2] > 0.8, "{label}: expected GP(1/1) > 0.8 at np_rare, got {gp:?}");
        }
    }
}

#[test]
fn autosomal_header_non_pollution_and_missing_sex_error() {
    let tmp = TempDir::new().unwrap();
    let gt22 = fixture("targ_chr22_phased.vcf.gz");
    let bref22 = fixture("ref_chr22.bref3");
    let map22 = fixture("plink_chr22.map");

    // 1. Autosomal run with --haploid-contigs X,Y --par X:1-1000 succeeds without --sex-map
    //    and must not pollute ##contig headers in VCF or BCF.
    for ext in ["vcf.gz", "bcf"] {
        let out = tmp.path().join(format!("auto.{ext}"));
        let res = run_beaglers(&[
            "--gt", gt22.to_str().unwrap(),
            "--ref", bref22.to_str().unwrap(),
            "--map", map22.to_str().unwrap(),
            "--haploid-contigs", "X,Y",
            "--par", "X:1-1000",
            "--threads", "1",
            "--out", out.to_str().unwrap(),
        ]);
        assert!(res.status.success(), "auto {ext} failed: {}", String::from_utf8_lossy(&res.stderr));
        let contigs = if ext == "bcf" {
            parse_bcf_output(&out).0
        } else {
            parse_vcf_output(&out).0
        };
        assert!(
            !contigs.iter().any(|c| c.contains("ID=X>") || c.contains("ID=Y>") || c.contains("ID=X,") || c.contains("ID=Y,")),
            "{ext} header polluted with unused contigs: {contigs:?}"
        );
    }

    // 2. X run with --haploid-contigs X and NO sex metadata must fail cleanly.
    let targ_vcf = tmp.path().join("targ.vcf");
    write_gt_target_vcf(&targ_vcf);
    let out_err_vcf = tmp.path().join("err_vcf.vcf.gz");
    let res_err_vcf = run_beaglers(&[
        "--gt", targ_vcf.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--out", out_err_vcf.to_str().unwrap(),
    ]);
    assert!(!res_err_vcf.status.success());
    let stderr_vcf = String::from_utf8_lossy(&res_err_vcf.stderr);
    assert!(
        stderr_vcf.contains("--haploid-contigs matched markers")
            && stderr_vcf.contains("no sample sex/ploidy metadata"),
        "unexpected vcf stderr: {stderr_vcf}"
    );

    let bed_zero = tmp.path().join("bed_zero");
    write_bed_target(&bed_zero, true);
    let out_err_bed = tmp.path().join("err_bed.vcf.gz");
    let res_err_bed = run_beaglers(&[
        "--bed", bed_zero.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--out", out_err_bed.to_str().unwrap(),
    ]);
    assert!(!res_err_bed.status.success());
    let stderr_bed = String::from_utf8_lossy(&res_err_bed.stderr);
    assert!(
        stderr_bed.contains("--haploid-contigs matched markers")
            && stderr_bed.contains("no sample sex/ploidy metadata"),
        "unexpected bed stderr: {stderr_bed}"
    );
}

#[test]
fn multi_window_mosaic_scale_par_nonpar_gt_and_gl() {
    const N_MARKERS: usize = 600;
    const N_REF: usize = 80;
    const N_TARG: usize = 48;
    const N_FOUNDERS: usize = 24;
    const SCALE_PAR1_END: u32 = 1_200_000;
    const SCALE_PAR2_START: u32 = 4_800_001;
    let is_scale_non_par = |pos: u32| pos > SCALE_PAR1_END && pos < SCALE_PAR2_START;

    let mut rng = BeagleRng::new(20_261_221);
    let mut founders = vec![vec![0u8; N_MARKERS]; N_FOUNDERS];
    for m in 0..N_MARKERS {
        let p = 0.20 + 0.30 * rng.next_double();
        let mut ones = 0usize;
        for f in &mut founders {
            if rng.next_double() < p {
                f[m] = 1;
                ones += 1;
            }
        }
        if ones < 2 {
            founders[0][m] = 1;
            founders[1][m] = 1;
        } else if ones > N_FOUNDERS - 2 {
            founders[0][m] = 0;
            founders[1][m] = 0;
        }
    }

    let sample_mosaic = |rng: &mut BeagleRng| -> Vec<u8> {
        let mut h = vec![0u8; N_MARKERS];
        let mut cur = rng.next_int(N_FOUNDERS as i32) as usize;
        for m in 0..N_MARKERS {
            if m > 0 && rng.next_double() < 0.003 {
                let mut next = rng.next_int(N_FOUNDERS as i32) as usize;
                if next == cur {
                    next = (next + 1) % N_FOUNDERS;
                }
                cur = next;
            }
            h[m] = founders[cur][m];
        }
        h
    };

    let ref_haps: Vec<Vec<u8>> = (0..(2 * N_REF)).map(|_| sample_mosaic(&mut rng)).collect();
    // Interleave females (even) and males (odd) so every --sample-chunk 13 slice is mixed-sex.
    let is_male = |s: usize| (s % 2) == 1;
    let mut true_haps: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(N_TARG);
    for s in 0..N_TARG {
        let h1 = sample_mosaic(&mut rng);
        let mut h2 = sample_mosaic(&mut rng);
        if is_male(s) {
            for m in 0..N_MARKERS {
                let pos = ((m + 1) * 10_000) as u32;
                if is_scale_non_par(pos) {
                    h2[m] = h1[m];
                }
            }
        }
        true_haps.push((h1, h2));
    }

    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("scale_ref.vcf");
    let gt_vcf = tmp.path().join("scale_gt.vcf");
    let gl_vcf = tmp.path().join("scale_gl.vcf");
    let sex_map = tmp.path().join("scale_sex.tsv");

    // Write sex map.
    {
        let mut sm = String::from("IID\tSEX\n");
        for s in 0..N_TARG {
            let (id, code) = if is_male(s) {
                (format!("M{s}"), 1)
            } else {
                (format!("F{s}"), 2)
            };
            sm.push_str(&format!("{id}\t{code}\n"));
        }
        fs::write(&sex_map, sm).unwrap();
    }

    // Write reference VCF.
    {
        let mut out = String::with_capacity(N_MARKERS * N_REF * 6);
        out.push_str("##fileformat=VCFv4.2\n##contig=<ID=X,length=7000000>\n");
        out.push_str("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n");
        out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for i in 0..N_REF {
            out.push_str(&format!("\tREF{i}"));
        }
        out.push('\n');
        for m in 0..N_MARKERS {
            let pos = (m + 1) * 10_000;
            out.push_str(&format!("X\t{pos}\tm{m}\tA\tG\t.\tPASS\t.\tGT"));
            for s in 0..N_REF {
                out.push_str(&format!(
                    "\t{}|{}",
                    ref_haps[2 * s][m],
                    ref_haps[2 * s + 1][m]
                ));
            }
            out.push('\n');
        }
        fs::write(&ref_vcf, out).unwrap();
    }

    let write_header_with_targets = |out: &mut String, desc: &str| {
        out.push_str("##fileformat=VCFv4.2\n##contig=<ID=X,length=7000000>\n");
        out.push_str(desc);
        out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
        for s in 0..N_TARG {
            if is_male(s) {
                out.push_str(&format!("\tM{s}"));
            } else {
                out.push_str(&format!("\tF{s}"));
            }
        }
        out.push('\n');
    };

    // Write GT target VCF (every 3rd marker -> 200 typed, 400 untyped; ~4% missing; ~2% injected male non-PAR hets).
    {
        let mut out = String::new();
        write_header_with_targets(
            &mut out,
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n",
        );
        for m in (0..N_MARKERS).step_by(3) {
            let pos = ((m + 1) * 10_000) as u32;
            out.push_str(&format!("X\t{pos}\tm{m}\tA\tG\t.\tPASS\t.\tGT"));
            for (s, (h1, h2)) in true_haps.iter().enumerate() {
                let r = rng.next_double();
                if r < 0.04 {
                    out.push_str("\t./.");
                } else if is_male(s) && is_scale_non_par(pos) && r < 0.06 {
                    out.push_str("\t0/1");
                } else {
                    let (a1, a2) = if rng.next_double() < 0.5 {
                        (h1[m], h2[m])
                    } else {
                        (h2[m], h1[m])
                    };
                    out.push_str(&format!("\t{a1}/{a2}"));
                }
            }
            out.push('\n');
        }
        fs::write(&gt_vcf, out).unwrap();
    }

    // Write GL target VCF (every 2nd marker -> 300 markers; noisy diploid PLs + 5% flat dropout).
    {
        let mut out = String::new();
        write_header_with_targets(
            &mut out,
            "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n",
        );
        for m in (0..N_MARKERS).step_by(2) {
            let pos = ((m + 1) * 10_000) as u32;
            out.push_str(&format!("X\t{pos}\tm{m}\tA\tG\t.\tPASS\t.\tPL"));
            for (h1, h2) in &true_haps {
                let dose = (h1[m] + h2[m]) as usize;
                let r = rng.next_double();
                let pl = if r < 0.05 {
                    "0,0,0"
                } else if r < 0.20 {
                    match dose {
                        0 => "0,8,35",
                        1 => "8,0,12",
                        _ => "35,8,0",
                    }
                } else {
                    match dose {
                        0 => "0,15,50",
                        1 => "15,0,15",
                        _ => "50,15,0",
                    }
                };
                out.push_str(&format!("\t{pl}"));
            }
            out.push('\n');
        }
        fs::write(&gl_vcf, out).unwrap();
    }

    let check_scale_output = |sites: &[ParsedSite], check_ap: bool, only_untyped_gt: bool, label: &str| {
        let mut male_par1_hets = 0usize;
        let mut male_par2_hets = 0usize;
        let mut female_nonpar_hets = 0usize;
        let mut male_cells = 0usize;
        let mut male_allele_ok = 0usize;
        let mut male_allele_tot = 0usize;
        let mut female_allele_ok = 0usize;
        let mut female_allele_tot = 0usize;

        for site in sites {
            let m = (site.pos / 10_000) as usize - 1;
            let eval_acc = !only_untyped_gt || !m.is_multiple_of(3);
            for s in 0..N_TARG {
                let smp = &site.samples[s];
                let mut parts = smp.gt.split(['|', '/']);
                let a1: u8 = parts.next().unwrap().parse().expect("called allele 1");
                let a2: u8 = parts.next().unwrap().parse().expect("called allele 2");
                let (t1, t2) = (true_haps[s].0[m], true_haps[s].1[m]);
                let is_het = a1 != a2;

                if is_scale_non_par(site.pos) {
                    if is_male(s) {
                        male_cells += 1;
                        assert!(
                            !is_het,
                            "{label}: male s={s} got het GT {} at non-PAR pos {} ({})",
                            smp.gt, site.pos, site.id
                        );
                        assert!(
                            smp.gt == "0|0" || smp.gt == "1|1",
                            "{label}: male s={s} got non-phased/non-hom GT {} at pos {}",
                            smp.gt, site.pos
                        );
                        let gp = smp.gp.as_ref().expect("missing GP");
                        assert_eq!(
                            gp[1], 0.0,
                            "{label}: male s={s} got GP(0/1)={} at pos {}",
                            gp[1], site.pos
                        );
                        if check_ap {
                            let ap1 = smp.ap1.as_ref().expect("missing AP1");
                            let ap2 = smp.ap2.as_ref().expect("missing AP2");
                            assert!((ap1[0] - ap2[0]).abs() < 1e-3 && (ap1[0] - gp[2]).abs() < 1e-3);
                        }
                        if eval_acc {
                            male_allele_tot += 1;
                            if a1 == t1 {
                                male_allele_ok += 1;
                            }
                        }
                    } else {
                        if is_het {
                            female_nonpar_hets += 1;
                        }
                        if eval_acc {
                            let call_dose = (a1 + a2) as i32;
                            let true_dose = (t1 + t2) as i32;
                            let matches = 2 - (call_dose - true_dose).unsigned_abs() as usize;
                            female_allele_tot += 2;
                            female_allele_ok += matches;
                        }
                    }
                } else if is_male(s) && is_het {
                    if site.pos <= SCALE_PAR1_END {
                        male_par1_hets += 1;
                    } else {
                        male_par2_hets += 1;
                    }
                }
            }
        }
        assert_eq!(male_cells, (N_TARG / 2) * 360 * sites.len() / N_MARKERS);
        assert!(male_par1_hets > 0, "{label}: no male PAR1 hets preserved");
        assert!(male_par2_hets > 0, "{label}: no male PAR2 hets preserved");
        assert!(female_nonpar_hets > 0, "{label}: no female non-PAR hets preserved");

        let male_acc = male_allele_ok as f64 / male_allele_tot as f64;
        let female_acc = female_allele_ok as f64 / female_allele_tot as f64;
        assert!(
            male_acc > 0.96,
            "{label}: male non-PAR concordance {male_acc:.4} <= 0.96"
        );
        assert!(
            female_acc > 0.96,
            "{label}: female non-PAR concordance {female_acc:.4} <= 0.96"
        );
    };

    // Sub-test A: --gt + --ref multi-window phasing & imputation (--sample-chunk 13).
    let out_gt = tmp.path().join("scale_gt_out.vcf.gz");
    let res_gt = run_beaglers(&[
        "--gt", gt_vcf.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--sex-map", sex_map.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--par", "X:1-1200000,X:4800001-6000000",
        "--window", "1.6",
        "--overlap", "0.4",
        "--sample-chunk", "13",
        "--threads", "4",
        "--gp", "--ap",
        "--seed", "2026",
        "--out", out_gt.to_str().unwrap(),
    ]);
    assert!(
        res_gt.status.success(),
        "scale gt failed: {}",
        String::from_utf8_lossy(&res_gt.stderr)
    );
    let (_, gt_sites) = parse_vcf_output(&out_gt);
    assert_eq!(gt_sites.len(), N_MARKERS);
    check_scale_output(&gt_sites, true, true, "scale_gt_ref");

    // Sub-test B1: --gl + --ref --no-impute multi-window calling & phasing (300 markers).
    let out_gl_noimp = tmp.path().join("scale_gl_noimp.vcf.gz");
    let res_gl1 = run_beaglers(&[
        "--gl", gl_vcf.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--sex-map", sex_map.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--par", "X:1-1200000,X:4800001-6000000",
        "--no-impute",
        "--window", "1.6",
        "--overlap", "0.4",
        "--threads", "4",
        "--gp",
        "--seed", "2026",
        "--out", out_gl_noimp.to_str().unwrap(),
    ]);
    assert!(
        res_gl1.status.success(),
        "scale gl no-impute failed: {}",
        String::from_utf8_lossy(&res_gl1.stderr)
    );
    let (_, gl1_sites) = parse_vcf_output(&out_gl_noimp);
    assert_eq!(gl1_sites.len(), N_MARKERS / 2);
    check_scale_output(&gl1_sites, false, false, "scale_gl_ref_noimp");

    // Sub-test B2: --gl + --ref --gl-ref-dag --sample-chunk 13 (calls + imputes all 600 markers).
    let out_gl_dag = tmp.path().join("scale_gl_ref_dag.vcf.gz");
    let res_gl2 = run_beaglers(&[
        "--gl", gl_vcf.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--sex-map", sex_map.to_str().unwrap(),
        "--haploid-contigs", "X",
        "--par", "X:1-1200000,X:4800001-6000000",
        "--gl-ref-dag",
        "--sample-chunk", "13",
        "--window", "1.6",
        "--overlap", "0.4",
        "--threads", "4",
        "--gp",
        "--seed", "2026",
        "--out", out_gl_dag.to_str().unwrap(),
    ]);
    assert!(
        res_gl2.status.success(),
        "scale gl-ref-dag failed: {}",
        String::from_utf8_lossy(&res_gl2.stderr)
    );
    let (_, gl2_sites) = parse_vcf_output(&out_gl_dag);
    assert_eq!(gl2_sites.len(), N_MARKERS);
    check_scale_output(&gl2_sites, false, false, "scale_gl_ref_dag_chunk13");
}
