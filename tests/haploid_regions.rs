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

fn write_gl_target_vcf(path: &Path) {
    let mut out = String::new();
    out.push_str("##fileformat=VCFv4.2\n");
    out.push_str("##contig=<ID=X,length=4000000>\n");
    out.push_str("##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n");
    out.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\n");

    for m in x_markers().iter().filter(|m| m.typed) {
        let pls: [&str; 4] = match m.id {
            "p1_t1" => ["90,0,90", "0,90,180", "90,0,90", "0,90,180"],
            "np_san" => ["0,90,180", "90,0,90", "0,5,10", "10,5,0"], // weak het penalty
            "np_miss_s1" => ["90,0,90", "0,90,180", ".", "0,0,0"], // missing & flat PL
            "np_flank_l" | "np_flank_r" => ["0,0,0", "0,0,0", "0,0,0", "0,0,0"], // uninformative flanking sites for rare prior test
            "np_rare" => ["0,90,180", "0,90,180", "20,25,0", "180,255,0"], // M1 tests linear p=0.05 prior vs p^2=0.0025
            "np_miss_m2" => ["90,0,90", "180,90,0", "180,255,0", "0,5,10"],
            "p2_t1" => ["0,90,180", "90,0,90", "0,90,180", "90,0,90"],
            _ => ["0,90,180", "90,0,90", "0,90,180", "180,90,0"],
        };
        out.push_str(&format!(
            "X\t{}\t{}\t{}\t{}\t.\tPASS\t.\tPL",
            m.pos, m.id, m.ref_al, m.alt_al
        ));
        for pl in pls {
            out.push_str(&format!("\t{pl}"));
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
            "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
            "--imp-ibs", alg,
            "--window", "100",
            "--overlap", "1",
            "--ap", "--gp",
            "--sample-chunk", "0",
            "--seed", "12345",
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
        "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
        "--imp-ibs", "pbwt",
        "--window", "100",
        "--overlap", "1",
        "--ap", "--gp",
        "--sample-chunk", "2",
        "--seed", "12345",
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
                "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
                "--window", "100",
                "--overlap", "1",
                "--ap", "--gp",
                "--sample-chunk", sc,
                "--seed", "12345",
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
            "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
            "--window", "100",
            "--overlap", "1",
            "--ap", "--gp",
            "--sample-chunk", sc,
            "--seed", "12345",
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
            "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
            "--window", "100",
            "--overlap", "1",
            "--ap",
            "--sample-chunk", sc,
            "--seed", "12345",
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
        "--haploid-contigs", "X:200001-3000000",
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
            "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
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
fn gl_zero_nonpar_male_hets_and_linear_haploid_prior() {
    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("ref.vcf");
    let gl_vcf = tmp.path().join("targ_gl.vcf");
    let sex_map = tmp.path().join("sex.tsv");
    write_ref_vcf(&ref_vcf);
    write_gl_target_vcf(&gl_vcf);
    write_sex_map(&sex_map);

    let cases: &[(&str, &str, &Path, &[&str], bool)] = &[
        ("gl_reffree", "--gl", &gl_vcf, &[], false),
        ("gl_ref", "--gl", &gl_vcf, &["--ref", ref_vcf.to_str().unwrap()], true),
        (
            "gl_ref_dag",
            "--gl",
            &gl_vcf,
            &["--ref", ref_vcf.to_str().unwrap(), "--gl-ref-dag"],
            true,
        ),
    ];

    for &(label, in_flag, in_path, extra, check_rare_prior) in cases {
        let out_vcf = tmp.path().join(format!("{label}.vcf.gz"));
        let mut args = vec![
            in_flag, in_path.to_str().unwrap(),
            "--sex-map", sex_map.to_str().unwrap(),
            "--haploid-contigs", "X,X:1-200000:par,X:3000001-3500000:par",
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
            // Linear haploid prior gives ~0.840 marginal (and ~0.72 conditional along M1's
            // ref-DAG background, now preserved via `impute_window_with_gv` rather than
            // overwritten with hardcall [0, 0, 1]), vs < 0.22 under a diploid p^2 prior.
            let rare = sites.iter().find(|s| s.id == "np_rare").unwrap();
            let m1 = &rare.samples[2];
            let gp = m1.gp.as_ref().unwrap();
            assert_eq!(m1.gt, "1|1", "{label}: expected 1|1 at np_rare (linear prior), got {} GP={gp:?}", m1.gt);
            assert!(gp[2] > 0.65, "{label}: expected GP(1/1) > 0.65 at np_rare, got {gp:?}");
        }
    }
}

#[test]
fn autosomal_header_non_pollution_and_missing_sex_error() {
    let tmp = TempDir::new().unwrap();
    let gt22 = fixture("targ_chr22_phased.vcf.gz");
    let bref22 = fixture("ref_chr22.bref3");
    let map22 = fixture("plink_chr22.map");

    // 1. Autosomal run with --haploid-contigs X,X:1-1000:par,Y succeeds without --sex-map
    //    and must not pollute ##contig headers in VCF or BCF.
    for ext in ["vcf.gz", "bcf"] {
        let out = tmp.path().join(format!("auto.{ext}"));
        let res = run_beaglers(&[
            "--gt", gt22.to_str().unwrap(),
            "--ref", bref22.to_str().unwrap(),
            "--map", map22.to_str().unwrap(),
            "--haploid-contigs", "X,X:1-1000:par,Y",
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
            && stderr_vcf.contains("no sample sex metadata"),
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
            && stderr_bed.contains("no sample sex metadata"),
        "unexpected bed stderr: {stderr_bed}"
    );

    // 3. Unmatched --sex-map file (even with --ref) and nonexistent region file fail cleanly.
    let bad_sex = tmp.path().join("unmatched.sex");
    fs::write(&bad_sex, "IID\tSEX\nNO_SUCH_SAMPLE\t1\n").unwrap();
    let res_bad_sex = run_beaglers(&[
        "--gt", gt22.to_str().unwrap(),
        "--ref", bref22.to_str().unwrap(),
        "--map", map22.to_str().unwrap(),
        "--sex-map", bad_sex.to_str().unwrap(),
        "--out", tmp.path().join("bad_sex.vcf.gz").to_str().unwrap(),
    ]);
    assert!(!res_bad_sex.status.success());
    let stderr_bad_sex = String::from_utf8_lossy(&res_bad_sex.stderr);
    assert!(
        stderr_bad_sex.contains("no target or reference sample IDs matched in --sex-map"),
        "unexpected bad_sex stderr: {stderr_bad_sex}"
    );

    let missing_regions = tmp.path().join("missing_regions.tsv");
    let res_missing_reg = run_beaglers(&[
        "--gt", gt22.to_str().unwrap(),
        "--haploid-contigs", missing_regions.to_str().unwrap(),
        "--out", tmp.path().join("missing_reg.vcf.gz").to_str().unwrap(),
    ]);
    assert!(!res_missing_reg.status.success());
    let stderr_missing_reg = String::from_utf8_lossy(&res_missing_reg.stderr);
    assert!(
        stderr_missing_reg.contains("failed to open --haploid-contigs region file"),
        "unexpected missing_reg stderr: {stderr_missing_reg}"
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

    let mut rng = fastrand::Rng::with_seed(20_261_221);
    let mut founders = vec![vec![0u8; N_MARKERS]; N_FOUNDERS];
    for m in 0..N_MARKERS {
        let p = 0.20 + 0.30 * rng.f64();
        let mut ones = 0usize;
        for f in &mut founders {
            if rng.f64() < p {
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

    let sample_mosaic = |rng: &mut fastrand::Rng| -> Vec<u8> {
        let mut h = vec![0u8; N_MARKERS];
        let mut cur = rng.usize(0..N_FOUNDERS);
        for m in 0..N_MARKERS {
            if m > 0 && rng.f64() < 0.003 {
                let mut next = rng.usize(0..N_FOUNDERS);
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
                let r = rng.f64();
                if r < 0.04 {
                    out.push_str("\t./.");
                } else if is_male(s) && is_scale_non_par(pos) && r < 0.06 {
                    out.push_str("\t0/1");
                } else {
                    let (a1, a2) = if rng.f64() < 0.5 {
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
                let r = rng.f64();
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
        "--haploid-contigs", "X:1200001-4800000",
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
        "--haploid-contigs", "X:1200001-4800000",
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
        "--haploid-contigs", "X:1200001-4800000",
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

#[derive(Debug, Clone)]
struct NullableSample {
    gt: String,
    ds: Option<String>,
    ap1: Option<String>,
    ap2: Option<String>,
    gp: Option<String>,
}

#[derive(Debug, Clone)]
struct NullableSite {
    chrom: String,
    pos: u32,
    id: String,
    af: Option<f64>,
    dr2: Option<f64>,
    samples: Vec<NullableSample>,
}

fn parse_vcf_nullable(path: &Path) -> (String, Vec<NullableSite>) {
    let reader = open_maybe_gzip(path).expect("open vcf output");
    let mut raw_body = String::new();
    let mut sites = Vec::new();
    for line_res in reader.lines() {
        let line = line_res.expect("read vcf line");
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        raw_body.push_str(&line);
        raw_body.push('\n');
        let cols: Vec<&str> = line.split('\t').collect();
        let chrom = cols[0].to_owned();
        let pos: u32 = cols[1].parse().unwrap();
        let id = cols[2].to_owned();
        let info = cols[7];
        let af = info.split(';').find_map(|kv| {
            kv.strip_prefix("AF=")
                .and_then(|v| v.split(',').next())
                .and_then(|v| v.parse::<f64>().ok())
        });
        let dr2 = info.split(';').find_map(|kv| {
            kv.strip_prefix("DR2=")
                .and_then(|v| v.parse::<f64>().ok())
        });
        let fmt_keys: Vec<&str> = cols[8].split(':').collect();
        let idx_of = |k: &str| fmt_keys.iter().position(|&x| x == k);
        let gt_i = idx_of("GT").expect("missing GT");
        let ds_i = idx_of("DS");
        let ap1_i = idx_of("AP1");
        let ap2_i = idx_of("AP2");
        let gp_i = idx_of("GP");
        let mut samples = Vec::with_capacity(cols.len() - 9);
        for &tok in &cols[9..] {
            let parts: Vec<&str> = tok.split(':').collect();
            samples.push(NullableSample {
                gt: parts[gt_i].to_owned(),
                ds: ds_i.and_then(|i| parts.get(i).map(|s| (*s).to_owned())),
                ap1: ap1_i.and_then(|i| parts.get(i).map(|s| (*s).to_owned())),
                ap2: ap2_i.and_then(|i| parts.get(i).map(|s| (*s).to_owned())),
                gp: gp_i.and_then(|i| parts.get(i).map(|s| (*s).to_owned())),
            });
        }
        sites.push(NullableSite {
            chrom,
            pos,
            id,
            af,
            dr2,
            samples,
        });
    }
    (raw_body, sites)
}

fn parse_bcf_nullable(path: &Path) -> Vec<NullableSite> {
    let f = fs::File::open(path).expect("open bcf");
    let gz = beaglers::io::bgzip::MultiGzReader::new(f);
    let mut reader = bcf::io::Reader::from(gz);
    let header = reader.read_header().expect("read bcf header");
    let mut rec = bcf::Record::default();
    let mut sites = Vec::new();
    while reader.read_record(&mut rec).expect("read bcf record") > 0 {
        let chrom = rec
            .reference_sequence_name(header.string_maps())
            .expect("contig")
            .to_owned();
        let pos = usize::from(rec.variant_start().expect("pos").unwrap()) as u32;
        let id = rec.ids().iter().next().unwrap_or(".").to_owned();
        let info = rec.info();
        let af = info.get(&header, "AF").and_then(|r| match r.ok()? {
            Some(InfoValue::Float(v)) => Some(v as f64),
            Some(InfoValue::Array(
                noodles_vcf::variant::record::info::field::value::Array::Float(a),
            )) => a.iter().next().and_then(|x| x.ok().flatten()).map(|v| v as f64),
            _ => None,
        });
        let dr2 = info.get(&header, "DR2").and_then(|r| match r.ok()? {
            Some(InfoValue::Float(v)) => Some(v as f64),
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
            let mut any_phased = false;
            for entry in gt.iter() {
                let (pos_opt, ph) = entry.expect("allele");
                if ph == noodles_vcf::variant::record::samples::series::value::genotype::Phasing::Phased
                {
                    any_phased = true;
                }
                al.push(pos_opt.map(|p| p.to_string()).unwrap_or_else(|| ".".into()));
            }
            let sep = if any_phased { "|" } else { "/" };
            gts.push(al.join(sep));
        }
        let read_str_vec = |key: &str| -> Option<Vec<Option<String>>> {
            let ser = smp.select(&header, key)?.ok()?;
            let mut out = Vec::with_capacity(n_s);
            for v in ser.iter(&header) {
                let s = match v.ok()? {
                    Some(SampleValue::Float(x)) if x.is_finite() => Some(format!("{x:.4}")),
                    Some(SampleValue::Array(SampleArray::Float(a))) => {
                        let vals: Vec<Option<f32>> = a.iter().map(|x| x.ok().flatten()).collect();
                        if vals.iter().all(|x| x.is_none()) {
                            Some(".".to_owned())
                        } else {
                            let parts: Vec<String> = vals
                                .into_iter()
                                .map(|x| {
                                    x.filter(|v| v.is_finite())
                                        .map(|v| format!("{v:.4}"))
                                        .unwrap_or_else(|| ".".to_owned())
                                })
                                .collect();
                            Some(parts.join(","))
                        }
                    }
                    _ => Some(".".to_owned()),
                };
                out.push(s);
            }
            Some(out)
        };
        let ds_col = read_str_vec("DS");
        let ap1_col = read_str_vec("AP1");
        let ap2_col = read_str_vec("AP2");
        let gp_col = read_str_vec("GP");
        let samples = (0..n_s)
            .map(|i| NullableSample {
                gt: gts[i].clone(),
                ds: ds_col.as_ref().and_then(|c| c[i].clone()),
                ap1: ap1_col.as_ref().and_then(|c| c[i].clone()),
                ap2: ap2_col.as_ref().and_then(|c| c[i].clone()),
                gp: gp_col.as_ref().and_then(|c| c[i].clone()),
            })
            .collect();
        sites.push(NullableSite {
            chrom,
            pos,
            id,
            af,
            dr2,
            samples,
        });
    }
    sites
}

fn parse_bed_codes(bed_path: &Path, n_vars: usize, n_samples: usize) -> Vec<Vec<u8>> {
    let bytes = fs::read(bed_path).expect("read bed");
    assert_eq!(&bytes[0..3], &[0x6c, 0x1b, 0x01]);
    let stride = n_samples.div_ceil(4);
    assert_eq!(bytes.len(), 3 + n_vars * stride);
    (0..n_vars)
        .map(|v| {
            let row = &bytes[3 + v * stride..3 + (v + 1) * stride];
            (0..n_samples)
                .map(|s| (row[s >> 2] >> ((s & 3) << 1)) & 0b11)
                .collect()
        })
        .collect()
}

fn parse_pgen_codes_and_dosages(
    pgen_path: &Path,
    n_vars: usize,
    n_samples: usize,
) -> (Vec<Vec<u8>>, Option<Vec<Vec<u16>>>) {
    let bytes = fs::read(pgen_path).expect("read pgen");
    assert_eq!(&bytes[0..2], &[0x6c, 0x1b]);
    let mode = bytes[2];
    let got_vars = u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as usize;
    let got_samp = u32::from_le_bytes(bytes[7..11].try_into().unwrap()) as usize;
    assert_eq!(got_vars, n_vars);
    assert_eq!(got_samp, n_samples);
    let gt_stride = n_samples.div_ceil(4);
    if mode == 0x02 {
        assert_eq!(bytes[11], 0x00);
        assert_eq!(bytes.len(), 12 + n_vars * gt_stride);
        let gts = (0..n_vars)
            .map(|v| {
                let row = &bytes[12 + v * gt_stride..12 + (v + 1) * gt_stride];
                (0..n_samples)
                    .map(|s| (row[s >> 2] >> ((s & 3) << 1)) & 0b11)
                    .collect()
            })
            .collect();
        return (gts, None);
    }
    assert_eq!(mode, 0x10);
    assert_eq!(bytes[11], 0x07);
    let n_blocks = n_vars.div_ceil(65536);
    assert_eq!(n_blocks, 1);
    let vrtypes = &bytes[20..20 + n_vars];
    let lens_start = 20 + n_vars;
    let mut off = 20 + 5 * n_vars;
    let mut gts = Vec::with_capacity(n_vars);
    let mut dss = Vec::with_capacity(n_vars);
    let decode_varint_u32 = |slice: &[u8], pos: &mut usize| -> u32 {
        let mut out = 0u32;
        let mut shift = 0u32;
        loop {
            let b = slice[*pos];
            *pos += 1;
            out |= u32::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return out;
            }
            shift += 7;
            assert!(shift < 35, "varint overflow in PGEN");
        }
    };
    let id_bytes = if n_samples <= 256 {
        1usize
    } else if n_samples <= 65536 {
        2
    } else if n_samples <= (1 << 24) {
        3
    } else {
        4
    };
    let decode_difflist = |slice: &[u8], pos: &mut usize, with_vals: bool| -> (Vec<u32>, Vec<u8>) {
        let l = decode_varint_u32(slice, pos) as usize;
        if l == 0 {
            return (Vec::new(), Vec::new());
        }
        let g_ct = l.div_ceil(64);
        let mut group_starts = Vec::with_capacity(g_ct);
        for _ in 0..g_ct {
            let mut buf = [0u8; 4];
            buf[..id_bytes].copy_from_slice(&slice[*pos..*pos + id_bytes]);
            *pos += id_bytes;
            group_starts.push(u32::from_le_bytes(buf));
        }
        *pos += g_ct.saturating_sub(1);
        let mut vals = Vec::with_capacity(if with_vals { l } else { 0 });
        if with_vals {
            let val_bytes = l.div_ceil(4);
            let packed = &slice[*pos..*pos + val_bytes];
            *pos += val_bytes;
            for i in 0..l {
                vals.push((packed[i >> 2] >> ((i & 3) << 1)) & 0b11);
            }
        }
        let mut ids = Vec::with_capacity(l);
        for (g, &start_id) in group_starts.iter().enumerate() {
            let count_in_g = if g + 1 < g_ct { 64 } else { l - g * 64 };
            let mut cur_id = start_id;
            ids.push(cur_id);
            for _ in 1..count_in_g {
                cur_id += decode_varint_u32(slice, pos);
                ids.push(cur_id);
            }
        }
        (ids, vals)
    };
    let default_ds = |row_gt: &[u8]| -> Vec<u16> {
        row_gt
            .iter()
            .map(|&c| match c {
                0 => 0u16,
                1 => 16384u16,
                2 => 32768u16,
                _ => 0xFFFFu16,
            })
            .collect()
    };

    for v in 0..n_vars {
        let vr = vrtypes[v];
        let vlen = u32::from_le_bytes(
            bytes[lens_start + v * 4..lens_start + (v + 1) * 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let rec = &bytes[off..off + vlen];
        off += vlen;
        let mut pos = 0usize;
        let row_gt: Vec<u8> = match vr & 0x07 {
            0x00 => {
                let packed = &rec[pos..pos + gt_stride];
                pos += gt_stride;
                (0..n_samples)
                    .map(|s| (packed[s >> 2] >> ((s & 3) << 1)) & 0b11)
                    .collect()
            }
            hc @ (0x04 | 0x06 | 0x07) => {
                let common = match hc {
                    0x04 => 0u8,
                    0x06 => 2u8,
                    0x07 => 3u8,
                    _ => unreachable!(),
                };
                let mut arr = vec![common; n_samples];
                let (ids, vals) = decode_difflist(rec, &mut pos, true);
                for (id, val) in ids.into_iter().zip(vals) {
                    arr[id as usize] = val;
                }
                arr
            }
            0x05 => vec![0u8; n_samples],
            other => panic!("unexpected hardcall vrtype {other:#x}"),
        };
        let ds_part = &rec[pos..];
        let row_ds = match vr & 0x60 {
            0x00 => default_ds(&row_gt),
            0x20 => {
                let mut cur = 0usize;
                let (ids, _) = decode_difflist(ds_part, &mut cur, false);
                let mut vals = default_ds(&row_gt);
                for id in ids {
                    vals[id as usize] = u16::from_le_bytes([ds_part[cur], ds_part[cur + 1]]);
                    cur += 2;
                }
                vals
            }
            0x40 => (0..n_samples)
                .map(|s| u16::from_le_bytes(ds_part[s * 2..s * 2 + 2].try_into().unwrap()))
                .collect(),
            0x60 => {
                let bm_bytes = n_samples.div_ceil(8);
                let bm = &ds_part[..bm_bytes];
                let mut cur = bm_bytes;
                (0..n_samples)
                    .map(|s| {
                        if (bm[s >> 3] & (1u8 << (s & 7))) != 0 {
                            let val = u16::from_le_bytes(ds_part[cur..cur + 2].try_into().unwrap());
                            cur += 2;
                            val
                        } else {
                            match row_gt[s] {
                                0 => 0u16,
                                1 => 16384u16,
                                2 => 32768u16,
                                _ => 0xFFFFu16,
                            }
                        }
                    })
                    .collect()
            }
            other => panic!("unexpected dosage vrtype {other:#x}"),
        };
        gts.push(row_gt);
        dss.push(row_ds);
    }
    (gts, Some(dss))
}

#[test]
fn msy_female_masking_zero_recomb_and_flat_genmap_across_formats() {
    let tmp = TempDir::new().unwrap();
    let n_markers = 20usize;
    let n_haplogroups = 12usize; // > --imp-states 4

    // Distinct clonal Y haplogroups H0..H11 across 20 markers.
    let hap_allele = |h: usize, m: usize| -> u8 {
        match m {
            0 => u8::from(h & 1 != 0),
            1 => u8::from(h & 2 != 0),
            2 => u8::from(h & 4 != 0),
            3 => u8::from(h & 8 != 0),
            _ => u8::from(
                (h.wrapping_mul(7) + m.wrapping_mul(5)).is_multiple_of(3)
                    ^ (h % 2 == 1 && m.is_multiple_of(4)),
            ),
        }
    };
    // Target males match H0, H5, H11; females F1, F2 come first so --sample-chunk 2 makes chunk 0 all-female.
    let targ_h = [0usize, 5usize, 11usize];
    // Typed = even markers (0,2,...,18) plus 1, 3 so every haplogroup is uniquely identified at typed markers.
    let is_typed = |m: usize| m.is_multiple_of(2) || m == 1 || m == 3;

    // Reference VCF: 2 females (./.) + 12 unphased homozygous males (0/0 or 1/1).
    let ref_vcf = tmp.path().join("msy_ref.vcf");
    let mut r_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrY,length=1000000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF1\tRF2",
    );
    for h in 0..n_haplogroups {
        r_out.push_str(&format!("\tRM{h}"));
    }
    r_out.push('\n');
    for m in 0..n_markers {
        let pos = (m + 1) * 10_000;
        r_out.push_str(&format!("chrY\t{pos}\ty_{m}\tA\tG\t.\tPASS\t.\tGT\t./.\t./."));
        for h in 0..n_haplogroups {
            let a = hap_allele(h, m);
            r_out.push_str(&format!("\t{a}/{a}"));
        }
        r_out.push('\n');
    }
    fs::write(&ref_vcf, r_out).unwrap();

    // Target GT VCF: [F1, F2, M1, M2, M3].
    let gt_vcf = tmp.path().join("msy_gt.vcf");
    let mut g_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrY,length=1000000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\tM3\n",
    );
    for m in 0..n_markers {
        if !is_typed(m) {
            continue;
        }
        let pos = (m + 1) * 10_000;
        // Include a decoy call (0/0 and 0/1) on females to verify they are masked to 0n.
        g_out.push_str(&format!("chrY\t{pos}\ty_{m}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1"));
        for &h in &targ_h {
            let a = hap_allele(h, m);
            g_out.push_str(&format!("\t{a}/{a}"));
        }
        g_out.push('\n');
    }
    fs::write(&gt_vcf, g_out).unwrap();

    // Target GL VCF: [F1, F2, M1, M2, M3].
    let gl_vcf = tmp.path().join("msy_gl.vcf");
    let mut l_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrY,length=1000000>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tF2\tM1\tM2\tM3\n",
    );
    for m in 0..n_markers {
        if !is_typed(m) {
            continue;
        }
        let pos = (m + 1) * 10_000;
        l_out.push_str(&format!(
            "chrY\t{pos}\ty_{m}\tA\tG\t.\tPASS\t.\tPL\t0,0,0\t90,0,90"
        ));
        for &h in &targ_h {
            let pl = if hap_allele(h, m) == 0 {
                "0,90,180"
            } else {
                "180,90,0"
            };
            l_out.push_str(&format!("\t{pl}"));
        }
        l_out.push('\n');
    }
    fs::write(&gl_vcf, l_out).unwrap();

    let sex_map = tmp.path().join("targ.sex");
    fs::write(&sex_map, "IID\tSEX\nF1\t2\nF2\t2\nM1\t1\nM2\t1\nM3\t1\n").unwrap();
    let ref_sex_map = tmp.path().join("ref.sex");
    let mut rs = String::from("IID\tSEX\nRF1\t2\nRF2\t2\n");
    for h in 0..n_haplogroups {
        rs.push_str(&format!("RM{h}\t1\n"));
    }
    fs::write(&ref_sex_map, rs).unwrap();

    // Flat 0.0 cM PLINK genetic map.
    let flat_map = tmp.path().join("flat.map");
    fs::write(
        &flat_map,
        "chrY\tm0\t0.0\t10000\nchrY\tm1\t0.0\t200000\n",
    )
    .unwrap();

    let check_vcf_or_bcf = |sites: &[NullableSite], raw_opt: Option<&str>, label: &str| {
        assert_eq!(sites.len(), n_markers, "{label}: marker count");
        if let Some(raw) = raw_opt {
            assert!(!raw.contains("nan") && !raw.contains("NaN"), "{label}: contains NaN:\n{raw}");
            assert!(!raw.contains("./.:0"), "{label}: contains ./.:0:\n{raw}");
        }
        for (m, site) in sites.iter().enumerate() {
            if let Some(dr2) = site.dr2 {
                assert!(dr2.is_finite(), "{label} m={m}: non-finite DR2={dr2}");
            }
            // Exact female masking on F1, F2.
            for (fs_idx, s) in site.samples.iter().enumerate().take(2) {
                assert_eq!(s.gt, "./.", "{label} m={m} F{fs_idx}: expected ./., got {}", s.gt);
                if let Some(ref ds) = s.ds {
                    assert_eq!(ds, ".", "{label} m={m} F{fs_idx}: expected DS='.', got {ds}");
                }
                if let Some(ref ap1) = s.ap1 {
                    assert_eq!(ap1, ".", "{label} m={m} F{fs_idx}: expected AP1='.', got {ap1}");
                }
                if let Some(ref ap2) = s.ap2 {
                    assert_eq!(ap2, ".", "{label} m={m} F{fs_idx}: expected AP2='.', got {ap2}");
                }
                if let Some(ref gp) = s.gp {
                    assert!(
                        gp == "." || gp == ".,.,.",
                        "{label} m={m} F{fs_idx}: expected missing GP, got {gp}"
                    );
                }
            }
            // Exact clonal Y haplogroup on M1..M3 with zero mosaic switching.
            let mut alt_males = 0usize;
            for (mi, &h) in targ_h.iter().enumerate() {
                let exp_a = hap_allele(h, m);
                alt_males += exp_a as usize;
                let exp_gt = if exp_a == 0 { "0|0" } else { "1|1" };
                let s = &site.samples[2 + mi];
                assert_eq!(
                    s.gt, exp_gt,
                    "{label} m={m} M{mi} (H{h}): expected {exp_gt}, got {}",
                    s.gt
                );
            }
            // AF denominator must be 3 (1n across the 3 males).
            if let Some(af) = site.af {
                let exp_af = alt_males as f64 / 3.0;
                assert!(
                    (af - exp_af).abs() < 0.02,
                    "{label} m={m}: AF={af} != {exp_af:.4}"
                );
            }
        }
    };

    let both_sex_maps = format!("{},{}", sex_map.display(), ref_sex_map.display());

    // Run GT+ref for both pbwt and step, both unchunked (0) and chunked (2, all-female chunk 0).
    for ibs in ["pbwt", "step"] {
        for chunk in ["0", "2"] {
            let out_vcf = tmp.path().join(format!("gt_{ibs}_c{chunk}.vcf.gz"));
            let res = run_beaglers(&[
                "--gt", gt_vcf.to_str().unwrap(),
                "--ref", ref_vcf.to_str().unwrap(),
                "--map", flat_map.to_str().unwrap(),
                "--haploid-contigs", "chrY",
                "--sex-map", &both_sex_maps,
                "--imp-states", "4",
                "--imp-ibs", ibs,
                "--sample-chunk", chunk,
                "--gp", "--ap",
                "--threads", "2",
                "--seed", "101",
                "--out", out_vcf.to_str().unwrap(),
            ]);
            assert!(
                res.status.success(),
                "gt {ibs} c{chunk} failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
            let (raw, sites) = parse_vcf_nullable(&out_vcf);
            check_vcf_or_bcf(&sites, Some(&raw), &format!("gt_{ibs}_c{chunk}_vcf"));
        }
    }

    // BCF output (chunked 2) + BED + PGEN + PGEN-dosages.
    let out_bcf = tmp.path().join("gt_pbwt_c2.bcf");
    let res_bcf = run_beaglers(&[
        "--gt", gt_vcf.to_str().unwrap(),
        "--ref", ref_vcf.to_str().unwrap(),
        "--map", flat_map.to_str().unwrap(),
        "--haploid-contigs", "chrY",
        "--sex-map", &both_sex_maps,
        "--imp-states", "4",
        "--sample-chunk", "2",
        "--gp", "--ap",
        "--threads", "2",
        "--seed", "101",
        "--out", out_bcf.to_str().unwrap(),
    ]);
    assert!(
        res_bcf.status.success(),
        "bcf failed: {}",
        String::from_utf8_lossy(&res_bcf.stderr)
    );
    let bcf_sites = parse_bcf_nullable(&out_bcf);
    check_vcf_or_bcf(&bcf_sites, None, "gt_pbwt_c2_bcf");

    for chunk in ["0", "2"] {
        let out_bed = tmp.path().join(format!("gt_c{chunk}"));
        let res_bed = run_beaglers(&[
            "--gt", gt_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", flat_map.to_str().unwrap(),
            "--haploid-contigs", "chrY",
            "--sex-map", &both_sex_maps,
            "--imp-states", "4",
            "--sample-chunk", chunk,
            "--out-format", "bed",
            "--threads", "2",
            "--seed", "101",
            "--out", out_bed.to_str().unwrap(),
        ]);
        assert!(res_bed.status.success(), "bed c{chunk} failed: {}", String::from_utf8_lossy(&res_bed.stderr));
        let bed_codes = parse_bed_codes(&out_bed.with_extension("bed"), n_markers, 5);
        for (m, row) in bed_codes.iter().enumerate() {
            assert_eq!(row[0], 0b01, "bed c{chunk} m={m} F1 not missing");
            assert_eq!(row[1], 0b01, "bed c{chunk} m={m} F2 not missing");
            for (mi, &h) in targ_h.iter().enumerate() {
                let exp = if hap_allele(h, m) == 0 { 0b11 } else { 0b00 };
                assert_eq!(row[2 + mi], exp, "bed c{chunk} m={m} M{mi}");
            }
        }

        let out_pgen = tmp.path().join(format!("gt_hc_c{chunk}.pgen"));
        let res_pgen = run_beaglers(&[
            "--gt", gt_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", flat_map.to_str().unwrap(),
            "--haploid-contigs", "chrY",
            "--sex-map", &both_sex_maps,
            "--imp-states", "4",
            "--sample-chunk", chunk,
            "--threads", "2",
            "--seed", "101",
            "--out", out_pgen.to_str().unwrap(),
        ]);
        assert!(res_pgen.status.success(), "pgen c{chunk} failed: {}", String::from_utf8_lossy(&res_pgen.stderr));
        let (pg_gt, _) = parse_pgen_codes_and_dosages(&out_pgen, n_markers, 5);
        for (m, row) in pg_gt.iter().enumerate() {
            assert_eq!(row[0], 0b11, "pgen c{chunk} m={m} F1 not missing");
            assert_eq!(row[1], 0b11, "pgen c{chunk} m={m} F2 not missing");
        }

        let out_pds = tmp.path().join(format!("gt_ds_c{chunk}.pgen"));
        let res_pds = run_beaglers(&[
            "--gt", gt_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", flat_map.to_str().unwrap(),
            "--haploid-contigs", "chrY",
            "--sex-map", &both_sex_maps,
            "--imp-states", "4",
            "--sample-chunk", chunk,
            "--pgen-dosages",
            "--threads", "2",
            "--seed", "101",
            "--out", out_pds.to_str().unwrap(),
        ]);
        assert!(res_pds.status.success(), "pgen-ds c{chunk} failed: {}", String::from_utf8_lossy(&res_pds.stderr));
        let (ds_gt, ds_vals) = parse_pgen_codes_and_dosages(&out_pds, n_markers, 5);
        let ds_vals = ds_vals.expect("mode 0x10 dosages");
        for m in 0..n_markers {
            assert_eq!(ds_gt[m][0], 0b11);
            assert_eq!(ds_gt[m][1], 0b11);
            assert_eq!(ds_vals[m][0], 0xFFFF, "pgen-ds c{chunk} m={m} F1 dosage not 0xFFFF");
            assert_eq!(ds_vals[m][1], 0xFFFF, "pgen-ds c{chunk} m={m} F2 dosage not 0xFFFF");
        }
    }

    // GL + ref (--gl-ref-dag) chunk 0 and chunk 2.
    for chunk in ["0", "2"] {
        let out_gl = tmp.path().join(format!("gl_c{chunk}.vcf.gz"));
        let res_gl = run_beaglers(&[
            "--gl", gl_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", flat_map.to_str().unwrap(),
            "--haploid-contigs", "chrY",
            "--sex-map", &both_sex_maps,
            "--gl-ref-dag",
            "--imp-states", "4",
            "--sample-chunk", chunk,
            "--gp", "--ap",
            "--threads", "2",
            "--seed", "101",
            "--out", out_gl.to_str().unwrap(),
        ]);
        assert!(
            res_gl.status.success(),
            "gl c{chunk} failed: {}",
            String::from_utf8_lossy(&res_gl.stderr)
        );
        let (raw, sites) = parse_vcf_nullable(&out_gl);
        check_vcf_or_bcf(&sites, Some(&raw), &format!("gl_c{chunk}_vcf"));
    }

    // Phasing-only (--gt without --ref) with flat 0 cM map and all-female chunk 0.
    let out_ph = tmp.path().join("phase_only_c2.vcf.gz");
    let res_ph = run_beaglers(&[
        "--gt", gt_vcf.to_str().unwrap(),
        "--map", flat_map.to_str().unwrap(),
        "--haploid-contigs", "chrY",
        "--sex-map", sex_map.to_str().unwrap(),
        "--sample-chunk", "2",
        "--threads", "2",
        "--seed", "101",
        "--out", out_ph.to_str().unwrap(),
    ]);
    assert!(
        res_ph.status.success(),
        "phase-only failed: {}",
        String::from_utf8_lossy(&res_ph.stderr)
    );
    let (raw_ph, ph_sites) = parse_vcf_nullable(&out_ph);
    assert!(!raw_ph.contains("nan") && !raw_ph.contains("NaN"));
    assert_eq!(ph_sites.len(), (0..n_markers).filter(|&m| is_typed(m)).count());
    for site in &ph_sites {
        assert_eq!(site.samples[0].gt, "./.");
        assert_eq!(site.samples[1].gt, "./.");
        for samp in site.samples.iter().take(5).skip(2) {
            assert!(samp.gt == "0|0" || samp.gt == "1|1");
        }
    }
}

#[test]
fn ref_panel_male_1n_deduplication_eliminates_2x_prior_bias() {
    let tmp = TempDir::new().unwrap();
    // 2 diploid XX females (4 bio haps carrying allele 0 at untyped center) +
    // 4 hemizygous XY males (4 bio haps carrying allele 1 at untyped center, encoded 1|1).
    // All 8 bio haps share identical anchor background B (all 0) at typed markers.
    let typed_pos = [10_000u32, 20_000, 30_000, 50_000, 60_000, 70_000];
    let untyped_pos = 40_000u32;
    let all_pos: Vec<(u32, bool)> = vec![
        (10_000, true),
        (20_000, true),
        (30_000, true),
        (untyped_pos, false),
        (50_000, true),
        (60_000, true),
        (70_000, true),
    ];

    let ref_vcf = tmp.path().join("x_ref.vcf");
    let mut r_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=200000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF1\tRF2\tRM1\tRM2\tRM3\tRM4\n",
    );
    for (pos, is_typed) in &all_pos {
        let gts = if *is_typed {
            "0|0\t0|0\t0|0\t0|0\t0|0\t0|0"
        } else {
            "0|0\t0|0\t1|1\t1|1\t1|1\t1|1"
        };
        r_out.push_str(&format!("chrX\t{pos}\tx_{pos}\tA\tG\t.\tPASS\t.\tGT\t{gts}\n"));
    }
    fs::write(&ref_vcf, r_out).unwrap();

    let gt_vcf = tmp.path().join("x_targ.vcf");
    let mut g_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=200000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTM0\tTM1\n",
    );
    for &pos in &typed_pos {
        g_out.push_str(&format!("chrX\t{pos}\tx_{pos}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/0\n"));
    }
    fs::write(&gt_vcf, g_out).unwrap();

    let targ_sex = tmp.path().join("targ.sex");
    fs::write(&targ_sex, "IID\tSEX\nTM0\t1\nTM1\t1\n").unwrap();
    let ref_sex = tmp.path().join("ref.sex");
    fs::write(
        &ref_sex,
        "IID\tSEX\nRF1\t2\nRF2\t2\nRM1\t1\nRM2\t1\nRM3\t1\nRM4\t1\n",
    )
    .unwrap();
    let shared_sex = tmp.path().join("shared.sex");
    fs::write(
        &shared_sex,
        "IID\tSEX\nRF1\t2\nRF2\t2\nRM1\t1\nRM2\t1\nRM3\t1\nRM4\t1\nTM0\t1\nTM1\t1\n",
    )
    .unwrap();

    let split_sex = format!("{},{}", targ_sex.display(), ref_sex.display());
    for (label, sex_arg) in [
        ("split", split_sex.as_str()),
        ("shared", shared_sex.to_str().unwrap()),
    ] {
        let out_vcf = tmp.path().join(format!("x_dedup_{label}.vcf.gz"));
        let res = run_beaglers(&[
            "--gt", gt_vcf.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--haploid-contigs", "chrX",
            "--sex-map", sex_arg,
            "--ap", "--gp",
            "--threads", "2",
            "--seed", "77",
            "--out", out_vcf.to_str().unwrap(),
        ]);
        assert!(
            res.status.success(),
            "x_dedup ({label}) failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let (_, sites) = parse_vcf_output(&out_vcf);
        let u = sites
            .iter()
            .find(|s| s.pos == untyped_pos)
            .expect("untyped site missing");
        let tm1 = &u.samples[1];
        let ap1 = tm1.ap1.as_ref().unwrap()[0];
        let ap2 = tm1.ap2.as_ref().unwrap()[0];
        let ds = tm1.ds.unwrap();
        let af = u.af.unwrap();
        assert!(
            (ap1 - 0.50).abs() < 0.03 && (ap2 - 0.50).abs() < 0.03,
            "sex_map={label}: expected AP1=AP2~0.50, got {ap1}/{ap2} (2x bias would be ~0.667)"
        );
        assert!(
            (ds - 1.00).abs() < 0.06,
            "sex_map={label}: expected DS~1.00, got {ds} (2x bias would be ~1.333)"
        );
        assert!(
            (af - 0.50).abs() < 0.03,
            "sex_map={label}: expected AF~0.50, got {af}"
        );
    }

    // Also verify mixed PAR1 + non-PAR X window (uncompacted RefPanel with 2 slots/ref male,
    // n_ref_haps=12 <= imp_states=250): 0.5x multiplicity eliminates the 2x male prior bias.
    let mixed_ref_vcf = tmp.path().join("x_mixed_ref.vcf");
    let mut mr = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF1\tRF2\tRM1\tRM2\tRM3\tRM4\n",
    );
    let mixed_typed = [50_000u32, 210_000, 220_000, 230_000, 250_000, 260_000, 270_000];
    let mixed_untyped = 240_000u32;
    for pos in [50_000u32, 210_000, 220_000, 230_000, mixed_untyped, 250_000, 260_000, 270_000] {
        let gts = if pos == mixed_untyped {
            "0|0\t0|0\t1|1\t1|1\t1|1\t1|1"
        } else {
            "0|0\t0|0\t0|0\t0|0\t0|0\t0|0"
        };
        mr.push_str(&format!("chrX\t{pos}\tmx_{pos}\tA\tG\t.\tPASS\t.\tGT\t{gts}\n"));
    }
    fs::write(&mixed_ref_vcf, mr).unwrap();
    let mixed_targ_vcf = tmp.path().join("x_mixed_targ.vcf");
    let mut mg = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTM0\tTM1\n",
    );
    for &pos in &mixed_typed {
        mg.push_str(&format!("chrX\t{pos}\tmx_{pos}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/0\n"));
    }
    fs::write(&mixed_targ_vcf, mg).unwrap();
    let out_mixed = tmp.path().join("x_mixed_dedup.vcf.gz");
    let res_m = run_beaglers(&[
        "--gt", mixed_targ_vcf.to_str().unwrap(),
        "--ref", mixed_ref_vcf.to_str().unwrap(),
        "--haploid-contigs", "chrX:200001-600000",
        "--sex-map", &split_sex,
        "--ap", "--gp",
        "--threads", "2",
        "--seed", "77",
        "--out", out_mixed.to_str().unwrap(),
    ]);
    assert!(
        res_m.status.success(),
        "x_mixed_dedup failed: {}",
        String::from_utf8_lossy(&res_m.stderr)
    );
    let (_, m_sites) = parse_vcf_output(&out_mixed);
    let mu = m_sites
        .iter()
        .find(|s| s.pos == mixed_untyped)
        .expect("mixed untyped site missing");
    let mtm1 = &mu.samples[1];
    let map1 = mtm1.ap1.as_ref().unwrap()[0];
    let map2 = mtm1.ap2.as_ref().unwrap()[0];
    let mds = mtm1.ds.unwrap();
    let maf = mu.af.unwrap();
    assert!(
        (map1 - 0.50).abs() < 0.03 && (map2 - 0.50).abs() < 0.03,
        "mixed PAR+non-PAR X: expected AP1=AP2~0.50, got {map1}/{map2} (2x bias would be ~0.667)"
    );
    assert!(
        (mds - 1.00).abs() < 0.06,
        "mixed PAR+non-PAR X: expected DS~1.00, got {mds} (2x bias would be ~1.333)"
    );
    assert!(
        (maf - 0.50).abs() < 0.03,
        "mixed PAR+non-PAR X: expected AF~0.50, got {maf}"
    );
}

#[test]
fn pab_hard_internal_boundary_protects_against_concat_ref_and_chimeric_male_tracks() {
    let tmp = TempDir::new().unwrap();
    // Single-file chrX spanning PAR1 (1..=200_000), non-PAR X (200_001..=3_000_000),
    // and PAR2 (3_000_001..=3_500_000). Tight 0.005 cM link across PAB1 (199_000 -> 205_000)
    // vs wide 0.50 cM link inside non-PAR X (205_000 -> 215_000).
    let markers: Vec<(u32, &str, bool)> = vec![
        // PAR1
        (100_000, "p1_t1", true),
        (150_000, "p1_u1", false),
        (190_000, "p1_t2", true),
        (199_000, "p1_t3", true),
        // non-PAR X
        (205_000, "np_near_pab", false),
        (215_000, "np_t1", true),
        (250_000, "np_t2", true),
        (300_000, "np_t3", true),
        (325_000, "np_u2", false),
        (350_000, "np_t4", true),
        // PAR2
        (3_100_000, "p2_t1", true),
        (3_200_000, "p2_t2", true),
    ];

    // Split-and-concatenated reference panel: 10 diploid females (RF0..RF9) + 10 males (RM0..RM9)
    // with NO reference --sex-map. Males carry 1000G-style 1-allele haploid 0/1 GTs in non-PAR X
    // and chimeric 1|1 (Y-PAR=1) in PAR1. PAR1 phase is inverted relative to non-PAR X at the
    // PAB1 concat seam (RF0..4: 1|1 in PAR1, 0|0 in non-PAR X; RF5..9: 0|0 in PAR1, 1|1 in non-PAR X).
    let ref_vcf = tmp.path().join("pab_concat_ref.vcf");
    let mut r_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3500000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    let n_half = 10usize;
    for i in 0..n_half {
        r_out.push_str(&format!("\tRF{i}"));
    }
    for i in 0..n_half {
        r_out.push_str(&format!("\tRM{i}"));
    }
    r_out.push('\n');
    for &(pos, id, _) in &markers {
        r_out.push_str(&format!("chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT"));
        let is_par1 = pos <= 200_000;
        let is_non_par = pos > 200_000 && pos <= 3_000_000;
        for i in 0..n_half {
            let gt = if is_par1 {
                if i < n_half / 2 { "1|1" } else { "0|0" }
            } else if i < n_half / 2 {
                "0|0"
            } else {
                "1|1"
            };
            r_out.push_str(&format!("\t{gt}"));
        }
        for i in 0..n_half {
            let gt = if is_par1 {
                "1|1" // chimeric Y-PAR=1 in slot 2*m+1
            } else if is_non_par {
                if i < n_half / 2 { "0" } else { "1" } // 1-allele haploid GT
            } else if i < n_half / 2 {
                "0|0"
            } else {
                "1|1"
            };
            r_out.push_str(&format!("\t{gt}"));
        }
        r_out.push('\n');
    }
    fs::write(&ref_vcf, r_out).unwrap();

    let gt_to_pl = |gt: &str| match gt {
        "0/0" => "0,90,180",
        "0/1" => "90,0,90",
        "1/1" => "180,90,0",
        _ => "0,0,0",
    };

    // Targets:
    // - F_targ (female): 1/1 in PAR1, 0/0 in non-PAR X & PAR2 (concat seam must not flip np_near_pab).
    // - M_het_par (male): 0/1 in PAR1, 0/0 in non-PAR X & PAR2 (must preserve PAR1 het and block Y-PAR leakage).
    // - M_alt_np (male): 1/1 in PAR1, 1/1 in non-PAR X & PAR2.
    let gt_vcf = tmp.path().join("pab_targ.vcf");
    let gl_vcf = tmp.path().join("pab_targ_gl.vcf");
    let mut g_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3500000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF_targ\tM_het_par\tM_alt_np\n",
    );
    let mut l_out = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3500000>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF_targ\tM_het_par\tM_alt_np\n",
    );
    for &(pos, id, typed) in &markers {
        if !typed {
            continue;
        }
        let (f_gt, mh_gt, ma_gt) = if pos <= 200_000 {
            ("1/1", "0/1", "1/1")
        } else {
            ("0/0", "0/0", "1/1")
        };
        g_out.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t{f_gt}\t{mh_gt}\t{ma_gt}\n"
        ));
        l_out.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tPL\t{}\t{}\t{}\n",
            gt_to_pl(f_gt),
            gt_to_pl(mh_gt),
            gt_to_pl(ma_gt)
        ));
    }
    fs::write(&gt_vcf, g_out).unwrap();
    fs::write(&gl_vcf, l_out).unwrap();

    let map_path = tmp.path().join("pab.map");
    fs::write(
        &map_path,
        "chrX\tm0\t0.000\t100000\n\
         chrX\tm1\t0.002\t150000\n\
         chrX\tm2\t0.004\t190000\n\
         chrX\tm3\t0.005\t199000\n\
         chrX\tm4\t0.010\t205000\n\
         chrX\tm5\t0.510\t215000\n\
         chrX\tm6\t0.520\t250000\n\
         chrX\tm7\t0.530\t300000\n\
         chrX\tm8\t0.535\t325000\n\
         chrX\tm9\t0.540\t350000\n\
         chrX\tm10\t1.000\t3100000\n\
         chrX\tm11\t1.010\t3200000\n",
    )
    .unwrap();

    let sex_map = tmp.path().join("pab.sex");
    fs::write(
        &sex_map,
        "IID\tSEX\nF_targ\t2\nM_het_par\t1\nM_alt_np\t1\n",
    )
    .unwrap();

    // 1. Full PAR1 + non-PAR X + PAR2 run without ref.sex across both --gt and --gl.
    for (label, in_flag, in_path, extra) in [
        ("gt", "--gt", &gt_vcf, &[][..]),
        ("gl", "--gl", &gl_vcf, &["--gl-ref-dag"][..]),
    ] {
        let out_vcf = tmp.path().join(format!("pab_{label}_out.vcf.gz"));
        let mut args = vec![
            in_flag, in_path.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", map_path.to_str().unwrap(),
            "--haploid-contigs", "chrX:200001-3000000",
            "--sex-map", sex_map.to_str().unwrap(),
            "--gp", "--ap",
            "--threads", "2",
            "--seed", "42",
            "--out", out_vcf.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = run_beaglers(&args);
        assert!(
            res.status.success(),
            "pab concat {label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let (_, sites) = parse_vcf_output(&out_vcf);
        assert_eq!(sites.len(), markers.len(), "{label}: missing emitted sites");

        let p1_u = sites.iter().find(|s| s.pos == 150_000).expect("p1_u1 missing");
        assert!(
            p1_u.samples[0].ds.unwrap() > 1.85,
            "{label}: F_targ PAR1 p1_u1 corrupted: DS={:?}",
            p1_u.samples[0].ds
        );
        for s in sites.iter().filter(|s| s.pos <= 200_000) {
            assert!(
                is_het_gt(&s.samples[1].gt),
                "{label}: M_het_par PAR1 pos={} expected het, got {}",
                s.pos, s.samples[1].gt
            );
        }

        for np_pos in [205_000u32, 325_000] {
            let np = sites.iter().find(|s| s.pos == np_pos).expect("non-PAR site missing");
            let f_ds = np.samples[0].ds.unwrap();
            let mh_ds = np.samples[1].ds.unwrap();
            let ma_ds = np.samples[2].ds.unwrap();
            assert!(
                f_ds < 0.15 && np.samples[0].gt == "0|0",
                "{label}: F_targ non-PAR pos={np_pos} corrupted across concat seam: DS={f_ds}, GT={}",
                np.samples[0].gt
            );
            assert!(
                mh_ds < 0.15 && np.samples[1].gt == "0|0",
                "{label}: M_het_par non-PAR pos={np_pos} leaked Y-PAR/concat seam: DS={mh_ds}, GT={}",
                np.samples[1].gt
            );
            assert!(
                ma_ds > 1.85 && np.samples[2].gt == "1|1",
                "{label}: M_alt_np non-PAR pos={np_pos} expected 1|1: DS={ma_ds}, GT={}",
                np.samples[2].gt
            );
        }
        for s in sites.iter().filter(|s| s.pos > 200_000 && s.pos <= 3_000_000) {
            assert!(!is_het_gt(&s.samples[1].gt), "{label}: M_het_par non-PAR het at {}", s.pos);
            assert!(!is_het_gt(&s.samples[2].gt), "{label}: M_alt_np non-PAR het at {}", s.pos);
        }
    }

    // 2. Single-marker PAR1 + 0-typed-target-marker trailing PAR2 sub-case.
    let sparse_gt = tmp.path().join("pab_sparse_gt.vcf");
    let sparse_gl = tmp.path().join("pab_sparse_gl.vcf");
    let mut sg = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3500000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF_targ\tM_het_par\tM_alt_np\n",
    );
    let mut sl = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3500000>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF_targ\tM_het_par\tM_alt_np\n",
    );
    for &(pos, id, typed) in &markers {
        if !typed || (pos > 100_000 && pos <= 200_000) || pos > 3_000_000 {
            continue;
        }
        let (f_gt, mh_gt, ma_gt) = if pos <= 200_000 {
            ("1/1", "0/1", "1/1")
        } else {
            ("0/0", "0/0", "1/1")
        };
        sg.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t{f_gt}\t{mh_gt}\t{ma_gt}\n"
        ));
        sl.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tPL\t{}\t{}\t{}\n",
            gt_to_pl(f_gt),
            gt_to_pl(mh_gt),
            gt_to_pl(ma_gt)
        ));
    }
    fs::write(&sparse_gt, sg).unwrap();
    fs::write(&sparse_gl, sl).unwrap();

    for (label, in_flag, in_path, extra) in [
        ("gt", "--gt", &sparse_gt, &[][..]),
        ("gl", "--gl", &sparse_gl, &["--gl-ref-dag"][..]),
    ] {
        let out_sp = tmp.path().join(format!("pab_sparse_{label}.vcf.gz"));
        let mut args = vec![
            in_flag, in_path.to_str().unwrap(),
            "--ref", ref_vcf.to_str().unwrap(),
            "--map", map_path.to_str().unwrap(),
            "--haploid-contigs", "chrX:200001-3000000",
            "--sex-map", sex_map.to_str().unwrap(),
            "--gp", "--ap",
            "--threads", "2",
            "--seed", "42",
            "--out", out_sp.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = run_beaglers(&args);
        assert!(
            res.status.success(),
            "pab sparse {label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let (raw, sites) = parse_vcf_nullable(&out_sp);
        assert!(!raw.contains("nan") && !raw.contains("NaN"), "{label}: NaN in output:\n{raw}");
        assert!(
            sites.iter().all(|s| s.pos <= 3_000_000),
            "{label}: unanchored trailing PAR2 should be skipped"
        );
        assert_eq!(sites.len(), 10, "{label}: expected 4 PAR1 + 6 non-PAR X markers");
        for s in &sites {
            for (si, samp) in s.samples.iter().enumerate() {
                let gp_str = samp.gp.as_deref().expect("missing GP");
                let vals: Vec<f64> = gp_str
                    .split(',')
                    .map(|v| v.parse::<f64>().expect("non-numeric GP"))
                    .collect();
                let sum: f64 = vals.iter().sum();
                assert!(
                    vals.len() == 3 && vals.iter().all(|v| v.is_finite()) && (sum - 1.0).abs() < 0.05,
                    "{label}: invalid GP={gp_str} (sum={sum}) at pos={} sample={si}",
                    s.pos
                );
            }
        }
    }

    // 3. 1-allele haploid GT auto-deduplication on non-PAR X without ref.sex:
    //    2 diploid RF (0|0 = 4 bio copies) vs 4 haploid-encoded RM (1 = 4 bio copies) at np_prior50
    //    on identical flanking background, with a diploid PAR1 site mixing 0|1 and 0/1 encodings.
    let dedup_ref = tmp.path().join("haploid_gt_dedup_ref.vcf");
    let mut dr = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRF1\tRM0\tRM1\tRM2\tRM3\n\
         chrX\t100000\tp1\tA\tG\t.\tPASS\t.\tGT\t0|1\t0|0\t0|1\t1|0\t0|0\t1|1\n",
    );
    for pos in [210_000u32, 230_000, 250_000, 275_000, 300_000, 320_000, 340_000] {
        let gts = if pos == 275_000 {
            "0|0\t0|0\t1\t1\t1\t1"
        } else {
            "0|0\t0|0\t0\t0\t0\t0"
        };
        dr.push_str(&format!("chrX\t{pos}\td_{pos}\tA\tG\t.\tPASS\t.\tGT\t{gts}\n"));
    }
    fs::write(&dedup_ref, dr).unwrap();
    let dedup_targ = tmp.path().join("haploid_gt_dedup_targ.vcf");
    let mut dt = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTM0\tTM1\n\
         chrX\t100000\tp1\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1\n",
    );
    for pos in [210_000u32, 230_000, 250_000, 300_000, 320_000, 340_000] {
        dt.push_str(&format!("chrX\t{pos}\td_{pos}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/0\n"));
    }
    fs::write(&dedup_targ, dt).unwrap();
    let dedup_sex = tmp.path().join("haploid_gt_dedup.sex");
    fs::write(&dedup_sex, "IID\tSEX\nTM0\t1\nTM1\t1\n").unwrap();
    let out_dedup = tmp.path().join("haploid_gt_dedup_out.vcf.gz");
    let res_dedup = run_beaglers(&[
        "--gt", dedup_targ.to_str().unwrap(),
        "--ref", dedup_ref.to_str().unwrap(),
        "--haploid-contigs", "chrX:200001-600000",
        "--sex-map", dedup_sex.to_str().unwrap(),
        "--ap", "--gp",
        "--threads", "2",
        "--seed", "77",
        "--out", out_dedup.to_str().unwrap(),
    ]);
    assert!(
        res_dedup.status.success(),
        "haploid GT auto-dedup failed: {}",
        String::from_utf8_lossy(&res_dedup.stderr)
    );
    let (_, d_sites) = parse_vcf_output(&out_dedup);
    let u = d_sites.iter().find(|s| s.pos == 275_000).expect("np_prior50 missing");
    let ap1 = u.samples[1].ap1.as_ref().unwrap()[0];
    let ap2 = u.samples[1].ap2.as_ref().unwrap()[0];
    let ds = u.samples[1].ds.unwrap();
    assert!(
        (ap1 - 0.50).abs() < 0.03 && (ap2 - 0.50).abs() < 0.03 && (ds - 1.00).abs() < 0.06,
        "1-allele haploid ref GT without ref.sex should deduplicate to 1n (0.50/1.00), got AP1={ap1}, AP2={ap2}, DS={ds}"
    );
}

#[test]
fn mt_both_sexes_1n_without_sex_map_and_plink_map_missing_y_mt() {
    let tmp = TempDir::new().unwrap();

    // --- Subtest A: chrM is 1n in BOTH sexes, works without --sex-map, and compacts female ref tracks ---
    let mt_ref = tmp.path().join("mt_ref.vcf");
    let mut mr = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRF1\tRM0\tRM1\tRA0\tRA1\n",
    );
    // RF0,RF1 (females) carry 0|0 at mt_u50; RM0,RM1 (males) carry 1|1 at mt_u50 on identical 0|0 flanks.
    // RA0,RA1 carry 1|1 everywhere.
    for (pos, id) in [
        (1_000u32, "mt_t1"),
        (2_000, "mt_het_f0"),
        (3_000, "mt_u50"),
        (4_000, "mt_t2"),
        (5_000, "mt_t3"),
    ] {
        let gts = if id == "mt_u50" {
            "0|0\t0|0\t1|1\t1|1\t1|1\t1|1"
        } else {
            "0|0\t0|0\t0|0\t0|0\t1|1\t1|1"
        };
        mr.push_str(&format!("chrM\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t{gts}\n"));
    }
    fs::write(&mt_ref, mr).unwrap();

    let mt_gt = tmp.path().join("mt_targ_gt.vcf");
    let mt_gl = tmp.path().join("mt_targ_gl.vcf");
    let mut mg = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tM0\tM1\n",
    );
    let mut ml = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tM0\tM1\n",
    );
    for (pos, id) in [
        (1_000u32, "mt_t1"),
        (2_000, "mt_het_f0"),
        (4_000, "mt_t2"),
        (5_000, "mt_t3"),
    ] {
        let f0_gt = if id == "mt_het_f0" { "0/1" } else { "1/1" };
        let f0_pl = if id == "mt_het_f0" { "90,0,90" } else { "180,90,0" };
        mg.push_str(&format!("chrM\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t{f0_gt}\t0/0\t0/0\t0/0\n"));
        ml.push_str(&format!(
            "chrM\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tPL\t{f0_pl}\t0,90,180\t0,90,180\t0,90,180\n"
        ));
    }
    fs::write(&mt_gt, mg).unwrap();
    fs::write(&mt_gl, ml).unwrap();

    let mt_sex = tmp.path().join("mt.sex");
    fs::write(
        &mt_sex,
        "IID\tSEX\nF0\t2\nF1\t2\nM0\t1\nM1\t1\nRF0\t2\nRF1\t2\nRM0\t1\nRM1\t1\nRA0\t2\nRA1\t1\n",
    )
    .unwrap();

    for (sex_label, use_sex) in [("no_sex_map", false), ("with_sex_map", true)] {
        for (mode, in_flag, in_path, extra) in [
            ("gt", "--gt", &mt_gt, &[][..]),
            ("gl", "--gl", &mt_gl, &["--gl-ref-dag"][..]),
        ] {
            let out_mt = tmp.path().join(format!("mt_{sex_label}_{mode}.vcf.gz"));
            let mut args = vec![
                in_flag, in_path.to_str().unwrap(),
                "--ref", mt_ref.to_str().unwrap(),
                "--haploid-contigs", "chrM",
                "--gp", "--ap",
                "--threads", "2",
                "--seed", "42",
                "--out", out_mt.to_str().unwrap(),
            ];
            if use_sex {
                args.extend_from_slice(&["--sex-map", mt_sex.to_str().unwrap()]);
            }
            args.extend_from_slice(extra);
            let res = run_beaglers(&args);
            assert!(
                res.status.success(),
                "chrM {sex_label}/{mode} failed: {}",
                String::from_utf8_lossy(&res.stderr)
            );
            let (_, sites) = parse_vcf_output(&out_mt);
            assert_eq!(sites.len(), 5);
            for s in &sites {
                for (si, samp) in s.samples.iter().enumerate() {
                    assert!(
                        !is_het_gt(&samp.gt),
                        "chrM {sex_label}/{mode} pos={} sample={si} het GT={}",
                        s.pos, samp.gt
                    );
                    let gp = samp.gp.as_ref().unwrap();
                    assert!(
                        gp[1].abs() < 1e-6,
                        "chrM {sex_label}/{mode} pos={} sample={si} GP(0/1)={}",
                        s.pos, gp[1]
                    );
                    let ap1 = samp.ap1.as_ref().unwrap()[0];
                    let ap2 = samp.ap2.as_ref().unwrap()[0];
                    assert!(
                        (ap1 - ap2).abs() < 1e-6,
                        "chrM {sex_label}/{mode} pos={} sample={si} AP1={ap1} != AP2={ap2}",
                        s.pos
                    );
                }
            }
            let f0_het = sites.iter().find(|s| s.id == "mt_het_f0").unwrap();
            assert_eq!(f0_het.samples[0].gt, "1|1", "chrM {sex_label}/{mode}: F0 should impute 1|1");
            assert!(
                (f0_het.af.unwrap() - 0.25).abs() < 0.02,
                "chrM {sex_label}/{mode}: expected AF=0.25 (1/4), got {:?}",
                f0_het.af
            );
            let u50 = sites.iter().find(|s| s.id == "mt_u50").unwrap();
            for (si, samp) in u50.samples.iter().enumerate().take(4).skip(1) {
                let ap1 = samp.ap1.as_ref().unwrap()[0];
                let ds = samp.ds.unwrap();
                assert!(
                    (ap1 - 0.50).abs() < 0.03 && (ds - 1.00).abs() < 0.06,
                    "chrM {sex_label}/{mode}: sample {si} at mt_u50 expected 1n compaction 0.50/1.00 (2n female bug would give 0.333/0.667), got AP1={ap1}, DS={ds}"
                );
            }
        }
    }

    // --- Subtest B: Multi-contig chrX + chrY (55 Mb clonal) + chrM with --map containing ONLY chrX ---
    let mc_ref = tmp.path().join("mc_ref.vcf");
    let mut r = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##contig=<ID=chrY,length=56000000>\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRF1\tRM0\tRM1\tRM2\tRM3\n",
    );
    for (pos, id) in [
        (100_000u32, "x_p1"),
        (150_000, "x_p1_u"),
        (300_000, "x_np1"),
        (400_000, "x_np2"),
    ] {
        r.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t0|0\t1|1\t1|1\n"
        ));
    }
    // Two Y haplogroups: HY0 (RM0,RM1) = 0 everywhere; HY1 (RM2,RM3) = 1 at untyped 10_000 and
    // distal typed 50_000_000 & 55_000_000, identical 0 across 20_000..=35_000_000 (55 Mb span > 40 Mb window).
    for (pos, id, hy1_gt) in [
        (10_000u32, "y_u_start", "1|1"),
        (20_000, "y_s1", "0|0"),
        (5_000_000, "y_s2", "0|0"),
        (15_000_000, "y_s3", "0|0"),
        (25_000_000, "y_s4", "0|0"),
        (35_000_000, "y_s5", "0|0"),
        (50_000_000, "y_d1", "1|1"),
        (55_000_000, "y_d2", "1|1"),
    ] {
        r.push_str(&format!(
            "chrY\t{pos}\t{id}\tC\tT\t.\tPASS\t.\tGT\t./.\t./.\t0|0\t0|0\t{hy1_gt}\t{hy1_gt}\n"
        ));
    }
    for (pos, id) in [(1_000u32, "m_t1"), (8_000, "m_u1"), (16_000, "m_t2")] {
        r.push_str(&format!(
            "chrM\t{pos}\t{id}\tG\tA\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t0|0\t1|1\t1|1\n"
        ));
    }
    fs::write(&mc_ref, r).unwrap();

    let mc_targ = tmp.path().join("mc_targ.vcf");
    let mut t = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##contig=<ID=chrY,length=56000000>\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tM_y0\tM_y1\n",
    );
    for (pos, id) in [(100_000u32, "x_p1"), (300_000, "x_np1"), (400_000, "x_np2")] {
        t.push_str(&format!("chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/0\t1/1\n"));
    }
    for (pos, id, my1_gt) in [
        (20_000u32, "y_s1", "0/0"),
        (5_000_000, "y_s2", "0/0"),
        (15_000_000, "y_s3", "0/0"),
        (25_000_000, "y_s4", "0/0"),
        (35_000_000, "y_s5", "0/0"),
        (50_000_000, "y_d1", "1/1"),
        (55_000_000, "y_d2", "1/1"),
    ] {
        t.push_str(&format!("chrY\t{pos}\t{id}\tC\tT\t.\tPASS\t.\tGT\t./.\t0/0\t{my1_gt}\n"));
    }
    for (pos, id) in [(1_000u32, "m_t1"), (16_000, "m_t2")] {
        t.push_str(&format!("chrM\t{pos}\t{id}\tG\tA\t.\tPASS\t.\tGT\t0/1\t0/0\t1/1\n"));
    }
    fs::write(&mc_targ, t).unwrap();

    // PLINK map containing ONLY chrX (missing chrY and chrM).
    let x_only_map = tmp.path().join("x_only.map");
    fs::write(
        &x_only_map,
        "chrX\tm0\t0.00\t100000\n\
         chrX\tm1\t0.05\t150000\n\
         chrX\tm2\t0.20\t300000\n\
         chrX\tm3\t0.30\t400000\n",
    )
    .unwrap();

    let mc_sex = tmp.path().join("mc.sex");
    fs::write(
        &mc_sex,
        "IID\tSEX\nF1\t2\nM_y0\t1\nM_y1\t1\nRF0\t2\nRF1\t2\nRM0\t1\nRM1\t1\nRM2\t1\nRM3\t1\n",
    )
    .unwrap();

    let out_mc = tmp.path().join("mc_out.vcf.gz");
    let res_mc = run_beaglers(&[
        "--gt", mc_targ.to_str().unwrap(),
        "--ref", mc_ref.to_str().unwrap(),
        "--map", x_only_map.to_str().unwrap(),
        "--haploid-contigs", "chrX:200001-3000000,chrY,chrM",
        "--sex-map", mc_sex.to_str().unwrap(),
        "--gp", "--ap",
        "--threads", "2",
        "--seed", "42",
        "--out", out_mc.to_str().unwrap(),
    ]);
    assert!(
        res_mc.status.success(),
        "multi-contig X+Y(55Mb)+M with X-only map failed: {}",
        String::from_utf8_lossy(&res_mc.stderr)
    );
    let (raw_mc, mc_sites) = parse_vcf_nullable(&out_mc);
    assert!(!raw_mc.contains("nan") && !raw_mc.contains("NaN"));
    for s in mc_sites.iter().filter(|s| s.chrom == "chrY") {
        assert_eq!(s.samples[0].gt, "./.", "chrY female F1 not masked at {}", s.pos);
    }
    for s in mc_sites.iter().filter(|s| s.chrom == "chrM") {
        for samp in &s.samples {
            assert!(
                samp.gt == "0|0" || samp.gt == "1|1",
                "chrM non-homozygous GT={} at {}",
                samp.gt, s.pos
            );
        }
    }
    let y0 = mc_sites
        .iter()
        .find(|s| s.chrom == "chrY" && s.pos == 10_000)
        .expect("chrY:10000 missing");
    let my0_ds: f64 = y0.samples[1].ds.as_deref().unwrap().parse().unwrap();
    let my1_ds: f64 = y0.samples[2].ds.as_deref().unwrap().parse().unwrap();
    assert!(
        y0.samples[1].gt == "0|0" && my0_ds < 0.10,
        "chrY:10000 M_y0 expected 0|0/DS<0.10, got GT={} DS={my0_ds}",
        y0.samples[1].gt
    );
    assert!(
        y0.samples[2].gt == "1|1" && my1_ds > 1.90,
        "chrY:10000 M_y1 expected 1|1/DS>1.90 from 55 Mb distal markers (single clonal window), got GT={} DS={my1_ds}",
        y0.samples[2].gt
    );
}

#[test]
fn strict_unknown_sex_rejected_and_ibs2_male_relative_template() {
    let tmp = TempDir::new().unwrap();

    // --- Subtest A: Strict SampleSex::Unknown rejection on sex-differential regions ---
    let mk_vcf = |chrom: &str, len: u32, positions: &[u32], samples: &[&str]| {
        let mut s = format!(
            "##fileformat=VCFv4.2\n\
             ##contig=<ID={chrom},length={len}>\n\
             ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
             #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT"
        );
        for id in samples {
            s.push_str(&format!("\t{id}"));
        }
        s.push('\n');
        for &pos in positions {
            s.push_str(&format!("{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tGT"));
            for _ in samples {
                s.push_str("\t0/0");
            }
            s.push('\n');
        }
        s
    };

    let x_vcf = tmp.path().join("unk_x.vcf");
    fs::write(&x_vcf, mk_vcf("chrX", 600_000, &[250_000, 300_000, 350_000], &["F1", "M1", "U_unk"])).unwrap();
    let y_vcf = tmp.path().join("unk_y.vcf");
    fs::write(&y_vcf, mk_vcf("chrY", 600_000, &[10_000, 20_000, 30_000], &["F1", "M1", "U_unk"])).unwrap();
    let m_vcf = tmp.path().join("unk_m.vcf");
    fs::write(&m_vcf, mk_vcf("chrM", 16_569, &[1_000, 2_000, 3_000], &["F1", "M1", "U_unk"])).unwrap();
    let par_vcf = tmp.path().join("unk_par.vcf");
    fs::write(&par_vcf, mk_vcf("chrX", 600_000, &[50_000, 100_000, 150_000], &["F1", "M1", "U_unk"])).unwrap();

    let partial_sex = tmp.path().join("partial.sex");
    fs::write(&partial_sex, "IID\tSEX\nF1\t2\nM1\t1\n").unwrap();
    let explicit_zero_sex = tmp.path().join("zero.sex");
    fs::write(&explicit_zero_sex, "IID\tSEX\nF1\t2\nM1\t1\nU_unk\t0\n").unwrap();
    let excl_file = tmp.path().join("excl_unk.txt");
    fs::write(&excl_file, "U_unk\n").unwrap();

    for (sex_label, sex_path) in [("unmatched", &partial_sex), ("sex0", &explicit_zero_sex)] {
        for (c_label, vcf, spec) in [
            ("chrX", &x_vcf, "chrX"),
            ("chrY", &y_vcf, "chrY"),
        ] {
            let res = run_beaglers(&[
                "--gt", vcf.to_str().unwrap(),
                "--haploid-contigs", spec,
                "--sex-map", sex_path.to_str().unwrap(),
                "--out", tmp.path().join(format!("err_{sex_label}_{c_label}.vcf.gz")).to_str().unwrap(),
            ]);
            assert!(!res.status.success(), "{c_label} ({sex_label}) should reject U_unk");
            let stderr = String::from_utf8_lossy(&res.stderr);
            assert!(
                stderr.contains("unknown sex")
                    && stderr.contains("U_unk")
                    && stderr.contains("--exclude-samples"),
                "unexpected stderr for {c_label} ({sex_label}): {stderr}"
            );
        }
    }

    // Excluding U_unk lets chrX succeed.
    let res_excl = run_beaglers(&[
        "--gt", x_vcf.to_str().unwrap(),
        "--haploid-contigs", "chrX",
        "--sex-map", partial_sex.to_str().unwrap(),
        "--exclude-samples", excl_file.to_str().unwrap(),
        "--out", tmp.path().join("ok_excl_x.vcf.gz").to_str().unwrap(),
    ]);
    assert!(
        res_excl.status.success(),
        "chrX with --exclude-samples U_unk failed: {}",
        String::from_utf8_lossy(&res_excl.stderr)
    );

    // chrM and PAR-only runs succeed with partial --sex-map containing U_unk.
    for (c_label, vcf, spec) in [
        ("chrM", &m_vcf, "chrM"),
        ("PAR_only", &par_vcf, "chrX:200001-600000"),
    ] {
        let res_ok = run_beaglers(&[
            "--gt", vcf.to_str().unwrap(),
            "--haploid-contigs", spec,
            "--sex-map", partial_sex.to_str().unwrap(),
            "--out", tmp.path().join(format!("ok_{c_label}.vcf.gz")).to_str().unwrap(),
        ]);
        assert!(
            res_ok.status.success(),
            "{c_label} should allow unknown sex: {}",
            String::from_utf8_lossy(&res_ok.stderr)
        );
    }

    // Partial reference --sex-map leaving diploid-encoded RU_unk unknown on non-PAR X fails cleanly.
    let x_ref = tmp.path().join("unk_x_ref.vcf");
    fs::write(
        &x_ref,
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRU_unk\n\
         chrX\t250000\tx1\tA\tG\t.\tPASS\t.\tGT\t0|0\t0|0\n\
         chrX\t300000\tx2\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1\n\
         chrX\t350000\tx3\tA\tG\t.\tPASS\t.\tGT\t1|1\t0|0\n",
    )
    .unwrap();
    let x_targ_known = tmp.path().join("known_x.vcf");
    fs::write(&x_targ_known, mk_vcf("chrX", 600_000, &[250_000, 300_000, 350_000], &["F1", "M1"])).unwrap();
    let partial_ref_sex = tmp.path().join("partial_ref.sex");
    fs::write(&partial_ref_sex, "IID\tSEX\nF1\t2\nM1\t1\nRF0\t2\n").unwrap();
    let res_ref_unk = run_beaglers(&[
        "--gt", x_targ_known.to_str().unwrap(),
        "--ref", x_ref.to_str().unwrap(),
        "--haploid-contigs", "chrX",
        "--sex-map", partial_ref_sex.to_str().unwrap(),
        "--out", tmp.path().join("err_ref_unk.vcf.gz").to_str().unwrap(),
    ]);
    assert!(!res_ref_unk.status.success(), "partial ref sex-map should reject RU_unk");
    let stderr_ref = String::from_utf8_lossy(&res_ref_unk.stderr);
    assert!(
        stderr_ref.contains("RU_unk") && stderr_ref.contains("reference sample(s) have unknown sex"),
        "unexpected ref unknown-sex stderr: {stderr_ref}"
    );

    // --- Subtest B: Ibs2 exclusion of 1n males on non-PAR X ---
    // 120 common SNPs every 25_000 bp (2.975 cM > MIN_IBS2_CM=2.0) + m_rare at 1_512_500.
    // F_rel (female, 2n) carries distinct H_rel (1/1 at 119 common SNPs, 0/1 at m=59, 1/1 at m_rare).
    // M_son (male, 1n) carries H_rel (1/1 at 119 common SNPs, ./. at m=59, ./. at m_rare).
    // 20 background males (MB0..MB19) split 10/10 across alternating HB0/HB1, all 0/0 at m_rare.
    let ibs_vcf = tmp.path().join("ibs2_x.vcf");
    let mut g = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=3200000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    for i in 0..20 {
        g.push_str(&format!("\tMB{i}"));
    }
    g.push_str("\tF_rel\tM_son\n");
    for m in 0..120usize {
        let pos = (m + 1) * 25_000;
        g.push_str(&format!("chrX\t{pos}\tc_{m}\tA\tG\t.\tPASS\t.\tGT"));
        let hb0 = if m.is_multiple_of(2) { "0/0" } else { "1/1" };
        let hb1 = if m.is_multiple_of(2) { "1/1" } else { "0/0" };
        for i in 0..20 {
            g.push_str(&format!("\t{}", if i < 10 { hb0 } else { hb1 }));
        }
        let (f_gt, s_gt) = if m == 59 { ("0/1", "./.") } else { ("1/1", "1/1") };
        g.push_str(&format!("\t{f_gt}\t{s_gt}\n"));
        if m == 59 {
            g.push_str("chrX\t1512500\tm_rare\tA\tG\t.\tPASS\t.\tGT");
            for _ in 0..20 {
                g.push_str("\t0/0");
            }
            g.push_str("\t1/1\t./.\n");
        }
    }
    fs::write(&ibs_vcf, g).unwrap();

    let ibs_sex = tmp.path().join("ibs2_x.sex");
    let mut sm = String::from("IID\tSEX\n");
    for i in 0..20 {
        sm.push_str(&format!("MB{i}\t1\n"));
    }
    sm.push_str("F_rel\t2\nM_son\t1\n");
    fs::write(&ibs_sex, sm).unwrap();

    let out_ibs = tmp.path().join("ibs2_x_out.vcf.gz");
    let res_ibs = run_beaglers(&[
        "--gt", ibs_vcf.to_str().unwrap(),
        "--haploid-contigs", "chrX",
        "--sex-map", ibs_sex.to_str().unwrap(),
        "--phase-states", "4",
        "--seed", "42",
        "--out", out_ibs.to_str().unwrap(),
    ]);
    assert!(
        res_ibs.status.success(),
        "ibs2 non-PAR X phasing failed: {}",
        String::from_utf8_lossy(&res_ibs.stderr)
    );
    let (_, ibs_sites) = parse_vcf_output(&out_ibs);
    let rare = ibs_sites.iter().find(|s| s.id == "m_rare").expect("m_rare missing");
    assert_eq!(
        rare.samples[21].gt, "1|1",
        "M_son should copy F_rel at m_rare (1|1) without IBS2 wildcard banning; got {}",
        rare.samples[21].gt
    );
}

#[test]
fn haploid_file_extra_columns_inline_modes_and_sex_pedigree_weights() {
    let tmp = TempDir::new().unwrap();

    // Multi-contig VCF: chrX (PAR1 + non-PAR X), NKLS02000031.1 (unplaced Y scaffold), scafX (nonrecomb).
    let gt_vcf = tmp.path().join("multi.vcf");
    let mut g = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##contig=<ID=NKLS02000031.1,length=500000>\n\
         ##contig=<ID=scafX,length=500000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tM_dad\tM_son\n",
    );
    // chrX PAR1 het in male survives; non-PAR X het in male sanitized.
    for (pos, id, m_gt) in [
        (50_000, "x_par1", "0/1"),
        (100_000, "x_par2", "0/0"),
        (300_000, "x_np1", "0/1"),
        (400_000, "x_np2", "1/1"),
    ] {
        g.push_str(&format!(
            "chrX\t{pos}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0/1\t{m_gt}\t1/1\n"
        ));
    }
    // Unplaced Y scaffold NKLS02000031.1: females must become ./. under msy mode.
    for pos in [10_000, 20_000, 30_000] {
        g.push_str(&format!(
            "NKLS02000031.1\t{pos}\ty_{pos}\tC\tT\t.\tPASS\t.\tGT\t0/1\t0/0\t1/1\n"
        ));
    }
    // scafX: 2n/1n non-recombinant (females keep calls, male hets sanitized).
    for (pos, m_gt) in [(10_000, "0/1"), (20_000, "0/0"), (30_000, "1/1")] {
        g.push_str(&format!(
            "scafX\t{pos}\tsx_{pos}\tG\tA\t.\tPASS\t.\tGT\t0/1\t{m_gt}\t1/1\n"
        ));
    }
    fs::write(&gt_vcf, g).unwrap();

    let gl_vcf = tmp.path().join("multi_gl.vcf");
    let mut l = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=600000>\n\
         ##contig=<ID=NKLS02000031.1,length=500000>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF1\tM_dad\tM_son\n",
    );
    for pos in [50_000, 300_000, 400_000] {
        l.push_str(&format!(
            "chrX\t{pos}\tx_{pos}\tA\tG\t.\tPASS\t.\tPL\t0,90,180\t90,0,90\t180,90,0\n"
        ));
    }
    for pos in [10_000, 20_000, 30_000] {
        l.push_str(&format!(
            "NKLS02000031.1\t{pos}\ty_{pos}\tC\tT\t.\tPASS\t.\tPL\t90,0,90\t0,90,180\t180,90,0\n"
        ));
    }
    fs::write(&gl_vcf, l).unwrap();

    let sex_map = tmp.path().join("m.sex");
    fs::write(&sex_map, "IID\tSEX\nF1\t2\nM_dad\t1\nM_son\t1\n").unwrap();
    let ped_file = tmp.path().join("m.ped");
    fs::write(
        &ped_file,
        "FAM\tF1\t0\t0\t2\t-9\nFAM\tM_dad\t0\t0\t1\t-9\nFAM\tM_son\tM_dad\tF1\t1\t-9\n",
    )
    .unwrap();

    // 1. 5-column region file passed via --haploid-contigs.
    let hap_file = tmp.path().join("regions.tsv");
    fs::write(
        &hap_file,
        "# chrom start end region recomb\n\
         chrX\t1\t200000\tpar\ttrue\n\
         chrX\t200001\t600000\tx\ttrue\n\
         NKLS02000031.1\t1\t500000\tmsy\tfalse\n",
    )
    .unwrap();
    let out_file = tmp.path().join("hap_file_out.vcf.gz");
    let res1 = run_beaglers(&[
        "--gt", gt_vcf.to_str().unwrap(),
        "--haploid-contigs", hap_file.to_str().unwrap(),
        "--sex-map", sex_map.to_str().unwrap(),
        "--threads", "2",
        "--seed", "19",
        "--out", out_file.to_str().unwrap(),
    ]);
    assert!(
        res1.status.success(),
        "haploid-contigs file failed: {}",
        String::from_utf8_lossy(&res1.stderr)
    );
    let (_, sites1) = parse_vcf_nullable(&out_file);
    let x_par1 = sites1.iter().find(|s| s.id == "x_par1").unwrap();
    assert!(
        x_par1.samples[1].gt == "0|1" || x_par1.samples[1].gt == "1|0",
        "PAR1 override failed to preserve male het: {}",
        x_par1.samples[1].gt
    );
    let x_np1 = sites1.iter().find(|s| s.id == "x_np1").unwrap();
    assert!(
        x_np1.samples[1].gt == "0|0" || x_np1.samples[1].gt == "1|1",
        "non-PAR X male het leaked: {}",
        x_np1.samples[1].gt
    );
    for s in sites1.iter().filter(|s| s.chrom == "NKLS02000031.1") {
        assert_eq!(s.samples[0].gt, "./.", "unplaced Y scaffold female not masked");
        assert!(s.samples[1].gt == "0|0" || s.samples[1].gt == "1|1");
        assert!(s.samples[2].gt == "0|0" || s.samples[2].gt == "1|1");
    }

    // 2. Inline :MODE / ::MODE overrides on --haploid-contigs.
    let out_inline = tmp.path().join("inline_out.vcf.gz");
    let res2 = run_beaglers(&[
        "--gt", gt_vcf.to_str().unwrap(),
        "--haploid-contigs", "NKLS02000031.1::msy,scafX:1-500000:nonrecomb",
        "--sex-map", sex_map.to_str().unwrap(),
        "--threads", "2",
        "--seed", "19",
        "--out", out_inline.to_str().unwrap(),
    ]);
    assert!(
        res2.status.success(),
        "inline modes failed: {}",
        String::from_utf8_lossy(&res2.stderr)
    );
    let (_, sites2) = parse_vcf_nullable(&out_inline);
    for s in sites2.iter().filter(|s| s.chrom == "NKLS02000031.1") {
        assert_eq!(s.samples[0].gt, "./.");
    }
    let sx0 = sites2.iter().find(|s| s.id == "sx_10000").unwrap();
    assert!(sx0.samples[0].gt == "0|1" || sx0.samples[0].gt == "1|0");
    assert!(sx0.samples[1].gt == "0|0" || sx0.samples[1].gt == "1|1");

    // 3. --gl with --ped (father-son / mother-son pedigree weighting) + @file in --haploid-contigs.
    let out_gl = tmp.path().join("gl_ped_out.vcf.gz");
    let at_hap_file = format!("@{}", hap_file.display());
    let res3 = run_beaglers(&[
        "--gl", gl_vcf.to_str().unwrap(),
        "--ped", ped_file.to_str().unwrap(),
        "--haploid-contigs", &at_hap_file,
        "--gp",
        "--threads", "2",
        "--seed", "19",
        "--out", out_gl.to_str().unwrap(),
    ]);
    assert!(
        res3.status.success(),
        "gl ped failed: {}",
        String::from_utf8_lossy(&res3.stderr)
    );
    let (raw_gl, sites3) = parse_vcf_nullable(&out_gl);
    assert!(!raw_gl.contains("nan") && !raw_gl.contains("NaN"));
    for s in &sites3 {
        if s.chrom == "NKLS02000031.1" {
            assert_eq!(s.samples[0].gt, "./.");
            assert_eq!(s.samples[0].ds.as_deref(), Some("."));
            assert_eq!(s.samples[0].gp.as_deref(), Some(".,.,."));
            assert!(s.samples[1].gt == "0|0" || s.samples[1].gt == "1|1");
            assert!(s.samples[2].gt == "0|0" || s.samples[2].gt == "1|1");
        } else if s.pos >= 200_001 {
            assert!(s.samples[1].gt == "0|0" || s.samples[1].gt == "1|1");
            assert!(s.samples[2].gt == "0|0" || s.samples[2].gt == "1|1");
        }
    }
}

#[test]
fn two_stage_real_ld_panel_phasing_to_imputation_multiallelic_keep_info_and_chunk_invariance() {
    use std::io::Read as _;

    struct RawSite {
        chrom: String,
        pos: u32,
        id: String,
        ref_al: String,
        alt_al: String,
        n_al: usize,
        typed: bool,
        is_ma: bool,
        panel_haps: Vec<u8>,  // len = 2 * 120
        target_haps: Vec<u8>, // len = 2 * 40
    }

    struct FixtureRow {
        pos: u32,
        id: String,
        ref_al: String,
        alt_al: String,
        haps: Vec<u8>,
    }

    let read_fixture_sites = |path: &Path| -> (Vec<String>, Vec<FixtureRow>) {
        let mut r = open_maybe_gzip(path).expect("open fixture");
        let mut text = String::new();
        r.read_to_string(&mut text).unwrap();
        let mut samples = Vec::new();
        let mut rows = Vec::new();
        for line in text.lines() {
            if let Some(hdr) = line.strip_prefix("#CHROM\t") {
                samples = hdr.split('\t').skip(8).map(str::to_owned).collect();
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            let pos: u32 = cols[1].parse().unwrap();
            let id = cols[2].to_owned();
            let ref_al = cols[3].to_owned();
            let alt_al = cols[4].to_owned();
            let mut haps = Vec::with_capacity((cols.len() - 9) * 2);
            for cell in &cols[9..] {
                let gt = cell.split(':').next().unwrap();
                let mut it = gt.split(['|', '/']);
                let a1: u8 = it.next().unwrap().parse().unwrap();
                let a2: u8 = it.next().unwrap().parse().unwrap();
                haps.push(a1);
                haps.push(a2);
            }
            rows.push(FixtureRow { pos, id, ref_al, alt_al, haps });
        }
        (samples, rows)
    };

    let (panel_ids, ref_rows) = read_fixture_sites(&fixture("ref_chr22.vcf.gz"));
    let (targ_ids, targ_rows) = read_fixture_sites(&fixture("targ_chr22_truth.vcf.gz"));
    assert_eq!(panel_ids.len(), 120);
    assert_eq!(targ_ids.len(), 40);
    assert_eq!(ref_rows.len(), 600);
    assert_eq!(targ_rows.len(), 600);

    // Build 12 clonal founder Y haplogroups (m=470..550) and 12 clonal mitotypes (m=550..600)
    // derived from real chr22 haplotypes, with 4 distal haplogroup-defining typed SNPs so every
    // founder lineage is uniquely identifiable across 55 Mb (chrY) and 15.7 kb (chrM).
    // Clone m=512 (triallelic G->A,T) onto untyped m=485 in chrY, and m=592 (C->CG,CGT) onto
    // untyped m=565 in chrM, so every region has BOTH typed and untyped triallelic sites.
    let mut sites: Vec<RawSite> = Vec::with_capacity(600);
    for m in 0..600usize {
        let src_m = match m {
            485 => 512,
            565 => 592,
            _ => m,
        };
        let rr = &ref_rows[src_m];
        let (orig_pos, orig_id, ref_al, alt_al, ref_haps) =
            (&rr.pos, &rr.id, &rr.ref_al, &rr.alt_al, &rr.haps);
        let targ_haps_orig = &targ_rows[src_m].haps;
        let n_al = 1 + if alt_al == "." {
            0
        } else {
            alt_al.split(',').count()
        };
        let is_ma = n_al > 2;
        let typed = matches!(m, 65 | 461 | 512 | 592)
            || (m.is_multiple_of(3) && !matches!(m, 14 | 131 | 433 | 485 | 565));

        if m < 470 {
            sites.push(RawSite {
                chrom: "chrX".to_owned(),
                pos: *orig_pos,
                id: orig_id.clone(),
                ref_al: ref_al.clone(),
                alt_al: alt_al.clone(),
                n_al,
                typed,
                is_ma,
                panel_haps: ref_haps.clone(),
                target_haps: targ_haps_orig.clone(),
            });
        } else if m < 550 {
            let y_i = m - 470;
            let pos = 10_000 + (y_i as u32) * 700_000; // 10_000 .. 55_310_000 (>55 Mb)
            // Distal typed anchor bits at y_i = 68, 71, 74, 77 (all typed, m = 538, 541, 544, 547).
            let tag_bit = match y_i {
                68 => Some(0u32),
                71 => Some(1),
                74 => Some(2),
                77 => Some(3),
                _ => None,
            };
            let mut p_haps = Vec::with_capacity(240);
            for s in 0..120usize {
                let hg = s % 12;
                let a = if let Some(b) = tag_bit {
                    ((hg as u32 >> b) & 1) as u8
                } else {
                    ref_haps[hg]
                };
                p_haps.push(a);
                p_haps.push(a);
            }
            let mut t_haps = Vec::with_capacity(80);
            for s in 0..40usize {
                let hg = (s * 7 + 3) % 12;
                let a = if let Some(b) = tag_bit {
                    ((hg as u32 >> b) & 1) as u8
                } else {
                    ref_haps[hg]
                };
                t_haps.push(a);
                t_haps.push(a);
            }
            sites.push(RawSite {
                chrom: "chrY".to_owned(),
                pos,
                id: format!("y_{y_i}_{orig_id}"),
                ref_al: ref_al.clone(),
                alt_al: alt_al.clone(),
                n_al,
                typed: typed || tag_bit.is_some(),
                is_ma,
                panel_haps: p_haps,
                target_haps: t_haps,
            });
        } else {
            let mt_i = m - 550;
            let pos = 100 + (mt_i as u32) * 320; // 100 .. 15_780
            let tag_bit = match mt_i {
                39 => Some(0u32),
                42 => Some(1),
                45 => Some(2),
                48 => Some(3),
                _ => None,
            };
            let mut p_haps = Vec::with_capacity(240);
            for s in 0..120usize {
                let hg = s % 12;
                let a = if let Some(b) = tag_bit {
                    ((hg as u32 >> b) & 1) as u8
                } else {
                    ref_haps[12 + hg]
                };
                p_haps.push(a);
                p_haps.push(a);
            }
            let mut t_haps = Vec::with_capacity(80);
            for s in 0..40usize {
                let hg = (s * 5 + 1) % 12;
                let a = if let Some(b) = tag_bit {
                    ((hg as u32 >> b) & 1) as u8
                } else {
                    ref_haps[12 + hg]
                };
                t_haps.push(a);
                t_haps.push(a);
            }
            sites.push(RawSite {
                chrom: "chrM".to_owned(),
                pos,
                id: format!("m_{mt_i}_{orig_id}"),
                ref_al: ref_al.clone(),
                alt_al: alt_al.clone(),
                n_al,
                typed: typed || tag_bit.is_some(),
                is_ma,
                panel_haps: p_haps,
                target_haps: t_haps,
            });
        }
    }

    let tmp = TempDir::new().unwrap();
    let hap_spec = "chrX:16240001-18100000,chrY,chrM";
    let is_non_par_x = |s: &RawSite| s.chrom == "chrX" && s.pos >= 16_240_001 && s.pos <= 18_100_000;

    // chrX-only genetic map (no chrY or chrM lines).
    let map_text = fs::read_to_string(fixture("plink_chr22.map")).unwrap();
    let x_map = tmp.path().join("chrX_only.map");
    let x_map_text: String = map_text
        .lines()
        .filter(|l| l.starts_with("22\t"))
        .map(|l| format!("chrX\t{}\n", &l[3..]))
        .collect();
    fs::write(&x_map, x_map_text).unwrap();

    // Sex maps: panel 0..60 female, 60..120 male; target 0..20 female, 20..40 male.
    let panel_sex = tmp.path().join("panel.sex");
    let mut ps = String::from("IID\tSEX\n");
    for (i, id) in panel_ids.iter().enumerate() {
        ps.push_str(&format!("{id}\t{}\n", if i < 60 { 2 } else { 1 }));
    }
    fs::write(&panel_sex, ps).unwrap();
    let targ_sex = tmp.path().join("targ.sex");
    let mut ts = String::from("IID\tSEX\n");
    for (i, id) in targ_ids.iter().enumerate() {
        ts.push_str(&format!("{id}\t{}\n", if i < 20 { 2 } else { 1 }));
    }
    fs::write(&targ_sex, ts).unwrap();

    // --- Stage 1: Build raw unphased sex-aware panel VCF ---
    let raw_panel_vcf = tmp.path().join("raw_panel.vcf");
    let mut rp = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=20000000>\n\
         ##contig=<ID=chrY,length=56000000>\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"SV type\">\n\
         ##INFO=<ID=SVLEN,Number=1,Type=Integer,Description=\"SV length\">\n\
         ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n\
         ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
         ##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele frequency\">\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    for id in &panel_ids {
        rp.push_str(&format!("\t{id}"));
    }
    rp.push('\n');
    let mut stray_x_hets = 0usize;
    let mut stray_m_hets = 0usize;
    for (mi, s) in sites.iter().enumerate() {
        let info = if s.is_ma {
            "SVTYPE=INDEL;SVLEN=4;AC=19;AN=180;AF=0.105"
        } else {
            "AC=19;AN=180"
        };
        rp.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t.\tPASS\t{info}\tGT",
            s.chrom, s.pos, s.id, s.ref_al, s.alt_al
        ));
        for idx in 0..120usize {
            let is_male = idx >= 60;
            let a1 = s.panel_haps[2 * idx];
            let a2 = s.panel_haps[2 * idx + 1];
            let gt = if s.chrom == "chrY" {
                if !is_male || (mi * 37 + idx * 13) % 97 == 0 {
                    // Female 0n mask or ~1% sporadic missing male Y calls.
                    "./.".to_owned()
                } else {
                    format!("{a1}/{a1}")
                }
            } else if s.chrom == "chrM" {
                if (mi == 552 && idx == 5) || (mi == 554 && idx == 70) {
                    stray_m_hets += 1;
                    "0/1".to_owned()
                } else if (mi * 29 + idx * 17) % 101 == 0 {
                    "./.".to_owned()
                } else {
                    format!("{a1}/{a1}")
                }
            } else if is_non_par_x(s) && is_male {
                if stray_x_hets < 3 && (mi == 70 || mi == 120 || mi == 200) && idx == 61 + stray_x_hets {
                    stray_x_hets += 1;
                    "0/1".to_owned()
                } else {
                    format!("{a1}/{a1}")
                }
            } else {
                let (lo, hi) = if a1 <= a2 { (a1, a2) } else { (a2, a1) };
                format!("{lo}/{hi}")
            };
            rp.push_str(&format!("\t{gt}"));
        }
        rp.push('\n');
    }
    assert_eq!(stray_x_hets, 3);
    assert_eq!(stray_m_hets, 2);
    fs::write(&raw_panel_vcf, rp).unwrap();

    let phased_panel_bcf = tmp.path().join("phased_panel.bcf");
    let phased_panel_vcf = tmp.path().join("phased_panel.vcf.gz");
    for out_p in [&phased_panel_bcf, &phased_panel_vcf] {
        let res = run_beaglers(&[
            "--gt", raw_panel_vcf.to_str().unwrap(),
            "--map", x_map.to_str().unwrap(),
            "--haploid-contigs", hap_spec,
            "--sex-map", panel_sex.to_str().unwrap(),
            "--keep-info",
            "--window", "1.0",
            "--overlap", "0.25",
            "--threads", "2",
            "--seed", "42",
            "--out", out_p.to_str().unwrap(),
        ]);
        assert!(
            res.status.success(),
            "Stage 1 panel build ({}) failed: {}",
            out_p.display(),
            String::from_utf8_lossy(&res.stderr)
        );
    }

    // Validate Stage 1 outputs (.bcf and .vcf.gz).
    let (raw_p_vcf, p_vcf_sites) = parse_vcf_nullable(&phased_panel_vcf);
    let p_bcf_sites = parse_bcf_nullable(&phased_panel_bcf);
    assert!(!raw_p_vcf.contains("nan") && !raw_p_vcf.contains("NaN"));
    for (label, psites) in [("panel_vcf", &p_vcf_sites), ("panel_bcf", &p_bcf_sites)] {
        assert_eq!(psites.len(), 600, "{label}: expected 600 records");
        for s in psites {
            let np_x = s.chrom == "chrX" && s.pos >= 16_240_001 && s.pos <= 18_100_000;
            for (i, samp) in s.samples.iter().enumerate() {
                let is_male = i >= 60;
                if s.chrom == "chrY" && !is_male {
                    assert_eq!(samp.gt, "./.", "{label}: chrY female {i} not masked at {}", s.pos);
                } else {
                    assert!(
                        !samp.gt.contains('.'),
                        "{label}: unexpected missing {} at {}:{} sample={i}",
                        samp.gt, s.chrom, s.pos
                    );
                    if s.chrom == "chrY" || s.chrom == "chrM" || (np_x && is_male) {
                        assert!(
                            !is_het_gt(&samp.gt),
                            "{label}: unexpected 1n het {} at {}:{} sample={i}",
                            samp.gt, s.chrom, s.pos
                        );
                    }
                }
            }
        }
    }

    // --- Stage 2: Build masked chip --gt and sequencing --gl targets (with haploid-length PLs) ---
    let targ_chip_vcf = tmp.path().join("targ_chip.vcf");
    let targ_seq_gl_vcf = tmp.path().join("targ_seq_gl.vcf");
    let mut tg = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=20000000>\n\
         ##contig=<ID=chrY,length=56000000>\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##INFO=<ID=TARGTAG,Number=1,Type=Integer,Description=\"Target marker tag\">\n\
         ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n\
         ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    let mut tl = String::from(
        "##fileformat=VCFv4.2\n\
         ##contig=<ID=chrX,length=20000000>\n\
         ##contig=<ID=chrY,length=56000000>\n\
         ##contig=<ID=chrM,length=16569>\n\
         ##INFO=<ID=TARGTAG,Number=1,Type=Integer,Description=\"Target marker tag\">\n\
         ##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n\
         ##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Allele number\">\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred likelihoods\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT",
    );
    for id in &targ_ids {
        tg.push_str(&format!("\t{id}"));
        tl.push_str(&format!("\t{id}"));
    }
    tg.push('\n');
    tl.push('\n');

    let gt_to_dip_pl = |a1: u8, a2: u8, n_al: usize| -> String {
        let (lo, hi) = if a1 <= a2 { (a1 as usize, a2 as usize) } else { (a2 as usize, a1 as usize) };
        let mut parts = Vec::with_capacity(n_al * (n_al + 1) / 2);
        for g2 in 0..n_al {
            for g1 in 0..=g2 {
                let p = if g1 == lo && g2 == hi {
                    0
                } else if g1 == lo || g2 == hi || g1 == hi || g2 == lo {
                    60
                } else {
                    140
                };
                parts.push(p.to_string());
            }
        }
        parts.join(",")
    };
    let gt_to_hap_pl = |a: u8, n_al: usize| -> String {
        (0..n_al)
            .map(|k| if k == a as usize { "0" } else { "90" })
            .collect::<Vec<_>>()
            .join(",")
    };

    for (mi, s) in sites.iter().enumerate() {
        if !s.typed {
            continue;
        }
        let info = "TARGTAG=1;AC=5;AN=60";
        tg.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t.\tPASS\t{info}\tGT",
            s.chrom, s.pos, s.id, s.ref_al, s.alt_al
        ));
        tl.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t.\tPASS\t{info}\tPL",
            s.chrom, s.pos, s.id, s.ref_al, s.alt_al
        ));
        let n_gt = s.n_al * (s.n_al + 1) / 2;
        for idx in 0..40usize {
            let is_male = idx >= 20;
            let a1 = s.target_haps[2 * idx];
            let a2 = s.target_haps[2 * idx + 1];
            let is_1n = s.chrom == "chrY" || s.chrom == "chrM" || (is_non_par_x(s) && is_male);
            if s.chrom == "chrY" && !is_male {
                tg.push_str("\t./.");
                if (mi + idx).is_multiple_of(2) {
                    tl.push_str("\t.");
                } else {
                    let dots = vec!["."; n_gt].join(",");
                    tl.push_str(&format!("\t{dots}"));
                }
            } else if is_1n {
                tg.push_str(&format!("\t{a1}/{a1}"));
                if idx.is_multiple_of(2) {
                    // Haploid-length PL vector (2 values on biallelic, 3 on triallelic).
                    tl.push_str(&format!("\t{}", gt_to_hap_pl(a1, s.n_al)));
                } else {
                    tl.push_str(&format!("\t{}", gt_to_dip_pl(a1, a1, s.n_al)));
                }
            } else {
                let (lo, hi) = if a1 <= a2 { (a1, a2) } else { (a2, a1) };
                tg.push_str(&format!("\t{lo}/{hi}"));
                tl.push_str(&format!("\t{}", gt_to_dip_pl(lo, hi, s.n_al)));
            }
        }
        tg.push('\n');
        tl.push('\n');
    }
    fs::write(&targ_chip_vcf, tg).unwrap();
    fs::write(&targ_seq_gl_vcf, tl).unwrap();

    let both_sex_maps = format!("{},{}", panel_sex.display(), targ_sex.display());

    // Run Stage 2 matrix.
    let s2_gt_bcf_c0 = tmp.path().join("s2_gt_bcf_c0.bcf");
    let s2_gt_bcf_c0_vcf = tmp.path().join("s2_gt_bcf_c0.vcf.gz");
    let s2_gt_bcf_c13 = tmp.path().join("s2_gt_bcf_c13.bcf");
    let s2_gt_bed_c13 = tmp.path().join("s2_gt_bed_c13");
    let s2_gt_pgen_c13 = tmp.path().join("s2_gt_pgen_c13.pgen");
    let s2_gt_vref_bcf = tmp.path().join("s2_gt_vref.bcf");
    let s2_gl_bcf_c13 = tmp.path().join("s2_gl_bcf_c13.bcf");
    let s2_gl_vcf_c13 = tmp.path().join("s2_gl_bcf_c13.vcf.gz");

    let run_s2 = |label: &str, args: &[&str]| {
        let res = run_beaglers(args);
        assert!(
            res.status.success(),
            "Stage 2 {label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    };

    run_s2("gt_bcf_c0_bcf", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_bcf_c0.to_str().unwrap(),
    ]);
    run_s2("gt_bcf_c0_vcf", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_bcf_c0_vcf.to_str().unwrap(),
    ]);
    run_s2("gt_bcf_c13_bcf", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--sample-chunk", "13",
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_bcf_c13.to_str().unwrap(),
    ]);
    run_s2("gt_bcf_c13_bed", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--sample-chunk", "13",
        "--bed-multiallelic", "split",
        "--out-format", "bed",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_bed_c13.to_str().unwrap(),
    ]);
    run_s2("gt_bcf_c13_pgen_ds", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--sample-chunk", "13",
        "--bed-multiallelic", "split",
        "--out-format", "pgen-dosages",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_pgen_c13.to_str().unwrap(),
    ]);
    run_s2("gt_vref_c0_bcf", &[
        "--gt", targ_chip_vcf.to_str().unwrap(),
        "--ref", phased_panel_vcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gt_vref_bcf.to_str().unwrap(),
    ]);
    run_s2("gl_bcf_c13_bcf", &[
        "--gl", targ_seq_gl_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--gl-ref-dag",
        "--sample-chunk", "13",
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gl_bcf_c13.to_str().unwrap(),
    ]);
    run_s2("gl_bcf_c13_vcf", &[
        "--gl", targ_seq_gl_vcf.to_str().unwrap(),
        "--ref", phased_panel_bcf.to_str().unwrap(),
        "--map", x_map.to_str().unwrap(),
        "--haploid-contigs", hap_spec,
        "--sex-map", &both_sex_maps,
        "--gl-ref-dag",
        "--sample-chunk", "13",
        "--keep-info", "--gp", "--ap",
        "--window", "1.0", "--overlap", "0.25",
        "--threads", "2", "--seed", "42",
        "--out", s2_gl_vcf_c13.to_str().unwrap(),
    ]);

    let bcf_c0 = parse_bcf_nullable(&s2_gt_bcf_c0);
    let bcf_c13 = parse_bcf_nullable(&s2_gt_bcf_c13);
    let bcf_vref = parse_bcf_nullable(&s2_gt_vref_bcf);
    let gl_bcf_c13 = parse_bcf_nullable(&s2_gl_bcf_c13);
    let (raw_gt_vcf, vcf_gt_c0) = parse_vcf_nullable(&s2_gt_bcf_c0_vcf);
    let (raw_gl_vcf, vcf_gl_c13) = parse_vcf_nullable(&s2_gl_vcf_c13);

    assert!(!raw_gt_vcf.contains("nan") && !raw_gt_vcf.contains("NaN"));
    assert!(!raw_gl_vcf.contains("nan") && !raw_gl_vcf.contains("NaN"));
    assert_eq!(bcf_c0.len(), 600);
    assert_eq!(bcf_c13.len(), 600);
    assert_eq!(bcf_vref.len(), 600);
    assert_eq!(gl_bcf_c13.len(), 600);
    assert_eq!(vcf_gt_c0.len(), 600);
    assert_eq!(vcf_gl_c13.len(), 600);

    // Exact .bcf vs .vcf.gz reference parity (both c0), and chunk parity (c0 vs c13):
    // unphased 2n target phasing runs per chunk so diploid heterozygotes may swap 0|1 <-> 1|0,
    // while clonal 1n/0n (chrY, chrM) and non-PAR X male calls stay exact.
    let norm_gt = |gt: &str| -> String {
        if let Some((a, b)) = gt.split_once('|') {
            if a <= b { format!("{a}|{b}") } else { format!("{b}|{a}") }
        } else {
            gt.to_owned()
        }
    };
    for (m, (a, b)) in bcf_c0.iter().zip(bcf_vref.iter()).enumerate() {
        assert_eq!((&a.chrom, a.pos), (&b.chrom, b.pos), "vref: site {m} mismatch");
        for (si, (sa, sb)) in a.samples.iter().zip(b.samples.iter()).enumerate() {
            assert_eq!(sa.gt, sb.gt, "vref: GT mismatch at m={m} ({}:{}) s={si}", a.chrom, a.pos);
            assert_eq!(sa.ds, sb.ds, "vref: DS mismatch at m={m} ({}:{}) s={si}", a.chrom, a.pos);
        }
    }
    for (m, (a, b)) in bcf_c0.iter().zip(bcf_c13.iter()).enumerate() {
        assert_eq!((&a.chrom, a.pos), (&b.chrom, b.pos), "c13: site {m} mismatch");
        let is_y_or_m = a.chrom == "chrY" || a.chrom == "chrM";
        for (si, (sa, sb)) in a.samples.iter().zip(b.samples.iter()).enumerate() {
            if is_y_or_m {
                assert_eq!(sa.gt, sb.gt, "c13: clonal GT mismatch at m={m} ({}:{}) s={si}", a.chrom, a.pos);
                assert_eq!(sa.ds, sb.ds, "c13: clonal DS mismatch at m={m} ({}:{}) s={si}", a.chrom, a.pos);
            } else if sites[m].typed {
                assert_eq!(
                    norm_gt(&sa.gt),
                    norm_gt(&sb.gt),
                    "c13: typed chrX unphased GT mismatch at m={m} ({}:{}) s={si}",
                    a.chrom, a.pos
                );
            }
        }
    }

    // Check multiallelic + biallelic invariants and compute untyped concordance for GT & GL.
    let check_vcf_invariants_and_accuracy = |label: &str, out_sites: &[NullableSite]| {
        let (mut x_ok, mut x_tot) = (0usize, 0usize);
        let (mut y_ok, mut y_tot) = (0usize, 0usize);
        let (mut m_ok, mut m_tot) = (0usize, 0usize);
        for (mi, (rs, os)) in sites.iter().zip(out_sites.iter()).enumerate() {
            assert_eq!((&rs.chrom, rs.pos), (&os.chrom, os.pos), "{label}: coord mismatch at {mi}");
            let n_alt = rs.n_al - 1;
            let n_gt = rs.n_al * (rs.n_al + 1) / 2;
            let exp_miss_ds = vec!["."; n_alt].join(",");
            let exp_miss_gp = vec!["."; n_gt].join(",");
            for (si, samp) in os.samples.iter().enumerate() {
                let is_male = si >= 20;
                if rs.chrom == "chrY" && !is_male {
                    assert_eq!(samp.gt, "./.", "{label} chrY F{si} m={mi} GT");
                    assert_eq!(samp.ds.as_deref(), Some(exp_miss_ds.as_str()), "{label} chrY F{si} m={mi} DS");
                    assert_eq!(samp.ap1.as_deref(), Some(exp_miss_ds.as_str()), "{label} chrY F{si} m={mi} AP1");
                    assert_eq!(samp.ap2.as_deref(), Some(exp_miss_ds.as_str()), "{label} chrY F{si} m={mi} AP2");
                    assert_eq!(samp.gp.as_deref(), Some(exp_miss_gp.as_str()), "{label} chrY F{si} m={mi} GP");
                    continue;
                }
                let is_1n = rs.chrom == "chrY" || rs.chrom == "chrM" || (is_non_par_x(rs) && is_male);
                if is_1n {
                    let mut gp_it = samp.gp.as_deref().expect("missing GP").split(',');
                    let gps: Vec<f64> = gp_it.by_ref().map(|v| v.parse().unwrap()).collect();
                    assert_eq!(gps.len(), n_gt, "{label} m={mi} s={si} GP len");
                    let mut parts = samp.gt.split('|');
                    let g1: u8 = parts.next().unwrap().parse().unwrap();
                    let g2: u8 = parts.next().unwrap().parse().unwrap();
                    assert_eq!(g1, g2, "{label} 1n het {} at {}:{} s={si}", samp.gt, rs.chrom, rs.pos);
                    for g2i in 0..rs.n_al {
                        for g1i in 0..g2i {
                            let idx = g2i * (g2i + 1) / 2 + g1i;
                            assert!(
                                gps[idx].abs() < 1e-6,
                                "{label} 1n off-diag GP[{idx}]={} at {}:{} s={si}",
                                gps[idx], rs.chrom, rs.pos
                            );
                        }
                    }
                    let ap1s: Vec<f64> = samp.ap1.as_deref().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
                    let ap2s: Vec<f64> = samp.ap2.as_deref().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
                    let dss: Vec<f64> = samp.ds.as_deref().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
                    for k in 0..n_alt {
                        assert!((ap1s[k] - ap2s[k]).abs() < 1e-6, "{label} 1n AP1!=AP2 at m={mi} s={si}");
                        assert!((dss[k] - 2.0 * ap1s[k]).abs() < 0.03, "{label} 1n DS!=2*AP1 at m={mi} s={si}");
                    }
                }
                if !rs.typed {
                    let mut parts = samp.gt.split('|');
                    let c1: u8 = parts.next().unwrap().parse().unwrap();
                    let c2: u8 = parts.next().unwrap().parse().unwrap();
                    let t1 = rs.target_haps[2 * si];
                    let t2 = rs.target_haps[2 * si + 1];
                    let ok = if is_1n {
                        c1 == t1
                    } else {
                        (c1 == t1 && c2 == t2) || (c1 == t2 && c2 == t1)
                    };
                    match rs.chrom.as_str() {
                        "chrX" => {
                            x_tot += 1;
                            x_ok += usize::from(ok);
                        }
                        "chrY" => {
                            y_tot += 1;
                            y_ok += usize::from(ok);
                        }
                        "chrM" => {
                            m_tot += 1;
                            m_ok += usize::from(ok);
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        let x_acc = x_ok as f64 / x_tot as f64;
        let y_acc = y_ok as f64 / y_tot as f64;
        let m_acc = m_ok as f64 / m_tot as f64;
        assert!(x_acc >= 0.88, "{label}: chrX untyped concordance {x_acc:.4} < 0.88");
        assert!(y_acc >= 0.98, "{label}: chrY (55 Mb) untyped concordance {y_acc:.4} < 0.98");
        assert!(m_acc >= 0.98, "{label}: chrM untyped concordance {m_acc:.4} < 0.98");
    };
    check_vcf_invariants_and_accuracy("gt_c0", &vcf_gt_c0);
    check_vcf_invariants_and_accuracy("gl_c13", &vcf_gl_c13);

    // Verify --keep-info tags on the emitted VCF.GZ text.
    // Stage 1 phasing-only strips stale AC/AN/AF (no AF emitted on phasing-only output),
    // so Stage 2 preserves SVTYPE=INDEL & SVLEN=4 from the phased panel and TARGTAG=1 from target.
    let mut saw_untyped_sv = false;
    let mut saw_typed_tag = false;
    let r_info = open_maybe_gzip(&s2_gt_bcf_c0_vcf).unwrap();
    for line in r_info.lines().map(Result::unwrap) {
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let info = cols[7];
        assert!(
            !info.split(';').any(|kv| kv.starts_with("AC=") || kv.starts_with("AN=")),
            "stale AC/AN leaked into output INFO: {info}"
        );
        let is_imp = info.split(';').any(|kv| kv == "IMP");
        if is_imp && info.contains("SVTYPE=INDEL") && info.contains("SVLEN=4") {
            saw_untyped_sv = true;
        }
        if !is_imp && info.contains("TARGTAG=1") {
            saw_typed_tag = true;
        }
    }
    assert!(saw_untyped_sv, "expected SVTYPE=INDEL & SVLEN=4 preserved on untyped sites");
    assert!(saw_typed_tag, "expected TARGTAG=1 preserved on typed sites");

    // Check split multiallelic BED and PGEN-dosages female chrY masking across all rows (614 rows).
    let expected_split_rows = sites.iter().map(|s| s.n_al - 1).sum::<usize>();
    assert_eq!(expected_split_rows, 614);
    let bim_chroms: Vec<String> = fs::read_to_string(s2_gt_bed_c13.with_extension("bim"))
        .unwrap()
        .lines()
        .map(|l| l.split('\t').next().unwrap().to_owned())
        .collect();
    assert_eq!(bim_chroms.len(), expected_split_rows);
    let bed_codes = parse_bed_codes(&s2_gt_bed_c13.with_extension("bed"), expected_split_rows, 40);
    for (r, chrom) in bim_chroms.iter().enumerate() {
        if chrom == "chrY" {
            for (si, &code) in bed_codes[r].iter().enumerate().take(20) {
                assert_eq!(code, 0b01, "BED split row {r} chrY F{si} not missing");
            }
        }
    }
    let pvar_chroms: Vec<String> = fs::read_to_string(s2_gt_pgen_c13.with_extension("pvar"))
        .unwrap()
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').next().unwrap().to_owned())
        .collect();
    assert_eq!(pvar_chroms.len(), expected_split_rows);
    let (pgen_gt, pgen_ds) = parse_pgen_codes_and_dosages(&s2_gt_pgen_c13, expected_split_rows, 40);
    let pgen_ds = pgen_ds.expect("mode 0x10 dosages");
    for (r, chrom) in pvar_chroms.iter().enumerate() {
        if chrom == "chrY" {
            for si in 0..20 {
                assert_eq!(pgen_gt[r][si], 0b11, "PGEN split row {r} chrY F{si} not missing");
                assert_eq!(pgen_ds[r][si], 0xFFFF, "PGEN split row {r} chrY F{si} dosage not 0xFFFF");
            }
        }
    }

    // External bcftools interoperability check (when installed).
    if Command::new("bcftools").arg("--version").output().is_ok_and(|o| o.status.success()) {
        for p in [&s2_gt_bcf_c0_vcf, &s2_gt_bcf_c0, &s2_gl_bcf_c13] {
            let out = Command::new("bcftools")
                .args(["view", "-H", p.to_str().unwrap()])
                .output()
                .expect("run bcftools view");
            assert!(
                out.status.success(),
                "bcftools view failed on {}: {}",
                p.display(),
                String::from_utf8_lossy(&out.stderr)
            );
            let txt = String::from_utf8_lossy(&out.stdout);
            assert_eq!(txt.lines().count(), 600, "bcftools row count on {}", p.display());
            assert!(!txt.contains("nan") && !txt.contains("NaN"), "bcftools saw NaN in {}", p.display());
        }
    }
}

#[test]
fn bcf_ref_haploid_1allele_gt_same_pos_split_multiallelics_and_all_female_cohort() {
    use noodles_vcf as vcf;
    use noodles_vcf::header::record::value::Map;
    use noodles_vcf::header::record::value::map::{Contig, Format};
    use noodles_vcf::variant::io::Write as VcfWrite;
    use noodles_vcf::variant::record::samples::keys::key;
    use noodles_vcf::variant::record::samples::series::value::genotype::Phasing;
    use noodles_vcf::variant::record_buf::samples::sample::Value as BufSampleValue;
    use noodles_vcf::variant::record_buf::samples::sample::value::genotype::Allele as BufAllele;
    use noodles_vcf::variant::record_buf::{RecordBuf, Samples as BufSamples};

    let tmp = TempDir::new().unwrap();

    // --- Subtest A: Binary .bcf reference panel with 1-allele haploid GT auto-deduplication ---
    let bcf_ref = tmp.path().join("haploid_1al_ref.bcf");
    {
        let mut hb = vcf::Header::builder()
            .add_contig("chrX", Map::<Contig>::new())
            .add_contig("chrY", Map::<Contig>::new())
            .add_format(key::GENOTYPE, Map::<Format>::from(key::GENOTYPE));
        for s in ["RF0", "RF1", "RM0", "RM1", "RM2", "RM3"] {
            hb = hb.add_sample_name(s);
        }
        let header = hb.build();
        let dip_cell = |a1: usize, a2: usize| {
            vec![Some(BufSampleValue::Genotype(
                [
                    BufAllele::new(Some(a1), Phasing::Unphased),
                    BufAllele::new(Some(a2), Phasing::Phased),
                ]
                .into_iter()
                .collect(),
            ))]
        };
        let hap_cell = |a: Option<usize>| {
            vec![Some(BufSampleValue::Genotype(
                [BufAllele::new(a, Phasing::Unphased)]
                    .into_iter()
                    .collect(),
            ))]
        };
        let f = fs::File::create(&bcf_ref).unwrap();
        let mut w = bcf::io::Writer::new(f);
        w.write_header(&header).unwrap();

        let mk_rec = |chrom: &str, pos: u32, id: &str, cells: Vec<Vec<Option<BufSampleValue>>>| {
            RecordBuf::builder()
                .set_reference_sequence_name(chrom)
                .set_variant_start(pos.to_string().parse().unwrap())
                .set_ids([id].into_iter().map(str::to_owned).collect())
                .set_reference_bases("A")
                .set_alternate_bases(["G"].into_iter().map(str::to_owned).collect())
                .set_samples(BufSamples::new([key::GENOTYPE.to_owned()].into_iter().collect(), cells))
                .build()
        };

        // PAR1: 2-allele phased GTs.
        w.write_variant_record(
            &header,
            &mk_rec(
                "chrX", 100_000, "p1",
                vec![dip_cell(0, 1), dip_cell(0, 0), dip_cell(0, 1), dip_cell(1, 0), dip_cell(0, 0), dip_cell(1, 1)],
            ),
        )
        .unwrap();
        // non-PAR X: RF0,RF1 2-allele 0|0 (4 bio copies); RM0..RM3 1-allele 0 on flanks, 1 at 275_000 (4 bio copies).
        for pos in [210_000u32, 230_000, 250_000, 275_000, 300_000, 320_000, 340_000] {
            let ma = usize::from(pos == 275_000);
            w.write_variant_record(
                &header,
                &mk_rec(
                    "chrX", pos, &format!("x_{pos}"),
                    vec![
                        dip_cell(0, 0), dip_cell(0, 0),
                        hap_cell(Some(ma)), hap_cell(Some(ma)), hap_cell(Some(ma)), hap_cell(Some(ma)),
                    ],
                ),
            )
            .unwrap();
        }
        // chrY: RF0,RF1 1-allele missing '.'; RM0,RM1 1-allele 0; RM2,RM3 1-allele 1.
        for pos in [10_000u32, 20_000, 30_000] {
            w.write_variant_record(
                &header,
                &mk_rec(
                    "chrY", pos, &format!("y_{pos}"),
                    vec![
                        hap_cell(None), hap_cell(None),
                        hap_cell(Some(0)), hap_cell(Some(0)), hap_cell(Some(1)), hap_cell(Some(1)),
                    ],
                ),
            )
            .unwrap();
        }
        w.try_finish().unwrap();
    }

    let bcf_targ_gt = tmp.path().join("bcf_1al_targ_gt.vcf");
    let bcf_targ_gl = tmp.path().join("bcf_1al_targ_gl.vcf");
    let mut g = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTF0\tTM0\tTM1\n\
         chrX\t100000\tp1\tA\tG\t.\tPASS\t.\tGT\t0/1\t0/0\t0/1\n",
    );
    let mut l = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"PL\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tTF0\tTM0\tTM1\n\
         chrX\t100000\tp1\tA\tG\t.\tPASS\t.\tPL\t90,0,90\t0,90,180\t90,0,90\n",
    );
    for pos in [210_000u32, 230_000, 250_000, 300_000, 320_000, 340_000] {
        g.push_str(&format!("chrX\t{pos}\tx_{pos}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/0\t0/0\n"));
        l.push_str(&format!("chrX\t{pos}\tx_{pos}\tA\tG\t.\tPASS\t.\tPL\t0,90,180\t0,90,180\t0,90,180\n"));
    }
    for pos in [10_000u32, 30_000] {
        g.push_str(&format!("chrY\t{pos}\ty_{pos}\tA\tG\t.\tPASS\t.\tGT\t./.\t0/0\t1/1\n"));
        l.push_str(&format!("chrY\t{pos}\ty_{pos}\tA\tG\t.\tPASS\t.\tPL\t.\t0,90,180\t180,90,0\n"));
    }
    fs::write(&bcf_targ_gt, g).unwrap();
    fs::write(&bcf_targ_gl, l).unwrap();
    let bcf_sex = tmp.path().join("bcf_1al.sex");
    fs::write(&bcf_sex, "IID\tSEX\nTF0\t2\nTM0\t1\nTM1\t1\n").unwrap();

    for (label, in_flag, in_path, extra) in [
        ("gt", "--gt", &bcf_targ_gt, &[][..]),
        ("gl", "--gl", &bcf_targ_gl, &["--gl-ref-dag"][..]),
    ] {
        let out = tmp.path().join(format!("bcf_1al_{label}.vcf.gz"));
        let mut args = vec![
            in_flag, in_path.to_str().unwrap(),
            "--ref", bcf_ref.to_str().unwrap(),
            "--haploid-contigs", "chrX:200001-600000,chrY",
            "--sex-map", bcf_sex.to_str().unwrap(),
            "--ap", "--gp", "--threads", "2", "--seed", "77",
            "--out", out.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let res = run_beaglers(&args);
        assert!(res.status.success(), "bcf 1-allele {label} failed: {}", String::from_utf8_lossy(&res.stderr));
        let (_, sites) = parse_vcf_nullable(&out);
        let u = sites.iter().find(|s| s.chrom == "chrX" && s.pos == 275_000).unwrap();
        let ap1: f64 = u.samples[1].ap1.as_deref().unwrap().parse().unwrap();
        let ap2: f64 = u.samples[1].ap2.as_deref().unwrap().parse().unwrap();
        let ds: f64 = u.samples[1].ds.as_deref().unwrap().parse().unwrap();
        assert!(
            (ap1 - 0.50).abs() < 0.03 && (ap2 - 0.50).abs() < 0.03 && (ds - 1.00).abs() < 0.06,
            "bcf 1-allele {label}: expected 1n dedup 0.50/1.00 at chrX:275000, got AP1={ap1} AP2={ap2} DS={ds}"
        );
        let y20 = sites.iter().find(|s| s.chrom == "chrY" && s.pos == 20_000).unwrap();
        assert_eq!(y20.samples[0].gt, "./.");
        assert_eq!(y20.samples[1].gt, "0|0");
        assert_eq!(y20.samples[2].gt, "1|1");
    }

    // --- Subtest B: Same-POS split multiallelics (bcftools norm -m -any) across PAR1/PAB1/non-PAR X/chrY/chrM ---
    let split_records: &[(&str, u32, &str, &str)] = &[
        ("chrX", 100_000, "A", "G"),
        ("chrX", 150_000, "A", "G"),
        ("chrX", 150_000, "A", "T"),
        ("chrX", 200_000, "C", "T"),
        ("chrX", 200_000, "C", "G"),
        ("chrX", 200_001, "G", "A"),
        ("chrX", 200_001, "G", "C"),
        ("chrX", 300_000, "T", "C"),
        ("chrX", 300_000, "T", "A"),
        ("chrX", 350_000, "G", "A"),
        ("chrY", 10_000, "C", "T"),
        ("chrY", 25_000, "A", "G"),
        ("chrY", 25_000, "A", "C"),
        ("chrY", 40_000, "G", "T"),
        ("chrM", 1_000, "T", "C"),
        ("chrM", 4_000, "C", "T"),
        ("chrM", 4_000, "C", "A"),
        ("chrM", 8_000, "A", "G"),
    ];
    let sp_ref = tmp.path().join("split_ref.vcf");
    let sp_gt = tmp.path().join("split_gt.vcf");
    let sp_gl = tmp.path().join("split_gl.vcf");
    let mut sr = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRF1\tRM0\tRM1\n",
    );
    let mut sg = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tM0\tM1\n",
    );
    let mut sl = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"PL\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tM0\tM1\n",
    );
    for (i, &(c, p, ra, aa)) in split_records.iter().enumerate() {
        let id = format!("{c}_{p}_{ra}_{aa}");
        if c == "chrY" {
            sr.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tGT\t./.\t./.\t0|0\t1|1\n"));
            sg.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tGT\t./.\t./.\t0/0\t1/1\n"));
            sl.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tPL\t.\t.\t0,90,180\t180,90,0\n"));
        } else {
            let (f1, m0) = if i.is_multiple_of(2) { ("0/1", "0/0") } else { ("1/1", "1/1") };
            let (f1_pl, m0_pl) = if i.is_multiple_of(2) { ("90,0,90", "0,90,180") } else { ("180,90,0", "180,90,0") };
            sr.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t1|1\n"));
            sg.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tGT\t0/0\t{f1}\t{m0}\t1/1\n"));
            sl.push_str(&format!("{c}\t{p}\t{id}\t{ra}\t{aa}\t.\tPASS\t.\tPL\t0,90,180\t{f1_pl}\t{m0_pl}\t180,90,0\n"));
        }
    }
    fs::write(&sp_ref, sr).unwrap();
    fs::write(&sp_gt, sg).unwrap();
    fs::write(&sp_gl, sl).unwrap();
    let sp_sex = tmp.path().join("split.sex");
    fs::write(&sp_sex, "IID\tSEX\nRF0\t2\nRF1\t2\nRM0\t1\nRM1\t1\nF0\t2\nF1\t2\nM0\t1\nM1\t1\n").unwrap();

    for (label, args) in [
        ("gt_noref", vec!["--gt", sp_gt.to_str().unwrap()]),
        ("gt_ref", vec!["--gt", sp_gt.to_str().unwrap(), "--ref", sp_ref.to_str().unwrap()]),
        ("gl_noref", vec!["--gl", sp_gl.to_str().unwrap()]),
        ("gl_ref", vec!["--gl", sp_gl.to_str().unwrap(), "--ref", sp_ref.to_str().unwrap(), "--gl-ref-dag"]),
    ] {
        let out = tmp.path().join(format!("split_{label}.vcf.gz"));
        let mut cmd = args;
        cmd.extend_from_slice(&[
            "--haploid-contigs", "chrX:200001-600000,chrY,chrM",
            "--sex-map", sp_sex.to_str().unwrap(),
            "--gp", "--threads", "2", "--seed", "13",
            "--out", out.to_str().unwrap(),
        ]);
        let res = run_beaglers(&cmd);
        assert!(res.status.success(), "split multiallelic {label} failed: {}", String::from_utf8_lossy(&res.stderr));
        let (raw, out_sites) = parse_vcf_nullable(&out);
        assert!(!raw.contains("nan") && !raw.contains("NaN"), "split {label} had NaN");
        let got_coords: Vec<(&str, u32, &str, &str)> = raw
            .lines()
            .map(|line| {
                let c: Vec<&str> = line.split('\t').collect();
                (c[0], c[1].parse::<u32>().unwrap(), c[3], c[4])
            })
            .collect();
        assert_eq!(got_coords, split_records, "split {label} records changed");
        for s in &out_sites {
            if s.chrom == "chrY" {
                assert_eq!(s.samples[0].gt, "./.");
                assert_eq!(s.samples[1].gt, "./.");
                assert!(!is_het_gt(&s.samples[2].gt) && !is_het_gt(&s.samples[3].gt));
            } else if s.chrom == "chrM" {
                for samp in &s.samples {
                    assert!(!is_het_gt(&samp.gt), "split {label} chrM het");
                }
            } else if s.chrom == "chrX" && s.pos >= 200_001 {
                assert!(!is_het_gt(&s.samples[2].gt) && !is_het_gt(&s.samples[3].gt), "split {label} non-PAR X male het");
            }
        }
    }

    // --- Subtest C: All-female cohort (0 males globally) across chrX + chrY + chrM ---
    let af_gt = tmp.path().join("all_female_gt.vcf");
    let af_gl = tmp.path().join("all_female_gl.vcf");
    let af_ref = tmp.path().join("all_female_ref.vcf");
    let mut fg = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tF2\tF3\tF4\tF5\n",
    );
    let mut fl = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"PL\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tF0\tF1\tF2\tF3\tF4\tF5\n",
    );
    let mut fr = String::from(
        "##fileformat=VCFv4.2\n##contig=<ID=chrX,length=600000>\n##contig=<ID=chrY,length=100000>\n##contig=<ID=chrM,length=16569>\n\
         ##FORMAT=<ID=GT,Number=1,Type=String,Description=\"GT\">\n\
         #CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tRF0\tRF1\tRM0\tRM1\n",
    );
    for (c, p) in [
        ("chrX", 50_000u32), ("chrX", 100_000), ("chrX", 300_000), ("chrX", 400_000),
        ("chrY", 10_000), ("chrY", 20_000), ("chrY", 30_000), ("chrY", 40_000),
        ("chrM", 1_000), ("chrM", 2_000), ("chrM", 3_000), ("chrM", 4_000),
    ] {
        let id = format!("{c}_{p}");
        if c == "chrY" {
            fg.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t./.\t./.\t./.\t./.\t./.\t./.\n"));
            fl.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tPL\t.\t.\t.\t.\t.\t.\n"));
            fr.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t./.\t./.\t0|0\t1|1\n"));
        } else if c == "chrM" {
            // F0 has stray 0/1 het; AF = 0.50 across F0..F5.
            fg.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0/1\t0/0\t0/0\t1/1\t1/1\t1/1\n"));
            fl.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tPL\t90,0,90\t0,90,180\t0,90,180\t180,90,0\t180,90,0\t180,90,0\n"));
            fr.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0|0\t0|0\t1|1\t1|1\n"));
        } else {
            fg.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0/1\t0/0\t1/1\t0/1\t0/0\t1/1\n"));
            fl.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tPL\t90,0,90\t0,90,180\t180,90,0\t90,0,90\t0,90,180\t180,90,0\n"));
            fr.push_str(&format!("{c}\t{p}\t{id}\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1\t0|0\t1|1\n"));
        }
    }
    fs::write(&af_gt, fg).unwrap();
    fs::write(&af_gl, fl).unwrap();
    fs::write(&af_ref, fr).unwrap();
    let af_sex = tmp.path().join("all_female.sex");
    fs::write(&af_sex, "IID\tSEX\nF0\t2\nF1\t2\nF2\t2\nF3\t2\nF4\t2\nF5\t2\nRF0\t2\nRF1\t2\nRM0\t1\nRM1\t1\n").unwrap();

    let af_checks: &[(&str, Vec<&str>, &str)] = &[
        ("gt_noref_vcf", vec!["--gt", af_gt.to_str().unwrap()], "vcf"),
        ("gt_noref_bcf", vec!["--gt", af_gt.to_str().unwrap()], "bcf"),
        ("gt_ref_vcf", vec!["--gt", af_gt.to_str().unwrap(), "--ref", af_ref.to_str().unwrap()], "vcf"),
        ("gt_ref_bcf", vec!["--gt", af_gt.to_str().unwrap(), "--ref", af_ref.to_str().unwrap()], "bcf"),
        ("gt_ref_maf", vec!["--gt", af_gt.to_str().unwrap(), "--ref", af_ref.to_str().unwrap(), "--min-maf", "0.05"], "vcf_maf"),
        ("gl_noref_vcf", vec!["--gl", af_gl.to_str().unwrap()], "vcf"),
        ("gl_noref_bcf", vec!["--gl", af_gl.to_str().unwrap()], "bcf"),
        ("gl_ref_vcf", vec!["--gl", af_gl.to_str().unwrap(), "--ref", af_ref.to_str().unwrap(), "--gl-ref-dag"], "vcf"),
        ("gl_ref_bcf", vec!["--gl", af_gl.to_str().unwrap(), "--ref", af_ref.to_str().unwrap(), "--gl-ref-dag"], "bcf"),
    ];
    for (label, base_args, kind) in af_checks {
        let ext = if *kind == "bcf" { "bcf" } else { "vcf.gz" };
        let out = tmp.path().join(format!("af_{label}.{ext}"));
        let mut args = base_args.clone();
        args.extend_from_slice(&[
            "--haploid-contigs", "chrX:200001-600000,chrY,chrM",
            "--sex-map", af_sex.to_str().unwrap(),
            "--gp", "--threads", "2", "--seed", "9",
            "--out", out.to_str().unwrap(),
        ]);
        let res = run_beaglers(&args);
        assert!(res.status.success(), "all-female {label} failed: {}", String::from_utf8_lossy(&res.stderr));
        let sites = if *kind == "bcf" {
            parse_bcf_nullable(&out)
        } else {
            let (raw, s) = parse_vcf_nullable(&out);
            assert!(!raw.contains("nan") && !raw.contains("NaN"), "all-female {label} NaN");
            s
        };
        if *kind == "vcf_maf" {
            assert_eq!(sites.len(), 8, "all-female --min-maf 0.05 should keep chrX+chrM (8) and drop chrY (4)");
            assert!(sites.iter().all(|s| s.chrom != "chrY"));
        } else {
            assert_eq!(sites.len(), 12, "all-female {label}: expected 12 sites");
        }
        for s in &sites {
            match s.chrom.as_str() {
                "chrY" => assert!(s.samples.iter().all(|x| x.gt == "./."), "all-female {label} chrY not masked"),
                "chrM" => assert!(s.samples.iter().all(|x| !is_het_gt(&x.gt)), "all-female {label} chrM het"),
                "chrX" => assert!(s.samples.iter().any(|x| is_het_gt(&x.gt)), "all-female {label} chrX should preserve female hets"),
                _ => unreachable!(),
            }
        }
    }

    // All-female BED + PGEN-dosages.
    let af_bed = tmp.path().join("af_gt_ref_bed");
    let res_bed = run_beaglers(&[
        "--gt", af_gt.to_str().unwrap(),
        "--ref", af_ref.to_str().unwrap(),
        "--haploid-contigs", "chrX:200001-600000,chrY,chrM",
        "--sex-map", af_sex.to_str().unwrap(),
        "--out-format", "bed",
        "--threads", "2", "--seed", "9",
        "--out", af_bed.to_str().unwrap(),
    ]);
    assert!(res_bed.status.success(), "all-female BED failed: {}", String::from_utf8_lossy(&res_bed.stderr));
    let af_bed_codes = parse_bed_codes(&af_bed.with_extension("bed"), 12, 6);
    for row in af_bed_codes.iter().take(8).skip(4) {
        assert!(row.iter().all(|&c| c == 0b01), "all-female BED chrY row not all missing");
    }

    let af_pgen = tmp.path().join("af_gt_ref.pgen");
    let res_pgen = run_beaglers(&[
        "--gt", af_gt.to_str().unwrap(),
        "--ref", af_ref.to_str().unwrap(),
        "--haploid-contigs", "chrX:200001-600000,chrY,chrM",
        "--sex-map", af_sex.to_str().unwrap(),
        "--out-format", "pgen-dosages",
        "--threads", "2", "--seed", "9",
        "--out", af_pgen.to_str().unwrap(),
    ]);
    assert!(res_pgen.status.success(), "all-female PGEN failed: {}", String::from_utf8_lossy(&res_pgen.stderr));
    let (af_pgt, af_pds) = parse_pgen_codes_and_dosages(&af_pgen, 12, 6);
    let af_pds = af_pds.expect("dosages");
    for r in 4..8 {
        assert!(af_pgt[r].iter().all(|&c| c == 0b11));
        assert!(af_pds[r].iter().all(|&d| d == 0xFFFF));
    }
}
