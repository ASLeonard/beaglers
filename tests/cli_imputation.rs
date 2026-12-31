use beaglers::io::{BcfTargetReader, PlinkBedReader, TargetRecordIter, VcfTargetReader};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture(name: &str) -> PathBuf {
    workspace_root().join("tests").join("fixtures").join(name)
}

fn beaglers_bin() -> &'static str {
    env!("CARGO_BIN_EXE_beaglers")
}

fn run_beaglers(args: &[&str]) -> std::process::Output {
    Command::new(beaglers_bin())
        .args(args)
        .output()
        .expect("failed to spawn beaglers binary")
}

fn read_vcf_positions_and_dosages(path: &Path) -> (Vec<(u32, String)>, Vec<f64>) {
    let mut reader = VcfTargetReader::open(path).expect("open output vcf");
    let gt = reader.read_all().expect("read_all output vcf");
    let n_markers = gt.n_markers();
    let n_samples = gt.n_samples();
    let mut markers = Vec::with_capacity(n_markers);
    let mut dosages = Vec::with_capacity(n_markers * n_samples);
    for m in 0..n_markers {
        markers.push((gt.markers().pos(m), gt.markers().id(m).to_owned()));
        for s in 0..n_samples {
            assert!(gt.is_phased(m, s), "expected phased genotype at m={m}, s={s}");
            let a1 = gt.allele(m, 2 * s);
            let a2 = gt.allele(m, 2 * s + 1);
            assert!(a1 >= 0 && a2 >= 0, "unexpected missing allele at m={m}, s={s}");
            let d1 = if a1 > 0 { 1.0 } else { 0.0 };
            let d2 = if a2 > 0 { 1.0 } else { 0.0 };
            dosages.push(d1 + d2);
        }
    }
    (markers, dosages)
}

fn pearson_r2(xs: &[f64], ys: &[f64]) -> f64 {
    assert_eq!(xs.len(), ys.len());
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        num += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    let r = num / (vx.sqrt() * vy.sqrt());
    r * r
}

#[test]
fn vcf_to_vcf_single_and_multi_window_imputation() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    let out_single = tmp.path().join("single");
    let out_mw = tmp.path().join("multi");

    let res1 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_single.to_str().unwrap(),
        "--out-format",
        "vcf",
        "--ap",
        "--gp",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        res1.status.success(),
        "single-window failed: {}",
        String::from_utf8_lossy(&res1.stderr)
    );
    assert!(
        String::from_utf8_lossy(&res1.stderr).contains("seed=12345"),
        "expected startup log to report explicit seed=12345, got: {}",
        String::from_utf8_lossy(&res1.stderr)
    );

    let res2 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_mw.to_str().unwrap(),
        "--window",
        "1.5",
        "--overlap",
        "0.4",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        res2.status.success(),
        "multi-window failed: {}",
        String::from_utf8_lossy(&res2.stderr)
    );

    let vcf_single = tmp.path().join("single.vcf.gz");
    let vcf_mw = tmp.path().join("multi.vcf.gz");
    assert!(vcf_single.exists());
    assert!(vcf_mw.exists());

    let (m_single, d_single) = read_vcf_positions_and_dosages(&vcf_single);
    let (m_mw, d_mw) = read_vcf_positions_and_dosages(&vcf_mw);
    let (m_truth, d_truth) = read_vcf_positions_and_dosages(&truth);

    assert_eq!(m_single.len(), 600);
    assert_eq!(m_mw.len(), 600);
    assert_eq!(m_single, m_truth);
    assert_eq!(m_mw, m_truth);

    let r2_single_vs_truth = pearson_r2(&d_single, &d_truth);
    let r2_mw_vs_truth = pearson_r2(&d_mw, &d_truth);
    let r2_single_vs_mw = pearson_r2(&d_single, &d_mw);
    assert!(
        r2_single_vs_truth > 0.80,
        "unexpectedly low truth r2: {r2_single_vs_truth}"
    );
    assert!(
        r2_mw_vs_truth > 0.80,
        "unexpectedly low multi-window truth r2: {r2_mw_vs_truth}"
    );
    assert!(
        r2_single_vs_mw > 0.97,
        "single vs multi-window splice divergence: {r2_single_vs_mw}"
    );
}

#[test]
fn vcf_to_bed_qc_filtering_and_hardcall_thresh_and_multiallelic_split() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    let out_raw = tmp.path().join("bed_raw");
    let out_qc = tmp.path().join("bed_qc");
    let out_split = tmp.path().join("bed_split");

    let r_raw = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_raw.to_str().unwrap(),
        "--out-format",
        "bed",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_raw.status.success(),
        "bed raw failed: {}",
        String::from_utf8_lossy(&r_raw.stderr)
    );

    let r_qc = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_qc.to_str().unwrap(),
        "--out-format",
        "bed",
        "--min-dr2",
        "0.3",
        "--min-maf",
        "0.01",
        "--hardcall-thresh",
        "0.9",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_qc.status.success(),
        "bed qc failed: {}",
        String::from_utf8_lossy(&r_qc.stderr)
    );

    let r_split = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_split.to_str().unwrap(),
        "--out-format",
        "bed",
        "--bed-multiallelic",
        "split",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_split.status.success(),
        "bed split failed: {}",
        String::from_utf8_lossy(&r_split.stderr)
    );

    let raw_reader = PlinkBedReader::open(&out_raw).unwrap();
    assert_eq!(raw_reader.n_markers(), 588);

    let split_reader = PlinkBedReader::open(&out_split).unwrap();
    assert_eq!(split_reader.n_markers(), 612);

    let mut qc_reader = PlinkBedReader::open(&out_qc).unwrap();
    let qc_gt = qc_reader.read_all().unwrap();
    let dr2_tsv = fs::read_to_string(tmp.path().join("bed_qc.dr2.tsv")).unwrap();
    let dr2_lines: Vec<&str> = dr2_tsv.lines().collect();
    assert_eq!(dr2_lines[0], "CHROM\tPOS\tID\tREF\tALT\tAF\tDR2\tIMP");
    let n_qc_sites = dr2_lines.len() - 1;
    assert!(n_qc_sites < 588 && n_qc_sites > 400);
    assert_eq!(qc_gt.n_markers(), n_qc_sites);

    for line in &dr2_lines[1..] {
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 8);
        let af: f32 = cols[5].parse().unwrap();
        let dr2: f32 = cols[6].parse().unwrap();
        let maf = af.min(1.0 - af);
        assert!(dr2 >= 0.3, "DR2 below threshold: {dr2}");
        assert!(maf >= 0.01 - 1e-4, "MAF below threshold: {maf}");
    }

    // Verify --hardcall-thresh 0.9 introduced missing calls (allele == -1)
    let mut missing_calls = 0usize;
    for m in 0..qc_gt.n_markers() {
        for h in 0..qc_gt.n_haps() {
            if qc_gt.allele(m, h) < 0 {
                missing_calls += 1;
            }
        }
    }
    assert!(
        missing_calls > 0,
        "expected missing hardcalls under --hardcall-thresh 0.9"
    );
}

#[test]
fn bed_to_bed_and_dr2_tsv_with_reconciliation_and_qc() {
    let tmp = TempDir::new().unwrap();
    let bed_in = fixture("targ_chr22_plink");
    let bref = fixture("ref_chr22.bref3");
    let out_bed = tmp.path().join("from_bed");

    // Omit --map so PlinkBedReader's .bim genetic map fallback is exercised too.
    let res = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--allow-strand-flip",
        "--out",
        out_bed.to_str().unwrap(),
        "--out-format",
        "bed",
        "--min-dr2",
        "0.2",
        "--nthreads",
        "2",
    ]);
    assert!(
        res.status.success(),
        "BED -> BED failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(
        String::from_utf8_lossy(&res.stderr).contains("seed="),
        "expected startup log to report device-chosen seed=, got: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    assert!(tmp.path().join("from_bed.bed").exists());
    assert!(tmp.path().join("from_bed.bim").exists());
    assert!(tmp.path().join("from_bed.fam").exists());
    assert!(tmp.path().join("from_bed.dr2.tsv").exists());

    let reader = PlinkBedReader::open(&out_bed).unwrap();
    assert_eq!(reader.samples().len(), 40);
    assert!(reader.n_markers() > 0 && reader.n_markers() <= 588);

    let dr2_tsv = fs::read_to_string(tmp.path().join("from_bed.dr2.tsv")).unwrap();
    let rows: Vec<&str> = dr2_tsv.lines().skip(1).collect();
    assert_eq!(rows.len(), reader.n_markers());
    for row in rows {
        let cols: Vec<&str> = row.split('\t').collect();
        let dr2: f32 = cols[6].parse().unwrap();
        assert!(dr2 >= 0.2, "expected DR2 >= 0.2, got {dr2}");
    }
}

#[test]
fn unphased_vcf_phase_and_impute_single_and_multi_window() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_unphased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    let out_single = tmp.path().join("unphased_single");
    let out_mw = tmp.path().join("unphased_mw");

    let r1 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_single.to_str().unwrap(),
        "--out-format",
        "vcf",
        "--nthreads",
        "2",
    ]);
    assert!(
        r1.status.success(),
        "unphased single-window failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_mw.to_str().unwrap(),
        "--out-format",
        "vcf",
        "--window",
        "1.5",
        "--overlap",
        "0.4",
        "--threads",
        "2",
    ]);
    assert!(
        r2.status.success(),
        "unphased multi-window failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let (m_s, d_s) = read_vcf_positions_and_dosages(&tmp.path().join("unphased_single.vcf.gz"));
    let (m_mw, d_mw) = read_vcf_positions_and_dosages(&tmp.path().join("unphased_mw.vcf.gz"));
    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);

    assert_eq!(m_s.len(), 600);
    assert_eq!(m_mw.len(), 600);
    assert_eq!(m_s, m_t);
    assert_eq!(m_mw, m_t);

    let r2_s = pearson_r2(&d_s, &d_t);
    let r2_mw = pearson_r2(&d_mw, &d_t);
    assert!(r2_s > 0.80, "unphased single-window truth r2 too low: {r2_s}");
    assert!(r2_mw > 0.80, "unphased multi-window truth r2 too low: {r2_mw}");
}

#[test]
fn unphased_bed_phase_and_impute_to_vcf_and_bed_qc() {
    let tmp = TempDir::new().unwrap();
    let bed_in = fixture("targ_chr22_plink");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    let out_vcf = tmp.path().join("bed_to_vcf");
    let out_bed = tmp.path().join("bed_to_bed_qc");
    let out_flip = tmp.path().join("bed_to_bed_flip");

    let r_vcf = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_vcf.to_str().unwrap(),
        "--out-format",
        "vcf",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_vcf.status.success(),
        "BED -> VCF failed: {}",
        String::from_utf8_lossy(&r_vcf.stderr)
    );

    let (m_v, d_v) = read_vcf_positions_and_dosages(&tmp.path().join("bed_to_vcf.vcf.gz"));
    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);
    assert_eq!(m_v.len(), 600);
    assert_eq!(m_v, m_t);
    let r2 = pearson_r2(&d_v, &d_t);
    assert!(r2 > 0.80, "BED -> VCF truth r2 too low: {r2}");

    let r_bed = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_bed.to_str().unwrap(),
        "--out-format",
        "bed",
        "--min-dr2",
        "0.3",
        "--min-maf",
        "0.01",
        "--hardcall-thresh",
        "0.9",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_bed.status.success(),
        "BED -> BED QC failed: {}",
        String::from_utf8_lossy(&r_bed.stderr)
    );

    let mut reader = PlinkBedReader::open(&out_bed).unwrap();
    let gt = reader.read_all().unwrap();
    let dr2_tsv = fs::read_to_string(tmp.path().join("bed_to_bed_qc.dr2.tsv")).unwrap();
    let rows: Vec<&str> = dr2_tsv.lines().skip(1).collect();
    assert_eq!(rows.len(), gt.n_markers());
    assert!(gt.n_markers() > 300 && gt.n_markers() < 588);
    for row in rows {
        let cols: Vec<&str> = row.split('\t').collect();
        let af: f32 = cols[5].parse().unwrap();
        let dr2: f32 = cols[6].parse().unwrap();
        assert!(dr2 >= 0.3);
        assert!(af.min(1.0 - af) >= 0.01 - 1e-4);
    }

    // Exercise --allow-strand-flip reconciliation + BED output
    let r_flip = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--allow-strand-flip",
        "--out",
        out_flip.to_str().unwrap(),
        "--out-format",
        "bed",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_flip.status.success(),
        "BED -> BED (allow-strand-flip) failed: {}",
        String::from_utf8_lossy(&r_flip.stderr)
    );
    let flip_reader = PlinkBedReader::open(&out_flip).unwrap();
    assert_eq!(flip_reader.n_markers(), 588);
}

#[test]
fn reference_free_and_impute_false_phasing() {
    let tmp = TempDir::new().unwrap();
    let unphased = fixture("targ_chr22_unphased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    let out_reffree = tmp.path().join("ref_free_mw");
    let r1 = run_beaglers(&[
        "--gt",
        unphased.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_reffree.to_str().unwrap(),
        "--window",
        "1.5",
        "--overlap",
        "0.4",
        "--threads",
        "2",
    ]);
    assert!(
        r1.status.success(),
        "ref-free phasing failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let (m1, _) = read_vcf_positions_and_dosages(&tmp.path().join("ref_free_mw.vcf.gz"));
    assert_eq!(m1.len(), 200);

    let out_noimp = tmp.path().join("ref_guided_noimp");
    let r2 = run_beaglers(&[
        "--gt",
        unphased.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--no-impute",
        "--out",
        out_noimp.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        r2.status.success(),
        "ref-guided --no-impute failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let (m2, _) = read_vcf_positions_and_dosages(&tmp.path().join("ref_guided_noimp.vcf.gz"));
    assert_eq!(m2.len(), 200);
}

#[test]
fn rejects_invalid_cli_arguments() {
    let tmp = TempDir::new().unwrap();
    let phased = fixture("targ_chr22_phased.vcf.gz");
    let bed = fixture("targ_chr22_plink");
    let bref = fixture("ref_chr22.bref3");

    let out1 = tmp.path().join("bad1");
    let r1 = run_beaglers(&[
        "--gt",
        phased.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--out",
        out1.to_str().unwrap(),
        "--window",
        "1.0",
        "--overlap",
        "1.0",
    ]);
    assert!(!r1.status.success(), "expected invalid window/overlap ratio to fail");

    let r2 = run_beaglers(&["--gt", phased.to_str().unwrap()]);
    assert!(!r2.status.success(), "expected missing --out to fail");

    let out3 = tmp.path().join("bad3");
    let r3 = run_beaglers(&[
        "--gt",
        phased.to_str().unwrap(),
        "--bed",
        bed.to_str().unwrap(),
        "--out",
        out3.to_str().unwrap(),
    ]);
    assert!(!r3.status.success(), "expected both --gt and --bed to fail");

    let r4 = run_beaglers(&[
        "--gt",
        phased.to_str().unwrap(),
        "--out",
        out3.to_str().unwrap(),
        "--ne",
        "0",
    ]);
    assert!(!r4.status.success(), "expected --ne 0 to fail");

    let help = run_beaglers(&["--help"]);
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    assert!(help_text.contains("--ne <FLOAT>"));
    assert!(help_text.contains("--seed <UINT>"));
    assert!(!help_text.contains("[default: 42]"));
    assert!(help_text.contains("Population & Model"));
}

#[test]
fn gl_reference_free_and_multi_window_calling() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    let out_single = tmp.path().join("gl_reffree");
    let out_mw = tmp.path().join("gl_reffree_mw");

    let r1 = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_single.to_str().unwrap(),
        "--nthreads",
        "2",
    ]);
    assert!(
        r1.status.success(),
        "ref-free GL failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--gl-window",
        "140",
        "--gl-overlap",
        "25",
        "--out",
        out_mw.to_str().unwrap(),
        "--nthreads",
        "2",
    ]);
    assert!(
        r2.status.success(),
        "multi-window ref-free GL failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let (m1, d1) = read_vcf_positions_and_dosages(&tmp.path().join("gl_reffree.vcf.gz"));
    let (m2, d2) = read_vcf_positions_and_dosages(&tmp.path().join("gl_reffree_mw.vcf.gz"));
    assert_eq!(m1.len(), 250);
    assert_eq!(m2, m1);

    // Compare overlapping 250 markers against truth
    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);
    let mut truth_sub = Vec::with_capacity(d1.len());
    let n_samples = 40usize;
    let mut ti = 0usize;
    for &(pos, _) in &m1 {
        while m_t[ti].0 != pos {
            ti += 1;
        }
        truth_sub.extend_from_slice(&d_t[ti * n_samples..(ti + 1) * n_samples]);
    }
    let r2_single = pearson_r2(&d1, &truth_sub);
    let r2_mw = pearson_r2(&d2, &truth_sub);
    assert!(r2_single > 0.88, "ref-free GL truth r2 too low: {r2_single}");
    assert!(r2_mw > 0.85, "multi-window ref-free GL truth r2 too low: {r2_mw}");
}

#[test]
fn gl_ref_guided_no_impute_and_impute_to_vcf_and_bed() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let ref_vcf = fixture("ref_chr22.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    let out_noimp = tmp.path().join("gl_ref_noimp");
    let r_noimp = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--ref",
        ref_vcf.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--no-impute",
        "--out",
        out_noimp.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        r_noimp.status.success(),
        "ref-guided GL --no-impute failed: {}",
        String::from_utf8_lossy(&r_noimp.stderr)
    );
    let (m_noimp, _) = read_vcf_positions_and_dosages(&tmp.path().join("gl_ref_noimp.vcf.gz"));
    assert_eq!(m_noimp.len(), 250);

    let out_imp_vcf = tmp.path().join("gl_ref_imp_vcf");
    let r_imp_vcf = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_imp_vcf.to_str().unwrap(),
        "--out-format",
        "vcf",
        "--ne",
        "500",
        "--threads",
        "2",
    ]);
    assert!(
        r_imp_vcf.status.success(),
        "ref-guided GL impute VCF failed: {}",
        String::from_utf8_lossy(&r_imp_vcf.stderr)
    );
    let (m_vcf, d_vcf) = read_vcf_positions_and_dosages(&tmp.path().join("gl_ref_imp_vcf.vcf.gz"));
    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);
    assert_eq!(m_vcf.len(), 600);
    assert_eq!(m_vcf, m_t);
    let r2_vcf = pearson_r2(&d_vcf, &d_t);
    assert!(r2_vcf > 0.80, "GL+ImpLS VCF truth r2 too low: {r2_vcf}");

    let out_imp_bed = tmp.path().join("gl_ref_imp_bed");
    let r_imp_bed = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_imp_bed.to_str().unwrap(),
        "--out-format",
        "bed",
        "--min-dr2",
        "0.3",
        "--min-maf",
        "0.01",
        "--hardcall-thresh",
        "0.9",
        "--threads",
        "2",
    ]);
    assert!(
        r_imp_bed.status.success(),
        "ref-guided GL impute BED failed: {}",
        String::from_utf8_lossy(&r_imp_bed.stderr)
    );
    let bed_reader = PlinkBedReader::open(&out_imp_bed).unwrap();
    let dr2_tsv = fs::read_to_string(tmp.path().join("gl_ref_imp_bed.dr2.tsv")).unwrap();
    let rows: Vec<&str> = dr2_tsv.lines().skip(1).collect();
    assert_eq!(rows.len(), bed_reader.n_markers());
    assert!(bed_reader.n_markers() > 300 && bed_reader.n_markers() < 588);

    let out_dag = tmp.path().join("gl_ref_dag");
    let r_dag = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--gl-ref-dag",
        "--sample-chunk",
        "20",
        "--out",
        out_dag.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        r_dag.status.success(),
        "--gl-ref-dag failed: {}",
        String::from_utf8_lossy(&r_dag.stderr)
    );
    let (m_dag, _) = read_vcf_positions_and_dosages(&tmp.path().join("gl_ref_dag.vcf.gz"));
    assert_eq!(m_dag.len(), 600);
}

#[test]
fn sample_chunk_15_bed_byte_identical_to_unchunked() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    let out_full = tmp.path().join("full");
    let out_chunk = tmp.path().join("chunk15");

    let r_full = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_full.to_str().unwrap(),
        "--out-format",
        "bed",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_full.status.success(),
        "unchunked BED failed: {}",
        String::from_utf8_lossy(&r_full.stderr)
    );

    let r_chunk = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_chunk.to_str().unwrap(),
        "--out-format",
        "bed",
        "--sample-chunk",
        "15",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_chunk.status.success(),
        "chunked BED failed: {}",
        String::from_utf8_lossy(&r_chunk.stderr)
    );

    assert_eq!(
        fs::read(tmp.path().join("full.bed")).unwrap(),
        fs::read(tmp.path().join("chunk15.bed")).unwrap(),
        ".bed must be byte-identical under --sample-chunk 15"
    );
    assert_eq!(
        fs::read(tmp.path().join("full.bim")).unwrap(),
        fs::read(tmp.path().join("chunk15.bim")).unwrap(),
        ".bim must be byte-identical under --sample-chunk 15"
    );
    assert_eq!(
        fs::read(tmp.path().join("full.fam")).unwrap(),
        fs::read(tmp.path().join("chunk15.fam")).unwrap(),
        ".fam must be byte-identical under --sample-chunk 15"
    );
    assert_eq!(
        fs::read(tmp.path().join("full.dr2.tsv")).unwrap(),
        fs::read(tmp.path().join("chunk15.dr2.tsv")).unwrap(),
        ".dr2.tsv must be byte-identical under --sample-chunk 15"
    );
}

#[test]
fn sample_chunk_15_qc_bed_vcf_and_pgen_integration() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. BED with QC filters + hardcall_thresh
    let out_qc_full = tmp.path().join("qc_full");
    let out_qc_chunk = tmp.path().join("qc_chunk15");
    for (out, chunk) in [(&out_qc_full, None), (&out_qc_chunk, Some("15"))] {
        let mut args = vec![
            "--gt",
            gt.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "bed",
            "--min-dr2",
            "0.2",
            "--min-maf",
            "0.01",
            "--hardcall-thresh",
            "0.9",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if let Some(c) = chunk {
            args.push("--sample-chunk");
            args.push(c);
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "BED QC run failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    assert_eq!(
        fs::read(tmp.path().join("qc_full.bed")).unwrap(),
        fs::read(tmp.path().join("qc_chunk15.bed")).unwrap()
    );
    assert_eq!(
        fs::read(tmp.path().join("qc_full.bim")).unwrap(),
        fs::read(tmp.path().join("qc_chunk15.bim")).unwrap()
    );

    // 2. VCF chunked vs unchunked
    let out_vcf_full = tmp.path().join("vcf_full");
    let out_vcf_chunk = tmp.path().join("vcf_chunk15");
    for (out, chunk) in [(&out_vcf_full, None), (&out_vcf_chunk, Some("15"))] {
        let mut args = vec![
            "--gt",
            gt.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "vcf",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if let Some(c) = chunk {
            args.push("--sample-chunk");
            args.push(c);
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "VCF run failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let (m_vf, d_vf) = read_vcf_positions_and_dosages(&tmp.path().join("vcf_full.vcf.gz"));
    let (m_vc, d_vc) = read_vcf_positions_and_dosages(&tmp.path().join("vcf_chunk15.vcf.gz"));
    assert_eq!(m_vf, m_vc);
    assert_eq!(d_vf, d_vc);

    // 3. PGEN with --pgen-dosages chunked vs unchunked (sparse mode 0x10)
    let out_pgen_full = tmp.path().join("pgen_full");
    let out_pgen_chunk = tmp.path().join("pgen_chunk15");
    for (out, chunk) in [(&out_pgen_full, None), (&out_pgen_chunk, Some("15"))] {
        let mut args = vec![
            "--gt",
            gt.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "pgen",
            "--pgen-dosages",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if let Some(c) = chunk {
            args.push("--sample-chunk");
            args.push(c);
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "PGEN dosage run failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let pgen_bytes = fs::read(tmp.path().join("pgen_full.pgen")).unwrap();
    assert_eq!(&pgen_bytes[0..3], &[0x6c, 0x1b, 0x10]);
    let n_vars = u32::from_le_bytes(pgen_bytes[3..7].try_into().unwrap()) as usize;
    let n_samp = u32::from_le_bytes(pgen_bytes[7..11].try_into().unwrap()) as usize;
    assert_eq!(n_samp, 40);
    assert!(n_vars > 500 && n_vars <= 600);
    // Verify sparse compression shrinks below unconditional dense mode-0x10 size.
    let dense_expected = 12 + 8 + 5 * n_vars + n_vars * (n_samp.div_ceil(4) + n_samp * 2);
    assert!(
        pgen_bytes.len() < dense_expected,
        "expected sparse PGEN ({}) < dense ({})",
        pgen_bytes.len(),
        dense_expected
    );
    assert_eq!(
        pgen_bytes,
        fs::read(tmp.path().join("pgen_chunk15.pgen")).unwrap(),
        ".pgen must be byte-identical under --sample-chunk 15"
    );
    assert_eq!(
        fs::read(tmp.path().join("pgen_full.pvar")).unwrap(),
        fs::read(tmp.path().join("pgen_chunk15.pvar")).unwrap()
    );
    assert_eq!(
        fs::read(tmp.path().join("pgen_full.psam")).unwrap(),
        fs::read(tmp.path().join("pgen_chunk15.psam")).unwrap()
    );
}

#[test]
fn pgen_default_hardcall_mode_02_dosages_flag_and_chunked_byte_identical() {
    let tmp = TempDir::new().unwrap();
    let bed_in = fixture("targ_chr22_plink");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. Removed --pgen-hardcall flag must be rejected
    let r_removed = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--out",
        tmp.path().join("bad").to_str().unwrap(),
        "--pgen-hardcall",
    ]);
    assert!(!r_removed.status.success());

    // 2. Default --out-format pgen (and extension .pgen) from PLINK1 .bed emits mode 0x02 directly
    let out_dir_direct = tmp.path().join("direct_out");
    fs::create_dir_all(&out_dir_direct).unwrap();
    let out_hc = out_dir_direct.join("hc_default");
    let r_hc = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_hc.to_str().unwrap(),
        "--out-format",
        "pgen",
        "--allow-strand-flip",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_hc.status.success(),
        "default pgen failed: {}",
        String::from_utf8_lossy(&r_hc.stderr)
    );

    let mut entries: Vec<String> = fs::read_dir(&out_dir_direct)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    entries.sort();
    assert_eq!(entries, vec!["hc_default.pgen", "hc_default.psam", "hc_default.pvar"]);

    let pgen_hc_bytes = fs::read(out_hc.with_extension("pgen")).unwrap();
    assert_eq!(&pgen_hc_bytes[0..3], &[0x6c, 0x1b, 0x02]);
    assert_eq!(pgen_hc_bytes[11], 0x00);
    let n_vars = u32::from_le_bytes(pgen_hc_bytes[3..7].try_into().unwrap()) as usize;
    let n_samp = u32::from_le_bytes(pgen_hc_bytes[7..11].try_into().unwrap()) as usize;
    assert_eq!(n_samp, 40);
    assert!(n_vars > 500 && n_vars <= 600);
    assert_eq!(pgen_hc_bytes.len(), 12 + n_vars * n_samp.div_ceil(4));

    let pvar_hc = fs::read_to_string(out_hc.with_extension("pvar")).unwrap();
    assert!(pvar_hc.contains("#CHROM\tPOS\tID\tREF\tALT\tINFO"));
    assert!(pvar_hc.contains(";IMP"));
    let psam_hc = fs::read_to_string(out_hc.with_extension("psam")).unwrap();
    assert!(psam_hc.contains("#FID\tIID\tPAT\tMAT\tSEX"));

    // 3. --out hc_ext.pgen without --out-format infers default mode 0x02 identical output
    let out_ext = tmp.path().join("hc_ext.pgen");
    let r_ext = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_ext.to_str().unwrap(),
        "--allow-strand-flip",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(r_ext.status.success());
    assert_eq!(pgen_hc_bytes, fs::read(&out_ext).unwrap());

    // 4. --out ds.pgen --pgen-dosages matches -F pgen-dosages (mode 0x10)
    let out_ds_flag = tmp.path().join("ds_flag.pgen");
    let out_ds_fmt = tmp.path().join("ds_fmt");
    let r_ds1 = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_ds_flag.to_str().unwrap(),
        "--pgen-dosages",
        "--allow-strand-flip",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(r_ds1.status.success());
    let r_ds2 = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_ds_fmt.to_str().unwrap(),
        "--out-format",
        "pgen-dosages",
        "--allow-strand-flip",
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(r_ds2.status.success());
    let ds_bytes = fs::read(&out_ds_flag).unwrap();
    assert_eq!(&ds_bytes[0..3], &[0x6c, 0x1b, 0x10]);
    assert_eq!(ds_bytes, fs::read(out_ds_fmt.with_extension("pgen")).unwrap());

    // 5. --sample-chunk 15 with custom --tmp-dir from PLINK1 .bed
    let custom_tmp = tmp.path().join("scratch_shards");
    let out_chunk = tmp.path().join("hc_chunk15");
    let r_chunk = run_beaglers(&[
        "--bed",
        bed_in.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_chunk.to_str().unwrap(),
        "--out-format",
        "pgen",
        "--allow-strand-flip",
        "--sample-chunk",
        "15",
        "--tmp-dir",
        custom_tmp.to_str().unwrap(),
        "--seed",
        "12345",
        "--nthreads",
        "2",
    ]);
    assert!(
        r_chunk.status.success(),
        "chunked bed->pgen failed: {}",
        String::from_utf8_lossy(&r_chunk.stderr)
    );
    assert!(custom_tmp.exists());
    let bed_chunk_bytes = fs::read(out_chunk.with_extension("pgen")).unwrap();
    assert_eq!(&bed_chunk_bytes[0..12], &pgen_hc_bytes[0..12]);
    assert_eq!(bed_chunk_bytes.len(), pgen_hc_bytes.len());
    assert_eq!(psam_hc, fs::read_to_string(out_chunk.with_extension("psam")).unwrap());

    // 6. Byte-identical mode 0x02 .pgen / .pvar / .psam under --sample-chunk 15 + --tmp-dir on phased --gt
    let gt_phased = fixture("targ_chr22_phased.vcf.gz");
    let phased_full = tmp.path().join("phased_pgen_full");
    let phased_chunk = tmp.path().join("phased_pgen_chunk15");
    for (out, chunk) in [(&phased_full, None), (&phased_chunk, Some("15"))] {
        let mut args = vec![
            "--gt",
            gt_phased.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "pgen",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if let Some(c) = chunk {
            args.push("--sample-chunk");
            args.push(c);
            args.push("--tmp-dir");
            args.push(custom_tmp.to_str().unwrap());
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "phased pgen run failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let phased_full_bytes = fs::read(phased_full.with_extension("pgen")).unwrap();
    assert_eq!(&phased_full_bytes[0..3], &[0x6c, 0x1b, 0x02]);
    assert_eq!(
        phased_full_bytes,
        fs::read(phased_chunk.with_extension("pgen")).unwrap(),
        "chunked mode 0x02 .pgen must be byte-identical to unchunked"
    );
    assert_eq!(
        fs::read(phased_full.with_extension("pvar")).unwrap(),
        fs::read(phased_chunk.with_extension("pvar")).unwrap(),
        "chunked mode 0x02 .pvar must be byte-identical to unchunked"
    );
    assert_eq!(
        fs::read(phased_full.with_extension("psam")).unwrap(),
        fs::read(phased_chunk.with_extension("psam")).unwrap(),
        "chunked mode 0x02 .psam must be byte-identical to unchunked"
    );
}

#[test]
fn direct_io_bed_to_pgen_and_vcf_byte_identical_to_buffered() {
    let tmp = TempDir::new().unwrap();
    let bed_in = fixture("targ_chr22_plink");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. BED -> PGEN mode 0x02 under buffered vs --direct-io --io-buffer-mb 1
    let buf_pgen = tmp.path().join("buf_gt");
    let dir_pgen = tmp.path().join("dir_gt");
    for (out, direct) in [(&buf_pgen, false), (&dir_pgen, true)] {
        let mut args = vec![
            "--bed",
            bed_in.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "pgen",
            "--allow-strand-flip",
            "--io-buffer-mb",
            "1",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if direct {
            args.push("--direct-io");
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "pgen direct={direct} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    assert_eq!(
        fs::read(buf_pgen.with_extension("pgen")).unwrap(),
        fs::read(dir_pgen.with_extension("pgen")).unwrap(),
        "--direct-io mode 0x02 .pgen must be byte-identical to buffered"
    );
    assert_eq!(
        fs::read(buf_pgen.with_extension("pvar")).unwrap(),
        fs::read(dir_pgen.with_extension("pvar")).unwrap()
    );
    assert_eq!(
        fs::read(buf_pgen.with_extension("psam")).unwrap(),
        fs::read(dir_pgen.with_extension("psam")).unwrap()
    );

    // 2. VCF -> VCF.GZ under buffered vs --direct-io --io-buffer-mb 1
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let buf_vcf = tmp.path().join("buf_vcf");
    let dir_vcf = tmp.path().join("dir_vcf");
    for (out, direct) in [(&buf_vcf, false), (&dir_vcf, true)] {
        let mut args = vec![
            "--gt",
            gt.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "vcf",
            "--io-buffer-mb",
            "1",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ];
        if direct {
            args.push("--direct-io");
        }
        let r = run_beaglers(&args);
        assert!(
            r.status.success(),
            "vcf direct={direct} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let (m_buf, d_buf) = read_vcf_positions_and_dosages(&tmp.path().join("buf_vcf.vcf.gz"));
    let (m_dir, d_dir) = read_vcf_positions_and_dosages(&tmp.path().join("dir_vcf.vcf.gz"));
    assert_eq!(m_buf, m_dir);
    assert_eq!(d_buf, d_dir);
}

fn find_cli_tool(name: &str) -> PathBuf {
    let hb = PathBuf::from("/opt/homebrew/bin").join(name);
    if hb.exists() {
        hb
    } else {
        PathBuf::from(name)
    }
}

#[test]
fn vcf_and_bcf_indexing_tbi_csi_and_tabix_bcftools_interop() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. Default VCF -> .vcf.gz + .tbi
    let out_tbi = tmp.path().join("out_tbi");
    let r_tbi = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_tbi.to_str().unwrap(),
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r_tbi.status.success(),
        "default VCF failed: {}",
        String::from_utf8_lossy(&r_tbi.stderr)
    );
    let vcf_tbi = tmp.path().join("out_tbi.vcf.gz");
    assert!(vcf_tbi.exists());
    assert!(tmp.path().join("out_tbi.vcf.gz.tbi").exists());
    assert!(!tmp.path().join("out_tbi.vcf.gz.csi").exists());

    // 2. --csi VCF -> .vcf.gz + .csi
    let out_csi = tmp.path().join("out_csi");
    let r_csi = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_csi.to_str().unwrap(),
        "--csi",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r_csi.status.success(),
        "--csi VCF failed: {}",
        String::from_utf8_lossy(&r_csi.stderr)
    );
    let vcf_csi = tmp.path().join("out_csi.vcf.gz");
    assert!(vcf_csi.exists());
    assert!(tmp.path().join("out_csi.vcf.gz.csi").exists());
    assert!(!tmp.path().join("out_csi.vcf.gz.tbi").exists());

    // 3. --no-index VCF -> neither .tbi nor .csi
    let out_ni = tmp.path().join("out_ni");
    let r_ni = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_ni.to_str().unwrap(),
        "--no-index",
        "--threads",
        "2",
    ]);
    assert!(r_ni.status.success());
    assert!(tmp.path().join("out_ni.vcf.gz").exists());
    assert!(!tmp.path().join("out_ni.vcf.gz.tbi").exists());
    assert!(!tmp.path().join("out_ni.vcf.gz.csi").exists());

    // 4. BCF output via `-o <prefix>.bcf` auto-detection (with --ap --gp) -> .bcf + .bcf.csi
    let out_bcf_arg = tmp.path().join("out_auto.bcf");
    let r_bcf = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_bcf_arg.to_str().unwrap(),
        "--ap",
        "--gp",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r_bcf.status.success(),
        "auto BCF failed: {}",
        String::from_utf8_lossy(&r_bcf.stderr)
    );
    assert!(out_bcf_arg.exists());
    assert!(tmp.path().join("out_auto.bcf.csi").exists());
    assert!(!tmp.path().join("out_auto.bcf.tbi").exists());

    // Round-trip BCF via BcfTargetReader and verify exact marker + genotype match vs VCF
    let mut bcf_reader = BcfTargetReader::open(&out_bcf_arg).expect("open output bcf");
    let bcf_gt = bcf_reader.read_all().expect("read_all output bcf");
    assert_eq!(bcf_gt.n_markers(), 600);
    let mut vcf_reader = VcfTargetReader::open(&vcf_tbi).expect("open output vcf");
    let vcf_gt = vcf_reader.read_all().expect("read_all output vcf");
    assert_eq!(bcf_gt.n_samples(), vcf_gt.n_samples());
    for m in 0..600 {
        assert_eq!(bcf_gt.markers().pos(m), vcf_gt.markers().pos(m));
        assert_eq!(bcf_gt.markers().id(m), vcf_gt.markers().id(m));
        for h in 0..bcf_gt.n_haps() {
            assert_eq!(bcf_gt.allele(m, h), vcf_gt.allele(m, h));
        }
    }

    // 5. BCF with --out-format bcf --no-index
    let out_bcf_ni = tmp.path().join("out_bcf_ni");
    let r_bcf_ni = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_bcf_ni.to_str().unwrap(),
        "--out-format",
        "bcf",
        "--no-index",
        "--threads",
        "2",
    ]);
    assert!(r_bcf_ni.status.success());
    assert!(tmp.path().join("out_bcf_ni.bcf").exists());
    assert!(!tmp.path().join("out_bcf_ni.bcf.csi").exists());

    // 6. --sample-chunk 15 with --out-format bcf produces matching BCF + .bcf.csi
    let out_bcf_chunk = tmp.path().join("out_bcf_chunk");
    let r_bcf_chunk = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_bcf_chunk.to_str().unwrap(),
        "--out-format",
        "bcf",
        "--ap",
        "--gp",
        "--sample-chunk",
        "15",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r_bcf_chunk.status.success(),
        "chunked BCF failed: {}",
        String::from_utf8_lossy(&r_bcf_chunk.stderr)
    );
    let bcf_chunk_path = tmp.path().join("out_bcf_chunk.bcf");
    assert!(bcf_chunk_path.exists());
    assert!(tmp.path().join("out_bcf_chunk.bcf.csi").exists());
    let mut bcf_chunk_reader = BcfTargetReader::open(&bcf_chunk_path).unwrap();
    let bcf_chunk_gt = bcf_chunk_reader.read_all().unwrap();
    assert_eq!(bcf_chunk_gt.n_markers(), 600);
    for m in 0..600 {
        assert_eq!(bcf_chunk_gt.markers().pos(m), bcf_gt.markers().pos(m));
        for h in 0..bcf_gt.n_haps() {
            assert_eq!(bcf_chunk_gt.allele(m, h), bcf_gt.allele(m, h));
        }
    }

    // 7. Real htslib CLI interoperability (`tabix` on .tbi & .csi, `bcftools view` on .bcf + .bcf.csi)
    let tabix_bin = find_cli_tool("tabix");
    let bcftools_bin = find_cli_tool("bcftools");
    let region = "22:17000000-18000000";

    let tbi_q = Command::new(&tabix_bin)
        .args([vcf_tbi.to_str().unwrap(), region])
        .output()
        .expect("run tabix on .tbi");
    assert!(
        tbi_q.status.success(),
        "tabix .tbi query failed: {}",
        String::from_utf8_lossy(&tbi_q.stderr)
    );
    let tbi_lines = String::from_utf8(tbi_q.stdout).unwrap();

    let csi_q = Command::new(&tabix_bin)
        .args([vcf_csi.to_str().unwrap(), region])
        .output()
        .expect("run tabix on .csi");
    assert!(
        csi_q.status.success(),
        "tabix .csi query failed: {}",
        String::from_utf8_lossy(&csi_q.stderr)
    );
    let csi_lines = String::from_utf8(csi_q.stdout).unwrap();
    assert_eq!(tbi_lines, csi_lines);

    let bcf_q = Command::new(&bcftools_bin)
        .args(["view", "-H", out_bcf_arg.to_str().unwrap(), region])
        .output()
        .expect("run bcftools view on .bcf");
    assert!(
        bcf_q.status.success(),
        "bcftools view .bcf region query failed: {}",
        String::from_utf8_lossy(&bcf_q.stderr)
    );
    let bcf_lines = String::from_utf8(bcf_q.stdout).unwrap();

    let vcf_pos_id: Vec<(&str, &str, &str, &str)> = tbi_lines
        .lines()
        .map(|l| {
            let mut c = l.split('\t');
            (
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
            )
        })
        .collect();
    let bcf_pos_id: Vec<(&str, &str, &str, &str)> = bcf_lines
        .lines()
        .map(|l| {
            let mut c = l.split('\t');
            (
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
            )
        })
        .collect();
    assert!(
        !vcf_pos_id.is_empty(),
        "expected region {region} to return non-empty records"
    );
    assert_eq!(bcf_pos_id, vcf_pos_id);

    // Also verify chunked BCF works under bcftools region query
    let bcf_chunk_q = Command::new(&bcftools_bin)
        .args(["view", "-H", bcf_chunk_path.to_str().unwrap(), region])
        .output()
        .expect("run bcftools view on chunked .bcf");
    assert!(
        bcf_chunk_q.status.success(),
        "bcftools view chunked .bcf failed: {}",
        String::from_utf8_lossy(&bcf_chunk_q.stderr)
    );
    let bcf_chunk_stdout = String::from_utf8(bcf_chunk_q.stdout).unwrap();
    let bcf_chunk_pos_id: Vec<(&str, &str, &str, &str)> = bcf_chunk_stdout
        .lines()
        .map(|l| {
            let mut c = l.split('\t');
            (
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
                c.next().unwrap(),
            )
        })
        .collect();
    assert_eq!(bcf_chunk_pos_id, vcf_pos_id);
}

#[test]
fn vcf_auto_upgrades_tbi_to_csi_above_512mbp_and_multi_contig_bcf_bgzf_blocks() {
    let tmp = TempDir::new().unwrap();
    let ref_path = tmp.path().join("multi_contig_ref.vcf");
    let targ_path = tmp.path().join("multi_contig_targ.vcf");

    // 100 samples + 650 sites across 3 contigs -> >100 KiB uncompressed output (multiple BGZF blocks),
    // with contig 3 positioned above 2^29 = 536,870,912 to trigger .tbi -> .csi auto-upgrade.
    let n_ref = 16usize;
    let n_targ = 100usize;
    let mut ref_f = File::create(&ref_path).unwrap();
    let mut targ_f = File::create(&targ_path).unwrap();
    writeln!(ref_f, "##fileformat=VCFv4.2").unwrap();
    writeln!(targ_f, "##fileformat=VCFv4.2").unwrap();
    for (c, len) in [("chr1", 10_000_000u32), ("chr2", 1_000_000u32), ("chr3", 600_000_000u32)] {
        writeln!(ref_f, "##contig=<ID={c},length={len}>").unwrap();
        writeln!(targ_f, "##contig=<ID={c},length={len}>").unwrap();
    }
    writeln!(
        ref_f,
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
    )
    .unwrap();
    writeln!(
        targ_f,
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
    )
    .unwrap();
    write!(ref_f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
    for i in 0..n_ref {
        write!(ref_f, "\tR{i}").unwrap();
    }
    writeln!(ref_f).unwrap();
    write!(targ_f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
    for i in 0..n_targ {
        write!(targ_f, "\tT{i}").unwrap();
    }
    writeln!(targ_f).unwrap();

    let mut write_contig = |chrom: &str, base_pos: u32, count: usize| {
        for i in 0..count {
            let pos = base_pos + (i as u32) * 100;
            write!(ref_f, "{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tGT").unwrap();
            for s in 0..n_ref {
                let g1 = usize::from((s + i) % 5 == 0);
                let g2 = usize::from((s + 2 * i) % 7 == 0);
                write!(ref_f, "\t{g1}|{g2}").unwrap();
            }
            writeln!(ref_f).unwrap();
            if i % 5 == 0 {
                write!(targ_f, "{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tGT").unwrap();
                for s in 0..n_targ {
                    let g1 = usize::from((s + i) % 5 == 0);
                    let g2 = usize::from((s + 2 * i) % 7 == 0);
                    write!(targ_f, "\t{g1}|{g2}").unwrap();
                }
                writeln!(targ_f).unwrap();
            }
        }
    };

    write_contig("chr1", 10_000, 580);
    write_contig("chr2", 20_000, 35);
    write_contig("chr3", 537_000_000, 35);
    drop(ref_f);
    drop(targ_f);

    let out_vcf = tmp.path().join("large_multi");
    let r_vcf = run_beaglers(&[
        "--gt",
        targ_path.to_str().unwrap(),
        "--ref",
        ref_path.to_str().unwrap(),
        "--out",
        out_vcf.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        r_vcf.status.success(),
        "large multi-contig VCF failed: {}",
        String::from_utf8_lossy(&r_vcf.stderr)
    );
    let vcf_gz = tmp.path().join("large_multi.vcf.gz");
    assert!(vcf_gz.exists());
    // Must auto-upgrade from .tbi to .csi because chr3 > 2^29
    assert!(!tmp.path().join("large_multi.vcf.gz.tbi").exists());
    assert!(tmp.path().join("large_multi.vcf.gz.csi").exists());

    let out_bcf = tmp.path().join("large_multi_bcf");
    let r_bcf = run_beaglers(&[
        "--gt",
        targ_path.to_str().unwrap(),
        "--ref",
        ref_path.to_str().unwrap(),
        "--out",
        out_bcf.to_str().unwrap(),
        "--out-format",
        "bcf",
        "--threads",
        "2",
    ]);
    assert!(
        r_bcf.status.success(),
        "large multi-contig BCF failed: {}",
        String::from_utf8_lossy(&r_bcf.stderr)
    );
    let bcf_path = tmp.path().join("large_multi_bcf.bcf");
    assert!(bcf_path.exists());
    assert!(tmp.path().join("large_multi_bcf.bcf.csi").exists());

    // Round-trip via BcfTargetReader (ParallelBgzfReader across multiple BGZF blocks)
    let mut bcf_reader = BcfTargetReader::open(&bcf_path).unwrap();
    let bcf_gt = bcf_reader.read_all().unwrap();
    assert_eq!(bcf_gt.n_markers(), 650);
    assert_eq!(bcf_gt.n_samples(), n_targ);

    let tabix_bin = find_cli_tool("tabix");
    let bcftools_bin = find_cli_tool("bcftools");
    for region in ["chr1:30000-45000", "chr2:20500-22000", "chr3:537000500-537002500"] {
        let tq = Command::new(&tabix_bin)
            .args([vcf_gz.to_str().unwrap(), region])
            .output()
            .expect("run tabix on auto-csi multi-contig");
        assert!(
            tq.status.success(),
            "tabix {region} failed: {}",
            String::from_utf8_lossy(&tq.stderr)
        );
        let bq = Command::new(&bcftools_bin)
            .args(["view", "-H", bcf_path.to_str().unwrap(), region])
            .output()
            .expect("run bcftools view on multi-contig bcf");
        assert!(
            bq.status.success(),
            "bcftools {region} failed: {}",
            String::from_utf8_lossy(&bq.stderr)
        );
        let t_out = String::from_utf8(tq.stdout).unwrap();
        let b_out = String::from_utf8(bq.stdout).unwrap();
        let t_keys: Vec<(&str, &str)> = t_out
            .lines()
            .map(|l| {
                let mut c = l.split('\t');
                (c.next().unwrap(), c.next().unwrap())
            })
            .collect();
        let b_keys: Vec<(&str, &str)> = b_out
            .lines()
            .map(|l| {
                let mut c = l.split('\t');
                (c.next().unwrap(), c.next().unwrap())
            })
            .collect();
        assert!(!t_keys.is_empty(), "empty region {region}");
        assert_eq!(t_keys, b_keys, "tabix vs bcftools mismatch on {region}");
    }
}

#[test]
fn imp_state_mem_gb_subwindow_streaming_matches_single_pass() {
    let tmp = TempDir::new().unwrap();
    let gt = fixture("targ_chr22_phased.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. Default single-pass vs tiny --imp-state-mem-gb 0.00005 (~52 KiB) for VCF & BCF
    let out_single_vcf = tmp.path().join("single_vcf");
    let out_sub_vcf = tmp.path().join("sub_vcf");
    let out_sub_bcf = tmp.path().join("sub_bcf");

    let r1 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_single_vcf.to_str().unwrap(),
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r1.status.success(),
        "single-pass VCF failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );

    let r2 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_sub_vcf.to_str().unwrap(),
        "--imp-state-mem-gb",
        "0.00005",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r2.status.success(),
        "subwindow VCF failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );

    let r3 = run_beaglers(&[
        "--gt",
        gt.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_sub_bcf.to_str().unwrap(),
        "--out-format",
        "bcf",
        "--imp-state-mem-gb",
        "0.00005",
        "--seed",
        "12345",
        "--threads",
        "2",
    ]);
    assert!(
        r3.status.success(),
        "subwindow BCF failed: {}",
        String::from_utf8_lossy(&r3.stderr)
    );

    let single_vcf = tmp.path().join("single_vcf.vcf.gz");
    let sub_vcf = tmp.path().join("sub_vcf.vcf.gz");
    let sub_bcf = tmp.path().join("sub_bcf.bcf");
    assert!(tmp.path().join("sub_vcf.vcf.gz.tbi").exists());
    assert!(tmp.path().join("sub_bcf.bcf.csi").exists());

    let (m_single, d_single) = read_vcf_positions_and_dosages(&single_vcf);
    let (m_sub, d_sub) = read_vcf_positions_and_dosages(&sub_vcf);
    assert_eq!(m_single.len(), 600);
    assert_eq!(m_sub, m_single);
    let r2_dosage = pearson_r2(&d_single, &d_sub);
    assert!(
        r2_dosage > 0.9999,
        "sub-window dosage r^2 vs single-pass too low: {r2_dosage}"
    );

    let mut bcf_r = BcfTargetReader::open(&sub_bcf).unwrap();
    let bcf_gt = bcf_r.read_all().unwrap();
    let mut vcf_r = VcfTargetReader::open(&sub_vcf).unwrap();
    let vcf_gt = vcf_r.read_all().unwrap();
    assert_eq!(bcf_gt.n_markers(), 600);
    for m in 0..600 {
        assert_eq!(bcf_gt.markers().pos(m), vcf_gt.markers().pos(m));
        for h in 0..vcf_gt.n_haps() {
            assert_eq!(bcf_gt.allele(m, h), vcf_gt.allele(m, h));
        }
    }
}

#[test]
fn chunked_bed_imputation_with_tight_imp_state_mem_gb_matches_single_pass() {
    let tmp = TempDir::new().unwrap();
    let bed = fixture("targ_chr22_plink.bed");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    let out_single = tmp.path().join("chunk_bed_single");
    let out_sub = tmp.path().join("chunk_bed_sub");

    for (out, mem_gb) in [(&out_single, "0"), (&out_sub, "0.00001")] {
        let r = run_beaglers(&[
            "--bed",
            bed.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "bed",
            "--sample-chunk",
            "15",
            "--imp-state-mem-gb",
            mem_gb,
            "--seed",
            "12345",
            "--threads",
            "2",
        ]);
        assert!(
            r.status.success(),
            "chunked BED run (imp-state-mem-gb={mem_gb}) failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }

    assert_eq!(
        fs::read(tmp.path().join("chunk_bed_single.bed")).unwrap(),
        fs::read(tmp.path().join("chunk_bed_sub.bed")).unwrap(),
        "chunked .bed must match under tight --imp-state-mem-gb sub-window streaming"
    );
    assert_eq!(
        fs::read(tmp.path().join("chunk_bed_single.bim")).unwrap(),
        fs::read(tmp.path().join("chunk_bed_sub.bim")).unwrap(),
        "chunked .bim must match under tight --imp-state-mem-gb"
    );
    assert_eq!(
        fs::read(tmp.path().join("chunk_bed_single.fam")).unwrap(),
        fs::read(tmp.path().join("chunk_bed_sub.fam")).unwrap(),
        "chunked .fam must match under tight --imp-state-mem-gb"
    );
}

#[test]
fn target_only_bed_phasing_with_sample_chunk_vcf_and_bed() {
    let tmp = TempDir::new().unwrap();
    let bed = fixture("targ_chr22_plink.bed");
    let map = fixture("plink_chr22.map");

    let mut bed_r = PlinkBedReader::open(&bed).unwrap();
    let input_gt = bed_r.read_all().unwrap();
    let expected_markers = input_gt.n_markers();
    let expected_samples = input_gt.n_samples();
    assert!(expected_samples > 10);

    let out_vcf = tmp.path().join("targ_only_chunk.vcf.gz");
    let r_vcf = run_beaglers(&[
        "--bed",
        bed.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_vcf.to_str().unwrap(),
        "--sample-chunk",
        "10",
        "--threads",
        "2",
    ]);
    assert!(
        r_vcf.status.success(),
        "target-only chunked VCF phasing failed: {}",
        String::from_utf8_lossy(&r_vcf.stderr)
    );
    let mut vcf_reader = VcfTargetReader::open(&out_vcf).unwrap();
    let vcf_gt = vcf_reader.read_all().unwrap();
    assert_eq!(vcf_gt.n_markers(), expected_markers);
    assert_eq!(vcf_gt.n_samples(), expected_samples);
    assert!(vcf_gt.is_all_phased());

    let out_bed = tmp.path().join("targ_only_chunk_out.bed");
    let r_bed = run_beaglers(&[
        "--bed",
        bed.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out",
        out_bed.to_str().unwrap(),
        "--sample-chunk",
        "10",
        "--threads",
        "2",
    ]);
    assert!(
        r_bed.status.success(),
        "target-only chunked BED phasing failed: {}",
        String::from_utf8_lossy(&r_bed.stderr)
    );
    let mut out_bed_r = PlinkBedReader::open(&out_bed).unwrap();
    let out_bed_gt = out_bed_r.read_all().unwrap();
    assert_eq!(out_bed_gt.n_markers(), expected_markers);
    assert_eq!(out_bed_gt.n_samples(), expected_samples);
}

fn read_vcf_or_bcf_data_lines(path: &Path) -> Vec<String> {
    if path.extension().is_some_and(|e| e == "bcf") {
        let bcftools_bin = find_cli_tool("bcftools");
        let out = Command::new(&bcftools_bin)
            .args(["view", "-H", path.to_str().unwrap()])
            .output()
            .expect("run bcftools view on .bcf");
        assert!(
            out.status.success(),
            "bcftools view failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    } else {
        let mut r = beaglers::io::bgzip::open_maybe_gzip(path).unwrap();
        let mut text = String::new();
        std::io::Read::read_to_string(&mut r, &mut text).unwrap();
        text.lines()
            .filter(|l| !l.starts_with('#'))
            .map(str::to_owned)
            .collect()
    }
}

fn parse_info_f64(info: &str, key: &str) -> f64 {
    info.split(';')
        .find_map(|tok| tok.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        .and_then(|v| v.split(',').next())
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or_else(|| panic!("missing INFO/{key} in {info}"))
}

fn parse_info_max_f64(info: &str, key: &str) -> f64 {
    info.split(';')
        .find_map(|tok| tok.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        .map(|v| {
            v.split(',')
                .map(|x| x.parse::<f64>().unwrap())
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .unwrap_or_else(|| panic!("missing INFO/{key} in {info}"))
}

#[test]
fn gl_ref_dag_sample_chunk_invariance_vcf_and_bcf() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    for (fmt, ext) in [("vcf", "vcf.gz"), ("bcf", "bcf")] {
        let out0 = tmp.path().join(format!("dag_{fmt}_c0"));
        let out7 = tmp.path().join(format!("dag_{fmt}_c7"));
        for (out, chunk) in [(&out0, "0"), (&out7, "7")] {
            let r = run_beaglers(&[
                "--gl",
                gl.to_str().unwrap(),
                "--ref",
                bref.to_str().unwrap(),
                "--map",
                map.to_str().unwrap(),
                "--gl-ref-dag",
                "--window",
                "1.5",
                "--overlap",
                "0.4",
                "--ap",
                "--gp",
                "--sample-chunk",
                chunk,
                "--out",
                out.to_str().unwrap(),
                "--out-format",
                fmt,
                "--seed",
                "12345",
                "--nthreads",
                "2",
            ]);
            assert!(
                r.status.success(),
                "--gl-ref-dag {fmt} chunk={chunk} failed: {}",
                String::from_utf8_lossy(&r.stderr)
            );
        }

        let lines0 = read_vcf_or_bcf_data_lines(&tmp.path().join(format!("dag_{fmt}_c0.{ext}")));
        let lines7 = read_vcf_or_bcf_data_lines(&tmp.path().join(format!("dag_{fmt}_c7.{ext}")));
        assert_eq!(lines0.len(), 600, "{fmt} marker count");
        assert_eq!(lines0.len(), lines7.len(), "{fmt} line count mismatch");

        for (i, (l0, l7)) in lines0.iter().zip(lines7.iter()).enumerate() {
            let c0: Vec<&str> = l0.split('\t').collect();
            let c7: Vec<&str> = l7.split('\t').collect();
            assert_eq!(&c0[..5], &c7[..5], "{fmt} site metadata mismatch at row {i}");
            assert_eq!(c0[8], c7[8], "{fmt} FORMAT mismatch at row {i}");
            assert_eq!(
                &c0[9..],
                &c7[9..],
                "{fmt} sample GT/DS/AP1/AP2/GP mismatch at site {} pos {}",
                c0[0],
                c0[1]
            );
            let af0 = parse_info_f64(c0[7], "AF");
            let af7 = parse_info_f64(c7[7], "AF");
            assert!(
                (af0 - af7).abs() <= 0.01,
                "{fmt} AF diff at pos {}: {af0} vs {af7}",
                c0[1]
            );
            if c0[7].contains("DR2=") && c7[7].contains("DR2=") {
                let dr2_0 = parse_info_f64(c0[7], "DR2");
                let dr2_7 = parse_info_f64(c7[7], "DR2");
                assert!(
                    (dr2_0 - dr2_7).abs() <= 0.01,
                    "{fmt} DR2 diff at pos {}: {dr2_0} vs {dr2_7}",
                    c0[1]
                );
            }
        }
    }

    // Also verify byte-identical PGEN dosages (mode 0x10) under --gl-ref-dag --sample-chunk 7
    let pg0 = tmp.path().join("dag_pgen_c0");
    let pg7 = tmp.path().join("dag_pgen_c7");
    for (out, chunk) in [(&pg0, "0"), (&pg7, "7")] {
        let r = run_beaglers(&[
            "--gl",
            gl.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--gl-ref-dag",
            "--window",
            "1.5",
            "--overlap",
            "0.4",
            "--sample-chunk",
            chunk,
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "pgen-dosages",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ]);
        assert!(
            r.status.success(),
            "--gl-ref-dag pgen-dosages chunk={chunk} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    assert_eq!(
        fs::read(tmp.path().join("dag_pgen_c0.pgen")).unwrap(),
        fs::read(tmp.path().join("dag_pgen_c7.pgen")).unwrap(),
        "--gl-ref-dag pgen-dosages .pgen must be byte-identical under --sample-chunk 7"
    );
}

#[test]
fn gl_ref_free_sample_chunk_vcf_and_pgen_dosages() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");

    // VCF.GZ unchunked vs --sample-chunk 20 (two balanced 20-sample ref-free chunks)
    let vcf0 = tmp.path().join("gl_rf_vcf_c0");
    let vcf20 = tmp.path().join("gl_rf_vcf_c20");
    for (out, chunk) in [(&vcf0, "0"), (&vcf20, "20")] {
        let r = run_beaglers(&[
            "--gl",
            gl.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--gl-window",
            "140",
            "--gl-overlap",
            "25",
            "--sample-chunk",
            chunk,
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "vcf",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ]);
        assert!(
            r.status.success(),
            "ref-free GL VCF chunk={chunk} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let l0 = read_vcf_or_bcf_data_lines(&tmp.path().join("gl_rf_vcf_c0.vcf.gz"));
    let l20 = read_vcf_or_bcf_data_lines(&tmp.path().join("gl_rf_vcf_c20.vcf.gz"));
    assert_eq!(l0.len(), 250);
    assert_eq!(l20.len(), 250);
    let (m0, d0) = read_vcf_positions_and_dosages(&tmp.path().join("gl_rf_vcf_c0.vcf.gz"));
    let (m20, d20) = read_vcf_positions_and_dosages(&tmp.path().join("gl_rf_vcf_c20.vcf.gz"));
    assert_eq!(m0, m20);
    let extract_ds = |lines: &[String]| -> Vec<f64> {
        let mut out = Vec::new();
        for line in lines {
            let cols: Vec<&str> = line.split('\t').collect();
            let di = cols[8].split(':').position(|k| k == "DS").unwrap();
            for s in &cols[9..] {
                let ds_str = s.split(':').nth(di).unwrap().split(',').next().unwrap();
                out.push(ds_str.parse::<f64>().unwrap());
            }
        }
        out
    };
    let ds0 = extract_ds(&l0);
    let ds20 = extract_ds(&l20);
    let ds_r2_chunk = pearson_r2(&ds0, &ds20);
    assert!(ds_r2_chunk > 0.90, "ref-free GL chunked vs unchunked DS r2 too low: {ds_r2_chunk}");
    let gt_r2_chunk = pearson_r2(&d0, &d20);
    assert!(gt_r2_chunk > 0.85, "ref-free GL chunked vs unchunked GT r2 too low: {gt_r2_chunk}");

    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);
    let mut truth_sub = Vec::with_capacity(d20.len());
    let n_samples = 40usize;
    let mut ti = 0usize;
    for &(pos, _) in &m20 {
        while m_t[ti].0 != pos {
            ti += 1;
        }
        truth_sub.extend_from_slice(&d_t[ti * n_samples..(ti + 1) * n_samples]);
    }
    let r2_truth = pearson_r2(&d20, &truth_sub);
    assert!(r2_truth > 0.80, "ref-free GL chunked truth r2 too low: {r2_truth}");

    // PGEN dosages (mode 0x10) --sample-chunk 20
    let pgen0 = tmp.path().join("gl_rf_pgen_c0");
    let pgen20 = tmp.path().join("gl_rf_pgen_c20");
    for (out, chunk) in [(&pgen0, "0"), (&pgen20, "20")] {
        let r = run_beaglers(&[
            "--gl",
            gl.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--gl-window",
            "140",
            "--gl-overlap",
            "25",
            "--sample-chunk",
            chunk,
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            "pgen-dosages",
            "--seed",
            "12345",
            "--nthreads",
            "2",
        ]);
        assert!(
            r.status.success(),
            "ref-free GL pgen-dosages chunk={chunk} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    let bytes20 = fs::read(tmp.path().join("gl_rf_pgen_c20.pgen")).unwrap();
    assert_eq!(&bytes20[0..3], &[0x6c, 0x1b, 0x10]);
    let n_vars = u32::from_le_bytes(bytes20[3..7].try_into().unwrap()) as usize;
    let n_samp = u32::from_le_bytes(bytes20[7..11].try_into().unwrap()) as usize;
    // Default BedMultiallelic::Skip omits the 2 triallelic sites in targ_chr22_gl.vcf.gz.
    assert_eq!(n_vars, 248);
    assert_eq!(n_samp, 40);
    assert_eq!(
        fs::read(tmp.path().join("gl_rf_pgen_c0.psam")).unwrap(),
        fs::read(tmp.path().join("gl_rf_pgen_c20.psam")).unwrap(),
        "pgen-dosages .psam mismatch"
    );
}

#[test]
fn gl_ref_imputation_preserves_posteriors_on_uninformative_pl_sites() {
    let tmp = TempDir::new().unwrap();
    let gl_in = fixture("targ_chr22_gl.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // Create a copy where the first 5 biallelic markers have all-sample PL=0,0,0.
    let mut raw = String::new();
    {
        let mut r = beaglers::io::bgzip::open_maybe_gzip(&gl_in).unwrap();
        std::io::Read::read_to_string(&mut r, &mut raw).unwrap();
    }
    let uninfo_path = tmp.path().join("uninfo_gl.vcf");
    let mut out_f = File::create(&uninfo_path).unwrap();
    let mut uninfo_positions = Vec::new();
    for line in raw.lines() {
        if line.starts_with('#') {
            writeln!(out_f, "{line}").unwrap();
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if uninfo_positions.len() < 5 && !cols[4].contains(',') {
            uninfo_positions.push(cols[1].to_owned());
            let mut prefix = cols[..8].join("\t");
            prefix.push_str("\tPL");
            write!(out_f, "{prefix}").unwrap();
            for _ in 9..cols.len() {
                write!(out_f, "\t0,0,0").unwrap();
            }
            writeln!(out_f).unwrap();
        } else {
            writeln!(out_f, "{line}").unwrap();
        }
    }
    drop(out_f);
    assert_eq!(uninfo_positions.len(), 5);

    // 1. Run GL+ImpLS with --ap --gp
    let out_raw = tmp.path().join("gl_post_raw");
    let r1 = run_beaglers(&[
        "--gl",
        uninfo_path.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--ap",
        "--gp",
        "--out",
        out_raw.to_str().unwrap(),
        "--nthreads",
        "2",
    ]);
    assert!(
        r1.status.success(),
        "GL+ImpLS uninformative PL test failed: {}",
        String::from_utf8_lossy(&r1.stderr)
    );
    let lines = read_vcf_or_bcf_data_lines(&tmp.path().join("gl_post_raw.vcf.gz"));
    assert_eq!(lines.len(), 600);

    let mut checked = 0usize;
    let mut saw_continuous_ds = false;
    let mut saw_nondeg_gp = false;
    for line in &lines {
        let cols: Vec<&str> = line.split('\t').collect();
        if !uninfo_positions.iter().any(|p| p == cols[1]) {
            continue;
        }
        checked += 1;
        assert!(
            !cols[7].split(';').any(|t| t == "IMP"),
            "typed GL site at pos {} must not be tagged IMP",
            cols[1]
        );
        let dr2 = parse_info_f64(cols[7], "DR2");
        assert!(
            dr2 < 1.0,
            "uninformative PL=0,0,0 site at pos {} must preserve DR2 < 1.0, got {dr2}",
            cols[1]
        );
        let fmt_keys: Vec<&str> = cols[8].split(':').collect();
        let ds_idx = fmt_keys.iter().position(|&k| k == "DS").unwrap();
        let gp_idx = fmt_keys.iter().position(|&k| k == "GP").unwrap();
        for s in &cols[9..] {
            let vals: Vec<&str> = s.split(':').collect();
            let ds: f64 = vals[ds_idx].parse().unwrap();
            let frac = ds - ds.floor();
            if frac > 0.01 && frac < 0.99 {
                saw_continuous_ds = true;
            }
            for gp_s in vals[gp_idx].split(',') {
                let gp: f64 = gp_s.parse().unwrap();
                if gp > 0.01 && gp < 0.99 {
                    saw_nondeg_gp = true;
                }
            }
        }
    }
    assert_eq!(checked, 5);
    assert!(saw_continuous_ds, "expected continuous posterior DS on PL=0,0,0 typed GL sites");
    assert!(saw_nondeg_gp, "expected non-degenerate posterior GP on PL=0,0,0 typed GL sites");

    // 2. Verify --min-dr2 and --hardcall-thresh apply cleanly to preserved GL posteriors
    let out_qc = tmp.path().join("gl_post_qc");
    let r2 = run_beaglers(&[
        "--gl",
        uninfo_path.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--min-dr2",
        "0.5",
        "--hardcall-thresh",
        "0.9",
        "--out",
        out_qc.to_str().unwrap(),
        "--nthreads",
        "2",
    ]);
    assert!(
        r2.status.success(),
        "GL+ImpLS QC test failed: {}",
        String::from_utf8_lossy(&r2.stderr)
    );
    let qc_lines = read_vcf_or_bcf_data_lines(&tmp.path().join("gl_post_qc.vcf.gz"));
    assert!(qc_lines.len() < 600);
    for line in &qc_lines {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols[7].contains("DR2=") {
            assert!(
                parse_info_max_f64(cols[7], "DR2") >= 0.5,
                "site at pos {} failed max DR2 >= 0.5: {}",
                cols[1],
                cols[7]
            );
        }
    }

    // 3. Verify --hardcall-thresh masks low-confidence calls on preserved GL posteriors in BED
    let out_bed = tmp.path().join("gl_post_bed_hc");
    let r3 = run_beaglers(&[
        "--gl",
        uninfo_path.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out-format",
        "bed",
        "--hardcall-thresh",
        "0.95",
        "--out",
        out_bed.to_str().unwrap(),
        "--nthreads",
        "2",
    ]);
    assert!(
        r3.status.success(),
        "GL+ImpLS BED hardcall-thresh failed: {}",
        String::from_utf8_lossy(&r3.stderr)
    );
    let mut bed_r = PlinkBedReader::open(&out_bed).unwrap();
    let bed_gt = bed_r.read_all().unwrap();
    let mut missing_calls = 0usize;
    for m in 0..bed_gt.n_markers() {
        for h in 0..bed_gt.n_haps() {
            if bed_gt.allele(m, h) < 0 {
                missing_calls += 1;
            }
        }
    }
    assert!(
        missing_calls > 0,
        "expected missing hardcalls under --hardcall-thresh 0.95 on preserved GL posteriors"
    );
}

#[test]
fn gt_ref_multi_window_with_zero_untyped_window_emits_consistent_schema() {
    let tmp = TempDir::new().unwrap();
    let ref_path = tmp.path().join("zero_untyped_ref.vcf");
    let targ_path = tmp.path().join("zero_untyped_targ.vcf");

    let n_ref = 10usize;
    let n_targ = 12usize;
    {
        let mut rf = File::create(&ref_path).unwrap();
        let mut tf = File::create(&targ_path).unwrap();
        for f in [&mut rf, &mut tf] {
            writeln!(f, "##fileformat=VCFv4.2").unwrap();
            writeln!(f, "##contig=<ID=chr1,length=5000000>").unwrap();
            writeln!(
                f,
                "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
            )
            .unwrap();
        }
        write!(rf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
        for i in 0..n_ref {
            write!(rf, "\tR{i}").unwrap();
        }
        writeln!(rf).unwrap();
        write!(tf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
        for i in 0..n_targ {
            write!(tf, "\tT{i}").unwrap();
        }
        writeln!(tf).unwrap();

        // Window 1 (100 kb..900 kb): all 9 markers typed in target (0 untyped markers)
        // Window 2 (1.2 Mb..2.0 Mb): only 3 of 9 markers typed in target (6 untyped markers)
        for (i, pos) in (1..=9)
            .map(|k| k * 100_000u32)
            .chain((12..=20).map(|k| k * 100_000u32))
            .enumerate()
        {
            write!(rf, "chr1\t{pos}\tvar{i}\tA\tG\t.\tPASS\t.\tGT").unwrap();
            for s in 0..n_ref {
                let a = usize::from((s + i) % 3 == 0);
                let b = usize::from((s + 2 * i) % 4 == 0);
                write!(rf, "\t{a}|{b}").unwrap();
            }
            writeln!(rf).unwrap();

            let is_typed = pos <= 900_000 || (pos / 100_000) % 3 == 0;
            if is_typed {
                write!(tf, "chr1\t{pos}\tvar{i}\tA\tG\t.\tPASS\t.\tGT").unwrap();
                for s in 0..n_targ {
                    let a = usize::from((s + i) % 3 == 0);
                    let b = usize::from((s + 2 * i) % 4 == 0);
                    write!(tf, "\t{a}|{b}").unwrap();
                }
                writeln!(tf).unwrap();
            }
        }
    }

    for (fmt, ext, chunk) in [("vcf", "vcf.gz", "0"), ("bcf", "bcf", "5")] {
        let out = tmp.path().join(format!("zero_untyped_{fmt}"));
        let r = run_beaglers(&[
            "--gt",
            targ_path.to_str().unwrap(),
            "--ref",
            ref_path.to_str().unwrap(),
            "--window",
            "1.0",
            "--overlap",
            "0.2",
            "--sample-chunk",
            chunk,
            "--out",
            out.to_str().unwrap(),
            "--out-format",
            fmt,
            "--nthreads",
            "2",
        ]);
        assert!(
            r.status.success(),
            "zero-untyped window {fmt} chunk={chunk} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
        let lines = read_vcf_or_bcf_data_lines(&tmp.path().join(format!("zero_untyped_{fmt}.{ext}")));
        assert_eq!(lines.len(), 18, "{fmt} expected all 18 markers");
        for line in &lines {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(
                cols[8], "GT:DS",
                "{fmt} expected consistent GT:DS schema at pos {}",
                cols[1]
            );
            for s in &cols[9..] {
                assert_eq!(s.split(':').count(), 2, "{fmt} missing DS column at pos {}", cols[1]);
            }
        }
    }
}

fn bcftools_view_checked(args: &[&str]) -> String {
    let out = Command::new("bcftools")
        .arg("view")
        .args(args)
        .output()
        .expect("failed to execute bcftools view");
    assert!(
        out.status.success(),
        "bcftools view {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.trim().is_empty(),
        "bcftools view {:?} emitted warnings:\n{stderr}",
        args
    );
    String::from_utf8(out.stdout).expect("bcftools output utf8")
}

fn info_map(info_col: &str) -> std::collections::BTreeMap<&str, Option<&str>> {
    let mut map = std::collections::BTreeMap::new();
    for tok in info_col.split(';') {
        if tok.is_empty() || tok == "." {
            continue;
        }
        match tok.split_once('=') {
            Some((k, v)) => {
                map.insert(k, Some(v));
            }
            None => {
                map.insert(tok, None);
            }
        }
    }
    map
}

#[test]
fn keep_info_propagates_sv_tags_panel_prefix_and_bcf_pvar_chunk_parity() {
    let tmp = TempDir::new().unwrap();
    let ref_vcf = tmp.path().join("ref.vcf");
    let targ_gt_vcf = tmp.path().join("targ_gt.vcf");
    let targ_gl_vcf = tmp.path().join("targ_gl.vcf");

    let n_ref = 6usize;
    let n_targ = 4usize;

    {
        let mut rf = File::create(&ref_vcf).unwrap();
        let mut tf = File::create(&targ_gt_vcf).unwrap();
        let mut gf = File::create(&targ_gl_vcf).unwrap();

        let common_hdr = "\
##fileformat=VCFv4.2\n\
##contig=<ID=chr1,length=2000000>\n\
##FILTER=<ID=MONOALLELIC,Description=\"Site is monoallelic\">\n\
##FILTER=<ID=LOWQ,Description=\"Low quality site\">\n\
##INFO=<ID=SVTYPE,Number=1,Type=String,Description=\"Type of structural variant\">\n\
##INFO=<ID=SVLEN,Number=A,Type=Integer,Description=\"Difference in length between REF and ALT\">\n\
##INFO=<ID=HOMLEN,Number=1,Type=Integer,Description=\"Length of base pair identical micro-homology\">\n\
##INFO=<ID=HOMSEQ,Number=1,Type=String,Description=\"Sequence of base pair identical micro-homology\">\n\
##INFO=<ID=IMPRECISE,Number=0,Type=Flag,Description=\"Imprecise structural variation\">\n\
##INFO=<ID=END,Number=1,Type=Integer,Description=\"End position of the variant\">\n\
##INFO=<ID=AQ,Number=1,Type=Float,Description=\"Allele quality\">\n\
##INFO=<ID=AF,Number=A,Type=Float,Description=\"Allele Frequency\">\n\
##INFO=<ID=DR2,Number=1,Type=Float,Description=\"Panel DR2 scalar\">\n\
##INFO=<ID=AR2,Number=1,Type=Float,Description=\"Panel AR2 scalar\">\n\
##INFO=<ID=IMP,Number=0,Type=Flag,Description=\"Imputed marker\">\n\
##INFO=<ID=AC,Number=A,Type=Integer,Description=\"Allele count\">\n\
##INFO=<ID=AN,Number=1,Type=Integer,Description=\"Total alleles\">\n\
##INFO=<ID=NS,Number=1,Type=Integer,Description=\"Number of samples\">\n\
##INFO=<ID=F_MISSING,Number=1,Type=Float,Description=\"Missingness\">\n\
##INFO=<ID=MAF,Number=1,Type=Float,Description=\"MAF\">\n\
##INFO=<ID=AC_Hom,Number=A,Type=Integer,Description=\"Hom alt count\">\n\
##INFO=<ID=AC_Het,Number=A,Type=Integer,Description=\"Het count\">\n\
##INFO=<ID=AC_Hemi,Number=A,Type=Integer,Description=\"Hemi count\">\n\
##INFO=<ID=HWE,Number=1,Type=Float,Description=\"HWE p-value\">\n\
##INFO=<ID=ExcHet,Number=1,Type=Float,Description=\"Excess het p-value\">\n";
        writeln!(rf, "{common_hdr}##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">").unwrap();
        writeln!(tf, "{common_hdr}##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">").unwrap();
        write!(
            gf,
            "{common_hdr}##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n\
##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred-scaled genotype likelihoods\">\n"
        )
        .unwrap();

        write!(rf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
        for i in 0..n_ref {
            write!(rf, "\tR{i}").unwrap();
        }
        writeln!(rf).unwrap();

        for f in [&mut tf, &mut gf] {
            write!(f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT").unwrap();
            for i in 0..n_targ {
                write!(f, "\tT{i}").unwrap();
            }
            writeln!(f).unwrap();
        }

        let write_haps = |f: &mut File, n: usize, seed: usize| {
            for s in 0..n {
                let a = usize::from((s + seed).is_multiple_of(2));
                let b = usize::from((s + seed + 1).is_multiple_of(3));
                write!(f, "\t{a}|{b}").unwrap();
            }
            writeln!(f).unwrap();
        };
        let write_pls = |f: &mut File, n: usize, seed: usize| {
            for s in 0..n {
                let a = usize::from((s + seed).is_multiple_of(2));
                let b = usize::from((s + seed + 1).is_multiple_of(3));
                let pl = match a + b {
                    0 => "0,30,60",
                    1 => "30,0,30",
                    _ => "60,30,0",
                };
                write!(f, "\t{pl}").unwrap();
            }
            writeln!(f).unwrap();
        };

        // 1. Matched SNP with conflicting ID/AQ, target QUAL & FILTER=MONOALLELIC, stale cohort tags
        write!(
            rf,
            "chr1\t100000\tpanel_snp1\tA\tG\t99.5\tLOWQ\tAQ=99.0;AF=0.33;DR2=0.91;AR2=0.88;AC=5;AN=12;NS=6;HWE=0.5;ExcHet=0.2\tGT"
        )
        .unwrap();
        write_haps(&mut rf, n_ref, 1);
        for (f, is_gl) in [(&mut tf, false), (&mut gf, true)] {
            write!(
                f,
                "chr1\t100000\ttarg_snp1\tA\tG\t22.5\tMONOALLELIC\tAQ=41.5;AC=0;AN=148386\t{}",
                if is_gl { "PL" } else { "GT" }
            )
            .unwrap();
            if is_gl {
                write_pls(f, n_targ, 1);
            } else {
                write_haps(f, n_targ, 1);
            }
        }

        // 2. Panel-only untyped SV (<DEL>) with SVTYPE, SVLEN, HOMLEN, HOMSEQ, IMPRECISE, END, stale tags
        write!(
            rf,
            "chr1\t200000\tpanel_sv1\tC\t<DEL>\t55.0\tLOWQ\tEND=200500;SVTYPE=DEL;SVLEN=-500;HOMLEN=4;HOMSEQ=ACGT;IMPRECISE;AQ=87.5;AF=0.2;DR2=0.85;AR2=0.81;IMP;AC=2;AN=12;NS=6;F_MISSING=0.0;MAF=0.2;AC_Hom=0;AC_Het=2;AC_Hemi=0;HWE=0.9;ExcHet=0.4\tGT"
        )
        .unwrap();
        write_haps(&mut rf, n_ref, 2);

        // 3. Matched SNP with missing target ID and equal AQ (panel ID fallback, no redundant Panel_AQ)
        write!(
            rf,
            "chr1\t300000\tpanel_snp3\tG\tT\t60.0\tPASS\tAQ=50.0;AF=0.42;DR2=0.95;AR2=0.92;AC=4;AN=12\tGT"
        )
        .unwrap();
        write_haps(&mut rf, n_ref, 3);
        for (f, is_gl) in [(&mut tf, false), (&mut gf, true)] {
            write!(
                f,
                "chr1\t300000\t.\tG\tT\t.\t.\tAQ=50.0\t{}",
                if is_gl { "PL" } else { "GT" }
            )
            .unwrap();
            if is_gl {
                write_pls(f, n_targ, 3);
            } else {
                write_haps(f, n_targ, 3);
            }
        }

        // 4. Extra typed anchor SNPs for window phasing stability
        for (k, pos) in [400_000u32, 500_000, 600_000].into_iter().enumerate() {
            write!(rf, "chr1\t{pos}\tanchor{k}\tA\tC\t.\tPASS\tAF=0.5\tGT").unwrap();
            write_haps(&mut rf, n_ref, 4 + k);
            for (f, is_gl) in [(&mut tf, false), (&mut gf, true)] {
                write!(
                    f,
                    "chr1\t{pos}\tanchor{k}\tA\tC\t.\tPASS\t.\t{}",
                    if is_gl { "PL" } else { "GT" }
                )
                .unwrap();
                if is_gl {
                    write_pls(f, n_targ, 4 + k);
                } else {
                    write_haps(f, n_targ, 4 + k);
                }
            }
        }
    }

    // Convert ref/targ to BCF to also verify BCF->BCF propagation
    let ref_bcf = tmp.path().join("ref.bcf");
    let targ_gt_bcf = tmp.path().join("targ_gt.bcf");
    for (src, dst) in [(&ref_vcf, &ref_bcf), (&targ_gt_vcf, &targ_gt_bcf)] {
        let status = Command::new("bcftools")
            .args(["view", "-Ob", "-o", dst.to_str().unwrap(), src.to_str().unwrap()])
            .status()
            .expect("bcftools view -Ob");
        assert!(status.success(), "bcftools failed converting {:?}", src);
    }

    let stale_tags = [
        "AC",
        "AN",
        "NS",
        "F_MISSING",
        "MAF",
        "AC_Hom",
        "AC_Het",
        "AC_Hemi",
        "HWE",
        "ExcHet",
    ];

    let check_vcf_or_bcf = |path: &Path, label: &str| {
        let hdr = bcftools_view_checked(&["-h", path.to_str().unwrap()]);
        assert!(hdr.contains("##FILTER=<ID=MONOALLELIC,"), "{label}: missing MONOALLELIC header");
        assert!(hdr.contains("##FILTER=<ID=LOWQ,"), "{label}: missing LOWQ header");
        assert!(hdr.contains("##INFO=<ID=SVTYPE,"), "{label}: missing SVTYPE header");
        assert!(hdr.contains("##INFO=<ID=SVLEN,"), "{label}: missing SVLEN header");
        assert!(hdr.contains("##INFO=<ID=Panel_AF,"), "{label}: missing Panel_AF header");
        assert!(hdr.contains("##INFO=<ID=Panel_DR2,"), "{label}: missing Panel_DR2 header");
        assert!(hdr.contains("##INFO=<ID=Panel_AR2,"), "{label}: missing Panel_AR2 header");
        assert!(hdr.contains("##INFO=<ID=Panel_ID,"), "{label}: missing Panel_ID header");
        assert!(hdr.contains("##INFO=<ID=Panel_AQ,"), "{label}: missing Panel_AQ header");
        for stale in stale_tags {
            assert!(
                !hdr.contains(&format!("##INFO=<ID={stale},")),
                "{label}: stale tag {stale} leaked into header"
            );
        }

        let body = bcftools_view_checked(&["-H", path.to_str().unwrap()]);
        let rows: Vec<Vec<&str>> = body.lines().map(|l| l.split('\t').collect()).collect();
        assert_eq!(rows.len(), 6, "{label}: expected 6 records");

        // Row 0 (pos 100000): matched SNP with conflicts
        let r0 = &rows[0];
        assert_eq!(r0[1], "100000");
        assert_eq!(r0[2], "targ_snp1", "{label}: expected downstream ID");
        assert_eq!(r0[5], "22.5", "{label}: expected target QUAL");
        assert_eq!(r0[6], "MONOALLELIC", "{label}: expected downstream FILTER");
        let i0 = info_map(r0[7]);
        assert_eq!(i0.get("AQ"), Some(&Some("41.5")), "{label}: expected target AQ");
        assert_eq!(i0.get("Panel_AQ"), Some(&Some("99")), "{label}: expected Panel_AQ");
        assert_eq!(i0.get("Panel_ID"), Some(&Some("panel_snp1")), "{label}: expected Panel_ID");
        assert_eq!(i0.get("Panel_AF"), Some(&Some("0.33")), "{label}: expected Panel_AF");
        assert_eq!(i0.get("Panel_DR2"), Some(&Some("0.91")), "{label}: expected Panel_DR2");
        assert_eq!(i0.get("Panel_AR2"), Some(&Some("0.88")), "{label}: expected Panel_AR2");
        assert!(i0.contains_key("AF") && i0.contains_key("DR2"), "{label}: missing core AF/DR2");
        for stale in stale_tags {
            assert!(!i0.contains_key(stale), "{label}: stale {stale} leaked on row 0");
        }

        // Row 1 (pos 200000): untyped SV (<DEL>)
        let r1 = &rows[1];
        assert_eq!(r1[1], "200000");
        assert_eq!(r1[2], "panel_sv1");
        assert_eq!(r1[5], "55");
        assert_eq!(r1[6], "LOWQ");
        let i1 = info_map(r1[7]);
        assert_eq!(i1.get("END"), Some(&Some("200500")), "{label}: missing END");
        assert_eq!(i1.get("SVTYPE"), Some(&Some("DEL")), "{label}: missing SVTYPE");
        assert_eq!(i1.get("SVLEN"), Some(&Some("-500")), "{label}: missing SVLEN");
        assert_eq!(i1.get("HOMLEN"), Some(&Some("4")), "{label}: missing HOMLEN");
        assert_eq!(i1.get("HOMSEQ"), Some(&Some("ACGT")), "{label}: missing HOMSEQ");
        assert_eq!(i1.get("IMPRECISE"), Some(&None), "{label}: missing IMPRECISE flag");
        assert_eq!(i1.get("AQ"), Some(&Some("87.5")), "{label}: missing panel AQ");
        assert_eq!(i1.get("Panel_AF"), Some(&Some("0.2")), "{label}: missing Panel_AF on SV");
        assert_eq!(i1.get("Panel_DR2"), Some(&Some("0.85")), "{label}: missing Panel_DR2 on SV");
        assert_eq!(i1.get("Panel_AR2"), Some(&Some("0.81")), "{label}: missing Panel_AR2 on SV");
        assert!(i1.contains_key("IMP"), "{label}: missing downstream IMP flag on SV");
        for stale in stale_tags {
            assert!(!i1.contains_key(stale), "{label}: stale {stale} leaked on SV");
        }

        // Row 2 (pos 300000): missing target ID -> panel fallback; equal AQ -> no Panel_AQ
        let r2 = &rows[2];
        assert_eq!(r2[1], "300000");
        assert_eq!(r2[2], "panel_snp3", "{label}: expected panel ID fallback");
        assert_eq!(r2[6], "PASS", "{label}: expected PASS when target FILTER is '.'");
        let i2 = info_map(r2[7]);
        assert_eq!(i2.get("AQ"), Some(&Some("50")), "{label}: expected AQ=50");
        assert!(!i2.contains_key("Panel_AQ"), "{label}: unexpected Panel_AQ when values equal");
        assert!(!i2.contains_key("Panel_ID"), "{label}: unexpected Panel_ID when target ID was '.'");

        body
    };

    let mut gt_vcf_unchunked_body = String::new();
    let mut gt_bcf_unchunked_body = String::new();
    for (label, flag, mode_flag, targ, ref_p, fmt, ext, chunk) in [
        ("gt_vcf_unchunked", "--keep-info", "--gt", &targ_gt_vcf, &ref_vcf, "vcf", "vcf.gz", "0"),
        ("gt_vcf_chunked", "--keep-info", "--gt", &targ_gt_vcf, &ref_vcf, "vcf", "vcf.gz", "2"),
        ("gt_bcf_unchunked", "--propagate-info", "--gt", &targ_gt_vcf, &ref_vcf, "bcf", "bcf", "0"),
        ("gt_bcf_chunked", "--propagate-info", "--gt", &targ_gt_vcf, &ref_vcf, "bcf", "bcf", "2"),
        ("gt_bcf_in_bcf_out", "--keep-info", "--gt", &targ_gt_bcf, &ref_bcf, "bcf", "bcf", "0"),
        ("gl_vcf_unchunked", "--keep-info", "--gl", &targ_gl_vcf, &ref_vcf, "vcf", "vcf.gz", "0"),
        ("gl_bcf_chunked", "--keep-info", "--gl", &targ_gl_vcf, &ref_vcf, "bcf", "bcf", "2"),
    ] {
        let out_prefix = tmp.path().join(label);
        let res = run_beaglers(&[
            mode_flag,
            targ.to_str().unwrap(),
            "--ref",
            ref_p.to_str().unwrap(),
            flag,
            "--seed",
            "42",
            "--sample-chunk",
            chunk,
            "--out",
            out_prefix.to_str().unwrap(),
            "--out-format",
            fmt,
            "--nthreads",
            "2",
        ]);
        assert!(
            res.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let body = check_vcf_or_bcf(&tmp.path().join(format!("{label}.{ext}")), label);
        match label {
            "gt_vcf_unchunked" => gt_vcf_unchunked_body = body,
            "gt_vcf_chunked" => assert_eq!(
                body, gt_vcf_unchunked_body,
                "gt_vcf_chunked diverged from gt_vcf_unchunked"
            ),
            "gt_bcf_unchunked" => {
                // Compare BCF vs VCF on exact metadata/ID/QUAL/FILTER/INFO (non-core) + GT + rounded DR2/AF/DS.
                for (bl, vl) in body.lines().zip(gt_vcf_unchunked_body.lines()) {
                    let bc: Vec<&str> = bl.split('\t').collect();
                    let vc: Vec<&str> = vl.split('\t').collect();
                    assert_eq!(&bc[0..7], &vc[0..7], "BCF vs VCF mismatch in cols 0..7");
                    assert_eq!(bc[8], vc[8], "BCF vs VCF mismatch in FORMAT");
                    let bi = info_map(bc[7]);
                    let vi = info_map(vc[7]);
                    let b_keys: Vec<&&str> = bi.keys().collect();
                    let v_keys: Vec<&&str> = vi.keys().collect();
                    assert_eq!(b_keys, v_keys, "BCF vs VCF INFO key set mismatch");
                    for k in bi.keys() {
                        if *k == "DR2" || *k == "AF" {
                            let bv: f64 = bi[k].unwrap().parse().unwrap();
                            let vv: f64 = vi[k].unwrap().parse().unwrap();
                            let tol = if *k == "DR2" { 0.01 } else { 0.001 };
                            assert!(
                                (bv - vv).abs() <= tol,
                                "BCF vs VCF {k} mismatch: {bv} vs {vv}"
                            );
                        } else {
                            assert_eq!(bi[k], vi[k], "BCF vs VCF INFO/{k} mismatch");
                        }
                    }
                    for (bs, vs) in bc[9..].iter().zip(vc[9..].iter()) {
                        let bparts: Vec<&str> = bs.split(':').collect();
                        let vparts: Vec<&str> = vs.split(':').collect();
                        assert_eq!(bparts[0], vparts[0], "BCF vs VCF GT mismatch");
                        let bd: f64 = bparts[1].parse().unwrap();
                        let vd: f64 = vparts[1].parse().unwrap();
                        assert!((bd - vd).abs() <= 0.01, "BCF vs VCF DS mismatch: {bd} vs {vd}");
                    }
                }
                gt_bcf_unchunked_body = body;
            }
            "gt_bcf_chunked" | "gt_bcf_in_bcf_out" => assert_eq!(
                body, gt_bcf_unchunked_body,
                "{label} diverged from gt_bcf_unchunked"
            ),
            _ => {}
        }
    }

    // Check PLINK2 .pvar 8-column output with --keep-info (unchunked + chunked) vs 6-column default
    for (label, keep, chunk) in [
        ("pgen_keep_unchunked", true, "0"),
        ("pgen_keep_chunked", true, "2"),
        ("pgen_default", false, "0"),
    ] {
        let out_prefix = tmp.path().join(label);
        let mut args = vec![
            "--gt",
            targ_gt_vcf.to_str().unwrap(),
            "--ref",
            ref_vcf.to_str().unwrap(),
            "--seed",
            "42",
            "--sample-chunk",
            chunk,
            "--out",
            out_prefix.to_str().unwrap(),
            "--out-format",
            "pgen",
            "--nthreads",
            "2",
        ];
        if keep {
            args.push("--keep-info");
        }
        let res = run_beaglers(&args);
        assert!(
            res.status.success(),
            "{label} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let pvar = fs::read_to_string(tmp.path().join(format!("{label}.pvar"))).unwrap();
        if keep {
            assert!(
                pvar.contains("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"),
                "{label}: expected 8-col pvar header"
            );
            assert!(pvar.contains("MONOALLELIC"), "{label}: missing MONOALLELIC in pvar");
            assert!(pvar.contains("SVTYPE=DEL;SVLEN=-500"), "{label}: missing SV tags in pvar");
            assert!(pvar.contains("Panel_AF=0.33"), "{label}: missing Panel_AF in pvar");
            assert!(pvar.contains("Panel_ID=panel_snp1"), "{label}: missing Panel_ID in pvar");
        } else {
            assert!(
                pvar.contains("#CHROM\tPOS\tID\tREF\tALT\tINFO"),
                "{label}: default pvar must stay 6-col"
            );
            assert!(!pvar.contains("SVTYPE="), "{label}: default pvar must not contain SVTYPE");
            assert!(!pvar.contains("Panel_AF="), "{label}: default pvar must not contain Panel_AF");
        }
    }

    // Smoke-check --keep-info with .bref3 panel logs a warning and still succeeds cleanly
    let bref_out = tmp.path().join("bref_keep");
    let bref_res = Command::new(beaglers_bin())
        .env("RUST_LOG", "warn")
        .args([
            "--gt",
            fixture("targ_chr22_phased.vcf.gz").to_str().unwrap(),
            "--ref",
            fixture("ref_chr22.bref3").to_str().unwrap(),
            "--map",
            fixture("plink_chr22.map").to_str().unwrap(),
            "--keep-info",
            "--seed",
            "42",
            "--out",
            bref_out.to_str().unwrap(),
            "--out-format",
            "vcf",
            "--nthreads",
            "2",
        ])
        .output()
        .expect("run beaglers bref3 --keep-info");
    assert!(
        bref_res.status.success(),
        "bref3 --keep-info failed: {}",
        String::from_utf8_lossy(&bref_res.stderr)
    );
    let bref_stderr = String::from_utf8_lossy(&bref_res.stderr);
    assert!(
        bref_stderr.contains(".bref3"),
        "expected .bref3 warning with --keep-info, got stderr:\n{bref_stderr}"
    );
}

#[test]
fn gl_unphased_bed_fast_path_determinism_and_concordance() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let map = fixture("plink_chr22.map");
    let truth = fixture("targ_chr22_truth.vcf.gz");
    let bref = fixture("ref_chr22.bref3");

    let out_t1 = tmp.path().join("gl_bed_t1");
    let out_t4 = tmp.path().join("gl_bed_t4");
    for (out, threads) in [(&out_t1, "1"), (&out_t4, "4")] {
        let r = run_beaglers(&[
            "--gl",
            gl.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--gl-window",
            "140",
            "--gl-overlap",
            "25",
            "--out-format",
            "bed",
            "--seed",
            "12345",
            "--threads",
            threads,
            "--out",
            out.to_str().unwrap(),
        ]);
        assert!(
            r.status.success(),
            "unphased GL BED threads={threads} failed: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }

    for ext in ["bed", "bim", "fam", "dr2.tsv"] {
        assert_eq!(
            fs::read(out_t1.with_extension(ext)).unwrap(),
            fs::read(out_t4.with_extension(ext)).unwrap(),
            "unphased GL BED .{ext} must be byte-identical across --threads 1 and 4"
        );
    }

    let mut bed_r = PlinkBedReader::open(&out_t1).unwrap();
    let bed_gt = bed_r.read_all().unwrap();
    let (m_t, d_t) = read_vcf_positions_and_dosages(&truth);
    let n_samples = bed_gt.n_samples();
    let mut d_bed = Vec::with_capacity(bed_gt.n_markers() * n_samples);
    let mut d_truth = Vec::with_capacity(bed_gt.n_markers() * n_samples);
    let mut ti = 0usize;
    for m in 0..bed_gt.n_markers() {
        let pos = bed_gt.markers().pos(m);
        while m_t[ti].0 != pos {
            ti += 1;
        }
        d_truth.extend_from_slice(&d_t[ti * n_samples..(ti + 1) * n_samples]);
        for s in 0..n_samples {
            let a1 = bed_gt.allele(m, 2 * s);
            let a2 = bed_gt.allele(m, 2 * s + 1);
            d_bed.push(f64::from(a1 + a2));
        }
    }
    let r2 = pearson_r2(&d_bed, &d_truth);
    assert!(
        r2 > 0.88,
        "unphased GL BED concordance R^2 too low vs truth: {r2:.5}"
    );

    // Ensure --gl --ref --out-format bed still takes the phased path and imputes all ref markers.
    let out_imp_bed = tmp.path().join("gl_ref_bed");
    let r_imp = run_beaglers(&[
        "--gl",
        gl.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--out-format",
        "bed",
        "--seed",
        "12345",
        "--threads",
        "2",
        "--out",
        out_imp_bed.to_str().unwrap(),
    ]);
    assert!(
        r_imp.status.success(),
        "--gl --ref --out-format bed failed: {}",
        String::from_utf8_lossy(&r_imp.stderr)
    );
    let bim_lines = fs::read_to_string(out_imp_bed.with_extension("bim"))
        .unwrap()
        .lines()
        .count();
    assert!(
        bim_lines > bed_gt.n_markers(),
        "expected imputed ref sites in --gl --ref BED output ({bim_lines} <= {})",
        bed_gt.n_markers()
    );
}
