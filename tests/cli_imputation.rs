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
        "--threads",
        "2",
    ]);
    assert!(
        res1.status.success(),
        "single-window failed: {}",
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
fn gtgl_hybrid_input_calling() {
    let tmp = TempDir::new().unwrap();
    let gl = fixture("targ_chr22_gl.vcf.gz");
    let bref = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    let out_gtgl = tmp.path().join("gtgl_out");
    let res = run_beaglers(&[
        "--gtgl",
        gl.to_str().unwrap(),
        "--ref",
        bref.to_str().unwrap(),
        "--map",
        map.to_str().unwrap(),
        "--no-impute",
        "--out",
        out_gtgl.to_str().unwrap(),
        "--threads",
        "2",
    ]);
    assert!(
        res.status.success(),
        "--gtgl calling failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let (m_out, _) = read_vcf_positions_and_dosages(&tmp.path().join("gtgl_out.vcf.gz"));
    assert_eq!(m_out.len(), 250);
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
fn imp_state_mem_gb_subwindow_streaming_matches_single_pass_and_exact_unchanged() {
    use beaglers::io::bgzip::open_maybe_gzip;
    use std::io::Read;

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

    // 2. --exact + --imp-state-mem-gb 0.00005 must remain 100% single-pass & byte-identical to --exact
    let exact_a = tmp.path().join("exact_a");
    let exact_b = tmp.path().join("exact_b");
    for (out, extra) in [(&exact_a, None), (&exact_b, Some("0.00005"))] {
        let mut args = vec![
            "--gt",
            gt.to_str().unwrap(),
            "--ref",
            bref.to_str().unwrap(),
            "--map",
            map.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--exact",
            "--threads",
            "2",
        ];
        if let Some(v) = extra {
            args.push("--imp-state-mem-gb");
            args.push(v);
        }
        let res = run_beaglers(&args);
        assert!(res.status.success());
    }
    let mut exact_a_bytes = Vec::new();
    let mut exact_b_bytes = Vec::new();
    open_maybe_gzip(&tmp.path().join("exact_a.vcf.gz"))
        .unwrap()
        .read_to_end(&mut exact_a_bytes)
        .unwrap();
    open_maybe_gzip(&tmp.path().join("exact_b.vcf.gz"))
        .unwrap()
        .read_to_end(&mut exact_b_bytes)
        .unwrap();
    assert_eq!(
        exact_a_bytes, exact_b_bytes,
        "--exact must ignore sub-window splitting and stay byte-identical"
    );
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
