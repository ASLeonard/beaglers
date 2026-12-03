use beaglers_io::bgzip::open_maybe_gzip;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;

const JAVA_BIN: &str = "/opt/homebrew/opt/openjdk/bin/java";
const BEAGLE5_JAR: &str = "/Users/alleonard/Documents/software/beaglers/oracle_jars/beagle5.jar";

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn fixture(name: &str) -> PathBuf {
    workspace_root().join("tests").join("fixtures").join(name)
}

fn beaglers_bin() -> &'static str {
    env!("CARGO_BIN_EXE_beaglers")
}

fn non_meta_vcf_lines(path: &Path) -> Vec<String> {
    let reader = open_maybe_gzip(path).expect("open vcf.gz");
    reader
        .lines()
        .map(|l| l.expect("read vcf line"))
        .filter(|l| !l.starts_with("##"))
        .collect()
}

fn assert_bit_exact_vs_java(case_name: &str, java_args: &[String], rust_args: &[String]) {
    let tmp = TempDir::new().unwrap();
    let java_out = tmp.path().join("java_out");
    let rust_out = tmp.path().join("rust_out");

    let mut j_cmd = Command::new(JAVA_BIN);
    j_cmd
        .arg("-XX:ParallelGCThreads=2")
        .arg("-XX:ActiveProcessorCount=2")
        .arg("-jar")
        .arg(BEAGLE5_JAR);
    for a in java_args {
        j_cmd.arg(a);
    }
    j_cmd.arg(format!("out={}", java_out.display()));
    let j_res = j_cmd.output().expect("spawn java beagle5.jar");
    assert!(
        j_res.status.success(),
        "{case_name} Java Beagle 5.5 failed:\n{}",
        String::from_utf8_lossy(&j_res.stderr)
    );

    let mut r_cmd = Command::new(beaglers_bin());
    r_cmd.env("RAYON_NUM_THREADS", "2");
    for a in rust_args {
        r_cmd.arg(a);
    }
    r_cmd.arg("--out").arg(&rust_out);
    let r_res = r_cmd.output().expect("spawn beaglers");
    assert!(
        r_res.status.success(),
        "{case_name} beaglers failed:\n{}",
        String::from_utf8_lossy(&r_res.stderr)
    );

    let j_vcf = PathBuf::from(format!("{}.vcf.gz", java_out.display()));
    let r_vcf = PathBuf::from(format!("{}.vcf.gz", rust_out.display()));
    let j_lines = non_meta_vcf_lines(&j_vcf);
    let r_lines = non_meta_vcf_lines(&r_vcf);
    assert_eq!(
        j_lines.len(),
        r_lines.len(),
        "{case_name}: line count mismatch ({} vs {})",
        j_lines.len(),
        r_lines.len()
    );

    let mut diffs = 0usize;
    for (idx, (jl, rl)) in j_lines.iter().zip(r_lines.iter()).enumerate() {
        if jl != rl {
            diffs += 1;
            if diffs <= 3 {
                eprintln!("{case_name} diff at non-meta line {idx}:\n  java: {jl}\n  rust: {rl}");
            }
        }
    }
    assert_eq!(
        diffs, 0,
        "{case_name}: expected 0 variant-line diffs vs Beagle 5.5, found {diffs}"
    );
}

#[test]
fn bit_exact_parity_stage2_and_stage3_vs_beagle5() {
    if !Path::new(BEAGLE5_JAR).exists() || !Path::new(JAVA_BIN).exists() {
        eprintln!("Skipping bit_exact_parity test: oracle jar or Java 27 not found");
        return;
    }

    let phased = fixture("targ_chr22_phased.vcf.gz");
    let unphased = fixture("targ_chr22_unphased.vcf.gz");
    let bref3 = fixture("ref_chr22.bref3");
    let map = fixture("plink_chr22.map");

    // 1. Stage 2 pre-phased multi-window at nthreads=2
    assert_bit_exact_vs_java(
        "stage2_multi_nthreads2",
        &[
            format!("gt={}", phased.display()),
            format!("ref={}", bref3.display()),
            format!("map={}", map.display()),
            "window=1.5".into(),
            "overlap=0.4".into(),
            "nthreads=2".into(),
        ],
        &[
            "--gt".into(),
            phased.display().to_string(),
            "--ref".into(),
            bref3.display().to_string(),
            "--map".into(),
            map.display().to_string(),
            "--window".into(),
            "1.5".into(),
            "--overlap".into(),
            "0.4".into(),
            "--threads".into(),
            "2".into(),
            "--exact".into(),
        ],
    );

    // 2. Stage 2 pre-phased single-window with AP+GP at nthreads=2
    assert_bit_exact_vs_java(
        "stage2_single_ap_gp_nthreads2",
        &[
            format!("gt={}", phased.display()),
            format!("ref={}", bref3.display()),
            format!("map={}", map.display()),
            "ap=true".into(),
            "gp=true".into(),
            "nthreads=2".into(),
        ],
        &[
            "--gt".into(),
            phased.display().to_string(),
            "--ref".into(),
            bref3.display().to_string(),
            "--map".into(),
            map.display().to_string(),
            "--ap".into(),
            "--gp".into(),
            "--threads".into(),
            "2".into(),
            "--exact".into(),
        ],
    );

    // 3. Stage 3 unphased single-window + ref at nthreads=1
    assert_bit_exact_vs_java(
        "stage3_unphased_single_nthreads1",
        &[
            format!("gt={}", unphased.display()),
            format!("ref={}", bref3.display()),
            format!("map={}", map.display()),
            "nthreads=1".into(),
        ],
        &[
            "--gt".into(),
            unphased.display().to_string(),
            "--ref".into(),
            bref3.display().to_string(),
            "--map".into(),
            map.display().to_string(),
            "--threads".into(),
            "1".into(),
            "--exact".into(),
        ],
    );

    // 4. Stage 3 unphased multi-window + ref at nthreads=1
    assert_bit_exact_vs_java(
        "stage3_unphased_multi_nthreads1",
        &[
            format!("gt={}", unphased.display()),
            format!("ref={}", bref3.display()),
            format!("map={}", map.display()),
            "window=1.5".into(),
            "overlap=0.4".into(),
            "nthreads=1".into(),
        ],
        &[
            "--gt".into(),
            unphased.display().to_string(),
            "--ref".into(),
            bref3.display().to_string(),
            "--map".into(),
            map.display().to_string(),
            "--window".into(),
            "1.5".into(),
            "--overlap".into(),
            "0.4".into(),
            "--threads".into(),
            "1".into(),
            "--exact".into(),
        ],
    );

    // 5. Stage 3 reference-free phasing at nthreads=1
    assert_bit_exact_vs_java(
        "stage3_reffree_nthreads1",
        &[format!("gt={}", unphased.display()), "nthreads=1".into()],
        &[
            "--gt".into(),
            unphased.display().to_string(),
            "--threads".into(),
            "1".into(),
            "--exact".into(),
        ],
    );
}
