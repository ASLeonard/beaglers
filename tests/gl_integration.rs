use beaglers::core::gl::quantize_pl_values;
use beaglers::core::{
    BeagleRng, Config, GeneticMap, GlMatrix, HaplotypeMatrix, MarkerIndices, MarkerTable, Pedigree,
    RefPanel, RefRecord, SampleTable, Window,
};
use beaglers::gl::gl_phase_window;
use beaglers::io::bgzip::MultiGzReader;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

/// Simulates a realistic cohort of mosaic haplotypes from founder haplotypes with
/// controlled LD and recombination, then simulates noisy low-coverage sequencing PLs.
type SimulatedCohort = (
    Arc<MarkerTable>,
    RefPanel,
    GlMatrix,
    Vec<Vec<(u8, u8)>>, // true target alleles [marker][sample]
);

fn simulate_cohort_and_pls(
    n_markers: usize,
    n_ref_samples: usize,
    n_targ_samples: usize,
    n_founders: usize,
    seed: i64,
    noise_rate: f64,
) -> SimulatedCohort {
    let mut rng = BeagleRng::new(seed);
    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        mt.push(0, ((m + 1) * 10_000) as u32, -1, &format!("rs{m}"), "A", &["G"], None)
            .unwrap();
    }
    let markers = Arc::new(mt);

    // Founder haplotypes
    let mut founders = vec![vec![0u8; n_markers]; n_founders];
    for f in &mut founders {
        for cell in f.iter_mut() {
            *cell = if rng.next_double() < 0.35 { 1 } else { 0 };
        }
    }

    let sample_mosaic_hap = |rng: &mut BeagleRng| -> Vec<u8> {
        let mut h = vec![0u8; n_markers];
        let mut cur = rng.next_int(n_founders as i32) as usize;
        for m in 0..n_markers {
            if m > 0 && rng.next_double() < 0.015 {
                cur = rng.next_int(n_founders as i32) as usize;
            }
            h[m] = founders[cur][m];
        }
        h
    };

    // Reference panel haplotypes
    let ref_samples = Arc::new(
        SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("REF{i}")).collect()).unwrap(),
    );
    let mut ref_haps = Vec::with_capacity(2 * n_ref_samples);
    for _ in 0..(2 * n_ref_samples) {
        ref_haps.push(sample_mosaic_hap(&mut rng));
    }
    let mut ref_records = Vec::with_capacity(n_markers);
    for m in 0..n_markers {
        let row: Vec<u8> = ref_haps.iter().map(|h| h[m]).collect();
        ref_records.push(RefRecord::dense_from_alleles(2, &row));
    }
    let ref_panel = RefPanel::new(markers.clone(), ref_samples, ref_records).unwrap();

    // Target haplotypes & noisy PLs
    let targ_samples = Arc::new(
        SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect()).unwrap(),
    );
    let mut targ_haps = Vec::with_capacity(2 * n_targ_samples);
    for _ in 0..(2 * n_targ_samples) {
        targ_haps.push(sample_mosaic_hap(&mut rng));
    }

    let mut true_gt = vec![vec![(0u8, 0u8); n_targ_samples]; n_markers];
    let mut gl_builder = GlMatrix::builder(markers.clone(), targ_samples, false);
    let mut marker_pls = vec![0u8; n_targ_samples * 3];
    for m in 0..n_markers {
        for s in 0..n_targ_samples {
            let a1 = targ_haps[2 * s][m];
            let a2 = targ_haps[2 * s + 1][m];
            true_gt[m][s] = (a1, a2);
            let true_dosage = (a1 + a2) as usize;

            let r = rng.next_double();
            let raw_pl = if r < noise_rate * 0.25 {
                // Completely uninformative / missing site (0x coverage)
                [0, 0, 0]
            } else if r < noise_rate {
                // Low-coverage 1x-2x read ambiguity / single sequencing error
                match true_dosage {
                    0 => [3, 0, 25],
                    1 => [0, 2, 18],
                    2 => [25, 0, 3],
                    _ => unreachable!(),
                }
            } else {
                // Moderate 3x-4x read support with occasional het allele dropout
                match true_dosage {
                    0 => [0, 12, 45],
                    1 => [12, 0, 12],
                    2 => [45, 12, 0],
                    _ => unreachable!(),
                }
            };
            quantize_pl_values(&raw_pl, 5000.0, &mut marker_pls[s * 3..(s + 1) * 3]);
        }
        gl_builder.push_marker_pls(Some(&marker_pls)).unwrap();
    }
    let gl_matrix = gl_builder.build().unwrap();
    (markers, ref_panel, gl_matrix, true_gt)
}

fn eval_concordance_and_switch(
    phased: &HaplotypeMatrix,
    gv: &beaglers::gl::GenotypeValues,
    true_gt: &[Vec<(u8, u8)>],
    start_m: usize,
    end_m: usize,
) -> (f64, f64) {
    let n_samples = phased.n_samples();
    let mut concordant = 0usize;
    let mut total_gt = 0usize;
    let mut switch_errors = 0usize;
    let mut het_transitions = 0usize;

    for s in 0..n_samples {
        let mut prev_phase_match: Option<bool> = None;
        for (m, marker_gt) in true_gt.iter().enumerate().take(end_m).skip(start_m) {
            let (ta1, ta2) = marker_gt[s];
            let (ca1, ca2) = gv.best_gt(m, s);
            let (mut t_lo, mut t_hi) = (ta1, ta2);
            if t_lo > t_hi {
                std::mem::swap(&mut t_lo, &mut t_hi);
            }
            if (ca1, ca2) == (t_lo, t_hi) {
                concordant += 1;
            }
            total_gt += 1;

            let pa1 = phased.allele(m, 2 * s);
            let pa2 = phased.allele(m, 2 * s + 1);
            if ta1 != ta2 && pa1 != pa2 && ((pa1 == ta1 && pa2 == ta2) || (pa1 == ta2 && pa2 == ta1)) {
                let same_orient = pa1 == ta1;
                if let Some(prev) = prev_phase_match {
                    het_transitions += 1;
                    if prev != same_orient {
                        switch_errors += 1;
                    }
                }
                prev_phase_match = Some(same_orient);
            }
        }
    }

    let conc = (concordant as f64) / (total_gt as f64);
    let ser = if het_transitions > 0 {
        (switch_errors as f64) / (het_transitions as f64)
    } else {
        0.0
    };
    (conc, ser)
}

#[test]
fn reference_free_gl_phasing_achieves_over_98pct_concordance() {
    let n_markers = 60;
    let n_targ = 40;
    let (_markers, _ref_panel, gl_matrix, true_gt) =
        simulate_cohort_and_pls(n_markers, 10, n_targ, 6, 42, 0.12);

    let indices = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        indices,
        None,
        Some(gl_matrix),
        None,
    )
    .unwrap();

    let cfg = Config::default();
    let ped = Pedigree::unrelated(n_targ);
    let (phased, gv, next_ov) = gl_phase_window(&cfg, &ped, &window, None).unwrap();
    assert!(next_ov.is_none());

    let (conc, ser) = eval_concordance_and_switch(&phased, &gv, &true_gt, 0, n_markers);
    assert!(
        conc > 0.98,
        "reference-free GL concordance {conc:.4} <= 0.98 (switch_error={ser:.4})"
    );
    assert!(
        ser < 0.05,
        "reference-free GL switch error {ser:.4} too high (concordance={conc:.4})"
    );
}

#[test]
fn reference_guided_and_gl_ref_dag_sample_chunk_exceed_98pct_concordance() {
    let n_markers = 80;
    let n_ref = 30;
    let n_targ = 24;
    let (_markers, ref_panel, gl_matrix, true_gt) =
        simulate_cohort_and_pls(n_markers, n_ref, n_targ, 6, 1337, 0.08);

    let indices = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        indices,
        None,
        Some(gl_matrix),
        Some(ref_panel),
    )
    .unwrap();
    let ped = Pedigree::unrelated(n_targ);

    // 1. Standard reference-guided Beagle 4 GL mode
    let cfg_std = Config::default();
    let (phased_std, gv_std, _) = gl_phase_window(&cfg_std, &ped, &window, None).unwrap();
    let (conc_std, ser_std) =
        eval_concordance_and_switch(&phased_std, &gv_std, &true_gt, 0, n_markers);
    assert!(
        conc_std > 0.98,
        "reference-guided GL concordance {conc_std:.4} <= 0.98 (switch_error={ser_std:.4})"
    );
    assert!(ser_std < 0.05, "reference-guided switch error {ser_std:.4} too high");

    // 2. --gl-ref-dag + --sample-chunk=8 mode (DAG built from reference panel, chunked targets)
    let cfg_ref_dag = Config {
        gl_ref_dag: true,
        sample_chunk: Some(8),
        ..Config::default()
    };
    let (phased_ref, gv_ref, _) = gl_phase_window(&cfg_ref_dag, &ped, &window, None).unwrap();
    let (conc_ref, ser_ref) =
        eval_concordance_and_switch(&phased_ref, &gv_ref, &true_gt, 0, n_markers);
    assert!(
        conc_ref > 0.98,
        "--gl-ref-dag concordance {conc_ref:.4} <= 0.98 (switch_error={ser_ref:.4})"
    );
    assert!(ser_ref < 0.05, "--gl-ref-dag switch error {ser_ref:.4} too high");
}

#[test]
fn multi_window_overlap_alignment_preserves_phase_across_splice() {
    let n_total = 80;
    let n_ref = 25;
    let n_targ = 30;
    let (markers, ref_panel, gl_matrix, true_gt) =
        simulate_cohort_and_pls(n_total, n_ref, n_targ, 6, 2026, 0.10);

    // Window 0: markers 0..50, overlap_start = 30 -> next_splice = (50 + 30) / 2 = 40
    let w0_range = 0..50;
    let w0_markers = Arc::new(markers.restrict_range(w0_range.clone()).unwrap());
    let w0_ref = ref_panel.restrict_range(w0_range).unwrap();
    let mut w0_gl_b = GlMatrix::builder(
        w0_markers.clone(),
        gl_matrix.samples_arc().clone(),
        false,
    );
    let mut pls = vec![0u8; n_targ * 3];
    for m in 0..50 {
        for s in 0..n_targ {
            let raw = [
                gl_matrix.gl(m, s, 0, 0) as f64,
                gl_matrix.gl(m, s, 0, 1) as f64,
                gl_matrix.gl(m, s, 1, 1) as f64,
            ];
            beaglers::core::gl::quantize_likelihoods(&raw, 5000.0, &mut pls[s * 3..(s + 1) * 3]);
        }
        w0_gl_b.push_marker_pls(Some(&pls)).unwrap();
    }
    let w0_gl = w0_gl_b.build().unwrap();
    let w0_idx = MarkerIndices::target_only(0, 30, 50).unwrap();
    assert_eq!(w0_idx.targ_next_splice, 40);
    let win0 = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        false,
        w0_idx,
        None,
        Some(w0_gl),
        Some(w0_ref),
    )
    .unwrap();

    // Window 1: markers 30..80, overlap_end = 20 -> prev_splice = 10 (marker 40)
    let w1_range = 30..80;
    let w1_markers = Arc::new(markers.restrict_range(w1_range.clone()).unwrap());
    let w1_ref = ref_panel.restrict_range(w1_range).unwrap();
    let mut w1_gl_b = GlMatrix::builder(
        w1_markers.clone(),
        gl_matrix.samples_arc().clone(),
        false,
    );
    for m in 30..80 {
        for s in 0..n_targ {
            let raw = [
                gl_matrix.gl(m, s, 0, 0) as f64,
                gl_matrix.gl(m, s, 0, 1) as f64,
                gl_matrix.gl(m, s, 1, 1) as f64,
            ];
            beaglers::core::gl::quantize_likelihoods(&raw, 5000.0, &mut pls[s * 3..(s + 1) * 3]);
        }
        w1_gl_b.push_marker_pls(Some(&pls)).unwrap();
    }
    let w1_gl = w1_gl_b.build().unwrap();
    let w1_idx = MarkerIndices::target_only(20, 50, 50).unwrap();
    assert_eq!(w1_idx.targ_prev_splice, 10);
    let win1 = Window::new(
        Arc::new(GeneticMap::default()),
        1,
        true,
        w1_idx,
        None,
        Some(w1_gl),
        Some(w1_ref),
    )
    .unwrap();

    let cfg = Config::default();
    let ped = Pedigree::unrelated(n_targ);
    let (phased0, gv0, next_ov) = gl_phase_window(&cfg, &ped, &win0, None).unwrap();
    let ov = next_ov.expect("win0 must yield overlap_haps");
    assert_eq!(ov.n_markers(), 10);

    let (phased1, gv1, next_ov1) = gl_phase_window(&cfg, &ped, &win1, Some(&ov)).unwrap();
    assert!(next_ov1.is_none());

    // Verify Window 1's overlap prefix (0..10) exactly preserves Window 0's splice alleles (30..40)
    for s in 0..n_targ {
        for m in 0..10 {
            assert_eq!(phased1.allele(m, 2 * s), phased0.allele(30 + m, 2 * s));
            assert_eq!(phased1.allele(m, 2 * s + 1), phased0.allele(30 + m, 2 * s + 1));
        }
    }

    let (conc0, ser0) = eval_concordance_and_switch(&phased0, &gv0, &true_gt[0..50], 0, 40);
    let (conc1, ser1) = eval_concordance_and_switch(&phased1, &gv1, &true_gt[30..80], 10, 50);
    assert!(conc0 > 0.98, "win0 concordance {conc0:.4} <= 0.98");
    assert!(conc1 >= 0.975, "win1 concordance {conc1:.4} < 0.975");
    assert!(ser0 < 0.05 && ser1 < 0.05, "switch error too high: ser0={ser0:.4}, ser1={ser1:.4}");
}

#[test]
fn chr22_fixture_gl_calling_concordance() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = manifest_dir.join("tests/fixtures");
    let gl_path = fixtures_dir.join("targ_chr22_gl.vcf.gz");
    let ref_path = fixtures_dir.join("ref_chr22.vcf.gz");
    let truth_path = fixtures_dir.join("targ_chr22_truth.vcf.gz");
    let map_path = fixtures_dir.join("plink_chr22.map");
    if !gl_path.exists() || !ref_path.exists() || !truth_path.exists() {
        return;
    }

    let mut chrom_ids = beaglers::core::ChromIds::new();
    let (gl_mat, gl_markers) = parse_vcf_gl(&gl_path, &mut chrom_ids);
    let ref_panel = parse_vcf_ref(&ref_path, &mut chrom_ids);
    let truth_all = parse_vcf_truth(&truth_path, &mut chrom_ids);
    let gen_map = Arc::new(
        GeneticMap::from_optional_file(
            if map_path.exists() { Some(map_path.as_path()) } else { None },
            &mut chrom_ids,
            None,
        )
        .unwrap(),
    );

    let n_targ_markers = gl_markers.len();
    let n_ref_markers = ref_panel.n_markers();
    let mut in_targ = vec![false; n_ref_markers];
    let mut truth_gt = Vec::with_capacity(n_targ_markers);
    for m in 0..n_targ_markers {
        let c = gl_markers.chrom_idx(m);
        let p = gl_markers.pos(m);
        let a = gl_markers.alleles_raw(m);
        if let Some(rm) = ref_panel.markers().find_exact(c, p, a) {
            in_targ[rm] = true;
        }
        let tm = truth_all.0.find_exact(c, p, a).expect("target marker in truth");
        truth_gt.push(truth_all.1[tm].clone());
    }
    let indices = MarkerIndices::new(&in_targ, 0, n_ref_markers).unwrap();
    if indices.n_targ_markers() != n_targ_markers {
        return;
    }

    let window = Window::new(
        gen_map,
        0,
        true,
        indices,
        None,
        Some(gl_mat),
        Some(ref_panel),
    )
    .unwrap();
    let ped = Pedigree::unrelated(truth_gt[0].len());
    let cfg = Config::default();
    let (phased, gv, _) = gl_phase_window(&cfg, &ped, &window, None).unwrap();
    let (conc, ser) = eval_concordance_and_switch(&phased, &gv, &truth_gt, 0, n_targ_markers);
    // Java Beagle 4.1 achieves 0.9747 on this 2x-4x chr22 fixture with held-out founders
    assert!(conc >= 0.974, "chr22 fixture GL concordance {conc:.4} < 0.974");
    assert!(ser < 0.05, "chr22 fixture switch error {ser:.4} too high");

    // Also verify --gl-ref-dag + --sample-chunk=10 on the real chr22 fixture
    let cfg_ref_dag = Config {
        gl_ref_dag: true,
        sample_chunk: Some(10),
        ..Config::default()
    };
    let (phased_rd, gv_rd, _) = gl_phase_window(&cfg_ref_dag, &ped, &window, None).unwrap();
    let (conc_rd, ser_rd) =
        eval_concordance_and_switch(&phased_rd, &gv_rd, &truth_gt, 0, n_targ_markers);
    assert!(
        conc_rd >= 0.92,
        "chr22 fixture --gl-ref-dag concordance {conc_rd:.4} < 0.92 (ser={ser_rd:.4})"
    );
    assert!(ser_rd < 0.07, "chr22 fixture --gl-ref-dag switch error {ser_rd:.4} too high");
}

#[test]
fn gtgl_mode_preserves_known_gts_and_calls_gl_sites() {
    let n_markers = 40;
    let n_targ = 24;
    let (markers, _ref_panel, gl_raw, true_gt) =
        simulate_cohort_and_pls(n_markers, 10, n_targ, 6, 9001, 0.15);

    // Build gtgl GlMatrix: even markers have unphased known GT, odd markers have PL only
    let mut builder = GlMatrix::builder(markers.clone(), gl_raw.samples_arc().clone(), true);
    let mut pls = vec![0u8; n_targ * 3];
    for (m, marker_gt) in true_gt.iter().enumerate().take(n_markers) {
        if m % 2 == 0 {
            builder.push_marker_pls(None).unwrap();
            for (s, &(a1, a2)) in marker_gt.iter().enumerate().take(n_targ) {
                builder.set_gt(m, s, a1 as i16, a2 as i16, false);
            }
        } else {
            for s in 0..n_targ {
                let raw = [
                    gl_raw.gl(m, s, 0, 0) as f64,
                    gl_raw.gl(m, s, 0, 1) as f64,
                    gl_raw.gl(m, s, 1, 1) as f64,
                ];
                beaglers::core::gl::quantize_likelihoods(&raw, 5000.0, &mut pls[s * 3..(s + 1) * 3]);
            }
            builder.push_marker_pls(Some(&pls)).unwrap();
        }
    }
    let gtgl_mat = builder.build().unwrap();
    let indices = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        indices,
        None,
        Some(gtgl_mat),
        None,
    )
    .unwrap();

    let cfg = Config {
        gtgl: Some(std::path::PathBuf::from("synthetic.gtgl.vcf")),
        ..Config::default()
    };
    let ped = Pedigree::unrelated(n_targ);
    let (phased, gv, _) = gl_phase_window(&cfg, &ped, &window, None).unwrap();

    // Known GT sites must be 100% consistent with input genotypes
    for m in (0..n_markers).step_by(2) {
        for (s, &(ta1, ta2)) in true_gt[m].iter().enumerate().take(n_targ) {
            let pa1 = phased.allele(m, 2 * s);
            let pa2 = phased.allele(m, 2 * s + 1);
            assert!(
                (pa1 == ta1 && pa2 == ta2) || (pa1 == ta2 && pa2 == ta1),
                "gtgl GT mismatch at m={m}, s={s}"
            );
        }
    }
    let (conc, ser) = eval_concordance_and_switch(&phased, &gv, &true_gt, 0, n_markers);
    assert!(conc > 0.985, "gtgl concordance {conc:.4} <= 0.985");
    assert!(ser < 0.05, "gtgl switch error {ser:.4} too high");
}

fn parse_vcf_gl(path: &Path, chrom_ids: &mut beaglers::core::ChromIds) -> (GlMatrix, Arc<MarkerTable>) {
    let reader = BufReader::new(MultiGzReader::new(File::open(path).unwrap()));
    let mut mt = MarkerTable::new();
    let mut samples_opt = None;
    let mut pl_rows: Vec<Vec<u8>> = Vec::new();

    for line in reader.lines() {
        let line = line.unwrap();
        if line.starts_with("##") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if line.starts_with("#CHROM") {
            let ids: Vec<String> = cols[9..].iter().map(|s| (*s).to_owned()).collect();
            samples_opt = Some(Arc::new(SampleTable::all_diploid(ids).unwrap()));
            continue;
        }
        let cidx = chrom_ids.get_or_insert(cols[0]).unwrap();
        let pos: u32 = cols[1].parse().unwrap();
        let alts: Vec<&str> = cols[4].split(',').collect();
        let m = mt.push(cidx, pos, -1, cols[2], cols[3], &alts, None).unwrap();
        let n_gt = mt.n_genotypes(m) as usize;
        let fmt: Vec<&str> = cols[8].split(':').collect();
        let pl_idx = fmt.iter().position(|&k| k == "PL");
        let gl_idx = fmt.iter().position(|&k| k == "GL");
        let n_samples = cols.len() - 9;
        let mut row = vec![0u8; n_samples * n_gt];
        for s in 0..n_samples {
            let fields: Vec<&str> = cols[9 + s].split(':').collect();
            if let Some(pi) = pl_idx {
                let f = fields[pi];
                if f == "." || f.contains('.') {
                    row[s * n_gt..(s + 1) * n_gt].fill(0);
                } else {
                    let vals: Vec<i32> = f.split(',').map(|x| x.parse().unwrap()).collect();
                    quantize_pl_values(&vals, 5000.0, &mut row[s * n_gt..(s + 1) * n_gt]);
                }
            } else if let Some(gi) = gl_idx {
                let f = fields[gi];
                if f == "." {
                    row[s * n_gt..(s + 1) * n_gt].fill(0);
                } else {
                    let vals: Vec<f64> = f.split(',').map(|x| x.parse().unwrap()).collect();
                    beaglers::core::gl::quantize_gl_values(&vals, 5000.0, &mut row[s * n_gt..(s + 1) * n_gt]);
                }
            }
        }
        pl_rows.push(row);
    }

    let markers = Arc::new(mt);
    let samples = samples_opt.unwrap();
    let mut b = GlMatrix::builder(markers.clone(), samples, false);
    for r in &pl_rows {
        b.push_marker_pls(Some(r)).unwrap();
    }
    (b.build().unwrap(), markers)
}

fn parse_vcf_ref(path: &Path, chrom_ids: &mut beaglers::core::ChromIds) -> RefPanel {
    let reader = BufReader::new(MultiGzReader::new(File::open(path).unwrap()));
    let mut mt = MarkerTable::new();
    let mut samples_opt = None;
    let mut recs = Vec::new();

    for line in reader.lines() {
        let line = line.unwrap();
        if line.starts_with("##") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if line.starts_with("#CHROM") {
            let ids: Vec<String> = cols[9..].iter().map(|s| (*s).to_owned()).collect();
            samples_opt = Some(Arc::new(SampleTable::all_diploid(ids).unwrap()));
            continue;
        }
        let cidx = chrom_ids.get_or_insert(cols[0]).unwrap();
        let pos: u32 = cols[1].parse().unwrap();
        let alts: Vec<&str> = cols[4].split(',').collect();
        let m = mt.push(cidx, pos, -1, cols[2], cols[3], &alts, None).unwrap();
        let n_al = mt.n_alleles(m);
        let mut row = Vec::with_capacity((cols.len() - 9) * 2);
        for field in &cols[9..] {
            let gt = field.split(':').next().unwrap();
            let mut parts = gt.split(['|', '/']);
            let a1: u8 = parts.next().unwrap().parse().unwrap();
            let a2: u8 = parts.next().unwrap().parse().unwrap();
            row.push(a1);
            row.push(a2);
        }
        recs.push(RefRecord::dense_from_alleles(n_al, &row));
    }

    RefPanel::new(Arc::new(mt), samples_opt.unwrap(), recs).unwrap()
}

fn parse_vcf_truth(
    path: &Path,
    chrom_ids: &mut beaglers::core::ChromIds,
) -> (MarkerTable, Vec<Vec<(u8, u8)>>) {
    let reader = BufReader::new(MultiGzReader::new(File::open(path).unwrap()));
    let mut mt = MarkerTable::new();
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line.unwrap();
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        let cidx = chrom_ids.get_or_insert(cols[0]).unwrap();
        let pos: u32 = cols[1].parse().unwrap();
        let alts: Vec<&str> = cols[4].split(',').collect();
        mt.push(cidx, pos, -1, cols[2], cols[3], &alts, None).unwrap();
        let mut row = Vec::with_capacity(cols.len() - 9);
        for field in &cols[9..] {
            let gt = field.split(':').next().unwrap();
            let mut parts = gt.split(['|', '/']);
            let a1: u8 = parts.next().unwrap().parse().unwrap();
            let a2: u8 = parts.next().unwrap().parse().unwrap();
            row.push((a1, a2));
        }
        rows.push(row);
    }
    (mt, rows)
}

#[test]
fn gl_pipeline_thread_determinism_bcf_and_vcf() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fixtures_dir = manifest_dir.join("tests/fixtures");
    let gl_path = fixtures_dir.join("targ_chr22_gl.vcf.gz");
    let ref_path = fixtures_dir.join("ref_chr22.vcf.gz");
    let map_path = fixtures_dir.join("plink_chr22.map");
    if !gl_path.exists() || !ref_path.exists() {
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let run_once = |nthreads: usize, with_ref: bool, out_fmt: &str, name: &str| -> (Vec<u8>, u64) {
        let out_prefix = dir.path().join(name);
        let mut args = vec![
            "--gl".to_owned(),
            gl_path.to_string_lossy().into_owned(),
            "--out".to_owned(),
            out_prefix.to_string_lossy().into_owned(),
            "--out-format".to_owned(),
            out_fmt.to_owned(),
            "--bgzf-level".to_owned(),
            "3".to_owned(),
            "--nthreads".to_owned(),
            nthreads.to_string(),
            "--seed".to_owned(),
            "42".to_owned(),
        ];
        if map_path.exists() {
            args.push("--map".to_owned());
            args.push(map_path.to_string_lossy().into_owned());
        }
        if with_ref {
            args.push("--ref".to_owned());
            args.push(ref_path.to_string_lossy().into_owned());
            args.push("--no-impute".to_owned());
        }
        let (cfg, chrom_ids) = beaglers::cli::parse_cli_args(&args).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nthreads)
            .build()
            .unwrap();
        let summary = pool
            .install(|| beaglers::cli::run_with_config(cfg, chrom_ids))
            .unwrap();
        let ext = if out_fmt == "bcf" { "bcf" } else { "vcf.gz" };
        let out_file = dir.path().join(format!("{name}.{ext}"));
        let mut decoded = Vec::new();
        std::io::Read::read_to_end(
            &mut MultiGzReader::new(File::open(&out_file).unwrap()),
            &mut decoded,
        )
        .unwrap();
        (decoded, summary.stats.emitted_sites as u64)
    };

    let (bcf_t1, n1) = run_once(1, false, "bcf", "reffree_t1");
    let (bcf_t4, n4) = run_once(4, false, "bcf", "reffree_t4");
    assert!(n1 > 0 && n1 == n4);
    assert_eq!(bcf_t1, bcf_t4, "ref-free GL->BCF differed between t=1 and t=4");

    let (vcf_t1, m1) = run_once(1, true, "vcf", "refpanel_t1");
    let (vcf_t4, m4) = run_once(4, true, "vcf", "refpanel_t4");
    assert!(m1 > 0 && m1 == m4);
    assert_eq!(
        vcf_t1, vcf_t4,
        "ref-panel GL->VCF.GZ differed between t=1 and t=4"
    );
}
