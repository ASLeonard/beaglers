use beaglers::core::{
    BeagleRng, Config, GeneticMap, GlMatrix, HaplotypeMatrix, MarkerIndices, MarkerTable, Pedigree,
    SampleTable, Window,
};
use beaglers::gl::{
    ConsensusPhaser, GenotypeCorrection, GenotypeValues, GlPipelineContext, GlView, HapPair,
    gl_phase_window_with_ctx,
};
use std::sync::Arc;

fn make_markers(n_markers: usize, multiallelic_every: Option<usize>) -> Arc<MarkerTable> {
    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        let pos = ((m + 1) * 1000) as u32;
        if multiallelic_every.is_some_and(|k| m % k == 1) {
            mt.push(0, pos, -1, &format!("m{m}"), "A", &["G", "T"], None)
                .unwrap();
        } else {
            mt.push(0, pos, -1, &format!("m{m}"), "A", &["G"], None)
                .unwrap();
        }
    }
    Arc::new(mt)
}

#[test]
fn consensus_phaser_genotype_correction_and_gv_accumulation() {
    let markers = make_markers(6, Some(2));
    let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());

    // 4 noisy copies of sample 0, majority has 0|1 at het markers 0, 2, 4
    let copies = vec![
        HapPair::new(0, vec![0, 0, 0, 0, 0, 0], vec![1, 0, 1, 0, 1, 0]),
        HapPair::new(0, vec![0, 0, 0, 0, 0, 0], vec![1, 0, 1, 0, 1, 0]),
        HapPair::new(0, vec![1, 0, 1, 0, 1, 0], vec![0, 0, 0, 0, 0, 0]),
        HapPair::new(0, vec![0, 1, 0, 0, 0, 0], vec![0, 1, 1, 0, 1, 0]),
    ];
    let mut consensus = ConsensusPhaser::run(&markers, &copies);
    assert_eq!(consensus.len(), 1);
    // Markers 0, 2, 4 must all be heterozygous in consistent cis phase (either 0|1 or 1|0 across all three)
    assert_ne!(consensus[0].allele1(0), consensus[0].allele2(0));
    assert_eq!(consensus[0].allele1(0), consensus[0].allele1(2));
    assert_eq!(consensus[0].allele1(2), consensus[0].allele1(4));
    assert_eq!(consensus[0].allele1(1), 0);
    assert_eq!(consensus[0].allele2(1), 0);

    // GenotypeCorrection with MaskedEndsGL: set hard GT on markers 0..6 = 1/1 at marker 1 and 5,
    // mask [1, 5) so marker 5 is outside active splice and MUST NOT be corrected while marker 1 IS corrected.
    let mut builder = GlMatrix::builder(markers.clone(), samples.clone(), true);
    for m in 0..6 {
        builder.push_marker_pls(None).unwrap();
        if m == 1 || m == 5 {
            builder.set_gt(m, 0, 1, 1, false);
        }
    }
    let gl_mat = builder.build().unwrap();
    let masked = GlView::new(&gl_mat).with_mask_range(1, 5);
    GenotypeCorrection::run(&mut consensus, &masked, -99999);
    assert_eq!((consensus[0].allele1(1), consensus[0].allele2(1)), (1, 1));
    assert_eq!((consensus[0].allele1(5), consensus[0].allele2(5)), (0, 0));

    // GenotypeValues forward vs reversed accumulation & dosage/GP checks
    let mut gv_fwd = GenotypeValues::new(markers.clone(), samples.clone());
    let mut gv_rev = GenotypeValues::new(markers.clone(), samples.clone());
    let total_gt = markers.total_genotypes() as usize;
    let mut probs_fwd = vec![0.0f64; total_gt];
    let mut probs_rev = vec![0.0f64; total_gt];

    for m in 0..6 {
        let n_gt = markers.n_genotypes(m) as usize;
        let f_off = markers.cum_genotypes(m) as usize;
        probs_fwd[f_off + 1] = 0.8;
        probs_fwd[f_off + n_gt - 1] = 0.2;

        let mut r_off = 0usize;
        for mr in 0..(5 - m) {
            r_off += markers.n_genotypes(5 - mr) as usize;
        }
        probs_rev[r_off + 1] = 0.8;
        probs_rev[r_off + n_gt - 1] = 0.2;
    }
    gv_fwd.add_sample_values(0, &probs_fwd, false);
    gv_rev.add_sample_values(0, &probs_rev, true);
    for m in 0..6 {
        for g in 0..(markers.n_genotypes(m) as usize) {
            assert!((gv_fwd.value(m, 0, g) - gv_rev.value(m, 0, g)).abs() < 1e-6);
        }
    }
    assert_eq!(gv_fwd.best_gt(0, 0), (0, 1));
    // Marker 0: 0.8 * 1 + 0.2 * 2 = 1.2
    assert!((gv_fwd.alt_dosage(0, 0) - 1.2).abs() < 1e-6);

    let _ = Config::default();
    let _ = Pedigree::unrelated(1);
    let _ = HaplotypeMatrix::from_phased_alleles(markers, samples, &[0; 12]).unwrap();
}

#[test]
fn gl_pipeline_context_reuses_shorter_tail_window_deterministically() {
    let n_samples = 16;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("T{i}")).collect()).unwrap(),
    );

    let build_gl_window = |window_index: usize, n_markers: usize, last_window: bool| {
        let markers = make_markers(n_markers, None);
        let mut builder = GlMatrix::builder(markers, samples.clone(), false);
        let mut rng = BeagleRng::new(500 + window_index as i64);
        let mut pls = vec![0u8; n_samples * 3];
        for _ in 0..n_markers {
            for s in 0..n_samples {
                let g = rng.next_int(3) as usize;
                for gt in 0..3 {
                    pls[s * 3 + gt] = if gt == g { 0 } else { 20 };
                }
            }
            builder.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl = builder.build().unwrap();
        let idx = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
        Window::new(
            Arc::new(GeneticMap::default()),
            window_index,
            last_window,
            idx,
            None,
            Some(gl),
            None,
        )
        .unwrap()
    };

    let win_long = build_gl_window(1, 1_200, false);
    let win_tail = build_gl_window(2, 350, true);
    let cfg = Config::default();
    let ped = Pedigree::unrelated(n_samples);

    let run_two_windows = |threads: usize| -> (Vec<u8>, Vec<f32>) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut ctx = GlPipelineContext::default();
            let (p0, _, _) = gl_phase_window_with_ctx(&cfg, &ped, &win_long, None, &mut ctx).unwrap();
            assert_eq!(p0.n_markers(), 1_200);
            let (p1, gv1, _) =
                gl_phase_window_with_ctx(&cfg, &ped, &win_tail, None, &mut ctx).unwrap();
            assert_eq!(p1.n_markers(), 350);
            let mut alleles = Vec::with_capacity(350 * 2 * n_samples);
            let mut probs = Vec::with_capacity(350 * 3 * n_samples);
            for m in 0..350 {
                for s in 0..n_samples {
                    alleles.push(p1.allele(m, 2 * s));
                    alleles.push(p1.allele(m, 2 * s + 1));
                    probs.extend_from_slice(gv1.raw_probs(m, s));
                }
            }
            (alleles, probs)
        })
    };

    let (al_1, pr_1) = run_two_windows(1);
    let (al_4, pr_4) = run_two_windows(4);
    assert_eq!(al_1, al_4, "alleles must be identical between 1 and 4 threads across reused windows");
    assert_eq!(pr_1, pr_4, "GV probs must be bit-identical between 1 and 4 threads across reused windows");
}

#[test]
fn gl_view_biallelic_gl_4_respects_fuzzy_err_and_overlap() {
    let markers = make_markers(4, None);
    let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());

    // 1. Pure-PL matrix: biallelic_gl_4 returns Some even with fuzzy_err and matches gl()
    let mut builder = GlMatrix::builder(markers.clone(), samples.clone(), false);
    builder.push_marker_pls(Some(&[0, 15, 60])).unwrap();
    builder.push_marker_pls(Some(&[30, 0, 20])).unwrap();
    builder.push_marker_pls(Some(&[10, 5, 0])).unwrap();
    builder.push_marker_pls(Some(&[0, 255, 255])).unwrap();
    let gl_pure = builder.build().unwrap();
    let ov = HaplotypeMatrix::from_phased_alleles(
        make_markers(1, None),
        samples.clone(),
        &[0, 1],
    )
    .unwrap();
    let view = GlView::new(&gl_pure)
        .with_overlap(Some(&ov))
        .with_fuzzy_err(0.0001)
        .with_reversed(true);
    for m in 0..4 {
        let pm = view.phys_marker(m);
        if pm < ov.n_markers() {
            assert!(view.biallelic_gl_4(m, 0).is_none());
        } else {
            let fast = view.biallelic_gl_4(m, 0).expect("pure-PL marker should use fast path");
            assert_eq!(
                fast,
                [
                    view.gl(m, 0, 0, 0),
                    view.gl(m, 0, 0, 1),
                    view.gl(m, 0, 1, 0),
                    view.gl(m, 0, 1, 1),
                ]
            );
        }
    }

    // 2. gtgl matrix (gt_alleles = Some): biallelic_gl_4 must still return None
    let mut gt_builder = GlMatrix::builder(markers, samples, true);
    for _ in 0..4 {
        gt_builder.push_marker_pls(Some(&[0, 10, 40])).unwrap();
    }
    gt_builder.set_gt(0, 0, 0, 1, false);
    let gl_gtgl = gt_builder.build().unwrap();
    let gt_view = GlView::new(&gl_gtgl).with_fuzzy_err(0.0001);
    for m in 0..4 {
        assert!(gt_view.biallelic_gl_4(m, 0).is_none());
    }
}

#[test]
fn consensus_phaser_run_with_gv_anchors_overlap_and_bridges_noisy_het() {
    let markers = make_markers(6, None);
    let samples = Arc::new(SampleTable::all_diploid(vec!["P0".into()]).unwrap());
    let mut gv = GenotypeValues::new(markers.clone(), samples);

    // Populate gv so best_gt is (0, 1) at all 6 markers.
    for m in 0..6 {
        gv.add(m, 0, 1, 10.0);
    }

    // 5 copies for sample 0:
    // - m=0 (first het / overlap): 4 copies carry 1|0, 1 carries 0|1 -> must keep 1|0
    // - m=1 (gv override): 3 copies carry 1|1, 2 carry 1|0 -> anchor {0,1} and keep 1|0
    // - m=2 (consistent): 4 copies carry 1|0, 1 carries 0|1 -> keep 1|0
    // - m=3 (all-inconsistent): all 5 copies carry 0|0 -> anchor {0,1}, skip history eviction
    // - m=4 (noisy single-copy flip): copies 1..5 carry 0|0, only copy 0 carries 0|1 (flipped vs its 1|0 history)
    // - m=5 (subsequent het): 4 copies carry 1|0, 1 carries 0|1 -> lags 1..3 outvote noisy lag 0 and keep 1|0
    let copies = vec![
        HapPair::new(0, vec![1, 1, 1, 0, 0, 1], vec![0, 1, 0, 0, 1, 0]),
        HapPair::new(0, vec![1, 1, 1, 0, 0, 1], vec![0, 1, 0, 0, 0, 0]),
        HapPair::new(0, vec![1, 1, 1, 0, 0, 1], vec![0, 0, 0, 0, 0, 0]),
        HapPair::new(0, vec![1, 1, 1, 0, 0, 1], vec![0, 0, 0, 0, 0, 0]),
        HapPair::new(0, vec![0, 1, 0, 0, 0, 0], vec![1, 1, 1, 0, 0, 1]),
    ];

    let out = ConsensusPhaser::run_with_gv(&markers, &copies, &gv);
    assert_eq!(out.len(), 1);
    let hp = &out[0];
    for m in 0..6 {
        let (ba1, ba2) = gv.best_gt(m, 0);
        let (a1, a2) = (hp.allele1(m), hp.allele2(m));
        assert!(
            (a1 == ba1 && a2 == ba2) || (a1 == ba2 && a2 == ba1),
            "marker {m} unphased genotype ({a1},{a2}) != gv.best_gt ({ba1},{ba2})"
        );
    }
    // First het honors overlap orientation 1|0.
    assert_eq!((hp.allele1(0), hp.allele2(0)), (1, 0));
    // gv-overridden marker 1 keeps {0,1} oriented 1|0.
    assert_eq!((hp.allele1(1), hp.allele2(1)), (1, 0));
    // Marker 2 stays 1|0.
    assert_eq!((hp.allele1(2), hp.allele2(2)), (1, 0));
    // Marker 5 bridges across noisy/inconsistent markers 3 and 4 without flipping.
    assert_eq!((hp.allele1(5), hp.allele2(5)), (1, 0));
}
