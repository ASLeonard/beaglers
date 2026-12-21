use beaglers::core::{
    BitArray, Config, GeneticMap, HaplotypeMatrix, MarkerIndices, MarkerTable, Pedigree,
    RefPanel, RefRecord, SampleTable, TargetGT, Window,
};
use beaglers::phase::phase_window;
use std::sync::Arc;

struct SimCohort {
    markers: Arc<MarkerTable>,
    true_targ_alleles: Vec<u8>,
    targ_gt: TargetGT,
    ref_panel: Option<RefPanel>,
}

fn simulate_mosaic_cohort(
    seed: u64,
    n_markers: usize,
    n_targ_samples: usize,
    n_ref_samples: usize,
    n_founders: usize,
    rare_mod: usize,
    missing_pct: usize,
) -> SimCohort {
    let mut rng = fastrand::Rng::with_seed(seed);

    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        // 15_000 bp apart -> 0.015 cM/marker -> 4.5 cM for 300 markers
        mt.push(
            0,
            ((m + 1) * 15_000) as u32,
            -1,
            &format!("rs{m}"),
            "A",
            &["G"],
            None,
        )
        .unwrap();
    }
    let markers = Arc::new(mt);

    // Founder haplotypes: common variants (MAF ~ 0.3-0.5) at non-rare sites
    let mut founders = vec![vec![0u8; n_markers]; n_founders];
    for m in 0..n_markers {
        if rare_mod > 0 && m % rare_mod == 0 {
            continue;
        }
        // Ensure every common site is polymorphic across founders
        let p = 0.25 + 0.25 * rng.f64();
        let mut ones = 0usize;
        for founder in &mut founders {
            if rng.f64() < p {
                founder[m] = 1;
                ones += 1;
            }
        }
        if ones < 2 {
            founders[0][m] = 1;
            founders[1][m] = 1;
        } else if ones > n_founders - 2 {
            founders[0][m] = 0;
            founders[1][m] = 0;
        }
    }

    let total_samples = n_targ_samples + n_ref_samples;
    let total_haps = total_samples * 2;
    let mut hap_founder = vec![vec![0usize; n_markers]; total_haps];
    let mut all_haps = vec![vec![0u8; n_markers]; total_haps];

    // Generate mosaic haplotypes with 1 switch (~4.5 cM window)
    for h in 0..total_haps {
        let f1 = rng.usize(0..n_founders);
        let mut f2 = rng.usize(0..n_founders);
        if f2 == f1 {
            f2 = (f1 + 1) % n_founders;
        }
        let sw = (n_markers / 4) + (rng.usize(0..n_markers / 2));
        for m in 0..n_markers {
            let f = if m < sw { f1 } else { f2 };
            hap_founder[h][m] = f;
            all_haps[h][m] = founders[f][m];
        }
    }

    // Add rare variants (shared by 2-3 haplotypes that carry the same founder at `m`)
    if rare_mod > 0 {
        for m in 0..n_markers {
            if m % rare_mod == 0 {
                let target_f = m % n_founders;
                let mut carriers = 0usize;
                for h in 0..total_haps {
                    if hap_founder[h][m] == target_f {
                        all_haps[h][m] = 1;
                        carriers += 1;
                        if carriers >= 3 {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Build target GT (unphased: randomly scramble heterozygotes, optionally inject missing)
    let n_targ_haps = n_targ_samples * 2;
    let mut true_targ_alleles = vec![0u8; n_markers * n_targ_haps];
    let mut unph_targ_alleles = vec![0i16; n_markers * n_targ_haps];
    for (m, (true_row, unph_row)) in true_targ_alleles
        .chunks_mut(n_targ_haps)
        .zip(unph_targ_alleles.chunks_mut(n_targ_haps))
        .enumerate()
    {
        for s in 0..n_targ_samples {
            let h1 = s << 1;
            let h2 = h1 | 1;
            let a1 = all_haps[h1][m];
            let a2 = all_haps[h2][m];
            true_row[h1] = a1;
            true_row[h2] = a2;

            if missing_pct > 0 && (rng.usize(0..100)) < missing_pct {
                unph_row[h1] = -1;
                unph_row[h2] = -1;
            } else if a1 != a2 && rng.bool() {
                unph_row[h1] = a2 as i16;
                unph_row[h2] = a1 as i16;
            } else {
                unph_row[h1] = a1 as i16;
                unph_row[h2] = a2 as i16;
            }
        }
    }

    let targ_samples = Arc::new(
        SampleTable::all_diploid((0..n_targ_samples).map(|i| format!("T{i}")).collect()).unwrap(),
    );
    let phased_bits = BitArray::new(n_markers * n_targ_samples);
    let targ_gt =
        TargetGT::new(markers.clone(), targ_samples, unph_targ_alleles, phased_bits).unwrap();

    let ref_panel = if n_ref_samples > 0 {
        let ref_samples = Arc::new(
            SampleTable::all_diploid((0..n_ref_samples).map(|i| format!("R{i}")).collect())
                .unwrap(),
        );
        let records = (0..n_markers)
            .map(|m| {
                let row: Vec<u8> = all_haps[n_targ_haps..total_haps]
                    .iter()
                    .map(|hap| hap[m])
                    .collect();
                RefRecord::dense_from_alleles(2, &row)
            })
            .collect();
        Some(RefPanel::new(markers.clone(), ref_samples, records).unwrap())
    } else {
        None
    };

    SimCohort {
        markers,
        true_targ_alleles,
        targ_gt,
        ref_panel,
    }
}

fn measure_switch_error_and_concordance(
    true_alleles: &[u8],
    phased: &HaplotypeMatrix,
    m_range: std::ops::Range<usize>,
) -> (f64, usize, usize, usize, usize) {
    let n_samples = phased.n_samples();
    let n_haps = phased.n_haps();
    let mut switches = 0usize;
    let mut het_transitions = 0usize;
    let mut gt_matches = 0usize;
    let mut gt_total = 0usize;

    for s in 0..n_samples {
        let h1 = s << 1;
        let h2 = h1 | 1;
        let mut prev_same: Option<bool> = None;
        for m in m_range.clone() {
            let t1 = true_alleles[m * n_haps + h1];
            let t2 = true_alleles[m * n_haps + h2];
            let p1 = phased.allele(m, h1);
            let p2 = phased.allele(m, h2);
            gt_total += 1;
            if (p1 == t1 && p2 == t2) || (p1 == t2 && p2 == t1) {
                gt_matches += 1;
            }
            if t1 != t2 && ((p1 == t1 && p2 == t2) || (p1 == t2 && p2 == t1)) {
                let cur_same = p1 == t1;
                if let Some(prev) = prev_same {
                    het_transitions += 1;
                    if cur_same != prev {
                        switches += 1;
                    }
                }
                prev_same = Some(cur_same);
            }
        }
    }
    let ser = if het_transitions == 0 {
        0.0
    } else {
        (switches as f64) / (het_transitions as f64)
    };
    (ser, switches, het_transitions, gt_matches, gt_total)
}

#[test]
fn reference_free_mosaic_phasing_with_stage2_rare_and_missing() {
    let n_markers = 300;
    let n_targ_samples = 160;
    // rare_mod=3 => ~33% rare sites with <= 3 carriers; rare=0.02 => max_carriers=3 => Stage 2 exercised!
    let sim = simulate_mosaic_cohort(202501, n_markers, n_targ_samples, 0, 12, 3, 1);

    let cfg = Config {
        rare: 0.02,
        threads: 2,
        seed: 12345,
        ..Default::default()
    };
    let ped = Pedigree::unrelated(n_targ_samples);
    let mi = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        Some(sim.targ_gt),
        None,
        None,
    )
    .unwrap();

    let (phased, next_ov) = phase_window(&cfg, &ped, &window, None, None).unwrap();
    assert!(next_ov.is_none());

    let (ser, switches, transitions, gt_matches, gt_total) =
        measure_switch_error_and_concordance(&sim.true_targ_alleles, &phased, 0..n_markers);
    let concordance = (gt_matches as f64) / (gt_total as f64);
    eprintln!(
        "Ref-free Stage1+Stage2: SER = {:.4}% ({switches}/{transitions}), GT concordance = {:.4}%",
        ser * 100.0,
        concordance * 100.0
    );
    assert!(
        ser < 0.015,
        "reference-free switch error rate {ser:.4} >= 0.015"
    );
    assert!(
        concordance > 0.99,
        "genotype concordance {concordance:.4} <= 0.99"
    );
}

#[test]
fn reference_panel_mosaic_phasing_with_stage2_rare_variants() {
    let n_markers = 300;
    let n_targ_samples = 80;
    let n_ref_samples = 120;
    // Total 200 samples; rare=0.02 => max_carriers=4 => 3-carrier variants go to Stage 2
    let sim = simulate_mosaic_cohort(202502, n_markers, n_targ_samples, n_ref_samples, 12, 3, 0);

    let cfg = Config {
        rare: 0.02,
        threads: 2,
        seed: 12345,
        ..Default::default()
    };
    let ped = Pedigree::unrelated(n_targ_samples);
    let mi = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        Some(sim.targ_gt),
        None,
        sim.ref_panel,
    )
    .unwrap();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let (phased, next_ov) = phase_window(&cfg, &ped, &window, None, Some(&pool)).unwrap();
    assert!(next_ov.is_none());

    let (ser, switches, transitions, gt_matches, gt_total) =
        measure_switch_error_and_concordance(&sim.true_targ_alleles, &phased, 0..n_markers);
    eprintln!(
        "Ref-panel Stage1+Stage2: SER = {:.4}% ({switches}/{transitions}), GT = {gt_matches}/{gt_total}",
        ser * 100.0
    );
    assert_eq!(gt_matches, gt_total, "non-missing genotypes must be preserved 100%");
    assert!(
        ser < 0.015,
        "reference-panel switch error rate {ser:.4} >= 0.015"
    );
}

#[test]
fn two_window_overlap_splicing_preserves_phase_continuity() {
    let total_markers = 360;
    let n_targ_samples = 140;
    let sim = simulate_mosaic_cohort(202503, total_markers, n_targ_samples, 0, 12, 0, 0);

    let cfg = Config {
        threads: 2,
        seed: 12345,
        ..Default::default()
    };
    let ped = Pedigree::unrelated(n_targ_samples);
    let gen_map = Arc::new(GeneticMap::default());

    // Window 0: markers 0..220, overlap_start = 140 => next_splice = (220 + 140)/2 = 180
    // overlap passed to Window 1: 140..180 (40 markers)
    let w0_end = 220;
    let w0_ov_start = 140;
    let w0_targ = sim.targ_gt.restrict_range(0..w0_end).unwrap();
    let mi0 = MarkerIndices::target_only(0, w0_ov_start, w0_end).unwrap();
    assert_eq!(mi0.next_splice, 180);
    let win0 = Window::new(gen_map.clone(), 0, false, mi0, Some(w0_targ), None, None).unwrap();

    let (phased0, ov0) = phase_window(&cfg, &ped, &win0, None, None).unwrap();
    let ov0 = ov0.expect("Window 0 must produce phased_overlap for Window 1");
    assert_eq!(ov0.n_markers(), 40);

    // Window 1: markers 140..360 (220 markers), overlap_end = 80 => prev_splice = 40 (global marker 180!)
    let w1_start = 140;
    let w1_len = total_markers - w1_start;
    let w1_targ = sim.targ_gt.restrict_range(w1_start..total_markers).unwrap();
    let mi1 = MarkerIndices::target_only(80, w1_len, w1_len).unwrap();
    assert_eq!(mi1.prev_splice, 40);
    let win1 = Window::new(gen_map, 1, true, mi1, Some(w1_targ), None, None).unwrap();

    let (phased1, ov1) = phase_window(&cfg, &ped, &win1, Some(ov0.clone()), None).unwrap();
    assert!(ov1.is_none());

    // Verify exact haplotype equality across the spliced overlap [0..40) of Window 1 == [140..180) of Window 0
    for m in 0..40 {
        for h in 0..(n_targ_samples * 2) {
            assert_eq!(
                phased1.allele(m, h),
                phased0.allele(140 + m, h),
                "spliced overlap mismatch at local marker {m}, hap {h}"
            );
        }
    }

    // Splice Window 0 [0..180) and Window 1 [40..220) into a full 360-marker HaplotypeMatrix
    let n_haps = n_targ_samples * 2;
    let mut spliced_alleles = Vec::with_capacity(total_markers * n_haps);
    for m in 0..180 {
        for h in 0..n_haps {
            spliced_alleles.push(phased0.allele(m, h));
        }
    }
    for m in 40..w1_len {
        for h in 0..n_haps {
            spliced_alleles.push(phased1.allele(m, h));
        }
    }
    let full_phased = HaplotypeMatrix::from_phased_alleles(
        sim.markers.clone(),
        sim.targ_gt.samples_arc().clone(),
        &spliced_alleles,
    )
    .unwrap();

    let (ser, switches, transitions, gt_matches, gt_total) =
        measure_switch_error_and_concordance(&sim.true_targ_alleles, &full_phased, 0..total_markers);
    eprintln!(
        "2-window spliced: SER = {:.4}% ({switches}/{transitions}), GT = {gt_matches}/{gt_total}",
        ser * 100.0
    );
    assert_eq!(gt_matches, gt_total);
    assert!(
        ser < 0.015,
        "2-window spliced switch error rate {ser:.4} >= 0.015"
    );
}

#[test]
fn already_phased_and_single_marker_windows_and_em_off() {
    // 1. Already-phased window returns exact haplotypes untouched
    let mut mt = MarkerTable::new();
    for m in 0..10 {
        mt.push(0, ((m + 1) * 10_000) as u32, -1, &format!("p{m}"), "A", &["G"], None)
            .unwrap();
    }
    let markers = Arc::new(mt);
    let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into(), "S1".into()]).unwrap());
    let mut alleles = Vec::with_capacity(10 * 4);
    for m in 0..10 {
        alleles.extend_from_slice(&[0, 1, 1, (m % 2) as i16]);
    }
    let mut phased = BitArray::new(10 * 2);
    for i in 0..20 {
        phased.set(i);
    }
    let tgt = TargetGT::new(markers.clone(), samples.clone(), alleles.clone(), phased).unwrap();
    let cfg = Config::default();
    let ped = Pedigree::unrelated(2);
    let mi = MarkerIndices::target_only(0, 10, 10).unwrap();
    let win = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        Some(tgt),
        None,
        None,
    )
    .unwrap();
    let (out, ov) = phase_window(&cfg, &ped, &win, None, None).unwrap();
    assert!(ov.is_none());
    for m in 0..10 {
        for h in 0..4 {
            assert_eq!(out.allele(m, h) as i16, alleles[m * 4 + h]);
        }
    }

    // 2. Single-marker window with missing allele imputed to major allele
    let mut mt1 = MarkerTable::new();
    mt1.push(0, 10_000, -1, "single", "A", &["G"], None).unwrap();
    let m1 = Arc::new(mt1);
    let tgt1 = TargetGT::new(m1, samples, vec![1, 1, 1, -1], BitArray::new(2)).unwrap();
    let mi1 = MarkerIndices::target_only(0, 1, 1).unwrap();
    let win1 = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi1,
        Some(tgt1),
        None,
        None,
    )
    .unwrap();
    let (out1, _) = phase_window(&cfg, &ped, &win1, None, None).unwrap();
    assert_eq!(out1.allele(0, 3), 1);

    // 3. EM disabled mode still phases accurately
    let sim = simulate_mosaic_cohort(202504, 200, 100, 0, 10, 0, 0);
    let cfg_no_em = Config {
        em: false,
        threads: 2,
        seed: 12345,
        ..Default::default()
    };
    let ped_em = Pedigree::unrelated(100);
    let mi_em = MarkerIndices::target_only(0, 200, 200).unwrap();
    let win_em = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi_em,
        Some(sim.targ_gt),
        None,
        None,
    )
    .unwrap();
    let (phased_no_em, _) = phase_window(&cfg_no_em, &ped_em, &win_em, None, None).unwrap();
    let (ser, _, _, gt_matches, gt_total) =
        measure_switch_error_and_concordance(&sim.true_targ_alleles, &phased_no_em, 0..200);
    assert_eq!(gt_matches, gt_total);
    assert!(ser < 0.015, "em=false switch error rate {ser:.4} >= 0.015");
}

#[test]
fn multiallelic_markers_phase_accurately() {
    let n_markers = 160;
    let n_samples = 80;
    let n_founders = 8;
    let mut rng = fastrand::Rng::with_seed(998877);

    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        if m % 4 == 0 {
            mt.push(0, ((m + 1) * 20_000) as u32, -1, &format!("ma{m}"), "A", &["C", "G"], None)
                .unwrap();
        } else {
            mt.push(0, ((m + 1) * 20_000) as u32, -1, &format!("bi{m}"), "A", &["G"], None)
                .unwrap();
        }
    }
    let markers = Arc::new(mt);
    let mut founders = vec![vec![0u8; n_markers]; n_founders];
    for m in 0..n_markers {
        let n_al = markers.n_alleles(m) as i32;
        for founder in &mut founders {
            founder[m] = rng.usize(0..n_al as usize) as u8;
        }
    }

    let n_haps = n_samples * 2;
    let mut true_alleles = vec![0u8; n_markers * n_haps];
    let mut unph_alleles = vec![0i16; n_markers * n_haps];
    let mut hap_alleles = vec![vec![0u8; n_markers]; n_haps];
    for hap in &mut hap_alleles {
        let f1 = rng.usize(0..n_founders);
        let f2 = (f1 + 1) % n_founders;
        let sw = n_markers / 2;
        for m in 0..n_markers {
            hap[m] = if m < sw { founders[f1][m] } else { founders[f2][m] };
        }
    }
    for m in 0..n_markers {
        for s in 0..n_samples {
            let h1 = s << 1;
            let h2 = h1 | 1;
            let a1 = hap_alleles[h1][m];
            let a2 = hap_alleles[h2][m];
            true_alleles[m * n_haps + h1] = a1;
            true_alleles[m * n_haps + h2] = a2;
            if a1 != a2 && rng.bool() {
                unph_alleles[m * n_haps + h1] = a2 as i16;
                unph_alleles[m * n_haps + h2] = a1 as i16;
            } else {
                unph_alleles[m * n_haps + h1] = a1 as i16;
                unph_alleles[m * n_haps + h2] = a2 as i16;
            }
        }
    }

    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("M{i}")).collect()).unwrap(),
    );
    let targ_gt =
        TargetGT::new(markers, samples, unph_alleles, BitArray::new(n_markers * n_samples))
            .unwrap();
    let cfg = Config {
        seed: 12345,
        ..Config::default()
    };
    let ped = Pedigree::unrelated(n_samples);
    let mi = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let win = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        Some(targ_gt),
        None,
        None,
    )
    .unwrap();
    let (phased, _) = phase_window(&cfg, &ped, &win, None, None).unwrap();
    let (ser, switches, transitions, gt_matches, gt_total) =
        measure_switch_error_and_concordance(&true_alleles, &phased, 0..n_markers);
    eprintln!("Multiallelic SER = {:.4}% ({switches}/{transitions})", ser * 100.0);
    assert_eq!(gt_matches, gt_total);
    assert!(ser < 0.015, "multiallelic switch error rate {ser:.4} >= 0.015");
}
