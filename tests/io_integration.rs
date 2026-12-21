use beaglers::core::{
    BedMultiallelic, ChromIds, Config, GeneticMap, HaplotypeMatrix, Pedigree, PlinkGenMap,
    RefRecord, SampleTable,
};
use beaglers::imp::{ImpData, impute_window};
use beaglers::io::bcf::{BcfGlReader, BcfTargetReader};
use beaglers::io::bref3::Bref3Reader;
use beaglers::io::plink_bed::{
    PlinkBedReader, PlinkBedWriter, is_strand_ambiguous_snp, reconcile_target_gt,
};
use beaglers::io::sliding_window::{
    GlSlidingWindow, RefGlSlidingWindow, RefTargSlidingWindow, TargSlidingWindow,
};
use beaglers::io::vcf::{VcfGlReader, VcfImputedWriter, VcfRefReader, VcfTargetReader};
use beaglers::io::{ExcludeFilters, ImputedWriter, new_shared_chrom_ids};
use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::tempdir;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
}

#[test]
fn bref3_vs_vcf_exact_parity_600_markers_240_haps() {
    let dir = fixtures_dir();
    let bref_path = dir.join("ref_chr22.bref3");
    let vcf_path = dir.join("ref_chr22.vcf.gz");

    let mut bref_reader = Bref3Reader::open(&bref_path).unwrap();
    let bref_panel = bref_reader.read_all().unwrap();

    let mut vcf_reader = VcfRefReader::open(&vcf_path).unwrap();
    let vcf_panel = vcf_reader.read_all().unwrap();

    assert_eq!(bref_panel.n_markers(), 600);
    assert_eq!(bref_panel.n_samples(), 120);
    assert_eq!(bref_panel.n_haps(), 240);

    assert_eq!(vcf_panel.n_markers(), 600);
    assert_eq!(vcf_panel.n_samples(), 120);
    assert_eq!(vcf_panel.n_haps(), 240);
    assert_eq!(bref_panel.samples().ids(), vcf_panel.samples().ids());

    let mut seq_coded_count = 0usize;
    let mut allele_coded_count = 0usize;
    let mut blocks = HashSet::new();

    let mut prev_bref_seq: Option<usize> = None;
    let mut prev_vcf_seq: Option<usize> = None;
    for m in 0..600 {
        assert_eq!(
            bref_panel.markers().pos(m),
            vcf_panel.markers().pos(m),
            "pos mismatch at marker {m}"
        );
        assert_eq!(
            bref_panel.markers().id(m),
            vcf_panel.markers().id(m),
            "id mismatch at marker {m}"
        );
        assert_eq!(
            bref_panel.markers().alleles_raw(m),
            vcf_panel.markers().alleles_raw(m),
            "alleles mismatch at marker {m}"
        );
        assert_eq!(
            bref_panel.markers().n_alleles(m),
            vcf_panel.markers().n_alleles(m)
        );
        match (bref_panel.record(m), vcf_panel.record(m)) {
            (RefRecord::SeqCoded { block_id, .. }, RefRecord::SeqCoded { .. }) => {
                seq_coded_count += 1;
                blocks.insert(*block_id);
                let bref_split = prev_bref_seq
                    .is_some_and(|p| !bref_panel.record(m).same_seq_block(bref_panel.record(p)));
                let vcf_split = prev_vcf_seq
                    .is_some_and(|p| !vcf_panel.record(m).same_seq_block(vcf_panel.record(p)));
                assert_eq!(bref_split, vcf_split, "SeqCoded block split mismatch at marker {m}");
                prev_bref_seq = Some(m);
                prev_vcf_seq = Some(m);
            }
            (RefRecord::AlleleCoded { .. }, RefRecord::AlleleCoded { .. }) => {
                allele_coded_count += 1;
            }
            (b, v) => panic!("RefRecord variant mismatch at marker {m}: bref={b:?}, vcf={v:?}"),
        }

        for h in 0..240 {
            assert_eq!(
                bref_panel.allele(m, h),
                vcf_panel.allele(m, h),
                "allele mismatch at marker {m}, hap {h}"
            );
        }
    }

    assert!(seq_coded_count > 0, "expected SeqCoded records in bref3");
    assert!(
        allele_coded_count > 0,
        "expected AlleleCoded rare records in bref3"
    );
    assert!(!blocks.is_empty());
}

#[test]
fn roundtrip_vcf_to_bed_to_vcf_and_allele_reconciliation() {
    let dir = fixtures_dir();
    let ref_bref = dir.join("ref_chr22.bref3");
    let unphased_vcf = dir.join("targ_chr22_unphased.vcf.gz");
    let plink_prefix = dir.join("targ_chr22_plink");

    // 1. Read unphased target VCF and reference bref3
    let shared_ids = new_shared_chrom_ids();
    let mut bref_reader =
        Bref3Reader::open_with(&ref_bref, shared_ids.clone(), ExcludeFilters::default()).unwrap();
    let ref_panel = bref_reader.read_all().unwrap();

    let mut vcf_targ_reader = VcfTargetReader::open_with(
        &unphased_vcf,
        shared_ids.clone(),
        ExcludeFilters::default(),
        None,
    )
    .unwrap();
    let vcf_gt = vcf_targ_reader.read_all().unwrap();
    assert_eq!(vcf_gt.n_markers(), 200);
    assert_eq!(vcf_gt.n_samples(), 40);

    // 2. Round-trip VCF -> BED -> VCF -> TargetGT
    let tmp = tempdir().unwrap();
    let bed_out_prefix = tmp.path().join("roundtrip_bed");
    {
        let ids_guard = shared_ids.read().unwrap();
        let mut bed_writer = PlinkBedWriter::new(&bed_out_prefix);
        bed_writer.write_target_gt(&vcf_gt, &ids_guard).unwrap();
        assert_eq!(bed_writer.written_sites(), 200);
    }

    let mut rt_bed_reader = PlinkBedReader::open_with(
        &bed_out_prefix,
        shared_ids.clone(),
        ExcludeFilters::default(),
    )
    .unwrap();
    let rt_bed_gt = rt_bed_reader.read_all().unwrap();
    assert_eq!(rt_bed_gt.n_markers(), 200);
    assert_eq!(rt_bed_gt.n_samples(), 40);

    let vcf_out_path = tmp.path().join("roundtrip.vcf.gz");
    {
        let ids_guard = shared_ids.read().unwrap();
        let mut vcf_writer = VcfImputedWriter::new(&vcf_out_path);
        vcf_writer.write_target_gt(&rt_bed_gt, &ids_guard).unwrap();
        assert_eq!(vcf_writer.written_sites(), 200);
    }

    let mut rt_vcf_reader = VcfTargetReader::open_with(
        &vcf_out_path,
        shared_ids.clone(),
        ExcludeFilters::default(),
        None,
    )
    .unwrap();
    let rt_vcf_gt = rt_vcf_reader.read_all().unwrap();
    assert_eq!(rt_vcf_gt.n_markers(), 200);

    // Verify exact diploid dosage parity across all 200 x 40 genotypes
    for m in 0..200 {
        assert_eq!(rt_vcf_gt.markers().pos(m), vcf_gt.markers().pos(m));
        assert_eq!(
            rt_vcf_gt.markers().alleles_raw(m),
            vcf_gt.markers().alleles_raw(m)
        );
        for s in 0..40 {
            let h1 = s << 1;
            let h2 = h1 | 1;
            let orig_a1 = vcf_gt.allele(m, h1);
            let orig_a2 = vcf_gt.allele(m, h2);
            let rt_a1 = rt_vcf_gt.allele(m, h1);
            let rt_a2 = rt_vcf_gt.allele(m, h2);
            if orig_a1 < 0 {
                assert_eq!((rt_a1, rt_a2), (-1, -1));
            } else {
                assert_eq!(rt_a1 + rt_a2, orig_a1 + orig_a2, "dosage mismatch at m={m}, s={s}");
            }
        }
    }

    // 3. Reconcile targ_chr22_plink against ref_chr22.bref3:
    //    (a) allow_strand_flip = false: 40 swapped flipped, 5 strand-flipped dropped
    let mut plink_reader_no_flip = PlinkBedReader::open_with(
        &plink_prefix,
        shared_ids.clone(),
        ExcludeFilters::default(),
    )
    .unwrap();
    let raw_plink_gt = plink_reader_no_flip.read_all().unwrap();
    assert_eq!(raw_plink_gt.n_markers(), 200);

    let (rec_no_flip, matched_no_flip, stats_no_flip) =
        reconcile_target_gt(&raw_plink_gt, ref_panel.markers(), false).unwrap();
    assert_eq!(stats_no_flip.swapped, 40);
    assert_eq!(stats_no_flip.strand_flipped, 0);
    assert_eq!(stats_no_flip.dropped_mismatch, 5);
    assert_eq!(stats_no_flip.dropped_ambiguous, 0);
    assert_eq!(stats_no_flip.total_kept(), 195);
    assert_eq!(rec_no_flip.n_markers(), 195);

    //    (b) allow_strand_flip = true: 27 non-ambiguous swapped flipped, 5 strand-flipped recovered,
    //        all 57 strand-ambiguous A/T and C/G SNPs dropped (143 kept)
    let (rec_flip, matched_flip, stats_flip) =
        reconcile_target_gt(&raw_plink_gt, ref_panel.markers(), true).unwrap();
    assert_eq!(stats_flip.exact, 111);
    assert_eq!(stats_flip.swapped, 27);
    assert_eq!(stats_flip.strand_flipped, 5);
    assert_eq!(stats_flip.dropped_mismatch, 0);
    assert_eq!(stats_flip.dropped_ambiguous, 57);
    assert_eq!(rec_flip.n_markers(), 143);
    assert_eq!(
        rec_flip.n_markers() + stats_flip.dropped_ambiguous,
        200
    );

    // Check no ambiguous A/T or C/G remains and every kept marker matches unphased VCF dosages
    for (new_m, &ref_m) in matched_flip.iter().enumerate() {
        let rm = rec_flip.markers();
        let ref_al = rm.ref_allele(new_m);
        let alt_al = rm.alt_raw(new_m);
        assert!(
            !is_strand_ambiguous_snp(ref_al, alt_al),
            "strand-ambiguous SNP should have been dropped at new_m={new_m}"
        );
        assert_eq!(rm.pos(new_m), ref_panel.markers().pos(ref_m));
        assert_eq!(rm.alleles_raw(new_m), ref_panel.markers().alleles_raw(ref_m));

        // Find corresponding marker in vcf_gt (array markers are ref_m / 3)
        let orig_arr_m = ref_m / 3;
        assert_eq!(vcf_gt.markers().pos(orig_arr_m), rm.pos(new_m));
        for s in 0..40 {
            let h1 = s << 1;
            let h2 = h1 | 1;
            let va1 = vcf_gt.allele(orig_arr_m, h1);
            let va2 = vcf_gt.allele(orig_arr_m, h2);
            let pa1 = rec_flip.allele(new_m, h1);
            let pa2 = rec_flip.allele(new_m, h2);
            if va1 < 0 {
                assert_eq!((pa1, pa2), (-1, -1));
            } else {
                assert_eq!(
                    pa1 + pa2,
                    va1 + va2,
                    "reconciled PLINK dosage mismatch at ref_m={ref_m}, s={s}"
                );
            }
        }
    }
    // Verify dosage parity across all 195 kept markers in no-flip mode (including all 40 swapped SNPs)
    for (new_m, &ref_m) in matched_no_flip.iter().enumerate() {
        let orig_arr_m = ref_m / 3;
        for s in 0..40 {
            let h1 = s << 1;
            let h2 = h1 | 1;
            let va1 = vcf_gt.allele(orig_arr_m, h1);
            let va2 = vcf_gt.allele(orig_arr_m, h2);
            let pa1 = rec_no_flip.allele(new_m, h1);
            let pa2 = rec_no_flip.allele(new_m, h2);
            if va1 < 0 {
                assert_eq!((pa1, pa2), (-1, -1));
            } else {
                assert_eq!(pa1 + pa2, va1 + va2);
            }
        }
    }
}

#[test]
fn multi_window_sliding_window_ref_targ_and_targ_only() {
    let dir = fixtures_dir();
    let ref_bref = dir.join("ref_chr22.bref3");
    let targ_vcf = dir.join("targ_chr22_unphased.vcf.gz");
    let map_path = dir.join("plink_chr22.map");

    let shared_ids = new_shared_chrom_ids();
    let gen_map = {
        let mut ids_guard = shared_ids.write().unwrap();
        Arc::new(GeneticMap::Plink(
            PlinkGenMap::from_file(&map_path, &mut ids_guard, None).unwrap(),
        ))
    };

    // 1. RefTargSlidingWindow with window=1.5 cM, overlap=0.4 cM
    let ref_reader =
        Bref3Reader::open_with(&ref_bref, shared_ids.clone(), ExcludeFilters::default()).unwrap();
    let targ_reader = VcfTargetReader::open_with(
        &targ_vcf,
        shared_ids.clone(),
        ExcludeFilters::default(),
        None,
    )
    .unwrap();

    let mut sw = RefTargSlidingWindow::new(
        ref_reader,
        targ_reader,
        Arc::clone(&gen_map),
        None,
        1.5,
        4_000_000,
        0.4,
        true,
        false,
    )
    .unwrap();

    let mut windows = Vec::new();
    while let Some(w) = sw.next_window().unwrap() {
        assert!(w.ref_gt.is_some());
        assert!(w.targ_gt.is_some());
        assert!(w.restrict_ref_gt.is_some());
        windows.push(w);
    }

    assert!(
        windows.len() >= 2,
        "expected multiple windows with window=1.5 overlap=0.4 over ~3.15 cM, got {}",
        windows.len()
    );
    assert!(!windows[0].last_window);
    assert!(windows.last().unwrap().last_window);
    assert_eq!(windows[0].indices.overlap_end, 0);
    assert_eq!(sw.cum_markers(), 600);
    assert_eq!(sw.cum_targ_markers(), 200);

    // Check overlap marker alignment between consecutive windows
    for pair in windows.windows(2) {
        let w_prev = &pair[0];
        let w_next = &pair[1];
        let prev_ref = w_prev.ref_gt.as_ref().unwrap();
        let next_ref = w_next.ref_gt.as_ref().unwrap();
        let ov_count = prev_ref.n_markers() - w_prev.indices.overlap_start;
        assert_eq!(w_next.indices.overlap_end, ov_count);
        assert!(ov_count > 0);
        for k in 0..ov_count {
            let pm = w_prev.indices.overlap_start + k;
            assert_eq!(prev_ref.markers().pos(pm), next_ref.markers().pos(k));
            assert_eq!(
                prev_ref.markers().alleles_raw(pm),
                next_ref.markers().alleles_raw(k)
            );
        }
    }

    // 2. RefTargSlidingWindow directly with PLINK BED target + allow_strand_flip = true
    let plink_prefix = dir.join("targ_chr22_plink");
    let ref_reader2 =
        Bref3Reader::open_with(&ref_bref, shared_ids.clone(), ExcludeFilters::default()).unwrap();
    let bed_reader2 = PlinkBedReader::open_with(
        &plink_prefix,
        shared_ids.clone(),
        ExcludeFilters::default(),
    )
    .unwrap();
    let mut plink_sw = RefTargSlidingWindow::new(
        ref_reader2,
        bed_reader2,
        Arc::clone(&gen_map),
        None,
        1.5,
        4_000_000,
        0.4,
        true,
        true,
    )
    .unwrap();
    let mut plink_windows = 0usize;
    while let Some(w) = plink_sw.next_window().unwrap() {
        assert!(w.restrict_ref_gt.is_some());
        plink_windows += 1;
    }
    assert!(plink_windows >= 2);
    assert_eq!(plink_sw.cum_markers(), 600);
    assert_eq!(plink_sw.cum_targ_markers(), 143);

    // 3. TargSlidingWindow (target-only) with PLINK BED + .bim fallback cM map
    let mut bed_reader3 = PlinkBedReader::open_with(
        &plink_prefix,
        shared_ids.clone(),
        ExcludeFilters::default(),
    )
    .unwrap();
    let bim_map = Arc::new(bed_reader3.bim_genetic_map().clone());
    assert!(matches!(&*bim_map, GeneticMap::Plink(_)));
    let _ = &mut bed_reader3;
    let mut targ_sw =
        TargSlidingWindow::new(bed_reader3, bim_map, None, 1.5, 4_000_000, 0.4).unwrap();
    let mut t_wins = 0usize;
    while let Some(_w) = targ_sw.next_window().unwrap() {
        t_wins += 1;
    }
    assert!(t_wins >= 2);
    assert_eq!(targ_sw.cum_targ_markers(), 200);
}

#[test]
fn gl_pl_vcf_reading_and_gl_sliding_window() {
    let dir = fixtures_dir();
    let gl_vcf = dir.join("targ_chr22_gl.vcf.gz");
    let map_path = dir.join("plink_chr22.map");
    let shared_ids = new_shared_chrom_ids();
    let gen_map = {
        let mut ids_guard = shared_ids.write().unwrap();
        Arc::new(GeneticMap::Plink(
            PlinkGenMap::from_file(&map_path, &mut ids_guard, None).unwrap(),
        ))
    };

    // 1. Full read of targ_chr22_gl.vcf.gz (250 markers, 40 samples, PL:GL / PL / GL + triallelics)
    let mut gl_reader = VcfGlReader::open_with(
        &gl_vcf,
        shared_ids.clone(),
        ExcludeFilters::default(),
        None,
        5000.0,
    )
    .unwrap();
    let gl_mat = gl_reader.read_all().unwrap();
    assert_eq!(gl_mat.n_markers(), 250);
    assert_eq!(gl_mat.n_samples(), 40);

    let mut saw_multiallelic = false;
    for m in 0..gl_mat.n_markers() {
        let n_al = gl_mat.markers().n_alleles(m) as usize;
        if n_al > 2 {
            saw_multiallelic = true;
        }
        for s in 0..gl_mat.n_samples() {
            // At least one genotype likelihood must equal 1.0 (normalized max == 1.0)
            let mut max_like = 0.0f32;
            for a1 in 0..n_al {
                for a2 in 0..n_al {
                    let l = gl_mat.gl(m, s, a1, a2);
                    assert!(l.is_finite() && (0.0..=1.0).contains(&l));
                    if l > max_like {
                        max_like = l;
                    }
                }
            }
            assert!((max_like - 1.0).abs() < 1e-6);
        }
    }
    assert!(saw_multiallelic);

    // 2. GlSlidingWindow (marker-count mode: max=100, overlap=20)
    let gl_reader2 = VcfGlReader::open_with(
        &gl_vcf,
        shared_ids.clone(),
        ExcludeFilters::default(),
        None,
        5000.0,
    )
    .unwrap();
    let mut gl_sw = GlSlidingWindow::new(gl_reader2, gen_map, None, 100, 20).unwrap();
    let mut gl_wins = Vec::new();
    while let Some(w) = gl_sw.next_window().unwrap() {
        assert!(w.targ_gl.is_some());
        gl_wins.push(w);
    }
    assert_eq!(gl_wins.len(), 3); // 100, (20 + 80), (20 + 70)
    assert_eq!(gl_sw.cum_markers(), 250);
    assert_eq!(gl_wins[1].indices.overlap_end, 20);
}

#[test]
fn fam_pedigree_and_target_reader_trait() {
    let tmp = tempdir().unwrap();

    // .fam Pedigree PAT/MAT test + TargSlidingWindow test
    let bed_prefix = tmp.path().join("ped_test");
    std::fs::write(
        bed_prefix.with_extension("fam"),
        "F1 DAD 0 0 1 -9\nF1 MOM 0 0 2 -9\nF1 KID DAD MOM 1 -9\n",
    )
    .unwrap();
    std::fs::write(
        bed_prefix.with_extension("bim"),
        "22\trs1\t0.0\t1000\tG\tA\n22\trs2\t0.5\t2000\tT\tC\n",
    )
    .unwrap();
    // 3 samples -> 1 byte per SNP: S0=0/0(11), S1=0/1(10), S2=1/1(00) => 0b00_00_10_11 = 0x0B
    std::fs::write(
        bed_prefix.with_extension("bed"),
        [0x6c, 0x1b, 0x01, 0x0B, 0x0B],
    )
    .unwrap();

    let bed_reader = PlinkBedReader::open(&bed_prefix).unwrap();
    let ped = bed_reader.pedigree().clone();
    assert_eq!(ped.n_trios(), 1);
    assert_eq!(ped.father(2), Some(0));
    assert_eq!(ped.mother(2), Some(1));

    let gm = Arc::new(GeneticMap::default());
    let mut sw = TargSlidingWindow::new(bed_reader, gm, None, 10.0, 1000, 1.0).unwrap();
    let win = sw.next_window().unwrap().unwrap();
    let tgt = win.targ_gt.unwrap();
    assert_eq!(tgt.n_markers(), 2);
    assert_eq!(tgt.n_samples(), 3);
    assert!(sw.next_window().unwrap().is_none());

    // Verify PlinkBedWriter preserves Pedigree in .fam
    let out_prefix = tmp.path().join("ped_out");
    let mut writer = PlinkBedWriter::with_options(&out_prefix, 0.0, BedMultiallelic::Skip, 0.0, 0.0)
        .with_pedigree(ped.clone());
    writer.write_header(&SampleTable::all_diploid(vec!["DAD".into(), "MOM".into(), "KID".into()]).unwrap(), &ChromIds::new()).unwrap();
    writer.finish().unwrap();
    let out_fam = std::fs::read_to_string(out_prefix.with_extension("fam")).unwrap();
    let reparsed_ped = Pedigree::from_reader(
        &SampleTable::all_diploid(vec!["DAD".into(), "MOM".into(), "KID".into()]).unwrap(),
        std::io::Cursor::new(out_fam),
    )
    .unwrap();
    assert_eq!(reparsed_ped.n_trios(), 1);
    assert_eq!(reparsed_ped.father(2), Some(0));
    assert_eq!(reparsed_ped.mother(2), Some(1));
}

#[test]
fn vcf_vs_bref3_imputation_cluster_and_output_exact_parity() {
    let dir = fixtures_dir();
    let bref_path = dir.join("ref_chr22.bref3");
    let vcf_path = dir.join("ref_chr22.vcf.gz");
    let targ_path = dir.join("targ_chr22_phased.vcf.gz");
    let map_path = dir.join("plink_chr22.map");

    let run_with_ref = |ref_path: &Path, out_path: &Path| {
        let cfg = Config {
            ne: 100.0,
            cluster: 0.005,
            seed: -99999,
            ap: true,
            gp: true,
            write_index: false,
            ..Default::default()
        };

        let shared = new_shared_chrom_ids();
        let gm = Arc::new({
            let mut ids = shared.write().unwrap();
            GeneticMap::Plink(PlinkGenMap::from_file(&map_path, &mut ids, None).unwrap())
        });

        let mut tr = VcfTargetReader::open_with(
            &targ_path,
            Arc::clone(&shared),
            ExcludeFilters::default(),
            None,
        )
        .unwrap();
        let targ_gt = tr.read_all().unwrap();
        let phased_targ = HaplotypeMatrix::from_unphased_or_phased(&targ_gt).unwrap();
        let win = if ref_path.extension().is_some_and(|e| e == "bref3") {
            let mut sw = RefTargSlidingWindow::new(
                Bref3Reader::open_with(ref_path, Arc::clone(&shared), ExcludeFilters::default())
                    .unwrap(),
                VcfTargetReader::open_with(
                    &targ_path,
                    Arc::clone(&shared),
                    ExcludeFilters::default(),
                    None,
                )
                .unwrap(),
                Arc::clone(&gm),
                None,
                cfg.window,
                cfg.window_markers,
                cfg.overlap,
                true,
                false,
            )
            .unwrap();
            sw.next_window().unwrap().unwrap()
        } else {
            let mut sw = RefTargSlidingWindow::new(
                VcfRefReader::open_with(ref_path, Arc::clone(&shared), ExcludeFilters::default())
                    .unwrap(),
                VcfTargetReader::open_with(
                    &targ_path,
                    Arc::clone(&shared),
                    ExcludeFilters::default(),
                    None,
                )
                .unwrap(),
                Arc::clone(&gm),
                None,
                cfg.window,
                cfg.window_markers,
                cfg.overlap,
                true,
                false,
            )
            .unwrap();
            sw.next_window().unwrap().unwrap()
        };
        let chrom_ids = shared.read().unwrap().clone();

        let imp_data = ImpData::new(&cfg, &win, &phased_targ).unwrap();
        let clusters: Vec<(usize, usize)> = (0..imp_data.n_clusters())
            .map(|c| (imp_data.ref_cluster_start(c), imp_data.ref_cluster_end(c)))
            .collect();

        let mut writer =
            VcfImputedWriter::with_options(out_path, true, cfg.ap, cfg.gp, 0.0, 0.0, 2);
        writer.write_header(targ_gt.samples(), &chrom_ids).unwrap();
        impute_window(&cfg, &win, &phased_targ, &chrom_ids, &mut writer).unwrap();
        writer.finish().unwrap();
        clusters
    };

    let tmp = tempdir().unwrap();
    let bref_out = tmp.path().join("bref.vcf.gz");
    let vcf_out = tmp.path().join("vcf.vcf.gz");

    let bref_clusters = run_with_ref(&bref_path, &bref_out);
    let vcf_clusters = run_with_ref(&vcf_path, &vcf_out);
    assert_eq!(bref_clusters, vcf_clusters, "ImpData cluster boundaries must match");

    let bref_bytes = beaglers::io::bgzip::open_maybe_gzip(&bref_out)
        .and_then(|mut r| {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut r, &mut s)?;
            Ok(s)
        })
        .unwrap();
    let vcf_bytes = beaglers::io::bgzip::open_maybe_gzip(&vcf_out)
        .and_then(|mut r| {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut r, &mut s)?;
            Ok(s)
        })
        .unwrap();
    assert_eq!(bref_bytes, vcf_bytes, "Imputed VCF output must be byte-identical");
}

#[test]
fn upstream_sex_aware_and_merged_vcf_bcf_gl_pl_and_gt_decoding() {
    use noodles_bcf as bcf;
    use noodles_vcf as vcf;
    use noodles_vcf::header::record::value::Map;
    use noodles_vcf::header::record::value::map::{Contig, Format};
    use noodles_vcf::variant::io::Write as VcfWrite;
    use noodles_vcf::variant::record::samples::keys::key;
    use noodles_vcf::variant::record::samples::series::value::genotype::Phasing;
    use noodles_vcf::variant::record_buf::samples::sample::Value as BufSampleValue;
    use noodles_vcf::variant::record_buf::samples::sample::value::Array as BufArray;
    use noodles_vcf::variant::record_buf::samples::sample::value::genotype::Allele as BufAllele;
    use noodles_vcf::variant::record_buf::{RecordBuf, Samples as BufSamples};

    let write_bcf = |path: &Path, header: &vcf::Header, recs: &[RecordBuf]| {
        let f = std::fs::File::create(path).unwrap();
        let mut w = bcf::io::Writer::new(f);
        w.write_header(header).unwrap();
        for r in recs {
            w.write_variant_record(header, r).unwrap();
        }
        w.try_finish().unwrap();
    };

    let tmp = tempdir().unwrap();

    // 1. Merged VCF + BCF GL/PL decoding:
    //    S0 = diploid (30,0,40 / -3,0,-4)
    //    S1 = all-missing (.,.,.)
    //    S2 = partially-missing (0,.,180 / 0,.,-18)
    //    S3 = haploid-length (0,180 / 0,-18)
    let gl_vcf_path = tmp.path().join("merged_gl.vcf");
    {
        let mut f = std::fs::File::create(&gl_vcf_path).unwrap();
        writeln!(f, "##fileformat=VCFv4.2").unwrap();
        writeln!(f, "##contig=<ID=X,length=100000>").unwrap();
        writeln!(
            f,
            "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred likelihoods\">"
        )
        .unwrap();
        writeln!(
            f,
            "##FORMAT=<ID=GL,Number=G,Type=Float,Description=\"Log10 likelihoods\">"
        )
        .unwrap();
        writeln!(f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2\tS3")
            .unwrap();
        writeln!(
            f,
            "X\t1000\trs_pl\tA\tG\t.\tPASS\t.\tPL\t30,0,40\t.,.,.\t0,.,180\t0,180"
        )
        .unwrap();
        writeln!(
            f,
            "X\t2000\trs_gl\tC\tT\t.\tPASS\t.\tGL\t-3,0,-4\t.,.,.\t0,.,-18\t0,-18"
        )
        .unwrap();
    }

    let gl_header = vcf::Header::builder()
        .add_contig("X", Map::<Contig>::new())
        .add_format(
            key::ROUNDED_GENOTYPE_LIKELIHOODS,
            Map::<Format>::from(key::ROUNDED_GENOTYPE_LIKELIHOODS),
        )
        .add_format(
            key::GENOTYPE_LIKELIHOODS,
            Map::<Format>::from(key::GENOTYPE_LIKELIHOODS),
        )
        .add_sample_name("S0")
        .add_sample_name("S1")
        .add_sample_name("S2")
        .add_sample_name("S3")
        .build();
    let pl_rec = RecordBuf::builder()
        .set_reference_sequence_name("X")
        .set_variant_start("1000".parse().unwrap())
        .set_ids(["rs_pl"].into_iter().map(str::to_owned).collect())
        .set_reference_bases("A")
        .set_alternate_bases(["G"].into_iter().map(str::to_owned).collect())
        .set_samples(BufSamples::new(
            [key::ROUNDED_GENOTYPE_LIKELIHOODS.to_owned()]
                .into_iter()
                .collect(),
            vec![
                vec![Some(BufSampleValue::Array(BufArray::Integer(vec![
                    Some(30),
                    Some(0),
                    Some(40),
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Integer(vec![
                    None, None, None,
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Integer(vec![
                    Some(0),
                    None,
                    Some(180),
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Integer(vec![
                    Some(0),
                    Some(180),
                ])))],
            ],
        ))
        .build();
    let gl_rec = RecordBuf::builder()
        .set_reference_sequence_name("X")
        .set_variant_start("2000".parse().unwrap())
        .set_ids(["rs_gl"].into_iter().map(str::to_owned).collect())
        .set_reference_bases("C")
        .set_alternate_bases(["T"].into_iter().map(str::to_owned).collect())
        .set_samples(BufSamples::new(
            [key::GENOTYPE_LIKELIHOODS.to_owned()].into_iter().collect(),
            vec![
                vec![Some(BufSampleValue::Array(BufArray::Float(vec![
                    Some(-3.0),
                    Some(0.0),
                    Some(-4.0),
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Float(vec![
                    None, None, None,
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Float(vec![
                    Some(0.0),
                    None,
                    Some(-18.0),
                ])))],
                vec![Some(BufSampleValue::Array(BufArray::Float(vec![
                    Some(0.0),
                    Some(-18.0),
                ])))],
            ],
        ))
        .build();
    let gl_bcf_path = tmp.path().join("merged_gl.bcf");
    write_bcf(&gl_bcf_path, &gl_header, &[pl_rec, gl_rec]);

    let vcf_gl = VcfGlReader::open_gl(&gl_vcf_path, 5000.0)
        .unwrap()
        .read_all()
        .unwrap();
    let bcf_gl = BcfGlReader::open_gl(&gl_bcf_path, 5000.0)
        .unwrap()
        .read_all()
        .unwrap();

    for (label, mat) in [("VCF", &vcf_gl), ("BCF", &bcf_gl)] {
        assert_eq!(mat.n_markers(), 2, "{label} marker count");
        assert_eq!(mat.n_samples(), 4, "{label} sample count");
        for m in 0..2 {
            // S0: diploid het (30,0,40) / (-3,0,-4)
            assert!((mat.gl(m, 0, 0, 1) - 1.0).abs() < 1e-4, "{label} m={m} S0 het");
            assert!(mat.gl(m, 0, 0, 0) < 0.01, "{label} m={m} S0 hom-ref");
            assert!(mat.gl(m, 0, 1, 1) < 0.01, "{label} m={m} S0 hom-alt");
            // S1: all-missing -> uniform 1.0
            assert!((mat.gl(m, 1, 0, 0) - 1.0).abs() < 1e-6, "{label} m={m} S1 0/0");
            assert!((mat.gl(m, 1, 0, 1) - 1.0).abs() < 1e-6, "{label} m={m} S1 0/1");
            assert!((mat.gl(m, 1, 1, 1) - 1.0).abs() < 1e-6, "{label} m={m} S1 1/1");
            // S2: partially-missing (0,.,180) / (0,.,-18) -> missing slot quantized to 255 (0.0)
            assert!((mat.gl(m, 2, 0, 0) - 1.0).abs() < 1e-6, "{label} m={m} S2 0/0");
            assert_eq!(mat.gl(m, 2, 0, 1), 0.0, "{label} m={m} S2 0/1 missing slot");
            assert!(mat.gl(m, 2, 1, 1) < 1e-4, "{label} m={m} S2 1/1");
            // S3: haploid-length (0,180) / (0,-18) -> homozygous diagonal, off-diag 0.0
            assert!((mat.gl(m, 3, 0, 0) - 1.0).abs() < 1e-6, "{label} m={m} S3 0/0");
            assert_eq!(mat.gl(m, 3, 0, 1), 0.0, "{label} m={m} S3 0/1 off-diag");
            assert!(mat.gl(m, 3, 1, 1) < 1e-4, "{label} m={m} S3 1/1");
        }
    }

    // 2. Upstream sex-aware VCF + BCF GT decoding:
    //    S0: 0/1 on rec 1 (PAR), haploid 1 on rec 2 (non-PAR) -> promoted to (1,1)
    //    S1: . on rec 1 (missing), 0/1 on rec 2 -> must NOT be misclassified as haploid!
    //    S2: 0/0 on rec 1, 0/1 on rec 2
    let gt_vcf_path = tmp.path().join("sex_gt.vcf");
    {
        let mut f = std::fs::File::create(&gt_vcf_path).unwrap();
        writeln!(f, "##fileformat=VCFv4.2").unwrap();
        writeln!(f, "##contig=<ID=X,length=100000>").unwrap();
        writeln!(
            f,
            "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">"
        )
        .unwrap();
        writeln!(f, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS0\tS1\tS2").unwrap();
        writeln!(f, "X\t1000\trs1\tA\tG\t.\tPASS\t.\tGT\t0/1\t.\t0/0").unwrap();
        writeln!(f, "X\t2000\trs2\tC\tT\t.\tPASS\t.\tGT\t1\t0/1\t0/1").unwrap();
    }

    let gt_header = vcf::Header::builder()
        .add_contig("X", Map::<Contig>::new())
        .add_format(key::GENOTYPE, Map::<Format>::from(key::GENOTYPE))
        .add_sample_name("S0")
        .add_sample_name("S1")
        .add_sample_name("S2")
        .build();
    let gt_rec1 = RecordBuf::builder()
        .set_reference_sequence_name("X")
        .set_variant_start("1000".parse().unwrap())
        .set_ids(["rs1"].into_iter().map(str::to_owned).collect())
        .set_reference_bases("A")
        .set_alternate_bases(["G"].into_iter().map(str::to_owned).collect())
        .set_samples(BufSamples::new(
            [key::GENOTYPE.to_owned()].into_iter().collect(),
            vec![
                vec![Some(BufSampleValue::Genotype(
                    [
                        BufAllele::new(Some(0), Phasing::Unphased),
                        BufAllele::new(Some(1), Phasing::Unphased),
                    ]
                    .into_iter()
                    .collect(),
                ))],
                vec![Some(BufSampleValue::Genotype(
                    [BufAllele::new(None, Phasing::Unphased)]
                        .into_iter()
                        .collect(),
                ))],
                vec![Some(BufSampleValue::Genotype(
                    [
                        BufAllele::new(Some(0), Phasing::Unphased),
                        BufAllele::new(Some(0), Phasing::Unphased),
                    ]
                    .into_iter()
                    .collect(),
                ))],
            ],
        ))
        .build();
    let gt_rec2 = RecordBuf::builder()
        .set_reference_sequence_name("X")
        .set_variant_start("2000".parse().unwrap())
        .set_ids(["rs2"].into_iter().map(str::to_owned).collect())
        .set_reference_bases("C")
        .set_alternate_bases(["T"].into_iter().map(str::to_owned).collect())
        .set_samples(BufSamples::new(
            [key::GENOTYPE.to_owned()].into_iter().collect(),
            vec![
                vec![Some(BufSampleValue::Genotype(
                    [BufAllele::new(Some(1), Phasing::Unphased)]
                        .into_iter()
                        .collect(),
                ))],
                vec![Some(BufSampleValue::Genotype(
                    [
                        BufAllele::new(Some(0), Phasing::Unphased),
                        BufAllele::new(Some(1), Phasing::Unphased),
                    ]
                    .into_iter()
                    .collect(),
                ))],
                vec![Some(BufSampleValue::Genotype(
                    [
                        BufAllele::new(Some(0), Phasing::Unphased),
                        BufAllele::new(Some(1), Phasing::Unphased),
                    ]
                    .into_iter()
                    .collect(),
                ))],
            ],
        ))
        .build();
    let gt_bcf_path = tmp.path().join("sex_gt.bcf");
    write_bcf(&gt_bcf_path, &gt_header, &[gt_rec1, gt_rec2]);

    let vcf_gt = VcfTargetReader::open(&gt_vcf_path).unwrap().read_all().unwrap();
    let bcf_gt = BcfTargetReader::open(&gt_bcf_path).unwrap().read_all().unwrap();

    for (label, gt) in [("VCF", &vcf_gt), ("BCF", &bcf_gt)] {
        assert_eq!(gt.samples().is_diploid_slice(), &[true, true, true], "{label} ploidy");
        assert_eq!((gt.allele(0, 0), gt.allele(0, 1)), (0, 1), "{label} S0 rec1");
        assert_eq!((gt.allele(1, 0), gt.allele(1, 1)), (1, 1), "{label} S0 rec2 haploid->1/1");
        assert_eq!((gt.allele(0, 2), gt.allele(0, 3)), (-1, -1), "{label} S1 rec1 missing");
        assert_eq!((gt.allele(1, 2), gt.allele(1, 3)), (0, 1), "{label} S1 rec2 diploid het");
        assert_eq!((gt.allele(0, 4), gt.allele(0, 5)), (0, 0), "{label} S2 rec1");
        assert_eq!((gt.allele(1, 4), gt.allele(1, 5)), (0, 1), "{label} S2 rec2");
    }
}

#[test]
fn multi_chrom_sliding_window_telomere_and_unmatched_chrom_gap() {
    let tmp = tempdir().unwrap();
    let ref_path = tmp.path().join("multi_ref.vcf");
    let targ_gt_path = tmp.path().join("multi_targ_gt.vcf");
    let targ_gl_path = tmp.path().join("multi_targ_gl.vcf");

    {
        let mut rf = std::fs::File::create(&ref_path).unwrap();
        let mut tf = std::fs::File::create(&targ_gt_path).unwrap();
        let mut gf = std::fs::File::create(&targ_gl_path).unwrap();
        for f in [&mut rf, &mut tf, &mut gf] {
            writeln!(f, "##fileformat=VCFv4.2").unwrap();
            writeln!(f, "##contig=<ID=chr1,length=100000>").unwrap();
            writeln!(f, "##contig=<ID=chr2,length=100000>").unwrap();
            writeln!(f, "##contig=<ID=chr3,length=100000>").unwrap();
        }
        writeln!(rf, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">").unwrap();
        writeln!(tf, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">").unwrap();
        writeln!(gf, "##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred likelihoods\">").unwrap();
        writeln!(rf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tR0\tR1").unwrap();
        writeln!(tf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT0\tT1").unwrap();
        writeln!(gf, "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tT0\tT1").unwrap();

        for chrom in ["chr1", "chr2", "chr3"] {
            if chrom == "chr2" {
                writeln!(rf, "chr2\t1500\tchr2_1500\tC\tT\t.\tPASS\t.\tGT\t0|1\t1|0").unwrap();
                writeln!(tf, "chr2\t500\tchr2_500\tC\tT\t.\tPASS\t.\tGT\t0/0\t1/1").unwrap();
                writeln!(gf, "chr2\t500\tchr2_500\tC\tT\t.\tPASS\t.\tPL\t0,20,40\t40,20,0").unwrap();
            } else {
                for pos in [1000u32, 2000, 3000, 4000, 5000] {
                    writeln!(rf, "{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tGT\t0|0\t1|1").unwrap();
                }
                for pos in [1000u32, 3000] {
                    writeln!(tf, "{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tGT\t0/0\t0/1").unwrap();
                    writeln!(gf, "{chrom}\t{pos}\t{chrom}_{pos}\tA\tG\t.\tPASS\t.\tPL\t0,20,40\t20,0,20").unwrap();
                }
            }
        }
    }

    let gm = Arc::new(GeneticMap::default());
    for impute in [true, false] {
        // RefTargSlidingWindow
        let shared = new_shared_chrom_ids();
        let ref_it = VcfRefReader::open_with(&ref_path, Arc::clone(&shared), ExcludeFilters::default()).unwrap();
        let targ_it = VcfTargetReader::open_with(&targ_gt_path, Arc::clone(&shared), ExcludeFilters::default(), None).unwrap();
        let mut sw = RefTargSlidingWindow::new(ref_it, targ_it, Arc::clone(&gm), None, 10.0, 1000, 1.0, impute, false).unwrap();
        let mut seen = Vec::new();
        while let Some(w) = sw.next_window().unwrap() {
            let ref_m = w.ref_gt.as_ref().unwrap().markers();
            let c0 = ref_m.chrom_idx(0);
            let cname = shared.read().unwrap().id(c0).to_owned();
            let positions: Vec<u32> = (0..ref_m.len())
                .map(|m| {
                    assert_eq!(ref_m.chrom_idx(m), c0, "cross-chrom bleed in RefTarg window (impute={impute})");
                    ref_m.pos(m)
                })
                .collect();
            assert_eq!(w.indices.overlap_end, 0, "no overlap bleed across chromosomes");
            seen.push((cname, positions));
        }
        let expected_pos = if impute {
            vec![1000, 2000, 3000, 4000, 5000]
        } else {
            vec![1000, 3000]
        };
        assert_eq!(
            seen,
            vec![("chr1".into(), expected_pos.clone()), ("chr3".into(), expected_pos.clone())],
            "RefTargSlidingWindow impute={impute}"
        );

        // RefGlSlidingWindow
        let shared_gl = new_shared_chrom_ids();
        let ref_it = VcfRefReader::open_with(&ref_path, Arc::clone(&shared_gl), ExcludeFilters::default()).unwrap();
        let gl_it = VcfGlReader::open_with(&targ_gl_path, Arc::clone(&shared_gl), ExcludeFilters::default(), None, 5000.0).unwrap();
        let mut sw_gl = RefGlSlidingWindow::new(ref_it, gl_it, Arc::clone(&gm), None, 10.0, 1000, 1.0, impute).unwrap();
        let mut seen_gl = Vec::new();
        while let Some(w) = sw_gl.next_window().unwrap() {
            let ref_m = w.ref_gt.as_ref().unwrap().markers();
            let c0 = ref_m.chrom_idx(0);
            let cname = shared_gl.read().unwrap().id(c0).to_owned();
            let positions: Vec<u32> = (0..ref_m.len())
                .map(|m| {
                    assert_eq!(ref_m.chrom_idx(m), c0, "cross-chrom bleed in RefGl window (impute={impute})");
                    ref_m.pos(m)
                })
                .collect();
            assert_eq!(w.indices.overlap_end, 0, "no overlap bleed across chromosomes");
            seen_gl.push((cname, positions));
        }
        assert_eq!(
            seen_gl,
            vec![("chr1".into(), expected_pos.clone()), ("chr3".into(), expected_pos)],
            "RefGlSlidingWindow impute={impute}"
        );
    }
}
