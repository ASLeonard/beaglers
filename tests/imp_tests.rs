use anyhow::Result;
use beaglers::core::{
    BitArray, ChromIds, Config, GeneticMap, HaplotypeMatrix, JavaRng, MarkerIndices, MarkerTable,
    RefPanel, RefRecord, SampleTable, TargetGT, Window,
};
use beaglers::imp::{
    CsrStateProbs, EmitOptions, HaplotypeCoder, ImpData, ImpIbs, ImpLS, RefHapHash, beagle_dr2,
    emit_window_clusters, impute_window, stream_imputed_window,
};
use beaglers::io::{ImputedSiteSummary, ImputedWriter};
use std::sync::Arc;

#[derive(Default)]
struct VecWriter {
    header_written: bool,
    finished: bool,
    sites: Vec<ImputedSiteSummary>,
}

impl ImputedWriter for VecWriter {
    fn write_header(&mut self, _samples: &SampleTable, _chrom_ids: &ChromIds) -> Result<()> {
        self.header_written = true;
        Ok(())
    }

    fn write_site(&mut self, site: &ImputedSiteSummary) -> Result<()> {
        self.sites.push(site.clone());
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.finished = true;
        Ok(())
    }
}

#[test]
fn csr_state_probs_round_trip_and_threshold() {
    let n_markers = 3usize;
    let n_states = 4usize;
    // threshold(4) = min(0.005, 0.9999 / 4) = 0.005
    let thresh = CsrStateProbs::threshold(n_states);
    assert!((thresh - 0.005_f32).abs() < 1e-7);

    // Test larger n_states where 0.9999 / n_states < 0.005
    assert!((CsrStateProbs::threshold(1600) - (0.9999_f32 / 1600.0_f32)).abs() < 1e-9);

    let hap_indices: Vec<u32> = vec![
        10, 11, 12, 13, // m = 0
        20, 21, 22, 23, // m = 1
        30, 31, 32, 33, // m = 2
    ];
    // state 0: high at m=0, low at m=1, low at m=2
    // state 1: low at m=0, high at m=1, low at m=2 -> retained at m=0 via probs_p1 AND at m=1 via probs!
    // state 2: exactly threshold (0.005) at m=0 and m=1 -> excluded (strict > threshold)
    // state 3: low at m=0, low at m=1, high at m=2 -> excluded at m=0, retained at m=1 via probs_p1, retained at m=2
    let state_probs: Vec<f32> = vec![
        0.990, 0.004, 0.005, 0.001, // m = 0
        0.001, 0.990, 0.005, 0.004, // m = 1
        0.002, 0.003, 0.004, 0.991, // m = 2
    ];

    let csr = CsrStateProbs::from_baum_buffers(7, n_markers, n_states, &hap_indices, &state_probs);
    assert_eq!(csr.targ_hap(), 7);
    assert_eq!(csr.n_targ_markers(), 3);
    assert_eq!(csr.offsets, vec![0, 2, 4, 5]);

    // m = 0: states 0 and 1 retained
    assert_eq!(csr.n_states(0), 2);
    assert_eq!(csr.ref_hap(0, 0), 10);
    assert_eq!(csr.ref_hap(0, 1), 11);
    assert!((csr.probs(0, 0) - 0.990).abs() < 1e-7);
    assert!((csr.probs_p1(0, 0) - 0.001).abs() < 1e-7);
    assert!((csr.probs(0, 1) - 0.004).abs() < 1e-7);
    assert!((csr.probs_p1(0, 1) - 0.990).abs() < 1e-7);

    // m = 1: states 1 and 3 retained
    assert_eq!(csr.n_states(1), 2);
    assert_eq!(csr.ref_hap(1, 0), 21);
    assert_eq!(csr.ref_hap(1, 1), 23);
    assert!((csr.probs(1, 0) - 0.990).abs() < 1e-7);
    assert!((csr.probs_p1(1, 0) - 0.003).abs() < 1e-7);
    assert!((csr.probs(1, 1) - 0.004).abs() < 1e-7);
    assert!((csr.probs_p1(1, 1) - 0.991).abs() < 1e-7);

    // m = 2 (last): state 3 retained with probs_p1 == probs
    assert_eq!(csr.n_states(2), 1);
    assert_eq!(csr.ref_hap(2, 0), 33);
    assert!((csr.probs(2, 0) - 0.991).abs() < 1e-7);
    assert!((csr.probs_p1(2, 0) - 0.991).abs() < 1e-7);
}

#[test]
fn dr2_formula_matches_beagle_definition() {
    // sum == 0 => 0.0
    assert_eq!(beagle_dr2(0.0, 0.0, 100.0), 0.0);

    // Perfect certainty (all 0 or 1): sum2 == sum => DR2 == 1.0
    assert!((beagle_dr2(25.0, 25.0, 100.0) - 1.0).abs() < 1e-6);

    // Hand-calculated fractional dosages: N=4 haps, probs = [0.8, 0.2, 0.6, 0.0]
    let probs = [0.8_f32, 0.2, 0.6, 0.0];
    let sum: f32 = probs.iter().sum(); // 1.6
    let sum2: f32 = probs.iter().map(|p| p * p).sum(); // 0.64 + 0.04 + 0.36 = 1.04
    let _mean_term = sum * sum / 4.0; // 2.56 / 4 = 0.64
    let expected = (1.04 - 0.64) / (1.6 - 0.64); // 0.40 / 0.96 = 0.41666666
    assert!((beagle_dr2(sum, sum2, 4.0) - expected).abs() < 1e-6);

    // Constant uninformative probability p = 0.25 across 4 haps => sum = 1.0, sum2 = 0.25, mean_term = 0.25 => 0.0
    assert_eq!(beagle_dr2(1.0, 0.25, 4.0), 0.0);
}

#[test]
fn imp_data_respects_seq_coded_blocks_and_cluster_cm_and_weights() {
    // 7 ref markers: targets at [0, 1, 2, 4, 6]; ref-only at [3, 5]
    // Block 0 covers ref markers 0..=1 (targets 0, 1); Block 1 covers ref markers 2..=6 (targets 2, 4, 6)
    // Target positions: 1000, 2000, 3000 (block boundary!), 10_000 (0.007 cM from 3000 > cluster=0.005), 11_000
    let mut ref_mt = MarkerTable::new();
    let positions = [1_000u32, 2_000, 3_000, 6_500, 10_000, 10_500, 11_000];
    for (i, &p) in positions.iter().enumerate() {
        ref_mt
            .push(0, p, -1, &format!("m{i}"), "A", &["G"], None)
            .unwrap();
    }
    let ref_markers = Arc::new(ref_mt);
    let ref_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into(), "R1".into()]).unwrap());

    let hap_to_seq_b0: Arc<[u16]> = Arc::from([0u16, 1, 0, 1]);
    let hap_to_seq_b1: Arc<[u16]> = Arc::from([1u16, 0, 1, 0]);
    let records = vec![
        RefRecord::SeqCoded {
            block_id: 0,
            hap_to_seq: Arc::clone(&hap_to_seq_b0),
            seq_to_allele: Box::new([0, 1]),
        },
        RefRecord::SeqCoded {
            block_id: 0,
            hap_to_seq: Arc::clone(&hap_to_seq_b0),
            seq_to_allele: Box::new([1, 0]),
        },
        RefRecord::SeqCoded {
            block_id: 1,
            hap_to_seq: Arc::clone(&hap_to_seq_b1),
            seq_to_allele: Box::new([0, 1]),
        },
        RefRecord::DenseBits {
            bits_per_allele: 1,
            words: Box::new([0b1010]),
        },
        RefRecord::SeqCoded {
            block_id: 1,
            hap_to_seq: Arc::clone(&hap_to_seq_b1),
            seq_to_allele: Box::new([1, 0]),
        },
        RefRecord::DenseBits {
            bits_per_allele: 1,
            words: Box::new([0b0101]),
        },
        RefRecord::SeqCoded {
            block_id: 1,
            hap_to_seq: Arc::clone(&hap_to_seq_b1),
            seq_to_allele: Box::new([0, 1]),
        },
    ];
    let ref_panel = RefPanel::new(ref_markers, ref_samples, records).unwrap();

    let targ_indices = [0usize, 1, 2, 4, 6];
    let targ_markers = Arc::new(ref_panel.markers().restrict(&targ_indices).unwrap());
    let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
    let phased_targ = HaplotypeMatrix::from_phased_alleles(
        targ_markers,
        targ_samples,
        &[
            0, 1, // t0 (ref 0)
            1, 0, // t1 (ref 1)
            0, 1, // t2 (ref 2)
            1, 0, // t3 (ref 4)
            0, 1, // t4 (ref 6)
        ],
    )
    .unwrap();

    let in_targ = [true, true, true, false, true, false, true];
    let mi = MarkerIndices::new(&in_targ, 0, 7).unwrap();
    let mut phased_bits = BitArray::new(5);
    for i in 0..5 {
        phased_bits.set(i);
    }
    let tgt = TargetGT::new(
        phased_targ.markers_arc().clone(),
        phased_targ.samples_arc().clone(),
        vec![0, 1, 1, 0, 0, 1, 1, 0, 0, 1],
        phased_bits,
    )
    .unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        Some(tgt),
        None,
        Some(ref_panel.clone()),
    )
    .unwrap();

    let cfg = Config {
        cluster: 0.005,
        ..Config::default()
    };
    let imp_data = ImpData::new(&cfg, &window, &phased_targ).unwrap();

    // Expected target clusters:
    // Cluster 0: [0, 2) (SeqCoded block 0 ends at targ idx 2)
    // Cluster 1: [2, 3) (block 1 starts at targ 2 @ 3000; targ 3 @ 10000 is 0.007 cM > 0.005)
    // Cluster 2: [3, 5) (targ 3 @ 10000 and targ 4 @ 11000 are 0.001 cM <= 0.005)
    assert_eq!(imp_data.n_clusters(), 3);
    assert_eq!(imp_data.targ_cluster_start(0), 0);
    assert_eq!(imp_data.targ_cluster_end(0), 2);
    assert_eq!(imp_data.targ_cluster_start(1), 2);
    assert_eq!(imp_data.targ_cluster_end(1), 3);
    assert_eq!(imp_data.targ_cluster_start(2), 3);
    assert_eq!(imp_data.targ_cluster_end(2), 5);

    assert_eq!(imp_data.ref_cluster_start(0), 0);
    assert_eq!(imp_data.ref_cluster_end(0), 2);
    assert_eq!(imp_data.ref_cluster_start(1), 2);
    assert_eq!(imp_data.ref_cluster_end(1), 3);
    assert_eq!(imp_data.ref_cluster_start(2), 4);
    assert_eq!(imp_data.ref_cluster_end(2), 7);

    // Marker 3 is halfway between ref pos 3000 (clust 1 end-1) and 10000 (clust 2 start) -> pos 6500 -> weight = 0.5
    assert!((imp_data.weight(3) - 0.5).abs() < 1e-6);
    assert!(imp_data.weight(0).is_nan());
    assert!(imp_data.weight(5).is_nan());

    // Verify HaplotypeCoder SeqCoded fast path matches DenseBits slow path
    let dense_records: Vec<RefRecord> = (0..ref_panel.n_markers())
        .map(|m| {
            let als: Vec<u8> = (0..ref_panel.n_haps())
                .map(|h| ref_panel.allele(m, h))
                .collect();
            RefRecord::dense_from_alleles(ref_panel.markers().n_alleles(m), &als)
        })
        .collect();
    let dense_panel = RefPanel::new(
        ref_panel.markers_arc().clone(),
        ref_panel.samples_arc().clone(),
        dense_records,
    )
    .unwrap();
    let restrict_seq = window.restrict_ref_gt.as_ref().unwrap();
    let restrict_dense = dense_panel
        .restrict(phased_targ.markers_arc().clone(), &targ_indices)
        .unwrap();
    let coder_seq = HaplotypeCoder::new(restrict_seq, &phased_targ).unwrap();
    let coder_dense = HaplotypeCoder::new(&restrict_dense, &phased_targ).unwrap();
    let cs_seq = coder_seq.run(0, 2).unwrap();
    let cs_dense = coder_dense.run(0, 2).unwrap();
    assert_eq!(cs_seq.n_seqs(), cs_dense.n_seqs());
    for h in 0..imp_data.n_haps() {
        assert_eq!(cs_seq.get(h), cs_dense.get(h));
    }
}

#[test]
fn inline_qc_filtering_min_dr2_and_min_maf_and_gp_ap() {
    // Construct a reference panel with 4 ref samples (8 haps) and 5 markers:
    // m0 (target, genotyped): common AF=0.5, DR2=1.0 -> KEEP
    // m1 (imputed): monomorphic AF=0.0, DR2=0.0 -> FILTERED by both min_maf and min_dr2
    // m2 (imputed): ambiguous/poorly imputed (both 0 and 1 equally likely in matching ref haps) -> low DR2 -> FILTERED by min_dr2
    // m3 (imputed): perfectly linked with m0 & m4, AF=0.5, DR2=1.0 -> KEEP
    // m4 (target, genotyped): common AF=0.5, DR2=1.0 -> KEEP
    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("22").unwrap();

    let mut ref_mt = MarkerTable::new();
    for i in 0..5u32 {
        ref_mt
            .push(c0, (i + 1) * 100_000, -1, &format!("rs{i}"), "A", &["G"], None)
            .unwrap();
    }
    let ref_markers = Arc::new(ref_mt);
    let ref_samples = Arc::new(
        SampleTable::all_diploid(vec!["R0".into(), "R1".into(), "R2".into(), "R3".into()]).unwrap(),
    );

    // 8 ref haps:
    // m0 (targ): 0,0,0,0, 1,1,1,1
    // m1 (imp):  0,0,0,0, 0,0,0,0 (monomorphic -> AF=0, DR2=0)
    // m2 (imp):  0,1,0,1, 0,1,0,1 (uncorrelated with m0/m4 -> low DR2!)
    // m3 (imp):  0,0,0,0, 1,1,1,1 (perfectly tagged by m0/m4 -> high DR2, AF=0.5)
    // m4 (targ): 0,0,0,0, 1,1,1,1
    let recs = vec![
        RefRecord::dense_from_alleles(2, &[0, 0, 0, 0, 1, 1, 1, 1]),
        RefRecord::dense_from_alleles(2, &[0, 0, 0, 0, 0, 0, 0, 0]),
        RefRecord::dense_from_alleles(2, &[0, 1, 0, 1, 0, 1, 0, 1]),
        RefRecord::dense_from_alleles(2, &[0, 0, 0, 0, 1, 1, 1, 1]),
        RefRecord::dense_from_alleles(2, &[0, 0, 0, 0, 1, 1, 1, 1]),
    ];
    let ref_panel = RefPanel::new(ref_markers, ref_samples, recs).unwrap();

    let targ_markers = Arc::new(ref_panel.markers().restrict(&[0, 4]).unwrap());
    let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into(), "T1".into()]).unwrap());
    // T0 = 0|0, T1 = 1|1
    let phased_targ = HaplotypeMatrix::from_phased_alleles(
        targ_markers,
        targ_samples,
        &[
            0, 0, 1, 1, // m0
            0, 0, 1, 1, // m4
        ],
    )
    .unwrap();

    let in_targ = [true, false, false, false, true];
    let mi = MarkerIndices::new(&in_targ, 0, 5).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(ref_panel),
    )
    .unwrap();

    let mut cfg = Config {
        ap: true,
        gp: true,
        java_rng: true,
        seed: 42,
        imp_states: 80,
        imp_segment: 1.0,
        imp_step: 0.1,
        ne: 2000.0,
        ..Config::default()
    };
    let imp_data = ImpData::new(&cfg, &window, &phased_targ).unwrap();
    let state_probs = ImpLS::state_probs(&imp_data);

    // Unfiltered emission
    let mut w_all = VecWriter::default();
    let stats_all = stream_imputed_window(
        &imp_data,
        &state_probs,
        &chrom_ids,
        0,
        5,
        EmitOptions::from_config(&cfg),
        &mut w_all,
    )
    .unwrap();
    assert_eq!(stats_all.total_sites, 5);
    assert_eq!(stats_all.emitted_sites, 5);
    assert_eq!(w_all.sites.len(), 5);

    // Check DR2 & AF & GP & AP on unfiltered sites
    assert!(!w_all.sites[0].imputed);
    assert!(w_all.sites[1].imputed);
    assert!(w_all.sites[2].imputed);
    assert!(w_all.sites[3].imputed);
    assert!(!w_all.sites[4].imputed);

    // m1 is monomorphic -> af=[0.0], dr2=0.0
    assert_eq!(w_all.sites[1].af[0], 0.0);
    assert_eq!(w_all.sites[1].dr2, 0.0);
    // m2 is completely uncorrelated -> allele probs ~0.5 for every hap -> dr2 ~ 0.0
    assert!(w_all.sites[2].dr2 < 0.05, "m2 dr2 = {}", w_all.sites[2].dr2);
    // m3 is strongly tagged -> high dr2, af ~ 0.5
    assert!(w_all.sites[3].dr2 > 0.95, "m3 dr2 = {}", w_all.sites[3].dr2);
    assert!((w_all.sites[3].af[0] - 0.5).abs() < 0.05);

    // Check GP sums to 1.0 and AP length
    let gp3 = w_all.sites[3].genotype_probs.as_ref().unwrap();
    assert_eq!(gp3.len(), 2 * 3);
    assert!((gp3[0] + gp3[1] + gp3[2] - 1.0).abs() < 1e-5);
    assert!((gp3[3] + gp3[4] + gp3[5] - 1.0).abs() < 1e-5);
    let ap3 = w_all.sites[3].hap_allele_probs.as_ref().unwrap();
    assert_eq!(ap3.len(), 4 * 2);

    // Filtered emission with min_dr2=0.8, min_maf=0.1
    cfg.min_dr2 = 0.8;
    cfg.min_maf = 0.1;
    let mut w_qc = VecWriter::default();
    let stats_qc = impute_window(&cfg, &window, &phased_targ, &chrom_ids, &mut w_qc).unwrap();
    assert_eq!(stats_qc.total_sites, 5);
    assert_eq!(stats_qc.emitted_sites, 3);
    assert_eq!(stats_qc.filtered_dr2, 2); // m1 and m2
    assert_eq!(stats_qc.filtered_maf, 1); // m1
    let kept_ids: Vec<&str> = w_qc.sites.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(kept_ids, vec!["rs0", "rs3", "rs4"]);
    // Filtered site payloads match unfiltered payloads exactly
    assert_eq!(w_qc.sites[1].dosages, w_all.sites[3].dosages);
    assert!((w_qc.sites[1].dr2 - w_all.sites[3].dr2).abs() < 1e-7);
}

#[test]
fn synthetic_mosaic_imputation_accuracy_r2_gt_099() {
    // Simulate 160 reference haplotypes across 1000 markers (5.0 cM) with LD blocks,
    // and 20 target samples whose haplotypes are mosaics of reference haplotypes (~1.0 cM segments).
    // Keep every 5th marker as a genotyped target marker (200 target markers), impute the other 800.
    let n_markers = 1000usize;
    let n_ref_samples = 80usize;
    let n_ref_haps = 2 * n_ref_samples;
    let n_targ_samples = 20usize;
    let n_targ_haps = 2 * n_targ_samples;

    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("chr22").unwrap();
    let mut ref_mt = MarkerTable::new();
    for m in 0..n_markers {
        // 5 kb spacing -> 0.005 cM/marker -> 5.0 cM total
        let pos = ((m + 1) * 5_000) as u32;
        ref_mt
            .push(c0, pos, -1, &format!("var{m}"), "A", &["C"], None)
            .unwrap();
    }
    let ref_markers = Arc::new(ref_mt);
    let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("REF_{i}")).collect();
    let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

    let mut rng = JavaRng::new(20250227);
    // Generate 20 ancestral founder haplotypes, then sample n_ref_haps mosaic copies with rare recombination
    let n_founders = 20usize;
    let mut founders = vec![vec![0u8; n_markers]; n_founders];
    for f in &mut founders {
        for slot in f.iter_mut() {
            *slot = u8::from(rng.next_double() < 0.35);
        }
    }
    // Enforce non-monomorphic MAF >= 0.1 at every marker in founders
    for m in 0..n_markers {
        let sum: usize = founders.iter().map(|f| f[m] as usize).sum();
        if sum < 2 {
            founders[0][m] = 1;
            founders[1][m] = 1;
        } else if sum > n_founders - 2 {
            founders[0][m] = 0;
            founders[1][m] = 0;
        }
    }

    let mut ref_hap_alleles = vec![vec![0u8; n_markers]; n_ref_haps];
    for (h, row) in ref_hap_alleles.iter_mut().enumerate() {
        let mut cur_f = h % n_founders;
        for (m, dst) in row.iter_mut().enumerate() {
            if rng.next_double() < 0.0005 {
                cur_f = rng.next_int(n_founders as i32) as usize;
            }
            *dst = founders[cur_f][m];
        }
    }

    // Mix SeqCoded, AlleleCoded, and DenseBits records in RefPanel
    let mut records = Vec::with_capacity(n_markers);
    let block_size = 50usize;
    for m in 0..n_markers {
        let als: Vec<u8> = ref_hap_alleles.iter().map(|h| h[m]).collect();
        if m % 4 == 0 {
            // AlleleCoded
            let ones: Vec<u32> = als
                .iter()
                .enumerate()
                .filter_map(|(h, &a)| if a == 1 { Some(h as u32) } else { None })
                .collect();
            let zeros: Vec<u32> = als
                .iter()
                .enumerate()
                .filter_map(|(h, &a)| if a == 0 { Some(h as u32) } else { None })
                .collect();
            if ones.len() <= zeros.len() {
                records.push(RefRecord::AlleleCoded {
                    major_allele: 0,
                    minor_haps: vec![Box::new([]), ones.into_boxed_slice()],
                });
            } else {
                records.push(RefRecord::AlleleCoded {
                    major_allele: 1,
                    minor_haps: vec![zeros.into_boxed_slice(), Box::new([])],
                });
            }
        } else if (m / block_size).is_multiple_of(2) {
            // DenseBits
            records.push(RefRecord::dense_from_alleles(2, &als));
        } else {
            // SeqCoded within block
            let block_id = (m / block_size) as u32;
            let hap_to_seq: Arc<[u16]> = Arc::from(
                als.iter()
                    .map(|&a| a as u16)
                    .collect::<Vec<u16>>()
                    .into_boxed_slice(),
            );
            records.push(RefRecord::SeqCoded {
                block_id,
                hap_to_seq,
                seq_to_allele: Box::new([0, 1]),
            });
        }
    }
    let ref_panel = RefPanel::new(ref_markers.clone(), ref_samples, records).unwrap();

    // Generate target haplotypes as mosaic copies of reference haplotypes (~2.5 cM = 500-marker segments)
    let mut true_targ_alleles = vec![vec![0u8; n_markers]; n_targ_haps];
    for (h, row) in true_targ_alleles.iter_mut().enumerate() {
        let mut cur_r = rng.next_int(n_ref_haps as i32) as usize;
        let offset = (h * 29) % 500;
        for (m, dst) in row.iter_mut().enumerate() {
            if m > 0 && (m + offset) % 500 == 0 {
                cur_r = rng.next_int(n_ref_haps as i32) as usize;
            }
            *dst = ref_hap_alleles[cur_r][m];
        }
    }

    let in_targ: Vec<bool> = (0..n_markers).map(|m| m % 4 == 0).collect();
    let targ_indices: Vec<usize> = in_targ
        .iter()
        .enumerate()
        .filter_map(|(m, &b)| if b { Some(m) } else { None })
        .collect();
    let targ_markers = Arc::new(ref_markers.restrict(&targ_indices).unwrap());
    let targ_ids: Vec<String> = (0..n_targ_samples).map(|i| format!("TARG_{i}")).collect();
    let targ_samples = Arc::new(SampleTable::all_diploid(targ_ids).unwrap());

    let mut phased_flat = Vec::with_capacity(targ_indices.len() * n_targ_haps);
    for &m in &targ_indices {
        for row in &true_targ_alleles {
            phased_flat.push(row[m]);
        }
    }
    let phased_targ =
        HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &phased_flat).unwrap();

    let mi = MarkerIndices::new(&in_targ, 0, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(ref_panel),
    )
    .unwrap();

    let cfg = Config {
        imp_states: 160,
        imp_segment: 1.0,
        imp_step: 0.05,
        imp_nsteps: 7,
        cluster: 0.005,
        ne: 1000.0,
        java_rng: true,
        seed: 12345,
        ..Config::default()
    };

    let mut writer = VecWriter::default();
    let stats = impute_window(&cfg, &window, &phased_targ, &chrom_ids, &mut writer).unwrap();
    assert_eq!(stats.total_sites, n_markers);
    assert_eq!(writer.sites.len(), n_markers);

    // Compute Pearson r^2 across all imputed (non-genotyped) sites and samples
    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_xx = 0.0_f64;
    let mut sum_yy = 0.0_f64;
    let mut sum_xy = 0.0_f64;
    let mut n_obs = 0usize;

    for (m, site) in writer.sites.iter().enumerate() {
        assert_eq!(site.pos, ((m + 1) * 5_000) as u32);
        if in_targ[m] {
            assert!(!site.imputed);
            continue;
        }
        assert!(site.imputed);
        let ds = site.dosages.as_ref().unwrap();
        for s in 0..n_targ_samples {
            let true_ds = (true_targ_alleles[2 * s][m] + true_targ_alleles[2 * s + 1][m]) as f64;
            let imp_ds = ds[s] as f64;
            sum_x += true_ds;
            sum_y += imp_ds;
            sum_xx += true_ds * true_ds;
            sum_yy += imp_ds * imp_ds;
            sum_xy += true_ds * imp_ds;
            n_obs += 1;
        }
    }

    let n = n_obs as f64;
    let cov = sum_xy - (sum_x * sum_y) / n;
    let var_x = sum_xx - (sum_x * sum_x) / n;
    let var_y = sum_yy - (sum_y * sum_y) / n;
    let r2 = (cov * cov) / (var_x * var_y);
    assert!(
        r2 > 0.99,
        "expected imputed dosage r^2 > 0.99 on synthetic mosaic haplotypes, got {r2:.6}"
    );
}

#[test]
fn multi_window_splice_and_haploid_sample_emission() {
    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("1").unwrap();
    let n_markers = 10usize;
    let mut ref_mt = MarkerTable::new();
    for m in 0..n_markers {
        ref_mt
            .push(c0, ((m + 1) * 50_000) as u32, -1, &format!("s{m}"), "C", &["T"], None)
            .unwrap();
    }
    let ref_markers = Arc::new(ref_mt);
    let ref_samples = Arc::new(SampleTable::all_diploid(vec!["R0".into(), "R1".into()]).unwrap());
    // 4 ref haps: [0, 1, 0, 1] at even markers, [1, 0, 1, 0] at odd markers
    let recs: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let als = if m % 2 == 0 {
                [0u8, 1, 0, 1]
            } else {
                [1u8, 0, 1, 0]
            };
            RefRecord::dense_from_alleles(2, &als)
        })
        .collect();
    let ref_panel = RefPanel::new(ref_markers.clone(), ref_samples, recs).unwrap();

    // Target has 1 diploid sample + 1 haploid sample (total n_input_targ_haps = 3)
    let targ_samples = Arc::new(
        SampleTable::new(vec!["D0".into(), "H1".into()], vec![true, false]).unwrap(),
    );
    let in_targ = [true, false, true, false, true, false, true, false, true, false];

    // Window 0: markers 0..6, overlap_end = 0, overlap_start = 4 => prev_splice = 0, next_splice = 5
    // Window 1: markers 4..10, overlap_end = 2, overlap_start = 6 => prev_splice = 1 (global 5), next_splice = 6 (global 10)
    let cfg = Config {
        ap: true,
        gp: true,
        imp_states: 4,
        imp_segment: 0.2,
        imp_step: 0.1,
        ne: 2000.0,
        ..Config::default()
    };

    let mut all_emitted = VecWriter::default();

    // Window 0
    {
        let w0_ref = ref_panel.restrict_range(0..6).unwrap();
        let w0_in_targ = &in_targ[0..6];
        let mi0 = MarkerIndices::new(w0_in_targ, 0, 4).unwrap();
        let t_idx0: Vec<usize> = mi0.targ_to_marker.clone();
        let t_markers0 = Arc::new(w0_ref.markers().restrict(&t_idx0).unwrap());
        let mut t_alleles0 = Vec::new();
        for &m in &t_idx0 {
            // D0 = 0|1 (or 1|0 at odd), H1 = 0 (or 1 at odd) matching ref hap 0 and ref hap 1
            if m % 2 == 0 {
                t_alleles0.extend_from_slice(&[0u8, 1, 0, 0]);
            } else {
                t_alleles0.extend_from_slice(&[1u8, 0, 1, 1]);
            }
        }
        let pt0 =
            HaplotypeMatrix::from_phased_alleles(t_markers0, targ_samples.clone(), &t_alleles0)
                .unwrap();
        let win0 = Window::new(
            Arc::new(GeneticMap::default()),
            0,
            false,
            mi0,
            None,
            None,
            Some(w0_ref),
        )
        .unwrap();
        impute_window(&cfg, &win0, &pt0, &chrom_ids, &mut all_emitted).unwrap();
    }

    // Window 1
    {
        let w1_ref = ref_panel.restrict_range(4..10).unwrap();
        let w1_in_targ = &in_targ[4..10];
        let mi1 = MarkerIndices::new(w1_in_targ, 2, 6).unwrap();
        let t_idx1: Vec<usize> = mi1.targ_to_marker.clone();
        let t_markers1 = Arc::new(w1_ref.markers().restrict(&t_idx1).unwrap());
        let mut t_alleles1 = Vec::new();
        for &local_m in &t_idx1 {
            let global_m = 4 + local_m;
            if global_m % 2 == 0 {
                t_alleles1.extend_from_slice(&[0u8, 1, 0, 0]);
            } else {
                t_alleles1.extend_from_slice(&[1u8, 0, 1, 1]);
            }
        }
        let pt1 =
            HaplotypeMatrix::from_phased_alleles(t_markers1, targ_samples.clone(), &t_alleles1)
                .unwrap();
        let win1 = Window::new(
            Arc::new(GeneticMap::default()),
            1,
            true,
            mi1,
            None,
            None,
            Some(w1_ref),
        )
        .unwrap();
        impute_window(&cfg, &win1, &pt1, &chrom_ids, &mut all_emitted).unwrap();
    }

    // Combined windows emit every marker 0..10 exactly once in strictly increasing order
    assert_eq!(all_emitted.sites.len(), n_markers);
    for (m, site) in all_emitted.sites.iter().enumerate() {
        assert_eq!(site.pos, ((m + 1) * 50_000) as u32);
        // n_input_targ_haps = 3 (2 from D0 + 1 from H1):
        // At even markers: D0 is 0|1 (1 alt), H1 is 0 (0 alt) => AF = 1/3
        // At odd markers: D0 is 1|0 (1 alt), H1 is 1 (1 alt) => AF = 2/3
        let expected_af = if m % 2 == 0 { 1.0 / 3.0 } else { 2.0 / 3.0 };
        assert!(
            (site.af[0] - expected_af).abs() < 0.05,
            "site {m}: af={} expected={expected_af}",
            site.af[0]
        );
    }

    // Also verify emit_window_clusters matches stream_imputed_window
    let w_ref = ref_panel.clone();
    let mi = MarkerIndices::new(&in_targ, 0, n_markers).unwrap();
    let t_idx = mi.targ_to_marker.clone();
    let t_markers = Arc::new(w_ref.markers().restrict(&t_idx).unwrap());
    let mut t_alleles = Vec::new();
    for &m in &t_idx {
        if m % 2 == 0 {
            t_alleles.extend_from_slice(&[0u8, 1, 0, 0]);
        } else {
            t_alleles.extend_from_slice(&[1u8, 0, 1, 1]);
        }
    }
    let pt = HaplotypeMatrix::from_phased_alleles(t_markers, targ_samples, &t_alleles).unwrap();
    let win = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(w_ref),
    )
    .unwrap();
    let imp_data = ImpData::new(&cfg, &win, &pt).unwrap();
    let sp = ImpLS::state_probs(&imp_data);
    let clusters = emit_window_clusters(
        &imp_data,
        &sp,
        &chrom_ids,
        0,
        n_markers,
        EmitOptions::from_config(&cfg),
    );
    let flat_count: usize = clusters.iter().map(|c| c.sites.len()).sum();
    assert_eq!(flat_count, n_markers);

    // Also ensure ImpIbs builds cleanly on single-cluster data
    let _ibs = ImpIbs::new(&imp_data);
}

#[test]
fn multiallelic_imputation_and_ibs_rng_modes() {
    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("chr1").unwrap();
    let mut ref_mt = MarkerTable::new();
    ref_mt.push(c0, 100_000, -1, "t0", "A", &["G"], None).unwrap();
    ref_mt
        .push(c0, 150_000, -1, "multi1", "C", &["T", "G"], None)
        .unwrap();
    ref_mt.push(c0, 200_000, -1, "t1", "G", &["A"], None).unwrap();
    let ref_markers = Arc::new(ref_mt);
    let ref_samples = Arc::new(
        SampleTable::all_diploid(vec!["R0".into(), "R1".into(), "R2".into()]).unwrap(),
    );
    // 6 ref haps:
    // t0:     0, 0, 1, 1, 0, 0
    // multi1: 0, 0, 1, 1, 2, 2
    // t1:     0, 0, 0, 0, 1, 1
    let recs = vec![
        RefRecord::dense_from_alleles(2, &[0, 0, 1, 1, 0, 0]),
        RefRecord::AlleleCoded {
            major_allele: 0,
            minor_haps: vec![Box::new([]), Box::new([2, 3]), Box::new([4, 5])],
        },
        RefRecord::dense_from_alleles(2, &[0, 0, 0, 0, 1, 1]),
    ];
    let ref_panel = RefPanel::new(ref_markers, ref_samples, recs).unwrap();

    let targ_markers = Arc::new(ref_panel.markers().restrict(&[0, 2]).unwrap());
    let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
    // T0 carries hap0=(1,0)->multi=1 and hap1=(0,1)->multi=2
    let phased_targ =
        HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &[1, 0, 0, 1]).unwrap();

    let mi = MarkerIndices::new(&[true, false, true], 0, 3).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(ref_panel),
    )
    .unwrap();

    for java_rng in [true, false] {
        let cfg = Config {
            ap: true,
            gp: true,
            imp_states: 6,
            imp_segment: 0.2,
            imp_step: 0.1,
            ne: 150.0,
            java_rng,
            seed: 7,
            ..Config::default()
        };
        let mut writer = VecWriter::default();
        impute_window(&cfg, &window, &phased_targ, &chrom_ids, &mut writer).unwrap();
        assert_eq!(writer.sites.len(), 3);
        let m1 = &writer.sites[1];
        assert!(m1.imputed);
        assert_eq!(m1.alt_alleles, vec!["T", "G"]);
        assert_eq!(m1.hap_alleles, vec![1, 2]);
        assert_eq!(m1.af.len(), 2);
        assert!((m1.af[0] - 0.5).abs() < 0.05);
        assert!((m1.af[1] - 0.5).abs() < 0.05);
        let gp = m1.genotype_probs.as_ref().unwrap();
        assert_eq!(gp.len(), 6); // 3 * 4 / 2 = 6 genotypes: 0/0, 0/1, 1/1, 0/2, 1/2, 2/2
        // Genotype (1, 2) is at index 2*(2+1)/2 + 1 = 4
        assert!(gp[4] > 0.9, "expected GP(1/2) > 0.9, got {}", gp[4]);
    }
}

#[test]
fn compact_csr_state_probs_caps_fallback_and_quantization() {
    // Test 1: >64 states pass 0.005 -> capped at 64, deterministic tie-break on smaller j, sorted slots
    let n_states = 100usize;
    let n_markers = 3usize;
    let mut hap_indices = Vec::with_capacity(n_markers * n_states);
    for m in 0..n_markers {
        for j in 0..n_states {
            hap_indices.push((m * 1000 + j) as u32);
        }
    }
    let mut state_probs = vec![0.0_f32; n_markers * n_states];
    // Cluster 0: 80 states > 0.005 (slots 10..90). Give slots 20..84 higher probs, with ties at 0.010.
    for (j, slot) in state_probs.iter_mut().enumerate().take(90).skip(10) {
        *slot = if (20..50).contains(&j) {
            0.020
        } else {
            0.010
        };
    }
    // Cluster 1: 0 states > 0.005, 50 states > threshold(100)=0.005? Wait: threshold(100) = min(0.005, 0.9999/100) = 0.005!
    // Use n_states = 500 for fallback test below; here set all Cluster 1 <= 0.005 -> argmax fallback!
    state_probs[n_states + 42] = 0.0049;
    state_probs[n_states + 17] = 0.0049; // tie with 42 -> slot 17 must win!
    // Cluster 2: same argmax tie test via p1 on cluster 1 -> cluster 1 sees p1 at cluster 2
    state_probs[2 * n_states + 7] = 0.004;

    let csr = CsrStateProbs::from_baum_buffers_capped(
        3,
        n_markers,
        n_states,
        &hap_indices,
        &state_probs,
        false,
        Some(64),
    );
    assert!(!csr.is_exact());
    assert_eq!(csr.n_states(0), 64);
    // Slots in cluster 0 must be strictly sorted
    let h0 = csr.cluster_haps(0).to_vec();
    assert!(h0.windows(2).all(|w| w[0] < w[1]));
    // All 30 higher-prob slots (20..50) must be present, plus first 34 of the 0.010 slots: 10..20 (10) + 50..74 (24)
    assert!(h0.contains(&20) && h0.contains(&49));
    assert!(h0.contains(&10) && h0.contains(&19));
    assert!(h0.contains(&50) && h0.contains(&73));
    assert!(!h0.contains(&74));
    // Verify u16 quantization accuracy
    let (_, p0_slice, _) = csr.cluster_slice(0);
    for (idx, &hap) in h0.iter().enumerate() {
        let j = hap as usize;
        assert!((p0_slice.get(idx) - state_probs[j]).abs() < 2e-5);
    }

    // Cluster 1: argmax tie at 17 vs 42 -> slot 17 selected
    assert_eq!(csr.n_states(1), 1);
    assert_eq!(csr.ref_hap(1, 0), 1000 + 17);

    // Test 2: fallback with n_states = 500 -> threshold = 0.9999/500 = 0.0019998 < 0.005
    // Give 80 states p in (0.0021, 0.0045) so 0 pass 0.005, fallback caps at 64!
    let n_states_big = 500usize;
    let hap_big: Vec<u32> = (0..n_states_big as u32).collect();
    let mut probs_big = vec![0.0_f32; n_states_big];
    for (j, slot) in probs_big.iter_mut().enumerate().take(80) {
        *slot = 0.0021 + (j as f32) * 0.00003;
    }
    let csr_big = CsrStateProbs::from_baum_buffers_capped(
        0,
        1,
        n_states_big,
        &hap_big,
        &probs_big,
        false,
        Some(64),
    );
    assert_eq!(csr_big.n_states(0), 64);
    // Top 64 are slots 16..80 in sorted order
    let expected: Vec<u32> = (16..80).collect();
    assert_eq!(csr_big.cluster_haps(0).to_vec(), expected);

    // Uncapped default compact mode preserves all 80 states > threshold(500)
    let csr_big_uncapped = CsrStateProbs::from_baum_buffers_mode(0, 1, n_states_big, &hap_big, &probs_big, false);
    assert_eq!(csr_big_uncapped.n_states(0), 80);
    assert_eq!(csr_big_uncapped.cluster_haps(0).to_vec(), (0..80).collect::<Vec<u32>>());
}

#[test]
fn sparse_alt_emitter_and_o1_rhh_match_exact_within_tolerance() {
    // 6 markers: t0 (0), imp1 (1), imp2 (2, inter-cluster gap!), imp3 (3, multiallelic), t4 (4), t5 (5)
    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("22").unwrap();
    let mut ref_mt = MarkerTable::new();
    let positions = [100_000u32, 150_000, 250_000, 350_000, 400_000, 410_000];
    for (i, &pos) in positions.iter().enumerate() {
        if i == 3 {
            ref_mt.push(c0, pos, -1, "m3", "A", &["C", "G"], None).unwrap();
        } else {
            ref_mt.push(c0, pos, -1, &format!("m{i}"), "A", &["G"], None).unwrap();
        }
    }
    let ref_markers = Arc::new(ref_mt);
    let ref_samples = Arc::new(
        SampleTable::all_diploid(vec!["R0".into(), "R1".into(), "R2".into(), "R3".into()]).unwrap(),
    );
    let recs = vec![
        RefRecord::dense_from_alleles(2, &[0, 0, 1, 1, 0, 1, 1, 0]),
        RefRecord::dense_from_alleles(2, &[0, 1, 1, 0, 0, 1, 1, 0]),
        RefRecord::dense_from_alleles(2, &[0, 0, 1, 1, 1, 0, 0, 1]),
        RefRecord::AlleleCoded {
            major_allele: 0,
            minor_haps: vec![Box::new([]), Box::new([2, 3, 4]), Box::new([5, 6])],
        },
        RefRecord::dense_from_alleles(2, &[0, 0, 1, 1, 0, 1, 1, 0]),
        RefRecord::dense_from_alleles(2, &[0, 1, 0, 1, 1, 0, 1, 0]),
    ];
    let ref_panel = RefPanel::new(ref_markers, ref_samples, recs).unwrap();

    let targ_markers = Arc::new(ref_panel.markers().restrict(&[0, 4, 5]).unwrap());
    let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into(), "T1".into()]).unwrap());
    let phased_targ = HaplotypeMatrix::from_phased_alleles(
        targ_markers,
        targ_samples,
        &[
            0, 1, 0, 0, // m0
            0, 1, 1, 0, // m4 (0.3 cM away -> triggers cluster boundary!)
            0, 1, 1, 0, // m5
        ],
    )
    .unwrap();
    let mi = MarkerIndices::new(&[true, false, false, false, true, true], 0, 6).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(ref_panel.clone()),
    )
    .unwrap();

    let cfg_exact = Config {
        cluster: 0.005,
        ap: true,
        gp: true,
        exact: true,
        imp_states: 8,
        seed: 11,
        ..Config::default()
    };
    let cfg_fast = Config {
        exact: false,
        java_rng: true,
        ..cfg_exact.clone()
    };

    let imp_exact = ImpData::new(&cfg_exact, &window, &phased_targ).unwrap();
    let sp_exact = ImpLS::state_probs(&imp_exact);
    let cl_exact = emit_window_clusters(
        &imp_exact,
        &sp_exact,
        &chrom_ids,
        0,
        6,
        EmitOptions::from_config(&cfg_exact),
    );

    let imp_fast = ImpData::new(&cfg_fast, &window, &phased_targ).unwrap();
    let sp_fast = ImpLS::state_probs(&imp_fast);
    let cl_fast = emit_window_clusters(
        &imp_fast,
        &sp_fast,
        &chrom_ids,
        0,
        6,
        EmitOptions::from_config(&cfg_fast),
    );

    // Check O(1) RefHapHash rebuild across clusters with varying hap sets
    let mut rhh = RefHapHash::default();
    for c in 0..imp_fast.n_clusters() {
        rhh.rebuild(&sp_fast, c, &ref_panel, 0, 6);
        for i in 0..rhh.n_haps() {
            assert_eq!(rhh.hap_to_index(rhh.hap(i)), Some(i));
        }
    }

    let sites_exact: Vec<_> = cl_exact.into_iter().flat_map(|c| c.sites).collect();
    let sites_fast: Vec<_> = cl_fast.into_iter().flat_map(|c| c.sites).collect();
    assert_eq!(sites_exact.len(), sites_fast.len());
    for (se, sf) in sites_exact.iter().zip(sites_fast.iter()) {
        assert!((se.dr2 - sf.dr2).abs() < 0.02, "dr2 diff: {} vs {}", se.dr2, sf.dr2);
        if let (Some(de), Some(df)) = (&se.dosages, &sf.dosages) {
            for (x, y) in de.iter().zip(df.iter()) {
                assert!((x - y).abs() < 0.02, "ds diff: {x} vs {y}");
            }
        }
    }
}

#[test]
fn uncapped_state_probs_and_prededup_rhh_preserve_rare_variant_dosage() {
    let mut chrom_ids = ChromIds::new();
    let c0 = chrom_ids.get_or_insert("22").unwrap();
    let mut ref_mt = MarkerTable::new();
    let positions = [100_000u32, 150_000, 200_000, 300_000];
    for (i, &pos) in positions.iter().enumerate() {
        ref_mt.push(c0, pos, -1, &format!("m{i}"), "A", &["G"], None).unwrap();
    }
    let ref_markers = Arc::new(ref_mt);
    let n_ref_samples = 150usize; // 300 ref haplotypes
    let n_ref_haps = n_ref_samples * 2;
    let ref_ids: Vec<String> = (0..n_ref_samples).map(|i| format!("R{i}")).collect();
    let ref_samples = Arc::new(SampleTable::all_diploid(ref_ids).unwrap());

    // All 300 ref haps carry allele 0 at typed markers (m0, m3), so all 300 tie evenly (p = 1/300 < 0.005).
    // At untyped m1, only haps 200..210 carry ALT; at untyped m2, only hap 295 carries ALT (rare singleton).
    let m0 = vec![0u8; n_ref_haps];
    let mut m1 = vec![0u8; n_ref_haps];
    for a in m1.iter_mut().take(210).skip(200) {
        *a = 1;
    }
    let mut m2 = vec![0u8; n_ref_haps];
    m2[295] = 1;
    let m3 = vec![0u8; n_ref_haps];
    let recs = vec![
        RefRecord::dense_from_alleles(2, &m0),
        RefRecord::dense_from_alleles(2, &m1),
        RefRecord::dense_from_alleles(2, &m2),
        RefRecord::dense_from_alleles(2, &m3),
    ];
    let ref_panel = RefPanel::new(ref_markers, ref_samples, recs).unwrap();
    let targ_markers = Arc::new(ref_panel.markers().restrict(&[0, 3]).unwrap());
    let targ_samples = Arc::new(SampleTable::all_diploid(vec!["T0".into()]).unwrap());
    let phased_targ =
        HaplotypeMatrix::from_phased_alleles(targ_markers, targ_samples, &[0, 0, 0, 0]).unwrap();
    let mi = MarkerIndices::new(&[true, false, false, true], 0, 4).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        0,
        true,
        mi,
        None,
        None,
        Some(ref_panel.clone()),
    )
    .unwrap();

    let cfg_exact = Config {
        exact: true,
        imp_states: 300,
        imp_segment: 0.1,
        ..Config::default()
    };
    let cfg_fast = Config {
        exact: false,
        java_rng: true,
        ..cfg_exact.clone()
    };

    let imp_exact = ImpData::new(&cfg_exact, &window, &phased_targ).unwrap();
    let sp_exact = ImpLS::state_probs(&imp_exact);
    let imp_fast = ImpData::new(&cfg_fast, &window, &phased_targ).unwrap();
    let sp_fast = ImpLS::state_probs(&imp_fast);

    // Default uncapped CompactQ16 must retain all 300 tied haplotypes (would fail if capped at 64).
    assert_eq!(sp_fast[0].n_states(0), 300);

    let mut rhh = RefHapHash::default();
    rhh.rebuild(&sp_fast, 0, &ref_panel, 0, 4);
    assert_eq!(rhh.n_haps(), 300);
    // 300 haps collapse into 3 unique allele sequences: all-0, ALT@m1, ALT@m2.
    assert_eq!(rhh.n_unique_seqs(), 3);

    let cl_exact = emit_window_clusters(
        &imp_exact,
        &sp_exact,
        &chrom_ids,
        0,
        4,
        EmitOptions::from_config(&cfg_exact),
    );
    let cl_fast = emit_window_clusters(
        &imp_fast,
        &sp_fast,
        &chrom_ids,
        0,
        4,
        EmitOptions::from_config(&cfg_fast),
    );
    let se: Vec<_> = cl_exact.into_iter().flat_map(|c| c.sites).collect();
    let sf: Vec<_> = cl_fast.into_iter().flat_map(|c| c.sites).collect();
    assert_eq!(se.len(), sf.len());
    for (a, b) in se.iter().zip(sf.iter()) {
        let de = a.dosages.as_ref().unwrap()[0];
        let df = b.dosages.as_ref().unwrap()[0];
        assert!(
            (de - df).abs() < 5e-4,
            "site {} exact DS={de} vs fast DS={df}",
            a.pos
        );
    }
}
