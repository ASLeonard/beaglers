use beaglers::core::{
    BitArray, GeneticMap, MarkerMap, MarkerTable, SampleTable, TargetGT,
};
use beaglers::phase::em::ParamEstimates;
use beaglers::phase::hmm;
use beaglers::phase::ibs2::Ibs2;
use beaglers::phase::pbwt::{PbwtDivUpdater, PbwtUpdater};
use beaglers::phase::phase_data::{ClustType, MarkerCluster, SamplePhase, SwapRate};
use std::sync::Arc;

#[test]
fn pbwt_div_updater_fwd_and_bwd_exact_prefix_and_divergence() {
    // 4 haplotypes across 4 biallelic markers:
    // h0: 0, 1, 0, 1
    // h1: 0, 1, 1, 1
    // h2: 1, 1, 0, 1
    // h3: 0, 0, 0, 1
    let cols: [&[u32]; 4] = [
        &[0, 0, 1, 0],
        &[1, 1, 1, 0],
        &[0, 1, 0, 0],
        &[1, 1, 1, 1],
    ];

    let mut updater = PbwtDivUpdater::new(4);
    let mut prefix: Vec<u32> = (0..4).collect();
    let mut div: Vec<i32> = vec![0; 5];

    for (m, &col) in cols.iter().enumerate() {
        updater.fwd_update(col, 2, m as i32, &mut prefix, &mut div);
    }

    // Verify prefix order is sorted by reversed suffixes:
    // m=3..=0 reversed:
    // h0: (1, 0, 1, 0)
    // h2: (1, 0, 1, 1)
    // h3: (1, 0, 0, 0)
    // h1: (1, 1, 1, 0)
    // Order: h3, h0, h2, h1
    assert_eq!(prefix, vec![3, 0, 2, 1]);
    // Divergence between adjacent sorted haps:
    // d[0] = 4 (first element init)
    // h3 vs h0: match at m=3,2, differ at m=1 -> div[1] = 2
    // h0 vs h2: match at m=3,2,1, differ at m=0 -> div[2] = 1
    // h2 vs h1: match at m=3, differ at m=2 -> div[3] = 3
    assert_eq!(&div[..4], &[4, 2, 1, 3]);

    // Backward update from m=3 down to 0
    let mut b_prefix: Vec<u32> = (0..4).collect();
    let mut b_div: Vec<i32> = vec![3; 5];
    for (m, &col) in cols.iter().enumerate().rev() {
        updater.bwd_update(col, 2, m as i32, &mut b_prefix, &mut b_div);
    }
    // Forward order from m=0..=3:
    // h3: (0, 0, 0, 1)
    // h0: (0, 1, 0, 1)
    // h1: (0, 1, 1, 1)
    // h2: (1, 1, 0, 1)
    assert_eq!(b_prefix, vec![3, 0, 1, 2]);
    // Divergence (last matching marker index):
    // h3 vs h0: match at m=0, differ at m=1 -> 0
    // h0 vs h1: match at m=0,1, differ at m=2 -> 1
    // h1 vs h2: differ at m=0 -> -1
    assert_eq!(&b_div[..4], &[-1, 0, 1, -1]);
}

#[test]
fn pbwt_updater_matches_stable_radix_sort() {
    let mut upd = PbwtUpdater::new(6);
    let mut prefix = vec![0, 1, 2, 3, 4, 5];
    let alleles = [2, 0, 1, 0, 2, 1];
    upd.update(&alleles, 3, &mut prefix);
    assert_eq!(prefix, vec![1, 3, 2, 5, 0, 4]);
}

#[test]
fn hmm_updater_fwd_bwd_matches_naive_quadratic_transition() {
    let n_states = 5;
    let p_switch = 0.08f32;
    let p_mismatch = [0.99f32, 0.01f32];
    let mismatch = [0u8, 1, 0, 0, 1];
    let init = [0.1f32, 0.25, 0.3, 0.2, 0.15];

    // Naive O(K^2) forward
    let mut naive_fwd = vec![0.0f32; n_states];
    let mut naive_sum = 0.0f32;
    for (j, nf_j) in naive_fwd.iter_mut().enumerate() {
        let mut tr_sum = 0.0f32;
        for (i, &init_i) in init.iter().enumerate() {
            let trans = (if i == j { 1.0f32 - p_switch } else { 0.0 })
                + p_switch / (n_states as f32);
            tr_sum += init_i * trans;
        }
        *nf_j = p_mismatch[mismatch[j] as usize] * tr_sum;
        naive_sum += *nf_j;
    }

    let mut mm_bits = [0u64; 1];
    for (j, &m) in mismatch.iter().enumerate() {
        if m != 0 {
            mm_bits[0] |= 1u64 << j;
        }
    }

    let mut fast_fwd = init.to_vec();
    let fast_sum = hmm::fwd_update_bits(&mut fast_fwd, 1.0, p_switch, &p_mismatch, &mm_bits, n_states);
    assert!((fast_sum - naive_sum).abs() < 1e-6);
    for (a, b) in fast_fwd.iter().zip(&naive_fwd) {
        assert!((a - b).abs() < 1e-6);
    }

    // Naive O(K^2) backward
    let bwd_init = [0.2f32, 0.2, 0.2, 0.2, 0.2];
    let mut naive_bwd = vec![0.0f32; n_states];
    for (i, nb_i) in naive_bwd.iter_mut().enumerate() {
        let mut s = 0.0f32;
        for (j, &b_j) in bwd_init.iter().enumerate() {
            let trans = (if i == j { 1.0f32 - p_switch } else { 0.0 })
                + p_switch / (n_states as f32);
            s += trans * p_mismatch[mismatch[j] as usize] * b_j;
        }
        *nb_i = s;
    }
    let naive_bwd_sum: f32 = naive_bwd.iter().sum();

    let mut fast_bwd = bwd_init.to_vec();
    hmm::bwd_update_bits(&mut fast_bwd, p_switch, &p_mismatch, &mm_bits, n_states);
    let fast_bwd_sum: f32 = fast_bwd.iter().sum();
    for (a, b) in fast_bwd.iter().zip(&naive_bwd) {
        assert!((a / fast_bwd_sum - b / naive_bwd_sum).abs() < 1e-6);
    }
}

#[test]
fn sample_phase_mask_trailing_hets_and_swap() {
    let mut mt = MarkerTable::new();
    // 5 markers: het run of 2 at (1000, 2000), phased het at 5000, het run of 2 at (10000, 15000)
    for (i, pos) in [1000u32, 2000, 5000, 10000, 15000].into_iter().enumerate() {
        mt.push(0, pos, -1, &format!("m{i}"), "A", &["G"], None)
            .unwrap();
    }
    let markers = Arc::new(mt);
    let gen_pos: Vec<f64> = (0..5).map(|i| (i as f64) * 0.01).collect();
    let hap1 = vec![0u8, 0, 0, 0, 0];
    let hap2 = vec![1u8, 1, 1, 1, 1];
    // Cluster 0: PhasedHet (first het), 1: UnphasedHet, 2: PhasedHet, 3: UnphasedHet, 4: UnphasedHet
    let mut sp = SamplePhase::new(0, markers, &gen_pos, &hap1, &hap2, &[1, 3, 4], &[]);
    assert_eq!(sp.n_unphased(), 3);
    sp.mask_trailing_unphased_hets();
    // Cluster 1 is run of 1 unphased het (not masked); clusters 3..=4 are run of 2 unphased hets -> cluster 3 masked
    assert_eq!(sp.clust_type(1), ClustType::UnphasedHet);
    assert_eq!(sp.clust_type(3), ClustType::MaskedHet);
    assert_eq!(sp.clust_type(4), ClustType::UnphasedHet);
    assert_eq!(sp.n_masked(), 1);
    assert_eq!(sp.n_unphased(), 2);

    sp.swap_haps(2, 5);
    assert_eq!(sp.allele1(1), 0);
    assert_eq!(sp.allele1(2), 1);
    assert_eq!(sp.allele2(2), 0);

    let mc = MarkerCluster::new(&sp, &[0.0, 0.01, 0.01, 0.01, 0.01]);
    assert_eq!(mc.n_clusters(), 5);
    assert_eq!(mc.unphased_het_clusters(), &[1, 4]);
}

#[test]
fn ibs2_detects_shared_segment_and_respects_hom_mismatch() {
    // Build 120 markers spaced 0.03 cM apart (30_000 bp at 1e-6 cM/bp) -> 3.6 cM total
    let n_markers = 120;
    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        mt.push(0, ((m + 1) * 30_000) as u32, -1, &format!("m{m}"), "A", &["G"], None)
            .unwrap();
    }
    let markers = Arc::new(mt);
    let samples = Arc::new(
        SampleTable::all_diploid(vec!["S0".into(), "S1".into(), "S2".into(), "S3".into()]).unwrap(),
    );
    let gm = GeneticMap::default();
    let map = MarkerMap::create(&gm, &markers).unwrap();

    // S0 and S1 have identical unphased genotypes across all 120 markers (with opposite phases on hets!).
    // S2 shares nothing (opposite homozygotes). S3 matches S0 except 1 opposite homozygote at m=60.
    let mut alleles = vec![0i16; n_markers * 8];
    for m in 0..n_markers {
        let base = m * 8;
        if m % 3 == 0 {
            // S0: 0/1, S1: 1/0 (identical unphased GT!), S2: 0/0, S3: 0/1
            alleles[base] = 0;
            alleles[base + 1] = 1;
            alleles[base + 2] = 1;
            alleles[base + 3] = 0;
            alleles[base + 4] = 0;
            alleles[base + 5] = 0;
            alleles[base + 6] = 0;
            alleles[base + 7] = 1;
        } else if m % 3 == 1 {
            // S0: 1/1, S1: 1/1, S2: 0/0, S3: 1/1 (except m=61 opposite hom!)
            alleles[base] = 1;
            alleles[base + 1] = 1;
            alleles[base + 2] = 1;
            alleles[base + 3] = 1;
            alleles[base + 4] = 0;
            alleles[base + 5] = 0;
            if m == 61 {
                alleles[base + 6] = 0;
                alleles[base + 7] = 0;
            } else {
                alleles[base + 6] = 1;
                alleles[base + 7] = 1;
            }
        } else {
            // S0: 0/0, S1: 0/0, S2: 1/1, S3: 0/0
            alleles[base] = 0;
            alleles[base + 1] = 0;
            alleles[base + 2] = 0;
            alleles[base + 3] = 0;
            alleles[base + 4] = 1;
            alleles[base + 5] = 1;
            alleles[base + 6] = 0;
            alleles[base + 7] = 0;
        }
    }
    let targ_gt = TargetGT::new(markers, samples, alleles, BitArray::new(n_markers * 4)).unwrap();
    let maf = vec![0.35f32; n_markers];
    let ibs2 = Ibs2::new(&targ_gt, &map, &maf);

    assert!(ibs2.are_ibs2(0, 1, 10));
    assert!(ibs2.are_ibs2(0, 1, 100));
    assert!(!ibs2.are_ibs2(0, 2, 10));
    assert!(!ibs2.are_ibs2(0, 3, 61));
    assert!(!ibs2.are_ibs2(0, 999, 10));
}

#[test]
fn param_estimates_and_swap_rate() {
    let mut pe = ParamEstimates::new();
    pe.add_mismatch_data(100, 0.25);
    pe.add_mismatch_data(300, 0.75);
    assert!((pe.p_mismatch().unwrap() - 0.0025).abs() < 1e-6);

    pe.add_switch_data(10.0, 2.5);
    pe.add_switch_data(30.0, 7.5);
    assert!((pe.recomb_intensity().unwrap() - 0.25).abs() < 1e-6);

    let mut sr = SwapRate::new();
    sr.increment(200, 1);
    assert!((sr.get_and_reset() - 0.005).abs() < 1e-9);
    assert_eq!(sr.get_and_reset(), 0.0);
}
