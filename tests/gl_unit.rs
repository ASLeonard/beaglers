use beaglers::core::gl::{quantize_gl_values, quantize_pl_values};
use beaglers::core::{
    BeagleRng, Config, GeneticMap, GlMatrix, HaplotypeMatrix, MarkerIndices, MarkerTable, Pedigree,
    RefPanel, RefRecord, SampleTable, Window,
};
use beaglers::gl::{
    ConsensusPhaser, Dag, GenotypeCorrection, GenotypeValues, GlPipelineContext, GlView, HapPair,
    LinkageEquilibriumDag, MergeableDag, RecombSingleBaum, RecombSingleNodes, RestrictedDag,
    SingleBaum, SingleNodes, gl_phase_window_with_ctx,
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
fn dag_mergeable_invariants_and_ref_panel() {
    let markers = make_markers(25, Some(7));
    let n_markers = markers.len();
    let samples = Arc::new(SampleTable::all_diploid((0..10).map(|i| format!("S{i}")).collect()).unwrap());
    let n_haps = 2 * samples.len();

    // Create 4 founder haplotypes + mosaic copies so MergeableDag actively merges nodes
    let mut rng = BeagleRng::new(12345);
    let mut founders = vec![vec![0u8; n_markers]; 4];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.next_int(n_al) as u8;
        }
    }
    let mut records = Vec::with_capacity(n_markers);
    #[allow(clippy::needless_range_loop)]
    for m in 0..n_markers {
        let mut row = vec![0u8; n_haps];
        for (h, dst) in row.iter_mut().enumerate() {
            let f_idx = if m < n_markers / 2 { h % 4 } else { (h + 1) % 4 };
            *dst = founders[f_idx][m];
        }
        records.push(RefRecord::dense_from_alleles(markers.n_alleles(m), &row));
    }
    let panel = RefPanel::new(markers.clone(), samples, records).unwrap();

    for reversed in [false, true] {
        let dag = MergeableDag::from_ref_panel(&panel, 0.8, 10, reversed).unwrap();
        assert_eq!(dag.n_levels(), n_markers);
        assert_eq!(dag.n_parent_nodes(0), 1);

        let pos = dag.pos_array();
        assert_eq!(pos.len(), n_markers);
        for w in pos.windows(2) {
            assert!(w[1] >= w[0]);
        }

        for lvl in 0..n_markers {
            let n_p = dag.n_parent_nodes(lvl);
            let n_c = dag.n_child_nodes(lvl);
            if lvl + 1 < n_markers {
                assert_eq!(n_c, dag.n_parent_nodes(lvl + 1));
            }
            let mut child_seen = vec![false; n_c];
            for p in 0..n_p {
                let mut sum_prob = 0.0f32;
                let mut syms = Vec::new();
                for oe in 0..dag.n_out_edges(lvl, p) {
                    let e = dag.out_edge(lvl, p, oe);
                    assert_eq!(dag.parent_node(lvl, e), p);
                    let c = dag.child_node(lvl, e);
                    assert!(c < n_c);
                    child_seen[c] = true;
                    sum_prob += dag.cond_edge_prob(lvl, e);
                    let sym = dag.symbol(lvl, e);
                    syms.push(sym);
                    assert_eq!(dag.out_edge_by_symbol(lvl, p, sym), Some(e));
                }
                assert!((sum_prob - 1.0).abs() < 1e-5, "level {lvl} parent {p} sum={sum_prob}");
                syms.sort_unstable();
                syms.dedup();
                assert_eq!(syms.len(), dag.n_out_edges(lvl, p));
            }
            assert!(child_seen.into_iter().all(|s| s), "unreachable child node at level {lvl}");
        }
    }
}

#[test]
fn linkage_equilibrium_dag_freqs_and_min_clamp() {
    let markers = make_markers(4, Some(3));
    let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into(), "S1".into()]).unwrap());
    let mut builder = GlMatrix::builder(markers.clone(), samples.clone(), false);

    let mut pl2 = [0u8; 6];
    let mut pl3 = [0u8; 12];
    for m in 0..4 {
        if markers.n_alleles(m) == 2 {
            // Both samples confidently 0/0 -> allele 1 has frequency 0 -> clamped to 0.01
            quantize_pl_values(&[0, 40, 80], 5000.0, &mut pl2[0..3]);
            quantize_pl_values(&[0, 40, 80], 5000.0, &mut pl2[3..6]);
            builder.push_marker_pls(Some(&pl2)).unwrap();
        } else {
            // S0: 0/2, S1: 1/2
            quantize_gl_values(&[-4.0, -4.0, -4.0, 0.0, -4.0, -4.0], 5000.0, &mut pl3[0..6]);
            quantize_gl_values(&[-4.0, -4.0, -4.0, -4.0, 0.0, -4.0], 5000.0, &mut pl3[6..12]);
            builder.push_marker_pls(Some(&pl3)).unwrap();
        }
    }
    let gl_mat = builder.build().unwrap();
    let gl_view = GlView::new(&gl_mat);
    let le = LinkageEquilibriumDag::new(&gl_view, 0.01).unwrap();
    assert_eq!(le.n_levels(), 4);
    assert_eq!(le.max_nodes(), 1);
    assert_eq!(le.max_edges(), 3);
    // Clamped min freq (0.01 / 1.01 after renormalization)
    assert!((le.cond_edge_prob(0, 1) - (0.01 / 1.01)).abs() < 1e-3);
    assert!((le.cond_edge_prob(0, 0) - (1.0 / 1.01)).abs() < 1e-3);
    // Triallelic at marker 1: allele 0 ~0.25, allele 1 ~0.25, allele 2 ~0.5
    assert!((le.cond_edge_prob(1, 2) - 0.5).abs() < 0.02);
}

#[test]
fn single_nodes_and_recomb_single_nodes_rehash_and_clear() {
    let mut sn = SingleNodes::new();
    for i in 0..2000usize {
        sn.sum_update(i % 50, i, 1.5);
    }
    assert_eq!(sn.size(), 2000);
    sn.sum_update(5, 5, 2.5);
    assert!((sn.value(5, 5) - 4.0).abs() < 1e-6);
    sn.clear();
    assert_eq!(sn.size(), 0);
    assert_eq!(sn.value(5, 5), 0.0);

    let mut rsn = RecombSingleNodes::new(100);
    for i in 0..1500usize {
        rsn.sum_update(i % 40, i % 100, 0.5);
    }
    assert!((rsn.sum_value() - 750.0).abs() < 1e-3);
    rsn.clear();
    assert_eq!(rsn.sum_value(), 0.0);
    assert_eq!(rsn.sum_node1_value(0), 0.0);
    assert_eq!(rsn.sum_node2_value(0), 0.0);
}

#[test]
fn single_baum_and_recomb_baum_flat_trace_and_sweep_line_invariants() {
    for n_markers in [1usize, 2, 17, 120] {
        let markers = make_markers(n_markers, Some(4));
        let samples =
            Arc::new(SampleTable::all_diploid((0..6).map(|i| format!("S{i}")).collect()).unwrap());
        let mut rng = BeagleRng::new(9876 + n_markers as i64);

        let mut hap_pairs = Vec::new();
        for s in 0..samples.len() {
            let mut a1 = vec![0u8; n_markers];
            let mut a2 = vec![0u8; n_markers];
            for m in 0..n_markers {
                let na = markers.n_alleles(m) as i32;
                a1[m] = rng.next_int(na) as u8;
                a2[m] = rng.next_int(na) as u8;
            }
            hap_pairs.push(HapPair::new(s, a1, a2));
        }

        let mut builder = GlMatrix::builder(markers.clone(), samples.clone(), false);
        let mut pls = Vec::new();
        for m in 0..n_markers {
            let n_gt = markers.n_genotypes(m) as usize;
            pls.resize(samples.len() * n_gt, 0u8);
            for s in 0..samples.len() {
                for g in 0..n_gt {
                    pls[s * n_gt + g] = if g == (s + m) % n_gt { 0 } else { 10 };
                }
            }
            builder.push_marker_pls(Some(&pls)).unwrap();
        }
        let gl_mat = builder.build().unwrap();
        let gl_view = GlView::new(&gl_mat);

        let weights = vec![1.0f32; 2 * samples.len()];
        let dag = MergeableDag::from_hap_pairs(
            markers.clone(),
            &hap_pairs,
            None,
            &weights,
            0.8,
            500,
            false,
        )
        .unwrap();

        let mut sb = SingleBaum::new(&dag, &gl_view, 777, 4);
        let total_gt = markers.total_genotypes() as usize;
        let mut gp1 = vec![0.0f64; total_gt];
        let mut gp2 = vec![0.0f64; total_gt];

        let hps1 = sb.random_sample(0, Some(&mut gp1));
        sb.reseed(777);
        let hps2 = sb.random_sample(0, Some(&mut gp2));
        assert_eq!(hps1, hps2, "SingleBaum reseed mismatch for M={n_markers}");
        assert_eq!(gp1, gp2);
        let mut off = 0usize;
        for m in 0..n_markers {
            let n_gt = markers.n_genotypes(m) as usize;
            let sum: f64 = gp1[off..off + n_gt].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "SingleBaum gp sum={sum} at m={m}");
            off += n_gt;
        }

        let p_recomb = vec![0.01f32; n_markers];
        let rdag = RestrictedDag::new(dag, &hap_pairs, None, false, 0.07, 0.13);
        let gl_fuzzy = gl_view.with_fuzzy_err(0.0001);
        let mut rb = RecombSingleBaum::new(&rdag, &gl_fuzzy, &p_recomb, 555, 4);

        let mut p_fwd = rdag.single_states(0);
        let fwd_pairs: Vec<Vec<(u32, u32)>> = (0..n_markers)
            .map(|m| p_fwd.set_marker(&rdag, m).to_vec())
            .collect();
        let mut p_rev = rdag.single_states(0);
        for m in (0..n_markers).rev() {
            assert_eq!(p_rev.set_marker(&rdag, m), fwd_pairs[m].as_slice());
        }

        let rhps1 = rb.random_sample(0, &mut p_fwd, Some(&mut gp1));
        rb.reseed(555);
        let rhps2 = rb.random_sample(0, &mut p_rev, Some(&mut gp2));
        assert_eq!(rhps1, rhps2, "RecombSingleBaum reseed mismatch for M={n_markers}");
        assert_eq!(gp1, gp2);
        let mut roff = 0usize;
        for m in 0..n_markers {
            let n_gt = markers.n_genotypes(m) as usize;
            let sum: f64 = gp1[roff..roff + n_gt].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "RecombSingleBaum gp sum={sum} at m={m}");
            roff += n_gt;
        }
    }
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
fn flat_and_hash_node_tables_and_permitted_fallback_cap() {
    // 1. SingleNodes flat (<=512) -> hash (>512) -> flat (<=512) reuse
    let mut sn = SingleNodes::new();
    sn.clear_for_level(64);
    sn.sum_update(3, 17, 2.0);
    sn.sum_update(3, 17, 1.5);
    assert_eq!(sn.size(), 1);
    assert!((sn.value(3, 17) - 3.5).abs() < 1e-6);
    assert_eq!(sn.value(4, 17), 0.0);

    sn.clear_for_level(600);
    assert_eq!(sn.size(), 0);
    sn.sum_update(550, 599, 4.0);
    assert!((sn.value(550, 599) - 4.0).abs() < 1e-6);

    sn.clear_for_level(128);
    assert_eq!(sn.size(), 0);
    assert_eq!(sn.value(3, 17), 0.0);
    sn.sum_update(3, 17, 1.25);
    assert!((sn.value(3, 17) - 1.25).abs() < 1e-6);

    // 2. RecombSingleNodes flat -> hash -> flat reuse
    let mut rsn = RecombSingleNodes::new(600);
    rsn.clear_for_level(128);
    rsn.sum_update(10, 20, 1.5);
    rsn.sum_update(10, 25, 2.5);
    assert!((rsn.sum_node1_value(10) - 4.0).abs() < 1e-6);
    assert!((rsn.sum_node2_value(20) - 1.5).abs() < 1e-6);
    assert!((rsn.sum_value() - 4.0).abs() < 1e-6);
    rsn.clear_for_level(600);
    assert_eq!(rsn.sum_value(), 0.0);
    assert_eq!(rsn.sum_node1_value(10), 0.0);
    rsn.sum_update(580, 590, 3.0);
    assert!((rsn.value(580, 590) - 3.0).abs() < 1e-6);

    // 3. PermittedStates empty-IBS fallback capped at <= 32 edges
    let n_markers = 6;
    let markers = make_markers(n_markers, None);
    let samples = Arc::new(
        SampleTable::all_diploid((0..40).map(|i| format!("R{i}")).collect()).unwrap(),
    );
    let mut rng = BeagleRng::new(2027);
    let mut records = Vec::with_capacity(n_markers);
    for _ in 0..n_markers {
        let mut row = vec![0u8; 80];
        for dst in &mut row {
            *dst = rng.next_int(2) as u8;
        }
        records.push(RefRecord::dense_from_alleles(2, &row));
    }
    let panel = RefPanel::new(markers, samples, records).unwrap();
    let dag = MergeableDag::from_ref_panel(&panel, 0.2, 500, false).unwrap();
    let rdag = RestrictedDag::from_ref_panel(dag, &panel, false, 0.07, 0.13);
    // Query alleles guaranteed not to have IBS match across 0.07 threshold on this tiny 6-marker panel
    let q1 = vec![0u8; n_markers];
    let q2 = vec![1u8; n_markers];
    let mut perm_def = rdag.external_states(&q1, &q2);
    for m in 0..n_markers {
        let pairs_def = perm_def.set_marker(&rdag, m);
        assert!(pairs_def.len() <= 32 * 32);
    }
}

#[test]
fn dag_parallel_chunked_stitching_preserves_all_invariants_and_hap_paths() {
    let n_markers = 700;
    let markers = make_markers(n_markers, Some(7));
    let n_samples = 24;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
    );
    let n_haps = 2 * samples.len();

    let mut rng = BeagleRng::new(99173);
    let mut founders = vec![vec![0u8; n_markers]; 8];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.next_int(n_al) as u8;
        }
    }
    let records: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            for (h, dst) in row.iter_mut().enumerate() {
                let switch_blk = (m / 110 + h / 6) % 8;
                let f_idx = (h + switch_blk) % 8;
                *dst = founders[f_idx][m];
            }
            RefRecord::dense_from_alleles(markers.n_alleles(m), &row)
        })
        .collect();
    let panel = RefPanel::new(markers, samples, records).unwrap();

    for reversed in [false, true] {
        let dag = MergeableDag::from_ref_panel(&panel, 0.8, 120, reversed).unwrap();
        assert_eq!(dag.n_levels(), n_markers);
        assert_eq!(dag.n_parent_nodes(0), 1);

        let pos = dag.pos_array();
        assert_eq!(pos.len(), n_markers);
        for w in pos.windows(2) {
            assert!(w[1] >= w[0]);
        }

        for lvl in 0..n_markers {
            let n_p = dag.n_parent_nodes(lvl);
            let n_c = dag.n_child_nodes(lvl);
            if lvl + 1 < n_markers {
                assert_eq!(n_c, dag.n_parent_nodes(lvl + 1));
            }
            let mut child_seen = vec![false; n_c];
            for p in 0..n_p {
                let mut sum_prob = 0.0f32;
                let mut syms = Vec::new();
                for oe in 0..dag.n_out_edges(lvl, p) {
                    let e = dag.out_edge(lvl, p, oe);
                    assert_eq!(dag.parent_node(lvl, e), p);
                    let c = dag.child_node(lvl, e);
                    assert!(c < n_c);
                    child_seen[c] = true;
                    sum_prob += dag.cond_edge_prob(lvl, e);
                    let sym = dag.symbol(lvl, e);
                    syms.push(sym);
                    assert_eq!(dag.out_edge_by_symbol(lvl, p, sym), Some(e));
                }
                assert!(
                    (sum_prob - 1.0).abs() < 1e-5,
                    "reversed={reversed} level={lvl} parent={p} sum={sum_prob}"
                );
                syms.sort_unstable();
                syms.dedup();
                assert_eq!(syms.len(), dag.n_out_edges(lvl, p));
            }
            assert!(
                child_seen.into_iter().all(|s| s),
                "unreachable child node at reversed={reversed} level={lvl}"
            );
        }

        let rdag = RestrictedDag::from_ref_panel(dag, &panel, reversed, 0.07, 0.13);
        let q1: Vec<u8> = (0..n_markers).map(|m| founders[0][m]).collect();
        let q2: Vec<u8> = (0..n_markers).map(|m| founders[1][m]).collect();
        let mut perm = rdag.external_states(&q1, &q2);
        for m in 0..n_markers {
            let pairs = perm.set_marker(&rdag, m);
            assert!(!pairs.is_empty(), "empty permitted pairs at m={m}");
        }
    }
}

#[test]
fn single_nodes_l1_flat_hash_and_rehash_preserve_order_and_sums() {
    let mut sn = SingleNodes::new();
    // 1. Flat mode (<= 256)
    sn.clear_for_level(32);
    sn.sum_update(3, 9, 1.5);
    sn.sum_update(5, 11, 2.5);
    sn.sum_update(3, 9, 0.75);
    assert_eq!(sn.size(), 2);
    assert_eq!(sn.enum_node1(0), 3);
    assert_eq!(sn.enum_node2(0), 9);
    assert!((sn.enum_value(0) - 2.25).abs() < 1e-6);
    assert_eq!(sn.enum_node1(1), 5);
    assert_eq!(sn.enum_node2(1), 11);
    assert!((sn.enum_value(1) - 2.5).abs() < 1e-6);

    // 2. Hash mode (> 256) with > 512 distinct insertions triggering rehash()
    sn.clear_for_level(300);
    assert_eq!(sn.size(), 0);
    assert_eq!(sn.value(3, 9), 0.0);

    let mut expected = Vec::new();
    for i in 0..700usize {
        let n1 = i % 300;
        let n2 = (i / 300 + i * 7 + 3) % 300;
        let v = (i as f32 + 1.0) * 0.125;
        sn.sum_update(n1, n2, v);
        if let Some((_, _, acc)) = expected.iter_mut().find(|(a, b, _)| *a == n1 && *b == n2) {
            *acc += v;
        } else {
            expected.push((n1, n2, v));
        }
    }
    assert!(expected.len() > 512, "expected rehash over 512 entries, got {}", expected.len());
    assert_eq!(sn.size(), expected.len());
    for (idx, &(n1, n2, acc)) in expected.iter().enumerate() {
        assert_eq!(sn.enum_node1(idx), n1);
        assert_eq!(sn.enum_node2(idx), n2);
        assert!((sn.enum_value(idx) - acc).abs() < 1e-4);
        assert!((sn.value(n1, n2) - acc).abs() < 1e-4);
    }

    // 3. Re-clearing to hash generation and back to flat resets entries cleanly
    sn.clear_for_level(320);
    assert_eq!(sn.size(), 0);
    assert_eq!(sn.value(expected[0].0, expected[0].1), 0.0);
    sn.clear_for_level(256);
    assert_eq!(sn.size(), 0);
    sn.sum_update(255, 254, 3.5);
    assert!((sn.value(255, 254) - 3.5).abs() < 1e-6);

    // 4. RecombSingleNodes hash rehash & marginal sums
    let mut rsn = RecombSingleNodes::new(300);
    for i in 0..600usize {
        let n1 = i % 300;
        let n2 = (i / 300 + i * 11 + 5) % 300;
        rsn.sum_update(n1, n2, 1.0);
    }
    assert!((rsn.sum_value() - 600.0).abs() < 1e-4);
    rsn.clear_for_level(256);
    assert_eq!(rsn.sum_value(), 0.0);
    rsn.sum_update(1, 2, 4.0);
    assert!((rsn.sum_node1_value(1) - 4.0).abs() < 1e-6);
    assert!((rsn.sum_node2_value(2) - 4.0).abs() < 1e-6);
}

#[test]
fn dag_parallel_boundary_stitching_handles_long_monomorphic_run() {
    let n_markers = 1_400;
    let markers = make_markers(n_markers, Some(11));
    let n_samples = 28;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("M{i}")).collect()).unwrap(),
    );
    let n_haps = 2 * n_samples;

    let mut rng = BeagleRng::new(71234);
    let mut founders = vec![vec![0u8; n_markers]; 6];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.next_int(n_al) as u8;
        }
    }
    // Force a 600-marker monomorphic span (markers 400..1000) crossing the 512-marker chunk boundary
    let records: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            if (400..1000).contains(&m) {
                let mono = (m % markers.n_alleles(m) as usize) as u8;
                row.fill(mono);
            } else {
                for (h, dst) in row.iter_mut().enumerate() {
                    let switch_blk = (m / 130 + h / 7) % 6;
                    *dst = founders[(h + switch_blk) % 6][m];
                }
            }
            RefRecord::dense_from_alleles(markers.n_alleles(m), &row)
        })
        .collect();
    let panel = RefPanel::new(markers, samples, records).unwrap();

    for reversed in [false, true] {
        let dag = MergeableDag::from_ref_panel(&panel, 0.8, 120, reversed).unwrap();
        assert_eq!(dag.n_levels(), n_markers);
        assert_eq!(dag.n_parent_nodes(0), 1);
        for lvl in 0..n_markers {
            if lvl + 1 < n_markers {
                assert_eq!(dag.n_child_nodes(lvl), dag.n_parent_nodes(lvl + 1));
            }
            for p in 0..dag.n_parent_nodes(lvl) {
                let mut prob_sum = 0.0f32;
                for oe in 0..dag.n_out_edges(lvl, p) {
                    let e = dag.out_edge(lvl, p, oe);
                    prob_sum += dag.cond_edge_prob(lvl, e);
                }
                assert!((prob_sum - 1.0).abs() < 1e-4, "lvl={lvl} p={p} prob_sum={prob_sum}");
            }
        }
        // Trace every haplotype cleanly from root to end
        for h in 0..n_haps {
            let mut node = 0usize;
            for lvl in 0..n_markers {
                let pm = if reversed { n_markers - 1 - lvl } else { lvl };
                let al = panel.allele(pm, h) as usize;
                let e = dag
                    .out_edge_by_symbol(lvl, node, al)
                    .expect("haplotype path broken across stitched boundary");
                node = dag.child_node(lvl, e);
            }
        }
    }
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
fn dag_speculative_stitching_deterministic_and_cascade_valid() {
    let n_markers = 2_600;
    let markers = make_markers(n_markers, Some(13));
    let n_samples = 40;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
    );
    let n_haps = 2 * n_samples;

    let mut rng = BeagleRng::new(99113);
    let mut founders = vec![vec![0u8; n_markers]; 10];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.next_int(n_al) as u8;
        }
    }
    let records: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            for (h, dst) in row.iter_mut().enumerate() {
                let switch_blk = (m / 97 + h / 5) % 10;
                *dst = founders[(h + switch_blk) % 10][m];
            }
            RefRecord::dense_from_alleles(markers.n_alleles(m), &row)
        })
        .collect();
    let panel = RefPanel::new(markers, samples, records).unwrap();

    let build_on_threads = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| MergeableDag::from_ref_panel(&panel, 0.8, 120, false).unwrap())
    };

    let dag1 = build_on_threads(1);
    let dag4 = build_on_threads(4);

    assert_eq!(dag1.n_levels(), n_markers);
    assert_eq!(dag4.n_levels(), n_markers);
    assert_eq!(dag1.pos_array(), dag4.pos_array());

    for lvl in 0..n_markers {
        assert_eq!(dag1.n_parent_nodes(lvl), dag4.n_parent_nodes(lvl));
        assert_eq!(dag1.n_child_nodes(lvl), dag4.n_child_nodes(lvl));
        let n_p = dag1.n_parent_nodes(lvl);
        for p in 0..n_p {
            let oe1 = dag1.n_out_edges(lvl, p);
            let oe4 = dag4.n_out_edges(lvl, p);
            assert_eq!(oe1, oe4);
            for k in 0..oe1 {
                let e1 = dag1.out_edge(lvl, p, k);
                let e4 = dag4.out_edge(lvl, p, k);
                assert_eq!(dag1.symbol(lvl, e1), dag4.symbol(lvl, e4));
                assert_eq!(dag1.child_node(lvl, e1), dag4.child_node(lvl, e4));
                assert_eq!(
                    dag1.cond_edge_prob(lvl, e1).to_bits(),
                    dag4.cond_edge_prob(lvl, e4).to_bits()
                );
            }
        }
    }

    for h in 0..n_haps {
        let mut node = 0usize;
        for lvl in 0..n_markers {
            let al = panel.allele(lvl, h) as usize;
            let e = dag4
                .out_edge_by_symbol(lvl, node, al)
                .expect("haplotype path broken after speculative stitching");
            node = dag4.child_node(lvl, e);
        }
    }
}

#[test]
fn fused_multicopy_baum_and_recomb_deterministic_across_threads() {
    let n_samples = 14;
    let n_markers = 64;
    let markers = make_markers(n_markers, Some(11));
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("F{i}")).collect()).unwrap(),
    );

    let mut gl_builder = GlMatrix::builder(markers.clone(), samples.clone(), false);
    let mut rng = BeagleRng::new(88221);
    for m in 0..n_markers {
        let n_gt = markers.n_genotypes(m) as usize;
        let mut pls = vec![0u8; n_samples * n_gt];
        for s in 0..n_samples {
            let g_best = rng.next_int(n_gt as i32) as usize;
            for g in 0..n_gt {
                pls[s * n_gt + g] = if g == g_best { 0 } else { 15 };
            }
        }
        gl_builder.push_marker_pls(Some(&pls)).unwrap();
    }
    let gl = gl_builder.build().unwrap();
    let idx = MarkerIndices::target_only(0, n_markers, n_markers).unwrap();
    let window = Window::new(
        Arc::new(GeneticMap::default()),
        1,
        true,
        idx,
        None,
        Some(gl),
        None,
    )
    .unwrap();

    let cfg = Config {
        nsamples: 4,
        gl_burnin_its: 1,
        gl_phase_its: 2,
        gl_niterations: 2,
        ..Config::default()
    };
    let ped = Pedigree::unrelated(n_samples);

    let run_with_threads = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut ctx = GlPipelineContext::default();
            let (phased, gv, _) =
                gl_phase_window_with_ctx(&cfg, &ped, &window, None, &mut ctx).unwrap();
            let mut alleles = Vec::with_capacity(n_markers * 2 * n_samples);
            let mut probs = Vec::new();
            for m in 0..n_markers {
                for s in 0..n_samples {
                    alleles.push(phased.allele(m, 2 * s));
                    alleles.push(phased.allele(m, 2 * s + 1));
                    let raw = gv.raw_probs(m, s);
                    let sum: f32 = raw.iter().sum();
                    assert!(sum > 0.0 && sum.is_finite());
                    probs.extend_from_slice(raw);
                }
            }
            (alleles, probs)
        })
    };

    let (al_1, pr_1) = run_with_threads(1);
    let (al_4, pr_4) = run_with_threads(4);
    assert_eq!(al_1, al_4);
    assert_eq!(pr_1, pr_4);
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
