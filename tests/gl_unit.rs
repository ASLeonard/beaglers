use beaglers::core::gl::{quantize_gl_values, quantize_pl_values};
use beaglers::core::{
    Config, GeneticMap, GlMatrix, HaplotypeMatrix, MarkerIndices, MarkerTable, Pedigree,
    RefPanel, RefRecord, SampleTable, Window,
};
use beaglers::gl::{
    ConsensusPhaser, Dag, GenotypeValues, GlPipelineContext, GlView, HapPair,
    LinkageEquilibriumDag, MergeableDag, RecombSingleBaum, RecombSingleNodes, RestrictedDag,
    SingleBaum, SingleNodes, gl_call_unphased_window_with_ctx, gl_phase_window_with_ctx,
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
    let mut rng = fastrand::Rng::with_seed(12345);
    let mut founders = vec![vec![0u8; n_markers]; 4];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.usize(0..n_al as usize) as u8;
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
    let mut builder = GlMatrix::builder(markers.clone(), samples.clone());

    let mut pl2 = [0u8; 6];
    let mut pl3 = [0u8; 12];
    for m in 0..4 {
        if markers.n_alleles(m) == 2 {
            // Both samples confidently 0/0 -> allele 1 has frequency 0 -> clamped to 0.01
            quantize_pl_values(&[0, 40, 80], 5000.0, &mut pl2[0..3]);
            quantize_pl_values(&[0, 40, 80], 5000.0, &mut pl2[3..6]);
            builder.push_marker_pls(&pl2).unwrap();
        } else {
            // S0: 0/2, S1: 1/2
            quantize_gl_values(&[-4.0, -4.0, -4.0, 0.0, -4.0, -4.0], 5000.0, &mut pl3[0..6]);
            quantize_gl_values(&[-4.0, -4.0, -4.0, -4.0, 0.0, -4.0], 5000.0, &mut pl3[6..12]);
            builder.push_marker_pls(&pl3).unwrap();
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
        let mut rng = fastrand::Rng::with_seed(9876 + n_markers as u64);

        let mut hap_pairs = Vec::new();
        for s in 0..samples.len() {
            let mut a1 = vec![0u8; n_markers];
            let mut a2 = vec![0u8; n_markers];
            for m in 0..n_markers {
                let na = markers.n_alleles(m) as i32;
                a1[m] = rng.usize(0..na as usize) as u8;
                a2[m] = rng.usize(0..na as usize) as u8;
            }
            hap_pairs.push(HapPair::new(s, a1, a2));
        }

        let mut builder = GlMatrix::builder(markers.clone(), samples.clone());
        let mut pls = Vec::new();
        for m in 0..n_markers {
            let n_gt = markers.n_genotypes(m) as usize;
            pls.resize(samples.len() * n_gt, 0u8);
            for s in 0..samples.len() {
                for g in 0..n_gt {
                    pls[s * n_gt + g] = if g == (s + m) % n_gt { 0 } else { 10 };
                }
            }
            builder.push_marker_pls(&pls).unwrap();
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
fn consensus_phaser_and_gv_accumulation() {
    let markers = make_markers(6, Some(2));
    let samples = Arc::new(SampleTable::all_diploid(vec!["S0".into()]).unwrap());

    // 4 noisy copies of sample 0, majority has 0|1 at het markers 0, 2, 4
    let copies = vec![
        HapPair::new(0, vec![0, 0, 0, 0, 0, 0], vec![1, 0, 1, 0, 1, 0]),
        HapPair::new(0, vec![0, 0, 0, 0, 0, 0], vec![1, 0, 1, 0, 1, 0]),
        HapPair::new(0, vec![1, 0, 1, 0, 1, 0], vec![0, 0, 0, 0, 0, 0]),
        HapPair::new(0, vec![0, 1, 0, 0, 0, 0], vec![0, 1, 1, 0, 1, 0]),
    ];
    let consensus = ConsensusPhaser::run(&markers, &copies);
    assert_eq!(consensus.len(), 1);
    // Markers 0, 2, 4 must all be heterozygous in consistent cis phase (either 0|1 or 1|0 across all three)
    assert_ne!(consensus[0].allele1(0), consensus[0].allele2(0));
    assert_eq!(consensus[0].allele1(0), consensus[0].allele1(2));
    assert_eq!(consensus[0].allele1(2), consensus[0].allele1(4));
    assert_eq!(consensus[0].allele1(1), 0);
    assert_eq!(consensus[0].allele2(1), 0);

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
    let mut rng = fastrand::Rng::with_seed(2027);
    let mut records = Vec::with_capacity(n_markers);
    for _ in 0..n_markers {
        let mut row = vec![0u8; 80];
        for dst in &mut row {
            *dst = rng.u8(0..2);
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

    let mut rng = fastrand::Rng::with_seed(99173);
    let mut founders = vec![vec![0u8; n_markers]; 8];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.usize(0..n_al as usize) as u8;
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

    let mut rng = fastrand::Rng::with_seed(71234);
    let mut founders = vec![vec![0u8; n_markers]; 6];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.usize(0..n_al as usize) as u8;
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
        let mut builder = GlMatrix::builder(markers, samples.clone());
        let mut rng = fastrand::Rng::with_seed(500 + window_index as u64);
        let mut pls = vec![0u8; n_samples * 3];
        for _ in 0..n_markers {
            for s in 0..n_samples {
                let g = rng.usize(0..3);
                for gt in 0..3 {
                    pls[s * 3 + gt] = if gt == g { 0 } else { 20 };
                }
            }
            builder.push_marker_pls(&pls).unwrap();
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

    let mut rng = fastrand::Rng::with_seed(99113);
    let mut founders = vec![vec![0u8; n_markers]; 10];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            let n_al = markers.n_alleles(m) as i32;
            *dst = rng.usize(0..n_al as usize) as u8;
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

    let mut gl_builder = GlMatrix::builder(markers.clone(), samples.clone());
    let mut rng = fastrand::Rng::with_seed(88221);
    for m in 0..n_markers {
        let n_gt = markers.n_genotypes(m) as usize;
        let mut pls = vec![0u8; n_samples * n_gt];
        for s in 0..n_samples {
            let g_best = rng.usize(0..n_gt);
            for g in 0..n_gt {
                pls[s * n_gt + g] = if g == g_best { 0 } else { 15 };
            }
        }
        gl_builder.push_marker_pls(&pls).unwrap();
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

    // Pure-PL matrix: biallelic_gl_4 returns Some even with fuzzy_err and matches gl()
    let mut builder = GlMatrix::builder(markers.clone(), samples.clone());
    builder.push_marker_pls(&[0, 15, 60]).unwrap();
    builder.push_marker_pls(&[30, 0, 20]).unwrap();
    builder.push_marker_pls(&[10, 5, 0]).unwrap();
    builder.push_marker_pls(&[0, 255, 255]).unwrap();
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
}

#[test]
fn dag_long_founder_block_lookahead_and_stitch_preserves_minority() {
    // Part A: parallel chunked stitching (n_markers=2200 >= 1536, n_init_levels=500).
    // 14 majority haps (0..14) and 6 minority haps (14..20) differ on 0..1200,
    // share an identical 420-marker block (1200..1620) spanning the 1536 stitch boundary
    // (> old CHUNK_MAX_LOOKAHEAD=200), and diverge again on 1620..2200.
    let n_markers = 2_200;
    let markers = make_markers(n_markers, None);
    let n_samples = 10;
    let n_haps = 2 * n_samples;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("L{i}")).collect()).unwrap(),
    );

    let records: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            for (h, dst) in row.iter_mut().enumerate() {
                let is_min = h >= 14;
                if m < 1200 {
                    *dst = if is_min { ((m + 1) % 2) as u8 } else { (m % 2) as u8 };
                } else if m < 1620 {
                    *dst = 0;
                } else {
                    *dst = if is_min { 1 } else { 0 };
                }
            }
            RefRecord::dense_from_alleles(2, &row)
        })
        .collect();
    let panel = RefPanel::new(markers, samples, records).unwrap();

    let build_on_threads = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| MergeableDag::from_ref_panel(&panel, 0.8, 500, false).unwrap())
    };
    let dag1 = build_on_threads(1);
    let dag4 = build_on_threads(4);

    assert_eq!(dag1.n_levels(), n_markers);
    for lvl in 0..n_markers {
        assert_eq!(dag1.n_parent_nodes(lvl), dag4.n_parent_nodes(lvl));
        assert_eq!(dag1.n_child_nodes(lvl), dag4.n_child_nodes(lvl));
        let n_p = dag1.n_parent_nodes(lvl);
        for p in 0..n_p {
            let oe1 = dag1.n_out_edges(lvl, p);
            assert_eq!(oe1, dag4.n_out_edges(lvl, p));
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

    let mut nodes_at_1536 = vec![0usize; n_haps];
    let mut nodes_at_1620 = vec![0usize; n_haps];
    for h in 0..n_haps {
        let mut node = 0usize;
        for lvl in 0..n_markers {
            if lvl == 1536 {
                nodes_at_1536[h] = node;
            }
            if lvl == 1620 {
                nodes_at_1620[h] = node;
            }
            let al = panel.allele(lvl, h) as usize;
            let e = dag4
                .out_edge_by_symbol(lvl, node, al)
                .expect("haplotype path broken across long shared block");
            node = dag4.child_node(lvl, e);
        }
    }
    assert_ne!(
        nodes_at_1536[0], nodes_at_1536[14],
        "minority founder was hijacked into majority node across the 1536 stitch boundary"
    );
    assert_ne!(
        nodes_at_1620[0], nodes_at_1620[14],
        "minority founder merged with majority before 1620 divergence"
    );
    let min_e = dag4
        .out_edge_by_symbol(1620, nodes_at_1620[14], 1)
        .unwrap();
    assert!(
        dag4.cond_edge_prob(1620, min_e) > 0.99,
        "minority conditional edge probability collapsed: {}",
        dag4.cond_edge_prob(1620, min_e)
    );

    // Part B: sequential uncapped lookahead (n_markers=1000 < 1536, n_init_levels=800).
    // 750-marker shared block (100..850) exceeds old MAX_LOOKAHEAD_DEPTH=500 cap.
    let seq_markers = 1_000;
    let markers_b = make_markers(seq_markers, None);
    let samples_b = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("S{i}")).collect()).unwrap(),
    );
    let records_b: Vec<RefRecord> = (0..seq_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            for (h, dst) in row.iter_mut().enumerate() {
                let is_min = h >= 14;
                if m < 100 {
                    *dst = if is_min { ((m + 1) % 2) as u8 } else { (m % 2) as u8 };
                } else if m < 850 {
                    *dst = 0;
                } else {
                    *dst = if is_min { 1 } else { 0 };
                }
            }
            RefRecord::dense_from_alleles(2, &row)
        })
        .collect();
    let panel_b = RefPanel::new(markers_b, samples_b, records_b).unwrap();
    let dag_b = MergeableDag::from_ref_panel(&panel_b, 0.8, 800, false).unwrap();

    let mut nodes_at_850 = vec![0usize; n_haps];
    for (h, slot) in nodes_at_850.iter_mut().enumerate() {
        let mut node = 0usize;
        for lvl in 0..seq_markers {
            if lvl == 850 {
                *slot = node;
            }
            let al = panel_b.allele(lvl, h) as usize;
            let e = dag_b
                .out_edge_by_symbol(lvl, node, al)
                .expect("sequential haplotype path broken across 750-marker shared block");
            node = dag_b.child_node(lvl, e);
        }
    }
    assert_ne!(
        nodes_at_850[0], nodes_at_850[14],
        "sequential uncapped lookahead merged majority and minority across 750-marker block"
    );
    let min_eb = dag_b
        .out_edge_by_symbol(850, nodes_at_850[14], 1)
        .unwrap();
    assert!(
        dag_b.cond_edge_prob(850, min_eb) > 0.99,
        "sequential minority conditional edge probability collapsed: {}",
        dag_b.cond_edge_prob(850, min_eb)
    );
}

#[test]
fn single_baum_beam_preserves_low_prior_bottleneck_path() {
    let n_markers = 10;
    let markers = make_markers(n_markers, None);
    let n_samples = 50; // 100 haps: 98 majority (0), 2 rare (1)
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("B{i}")).collect()).unwrap(),
    );

    // Sample 0 carries the rare haplotype (allele 1 at markers 0..5, allele 0 at 5..10);
    // samples 1..50 are all-0, so at marker 0 the diploid rare prior is (0.02)^2 = 4e-4.
    let mut hap_pairs = Vec::with_capacity(n_samples);
    for s in 0..n_samples {
        let mut a1 = vec![0u8; n_markers];
        let mut a2 = vec![0u8; n_markers];
        if s == 0 {
            a1[..5].fill(1);
            a2[..5].fill(1);
        }
        hap_pairs.push(HapPair::new(s, a1, a2));
    }

    let weights = vec![1.0f32; 2 * n_samples];
    let dag = MergeableDag::from_hap_pairs(
        markers.clone(),
        &hap_pairs,
        None,
        &weights,
        0.8,
        10,
        false,
    )
    .unwrap();

    // At marker 0: PL=[0, 20, 40] gives gl(1,1)=1e-4, so forward mass of (rare, rare)
    // is ~4e-8 relative to (maj, maj) — pruned by 1e-6, preserved by 1e-12.
    // At markers 1..5: decisive PL=[255, 255, 0] confirms homozygous rare (1/1).
    let mut builder = GlMatrix::builder(markers.clone(), samples);
    for m in 0..n_markers {
        let mut pls = vec![0u8; n_samples * 3];
        for s in 0..n_samples {
            let (p0, p1, p2) = if s == 0 {
                if m == 0 {
                    (0, 20, 40)
                } else if m < 5 {
                    (255, 255, 0)
                } else {
                    (0, 40, 80)
                }
            } else {
                (0, 40, 80)
            };
            pls[s * 3] = p0;
            pls[s * 3 + 1] = p1;
            pls[s * 3 + 2] = p2;
        }
        builder.push_marker_pls(&pls).unwrap();
    }
    let gl_mat = builder.build().unwrap();
    let gl_view = GlView::new(&gl_mat);

    let mut sb = SingleBaum::new(&dag, &gl_view, 42, 4);
    let mut gp = vec![0.0f64; markers.total_genotypes() as usize];
    let _ = sb.random_sample(0, Some(&mut gp));

    for m in 0..5 {
        let p_hom_alt = gp[m * 3 + 2];
        assert!(
            p_hom_alt > 0.99,
            "marker {m} lost rare bottleneck state: GP(1/1)={p_hom_alt}"
        );
    }
}

#[test]
fn restricted_dag_supplements_sparse_ibs_edges_to_top_six_by_prob() {
    let n_markers = 10;
    let markers = make_markers(n_markers, None);
    // 10 distinct founder haplotypes with unequal counts:
    // founder 0..9 appear [1, 2, 3, 4, 5, 6, 7, 8, 9, 11] times = 56 haps (28 samples).
    // Markers 0..4 encode founder index in binary and repeat across 4..10 so all 10
    // founders stay distinct with strictly ordered edge probabilities at level 4..9.
    let counts = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 11];
    let mut hap_seqs = Vec::new();
    for (f, &cnt) in counts.iter().enumerate() {
        let mut seq = vec![0u8; n_markers];
        for (m, dst) in seq.iter_mut().enumerate() {
            *dst = ((f >> (m % 4)) & 1) as u8;
        }
        for _ in 0..cnt {
            hap_seqs.push(seq.clone());
        }
    }
    let n_samples = hap_seqs.len() / 2;
    let hap_pairs: Vec<HapPair> = (0..n_samples)
        .map(|s| HapPair::new(s, hap_seqs[2 * s].clone(), hap_seqs[2 * s + 1].clone()))
        .collect();
    let weights = vec![1.0f32; 2 * n_samples];
    let dag = MergeableDag::from_hap_pairs(
        markers.clone(),
        &hap_pairs,
        None,
        &weights,
        0.01,
        10,
        false,
    )
    .unwrap();

    // Find a marker with >= 8 edges and distinct edge probabilities where hap 0's edge
    // is NOT among the top 6 by probability.
    let rdag = RestrictedDag::new(dag.clone(), &hap_pairs, None, false, 0.005, 0.01);
    let target_m = (0..n_markers)
        .find(|&m| dag.n_edges_at(m) >= 8)
        .expect("expected a marker with >= 8 DAG edges");

    // Trace hap 0 (founder 0, count = 1) at target_m.
    let mut node = 0usize;
    let mut rare_edge = 0u32;
    for lvl in 0..=target_m {
        let e = dag
            .out_edge_by_symbol(lvl, node, hap_pairs[0].allele1(lvl) as usize)
            .unwrap();
        if lvl == target_m {
            rare_edge = e as u32;
        }
        node = dag.child_node(lvl, e);
    }

    let mut perm = rdag.single_states(0);
    let pairs = perm.set_marker(&rdag, target_m);
    let mut unique_edges: Vec<u32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    unique_edges.sort_unstable();
    unique_edges.dedup();

    // Compute expected top-5 highest edge_prob edges (excluding rare_edge if absent).
    let mut by_prob: Vec<(f32, u32)> = (0..dag.n_edges_at(target_m))
        .map(|e| (dag.edge_prob(target_m, e), e as u32))
        .collect();
    by_prob.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    assert!(unique_edges.contains(&rare_edge));
    assert!(
        unique_edges.len() >= 6,
        "sparse IBS edges should be supplemented to at least 6, got {:?}",
        unique_edges
    );
    for &(_, top_e) in by_prob.iter().take(5) {
        assert!(
            unique_edges.contains(&top_e),
            "expected top edge {top_e} in supplemented set {:?} (by_prob={:?})",
            unique_edges,
            by_prob
        );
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

#[test]
fn dag_balanced_multi_chunk_frontier_cascade_and_thread_invariance() {
    let n_markers = 5_200;
    let markers = make_markers(n_markers, Some(17));
    let n_samples = 260; // 520 haps -> balanced 10-chunk cohort regime
    let n_haps = 2 * n_samples;
    let samples = Arc::new(
        SampleTable::all_diploid((0..n_samples).map(|i| format!("C{i}")).collect()).unwrap(),
    );

    let mut rng = fastrand::Rng::with_seed(424242);
    let n_founders = 12;
    let mut founders = vec![vec![0u8; n_markers]; n_founders];
    for f in &mut founders {
        for (m, dst) in f.iter_mut().enumerate() {
            *dst = rng.usize(0..markers.n_alleles(m) as usize) as u8;
        }
    }
    // Insert long shared founder blocks crossing multiple 520-marker chunk boundaries
    // (boundaries at 520, 1040, 1560, 2080, 2600, 3120, 3640, 4160, 4680) to trigger
    // both (dp, sym) slot conflicts and multi-round frontier cascades.
    let records: Vec<RefRecord> = (0..n_markers)
        .map(|m| {
            let mut row = vec![0u8; n_haps];
            let in_shared_span = (350..1_350).contains(&m) || (2_400..3_450).contains(&m);
            for (h, dst) in row.iter_mut().enumerate() {
                if in_shared_span && h < 420 {
                    *dst = (m % markers.n_alleles(m) as usize) as u8;
                } else {
                    let switch_blk = (m / 113 + h / 19) % n_founders;
                    *dst = founders[(h + switch_blk) % n_founders][m];
                }
            }
            RefRecord::dense_from_alleles(markers.n_alleles(m), &row)
        })
        .collect();
    let panel = RefPanel::new(markers, samples, records).unwrap();

    for reversed in [false, true] {
        let build_on_threads = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| MergeableDag::from_ref_panel(&panel, 0.8, 500, reversed).unwrap())
        };

        let dag1 = build_on_threads(1);
        assert_eq!(dag1.n_levels(), n_markers);
        assert_eq!(dag1.n_parent_nodes(0), 1);

        for lvl in 0..n_markers {
            if lvl + 1 < n_markers {
                assert_eq!(dag1.n_child_nodes(lvl), dag1.n_parent_nodes(lvl + 1));
            }
            for p in 0..dag1.n_parent_nodes(lvl) {
                let mut prob_sum = 0.0f32;
                for oe in 0..dag1.n_out_edges(lvl, p) {
                    let e = dag1.out_edge(lvl, p, oe);
                    prob_sum += dag1.cond_edge_prob(lvl, e);
                }
                assert!(
                    (prob_sum - 1.0).abs() < 1e-4,
                    "reversed={reversed} lvl={lvl} p={p} prob_sum={prob_sum}"
                );
            }
        }
        for h in 0..n_haps {
            let mut node = 0usize;
            for lvl in 0..n_markers {
                let pm = if reversed { n_markers - 1 - lvl } else { lvl };
                let al = panel.allele(pm, h) as usize;
                let e = dag1
                    .out_edge_by_symbol(lvl, node, al)
                    .expect("haplotype path broken across balanced stitched boundary");
                node = dag1.child_node(lvl, e);
            }
        }

        for threads in [2usize, 4, 10] {
            let dagn = build_on_threads(threads);
            assert_eq!(dag1.pos_array(), dagn.pos_array());
            for lvl in 0..n_markers {
                assert_eq!(dag1.n_parent_nodes(lvl), dagn.n_parent_nodes(lvl));
                assert_eq!(dag1.n_child_nodes(lvl), dagn.n_child_nodes(lvl));
                for p in 0..dag1.n_parent_nodes(lvl) {
                    let oe1 = dag1.n_out_edges(lvl, p);
                    assert_eq!(oe1, dagn.n_out_edges(lvl, p));
                    for k in 0..oe1 {
                        let e1 = dag1.out_edge(lvl, p, k);
                        let en = dagn.out_edge(lvl, p, k);
                        assert_eq!(dag1.symbol(lvl, e1), dagn.symbol(lvl, en));
                        assert_eq!(dag1.child_node(lvl, e1), dagn.child_node(lvl, en));
                        assert_eq!(
                            dag1.cond_edge_prob(lvl, e1).to_bits(),
                            dagn.cond_edge_prob(lvl, en).to_bits()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn gl_call_unphased_window_thread_invariance_and_haploid_safety() {
    use beaglers::core::{ChromIds, HaploidRegions};
    use std::io::Cursor;

    let mut chrom_ids = ChromIds::new();
    let cx = chrom_ids.get_or_insert("chrX").unwrap();
    let n_markers = 48usize;
    let n_samples = 12usize;
    let mut mt = MarkerTable::new();
    for m in 0..n_markers {
        let pos = ((m + 1) * 1000) as u32;
        if m % 9 == 1 {
            mt.push(cx, pos, -1, &format!("x{m}"), "A", &["G", "T"], None)
                .unwrap();
        } else {
            mt.push(cx, pos, -1, &format!("x{m}"), "A", &["G"], None)
                .unwrap();
        }
    }
    let markers = Arc::new(mt);
    let ids: Vec<String> = (0..n_samples).map(|i| format!("S{i}")).collect();
    let mut samples = SampleTable::all_diploid(ids).unwrap();
    let mut sex_tsv = String::from("IID\tSEX\n");
    for s in 0..n_samples {
        let sex = if s < 6 { 2 } else { 1 };
        sex_tsv.push_str(&format!("S{s}\t{sex}\n"));
    }
    samples
        .apply_sex_map_reader(Cursor::new(sex_tsv), "test_sex")
        .unwrap();
    let samples = Arc::new(samples);

    let mut gl_builder = GlMatrix::builder(markers.clone(), samples.clone());
    let mut rng = fastrand::Rng::with_seed(91827);
    for m in 0..n_markers {
        let n_gt = markers.n_genotypes(m) as usize;
        let mut pls = vec![0u8; n_samples * n_gt];
        for s in 0..n_samples {
            let best = rng.usize(0..n_gt);
            for g in 0..n_gt {
                pls[s * n_gt + g] = if g == best { 0 } else { 12 };
            }
        }
        gl_builder.push_marker_pls(&pls).unwrap();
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
    let (haploid_raw, _) = HaploidRegions::from_specs_with_files(&["chrX".to_owned()]).unwrap();
    let haploid_regions = haploid_raw.resolve_with_chrom_ids(&chrom_ids);
    let ped = Pedigree::unrelated(n_samples);

    for (gl_burnin_its, gl_phase_its, gl_niterations) in [(2, 3, 2), (2, 2, 0), (0, 0, 0)] {
        let cfg = Config {
            nsamples: 4,
            gl_burnin_its,
            gl_phase_its,
            gl_niterations,
            seed: 55123,
            haploid_regions: haploid_regions.clone(),
            ..Config::default()
        };
        let run_on = |threads: usize| -> Vec<f32> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let mut ctx = GlPipelineContext::default();
                let gv = gl_call_unphased_window_with_ctx(&cfg, &ped, &window, &mut ctx).unwrap();
                let mut out = Vec::new();
                for m in 0..n_markers {
                    let n_al = markers.n_alleles(m) as usize;
                    for s in 0..n_samples {
                        let raw = gv.raw_probs(m, s);
                        let sum: f32 = raw.iter().sum();
                        assert!(sum > 0.0 && sum.is_finite());
                        if samples.is_hemizygous(s) {
                            for a2 in 0..n_al {
                                for a1 in 0..a2 {
                                    let gi = beaglers::core::genotype_index(a1, a2);
                                    assert_eq!(
                                        raw[gi], 0.0,
                                        "hemi sample {s} marker {m} got het posterior"
                                    );
                                }
                            }
                        }
                        out.extend_from_slice(raw);
                    }
                }
                out
            })
        };
        let p1 = run_on(1);
        let p4 = run_on(4);
        assert_eq!(
            p1.len(),
            p4.len(),
            "length mismatch for ({gl_burnin_its},{gl_phase_its},{gl_niterations})"
        );
        for (i, (&a, &b)) in p1.iter().zip(p4.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "posterior mismatch at {i} for ({gl_burnin_its},{gl_phase_its},{gl_niterations}): {a} vs {b}"
            );
        }
    }
}
