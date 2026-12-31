//! Human-readable 5-section report: dataset alignment, accuracy & concordance,
//! 8-tier genotype difference categorisation, difference attribution & diagnostic summary,
//! and optional truth accuracy & DR2 calibration.

use crate::genotype::{FIELDS, Tier};
use crate::input::Header;
use crate::parity::{INFO_KEYS, MarkerCategory, ParityRun};
use crate::stats::{Agreement, CLASSES, MAF_LABELS, NBINS};
use crate::truth::{CAL_LABELS, TruthRun};

fn pct(x: Option<f64>) -> String {
    x.map_or_else(|| "n/a".to_owned(), |v| format!("{:.3}%", 100.0 * v))
}

fn num(x: Option<f64>, decimals: usize) -> String {
    match x {
        None => "n/a".to_owned(),
        Some(v) if v.is_infinite() => "inf".to_owned(),
        Some(v) => format!("{v:.decimals$}"),
    }
}

fn producer(h: &Header) -> &'static str {
    let s = h.source.to_ascii_lowercase();
    if s.contains("beaglers") {
        "beaglers"
    } else if s.contains("27jan18") || s.contains("version 4") {
        "Java Beagle 4.1"
    } else if s.contains("beagle") {
        "Java Beagle 5.x"
    } else {
        "unknown producer"
    }
}

fn strata_rows(r: &ParityRun) -> Vec<(String, Agreement)> {
    let p = &r.parity;
    let mut rows = vec![("all".to_owned(), p.agreement(None, None))];
    for (c, name) in CLASSES.iter().enumerate() {
        rows.push(((*name).to_owned(), p.agreement(Some(c), None)));
    }
    if p.multiallelic_markers > 0 {
        rows.push(("multiallelic".to_owned(), p.multiallelic.clone()));
    }
    for (b, label) in MAF_LABELS.iter().enumerate() {
        rows.push((format!("maf {label}"), p.agreement(None, Some(b))));
    }
    rows.retain(|(_, a)| a.total() > 0);
    rows
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub fn print_parity(r: &ParityRun) {
    let s = &r.joined.stats;
    let p = &r.parity;
    let all = p.agreement(None, None);
    let rows = strata_rows(r);
    let fields: String = (0..FIELDS.len())
        .filter(|&f| all.has_field(f))
        .map(|f| format!(", {}", FIELDS[f]))
        .collect();
    let mgt_s = if r.seconds > 0.0 {
        (all.total() as f64 / 1e6) / r.seconds
    } else {
        0.0
    };
    let imp_mismatch = p.categories[MarkerCategory::ImpFlagMismatch as usize];

    println!("=== 1. Dataset & Alignment Summary ===");
    println!(
        "  ref : {} [{}]",
        r.ref_path.display(),
        producer(&r.joined.header_ref)
    );
    println!(
        "  test: {} [{}]",
        r.test_path.display(),
        producer(&r.joined.header_test)
    );
    println!(
        "  shared samples : {} (ref {}, test {})",
        s.shared_samples, s.samples_ref, s.samples_test
    );
    println!(
        "  matched sites  : {} (multiallelic {}, IMP-status mismatch {})",
        s.matched, p.multiallelic_markers, imp_mismatch
    );
    println!(
        "  unmatched sites: only in ref {} ({} IMP), only in test {} ({} IMP), allele mismatch {}",
        s.only_ref, s.only_ref_imputed, s.only_test, s.only_test_imputed, s.allele_mismatch
    );
    if s.only_test > 0 && s.only_test == s.only_test_imputed {
        println!("  note           : all test-only sites are IMP (e.g. Beagle 4.1 gl= does not impute ref-only sites)");
    }
    println!(
        "  fields compared: GT{fields}  (quantum DS/GP/AP = {}, AF = {})",
        p.cfg.tol.quantum, p.cfg.tol.af_quantum
    );
    println!(
        "  throughput     : {:.2}s ({:.1} M genotypes/s, {} genotypes)",
        r.seconds,
        mgt_s,
        all.total()
    );

    println!("\n=== 2. Accuracy & Concordance Summary ===");
    println!(
        "  {:<18}{:>11}{:>10}{:>10}{:>10}{:>10}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}",
        "stratum",
        "called",
        "GTconc",
        "nonRef",
        "floatEq",
        "bias",
        "MAE",
        "RMSE",
        "r2",
        "slope",
        "|dDS|",
        "|dGP|",
        "|dAP|"
    );
    for (name, a) in &rows {
        let d = &a.dose;
        println!(
            "  {name:<18}{:>11}{:>10}{:>10}{:>10}{:>10}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}{:>8}",
            a.compared(),
            pct(a.gt_concordance()),
            pct(a.nonref_concordance()),
            pct(a.float_equivalent()),
            num(d.bias(), 5),
            num(d.mae(), 4),
            num(d.rmse(), 4),
            num(d.r2(), 4),
            num(d.slope(), 4),
            num(a.field_mean_abs(0), 4),
            num(a.field_mean_abs(1), 4),
            num(a.field_mean_abs(2), 4),
        );
    }

    let c2 = &all.confusion_2al;
    let c2_sum: u64 = c2.iter().flatten().sum();
    if c2_sum > 0 {
        println!("\n  Biallelic GT confusion (rows = ref, cols = test)");
        println!(
            "  {:<10}{:>12}{:>12}{:>12}{:>12}",
            "ref\\test", "0/0", "0/1", "1/1", "./."
        );
        for (i, lab) in ["0/0", "0/1", "1/1", "./."].iter().enumerate() {
            println!(
                "  {lab:<10}{:>12}{:>12}{:>12}{:>12}",
                c2[i][0], c2[i][1], c2[i][2], c2[i][3]
            );
        }
    }

    println!();
    for (k, key) in INFO_KEYS.iter().enumerate() {
        let (m, within) = p.info_all(k);
        if m.n > 0 {
            let mc = p.info_common_all(k);
            let q = if k == 2 { p.cfg.tol.af_quantum } else { p.cfg.tol.quantum };
            let common = if mc.n > 0 {
                format!(" | MAF>=0.01 r={} r2={} MAE={} (n={})", num(mc.pearson_r(), 4), num(mc.r2(), 4), num(mc.mae(), 4), mc.n)
            } else {
                String::new()
            };
            println!(
                "  INFO/{key:<4}: r {}  r2 {}  MAE {}  bias {}  within {q}: {within}/{}{common}",
                num(m.pearson_r(), 4),
                num(m.r2(), 4),
                num(m.mae(), 4),
                num(m.bias(), 5),
                m.n
            );
        }
    }
    let hets: u64 = p.het_pairs.iter().sum();
    if hets > 0 {
        println!(
            "  Phase    : het orientation differs {}/{hets} ({}); switch rate {} ({}/{}); Exact phase flips {}/{}",
            p.flips.iter().sum::<u64>(),
            pct(Some(p.flips.iter().sum::<u64>() as f64 / hets as f64)),
            pct(p.phase.rate()),
            p.phase.switches,
            p.phase.opportunities,
            all.exact_phase_flip,
            all.exact_same_phase + all.exact_phase_flip
        );
    } else {
        println!("  Phase    : not compared (at least one file is unphased)");
    }

    println!("\n=== 3. Genotype Difference Categorisation ===");
    let tot = all.total();
    let diff_tot = tot.saturating_sub(all.tiers[Tier::Exact as usize]);
    println!(
        "  {:<20}{:>14}{:>11}{:>12}  meaning",
        "tier", "count", "% of all", "% of diff"
    );
    for t in Tier::ALL {
        let cnt = all.tiers[t as usize];
        let p_all = (tot > 0).then_some(cnt as f64 / tot as f64);
        let p_diff = (t != Tier::Exact && diff_tot > 0).then_some(cnt as f64 / diff_tot as f64);
        println!(
            "  {:<20}{:>14}{:>11}{:>12}  {}",
            t.name(),
            cnt,
            pct(p_all),
            if t == Tier::Exact { "         -".to_owned() } else { pct(p_diff) },
            t.description()
        );
    }
    if all.tiers[Tier::ConfidentFlip as usize] > 0 {
        println!(
            "  confident_flip breakdown: het<->hom (shares 1 allele) = {}, opposite-hom (0/0<->1/1) = {}",
            all.confident_het_hom, all.confident_opp_hom
        );
    }
    if all.both_missing > 0 {
        println!("  (excluded from called denominators: {} both-missing ./. pairs)", all.both_missing);
    }

    print_attribution(r);
}

fn print_attribution(r: &ParityRun) {
    let p = &r.parity;
    let matched = r.joined.stats.matched;
    let diff_markers = matched.saturating_sub(p.categories[MarkerCategory::Exact as usize]);

    println!("\n=== 4. Difference Attribution & Diagnostic Summary ===");
    println!(
        "  Marker attribution ({matched} matched, {diff_markers} non-exact)"
    );
    println!(
        "  {:<24}{:>10}{:>11}{:>13}  interpretation",
        "category", "markers", "% matched", "% non-exact"
    );
    for cat in MarkerCategory::ALL {
        let cnt = p.categories[cat as usize];
        let pm = (matched > 0).then_some(cnt as f64 / matched as f64);
        let pd = (cat != MarkerCategory::Exact && diff_markers > 0).then_some(cnt as f64 / diff_markers as f64);
        println!(
            "  {:<24}{:>10}{:>11}{:>13}  {}",
            cat.name(),
            cnt,
            pct(pm),
            if cat == MarkerCategory::Exact { "         -".to_owned() } else { pct(pd) },
            cat.interpretation()
        );
    }

    println!(
        "\n  Global signed dosage bias: {} (z = {}, over {} markers)",
        num(Some(p.marker_bias.mean), 5),
        num(p.marker_bias.z(), 2),
        p.marker_bias.n
    );

    let ia = &p.info_audit;
    println!(
        "  INFO precision & estimator audit: DR2 diffs > quantum: {} (f32 AP-proven {}, high-ULP regime {}, estimator regime {}); AF diffs > af_quantum: {}",
        ia.dr2_diff_markers, ia.f32_ap_proven, ia.f32_high_ulp, ia.estimator_regime, ia.af_diff_markers
    );
    for (label, fa) in [("ref ", &p.format_audit[0]), ("test", &p.format_audit[1])] {
        println!(
            "  FORMAT self-consistency ({label}): GT!=argmax {}/{}, GP_sum!=1 {}/{}, DS!=AP1+AP2 {}/{}, DS!=GP_dose {}/{}",
            fa.gt_not_argmax,
            fa.gt_argmax_n,
            fa.gp_sum_err,
            fa.gp_sum_n,
            fa.ds_vs_ap_err,
            fa.ds_vs_ap_n,
            fa.ds_vs_gp_err,
            fa.ds_vs_gp_n
        );
    }

    let n_div = p.divergent_markers();
    println!(
        "  Spatial clustering (systematic_dosage_bias + confident_discordance = {n_div} markers): \
         isolated {}, in clusters>=2 {} ({} clusters), in clusters>=5 {}",
        p.isolated_divergent, p.clustered_markers_ge2, p.cluster_count_ge2, p.clustered_markers_ge5
    );
    if !p.top_clusters.is_empty() {
        println!("  Top divergent haplotype segments:");
        for c in p.top_clusters.iter() {
            println!(
                "    {}:{}-{}  divergent {}/{} markers ({} kb)  maxMAE {:.4}  mean|bias| {:.4}",
                c.chrom,
                c.start_pos,
                c.end_pos,
                c.n_divergent,
                c.span_markers,
                (c.end_pos - c.start_pos) / 1000,
                c.max_mae,
                c.sum_abs_bias / c.n_divergent as f64
            );
        }
    }

    if !p.samples.is_empty() {
        let mut disc_rates: Vec<f64> = p.samples.iter().map(|s| s.discordance_rate()).collect();
        let mut maes: Vec<f64> = p.samples.iter().map(|s| s.mae()).collect();
        disc_rates.sort_by(f64::total_cmp);
        maes.sort_by(f64::total_cmp);
        let tot_flips: u64 = p.samples.iter().map(|s| u64::from(s.confident_flip)).sum();
        let mut by_flips: Vec<usize> = (0..p.samples.len()).collect();
        by_flips.sort_by(|&a, &b| {
            p.samples[b]
                .confident_flip
                .cmp(&p.samples[a].confident_flip)
                .then_with(|| p.samples[b].mae().total_cmp(&p.samples[a].mae()))
        });
        let top_n = |pct_num: usize| ((p.samples.len() * pct_num).div_ceil(100)).clamp(1, p.samples.len());
        let share = |k: usize| -> f64 {
            if tot_flips == 0 {
                0.0
            } else {
                by_flips[..k]
                    .iter()
                    .map(|&i| f64::from(p.samples[i].confident_flip))
                    .sum::<f64>()
                    / tot_flips as f64
            }
        };
        println!(
            "  Sample distribution ({} samples): GT_disc p50/p95/p99/max = {:.4}/{:.4}/{:.4}/{:.4}; \
             MAE p50/p95/p99/max = {:.4}/{:.4}/{:.4}/{:.4}",
            p.samples.len(),
            quantile(&disc_rates, 0.50),
            quantile(&disc_rates, 0.95),
            quantile(&disc_rates, 0.99),
            *disc_rates.last().unwrap_or(&0.0),
            quantile(&maes, 0.50),
            quantile(&maes, 0.95),
            quantile(&maes, 0.99),
            *maes.last().unwrap_or(&0.0),
        );
        if tot_flips > 0 {
            println!(
                "  Confident flips in worst 1% / 5% of samples: {:.1}% / {:.1}%",
                100.0 * share(top_n(1)),
                100.0 * share(top_n(5))
            );
        }
        if p.cfg.top > 0 && (tot_flips > 0 || *maes.last().unwrap_or(&0.0) > p.cfg.tol.quantum) {
            println!("  Top outlier samples:");
            for &idx in by_flips.iter().take(p.cfg.top.min(5)) {
                let sa = &p.samples[idx];
                println!(
                    "    {:<16} compared={} disc={} conf_flips={} bias={:+.4} MAE={:.4} switches={}",
                    p.sample_names[idx],
                    sa.compared,
                    sa.discordant_gt,
                    sa.confident_flip,
                    sa.bias(),
                    sa.mae(),
                    sa.switches
                );
            }
        }
    }

    if !p.top_flagged.is_empty() {
        println!("\n  Top divergent / rare markers:");
        println!(
            "  {:<28}{:>10}{:>7}{:>7}{:>9}{:>7}{:>8}{:>8}{:>12}  category",
            "marker", "class", "MAF", "n", "meanD", "t", "MAE", "disc", "DR2 r/t"
        );
        for m in p.top_flagged.iter() {
            let dr2 = m.info[0].map_or_else(|| "n/a".to_owned(), |(x, y)| format!("{x:.2}/{y:.2}"));
            println!(
                "  {:<28}{:>10}{:>7.3}{:>7}{:>+9.4}{:>7.1}{:>8.4}{:>7.2}%{dr2:>12}  {}",
                m.label(),
                CLASSES[m.class],
                m.maf,
                m.n,
                m.mean_d,
                m.t,
                m.mae,
                100.0 * m.disc_rate,
                m.category.name()
            );
        }
    }
    if !p.top_dr2.is_empty() {
        println!("\n  INFO/DR2 outliers (|dDR2| >= 0.2): {} markers", p.dr2_outliers());
        for m in p.top_dr2.iter() {
            let (x, y) = m.info[0].unwrap_or_default();
            println!(
                "  {:<28}{:>10}  MAF {:>6.3}  DR2 {x:.2} -> {y:.2}  meanD {:+.4}  ({})",
                m.label(),
                CLASSES[m.class],
                m.maf,
                m.mean_d,
                m.category.name()
            );
        }
    }
    if !p.examples.is_empty() {
        println!("\n  Example differing genotype cells:");
        for e in p.examples.iter() {
            println!(
                "  {} {:<14} {:<16} ref={:<24} test={}",
                e.marker,
                e.sample,
                e.tier.name(),
                e.ref_cell,
                e.test_cell
            );
        }
    }
}

pub fn print_truth(runs: &[TruthRun]) {
    println!("\n=== 5. Ground-Truth Accuracy & DR2 Calibration ===");
    println!(
        "  {:<13}{:<18}{:>11}{:>10}{:>11}{:>9}{:>9}",
        "run", "stratum", "genotypes", "GTconc", "nonRefConc", "DS r2", "SER"
    );
    for run in runs {
        let mut rows = vec![("all".to_owned(), run.grid.sum(None, None))];
        for (c, name) in CLASSES.iter().enumerate() {
            rows.push(((*name).to_owned(), run.grid.sum(Some(c), None)));
        }
        for (b, label) in MAF_LABELS.iter().enumerate().take(NBINS - 1) {
            rows.push((format!("maf {label}"), run.grid.sum(None, Some(b))));
        }
        rows.retain(|(_, a)| a.n > 0);
        for (i, (name, a)) in rows.iter().enumerate() {
            println!(
                "  {:<13}{name:<18}{:>11}{:>10}{:>11}{:>9}{:>9}",
                if i == 0 { run.role.label() } else { "" },
                a.n,
                pct(a.concordance()),
                pct(a.nonref_concordance()),
                num(a.dose.r2(), 4),
                if i == 0 { pct(run.phase.rate()) } else { String::new() }
            );
        }
    }
    let has_cal = runs.iter().any(|r| r.calibration.iter().any(|b| b.markers > 0));
    if has_cal {
        println!("\n  INFO/DR2 calibration vs empirical truth R2:");
        println!(
            "  {:<13}{:<12}{:>9}{:>10}{:>13}{:>12}",
            "run", "DR2 bin", "markers", "mean_DR2", "mean_empR2", "agg_empR2"
        );
        for run in runs {
            for (i, cb) in run.calibration.iter().enumerate() {
                if cb.markers == 0 {
                    continue;
                }
                println!(
                    "  {:<13}{:<12}{:>9}{:>10}{:>13}{:>12}",
                    run.role.label(),
                    CAL_LABELS[i],
                    cb.markers,
                    num(cb.mean_dr2(), 4),
                    num(cb.mean_marker_r2(), 4),
                    num(cb.dose.r2(), 4),
                );
            }
        }
    }
}
