//! Machine-readable JSON report (`--json`).

use std::fmt::Write;

use crate::genotype::{FIELDS, Tier};
use crate::parity::{Config, FormatAudit, INFO_KEYS, MarkerCategory, ParityRun};
use crate::stats::{Accuracy, Agreement, CLASSES, MAF_LABELS};
use crate::truth::{CAL_LABELS, TruthRun};

enum Json {
    Null,
    Bool(bool),
    UInt(u64),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl From<bool> for Json {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<u32> for Json {
    fn from(v: u32) -> Self {
        Self::UInt(u64::from(v))
    }
}
impl From<u64> for Json {
    fn from(v: u64) -> Self {
        Self::UInt(v)
    }
}
impl From<usize> for Json {
    fn from(v: usize) -> Self {
        Self::UInt(v as u64)
    }
}
impl From<f32> for Json {
    fn from(v: f32) -> Self {
        f64::from(v).into()
    }
}
impl From<f64> for Json {
    fn from(v: f64) -> Self {
        if v.is_finite() { Self::Float(v) } else { Self::Null }
    }
}
impl From<&str> for Json {
    fn from(v: &str) -> Self {
        Self::Str(v.to_owned())
    }
}
impl From<String> for Json {
    fn from(v: String) -> Self {
        Self::Str(v)
    }
}
impl From<&String> for Json {
    fn from(v: &String) -> Self {
        Self::Str(v.clone())
    }
}
impl From<&std::path::PathBuf> for Json {
    fn from(v: &std::path::PathBuf) -> Self {
        Self::Str(v.to_string_lossy().into_owned())
    }
}
impl From<Vec<Json>> for Json {
    fn from(v: Vec<Json>) -> Self {
        Self::Arr(v)
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Self {
        match v {
            Some(x) => x.into(),
            None => Self::Null,
        }
    }
}

fn kv<K: Into<String>, V: Into<Json>>(k: K, v: V) -> (String, Json) {
    (k.into(), v.into())
}

fn push_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn write_pretty(out: &mut String, val: &Json, depth: usize) {
    match val {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::UInt(n) => {
            let _ = write!(out, "{n}");
        }
        Json::Float(x) => {
            let _ = write!(out, "{x}");
        }
        Json::Str(s) => push_escaped(out, s),
        Json::Arr(items) if items.is_empty() => out.push_str("[]"),
        Json::Arr(items) => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                write_indent(out, depth + 1);
                write_pretty(out, item, depth + 1);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            write_indent(out, depth);
            out.push(']');
        }
        Json::Obj(entries) if entries.is_empty() => out.push_str("{}"),
        Json::Obj(entries) => {
            out.push_str("{\n");
            for (i, (k, v)) in entries.iter().enumerate() {
                write_indent(out, depth + 1);
                push_escaped(out, k);
                out.push_str(": ");
                write_pretty(out, v, depth + 1);
                if i + 1 < entries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            write_indent(out, depth);
            out.push('}');
        }
    }
}

fn agreement(a: &Agreement) -> Json {
    let d = &a.dose;
    Json::Obj(vec![
        kv("genotypes", a.total()),
        kv("called", a.compared()),
        kv("both_missing", a.both_missing),
        kv(
            "tiers",
            Json::Obj(
                Tier::ALL
                    .iter()
                    .map(|&t| kv(t.name(), a.tiers[t as usize]))
                    .collect(),
            ),
        ),
        kv("gt_concordance", a.gt_concordance()),
        kv("nonref_concordance", a.nonref_concordance()),
        kv("float_equivalent", a.float_equivalent()),
        kv("confident_het_hom", a.confident_het_hom),
        kv("confident_opp_hom", a.confident_opp_hom),
        kv(
            "dosage",
            Json::Obj(vec![
                kv("n", d.n),
                kv("bias", d.bias()),
                kv("mae", d.mae()),
                kv("rmse", d.rmse()),
                kv("max_abs", d.max_abs()),
                kv("r", d.pearson_r()),
                kv("r2", d.r2()),
                kv("slope", d.slope()),
                kv("intercept", d.intercept()),
            ]),
        ),
        kv(
            "field_mean_abs_diff",
            Json::Obj(
                FIELDS
                    .iter()
                    .enumerate()
                    .map(|(f, name)| kv(*name, a.field_mean_abs(f)))
                    .collect(),
            ),
        ),
        kv(
            "field_max_abs_diff",
            Json::Obj(
                FIELDS
                    .iter()
                    .enumerate()
                    .map(|(f, name)| kv(*name, a.field_max_abs(f)))
                    .collect(),
            ),
        ),
    ])
}

fn accuracy(a: &Accuracy) -> Json {
    Json::Obj(vec![
        kv("genotypes", a.n),
        kv("gt_concordance", a.concordance()),
        kv("nonref_concordance", a.nonref_concordance()),
        kv("dosage_r2", a.dose.r2()),
    ])
}

fn format_audit_json(fa: &FormatAudit) -> Json {
    Json::Obj(vec![
        kv(
            "gt_not_argmax",
            Json::Obj(vec![
                kv("errors", fa.gt_not_argmax),
                kv("evaluated", fa.gt_argmax_n),
            ]),
        ),
        kv(
            "gp_sum_err",
            Json::Obj(vec![
                kv("errors", fa.gp_sum_err),
                kv("evaluated", fa.gp_sum_n),
            ]),
        ),
        kv(
            "ds_vs_ap_err",
            Json::Obj(vec![
                kv("errors", fa.ds_vs_ap_err),
                kv("evaluated", fa.ds_vs_ap_n),
            ]),
        ),
        kv(
            "ds_vs_gp_err",
            Json::Obj(vec![
                kv("errors", fa.ds_vs_gp_err),
                kv("evaluated", fa.ds_vs_gp_n),
            ]),
        ),
    ])
}

fn strata<T>(
    sum: impl Fn(Option<usize>, Option<usize>) -> T,
    n: impl Fn(&T) -> u64,
    f: impl Fn(&T) -> Json,
) -> Vec<(String, Json)> {
    let mut out = Vec::new();
    let classes =
        std::iter::once((None, "all")).chain(CLASSES.iter().enumerate().map(|(c, n)| (Some(c), *n)));
    for (class, cname) in classes {
        let bins = std::iter::once((None, String::new()))
            .chain(MAF_LABELS.iter().enumerate().map(|(b, l)| (Some(b), format!(" maf {l}"))));
        for (bin, bname) in bins {
            let v = sum(class, bin);
            if n(&v) > 0 {
                out.push((format!("{cname}{bname}"), f(&v)));
            }
        }
    }
    out
}

fn parity(r: &ParityRun) -> Json {
    let s = &r.joined.stats;
    let p = &r.parity;
    let all = p.agreement(None, None);
    let mut strata_entries = strata(|c, b| p.agreement(c, b), Agreement::total, agreement);
    if p.multiallelic_markers > 0 {
        strata_entries.push(("multiallelic".to_owned(), agreement(&p.multiallelic)));
    }

    let cats = MarkerCategory::ALL
        .iter()
        .map(|&c| kv(c.name(), p.categories[c as usize]))
        .collect();

    let confusion_2al: Vec<Json> = all
        .confusion_2al
        .iter()
        .map(|row| Json::Arr(row.iter().copied().map(Json::from).collect()))
        .collect();

    let info_entries = INFO_KEYS
        .iter()
        .enumerate()
        .map(|(k, key)| {
            let (m, within) = p.info_all(k);
            let mc = p.info_common_all(k);
            kv(
                *key,
                Json::Obj(vec![
                    kv("n", m.n),
                    kv("r", m.pearson_r()),
                    kv("r2", m.r2()),
                    kv("mae", m.mae()),
                    kv("bias", m.bias()),
                    kv("within_quantum", within),
                    kv(
                        "common_maf_ge_0_01",
                        Json::Obj(vec![
                            kv("n", mc.n),
                            kv("r", mc.pearson_r()),
                            kv("r2", mc.r2()),
                            kv("mae", mc.mae()),
                            kv("bias", mc.bias()),
                        ]),
                    ),
                ]),
            )
        })
        .collect();

    let top_clusters: Vec<Json> = p
        .top_clusters
        .iter()
        .map(|c| {
            Json::Obj(vec![
                kv("chrom", &c.chrom),
                kv("start_pos", c.start_pos),
                kv("end_pos", c.end_pos),
                kv("n_divergent", c.n_divergent),
                kv("span_markers", c.span_markers),
                kv("max_mae", c.max_mae),
                kv("mean_abs_bias", c.sum_abs_bias / c.n_divergent as f64),
            ])
        })
        .collect();

    let top_flagged: Vec<Json> = p
        .top_flagged
        .iter()
        .map(|m| {
            Json::Obj(vec![
                kv("marker", m.label()),
                kv("class", CLASSES[m.class]),
                kv("maf", m.maf),
                kv("n", m.n),
                kv("mean_d", m.mean_d),
                kv("t", m.t),
                kv("mae", m.mae),
                kv("disc_rate", m.disc_rate),
                kv("category", m.category.name()),
            ])
        })
        .collect();

    let examples: Vec<Json> = p
        .examples
        .iter()
        .map(|e| {
            Json::Obj(vec![
                kv("marker", &e.marker),
                kv("sample", &e.sample),
                kv("tier", e.tier.name()),
                kv("ref", &e.ref_cell),
                kv("test", &e.test_cell),
            ])
        })
        .collect();

    Json::Obj(vec![
        kv("ref", &r.ref_path),
        kv("test", &r.test_path),
        kv("seconds", r.seconds),
        kv(
            "sites",
            Json::Obj(vec![
                kv("matched", s.matched),
                kv("multiallelic", p.multiallelic_markers),
                kv("only_ref", s.only_ref),
                kv("only_ref_imputed", s.only_ref_imputed),
                kv("only_test", s.only_test),
                kv("only_test_imputed", s.only_test_imputed),
                kv("allele_mismatch", s.allele_mismatch),
                kv("shared_samples", s.shared_samples),
            ]),
        ),
        kv("strata", Json::Obj(strata_entries)),
        kv("confusion_2al", confusion_2al),
        kv("info", Json::Obj(info_entries)),
        kv(
            "marker_bias",
            Json::Obj(vec![
                kv("markers", p.marker_bias.n),
                kv("mean", p.marker_bias.mean),
                kv("z", p.marker_bias.z()),
            ]),
        ),
        kv("marker_categories", Json::Obj(cats)),
        kv(
            "info_audit",
            Json::Obj(vec![
                kv("dr2_diff_gt_quantum", p.info_audit.dr2_diff_markers),
                kv("af_diff_gt_quantum", p.info_audit.af_diff_markers),
                kv("f32_ap_proven", p.info_audit.f32_ap_proven),
                kv("f32_high_ulp", p.info_audit.f32_high_ulp),
                kv("estimator_regime", p.info_audit.estimator_regime),
            ]),
        ),
        kv(
            "format_audit",
            Json::Obj(vec![
                kv("ref", format_audit_json(&p.format_audit[0])),
                kv("test", format_audit_json(&p.format_audit[1])),
            ]),
        ),
        kv(
            "clustering",
            Json::Obj(vec![
                kv("divergent_markers", p.divergent_markers()),
                kv("isolated", p.isolated_divergent),
                kv("clustered_markers_ge2", p.clustered_markers_ge2),
                kv("clustered_markers_ge5", p.clustered_markers_ge5),
                kv("cluster_count_ge2", p.cluster_count_ge2),
                kv("top_clusters", top_clusters),
            ]),
        ),
        kv(
            "phase",
            Json::Obj(vec![
                kv("het_pairs", p.het_pairs.iter().sum::<u64>()),
                kv("orientation_differs", p.flips.iter().sum::<u64>()),
                kv("switches", p.phase.switches),
                kv("opportunities", p.phase.opportunities),
                kv("switch_rate", p.phase.rate()),
                kv("exact_same_phase", all.exact_same_phase),
                kv("exact_phase_flip", all.exact_phase_flip),
            ]),
        ),
        kv("dr2_outliers", p.dr2_outliers()),
        kv("top_flagged", top_flagged),
        kv("examples", examples),
    ])
}

fn truth(t: &TruthRun) -> Json {
    let cal: Vec<Json> = t
        .calibration
        .iter()
        .enumerate()
        .filter(|(_, c)| c.markers > 0)
        .map(|(i, c)| {
            Json::Obj(vec![
                kv("bin", CAL_LABELS[i]),
                kv("markers", c.markers),
                kv("mean_dr2", c.mean_dr2()),
                kv("mean_emp_r2", c.mean_marker_r2()),
                kv("agg_emp_r2", c.dose.r2()),
            ])
        })
        .collect();

    Json::Obj(vec![
        kv("run", t.role.label()),
        kv("markers", t.markers),
        kv("switch_error_rate", t.phase.rate()),
        kv("strata", Json::Obj(strata(|c, b| t.grid.sum(c, b), |a| a.n, accuracy))),
        kv("dr2_calibration", cal),
    ])
}

pub fn document(cfg: &Config, main_run: &ParityRun, truth_runs: &[TruthRun]) -> String {
    let doc = Json::Obj(vec![
        kv(
            "params",
            Json::Obj(vec![
                kv("quantum", cfg.tol.quantum),
                kv("af_quantum", cfg.tol.af_quantum),
                kv("small_tol", cfg.tol.small),
                kv("tie_tol", cfg.tol.tie),
                kv("confident_gp", cfg.tol.confident_gp),
                kv("bias_tol", cfg.flags.bias_tol),
                kv("marker_t", cfg.flags.t),
                kv("disc_tol", cfg.flags.disc_tol),
                kv("min_marker_n", cfg.flags.min_n),
            ]),
        ),
        kv("parity", parity(main_run)),
        kv("truth", truth_runs.iter().map(truth).collect::<Vec<_>>()),
    ]);
    let mut out = String::with_capacity(8192);
    write_pretty(&mut out, &doc, 0);
    out.push('\n');
    out
}
