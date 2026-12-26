//! VCF/BCF header metadata (`##FILTER`, `##INFO`) and record-level `QUAL\tFILTER\tINFO`
//! sanitization and merging for `--keep-info` / `--propagate-info`.

use crate::io::MarkerMeta;

/// VCF `INFO` field value type (`Flag`, `Integer`, `Float`, `Character`, `String`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VcfInfoType {
    Flag,
    Integer,
    Float,
    Character,
    String,
}

impl VcfInfoType {
    /// Returns the canonical VCF header type name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Flag => "Flag",
            Self::Integer => "Integer",
            Self::Float => "Float",
            Self::Character => "Character",
            Self::String => "String",
        }
    }

    /// Parses a VCF header `Type=` string.
    pub fn from_vcf_type_str(s: &str) -> Option<Self> {
        match s {
            "Flag" => Some(Self::Flag),
            "Integer" => Some(Self::Integer),
            "Float" => Some(Self::Float),
            "Character" => Some(Self::Character),
            "String" => Some(Self::String),
            _ => None,
        }
    }
}

/// Escapes `\` and `"` inside VCF header `Description="..."` strings.
fn escape_vcf_desc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}

/// Definition of a single VCF/BCF `##INFO=<...>` header record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VcfInfoDef {
    pub id: String,
    pub number: String,
    pub ty: VcfInfoType,
    pub description: String,
}

impl VcfInfoDef {
    /// Formats this definition as a `##INFO=<...>` header line (with optional BCF `IDX=`).
    #[optimize(size)]
    pub fn format_vcf_line(&self, bcf_idx: Option<i32>) -> String {
        let desc = escape_vcf_desc(&self.description);
        if let Some(idx) = bcf_idx {
            format!(
                "##INFO=<ID={},Number={},Type={},Description=\"{desc}\",IDX={idx}>\n",
                self.id,
                self.number,
                self.ty.as_str()
            )
        } else {
            format!(
                "##INFO=<ID={},Number={},Type={},Description=\"{desc}\">\n",
                self.id,
                self.number,
                self.ty.as_str()
            )
        }
    }
}

/// Definition of a single VCF/BCF `##FILTER=<...>` header record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VcfFilterDef {
    pub id: String,
    pub description: String,
}

impl VcfFilterDef {
    /// Formats this definition as a `##FILTER=<...>` header line (with optional BCF `IDX=`).
    #[optimize(size)]
    pub fn format_vcf_line(&self, bcf_idx: Option<i32>) -> String {
        let desc = escape_vcf_desc(&self.description);
        if let Some(idx) = bcf_idx {
            format!(
                "##FILTER=<ID={},Description=\"{desc}\",IDX={idx}>\n",
                self.id
            )
        } else {
            format!("##FILTER=<ID={},Description=\"{desc}\">\n", self.id)
        }
    }
}

/// Propagated `##FILTER` and `##INFO` header definitions carried from input VCF/BCF files.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VcfHeaderMeta {
    pub filters: Vec<VcfFilterDef>,
    pub infos: Vec<VcfInfoDef>,
}

/// Parses comma-separated `KEY=VALUE` attributes inside `##INFO=<...>` or `##FILTER=<...>`,
/// respecting double-quoted values and `\"` / `\\` escapes.
#[optimize(size)]
fn parse_structured_header_kv(body: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b',' || bytes[i] == b' ') {
            i += 1;
        }
        let key_start = i;
        while i < bytes.len() && bytes[i] != b'=' && bytes[i] != b',' {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            continue;
        }
        let key = body[key_start..i].trim().to_owned();
        i += 1; // skip '='
        let val = if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let mut s = String::new();
            while i < bytes.len() {
                let b = bytes[i];
                if b == b'\\' && i + 1 < bytes.len() {
                    let next = body[i + 1..].chars().next().unwrap_or('"');
                    s.push(next);
                    i += 1 + next.len_utf8();
                } else if b == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = body[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            s
        } else {
            let val_start = i;
            while i < bytes.len() && bytes[i] != b',' {
                i += 1;
            }
            body[val_start..i].trim().to_owned()
        };
        if !key.is_empty() {
            out.push((key, val));
        }
    }
    out
}

/// Returns `true` for upstream cohort-count / distribution tags that become misleading after
/// phasing or imputation onto a new target cohort.
#[inline]
pub fn is_stale_cohort_tag(key: &str) -> bool {
    matches!(
        key,
        "AC" | "AN"
            | "NS"
            | "F_MISSING"
            | "MAF"
            | "AC_Hom"
            | "AC_Het"
            | "AC_Hemi"
            | "HWE"
            | "ExcHet"
            | "IMP"
    )
}

/// Returns `true` for tags that `beaglers` recomputes on the downstream cohort (`AF`, `DR2`),
/// or upstream panel imputation quality (`AR2`), so reference-panel copies are preserved under
/// `Panel_` instead of colliding or misleading.
#[inline]
pub fn is_downstream_computed_tag(key: &str) -> bool {
    matches!(key, "AF" | "DR2" | "AR2")
}

/// Returns `true` for core tags emitted directly by `beaglers` writers (`AF`, `DR2`, `IMP`, `END`).
#[inline]
fn is_core_emitted_tag(key: &str) -> bool {
    matches!(key, "AF" | "DR2" | "IMP" | "END")
}

impl VcfHeaderMeta {
    /// Parses a raw VCF `##` header line, recording `##FILTER` and `##INFO` definitions.
    #[optimize(size)]
    pub fn parse_vcf_header_line(&mut self, line: &[u8]) {
        if let Some(rest) = line.strip_prefix(b"##INFO=<") {
            let body = rest.strip_suffix(b">").unwrap_or(rest);
            let Ok(body_s) = std::str::from_utf8(body) else {
                return;
            };
            let kvs = parse_structured_header_kv(body_s);
            let mut id = None;
            let mut number = None;
            let mut ty = None;
            let mut desc = String::new();
            for (k, v) in kvs {
                match k.as_str() {
                    "ID" => id = Some(v),
                    "Number" => number = Some(v),
                    "Type" => ty = VcfInfoType::from_vcf_type_str(&v),
                    "Description" => desc = v,
                    _ => {}
                }
            }
            if let (Some(id), Some(number), Some(ty)) = (id, number, ty)
                && !id.is_empty()
                && !self.infos.iter().any(|d| d.id == id)
            {
                self.infos.push(VcfInfoDef {
                    id,
                    number,
                    ty,
                    description: desc,
                });
            }
        } else if let Some(rest) = line.strip_prefix(b"##FILTER=<") {
            let body = rest.strip_suffix(b">").unwrap_or(rest);
            let Ok(body_s) = std::str::from_utf8(body) else {
                return;
            };
            let kvs = parse_structured_header_kv(body_s);
            let mut id = None;
            let mut desc = String::new();
            for (k, v) in kvs {
                match k.as_str() {
                    "ID" => id = Some(v),
                    "Description" => desc = v,
                    _ => {}
                }
            }
            if let Some(id) = id
                && !id.is_empty()
                && !self.filters.iter().any(|d| d.id == id)
            {
                self.filters.push(VcfFilterDef {
                    id,
                    description: desc,
                });
            }
        }
    }

    /// Merges reference and target header definitions for `--keep-info` output.
    ///
    /// - Target `##FILTER` (excluding `PASS`) definitions take precedence over reference ones.
    /// - Non-stale target `##INFO` definitions are emitted first, followed by non-stale reference
    ///   definitions not already declared by target.
    /// - When `has_ref` is `true`, registers `Panel_ID` plus `Panel_<TAG>` for reference `AF`,
    ///   `DR2`, `AR2`, and any reference tag (`END` or non-stale) that also exists in target.
    #[optimize(size)]
    pub fn merge_for_output(
        ref_hdr: Option<&Self>,
        targ_hdr: Option<&Self>,
        has_ref: bool,
    ) -> Self {
        let mut filters: Vec<VcfFilterDef> = Vec::new();
        for src in [targ_hdr, ref_hdr].into_iter().flatten() {
            for def in &src.filters {
                if def.id == "PASS" || filters.iter().any(|f| f.id == def.id) {
                    continue;
                }
                filters.push(def.clone());
            }
        }

        let mut infos: Vec<VcfInfoDef> = Vec::new();
        let push_unique = |list: &mut Vec<VcfInfoDef>, def: VcfInfoDef| {
            if !list.iter().any(|d| d.id == def.id) {
                list.push(def);
            }
        };

        if let Some(th) = targ_hdr {
            for def in &th.infos {
                if is_core_emitted_tag(&def.id) || is_stale_cohort_tag(&def.id) {
                    continue;
                }
                if is_downstream_computed_tag(&def.id) {
                    continue;
                }
                push_unique(&mut infos, def.clone());
            }
        }

        if let Some(rh) = ref_hdr {
            for def in &rh.infos {
                if is_core_emitted_tag(&def.id)
                    || is_stale_cohort_tag(&def.id)
                    || is_downstream_computed_tag(&def.id)
                {
                    continue;
                }
                push_unique(&mut infos, def.clone());
            }
        }

        if has_ref {
            push_unique(
                &mut infos,
                VcfInfoDef {
                    id: "Panel_ID".to_owned(),
                    number: "1".to_owned(),
                    ty: VcfInfoType::String,
                    description: "Reference panel variant ID when differing from target ID"
                        .to_owned(),
                },
            );
            if let Some(rh) = ref_hdr {
                for def in &rh.infos {
                    let targ_has = targ_hdr.is_some_and(|th| th.infos.iter().any(|t| t.id == def.id));
                    let needs_panel_pref = is_downstream_computed_tag(&def.id)
                        || (def.id == "END" && targ_has)
                        || (!is_stale_cohort_tag(&def.id) && def.id != "END" && targ_has);
                    if needs_panel_pref {
                        push_unique(
                            &mut infos,
                            VcfInfoDef {
                                id: format!("Panel_{}", def.id),
                                number: def.number.clone(),
                                ty: def.ty,
                                description: format!(
                                    "Reference panel {}: {}",
                                    def.id, def.description
                                ),
                            },
                        );
                    }
                }
            }
        }

        Self { filters, infos }
    }

    /// Looks up a header `##INFO` definition by ID.
    #[inline]
    pub fn info_def(&self, id: &str) -> Option<&VcfInfoDef> {
        self.infos.iter().find(|d| d.id == id)
    }
}

/// Packs `(qual, filter, info)` into `MarkerMeta::meta` (`QUAL\tFILTER\tINFO`).
#[inline]
pub fn format_raw_meta_triple(qual: &str, filter: &str, info: &str) -> String {
    let q = if qual.is_empty() { "." } else { qual };
    let f = if filter.is_empty() { "." } else { filter };
    let i = if info.is_empty() { "." } else { info };
    let mut s = String::with_capacity(q.len() + f.len() + i.len() + 2);
    s.push_str(q);
    s.push('\t');
    s.push_str(f);
    s.push('\t');
    s.push_str(i);
    s
}

/// Splits a packed `QUAL\tFILTER\tINFO` string into `(qual, filter, info)`, defaulting missing
/// segments to `"."`.
#[inline]
pub fn split_raw_meta_triple(raw: &str) -> (&str, &str, &str) {
    let Some((q, rest)) = raw.split_once('\t') else {
        return (".", ".", ".");
    };
    let Some((f, i)) = rest.split_once('\t') else {
        return (
            if q.is_empty() { "." } else { q },
            if rest.is_empty() { "." } else { rest },
            ".",
        );
    };
    (
        if q.is_empty() { "." } else { q },
        if f.is_empty() { "." } else { f },
        if i.is_empty() { "." } else { i },
    )
}

/// Iterates semicolon-delimited `INFO` entries as `(key, Option<value>)`.
pub fn iter_info_entries(info: &str) -> impl Iterator<Item = (&str, Option<&str>)> {
    info.split(';').filter_map(|tok| {
        if tok.is_empty() || tok == "." {
            return None;
        }
        match tok.split_once('=') {
            Some((k, v)) if !k.is_empty() => Some((k, Some(v))),
            Some(_) => None,
            None => Some((tok, None)),
        }
    })
}

fn push_info_kv(out: &mut String, key_prefix: &str, key: &str, val: Option<&str>) {
    if !out.is_empty() {
        out.push(';');
    }
    out.push_str(key_prefix);
    out.push_str(key);
    if let Some(v) = val {
        out.push('=');
        out.push_str(v);
    }
}

/// Sanitizes a target-only marker's `QUAL\tFILTER\tINFO` payload in place, dropping `END`,
/// stale cohort tags, and downstream-recomputed tags (`AF`, `DR2`, `AR2`).
pub fn sanitize_target_only_marker(marker: &mut MarkerMeta) {
    let Some(ref raw) = marker.meta else {
        return;
    };
    let (qual, flt, info) = split_raw_meta_triple(raw);
    let mut clean_info = String::new();
    for (k, v) in iter_info_entries(info) {
        if k == "END" || is_stale_cohort_tag(k) || is_downstream_computed_tag(k) {
            continue;
        }
        push_info_kv(&mut clean_info, "", k, v);
    }
    marker.meta = Some(format_raw_meta_triple(qual, flt, &clean_info));
}

/// Sanitizes an untyped reference-panel marker's `QUAL\tFILTER\tINFO` payload in place,
/// dropping `END` and stale cohort tags while renaming panel `AF`/`DR2`/`AR2` to `Panel_*`.
pub fn sanitize_panel_only_marker(marker: &mut MarkerMeta) {
    let Some(ref raw) = marker.meta else {
        return;
    };
    let (qual, flt, info) = split_raw_meta_triple(raw);
    let mut clean_info = String::new();
    for (k, v) in iter_info_entries(info) {
        if k == "END" || is_stale_cohort_tag(k) {
            continue;
        }
        let prefix = if is_downstream_computed_tag(k) {
            "Panel_"
        } else {
            ""
        };
        push_info_kv(&mut clean_info, prefix, k, v);
    }
    marker.meta = Some(format_raw_meta_triple(qual, flt, &clean_info));
}

/// Merges panel and target metadata for a matched site, keeping downstream (target) `ID`, `QUAL`,
/// `FILTER`, `END`, and `INFO` values while retaining conflicting or panel-only upstream values
/// under `Panel_`. Updates both `panel` and `targ` in place.
pub fn merge_panel_and_target_marker(panel: &mut MarkerMeta, targ: &mut MarkerMeta) {
    if panel.meta.is_none() && targ.meta.is_none() {
        return;
    }
    let (p_qual, _p_flt, p_info) = panel
        .meta
        .as_deref()
        .map_or((".", ".", "."), split_raw_meta_triple);
    let (t_qual, t_flt, t_info) = targ
        .meta
        .as_deref()
        .map_or((".", ".", "."), split_raw_meta_triple);

    let panel_has_id = !panel.id.is_empty() && panel.id != ".";
    let targ_has_id = !targ.id.is_empty() && targ.id != ".";
    let merged_id = if targ_has_id {
        targ.id.clone()
    } else if panel_has_id {
        panel.id.clone()
    } else {
        ".".to_owned()
    };
    let panel_id_conflict =
        panel_has_id && targ_has_id && panel.id != targ.id;

    let merged_end = if targ.end_pos >= 0 {
        targ.end_pos
    } else {
        panel.end_pos
    };
    let panel_end_conflict =
        panel.end_pos >= 0 && targ.end_pos >= 0 && panel.end_pos != targ.end_pos;

    let merged_qual = if t_qual != "." && !t_qual.is_empty() {
        t_qual
    } else if p_qual != "." && !p_qual.is_empty() {
        p_qual
    } else {
        "."
    };
    let merged_flt = if t_flt != "." && !t_flt.is_empty() {
        t_flt
    } else {
        "."
    };

    let mut targ_entries: Vec<(&str, Option<&str>)> = Vec::new();
    let mut merged_info = String::new();
    for (k, v) in iter_info_entries(t_info) {
        if k == "END" || is_stale_cohort_tag(k) || is_downstream_computed_tag(k) {
            continue;
        }
        targ_entries.push((k, v));
        push_info_kv(&mut merged_info, "", k, v);
    }

    if panel_id_conflict {
        push_info_kv(&mut merged_info, "Panel_", "ID", Some(&panel.id));
    }
    let panel_end_str;
    if panel_end_conflict {
        panel_end_str = panel.end_pos.to_string();
        push_info_kv(&mut merged_info, "Panel_", "END", Some(&panel_end_str));
    }

    for (pk, p_opt_v) in iter_info_entries(p_info) {
        if pk == "END" || is_stale_cohort_tag(pk) {
            continue;
        }
        if is_downstream_computed_tag(pk) {
            push_info_kv(&mut merged_info, "Panel_", pk, p_opt_v);
        } else if let Some(&(_, t_opt_v)) = targ_entries.iter().find(|&&(tk, _)| tk == pk) {
            if t_opt_v != p_opt_v {
                push_info_kv(&mut merged_info, "Panel_", pk, p_opt_v);
            }
        } else {
            push_info_kv(&mut merged_info, "", pk, p_opt_v);
        }
    }

    let merged_meta = format_raw_meta_triple(merged_qual, merged_flt, &merged_info);
    panel.id = merged_id.clone();
    panel.end_pos = merged_end;
    panel.meta = Some(merged_meta.clone());
    targ.id = merged_id;
    targ.end_pos = merged_end;
    targ.meta = Some(merged_meta);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_marker(id: &str, end_pos: i32, meta: Option<&str>) -> MarkerMeta {
        MarkerMeta {
            chrom_idx: 0,
            pos: 100,
            end_pos,
            id: id.to_owned(),
            alleles: "A\tG".to_owned(),
            n_alleles: 2,
            meta: meta.map(str::to_owned),
        }
    }

    #[test]
    fn parses_quoted_header_defs_and_merges_panel_prefixes() {
        let mut ref_h = VcfHeaderMeta::default();
        ref_h.parse_vcf_header_line(
            br#"##FILTER=<ID=PASS,Description="All filters passed">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##FILTER=<ID=LOWQ,Description="Low quality, panel">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=SVLEN,Number=A,Type=Integer,Description="Length of SV, signed">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=IMPRECISE,Number=0,Type=Flag,Description="Imprecise \"SV\"">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=END,Number=1,Type=Integer,Description="End position">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=AF,Number=A,Type=Float,Description="Panel AF">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=DR2,Number=1,Type=Float,Description="Panel DR2">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=AR2,Number=1,Type=Float,Description="Panel AR2">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=AQ,Number=A,Type=Integer,Description="Panel AQ">"#,
        );
        ref_h.parse_vcf_header_line(
            br#"##INFO=<ID=AC,Number=A,Type=Integer,Description="Allele count">"#,
        );

        let mut targ_h = VcfHeaderMeta::default();
        targ_h.parse_vcf_header_line(
            br#"##FILTER=<ID=MONOALLELIC,Description="Monoallelic site">"#,
        );
        targ_h.parse_vcf_header_line(
            br#"##FILTER=<ID=LOWQ,Description="Low quality, target">"#,
        );
        targ_h.parse_vcf_header_line(
            br#"##INFO=<ID=AQ,Number=A,Type=Integer,Description="Target AQ">"#,
        );
        targ_h.parse_vcf_header_line(
            br#"##INFO=<ID=END,Number=1,Type=Integer,Description="Target End">"#,
        );
        targ_h.parse_vcf_header_line(
            br#"##INFO=<ID=AN,Number=1,Type=Integer,Description="Allele number">"#,
        );

        let merged = VcfHeaderMeta::merge_for_output(Some(&ref_h), Some(&targ_h), true);
        assert_eq!(merged.filters.len(), 2);
        assert_eq!(merged.filters[0].id, "MONOALLELIC");
        assert_eq!(merged.filters[1].id, "LOWQ");
        assert_eq!(merged.filters[1].description, "Low quality, target");

        let ids: Vec<&str> = merged.infos.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "AQ",
                "SVLEN",
                "IMPRECISE",
                "Panel_ID",
                "Panel_END",
                "Panel_AF",
                "Panel_DR2",
                "Panel_AR2",
                "Panel_AQ",
            ]
        );
        assert_eq!(merged.info_def("IMPRECISE").unwrap().description, "Imprecise \"SV\"");
        assert_eq!(merged.info_def("SVLEN").unwrap().description, "Length of SV, signed");
    }

    #[test]
    fn sanitizes_and_merges_panel_and_target_markers() {
        let mut t_only = mk_marker(
            "rs1",
            150,
            Some("22.5\tMONOALLELIC\tAC=0;AN=10;AF=0.1;DR2=0.9;AR2=0.8;END=150;AQ=30;TAG=ok"),
        );
        sanitize_target_only_marker(&mut t_only);
        assert_eq!(t_only.meta.as_deref(), Some("22.5\tMONOALLELIC\tAQ=30;TAG=ok"));

        let mut p_only = mk_marker(
            "sawfish:1",
            600,
            Some(".\tLOWQ\tSVTYPE=DEL;SVLEN=500;IMPRECISE;END=600;AF=0.2;DR2=0.95;AR2=0.91;AC=4;AN=20;NS=10;F_MISSING=0;MAF=0.2;AC_Hom=0;AC_Het=4;AC_Hemi=0;HWE=1;ExcHet=1;IMP"),
        );
        sanitize_panel_only_marker(&mut p_only);
        assert_eq!(
            p_only.meta.as_deref(),
            Some(".\tLOWQ\tSVTYPE=DEL;SVLEN=500;IMPRECISE;Panel_AF=0.2;Panel_DR2=0.95;Panel_AR2=0.91")
        );

        let mut p_match = mk_marker(
            "panel_sv",
            600,
            Some("40\tLOWQ\tSVTYPE=DEL;SVLEN=500;AQ=12;SAME=yes;AF=0.72;DR2=0.86;AR2=0.81;AC=5;END=600"),
        );
        let mut t_match = mk_marker(
            "targ_hd",
            550,
            Some(".\tMONOALLELIC\tAQ=99;SAME=yes;AC=0;AN=100;END=550"),
        );
        merge_panel_and_target_marker(&mut p_match, &mut t_match);
        assert_eq!(p_match.id, "targ_hd");
        assert_eq!(t_match.id, "targ_hd");
        assert_eq!(p_match.end_pos, 550);
        assert_eq!(t_match.end_pos, 550);
        let expected = "40\tMONOALLELIC\tAQ=99;SAME=yes;Panel_ID=panel_sv;Panel_END=600;SVTYPE=DEL;SVLEN=500;Panel_AQ=12;Panel_AF=0.72;Panel_DR2=0.86;Panel_AR2=0.81";
        assert_eq!(p_match.meta.as_deref(), Some(expected));
        assert_eq!(t_match.meta.as_deref(), Some(expected));
    }

    #[test]
    fn target_missing_id_and_filter_falls_back_cleanly() {
        let mut p = mk_marker("panel_rs", 250, Some(".\tLOWQ\tSVTYPE=INS;SVLEN=42;AF=0.3"));
        let mut t = mk_marker(".", -1, Some("15\t.\t."));
        merge_panel_and_target_marker(&mut p, &mut t);
        assert_eq!(p.id, "panel_rs");
        assert_eq!(p.end_pos, 250);
        assert_eq!(p.meta.as_deref(), Some("15\t.\tSVTYPE=INS;SVLEN=42;Panel_AF=0.3"));
    }
}
