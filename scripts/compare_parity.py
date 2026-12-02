#!/usr/bin/env python3
"""Compare phasing, imputation, and calling parity between two outputs.

Supports:
  - VCF/VCF.GZ vs VCF/VCF.GZ
  - PLINK1 (.bed/.bim/.fam + optional .dr2.tsv) vs VCF/VCF.GZ (e.g. Java Beagle output)

Metrics computed on overlapping (marker, sample) pairs:
  - Switch error rate (phased VCF vs phased VCF)
  - Genotype concordance (overall and non-0/0-both)
  - Allele dosage Pearson r and r^2 (hard-call GT dosage, plus DS dosage if present)
  - DR2 Pearson r, r^2, and MAE (INFO/DR2 vs INFO/DR2 or .dr2.tsv DR2 column)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class MarkerData:
    chrom: str
    pos: int
    ref: str
    alts: tuple[str, ...]
    # Per-sample alleles: None for missing, or (a1, a2, is_phased)
    gts: list[tuple[int, int, bool] | None]
    # Per-sample DS vector (length = len(alts)) if present
    ds: list[tuple[float, ...] | None] | None
    # Per-ALT DR2 if present
    dr2: tuple[float, ...] | None


@dataclass
class Dataset:
    kind: str  # "vcf" or "bed"
    samples: list[str]
    # Keyed by (chrom, pos) -> list of MarkerData (usually 1)
    markers: dict[tuple[str, int], list[MarkerData]]
    # Optional standalone DR2 keyed by (chrom, pos, ref, alt) -> float
    dr2_table: dict[tuple[str, int, str, str], float]


def open_text_maybe_gz(path: Path):
    with path.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_info_dr2(info_str: str, n_alts: int) -> tuple[float, ...] | None:
    if info_str == ".":
        return None
    val_str: str | None = None
    ar2_str: str | None = None
    for item in info_str.split(";"):
        if item.startswith("DR2="):
            val_str = item[4:]
        elif item.startswith("AR2="):
            ar2_str = item[4:]
    raw = val_str if val_str is not None else ar2_str
    if raw is None:
        return None
    parts = raw.split(",")
    out: list[float] = []
    for p in parts:
        try:
            v = float(p)
            out.append(v if math.isfinite(v) else float("nan"))
        except ValueError:
            out.append(float("nan"))
    if len(out) == 1 and n_alts > 1:
        out = out * n_alts
    return tuple(out[:n_alts])


def parse_gt_token(tok: str) -> tuple[int, int, bool] | None:
    if tok in (".", "./.", ".|."):
        return None
    if "|" in tok:
        parts = tok.split("|", 1)
        phased = True
    elif "/" in tok:
        parts = tok.split("/", 1)
        phased = False
    else:
        return None
    if parts[0] == "." or parts[1] == ".":
        return None
    return int(parts[0]), int(parts[1]), phased


def load_vcf(path: Path) -> Dataset:
    samples: list[str] = []
    markers: dict[tuple[str, int], list[MarkerData]] = {}
    with open_text_maybe_gz(path) as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                cols = line.rstrip("\r\n").split("\t")
                samples = cols[9:]
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 10:
                continue
            chrom = cols[0]
            pos = int(cols[1])
            ref = cols[3]
            alts = tuple(cols[4].split(","))
            dr2 = parse_info_dr2(cols[7], len(alts))
            fmt_fields = cols[8].split(":")
            gt_idx = fmt_fields.index("GT") if "GT" in fmt_fields else -1
            ds_idx = fmt_fields.index("DS") if "DS" in fmt_fields else -1

            gts: list[tuple[int, int, bool] | None] = []
            ds_list: list[tuple[float, ...] | None] | None = [] if ds_idx >= 0 else None

            for cell in cols[9:]:
                sub = cell.split(":")
                if gt_idx >= 0 and gt_idx < len(sub):
                    gts.append(parse_gt_token(sub[gt_idx]))
                else:
                    gts.append(None)
                if ds_list is not None:
                    if ds_idx < len(sub) and sub[ds_idx] not in (".", ""):
                        vals: list[float] = []
                        ok = True
                        for x in sub[ds_idx].split(","):
                            try:
                                fx = float(x)
                                if not math.isfinite(fx):
                                    ok = False
                                vals.append(fx)
                            except ValueError:
                                ok = False
                        ds_list.append(tuple(vals) if ok else None)
                    else:
                        ds_list.append(None)

            md = MarkerData(
                chrom=chrom,
                pos=pos,
                ref=ref,
                alts=alts,
                gts=gts,
                ds=ds_list,
                dr2=dr2,
            )
            markers.setdefault((chrom, pos), []).append(md)

    return Dataset(kind="vcf", samples=samples, markers=markers, dr2_table={})


def load_dr2_tsv(path: Path) -> dict[tuple[str, int, str, str], float]:
    table: dict[tuple[str, int, str, str], float] = {}
    with path.open("r", encoding="utf-8") as fh:
        header_cols: list[str] | None = None
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            cols = stripped.split("\t")
            if header_cols is None:
                header_cols = [c.upper() for c in cols]
                continue
            row = dict(zip(header_cols, cols))
            chrom = row["CHROM"]
            pos = int(row["POS"])
            ref = row.get("REF", "*")
            alt = row.get("ALT", "*")
            try:
                val = float(row["DR2"])
            except (KeyError, ValueError):
                continue
            if math.isfinite(val):
                table[(chrom, pos, ref, alt)] = val
    return table


def load_bed(bed_path: Path, dr2_override: Path | None) -> Dataset:
    prefix = bed_path.with_suffix("") if bed_path.suffix == ".bed" else bed_path
    bed_file = prefix.with_suffix(".bed")
    bim_file = prefix.with_suffix(".bim")
    fam_file = prefix.with_suffix(".fam")
    dr2_file = dr2_override if dr2_override is not None else Path(str(prefix) + ".dr2.tsv")

    samples: list[str] = []
    with fam_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if parts:
                samples.append(parts[1])  # IID

    n_samples = len(samples)
    bytes_per_snp = (n_samples + 3) // 4
    bim_entries: list[tuple[str, int, str, str]] = []
    with bim_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) >= 6:
                bim_entries.append((parts[0], int(parts[3]), parts[4], parts[5]))  # chrom, pos, A1, A2

    raw = bed_file.read_bytes()
    if len(raw) < 3 or raw[:3] != b"\x6c\x1b\x01":
        raise ValueError(f"Invalid SNP-major PLINK1 .bed magic in {bed_file}")
    expected_len = 3 + len(bim_entries) * bytes_per_snp
    if len(raw) != expected_len:
        raise ValueError(f"{bed_file} byte length {len(raw)} != expected {expected_len}")

    dr2_table: dict[tuple[str, int, str, str], float] = {}
    if dr2_file.exists():
        dr2_table = load_dr2_tsv(dr2_file)

    markers: dict[tuple[str, int], list[MarkerData]] = {}
    offset = 3
    for chrom, pos, a1, a2 in bim_entries:
        chunk = raw[offset : offset + bytes_per_snp]
        offset += bytes_per_snp
        # Store with ref=a2, alt=(a1,) so allele 1 = A1, allele 0 = A2; reconciliation aligns against VCF.
        gts: list[tuple[int, int, bool] | None] = []
        for s in range(n_samples):
            code = (chunk[s >> 2] >> ((s & 3) << 1)) & 0b11
            if code == 0b00:  # A1/A1
                gts.append((1, 1, False))
            elif code == 0b10:  # A1/A2
                gts.append((0, 1, False))
            elif code == 0b11:  # A2/A2
                gts.append((0, 0, False))
            else:  # 0b01 missing
                gts.append(None)

        dr2_val = dr2_table.get((chrom, pos, a2, a1))
        if dr2_val is None:
            dr2_val = dr2_table.get((chrom, pos, a1, a2))
        md = MarkerData(
            chrom=chrom,
            pos=pos,
            ref=a2,
            alts=(a1,),
            gts=gts,
            ds=None,
            dr2=(dr2_val,) if dr2_val is not None else None,
        )
        markers.setdefault((chrom, pos), []).append(md)

    return Dataset(kind="bed", samples=samples, markers=markers, dr2_table=dr2_table)


def load_dataset(path: Path, dr2_override: Path | None = None) -> Dataset:
    if path.suffix == ".bed" or (not path.exists() and path.with_suffix(".bed").exists()):
        return load_bed(path, dr2_override)
    ds = load_vcf(path)
    if dr2_override is not None and dr2_override.exists():
        ds.dr2_table = load_dr2_tsv(dr2_override)
    return ds


def pearson_stats(xs: list[float], ys: list[float]) -> tuple[float | None, float | None]:
    n = len(xs)
    if n < 2:
        return None, None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    if sxx <= 0.0 or syy <= 0.0:
        return None, None
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    return r, r * r


def match_marker(a_list: list[MarkerData], b_list: list[MarkerData]) -> list[tuple[MarkerData, MarkerData, bool]]:
    """Match markers at the same (chrom, pos). Returns (ma, mb, b_is_swapped_biallelic)."""
    matches: list[tuple[MarkerData, MarkerData, bool]] = []
    used_b: set[int] = set()
    for ma in a_list:
        for idx_b, mb in enumerate(b_list):
            if idx_b in used_b:
                continue
            if ma.ref == mb.ref and ma.alts == mb.alts:
                matches.append((ma, mb, False))
                used_b.add(idx_b)
                break
            if (
                len(ma.alts) == 1
                and len(mb.alts) == 1
                and ma.ref == mb.alts[0]
                and ma.alts[0] == mb.ref
            ):
                matches.append((ma, mb, True))
                used_b.add(idx_b)
                break
    return matches


def compare_datasets(ds_a: Dataset, ds_b: Dataset) -> dict:
    b_sample_idx = {sid: i for i, sid in enumerate(ds_b.samples)}
    shared_samples = [(i, b_sample_idx[sid]) for i, sid in enumerate(ds_a.samples) if sid in b_sample_idx]

    common_keys = sorted(set(ds_a.markers.keys()) & set(ds_b.markers.keys()), key=lambda k: (k[0], k[1]))

    matched_markers = 0
    allele_mismatches = 0

    gt_total = 0
    gt_concordant = 0
    gt_nonref_total = 0
    gt_nonref_concordant = 0

    # Per-sample tracking for switch error rate
    prev_same_phase: list[bool | None] = [None] * len(shared_samples)
    switch_errors = 0
    switch_opportunities = 0

    gt_dose_a: list[float] = []
    gt_dose_b: list[float] = []
    ds_dose_a: list[float] = []
    ds_dose_b: list[float] = []

    dr2_a: list[float] = []
    dr2_b: list[float] = []

    for key in common_keys:
        a_list = ds_a.markers[key]
        b_list = ds_b.markers[key]
        pairs = match_marker(a_list, b_list)
        if not pairs:
            allele_mismatches += 1
            continue

        for ma, mb, b_swapped in pairs:
            matched_markers += 1

            # DR2 comparison (per ALT allele)
            dr2_vals_a = ma.dr2
            if dr2_vals_a is None and ds_a.dr2_table:
                vals = [ds_a.dr2_table.get((ma.chrom, ma.pos, ma.ref, alt), float("nan")) for alt in ma.alts]
                if any(math.isfinite(v) for v in vals):
                    dr2_vals_a = tuple(vals)
            dr2_vals_b = mb.dr2
            if dr2_vals_b is None and ds_b.dr2_table:
                vals = [ds_b.dr2_table.get((mb.chrom, mb.pos, mb.ref, alt), float("nan")) for alt in mb.alts]
                if not any(math.isfinite(v) for v in vals) and b_swapped:
                    vals = [ds_b.dr2_table.get((mb.chrom, mb.pos, mb.alts[0], mb.ref), float("nan"))]
                if any(math.isfinite(v) for v in vals):
                    dr2_vals_b = tuple(vals)

            if dr2_vals_a is not None and dr2_vals_b is not None:
                for va, vb in zip(dr2_vals_a, dr2_vals_b):
                    if math.isfinite(va) and math.isfinite(vb):
                        dr2_a.append(va)
                        dr2_b.append(vb)

            n_alts = len(ma.alts)
            for s_idx, (ia, ib) in enumerate(shared_samples):
                ga = ma.gts[ia]
                gb_raw = mb.gts[ib]
                if ga is None or gb_raw is None:
                    continue

                if b_swapped:
                    gb = (1 - gb_raw[0], 1 - gb_raw[1], gb_raw[2])
                else:
                    gb = gb_raw

                gt_total += 1
                ua = (min(ga[0], ga[1]), max(ga[0], ga[1]))
                ub = (min(gb[0], gb[1]), max(gb[0], gb[1]))
                match_gt = (ua == ub)
                if match_gt:
                    gt_concordant += 1
                if not (ua == (0, 0) and ub == (0, 0)):
                    gt_nonref_total += 1
                    if match_gt:
                        gt_nonref_concordant += 1

                # Switch error rate: only if both phased and het with matching unordered alleles
                if ga[2] and gb[2] and ga[0] != ga[1] and match_gt:
                    same_phase = (ga[0] == gb[0] and ga[1] == gb[1])
                    if prev_same_phase[s_idx] is not None:
                        switch_opportunities += 1
                        if same_phase != prev_same_phase[s_idx]:
                            switch_errors += 1
                    prev_same_phase[s_idx] = same_phase

                # Dosage (for biallelic, ALT count; for multiallelic, per-ALT dosage)
                for al_idx in range(1, n_alts + 1):
                    da = float((1 if ga[0] == al_idx else 0) + (1 if ga[1] == al_idx else 0))
                    db = float((1 if gb[0] == al_idx else 0) + (1 if gb[1] == al_idx else 0))
                    gt_dose_a.append(da)
                    gt_dose_b.append(db)

                # Continuous DS dosage (or hard-call if one side is BED without DS)
                dsa = ma.ds[ia] if ma.ds is not None else None
                dsb = mb.ds[ib] if mb.ds is not None else None
                if dsa is not None or dsb is not None:
                    for al_pos in range(n_alts):
                        va = (
                            dsa[al_pos]
                            if (dsa is not None and al_pos < len(dsa))
                            else float((1 if ga[0] == al_pos + 1 else 0) + (1 if ga[1] == al_pos + 1 else 0))
                        )
                        if dsb is not None and al_pos < len(dsb):
                            vb = (2.0 - dsb[al_pos]) if b_swapped else dsb[al_pos]
                        else:
                            vb = float((1 if gb[0] == al_pos + 1 else 0) + (1 if gb[1] == al_pos + 1 else 0))
                        ds_dose_a.append(va)
                        ds_dose_b.append(vb)

    gt_r, gt_r2 = pearson_stats(gt_dose_a, gt_dose_b)
    ds_r, ds_r2 = pearson_stats(ds_dose_a, ds_dose_b)
    dr2_r, dr2_r2 = pearson_stats(dr2_a, dr2_b)
    dr2_mae = (sum(abs(x - y) for x, y in zip(dr2_a, dr2_b)) / len(dr2_a)) if dr2_a else None

    return {
        "shared_samples": len(shared_samples),
        "matched_markers": matched_markers,
        "allele_mismatches": allele_mismatches,
        "genotypes_compared": gt_total,
        "genotype_concordance": (gt_concordant / gt_total) if gt_total > 0 else None,
        "nonref_genotypes_compared": gt_nonref_total,
        "nonref_genotype_concordance": (gt_nonref_concordant / gt_nonref_total) if gt_nonref_total > 0 else None,
        "switch_errors": switch_errors,
        "switch_opportunities": switch_opportunities,
        "switch_error_rate": (switch_errors / switch_opportunities) if switch_opportunities > 0 else None,
        "gt_dosage_r": gt_r,
        "gt_dosage_r2": gt_r2,
        "ds_dosage_r": ds_r,
        "ds_dosage_r2": ds_r2,
        "dr2_markers_compared": len(dr2_a),
        "dr2_r": dr2_r,
        "dr2_r2": dr2_r2,
        "dr2_mae": dr2_mae,
    }


def fmt_opt(val: float | None, digits: int = 6) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute phasing/imputation parity metrics.")
    parser.add_argument("input_a", type=Path, help="First VCF(.gz) or PLINK .bed")
    parser.add_argument("input_b", type=Path, help="Second VCF(.gz) or PLINK .bed")
    parser.add_argument("--dr2-a", type=Path, default=None, help="Optional .dr2.tsv for input_a")
    parser.add_argument("--dr2-b", type=Path, default=None, help="Optional .dr2.tsv for input_b")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--min-concordance", type=float, default=None)
    parser.add_argument("--min-dosage-r2", type=float, default=None)
    parser.add_argument("--max-switch-error", type=float, default=None)
    parser.add_argument("--min-dr2-r", type=float, default=None)
    args = parser.parse_args()

    ds_a = load_dataset(args.input_a, args.dr2_a)
    ds_b = load_dataset(args.input_b, args.dr2_b)
    stats = compare_datasets(ds_a, ds_b)

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(f"Shared samples       : {stats['shared_samples']}")
        print(f"Matched markers      : {stats['matched_markers']} (allele mismatches: {stats['allele_mismatches']})")
        print(f"Genotypes compared   : {stats['genotypes_compared']}")
        print(f"Genotype concordance : {fmt_opt(stats['genotype_concordance'])}")
        print(f"Non-ref concordance  : {fmt_opt(stats['nonref_genotype_concordance'])} (n={stats['nonref_genotypes_compared']})")
        print(
            f"Switch error rate    : {fmt_opt(stats['switch_error_rate'])} "
            f"({stats['switch_errors']}/{stats['switch_opportunities']})"
        )
        print(f"GT dosage r / r^2    : {fmt_opt(stats['gt_dosage_r'])} / {fmt_opt(stats['gt_dosage_r2'])}")
        print(f"DS dosage r / r^2    : {fmt_opt(stats['ds_dosage_r'])} / {fmt_opt(stats['ds_dosage_r2'])}")
        print(
            f"DR2 r / r^2 / MAE    : {fmt_opt(stats['dr2_r'])} / {fmt_opt(stats['dr2_r2'])} / "
            f"{fmt_opt(stats['dr2_mae'])} (n={stats['dr2_markers_compared']})"
        )

    ok = True
    if args.min_concordance is not None:
        if stats["genotype_concordance"] is None or stats["genotype_concordance"] < args.min_concordance:
            ok = False
    if args.min_dosage_r2 is not None:
        r2 = stats["ds_dosage_r2"] if stats["ds_dosage_r2"] is not None else stats["gt_dosage_r2"]
        if r2 is None or r2 < args.min_dosage_r2:
            ok = False
    if args.max_switch_error is not None:
        if stats["switch_error_rate"] is None or stats["switch_error_rate"] > args.max_switch_error:
            ok = False
    if args.min_dr2_r is not None:
        if stats["dr2_r"] is None or stats["dr2_r"] < args.min_dr2_r:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
