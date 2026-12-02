#!/usr/bin/env python3
"""Deterministic seeded generator for chr22 test fixtures in tests/fixtures/.

Generates:
  - plink_chr22.map
  - ref_chr22.vcf.gz (120 diploid samples / 240 haps, 600 markers, ~3.15 cM)
  - ref_chr22.bref3 (via oracle_jars/bref3.jar)
  - targ_chr22_truth.vcf.gz (40 diploid samples, 600 markers, held-out mosaics)
  - targ_chr22_phased.vcf.gz (40 samples, 200 array markers, phased)
  - targ_chr22_unphased.vcf.gz (40 samples, 200 array markers, unphased, ~1% missing)
  - targ_chr22_plink.{bed,bim,fam} (200 array markers with swaps, strand flips, A/T)
  - targ_chr22_gl.vcf.gz (40 samples, 250 markers, simulated 2x-4x PL/GL likelihoods)
"""

from __future__ import annotations

import argparse
import gzip
import math
import random
import struct
import subprocess
from pathlib import Path

SEED = 20250227
CHROM = "22"
N_MARKERS = 600
N_REF_SAMPLES = 120
N_TARG_SAMPLES = 40
N_ANCESTRAL = 8
N_REF_FOUNDERS = 24
N_TARG_FOUNDERS = 8
N_ARRAY_MARKERS = 200
N_GL_MARKERS = 250

BASES = ("A", "C", "G", "T")
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


def open_gz_write(path: Path) -> gzip.GzipFile:
    # mtime=0 guarantees byte-for-byte deterministic .vcf.gz output across runs.
    return gzip.GzipFile(filename=str(path), mode="wb", compresslevel=6, mtime=0)


def build_genetic_map(rng: random.Random) -> tuple[list[tuple[int, float]], list[int], list[float]]:
    """Create a ~3.15 cM genetic map spanning chr22:16,000,000-19,000,000."""
    positions: list[int] = []
    pos = 16_000_000
    for m in range(N_MARKERS):
        positions.append(pos)
        pos += rng.randint(4600, 5400)

    # Piecewise recombination rate (cM / Mb): baseline ~0.85 with two mild hotspots.
    map_points: list[tuple[int, float]] = []
    cur_bp = 15_990_000
    cur_cm = 0.0
    end_bp = positions[-1] + 15_000
    step_bp = 25_000
    map_points.append((cur_bp, cur_cm))
    while cur_bp < end_bp:
        next_bp = min(end_bp, cur_bp + step_bp)
        mid_bp = 0.5 * (cur_bp + next_bp)
        rate = 0.85
        if 16_900_000 <= mid_bp <= 17_250_000:
            rate = 2.15
        elif 18_000_000 <= mid_bp <= 18_350_000:
            rate = 2.10
        cur_cm += ((next_bp - cur_bp) / 1_000_000.0) * rate
        cur_bp = next_bp
        map_points.append((cur_bp, round(cur_cm, 6)))

    def interp_cm(bp: int) -> float:
        for i in range(1, len(map_points)):
            bp0, cm0 = map_points[i - 1]
            bp1, cm1 = map_points[i]
            if bp <= bp1:
                frac = (bp - bp0) / (bp1 - bp0)
                return cm0 + frac * (cm1 - cm0)
        return map_points[-1][1]

    marker_cms = [interp_cm(bp) for bp in positions]
    return map_points, positions, marker_cms


def simulate_mosaic(
    rng: random.Random,
    pool: list[list[int]],
    marker_cms: list[float],
    switch_per_cm: float,
    mut_rate: float,
    mutable_mask: list[bool],
    n_alleles_per_marker: list[int],
) -> list[int]:
    """Simulate one mosaic haplotype copying from `pool` along `marker_cms`."""
    n_pool = len(pool)
    src = rng.randrange(n_pool)
    hap = [0] * len(marker_cms)
    for m in range(len(marker_cms)):
        if m > 0:
            dcm = max(0.0, marker_cms[m] - marker_cms[m - 1])
            p_switch = 1.0 - math.exp(-switch_per_cm * dcm)
            if rng.random() < p_switch:
                src = rng.randrange(n_pool)
        al = pool[src][m]
        if mutable_mask[m] and rng.random() < mut_rate:
            na = n_alleles_per_marker[m]
            if na == 2:
                al = 1 - al
            else:
                al = (al + rng.randrange(1, na)) % na
        hap[m] = al
    return hap


def format_vcf_header(sample_ids: list[str], fmt_lines: list[str]) -> str:
    lines = [
        "##fileformat=VCFv4.2",
        "##source=beaglers_gen_fixtures_v1",
        f"##contig=<ID={CHROM},length=51304566>",
        *fmt_lines,
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(sample_ids),
    ]
    return "\n".join(lines) + "\n"


def write_vcf_gz(
    path: Path,
    sample_ids: list[str],
    fmt_lines: list[str],
    records: list[str],
) -> None:
    header = format_vcf_header(sample_ids, fmt_lines)
    with open_gz_write(path) as gz:
        gz.write(header.encode("utf-8"))
        for rec in records:
            gz.write((rec + "\n").encode("utf-8"))


def compute_pl_gl_for_sample(
    rng: random.Random,
    a1: int,
    a2: int,
    n_alleles: int,
    depth: int,
    seq_err: float = 0.015,
) -> tuple[list[int], list[float]]:
    """Simulate `depth` reads from diploid genotype (a1, a2) and compute PL and GL."""
    reads: list[int] = []
    for _ in range(depth):
        true_al = a1 if rng.random() < 0.5 else a2
        if rng.random() < seq_err:
            other = (true_al + rng.randrange(1, n_alleles)) % n_alleles
            reads.append(other)
        else:
            reads.append(true_al)

    # VCF genotype order: j <= k, index = k*(k+1)//2 + j
    log10_likes: list[float] = []
    p_hit = 1.0 - seq_err
    p_miss = seq_err / max(1, n_alleles - 1)
    for k in range(n_alleles):
        for j in range(k + 1):
            ll = 0.0
            for r in reads:
                pj = p_hit if r == j else p_miss
                pk = p_hit if r == k else p_miss
                ll += math.log10(0.5 * (pj + pk))
            log10_likes.append(ll)

    max_ll = max(log10_likes)
    gls = [round(ll - max_ll, 2) for ll in log10_likes]
    pls_raw = [int(round(-10.0 * (ll - max_ll))) for ll in log10_likes]
    min_pl = min(pls_raw)
    pls = [min(999, p - min_pl) for p in pls_raw]
    return pls, gls


def generate_fixtures(out_dir: Path, bref3_jar: Path | None, java_bin: str) -> None:
    rng = random.Random(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    map_points, positions, marker_cms = build_genetic_map(rng)

    # Choose 200 evenly spaced array markers across the 600 markers.
    array_indices = [m * 3 for m in range(N_ARRAY_MARKERS)]
    array_set = set(array_indices)
    non_array_indices = [m for m in range(N_MARKERS) if m not in array_set]

    # Pick special categories among array markers (all biallelic SNVs).
    ambig_at_array_pos = {35, 140}
    strand_flip_array_pos = {15, 55, 95, 135, 175}
    rare_array_pos = {10, 28, 48, 68, 88, 108, 128, 148, 168, 188}
    forbidden_swap = ambig_at_array_pos | strand_flip_array_pos
    swap_candidates = [i for i in range(N_ARRAY_MARKERS) if i not in forbidden_swap]
    swap_array_pos = set(rng.sample(swap_candidates, 40))  # 20% of 200

    ambig_markers = {array_indices[i] for i in ambig_at_array_pos}
    strand_flip_markers = {array_indices[i] for i in strand_flip_array_pos}
    rare_array_markers = {array_indices[i] for i in rare_array_pos}
    swap_markers = {array_indices[i] for i in swap_array_pos}

    # Pick special categories among the 400 non-array markers.
    shuffled_non_array = list(non_array_indices)
    rng.shuffle(shuffled_non_array)
    triallelic_snv_markers = set(shuffled_non_array[:10])
    indel_markers = set(shuffled_non_array[10:18])  # 6 biallelic + 2 triallelic indels
    triallelic_indel_markers = set(shuffled_non_array[16:18])
    rare_non_array_markers = set(shuffled_non_array[18:58])  # 40 rare non-array markers
    rare_markers = rare_array_markers | rare_non_array_markers

    # Build marker metadata: id, ref, alts, n_alleles, mutable_mask.
    marker_ids: list[str] = []
    marker_refs: list[str] = []
    marker_alts: list[list[str]] = []
    n_alleles: list[int] = []
    mutable_mask: list[bool] = []

    non_ambig_pairs = [
        ("A", "C"), ("A", "G"), ("C", "A"), ("G", "A"),
        ("T", "C"), ("T", "G"), ("C", "T"), ("G", "T"),
    ]
    all_snv_pairs = non_ambig_pairs + [("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")]

    for m in range(N_MARKERS):
        marker_ids.append(f"rs22_{positions[m]}")
        if m in ambig_markers:
            ref, alt = ("A", "T") if m == array_indices[35] else ("T", "A")
            marker_refs.append(ref)
            marker_alts.append([alt])
            n_alleles.append(2)
            mutable_mask.append(True)
        elif m in strand_flip_markers:
            ref, alt = rng.choice(non_ambig_pairs)
            marker_refs.append(ref)
            marker_alts.append([alt])
            n_alleles.append(2)
            mutable_mask.append(True)
        elif m in triallelic_snv_markers:
            bases = list(BASES)
            rng.shuffle(bases)
            marker_refs.append(bases[0])
            marker_alts.append([bases[1], bases[2]])
            n_alleles.append(3)
            mutable_mask.append(True)
        elif m in indel_markers:
            anchor = rng.choice(BASES)
            ins1 = anchor + "".join(rng.choices(BASES, k=rng.randint(1, 3)))
            if m in triallelic_indel_markers:
                ins2 = ins1 + rng.choice(BASES)
                marker_refs.append(anchor)
                marker_alts.append([ins1, ins2])
                n_alleles.append(3)
            else:
                if rng.random() < 0.5:
                    marker_refs.append(anchor)
                    marker_alts.append([ins1])
                else:
                    marker_refs.append(ins1)
                    marker_alts.append([anchor])
                n_alleles.append(2)
            mutable_mask.append(True)
        elif m in rare_markers:
            ref, alt = rng.choice(non_ambig_pairs)
            marker_refs.append(ref)
            marker_alts.append([alt])
            n_alleles.append(2)
            mutable_mask.append(False)
        else:
            ref, alt = rng.choice(all_snv_pairs)
            marker_refs.append(ref)
            marker_alts.append([alt])
            n_alleles.append(2)
            mutable_mask.append(True)

    # Step 1: 8 deep ancestral haplotypes.
    ancestral: list[list[int]] = [[0] * N_MARKERS for _ in range(N_ANCESTRAL)]
    for m in range(N_MARKERS):
        if m in rare_markers:
            continue
        na = n_alleles[m]
        if na == 2:
            # Ensure between 1 and 4 minor alleles across the 8 ancestral haps.
            k_alt = rng.randint(1, 4)
            chosen = rng.sample(range(N_ANCESTRAL), k_alt)
            for h in chosen:
                ancestral[h][m] = 1
        else:
            # Triallelic: ensure all 3 alleles appear in the 8 ancestral haps.
            perm = list(range(N_ANCESTRAL))
            rng.shuffle(perm)
            ancestral[perm[0]][m] = 0
            ancestral[perm[1]][m] = 1
            ancestral[perm[2]][m] = 2
            for h in perm[3:]:
                ancestral[h][m] = rng.choices([0, 1, 2], weights=[0.55, 0.30, 0.15])[0]

    # Step 2: 32 founder haplotypes (24 ref-pool, 8 held-out target-pool).
    founders = [
        simulate_mosaic(
            rng, ancestral, marker_cms, switch_per_cm=2.0, mut_rate=0.005,
            mutable_mask=mutable_mask, n_alleles_per_marker=n_alleles
        )
        for _ in range(N_REF_FOUNDERS + N_TARG_FOUNDERS)
    ]
    ref_founders = founders[:N_REF_FOUNDERS]
    targ_founders = founders[N_REF_FOUNDERS:]

    # Step 3: 240 reference haps (120 diploid samples) & 80 target haps (40 diploid samples).
    ref_haps = [
        simulate_mosaic(
            rng, ref_founders, marker_cms, switch_per_cm=0.5, mut_rate=0.001,
            mutable_mask=mutable_mask, n_alleles_per_marker=n_alleles
        )
        for _ in range(N_REF_SAMPLES * 2)
    ]
    targ_haps = [
        simulate_mosaic(
            rng, targ_founders, marker_cms, switch_per_cm=0.5, mut_rate=0.001,
            mutable_mask=mutable_mask, n_alleles_per_marker=n_alleles
        )
        for _ in range(N_TARG_SAMPLES * 2)
    ]

    # Ensure every non-rare marker has all its alleles present in ref_haps (polymorphic in ref).
    for m in range(N_MARKERS):
        if m in rare_markers:
            continue
        present = {ref_haps[h][m] for h in range(len(ref_haps))}
        for al in range(n_alleles[m]):
            if al not in present:
                ref_haps[rng.randrange(len(ref_haps))][m] = al

    # Step 4: Inject rare variants (MAF < 0.005 in ref => 1 copy out of 240 haps).
    # In target, give rare array markers (and half of rare non-array markers) 1-3 carrier haps
    # across distinct target samples so Stage 2 rare phasing triggers (maxCarriers = 3).
    for m in sorted(rare_markers):
        h_ref = rng.randrange(len(ref_haps))
        ref_haps[h_ref][m] = 1
        if m in rare_array_markers or rng.random() < 0.5:
            n_targ_copies = rng.randint(1, 3)
            chosen_samples = rng.sample(range(N_TARG_SAMPLES), n_targ_copies)
            for s in chosen_samples:
                hap_idx = 2 * s + rng.randrange(2)
                targ_haps[hap_idx][m] = 1

    ref_sample_ids = [f"REF_{i + 1:03d}" for i in range(N_REF_SAMPLES)]
    targ_sample_ids = [f"TARG_{i + 1:03d}" for i in range(N_TARG_SAMPLES)]

    # 1. Write plink_chr22.map
    map_path = out_dir / "plink_chr22.map"
    with map_path.open("w", encoding="utf-8") as fh:
        for i, (bp, cm) in enumerate(map_points):
            fh.write(f"{CHROM}\tmap_{i}\t{cm:.6f}\t{bp}\n")

    # 2. Write ref_chr22.vcf.gz
    gt_fmt = ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">']
    ref_records: list[str] = []
    for m in range(N_MARKERS):
        gts = [f"{ref_haps[2 * s][m]}|{ref_haps[2 * s + 1][m]}" for s in range(N_REF_SAMPLES)]
        alts_str = ",".join(marker_alts[m])
        ref_records.append(
            f"{CHROM}\t{positions[m]}\t{marker_ids[m]}\t{marker_refs[m]}\t{alts_str}\t.\tPASS\t.\tGT\t"
            + "\t".join(gts)
        )
    ref_vcf_path = out_dir / "ref_chr22.vcf.gz"
    write_vcf_gz(ref_vcf_path, ref_sample_ids, gt_fmt, ref_records)

    # 3. Write ref_chr22.bref3 using bref3.jar
    bref3_path = out_dir / "ref_chr22.bref3"
    if bref3_jar is not None:
        if not bref3_jar.exists():
            raise FileNotFoundError(f"bref3 jar not found: {bref3_jar}")
        res = subprocess.run(
            [java_bin, "-jar", str(bref3_jar), str(ref_vcf_path)],
            check=True,
            capture_output=True,
        )
        bref3_path.write_bytes(res.stdout)

    # 4. Write targ_chr22_truth.vcf.gz
    truth_records: list[str] = []
    for m in range(N_MARKERS):
        gts = [f"{targ_haps[2 * s][m]}|{targ_haps[2 * s + 1][m]}" for s in range(N_TARG_SAMPLES)]
        alts_str = ",".join(marker_alts[m])
        truth_records.append(
            f"{CHROM}\t{positions[m]}\t{marker_ids[m]}\t{marker_refs[m]}\t{alts_str}\t.\tPASS\t.\tGT\t"
            + "\t".join(gts)
        )
    write_vcf_gz(out_dir / "targ_chr22_truth.vcf.gz", targ_sample_ids, gt_fmt, truth_records)

    # 5. Write targ_chr22_phased.vcf.gz and targ_chr22_unphased.vcf.gz (200 array markers)
    phased_array_records: list[str] = []
    unphased_array_records: list[str] = []
    # Store unphased genotypes (0/1/2 or -1 for missing) to match PLINK .bed exactly.
    array_unphased_dosages: list[list[int]] = []

    for m in array_indices:
        alts_str = ",".join(marker_alts[m])
        phased_gts: list[str] = []
        unphased_gts: list[str] = []
        dosages_m: list[int] = []
        for s in range(N_TARG_SAMPLES):
            a1 = targ_haps[2 * s][m]
            a2 = targ_haps[2 * s + 1][m]
            phased_gts.append(f"{a1}|{a2}")
            if rng.random() < 0.01:
                unphased_gts.append("./.")
                dosages_m.append(-1)
            else:
                # Randomize allele display order in unphased VCF so phase isn't leaked by allele order.
                if a1 != a2 and rng.random() < 0.5:
                    unphased_gts.append(f"{a2}/{a1}")
                else:
                    unphased_gts.append(f"{a1}/{a2}")
                dosages_m.append(a1 + a2)
        array_unphased_dosages.append(dosages_m)
        prefix = f"{CHROM}\t{positions[m]}\t{marker_ids[m]}\t{marker_refs[m]}\t{alts_str}\t.\tPASS\t.\tGT\t"
        phased_array_records.append(prefix + "\t".join(phased_gts))
        unphased_array_records.append(prefix + "\t".join(unphased_gts))

    write_vcf_gz(out_dir / "targ_chr22_phased.vcf.gz", targ_sample_ids, gt_fmt, phased_array_records)
    write_vcf_gz(out_dir / "targ_chr22_unphased.vcf.gz", targ_sample_ids, gt_fmt, unphased_array_records)

    # 6. Write targ_chr22_plink.{bed,bim,fam}
    plink_prefix = out_dir / "targ_chr22_plink"
    fam_path = plink_prefix.with_suffix(".fam")
    bim_path = plink_prefix.with_suffix(".bim")
    bed_path = plink_prefix.with_suffix(".bed")

    with fam_path.open("w", encoding="utf-8") as fh:
        for i, sid in enumerate(targ_sample_ids):
            sex = 1 if (i % 2 == 0) else 2
            fh.write(f"{sid}\t{sid}\t0\t0\t{sex}\t-9\n")

    with bim_path.open("w", encoding="utf-8") as bim_fh, bed_path.open("wb") as bed_fh:
        bed_fh.write(b"\x6c\x1b\x01")
        n_bytes_per_snp = (N_TARG_SAMPLES + 3) // 4
        for idx, m in enumerate(array_indices):
            ref = marker_refs[m]
            alt = marker_alts[m][0]
            swapped = m in swap_markers
            flipped = m in strand_flip_markers

            if flipped:
                a1 = COMPLEMENT[alt]
                a2 = COMPLEMENT[ref]
            elif swapped:
                a1 = ref
                a2 = alt
            else:
                a1 = alt
                a2 = ref

            bim_fh.write(f"{CHROM}\t{marker_ids[m]}\t{marker_cms[m]:.6f}\t{positions[m]}\t{a1}\t{a2}\n")

            buf = bytearray(n_bytes_per_snp)
            dosages_m = array_unphased_dosages[idx]
            for s in range(N_TARG_SAMPLES):
                d = dosages_m[s]  # ALT count in {0, 1, 2} or -1 missing
                if d == -1:
                    code = 0b01  # missing
                elif d == 1:
                    code = 0b10  # het A1/A2
                else:
                    # Standard orientation: A1 == ALT -> d=2 is 0b00 (A1/A1), d=0 is 0b11 (A2/A2).
                    # Swapped orientation: A1 == REF -> d=0 is 0b00 (A1/A1), d=2 is 0b11 (A2/A2).
                    if swapped:
                        code = 0b00 if d == 0 else 0b11
                    else:
                        code = 0b00 if d == 2 else 0b11
                byte_idx = s >> 2
                shift = (s & 3) << 1
                buf[byte_idx] |= (code << shift)
            bed_fh.write(buf)

    # 7. Write targ_chr22_gl.vcf.gz (250 markers: 200 array + 50 extra including multiallelics)
    extra_gl = sorted(
        list(triallelic_snv_markers)[:2]
        + list(indel_markers)[:2]
        + [m for m in non_array_indices if m not in triallelic_snv_markers and m not in indel_markers][:46]
    )
    gl_indices = sorted(array_indices + extra_gl)
    assert len(gl_indices) == N_GL_MARKERS

    gl_fmt_lines = [
        '##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Phred-scaled genotype likelihoods">',
        '##FORMAT=<ID=GL,Number=G,Type=Float,Description="Log10-scaled genotype likelihoods">',
    ]
    gl_records: list[str] = []
    for pos_idx, m in enumerate(gl_indices):
        na = n_alleles[m]
        alts_str = ",".join(marker_alts[m])
        if pos_idx < 100:
            fmt = "PL:GL"
        elif pos_idx < 175:
            fmt = "PL"
        else:
            fmt = "GL"

        sample_cells: list[str] = []
        for s in range(N_TARG_SAMPLES):
            a1 = targ_haps[2 * s][m]
            a2 = targ_haps[2 * s + 1][m]
            # Simulate 2x-4x sequencing coverage (with occasional 0x missing).
            depth = rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[0.02, 0.10, 0.28, 0.30, 0.20, 0.07, 0.03])[0]
            if depth == 0:
                if fmt == "PL:GL":
                    sample_cells.append(".:.")
                else:
                    sample_cells.append(".")
                continue
            pls, gls = compute_pl_gl_for_sample(rng, a1, a2, na, depth)
            pl_str = ",".join(str(p) for p in pls)
            gl_str = ",".join(f"{g:.2f}" for g in gls)
            if fmt == "PL:GL":
                sample_cells.append(f"{pl_str}:{gl_str}")
            elif fmt == "PL":
                sample_cells.append(pl_str)
            else:
                sample_cells.append(gl_str)

        gl_records.append(
            f"{CHROM}\t{positions[m]}\t{marker_ids[m]}\t{marker_refs[m]}\t{alts_str}\t.\tPASS\t.\t{fmt}\t"
            + "\t".join(sample_cells)
        )

    write_vcf_gz(out_dir / "targ_chr22_gl.vcf.gz", targ_sample_ids, gl_fmt_lines, gl_records)

    print(f"Generated fixtures in {out_dir}:")
    print(f"  Markers: {N_MARKERS} total ({len(array_indices)} array, {len(gl_indices)} gl, "
          f"{len(rare_markers)} rare, {len(triallelic_snv_markers)} triallelic SNVs, {len(indel_markers)} indels)")
    print(f"  Genetic span: {marker_cms[0]:.4f} - {marker_cms[-1]:.4f} cM")
    print(f"  PLINK array quirks: {len(swap_markers)} swapped A1/A2, {len(strand_flip_markers)} strand-flipped, "
          f"{len(ambig_markers)} ambiguous A/T")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate deterministic chr22 fixtures for beaglers.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "tests" / "fixtures",
        help="Output fixture directory (default: tests/fixtures)",
    )
    parser.add_argument(
        "--bref3-jar",
        type=Path,
        default=repo_root / "oracle_jars" / "bref3.jar",
        help="Path to bref3.jar",
    )
    parser.add_argument(
        "--java-bin",
        default="/opt/homebrew/opt/openjdk/bin/java",
        help="Java executable path",
    )
    parser.add_argument(
        "--skip-bref3",
        action="store_true",
        help="Skip running bref3.jar",
    )
    args = parser.parse_args()
    bref3_jar = None if args.skip_bref3 else args.bref3_jar
    generate_fixtures(args.out_dir, bref3_jar, args.java_bin)


if __name__ == "__main__":
    main()
