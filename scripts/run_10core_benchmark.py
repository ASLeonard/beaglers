#!/usr/bin/env python3
"""10-core scale & parity benchmark runner for beaglers vs Beagle 5.5 / 4.1.

Supports:
  --smoke : Tiny 2-thread (40x200) dry-run (<10s) safe under CPU contention.
  default : Full 10-core flagship & biobank benchmark suite.

All temporary datasets are created in /tmp/beaglers_10core_bench (or
target/bench_10core_tmp if /tmp is unavailable) and removed in `finally`.
Results are written to target/bench_10core_results.{md,json}.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CARGO_BIN = "/opt/homebrew/bin/cargo"
JAVA_BIN = "/opt/homebrew/opt/openjdk/bin/java"
ORACLE_DIR = Path("/Users/alleonard/Documents/software/beaglers/oracle_jars")
BEAGLE5_JAR = ORACLE_DIR / "beagle5.jar"
BEAGLE4_JAR = ORACLE_DIR / "beagle4.jar"
BREF3_JAR = ORACLE_DIR / "bref3.jar"
COMPARE_PY = REPO_ROOT / "scripts" / "compare_parity.py"


def pick_temp_dir(smoke: bool) -> Path:
    suffix = "beaglers_10core_smoke" if smoke else "beaglers_10core_bench"
    tmp_candidate = Path("/tmp") / suffix
    try:
        tmp_candidate.mkdir(parents=True, exist_ok=True)
        probe = tmp_candidate / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return tmp_candidate
    except OSError:
        fallback = REPO_ROOT / "target" / ("bench_smoke_tmp" if smoke else "bench_10core_tmp")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def parse_time_l(stderr_text: str) -> tuple[float | None, float | None]:
    """Parse macOS `/usr/bin/time -l` wall seconds and peak RSS (MiB)."""
    wall_s: float | None = None
    rss_mib: float | None = None
    m_real = re.search(r"([0-9]+(?:\.[0-9]+)?)\s+real\b", stderr_text)
    if m_real:
        wall_s = float(m_real.group(1))
    m_rss = re.search(r"([0-9]+)\s+maximum resident set size\b", stderr_text)
    if m_rss:
        rss_mib = int(m_rss.group(1)) / (1024.0 * 1024.0)
    return wall_s, rss_mib


def run_timed(
    label: str,
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    detect_oom: bool = False,
) -> dict[str, Any]:
    wrapped = ["/usr/bin/time", "-l", *cmd]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            wrapped,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - t0
        return {
            "label": label,
            "status": f"TIMEOUT (>{timeout}s)",
            "wall_s": round(elapsed, 3),
            "rss_mib": None,
            "ok": False,
        }

    elapsed = time.monotonic() - t0
    wall_s, rss_mib = parse_time_l(proc.stderr)
    if wall_s is None:
        wall_s = elapsed

    if proc.returncode != 0:
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if detect_oom and (
            "OutOfMemoryError" in combined or "Java heap space" in combined
        ):
            return {
                "label": label,
                "status": "OOM",
                "wall_s": round(wall_s, 3),
                "rss_mib": round(rss_mib, 1) if rss_mib is not None else None,
                "ok": False,
            }
        return {
            "label": label,
            "status": f"ERR (rc={proc.returncode})",
            "wall_s": round(wall_s, 3),
            "rss_mib": round(rss_mib, 1) if rss_mib is not None else None,
            "stderr_tail": combined.strip().splitlines()[-8:],
            "ok": False,
        }

    return {
        "label": label,
        "status": "OK",
        "wall_s": round(wall_s, 3),
        "rss_mib": round(rss_mib, 1) if rss_mib is not None else None,
        "ok": True,
    }


def run_parity(cand_path: Path, ref_path: Path) -> dict[str, Any] | None:
    if not cand_path.exists() or not ref_path.exists():
        return None
    proc = subprocess.run(
        [sys.executable, str(COMPARE_PY), "--json", str(cand_path), str(ref_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def java_base_args(smoke: bool, xmx: str) -> list[str]:
    args = [JAVA_BIN, f"-Xmx{xmx}"]
    if smoke:
        args.extend(["-XX:ParallelGCThreads=2", "-XX:ActiveProcessorCount=2"])
    return args


def build_binaries(smoke: bool) -> tuple[Path, Path]:
    jobs = "2" if smoke else "10"
    env = dict(os.environ, CARGO_BUILD_JOBS=jobs, RAYON_NUM_THREADS=jobs)
    subprocess.run(
        [
            CARGO_BIN,
            "build",
            "--release",
            "-j",
            jobs,
            "--offline",
            "-p",
            "beaglers-cli",
            "--bin",
            "beaglers",
            "--bin",
            "gen_synth_cohort",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    target_release = REPO_ROOT / "target" / "release"
    return target_release / "beaglers", target_release / "gen_synth_cohort"


def generate_dataset(
    gen_bin: Path,
    out_dir: Path,
    *,
    n_ref: int,
    n_targ: int,
    n_markers: int,
    n_typed: int,
    cm_len: float,
    gl_cov: float | None,
    seed: int,
    nthreads: int,
    smoke: bool,
) -> Path:
    env = dict(os.environ, RAYON_NUM_THREADS=str(nthreads))
    cmd = [
        str(gen_bin),
        "--n-ref",
        str(n_ref),
        "--n-targ",
        str(n_targ),
        "--n-markers",
        str(n_markers),
        "--n-typed",
        str(n_typed),
        "--cm-len",
        f"{cm_len}",
        "--seed",
        str(seed),
        "--out-dir",
        str(out_dir),
        "--nthreads",
        str(nthreads),
    ]
    if gl_cov is not None:
        cmd.extend(["--gl-cov", f"{gl_cov}"])
    subprocess.run(cmd, env=env, check=True)

    ref_vcf = out_dir / "ref.vcf.gz"
    ref_bref3 = out_dir / "ref.bref3"
    if BREF3_JAR.exists():
        bref_cmd = [*java_base_args(smoke, "4g"), "-jar", str(BREF3_JAR), str(ref_vcf)]
        res = subprocess.run(bref_cmd, capture_output=True, check=True)
        ref_bref3.write_bytes(res.stdout)
    return ref_bref3


def fmt_parity(p: dict[str, Any] | None, *, is_bed: bool = False) -> str:
    if not p:
        return "-"
    parts = []
    ds_r2 = p.get("ds_dosage_r2")
    gt_r2 = p.get("gt_dosage_r2")
    dr2_r = p.get("dr2_r")
    conc = p.get("genotype_concordance")
    if is_bed:
        if gt_r2 is not None:
            parts.append(f"GT r2={gt_r2:.4f}")
    elif ds_r2 is not None:
        parts.append(f"DS r2={ds_r2:.4f}")
    elif gt_r2 is not None:
        parts.append(f"GT r2={gt_r2:.4f}")
    if dr2_r is not None:
        parts.append(f"DR2 r={dr2_r:.4f}")
    if conc is not None and (is_bed or ds_r2 is None):
        parts.append(f"conc={conc:.4f}")
    return ", ".join(parts) if parts else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-core (or --smoke) benchmark suite.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run tiny 2-thread 40x200 dry-run (<10s) to verify pipeline.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip cargo build --release if binaries are already built.",
    )
    args = parser.parse_args()
    smoke: bool = args.smoke

    if not args.skip_build:
        beaglers_bin, gen_bin = build_binaries(smoke)
    else:
        target_release = REPO_ROOT / "target" / "release"
        beaglers_bin = target_release / "beaglers"
        gen_bin = target_release / "gen_synth_cohort"

    max_threads = 2 if smoke else 10
    bench_env = dict(os.environ, RAYON_NUM_THREADS=str(max_threads))
    tmp_root = pick_temp_dir(smoke)
    results: list[dict[str, Any]] = []

    try:
        # ------------------------------------------------------------------
        # Scenario 1: Medium 1-vs-10-core scaling
        # ------------------------------------------------------------------
        s1_dir = tmp_root / "s1_medium"
        s1_bref3 = generate_dataset(
            gen_bin,
            s1_dir,
            n_ref=40 if smoke else 2500,
            n_targ=40 if smoke else 5000,
            n_markers=200 if smoke else 20000,
            n_typed=60 if smoke else 2000,
            cm_len=1.5 if smoke else 15.0,
            gl_cov=None,
            seed=1001,
            nthreads=max_threads,
            smoke=smoke,
        )
        s1_ref = s1_bref3 if s1_bref3.exists() else (s1_dir / "ref.vcf.gz")
        s1_gt = s1_dir / "targ_unphased.vcf.gz"
        s1_bed = s1_dir / "targ_plink"
        s1_map = s1_dir / "genetic.map"

        s1_runs = []
        j_s1_t10 = s1_dir / "java_t10"
        if BEAGLE5_JAR.exists():
            if not smoke:
                j_s1_t1 = s1_dir / "java_t1"
                s1_runs.append((
                    "S1 Beagle 5.5 (t=1)",
                    [*java_base_args(smoke, "12g"), "-jar", str(BEAGLE5_JAR),
                     f"gt={s1_gt}", f"ref={s1_ref}", f"map={s1_map}", "nthreads=1", f"out={j_s1_t1}"],
                    None, None, True,
                ))
            s1_runs.append((
                f"S1 Beagle 5.5 (t={max_threads})",
                [*java_base_args(smoke, "12g"), "-jar", str(BEAGLE5_JAR),
                 f"gt={s1_gt}", f"ref={s1_ref}", f"map={s1_map}", f"nthreads={max_threads}", f"out={j_s1_t10}"],
                None, None, True,
            ))

        if not smoke:
            r_s1_t1 = s1_dir / "rs_vcf_t1"
            s1_runs.append((
                "S1 beaglers VCF (t=1)",
                [str(beaglers_bin), f"gt={s1_gt}", f"ref={s1_ref}", f"map={s1_map}",
                 "nthreads=1", f"out={r_s1_t1}"],
                Path(f"{r_s1_t1}.vcf.gz"), Path(f"{j_s1_t10}.vcf.gz"), False,
            ))
        r_s1_t10 = s1_dir / "rs_vcf_t10"
        s1_runs.extend([
            (
                f"S1 beaglers VCF (t={max_threads})",
                [str(beaglers_bin), f"gt={s1_gt}", f"ref={s1_ref}", f"map={s1_map}",
                 f"nthreads={max_threads}", f"out={r_s1_t10}"],
                Path(f"{r_s1_t10}.vcf.gz"), Path(f"{j_s1_t10}.vcf.gz"), False,
            ),
            (
                f"S1 beaglers BED->BED (t={max_threads})",
                [str(beaglers_bin), f"bed={s1_bed}", f"ref={s1_ref}", f"map={s1_map}",
                 "--out-format", "bed", f"nthreads={max_threads}", f"out={s1_dir / 'rs_bed_t10'}"],
                s1_dir / "rs_bed_t10.bed", Path(f"{j_s1_t10}.vcf.gz"), False,
            ),
            (
                f"S1 beaglers BED->PGEN 0x10 (t={max_threads})",
                [str(beaglers_bin), f"bed={s1_bed}", f"ref={s1_ref}", f"map={s1_map}",
                 "--out-format", "pgen", f"nthreads={max_threads}", f"out={s1_dir / 'rs_pgen_t10'}"],
                None, None, False,
            ),
            (
                f"S1 beaglers --exact VCF (t={max_threads})",
                [str(beaglers_bin), f"gt={s1_gt}", f"ref={s1_ref}", f"map={s1_map}",
                 "--exact", f"nthreads={max_threads}", f"out={s1_dir / 'rs_exact_t10'}"],
                s1_dir / "rs_exact_t10.vcf.gz", Path(f"{j_s1_t10}.vcf.gz"), False,
            ),
        ])

        for label, cmd, cand_p, ref_p, is_oom_check in s1_runs:
            res = run_timed(label, cmd, env=bench_env, detect_oom=is_oom_check)
            if res["ok"] and cand_p is not None and ref_p is not None and ref_p.exists():
                res["parity"] = run_parity(cand_p, ref_p)
                res["is_bed_parity"] = cand_p.suffix == ".bed"
            results.append(res)

        shutil.rmtree(s1_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Scenario 2: Large Flagship 10-core
        # ------------------------------------------------------------------
        s2_dir = tmp_root / "s2_flagship"
        s2_bref3 = generate_dataset(
            gen_bin,
            s2_dir,
            n_ref=40 if smoke else 5000,
            n_targ=40 if smoke else 10000,
            n_markers=200 if smoke else 50000,
            n_typed=60 if smoke else 5000,
            cm_len=1.5 if smoke else 25.0,
            gl_cov=None,
            seed=2002,
            nthreads=max_threads,
            smoke=smoke,
        )
        s2_ref = s2_bref3 if s2_bref3.exists() else (s2_dir / "ref.vcf.gz")
        s2_gt = s2_dir / "targ_unphased.vcf.gz"
        s2_bed = s2_dir / "targ_plink"
        s2_map = s2_dir / "genetic.map"
        chunk_s2 = 15 if smoke else 2000

        j_s2_t10 = s2_dir / "java_t10"
        if BEAGLE5_JAR.exists():
            res = run_timed(
                f"S2 Beagle 5.5 -Xmx14g (t={max_threads})",
                [*java_base_args(smoke, "14g"), "-jar", str(BEAGLE5_JAR),
                 f"gt={s2_gt}", f"ref={s2_ref}", f"map={s2_map}", f"nthreads={max_threads}", f"out={j_s2_t10}"],
                env=bench_env,
                detect_oom=True,
            )
            if res["status"] == "OOM":
                res["status"] = "OOM (>14 GiB)"
            results.append(res)

        s2_runs = [
            (
                f"S2 beaglers VCF (t={max_threads})",
                [str(beaglers_bin), f"gt={s2_gt}", f"ref={s2_ref}", f"map={s2_map}",
                 f"nthreads={max_threads}", f"out={s2_dir / 'rs_vcf'}"],
                s2_dir / "rs_vcf.vcf.gz", Path(f"{j_s2_t10}.vcf.gz"),
            ),
            (
                f"S2 beaglers BED->BED (t={max_threads})",
                [str(beaglers_bin), f"bed={s2_bed}", f"ref={s2_ref}", f"map={s2_map}",
                 "--out-format", "bed", f"nthreads={max_threads}", f"out={s2_dir / 'rs_bed'}"],
                s2_dir / "rs_bed.bed", Path(f"{j_s2_t10}.vcf.gz"),
            ),
            (
                f"S2 beaglers BED->PGEN 0x10 (t={max_threads})",
                [str(beaglers_bin), f"bed={s2_bed}", f"ref={s2_ref}", f"map={s2_map}",
                 "--out-format", "pgen", f"nthreads={max_threads}", f"out={s2_dir / 'rs_pgen'}"],
                None, None,
            ),
            (
                f"S2 beaglers --sample-chunk {chunk_s2} BED->BED (t={max_threads})",
                [str(beaglers_bin), f"bed={s2_bed}", f"ref={s2_ref}", f"map={s2_map}",
                 "--out-format", "bed", "--sample-chunk", str(chunk_s2),
                 f"nthreads={max_threads}", f"out={s2_dir / 'rs_bed_chunk'}"],
                s2_dir / "rs_bed_chunk.bed", s2_dir / "rs_vcf.vcf.gz",
            ),
        ]
        for label, cmd, cand_p, ref_p in s2_runs:
            res = run_timed(label, cmd, env=bench_env)
            if res["ok"] and cand_p is not None and ref_p is not None and ref_p.exists():
                res["parity"] = run_parity(cand_p, ref_p)
                res["is_bed_parity"] = cand_p.suffix == ".bed"
            results.append(res)

        shutil.rmtree(s2_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Scenario 3: Biobank Chunked Stress
        # ------------------------------------------------------------------
        s3_dir = tmp_root / "s3_biobank"
        s3_bref3 = generate_dataset(
            gen_bin,
            s3_dir,
            n_ref=40 if smoke else 5000,
            n_targ=40 if smoke else 50000,
            n_markers=200 if smoke else 20000,
            n_typed=60 if smoke else 2000,
            cm_len=1.5 if smoke else 15.0,
            gl_cov=None,
            seed=3003,
            nthreads=max_threads,
            smoke=smoke,
        )
        s3_ref = s3_bref3 if s3_bref3.exists() else (s3_dir / "ref.vcf.gz")
        chunk_s3 = 15 if smoke else 5000
        res_s3 = run_timed(
            f"S3 Biobank --sample-chunk {chunk_s3} BED->BED (t={max_threads})",
            [str(beaglers_bin), f"bed={s3_dir / 'targ_plink'}", f"ref={s3_ref}",
             f"map={s3_dir / 'genetic.map'}", "--out-format", "bed",
             "--sample-chunk", str(chunk_s3), f"nthreads={max_threads}",
             f"out={s3_dir / 'rs_biobank'}"],
            env=bench_env,
        )
        results.append(res_s3)
        shutil.rmtree(s3_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Scenario 4: Low-Coverage GL 10-core
        # ------------------------------------------------------------------
        s4_dir = tmp_root / "s4_gl"
        s4_bref3 = generate_dataset(
            gen_bin,
            s4_dir,
            n_ref=40 if smoke else 1000,
            n_targ=40 if smoke else 1000,
            n_markers=200 if smoke else 2000,
            n_typed=80 if smoke else 800,
            cm_len=1.5 if smoke else 5.0,
            gl_cov=3.0,
            seed=4004,
            nthreads=max_threads,
            smoke=smoke,
        )
        s4_ref = s4_bref3 if s4_bref3.exists() else (s4_dir / "ref.vcf.gz")
        s4_gl = s4_dir / "targ_gl.vcf.gz"
        s4_map = s4_dir / "genetic.map"
        chunk_s4 = 20 if smoke else 250

        j_s4 = s4_dir / "java4_gl"
        if BEAGLE4_JAR.exists():
            res_j4 = run_timed(
                f"S4 Beagle 4.1 GL -Xmx8g (t={max_threads})",
                [*java_base_args(smoke, "8g"), "-jar", str(BEAGLE4_JAR),
                 f"gl={s4_gl}", f"ref={s4_dir / 'ref.vcf.gz'}", f"map={s4_map}",
                 f"nthreads={max_threads}", f"out={j_s4}"],
                env=bench_env,
                timeout=240,
                detect_oom=True,
            )
            results.append(res_j4)

        r_s4 = s4_dir / "rs_gl"
        res_r4 = run_timed(
            f"S4 beaglers --gl-ref-dag --sample-chunk {chunk_s4} (t={max_threads})",
            [str(beaglers_bin), f"gl={s4_gl}", f"ref={s4_ref}", f"map={s4_map}",
             "--gl-ref-dag", "--sample-chunk", str(chunk_s4),
             f"nthreads={max_threads}", f"out={r_s4}"],
            env=bench_env,
        )
        if res_r4["ok"] and Path(f"{j_s4}.vcf.gz").exists():
            res_r4["parity"] = run_parity(Path(f"{r_s4}.vcf.gz"), Path(f"{j_s4}.vcf.gz"))
        results.append(res_r4)
        shutil.rmtree(s4_dir, ignore_errors=True)

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Write target/bench_10core_results.{json,md}
    target_dir = REPO_ROOT / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "bench_10core_results.json"
    md_path = target_dir / "bench_10core_results.md"

    payload = {"smoke": smoke, "max_threads": max_threads, "results": results}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# beaglers {'Smoke (2-thread)' if smoke else '10-Core'} Benchmark Results",
        "",
        "| Run | Status | Wall (s) | Peak RSS (MiB) | Parity |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for r in results:
        wall = f"{r['wall_s']:.2f}" if r.get("wall_s") is not None else "-"
        rss = f"{r['rss_mib']:.1f}" if r.get("rss_mib") is not None else "-"
        par = fmt_parity(r.get("parity"), is_bed=bool(r.get("is_bed_parity")))
        lines.append(f"| {r['label']} | {r['status']} | {wall} | {rss} | {par} |")
    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
