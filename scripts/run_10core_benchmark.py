#!/usr/bin/env python3
"""10-core scale, parity & subsystem-profile benchmark runner for beaglers vs Beagle 5.5 / 4.1.

Supports:
  --smoke          : Tiny 2-thread (40x200) dry-run (<10s) in an isolated temp dir.
  --cache-dir DIR  : Persistent dataset & Java oracle cache (default: target/bench_cache).
  --reuse-oracle   : Reuse cached oracle_baseline.json and Java oracle VCFs when present.
  --force-oracle   : Force re-running Java oracle baselines even if oracle_baseline.json exists.
  --clean-cache    : Wipe --cache-dir before generating datasets & running benchmarks.
  --skip-build     : Skip cargo build --release if binaries already exist.
  --bin-dir DIR    : Directory containing beaglers, gen_synth_cohort, fast_parity
                     (default: REPO_ROOT/target/release).

Results are written to target/bench_10core_results.{md,json} (including both the
Wall/RSS/Parity table and the `--profile` subsystem hotspot breakdown table).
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

S3_CACHE_MIN_FREE_BYTES = 15 * 1024 * 1024 * 1024  # 15 GiB


def pick_temp_dir(smoke: bool) -> Path:
    suffix = "beaglers_10core_smoke" if smoke else "beaglers_10core_tmp"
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


def print_disk_space(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(["df", "-h", str(path)], capture_output=True, text=True, check=False)
    if res.returncode == 0 and res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    usage = shutil.disk_usage(path)
    return usage.free


def cleanup_prefix(prefix: Path) -> None:
    """Deletes all files matching `<prefix>.*` or `<prefix>`."""
    parent = prefix.parent
    name = prefix.name
    if not parent.exists():
        return
    for p in parent.iterdir():
        if p.name == name or p.name.startswith(name + "."):
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            except OSError:
                pass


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


def parse_profile_stderr(stderr_text: str) -> dict[str, float] | None:
    """Extracts the JSON object from `[PROFILE] {...}` in stderr."""
    for line in stderr_text.splitlines():
        idx = line.find("[PROFILE] ")
        if idx >= 0:
            payload = line[idx + len("[PROFILE] ") :].strip()
            try:
                data = json.loads(payload)
                if isinstance(data, dict):
                    return {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
            except json.JSONDecodeError:
                continue
    return None


def run_timed(
    label: str,
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: int | None = None,
    detect_oom: bool = False,
    parse_profile: bool = False,
) -> dict[str, Any]:
    print(f"==> Running: {label}", flush=True)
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
    except subprocess.TimeoutExpired:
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

    out: dict[str, Any] = {
        "label": label,
        "status": "OK",
        "wall_s": round(wall_s, 3),
        "rss_mib": round(rss_mib, 1) if rss_mib is not None else None,
        "ok": True,
    }
    if parse_profile:
        prof = parse_profile_stderr(proc.stderr)
        if prof is not None:
            out["profile"] = prof
    return out


def run_parity(
    fast_parity_bin: Path,
    cand_path: Path,
    ref_path: Path,
    *,
    env: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    if not cand_path.exists() or not ref_path.exists():
        return None
    if fast_parity_bin.exists():
        cmd = [str(fast_parity_bin), "--json", str(cand_path), str(ref_path)]
    else:
        cmd = [sys.executable, str(COMPARE_PY), "--json", str(cand_path), str(ref_path)]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
        if isinstance(parsed, dict):
            parsed["parity_wall_s"] = round(elapsed, 3)
        return parsed
    except json.JSONDecodeError:
        return None


def java_base_args(smoke: bool, xmx: str) -> list[str]:
    args = [JAVA_BIN, f"-Xmx{xmx}"]
    if smoke:
        args.extend(["-XX:ParallelGCThreads=2", "-XX:ActiveProcessorCount=2"])
    return args


def build_binaries(smoke: bool, bin_dir: Path) -> tuple[Path, Path, Path]:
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
            "--bin",
            "beaglers",
            "--examples",
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )
    return (
        bin_dir / "beaglers",
        bin_dir / "examples" / "gen_synth_cohort",
        bin_dir / "examples" / "fast_parity",
    )


def dataset_is_ready(
    out_dir: Path,
    *,
    n_ref: int,
    n_targ: int,
    n_markers: int,
    n_typed: int,
    gl_cov: float | None,
    seed: int,
) -> bool:
    marker = out_dir / ".dataset_ready.json"
    if not marker.exists():
        return False
    try:
        meta = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    expected = {
        "n_ref": n_ref,
        "n_targ": n_targ,
        "n_markers": n_markers,
        "n_typed": n_typed,
        "gl_cov": gl_cov,
        "seed": seed,
    }
    if meta != expected:
        return False
    required = [out_dir / "ref.vcf.gz", out_dir / "genetic.map"]
    if gl_cov is not None:
        required.append(out_dir / "targ_gl.vcf.gz")
    else:
        required.extend([
            out_dir / "targ_unphased.vcf.gz",
            out_dir / "targ_plink.bed",
            out_dir / "targ_plink.bim",
            out_dir / "targ_plink.fam",
        ])
    if BREF3_JAR.exists():
        required.append(out_dir / "ref.bref3")
    return all(p.exists() and p.stat().st_size > 0 for p in required)


def ensure_dataset(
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
    ref_bref3 = out_dir / "ref.bref3"
    if dataset_is_ready(
        out_dir,
        n_ref=n_ref,
        n_targ=n_targ,
        n_markers=n_markers,
        n_typed=n_typed,
        gl_cov=gl_cov,
        seed=seed,
    ):
        print(f"==> Reusing cached dataset: {out_dir}", flush=True)
        return ref_bref3

    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"==> Generating dataset in {out_dir} (ref={n_ref}, targ={n_targ}, m={n_markers}, typed={n_typed})",
        flush=True,
    )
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
    if BREF3_JAR.exists():
        bref_cmd = [*java_base_args(smoke, "4g"), "-jar", str(BREF3_JAR), str(ref_vcf)]
        with open(ref_bref3, "wb") as f_out:
            subprocess.run(bref_cmd, stdout=f_out, check=True)

    marker = out_dir / ".dataset_ready.json"
    marker.write_text(
        json.dumps(
            {
                "n_ref": n_ref,
                "n_targ": n_targ,
                "n_markers": n_markers,
                "n_typed": n_typed,
                "gl_cov": gl_cov,
                "seed": seed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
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


def oracle_files_present(cache_dir: Path, oracle_map: dict[str, Any]) -> bool:
    s1_entry = oracle_map.get("s1_t10")
    if BEAGLE5_JAR.exists():
        if not s1_entry:
            return False
        if s1_entry.get("ok") and not (cache_dir / "s1_medium" / "java_t10.vcf.gz").exists():
            return False
        s2_entry = oracle_map.get("s2_t10")
        if not s2_entry:
            return False
        if s2_entry.get("ok") and not (cache_dir / "s2_flagship" / "java_t10.vcf.gz").exists():
            return False
    if BEAGLE4_JAR.exists():
        s4_entry = oracle_map.get("s4_gl")
        if not s4_entry:
            return False
        if s4_entry.get("ok") and not (cache_dir / "s4_gl" / "java4_gl.vcf.gz").exists():
            return False
    return True


def fmt_prof_val(prof: dict[str, float], key: str) -> str:
    v = prof.get(key)
    if v is None:
        return "-"
    return f"{v:.2f}"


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
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "target" / "bench_cache",
        help="Directory for cached synthetic datasets and oracle baselines.",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=REPO_ROOT / "target" / "release",
        help="Directory containing release binaries (beaglers, gen_synth_cohort, fast_parity).",
    )
    parser.add_argument(
        "--reuse-oracle",
        action="store_true",
        help="Reuse cached oracle_baseline.json and Java oracle outputs if present.",
    )
    parser.add_argument(
        "--force-oracle",
        action="store_true",
        help="Force re-running Java oracle baselines even if oracle_baseline.json exists.",
    )
    parser.add_argument(
        "--clean-cache",
        action="store_true",
        help="Delete --cache-dir contents before running.",
    )
    args = parser.parse_args()
    smoke: bool = args.smoke
    bin_dir: Path = args.bin_dir.resolve()

    if not args.skip_build:
        beaglers_bin, gen_bin, fast_parity_bin = build_binaries(smoke, bin_dir)
    else:
        beaglers_bin = bin_dir / "beaglers"
        gen_bin = (
            bin_dir / "examples" / "gen_synth_cohort"
            if (bin_dir / "examples" / "gen_synth_cohort").exists()
            else bin_dir / "gen_synth_cohort"
        )
        fast_parity_bin = (
            bin_dir / "examples" / "fast_parity"
            if (bin_dir / "examples" / "fast_parity").exists()
            else bin_dir / "fast_parity"
        )

    max_threads = 2 if smoke else 10
    bench_env = dict(os.environ, RAYON_NUM_THREADS=str(max_threads))
    tmp_root = pick_temp_dir(smoke)

    if smoke:
        cache_dir = tmp_root / "cache"
    else:
        cache_dir = args.cache_dir.resolve()
        if args.clean_cache and cache_dir.exists():
            print(f"==> Cleaning cache dir: {cache_dir}", flush=True)
            shutil.rmtree(cache_dir, ignore_errors=True)

    free_bytes = print_disk_space(cache_dir)
    print(f"==> Free disk space at {cache_dir}: {free_bytes / (1024**3):.2f} GiB", flush=True)

    oracle_json_path = cache_dir / "oracle_baseline.json"
    oracle_data: dict[str, Any] = {}
    can_reuse_oracle = (
        not smoke
        and not args.force_oracle
        and oracle_json_path.exists()
    )
    if can_reuse_oracle:
        try:
            loaded = json.loads(oracle_json_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and oracle_files_present(cache_dir, loaded):
                oracle_data = loaded
                print(f"==> Reusing cached Java oracle baseline: {oracle_json_path}", flush=True)
            else:
                can_reuse_oracle = False
        except (OSError, json.JSONDecodeError):
            can_reuse_oracle = False

    if args.reuse_oracle and not smoke and not can_reuse_oracle:
        print(
            "==> Warning: --reuse-oracle specified but complete oracle_baseline.json not found; running Java oracle once.",
            flush=True,
        )

    results: list[dict[str, Any]] = []
    oracle_updated = False

    try:
        # ------------------------------------------------------------------
        # Scenario 1: Medium 1-vs-10-core scaling
        # ------------------------------------------------------------------
        s1_dir = cache_dir / "s1_medium"
        s1_bref3 = ensure_dataset(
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

        j_s1_t10 = s1_dir / "java_t10"
        if BEAGLE5_JAR.exists():
            if can_reuse_oracle:
                if "s1_t1" in oracle_data:
                    results.append(oracle_data["s1_t1"])
                if "s1_t10" in oracle_data:
                    results.append(oracle_data["s1_t10"])
            else:
                if not smoke:
                    j_s1_t1 = tmp_root / "j_s1_t1"
                    res_j1 = run_timed(
                        "S1 Beagle 5.5 (t=1)",
                        [
                            *java_base_args(smoke, "12g"),
                            "-jar",
                            str(BEAGLE5_JAR),
                            f"gt={s1_gt}",
                            f"ref={s1_ref}",
                            f"map={s1_map}",
                            "nthreads=1",
                            f"out={j_s1_t1}",
                        ],
                        env=bench_env,
                        detect_oom=True,
                    )
                    cleanup_prefix(j_s1_t1)
                    results.append(res_j1)
                    oracle_data["s1_t1"] = res_j1

                res_j10 = run_timed(
                    f"S1 Beagle 5.5 (t={max_threads})",
                    [
                        *java_base_args(smoke, "12g"),
                        "-jar",
                        str(BEAGLE5_JAR),
                        f"gt={s1_gt}",
                        f"ref={s1_ref}",
                        f"map={s1_map}",
                        f"nthreads={max_threads}",
                        f"out={j_s1_t10}",
                    ],
                    env=bench_env,
                    detect_oom=True,
                )
                if not res_j10["ok"]:
                    cleanup_prefix(j_s1_t10)
                results.append(res_j10)
                oracle_data["s1_t10"] = res_j10
                oracle_updated = True

        s1_out_dir = tmp_root / "s1_out"
        s1_out_dir.mkdir(parents=True, exist_ok=True)
        r_s1_t10 = s1_out_dir / "rs_vcf_t10"
        r_s1_t1 = s1_out_dir / "rs_vcf_t1"
        r_s1_bed = s1_out_dir / "rs_bed_t10"
        r_s1_pgen = s1_out_dir / "rs_pgen_t10"
        r_s1_exact = s1_out_dir / "rs_exact_t10"
        s1_java_vcf = Path(f"{j_s1_t10}.vcf.gz")
        s1_ref_vcf = s1_java_vcf if s1_java_vcf.exists() else Path(f"{r_s1_t10}.vcf.gz")

        s1_runs = [
            (
                f"S1 beaglers VCF (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--gt",
                    str(s1_gt),
                    "--ref",
                    str(s1_ref),
                    "--map",
                    str(s1_map),
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s1_t10),
                ],
                r_s1_t10,
                Path(f"{r_s1_t10}.vcf.gz"),
                s1_java_vcf if s1_java_vcf.exists() else None,
                False,  # retain until S1 parity checks finish
            ),
        ]
        if not smoke:
            s1_runs.append((
                "S1 beaglers VCF (t=1)",
                [
                    str(beaglers_bin),
                    "--gt",
                    str(s1_gt),
                    "--ref",
                    str(s1_ref),
                    "--map",
                    str(s1_map),
                    "--threads",
                    "1",
                    "--profile",
                    "--out",
                    str(r_s1_t1),
                ],
                r_s1_t1,
                Path(f"{r_s1_t1}.vcf.gz"),
                s1_ref_vcf,
                True,
            ))
        s1_runs.extend([
            (
                f"S1 beaglers BED->BED (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--bed",
                    str(s1_bed),
                    "--ref",
                    str(s1_ref),
                    "--map",
                    str(s1_map),
                    "--out-format",
                    "bed",
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s1_bed),
                ],
                r_s1_bed,
                s1_out_dir / "rs_bed_t10.bed",
                s1_ref_vcf,
                True,
            ),
            (
                f"S1 beaglers BED->PGEN 0x10 (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--bed",
                    str(s1_bed),
                    "--ref",
                    str(s1_ref),
                    "--map",
                    str(s1_map),
                    "--out-format",
                    "pgen",
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s1_pgen),
                ],
                r_s1_pgen,
                None,
                None,
                True,
            ),
            (
                f"S1 beaglers --exact VCF (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--gt",
                    str(s1_gt),
                    "--ref",
                    str(s1_ref),
                    "--map",
                    str(s1_map),
                    "--exact",
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s1_exact),
                ],
                r_s1_exact,
                s1_out_dir / "rs_exact_t10.vcf.gz",
                s1_ref_vcf,
                True,
            ),
        ])

        for label, cmd, prefix_p, cand_p, ref_p, del_now in s1_runs:
            res = run_timed(label, cmd, env=bench_env, parse_profile=True)
            if res["ok"] and cand_p is not None and ref_p is not None and ref_p.exists():
                res["parity"] = run_parity(fast_parity_bin, cand_p, ref_p, env=bench_env)
                res["is_bed_parity"] = cand_p.suffix == ".bed"
            if del_now:
                cleanup_prefix(prefix_p)
            results.append(res)
        cleanup_prefix(r_s1_t10)
        shutil.rmtree(s1_out_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Scenario 2: Large Flagship 10-core
        # ------------------------------------------------------------------
        s2_dir = cache_dir / "s2_flagship"
        s2_bref3 = ensure_dataset(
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
            if can_reuse_oracle:
                if "s2_t10" in oracle_data:
                    results.append(oracle_data["s2_t10"])
            else:
                res_j2 = run_timed(
                    f"S2 Beagle 5.5 -Xmx14g (t={max_threads})",
                    [
                        *java_base_args(smoke, "14g"),
                        "-jar",
                        str(BEAGLE5_JAR),
                        f"gt={s2_gt}",
                        f"ref={s2_ref}",
                        f"map={s2_map}",
                        f"nthreads={max_threads}",
                        f"out={j_s2_t10}",
                    ],
                    env=bench_env,
                    detect_oom=True,
                )
                if res_j2["status"] == "OOM":
                    res_j2["status"] = "OOM (>14 GiB)"
                    cleanup_prefix(j_s2_t10)
                elif not res_j2["ok"]:
                    cleanup_prefix(j_s2_t10)
                results.append(res_j2)
                oracle_data["s2_t10"] = res_j2
                oracle_updated = True

        s2_out_dir = tmp_root / "s2_out"
        s2_out_dir.mkdir(parents=True, exist_ok=True)
        r_s2_vcf = s2_out_dir / "rs_vcf"
        r_s2_bed = s2_out_dir / "rs_bed"
        r_s2_pgen = s2_out_dir / "rs_pgen"
        r_s2_chunk = s2_out_dir / "rs_bed_chunk"
        s2_runs = [
            (
                f"S2 beaglers VCF (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--gt",
                    str(s2_gt),
                    "--ref",
                    str(s2_ref),
                    "--map",
                    str(s2_map),
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s2_vcf),
                ],
                r_s2_vcf,
                Path(f"{r_s2_vcf}.vcf.gz"),
                Path(f"{j_s2_t10}.vcf.gz"),
                False,  # retain until chunked parity check finishes
            ),
            (
                f"S2 beaglers BED->BED (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--bed",
                    str(s2_bed),
                    "--ref",
                    str(s2_ref),
                    "--map",
                    str(s2_map),
                    "--out-format",
                    "bed",
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s2_bed),
                ],
                r_s2_bed,
                Path(f"{r_s2_bed}.bed"),
                Path(f"{j_s2_t10}.vcf.gz"),
                True,
            ),
            (
                f"S2 beaglers BED->PGEN 0x10 (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--bed",
                    str(s2_bed),
                    "--ref",
                    str(s2_ref),
                    "--map",
                    str(s2_map),
                    "--out-format",
                    "pgen",
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s2_pgen),
                ],
                r_s2_pgen,
                None,
                None,
                True,
            ),
            (
                f"S2 beaglers --sample-chunk {chunk_s2} BED->BED (t={max_threads})",
                [
                    str(beaglers_bin),
                    "--bed",
                    str(s2_bed),
                    "--ref",
                    str(s2_ref),
                    "--map",
                    str(s2_map),
                    "--out-format",
                    "bed",
                    "--sample-chunk",
                    str(chunk_s2),
                    "--threads",
                    str(max_threads),
                    "--profile",
                    "--out",
                    str(r_s2_chunk),
                ],
                r_s2_chunk,
                Path(f"{r_s2_chunk}.bed"),
                Path(f"{r_s2_vcf}.vcf.gz"),
                True,
            ),
        ]
        for label, cmd, prefix_p, cand_p, ref_p, del_now in s2_runs:
            res = run_timed(label, cmd, env=bench_env, parse_profile=True)
            if res["ok"] and cand_p is not None and ref_p is not None and ref_p.exists():
                res["parity"] = run_parity(fast_parity_bin, cand_p, ref_p, env=bench_env)
                res["is_bed_parity"] = cand_p.suffix == ".bed"
            if del_now:
                cleanup_prefix(prefix_p)
            results.append(res)
        cleanup_prefix(r_s2_vcf)
        shutil.rmtree(s2_out_dir, ignore_errors=True)

        # ------------------------------------------------------------------
        # Scenario 3: Biobank Chunked Stress
        # ------------------------------------------------------------------
        free_now = shutil.disk_usage(cache_dir).free
        s3_ephemeral = smoke or (free_now < S3_CACHE_MIN_FREE_BYTES and not (cache_dir / "s3_biobank" / ".dataset_ready.json").exists())
        s3_dir = (tmp_root / "s3_biobank") if s3_ephemeral else (cache_dir / "s3_biobank")
        if s3_ephemeral and not smoke:
            print(
                f"==> Free space {free_now / (1024**3):.2f} GiB < 15 GiB; generating s3_biobank ephemerally",
                flush=True,
            )
        s3_bref3 = ensure_dataset(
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
        s3_out = tmp_root / "s3_out" / "rs_biobank"
        s3_out.parent.mkdir(parents=True, exist_ok=True)
        res_s3 = run_timed(
            f"S3 Biobank --sample-chunk {chunk_s3} BED->BED (t={max_threads})",
            [
                str(beaglers_bin),
                "--bed",
                str(s3_dir / "targ_plink"),
                "--ref",
                str(s3_ref),
                "--map",
                str(s3_dir / "genetic.map"),
                "--out-format",
                "bed",
                "--sample-chunk",
                str(chunk_s3),
                "--threads",
                str(max_threads),
                "--profile",
                "--out",
                str(s3_out),
            ],
            env=bench_env,
            parse_profile=True,
        )
        cleanup_prefix(s3_out)
        shutil.rmtree(s3_out.parent, ignore_errors=True)
        if s3_ephemeral:
            shutil.rmtree(s3_dir, ignore_errors=True)
        results.append(res_s3)

        # ------------------------------------------------------------------
        # Scenario 4: Low-Coverage GL 10-core
        # ------------------------------------------------------------------
        s4_dir = cache_dir / "s4_gl"
        s4_bref3 = ensure_dataset(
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
            if can_reuse_oracle:
                if "s4_gl" in oracle_data:
                    results.append(oracle_data["s4_gl"])
            else:
                res_j4 = run_timed(
                    f"S4 Beagle 4.1 GL -Xmx8g (t={max_threads})",
                    [
                        *java_base_args(smoke, "8g"),
                        "-jar",
                        str(BEAGLE4_JAR),
                        f"gl={s4_gl}",
                        f"ref={s4_dir / 'ref.vcf.gz'}",
                        f"map={s4_map}",
                        f"nthreads={max_threads}",
                        f"out={j_s4}",
                    ],
                    env=bench_env,
                    timeout=240,
                    detect_oom=True,
                )
                if not res_j4["ok"]:
                    cleanup_prefix(j_s4)
                results.append(res_j4)
                oracle_data["s4_gl"] = res_j4
                oracle_updated = True

        s4_out_dir = tmp_root / "s4_out"
        s4_out_dir.mkdir(parents=True, exist_ok=True)
        r_s4 = s4_out_dir / "rs_gl"
        res_r4 = run_timed(
            f"S4 beaglers --gl-ref-dag --sample-chunk {chunk_s4} (t={max_threads})",
            [
                str(beaglers_bin),
                "--gl",
                str(s4_gl),
                "--ref",
                str(s4_ref),
                "--map",
                str(s4_map),
                "--gl-ref-dag",
                "--sample-chunk",
                str(chunk_s4),
                "--threads",
                str(max_threads),
                "--profile",
                "--out",
                str(r_s4),
            ],
            env=bench_env,
            parse_profile=True,
        )
        if res_r4["ok"] and Path(f"{j_s4}.vcf.gz").exists():
            res_r4["parity"] = run_parity(
                fast_parity_bin,
                Path(f"{r_s4}.vcf.gz"),
                Path(f"{j_s4}.vcf.gz"),
                env=bench_env,
            )
        cleanup_prefix(r_s4)
        shutil.rmtree(s4_out_dir, ignore_errors=True)
        results.append(res_r4)

        if not smoke and oracle_updated:
            oracle_json_path.write_text(
                json.dumps(oracle_data, indent=2) + "\n", encoding="utf-8"
            )
            print(f"==> Saved Java oracle baseline to {oracle_json_path}", flush=True)

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Write target/bench_10core_results.{json,md}
    target_dir = REPO_ROOT / "target"
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "bench_10core_results.json"
    md_path = target_dir / "bench_10core_results.md"

    payload = {
        "smoke": smoke,
        "max_threads": max_threads,
        "cache_dir": str(cache_dir),
        "results": results,
    }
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

    prof_rows = [r for r in results if r.get("profile")]
    if prof_rows:
        lines.extend([
            "",
            "## Subsystem Wall-Clock Profile (`--profile`, seconds)",
            "",
            "| Run | Total | Read | Phase Init | PBWT IBS | EM | States | Baum | Stage2 | Imp Setup | Imp Baum | Imp Emit | Write | GL DAG | GL Baum |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in prof_rows:
            p = r["profile"]
            lines.append(
                f"| {r['label']} "
                f"| {fmt_prof_val(p, 'total_s')} "
                f"| {fmt_prof_val(p, 'window_read_s')} "
                f"| {fmt_prof_val(p, 'phase_init_s')} "
                f"| {fmt_prof_val(p, 'phase_pbwt_ibs_s')} "
                f"| {fmt_prof_val(p, 'phase_em_s')} "
                f"| {fmt_prof_val(p, 'phase_states_s')} "
                f"| {fmt_prof_val(p, 'phase_baum_s')} "
                f"| {fmt_prof_val(p, 'phase_stage2_s')} "
                f"| {fmt_prof_val(p, 'imp_setup_s')} "
                f"| {fmt_prof_val(p, 'imp_baum_s')} "
                f"| {fmt_prof_val(p, 'imp_emit_s')} "
                f"| {fmt_prof_val(p, 'output_write_s')} "
                f"| {fmt_prof_val(p, 'gl_dag_s')} "
                f"| {fmt_prof_val(p, 'gl_baum_s')} |"
            )

    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
