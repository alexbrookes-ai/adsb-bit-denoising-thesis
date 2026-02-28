#!/usr/bin/env python3
"""
experiments/exp1_cnn_temporal_then_bitlocal.py
----------------------------------------------------------------------
EXP1: CNN "temporal then bit-local" (fixed depth=5, T=257) + repeats.

CRITICAL FIX (2026-02-27):
- When writing override.json, DO NOT clobber the whole `paths:` dict.
  If you set override["paths"] = {...out_root...} and exp_runner merges shallowly,
  you erase noise_dir/clean_dir and the runner falls back to data/noise,data/clean.

This script ALWAYS includes:
  paths.noise_dir
  paths.clean_dir
in the override.

Design:
- Block 1: kernel=(9,1)
- Blocks 2-5: kernel=(3,3)
- Strides time-only: [3,3,3,1,1]
- Pooling: center_flatten
- Loss: bce_ieee_weighted

Outputs:
  <out_root_rel>/rep0/s1337/...
  <out_root_rel>/rep1/s1338/...
  ...

Writes:
  <out_root_rel>/exp1_temporal_then_bitlocal_runs.csv
  <out_root_rel>/exp1_temporal_then_bitlocal_by_seed.csv
----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RUNNER_PATH = Path("experiments/exp_runner.py")
RUNNER_CONFIG_FLAG = "--config"
RUNNER_OVERRIDE_FLAG = "--config_override"

EVAL_CSV_NAME = "eval_per_ber.csv"
DEFAULT_METRIC = "mean_rmse_trim5"
FORCED_RECON_LOSS = "bce_ieee_weighted"

# Fixed architecture knobs
DEPTH = 5
KERNEL_TIME = [9, 3, 3, 3, 3]
KERNEL_BITS = [1, 3, 3, 3, 3]
STRIDES_TIME = [3, 3, 3, 1, 1]
POOLING = "center_flatten"
CENTER_POOL_WIDTH = 1


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def find_file_recursive(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None


def parse_eval_csv(eval_csv: Path, metric: str) -> Tuple[Optional[float], Optional[int]]:
    try:
        vals: List[float] = []
        with eval_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                if metric not in r:
                    continue
                try:
                    vals.append(float(r[metric]))
                except Exception:
                    continue
        if not vals:
            return None, 0
        return sum(vals) / float(len(vals)), len(vals)
    except Exception:
        return None, None


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _std(xs: List[float]) -> Optional[float]:
    xs = [float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(float(x))]
    n = len(xs)
    if n < 2:
        return 0.0 if n == 1 else None
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / (n - 1)
    return float(v**0.5)


def _glob_any(root: Path, patterns: List[str]) -> List[Path]:
    out: List[Path] = []
    for pat in patterns:
        out.extend(list(root.rglob(pat)))
    out = [p for p in out if p.is_file()]
    out = sorted(set(out), key=lambda p: str(p))
    return out


def preflight_data_dirs(noise_dir: Path, clean_dir: Path) -> None:
    if not noise_dir.exists():
        raise FileNotFoundError(f"[PREFLIGHT] noise_dir does not exist: {noise_dir}")
    if not clean_dir.exists():
        raise FileNotFoundError(f"[PREFLIGHT] clean_dir does not exist: {clean_dir}")

    # Heuristic: your noise files are BER-tagged; commonly NPZ like *_BER10.npz
    noise_hits = _glob_any(noise_dir, ["*BER*.npz", "*BER*.csv", "*BER*.csv.gz", "*BER*.gz"])
    if not noise_hits:
        # Print a hint of what's actually in there
        sample = _glob_any(noise_dir, ["*.npz", "*.csv", "*.csv.gz", "*.gz"])[:20]
        sample_str = "\n    " + "\n    ".join(str(p) for p in sample) if sample else " (no candidate files found)"
        raise FileNotFoundError(
            f"[PREFLIGHT] No BER-tagged noise files found under: {noise_dir}\n"
            f"[PREFLIGHT] Expected patterns like *BER*.npz\n"
            f"[PREFLIGHT] Sample files:{sample_str}"
        )

    clean_hits = _glob_any(clean_dir, ["*.npz", "*.csv", "*.csv.gz", "*.gz"])
    if not clean_hits:
        raise FileNotFoundError(f"[PREFLIGHT] No clean files found under: {clean_dir}")

    print(f"[PREFLIGHT] noise_dir OK: {noise_dir}  (BER-tagged hits={len(noise_hits)})", flush=True)
    print(f"[PREFLIGHT] clean_dir OK: {clean_dir}  (hits={len(clean_hits)})", flush=True)


@dataclass
class RunResult:
    rep: int
    seed: int
    out_dir: str
    status: str
    elapsed_s: float
    metric: str
    overall_mean: Optional[float]
    n_rows_used: Optional[int]
    eval_csv: str


def run_one(
    *,
    base_yaml: Path,
    rep_dir: Path,
    rep_idx: int,
    seed: int,
    metric: str,
    gpus: Optional[str],
    runner_args: List[str],
) -> RunResult:
    t0 = time.time()

    run_dir = rep_dir / f"s{seed}"
    safe_mkdir(run_dir)

    # IMPORTANT: include noise_dir/clean_dir INSIDE paths override to avoid clobber
    override: Dict[str, object] = {
        "seed": int(seed),
        "paths": {
            "out_root": str(run_dir),
            "out_root_rel": str(run_dir),

            # <<< CRITICAL FIX >>>
            "noise_dir": "data/Train_Validation",
            "clean_dir": "data/Clean",
        },

        # common mirrors / legacy keys (schema drift)
        "noise_dir": "data/Train_Validation",
        "clean_dir": "data/Clean",

        "encoder": {
            "cnn_depth": int(DEPTH),
            "cnn_kernel_time_per_block": [int(x) for x in KERNEL_TIME],
            "cnn_kernel_bits_per_block": [int(x) for x in KERNEL_BITS],
            "cnn_strides_time": [int(x) for x in STRIDES_TIME],
            "pooling": str(POOLING),
            "center_pool_width": int(CENTER_POOL_WIDTH),
        },

        "loss": {"recon_type": FORCED_RECON_LOSS},
        "loss_recon_type": FORCED_RECON_LOSS,
        "recon_type": FORCED_RECON_LOSS,
    }

    # Preflight on the *actual* dirs we will pass
    preflight_data_dirs(
        noise_dir=Path("data/Train_Validation"),
        clean_dir=Path("data/Clean"),
    )

    override_path = run_dir / "override.json"
    override_path.write_text(json.dumps(override, indent=2), encoding="utf-8")

    env = os.environ.copy()
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpus)

    cmd = [
        sys.executable,
        str(RUNNER_PATH),
        RUNNER_CONFIG_FLAG,
        str(base_yaml),
        RUNNER_OVERRIDE_FLAG,
        str(override_path),
        *runner_args,
    ]

    log_path = run_dir / "runner_temporal_then_bitlocal.log"
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] cmd: {' '.join(cmd)}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] rep={rep_idx} seed={seed}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] FORCED recon loss: {FORCED_RECON_LOSS}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] depth={DEPTH}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] kernels: time={KERNEL_TIME} bits={KERNEL_BITS}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] strides_time={STRIDES_TIME}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] pooling={POOLING}\n")
            logf.write(f"[TEMPORAL_THEN_BITLOCAL] paths.noise_dir=data/Train_Validation  paths.clean_dir=data/Clean\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[TEMPORAL_THEN_BITLOCAL] EXCEPTION: {e}\n")

    elapsed = time.time() - t0
    status = "OK" if rc == 0 else f"FAIL(rc={rc})"

    eval_csv = find_file_recursive(run_dir, EVAL_CSV_NAME)
    overall_mean, n_rows = (None, None)
    eval_csv_str = ""
    if eval_csv is not None:
        overall_mean, n_rows = parse_eval_csv(eval_csv, metric=metric)
        eval_csv_str = str(eval_csv)

    return RunResult(
        rep=rep_idx,
        seed=seed,
        out_dir=str(run_dir),
        status=status,
        elapsed_s=elapsed,
        metric=metric,
        overall_mean=overall_mean,
        n_rows_used=n_rows,
        eval_csv=eval_csv_str,
    )


def write_runs_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp1_temporal_then_bitlocal_runs.csv"
    safe_mkdir(out_root)

    fieldnames = [
        "rep",
        "seed",
        "status",
        "elapsed_s",
        "metric",
        "overall_mean",
        "n_rows_used",
        "out_dir",
        "eval_csv",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow(
                {
                    "rep": r.rep,
                    "seed": r.seed,
                    "status": r.status,
                    "elapsed_s": f"{r.elapsed_s:.3f}",
                    "metric": r.metric,
                    "overall_mean": "" if r.overall_mean is None else f"{r.overall_mean:.6f}",
                    "n_rows_used": "" if r.n_rows_used is None else str(r.n_rows_used),
                    "out_dir": r.out_dir,
                    "eval_csv": r.eval_csv,
                }
            )
    return out_csv


def write_agg_by_seed_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp1_temporal_then_bitlocal_by_seed.csv"
    safe_mkdir(out_root)

    seeds = sorted({r.seed for r in results})
    fieldnames = [
        "seed",
        "metric",
        "n_runs",
        "n_ok",
        "n_fail",
        "mean_overall_mean",
        "std_overall_mean",
        "min_overall_mean",
        "max_overall_mean",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for s in seeds:
            rs = [r for r in results if r.seed == s]
            ok = [
                r for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]  # type: ignore[arg-type]

            row = {
                "seed": s,
                "metric": ok[0].metric if ok else (rs[0].metric if rs else DEFAULT_METRIC),
                "n_runs": len(rs),
                "n_ok": len(ok),
                "n_fail": len(rs) - len(ok),
                "mean_overall_mean": "" if not xs else f"{_mean(xs):.6f}",
                "std_overall_mean": "" if not xs else f"{_std(xs):.6f}",
                "min_overall_mean": "" if not xs else f"{min(xs):.6f}",
                "max_overall_mean": "" if not xs else f"{max(xs):.6f}",
            }
            w.writerow(row)

    return out_csv


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--base_yaml", type=str, required=True)
    ap.add_argument("--out_root_rel", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC)
    ap.add_argument("--gpus", type=str, default=None)

    ap.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Args after `--` are forwarded to exp_runner.py",
    )
    args = ap.parse_args()

    base_yaml = Path(args.base_yaml)
    out_root = Path(args.out_root_rel)
    safe_mkdir(out_root)

    if not RUNNER_PATH.exists():
        print(f"[TEMPORAL_THEN_BITLOCAL] ERROR: cannot find {RUNNER_PATH}", flush=True)
        return 2
    if not base_yaml.exists():
        print(f"[TEMPORAL_THEN_BITLOCAL] ERROR: cannot find base_yaml={base_yaml}", flush=True)
        return 2

    repeats = max(1, int(args.repeats))

    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    print(f"[TEMPORAL_THEN_BITLOCAL] base_yaml={base_yaml}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] out_root={out_root}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] repeats={repeats} seed0={args.seed}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] depth={DEPTH}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] kernels: time={KERNEL_TIME} bits={KERNEL_BITS}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] strides_time={STRIDES_TIME}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] pooling={POOLING}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] FORCING recon loss: {FORCED_RECON_LOSS}", flush=True)
    if runner_args:
        print(f"[TEMPORAL_THEN_BITLOCAL] forwarding runner args: {' '.join(runner_args)}", flush=True)

    results: List[RunResult] = []

    for rep in range(repeats):
        rep_seed = int(args.seed) + rep
        rep_dir = out_root / f"rep{rep}"
        safe_mkdir(rep_dir)

        print(f"[TEMPORAL_THEN_BITLOCAL] =====================", flush=True)
        print(f"[TEMPORAL_THEN_BITLOCAL] Repeat {rep+1}/{repeats} seed={rep_seed} out={rep_dir}", flush=True)
        print(f"[TEMPORAL_THEN_BITLOCAL] =====================", flush=True)

        rr = run_one(
            base_yaml=base_yaml,
            rep_dir=rep_dir,
            rep_idx=rep,
            seed=rep_seed,
            metric=str(args.metric),
            gpus=args.gpus,
            runner_args=runner_args,
        )
        results.append(rr)
        print(
            f"[TEMPORAL_THEN_BITLOCAL] rep={rr.rep} status={rr.status} overall_mean={rr.overall_mean} out={rr.out_dir}",
            flush=True,
        )

    runs_csv = write_runs_csv(out_root, results)
    by_seed_csv = write_agg_by_seed_csv(out_root, results)
    print(f"[TEMPORAL_THEN_BITLOCAL] Wrote runs summary: {runs_csv}", flush=True)
    print(f"[TEMPORAL_THEN_BITLOCAL] Wrote aggregate by seed: {by_seed_csv}", flush=True)

    if any(r.status.startswith("FAIL") for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())