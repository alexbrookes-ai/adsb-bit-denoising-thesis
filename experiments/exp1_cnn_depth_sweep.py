#!/usr/bin/env python3
"""
experiments/exp1_cnn_depth_sweep.py
----------------------------------------------------------------------
EXP1: CNN DEPTH SWEEP (depth-only ablation) + force recon loss:
  loss.recon_type = "bce_ieee_weighted"

What this script does:
- Uses an existing base YAML (your CNN rev H config) and runs exp_runner.py
  multiple times, varying ONLY encoder depth (and matching strides/filters length).
- Supports repeats (seed offsets): --repeats N
    seeds used = seed + rep_idx
- Organizes outputs by repeat:
    <out_root_rel>/rep0/ depth{d}_s{seed}/ ...
    <out_root_rel>/rep1/ depth{d}_s{seed+1}/ ...
    ...
- Writes summary CSVs AFTER completion:
    1) <out_root_rel>/exp1_cnn_depth_sweep_runs.csv      (one row per run)
    2) <out_root_rel>/exp1_cnn_depth_sweep_by_depth.csv  (aggregate over repeats per depth)
    3) <out_root_rel>/exp1_cnn_depth_sweep_by_seed.csv   (optional: aggregate over depths per seed)
  (You can disable some with flags.)

IMPORTANT FIXES kept:
1) Correct runner override flag:
     exp_runner.py expects --config_override (NOT --override_json).
2) Robust passthrough args:
     Any args AFTER `--` are forwarded to exp_runner.py verbatim.

Examples:
  # Smoke sweep (depths 2/4, 1 repeat)
  python3 experiments/exp1_cnn_depth_sweep.py \
    --base_yaml experiments/configs/cnn.yaml \
    --out_root_rel results/exp1/cnn_depth_sweep_smoke \
    --depths 2 4 \
    --seed 1337 \
    --repeats 1 \
    --gpus 0 \
    -- \
      --epochs 1 \
      --max_train_windows 128 \
      --train_files_per_ber 2 \
      --val_files_per_ber 1 \
      --eval_n_per_ber 1

  # Full (exp0-like conditions, 5 repeats)
  python3 experiments/exp1_cnn_depth_sweep.py \
    --base_yaml experiments/configs/cnn.yaml \
    --out_root_rel results/exp1/cnn_depth_sweep_full_bce_ieee_weighted \
    --depths 2 3 4 5 \
    --seed 1337 \
    --repeats 5 \
    --gpus 0 \
    -- \
      --epochs 5000 \
      --batch_size 32 \
      --max_train_windows 512 \
      --train_files_per_ber 32 \
      --val_files_per_ber 16 \
      --eval_n_per_ber 100 \
      --early_stop_patience 100
----------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Adjust these if needed
# -----------------------------
RUNNER_PATH = Path("experiments/exp_runner.py")
RUNNER_CONFIG_FLAG = "--config"
RUNNER_OVERRIDE_FLAG = "--config_override"  # per exp_runner --help

EVAL_CSV_NAME = "eval_per_ber.csv"
DEFAULT_METRIC = "mean_rmse_trim5"
FORCED_RECON_LOSS = "bce_ieee_weighted"


# -----------------------------
# Depth schedules
# -----------------------------
def default_strides_for_depth(depth: int) -> List[int]:
    """
    Gentle compression schedule (matches your intent):
      depth=2 -> [2,2]         (257->65)
      depth=3 -> [2,2,2]       (257->33)
      depth=4 -> [2,2,2,2]     (257->17)
      depth=5 -> [2,2,2,2,1]   (keep ~17, add depth without more downsample)
    """
    if depth <= 1:
        return [1]
    if depth == 2:
        return [2, 2]
    if depth == 3:
        return [2, 2, 2]
    if depth == 4:
        return [2, 2, 2, 2]
    return [2, 2, 2, 2] + [1] * (depth - 4)


def adjust_filters_for_depth(base_filters: List[int], depth: int) -> List[int]:
    """
    Make cnn_filters list match depth:
      - truncate if too long
      - extend by repeating last value if too short
    """
    if not base_filters:
        return []
    if len(base_filters) >= depth:
        return base_filters[:depth]
    return base_filters + [base_filters[-1]] * (depth - len(base_filters))


# -----------------------------
# Helpers
# -----------------------------
def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_yaml_shallow_for_cnn_filters(yaml_path: Path) -> List[int]:
    """
    Light parse to extract:
      cnn_filters: [..]
    Returns [] if not found.
    """
    txt = yaml_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"cnn_filters:\s*\[([^\]]+)\]", txt)
    if not m:
        return []
    items: List[int] = []
    for part in m.group(1).split(","):
        part = part.strip()
        if part:
            try:
                items.append(int(part))
            except Exception:
                pass
    return items


def find_file_recursive(root: Path, filename: str) -> Optional[Path]:
    for p in root.rglob(filename):
        if p.is_file():
            return p
    return None


def parse_eval_csv(eval_csv: Path, metric: str) -> Tuple[Optional[float], Optional[int]]:
    """
    Returns (overall_mean, n_rows_used) where overall_mean is mean(metric) over rows.
    """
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


@dataclass
class RunResult:
    rep: int
    depth: int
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
    depth: int,
    seed: int,
    metric: str,
    gpus: Optional[str],
    base_filters: List[int],
    runner_args: List[str],
) -> RunResult:
    t0 = time.time()

    run_name = f"depth{depth}_s{seed}"
    run_dir = rep_dir / run_name
    safe_mkdir(run_dir)

    strides = default_strides_for_depth(depth)
    filters = adjust_filters_for_depth(base_filters, depth) if base_filters else []

    # IMPORTANT: force bce_ieee_weighted (multiple alias keys to avoid schema drift)
    override: Dict[str, object] = {
        "seed": int(seed),
        "paths": {
            "out_root": str(run_dir),
            "out_root_rel": str(run_dir),
        },
        "encoder": {
            "cnn_depth": int(depth),
            "cnn_strides_time": [int(x) for x in strides],
        },
        "loss": {
            "recon_type": FORCED_RECON_LOSS,
        },
        # common mirrors / legacy keys seen in some configs
        "loss_recon_type": FORCED_RECON_LOSS,
        "recon_type": FORCED_RECON_LOSS,
    }
    if filters:
        override["encoder"]["cnn_filters"] = [int(x) for x in filters]  # type: ignore[index]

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
    ] + list(runner_args)

    log_path = run_dir / "runner_depth_sweep.log"
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[DEPTH_SWEEP] cmd: {' '.join(cmd)}\n")
            logf.write(f"[DEPTH_SWEEP] rep={rep_idx} depth={depth} seed={seed}\n")
            logf.write(f"[DEPTH_SWEEP] FORCED recon loss: {FORCED_RECON_LOSS}\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[DEPTH_SWEEP] EXCEPTION: {e}\n")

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
        depth=depth,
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
    out_csv = out_root / "exp1_cnn_depth_sweep_runs.csv"
    safe_mkdir(out_root)

    fieldnames = [
        "rep",
        "depth",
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
                    "depth": r.depth,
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


def write_agg_by_depth_csv(out_root: Path, results: List[RunResult]) -> Path:
    """
    Aggregates over repeats for each depth.
    Includes OK-only stats and also counts failures.
    """
    out_csv = out_root / "exp1_cnn_depth_sweep_by_depth.csv"
    safe_mkdir(out_root)

    depths = sorted({r.depth for r in results})
    fieldnames = [
        "depth",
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

        for d in depths:
            rs = [r for r in results if r.depth == d]
            ok = [r for r in rs if r.status == "OK" and r.overall_mean is not None and math.isfinite(float(r.overall_mean))]
            xs = [float(r.overall_mean) for r in ok]  # type: ignore[arg-type]

            row = {
                "depth": d,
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


def write_agg_by_seed_csv(out_root: Path, results: List[RunResult]) -> Path:
    """
    Optional: aggregates over depths for each seed (useful to spot "bad seed" runs).
    """
    out_csv = out_root / "exp1_cnn_depth_sweep_by_seed.csv"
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
            ok = [r for r in rs if r.status == "OK" and r.overall_mean is not None and math.isfinite(float(r.overall_mean))]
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
    ap.add_argument("--base_yaml", type=str, required=True, help="Your existing CNN YAML (rev H).")
    ap.add_argument("--out_root_rel", type=str, required=True, help="Where to place sweep outputs.")
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 3, 4, 5], help="Depth values to test.")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed (rep i uses seed+i).")
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (seed offsets).")
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Column in eval_per_ber.csv to average.")
    ap.add_argument("--gpus", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1').")
    ap.add_argument(
        "--write_by_seed_csv",
        action="store_true",
        help="Also write exp1_cnn_depth_sweep_by_seed.csv (aggregate over depths per seed).",
    )

    # Robust passthrough: everything after `--` goes to exp_runner.py
    ap.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Args after `--` are forwarded to exp_runner.py (e.g., --epochs 1 ...)",
    )

    args = ap.parse_args()

    base_yaml = Path(args.base_yaml)
    out_root = Path(args.out_root_rel)
    safe_mkdir(out_root)

    if not RUNNER_PATH.exists():
        print(f"[DEPTH_SWEEP] ERROR: cannot find {RUNNER_PATH}", flush=True)
        return 2
    if not base_yaml.exists():
        print(f"[DEPTH_SWEEP] ERROR: cannot find base_yaml={base_yaml}", flush=True)
        return 2

    repeats = int(args.repeats)
    repeats = max(1, repeats)

    # Drop leading '--' if present
    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    base_filters = read_yaml_shallow_for_cnn_filters(base_yaml)
    if base_filters:
        print(f"[DEPTH_SWEEP] base cnn_filters from yaml: {base_filters}", flush=True)
    else:
        print("[DEPTH_SWEEP] base cnn_filters not found; relying on encoder_factory auto-ramp.", flush=True)

    print(f"[DEPTH_SWEEP] FORCING recon loss: {FORCED_RECON_LOSS}", flush=True)
    if runner_args:
        print(f"[DEPTH_SWEEP] forwarding runner args: {' '.join(runner_args)}", flush=True)

    results: List[RunResult] = []

    for rep in range(repeats):
        rep_seed = int(args.seed) + rep
        rep_dir = out_root / f"rep{rep}"
        safe_mkdir(rep_dir)

        print(f"[DEPTH_SWEEP] =====================", flush=True)
        print(f"[DEPTH_SWEEP] Repeat {rep+1}/{repeats}  seed={rep_seed}  out={rep_dir}", flush=True)
        print(f"[DEPTH_SWEEP] =====================", flush=True)

        for d in args.depths:
            d = int(d)
            print(f"[DEPTH_SWEEP] Running rep={rep} depth={d} seed={rep_seed} ...", flush=True)
            rr = run_one(
                base_yaml=base_yaml,
                rep_dir=rep_dir,
                rep_idx=rep,
                depth=d,
                seed=rep_seed,
                metric=str(args.metric),
                gpus=args.gpus,
                base_filters=base_filters,
                runner_args=runner_args,
            )
            results.append(rr)
            print(
                f"[DEPTH_SWEEP] rep={rr.rep} depth={rr.depth} status={rr.status} overall_mean={rr.overall_mean} out={rr.out_dir}",
                flush=True,
            )

    # Write summaries AFTER completion (as requested)
    runs_csv = write_runs_csv(out_root, results)
    by_depth_csv = write_agg_by_depth_csv(out_root, results)
    by_seed_csv = None
    if bool(args.write_by_seed_csv):
        by_seed_csv = write_agg_by_seed_csv(out_root, results)

    print(f"[DEPTH_SWEEP] Wrote runs summary: {runs_csv}", flush=True)
    print(f"[DEPTH_SWEEP] Wrote aggregate by depth: {by_depth_csv}", flush=True)
    if by_seed_csv:
        print(f"[DEPTH_SWEEP] Wrote aggregate by seed: {by_seed_csv}", flush=True)

    if any(r.status.startswith("FAIL") for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())