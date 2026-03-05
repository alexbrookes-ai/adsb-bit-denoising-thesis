#!/usr/bin/env python3
"""
experiments/exp3_z_size_sweep.py
----------------------------------------------------------------------
EXP3: Latent size sweep (fixed encoder, fixed decoder set)

What this does:
- Keeps the SAME encoder setup as your Exp1/Exp2 convention:
    * encoder.type = "cnn"
    * cnn_depth = 5
    * cnn_strides_time = [2,2,2,2,1]
    * cnn_filters list length is matched to depth (read shallowly from base YAML if present)
- Sweeps ONLY:
    * latent size z_dim (e.g., 128/256/512)
    * decoder variants (default: mlp + deep_forest)
- Exp1-style operational behavior:
    * repeats -> seed offsets (seed + rep_idx)
    * each run is self-contained in its own folder by FORCING paths.out_root = run_dir
    * summary CSVs written AFTER completion:
        1) <out_root_rel>/exp3_z_size_sweep_runs.csv
        2) <out_root_rel>/exp3_z_size_sweep_by_decoder_z.csv
        3) <out_root_rel>/exp3_z_size_sweep_by_z.csv
        4) <out_root_rel>/exp3_z_size_sweep_by_decoder.csv
        5) <out_root_rel>/exp3_z_size_sweep_by_seed.csv (optional)

Usage examples:

  # Smoke
  python3 experiments/exp3_z_size_sweep.py \
    --base_yaml experiments/configs/cnn.yaml \
    --out_root_rel results/exp3/z_size_sweep_smoke \
    --z_dims 128 256 \
    --decoders mlp deep_forest \
    --seed 1337 --repeats 1 --gpus 0 \
    -- \
      --epochs 1 \
      --max_train_windows 128 \
      --train_files_per_ber 2 \
      --val_files_per_ber 1 \
      --eval_n_per_ber 1

  # Full (exp1-like conditions, 5 repeats, 2 GPUs)
  TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
  python3 experiments/exp3_z_size_sweep.py \
    --base_yaml experiments/configs/cnn.yaml \
    --out_root_rel results/exp3/z_size_sweep_full \
    --z_dims 128 256 512 \
    --decoders mlp deep_forest \
    --seed 1337 --repeats 5 --gpus 0,1 \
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
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Runner wiring (match exp1/exp2)
# -----------------------------
RUNNER_PATH = Path("experiments/exp_runner.py")
RUNNER_CONFIG_FLAG = "--config"
RUNNER_OVERRIDE_FLAG = "--config_override"

EVAL_CSV_NAME = "eval_per_ber.csv"
DEFAULT_METRIC = "mean_rmse_trim5"


# -----------------------------
# Fixed encoder target
# -----------------------------
FIXED_CNN_DEPTH = 5


# -----------------------------
# Exp1-style CNN helpers
# -----------------------------
def default_strides_for_depth(depth: int) -> List[int]:
    """
    Matches exp1 intent:
      depth=5 -> [2,2,2,2,1]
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
        if not part:
            continue
        try:
            items.append(int(part))
        except Exception:
            pass
    return items


# -----------------------------
# Generic helpers
# -----------------------------
def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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
    xs = [float(x) for x in xs if isinstance(x, (int, float)) and math.isfinite(float(x))]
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


def _norm(s: Any) -> str:
    try:
        return str(s).strip().lower()
    except Exception:
        return ""


# -----------------------------
# Results struct
# -----------------------------
@dataclass
class RunResult:
    rep: int
    z_dim: int
    decoder: str
    seed: int
    out_dir: str
    status: str
    elapsed_s: float
    metric: str
    overall_mean: Optional[float]
    n_rows_used: Optional[int]
    eval_csv: str


# -----------------------------
# Core: run one
# -----------------------------
def run_one(
    *,
    base_yaml: Path,
    out_root: Path,
    rep_idx: int,
    z_dim: int,
    decoder: str,
    seed: int,
    metric: str,
    gpus: Optional[str],
    base_filters: List[int],
    runner_args: List[str],
) -> RunResult:
    t0 = time.time()

    rep_dir = out_root / f"rep{rep_idx}"
    safe_mkdir(rep_dir)

    run_name = f"z{z_dim}_decoder{decoder}_s{seed}"
    run_dir = rep_dir / run_name
    safe_mkdir(run_dir)

    # Fixed encoder setup
    strides = default_strides_for_depth(FIXED_CNN_DEPTH)
    filters = adjust_filters_for_depth(base_filters, FIXED_CNN_DEPTH) if base_filters else []

    # Override: FORCE outputs into run_dir (exp1-style)
    override: Dict[str, Any] = {
        "seed": int(seed),
        "paths": {
            "out_root": str(run_dir),
            "out_root_rel": str(run_dir),
            "output_dir": str(run_dir),
        },
        # common aliases some configs use
        "out_root": str(run_dir),
        "out_dir": str(run_dir),

        # encoder fixed to cnn depth=5
        "encoder": {
            "type": "cnn",
            "cnn_depth": int(FIXED_CNN_DEPTH),
            "cnn_strides_time": [int(x) for x in strides],
            # keep depth mirrors too
            "depth": int(FIXED_CNN_DEPTH),
            "n_layers": int(FIXED_CNN_DEPTH),
        },

        # decoder fixed per run (set multiple aliases to survive schema drift)
        "decoder": {
            "type": str(decoder),
            "decoder_type": str(decoder),
            "variant": str(decoder),
        },
        "decoder_type": str(decoder),
        "decoder_variant": str(decoder),
        "model": {
            "decoder": str(decoder),
            "decoder_type": str(decoder),
            "encoder": "cnn",
            "encoder_type": "cnn",
        },
    }
    if filters:
        override["encoder"]["cnn_filters"] = [int(x) for x in filters]  # type: ignore[index]

    # Latent size overrides: set multiple aliases to survive schema drift
    z_dim_i = int(z_dim)
    override.update(
        {
            "latent_dim": z_dim_i,
            "z_dim": z_dim_i,
            "zdim": z_dim_i,
            "latent": {
                "dim": z_dim_i,
                "z_dim": z_dim_i,
                "latent_dim": z_dim_i,
            },
            "model": {
                **override.get("model", {}),
                "latent_dim": z_dim_i,
                "z_dim": z_dim_i,
            },
        }
    )

    override_path = run_dir / "config_override.json"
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

    log_path = run_dir / "runner_exp3.log"
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[EXP3] cmd: {' '.join(cmd)}\n")
            logf.write(f"[EXP3] rep={rep_idx} z_dim={z_dim_i} decoder={decoder} seed={seed}\n")
            logf.write(f"[EXP3] fixed encoder: cnn depth={FIXED_CNN_DEPTH} strides={strides}\n")
            if filters:
                logf.write(f"[EXP3] fixed cnn_filters(len={len(filters)}): {filters}\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[EXP3] EXCEPTION: {e}\n")

    elapsed = time.time() - t0
    status = "OK" if rc == 0 else f"FAIL(rc={rc})"

    # Eval CSV should land inside run_dir now, but find recursively for robustness
    eval_csv = find_file_recursive(run_dir, EVAL_CSV_NAME)
    overall_mean, n_rows = (None, None)
    eval_csv_str = ""
    if eval_csv is not None:
        overall_mean, n_rows = parse_eval_csv(eval_csv, metric=metric)
        eval_csv_str = str(eval_csv)

    return RunResult(
        rep=rep_idx,
        z_dim=z_dim_i,
        decoder=str(decoder),
        seed=int(seed),
        out_dir=str(run_dir),
        status=status,
        elapsed_s=float(elapsed),
        metric=str(metric),
        overall_mean=overall_mean,
        n_rows_used=n_rows,
        eval_csv=eval_csv_str,
    )


# -----------------------------
# CSV writers
# -----------------------------
def write_runs_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp3_z_size_sweep_runs.csv"
    safe_mkdir(out_root)

    fieldnames = [
        "rep",
        "z_dim",
        "decoder",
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
                    "z_dim": r.z_dim,
                    "decoder": r.decoder,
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


def write_agg_by_decoder_z_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp3_z_size_sweep_by_decoder_z.csv"
    safe_mkdir(out_root)

    keys = sorted({(r.decoder, r.z_dim) for r in results})
    fieldnames = [
        "decoder",
        "z_dim",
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

        for dec, z in keys:
            rs = [r for r in results if r.decoder == dec and r.z_dim == z]
            ok = [
                r
                for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]

            row = {
                "decoder": dec,
                "z_dim": z,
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


def write_agg_by_z_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp3_z_size_sweep_by_z.csv"
    safe_mkdir(out_root)

    z_dims = sorted({r.z_dim for r in results})
    fieldnames = [
        "z_dim",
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

        for z in z_dims:
            rs = [r for r in results if r.z_dim == z]
            ok = [
                r
                for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]

            row = {
                "z_dim": z,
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


def write_agg_by_decoder_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp3_z_size_sweep_by_decoder.csv"
    safe_mkdir(out_root)

    decoders = sorted({r.decoder for r in results})
    fieldnames = [
        "decoder",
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

        for dec in decoders:
            rs = [r for r in results if r.decoder == dec]
            ok = [
                r
                for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]

            row = {
                "decoder": dec,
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
    out_csv = out_root / "exp3_z_size_sweep_by_seed.csv"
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
                r
                for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]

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


# -----------------------------
# Main
# -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)

    ap.add_argument("--base_yaml", type=str, required=True, help="Base CNN YAML (same one used in exp1/exp2).")
    ap.add_argument("--out_root_rel", type=str, required=True, help="Where to place sweep outputs.")

    ap.add_argument(
        "--z_dims",
        type=int,
        nargs="+",
        default=[128, 256, 512],
        help="Latent sizes to sweep (e.g., 128 256 512).",
    )
    ap.add_argument(
        "--decoders",
        type=str,
        nargs="+",
        default=["mlp", "deep_forest"],
        help="Decoder variants to sweep (default: mlp deep_forest).",
    )

    ap.add_argument("--seed", type=int, default=1337, help="Base seed (rep i uses seed+i).")
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (seed offsets).")
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Column in eval_per_ber.csv to average.")
    ap.add_argument("--gpus", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1').")

    ap.add_argument(
        "--write_by_seed_csv",
        action="store_true",
        help="Also write exp3_z_size_sweep_by_seed.csv (aggregate over all runs per seed).",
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
        print(f"[EXP3] ERROR: cannot find {RUNNER_PATH}", flush=True)
        return 2
    if not base_yaml.exists():
        print(f"[EXP3] ERROR: cannot find base_yaml={base_yaml}", flush=True)
        return 2

    repeats = max(1, int(args.repeats))

    z_dims = [int(z) for z in (args.z_dims or [])]
    z_dims = [z for z in z_dims if z > 0]
    if not z_dims:
        z_dims = [128, 256, 512]

    decoders = [str(d) for d in (args.decoders or []) if str(d).strip()]
    if not decoders:
        decoders = ["mlp", "deep_forest"]

    # Drop leading '--' if present
    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    base_filters = read_yaml_shallow_for_cnn_filters(base_yaml)
    if base_filters:
        print(f"[EXP3] base cnn_filters from yaml: {base_filters}", flush=True)
    else:
        print("[EXP3] base cnn_filters not found; relying on encoder_factory defaults.", flush=True)

    print(f"[EXP3] fixed encoder: cnn depth={FIXED_CNN_DEPTH} strides={default_strides_for_depth(FIXED_CNN_DEPTH)}", flush=True)
    print(f"[EXP3] decoders: {decoders}", flush=True)
    print(f"[EXP3] z_dims: {z_dims}", flush=True)
    if runner_args:
        print(f"[EXP3] forwarding runner args: {' '.join(runner_args)}", flush=True)

    results: List[RunResult] = []

    for rep in range(repeats):
        rep_seed = int(args.seed) + rep
        print(f"[EXP3] =====================", flush=True)
        print(f"[EXP3] Repeat {rep+1}/{repeats}  seed={rep_seed}  out={out_root / f'rep{rep}'}", flush=True)
        print(f"[EXP3] =====================", flush=True)

        for z in z_dims:
            for dec in decoders:
                print(f"[EXP3] Running rep={rep} z={z} decoder={dec} seed={rep_seed} ...", flush=True)
                rr = run_one(
                    base_yaml=base_yaml,
                    out_root=out_root,
                    rep_idx=rep,
                    z_dim=int(z),
                    decoder=dec,
                    seed=rep_seed,
                    metric=str(args.metric),
                    gpus=args.gpus,
                    base_filters=base_filters,
                    runner_args=runner_args,
                )
                results.append(rr)
                print(
                    f"[EXP3] rep={rr.rep} z={rr.z_dim} decoder={rr.decoder} status={rr.status} overall_mean={rr.overall_mean} out={rr.out_dir}",
                    flush=True,
                )

    # Write summaries AFTER completion
    runs_csv = write_runs_csv(out_root, results)
    by_dec_z_csv = write_agg_by_decoder_z_csv(out_root, results)
    by_z_csv = write_agg_by_z_csv(out_root, results)
    by_dec_csv = write_agg_by_decoder_csv(out_root, results)

    by_seed_csv = None
    if bool(args.write_by_seed_csv):
        by_seed_csv = write_agg_by_seed_csv(out_root, results)

    print(f"[EXP3] Wrote runs summary: {runs_csv}", flush=True)
    print(f"[EXP3] Wrote aggregate by (decoder,z): {by_dec_z_csv}", flush=True)
    print(f"[EXP3] Wrote aggregate by z: {by_z_csv}", flush=True)
    print(f"[EXP3] Wrote aggregate by decoder: {by_dec_csv}", flush=True)
    if by_seed_csv:
        print(f"[EXP3] Wrote aggregate by seed: {by_seed_csv}", flush=True)

    if any(r.status.startswith("FAIL") for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())