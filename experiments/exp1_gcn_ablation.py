#!/usr/bin/env python3
"""
experiments/exp1_gcn_ablation.py
----------------------------------------------------------------------
EXP1: GCN-FILTER + CNN (pre_gnn) ABLATION SCRIPT

Goal:
- Use your new base YAML: experiments/configs/gcn.yaml
- Run exp_runner.py multiple times, varying ONLY the pre-GNN "filter" knobs,
  while keeping the CNN backbone fixed (your proven CNN depth=5 or whatever
  the base YAML already specifies).

What this script does:
- Uses an existing base YAML (gcn.yaml) and runs exp_runner.py multiple times,
  varying ONLY:
    - encoder.pre_gnn.enabled (always True in this sweep)
    - encoder.pre_gnn.depth
    - encoder.pre_gnn.d_model
    - encoder.pre_gnn.topology
    - encoder.pre_gnn.dilations
    - encoder.pre_gnn.gate_init
  (and forces recon loss if you want, default: bce_ieee_weighted)

- Supports repeats (seed offsets): --repeats N
    seeds used = seed + rep_idx
- Organizes outputs by repeat:
    <out_root_rel>/rep0/ <variant_name>_s{seed}/ ...
    <out_root_rel>/rep1/ <variant_name>_s{seed+1}/ ...
    ...

- Writes summary CSVs AFTER completion:
    1) <out_root_rel>/exp1_gcn_ablation_runs.csv
    2) <out_root_rel>/exp1_gcn_ablation_by_variant.csv
    3) <out_root_rel>/exp1_gcn_ablation_by_seed.csv   (optional)

IMPORTANT FIXES kept (from depth sweep):
1) Correct runner override flag:
     exp_runner.py expects --config_override
2) Robust passthrough args:
     Any args AFTER `--` are forwarded to exp_runner.py verbatim.

Examples:

  # Smoke (2 variants, 1 repeat)
  python3 experiments/exp1_gcn_ablation.py \
    --base_yaml experiments/configs/gcn.yaml \
    --out_root_rel results/exp1/gcn_ablation_smoke \
    --variants chain1 chain_dilated \
    --seed 1337 \
    --repeats 1 \
    --gpus 0 \
    -- \
      --epochs 1 \
      --max_train_windows 128 \
      --train_files_per_ber 2 \
      --val_files_per_ber 1 \
      --eval_n_per_ber 1

  # Full (5 repeats)
  python3 experiments/exp1_gcn_ablation.py \
    --base_yaml experiments/configs/gcn.yaml \
    --out_root_rel results/exp1/gcn_ablation_full \
    --variants chain1 chain_dilated_wide \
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
from typing import Dict, List, Optional, Tuple, Any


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
# Helpers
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
    return float(v ** 0.5)


def _slug(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "variant"


# -----------------------------
# Variant definitions
# -----------------------------
def build_variant_specs() -> Dict[str, Dict[str, Any]]:
    """
    Central place to define the pre_gnn variants.

    You can add more here safely without changing CLI.
    """
    return {
        # Minimal: 2-layer chain (+/-1)
        "chain1": {
            "depth": 2,
            "d_model": 128,
            "topology": "chain",
            "dilations": [1],
            "gate_init": 0.10,
        },

        # Wider temporal reach with dilations
        "chain_dilated": {
            "depth": 2,
            "d_model": 128,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8],
            "gate_init": 0.10,
        },

        # Wide dilations (more global smoothing)
        "chain_dilated_wide": {
            "depth": 2,
            "d_model": 128,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8, 16, 32],
            "gate_init": 0.10,
        },

        # Conservative gating (starts near identity)
        "chain_dilated_gentle": {
            "depth": 2,
            "d_model": 128,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8, 16, 32],
            "gate_init": 0.05,
        },

        # Stronger gating (if you want to test "aggressive smoothing")
        "chain_dilated_strong": {
            "depth": 2,
            "d_model": 128,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8, 16, 32],
            "gate_init": 0.20,
        },

        # Smaller d_model
        "chain_dilated_d64": {
            "depth": 2,
            "d_model": 64,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8, 16, 32],
            "gate_init": 0.10,
        },

        # Larger d_model
        "chain_dilated_d256": {
            "depth": 2,
            "d_model": 256,
            "topology": "chain_dilated",
            "dilations": [1, 2, 4, 8, 16, 32],
            "gate_init": 0.10,
        },
    }


@dataclass
class RunResult:
    rep: int
    variant: str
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
    variant_name: str,
    spec: Dict[str, Any],
    seed: int,
    metric: str,
    gpus: Optional[str],
    runner_args: List[str],
    force_recon_loss: Optional[str],
) -> RunResult:
    t0 = time.time()

    run_name = f"{_slug(variant_name)}_s{seed}"
    run_dir = rep_dir / run_name
    safe_mkdir(run_dir)

    pre_gnn_override: Dict[str, Any] = {
        "enabled": True,
        "type": "gcn",
        "depth": int(spec.get("depth", 2)),
        "d_model": int(spec.get("d_model", 128)),
        "dropout": float(spec.get("dropout", 0.10)) if spec.get("dropout", None) is not None else 0.10,
        "gate_init": float(spec.get("gate_init", 0.10)),
        "topology": str(spec.get("topology", "chain_dilated")),
        "dilations": [int(x) for x in (spec.get("dilations", [1, 2, 4, 8]) or [1])],
    }

    # Optional rel time encoding knobs (off by default)
    if "rel_time_encoding" in spec:
        pre_gnn_override["rel_time_encoding"] = spec["rel_time_encoding"]

    override: Dict[str, Any] = {
        "seed": int(seed),
        "paths": {
            "out_root": str(run_dir),
            "out_root_rel": str(run_dir),
        },
        "encoder": {
            "pre_gnn": pre_gnn_override,
        },
    }

    # Optional: force recon loss to match your prior sweeps
    if force_recon_loss:
        override["loss"] = {"recon_type": str(force_recon_loss)}
        override["loss_recon_type"] = str(force_recon_loss)
        override["recon_type"] = str(force_recon_loss)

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

    log_path = run_dir / "runner_gcn_ablation.log"
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[GCN_ABLATION] cmd: {' '.join(cmd)}\n")
            logf.write(f"[GCN_ABLATION] rep={rep_idx} variant={variant_name} seed={seed}\n")
            logf.write(f"[GCN_ABLATION] pre_gnn={json.dumps(pre_gnn_override)}\n")
            if force_recon_loss:
                logf.write(f"[GCN_ABLATION] FORCED recon loss: {force_recon_loss}\n")
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[GCN_ABLATION] EXCEPTION: {e}\n")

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
        variant=variant_name,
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
    out_csv = out_root / "exp1_gcn_ablation_runs.csv"
    safe_mkdir(out_root)

    fieldnames = [
        "rep",
        "variant",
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
                    "variant": r.variant,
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


def write_agg_by_variant_csv(out_root: Path, results: List[RunResult]) -> Path:
    """
    Aggregates over repeats for each variant.
    Includes OK-only stats and also counts failures.
    """
    out_csv = out_root / "exp1_gcn_ablation_by_variant.csv"
    safe_mkdir(out_root)

    variants = sorted({r.variant for r in results})
    fieldnames = [
        "variant",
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

        for vname in variants:
            rs = [r for r in results if r.variant == vname]
            ok = [
                r for r in rs
                if r.status == "OK"
                and r.overall_mean is not None
                and math.isfinite(float(r.overall_mean))
            ]
            xs = [float(r.overall_mean) for r in ok]

            row = {
                "variant": vname,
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
    Optional: aggregates over variants for each seed (useful to spot "bad seed" runs).
    """
    out_csv = out_root / "exp1_gcn_ablation_by_seed.csv"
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


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--base_yaml", type=str, required=True, help="Your new gcn.yaml base config.")
    ap.add_argument("--out_root_rel", type=str, required=True, help="Where to place sweep outputs.")
    ap.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["chain1", "chain_dilated", "chain_dilated_wide"],
        help="Variant keys to run (see build_variant_specs()).",
    )
    ap.add_argument("--seed", type=int, default=1337, help="Base seed (rep i uses seed+i).")
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (seed offsets).")
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Column in eval_per_ber.csv to average.")
    ap.add_argument("--gpus", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1').")
    ap.add_argument(
        "--no_force_recon_loss",
        action="store_true",
        help="Do NOT force recon loss; trust whatever base YAML sets.",
    )
    ap.add_argument(
        "--write_by_seed_csv",
        action="store_true",
        help="Also write exp1_gcn_ablation_by_seed.csv (aggregate over variants per seed).",
    )

    # Robust passthrough: everything after `--` goes to exp_runner.py
    ap.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        help="Args after `--` are forwarded to exp_runner.py (e.g., --epochs 1 ...).",
    )

    args = ap.parse_args()

    base_yaml = Path(args.base_yaml)
    out_root = Path(args.out_root_rel)
    safe_mkdir(out_root)

    if not RUNNER_PATH.exists():
        print(f"[GCN_ABLATION] ERROR: cannot find {RUNNER_PATH}", flush=True)
        return 2
    if not base_yaml.exists():
        print(f"[GCN_ABLATION] ERROR: cannot find base_yaml={base_yaml}", flush=True)
        return 2

    repeats = max(1, int(args.repeats))

    # Drop leading '--' if present
    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    specs = build_variant_specs()

    variants: List[str] = []
    for v in (args.variants or []):
        if v not in specs:
            print(f"[GCN_ABLATION] WARNING: unknown variant '{v}' (skipping).", flush=True)
            continue
        variants.append(v)

    if not variants:
        print("[GCN_ABLATION] ERROR: no valid variants selected.", flush=True)
        print(f"[GCN_ABLATION] Known variants: {', '.join(sorted(specs.keys()))}", flush=True)
        return 2

    force_recon = None if bool(args.no_force_recon_loss) else FORCED_RECON_LOSS

    if force_recon:
        print(f"[GCN_ABLATION] FORCING recon loss: {force_recon}", flush=True)
    else:
        print("[GCN_ABLATION] recon loss: using base YAML (no forcing).", flush=True)

    print(f"[GCN_ABLATION] Variants: {', '.join(variants)}", flush=True)
    if runner_args:
        print(f"[GCN_ABLATION] forwarding runner args: {' '.join(runner_args)}", flush=True)

    results: List[RunResult] = []

    for rep in range(repeats):
        rep_seed = int(args.seed) + rep
        rep_dir = out_root / f"rep{rep}"
        safe_mkdir(rep_dir)

        print(f"[GCN_ABLATION] =====================", flush=True)
        print(f"[GCN_ABLATION] Repeat {rep+1}/{repeats}  seed={rep_seed}  out={rep_dir}", flush=True)
        print(f"[GCN_ABLATION] =====================", flush=True)

        for vname in variants:
            print(f"[GCN_ABLATION] Running rep={rep} variant={vname} seed={rep_seed} ...", flush=True)
            rr = run_one(
                base_yaml=base_yaml,
                rep_dir=rep_dir,
                rep_idx=rep,
                variant_name=vname,
                spec=specs[vname],
                seed=rep_seed,
                metric=str(args.metric),
                gpus=args.gpus,
                runner_args=runner_args,
                force_recon_loss=force_recon,
            )
            results.append(rr)
            print(
                f"[GCN_ABLATION] rep={rr.rep} variant={rr.variant} status={rr.status} overall_mean={rr.overall_mean} out={rr.out_dir}",
                flush=True,
            )

    runs_csv = write_runs_csv(out_root, results)
    by_var_csv = write_agg_by_variant_csv(out_root, results)
    by_seed_csv = None
    if bool(args.write_by_seed_csv):
        by_seed_csv = write_agg_by_seed_csv(out_root, results)

    print(f"[GCN_ABLATION] Wrote runs summary: {runs_csv}", flush=True)
    print(f"[GCN_ABLATION] Wrote aggregate by variant: {by_var_csv}", flush=True)
    if by_seed_csv:
        print(f"[GCN_ABLATION] Wrote aggregate by seed: {by_seed_csv}", flush=True)

    if any(r.status.startswith("FAIL") for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())