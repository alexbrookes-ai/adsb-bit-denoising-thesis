#!/usr/bin/env python3
"""
experiments/exp6_decoders_revisited.py
----------------------------------------------------------------------
EXP6: Decoder ablation revisited on the stronger Exp5-style backbone

Purpose
-------
Revisit decoder comparison after Exp5 indicated that a stronger backbone
improves performance.

This script HOLDS FIXED:
  - encoder.type = "cnn"
  - cnn_depth = 5
  - cnn_strides_time = [2,2,2,2,1]
  - cnn_filters = [32,64,128,256,256]   (default)
  - latent size z_dim = 256             (default)

This script SWEEPS:
  - decoder family:
      * mlp
      * mdn_moe
      * deep_forest
  - for deep_forest only:
      * forest capacity profiles (small / medium / large)

Operational behavior
--------------------
- repeats -> seed offsets (seed + rep_idx)
- each run is self-contained in its own folder by FORCING paths.out_root = run_dir
- summary CSVs written AFTER completion:
    1) <out_root_rel>/exp6_decoder_revisited_runs.csv
    2) <out_root_rel>/exp6_decoder_revisited_by_decoder.csv
    3) <out_root_rel>/exp6_decoder_revisited_by_decoder_profile.csv
    4) <out_root_rel>/exp6_decoder_revisited_by_seed.csv (optional)

Notes
-----
- Non-deep_forest decoders are run once per repeat with forest_profile="na".
- deep_forest is run once per specified profile per repeat.
- This keeps the backbone fixed while allowing forest capacity to scale.

Smoke example
-------------
python3 experiments/exp6_decoders_revisited.py \
  --base_yaml experiments/configs/cnn.yaml \
  --out_root_rel results/exp6/decoder_revisited_smoke \
  --seed 1337 --repeats 1 --gpus 0 \
  --deep_forest_profiles medium \
  -- \
    --epochs 1 \
    --max_train_windows 128 \
    --train_files_per_ber 2 \
    --val_files_per_ber 1 \
    --eval_n_per_ber 1

Full example
------------
TF_XLA_FLAGS="--tf_xla_auto_jit=0" TF_ENABLE_XLA=0 \
python3 experiments/exp6_decoders_revisited.py \
  --base_yaml experiments/configs/cnn.yaml \
  --out_root_rel results/exp6/decoder_revisited_full \
  --seed 1337 --repeats 5 --gpus 0,1 \
  --deep_forest_profiles medium large \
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
# Runner wiring
# -----------------------------
RUNNER_PATH = Path("experiments/exp_runner.py")
RUNNER_CONFIG_FLAG = "--config"
RUNNER_OVERRIDE_FLAG = "--config_override"

EVAL_CSV_NAME = "eval_per_ber.csv"
DEFAULT_METRIC = "mean_rmse_trim5"


# -----------------------------
# Fixed stronger backbone
# -----------------------------
FIXED_CNN_DEPTH = 5
DEFAULT_CNN_FILTERS = [32, 64, 128, 256, 256]
DEFAULT_Z_DIM = 256
DEFAULT_DECODERS = ["mlp", "mdn_moe", "deep_forest"]


# -----------------------------
# Deep forest profiles
# Exact keys consumed by models/vae_decoder.py:
#   decoder.n_trees
#   decoder.depth
#   decoder.temperature
#   decoder.trunk_hidden
#   decoder.trunk_dropout
#   decoder.l2
# -----------------------------
DEEP_FOREST_PROFILES: Dict[str, Dict[str, Any]] = {
    "small": {
        "n_trees": 8,
        "depth": 4,
        "temperature": 1.0,
        "trunk_hidden": (),
        "trunk_dropout": 0.00,
        "l2": 1e-4,
    },
    "medium": {
        "n_trees": 16,
        "depth": 6,
        "temperature": 1.0,
        "trunk_hidden": (256,),
        "trunk_dropout": 0.05,
        "l2": 1e-4,
    },
    "large": {
        "n_trees": 32,
        "depth": 8,
        "temperature": 1.0,
        "trunk_hidden": (256, 256),
        "trunk_dropout": 0.10,
        "l2": 1e-4,
    },
}


# -----------------------------
# Helpers
# -----------------------------
def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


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


def parse_int_list_csv(s: str) -> List[int]:
    vals: List[int] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(int(part))
    return vals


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
    return float(v ** 0.5)


def _norm(s: Any) -> str:
    try:
        return str(s).strip().lower()
    except Exception:
        return ""


def _looks_like_moe_or_mdn(decoder: str) -> bool:
    d = _norm(decoder)
    return ("moe" in d) or ("mdn" in d) or ("mixture" in d)


def _apply_moe_mdn_decoder_cfg(
    override: Dict[str, Any],
    *,
    n_components: Optional[int],
    hidden: Optional[Tuple[int, ...]],
    dropout: Optional[float],
    l2: Optional[float],
    temperature: Optional[float],
) -> None:
    """
    Inject exact MDN-MoE keys consumed by models/vae_decoder.py under override["decoder"].
    """
    override.setdefault("decoder", {})
    dec = override["decoder"]
    if not isinstance(dec, dict):
        dec = {}
        override["decoder"] = dec

    if n_components is not None:
        dec["n_components"] = int(n_components)
        dec["K"] = int(n_components)

    if hidden is not None:
        dec["hidden"] = [int(x) for x in hidden]

    if dropout is not None:
        dec["dropout"] = float(dropout)

    if l2 is not None:
        dec["l2"] = float(l2)

    if temperature is not None:
        dec["temperature"] = float(temperature)


def _apply_deep_forest_profile(override: Dict[str, Any], profile_name: str) -> None:
    """
    Inject exact deep_forest keys consumed by models/vae_decoder.py.
    """
    p = DEEP_FOREST_PROFILES[profile_name]

    override.setdefault("decoder", {})
    dec = override["decoder"]
    if not isinstance(dec, dict):
        dec = {}
        override["decoder"] = dec

    dec["n_trees"] = int(p["n_trees"])
    dec["depth"] = int(p["depth"])
    dec["temperature"] = float(p["temperature"])
    dec["trunk_hidden"] = [int(x) for x in p["trunk_hidden"]]
    dec["trunk_dropout"] = float(p["trunk_dropout"])
    dec["l2"] = float(p["l2"])


# -----------------------------
# Results struct
# -----------------------------
@dataclass
class RunResult:
    rep: int
    decoder: str
    forest_profile: str
    seed: int
    z_dim: int
    cnn_filters: str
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
    decoder: str,
    forest_profile: str,
    seed: int,
    metric: str,
    gpus: Optional[str],
    cnn_filters: List[int],
    z_dim: int,
    runner_args: List[str],
    mdn_components: Optional[int],
    mdn_hidden: Optional[Tuple[int, ...]],
    mdn_dropout: Optional[float],
    mdn_l2: Optional[float],
    mdn_temperature: Optional[float],
) -> RunResult:
    t0 = time.time()

    rep_dir = out_root / f"rep{rep_idx}"
    safe_mkdir(rep_dir)

    run_name = f"decoder{decoder}_profile{forest_profile}_z{z_dim}_s{seed}"
    run_dir = rep_dir / run_name
    safe_mkdir(run_dir)

    strides = default_strides_for_depth(FIXED_CNN_DEPTH)

    override: Dict[str, Any] = {
        "seed": int(seed),
        "paths": {
            "out_root": str(run_dir),
            "out_root_rel": str(run_dir),
            "output_dir": str(run_dir),
        },
        "out_root": str(run_dir),
        "out_dir": str(run_dir),

        # fixed stronger encoder
        "encoder": {
            "type": "cnn",
            "cnn_depth": int(FIXED_CNN_DEPTH),
            "cnn_strides_time": [int(x) for x in strides],
            "cnn_filters": [int(x) for x in cnn_filters],
            "depth": int(FIXED_CNN_DEPTH),
            "n_layers": int(FIXED_CNN_DEPTH),
        },

        # fixed stronger latent setup
        "latent_dim": int(z_dim),
        "z_dim": int(z_dim),
        "zdim": int(z_dim),
        "latent": {
            "dim": int(z_dim),
            "z_dim": int(z_dim),
            "latent_dim": int(z_dim),
        },

        # decoder selection
        "decoder": {
            "type": str(decoder),
        },
        "decoder_type": str(decoder),
        "decoder_variant": str(decoder),

        "model": {
            "encoder": "cnn",
            "encoder_type": "cnn",
            "decoder": str(decoder),
            "decoder_type": str(decoder),
            "latent_dim": int(z_dim),
            "z_dim": int(z_dim),
        },
    }

    dec_norm = _norm(decoder)

    if dec_norm == "deep_forest":
        _apply_deep_forest_profile(override, forest_profile)

    if dec_norm == "mdn_moe":
        _apply_moe_mdn_decoder_cfg(
            override,
            n_components=mdn_components,
            hidden=mdn_hidden,
            dropout=mdn_dropout,
            l2=mdn_l2,
            temperature=mdn_temperature,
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

    log_path = run_dir / "runner_exp6.log"
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            logf.write(f"[EXP6] cmd: {' '.join(cmd)}\n")
            logf.write(
                f"[EXP6] rep={rep_idx} decoder={decoder} forest_profile={forest_profile} "
                f"z_dim={z_dim} seed={seed}\n"
            )
            logf.write(
                f"[EXP6] fixed encoder: cnn depth={FIXED_CNN_DEPTH} "
                f"strides={strides} filters={cnn_filters}\n"
            )
            if dec_norm == "deep_forest":
                logf.write(f"[EXP6] deep_forest profile={forest_profile}: {DEEP_FOREST_PROFILES[forest_profile]}\n")
            if dec_norm == "mdn_moe":
                logf.write(
                    f"[EXP6] mdn_moe cfg: "
                    f"n_components={mdn_components} hidden={mdn_hidden} "
                    f"dropout={mdn_dropout} l2={mdn_l2} temperature={mdn_temperature}\n"
                )
            logf.flush()
            proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        rc = proc.returncode
    except Exception as e:
        rc = 999
        with log_path.open("a", encoding="utf-8") as logf:
            logf.write(f"\n[EXP6] EXCEPTION: {e}\n")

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
        decoder=str(decoder),
        forest_profile=str(forest_profile),
        seed=int(seed),
        z_dim=int(z_dim),
        cnn_filters="[" + ",".join(str(int(x)) for x in cnn_filters) + "]",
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
    out_csv = out_root / "exp6_decoder_revisited_runs.csv"
    safe_mkdir(out_root)

    fieldnames = [
        "rep",
        "decoder",
        "forest_profile",
        "seed",
        "z_dim",
        "cnn_filters",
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
                    "decoder": r.decoder,
                    "forest_profile": r.forest_profile,
                    "seed": r.seed,
                    "z_dim": r.z_dim,
                    "cnn_filters": r.cnn_filters,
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


def write_agg_by_decoder_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp6_decoder_revisited_by_decoder.csv"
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

        for d in decoders:
            rs = [r for r in results if r.decoder == d]
            ok = [r for r in rs if r.status == "OK" and r.overall_mean is not None and math.isfinite(float(r.overall_mean))]
            xs = [float(r.overall_mean) for r in ok]

            w.writerow(
                {
                    "decoder": d,
                    "metric": ok[0].metric if ok else (rs[0].metric if rs else DEFAULT_METRIC),
                    "n_runs": len(rs),
                    "n_ok": len(ok),
                    "n_fail": len(rs) - len(ok),
                    "mean_overall_mean": "" if not xs else f"{_mean(xs):.6f}",
                    "std_overall_mean": "" if not xs else f"{_std(xs):.6f}",
                    "min_overall_mean": "" if not xs else f"{min(xs):.6f}",
                    "max_overall_mean": "" if not xs else f"{max(xs):.6f}",
                }
            )

    return out_csv


def write_agg_by_decoder_profile_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp6_decoder_revisited_by_decoder_profile.csv"
    safe_mkdir(out_root)

    keys = sorted({(r.decoder, r.forest_profile) for r in results})
    fieldnames = [
        "decoder",
        "forest_profile",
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

        for dec, prof in keys:
            rs = [r for r in results if r.decoder == dec and r.forest_profile == prof]
            ok = [r for r in rs if r.status == "OK" and r.overall_mean is not None and math.isfinite(float(r.overall_mean))]
            xs = [float(r.overall_mean) for r in ok]

            w.writerow(
                {
                    "decoder": dec,
                    "forest_profile": prof,
                    "metric": ok[0].metric if ok else (rs[0].metric if rs else DEFAULT_METRIC),
                    "n_runs": len(rs),
                    "n_ok": len(ok),
                    "n_fail": len(rs) - len(ok),
                    "mean_overall_mean": "" if not xs else f"{_mean(xs):.6f}",
                    "std_overall_mean": "" if not xs else f"{_std(xs):.6f}",
                    "min_overall_mean": "" if not xs else f"{min(xs):.6f}",
                    "max_overall_mean": "" if not xs else f"{max(xs):.6f}",
                }
            )

    return out_csv


def write_agg_by_seed_csv(out_root: Path, results: List[RunResult]) -> Path:
    out_csv = out_root / "exp6_decoder_revisited_by_seed.csv"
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
            xs = [float(r.overall_mean) for r in ok]

            w.writerow(
                {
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
            )

    return out_csv


# -----------------------------
# Main
# -----------------------------
def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)

    ap.add_argument("--base_yaml", type=str, required=True, help="Base CNN YAML.")
    ap.add_argument("--out_root_rel", type=str, required=True, help="Where to place sweep outputs.")

    ap.add_argument(
        "--decoders",
        type=str,
        nargs="+",
        default=list(DEFAULT_DECODERS),
        help="Decoder variants to sweep. Default: mlp mdn_moe deep_forest",
    )
    ap.add_argument(
        "--deep_forest_profiles",
        type=str,
        nargs="+",
        default=["medium", "large"],
        help="Profiles to use for deep_forest only. Choices: small medium large",
    )

    ap.add_argument(
        "--cnn_filters",
        type=str,
        default="32,64,128,256,256",
        help="Comma-separated widened CNN filters for the fixed backbone.",
    )
    ap.add_argument(
        "--z_dim",
        type=int,
        default=DEFAULT_Z_DIM,
        help="Fixed latent size for the revisited decoder ablation.",
    )

    # Optional MDN-MoE config overrides that map exactly to vae_decoder.py
    ap.add_argument("--mdn_components", type=int, default=8, help="decoder.n_components for mdn_moe.")
    ap.add_argument("--mdn_hidden", type=str, default="256,256", help="Comma-separated decoder.hidden for mdn_moe.")
    ap.add_argument("--mdn_dropout", type=float, default=0.1, help="decoder.dropout for mdn_moe.")
    ap.add_argument("--mdn_l2", type=float, default=1e-4, help="decoder.l2 for mdn_moe.")
    ap.add_argument("--mdn_temperature", type=float, default=1.0, help="decoder.temperature for mdn_moe.")

    ap.add_argument("--seed", type=int, default=1337, help="Base seed (rep i uses seed+i).")
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (seed offsets).")
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Column in eval_per_ber.csv to average.")
    ap.add_argument("--gpus", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1').")
    ap.add_argument(
        "--write_by_seed_csv",
        action="store_true",
        help="Also write exp6_decoder_revisited_by_seed.csv.",
    )

    # everything after `--` goes to exp_runner.py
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
        print(f"[EXP6] ERROR: cannot find {RUNNER_PATH}", flush=True)
        return 2
    if not base_yaml.exists():
        print(f"[EXP6] ERROR: cannot find base_yaml={base_yaml}", flush=True)
        return 2

    repeats = max(1, int(args.repeats))
    z_dim = int(args.z_dim)
    if z_dim <= 0:
        print(f"[EXP6] ERROR: z_dim must be > 0, got {z_dim}", flush=True)
        return 2

    try:
        cnn_filters = parse_int_list_csv(args.cnn_filters)
    except Exception as e:
        print(f"[EXP6] ERROR: bad --cnn_filters value '{args.cnn_filters}': {e}", flush=True)
        return 2

    if len(cnn_filters) != FIXED_CNN_DEPTH:
        print(
            f"[EXP6] ERROR: expected exactly {FIXED_CNN_DEPTH} cnn_filters for depth={FIXED_CNN_DEPTH}, "
            f"got {cnn_filters}",
            flush=True,
        )
        return 2

    decoders = [str(d).strip() for d in (args.decoders or []) if str(d).strip()]
    if not decoders:
        decoders = list(DEFAULT_DECODERS)

    deep_forest_profiles = [str(p).strip().lower() for p in (args.deep_forest_profiles or []) if str(p).strip()]
    if not deep_forest_profiles:
        deep_forest_profiles = ["medium", "large"]

    bad_profiles = [p for p in deep_forest_profiles if p not in DEEP_FOREST_PROFILES]
    if bad_profiles:
        print(
            f"[EXP6] ERROR: unsupported deep_forest_profiles={bad_profiles}; "
            f"valid={sorted(DEEP_FOREST_PROFILES.keys())}",
            flush=True,
        )
        return 2

    try:
        mdn_hidden = tuple(parse_int_list_csv(args.mdn_hidden))
    except Exception as e:
        print(f"[EXP6] ERROR: bad --mdn_hidden value '{args.mdn_hidden}': {e}", flush=True)
        return 2

    runner_args = list(args.runner_args or [])
    if runner_args and runner_args[0] == "--":
        runner_args = runner_args[1:]

    base_yaml_filters = read_yaml_shallow_for_cnn_filters(base_yaml)
    if base_yaml_filters:
        print(f"[EXP6] base cnn_filters from yaml (ignored for fixed backbone): {base_yaml_filters}", flush=True)
    else:
        print("[EXP6] base cnn_filters not found in yaml (fixed backbone will still be used).", flush=True)

    print(
        f"[EXP6] fixed encoder: cnn depth={FIXED_CNN_DEPTH} "
        f"strides={default_strides_for_depth(FIXED_CNN_DEPTH)} filters={cnn_filters}",
        flush=True,
    )
    print(f"[EXP6] fixed latent size: z_dim={z_dim}", flush=True)
    print(f"[EXP6] decoders: {decoders}", flush=True)
    print(f"[EXP6] deep_forest_profiles: {deep_forest_profiles}", flush=True)
    print(
        f"[EXP6] mdn_moe cfg: n_components={args.mdn_components} hidden={mdn_hidden} "
        f"dropout={args.mdn_dropout} l2={args.mdn_l2} temperature={args.mdn_temperature}",
        flush=True,
    )
    if runner_args:
        print(f"[EXP6] forwarding runner args: {' '.join(runner_args)}", flush=True)

    results: List[RunResult] = []

    for rep in range(repeats):
        rep_seed = int(args.seed) + rep
        print(f"[EXP6] =====================", flush=True)
        print(f"[EXP6] Repeat {rep+1}/{repeats}  seed={rep_seed}  out={out_root / f'rep{rep}'}", flush=True)
        print(f"[EXP6] =====================", flush=True)

        for dec in decoders:
            dec_norm = _norm(dec)
            profiles = deep_forest_profiles if dec_norm == "deep_forest" else ["na"]

            for prof in profiles:
                print(
                    f"[EXP6] Running rep={rep} decoder={dec} forest_profile={prof} "
                    f"z_dim={z_dim} seed={rep_seed} ...",
                    flush=True,
                )

                rr = run_one(
                    base_yaml=base_yaml,
                    out_root=out_root,
                    rep_idx=rep,
                    decoder=dec,
                    forest_profile=prof,
                    seed=rep_seed,
                    metric=str(args.metric),
                    gpus=args.gpus,
                    cnn_filters=cnn_filters,
                    z_dim=z_dim,
                    runner_args=runner_args,
                    mdn_components=int(args.mdn_components),
                    mdn_hidden=mdn_hidden,
                    mdn_dropout=float(args.mdn_dropout),
                    mdn_l2=float(args.mdn_l2),
                    mdn_temperature=float(args.mdn_temperature),
                )
                results.append(rr)
                print(
                    f"[EXP6] rep={rr.rep} decoder={rr.decoder} forest_profile={rr.forest_profile} "
                    f"status={rr.status} overall_mean={rr.overall_mean} out={rr.out_dir}",
                    flush=True,
                )

    runs_csv = write_runs_csv(out_root, results)
    by_dec_csv = write_agg_by_decoder_csv(out_root, results)
    by_dec_prof_csv = write_agg_by_decoder_profile_csv(out_root, results)

    by_seed_csv = None
    if bool(args.write_by_seed_csv):
        by_seed_csv = write_agg_by_seed_csv(out_root, results)

    print(f"[EXP6] Wrote runs summary: {runs_csv}", flush=True)
    print(f"[EXP6] Wrote aggregate by decoder: {by_dec_csv}", flush=True)
    print(f"[EXP6] Wrote aggregate by (decoder,profile): {by_dec_prof_csv}", flush=True)
    if by_seed_csv:
        print(f"[EXP6] Wrote aggregate by seed: {by_seed_csv}", flush=True)

    if any(r.status.startswith("FAIL") for r in results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())