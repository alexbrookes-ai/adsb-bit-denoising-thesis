#!/usr/bin/env python3
"""
experiments/exp6_decoders_revisited.py
----------------------------------------------------------------------
EXP6: Decoder ablation revisited on the stronger Exp5-style backbone

Purpose:
- Revisit decoder comparison after Exp5 indicated that a stronger backbone
  improves performance.
- Hold the backbone fixed to the stronger setting:
    * encoder.type = "cnn"
    * cnn_depth = 5
    * cnn_strides_time = [2,2,2,2,1]
    * cnn_filters = [32,64,128,256,256] by default
    * latent size z_dim = 256 by default
- Sweep decoder families fairly on the SAME stronger backbone:
    * mlp
    * mdn_moe
    * deep_forest
- For deep_forest, optionally sweep stronger forest-capacity profiles
  to test whether prior underperformance was due to under-sizing.

Operational behavior:
- repeats -> seed offsets (seed + rep_idx)
- each run is self-contained in its own folder by FORCING paths.out_root = run_dir
- summary CSVs written AFTER completion:
    1) <out_root_rel>/exp6_decoder_revisited_runs.csv
    2) <out_root_rel>/exp6_decoder_revisited_by_decoder.csv
    3) <out_root_rel>/exp6_decoder_revisited_by_decoder_profile.csv
    4) <out_root_rel>/exp6_decoder_revisited_by_seed.csv (optional)

Notes:
- Non-deep_forest decoders are run once per repeat with profile="na".
- deep_forest is run once per specified forest profile per repeat.
- This keeps the backbone fixed while allowing forest capacity to scale.

Example smoke:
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

Example fair full run:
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
# -----------------------------
# These are intentionally schema-redundant: the same values are injected
# under multiple likely key names to survive config drift.
DEEP_FOREST_PROFILES: Dict[str, Dict[str, Any]] = {
    "small": {
        "num_trees": 8,
        "tree_depth": 4,
        "forest_depth": 2,
        "mlp_hidden": 256,
        "leaf_mlp_hidden": 128,
        "dropout": 0.10,
    },
    "medium": {
        "num_trees": 16,
        "tree_depth": 6,
        "forest_depth": 3,
        "mlp_hidden": 384,
        "leaf_mlp_hidden": 192,
        "dropout": 0.10,
    },
    "large": {
        "num_trees": 32,
        "tree_depth": 8,
        "forest_depth": 4,
        "mlp_hidden": 512,
        "leaf_mlp_hidden": 256,
        "dropout": 0.10,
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


def _apply_moe_mdn_safety(payload: Dict[str, Any], decoder: str, *, lr: float, clipnorm: float) -> None:
    """
    Minimal safety rails. Only applied to MoE/MDN-ish decoders when enabled.
    """
    if not _looks_like_moe_or_mdn(decoder):
        return

    payload.setdefault("training", {})
    if isinstance(payload["training"], dict):
        payload["training"]["learning_rate"] = float(lr)
        payload["training"]["lr"] = float(lr)
        payload["training"]["clipnorm"] = float(clipnorm)
        payload["training"]["grad_clipnorm"] = float(clipnorm)

    payload["learning_rate"] = float(lr)
    payload["lr"] = float(lr)
    payload["clipnorm"] = float(clipnorm)

    payload.setdefault("optimizer", {})
    if isinstance(payload["optimizer"], dict):
        payload["optimizer"]["learning_rate"] = float(lr)
        payload["optimizer"]["lr"] = float(lr)
        payload["optimizer"]["clipnorm"] = float(clipnorm)


def apply_deep_forest_profile(override: Dict[str, Any], profile_name: str) -> None:
    """
    Inject deep forest capacity settings under multiple likely schema paths.
    """
    p = DEEP_FOREST_PROFILES[profile_name]

    override.setdefault("decoder", {})
    override.setdefault("model", {})
    override.setdefault("deep_forest", {})

    if not isinstance(override["decoder"], dict):
        override["decoder"] = {}
    if not isinstance(override["model"], dict):
        override["model"] = {}
    if not isinstance(override["deep_forest"], dict):
        override["deep_forest"] = {}

    # Dedicated top-level block
    override["deep_forest"].update(
        {
            "profile": profile_name,
            "num_trees": int(p["num_trees"]),
            "tree_depth": int(p["tree_depth"]),
            "forest_depth": int(p["forest_depth"]),
            "mlp_hidden": int(p["mlp_hidden"]),
            "leaf_mlp_hidden": int(p["leaf_mlp_hidden"]),
            "dropout": float(p["dropout"]),
        }
    )

    # Decoder block aliases
    override["decoder"].update(
        {
            "profile": profile_name,
            "deep_forest_profile": profile_name,
            "num_trees": int(p["num_trees"]),
            "n_trees": int(p["num_trees"]),
            "tree_depth": int(p["tree_depth"]),
            "max_depth": int(p["tree_depth"]),
            "forest_depth": int(p["forest_depth"]),
            "num_forest_layers": int(p["forest_depth"]),
            "df_hidden_units": int(p["mlp_hidden"]),
            "mlp_hidden": int(p["mlp_hidden"]),
            "leaf_mlp_hidden": int(p["leaf_mlp_hidden"]),
            "dropout": float(p["dropout"]),
        }
    )

    # Model block aliases
    override["model"].update(
        {
            "deep_forest_profile": profile_name,
            "deep_forest_num_trees": int(p["num_trees"]),
            "deep_forest_tree_depth": int(p["tree_depth"]),
            "deep_forest_depth": int(p["forest_depth"]),
            "deep_forest_hidden": int(p["mlp_hidden"]),
            "deep_forest_leaf_hidden": int(p["leaf_mlp_hidden"]),
        }
    )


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
    moe_safe: bool,
    moe_lr: float,
    moe_clipnorm: float,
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
            "decoder_type": str(decoder),
            "variant": str(decoder),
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

    if _norm(decoder) == "deep_forest":
        apply_deep_forest_profile(override, forest_profile)

    if moe_safe:
        _apply_moe_mdn_safety(override, str(decoder), lr=float(moe_lr), clipnorm=float(moe_clipnorm))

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
            if _norm(decoder) == "deep_forest":
                logf.write(f"[EXP6] deep_forest profile={forest_profile}: {DEEP_FOREST_PROFILES[forest_profile]}\n")
            if moe_safe and _looks_like_moe_or_mdn(decoder):
                logf.write(f"[EXP6] moe_safe enabled: lr={moe_lr} clipnorm={moe_clipnorm}\n")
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

    ap.add_argument("--seed", type=int, default=1337, help="Base seed (rep i uses seed+i).")
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (seed offsets).")
    ap.add_argument("--metric", type=str, default=DEFAULT_METRIC, help="Column in eval_per_ber.csv to average.")
    ap.add_argument("--gpus", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1').")
    ap.add_argument(
        "--write_by_seed_csv",
        action="store_true",
        help="Also write exp6_decoder_revisited_by_seed.csv.",
    )

    # Optional MoE/MDN stability rails
    ap.add_argument("--moe_safe", action="store_true", help="Apply minimal stability rails for MoE/MDN-ish decoders.")
    ap.add_argument("--moe_lr", type=float, default=3e-4, help="LR override when --moe_safe.")
    ap.add_argument("--moe_clipnorm", type=float, default=1.0, help="clipnorm when --moe_safe.")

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
    if args.moe_safe:
        print(f"[EXP6] moe_safe enabled: lr={args.moe_lr} clipnorm={args.moe_clipnorm}", flush=True)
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
                    moe_safe=bool(args.moe_safe),
                    moe_lr=float(args.moe_lr),
                    moe_clipnorm=float(args.moe_clipnorm),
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