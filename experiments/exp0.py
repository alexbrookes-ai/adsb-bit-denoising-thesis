# experiments/exp0.py
# ----------------------------------------------------------------------
# Experiment 0: Loss sweep runner (NO per-loss YAMLs)
# - Loads ONE generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)
# - Sweeps multiple recon losses by injecting cfg["loss"] per run
# - Forces stable per-run loss application (configure_loss + clear_session)
# - Builds/uses a FIXED eval manifest so every run is evaluated identically
# - Disables curriculum and disables early stopping / LR plateau via YAML knobs
#
# DROP-IN (updated 2026-01-06):
# - FIX: sys.path / REPO_ROOT injection happens BEFORE importing experiments.exp1_run
# - FIX: de-duplicated imports; removed unused imports
# - FIX: NPZ clean pointer resolution avoids bad os.getcwd() joins for absolute paths
# - Robust: canonicalizes clean_dir if pointed at dataset root (lla_u32_v1 -> clean_csv)
#
# NEW (loss verification, 2026-01-06):
# - Adds verification that loss configs are actually different between runs
# - Logs active loss config from training.losses module after each application
# - Warns if loss config appears unchanged between different loss variants
# - Adds summary table showing which loss was used for each run
# ----------------------------------------------------------------------

import os
import sys
import copy
import argparse
import random
import glob
import csv
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Repo path MUST be set before importing repo modules
# ----------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd

# TF/Keras (import early to match your environment behavior)
import tensorflow as tf  # noqa: F401
from keras import backend as K  # noqa: F401

# Loss module hooks (global config lives here)
import training.losses as _losses_mod
_configure_loss = getattr(_losses_mod, "configure_loss", None)

# Canonical runner helpers
from experiments.exp1_run import load_yaml, deep_update, ensure_dirs, train_one


# ----------------------------------------------------------------------
# Small path helpers
# ----------------------------------------------------------------------
def _canonical_clean_dir(clean_dir: str) -> str:
    """
    Allow clean_dir to be:
      - data/datasets/lla_u32_v1              (dataset root)
      - data/datasets/lla_u32_v1/clean_csv    (canonical)
      - legacy clean folder
    If dataset root is provided and clean_csv exists, use it.
    """
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    try:
        if os.path.isdir(cd) and os.path.basename(os.path.normpath(cd)) == "lla_u32_v1":
            maybe = os.path.join(cd, "clean_csv")
            if os.path.isdir(maybe):
                return maybe
    except Exception:
        pass
    return cd


# ----------------------------------------------------------------------
# Loss config: per-run application with verification
# ----------------------------------------------------------------------
def _get_active_loss_config() -> Dict[str, any]:
    """
    Extract the currently active loss config from training.losses module.
    Returns a dict with recon_type and other relevant parameters.
    """
    active = {}
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            active = dict(_losses_mod._LOSS_CFG)
    except Exception:
        pass
    
    # Fallback: try to extract recon_type_id
    if "recon_type" not in active:
        try:
            rid_fn = getattr(_losses_mod, "recon_type_id", None)
            if callable(rid_fn):
                rid = int(rid_fn())
                # Map known IDs to names (adjust based on your training/losses.py)
                rid_map = {0: "mse", 1: "bce", 2: "huber", 3: "bce_soft_value", 
                          4: "bce_ieee_weighted", 5: "bce_ieee_weighted_validexp"}
                active["recon_type"] = rid_map.get(rid, f"unknown_id_{rid}")
        except Exception:
            pass
    
    return active


def _verify_loss_config_applied(expected: dict) -> bool:
    """
    Verify that the loss config was actually applied to training.losses module.
    Returns True if active config matches expected, False otherwise.
    """
    active = _get_active_loss_config()
    expected_type = str(expected.get("recon_type", "")).strip().lower()
    active_type = str(active.get("recon_type", "")).strip().lower()
    
    if not expected_type:
        print("[WARN] Expected loss config has no recon_type")
        return False
    
    if not active_type:
        print("[WARN] Active loss config has no recon_type")
        return False
    
    if expected_type != active_type:
        print(f"[ERROR] Loss config mismatch!")
        print(f"  Expected: {expected_type}")
        print(f"  Active:   {active_type}")
        return False
    
    return True


def _apply_loss_cfg_for_run(run_cfg: dict) -> dict:
    """
    Ensure training/losses.py uses the intended loss settings for THIS run.
    Prevents "label-only" sweeps where the recon_type changes in logs but
    the model trains with some stale/previous loss config.

    Also reduces stale tf.function traces by clearing Keras session.
    
    Returns: Active loss config from training.losses module (for logging)
    """
    loss_cfg = run_cfg.get("loss", {})
    if not isinstance(loss_cfg, dict):
        loss_cfg = {}
        run_cfg["loss"] = loss_cfg

    # Clear session to reduce traced-graph reuse across loss variants.
    try:
        K.clear_session()
    except Exception:
        pass

    # Reset any warmup counters (best-effort).
    try:
        reset_fn = getattr(_losses_mod, "reset_soft_value_warmup", None)
        if callable(reset_fn):
            reset_fn()
        else:
            # common counter names (best-effort)
            for name in ["_SV_STEP", "SV_STEP", "_soft_value_step", "soft_value_step"]:
                if hasattr(_losses_mod, name):
                    v = getattr(_losses_mod, name)
                    if hasattr(v, "assign"):
                        v.assign(0)
                    elif isinstance(v, (int, np.integer)):
                        setattr(_losses_mod, name, 0)
    except Exception:
        pass

    # Apply the loss config to training/losses.py globals.
    if callable(_configure_loss):
        try:
            _configure_loss(loss_cfg)
        except Exception as e:
            print(f"[WARN] configure_loss(loss_cfg) failed: {e}")
    else:
        print("[WARN] training.losses.configure_loss not found; loss sweep may be label-only.")

    # Verify and log what was actually applied
    req = str(loss_cfg.get("recon_type", "")).strip()
    active = _get_active_loss_config()
    live = str(active.get("recon_type", "")).strip()

    print(f"[INFO] Applied loss cfg: requested='{req}'  active='{live}'")
    
    if req and live and req != live:
        print(f"[ERROR] ⚠️  Loss config NOT applied correctly!")
        print(f"        This indicates a label-only sweep - model will use wrong loss!")
    
    return active


def _with_loss(cfg: dict, loss_cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["loss"] = copy.deepcopy(loss_cfg) if isinstance(loss_cfg, dict) else {}
    return c


# ----------------------------------------------------------------------
# Training controls (make exp0 deterministic and comparable)
# ----------------------------------------------------------------------
def _force_disable_curriculum(run_cfg: dict) -> dict:
    """
    Disable any curriculum/warmup flags.
    exp1_run.py expects train_curriculum to be dict (or absent), not a bool.
    """
    # Kill obvious legacy booleans
    for k in [
        "curriculum_warmup",
        "use_curriculum_warmup",
        "warmup",
        "enable_warmup",
        "curriculum",
        "use_curriculum",
        "curriculum_enabled",
        "per_epoch_curriculum",
        "use_per_epoch_curriculum",
        "random_file_each_epoch",
        "reload_file_each_epoch",
    ]:
        if k in run_cfg:
            run_cfg[k] = False

    tc = run_cfg.get("train_curriculum", None)
    if isinstance(tc, dict):
        tc["enabled"] = False
        tc["per_epoch"] = False
        run_cfg["train_curriculum"] = tc
    else:
        run_cfg["train_curriculum"] = {"enabled": False, "per_epoch": False}

    if isinstance(run_cfg.get("train"), dict):
        tr = run_cfg["train"]
        for k in ["curriculum", "train_curriculum", "warmup"]:
            if k in tr:
                if isinstance(tr[k], dict):
                    tr[k]["enabled"] = False
                    tr[k]["per_epoch"] = False
                else:
                    tr[k] = {"enabled": False, "per_epoch": False}
        run_cfg["train"] = tr

    return run_cfg


def _force_fixed_epoch_budget(run_cfg: dict, epochs: int) -> dict:
    """
    Force epochs in config and disable early-stop/lr-plateau via knobs
    that exp1_run.py honors.
    """
    run_cfg["epochs"] = int(epochs)

    # Canonical knobs matching exp1_run.py
    es = run_cfg.get("early_stop", {}) if isinstance(run_cfg.get("early_stop", {}), dict) else {}
    es["enabled"] = False
    run_cfg["early_stop"] = es

    lp = run_cfg.get("lr_plateau", {}) if isinstance(run_cfg.get("lr_plateau", {}), dict) else {}
    lp["enabled"] = False
    run_cfg["lr_plateau"] = lp

    # Extra legacy flags (harmless)
    for k in ["use_early_stopping", "early_stopping", "enable_early_stopping", "do_early_stop"]:
        run_cfg[k] = False
        if isinstance(run_cfg.get("train"), dict):
            run_cfg["train"][k] = False

    return run_cfg


def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    """
    Return a length=epochs list where each BER is represented equally (as equally as possible),
    then shuffled deterministically by seed.

    NOTE: Only matters if exp1_run.py consumes epoch_ber_sequence (optional).
    """
    bers = [int(b) for b in bers]
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError(f"epochs must be positive; got {epochs}")
    if len(bers) == 0:
        raise ValueError("bers must be non-empty")

    reps = (epochs + len(bers) - 1) // len(bers)
    seq = (bers * reps)[:epochs]
    rng = random.Random(int(seed))
    rng.shuffle(seq)
    return seq


# ----------------------------------------------------------------------
# Fixed eval manifest generation
# ----------------------------------------------------------------------
def _guess_dirs_from_cfg(cfg: dict) -> Tuple[str, str]:
    """
    Infer clean/noise dirs from YAML config, with u32-dataset defaults.
    """
    clean_dir = cfg.get("clean_dir") or (cfg.get("data", {}) or {}).get("clean_dir")
    noise_dir = (
        cfg.get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("train_noise_dir")
        or (cfg.get("data", {}) or {}).get("noise_dir")
    )

    # Defaults for new layout
    if not clean_dir:
        clean_dir = os.path.join("data", "datasets", "lla_u32_v1")
    if not noise_dir:
        noise_dir = os.path.join("data", "Train_Validation")

    clean_dir = _canonical_clean_dir(clean_dir)
    return clean_dir, os.path.abspath(noise_dir)


def _build_fixed_eval_manifest(
    clean_dir: str,
    noise_dir: str,
    bers: List[int],
    k_per_ber: int,
    seed: int,
    out_csv: str,
) -> List[Dict[str, str]]:
    """
    Create a fixed eval manifest so every trained model is evaluated identically.

    Supports BOTH:
      - legacy noise: *.csv.gz / *.gz / *.csv
      - new u32 noise: *.npz (preferred)

    Output CSV columns: ber,noise_path,clean_path
    """
    import numpy as _np

    bers = [int(b) for b in bers]
    k_per_ber = int(k_per_ber)
    if k_per_ber <= 0:
        raise ValueError(f"k_per_ber must be positive; got {k_per_ber}")

    clean_dir = _canonical_clean_dir(clean_dir)

    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir}")

    rng = random.Random(int(seed))

    def _ber_from_path(p: str) -> Optional[int]:
        m = re.search(r"BER(\d{1,3})", os.path.basename(p))
        return int(m.group(1)) if m else None

    def _clean_from_npz(noise_npz: str) -> Optional[str]:
        try:
            z = _np.load(noise_npz, allow_pickle=True)
        except Exception:
            return None

        if "source_clean_csv" not in z.files:
            return None

        src = z["source_clean_csv"]
        if isinstance(src, _np.ndarray):
            src = src.tolist()
        src = str(src)

        # 1) direct path if exists
        if os.path.isfile(src):
            return src

        # 2) if src is relative, try relative to CWD
        if src and (not os.path.isabs(src)):
            rel = os.path.abspath(os.path.join(os.getcwd(), src))
            if os.path.isfile(rel):
                return rel

        # 3) basename under clean_dir
        base = os.path.basename(src)
        cand = os.path.join(clean_dir, base)
        if os.path.isfile(cand):
            return cand

        return None

    rows: List[Dict[str, str]] = []

    # Pre-index clean files by basename for fast fallback
    clean_basenames = set()
    try:
        clean_basenames = set(os.listdir(clean_dir))
    except Exception:
        clean_basenames = set()

    for ber in bers:
        cand: List[str] = []

        # NPZ candidates (recursive)
        for root, _, files in os.walk(noise_dir):
            for f in files:
                if f.endswith(".npz") and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))

        # Legacy candidates (recursive too, safer)
        for root, _, files in os.walk(noise_dir):
            for f in files:
                if (f.endswith(".csv.gz") or f.endswith(".gz") or f.endswith(".csv")) and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))

        cand = sorted(set(cand))
        if len(cand) == 0:
            raise RuntimeError(f"No noise candidates found for BER{ber} in {noise_dir}")

        rng.shuffle(cand)
        picked = cand[: min(k_per_ber, len(cand))]

        kept = 0
        for noise_path in picked:
            b = _ber_from_path(noise_path)
            if b is None or int(b) != int(ber):
                continue

            clean_path = None
            if noise_path.endswith(".npz"):
                clean_path = _clean_from_npz(noise_path)
            else:
                # Legacy mapping: try the old naming convention if present
                base = os.path.basename(noise_path)
                if ".csv_" in base:
                    prefix = base.split(".csv_", 1)[0]
                    clean_name = prefix + ".csv_clean.gz"
                else:
                    prefix = base.replace(".gz", "")
                    clean_name = prefix + "_clean.gz"
                clean_path = os.path.join(clean_dir, clean_name)

                if not os.path.isfile(clean_path):
                    # fallback: if the legacy clean_name doesn't exist, try basename match
                    if os.path.basename(clean_path) in clean_basenames:
                        clean_path = os.path.join(clean_dir, os.path.basename(clean_path))

            if not clean_path or (not os.path.isfile(clean_path)):
                continue

            rows.append({"ber": str(ber), "noise_path": str(noise_path), "clean_path": str(clean_path)})
            kept += 1

        if kept == 0:
            example = cand[0]
            raise RuntimeError(
                f"Found noise files for BER{ber} but none paired to clean in {clean_dir}.\n"
                f"Example noise: {example}\n"
                f"Hint: for NPZ, ensure source_clean_csv exists in the npz OR the clean basename exists in clean_dir."
            )

    ensure_dirs(os.path.dirname(out_csv))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ber", "noise_path", "clean_path"])
        w.writeheader()
        w.writerows(rows)

    return rows


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, help="Path to generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    ap.add_argument("--out_root", default=os.path.join("results", "exp0_loss"), help="Output root")

    ap.add_argument("--repeats", type=int, default=10, help="Independent runs per loss (different seeds)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; actual seed = seed_base + r")

    ap.add_argument("--epochs", type=int, default=30, help="Train for exactly this many epochs (fixed cap).")
    ap.add_argument("--bers", type=str, default="10,20,30,40", help="Comma-separated BERs (for balanced per-epoch schedule).")
    ap.add_argument("--ber_limit", type=int, default=40, help="Max BER allowed during training file selection.")

    ap.add_argument(
        "--eval_manifest",
        type=str,
        default="",
        help="Optional path to eval manifest CSV (ber,noise_path,clean_path). If empty, auto-generate.",
    )
    ap.add_argument("--eval_k_per_ber", type=int, default=5, help="If generating manifest: trajectories per BER (default: 5).")
    ap.add_argument("--eval_seed", type=int, default=2026, help="If generating manifest: RNG seed (default: 2026).")
    ap.add_argument("--regen_eval_manifest", action="store_true", help="Regenerate manifest even if it exists.")

    ap.add_argument(
        "--include_soft_value",
        action="store_true",
        help="Also include bce_soft_value in the sweep (legacy float-domain regularizer). Default: off.",
    )

    args = ap.parse_args()

    cfg_path = args.config
    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    # Force CNN-only (sweep is about loss functions, not encoders)
    cfg["model_type"] = "cnn"

    ensure_dirs(args.out_root)

    bers = [int(x.strip()) for x in args.bers.split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --bers '{args.bers}'")

    # ----------------------------
    # Build / load fixed eval set
    # ----------------------------
    clean_dir, noise_dir = _guess_dirs_from_cfg(cfg)

    if args.eval_manifest:
        eval_manifest_path = args.eval_manifest
        if not os.path.isfile(eval_manifest_path):
            raise FileNotFoundError(f"--eval_manifest not found: {eval_manifest_path}")
        eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")
    else:
        eval_manifest_path = os.path.join(args.out_root, "eval_manifest.csv")
        if args.regen_eval_manifest or (not os.path.isfile(eval_manifest_path)):
            eval_rows = _build_fixed_eval_manifest(
                clean_dir=clean_dir,
                noise_dir=noise_dir,
                bers=bers,
                k_per_ber=args.eval_k_per_ber,
                seed=args.eval_seed,
                out_csv=eval_manifest_path,
            )
        else:
            eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")

    eval_n = int(len(eval_rows))
    if eval_n <= 0:
        raise RuntimeError(f"Eval manifest is empty: {eval_manifest_path}")

    print(f"[INFO] Fixed eval manifest: {eval_manifest_path} (n={eval_n}, k_per_ber={args.eval_k_per_ber})")
    print(f"[INFO] clean_dir={clean_dir}")
    print(f"[INFO] noise_dir={noise_dir}")

    # ----------------------------
    # Loss variants (NO YAML duplication)
    # ----------------------------
    loss_variants = [
        ("mse", {"recon_type": "mse"}),
        ("bce", {"recon_type": "bce"}),
        ("bce_ieee_weighted", {
            "recon_type": "bce_ieee_weighted",
            "ieee_weighted_scope": "all",
            "ieee_field_weights": {
                "sign": 6.0,
                "exp_msb": 10.0,
                "exp_lsb": 6.0,
                "mant_msb": 2.0,
                "mant_lsb": 1.0,
            },
        }),
        ("bce_ieee_weighted_validexp", {
            "recon_type": "bce_ieee_weighted_validexp",
            "ieee_weighted_scope": "all",
            "validexp_scope": "center",
            "validexp_lambda": 0.02,
            "ieee_field_weights": {
                "sign": 6.0,
                "exp_msb": 10.0,
                "exp_lsb": 6.0,
                "mant_msb": 2.0,
                "mant_lsb": 1.0,
            },
        }),
    ]

    if args.include_soft_value:
        loss_variants.append((
            "bce_soft_value",
            {
                "recon_type": "bce_soft_value",
                "soft_value_scope": "center",
                "soft_value_lambda": 0.01,
                "huber_delta": 0.25,
                "soft_value_normalize": "divide_by_scale",
                "soft_value_scale": 90.0,
                "soft_value_clip_err_abs": 2.0,
                "soft_value_clip_abs": 90.0,
                "soft_value_warmup_steps": 200,
                "soft_value_debug": True,
                "soft_value_debug_every": 200,
            },
        ))

    rows: List[Dict] = []
    loss_tracking: Dict[str, List[str]] = {}  # Track which losses were actually used

    # ----------------------------
    # Sweep
    # ----------------------------
    for tag, loss_cfg in loss_variants:
        for r in range(int(args.repeats)):
            seed = int(args.seed_base + r)

            run_cfg = _with_loss(cfg, loss_cfg)
            run_cfg["seed"] = seed

            # Train selection constraints
            run_cfg["ber_limit"] = int(args.ber_limit)

            # Fixed budget + disable curriculum + disable ES/LR plateau
            run_cfg = _force_fixed_epoch_budget(run_cfg, args.epochs)
            run_cfg = _force_disable_curriculum(run_cfg)

            # Optional (only matters if exp1_run consumes it)
            run_cfg["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, args.epochs, seed)

            # Force identical evaluation across all runs (exp1_run already checks these keys)
            run_cfg["eval_manifest"] = eval_manifest_path
            run_cfg["eval_manifest_path"] = eval_manifest_path
            run_cfg["eval_pairs_csv"] = eval_manifest_path
            run_cfg["eval_n_files"] = eval_n

            run_name = f"cnn_{tag}_seed{seed}"
            out_dir = os.path.join(args.out_root, run_name)
            ensure_dirs(out_dir)

            print(f"\n{'='*70}")
            print(f"[RUN] {run_name}")
            print(f"[INFO] epochs={run_cfg.get('epochs')} ber_limit={run_cfg.get('ber_limit')}")
            print(f"[INFO] loss_cfg={run_cfg.get('loss', {})}")
            print(f"{'='*70}")

            # CRITICAL: apply loss cfg now (pre-trace) for this run
            active_loss = _apply_loss_cfg_for_run(run_cfg)
            active_type = str(active_loss.get("recon_type", "unknown"))
            
            # Track what loss was actually active for this run
            if tag not in loss_tracking:
                loss_tracking[tag] = []
            loss_tracking[tag].append(active_type)
            
            # Verify loss was applied correctly
            if not _verify_loss_config_applied(run_cfg.get("loss", {})):
                print(f"[ERROR] ⚠️⚠️⚠️  LOSS CONFIG MISMATCH FOR {run_name}")
                print(f"[ERROR] This run will use the WRONG loss function!")
                print(f"[ERROR] Expected: {tag}, Got: {active_type}")

            # Train + eval using exp1_run.py
            rmse, _ = train_one(run_cfg, out_dir)

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "variant": run_name,
                "recon_type": run_cfg.get("loss", {}).get("recon_type", ""),
                "active_recon_type": active_type,  # NEW: What was actually used
                "receptive_field": run_cfg.get("receptive_field", ""),
                "ber_limit": run_cfg.get("ber_limit", ""),
                "bers": ",".join(str(b) for b in bers),
                "epochs": run_cfg.get("epochs", ""),
                "seed": run_cfg.get("seed", ""),
                "eval_manifest": eval_manifest_path,
                "eval_n": eval_n,
                "rmse_single": float(rmse) if np.isfinite(rmse) else np.nan,
                "rmse_is_finite": bool(np.isfinite(rmse)),
                "out_dir": out_dir,
            }

            # Log loss knobs for audit
            for k in ["validexp_lambda", "validexp_scope", "ieee_weighted_scope"]:
                if k in run_cfg.get("loss", {}):
                    row[k] = run_cfg["loss"][k]

            rows.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir, "eval.csv"), index=False)

    # ----------------------------
    # Loss verification summary
    # ----------------------------
    print("\n" + "="*70)
    print("=== Loss Configuration Verification ===")
    print("="*70)
    
    all_correct = True
    for tag, active_types in loss_tracking.items():
        unique_active = set(active_types)
        if len(unique_active) == 1 and tag in list(unique_active)[0].lower():
            print(f"✓ {tag:<30} correctly used in all {len(active_types)} runs")
        else:
            print(f"✗ {tag:<30} had MISMATCHES:")
            for at in unique_active:
                count = active_types.count(at)
                print(f"    {at}: {count}/{len(active_types)} runs")
            all_correct = False
    
    if not all_correct:
        print("\n⚠️  WARNING: Loss configuration mismatches detected!")
        print("   Some runs may have used incorrect loss functions.")
        print("   Check the 'active_recon_type' column in results.")

    # ----------------------------
    # Aggregate logs
    # ----------------------------
    df = pd.DataFrame(rows)
    df["rmse_single"] = pd.to_numeric(df["rmse_single"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    summary_path = os.path.join(args.out_root, "loss_sweep_summary.csv")
    if os.path.isfile(summary_path):
        try:
            df_prev = pd.read_csv(summary_path)
            df = pd.concat([df_prev, df], ignore_index=True)
        except Exception:
            pass
    df.to_csv(summary_path, index=False)
    print(f"\n[LOGGED] {summary_path}")

    stats = (
        df.groupby("recon_type")["rmse_single"]
          .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
          .reset_index()
          .sort_values("mean")
    )
    stats_path = os.path.join(args.out_root, "loss_sweep_stats.csv")
    stats.to_csv(stats_path, index=False)

    print("\n[STATS]")
    print(stats)
    print(f"[LOGGED] {stats_path}")


if __name__ == "__main__":
    main()