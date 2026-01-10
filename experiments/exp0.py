#!/usr/bin/env python3
"""
experiments/exp0.py
----------------------------------------------------------------------
Experiment 0: Loss sweep runner (NO per-loss YAMLs)
- Loads ONE generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)
- Sweeps multiple recon losses by injecting cfg["loss"] per run
- Forces stable per-run loss application (configure_loss + clear_session)
- Builds/uses a FIXED eval manifest so every run is evaluated identically
- Disables curriculum and disables early stopping / LR plateau via YAML knobs

DROP-IN (updated 2026-01-09):
- FIX: Brier eval model loading now only targets Keras v3-compatible single-file artifacts (*.keras)
       and will NOT attempt to load directories like ".../model" (which fails under Keras 3).
- FIX: Robustly searches common checkpoint locations (ckpt/best.keras, checkpoints/best.keras, etc.)
       and falls back to the newest *.keras file found under the run directory.
- Robust: If only encoder/decoder are saved (encoder.keras / decoder.keras) and no full model exists,
          Brier eval logs NaN with a clear warning instead of crashing.
- Robust: Iterator probing now also tries passing batch_size when supported.

NEW (posterior-aware losses, 2026-01-09):
- Adds 3 additional loss variants that optimize "quality of belief" not only point RMSE:
    1) bce_ieee_weighted_brier: weighted BCE + Brier calibration penalty
    2) bce_ieee_weighted_entropy: weighted BCE + small entropy regularizer (sharpness)
    3) bce_ieee_weighted_validfloat: weighted BCE + penalty for NaN/Inf probability mass

NEW (Brier as eval metric, 2026-01-09):
- Computes an evaluation Brier score on the SAME fixed eval manifest (calibration metric).
  This uses the trained model's bit-probabilities vs the true clean bits.
  Implementation tries (in order):
    (A) to reuse an eval batch iterator from experiments/exp1_run.py if present
    (B) otherwise, falls back to reading cached eval tensors if exp1_run saved them
        (eval_bits.npz / eval_cache.npz / eval_preds.npz)
  If neither is available, brier_score is logged as NaN with a clear warning.
----------------------------------------------------------------------

NOTE:
- This file does NOT require changes to training/losses.py.
- If you want Brier to ALWAYS compute, ensure exp1_run.py saves a full model artifact:
    out_dir/ckpt/best.keras   (recommended)
  OR exposes an eval iterator over (x_batch, y_true_bits_batch) for a given eval_manifest.
"""

import os
import sys
import copy
import argparse
import random
import glob
import csv
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Iterable, Any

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
import experiments.exp1_run as _exp1_mod  # used for optional eval iterators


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
def _get_active_loss_config() -> Dict[str, Any]:
    """
    Extract the currently active loss config from training.losses module.
    Returns a dict with recon_type and other relevant parameters.
    """
    active: Dict[str, Any] = {}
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
                rid_map = {
                    0: "mse",
                    1: "bce",
                    2: "huber",
                    3: "bce_soft_value",
                    4: "bce_ieee_weighted",
                    5: "bce_ieee_weighted_validexp",
                    6: "bce_ieee_weighted_brier",
                    7: "bce_ieee_weighted_entropy",
                    8: "bce_ieee_weighted_validfloat",
                }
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
        print("[ERROR] Loss config mismatch!")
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
        print("[ERROR] ⚠️  Loss config NOT applied correctly!")
        print("        This indicates a label-only sweep - model will use wrong loss!")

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

    es = run_cfg.get("early_stop", {}) if isinstance(run_cfg.get("early_stop", {}), dict) else {}
    es["enabled"] = False
    run_cfg["early_stop"] = es

    lp = run_cfg.get("lr_plateau", {}) if isinstance(run_cfg.get("lr_plateau", {}), dict) else {}
    lp["enabled"] = False
    run_cfg["lr_plateau"] = lp

    for k in ["use_early_stopping", "early_stopping", "enable_early_stopping", "do_early_stop"]:
        run_cfg[k] = False
        if isinstance(run_cfg.get("train"), dict):
            run_cfg["train"][k] = False

    return run_cfg


def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    """
    Return a length=epochs list where each BER is represented equally (as equally as possible),
    then shuffled deterministically by seed.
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

        if os.path.isfile(src):
            return src

        # Avoid os.getcwd() joining for absolute paths; only join if relative.
        if src and (not os.path.isabs(src)):
            rel = os.path.abspath(os.path.join(os.getcwd(), src))
            if os.path.isfile(rel):
                return rel

        base = os.path.basename(src)
        cand = os.path.join(clean_dir, base)
        if os.path.isfile(cand):
            return cand

        return None

    rows: List[Dict[str, str]] = []

    clean_basenames = set()
    try:
        clean_basenames = set(os.listdir(clean_dir))
    except Exception:
        clean_basenames = set()

    for ber in bers:
        cand: List[str] = []

        for root, _, files in os.walk(noise_dir):
            for f in files:
                if f.endswith(".npz") and (f"BER{ber}" in f or f"BER{ber:02d}" in f):
                    cand.append(os.path.join(root, f))

        for root, _, files in os.walk(noise_dir):
            for f in files:
                if (f.endswith(".csv.gz") or f.endswith(".gz") or f.endswith(".csv")) and (
                    f"BER{ber}" in f or f"BER{ber:02d}" in f
                ):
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
                base = os.path.basename(noise_path)
                if ".csv_" in base:
                    prefix = base.split(".csv_", 1)[0]
                    clean_name = prefix + ".csv_clean.gz"
                else:
                    prefix = base.replace(".gz", "")
                    clean_name = prefix + "_clean.gz"
                clean_path = os.path.join(clean_dir, clean_name)

                if not os.path.isfile(clean_path):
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
# Brier eval metric helpers
# ----------------------------------------------------------------------
def _brier_from_probs(y_true_bits: np.ndarray, y_pred_probs: np.ndarray) -> float:
    """
    Mean Brier score over all elements: mean((p - y)^2).
    Handles shapes:
      - (B, 32)
      - (B, T, 32)  -> uses center timestep by default
    """
    if y_true_bits is None or y_pred_probs is None:
        return np.nan

    yt = np.asarray(y_true_bits, dtype=np.float32)
    yp = np.asarray(y_pred_probs, dtype=np.float32)

    # If time axis exists, take center frame
    if yt.ndim == 3:
        c = yt.shape[1] // 2
        yt = yt[:, c, :]
    if yp.ndim == 3:
        c = yp.shape[1] // 2
        yp = yp[:, c, :]

    if yt.shape != yp.shape:
        try:
            diff = yp - yt
            return float(np.mean(diff * diff))
        except Exception:
            return np.nan

    diff = yp - yt
    return float(np.mean(diff * diff))


def _collect_candidate_model_files(out_dir: str) -> List[str]:
    """
    Return a list of existing single-file Keras artifacts (*.keras) in priority order.
    This explicitly avoids directory-based SavedModel loading (Keras 3 incompatibility in your setup).
    """
    od = os.path.abspath(out_dir)

    # High-priority explicit file paths (best.keras etc.)
    candidates = [
        os.path.join(od, "ckpt", "best.keras"),
        os.path.join(od, "ckpt", "best_model.keras"),
        os.path.join(od, "ckpt", "model.keras"),
        os.path.join(od, "ckpt", "final.keras"),
        os.path.join(od, "checkpoints", "best.keras"),
        os.path.join(od, "checkpoints", "best_model.keras"),
        os.path.join(od, "checkpoints", "model.keras"),
        os.path.join(od, "checkpoints", "final.keras"),
        os.path.join(od, "best.keras"),
        os.path.join(od, "best_model.keras"),
        os.path.join(od, "model.keras"),
        os.path.join(od, "final.keras"),
        os.path.join(od, "model", "best.keras"),
        os.path.join(od, "model", "best_model.keras"),
        os.path.join(od, "model", "model.keras"),
        os.path.join(od, "model", "final.keras"),
    ]

    found: List[str] = []
    for p in candidates:
        if os.path.isfile(p) and p.endswith(".keras"):
            found.append(p)

    # Broader fallback: any *.keras file under out_dir, sorted newest-first
    globs = [
        os.path.join(od, "*.keras"),
        os.path.join(od, "ckpt", "*.keras"),
        os.path.join(od, "checkpoints", "*.keras"),
        os.path.join(od, "model", "*.keras"),
    ]
    for g in globs:
        for p in glob.glob(g):
            if os.path.isfile(p) and p.endswith(".keras"):
                found.append(p)

    # De-dupe while preserving order
    seen = set()
    uniq: List[str] = []
    for p in found:
        if p not in seen:
            uniq.append(p)
            seen.add(p)

    # Now sort the "fallback discovered" portion by mtime (newest first),
    # but keep explicit-priority files ahead of random discovered files.
    # To do this cleanly: split into (explicit list order hits) then others by mtime.
    explicit_set = set([p for p in candidates if isinstance(p, str)])
    explicit_hits = [p for p in uniq if p in explicit_set]
    other_hits = [p for p in uniq if p not in explicit_set]

    try:
        other_hits.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    except Exception:
        pass

    return explicit_hits + other_hits


def _find_saved_model_path(out_dir: str) -> Optional[str]:
    """
    Locate a Keras v3 single-file model artifact to load for evaluation.
    Returns a path to a *.keras file, or None.
    """
    files = _collect_candidate_model_files(out_dir)
    if not files:
        return None

    # Avoid loading encoder/decoder sub-models as "the model" for brier.
    # If a full model exists, it should usually be named best/model/final without encoder/decoder in name.
    def _is_probably_encoder_decoder(p: str) -> bool:
        b = os.path.basename(p).lower()
        return ("encoder" in b) or ("decoder" in b)

    non_sub = [p for p in files if not _is_probably_encoder_decoder(p)]
    if non_sub:
        return non_sub[0]

    # If only encoder/decoder exist, we cannot compute brier reliably without reconstructing the full graph.
    return None


def _load_model_for_eval(out_dir: str):
    """
    Load a model from a single-file Keras artifact (*.keras).
    Returns (model, path_attempted_or_used).
    """
    p = _find_saved_model_path(out_dir)
    if not p:
        # Provide actionable debug info
        all_files = _collect_candidate_model_files(out_dir)
        if all_files:
            print("[WARN] Found only encoder/decoder *.keras files; no full model artifact exists for Brier eval.")
            for f in all_files[:5]:
                print(f"[WARN] Found: {f}")
        else:
            print("[WARN] No *.keras files found for Brier eval.")
        return None, None

    try:
        # compile=False so we don't depend on custom losses/metrics for loading
        m = tf.keras.models.load_model(p, compile=False)
        return m, p
    except Exception as e:
        print(f"[WARN] Failed to load model from {p}: {e}")
        return None, p


def _iter_eval_batches_via_exp1(
    run_cfg: dict,
    eval_manifest_path: str,
    batch_size: int,
) -> Optional[Iterable[Tuple[np.ndarray, np.ndarray]]]:
    """
    Try to reuse an iterator/dataset builder from experiments/exp1_run.py.
    This probes common helper names.

    Expected yield: (x_batch, y_true_bits_batch),
    where y_true_bits are 0/1 bits aligned to the prediction outputs.
    """
    mod = _exp1_mod

    fn_names = [
        "iter_eval_batches_from_manifest",
        "iter_eval_batches",
        "build_eval_dataset_from_manifest",
        "make_eval_dataset_from_manifest",
        "eval_dataset_from_manifest",
    ]

    for name in fn_names:
        fn = getattr(mod, name, None)
        if not callable(fn):
            continue

        # Try multiple signature patterns including batch_size.
        call_patterns = [
            lambda: fn(run_cfg, eval_manifest_path, batch_size=batch_size),
            lambda: fn(run_cfg, eval_manifest_path),
            lambda: fn(run_cfg, eval_manifest_path, split="eval", batch_size=batch_size),
            lambda: fn(run_cfg, eval_manifest_path, split="eval"),
            lambda: fn(eval_manifest_path, run_cfg, batch_size=batch_size),
            lambda: fn(eval_manifest_path, run_cfg),
            lambda: fn(eval_manifest_path, run_cfg, split="eval", batch_size=batch_size),
            lambda: fn(eval_manifest_path, run_cfg, split="eval"),
        ]

        for caller in call_patterns:
            try:
                it = caller()
                if it is not None:
                    return it
            except TypeError:
                continue
            except Exception as e:
                print(f"[WARN] {name} exists but failed: {e}")
                break

    return None


def _brier_from_saved_eval_cache(out_dir: str) -> Optional[float]:
    """
    Fallback: if exp1_run saved eval tensors, compute Brier from them.
    Supported files (best-effort):
      - eval_bits.npz with keys: y_true_bits, y_pred_probs
      - eval_cache.npz with keys: y_true, y_pred
      - eval_preds.npz with similar keys
    """
    for fn in ["eval_bits.npz", "eval_cache.npz", "eval_preds.npz"]:
        p = os.path.join(out_dir, fn)
        if not os.path.isfile(p):
            continue
        try:
            z = np.load(p, allow_pickle=True)
            keys = set(z.files)

            y_true = None
            y_pred = None

            for k in ["y_true_bits", "y_true", "Y_true", "true_bits", "clean_bits", "targets_bits"]:
                if k in keys:
                    y_true = z[k]
                    break

            for k in ["y_pred_probs", "y_pred", "Y_pred", "pred_probs", "probs", "predictions_probs"]:
                if k in keys:
                    y_pred = z[k]
                    break

            if y_true is None or y_pred is None:
                continue

            return _brier_from_probs(y_true, y_pred)
        except Exception as e:
            print(f"[WARN] Failed reading {p}: {e}")
            continue

    return None


def compute_brier_eval_metric(
    run_cfg: dict,
    out_dir: str,
    eval_manifest_path: str,
    batch_size: int = 128,
) -> float:
    """
    Compute Brier score on the fixed eval manifest for this trained run.
    Best-effort strategy:
      1) If cached eval tensors exist (eval_bits.npz / eval_cache.npz / eval_preds.npz), use them.
      2) Else load saved full model (*.keras) and iterate eval batches via exp1_run helpers.
      3) Else return NaN.
    """
    cached = _brier_from_saved_eval_cache(out_dir)
    if cached is not None and np.isfinite(cached):
        return float(cached)

    model, model_path = _load_model_for_eval(out_dir)
    if model is None:
        print("[WARN] Brier eval: could not load a full model artifact (*.keras); logging NaN.")
        if model_path:
            print(f"[WARN] Last attempted model path: {model_path}")
        return np.nan

    it = _iter_eval_batches_via_exp1(run_cfg, eval_manifest_path, batch_size=int(batch_size))
    if it is None:
        print("[WARN] Brier eval: exp1_run.py does not expose an eval batch iterator for the manifest.")
        print("[WARN] Add iter_eval_batches_from_manifest(...) in exp1_run.py OR save eval_bits.npz for this metric.")
        return np.nan

    total_sum = 0.0
    total_count = 0

    for xb, yb in it:
        if xb is None or yb is None:
            continue

        # Predict probabilities
        try:
            yp = model.predict_on_batch(xb)
        except Exception:
            try:
                yp = model(xb, training=False).numpy()
            except Exception:
                continue

        yt = np.asarray(yb, dtype=np.float32)
        yp = np.asarray(yp, dtype=np.float32)

        # If exp1 yields (B,T,32), center it
        if yt.ndim == 3:
            yt = yt[:, yt.shape[1] // 2, :]
        if yp.ndim == 3:
            yp = yp[:, yp.shape[1] // 2, :]

        if yt.shape != yp.shape:
            continue

        diff = (yp - yt)
        b = float(np.mean(diff * diff))
        bs = int(yt.shape[0])
        total_sum += b * bs
        total_count += bs

    if total_count <= 0:
        return np.nan
    return float(total_sum / total_count)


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

    # Brier eval controls (explicit on/off)
    ap.add_argument("--eval_brier", action="store_true", help="Compute and log Brier score on eval manifest.")
    ap.add_argument("--no_eval_brier", action="store_true", help="Disable Brier eval metric computation.")
    ap.add_argument("--brier_batch_size", type=int, default=128, help="Batch size for Brier eval (if iterator exists).")

    args = ap.parse_args()

    eval_brier = bool(args.eval_brier) and (not bool(args.no_eval_brier))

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
    base_ieee_weights = {
        "sign": 6.0,
        "exp_msb": 10.0,
        "exp_lsb": 6.0,
        "mant_msb": 2.0,
        "mant_lsb": 1.0,
    }

    loss_variants = [
        ("mse", {"recon_type": "mse"}),
        ("bce", {"recon_type": "bce"}),
        (
            "bce_ieee_weighted",
            {
                "recon_type": "bce_ieee_weighted",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
            },
        ),
        (
            "bce_ieee_weighted_validexp",
            {
                "recon_type": "bce_ieee_weighted_validexp",
                "ieee_weighted_scope": "all",
                "validexp_scope": "center",
                "validexp_lambda": 0.02,
                "ieee_field_weights": dict(base_ieee_weights),
            },
        ),
        # posterior-aware variants (require losses.py support)
        (
            "bce_ieee_weighted_brier",
            {
                "recon_type": "bce_ieee_weighted_brier",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "brier_lambda": 0.10,
            },
        ),
        (
            "bce_ieee_weighted_entropy",
            {
                "recon_type": "bce_ieee_weighted_entropy",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "entropy_lambda": 0.005,
                "entropy_scope": "all",
            },
        ),
        (
            "bce_ieee_weighted_validfloat",
            {
                "recon_type": "bce_ieee_weighted_validfloat",
                "ieee_weighted_scope": "all",
                "ieee_field_weights": dict(base_ieee_weights),
                "validfloat_lambda": 0.02,
                "validfloat_forbid": ["nan", "inf"],
                "validfloat_scope": "center",
            },
        ),
    ]

    if args.include_soft_value:
        loss_variants.append(
            (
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
            )
        )

    rows: List[Dict[str, Any]] = []
    loss_tracking: Dict[str, List[str]] = {}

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

            # Force identical evaluation across all runs (exp1_run checks these keys)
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
            loss_tracking.setdefault(tag, []).append(active_type)

            # Verify loss was applied correctly
            if not _verify_loss_config_applied(run_cfg.get("loss", {})):
                print(f"[ERROR] ⚠️⚠️⚠️  LOSS CONFIG MISMATCH FOR {run_name}")
                print(f"[ERROR] Expected: {tag}, Got: {active_type}")

            # Train + eval using exp1_run.py
            rmse, _ = train_one(run_cfg, out_dir)

            # NEW: Brier score eval (best-effort)
            brier = np.nan
            if eval_brier:
                brier = compute_brier_eval_metric(
                    run_cfg=run_cfg,
                    out_dir=out_dir,
                    eval_manifest_path=eval_manifest_path,
                    batch_size=int(args.brier_batch_size),
                )
                if not np.isfinite(brier):
                    print("[WARN] Brier score could not be computed (logged as NaN).")
                else:
                    print(f"[METRIC] brier_score={brier:.8f}")

            row: Dict[str, Any] = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "variant": run_name,
                "recon_type": run_cfg.get("loss", {}).get("recon_type", ""),
                "active_recon_type": active_type,  # what was actually used
                "receptive_field": run_cfg.get("receptive_field", ""),
                "ber_limit": run_cfg.get("ber_limit", ""),
                "bers": ",".join(str(b) for b in bers),
                "epochs": run_cfg.get("epochs", ""),
                "seed": run_cfg.get("seed", ""),
                "eval_manifest": eval_manifest_path,
                "eval_n": eval_n,
                "rmse_single": float(rmse) if np.isfinite(rmse) else np.nan,
                "rmse_is_finite": bool(np.isfinite(rmse)),
                "brier_score": float(brier) if np.isfinite(brier) else np.nan,
                "brier_is_finite": bool(np.isfinite(brier)),
                "out_dir": out_dir,
            }

            # Log common knobs for audit
            for k in [
                "validexp_lambda",
                "validexp_scope",
                "ieee_weighted_scope",
                "brier_lambda",
                "entropy_lambda",
                "entropy_scope",
                "validfloat_lambda",
                "validfloat_scope",
            ]:
                if k in run_cfg.get("loss", {}):
                    row[k] = run_cfg["loss"][k]

            rows.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir, "eval.csv"), index=False)

    # ----------------------------
    # Loss verification summary
    # ----------------------------
    print("\n" + "=" * 70)
    print("=== Loss Configuration Verification ===")
    print("=" * 70)

    all_correct = True
    for tag, active_types in loss_tracking.items():
        unique_active = set(active_types)
        # "correct" is best-effort: active recon_type string contains tag (case-insensitive)
        if len(unique_active) == 1 and (tag.lower() in list(unique_active)[0].lower()):
            print(f"✓ {tag:<34} correctly used in all {len(active_types)} runs")
        else:
            print(f"✗ {tag:<34} had MISMATCHES:")
            for at in unique_active:
                count = active_types.count(at)
                print(f"    {at}: {count}/{len(active_types)} runs")
            all_correct = False

    if not all_correct:
        print("\n⚠️  WARNING: Loss configuration mismatches detected!")
        print("   Check the 'active_recon_type' column in results.")

    # ----------------------------
    # Aggregate logs
    # ----------------------------
    df = pd.DataFrame(rows)
    df["rmse_single"] = pd.to_numeric(df["rmse_single"], errors="coerce")
    df["brier_score"] = pd.to_numeric(df["brier_score"], errors="coerce")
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

    # RMSE stats
    rmse_stats = (
        df.groupby("recon_type")["rmse_single"]
        .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
        .reset_index()
        .sort_values("mean")
    )

    # Brier stats
    brier_stats = (
        df.groupby("recon_type")["brier_score"]
        .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
        .reset_index()
        .sort_values("mean")
    )

    stats_path = os.path.join(args.out_root, "loss_sweep_stats.csv")
    rmse_stats.to_csv(stats_path, index=False)
    print("\n[STATS] RMSE")
    print(rmse_stats)
    print(f"[LOGGED] {stats_path}")

    brier_path = os.path.join(args.out_root, "loss_sweep_brier_stats.csv")
    brier_stats.to_csv(brier_path, index=False)
    print("\n[STATS] Brier (calibration)")
    print(brier_stats)
    print(f"[LOGGED] {brier_path}")


if __name__ == "__main__":
    main()
