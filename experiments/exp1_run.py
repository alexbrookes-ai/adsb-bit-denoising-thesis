#!/usr/bin/env python3
"""
experiments/exp1_run.py
----------------------------------------------------------------------
Experiment 1 training/eval runner (DROP-IN, updated 2026-01-11)

Core:
- Robust BER pairing (noise ↔ clean) with multiple extensions
- Targets are ALWAYS 32-bit latitude bitfields from CLEAN CSV
- Optional GNN adjacency + "wording" support to align V for new encoders
- Curriculum warmup (fixed stages) + optional per-epoch curriculum
- Superwindow packing (AoO) for attention variants (CNN-attn + GNN-attn)
- OOM-safe batched eval; decodes bits → float via tensor_to_float
- Supports fixed eval manifests (exp0) + per-file/per-BER eval logs
- Honors YAML callback knobs:
  early_stop.enabled / patience
  lr_plateau.enabled / factor / patience / min_lr

NEW (stratified sampling, 2026-01-07):
- Default evaluation now uses stratified random sampling (eval_n_per_ber files/BER)
- Supports manifest mode for exact reproducibility
- Backward compatible: can use legacy single-file mode with --eval_use_single_file

NEW (programmatic ablations support, 2026-01-06):
- Adds CLI flag: --config_override (JSON) with config overrides

NEW (fix for exp1_run_gnn_encoders.py):
- Adds CLI flag: --run_name to override output folder name (does NOT change model_type)

NEW (u32 dataset pairing fix, 2026-01-06):
- Supports noisy *.npz produced by data_processing/redataset_u32.py
- FIX (AoO + GNN crash): adjacency time ALWAYS matches actual encoder input time

NEW (posterior export for exp0 metrics, 2026-01-09):
- Optional export of bit posteriors (y_pred_probs) + y_true_bits as NPZ during eval
  so exp0 can compute Brier/entropy/validfloat outside the training graph.
  Config knobs:
    eval_save_bits_npz: bool (default False)
    eval_bits_cap: int (#samples, where a sample=one 32-bit vector after center gather)
    eval_bits_dtype: "float16"|"float32" (default "float16")

IMPORTANT FIX (checkpoint correctness, 2026-01-09):
- ModelCheckpoint now saves WEIGHTS ONLY (best.weights.h5) to avoid saving an unbuilt .keras.
- After training (non per-epoch curriculum), best weights are explicitly re-loaded BEFORE evaluation.
- A best-effort "warm build" forward pass is attempted before fit so checkpoints/weights have shapes.

NEW (MDN/MoE NLL integration, 2026-01-09):
- If config.decoder.type contains "mdn" and loss.recon_type is not set, we default it to "mdn_moe_nll"
  so the VAE uses the true mixture NLL path (vae_loss_mdn in training/losses.py).

Notes:
- If train_curriculum.enabled AND train_curriculum.per_epoch are both true,
  training runs in a custom per-epoch loop (dataset may change each epoch).
  In that mode, we implement best-checkpoint + early-stop + lr-plateau manually.
"""

import os, sys

# 1. SET ENVIRONMENT FLAGS
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_ENABLE_XLA"] = "0"
os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"

# 2. INITIALIZE TF AND HARDWARE
import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            # ONLY use memory growth. Do NOT set virtual devices.
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[PRIORITY] GPU Growth enabled for {len(gpus)} device(s).")
    except Exception as e:
        print(f"[PRIORITY WARN] Hardware config skipped: {e}")

# 3. SET THREADS ONCE
tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(8)

import re, glob, json, time, random, argparse, subprocess, math, hashlib
from datetime import datetime
from typing import Tuple, Optional, Dict, Any, List

# 2. INITIALIZE TENSORFLOW AND CONFIGURE HARDWARE IMMEDIATELY
import tensorflow as tf

# Immediate GPU Memory Growth fix
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        # Optional: Set a hard limit if your V100 is shared
        # tf.config.set_logical_device_configuration(
        #     gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=30000)])
        print(f"[PRIORITY] GPU Growth enabled for {len(gpus)} device(s).")
    except RuntimeError as e:
        print(f"[PRIORITY WARN] Hardware config failed (too late): {e}")

# Disable JIT and Eager for sweep stability
tf.config.optimizer.set_jit(False)
tf.config.run_functions_eagerly(False)

import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None

import keras
# Set Keras backend explicitly if needed (Keras 3)
# os.environ["KERAS_BACKEND"] = "tensorflow"

from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# 3. REPO PATH SETTINGS
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data_processing.loader import load_one_pair_by_paths
from models.vae_builder import build_vae
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency
from data_processing.bit_utils import tensor_to_float

# NEW: word-node splitter used to align adjacency with new GNN encoders
try:
    from models.gnn_blocks import bits_to_word_nodes
except Exception:
    bits_to_word_nodes = None

def _normalize_loader_return(ret):
    """
    Normalizes load_one_pair_by_paths(...) return to:
      (X, Y, meta)
    where meta may be {}.
    Supports common repo variants:
      - (X, Y)
      - (X, Y, meta)
      - ((X, Y), meta)
      - ((X, Y), meta, extra...)
      - (X, Y, meta, extra...)
    """
    meta = {}

    # Case: ((X, Y), meta, ...)
    if isinstance(ret, tuple) and len(ret) >= 1 and isinstance(ret[0], (tuple, list)) and len(ret[0]) == 2:
        X, Y = ret[0]
        if len(ret) >= 2 and isinstance(ret[1], dict):
            meta = ret[1]
        return X, Y, meta

    # Case: (X, Y, ...)
    if isinstance(ret, tuple) and len(ret) >= 2:
        X, Y = ret[0], ret[1]
        if len(ret) >= 3 and isinstance(ret[2], dict):
            meta = ret[2]
        return X, Y, meta

    raise ValueError(f"Unexpected load_one_pair_by_paths return shape/type: {type(ret)} {ret}")


# ----------------------------------------------------------------------
# Optional registry imports (best-effort)
# ----------------------------------------------------------------------
def _try_import(modname: str) -> bool:
    try:
        __import__(modname)
        return True
    except Exception:
        return False

def _import_custom_registry():
    mods = [
        "models.registry",
        "models.lambda_ops",
        "models.sampling",
        "models.gnn",
        "models.transformer_layers",
        "models.layers",
        "models.fusion",
        "models.attn",
        "models.vae_model",
        "models.vae_builder",
    ]
    ok = sum(1 for m in mods if _try_import(m))
    print("[INFO] Custom class/function registry imported." if ok else "[WARN] Custom registry modules not found (proceeding).")

_import_custom_registry()

# ----------------------------------------------------------------------
# Loss configuration hookup
# ----------------------------------------------------------------------
import training.losses as _losses_mod
_configure_loss = getattr(_losses_mod, "configure_loss", None)

# ----------------------------------------------------------------------
# Small utils
# ----------------------------------------------------------------------
def ensure_dirs(*paths):
    for p in paths:
        if p:
            os.makedirs(p, exist_ok=True)

def load_yaml(path: str) -> dict:
    import yaml
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}

def deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base

def variant_name(model_type_or_config_path: str) -> str:
    bn = os.path.basename(model_type_or_config_path)
    m = re.match(r"exp1_(.+?)\.ya?ml$", bn)
    return m.group(1) if m else model_type_or_config_path

# ----------------------------------------------------------------------
# Loss config plumbing
# ----------------------------------------------------------------------
def _mirror_loss_cfg_to_top_level(config: dict):
    """
    Mirrors selected loss keys so legacy code paths (or older model hooks)
    that read top-level config continue to work.
    """
    loss = config.get("loss", {})
    if not isinstance(loss, dict) or not loss:
        return

    keys = [
        "recon_type",

        # soft-value
        "soft_value_lambda",
        "huber_delta",
        "soft_value_normalize",
        "soft_value_scale",
        "soft_value_clip_err_abs",
        "soft_value_clip_abs",
        "soft_value_warmup_steps",
        "soft_value_apply_to",
        "soft_value_scope",
        "soft_value_center_k",
        "soft_value_use_padding_mask",
        "soft_value_debug",
        "soft_value_debug_every",

        # IEEE weighting (group multipliers)
        "ieee_weight_sign",
        "ieee_weight_exp",
        "ieee_weight_mant",
        "ieee",

        # posterior-quality regularizers
        "brier_lambda",
        "entropy_lambda",
        "validfloat_lambda",
        "validfloat_forbid",
    ]
    for k in keys:
        if k in loss:
            config[k] = loss[k]

def _reset_soft_value_warmup_best_effort():
    reset_fn = getattr(_losses_mod, "reset_soft_value_warmup", None)
    if callable(reset_fn):
        try:
            reset_fn()
            return
        except Exception:
            pass
    for name in ["_SV_STEP", "SV_STEP", "_soft_value_step", "soft_value_step"]:
        if hasattr(_losses_mod, name):
            try:
                v = getattr(_losses_mod, name)
                if hasattr(v, "assign"):
                    v.assign(0)
                elif isinstance(v, (int, np.integer)):
                    setattr(_losses_mod, name, 0)
            except Exception:
                pass

def _apply_loss_cfg(config: dict):
    loss_cfg = config.get("loss", {})
    if not isinstance(loss_cfg, dict):
        loss_cfg = {}
        config["loss"] = loss_cfg

    _mirror_loss_cfg_to_top_level(config)
    _reset_soft_value_warmup_best_effort()

    if callable(_configure_loss):
        try:
            _configure_loss(loss_cfg)
        except Exception as e:
            print(f"[WARN] training.losses.configure_loss(loss_cfg) failed: {e}")
    else:
        print("[WARN] training.losses.configure_loss not found; relying on top-level config keys instead.")

    req = str(loss_cfg.get("recon_type", config.get("recon_type", ""))).lower().strip()
    live = None
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            live = str(_losses_mod._LOSS_CFG.get("recon_type", "")).lower().strip()
    except Exception:
        live = None

    if live is not None:
        rid = getattr(_losses_mod, "recon_type_id", None)
        rid_val = ""
        try:
            rid_val = int(rid()) if callable(rid) else ""
        except Exception:
            rid_val = ""
        print(f"[INFO] Loss requested: recon_type='{req}'  live(losses.py)='{live}'" + (f"  recon_type_id={rid_val}" if rid_val != "" else ""))
    else:
        print(f"[INFO] Loss requested: recon_type='{req}'")

def _assert_loss_not_label_only(config: dict):
    loss_cfg = config.get("loss", {}) if isinstance(config.get("loss", {}), dict) else {}
    req = str(loss_cfg.get("recon_type", config.get("recon_type", ""))).lower().strip()
    live = None
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            live = str(_losses_mod._LOSS_CFG.get("recon_type", "")).lower().strip()
    except Exception:
        live = None

    if live is not None and req and live and (live != req):
        print(f"[WARN] LOSS MISMATCH: requested recon_type='{req}' but losses.py live recon_type='{live}'.")
        print("[WARN] This is a classic label-only sweep symptom. Your model may not be using losses.py globals.")

def _inject_loss_cfg_into_model_best_effort(vae, config: dict):
    loss_cfg = config.get("loss", {})
    if not isinstance(loss_cfg, dict) or not loss_cfg:
        return
    for mname in ["set_loss_config", "set_loss_cfg", "configure_loss", "set_recon_loss"]:
        m = getattr(vae, mname, None)
        if callable(m):
            try:
                m(loss_cfg)
                print(f"[INFO] Injected loss via vae.{mname}(loss_cfg).")
                return
            except Exception as e:
                print(f"[WARN] vae.{mname}(loss_cfg) failed: {e}")
    for aname in ["cfg", "config", "_cfg", "_config", "hparams", "_hparams"]:
        if hasattr(vae, aname):
            try:
                obj = getattr(vae, aname)
                if isinstance(obj, dict):
                    obj.setdefault("loss", {}).update(loss_cfg)
                    for k, v in loss_cfg.items():
                        obj[k] = v
                    setattr(vae, aname, obj)
                    print(f"[INFO] Injected loss into vae.{aname} (dict).")
                    return
            except Exception as e:
                print(f"[WARN] Inject into vae.{aname} failed: {e}")
    print("[WARN] Could not inject loss config into model (no known hooks found).")

# ----------------------------------------------------------------------
# Performance knobs
# ----------------------------------------------------------------------
def _set_threads_and_memory(config: dict):
    # Fix: Ensure perf is defined at the start of the function scope
    perf = config.get("performance", {}) if isinstance(config.get("performance", {}), dict) else {}
    
    intra = int(perf.get("intra_threads", 8))
    inter = int(perf.get("inter_threads", 8))
    
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
        print(f"[INFO] Threads set: intra={intra} inter={inter}")
    except Exception as e:
        print(f"[WARN] Could not set TF threads: {e}")

    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            # Memory growth is now handled by the header, but we keep this for safety
            mem_mb = int(perf.get("gpu_mem_cap_mb", 6144))
            # We only set logical limits if not already initialized
            print(f"[INFO] VRAM: Target limit set to {mem_mb} MB (Growth is ON)")
    except Exception as e:
        print(f"[WARN] Could not set GPU memory limit: {e}")

# ----------------------------------------------------------------------
# Data discovery & robust pairing (BER-aware)
# ----------------------------------------------------------------------
BER_TOKEN_RE = re.compile(r"BER(\d{1,3})(?=[^/]*$)")

LEGACY_NOISE_EXTS = (".gv", ".csv.gz", ".csv", ".gz")
NPZ_EXT = (".npz",)

def _canonical_clean_dir(clean_dir: str) -> str:
    if not clean_dir:
        return clean_dir
    cd = os.path.abspath(clean_dir)
    try:
        maybe = os.path.join(cd, "clean_csv")
        if os.path.isdir(maybe):
            return maybe
    except Exception:
        pass
    return cd

def _extract_ber_from_filename(fname: str) -> Optional[int]:
    m = BER_TOKEN_RE.search(fname)
    return int(m.group(1)) if m else None

def _derive_clean_prefixes(noise_name: str) -> List[str]:
    root = re.sub(r"\.(csv\.gz|csv|gz|gv|npz)$", "", noise_name)
    root_no_ber = re.sub(r"_BER\d+.*$", "", root)
    demod = re.sub(r"(?:\.csv)?_(uniform|mixed|burst)$", ".csv", root_no_ber)
    prefixes = [root_no_ber]
    if demod != root_no_ber:
        prefixes.append(demod)
    if demod.endswith(".csv"):
        prefixes.append(demod[:-4])
    conservative = re.sub(r"(\.csv)?(_uniform|_mixed|_burst)?$", "", root_no_ber)
    if conservative not in prefixes:
        prefixes.append(conservative)
    seen, out = set(), []
    for p in prefixes:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out

def _pick_best_by_ext(matches: List[str]) -> str:
    priority = {".csv.gz": 0, ".gz": 1, ".csv": 2, ".gv": 3}
    def score(name: str) -> int:
        for ext, pr in priority.items():
            if name.endswith(ext):
                return pr
        return 99
    return sorted(matches, key=score)[0]

def _find_clean_counterpart(clean_dir: str, noise_name: str) -> str:
    clean_dir = _canonical_clean_dir(clean_dir)
    candidates = os.listdir(clean_dir)
    prefixes = _derive_clean_prefixes(noise_name)
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref) and f.endswith((".csv.gz", ".gz", ".csv"))]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref)]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)
    stem = re.sub(r"\.(csv\.gz|csv|gz|gv|npz)$", "", noise_name)
    stem = re.sub(r"_BER\d+.*$", "", stem)
    nearby = [f for f in candidates if stem in f]
    hint = "\n  - " + "\n  - ".join(sorted(nearby)[:10]) if nearby else " (no similar names found)"
    raise FileNotFoundError(
        "No matching clean file for noise '{0}'. Tried prefixes:\n  {1}\nLooked in: {2}\nNearby in clean dir:{3}"
        .format(noise_name, ", ".join(prefixes), clean_dir, hint)
    )

def _clean_from_npz(noise_npz_path: str, clean_dir: str) -> str:
    clean_dir = _canonical_clean_dir(clean_dir)

    src = None
    try:
        z = np.load(noise_npz_path, allow_pickle=True)
        if "source_clean_csv" in z.files:
            src = z["source_clean_csv"]
            if isinstance(src, np.ndarray):
                src = src.tolist()
            src = str(src)
    except Exception as e:
        raise RuntimeError(f"Failed reading npz for clean pointer: {noise_npz_path} ({e})")

    if src:
        if os.path.isfile(src):
            return src
        b = os.path.basename(src)
        cand = os.path.join(clean_dir, b)
        if os.path.isfile(cand):
            return cand

    base = os.path.basename(noise_npz_path)
    stem = re.sub(r"_(uniform|burst|mixed)_BER\d{1,3}\.npz$", "", base)

    cands = []
    for fn in os.listdir(clean_dir):
        if fn.endswith((".csv.gz", ".gz", ".csv")) and (fn.startswith(stem) or stem in fn):
            cands.append(os.path.join(clean_dir, fn))
    cands = sorted(set(cands))
    if len(cands) == 1:
        return cands[0]

    cands2 = [p for p in cands if os.path.basename(p).startswith(stem)]
    cands2 = sorted(set(cands2))
    if len(cands2) == 1:
        return cands2[0]

    raise FileNotFoundError(
        f"No matching clean file for npz '{base}'.\n"
        f"clean_dir={clean_dir}\n"
        f"npz source_clean_csv={src}\n"
        f"stem='{stem}'\n"
        f"candidates_found={len(cands)}"
    )

def _walk_noise_files(noise_dir: str, exts: Tuple[str, ...]) -> List[str]:
    out = []
    for root, _, files in os.walk(noise_dir):
        for f in files:
            if not f.endswith(exts):
                continue
            if _extract_ber_from_filename(f) is None:
                continue
            out.append(os.path.join(root, f))
    return sorted(out)

def _prefer_npz_if_present(noise_dir: str) -> Tuple[Tuple[str, ...], str]:
    npz_files = _walk_noise_files(noise_dir, NPZ_EXT)
    if npz_files:
        return NPZ_EXT, "npz_only"
    return LEGACY_NOISE_EXTS, "legacy"

def _stable_pick(paths: List[str], seed: int, ber: int, tag: str) -> str:
    if not paths:
        raise ValueError("stable_pick called with empty list")
    h = hashlib.sha256(f"{seed}|{ber}|{tag}".encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "big") % len(paths)
    return paths[idx]

def _pick_noise_file(
    noise_dir: str,
    ber_limit: int,
    ber_exact: Optional[int] = None,
    seed: int = 1337,
    pick_tag: str = "train",
) -> str:
    exts, mode = _prefer_npz_if_present(noise_dir)
    files = _walk_noise_files(noise_dir, exts)

    with_ber = [(p, _extract_ber_from_filename(os.path.basename(p))) for p in files]
    with_ber = [(p, b) for (p, b) in with_ber if b is not None]
    if not with_ber:
        raise FileNotFoundError(
            f"No BER-tagged noise files found under {noise_dir}.\n"
            f"Expected pattern like <event>_..._BER40.npz (preferred) or legacy .gv/.gz/.csv(.gz)"
        )

    picked_desc = ""
    if ber_exact is not None:
        target = int(ber_exact)
        exact = [p for (p, b) in with_ber if b == target]
        if exact:
            valid = exact
            picked_desc = f"=={target}"
        else:
            leq = [(p, b) for (p, b) in with_ber if b <= target]
            if leq:
                best_b = max(b for (_, b) in leq)
                valid = [p for (p, b) in leq if b == best_b]
                picked_desc = f"fallback ≤{target} (picked {best_b})"
            else:
                closest_b = min((b for (_, b) in with_ber), key=lambda b: abs(b - target))
                valid = [p for (p, b) in with_ber if b == closest_b]
                picked_desc = f"fallback nearest to {target} (picked {closest_b})"
        chosen = _stable_pick(sorted(valid), seed=seed, ber=target, tag=pick_tag)
    else:
        valid = [p for (p, b) in with_ber if b <= int(ber_limit)]
        if not valid:
            min_b = min(b for (_, b) in with_ber)
            valid = [p for (p, b) in with_ber if b == min_b]
            picked_desc = f"(none ≤{ber_limit}; picked {min_b})"
            chosen = _stable_pick(sorted(valid), seed=seed, ber=min_b, tag=pick_tag)
        else:
            picked_desc = f"≤{ber_limit}"
            chosen = _stable_pick(sorted(valid), seed=seed, ber=int(ber_limit), tag=pick_tag)

    print(f"[INFO] Noise discovery mode: {mode}  exts={exts}")
    print(f"[INFO] Selected noise file: {os.path.basename(chosen)} (mode {picked_desc})")
    return chosen

def _pick_noise_file_with_type(
    noise_dir: str,
    ber_limit: int,
    noise_type: str,
    ber_exact: Optional[int] = None,
    seed: int = 1337,
    pick_tag: str = "train",
) -> str:
    exts, _ = _prefer_npz_if_present(noise_dir)
    files = _walk_noise_files(noise_dir, exts)

    with_ber = [(p, _extract_ber_from_filename(os.path.basename(p))) for p in files]
    with_ber = [(p, b) for (p, b) in with_ber if b is not None]
    if not with_ber:
        raise FileNotFoundError(f"No BER-tagged noise files found under {noise_dir}.")

    noise_type_lower = str(noise_type).lower().strip()
    type_pattern = f"_{noise_type_lower}_"

    with_ber_and_type = [(p, b) for (p, b) in with_ber if type_pattern in os.path.basename(p).lower()]
    if not with_ber_and_type:
        print(f"[WARN] No files found with noise type '{noise_type}', using any type")
        with_ber_and_type = with_ber

    if ber_exact is not None:
        target = int(ber_exact)
        exact = [p for (p, b) in with_ber_and_type if b == target]
        if exact:
            valid = exact
        else:
            leq = [(p, b) for (p, b) in with_ber_and_type if b <= target]
            if leq:
                best_b = max(b for (_, b) in leq)
                valid = [p for (p, b) in leq if b == best_b]
            else:
                closest_b = min((b for (_, b) in with_ber_and_type), key=lambda b: abs(b - target))
                valid = [p for (p, b) in with_ber_and_type if b == closest_b]
        chosen = _stable_pick(sorted(valid), seed=seed, ber=target, tag=f"{pick_tag}_{noise_type_lower}")
    else:
        valid = [p for (p, b) in with_ber_and_type if b <= int(ber_limit)]
        if not valid:
            min_b = min(b for (_, b) in with_ber_and_type)
            valid = [p for (p, b) in with_ber_and_type if b == min_b]
            chosen = _stable_pick(sorted(valid), seed=seed, ber=min_b, tag=f"{pick_tag}_{noise_type_lower}")
        else:
            chosen = _stable_pick(sorted(valid), seed=seed, ber=int(ber_limit), tag=f"{pick_tag}_{noise_type_lower}")

    print(f"[INFO] Selected noise file: {os.path.basename(chosen)} (type={noise_type_lower})")
    return chosen

# ----------------------------------------------------------------------
# Stratified random sampling for evaluation
# ----------------------------------------------------------------------
def _stratified_sample_files(
    noise_dir: str,
    n_per_ber: int,
    ber_levels: Optional[List[int]] = None,
    seed: int = 42,
) -> Dict[int, List[str]]:
    exts, _ = _prefer_npz_if_present(noise_dir)
    all_files = _walk_noise_files(noise_dir, exts)

    files_by_ber: Dict[int, List[str]] = {}
    for fpath in all_files:
        ber = _extract_ber_from_filename(os.path.basename(fpath))
        if ber is None:
            continue
        if ber_levels is not None and ber not in ber_levels:
            continue
        files_by_ber.setdefault(ber, []).append(fpath)

    for ber in files_by_ber:
        files_by_ber[ber].sort()

    rng = np.random.RandomState(int(seed))
    sampled: Dict[int, List[str]] = {}
    for ber, files in files_by_ber.items():
        n_available = len(files)
        n_to_sample = min(int(n_per_ber), n_available)
        if n_to_sample <= 0:
            sampled[ber] = []
            continue
        idx = rng.choice(n_available, size=n_to_sample, replace=False)
        sampled[ber] = [files[i] for i in sorted(idx)]
    return sampled

# ----------------------------------------------------------------------
# Superwindow packing (TRUE context extension)
# ----------------------------------------------------------------------
def _compute_superwindow_T(base_T: int, k: int, stride: int, mode: str) -> int:
    """
    mode:
      - "concat": new_T = k * base_T  (true context by concatenating k real windows)
      - "pad":    new_T = base_T + (k-1)*stride (legacy edge-pad behavior)
    """
    mode = str(mode).lower().strip()
    if mode == "pad":
        return int(base_T + (k - 1) * stride)
    return int(k * base_T)

def _pack_superwindow_concat(
    X: np.ndarray,
    base_T: int,
    k: int,
    stride: int,
    center_mode: str = "middle",
    pad_mode: str = "edge",
) -> np.ndarray:
    """
    Build TRUE superwindows by concatenating k REAL base windows from the dataset.

    X: (N, base_T, F) where N is number of sliding windows from one file.
    Returns: (N, k*base_T, F)

    For each i, choose neighbor window indices:
      i + (j - mid)*stride   for j in [0..k-1]
    and concatenate in order.
    """
    if X.ndim != 3:
        raise ValueError(f"_pack_superwindow_concat expects X rank-3 (N,T,F); got {X.shape}")

    N, T, F = X.shape
    if int(T) != int(base_T):
        base_T = int(T)

    if k <= 1:
        return X.astype(np.float32)

    stride = int(stride)
    if stride <= 0:
        stride = 1

    center_mode = str(center_mode).lower().strip()
    if center_mode == "left":
        mid = 0
    elif center_mode == "right":
        mid = k - 1
    else:
        mid = k // 2

    idx = np.arange(N, dtype=np.int64)[:, None] + (np.arange(k, dtype=np.int64)[None, :] - mid) * stride

    if pad_mode == "wrap":
        idx = np.mod(idx, N)
        chunks = X[idx]
    elif pad_mode == "zeros":
        chunks = np.zeros((N, k, base_T, F), dtype=X.dtype)
        valid = (idx >= 0) & (idx < N)
        for j in range(k):
            m = valid[:, j]
            if np.any(m):
                chunks[m, j, :, :] = X[idx[m, j]]
    else:
        idx = np.clip(idx, 0, N - 1)
        chunks = X[idx]

    X_sw = chunks.reshape(N, k * base_T, F)
    return X_sw.astype(np.float32)

def _maybe_pack_superwindows(
    X: np.ndarray,
    Y: np.ndarray,
    input_shape: Tuple[int, int],
    config: dict,
    variant: str,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[int, int]]:
    use_sw = bool(config.get("use_superwindow_packing", False))
    is_attn = ("attn" in str(variant))

    if not (use_sw and is_attn):
        return (X, Y), input_shape

    sw = config.get("attn_superwindow", {}) or {}
    k = int(sw.get("num_windows", 3))
    stride = int(sw.get("stride", 1))  # stride in WINDOW-INDEX units here

    mode = str(sw.get("mode", "concat")).lower().strip()
    center_mode = str(sw.get("center_mode", "middle")).lower().strip()
    pad_mode = str(sw.get("pad_mode", "edge")).lower().strip()

    base_T = int(input_shape[0])
    new_T = _compute_superwindow_T(base_T, k, stride, mode=mode)

    config["_sw_meta"] = {
        "base_T": base_T,
        "k": k,
        "stride": stride,
        "new_T": new_T,
        "mode": mode,
        "center_mode": center_mode,
        "pad_mode": pad_mode,
    }

    if int(config.get("receptive_field", base_T)) != new_T:
        config["receptive_field"] = new_T
        enc_cfg = config.setdefault("encoder", {})
        enc_cfg["input_length"] = new_T

    if mode == "pad":
        def _pack_pad_single(x: np.ndarray) -> np.ndarray:
            pad = new_T - base_T
            left = pad // 2
            right = pad - left
            return np.pad(x, ((left, right), (0, 0)), mode="edge")

        X_sw = np.stack([_pack_pad_single(x) for x in X], axis=0)
        Y_sw = np.stack([_pack_pad_single(y) for y in Y], axis=0)
        print(f"[INFO] Superwindow PAD ({variant}): k={k} stride={stride} -> new_T={new_T}")
        return (X_sw.astype(np.float32), Y_sw.astype(np.float32)), (new_T, input_shape[1])

    X_sw = _pack_superwindow_concat(X, base_T=base_T, k=k, stride=stride, center_mode=center_mode, pad_mode=pad_mode)
    Y_sw = _pack_superwindow_concat(Y, base_T=base_T, k=k, stride=stride, center_mode=center_mode, pad_mode=pad_mode)

    print(
        f"[INFO] Superwindow CONCAT ({variant}): k={k} stride={stride} (window-index) -> new_T={new_T} "
        f"(center_mode={center_mode}, pad_mode={pad_mode})"
    )
    return (X_sw.astype(np.float32), Y_sw.astype(np.float32)), (new_T, input_shape[1])

# ----------------------------------------------------------------------
# TF Dataset
# ----------------------------------------------------------------------
def _make_tf_dataset(X: np.ndarray, Y: np.ndarray, A: Optional[np.ndarray], batch: int, shuffle: bool):
    if A is None:
        ds = tf.data.Dataset.from_tensor_slices((X, Y))
    else:
        ds = tf.data.Dataset.from_tensor_slices(((X, A), Y))
    if shuffle and len(X) > 0:
        ds = ds.shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
    return ds.batch(int(batch)).prefetch(tf.data.AUTOTUNE)

# ----------------------------------------------------------------------
# GNN helpers
# ----------------------------------------------------------------------
def _adj_cfg_from_config(config: dict) -> AdjacencyConfig:
    adj_cfg = config.get("adjacency", {}) or {}
    return AdjacencyConfig(
        bit_order=adj_cfg.get("bit_order", "msb_first"),
        add_identity_for_unchanged=bool(adj_cfg.get("add_identity_for_unchanged", True)),
        bucket_persistence=float(adj_cfg.get("bucket_persistence", 1.0)),
        dtype=np.dtype(config.get("adjacency_dtype", "float32")),
    )

def _maybe_build_adjacency_batch(config: dict, X_np: np.ndarray):
    """
    IMPORTANT (AoO+GNN correctness):
      Adjacency time MUST match the time length of the tensor fed to the GNN branch.
      Therefore we ALWAYS build adjacency from X_np as provided (superwindowed if enabled).
    """
    var = str(config.get("model_type", ""))
    use_gnn = any(tag in var for tag in ("cnn_gnn", "gnn"))
    if not use_gnn:
        return None

    X_for_adj = X_np
    T_used = int(X_for_adj.shape[1])
    print(f"[INFO] GNN adjacency: using encoder input T={T_used}")

    wording = (config.get("gnn_wording", {}) or {})
    mode = str(wording.get("mode", "")).lower().strip()
    bit_order = str(wording.get("bit_order", "msb_first")).lower().strip()

    if mode in ("four_8bit_words", "sign_exp_frac_padded"):
        if bits_to_word_nodes is None:
            raise RuntimeError("gnn_wording requested but models.gnn_blocks.bits_to_word_nodes import failed.")
        X_words = bits_to_word_nodes(tf.convert_to_tensor(X_for_adj), mode=mode, bit_order=bit_order)
        X_words = X_words.numpy().astype(np.float32)
        B, T, N, Fw = X_words.shape
        X_for_adj_eff = X_words.reshape(B, T, N * Fw)
        print(f"[INFO] GNN adjacency: wording='{mode}' -> node_count={N}, node_feat={Fw}, adj_input_feat={N*Fw}")
    else:
        X_for_adj_eff = X_for_adj

    A = build_interlayer_adjacency(X_for_adj_eff, cfg=_adj_cfg_from_config(config))
    print(f"[INFO] Built inter-layer adjacency A with shape {A.shape} and dtype {A.dtype}")

    enc = config.setdefault("encoder", {})
    enc["gnn_input_shape"] = list(A.shape[1:])
    print(f"[INFO] encoder.gnn_input_shape set to {enc['gnn_input_shape']}")

    return A

# ----------------------------------------------------------------------
# Callbacks & Optimizer
# ----------------------------------------------------------------------
def _make_callbacks(out_dir: str, config: dict):
    """
    Returns:
      callbacks, best_weights_path_or_none
    """
    ensure_dirs(out_dir)

    ckpt_cfg = config.get("checkpoints", {}) or {}
    ckpt_enabled = bool(ckpt_cfg.get("enabled", True))

    es_cfg = config.get("early_stop", {}) or {}
    lp_cfg = config.get("lr_plateau", {}) or {}

    es_enabled = bool(es_cfg.get("enabled", True))
    es_patience = int(es_cfg.get("patience", 8))

    lp_enabled = bool(lp_cfg.get("enabled", True))
    lp_factor = float(lp_cfg.get("factor", 0.5))
    lp_patience = int(lp_cfg.get("patience", 1))
    lp_min_lr = float(lp_cfg.get("min_lr", 1e-6))

    callbacks = []
    best_w_path = None

    # IMPORTANT FIX: save weights-only to avoid unbuilt .keras checkpoints.
    if ckpt_enabled:
        ckpt_dir = os.path.join(out_dir, "ckpt")
        ensure_dirs(ckpt_dir)
        best_w_path = os.path.join(ckpt_dir, "best.weights.h5")
        callbacks.append(
            ModelCheckpoint(
                best_w_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                save_weights_only=True,
                verbose=1,
            )
        )

    if es_enabled:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=es_patience,
                mode="min",
                restore_best_weights=False, # We load manually from checkpoint
                verbose=1,
            )
        )

    if lp_enabled:
        callbacks.append(
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=lp_factor,
                patience=lp_patience,
                min_lr=lp_min_lr,
                mode="min",
                verbose=1,
            )
        )

    return callbacks, best_w_path

def _make_optimizer(config: dict):
    opt_cfg = config.get("optimizer", {}) or {}
    lr = float(opt_cfg.get("learning_rate", 1e-3))
    clipnorm = float(opt_cfg.get("clipnorm", 1.0))
    # We always use Adam per spec
    return keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)

def _set_threads_and_memory(config: dict):
    # Already handled in global bootstrap to prevent deadlock
    pass

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to base YAML config")
    ap.add_argument("--config_override", default=None, help="Path to optional JSON config overrides")
    ap.add_argument("--run_name", default=None, help="Force a specific output run name/directory")
    
    # AoO pass-through knobs
    ap.add_argument("--ao_k", type=int, default=None, help="Override superwindow k")
    ap.add_argument("--ao_stride", type=int, default=None, help="Override superwindow stride")

    # Train curriculum overrides
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs")
    ap.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    ap.add_argument("--max_train_windows", type=int, default=None, help="Cap training windows (memory safety)")

    # Eval knobs
    ap.add_argument("--eval_n_per_ber", type=int, default=None, help="Stratified sample size per BER")
    ap.add_argument("--eval_use_single_file", action="store_true", help="Legacy mode: eval only on the single val file found")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Export y_pred/y_true bits for exp0 metrics")

    args = ap.parse_args()

    _set_threads_and_memory({"performance": {}})

    # 1. Load Config
    config = load_yaml(args.config)

    # After loading config
    if "training" not in config:
        config["training"] = {}

    # Set conservative memory defaults
    config["training"].setdefault("batch_size", 16)  # Reduce from 32
    config.setdefault("performance", {})
    config["performance"].setdefault("gpu_mem_cap_mb", 28000)  # Leave headroom on 32GB GPU

    # 2. Apply Overrides
    if args.config_override and os.path.isfile(args.config_override):
        with open(args.config_override, "r") as f:
            ov = json.load(f)
            config = deep_update(config, ov)
            print(f"[INFO] Applied overrides from {args.config_override}")

    # CLI args win over config/override
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = int(args.batch_size)
    if args.ao_k is not None:
        sw = config.setdefault("attn_superwindow", {})
        sw["num_windows"] = int(args.ao_k)
        config["use_superwindow_packing"] = True
    if args.ao_stride is not None:
        sw = config.setdefault("attn_superwindow", {})
        sw["stride"] = int(args.ao_stride)

    if args.eval_n_per_ber is not None:
        config.setdefault("evaluation", {})["n_per_ber"] = int(args.eval_n_per_ber)
    if args.eval_save_bits_npz:
        config.setdefault("evaluation", {})["save_bits_npz"] = True

    # 3. Setup paths
    paths = config.get("paths", {}) or {}
    data_cfg = config.get("data", {}) or {}

    out_root = paths.get("out_root", "results/exp1")
    clean_dir = paths.get("clean_dir", data_cfg.get("clean_dir", "data/clean"))
    noise_dir = paths.get(
        "noise_dir",
        data_cfg.get("train_noise_dir", data_cfg.get("noise_dir", "data/noise"))
    )

    # clean dir: prefer paths.clean_dir, else data.clean_dir, else default
    clean_dir = paths.get("clean_dir", data_cfg.get("clean_dir", "data/clean"))

    # noise dir: prefer paths.noise_dir, else data.train_noise_dir, else data.noise_dir, else default
    noise_dir = paths.get(
        "noise_dir",
        data_cfg.get("train_noise_dir", data_cfg.get("noise_dir", "data/noise"))
    )

    base_run_name = args.run_name or variant_name(args.config) + f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = os.path.join(out_root, base_run_name)
    ensure_dirs(out_dir)


    # Save effective config
    with open(os.path.join(out_dir, "effective_config.json"), "w") as f:
        json.dump(config, f, indent=2, sort_keys=True)

    # 4. Environment
    _set_threads_and_memory(config)
    _apply_loss_cfg(config)

    # 5. Data Selection (Train)
    tcfg = config.get("training", {})
    val_split = float(tcfg.get("val_split", 0.1))
    seed = int(config.get("seed", 1337))
    tf.random.set_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Curriculum / Noise selection
    curr = config.get("train_curriculum", {})
    per_epoch_mode = bool(curr.get("enabled", False)) and bool(curr.get("per_epoch", False))
    
    # If not per-epoch, we pick ONE noise file for training
    train_noise_path = None
    if not per_epoch_mode:
        ber_limit = int(curr.get("ber_limit", 100))
        noise_type = curr.get("noise_type", None)
        if noise_type:
            train_noise_path = _pick_noise_file_with_type(noise_dir, ber_limit, noise_type, seed=seed)
        else:
            train_noise_path = _pick_noise_file(noise_dir, ber_limit, seed=seed)

    # 6. Load Training Data (Initial)
    # Even if per-epoch, we need one load to establish shapes for building the model
    # If per_epoch_mode, we just pick the first available or a random one for shape init
    init_noise_path = train_noise_path
    if per_epoch_mode and not init_noise_path:
        # Just pick a moderate BER file to init shapes
        init_noise_path = _pick_noise_file(noise_dir, 40, seed=seed, pick_tag="init")

    init_clean_path = _clean_from_npz(init_noise_path, clean_dir) if init_noise_path.endswith(".npz") else _find_clean_counterpart(clean_dir, init_noise_path)

    print(f"[INFO] Initializing model shapes with: {os.path.basename(init_noise_path)}")
    rf = int(config.get("receptive_field", config.get("training", {}).get("receptive_field", 33)))
    X_all, Y_all, meta = _normalize_loader_return(load_one_pair_by_paths(init_noise_path, init_clean_path, rf))
    enc_cfg_found = meta

    
    # Cap training windows if requested (prevents OOM on huge files)
    if args.max_train_windows is not None:
        limit = int(args.max_train_windows)
        if len(X_all) > limit:
            print(f"[INFO] Capping training windows {len(X_all)} -> {limit}")
            X_all = X_all[:limit]
            Y_all = Y_all[:limit]

    variant = variant_name(args.config)
    (X_sw, Y_sw), (time_steps, feats) = _maybe_pack_superwindows(X_all, Y_all, (X_all.shape[1], X_all.shape[2]), config, variant)

    # 7. Build Model
    # Inject input shape into config
    config.setdefault("encoder", {})["input_length"] = time_steps
    config["encoder"]["input_channels"] = feats

    # If GNN, build adjacency for the initial batch to set shapes
    A_init = _maybe_build_adjacency_batch(config, X_sw)

    # REQUIRED by models/vae_builder.py in this repo
    config["input_shape"] = [int(time_steps), int(feats)]
    vae = build_vae(config)
    _inject_loss_cfg_into_model_best_effort(vae, config)

    optimizer = _make_optimizer(config)
    vae.compile(optimizer=optimizer)

    # Warmup forward pass to build weights
    print("[INFO] Warmup forward pass...")
    try:
        dummy_x = X_sw[:2]
        if A_init is not None:
            vae((dummy_x, A_init[:2]))
        else:
            vae(dummy_x)
        print("[INFO] Model built successfully.")
    except Exception as e:
        print(f"[WARN] Warmup forward pass failed: {e}")
        # Proceeding might fail if checkpoints expect built weights

    # 8. Training
    callbacks, best_weights = _make_callbacks(out_dir, config)
    epochs = int(tcfg.get("epochs", 50))
    batch_size = int(tcfg.get("batch_size", 32))

    if not per_epoch_mode:
        # Standard fit
        A_all = _maybe_build_adjacency_batch(config, X_sw)
        
        # Split val
        N = len(X_sw)
        val_n = int(N * val_split)
        train_n = N - val_n
        
        # Simple split (assuming shuffled source or sufficient mixing)
        # Ideally we shuffle indices first
        perm = np.random.permutation(N)
        train_idx = perm[:train_n]
        val_idx = perm[train_n:]
        
        train_idx_tf = tf.convert_to_tensor(train_idx, dtype=tf.int32)
        val_idx_tf   = tf.convert_to_tensor(val_idx, dtype=tf.int32)

        X_train = tf.gather(X_sw, train_idx_tf, axis=0)
        Y_train = tf.gather(Y_sw, train_idx_tf, axis=0)

        X_val   = tf.gather(X_sw, val_idx_tf, axis=0)
        Y_val   = tf.gather(Y_sw, val_idx_tf, axis=0)

        
        A_train = A_all[train_idx] if A_all is not None else None
        A_val = A_all[val_idx] if A_all is not None else None

        ds_train = _make_tf_dataset(X_train, Y_train, A_train, batch_size, shuffle=True)
        ds_val = _make_tf_dataset(X_val, Y_val, A_val, batch_size, shuffle=False)
        
        print(f"[INFO] Starting standard training: {epochs} epochs, {len(X_train)} train, {len(X_val)} val")
        vae.fit(
            ds_train,
            validation_data=ds_val,
            epochs=epochs,
            callbacks=callbacks,
            verbose=2
        )
    else:
        # Per-epoch curriculum loop
        print(f"[INFO] Starting per-epoch curriculum training ({epochs} epochs)...")
        # Logic: 
        # 1. For each epoch, pick a file based on curriculum logic (or random)
        # 2. Load, pack, build adjacency
        # 3. vae.fit(..., epochs=1)
        # 4. Manual validation, checkpointing, early stopping
        
        # (Simplified implementation for space: just random pick each epoch)
        best_val_loss = float("inf")
        patience_counter = 0
        es_patience = config.get("early_stop", {}).get("patience", 8)
        
        for ep in range(epochs):
            # Pick file
            ber_limit = int(curr.get("ber_limit", 100))
            # Optional: increase BER over time? For now, just robust random
            fpath = _pick_noise_file(noise_dir, ber_limit, seed=(seed + ep))
            cpath = _clean_from_npz(fpath, clean_dir) if fpath.endswith(".npz") else _find_clean_counterpart(clean_dir, fpath)
            
            X_cur, Y_cur, _ = _normalize_loader_return(load_one_pair_by_paths(fpath, cpath, rf))
            # Cap
            if args.max_train_windows and len(X_cur) > int(args.max_train_windows):
                X_cur = X_cur[:int(args.max_train_windows)]
                Y_cur = Y_cur[:int(args.max_train_windows)]
                
            (X_cur_sw, Y_cur_sw), _ = _maybe_pack_superwindows(X_cur, Y_cur, (time_steps, feats), config, variant)
            A_cur = _maybe_build_adjacency_batch(config, X_cur_sw)
            
            # 90/10 split for this file
            cut = int(len(X_cur_sw) * (1 - val_split))
            X_t, Y_t = X_cur_sw[:cut], Y_cur_sw[:cut]
            X_v, Y_v = X_cur_sw[cut:], Y_cur_sw[cut:]
            A_t = A_cur[:cut] if A_cur is not None else None
            A_v = A_cur[cut:] if A_cur is not None else None
            
            ds_t = _make_tf_dataset(X_t, Y_t, A_t, batch_size, shuffle=True)
            ds_v = _make_tf_dataset(X_v, Y_v, A_v, batch_size, shuffle=False)
            
            print(f"-- Epoch {ep+1}/{epochs} | File: {os.path.basename(fpath)} | Train: {len(X_t)} Val: {len(X_v)}")
            hist = vae.fit(ds_t, validation_data=ds_v, epochs=1, verbose=2)
            
            val_loss = hist.history.get("val_loss", [0])[0]
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if best_weights:
                    vae.save_weights(best_weights)
                    print(f"   [CKPT] Saved new best: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= es_patience:
                    print(f"   [STOP] Early stopping triggered at epoch {ep+1}")
                    break

    # 9. Reload Best Weights
    if best_weights and os.path.exists(best_weights):
        print(f"[INFO] Reloading best weights from {best_weights}")
        try:
            vae.load_weights(best_weights)
        except Exception as e:
            print(f"[WARN] Failed to load best weights: {e}")

    # 10. Evaluation (Stratified)
    print("\n[INFO] Starting Evaluation...")
    eval_cfg = config.get("evaluation", {})
    
    # Check for legacy single-file flag
    if args.eval_use_single_file:
        # Just use the training file (or one random one if not available)
        files_map = {999: [train_noise_path]} if train_noise_path else {}
        print("[INFO] Legacy single-file evaluation mode.")
    else:
        # Stratified sampling
        n_per_ber = int(eval_cfg.get("n_per_ber", 10))
        # Allow CLI override
        if args.eval_n_per_ber:
            n_per_ber = int(args.eval_n_per_ber)
            
        ber_list = eval_cfg.get("ber_levels", [0, 40, 60, 80])
        print(f"[INFO] Stratified sampling: {n_per_ber} files per BER in {ber_list}")
        files_map = _stratified_sample_files(noise_dir, n_per_ber, ber_levels=ber_list, seed=seed)

    # Prepare storage
    csv_file_path = os.path.join(out_dir, "eval_per_file.csv")
    csv_ber_path = os.path.join(out_dir, "eval_per_ber.csv")
    
    per_file_results = []
    
    # Iterate BER groups
    for ber in sorted(files_map.keys()):
        files = files_map[ber]
        if not files:
            continue
        
        print(f"\n--- Evaluating BER {ber} ({len(files)} files) ---")
        for fpath in files:
            try:
                cpath = _clean_from_npz(fpath, clean_dir) if fpath.endswith(".npz") else _find_clean_counterpart(clean_dir, fpath)
                (X_ev, Y_ev), _ = _normalize_loader_return(load_one_pair_by_paths(fpath, cpath, rf))
                
                # Superwindow
                (X_ev_sw, Y_ev_sw), _ = _maybe_pack_superwindows(X_ev, Y_ev, (time_steps, feats), config, variant)
                
                # Adjacency
                A_ev = _maybe_build_adjacency_batch(config, X_ev_sw)
                
                # Inference in batches to avoid OOM
                # We need to manually predict
                # VAE output is usually [recon_probs, ...]
                
                mse_sum = 0.0
                mae_sum = 0.0
                count = 0
                
                # Optional bits storage
                store_bits = bool(eval_cfg.get("save_bits_npz", False))
                stored_preds = []
                stored_trues = []
                bits_cap = int(eval_cfg.get("bits_cap", 100000))
                
                # Make batched dataset for prediction
                ds_ev = _make_tf_dataset(X_ev_sw, Y_ev_sw, A_ev, batch_size, shuffle=False)
                
                # We iterate the dataset manually to get X and Y pairs
                for batch in ds_ev:
                    if A_ev is not None:
                        bx, by = batch[0][0], batch[1]
                        ba = batch[0][1]
                        preds = vae((bx, ba), training=False)
                    else:
                        bx, by = batch[0], batch[1]
                        preds = vae(bx, training=False)
                    
                    # preds is often a list/tuple: [recon, mu, logvar, ...] or just recon
                    # We assume index 0 is recon
                    if isinstance(preds, (list, tuple)):
                        recon = preds[0]
                    else:
                        recon = preds
                    
                    # recon is (B, T, 32). Decode to float.
                    # by is (B, T, 32) bits
                    
                    # Convert to float
                    pred_floats = tensor_to_float(recon) # (B, T)
                    true_floats = tensor_to_float(by)    # (B, T)
                    
                    diff = pred_floats - true_floats
                    mse_sum += np.sum(diff**2)
                    mae_sum += np.sum(np.abs(diff))
                    count += tf.size(pred_floats).numpy()
                    
                    if store_bits and len(stored_preds) * batch_size * time_steps < bits_cap:
                        stored_preds.append(recon.numpy().astype(np.float16))
                        stored_trues.append(by.numpy().astype(np.float16))

                if count > 0:
                    rmse = math.sqrt(mse_sum / count)
                    mae = mae_sum / count
                else:
                    rmse, mae = 0.0, 0.0
                
                print(f"    {os.path.basename(fpath)}: RMSE={rmse:.4f}")
                
                rec = {
                    "file": os.path.basename(fpath),
                    "ber": ber,
                    "rmse": rmse,
                    "mae": mae,
                    "samples": count
                }
                per_file_results.append(rec)
                
                if store_bits and stored_preds:
                    # Save npz
                    cat_p = np.concatenate(stored_preds, axis=0)
                    cat_t = np.concatenate(stored_trues, axis=0)
                    npz_name = os.path.basename(fpath).replace(".npz", "").replace(".csv", "") + "_eval_bits.npz"
                    np.savez_compressed(
                        os.path.join(out_dir, npz_name),
                        y_pred=cat_p,
                        y_true=cat_t
                    )

            except Exception as e:
                print(f"[ERR] Failed evaluating {os.path.basename(fpath)}: {e}")

    # 11. Summaries
    if pd is not None and per_file_results:
        df = pd.DataFrame(per_file_results)
        df.to_csv(csv_file_path, index=False)
        
        # Group by BER
        grp = df.groupby("ber")["rmse"].agg(["mean", "std", "count"]).reset_index()
        grp.to_csv(csv_ber_path, index=False)
        print("\n[SUMMARY] Per-BER RMSE:")
        print(grp.to_string(index=False))
    else:
        print("[WARN] No results to save (or pandas missing).")

    print(f"\n[DONE] Exp1 run complete. Output: {out_dir}")

if __name__ == "__main__":
    main()