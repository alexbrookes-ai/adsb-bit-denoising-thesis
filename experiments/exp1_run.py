#!/usr/bin/env python3
"""
experiments/exp1_run.py
----------------------------------------------------------------------
Experiment 1 training/eval runner (DROP-IN, updated 2026-01-08)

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
----------------------------------------------------------------------

Notes:
- If train_curriculum.enabled AND train_curriculum.per_epoch are both true,
  training runs in a custom per-epoch loop (dataset may change each epoch).
  In that mode, we implement best-checkpoint + early-stop + lr-plateau manually.
"""

import os, sys, re, glob, json, time, random, argparse, subprocess, math, hashlib
from datetime import datetime
from typing import Tuple, Optional, Dict, Any, List

import numpy as np
import pandas as pd

import tensorflow as tf
import keras
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ----------------------------------------------------------------------
# Ensure repo root is on sys.path BEFORE importing repo modules
# ----------------------------------------------------------------------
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
    loss = config.get("loss", {})
    if not isinstance(loss, dict) or not loss:
        return
    keys = [
        "recon_type",
        "soft_value_lambda",
        "huber_delta",
        "soft_value_normalize",
        "soft_value_scale",
        "soft_value_clip_err_abs",  # legacy key name used by some losses
        "soft_value_clip_abs",
        "soft_value_warmup_steps",
        "soft_value_apply_to",
        "soft_value_scope",
        "validexp_lambda",
        "validexp_scope",
        "ieee_weighted_scope",
        "ieee_field_weights",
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
    perf = config.get("performance", {}) or {}
    intra = int(perf.get("intra_threads", 8))
    inter = int(perf.get("inter_threads", 8))
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
        print(f"[INFO] Threads set: intra={intra} inter={inter}")
    except Exception as e:
        print(f"[WARN] Could not set TF threads: {e}")

    mem_mb = int(perf.get("gpu_mem_cap_mb", 6144))
    print(f"[INFO] VRAM cap = {mem_mb} MB")
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            tf.config.set_logical_device_configuration(
                gpus[0],
                [tf.config.LogicalDeviceConfiguration(memory_limit=mem_mb)],
            )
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
# Superwindow packing
# ----------------------------------------------------------------------
def _compute_superwindow_T(base_T: int, k: int, stride: int) -> int:
    return int(base_T + (k - 1) * stride)

def _pack_superwindow_single(x: np.ndarray, base_T: int, k: int, stride: int) -> np.ndarray:
    new_T = _compute_superwindow_T(base_T, k, stride)
    pad = new_T - base_T
    left = pad // 2
    right = pad - left
    return np.pad(x, ((left, right), (0, 0)), mode="edge")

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
    stride = int(sw.get("stride", config.get("receptive_field", input_shape[0])))

    base_T = int(input_shape[0])
    new_T = _compute_superwindow_T(base_T, k, stride)

    config["_sw_meta"] = {"base_T": base_T, "k": k, "stride": stride, "new_T": new_T}

    if int(config.get("receptive_field", base_T)) != new_T:
        config["receptive_field"] = new_T
        enc_cfg = config.setdefault("encoder", {})
        enc_cfg["input_length"] = new_T

    X_sw = np.stack([_pack_superwindow_single(x, base_T, k, stride) for x in X], axis=0)
    Y_sw = np.stack([_pack_superwindow_single(y, base_T, k, stride) for y in Y], axis=0)

    print(f"[INFO] Superwindow ON ({variant}): k={k} stride={stride} -> new_T={new_T}")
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

    if ckpt_enabled:
        ckpt_dir = os.path.join(out_dir, "ckpt")
        ensure_dirs(ckpt_dir)
        ckpt_path = os.path.join(ckpt_dir, "best.keras")
        callbacks.append(
            ModelCheckpoint(
                ckpt_path,
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                save_weights_only=False,
                verbose=1,
            )
        )

    if es_enabled:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                mode="min",
                patience=es_patience,
                restore_best_weights=True,
                verbose=1,
            )
        )

    if lp_enabled:
        callbacks.append(
            ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                factor=lp_factor,
                patience=lp_patience,
                verbose=1,
                min_lr=lp_min_lr,
            )
        )

    print(
        "[INFO] Callbacks: "
        f"checkpoint={'on' if ckpt_enabled else 'off'}, "
        f"early_stop={'on' if es_enabled else 'off'}(patience={es_patience}), "
        f"lr_plateau={'on' if lp_enabled else 'off'}(factor={lp_factor}, patience={lp_patience}, min_lr={lp_min_lr})"
    )

    return callbacks

def _make_optimizer(config: dict):
    opt_cfg = config.get("optimizer", {}) or {}
    name = str(opt_cfg.get("name", "adam")).lower()
    lr = float(opt_cfg.get("lr", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))
    clipnorm = opt_cfg.get("clipnorm")
    clipvalue = opt_cfg.get("clipvalue")

    mapping = {
        "adam": keras.optimizers.Adam,
        "adamw": keras.optimizers.AdamW,
        "sgd": keras.optimizers.SGD,
        "rmsprop": keras.optimizers.RMSprop,
        "adagrad": keras.optimizers.Adagrad,
        "adadelta": keras.optimizers.Adadelta,
        "adamax": keras.optimizers.Adamax,
        "nadam": keras.optimizers.Nadam,
    }
    cls = mapping.get(name, keras.optimizers.Adam)
    kwargs = {"learning_rate": lr}
    if weight_decay and getattr(cls, "__name__", "") == "AdamW":
        kwargs["weight_decay"] = weight_decay
    if clipnorm is not None:
        kwargs["clipnorm"] = float(clipnorm)
    if clipvalue is not None:
        kwargs["clipvalue"] = float(clipvalue)
    return cls(**kwargs)

# ----------------------------------------------------------------------
# Encoder feeding & latent normalization (eval)
# ----------------------------------------------------------------------
def _input_names(model) -> List[str]:
    try:
        return [t.name.split(":")[0] for t in model.inputs]
    except Exception:
        return []

def _make_encoder_feed(encoder, Xb: np.ndarray, Ab: Optional[np.ndarray]):
    names = _input_names(encoder)
    if not names:
        return (Xb if Ab is None else [Xb, Ab])
    if Ab is None:
        return {names[0]: Xb} if len(names) >= 1 else Xb
    else:
        if len(names) >= 2:
            return {names[0]: Xb, names[1]: Ab}
        return [Xb, Ab]

def _normalize_latent(z: tf.Tensor, centers: List[int]) -> tf.Tensor:
    z = tf.convert_to_tensor(z)
    if len(z.shape) == 3:
        t = centers[0] if centers else int(z.shape[1]) // 2
        z = z[:, t, :]
    return z

# ----------------------------------------------------------------------
# TRUE bitfield loader (noise→X, clean→Y bits)
# ----------------------------------------------------------------------
def _to_numpy(x, dtype=np.float32):
    if isinstance(x, tf.Tensor):
        x = x.numpy()
    return np.asarray(x, dtype=dtype)

def _cap_windows(X: np.ndarray, Y: np.ndarray, cap: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    if cap is None:
        return X, Y
    cap = int(cap)
    if X.shape[0] > cap:
        print(f"[INFO] Window cap applied: {cap} (from {X.shape[0]})")
        return X[:cap], Y[:cap]
    return X, Y

def load_one_pair(
    clean_dir: str,
    noise_dir: str,
    ber_limit: int,
    rf: int,
    ber_exact: Optional[int] = None,
    seed: int = 1337,
    pick_tag: str = "train",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    clean_dir = _canonical_clean_dir(clean_dir)

    noise_path = _pick_noise_file(noise_dir, ber_limit, ber_exact=ber_exact, seed=seed, pick_tag=pick_tag)

    if noise_path.endswith(".npz"):
        clean_path = _clean_from_npz(noise_path, clean_dir)
    else:
        clean_path = _find_clean_counterpart(clean_dir, os.path.basename(noise_path))

    print(f"[INFO] Paired clean file: {os.path.basename(clean_path)}")

    X_tf, Y_tf, _ = load_one_pair_by_paths(noise_path, clean_path, rf)
    X = _to_numpy(X_tf, dtype=np.float32)
    Y = _to_numpy(Y_tf, dtype=np.float32)

    return X, Y, {"noise_path": noise_path, "clean_path": clean_path}

def load_pair_paths(noise_path: str, clean_path: str, rf: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    if not os.path.isfile(noise_path):
        raise FileNotFoundError(f"noise_path not found: {noise_path}")
    if not os.path.isfile(clean_path):
        raise FileNotFoundError(f"clean_path not found: {clean_path}")

    X_tf, Y_tf, _ = load_one_pair_by_paths(noise_path, clean_path, rf)
    X = _to_numpy(X_tf, dtype=np.float32)
    Y = _to_numpy(Y_tf, dtype=np.float32)

    return X, Y, {"noise_path": noise_path, "clean_path": clean_path}

# ----------------------------------------------------------------------
# Curriculum warmup (fixed warmup stages)
# ----------------------------------------------------------------------
def _maybe_curriculum_warmup(vae, config: dict, var_label: str):
    cur = config.get("train_curriculum", {})

    if isinstance(cur, bool):
        cur = {"enabled": bool(cur)}
        config["train_curriculum"] = cur
    if not isinstance(cur, dict):
        cur = {}
        config["train_curriculum"] = cur

    enabled = bool(cur.get("enabled", False))
    per_epoch = bool(cur.get("per_epoch", False))

    if not enabled:
        print("[INFO] Per-epoch curriculum enabled; skipping fixed warmup." if per_epoch else "[INFO] Curriculum warmup disabled.")
        return

    print("[INFO] Curriculum warmup enabled.")
    clean_dir = _canonical_clean_dir(config["data"]["clean_dir"])
    train_noise_dir = config["data"].get("train_noise_dir", config["data"]["noise_dir"])
    rf0 = int(config.get("_rf0", config["receptive_field"]))
    bs = int(config.get("batch_size", 32))

    stages = cur.get("bers", [10, 20, 30])
    cap = int(cur.get("window_cap", 256))

    for ber in stages:
        Xc, Yc, _ = load_one_pair(
            clean_dir, train_noise_dir, int(config["ber_limit"]), rf0,
            ber_exact=int(ber), seed=int(config.get("seed", 1337)),
            pick_tag=f"cur_fixed_{ber}"
        )
        Xc, Yc = _cap_windows(Xc, Yc, cap)
        (Xc, Yc), _ = _maybe_pack_superwindows(Xc, Yc, input_shape=(rf0, 32), config=config, variant=var_label)
        print(f"[INFO] Curriculum stage BER {ber}: window cap {cap}")
        A = _maybe_build_adjacency_batch(config, Xc)
        ds = _make_tf_dataset(Xc, Yc, A, batch=bs, shuffle=True)
        vae.fit(ds, epochs=1, verbose=0)
        print(f"[INFO] Curriculum stage BER {ber}: completed 1 epoch.")

# ----------------------------------------------------------------------
# Eval helpers
# ----------------------------------------------------------------------
def _compute_centers_for_eval(X: np.ndarray, config: dict) -> List[int]:
    meta = config.get("_sw_meta")
    if meta and config.get("use_superwindow_packing", False):
        base_T = int(meta["base_T"])
        k = int(meta["k"])
        stride = int(meta["stride"])
        new_T = int(meta["new_T"])
        centers = [j * stride + (base_T // 2) for j in range(k)]
        centers = [c for c in centers if 0 <= c < new_T] or [new_T // 2]
    else:
        centers = [X.shape[1] // 2]
    return centers

def _rmse_over_arrays(vae, config: dict, var_label: str, X: np.ndarray, Y: np.ndarray, A: Optional[np.ndarray]) -> float:
    X, Y = _cap_windows(X, Y, int(config.get("eval_cap_single_run", 1024)))

    rf0 = int(config.get("_rf0", config.get("receptive_field", X.shape[1])))
    (X, Y), _ = _maybe_pack_superwindows(X, Y, input_shape=(rf0, 32), config=config, variant=var_label)

    use_gnn = any(tag in str(var_label) for tag in ("cnn_gnn", "gnn"))
    A_eff = _maybe_build_adjacency_batch(config, X) if (use_gnn and A is None) else A

    centers = _compute_centers_for_eval(X, config)

    bs = int(config.get("eval_batch_size", 128))
    print(f"[INFO] Eval: streaming in batches of {bs} (use_gnn={use_gnn}, centers={'single' if len(centers)==1 else centers})")

    sse_acc = 0.0
    n_acc = 0

    encoder = vae.encoder
    decoder = vae.decoder

    for i in range(0, X.shape[0], bs):
        j = min(X.shape[0], i + bs)
        xb = X[i:j]
        yb = Y[i:j]
        Ab = A_eff[i:j] if A_eff is not None else None

        enc_feed = _make_encoder_feed(encoder, xb, Ab)
        enc_out = encoder(enc_feed, training=False)

        if isinstance(enc_out, dict) and "z" in enc_out:
            z = enc_out["z"]
        elif isinstance(enc_out, (list, tuple)):
            z = enc_out[-1]
        else:
            z = enc_out

        z = _normalize_latent(z, centers)
        y_hat = decoder(z, training=False)

        y_hat_t = tf.convert_to_tensor(y_hat)
        if len(y_hat_t.shape) == 2:
            y_hat_t = tf.reshape(y_hat_t, (int(y_hat_t.shape[0]), 1, int(y_hat_t.shape[-1])))

        y_pred_c = tf.gather(y_hat_t, indices=centers, axis=1)
        y_true_c = tf.gather(tf.convert_to_tensor(yb), indices=centers, axis=1)

        y_pred_flat = tf.reshape(y_pred_c, (-1, int(y_hat_t.shape[-1])))
        y_true_flat = tf.reshape(y_true_c, (-1, int(y_hat_t.shape[-1])))

        pred_float = np.asarray(tensor_to_float(y_pred_flat)).reshape(-1, 1)
        true_float = np.asarray(tensor_to_float(y_true_flat)).reshape(-1, 1)

        if not np.all(np.isfinite(pred_float)):
            n_invalid = np.sum(~np.isfinite(pred_float))
            print(f"[EVAL GUARD] Found {n_invalid} non-finite predictions in batch. Skipping batch.")
            continue

        if not np.all(np.isfinite(true_float)):
            print("[EVAL GUARD] Non-finite values in ground truth. Returning NaN.")
            return float("nan")

        if np.std(true_float) <= 1e-12:
            print("[EVAL GUARD] Ground-truth columns are constant across the batch. Skipping batch.")
            continue

        d = pred_float - true_float

        max_err = float(np.max(np.abs(d)))
        if max_err > 1e6:
            print(f"[EVAL GUARD] Extreme error detected (max={max_err:.2e}). Clipping to ±1e6.")
            d = np.clip(d, -1e6, 1e6)

        d_squared = d * d
        if not np.all(np.isfinite(d_squared)):
            print(f"[EVAL GUARD] Overflow in squared error (max |d|={max_err:.2e}). Skipping batch.")
            continue

        sse_acc += float(np.sum(d_squared))
        n_acc += int(d.size)

    return float(np.sqrt(sse_acc / n_acc)) if n_acc > 0 else float("nan")

def _eval_with_manifest(vae, config: dict, var_label: str, out_dir: str, eval_manifest_path: str) -> float:
    dfm = pd.read_csv(eval_manifest_path)
    required = {"ber", "noise_path", "clean_path"}
    if not required.issubset(set(dfm.columns)):
        raise RuntimeError(f"eval_manifest must have columns {sorted(required)}; got {list(dfm.columns)}")

    rf0 = int(config.get("_rf0", config.get("receptive_field", 33)))

    ber_exact = config.get("ber_exact", None)
    if ber_exact is not None:
        dfm = dfm[dfm["ber"].astype(int) == int(ber_exact)].reset_index(drop=True)
        print(f"[INFO] Eval manifest filtered to ber_exact={int(ber_exact)} (n={len(dfm)})")

    rows = []
    for idx, r in dfm.iterrows():
        ber = int(r["ber"])
        noise_path = str(r["noise_path"])
        clean_path = str(r["clean_path"])

        X, Y, _ = load_pair_paths(noise_path=noise_path, clean_path=clean_path, rf=rf0)
        rmse_i = _rmse_over_arrays(vae, config, var_label, X, Y, A=None)

        rows.append({
            "idx": int(idx),
            "ber": ber,
            "rmse": float(rmse_i),
            "noise_path": noise_path,
            "clean_path": clean_path,
        })
        print(f"[INFO] Eval manifest item {idx+1}/{len(dfm)}: BER={ber} rmse={rmse_i:.6f}  noise={os.path.basename(noise_path)}")

    df = pd.DataFrame(rows)
    ensure_dirs(out_dir)

    per_file_path = os.path.join(out_dir, "eval_per_file.csv")
    df.to_csv(per_file_path, index=False)
    print(f"[LOGGED] {per_file_path}")

    per_ber = (
        df.groupby("ber")["rmse"]
          .agg(n="count", mean="mean", std="std", min="min", max="max")
          .reset_index()
          .sort_values("ber")
    )
    per_ber_path = os.path.join(out_dir, "eval_per_ber.csv")
    per_ber.to_csv(per_ber_path, index=False)
    print(f"[LOGGED] {per_ber_path}")
    print("[STATS] Per-BER RMSE")
    print(per_ber.to_string(index=False))
    print()

    rmse_overall = float(np.sqrt(np.nanmean(np.square(df["rmse"].values.astype(np.float64))))) if len(df) else float("nan")
    return rmse_overall

def _eval_stratified_sample(
    vae,
    config: dict,
    var_label: str,
    out_dir: str,
    noise_dir: str,
    clean_dir: str,
    n_per_ber: int = 100,
    ber_exact: Optional[int] = None,
) -> float:
    rf0 = int(config.get("_rf0", config.get("receptive_field", 33)))
    seed = int(config.get("seed", 1337))

    ber_levels = [int(ber_exact)] if ber_exact is not None else None

    sampled_files = _stratified_sample_files(
        noise_dir=noise_dir,
        n_per_ber=int(n_per_ber),
        ber_levels=ber_levels,
        seed=seed,
    )

    if not sampled_files:
        print(f"[WARN] No files found for stratified sampling in {noise_dir}")
        return float("nan")

    print(f"[INFO] Stratified evaluation: n_per_ber={int(n_per_ber)}, seed={seed}")
    for ber in sorted(sampled_files.keys()):
        print(f"[INFO]   BER{ber:2d}: {len(sampled_files[ber])} files")

    rows = []
    total_files = sum(len(files) for files in sampled_files.values())
    file_idx = 0

    clean_dir = _canonical_clean_dir(clean_dir)

    for ber in sorted(sampled_files.keys()):
        for noise_path in sampled_files[ber]:
            file_idx += 1

            try:
                if noise_path.endswith(".npz"):
                    clean_path = _clean_from_npz(noise_path, clean_dir)
                else:
                    clean_path = _find_clean_counterpart(clean_dir, os.path.basename(noise_path))
            except Exception as e:
                print(f"[WARN] Skipping {os.path.basename(noise_path)}: {e}")
                continue

            try:
                X, Y, _ = load_pair_paths(noise_path=noise_path, clean_path=clean_path, rf=rf0)
                rmse_i = _rmse_over_arrays(vae, config, var_label, X, Y, A=None)

                rows.append({
                    "ber": int(ber),
                    "rmse": float(rmse_i),
                    "noise_path": noise_path,
                    "clean_path": clean_path,
                })

                print(f"[INFO] [{file_idx}/{total_files}] BER{ber:2d} RMSE={rmse_i:.6f}  {os.path.basename(noise_path)}")
            except Exception as e:
                print(f"[WARN] Error evaluating {os.path.basename(noise_path)}: {e}")
                continue

    if not rows:
        print("[WARN] No files successfully evaluated")
        return float("nan")

    df = pd.DataFrame(rows)
    ensure_dirs(out_dir)

    per_file_path = os.path.join(out_dir, "eval_per_file.csv")
    df.to_csv(per_file_path, index=False)
    print(f"[LOGGED] {per_file_path}")

    per_ber = (
        df.groupby("ber")["rmse"]
          .agg(n="count", mean="mean", std="std", min="min", max="max")
          .reset_index()
          .sort_values("ber")
    )
    per_ber_path = os.path.join(out_dir, "eval_per_ber.csv")
    per_ber.to_csv(per_ber_path, index=False)
    print(f"[LOGGED] {per_ber_path}")

    print("\n[STATS] Per-BER RMSE")
    print(per_ber.to_string(index=False))
    print()

    rmse_overall = float(np.sqrt(np.nanmean(np.square(df["rmse"].values.astype(np.float64)))))
    return rmse_overall

def _single_run_rmse(vae, config: dict, var_label: str, out_dir: str) -> float:
    """
    Priority:
      1) eval_manifest (CSV) if provided
      2) stratified sampling (default)
      3) single-file (legacy)
    """
    eval_manifest = config.get("eval_manifest") or config.get("eval_manifest_path") or config.get("eval_pairs_csv")
    if isinstance(eval_manifest, str) and eval_manifest.strip() and os.path.isfile(eval_manifest):
        print(f"[INFO] Using fixed eval manifest: {eval_manifest}")
        return _eval_with_manifest(vae, config, var_label, out_dir=out_dir, eval_manifest_path=eval_manifest)

    use_stratified = bool(config.get("eval_use_stratified", True))
    n_per_ber = int(config.get("eval_n_per_ber", 100))

    clean_dir = _canonical_clean_dir(config["data"]["clean_dir"])
    noise_dir = config["data"].get("test_noise_dir", config["data"]["noise_dir"])
    ber_exact = config.get("ber_exact", None)

    if use_stratified:
        print(f"[INFO] Using stratified evaluation (n_per_ber={n_per_ber})")
        return _eval_stratified_sample(
            vae=vae,
            config=config,
            var_label=var_label,
            out_dir=out_dir,
            noise_dir=noise_dir,
            clean_dir=clean_dir,
            n_per_ber=n_per_ber,
            ber_exact=ber_exact,
        )

    print("[INFO] Using single-file evaluation (legacy mode)")
    rf0 = int(config.get("_rf0", config["receptive_field"]))
    ber_limit = int(config["ber_limit"])
    X, Y, _ = load_one_pair(clean_dir, noise_dir, ber_limit, rf0, ber_exact=ber_exact,
                            seed=int(config.get("seed", 1337)), pick_tag="eval")
    return _rmse_over_arrays(vae, config, var_label, X, Y, A=None)

# ----------------------------------------------------------------------
# Soft-value metadata defaults
# ----------------------------------------------------------------------
def _inject_soft_value_normalization_metadata(config: dict):
    loss = config.setdefault("loss", {}) or {}
    if str(loss.get("recon_type", "")).lower() != "bce_soft_value":
        return
    loss.setdefault("soft_value_normalize", "divide_by_scale")
    loss.setdefault("soft_value_scale", 90.0)
    loss.setdefault("soft_value_clip_err_abs", 2.0)
    loss.setdefault("soft_value_clip_abs", 90.0)
    loss.setdefault("soft_value_apply_to", "lat")
    config["loss"] = loss

# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_one(config: dict, out_dir: str):
    seed = int(config.get("seed", 1337))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    var = str(config["model_type"])
    _set_threads_and_memory(config)

    if config.get("use_mixed_precision", False):
        try:
            from keras import mixed_precision
            policy_name = config.get("mixed_precision_policy", "mixed_float16")
            mixed_precision.set_global_policy(policy_name)
            print(f"[INFO] Mixed precision ON (policy={policy_name})")
        except Exception as e:
            print(f"[WARN] Mixed precision enable failed: {e}")

    _inject_soft_value_normalization_metadata(config)

    _apply_loss_cfg(config)
    _assert_loss_not_label_only(config)

    config.setdefault("data", {})
    config["data"]["clean_dir"] = _canonical_clean_dir(config["data"].get("clean_dir", ""))

    clean_dir = config["data"]["clean_dir"]
    train_noise_dir = config["data"].get("train_noise_dir", config["data"].get("noise_dir", ""))

    rf = int(config["receptive_field"])
    ber_limit = int(config["ber_limit"])
    ber_exact = config.get("ber_exact", None)
    print(f"[INFO] clean_dir={clean_dir}  train_noise_dir={train_noise_dir}  rf={rf}  ber≤{ber_limit}")

    X, Y, _ = load_one_pair(clean_dir, train_noise_dir, ber_limit, rf, ber_exact=ber_exact,
                            seed=seed, pick_tag="train")
    X, Y = _cap_windows(X, Y, int(config.get("max_train_windows", 256)))

    config["_rf0"] = int(rf)

    (X, Y), _ = _maybe_pack_superwindows(X, Y, input_shape=(config["_rf0"], 32), config=config, variant=var)

    enc = config.setdefault("encoder", {})
    enc["input_shape"] = [int(config["receptive_field"]), 32]
    enc["input_length"] = int(config["receptive_field"])
    config["input_shape"] = [int(config["receptive_field"]), 32]

    A = _maybe_build_adjacency_batch(config, X)

    val_split = float(config.get("val_split", 0.2))
    n = int(X.shape[0])
    if n <= 1:
        n_tr = n
        n_val = 0
    else:
        n_val = max(1, int(round(n * val_split)))
        n_tr = max(1, n - n_val)

    print(f"[INFO] Train/Val split: {n_tr}/{n_val} (val_split={val_split})")

    X_tr, X_val = X[:n_tr], X[n_tr:n_tr + n_val]
    Y_tr, Y_val = Y[:n_tr], Y[n_tr:n_tr + n_val]
    A_tr, A_val = (None, None) if A is None else (A[:n_tr], A[n_tr:n_tr + n_val])

    vae = build_vae(config)
    _inject_loss_cfg_into_model_best_effort(vae, config)

    _apply_loss_cfg(config)
    _assert_loss_not_label_only(config)

    optimizer = _make_optimizer(config)
    vae.compile(
        optimizer=optimizer,
        run_eagerly=bool(config.get("run_eagerly", False)),
        jit_compile=bool(config.get("jit_compile", False)),
    )
    print("[INFO] VAE compiled.")

    try:
        feed0 = _make_encoder_feed(vae.encoder, X_tr[:1], A_tr[:1] if A_tr is not None else None)
        _ = vae.encoder(feed0, training=False)
    except Exception:
        pass

    _maybe_curriculum_warmup(vae, config, var)

    bs = int(config.get("batch_size", 32))
    epochs = int(config.get("epochs", 30))

    ds_tr = _make_tf_dataset(X_tr, Y_tr, A_tr, batch=bs, shuffle=True)
    ds_val = _make_tf_dataset(X_val, Y_val, A_val, batch=bs, shuffle=False)

    # Curriculum flags
    _cur = config.get("train_curriculum", {})
    if isinstance(_cur, bool):
        _cur = {"enabled": bool(_cur)}
        config["train_curriculum"] = _cur
    if not isinstance(_cur, dict):
        _cur = {}
        config["train_curriculum"] = _cur

    per_epoch_cur = bool(_cur.get("enabled", False)) and bool(_cur.get("per_epoch", False))

    history = None

    if per_epoch_cur:
        print("[INFO] Using per-epoch curriculum (dataset may change every epoch).")

        # Manual early-stop / lr-plateau settings (because callbacks don't persist across separate fit() calls)
        es_cfg = config.get("early_stop", {}) or {}
        lp_cfg = config.get("lr_plateau", {}) or {}
        es_enabled = bool(es_cfg.get("enabled", True))
        es_patience = int(es_cfg.get("patience", 8))
        lp_enabled = bool(lp_cfg.get("enabled", True))
        lp_factor = float(lp_cfg.get("factor", 0.5))
        lp_patience = int(lp_cfg.get("patience", 1))
        lp_min_lr = float(lp_cfg.get("min_lr", 1e-6))

        # best checkpoint paths
        ckpt_dir = os.path.join(out_dir, "ckpt")
        ensure_dirs(ckpt_dir)
        best_enc_w = os.path.join(ckpt_dir, "best_encoder.weights.h5")
        best_dec_w = os.path.join(ckpt_dir, "best_decoder.weights.h5")

        best_val = float("inf")
        bad_es = 0
        bad_lp = 0

        stage_bers = _cur.get("bers", [10, 20, 30])
        stage_bers = [int(x) for x in stage_bers] if stage_bers else [10, 20, 30]

        noise_types = _cur.get("noise_types", ["uniform", "burst", "mixed"])
        balance_noise = bool(_cur.get("balance_noise_types", True))

        if balance_noise and noise_types:
            combos = [(ber, ntype) for ber in stage_bers for ntype in noise_types]
            print(f"[CURRICULUM] combos={len(combos)}  bers={stage_bers}  noise_types={noise_types}")

            for ep in range(epochs):
                target_ber, target_noise_type = combos[ep % len(combos)]
                print(f"[CURRICULUM] epoch={ep+1}/{epochs} target_ber={target_ber} noise_type={target_noise_type}")

                noise_path = _pick_noise_file_with_type(
                    train_noise_dir, ber_limit, noise_type=target_noise_type,
                    ber_exact=target_ber, seed=seed, pick_tag=f"cur_epoch_{ep}"
                )
                if noise_path.endswith(".npz"):
                    clean_path = _clean_from_npz(noise_path, clean_dir)
                else:
                    clean_path = _find_clean_counterpart(clean_dir, os.path.basename(noise_path))

                Xe, Ye, _ = load_pair_paths(noise_path=noise_path, clean_path=clean_path, rf=config["_rf0"])
                Xe, Ye = _cap_windows(Xe, Ye, int(config.get("max_train_windows", 256)))
                (Xe, Ye), _ = _maybe_pack_superwindows(Xe, Ye, input_shape=(config["_rf0"], 32), config=config, variant=var)
                Ae = _maybe_build_adjacency_batch(config, Xe) if any(tag in var for tag in ("cnn_gnn", "gnn")) else None

                # split
                n_e = int(Xe.shape[0])
                if n_e <= 1:
                    n_tr_e, n_val_e = n_e, 0
                else:
                    n_val_e = max(1, int(round(n_e * val_split)))
                    n_tr_e = max(1, n_e - n_val_e)

                Xe_tr, Xe_val = Xe[:n_tr_e], Xe[n_tr_e:n_tr_e + n_val_e]
                Ye_tr, Ye_val = Ye[:n_tr_e], Ye[n_tr_e:n_tr_e + n_val_e]
                Ae_tr, Ae_val = (None, None) if Ae is None else (Ae[:n_tr_e], Ae[n_tr_e:n_tr_e + n_val_e])

                ds_tr_e = _make_tf_dataset(Xe_tr, Ye_tr, Ae_tr, batch=bs, shuffle=True)
                ds_val_e = _make_tf_dataset(Xe_val, Ye_val, Ae_val, batch=bs, shuffle=False)

                history = vae.fit(ds_tr_e, validation_data=ds_val_e, epochs=1, verbose=0)

                # manual monitor
                val_loss = None
                try:
                    val_loss = float(history.history.get("val_loss", [None])[-1])
                except Exception:
                    val_loss = None

                if val_loss is None or not math.isfinite(val_loss):
                    print("[CURRICULUM] val_loss unavailable/non-finite; continuing (no ES/LR updates).")
                    continue

                improved = val_loss < best_val - 1e-12
                if improved:
                    best_val = val_loss
                    bad_es = 0
                    bad_lp = 0
                    try:
                        vae.encoder.save_weights(best_enc_w)
                        vae.decoder.save_weights(best_dec_w)
                        print(f"[CURRICULUM] best val_loss={best_val:.6f}  (saved best weights)")
                    except Exception as e:
                        print(f"[WARN] Failed saving best weights: {e}")
                else:
                    bad_es += 1
                    bad_lp += 1
                    print(f"[CURRICULUM] val_loss={val_loss:.6f}  best={best_val:.6f}  bad_es={bad_es} bad_lp={bad_lp}")

                # LR plateau
                if lp_enabled and bad_lp >= max(1, lp_patience):
                    try:
                        lr = float(keras.backend.get_value(vae.optimizer.learning_rate))
                        new_lr = max(lr * lp_factor, lp_min_lr)
                        keras.backend.set_value(vae.optimizer.learning_rate, new_lr)
                        print(f"[CURRICULUM] ReduceLROnPlateau: lr {lr:.3e} -> {new_lr:.3e}")
                    except Exception as e:
                        print(f"[WARN] LR plateau adjust failed: {e}")
                    bad_lp = 0

                # Early stop
                if es_enabled and bad_es >= max(1, es_patience):
                    print(f"[CURRICULUM] EarlyStopping triggered (patience={es_patience}).")
                    break

            # If we saved best weights, restore them
            if os.path.isfile(best_enc_w) and os.path.isfile(best_dec_w):
                try:
                    vae.encoder.load_weights(best_enc_w)
                    vae.decoder.load_weights(best_dec_w)
                    print("[CURRICULUM] Restored best weights for final save/eval.")
                except Exception as e:
                    print(f"[WARN] Failed to restore best weights: {e}")

        else:
            print(f"[CURRICULUM] BER-only schedule: {stage_bers}")
            for ep in range(epochs):
                target_ber = stage_bers[ep % len(stage_bers)]
                print(f"[CURRICULUM] epoch={ep+1}/{epochs} target_ber={target_ber}")

                Xe, Ye, _ = load_one_pair(clean_dir, train_noise_dir, ber_limit, rf=config["_rf0"], ber_exact=target_ber,
                                          seed=seed, pick_tag=f"cur_epoch_{ep}")
                Xe, Ye = _cap_windows(Xe, Ye, int(config.get("max_train_windows", 256)))
                (Xe, Ye), _ = _maybe_pack_superwindows(Xe, Ye, input_shape=(config["_rf0"], 32), config=config, variant=var)
                Ae = _maybe_build_adjacency_batch(config, Xe) if any(tag in var for tag in ("cnn_gnn", "gnn")) else None

                n_e = int(Xe.shape[0])
                if n_e <= 1:
                    n_tr_e, n_val_e = n_e, 0
                else:
                    n_val_e = max(1, int(round(n_e * val_split)))
                    n_tr_e = max(1, n_e - n_val_e)

                Xe_tr, Xe_val = Xe[:n_tr_e], Xe[n_tr_e:n_tr_e + n_val_e]
                Ye_tr, Ye_val = Ye[:n_tr_e], Ye[n_tr_e:n_tr_e + n_val_e]
                Ae_tr, Ae_val = (None, None) if Ae is None else (Ae[:n_tr_e], Ae[n_tr_e:n_tr_e + n_val_e])

                ds_tr_e = _make_tf_dataset(Xe_tr, Ye_tr, Ae_tr, batch=bs, shuffle=True)
                ds_val_e = _make_tf_dataset(Xe_val, Ye_val, Ae_val, batch=bs, shuffle=False)

                history = vae.fit(ds_tr_e, validation_data=ds_val_e, epochs=1, verbose=0)

    else:
        # NORMAL TRAINING PATH (standard callbacks)
        cbs = _make_callbacks(out_dir, config)
        history = vae.fit(ds_tr, validation_data=ds_val, epochs=epochs, callbacks=cbs, verbose=1)

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    model_dir = os.path.join(out_dir, "model")
    ensure_dirs(model_dir)
    try:
        vae.encoder.save(os.path.join(model_dir, "encoder.keras"))
        vae.decoder.save(os.path.join(model_dir, "decoder.keras"))
        print("[SAVED] " + os.path.join(model_dir, "encoder.keras"))
        print("[SAVED] " + os.path.join(model_dir, "decoder.keras"))
    except Exception as e:
        print(f"[WARN] .keras save failed ({e}); continuing with weights only.")
    vae.encoder.save_weights(os.path.join(model_dir, "encoder.weights.h5"))
    vae.decoder.save_weights(os.path.join(model_dir, "decoder.weights.h5"))
    print("[SAVED] " + os.path.join(model_dir, "encoder.weights.h5"))
    print("[SAVED] " + os.path.join(model_dir, "decoder.weights.h5"))

    rmse = _single_run_rmse(vae, config, var, out_dir=out_dir)
    print(f"[RESULT] {var} RMSE (eval): {rmse:.6f}")
    return rmse, vae

# ----------------------------------------------------------------------
# Optional benchmark kick
# ----------------------------------------------------------------------
def _kick_benchmark(config_dir: str, variant: str):
    try:
        cmd = [sys.executable, os.path.join("experiments", "exp1_eval_benchmark.py"),
               "--config_dir", config_dir, "--variants", variant]
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[WARN] Benchmark invocation failed: {e}")

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Experiment 1 – Training Runner")
    parser.add_argument("--config", required=True, help="Path to exp1_<variant>.yaml")
    parser.add_argument("--kick_benchmark", action="store_true", help="Run evaluation benchmark after training")

    parser.add_argument("--config_override", type=str, default=None,
                        help="JSON file with config overrides (for programmatic ablations)")

    parser.add_argument("--run_name", type=str, default=None,
                        help="Override output folder name under results/exp1 (does NOT change model_type).")

    parser.add_argument("--seed", type=int, default=None, help="Random seed override")
    parser.add_argument("--ber_exact", type=int, default=None,
                        help="Exact BER%% to use when pairing noise/clean (also logged as ber_limit)")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from YAML")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch_size from YAML")
    parser.add_argument("--gpu_memory_limit_mb", type=int, default=None,
                        help="Override performance.gpu_mem_cap_mb")
    parser.add_argument("--max_train_windows", type=int, default=None,
                        help="Override max_train_windows from YAML")
    parser.add_argument("--use_mixed_precision", action="store_true", default=False,
                        help="Enable Keras mixed_float16 policy")
    parser.add_argument("--clean_dir", type=str, default=None, help="Override data.clean_dir")
    parser.add_argument("--noise_dir", type=str, default=None, help="Override data.noise_dir (train+test)")
    parser.add_argument("--ao_k", type=int, default=None,
                        help="Number of superwindows (k) for attention AoO runs")
    parser.add_argument("--ao_stride", type=int, default=None,
                        help="Stride for superwindows; default = receptive_field")

    # Stratified sampling arguments
    parser.add_argument("--eval_n_per_ber", type=int, default=None,
                        help="Number of test files per BER for stratified evaluation (default: 100)")
    parser.add_argument("--eval_use_single_file", action="store_true", default=False,
                        help="Use legacy single-file evaluation instead of stratified sampling")
    parser.add_argument("--eval_manifest", type=str, default=None,
                        help="Path to evaluation manifest CSV (overrides stratified sampling)")

    args = parser.parse_args()

    cfg_path = args.config
    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    if args.config_override and os.path.isfile(args.config_override):
        print(f"[INFO] Loading config override from: {args.config_override}")
        with open(args.config_override, "r") as f:
            override = json.load(f)
        cfg = deep_update(cfg, override)
        print(f"[INFO] Applied config overrides: {list(override.keys())}")
        if "model_type" in override:
            print(f"[INFO] ⚠️  model_type overridden to: {override['model_type']}")

    var = cfg.get("model_type") or variant_name(cfg_path)
    cfg["model_type"] = var

    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    if args.ber_exact is not None:
        cfg["ber_exact"] = int(args.ber_exact)
        cfg["ber_limit"] = int(args.ber_exact)

    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)

    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)

    if args.max_train_windows is not None:
        cfg["max_train_windows"] = int(args.max_train_windows)

    if args.gpu_memory_limit_mb is not None:
        perf = cfg.setdefault("performance", {})
        perf["gpu_mem_cap_mb"] = int(args.gpu_memory_limit_mb)

    if args.clean_dir is not None:
        cfg.setdefault("data", {})["clean_dir"] = args.clean_dir

    if args.noise_dir is not None:
        d = cfg.setdefault("data", {})
        d["noise_dir"] = args.noise_dir
        d.setdefault("train_noise_dir", args.noise_dir)
        d.setdefault("test_noise_dir", args.noise_dir)

    if args.use_mixed_precision:
        cfg["use_mixed_precision"] = True

    if args.eval_manifest is not None:
        cfg["eval_manifest"] = args.eval_manifest

    if args.eval_n_per_ber is not None:
        cfg["eval_n_per_ber"] = int(args.eval_n_per_ber)

    if args.eval_use_single_file:
        cfg["eval_use_stratified"] = False
    else:
        cfg.setdefault("eval_use_stratified", True)

    if "data" in cfg and "clean_dir" in cfg["data"]:
        cfg["data"]["clean_dir"] = _canonical_clean_dir(cfg["data"]["clean_dir"])

    # AoO superwindow config
    if args.ao_k is not None:
        ao_k = int(args.ao_k)
        ao_stride = int(args.ao_stride) if args.ao_stride is not None else int(cfg.get("receptive_field", 33))

        cfg["use_superwindow_packing"] = True
        sw = cfg.setdefault("attn_superwindow", {})
        sw["num_windows"] = ao_k
        sw["stride"] = ao_stride

        base_model_type = cfg["model_type"]
        suffix = f"_swx{ao_k}_s{ao_stride}"
        cfg["_run_name"] = base_model_type + suffix
    else:
        cfg["_run_name"] = cfg["model_type"]

    if args.run_name is not None and str(args.run_name).strip():
        cfg["_run_name"] = str(args.run_name).strip()

    cfg.setdefault("paths", {}).setdefault("out_root", os.path.join("results", "exp1"))
    out_root = cfg["paths"]["out_root"]
    out_dir = os.path.join(out_root, cfg["_run_name"])
    ensure_dirs(out_dir)

    print(f"[INFO] Running Experiment 1 variant: {cfg['_run_name']} (model_type={cfg['model_type']})")

    rmse, _ = train_one(cfg, out_dir)

    rmse_log = float(rmse)
    if (not isinstance(rmse_log, (int, float))) or (not math.isfinite(rmse_log)):
        rmse_log = float("nan")

    ensure_dirs("results")
    now_ts = datetime.now().isoformat(timespec="seconds")

    ber_limit = cfg.get("ber_exact", cfg.get("ber_limit", None))
    rf_val = cfg.get("receptive_field", "")

    row = {
        "timestamp": now_ts,
        "variant": cfg["_run_name"],
        "model_type": cfg.get("model_type", ""),
        "receptive_field": rf_val,
        "ber_limit": ber_limit,
        "rmse_single": rmse_log,
        "rmse": rmse_log,
    }

    eval_log_path = os.path.join("results", "eval_log.csv")
    if os.path.isfile(eval_log_path):
        try:
            df = pd.read_csv(eval_log_path)
        except Exception:
            df = pd.DataFrame(columns=row.keys())
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(eval_log_path, index=False)
    print("[LOGGED] results/eval_log.csv")

    v_log = os.path.join(out_dir, "eval.csv")
    if os.path.isfile(v_log):
        try:
            df_v = pd.read_csv(v_log)
        except Exception:
            df_v = pd.DataFrame(columns=row.keys())
        df_v = pd.concat([df_v, pd.DataFrame([row])], ignore_index=True)
    else:
        df_v = pd.DataFrame([row])
    df_v.to_csv(v_log, index=False)
    print(f"[LOGGED] {v_log}")

    if args.kick_benchmark:
        _kick_benchmark(config_dir=os.path.dirname(cfg_path), variant=cfg["model_type"])

if __name__ == "__main__":
    main()
