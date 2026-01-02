# experiments/exp1_run.py
# ----------------------------------------------------------------------
# Experiment 1 training/eval runner
# - Robust BER pairing (noise ↔ clean) with multiple extensions
# - Targets are ALWAYS 32-bit latitude bitfields from CLEAN CSV
# - Optional GNN adjacency, curriculum warmup, and superwindow packing
# - OOM-safe batched eval; decodes bits → float via tensor_to_float
# ----------------------------------------------------------------------

import os, sys, re, glob, json, time, random, argparse, subprocess
from datetime import datetime
from typing import Tuple, Optional, Dict, Any, List

import numpy as np
import pandas as pd

import tensorflow as tf
import keras
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ----------------------------------------------------------------------
# Optional registry imports (best-effort)
# ----------------------------------------------------------------------
def _try_import(modname):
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

from models.vae_builder import build_vae
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency
from data_processing.bit_utils import tensor_to_float
from data_processing.preprocess import reformat_lat_only_bitmaps, create_rolling_tensor

# ----------------------------------------------------------------------
# YAML / config helpers
# ----------------------------------------------------------------------
def ensure_dirs(*paths):
    for p in paths:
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
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            tf.config.set_logical_device_configuration(
                gpus[0],
                [tf.config.LogicalDeviceConfiguration(memory_limit=mem_mb)]
            )
    except Exception as e:
        print(f"[WARN] Could not set GPU memory limit: {e}")

# ----------------------------------------------------------------------
# Data discovery & robust pairing (BER-aware)
# ----------------------------------------------------------------------
ALLOWED_EXTS = (".csv.gz", ".csv", ".gz", ".gv")

def _read_table_any(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, compression="infer")
    except Exception as e:
        raise RuntimeError(f"Failed to read table from {path}: {e}")

def _extract_ber_from_filename(fname: str) -> Optional[int]:
    m = re.search(r'BER(\d+)(?=[^/]*$)', fname)
    return int(m.group(1)) if m else None

def _derive_clean_prefixes(noise_name: str) -> List[str]:
    root = re.sub(r'\.(csv\.gz|csv|gz|gv)$', '', noise_name)
    root_no_ber = re.sub(r'_BER\d+.*$', '', root)
    demod = re.sub(r'(?:\.csv)?_(uniform|mixed|burst)$', '.csv', root_no_ber)
    prefixes = [root_no_ber]
    if demod != root_no_ber:
        prefixes.append(demod)
    if demod.endswith(".csv"):
        prefixes.append(demod[:-4])
    conservative = re.sub(r'(\.csv)?(_uniform|_mixed|_burst)?$', '', root_no_ber)
    if conservative not in prefixes:
        prefixes.append(conservative)
    seen, out = set(), []
    for p in prefixes:
        if p not in seen:
            out.append(p); seen.add(p)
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
    candidates = os.listdir(clean_dir)
    prefixes = _derive_clean_prefixes(noise_name)
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref) and f.endswith(ALLOWED_EXTS)]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref)]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)
    stem = re.sub(r'\.(csv\.gz|csv|gz|gv)$', '', noise_name)
    stem = re.sub(r'_BER\d+.*$', '', stem)
    nearby = [f for f in candidates if stem in f]
    hint = "\n  - " + "\n  - ".join(sorted(nearby)[:10]) if nearby else " (no similar names found)"
    raise FileNotFoundError(
        "No matching clean file for noise '{0}'. Tried prefixes:\n  {1}\nLooked in: {2}\nNearby in clean dir:{3}"
        .format(noise_name, ", ".join(prefixes), clean_dir, hint)
    )

def _pick_noise_file(noise_dir: str, ber_limit: int, ber_exact: Optional[int] = None) -> str:
    files = [f for f in os.listdir(noise_dir) if f.endswith(ALLOWED_EXTS)]
    with_ber = [(f, _extract_ber_from_filename(f)) for f in files]
    with_ber = [(f, b) for (f, b) in with_ber if b is not None]
    if not with_ber:
        raise FileNotFoundError(
            f"No files with a BER token found in {noise_dir}. "
            f"Expected pattern like <event>_BER40.gv / .gz / .csv(.gz)"
        )
    picked_desc = ""
    if ber_exact is not None:
        target = int(ber_exact)
        exact = [f for (f, b) in with_ber if b == target]
        if exact:
            valid = exact; picked_desc = f"=={target}"
        else:
            leq = [(f, b) for (f, b) in with_ber if b <= target]
            if leq:
                best_b = max(b for (_, b) in leq)
                valid = [f for (f, b) in leq if b == best_b]
                picked_desc = f"fallback ≤{target} (picked {best_b})"
            else:
                closest_b = min((b for (_, b) in with_ber), key=lambda b: abs(b - target))
                valid = [f for (f, b) in with_ber if b == closest_b]
                picked_desc = f"fallback nearest to {target} (picked {closest_b})"
    else:
        valid = [f for (f, b) in with_ber if b <= int(ber_limit)]
        if not valid:
            min_b = min(b for (_, b) in with_ber)
            valid = [f for (f, b) in with_ber if b == min_b]
            picked_desc = f"(none ≤{ber_limit}; picked {min_b})"
        else:
            picked_desc = f"≤{ber_limit}"
    chosen = random.choice(valid)
    print(f"[INFO] Selected noise file: {chosen} (mode {picked_desc})")
    return os.path.join(noise_dir, chosen)

# ----------------------------------------------------------------------
# Superwindow packing (edge-pad to longer T; centers are computed)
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
    variant: str
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[int, int]]:
    use_sw = bool(config.get("use_superwindow_packing", False))
    is_attn = ("attn" in str(variant))
    is_gnn_variant = ("gnn" in str(variant))
    if not (use_sw and is_attn) or is_gnn_variant:
        return (X, Y), input_shape

    sw = config.get("attn_superwindow", {}) or {}
    k = int(sw.get("num_windows", 3))
    stride = int(sw.get("stride", config.get("receptive_field", input_shape[0])))

    base_T = int(input_shape[0])  # original rf (usually config["_rf0"])
    new_T = _compute_superwindow_T(base_T, k, stride)

    # Record meta for eval/centers
    config["_sw_meta"] = {"base_T": base_T, "k": k, "stride": stride, "new_T": new_T}

    # IMPORTANT: update encoder-side receptive field so the encoder expects new_T
    # We keep base_T in config["_rf0"] for data generation / curriculum.
    if int(config.get("receptive_field", base_T)) != new_T:
        config["receptive_field"] = new_T
        enc_cfg = config.setdefault("encoder", {})
        # This key name is generic, but safe; encoder code can read it if it wants.
        enc_cfg["input_length"] = new_T

    X_sw = np.stack([_pack_superwindow_single(x, base_T, k, stride) for x in X], axis=0)
    Y_sw = np.stack([_pack_superwindow_single(y, base_T, k, stride) for y in Y], axis=0)

    print(f"[INFO] Superwindow ON ({variant}): k={k} stride={stride} -> new_T={new_T}")
    return (X_sw.astype(np.float32), Y_sw.astype(np.float32)), (new_T, input_shape[1])


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------
def _make_tf_dataset(X: np.ndarray, Y: np.ndarray, A: Optional[np.ndarray], batch: int, shuffle: bool):
    if A is None:
        ds = tf.data.Dataset.from_tensor_slices((X, Y))
    else:
        ds = tf.data.Dataset.from_tensor_slices(((X, A), Y))
    if shuffle and len(X) > 0:
        ds = ds.shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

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
    # Model type may have suffixes (e.g., "gnn_attn_swx4_s33"), so use substring checks.
    var = str(config.get("model_type", ""))
    use_gnn = any(tag in var for tag in ("cnn_gnn", "gnn"))

    if not use_gnn:
        return None

    # If superwindow packing is enabled, build adjacency on the "base" RF
    # (config["_rf0"]) so the GNN time dimension stays consistent with GraphConv.
    X_for_adj = X_np
    base_T = int(config.get("_rf0", 0))

    if config.get("use_superwindow_packing", False) and base_T > 0 and X_np.shape[1] != base_T:
        # Slice to the first base_T frames: shape (B, base_T, D)
        X_for_adj = X_np[:, :base_T, :]
        print(f"[INFO] GNN adjacency: using base_T={base_T} from superwindow T={X_np.shape[1]}")

    A = build_interlayer_adjacency(X_for_adj, cfg=_adj_cfg_from_config(config))
    print(f"[INFO] Built inter-layer adjacency A with shape {A.shape} and dtype {A.dtype}")

    enc = config.setdefault("encoder", {})
    enc["gnn_input_shape"] = list(A.shape[1:])
    print(f"[INFO] encoder.gnn_input_shape set to {enc['gnn_input_shape']}")

    return A


# ----------------------------------------------------------------------
# Callbacks & Optimizer
# ----------------------------------------------------------------------
def _make_callbacks(out_dir: str):
    ckpt_dir = os.path.join(out_dir, "ckpt")
    ensure_dirs(ckpt_dir)
    ckpt_path = os.path.join(ckpt_dir, "best.keras")
    return [
        ModelCheckpoint(ckpt_path, monitor="val_loss", mode="min",
                        save_best_only=True, save_weights_only=False, verbose=1),
        EarlyStopping(monitor="val_loss", mode="min", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5, patience=1, verbose=1, min_lr=1e-6),
    ]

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
# Encoder input feeding & latent normalization (for eval/priming)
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
    """Return a NumPy array (dtype) regardless of tf.Tensor / list / np array input."""
    if isinstance(x, tf.Tensor):
        x = x.numpy()
    return np.asarray(x, dtype=dtype)

def _cap_windows(X: np.ndarray, Y: np.ndarray, cap: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    if cap is None:
        return X, Y
    if X.shape[0] > cap:
        print(f"[INFO] Window cap applied: {cap} (from {X.shape[0]})")
        return X[:cap], Y[:cap]
    return X, Y

def load_one_pair(clean_dir: str, noise_dir: str, ber_limit: int, rf: int, ber_exact: Optional[int]=None
                  ) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    """
    Choose a noise file by BER, pair to a clean CSV, and build:
      - X: windows from NOISY data (N, T=rf, 32)
      - Y: windows from CLEAN LATITUDE bitfield (N, T=rf, 32)
    Uses repo's reformat_lat_only_bitmaps → create_rolling_tensor to guarantee a
    32-bit target representation consistent with tensor_to_float().
    """
    noise_path = _pick_noise_file(noise_dir, ber_limit, ber_exact=ber_exact)
    clean_path = _find_clean_counterpart(clean_dir, os.path.basename(noise_path))
    print(f"[INFO] Paired clean file: {os.path.basename(clean_path)}")

    noisy_df = _read_table_any(noise_path)
    clean_df = _read_table_any(clean_path)

    # X (noisy windows) + flat clean bits → roll to Y windows
    X_tf, y_bits_flat_tf = reformat_lat_only_bitmaps(noisy_df, clean_df, rf)
    # Normalize to NumPy early
    X = _to_numpy(X_tf, dtype=np.float32)

    y_bits_df = pd.DataFrame(_to_numpy(y_bits_flat_tf), columns=[f"bit_{i}" for i in range(32)])
    Y_tf = create_rolling_tensor(y_bits_df, rf)
    Y = _to_numpy(Y_tf, dtype=np.float32)

    return X, Y, {"noise_path": noise_path, "clean_path": clean_path}

# ----------------------------------------------------------------------
# Curriculum warmup
# ----------------------------------------------------------------------
def _maybe_curriculum_warmup(vae, config: dict, var_label: str):
    cur = config.get("train_curriculum", {})
    if not cur or not cur.get("enabled", False):
        print("[INFO] Per-epoch curriculum enabled; skipping fixed warmup." if cur.get("per_epoch", False)
              else "[INFO] Curriculum warmup disabled.")
        return

    print("[INFO] Curriculum warmup enabled.")
    clean_dir = config["data"]["clean_dir"]
    train_noise_dir = config["data"].get("train_noise_dir", config["data"]["noise_dir"])
    rf0 = int(config.get("_rf0", config["receptive_field"]))
    bs = int(config.get("batch_size", 32))

    stages = cur.get("bers", [10, 20, 30])
    cap = int(cur.get("window_cap", 256))

    for ber in stages:
        Xc, Yc, _ = load_one_pair(clean_dir, train_noise_dir, config["ber_limit"], rf0, ber_exact=int(ber))
        Xc, Yc = _cap_windows(Xc, Yc, cap)
        (Xc, Yc), _ = _maybe_pack_superwindows(Xc, Yc, input_shape=(rf0, 32), config=config, variant=var_label)
        print(f"[INFO] Curriculum stage BER {ber}: window cap {cap}")
        A = _maybe_build_adjacency_batch(config, Xc)
        ds = _make_tf_dataset(Xc, Yc, A, batch=bs, shuffle=True)
        vae.fit(ds, epochs=1, verbose=0)
        print(f"[INFO] Curriculum stage BER {ber}: completed 1 epochs.")

# ----------------------------------------------------------------------
# Single-run eval RMSE (bit-aware)
# ----------------------------------------------------------------------
def _single_run_rmse(vae, config: dict, var_label: str) -> float:
    clean_dir = config["data"]["clean_dir"]
    noise_dir = config["data"].get("test_noise_dir", config["data"]["noise_dir"])
    rf0 = int(config.get("_rf0", config["receptive_field"]))
    ber_limit = int(config["ber_limit"])
    ber_exact = config.get("ber_exact", None)

    X, Y, _ = load_one_pair(clean_dir, noise_dir, ber_limit, rf0, ber_exact=ber_exact)
    X, Y = _cap_windows(X, Y, int(config.get("eval_cap_single_run", 1024)))
    (X, Y), _ = _maybe_pack_superwindows(X, Y, input_shape=(rf0, 32), config=config, variant=var_label)

    
    use_gnn = any(tag in str(var_label) for tag in ("cnn_gnn", "gnn"))
    A = _maybe_build_adjacency_batch(config, X) if use_gnn else None


    meta = config.get("_sw_meta")
    if meta and config.get("use_superwindow_packing", False):
        base_T = int(meta["base_T"]); k = int(meta["k"]); stride = int(meta["stride"]); new_T = int(meta["new_T"])
        centers = [j * stride + (base_T // 2) for j in range(k)]
        centers = [c for c in centers if 0 <= c < new_T] or [new_T // 2]
    else:
        centers = [X.shape[1] // 2]

    print(f"[INFO] Eval: streaming in batches of {config.get('eval_batch_size', 128)} "
          f"(use_gnn={use_gnn}, centers={'single' if len(centers)==1 else centers})")

    bs = int(config.get("eval_batch_size", 128))
    sse_acc = 0.0
    n_acc = 0

    encoder = vae.encoder
    decoder = vae.decoder

    for i in range(0, X.shape[0], bs):
        j = min(X.shape[0], i + bs)
        xb = X[i:j]
        yb = Y[i:j]
        Ab = A[i:j] if A is not None else None

        enc_feed = _make_encoder_feed(encoder, xb, Ab)
        enc_out = encoder(enc_feed, training=False)
        if isinstance(enc_out, dict) and "z" in enc_out:
            z = enc_out["z"]
        elif isinstance(enc_out, (list, tuple)):
            z = enc_out[-1]
        else:
            z = enc_out

        z = _normalize_latent(z, centers)
        y_hat = decoder(z, training=False)  # (B,T,32) or (B,32)

        y_hat_t = tf.convert_to_tensor(y_hat)
        if len(y_hat_t.shape) == 2:
            y_hat_t = tf.reshape(y_hat_t, (int(y_hat_t.shape[0]), 1, int(y_hat_t.shape[-1])))

        y_pred_c = tf.gather(y_hat_t, indices=centers, axis=1)
        y_true_c = tf.gather(tf.convert_to_tensor(yb), indices=centers, axis=1)

        y_pred_flat = tf.reshape(y_pred_c, (-1, int(y_hat_t.shape[-1])))
        y_true_flat = tf.reshape(y_true_c, (-1, int(y_hat_t.shape[-1])))

        # Decode bits -> float for RMSE
        pred_float = np.asarray(tensor_to_float(y_pred_flat)).reshape(-1, 1)
        true_float = np.asarray(tensor_to_float(y_true_flat)).reshape(-1, 1)

        # Guard: if all-zero (shouldn't happen now), bail with NaN
        if np.std(true_float) <= 1e-12:
            print("[EVAL GUARD] Ground-truth columns are constant across the batch "
                  "(likely CSV parsing/padding). Returning NaN.")
            return float("nan")

        d = pred_float - true_float
        sse_acc += float(np.sum(d * d))
        n_acc += int(d.size)

        max_abs = float(np.max(np.abs(pred_float - true_float)))
        exact_frac = float(np.mean(np.isclose(pred_float, true_float, atol=1e-12)))
        print(f"[DEBUG] Eval max|pred-true|={max_abs:.6g}, exact_equal_frac={exact_frac:.3f}")

    rmse = float(np.sqrt(sse_acc / n_acc)) if n_acc > 0 else float("nan")
    return rmse

# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_one(config: dict, out_dir: str):
    random.seed(config.get("seed", 1337))
    np.random.seed(config.get("seed", 1337))
    tf.random.set_seed(config.get("seed", 1337))

    var = config["model_type"]
    _set_threads_and_memory(config)

    # Optional mixed precision
    if config.get("use_mixed_precision", False):
        try:
            from keras import mixed_precision
        except Exception:
            # Fallback if keras is standalone
            from keras import mixed_precision
        policy_name = config.get("mixed_precision_policy", "mixed_float16")
        mixed_precision.set_global_policy(policy_name)
        print(f"[INFO] Mixed precision ON (policy={policy_name})")

    clean_dir = config["data"]["clean_dir"]
    train_noise_dir = config["data"].get("train_noise_dir", config["data"]["noise_dir"])

    rf = int(config["receptive_field"])
    ber_limit = int(config["ber_limit"])
    ber_exact = config.get("ber_exact", None)
    print(f"[INFO] clean_dir={clean_dir}  train_noise_dir={train_noise_dir}  rf={rf}  ber≤{ber_limit}")

    # Build initial pair using TRUE bitfield path
    X, Y, _ = load_one_pair(clean_dir, train_noise_dir, ber_limit, rf, ber_exact=ber_exact)
    X, Y = _cap_windows(X, Y, int(config.get("max_train_windows", 256)))

    # Freeze original rf for all packing
    config["_rf0"] = int(rf)

    (X, Y), input_shape = _maybe_pack_superwindows(X, Y, input_shape=(config["_rf0"], 32), config=config, variant=var)

    # Force encoder builder to use the effective time length
    enc = config.setdefault("encoder", {})
    enc["input_shape"] = [int(config["receptive_field"]), 32]
    enc["input_length"] = int(config["receptive_field"])
    config["input_shape"] = [int(config["receptive_field"]), 32]

    # GNN adjacency
    A = _maybe_build_adjacency_batch(config, X)

    # Split (deterministic front/back for simplicity)
    val_split = float(config.get("val_split", 0.2))
    n = X.shape[0]

    if n <= 1:
        # For tiny datasets, use all windows for training and skip validation
        n_tr = n
        n_val = 0
    else:
        n_val = max(1, int(round(n * val_split)))
        n_tr = max(1, n - n_val)

    print(f"[INFO] Train/Val split: {n_tr}/{n_val} (val_split={val_split})")

    X_tr, X_val = X[:n_tr], X[n_tr:n_tr + n_val]
    Y_tr, Y_val = Y[:n_tr], Y[n_tr:n_tr + n_val]
    A_tr, A_val = (None, None) if A is None else (A[:n_tr], A[n_tr:n_tr + n_val])

    # Build + compile
    vae = build_vae(config)
    optimizer = _make_optimizer(config)
    vae.compile(
        optimizer=optimizer,
        run_eagerly=bool(config.get("run_eagerly", False)),
        jit_compile=bool(config.get("jit_compile", False)),
    )
    print("[INFO] VAE compiled.")

    # Prime shapes
    try:
        feed0 = _make_encoder_feed(vae.encoder, X_tr[:1], A_tr[:1] if A_tr is not None else None)
        _ = vae.encoder(feed0, training=False)
    except Exception:
        pass

    # Warmup (optional)
    _maybe_curriculum_warmup(vae, config, var)

    # Train
    bs = int(config.get("batch_size", 32))
    epochs = int(config.get("epochs", 30))
    cbs = _make_callbacks(out_dir)

    ds_tr = _make_tf_dataset(X_tr, Y_tr, A_tr, batch=bs, shuffle=True)
    ds_val = _make_tf_dataset(X_val, Y_val, A_val, batch=bs, shuffle=False)

    per_epoch_cur = config.get("train_curriculum", {}).get("per_epoch", False)
    if per_epoch_cur:
        print("[INFO] Using per-epoch curriculum (random file reload each epoch).")
        for ep in range(epochs):
            stage_bers = config.get("train_curriculum", {}).get("bers", [10, 20, 30])
            target_ber = stage_bers[min(ep % len(stage_bers), len(stage_bers)-1)]
            print(f"[CURRICULUM] epoch={ep} target_ber={target_ber} (cap ≤{ber_limit})")

            Xe, Ye, _ = load_one_pair(clean_dir, train_noise_dir, ber_limit, rf=config["_rf0"], ber_exact=target_ber)
            Xe, Ye = _cap_windows(Xe, Ye, int(config.get("max_train_windows", 256)))
            (Xe, Ye), _ = _maybe_pack_superwindows(Xe, Ye, input_shape=(config["_rf0"], 32), config=config, variant=var)
            Ae = _maybe_build_adjacency_batch(config, Xe) if (var in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn")) else None

            n_e = Xe.shape[0]
            if n_e <= 1:
                n_tr_e = n_e
                n_val_e = 0
            else:
                n_val_e = max(1, int(round(n_e * val_split)))
                n_tr_e = max(1, n_e - n_val_e)

            Xe_tr, Xe_val = Xe[:n_tr_e], Xe[n_tr_e:n_tr_e + n_val_e]
            Ye_tr, Ye_val = Ye[:n_tr_e], Ye[n_tr_e:n_tr_e + n_val_e]
            Ae_tr, Ae_val = (None, None) if Ae is None else (Ae[:n_tr_e], Ae[n_tr_e:n_tr_e + n_val_e])

            ds_tr_e = _make_tf_dataset(Xe_tr, Ye_tr, Ae_tr, batch=bs, shuffle=True)
            ds_val_e = _make_tf_dataset(Xe_val, Ye_val, Ae_val, batch=bs, shuffle=False)

            vae.fit(ds_tr_e, validation_data=ds_val_e, epochs=1, verbose=0)
        history = None
    else:
        history = vae.fit(ds_tr, validation_data=ds_val, epochs=epochs, callbacks=cbs, verbose=1)

    # Save
    model_dir = os.path.join(out_dir, "model")
    ensure_dirs(model_dir)
    try:
        vae.encoder.save(os.path.join(model_dir, "encoder.keras"))
        vae.decoder.save(os.path.join(model_dir, "decoder.keras"))
    except Exception as e:
        print(f"[WARN] .keras save failed ({e}); continuing with weights only. ")
    vae.encoder.save_weights(os.path.join(model_dir, "encoder.weights.h5"))
    vae.decoder.save_weights(os.path.join(model_dir, "decoder.weights.h5"))
    print("[SAVED] " + os.path.join(model_dir, "encoder.keras"))
    print("[SAVED] " + os.path.join(model_dir, "decoder.keras"))
    print("[SAVED] " + os.path.join(model_dir, "encoder.weights.h5"))
    print("[SAVED] " + os.path.join(model_dir, "decoder.weights.h5"))

    # Eval
    rmse = _single_run_rmse(vae, config, var)
    print(f"[RESULT] {var} RMSE (single-run): {rmse:.6f}")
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

    # New: knobs used by exp1_run_aoa_aoo.py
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
    # AoO-specific: superwindow packing
    parser.add_argument("--ao_k", type=int, default=None,
                        help="Number of superwindows (k) for attention AoO runs")
    parser.add_argument("--ao_stride", type=int, default=None,
                        help="Stride for superwindows; default = receptive_field")

    args = parser.parse_args()

    cfg_path = args.config
    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    # Merge with base.yaml *first*
    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    # Model type / variant name
    var = cfg.get("model_type") or variant_name(cfg_path)
    cfg["model_type"] = var

    # CLI overrides ---------------------------------------------------
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    if args.ber_exact is not None:
        cfg["ber_exact"] = int(args.ber_exact)
        # keep ber_limit consistent for logging/grouping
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
        # reasonable default: use same for train/test unless explicitly set
        d.setdefault("train_noise_dir", args.noise_dir)
        d.setdefault("test_noise_dir", args.noise_dir)

    if args.use_mixed_precision:
        try:
            from keras import mixed_precision
            mixed_precision.set_global_policy("mixed_float16")
            cfg.setdefault("performance", {})["mixed_precision"] = True
            print("[INFO] Mixed precision: mixed_float16")
        except Exception as e:
            print(f"[WARN] Could not enable mixed precision: {e}")

    # AoO / superwindow override -------------------------------------
    if args.ao_k is not None:
        ao_k = int(args.ao_k)
        ao_stride = int(args.ao_stride) if args.ao_stride is not None else int(cfg.get("receptive_field", 33))

        cfg["use_superwindow_packing"] = True
        sw = cfg.setdefault("attn_superwindow", {})
        sw["num_windows"] = ao_k
        sw["stride"] = ao_stride

        # Keep architecture selector clean:
        base_model_type = cfg["model_type"]  # e.g., "cnn_attn" or "gnn_attn"

        # Use this ONLY for output dir + logging:
        suffix = f"_swx{ao_k}_s{ao_stride}"
        cfg["_run_name"] = base_model_type + suffix
    else:
        cfg["_run_name"] = cfg["model_type"]


    # Paths -----------------------------------------------------------
    cfg.setdefault("paths", {}).setdefault("out_root", os.path.join("results", "exp1"))
    out_root = cfg["paths"]["out_root"]
    out_dir = os.path.join(out_root, cfg["_run_name"])
    ensure_dirs(out_dir)

    print(f"[INFO] Running Experiment 1 variant: {cfg['_run_name']}")

    # Train + eval ----------------------------------------------------
    rmse, _ = train_one(cfg, out_dir)

    # results logs (write both rmse_single and rmse for compatibility)
    ensure_dirs("results")
    now_ts = datetime.now().isoformat(timespec="seconds")

    # Figure out effective BER
    ber_limit = cfg.get("ber_exact", cfg.get("ber_limit", None))
    rf_val = cfg.get("receptive_field", "")

    row = {
        "timestamp": now_ts,
        "variant": cfg["_run_name"],
        "model_type": cfg.get("model_type", ""),
        "receptive_field": rf_val,
        "ber_limit": ber_limit,
        "rmse_single": rmse,
        "rmse": rmse,
    }

    # Global log (append)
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

    # Per-variant log (append, NOT overwrite) for AoA/AoO harvesting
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
