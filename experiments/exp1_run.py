# experiments/exp1_run.py
# ----------------------------------------------------------------------
# Lightweight stdlib setup + repo path
# ----------------------------------------------------------------------
import os, sys

# Ensure repo root is importable when run as a script
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ----------------------------
# Standard imports
# ----------------------------
import re
import gzip
import yaml
import argparse
import random
import pandas as pd
import numpy as np
from datetime import datetime
import gc

import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt

import tensorflow as tf

# ----------------------------
# Repo modules
# ----------------------------
from models.vae_builder import build_vae
from models.vae_model import VAE
from models.sampling import Sampling
from data_processing.preprocess import reformat_lat_only_bitmaps, create_rolling_tensor
from data_processing.bit_utils import tensor_to_float
from utils.logger import log_result_csv
from utils.visualization import plot_scatter_time_series
from utils.attn_superwindow import pack_superwindows_dataset
from models.callbacks import build_callbacks
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency

# ----------------------------
# Helpers
# ----------------------------
def deep_update(base: dict, upd: dict) -> dict:
    """Deep merge dict 'upd' into 'base' (in place) and return base."""
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def variant_name(model_type: str) -> str:
    mapping = {
        "cnn": "cnn",
        "cnn_attn": "cnn_attn",
        "cnn_gnn": "cnn_gnn",
        "cnn_gnn_attn": "cnn_gnn_attn",
        "gnn": "gnn",
        "gnn_attn": "gnn_attn",
    }
    if model_type not in mapping:
        raise ValueError(f"Unknown model_type: {model_type}")
    return mapping[model_type]

def configure_runtime(config: dict):
    """
    Configure GPU VRAM cap (if available), mixed precision (optional),
    and CPU threading. Must be called BEFORE building any model / tensors.
    """
    # CPU threading (tune to your node)
    intra = int(os.environ.get("TF_NUM_INTRAOP_THREADS", config.get("cpu_intra_threads", 8)))
    inter = int(os.environ.get("TF_NUM_INTEROP_THREADS", config.get("cpu_inter_threads", 8)))
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
        print(f"[INFO] Threads set: intra={intra} inter={inter}")
    except RuntimeError as e:
        print(f"[WARN] Threading already initialized; skipping set_intra/inter ({e})")

    # GPU VRAM cap (MB). If you set a cap, DO NOT enable memory growth.
    gpu_limit_mb = int(os.environ.get("GPU_MEMORY_LIMIT_MB", config.get("gpu_memory_limit_mb", 6144)))
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=gpu_limit_mb)]
            )
            print(f"[INFO] VRAM cap = {gpu_limit_mb} MB")
        except RuntimeError as e:
            print(f"[WARN] GPU already initialized; cannot set VRAM cap now ({e})")
    else:
        print("[INFO] No GPU detected; running on CPU.")

    # Optional: mixed precision (off by default)
    if bool(config.get("use_mixed_precision", False)):
        try:
            from tensorflow.keras import mixed_precision
            mixed_precision.set_global_policy("mixed_float16")
            print("[INFO] Mixed precision enabled: mixed_float16")
        except Exception as e:
            print(f"[WARN] Could not enable mixed precision: {e}")

def load_one_pair(clean_dir, noise_dir, ber_limit, receptive_field):
    """
    Load a single (noisy, clean) pair, preprocess to tensors.
    Returns:
      X:  (N, rf, 32) rolling windows of noisy bits
      Y:  (N, rf, 32) rolling windows of clean bits (supervision)
      y_bits_flat: (N, 32) clean bits per timestep (for center-frame float eval)
    """
    # Path guards (fail fast)
    for p in (clean_dir, noise_dir):
        if not os.path.isdir(p):
            raise FileNotFoundError(f"[CONFIG] Missing directory: {p}")

    valid = [
        f for f in os.listdir(noise_dir)
        if re.search(r'BER\d{2}\.gz$', f) and int(f[-8:-3].replace("BER", "")) <= ber_limit
    ]
    if not valid:
        raise FileNotFoundError(f"No noise files ≤ ber_limit ({ber_limit}) found in {noise_dir}.")

    chosen = random.choice(valid)
    base = chosen.split(".csv")[0]
    print(f"[INFO] Selected noise file: {chosen}")

    with gzip.open(os.path.join(noise_dir, chosen), "rt") as fn:
        noisy_df = pd.read_csv(fn)

    clean_match = next((f for f in os.listdir(clean_dir) if f.startswith(base)), None)
    if not clean_match:
        raise FileNotFoundError(f"No matching clean file for {base} in {clean_dir}")

    with gzip.open(os.path.join(clean_dir, clean_match), "rt") as fc:
        clean_df = pd.read_csv(fc)

    X, y_bits_flat = reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field)
    # Build Y windows to match decoder output shape
    y_bits_df = pd.DataFrame(y_bits_flat.numpy(), columns=[f"bit_{i}" for i in range(32)])
    Y = create_rolling_tensor(y_bits_df, receptive_field)
    return X, Y, y_bits_flat

def save_plot(path):
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")

def _maybe_pack_superwindows(X, Y, input_shape, config, variant: str):
    """
    Optionally pack (X,Y) windows into superwindows.

    Apples-to-apples switch:
      - If config['use_superwindow_packing'] is True, pack for ALL variants.
      - Otherwise, pack only if attention is requested.
    Returns: (X_sw, Y_sw), new_input_shape
    """
    attn_on   = config.get("use_cross_attention", False) or ("attn" in (variant or "").lower())
    pack_all  = bool(config.get("use_superwindow_packing", False))
    use_pack  = pack_all or attn_on
    if not use_pack:
        return (X, Y), input_shape

    sw_cfg   = config.get("attn_superwindow", {})
    base_T   = int(input_shape[0])
    bit_dim  = int(input_shape[1])
    k        = int(sw_cfg.get("num_windows", 4))
    stride   = int(sw_cfg.get("stride", base_T))
    label_at = sw_cfg.get("label_mode", "center")
    pad_mode = sw_cfg.get("pad_mode", "drop")

    # Pack superwindows (arrays in, arrays out)
    (X_sw, Y_sw), new_T = pack_superwindows_dataset(
        (X, Y),
        window_len=base_T,
        num_windows=k,
        stride=stride,
        label_mode=label_at,
        pad_mode=pad_mode,
    )

    # Stash meta for downstream eval
    config["_sw_meta"] = {
        "base_T": base_T,
        "bit_dim": bit_dim,
        "k": k,
        "stride": stride,
        "label_mode": label_at,
        "pad_mode": pad_mode,
        "new_T": new_T,
    }

    return (X_sw, Y_sw), (new_T, bit_dim)

def _propagate_input_shapes(config: dict, T: int, F: int):
    """
    Make sure any likely shape fields reflect the (possibly superwindowed) length.
    NOTE: Do NOT modify gnn_input_shape here; that is (T-1, 35, 35) and is set
    after we build the inter-layer adjacency from data.
    """
    config["receptive_field"] = T
    # Top-level common keys
    config["input_shape"] = [T, F]
    if "cnn_input_shape" in config:
        config["cnn_input_shape"] = [T, F]

    # Nested dicts that sometimes carry shapes
    for block in ("model", "encoder", "decoder"):
        if isinstance(config.get(block), dict):
            if "input_shape" in config[block]:
                config[block]["input_shape"] = [T, F]
            if "cnn_input_shape" in config[block]:
                config[block]["cnn_input_shape"] = [T, F]
    # intentionally no writes to *.gnn_input_shape here

def _make_feed(encoder_model: tf.keras.Model, X, A=None):
    """
    Build a feed object matching the encoder's declared input names/order.
    Supports:
      - single input ('x_in' or 'inp_bits')
      - dual inputs ('x_in'/'inp_bits' + 'adj_in'/'inp_adj')
    """
    input_tensors = list(encoder_model.inputs) if isinstance(encoder_model.inputs, (list, tuple)) else [encoder_model.inputs]
    names = []
    for t in input_tensors:
        nm = t.name.split(":")[0].split("/")[-1]  # '.../x_in:0' -> 'x_in'
        names.append(nm)

    # Map known aliases to actual arrays
    bag = {
        "x_in": X,
        "inp_bits": X,
        "adj_in": A,
        "inp_adj": A,
    }

    # If only one input: return that directly
    if len(names) == 1:
        key = names[0]
        if bag.get(key) is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        return bag[key]

    # Multiple inputs: return a list in the same order
    feed = []
    for key in names:
        if bag.get(key) is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        feed.append(bag[key])
    return feed

def _evaluate_rmse_attention_centers(vae, X, A, Y, config):
    """
    Evaluate RMSE at subwindow centers (avoids unlabeled gaps).
    """
    meta = config.get("_sw_meta", None)
    if meta is None:
        return None  # fallback to global center upstream

    base_T = int(meta["base_T"])
    k      = int(meta["k"])
    stride = int(meta["stride"])
    new_T  = int(meta["new_T"])

    centers = [j * stride + (base_T // 2) for j in range(k)]
    centers = [c for c in centers if 0 <= c < new_T]
    if not centers:
        return None

    feed = _make_feed(vae.encoder, X, A)
    y_pred_full = vae(feed, training=False)             # tf.Tensor (N, new_T, 32)
    y_true_full = tf.convert_to_tensor(Y)               # ensure tf.Tensor

    y_pred_c = tf.gather(y_pred_full, indices=centers, axis=1)  # (N, k, 32)
    y_true_c = tf.gather(y_true_full, indices=centers, axis=1)  # (N, k, 32)

    y_pred_flat = tf.reshape(y_pred_c, (-1, 32))
    y_true_flat = tf.reshape(y_true_c, (-1, 32))

    pred_float   = tensor_to_float(y_pred_flat).numpy()
    target_float = tensor_to_float(y_true_flat).numpy()
    rmse = float(np.sqrt(np.mean((target_float - pred_float) ** 2)))
    return rmse, target_float, pred_float

def _idx_take(arr, idx):
    if arr is None:
        return None
    if isinstance(arr, tf.Tensor):
        return tf.gather(arr, tf.convert_to_tensor(idx, dtype=tf.int32), axis=0)
    return arr[idx]

def _train_val_split(X, Y, A, val_split: float, seed: int):
    """
    Deterministic sample split across X/Y/(optional)A by first axis.
    Returns (X_tr, Y_tr, A_tr), (X_va, Y_va, A_va)
    """
    n = int(X.shape[0])
    # Guarantee at least 1 validation sample if n>0
    val_n = max(1, int(round(n * float(val_split)))) if n > 0 else 0
    rng = np.random.RandomState(int(seed))
    perm = rng.permutation(n) if n > 0 else np.array([], dtype=int)
    val_idx = perm[:val_n] if n > 0 else []
    tr_idx  = perm[val_n:] if n > 0 else []

    X_tr, X_va = _idx_take(X, tr_idx), _idx_take(X, val_idx)
    Y_tr, Y_va = _idx_take(Y, tr_idx), _idx_take(Y, val_idx)
    A_tr, A_va = _idx_take(A, tr_idx), _idx_take(A, val_idx)
    return (X_tr, Y_tr, A_tr), (X_va, Y_va, A_va)

# ----------------------------
# Optimizer factory (fair LR)
# ----------------------------
def _make_optimizer(config: dict, use_attn: bool):
    # Apples-to-apples: single LR default for all variants
    lr = float(config.get("learning_rate", 1e-3))
    clipnorm = float(config.get("clipnorm", 1.0))

    # Prefer AdamW if available; fall back to Adam
    opt = None
    wd = float(config.get("weight_decay", 1e-4))
    for path in ("AdamW", "experimental.AdamW", "legacy.Adam"):
        try:
            if path == "AdamW":
                opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd, clipnorm=clipnorm)
                break
            elif path == "experimental.AdamW":
                opt = tf.keras.optimizers.experimental.AdamW(learning_rate=lr, weight_decay=wd, clipnorm=clipnorm)
                break
            elif path == "legacy.Adam":
                # No weight decay available here
                opt = tf.keras.optimizers.legacy.Adam(learning_rate=lr, clipnorm=clipnorm)
                break
        except Exception:
            continue

    if opt is None:
        # Very old TF; last-ditch fallback
        opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)

    return opt

# ----------------------------
# Training / Eval
# ----------------------------
def train_one(config, out_dir):
    # Configure runtime BEFORE any tf tensors/models are created
    configure_runtime(config)

    # Fairness defaults
    config.setdefault("align_timelines_tminus1", True)     # let encoder trim CNN to T-1
    config.setdefault("use_superwindow_packing", False)    # explicit control; off by default
    config.setdefault("val_split", 0.2)                    # shared validation fraction
    config.setdefault("seed", 1337)

    # Set seeds
    set_seeds(config.get("seed", 1337))

    # Data
    clean_dir = config["data"]["clean_dir"]
    noise_dir = config["data"]["noise_dir"]
    ber_limit = config["ber_limit"]
    rf = config["receptive_field"]

    print(f"[INFO] clean_dir={clean_dir}  noise_dir={noise_dir}  rf={rf}  ber≤{ber_limit}")
    X, Y, y_bits_flat = load_one_pair(clean_dir, noise_dir, ber_limit, rf)

    # Optional cap to keep runs light/robust (edit in base.yaml)
    max_windows = int(config.get("max_train_windows", 256))
    orig_n = int(X.shape[0])
    if orig_n > max_windows:
        X = X[:max_windows]
        Y = Y[:max_windows]
        y_bits_flat = y_bits_flat[:max_windows]
        print(f"[INFO] Window cap applied: {max_windows} (from {orig_n})")

    # ----------------------------
    # PACK FIRST (if attention or global), then adjust shapes
    # ----------------------------
    var = variant_name(config["model_type"])
    (X, Y), new_input_shape = _maybe_pack_superwindows(
        X, Y, input_shape=(rf, 32), config=config, variant=var
    )
    new_T, bit_dim = int(new_input_shape[0]), int(new_input_shape[1])
    if new_T != rf:
        _propagate_input_shapes(config, new_T, bit_dim)
        rf = new_T

    # ----------------------------
    # Build adjacency on the FINAL (possibly packed) X
    # ----------------------------
    use_gnn = config["model_type"] in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn")
    A = None
    if use_gnn:
        adj_cfg = config.get("adjacency", {})
        cfg = AdjacencyConfig(
            bit_order=adj_cfg.get("bit_order", "msb_first"),
            add_identity_for_unchanged=bool(adj_cfg.get("add_identity_for_unchanged", True)),
            bucket_persistence=float(adj_cfg.get("bucket_persistence", 1.0)),
            dtype=np.dtype(config.get("adjacency_dtype", "float32")),
        )
        A = build_interlayer_adjacency(X, cfg=cfg)
        print(f"[INFO] Built inter-layer adjacency A with shape {A.shape} and dtype {A.dtype}")
        # Provide encoder gnn input shape
        enc_cfg = config.setdefault("encoder", {})
        enc_cfg["gnn_input_shape"] = list(A.shape[1:])
        print(f"[INFO] encoder.gnn_input_shape set to {enc_cfg['gnn_input_shape']}")

    # ----------------------------
    # Train/Val split (on packed arrays so val can't disappear)
    # ----------------------------
    val_split = float(config.get("val_split", 0.2))
    seed = int(config.get("seed", 1337))
    (X_tr, Y_tr, A_tr), (X_va, Y_va, A_va) = _train_val_split(X, Y, A, val_split, seed)
    n_tr = int(X_tr.shape[0]) if X_tr is not None else 0
    n_va = int(X_va.shape[0]) if X_va is not None else 0
    print(f"[INFO] Train/Val split: {n_tr}/{n_va} (val_split={val_split})")

    # Build VAE
    vae = build_vae(config)
    use_attn = config.get("use_cross_attention", False) or ("attn" in var.lower())
    opt = _make_optimizer(config, use_attn=use_attn)
    vae.compile(optimizer=opt)

    # Build the correct feeds for this encoder
    train_inputs = _make_feed(vae.encoder, X_tr, A_tr)
    has_val = n_va > 0
    val_inputs = _make_feed(vae.encoder, X_va, A_va) if has_val else None

    # Callbacks (rich stack with LR schedule, TB, checkpoints, gate tracking)
    run_dir = os.path.join(out_dir)  # per-variant directory
    ensure_dirs(run_dir, os.path.join(run_dir, "ckpt"), os.path.join(run_dir, "tb"))

    # Monitor: if no val, fall back to training loss
    requested_monitor = str(config.get("monitor", "val_loss"))
    monitor = "loss" if not has_val or requested_monitor.startswith("val_") and not has_val else requested_monitor
    mode = str(config.get("monitor_mode", "min"))
    patience = int(config.get("early_stop_patience", 10))

    # Only CNN+GNN variants expose these gates; avoid referencing them elsewhere
    if config["model_type"] in ("cnn_gnn", "cnn_gnn_attn"):
        gate_names = ["gate_gnn_seq"] + (["gate_fused_vec"] if use_attn else [])
    else:
        gate_names = []

    cbs = build_callbacks(
        run_dir=run_dir,
        monitor=monitor,
        mode=mode,
        patience=patience,
        save_best=True,
        tensorboard=True,
        log_lr=True,
        gate_names=gate_names,
    )

    # Optional: add ReduceLROnPlateau (uniform policy for all variants)
    lp_cfg = config.get("lr_plateau", {})
    if bool(lp_cfg.get("enabled", True)):
        cbs.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor,
                mode=mode,
                factor=float(lp_cfg.get("factor", 0.5)),
                patience=int(lp_cfg.get("patience", 1)),
                min_lr=float(lp_cfg.get("min_lr", 1e-5)),
                verbose=1,
            )
        )

    # Train (with or without validation)
    history = vae.fit(
        train_inputs, Y_tr,
        validation_data=(val_inputs, Y_va) if has_val else None,
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        callbacks=cbs,
        verbose=1,
        shuffle=True,
    )

    # Save encoder/decoder
    model_dir = os.path.join(out_dir, "model")
    ensure_dirs(model_dir)
    vae.encoder.save(os.path.join(model_dir, "encoder.keras"))
    vae.decoder.save(os.path.join(model_dir, "decoder.keras"))

    # ----------------------------
    # Evaluate RMSE (prefer validation, otherwise train)
    # ----------------------------
    X_eval, Y_eval, A_eval = (X_va, Y_va, A_va) if has_val else (X_tr, Y_tr, A_tr)

    if use_attn or bool(config.get("use_superwindow_packing", False)):
        res = _evaluate_rmse_attention_centers(vae, X_eval, A_eval, Y_eval, config)
        if res is not None:
            rmse, target_float, pred_float = res
        else:
            feed = _make_feed(vae.encoder, X_eval, A_eval)
            y_pred_full = vae(feed, training=False)
            center_idx = rf // 2
            y_pred_center = y_pred_full[:, center_idx, :]
            y_true_center = tf.convert_to_tensor(Y_eval)[:, center_idx, :]
            target_float = tensor_to_float(y_true_center).numpy()
            pred_float   = tensor_to_float(y_pred_center).numpy()
            rmse = float(np.sqrt(np.mean((target_float - pred_float) ** 2)))
    else:
        # Non-attention baseline: center of the window
        feed = _make_feed(vae.encoder, X_eval, A_eval)
        y_pred_full = vae(feed, training=False)   # (N, rf, 32)
        center_idx = rf // 2
        y_pred_center = y_pred_full[:, center_idx, :]     # (N, 32)
        y_true_center = Y_eval[:, center_idx, :]          # (N, 32)
        target_float = tensor_to_float(y_true_center).numpy()
        pred_float   = tensor_to_float(y_pred_center).numpy()
        rmse = float(np.sqrt(np.mean((target_float - pred_float) ** 2)))

    # Plot & save (handles either attention or not)
    plots_dir = os.path.join(out_dir, "plots")
    ensure_dirs(plots_dir)
    plot_scatter_time_series(target_float, pred_float, label="Latitude")
    save_plot(os.path.join(plots_dir, f"denoise_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))

    # Cleanup to release memory before next run
    del X, Y, y_bits_flat, history, vae, X_tr, Y_tr
    if X_va is not None:
        del X_va, Y_va
    if A is not None:
        del A
    if A_tr is not None:
        del A_tr
    if A_va is not None:
        del A_va
    gc.collect()
    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass

    return rmse

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Experiment 1 runner (encoder comparison)")
    parser.add_argument("--config", required=True, help="Path to variant YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    # Optional quick overrides
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--batch_size", type=int, help="Override batch size")
    parser.add_argument("--model_type", type=str, help="Override model type")
    parser.add_argument("--latent_dim", type=int, help="Override latent dim")
    parser.add_argument("--beta", type=float, help="Override beta")
    # Optional runtime/data overrides
    parser.add_argument("--clean_dir", type=str, help="Override clean_dir")
    parser.add_argument("--noise_dir", type=str, help="Override noise_dir")
    parser.add_argument("--gpu_memory_limit_mb", type=int, help="Cap GPU VRAM (MB)")
    parser.add_argument("--max_train_windows", type=int, help="Limit training windows for memory")
    parser.add_argument("--use_mixed_precision", action="store_true", help="Enable mixed_float16")

    # Apples-to-oranges flags (attention-only longer context)
    parser.add_argument("--ao_k", type=int,
                        help="Apples-to-oranges: number of superwindows for ATTENTION variants only")
    parser.add_argument("--ao_stride", type=int,
                        help="Apples-to-oranges: stride between windows (default = base receptive field)")

    args = parser.parse_args()

    # Load base + variant, deep-merge
    cfg_dir = os.path.dirname(args.config)
    base_path = os.path.join(cfg_dir, "base.yaml")
    base_cfg = load_yaml(base_path)
    var_cfg = load_yaml(args.config)
    config = deep_update(base_cfg, var_cfg)

    # Apply CLI overrides if provided
    if args.epochs is not None: config["epochs"] = args.epochs
    if args.batch_size is not None: config["batch_size"] = args.batch_size
    if args.model_type is not None: config["model_type"] = args.model_type
    if args.latent_dim is not None: config["latent_dim"] = args.latent_dim
    if args.beta is not None: config["beta"] = args.beta
    if args.clean_dir is not None: config["data"]["clean_dir"] = args.clean_dir
    if args.noise_dir is not None: config["data"]["noise_dir"] = args.noise_dir
    if args.gpu_memory_limit_mb is not None: config["gpu_memory_limit_mb"] = args.gpu_memory_limit_mb
    if args.max_train_windows is not None: config["max_train_windows"] = args.max_train_windows
    if args.use_mixed_precision: config["use_mixed_precision"] = True

    # ---- Apples-to-oranges attention context handling ----
    # Only meaningful for attention variants; ignored otherwise.
    model_type = config.get("model_type", "")
    if args.ao_k is not None:
        if "attn" in model_type:
            sw = config.setdefault("attn_superwindow", {})
            sw["num_windows"] = int(args.ao_k)
            base_rf = int(config.get("receptive_field", 33))
            sw["stride"] = int(args.ao_stride) if args.ao_stride else base_rf
            # Tag outputs so AoA and AoO don't collide
            config["_ao_suffix"] = f"_swx{sw['num_windows']}_s{sw['stride']}"
            print(f"[INFO] AoO enabled for attention variant: k={sw['num_windows']} stride={sw['stride']}")
        else:
            print("[WARN] --ao_k provided but model is not an attention variant; ignoring AoO flags.")

    # Derived paths
    var = variant_name(config["model_type"])
    out_root = config["paths"]["out_root"]
    ao_suffix = config.get("_ao_suffix", "")
    var_with_suffix = var + ao_suffix
    out_dir = os.path.join(out_root, var_with_suffix)
    ensure_dirs(out_dir, os.path.join(out_dir, "logs"))

    # Train & eval
    print(f"[INFO] Running Experiment 1 variant: {var_with_suffix}")
    rmse = train_one(config, out_dir)
    print(f"[RESULT] {var_with_suffix} RMSE: {rmse:.6f}")

    # Logging
    global_log = os.path.join("results", "eval_log.csv")
    log_result_csv(global_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    per_log = os.path.join(out_dir, "eval.csv")
    log_result_csv(per_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    print(f"[LOGGED] {global_log}")
    print(f"[LOGGED] {per_log}")

if __name__ == "__main__":
    main()
    
