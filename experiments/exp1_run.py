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
    tf.config.threading.set_intra_op_parallelism_threads(intra)
    tf.config.threading.set_inter_op_parallelism_threads(inter)

    # GPU VRAM cap (MB). If you set a cap, DO NOT enable memory growth.
    gpu_limit_mb = int(os.environ.get("GPU_MEMORY_LIMIT_MB", config.get("gpu_memory_limit_mb", 6144)))
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=gpu_limit_mb)]
            )
            logical = tf.config.list_logical_devices("GPU")
            print(f"[INFO] Using GPU {logical[0].name} with VRAM cap = {gpu_limit_mb} MB")
        except Exception as e:
            print(f"[WARN] Could not set GPU memory cap ({gpu_limit_mb} MB): {e}")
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

# ----------------------------
# Training / Eval
# ----------------------------
def train_one(config, out_dir):
    # Configure runtime BEFORE any tf tensors/models are created
    configure_runtime(config)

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
    if X.shape[0] > max_windows:
        X = X[:max_windows]
        Y = Y[:max_windows]
        y_bits_flat = y_bits_flat[:max_windows]
        print(f"[INFO] Window cap applied: {max_windows} (from {X.shape[0]})")

    # Build VAE
    vae = build_vae(config)
    # Use tf.keras Adam; if mixed precision is on, Keras will wrap with loss scaling.
    opt = tf.keras.optimizers.Adam(learning_rate=1e-3, clipvalue=0.01)
    vae.compile(optimizer=opt)

    # Train
    es = tf.keras.callbacks.EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    history = vae.fit(
        X, Y,
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        callbacks=[es],
        verbose=1,
    )

    # Save encoder/decoder
    model_dir = os.path.join(out_dir, "model")
    ensure_dirs(model_dir)
    vae.encoder.save(os.path.join(model_dir, "encoder.keras"))
    vae.decoder.save(os.path.join(model_dir, "decoder.keras"))

    # Predict and evaluate center frame vs clean target (float RMSE)
    y_pred_full = vae(X, training=False)           # (N, rf, 32)
    center_idx = rf // 2
    y_pred_center = y_pred_full[:, center_idx, :]  # (N, 32)

    target_float = tensor_to_float(y_bits_flat)    # (N,)
    pred_float = tensor_to_float(y_pred_center)    # (N,)
    rmse = tf.sqrt(tf.reduce_mean(tf.square(target_float - pred_float))).numpy().item()

    # Plot & save
    plots_dir = os.path.join(out_dir, "plots")
    ensure_dirs(plots_dir)
    plot_scatter_time_series(target_float.numpy(), pred_float.numpy(), label="Latitude")
    save_plot(os.path.join(plots_dir, f"denoise_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))

    # Cleanup to release memory before next run
    del X, Y, y_bits_flat, y_pred_full, y_pred_center, history, vae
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

    # Derived paths
    var = variant_name(config["model_type"])
    out_root = config["paths"]["out_root"]
    out_dir = os.path.join(out_root, var)
    ensure_dirs(out_dir, os.path.join(out_dir, "logs"))

    # Train & eval
    print(f"[INFO] Running Experiment 1 variant: {var}")
    rmse = train_one(config, out_dir)
    print(f"[RESULT] {var} RMSE: {rmse:.6f}")

    # Logging
    global_log = os.path.join("results", "eval_log.csv")
    log_result_csv(global_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    per_log = os.path.join(out_dir, "eval.csv")
    log_result_csv(per_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    print(f"[LOGGED] {global_log}")
    print(f"[LOGGED] {per_log}")

if __name__ == "__main__":
    main()

