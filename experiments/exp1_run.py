# experiments/exp1_run.py
# ----------------------------------------------------------------------
# Experiment 1 single-variant runner
#  - Robust pairing of noisy files (<event>..._BERxx.*) to clean files
#  - Supports .csv / .csv.gz / .gz / .gv as CSV-like sources
#  - Optional exact BER selection (--ber_exact) with graceful fallbacks
#  - Exposes helpers used by other orchestrators:
#       deep_update, load_yaml, ensure_dirs, variant_name, train_one
#  - Attention superwindow packing via _maybe_pack_superwindows
#  - Post-train benchmark (no retrain) across BER {10,20,30,40} with N reps
#  - Optional BER curriculum warmup (low → high BER) before main training
#  - Safe saving with save_traces=True (no Lambda cloning)
#  - **NEW**: OOM-safe batched evaluation + per-batch adjacency for GNNs
# ----------------------------------------------------------------------

import os, sys, json, re, gzip, yaml, argparse, random, gc
from datetime import datetime
from typing import Tuple, Optional, List, Dict, Any

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless plotting
import matplotlib.pyplot as plt

import tensorflow as tf

# Ensure repo root is importable when run as a script
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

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
# Public helpers (used by other scripts)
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

# ----------------------------
# File helpers (robust BER pairing)
# ----------------------------
ALLOWED_EXTS = (".csv.gz", ".csv", ".gz", ".gv")

def _read_table_any(path: str) -> pd.DataFrame:
    """
    Read CSV-like table regardless of extension (.csv, .csv.gz, .gz, .gv).
    Treats .gv as CSV text. Raises with a helpful message on failure.
    """
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt") as f:
                return pd.read_csv(f)
        else:
            with open(path, "r") as f:
                return pd.read_csv(f)
    except Exception as e:
        raise RuntimeError(f"Failed to read table from {path}: {e}")

def _extract_ber_from_filename(fname: str) -> Optional[int]:
    """Extract BER from names like ..._BER10.* (returns int or None)."""
    m = re.search(r'BER(\d+)(?=[^/]*$)', fname)
    return int(m.group(1)) if m else None

def _derive_clean_prefixes(noise_name: str) -> List[str]:
    """
    Build candidate prefixes for the clean file from a noise filename.
    Strips extension, '_BERxx' and optional '_uniform'/'_mixed'/'_burst' modifiers,
    normalizes trailing '.csv' variants.
    """
    # strip one of the known extensions
    root = re.sub(r'\.(csv\.gz|csv|gz|gv)$', '', noise_name)

    # drop _BERxx and anything after
    root_no_ber = re.sub(r'_BER\d+.*$', '', root)

    # normalize modifiers to .csv where applicable (add 'burst' here)
    demod = re.sub(r'(?:\.csv)?_(uniform|mixed|burst)$', '.csv', root_no_ber)

    prefixes = []
    prefixes.append(root_no_ber)            # e.g., ..._1600.csv_burst
    if demod != root_no_ber:
        prefixes.append(demod)              # e.g., ..._1600.csv
    if demod.endswith(".csv"):
        prefixes.append(demod[:-4])         # e.g., ..._1600
    conservative = re.sub(r'(\.csv)?(_uniform|_mixed|_burst)?$', '', root_no_ber)
    if conservative not in prefixes:
        prefixes.append(conservative)

    # de-dup keep order
    seen, out = set(), []
    for p in prefixes:
        if p not in seen:
            out.append(p); seen.add(p)
    return out

def _pick_best_by_ext(matches: List[str]) -> str:
    """Prefer .csv.gz > .gz > .csv > .gv when multiple clean matches exist."""
    priority = {".csv.gz": 0, ".gz": 1, ".csv": 2, ".gv": 3}
    def score(name: str) -> int:
        for ext, pr in priority.items():
            if name.endswith(ext):
                return pr
        return 99
    return sorted(matches, key=score)[0]

def _find_clean_counterpart(clean_dir: str, noise_name: str) -> str:
    """
    Locate the clean file corresponding to a noise file by trying multiple prefixes.
    """
    candidates = os.listdir(clean_dir)
    prefixes = _derive_clean_prefixes(noise_name)

    # 1) Try only allowed extensions
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref) and f.endswith(ALLOWED_EXTS)]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)

    # 2) Fall back to ANY extension that startswith the prefix
    for pref in prefixes:
        matches = [f for f in candidates if f.startswith(pref)]
        if matches:
            best = _pick_best_by_ext(matches)
            return os.path.join(clean_dir, best)

    # 3) Helpful error: show a few nearby names
    stem = re.sub(r'\.(csv\.gz|csv|gz|gv)$', '', noise_name)
    stem = re.sub(r'_BER\d+.*$', '', stem)
    nearby = [f for f in candidates if stem in f]
    hint = "\n  - " + "\n  - ".join(sorted(nearby)[:10]) if nearby else " (no similar names found)"
    raise FileNotFoundError(
        "No matching clean file for noise '{0}'. Tried prefixes:\n  {1}\nLooked in: {2}\nNearby in clean dir:{3}"
        .format(noise_name, ", ".join(prefixes), clean_dir, hint)
    )

def load_one_pair(clean_dir, noise_dir, ber_limit, receptive_field, ber_exact=None):
    """
    Load a single (noisy, clean) pair, preprocess to tensors.

    Supports noise filenames like <event>_..._BER<percent>.(gv|csv|csv.gz|gz).
    If ber_exact is provided (e.g., 10/20/30/40), tries exact; if not present:
      fallback 1: largest BER ≤ target; if none,
      fallback 2: nearest BER overall.
    """
    # Path guards (fail fast)
    for p in (clean_dir, noise_dir):
        if not os.path.isdir(p):
            raise FileNotFoundError(f"[CONFIG] Missing directory: {p}")

    files = [f for f in os.listdir(noise_dir) if f.endswith(ALLOWED_EXTS)]
    avail = [(f, _extract_ber_from_filename(f)) for f in files]
    avail = [(f, b) for (f, b) in avail if b is not None]

    if not avail:
        raise FileNotFoundError(
            f"No files with a BER token found in {noise_dir}. "
            f"Expected pattern like <event>_BER40.gv / .gz / .csv(.gz)"
        )

    picked_desc = ""
    if ber_exact is not None:
        target = int(ber_exact)
        exact = [f for (f, b) in avail if b == target]
        if exact:
            valid = exact
            picked_desc = f"=={target}"
        else:
            leq = [(f, b) for (f, b) in avail if b <= target]
            if leq:
                best_b = max(b for (_, b) in leq)
                valid = [f for (f, b) in leq if b == best_b]
                picked_desc = f"fallback ≤{target} (picked {best_b})"
            else:
                closest_b = min((b for (_, b) in avail), key=lambda b: abs(b - target))
                valid = [f for (f, b) in avail if b == closest_b]
                picked_desc = f"fallback nearest to {target} (picked {closest_b})"
    else:
        limit = int(ber_limit)
        valid = [f for (f, b) in avail if b <= limit]
        if not valid:
            min_b = min(b for (_, b) in avail)
            valid = [f for (f, b) in avail if b == min_b]
            picked_desc = f"(none ≤{limit}; picked {min_b})"
        else:
            picked_desc = f"≤{limit}"

    if not valid:
        raise FileNotFoundError(f"No noise files matching BER {picked_desc or 'criteria'} found in {noise_dir}.")

    chosen = random.choice(valid)

    print(f"[INFO] Selected noise file: {chosen} (mode {picked_desc})")

    noisy_path = os.path.join(noise_dir, chosen)
    noisy_df = _read_table_any(noisy_path)

    # find paired clean by smart prefixing
    clean_path = _find_clean_counterpart(clean_dir, chosen)
    print(f"[INFO] Paired clean file: {os.path.basename(clean_path)}")
    clean_df = _read_table_any(clean_path)

    # Convert to tensors (X noisy windows, Y clean windows)
    X, y_bits_flat = reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field)
    y_bits_df = pd.DataFrame(y_bits_flat.numpy(), columns=[f"bit_{i}" for i in range(32)])
    Y = create_rolling_tensor(y_bits_df, receptive_field)
    return X, Y, y_bits_flat

def save_plot(path):
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")

# ----------------------------
# Superwindow packing & shapes
# ----------------------------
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

# ----------------------------
# Feeds & evaluation helpers
# ----------------------------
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
        nm = t.name.split(":")[0].split("/")[-1]
        names.append(nm)

    # Map known aliases to actual arrays
    bag = {
        "x_in": X,
        "inp_bits": X,
        "adj_in": A,
        "inp_adj": A,
    }

    if len(names) == 1:
        key = names[0]
        if bag.get(key) is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        return bag[key]

    feed = []
    for key in names:
        if bag.get(key) is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        feed.append(bag[key])
    return feed

def _adj_cfg_from_config(config: dict) -> AdjacencyConfig:
    adj_cfg = config.get("adjacency", {})
    return AdjacencyConfig(
        bit_order=adj_cfg.get("bit_order", "msb_first"),
        add_identity_for_unchanged=bool(adj_cfg.get("add_identity_for_unchanged", True)),
        bucket_persistence=float(adj_cfg.get("bucket_persistence", 1.0)),
        dtype=np.dtype(config.get("adjacency_dtype", "float32")),
    )

def _center_indices_for_eval(config: dict) -> Optional[List[int]]:
    """
    Return list of time indices for attention superwindow center scoring,
    or None if using simple window-center evaluation.
    """
    meta = config.get("_sw_meta", None)
    if meta is None:
        return None
    base_T = int(meta["base_T"])
    k      = int(meta["k"])
    stride = int(meta["stride"])
    new_T  = int(meta["new_T"])
    centers = [j * stride + (base_T // 2) for j in range(k)]
    centers = [c for c in centers if 0 <= c < new_T]
    return centers if centers else None

def _evaluate_rmse_batched(vae: VAE, X, Y, config: dict) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    OOM-safe evaluation:
      - streams predictions in mini-batches
      - for GNN variants, builds adjacency **per batch**
      - supports attention center indices if packing is enabled
    """
    use_gnn = config["model_type"] in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn")
    rf = int(config["receptive_field"])
    centers = _center_indices_for_eval(config)  # None -> window center
    bs = int(config.get("eval_batch_size", 128))
    if bs <= 0:
        bs = 128
    N = int(X.shape[0])

    if centers is None:
        center_idx = rf // 2

    pred_bits_list = []
    true_bits_list = []

    adjc = _adj_cfg_from_config(config) if use_gnn else None

    # Light note so we can see eval settings in logs
    print(f"[INFO] Eval: streaming in batches of {bs} (use_gnn={use_gnn}, centers={'multi' if centers is not None else 'single'})")

    for s in range(0, N, bs):
        e = min(N, s + bs)
        Xb = _idx_take(X, slice(s, e))
        Yb = _idx_take(Y, slice(s, e))
        Ab = build_interlayer_adjacency(Xb, cfg=adjc) if use_gnn else None

        feed = _make_feed(vae.encoder, Xb, Ab)
        y_full = vae(feed, training=False)  # (B, T, 32)

        if centers is not None:
            y_pred = tf.gather(y_full, indices=centers, axis=1)     # (B, k, 32)
            y_true = tf.gather(tf.convert_to_tensor(Yb), indices=centers, axis=1)
            y_pred = tf.reshape(y_pred, (-1, 32))
            y_true = tf.reshape(y_true, (-1, 32))
        else:
            y_pred = y_full[:, center_idx, :]                        # (B, 32)
            y_true = tf.convert_to_tensor(Yb)[:, center_idx, :]

        pred_bits_list.append(y_pred)
        true_bits_list.append(y_true)

        # Best-effort small cleanup each step
        del Xb, Yb, Ab, y_full
        gc.collect()

    y_pred_all = tf.concat(pred_bits_list, axis=0)
    y_true_all = tf.concat(true_bits_list, axis=0)

    pred_float   = tensor_to_float(y_pred_all).numpy()
    target_float = tensor_to_float(y_true_all).numpy()
    rmse = float(np.sqrt(np.mean((target_float - pred_float) ** 2)))
    return rmse, target_float, pred_float

def _idx_take(arr, idx):
    if arr is None:
        return None
    if isinstance(idx, slice):
        return arr[idx]
    if isinstance(arr, tf.Tensor):
        return tf.gather(arr, tf.convert_to_tensor(idx, dtype=tf.int32), axis=0)
    return arr[idx]

def _train_val_split(X, Y, A, val_split: float, seed: int):
    """
    Deterministic sample split across X/Y/(optional)A by first axis.
    Returns (X_tr, Y_tr, A_tr), (X_va, Y_va, A_va)
    """
    n = int(X.shape[0])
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
    lr = float(config.get("learning_rate", 1e-3))
    clipnorm = float(config.get("clipnorm", 1.0))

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
                opt = tf.keras.optimizers.legacy.Adam(learning_rate=lr, clipnorm=clipnorm)
                break
        except Exception:
            continue

    if opt is None:
        opt = tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)

    return opt

# ----------------------------
# Training / Eval
# ----------------------------
def _save_models_safely(vae: VAE, out_dir: str):
    """
    Save encoder/decoder without cloning. Prefer .keras + traces; fallback to JSON+H5.
    """
    model_dir = os.path.join(out_dir, "model")
    ensure_dirs(model_dir)
    enc_path = os.path.join(model_dir, "encoder.keras")
    dec_path = os.path.join(model_dir, "decoder.keras")

    try:
        vae.encoder.save(enc_path, save_traces=True, include_optimizer=False)
        vae.decoder.save(dec_path, save_traces=True, include_optimizer=False)
        print(f"[SAVED] {enc_path}")
        print(f"[SAVED] {dec_path}")
    except Exception as e:
        print(f"[WARN] .keras save failed ({e}); writing JSON+weights fallback.")
        try:
            with open(os.path.join(model_dir, "encoder.json"), "w") as f:
                f.write(vae.encoder.to_json())
            vae.encoder.save_weights(os.path.join(model_dir, "encoder.weights.h5"))
            with open(os.path.join(model_dir, "decoder.json"), "w") as f:
                f.write(vae.decoder.to_json())
            vae.decoder.save_weights(os.path.join(model_dir, "decoder.weights.h5"))
            print("[SAVED] encoder/decoder JSON + weights.h5 (fallback)")
        except Exception as e2:
            print(f"[ERROR] Fallback JSON+weights save failed: {e2}")

def _maybe_curriculum_warmup(vae: VAE, config: dict, base_feed_builder):
    """
    Optional: warm up training across increasing BER stages before main training.

    train_curriculum:
      enabled: true
      stages: [10, 20, 30, 40]
      epochs_per_stage: 2
      max_train_windows: 128
    """
    cur = config.get("train_curriculum", {})
    if not bool(cur.get("enabled", False)):
        return

    print("[INFO] Curriculum warmup enabled.")
    stages = list(cur.get("stages", [10, 20, 30, 40]))
    ep_per = int(cur.get("epochs_per_stage", 1))
    cap_override = cur.get("max_train_windows", None)

    for stage_ber in stages:
        try:
            Xc, Yc, _ = load_one_pair(
                config["data"]["clean_dir"], config["data"]["noise_dir"],
                config["ber_limit"], config["receptive_field"], ber_exact=stage_ber
            )
        except Exception as e:
            print(f"[WARN] Curriculum stage BER {stage_ber} skipped: {e}")
            continue

        max_windows = int(cap_override) if cap_override is not None else int(config.get("max_train_windows", 256))
        if int(Xc.shape[0]) > max_windows:
            Xc, Yc = Xc[:max_windows], Yc[:max_windows]
            print(f"[INFO] Curriculum stage BER {stage_ber}: window cap {max_windows}")

        var = variant_name(config["model_type"])
        (Xc, Yc), _ = _maybe_pack_superwindows(Xc, Yc, input_shape=(config["receptive_field"], 32), config=config, variant=var)

        A = None
        if config["model_type"] in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn"):
            A = build_interlayer_adjacency(Xc, cfg=_adj_cfg_from_config(config))

        feed = base_feed_builder(vae.encoder, Xc, A)
        vae.fit(
            feed, Yc,
            validation_data=None,
            batch_size=config["batch_size"],
            epochs=ep_per,
            verbose=1,
            shuffle=True,
        )
        print(f"[INFO] Curriculum stage BER {stage_ber}: completed {ep_per} epochs.")

def train_one(config, out_dir) -> Tuple[float, VAE]:
    # Configure runtime BEFORE any tf tensors/models are created
    configure_runtime(config)

    # Defaults
    config.setdefault("align_timelines_tminus1", True)
    config.setdefault("use_superwindow_packing", False)
    config.setdefault("val_split", 0.2)
    config.setdefault("seed", 1337)
    config.setdefault("eval_batch_size", 128)   # NEW: streaming eval batch size

    # Set seeds
    set_seeds(config.get("seed", 1337))

    # Data
    clean_dir = config["data"]["clean_dir"]
    noise_dir = config["data"]["noise_dir"]
    ber_limit = config["ber_limit"]
    rf = config["receptive_field"]

    ber_exact = config.get("_ber_exact", None)

    mode_str = f"ber=={ber_exact}" if ber_exact is not None else f"ber≤{ber_limit}"
    print(f"[INFO] clean_dir={clean_dir}  noise_dir={noise_dir}  rf={rf}  {mode_str}")

    X, Y, y_bits_flat = load_one_pair(clean_dir, noise_dir, ber_limit, rf, ber_exact=ber_exact)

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
        A = build_interlayer_adjacency(X, cfg=_adj_cfg_from_config(config))
        print(f"[INFO] Built inter-layer adjacency A with shape {A.shape} and dtype {A.dtype}")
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

    # Curriculum warmup (optional)
    _maybe_curriculum_warmup(vae, config, _make_feed)

    # Build the correct feeds for this encoder
    train_inputs = _make_feed(vae.encoder, X_tr, A_tr)
    has_val = n_va > 0
    val_inputs = _make_feed(vae.encoder, X_va, A_va) if has_val else None

    # Callbacks
    run_dir = os.path.join(out_dir)
    ensure_dirs(run_dir, os.path.join(run_dir, "ckpt"), os.path.join(run_dir, "tb"))

    requested_monitor = str(config.get("monitor", "val_loss"))
    monitor = "loss" if not has_val or (requested_monitor.startswith("val_") and not has_val) else requested_monitor
    mode = str(config.get("monitor_mode", "min"))
    patience = int(config.get("early_stop_patience", 10))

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

    # Train
    history = vae.fit(
        train_inputs, Y_tr,
        validation_data=(val_inputs, Y_va) if has_val else None,
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        callbacks=cbs,
        verbose=1,
        shuffle=True,
    )

    # Save encoder/decoder (no cloning)
    _save_models_safely(vae, out_dir)

    # ----------------------------
    # Evaluate RMSE (prefer validation, otherwise train) — batched
    # ----------------------------
    X_eval, Y_eval, _ = (X_va, Y_va, A_va) if has_val else (X_tr, Y_tr, A_tr)
    rmse, target_float, pred_float = _evaluate_rmse_batched(vae, X_eval, Y_eval, config)

    # Plot & save
    plots_dir = os.path.join(out_dir, "plots")
    ensure_dirs(plots_dir)
    plot_scatter_time_series(target_float, pred_float, label="Latitude")
    save_plot(os.path.join(plots_dir, f"denoise_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"))

    # Cleanup
    del X, Y, y_bits_flat, history, X_tr, Y_tr
    if X_va is not None:
        del X_va, Y_va
    if A is not None:
        del A
    if A_tr is not None:
        del A_tr
    if A_va is not None:
        del A_va
    gc.collect()

    return rmse, vae

# ----------------------------
# Benchmark (no retraining)
# ----------------------------
def _benchmark_variant(vae: VAE, config: dict, out_dir: str, variant: str,
                       bers: List[int] = [10, 20, 30, 40], reps: int = 5):
    """
    Evaluate a trained VAE over randomly sampled files at requested BERs.
    Writes CSV/JSON summary in <out_dir>/benchmarks/.

    **OOM-safe**: uses batched eval and builds adjacency per-batch.
    """
    clean_dir = config["data"]["clean_dir"]
    noise_dir = config["data"]["noise_dir"]
    rf = int(config["receptive_field"])

    rows = []
    max_eval_windows = config.get("max_eval_windows", None)

    for ber in bers:
        rmses = []
        ok, fail = 0, 0
        for r in range(1, reps + 1):
            try:
                Xb, Yb, _ = load_one_pair(clean_dir, noise_dir, config["ber_limit"], rf, ber_exact=ber)

                # Optional cap to avoid very long files in eval
                if max_eval_windows is not None and int(Xb.shape[0]) > int(max_eval_windows):
                    Xb, Yb = Xb[:int(max_eval_windows)], Yb[:int(max_eval_windows)]
                    print(f"[INFO] Eval cap applied at BER {ber} rep {r}: {int(max_eval_windows)} windows")

                # Respect superwindow packing like training
                (Xb, Yb), _ = _maybe_pack_superwindows(Xb, Yb, input_shape=(rf, 32), config=config, variant=variant)

                # OOM-safe batched evaluation (adjacency built per-batch if needed)
                rmse_b, _, _ = _evaluate_rmse_batched(vae, Xb, Yb, config)
                rmses.append(rmse_b)
                ok += 1
            except Exception as e:
                fail += 1
                print(f"[WARN] Eval failure at BER {ber} rep {r}: {e}")

        if rmses:
            rmse_mean = float(np.mean(rmses))
            rmse_std  = float(np.std(rmses))
        else:
            rmse_mean = float("nan")
            rmse_std  = float("nan")

        rows.append({
            "variant": variant,
            "ber": ber,
            "reps_requested": reps,
            "reps_ok": ok,
            "reps_failed": fail,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
        })

    print("\n=== Exp1 Evaluation Benchmark (No Retraining) ===")
    header = ["variant", "ber", "reps_requested", "reps_ok", "reps_failed", "rmse_mean", "rmse_std"]
    df = pd.DataFrame(rows, columns=header)
    with pd.option_context('display.max_rows', None, 'display.max_colwidth', None):
        print(df.to_string(index=False))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bench_dir = os.path.join(out_dir, "benchmarks")
    ensure_dirs(bench_dir)
    csv_path = os.path.join(bench_dir, f"exp1_eval_{ts}.csv")
    json_path = os.path.join(bench_dir, f"exp1_eval_{ts}.json")
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[WROTE] {csv_path}")
    print(f"[WROTE] {json_path}\n")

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
    # Repro + BER control
    parser.add_argument("--seed", type=int, help="Override seed for data selection/split")
    parser.add_argument("--ber_limit", type=int, help="Override ber_limit (≤ selection)")
    parser.add_argument("--ber_exact", type=int, help="Use exactly this BER% file (tries exact, then ≤, then nearest)")
    # Apples-to-oranges flags (attention-only longer context)
    parser.add_argument("--ao_k", type=int,
                        help="Apples-to-oranges: number of superwindows for ATTENTION variants only")
    parser.add_argument("--ao_stride", type=int,
                        help="Apples-to-oranges: stride between windows (default = base receptive field)")
    # Benchmark controls
    parser.add_argument("--bench_reps", type=int, default=5, help="Benchmark repetitions per BER")
    parser.add_argument("--bench_bers", type=int, nargs="*", default=[10,20,30,40], help="BERs to test in benchmark")
    # Eval memory controls
    parser.add_argument("--eval_batch_size", type=int, help="Override eval batch size")
    parser.add_argument("--max_eval_windows", type=int, help="Cap windows used per eval file")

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
    if args.seed is not None: config["seed"] = int(args.seed)
    if args.ber_limit is not None: config["ber_limit"] = int(args.ber_limit)
    if args.ber_exact is not None: config["_ber_exact"] = int(args.ber_exact)
    if args.eval_batch_size is not None: config["eval_batch_size"] = int(args.eval_batch_size)
    if args.max_eval_windows is not None: config["max_eval_windows"] = int(args.max_eval_windows)

    # ---- Apples-to-oranges attention context handling ----
    model_type = config.get("model_type", "")
    if args.ao_k is not None:
        if "attn" in model_type:
            sw = config.setdefault("attn_superwindow", {})
            sw["num_windows"] = int(args.ao_k)
            base_rf = int(config.get("receptive_field", 33))
            sw["stride"] = int(args.ao_stride) if args.ao_stride else base_rf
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

    # Train & eval (single run)
    print(f"[INFO] Running Experiment 1 variant: {var_with_suffix}")
    rmse, vae = train_one(config, out_dir)
    print(f"[RESULT] {var_with_suffix} RMSE (single-run): {rmse:.6f}")

    # Post-train benchmark (no retraining)
    _benchmark_variant(vae, config, out_dir, variant=var_with_suffix,
                       bers=args.bench_bers, reps=args.bench_reps)

    # Logging simple per-run RMSE
    global_log = os.path.join("results", "eval_log.csv")
    log_result_csv(global_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    per_log = os.path.join(out_dir, "eval.csv")
    log_result_csv(per_log, config["model_type"], config["receptive_field"], config["ber_limit"], rmse)
    print(f"[LOGGED] {global_log}")
    print(f"[LOGGED] {per_log}")

    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    gc.collect()

if __name__ == "__main__":
    main()
