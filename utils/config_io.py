# utils/config_io.py
import os
import yaml
import random
import numpy as np
import tensorflow as tf


def deep_update(base: dict, upd: dict) -> dict:
    """Recursively merge upd into base (mutates base) and return base."""
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def set_seeds(seed: int) -> None:
    """Best-effort determinism knobs."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_runtime(config: dict) -> None:
    """
    Safe-ish runtime setup:
      • Set intra/inter threads (warn if already initialized)
      • Cap GPU VRAM if requested (warn if already initialized)
      • Enable mixed precision if requested
    Call this BEFORE building models.
    """
    # ---- CPU threading ----
    intra = int(os.environ.get("TF_NUM_INTRAOP_THREADS", config.get("cpu_intra_threads", 8)))
    inter = int(os.environ.get("TF_NUM_INTEROP_THREADS", config.get("cpu_inter_threads", 8)))
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
    except RuntimeError as e:
        print(f"[WARN] Threading already initialized; cannot change intra/inter ({e}).")

    # ---- GPU memory cap ----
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
            # Most common: "Virtual devices cannot be modified after being initialized"
            print(f"[WARN] GPU already initialized; cannot set VRAM cap now ({e})")
        except Exception as e:
            print(f"[WARN] Failed to set GPU VRAM cap ({e})")
    else:
        print("[INFO] CPU mode (no GPU detected).")

    # ---- Mixed precision ----
    if bool(config.get("use_mixed_precision", False)):
        try:
            from tensorflow.keras import mixed_precision
            mixed_policy = "mixed_float16"
            mixed_precision.set_global_policy(mixed_policy)
            print(f"[INFO] {mixed_policy} enabled")
        except Exception as e:
            print(f"[WARN] Mixed precision setup failed: {e}")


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
