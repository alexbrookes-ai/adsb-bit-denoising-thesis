# data_processing/packing.py
from __future__ import annotations
from typing import Tuple, Sequence
import numpy as np
import tensorflow as tf

from utils.attn_superwindow import pack_superwindows_dataset

def _use_attn(config: dict, variant: str | None) -> bool:
    return bool(config.get("use_cross_attention", False)) or ("attn" in (variant or "").lower())

def maybe_pack_superwindows(
    X: tf.Tensor | np.ndarray,
    Y: tf.Tensor | np.ndarray,
    input_shape: Sequence[int],
    config: dict,
    variant: str | None,
) -> Tuple[Tuple[tf.Tensor, tf.Tensor], Tuple[int, int]]:
    if not _use_attn(config, variant):
        config.pop("_sw_meta", None)
        T, F = int(input_shape[0]), int(input_shape[1])
        return (X, Y), (T, F)

    sw_cfg = dict(config.get("attn_superwindow", {}))
    base_T = int(input_shape[0])
    bit_dim = int(input_shape[1])

    locked = config.get("_sw_meta")
    if locked is not None:
        k = int(locked["k"]); stride = int(locked["stride"])
        label_at = locked.get("label_mode", "center")
        pad_mode = locked.get("pad_mode", "drop")
    else:
        k = int(sw_cfg.get("num_windows", 4))
        stride = int(sw_cfg.get("stride", base_T))
        label_at = sw_cfg.get("label_mode", "center")
        pad_mode = sw_cfg.get("pad_mode", "drop")

    if locked is None and (k <= 1 or stride >= base_T):
        sw_cfg["num_windows"] = 1; sw_cfg["stride"] = base_T
        config["attn_superwindow"] = sw_cfg
        return (X, Y), (base_T, bit_dim)

    try:
        (X_sw, Y_sw), new_T = pack_superwindows_dataset(
            (X, Y),
            window_len=base_T,
            num_windows=k,
            stride=stride,
            label_mode=label_at,
            pad_mode=pad_mode,
        )
        if getattr(X_sw, "shape", (0,))[0] == 0 or getattr(Y_sw, "shape", (0,))[0] == 0:
            if locked is not None:
                raise RuntimeError("SW_NO_SAMPLES_LOCKED")
            sw_cfg["num_windows"] = 1; sw_cfg["stride"] = base_T
            config["attn_superwindow"] = sw_cfg
            return (X, Y), (base_T, bit_dim)

        if locked is None:
            config["_sw_meta"] = {
                "base_T": base_T, "bit_dim": bit_dim, "k": k, "stride": stride,
                "label_mode": label_at, "pad_mode": pad_mode, "new_T": int(new_T),
            }
        return (X_sw, Y_sw), (int(new_T), bit_dim)

    except RuntimeError as e:
        if "SW_NO_SAMPLES_LOCKED" in str(e):
            raise
        sw_cfg["num_windows"] = 1; sw_cfg["stride"] = base_T
        config["attn_superwindow"] = sw_cfg
        return (X, Y), (base_T, bit_dim)

def propagate_input_shapes(config: dict, T: int, F: int) -> None:
    config["receptive_field"] = int(T)
    config["input_shape"] = [int(T), int(F)]
    if "cnn_input_shape" in config:
        config["cnn_input_shape"] = [int(T), int(F)]
    for block in ("model", "encoder", "decoder"):
        b = config.get(block)
        if not isinstance(b, dict):
            continue
        if "input_shape" in b:
            b["input_shape"] = [int(T), int(F)]
        if "cnn_input_shape" in b:
            b["cnn_input_shape"] = [int(T), int(F)]

def center_indices_for_eval(config: dict, model_rf: int) -> list[int]:
    meta = config.get("_sw_meta")
    use_attn = _use_attn(config, (config.get("model_type") or ""))
    if use_attn and meta is not None and int(meta.get("new_T", model_rf)) > 1:
        base_T = int(meta["base_T"]); k = int(meta["k"]); stride = int(meta["stride"]); new_T = int(meta["new_T"])
        centers = [j * stride + (base_T // 2) for j in range(k)]
        return [c for c in centers if 0 <= c < new_T]
    return [int(model_rf) // 2]
