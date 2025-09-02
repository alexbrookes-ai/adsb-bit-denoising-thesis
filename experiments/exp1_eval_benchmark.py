# experiments/exp1_eval_benchmark.py
# ----------------------------------------------------------------------
# Experiment 1: Evaluation Benchmark (No Retraining)
# This version:
#  - Ignores multi-encoder variants (cnn_gnn, cnn_gnn_attn) per request
#  - Ensures superwindow packing is ON for *_attn variants
#      • pulls k/stride from <out_root>/<variant>/config_resolved.json when present
#      • else uses values from exp1_*_attn.yaml if present
#      • else enables safe defaults (k=3, stride=receptive_field) and warns
#  - Adds AoA support by registering models.attn.CrossAttentionBlock (with fallback
#    to models.transformer_layers.CrossAttentionBlock if models.attn is absent)
#  - Chooses latent rank to match decoder BEFORE first call (prevents bad build)
#  - Crops/pads eval time length to the encoder's fixed T (robustly obtains T)
#  - Registers missing Lambda helper '_ensure_3d' (and aliases) for Keras 3
#  - Registers models.registry (SinePositionalEncoding) + lambda_ops for Keras 3
#  - Adds weights-fallback if .keras fails (rebuild from config_resolved.json)
#  - Forces build of encoder/decoder with dummy inputs BEFORE load_weights
#    (fixes "layer was never built" for attn FF/LayerNorm sublayers)
#  - FIX: properly unflatten time when decoder output is 2D (no more pred=B*T)
#  - Keeps streamed evaluation + per-batch adjacency
#  - **Uses data.test_noise_dir for evaluation** (falls back to data.noise_dir)
#  - NEW: If superwindow-packed length != encoder T, repack safely (k=1, stride=T)
# ----------------------------------------------------------------------

import os, sys, re, json, glob, argparse, random
from datetime import datetime
from typing import Optional, List

import numpy as np
import pandas as pd

# repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tensorflow as tf
import keras

# Allow deserialization of Lambda, etc.
try:
    keras.config.enable_unsafe_deserialization()
    print("[INFO] Enabled Keras unsafe deserialization.")
except Exception:
    pass

# --- Patch Lambda to be shape-tolerant (for old SavedModels) ---
def _patch_lambda_to_safe():
    try:
        _Orig = keras.layers.Lambda
        class _SafeLambda(_Orig):
            def compute_output_spec(self, inputs, *args, **kwargs):
                try:
                    return super().compute_output_spec(inputs, *args, **kwargs)
                except Exception:
                    # Fallback: propagate the input spec as-is
                    return inputs
            def compute_output_shape(self, input_shape):
                try:
                    return super().compute_output_shape(input_shape)
                except Exception:
                    return input_shape
        keras.layers.Lambda = _SafeLambda
        tf.keras.layers.Lambda = _SafeLambda
        print("[INFO] Patched keras.layers.Lambda for safe shape inference.")
    except Exception as e:
        print(f"[WARN] Could not patch Lambda: {e}")

_patch_lambda_to_safe()

# ----------------------------
# Import helpers from training runner
# ----------------------------
from experiments.exp1_run import (
    deep_update, load_yaml, ensure_dirs,
    variant_name, load_one_pair, _maybe_pack_superwindows
)

from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency
from data_processing.bit_utils import tensor_to_float

# ----------------------------
# Register missing Lambda helpers for Keras 3 models
# ----------------------------
@keras.saving.register_keras_serializable(name="_ensure_3d")
def _ensure_3d(x):
    x = tf.convert_to_tensor(x)
    if tf.rank(x) == 2:
        return tf.expand_dims(x, axis=1)
    return x

@keras.saving.register_keras_serializable(name="ensure_3d")
def ensure_3d(x): return _ensure_3d(x)

@keras.saving.register_keras_serializable(name="expand_time_axis")
def expand_time_axis(x): return _ensure_3d(x)

# ----------------------------
# Custom layer registration & robust model loading
# ----------------------------
def _force_register_repo_layers():
    import importlib
    for mod in [
        "models.registry",
        "models.lambda_ops",
        "models.sampling",
        "models.gnn",
        "models.transformer_layers",
        "models.layers",
        "models.fusion",
        "models.attn",               # <-- AoA / CrossAttentionBlock (may not exist)
        "models.vae_model",
        "models.vae_builder",
    ]:
        try:
            importlib.import_module(mod)
            print(f"[INFO] Imported {mod} for custom layer registration.")
        except Exception as e:
            print(f"[WARN] Could not import {mod}: {e}")

def _maybe_register(co: dict, reg_name: str, module: str, cls_name: str):
    import importlib
    try:
        cls = getattr(importlib.import_module(module), cls_name)
        co[reg_name] = cls
        print(f"[INFO] Registered custom class '{reg_name}' from {module}.{cls_name}")
    except Exception as e:
        print(f"[WARN] Could not register {reg_name} from {module}.{cls_name}: {e}")

def _custom_objects() -> dict:
    co = {"_ensure_3d": _ensure_3d, "ensure_3d": ensure_3d, "expand_time_axis": expand_time_axis}
    _maybe_register(co, "SinePositionalEncoding", "models.transformer_layers", "SinePositionalEncoding")
    _maybe_register(co, "Sampling", "models.sampling", "Sampling")
    _maybe_register(co, "GraphConv", "models.gnn", "GraphConv")
    _maybe_register(co, "GraphConvV2", "models.gnn", "GraphConvV2")
    _maybe_register(co, "GraphTemporalConv", "models.gnn", "GraphTemporalConv")
    _maybe_register(co, "GNNBlock", "models.gnn", "GNNBlock")
    _maybe_register(co, "GatedFusion", "models.fusion", "GatedFusion")
    # Primary path
    _maybe_register(co, "CrossAttentionBlock", "models.attn", "CrossAttentionBlock")
    # Fallback path if models.attn does not exist
    _maybe_register(co, "CrossAttentionBlock", "models.transformer_layers", "CrossAttentionBlock")
    _maybe_register(co, "LocalSelfAttention1D", "models.gnn", "LocalSelfAttention1D")
    _maybe_register(co, "LocalCrossAttention1D", "models.gnn", "LocalCrossAttention1D")
    try:
        from tensorflow.keras.utils import get_custom_objects
        gco = get_custom_objects()
        for k, v in co.items():
            gco[k] = v
    except Exception:
        pass
    return co

def safe_load_model(path: str, compile: bool = False):
    _force_register_repo_layers()
    co = _custom_objects()
    try:
        return keras.saving.load_model(path, custom_objects=co, safe_mode=False, compile=compile)
    except Exception as e1:
        print(f"[DEBUG] keras.saving.load_model failed: {e1}\n")
        try:
            try:
                return tf.keras.models.load_model(path, custom_objects=co, compile=compile, safe_mode=False)
            except TypeError:
                return tf.keras.models.load_model(path, custom_objects=co, compile=compile)
        except Exception as e2:
            print(f"[DEBUG] tf.keras.models.load_model failed: {e2}\n")
            raise

def _zeros_like_keras_inputs(inputs):
    """Create dummy tensors matching a model's inputs to force build() via a forward pass."""
    def one(inp):
        shp = [int(d) if d is not None else 1 for d in inp.shape]
        if len(shp) == 0:
            shp = [1]
        if shp[0] is None or shp[0] == 0:
            shp[0] = 1
        return tf.zeros(shp, dtype=tf.float32)
    if isinstance(inputs, (list, tuple)):
        return [one(i) for i in inputs]
    return one(inputs)

def _call_model_to_build(model):
    """Run a tiny forward call to materialize variables before load_weights."""
    try:
        dummy = _zeros_like_keras_inputs(model.inputs)
        _ = model(dummy, training=False)
    except Exception as e:
        try:
            if hasattr(model, "build"):
                if isinstance(model.inputs, (list, tuple)) and len(model.inputs) > 0:
                    shp = model.inputs[0].shape
                else:
                    shp = (1,)
                shp = tuple(int(d) if d is not None else 1 for d in shp)
                model.build(shp)
        except Exception as _e:
            print(f"[WARN] Could not prebuild model: {e} / {_e}")

def _rebuild_from_weights(var_label: str, out_root: str):
    from models.vae_builder import build_vae
    run_dir = os.path.join(out_root, var_label)
    cfg_path = os.path.join(run_dir, "config_resolved.json")
    enc_w = os.path.join(run_dir, "model", "encoder.weights.h5")
    dec_w = os.path.join(run_dir, "model", "decoder.weights.h5")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing config_resolved.json at {cfg_path}")
    if not (os.path.isfile(enc_w) and os.path.isfile(dec_w)):
        raise FileNotFoundError(f"Missing weights at {enc_w} / {dec_w}")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    _force_register_repo_layers()
    vae = build_vae(cfg)
    _call_model_to_build(vae.encoder)
    _call_model_to_build(vae.decoder)
    vae.encoder.load_weights(enc_w)
    vae.decoder.load_weights(dec_w)
    print("[INFO] Rebuilt models from weights.")
    return vae.encoder, vae.decoder

def _load_models_or_fallback(var_label: str, out_root: str):
    enc_path, dec_path = variant_model_paths(out_root, var_label)
    try:
        encoder = safe_load_model(str(enc_path), compile=False)
        decoder = safe_load_model(str(dec_path), compile=False)
        return encoder, decoder, None
    except Exception as e:
        print(f"[WARN] .keras load failed for {var_label}; trying rebuild-from-weights. ({e})")
        try:
            encoder, decoder = _rebuild_from_weights(var_label, out_root)
            return encoder, decoder, None
        except Exception as e2:
            return None, None, f"[ERROR] Failed to load models for {var_label}: {e2}"

# ----------------------------
# Variant discovery / selection
# ----------------------------
BASE_VARIANTS = ["cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn"]
DISABLED_VARIANTS = {"cnn_gnn", "cnn_gnn_attn"}  # ignore multi-encoder variants for now

_SUFFIX_RE = re.compile(r"^(?P<base>.+?)_swx(?P<k>\d+)_s(?P<stride>\d+)$")

def parse_suffix(name: str):
    m = _SUFFIX_RE.match(name)
    if not m:
        return name, None, None
    return m.group("base"), int(m.group("k")), int(m.group("stride"))

def discover_variants(out_root: str, include_suffixed: bool) -> List[str]:
    found = []
    for base in BASE_VARIANTS:
        base_dir = os.path.join(out_root, base)
        if os.path.isdir(base_dir):
            found.append(base)
        if include_suffixed:
            for path in glob.glob(os.path.join(out_root, f"{base}_swx*_s*")):
                if os.path.isdir(path):
                    found.append(os.path.basename(path))
    # Dedup, then drop disabled
    seen, ordered = set(), []
    for v in found:
        if v not in seen:
            ordered.append(v); seen.add(v)
    return [v for v in ordered if parse_suffix(v)[0] not in DISABLED_VARIANTS]

# ----------------------------
# Adjacency helpers
# ----------------------------

def _adj_cfg_from_config(config: dict) -> AdjacencyConfig:
    adj_cfg = config.get("adjacency", {})
    return AdjacencyConfig(
        bit_order=adj_cfg.get("bit_order", "msb_first"),
        add_identity_for_unchanged=bool(adj_cfg.get("add_identity_for_unchanged", True)),
        bucket_persistence=float(adj_cfg.get("bucket_persistence", 1.0)),
        dtype=np.dtype(config.get("adjacency_dtype", "float32")),
    )

def maybe_build_adjacency_batch(config: dict, X_np: np.ndarray):
    use_gnn = config["model_type"] in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn")
    if not use_gnn:
        return None
    return build_interlayer_adjacency(X_np, cfg=_adj_cfg_from_config(config))

# ----------------------------
# Shape adapters
# ----------------------------

def _encoder_expected_T(encoder: keras.Model) -> Optional[int]:
    shp = encoder.input_shape
    if isinstance(shp, (list, tuple)):
        shp = shp[0]
    if shp is not None and len(shp) >= 3 and shp[-2] is not None:
        try:
            return int(shp[-2])
        except Exception:
            return None
    return None

def _pad_or_crop_time(X: np.ndarray, Y: np.ndarray, T_target: int):
    T_cur = int(X.shape[1])
    if T_cur == T_target:
        return X, Y
    if T_cur > T_target:
        start = (T_cur - T_target) // 2
        end = start + T_target
        return X[:, start:end, :], Y[:, start:end, :]
    pad = T_target - T_cur
    left = pad // 2
    right = pad - left
    X_pad = np.pad(X, ((0,0),(left,right),(0,0)), mode="edge")
    Y_pad = np.pad(Y, ((0,0),(left,right),(0,0)), mode="edge")
    return X_pad, Y_pad

# ---------- NEW: robust encoder T detection and SW reconciliation ----------

def _all_input_shapes(model: keras.Model):
    shp = model.input_shape
    return shp if isinstance(shp, (list, tuple)) else [shp]

def _encoder_expected_T_robust(encoder: keras.Model, rf_fallback: int) -> int:
    """
    Try to read time length T from any input whose feature dim looks like 'bits'=32.
    If unknown (None), force-build once, then try again. Finally fall back to rf.
    """
    def _probe() -> Optional[int]:
        for s in _all_input_shapes(encoder):
            if not (isinstance(s, (list, tuple)) and len(s) >= 3):
                continue
            T, F = s[-2], s[-1]
            if F == 32 and T is not None:
                return int(T)
        # Fallback: any 3D input with known T (avoid adjacency shapes when possible)
        for s in _all_input_shapes(encoder):
            if isinstance(s, (list, tuple)) and len(s) >= 3 and s[-2] is not None and s[-2] != 32:
                return int(s[-2])
        return None

    T = _probe()
    if T is None:
        _call_model_to_build(encoder)  # materialize shapes
        T = _probe()
    return int(T) if T is not None else int(rf_fallback)

def _sw_new_T(rf: int, k: int, stride: int) -> int:
    return int(rf + (max(k,1) - 1) * stride)

# ----------------------------
# Encoder feed assembly
# ----------------------------

def _make_encoder_feed(encoder: keras.Model, Xb, Ab):
    # Always pass tensors
    def _to_tensor(x):
        if x is None:
            return None
        return x if isinstance(x, tf.Tensor) else tf.convert_to_tensor(x)

    Xb = _to_tensor(Xb)
    Ab = _to_tensor(Ab)

    inputs = encoder.inputs
    input_tensors = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
    names = [t.name.split(":")[0].split("/")[-1] for t in input_tensors]

    # Known name map (cover common aliases)
    bag = {
        "x_in": Xb, "inp_bits": Xb, "bits_in": Xb, "bits": Xb,
        "adj_in": Ab, "inp_adj": Ab, "adjacency": Ab, "adj": Ab
    }

    if len(names) == 1:
        k = names[0]
        val = bag.get(k, None)
        if val is None:
            want_rank = len(input_tensors[0].shape)
            val = Xb if want_rank == 3 else Ab
        if val is None:
            raise ValueError(f"Encoder expects input '{k}' but no data was provided.")
        return val

    feed = []
    for idx, key in enumerate(names):
        val = bag.get(key, None)
        if val is None:
            want_rank = len(input_tensors[idx].shape)
            val = Xb if want_rank == 3 else Ab
        if val is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        feed.append(val)
    return feed

# ----------------------------
# Latent selection & decoder adapters
# ----------------------------

def _pick_z_from_encoder_outputs(encoder_out):
    if isinstance(encoder_out, dict):
        if "z" in encoder_out: return encoder_out["z"]
        for _, v in encoder_out.items():
            try: _ = v.shape; return v
            except Exception: continue
        raise ValueError("Encoder returned dict but no tensor-like outputs.")
    if isinstance(encoder_out, (list, tuple)):
        for v in encoder_out[::-1]:
            try: _ = v.shape; return v
            except Exception: continue
        raise ValueError("Encoder returned a list but no tensor-like outputs.")
    return encoder_out


def _decoder_input_rank(decoder: keras.Model) -> int:
    ins = decoder.inputs
    if not isinstance(ins, (list, tuple)):
        ins = [ins]
    t = ins[0]
    try:
        return len(t.shape)
    except Exception:
        return 2

# ---------- FIXED: robust unflatten / normalization ----------

def _decode_sequence(decoder: keras.Model, z, expected_T: int, out_bits: int):
    """
    Normalize decoder outputs to (N, T, out_bits).
    If decoder expects rank-2 latents, we may flatten time before the call;
    in that case we must restore the original batch N after decoding.
    """
    z = tf.convert_to_tensor(z)
    orig_rank = len(z.shape)
    orig_N = int(z.shape[0]) if z.shape[0] is not None else None
    orig_T = int(z.shape[1]) if (orig_rank == 3 and z.shape[1] is not None) else None

    dec_rank = _decoder_input_rank(decoder)
    flattened_latent = False

    cands = []
    if dec_rank == 2:
        LAT = int(z.shape[-1])
        if orig_rank == 3:
            flattened_latent = True
            cands.append(("flatten_time", tf.reshape(z, (-1, LAT))))  # (N*T0, LAT)
        else:
            cands.append(("as_is", z))                                 # (N, LAT)
        if len(z.shape) == 2:
            cands.append(("expand_time", tf.reshape(z, (int(z.shape[0]), 1, LAT))))
    else:
        cands.append(("as_is", z))                                     # (N,T,LAT)
        if len(z.shape) == 2:
            cands.append(("expand_time", tf.reshape(z, (int(z.shape[0]), 1, int(z.shape[-1])))))

    last_err = None
    for tag, z_try in cands:
        try:
            y = decoder(z_try, training=False)

            # Case A: y already (N_like, T_like, out_bits)
            if len(y.shape) == 3 and int(y.shape[-1]) == out_bits:
                N_like = int(y.shape[0]); T_like = int(y.shape[1])
                if flattened_latent and orig_N is not None and N_like != orig_N:
                    try:
                        y = tf.reshape(y, (orig_N, (N_like // orig_N) * T_like, out_bits))
                        T_like = int(y.shape[1])
                    except Exception:
                        pass
                if expected_T > 0 and T_like != expected_T:
                    if T_like > expected_T:
                        off = (T_like - expected_T) // 2
                        y = y[:, off:off+expected_T, :]
                    else:
                        pad = expected_T - T_like
                        left = pad // 2; right = pad - left
                        y = tf.pad(y, [[0,0],[left,right],[0,0]])
                return y

            # Case B: y is (B_like, F) with F = out_bits or F = out_bits*T_dec
            if len(y.shape) == 2:
                B_like = int(y.shape[0]); F = int(y.shape[-1])

                if F == out_bits:
                    if flattened_latent and orig_N is not None:
                        T_eff = expected_T if expected_T > 0 else (orig_T or 1)
                        N_eff = orig_N
                        if N_eff * T_eff == B_like:
                            y = tf.reshape(y, (N_eff, T_eff, out_bits))
                        else:
                            if expected_T > 0 and B_like % expected_T == 0:
                                y = tf.reshape(y, (B_like // expected_T, expected_T, out_bits))
                            else:
                                y = tf.reshape(y, (B_like, 1, out_bits))
                    else:
                        if expected_T > 0 and B_like % expected_T == 0:
                            y = tf.reshape(y, (B_like // expected_T, expected_T, out_bits))
                        else:
                            y = tf.reshape(y, (B_like, 1, out_bits))
                    return y

                if F % out_bits == 0:
                    T_dec = F // out_bits
                    N_eff = orig_N if (flattened_latent and orig_N is not None) else B_like
                    try:
                        y3 = tf.reshape(y, (N_eff, (B_like // max(N_eff,1)) * T_dec, out_bits))
                    except Exception:
                        y3 = tf.reshape(y, (B_like, T_dec, out_bits))

                    T_like = int(y3.shape[1])
                    if expected_T > 0 and T_like != expected_T:
                        if T_like > expected_T:
                            off = (T_like - expected_T) // 2
                            y3 = y3[:, off:off+expected_T, :]
                        else:
                            pad = expected_T - T_like
                            left = pad // 2; right = pad - left
                            y3 = tf.pad(y3, [[0,0],[left,right],[0,0]])
                    return y3

        except Exception as e:
            last_err = e
            continue

    if last_err:
        raise last_err
    raise RuntimeError("Decoder returned an unsupported shape.")

# ----------------------------
# RMSE helpers
# ----------------------------

def _center_indices_from_meta(meta: Optional[dict]) -> Optional[List[int]]:
    if not meta:
        return None
    base_T = int(meta["base_T"]); k = int(meta["k"]); stride = int(meta["stride"]); new_T = int(meta["new_T"])
    centers = [j * stride + (base_T // 2) for j in range(k)]
    centers = [c for c in centers if 0 <= c < new_T]
    return centers if centers else None


def _rmse_streaming(encoder: keras.Model, decoder: keras.Model, X: np.ndarray, Y: np.ndarray,
                    config: dict, batch_size: int) -> float:
    use_gnn = config["model_type"] in ("cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn")
    centers = _center_indices_from_meta(config.get("_sw_meta", None))
    expected_T = int(Y.shape[1])
    out_bits = int(Y.shape[2])

    if centers is None:
        centers = [expected_T // 2]

    N = int(X.shape[0]); sse = 0.0; ncnt = 0
    print(f"[INFO] Eval stream: bs={batch_size} use_gnn={use_gnn} T={expected_T} centers={centers}")

    dec_rank = _decoder_input_rank(decoder)

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        Xb = X[i:j]; Yb = Y[i:j]
        Ab = maybe_build_adjacency_batch(config, Xb) if use_gnn else None

        feed = _make_encoder_feed(encoder, Xb, Ab)
        enc_out = encoder(feed, training=False)
        z = _pick_z_from_encoder_outputs(enc_out)

        if dec_rank == 2 and len(z.shape) == 3:
            LAT = int(z.shape[-1])
            z = tf.reshape(z, (-1, LAT))

        y_full = _decode_sequence(decoder, z, expected_T=expected_T, out_bits=out_bits)  # (B, T, 32)

        # time-slice to superwindow centers
        y_pred_c = tf.gather(y_full, indices=centers, axis=1)
        y_true_c = tf.gather(tf.convert_to_tensor(Yb), indices=centers, axis=1)

        # flatten time
        y_pred_flat = tf.reshape(y_pred_c, (-1, out_bits))
        y_true_flat = tf.reshape(y_true_c, (-1, out_bits))

        # PRE-ALIGN ROW COUNTS
        def _rows(t):
            return int(t.shape[0]) if t.shape[0] is not None else int(tf.shape(t)[0])
        rp, rt = _rows(y_pred_flat), _rows(y_true_flat)
        if rp != rt:
            n = min(rp, rt)
            y_pred_flat = y_pred_flat[:n]
            y_true_flat = y_true_flat[:n]

        pred_float   = tensor_to_float(y_pred_flat).numpy()
        target_float = tensor_to_float(y_true_flat).numpy()
        d = target_float - pred_float
        sse += float(np.sum(d * d))
        ncnt += int(d.shape[0])

        del Xb, Yb, Ab, enc_out, z, y_full, y_pred_c, y_true_c, y_pred_flat, y_true_flat

    return float("nan") if ncnt == 0 else float(np.sqrt(sse / ncnt))

# ----------------------------
# Superwindow enforcement helpers
# ----------------------------

def _read_run_dir_superwindow(out_root: str, var_label: str):
    """Return (use_sw, sw_dict, source_path|None) from run_dir/config_resolved.json if present."""
    cfg_path = os.path.join(out_root, var_label, "config_resolved.json")
    if not os.path.isfile(cfg_path):
        return None, None, None
    try:
        with open(cfg_path, "r") as f:
            rcfg = json.load(f)
        use_sw = rcfg.get("use_superwindow_packing", None)
        sw = rcfg.get("attn_superwindow", None)
        return use_sw, sw, cfg_path
    except Exception:
        return None, None, None

def _ensure_superwindow_for_attention(cfg: dict, base_variant: str, var_label: str, out_root: str):
    """Make sure *_attn variants have superwindow packing enabled with k/stride."""
    if not base_variant.endswith("_attn"):
        return "not_attn", None
    # 1) Prefer the training run's resolved config, if present.
    use_sw_run, sw_run, src = _read_run_dir_superwindow(out_root, var_label)
    if use_sw_run is not None:
        cfg["use_superwindow_packing"] = bool(use_sw_run)
    if sw_run:
        cfg["attn_superwindow"] = deep_update(cfg.get("attn_superwindow", {}), sw_run)

    # 2) If still missing, use whatever is in the eval config YAMLs.
    sw_cfg = cfg.get("attn_superwindow", {})
    k = sw_cfg.get("num_windows", None)
    stride = sw_cfg.get("stride", None)

    # 3) If anything is still missing, enable safe defaults and warn.
    if not cfg.get("use_superwindow_packing", False):
        cfg["use_superwindow_packing"] = True
    if k is None or stride is None:
        rf = int(cfg.get("receptive_field", 33))
        cfg.setdefault("attn_superwindow", {})
        cfg["attn_superwindow"].setdefault("num_windows", 3)
        cfg["attn_superwindow"].setdefault("stride", rf)
        print(f"[WARN] Attention variant {var_label} had no superwindow config; enabled defaults "
              f"k={cfg['attn_superwindow']['num_windows']} stride={cfg['attn_superwindow']['stride']} (source=defaults)")
        return "defaults", None

    if src and cfg.get("use_superwindow_packing", False):
        print(f"[INFO] Superwindow parameters for {var_label} sourced from run_dir: {src} "
              f"(k={k} stride={stride})")
        return "run_dir", src
    return "config_yaml", None

# ----------------------------
# Config loaders
# ----------------------------

def load_variant_config(config_dir: str, base_variant: str) -> dict:
    base_path = os.path.join(config_dir, "base.yaml")
    var_path  = os.path.join(config_dir, f"exp1_{base_variant}.yaml")
    base_cfg = load_yaml(base_path)
    var_cfg  = load_yaml(var_path)
    return deep_update(base_cfg, var_cfg)


def apply_suffix_into_config(cfg: dict, base_variant: str, k: Optional[int], stride: Optional[int]):
    cfg["model_type"] = base_variant
    if k is not None and stride is not None:
        sw = cfg.setdefault("attn_superwindow", {})
        sw["num_windows"] = int(k)
        sw["stride"] = int(stride)
        cfg["use_superwindow_packing"] = True


def variant_model_paths(out_root: str, var_label: str):
    model_dir = os.path.join(out_root, var_label, "model")
    return os.path.join(model_dir, "encoder.keras"), os.path.join(model_dir, "decoder.keras")

# ----------------------------
# Evaluate a single variant across BER
# ----------------------------

def evaluate_variant_on_ber(var_label: str, cfg: dict, out_root: str, ber: int, reps: int,
                            eval_batch_size: int, max_eval_windows: Optional[int] = None):
    errors, rmses = [], []
    enc_path, dec_path = variant_model_paths(out_root, var_label)
    if not (os.path.isfile(enc_path) and os.path.isfile(dec_path)):
        print(f"[WARN] Missing .keras for {var_label}; will attempt weights fallback.")
    encoder, decoder, err = _load_models_or_fallback(var_label, out_root)
    if err:
        errors.append(err)
        return [], errors

    clean_dir = cfg["data"]["clean_dir"]
    # Prefer test_noise_dir, fall back to noise_dir
    noise_dir = cfg["data"].get("test_noise_dir", cfg["data"].get("noise_dir"))
    rf = int(cfg["receptive_field"])

    printed_sw_info = False

    # >>> Get encoder T robustly (build if needed; fallback to rf)
    enc_T = _encoder_expected_T_robust(encoder, rf_fallback=rf)

    for r in range(reps):
        try:
            X_raw, Y_raw, _ = load_one_pair(clean_dir, noise_dir, cfg["ber_limit"], rf, ber_exact=int(ber))

            if max_eval_windows is not None and int(X_raw.shape[0]) > int(max_eval_windows):
                X_raw = X_raw[:int(max_eval_windows)]; Y_raw = Y_raw[:int(max_eval_windows)]
                print(f"[INFO] Eval cap applied at BER {ber} rep {r+1}: {int(max_eval_windows)} windows")

            # First pack using current cfg (may create new_T != enc_T)
            (X_sw, Y_sw), _new_input_shape = _maybe_pack_superwindows(
                X_raw, Y_raw, input_shape=(rf, 32), config=cfg, variant=variant_name(cfg["model_type"])
            )

            # One-time SW info print (after _maybe_pack_superwindows populates _sw_meta)
            if not printed_sw_info:
                meta = cfg.get("_sw_meta", None)
                if meta and cfg.get("use_superwindow_packing", False):
                    centers = _center_indices_from_meta(meta) or []
                    print(f"[INFO] Superwindow ON for {var_label}: "
                          f"k={meta.get('k')} stride={meta.get('stride')} "
                          f"(new_T={meta.get('new_T')}) centers={centers}")
                elif cfg["model_type"].endswith("_attn"):
                    print(f"[WARN] Expected superwindow for {var_label} but no _sw_meta was produced. "
                          f"Check attn_superwindow settings.")
                printed_sw_info = True

            # If SW-packed length doesn't match encoder T, repack neuter-SW (k=1, stride=enc_T)
            k_cfg = int(cfg.get("attn_superwindow", {}).get("num_windows", 1))
            stride_cfg = int(cfg.get("attn_superwindow", {}).get("stride", rf))
            new_T = _sw_new_T(rf, k_cfg, stride_cfg) if cfg.get("use_superwindow_packing", False) else rf
            if cfg.get("use_superwindow_packing", False) and int(X_sw.shape[1]) != enc_T:
                print(f"[WARN] {var_label}: superwindow new_T={new_T} != encoder T={enc_T}; "
                      f"forcing k=1, stride={enc_T} to match.")
                cfg.setdefault("attn_superwindow", {})
                cfg["attn_superwindow"]["num_windows"] = 1
                cfg["attn_superwindow"]["stride"] = int(enc_T)
                (X_sw, Y_sw), _ = _maybe_pack_superwindows(
                    X_raw, Y_raw, input_shape=(rf, 32), config=cfg, variant=variant_name(cfg["model_type"])  # repack from raw
                )
                # After repack, cfg['_sw_meta'] reflects new centers
                meta = cfg.get("_sw_meta", None)
                if meta:
                    centers = _center_indices_from_meta(meta) or []
                    print(f"[INFO] Superwindow (adjusted) for {var_label}: "
                          f"k={meta.get('k')} stride={meta.get('stride')} "
                          f"(new_T={meta.get('new_T')}) centers={centers}")

            # As a last resort, crop/pad to enc_T
            if int(X_sw.shape[1]) != enc_T:
                X_sw, Y_sw = _pad_or_crop_time(X_sw, Y_sw, enc_T)

            rmse = _rmse_streaming(encoder, decoder, X_sw, Y_sw, cfg, batch_size=eval_batch_size)
            rmses.append(rmse)
        except Exception as e:
            errors.append(f"[WARN] Eval failed for {var_label} (BER={ber}): {e}")

    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    return rmses, errors

# ----------------------------
# Output table & files
# ----------------------------

def summarize_results(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["variant","ber","reps_requested","reps_ok","reps_failed","rmse_mean","rmse_std"])
    df = pd.DataFrame(rows)
    cols = ["variant","ber","reps_requested","reps_ok","reps_failed","rmse_mean","rmse_std"]
    for c in cols:
        if c not in df.columns: df[c] = np.nan
    return df[cols]


def write_outputs(df: pd.DataFrame):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("results", "exp1", "benchmarks")
    ensure_dirs(out_dir)
    csv_path = os.path.join(out_dir, f"exp1_eval_{ts}.csv")
    json_path = os.path.join(out_dir, f"exp1_eval_{ts}.json")
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(df.to_dict(orient="records"), f, indent=2)
    print(f"\n[WROTE] {os.path.abspath(csv_path)}")
    print(f"[WROTE] {os.path.abspath(json_path)}")

# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="Experiment 1 – Evaluation Benchmark (No Retraining)")
    parser.add_argument("--config_dir", default=os.path.join("experiments","configs"),
                        help="Directory containing base.yaml and exp1_<variant>.yaml")
    parser.add_argument("--variants", nargs="*", default=None,
                        help=f"Subset to evaluate (defaults to BASE_VARIANTS minus {DISABLED_VARIANTS}). May include suffixed names like cnn_attn_swx4_s33.")
    parser.add_argument("--include_suffixed", action="store_true",
                        help="Also evaluate suffixed attention directories found under out_root.")
    parser.add_argument("--bers", nargs="+", type=int, default=[10,20,30,40],
                        help="BER values to evaluate.")
    parser.add_argument("--reps", type=int, default=5,
                        help="Number of random reps per BER.")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--max_eval_windows", type=int, default=None)
    args = parser.parse_args()

    base_cfg = load_yaml(os.path.join(args.config_dir, "base.yaml"))
    out_root = base_cfg["paths"]["out_root"]

    if args.variants:
        variants = [v for v in args.variants if parse_suffix(v)[0] not in DISABLED_VARIANTS]
    else:
        variants = discover_variants(out_root, include_suffixed=args.include_suffixed)
        if not variants:
            variants = [v for v in BASE_VARIANTS if v not in DISABLED_VARIANTS]

    random.seed(args.seed); np.random.seed(args.seed); tf.random.set_seed(args.seed)

    all_rows = []
    for var_label in variants:
        base_variant, k, stride = parse_suffix(var_label)
        try:
            cfg = load_variant_config(args.config_dir, base_variant)
        except Exception as e:
            print(f"[ERROR] Could not load config for {base_variant}: {e}")
            continue

        cfg.setdefault("use_superwindow_packing", False)
        cfg.setdefault("align_timelines_tminus1", True)
        cfg.setdefault("val_split", 0.2)
        cfg.setdefault("max_train_windows", 256)
        cfg.setdefault("seed", args.seed)
        cfg.setdefault("eval_batch_size", args.eval_batch_size)

        # Apply suffix (e.g., *_swx4_s33) first
        apply_suffix_into_config(cfg, base_variant, k, stride)

        # Ensure SW is ON for attention variants; prefer run_dir config for k/stride
        _ensure_superwindow_for_attention(cfg, base_variant, var_label, out_root)

        for ber in args.bers:
            rmses, errors = evaluate_variant_on_ber(
                var_label, cfg, out_root, ber=ber, reps=args.reps,
                eval_batch_size=args.eval_batch_size, max_eval_windows=args.max_eval_windows
            )
            for e in errors: print(e)

            row = {
                "variant": var_label,
                "ber": ber,
                "reps_requested": args.reps,
                "reps_ok": len(rmses),
                "reps_failed": args.reps - len(rmses),
                "rmse_mean": float(np.mean(rmses)) if rmses else float("nan"),
                "rmse_std":  float(np.std(rmses)) if rmses else float("nan"),
            }
            all_rows.append(row)

        try: tf.keras.backend.clear_session()
        except Exception: pass

    df = summarize_results(all_rows)
    print("\n=== Exp1 Evaluation Benchmark (No Retraining) ===")
    if len(df) == 0:
        print("(no results)")
    else:
        with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 120):
            print(df.to_string(index=False, justify="left"))
    write_outputs(df)

if __name__ == "__main__":
    main()
