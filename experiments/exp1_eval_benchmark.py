# experiments/exp1_eval_benchmark.py
# ----------------------------------------------------------------------
# Experiment 1: Evaluation Benchmark (No Retraining)
# See changelog in header above for details. This version:
#  - Chooses latent rank to match decoder BEFORE first call (prevents bad build)
#  - Crops/pads eval time length to the encoder's fixed T
#  - Registers missing Lambda helper '_ensure_3d' (and aliases) for Keras 3
#  - Keeps streamed evaluation + per-batch adjacency
# ----------------------------------------------------------------------

import os, sys, re, json, glob, argparse, random
from datetime import datetime
from typing import Optional, List, Tuple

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
    # If [B,F] -> [B,1,F]; if already [B,T,F] keep; other ranks pass-through
    if tf.rank(x) == 2:
        return tf.expand_dims(x, axis=1)
    return x

# Friendly aliases sometimes used in older artifacts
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
        "models.sampling",
        "models.gnn",
        "models.transformer_layers",
        "models.layers",
        "models.fusion",
        "models.attn",
        "models.vae_model",
        "models.vae_builder",
    ]:
        try:
            importlib.import_module(mod)
            print(f"[INFO] Imported {mod} for custom layer registration.")
        except Exception:
            pass

def _maybe_register(co: dict, reg_name: str, module: str, cls_name: str):
    import importlib
    try:
        cls = getattr(importlib.import_module(module), cls_name)
        co[reg_name] = cls
        print(f"[INFO] Registered custom class '{reg_name}' from {module}.{cls_name}")
    except Exception:
        pass

def _custom_objects() -> dict:
    co = {
        "_ensure_3d": _ensure_3d,
        "ensure_3d": ensure_3d,
        "expand_time_axis": expand_time_axis,
    }
    _maybe_register(co, "Sampling", "models.sampling", "Sampling")
    _maybe_register(co, "GraphConv", "models.gnn", "GraphConv")
    _maybe_register(co, "GraphConvV2", "models.gnn", "GraphConvV2")
    _maybe_register(co, "GraphTemporalConv", "models.gnn", "GraphTemporalConv")
    _maybe_register(co, "GNNBlock", "models.gnn", "GNNBlock")
    _maybe_register(co, "GatedFusion", "models.fusion", "GatedFusion")
    _maybe_register(co, "CrossAttentionBlock", "models.attn", "CrossAttentionBlock")
    _maybe_register(co, "LocalSelfAttention1D", "models.gnn", "LocalSelfAttention1D")
    _maybe_register(co, "LocalCrossAttention1D", "models.gnn", "LocalCrossAttention1D")
    # also register to tf.keras legacy dict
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
        print(f"[DEBUG] keras.saving.load_model failed: {e1}")
        try:
            return tf.keras.models.load_model(path, custom_objects=co, compile=compile, safe_mode=False)
        except Exception as e2:
            print(f"[DEBUG] tf.keras.models.load_model failed: {e2}")
            raise

# ----------------------------
# Variant discovery
# ----------------------------
BASE_VARIANTS = ["cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn"]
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
    seen, ordered = set(), []
    for v in found:
        if v not in seen:
            ordered.append(v); seen.add(v)
    return ordered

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
    # expecting (None, T, 32) for sequence encoders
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
        # center-crop
        start = (T_cur - T_target) // 2
        end = start + T_target
        return X[:, start:end, :], Y[:, start:end, :]
    # pad using edge-repeat
    pad = T_target - T_cur
    left = pad // 2
    right = pad - left
    X_pad = np.pad(X, ((0,0),(left,right),(0,0)), mode="edge")
    Y_pad = np.pad(Y, ((0,0),(left,right),(0,0)), mode="edge")
    return X_pad, Y_pad

def _make_encoder_feed(encoder: keras.Model, Xb, Ab):
    input_tensors = list(encoder.inputs) if isinstance(encoder.inputs, (list, tuple)) else [encoder.inputs]
    names = [t.name.split(":")[0].split("/")[-1] for t in input_tensors]
    bag = {"x_in": Xb, "inp_bits": Xb, "adj_in": Ab, "inp_adj": Ab}
    if len(names) == 1:
        if bag.get(names[0]) is None:
            raise ValueError(f"Encoder expects input '{names[0]}' but no data was provided.")
        return bag[names[0]]
    feed = []
    for key in names:
        if bag.get(key) is None:
            raise ValueError(f"Encoder expects input '{key}' but no data was provided.")
        feed.append(bag[key])
    return feed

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

def _decode_sequence(decoder: keras.Model, z, expected_T: int, out_bits: int):
    """
    Choose latent rank BEFORE first call, to avoid building decoder with wrong shape.
    If decoder expects rank-2 input -> flatten time first.
    If expects rank-3 input -> use as-is (time-preserving).
    """
    z = tf.convert_to_tensor(z)
    N = int(z.shape[0])
    dec_rank = _decoder_input_rank(decoder)

    # Build candidate list in *correct* order by decoder rank
    cands = []
    if dec_rank == 2:
        # prefer flatten_time -> (N*T, LAT)
        LAT = int(z.shape[-1])
        if len(z.shape) == 3:
            T0 = int(z.shape[1])
            cands.append(("flatten_time", tf.reshape(z, (-1, LAT))))   # (N*T0, LAT)
        else:
            cands.append(("as_is", z))  # already (N, LAT)
        # as a fallback, expand -> (N,1,LAT) then squeeze at Reshape step below
        if len(z.shape) == 2:
            cands.append(("expand_time", tf.reshape(z, (N, 1, int(z.shape[-1])))))
    else:
        # decoder wants sequence: try as-is (N,T,LAT), else expand_time
        cands.append(("as_is", z))
        if len(z.shape) == 2:
            cands.append(("expand_time", tf.reshape(z, (N, 1, int(z.shape[-1])))))

    last_err = None
    for tag, z_try in cands:
        try:
            y = decoder(z_try, training=False)
            # Normalize output to (N, T, out_bits)
            if len(y.shape) == 3 and int(y.shape[-1]) == out_bits:
                # already (B, T_pred, 32)
                T_pred = int(y.shape[1])
                if expected_T > 0 and T_pred != expected_T:
                    # center crop/pad to expected_T
                    y2 = y
                    if T_pred > expected_T:
                        off = (T_pred - expected_T) // 2
                        y2 = y[:, off:off+expected_T, :]
                    else:
                        pad = expected_T - T_pred
                        left = pad // 2; right = pad - left
                        y2 = tf.pad(y, [[0,0],[left,right],[0,0]])
                    return y2
                return y

            if len(y.shape) == 2:
                # Could be (B, 32*T_dec) or (B, 32)
                feat = int(y.shape[-1])
                if feat == out_bits and expected_T > 0:
                    # shape came from flatten_time path: B is N*T0 or N
                    B = int(y.shape[0])
                    T_guess = expected_T if (B % expected_T == 0) else 1
                    N_guess = B // T_guess
                    if T_guess == 1:  # fallback
                        T_guess = expected_T
                        N_guess = B
                    return tf.reshape(y, (N_guess, T_guess, out_bits))
                if feat % out_bits == 0:
                    T_dec = feat // out_bits
                    if expected_T > 0 and T_dec != expected_T:
                        # reshape then crop/pad
                        y3 = tf.reshape(y, (int(y.shape[0]), T_dec, out_bits))
                        if T_dec > expected_T:
                            off = (T_dec - expected_T) // 2
                            y3 = y3[:, off:off+expected_T, :]
                        else:
                            pad = expected_T - T_dec
                            left = pad // 2; right = pad - left
                            y3 = tf.pad(y3, [[0,0],[left,right],[0,0]])
                        return y3
                    return tf.reshape(y, (int(y.shape[0]), T_dec, out_bits))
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

    # Determine decoder rank up-front so we never "misbuild" it
    dec_rank = _decoder_input_rank(decoder)

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        Xb = X[i:j]; Yb = Y[i:j]
        Ab = maybe_build_adjacency_batch(config, Xb) if use_gnn else None

        feed = _make_encoder_feed(encoder, Xb, Ab)
        enc_out = encoder(feed, training=False)
        z = _pick_z_from_encoder_outputs(enc_out)

        # If decoder expects 2-D, make sure we don't call it first with 3-D
        if dec_rank == 2 and len(z.shape) == 3:
            LAT = int(z.shape[-1]); z = tf.reshape(z, (-1, LAT))

        y_full = _decode_sequence(decoder, z, expected_T=expected_T, out_bits=out_bits)  # (B, T, 32)
        y_pred_c = tf.gather(y_full, indices=centers, axis=1)
        y_true_c = tf.gather(tf.convert_to_tensor(Yb), indices=centers, axis=1)

        y_pred_flat = tf.reshape(y_pred_c, (-1, out_bits))
        y_true_flat = tf.reshape(y_true_c, (-1, out_bits))

        pred_float   = tensor_to_float(y_pred_flat).numpy()
        target_float = tensor_to_float(y_true_flat).numpy()
        d = target_float - pred_float
        sse += float(np.sum(d * d))
        ncnt += int(d.shape[0])

        del Xb, Yb, Ab, enc_out, z, y_full, y_pred_c, y_true_c, y_pred_flat, y_true_flat

    return float("nan") if ncnt == 0 else float(np.sqrt(sse / ncnt))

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
        errors.append(f"[ERROR] Missing encoder/decoder for {var_label} at {enc_path} / {dec_path}")
        return [], errors

    try:
        encoder = safe_load_model(str(enc_path), compile=False)
        decoder = safe_load_model(str(dec_path), compile=False)
    except Exception as e:
        errors.append(f"[ERROR] Failed to load models for {var_label}: {e}")
        return [], errors

    clean_dir = cfg["data"]["clean_dir"]; noise_dir = cfg["data"]["noise_dir"]
    rf = int(cfg["receptive_field"])  # base RF used only for initial windowing
    # DO NOT mutate cfg["receptive_field"] during eval; keep stable per variant run.

    # Determine encoder's fixed T (if any)
    enc_T = _encoder_expected_T(encoder)

    for r in range(reps):
        try:
            X, Y, _ = load_one_pair(clean_dir, noise_dir, cfg["ber_limit"], rf, ber_exact=int(ber))

            # Optional cap to shorten very long eval files
            if max_eval_windows is not None and int(X.shape[0]) > int(max_eval_windows):
                X = X[:int(max_eval_windows)]; Y = Y[:int(max_eval_windows)]
                print(f"[INFO] Eval cap applied at BER {ber} rep {r+1}: {int(max_eval_windows)} windows")

            # Superwindow packing (same policy as training)
            (X_sw, Y_sw), new_input_shape = _maybe_pack_superwindows(
                X, Y, input_shape=(rf, 32), config=cfg, variant=variant_name(cfg["model_type"])
            )

            # If encoder expects a fixed T, crop/pad to match
            if enc_T is not None:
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
                        help=f"Subset to evaluate (defaults to {BASE_VARIANTS}). May include suffixed names like cnn_attn_swx4_s33.")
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
        variants = args.variants
    else:
        variants = discover_variants(out_root, include_suffixed=args.include_suffixed)
        if not variants:
            variants = BASE_VARIANTS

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

        # Apply suffix -> packing params (do NOT mutate receptive_field elsewhere during eval)
        apply_suffix_into_config(cfg, base_variant, k, stride)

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
                "rmse_std":  float(np.std(rmses))  if rmses else float("nan"),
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
