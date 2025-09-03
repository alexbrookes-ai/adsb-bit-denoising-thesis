# experiments/exp1_viz_models.py
# ----------------------------------------------------------------------
# Visualize all models (encoders/decoders, optionally VAE) discovered by
# results in Experiment 1. Mirrors loading logic from exp1_eval_benchmark.py:
#  - Registers custom layers / Lambda helpers for Keras 3
#  - Enables unsafe deserialization when needed
#  - Falls back to rebuild-from-weights via config_resolved.json
#  - Forces a tiny forward call to materialize shapes before plotting
#
# Outputs per variant:
#   <out_dir>/<timestamp>/<variant>/
#       encoder.{png|svg}
#       encoder.summary.txt
#       encoder.layers.csv
#       decoder.{png|svg}
#       decoder.summary.txt
#       decoder.layers.csv
#   (optional)
#       vae.{png|svg}           # if rebuild succeeds
#       vae.summary.txt
#
# Usage:
#   python experiments/exp1_viz_models.py --include_suffixed
#   python experiments/exp1_viz_models.py --variants cnn gnn_attn
#   python experiments/exp1_viz_models.py --format svg --include_combined
# ----------------------------------------------------------------------

import os, sys, re, json, glob, argparse, io
from datetime import datetime
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd

# Repo root on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import tensorflow as tf
import keras

# Enable unsafe deserialization if available (needed for some SavedModels)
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
# Helper imports from runner
# ----------------------------
from experiments.exp1_run import load_yaml, ensure_dirs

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
# Custom object registration + robust model loading (mirrors eval script)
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
        "models.attn",               # may not exist in some repos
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
    _maybe_register(co, "Sampling",               "models.sampling",           "Sampling")
    _maybe_register(co, "GraphConv",              "models.gnn",                "GraphConv")
    _maybe_register(co, "GraphConvV2",            "models.gnn",                "GraphConvV2")
    _maybe_register(co, "GraphTemporalConv",      "models.gnn",                "GraphTemporalConv")
    _maybe_register(co, "GNNBlock",               "models.gnn",                "GNNBlock")
    _maybe_register(co, "GatedFusion",            "models.fusion",             "GatedFusion")
    # Primary and fallback registration for CrossAttentionBlock
    _maybe_register(co, "CrossAttentionBlock",    "models.attn",               "CrossAttentionBlock")
    _maybe_register(co, "CrossAttentionBlock",    "models.transformer_layers", "CrossAttentionBlock")
    _maybe_register(co, "LocalSelfAttention1D",   "models.gnn",                "LocalSelfAttention1D")
    _maybe_register(co, "LocalCrossAttention1D",  "models.gnn",                "LocalCrossAttention1D")

    # Also stuff the legacy get_custom_objects if present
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
        shp = [int(d) if d is not None else 1 for d in getattr(inp, "shape", [])]
        if len(shp) == 0:
            shp = [1]
        if shp[0] is None or shp[0] == 0:
            shp[0] = 1
        return tf.zeros(shp, dtype=tf.float32)
    if isinstance(inputs, (list, tuple)):
        return [one(i) for i in inputs]
    return one(inputs)

def _call_model_to_build(model):
    """Run a tiny forward call to materialize variables before summary/plot."""
    try:
        dummy = _zeros_like_keras_inputs(model.inputs)
        _ = model(dummy, training=False)
    except Exception as e:
        try:
            if hasattr(model, "build"):
                # Try to build with best-effort shape
                if isinstance(model.inputs, (list, tuple)) and len(model.inputs) > 0:
                    shp = model.inputs[0].shape
                else:
                    shp = (1,)
                shp = tuple(int(d) if d is not None else 1 for d in shp)
                model.build(shp)
        except Exception as _e:
            print(f"[WARN] Could not prebuild model: {e} / {_e}")

def _rebuild_from_weights(var_label: str, out_root: str):
    """Return (encoder, decoder, vae_or_None)."""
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
    return vae.encoder, vae.decoder, vae

def _load_models_or_fallback(var_label: str, out_root: str) -> Tuple[Optional[keras.Model], Optional[keras.Model], Optional[keras.Model], Optional[str]]:
    enc_path, dec_path = variant_model_paths(out_root, var_label)
    try:
        encoder = safe_load_model(str(enc_path), compile=False)
        decoder = safe_load_model(str(dec_path), compile=False)
        return encoder, decoder, None, None
    except Exception as e:
        print(f"[WARN] .keras load failed for {var_label}; trying rebuild-from-weights. ({e})")
        try:
            encoder, decoder, vae = _rebuild_from_weights(var_label, out_root)
            return encoder, decoder, vae, None
        except Exception as e2:
            return None, None, None, f"[ERROR] Failed to load models for {var_label}: {e2}"

# ----------------------------
# Variant discovery (mirrors eval script)
# ----------------------------
BASE_VARIANTS = ["cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn"]
DISABLED_VARIANTS = {"cnn_gnn", "cnn_gnn_attn"}  # ignored by eval; keep same default here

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

def variant_model_paths(out_root: str, var_label: str):
    model_dir = os.path.join(out_root, var_label, "model")
    return os.path.join(model_dir, "encoder.keras"), os.path.join(model_dir, "decoder.keras")

# ----------------------------
# Visualization utilities
# ----------------------------
def _model_summary_str(model: keras.Model) -> str:
    sio = io.StringIO()
    try:
        model.summary(print_fn=lambda s: sio.write(s + "\n"))
    except Exception as e:
        sio.write(f"[WARN] model.summary() failed: {e}\n")
    return sio.getvalue()

def _layers_dataframe(model: keras.Model) -> pd.DataFrame:
    rows = []
    for idx, layer in enumerate(model.layers):
        try:
            out_shape = getattr(layer, "output_shape", None)
        except Exception:
            out_shape = None
        rows.append({
            "index": idx,
            "name": layer.name,
            "class": layer.__class__.__name__,
            "output_shape": str(out_shape),
            "count_params": int(layer.count_params()) if hasattr(layer, "count_params") else np.nan
        })
    return pd.DataFrame(rows)

def _plot_or_fallback(model: keras.Model, path: str, fmt: str):
    from keras.utils import plot_model
    try:
        # Keras chooses format by file extension
        to_file = f"{path}.{fmt}"
        plot_model(
            model,
            to_file=to_file,
            show_shapes=True,
            show_dtype=False,
            show_layer_activations=False,
            expand_nested=True,
            dpi=192
        )
        print(f"[WROTE] {os.path.abspath(to_file)}")
    except Exception as e:
        print(f"[WARN] plot_model failed: {e}")
        # Fallback: write JSON config
        try:
            json_path = f"{path}.json"
            with open(json_path, "w") as f:
                f.write(model.to_json())
            print(f"[WROTE] {os.path.abspath(json_path)}")
        except Exception as e2:
            print(f"[ERROR] Could not write model JSON: {e2}")

def _write_summary_and_table(model: keras.Model, out_base: str):
    # Summary
    try:
        with open(f"{out_base}.summary.txt", "w") as f:
            f.write(_model_summary_str(model))
        print(f"[WROTE] {os.path.abspath(out_base + '.summary.txt')}")
    except Exception as e:
        print(f"[WARN] Writing summary failed: {e}")
    # Layers table
    try:
        df = _layers_dataframe(model)
        df.to_csv(f"{out_base}.layers.csv", index=False)
        print(f"[WROTE] {os.path.abspath(out_base + '.layers.csv')}")
    except Exception as e:
        print(f"[WARN] Writing layers CSV failed: {e}")

def _visualize_one(model: keras.Model, out_dir: str, name: str, fmt: str):
    ensure_dirs(out_dir)
    out_base = os.path.join(out_dir, name)
    # Make sure variables & output_shape exist for better diagrams
    _call_model_to_build(model)
    _plot_or_fallback(model, out_base, fmt)
    _write_summary_and_table(model, out_base)

# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Visualize Exp1 models (encoders/decoders, optional VAE).")
    parser.add_argument("--config_dir", default=os.path.join("experiments","configs"),
                        help="Directory containing base.yaml (used only to find out_root).")
    parser.add_argument("--variants", nargs="*", default=None,
                        help=f"Subset to visualize (defaults to BASE_VARIANTS minus {DISABLED_VARIANTS}). May include suffixed names like cnn_attn_swx4_s33.")
    parser.add_argument("--include_suffixed", action="store_true",
                        help="Also include suffixed attention directories found under out_root.")
    parser.add_argument("--format", choices=["png","svg"], default="png",
                        help="Image format to write.")
    parser.add_argument("--out_dir", default=os.path.join("results","exp1","model_viz"),
                        help="Directory to place visualization outputs.")
    parser.add_argument("--include_combined", action="store_true",
                        help="If possible, also plot a combined VAE when rebuild-from-weights works.")
    args = parser.parse_args()

    base_cfg = load_yaml(os.path.join(args.config_dir, "base.yaml"))
    out_root = base_cfg["paths"]["out_root"]
    variants = []
    if args.variants:
        variants = [v for v in args.variants if parse_suffix(v)[0] not in DISABLED_VARIANTS]
    else:
        variants = discover_variants(out_root, include_suffixed=args.include_suffixed)
        if not variants:
            variants = [v for v in BASE_VARIANTS if v not in DISABLED_VARIANTS]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_out = os.path.join(args.out_dir, timestamp)
    ensure_dirs(root_out)

    print("\n=== Model Visualization ===")
    print(f"Output directory: {os.path.abspath(root_out)}")
    print(f"Variants: {variants}\n")

    for var_label in variants:
        print(f"\n[VARIANT] {var_label}")
        # Load models (or rebuild)
        encoder, decoder, vae, err = _load_models_or_fallback(var_label, out_root)
        if err:
            print(err)
            continue

        # Per-variant output dir
        var_out = os.path.join(root_out, var_label)
        ensure_dirs(var_out)

        # Visualize encoder / decoder
        if encoder is not None:
            try:
                _visualize_one(encoder, var_out, "encoder", args.format)
            except Exception as e:
                print(f"[ERROR] Visualizing encoder failed: {e}")
        else:
            print("[WARN] Encoder missing.")

        if decoder is not None:
            try:
                _visualize_one(decoder, var_out, "decoder", args.format)
            except Exception as e:
                print(f"[ERROR] Visualizing decoder failed: {e}")
        else:
            print("[WARN] Decoder missing.")

        # Optional combined VAE (only when rebuild succeeded or build_vae exists)
        if args.include_combined:
            try:
                if vae is not None:
                    _visualize_one(vae, var_out, "vae", args.format)
                else:
                    # Attempt a lightweight combine if both parts exist and share API
                    class _VAE(keras.Model):
                        def __init__(self, enc, dec):
                            super().__init__(name="VAEComposite")
                            self.encoder = enc
                            self.decoder = dec
                        def call(self, x, training=False):
                            z = self.encoder(x, training=training)
                            # try to pick a z tensor if dict/list
                            if isinstance(z, dict):
                                z = z.get("z", list(z.values())[-1])
                            if isinstance(z, (list, tuple)):
                                z = z[-1]
                            return self.decoder(z, training=training)
                    vae_try = _VAE(encoder, decoder)
                    _visualize_one(vae_try, var_out, "vae", args.format)
            except Exception as e:
                print(f"[WARN] Combined VAE visualization skipped: {e}")

        # Free memory between variants
        try:
            tf.keras.backend.clear_session()
        except Exception:
            pass

    print("\n[DONE] Model visualization complete.")

if __name__ == "__main__":
    main()
