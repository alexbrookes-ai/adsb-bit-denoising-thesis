# models/vae_builder.py
# ----------------------------------------------------------------------
# VAE builder (Updated for Center-Target Output + Robust Shapes 2026-02-17)
# ----------------------------------------------------------------------
#
# DROP-IN (rev C)
#
# Adds:
# - Robust input shape resolution:
#     Prefer config["input_shape"], else derive from receptive_field (T) with F=32.
#     (Matches encoder_factory resolution conventions.)
# - Center-target (old behavior) support:
#     If data.target_mode == "center" OR data.predict_center == True,
#     decoder output_shape becomes (32,) instead of (T,32).
# - Keeps weight-loading fix:
#     Force variable creation via vae.build(dummy_input_shape)
#
# Notes:
# - Encoder inputs still come from encoder_factory.build_encoder_inputs(config),
#   so x_in will be (T,F) where T,F are resolved there.
# - Works with CNN rev F encoder_factory, where CNN returns pooled (B,D).
# ----------------------------------------------------------------------

from __future__ import annotations
from typing import Any, Dict, List, TYPE_CHECKING, Tuple, Optional

if TYPE_CHECKING:
    from models.vae_model import VAE


def _input_names(inputs: List[Any]) -> List[str]:
    out: List[str] = []
    try:
        for t in (inputs or []):
            n = getattr(t, "name", None)
            out.append(n if isinstance(n, str) and n else str(type(t)))
    except Exception:
        pass
    return out


def _get_TF_from_shape(shape_val: Any) -> Optional[Tuple[int, int]]:
    """Parse [T,F] from a shape hint."""
    try:
        if isinstance(shape_val, (list, tuple)) and len(shape_val) >= 2:
            T = int(shape_val[0])
            F = int(shape_val[1])
            if T > 0 and F > 0:
                return (T, F)
    except Exception:
        pass
    return None


def _resolve_input_TF(config: Dict[str, Any]) -> Tuple[int, int, str]:
    """
    Resolve (T,F) in the same spirit as encoder_factory:
      encoder.input_shape -> input_shape -> receptive_field -> data.receptive_field -> default (33,32)
    """
    T_default, F_default = 33, 32

    enc = config.get("encoder", {}) or {}
    if isinstance(enc, dict):
        tf_pair = _get_TF_from_shape(enc.get("input_shape", None))
        if tf_pair is not None:
            return tf_pair[0], tf_pair[1], "encoder.input_shape"

    tf_pair = _get_TF_from_shape(config.get("input_shape", None))
    if tf_pair is not None:
        return tf_pair[0], tf_pair[1], "input_shape"

    for key in ("receptive_field", "T", "seq_len", "window_len", "window_size"):
        try:
            v = config.get(key, None)
            if v is not None:
                T = int(v)
                if T > 0:
                    return T, F_default, key
        except Exception:
            pass

    data = config.get("data", {}) or {}
    if isinstance(data, dict):
        for key in ("receptive_field", "T", "seq_len", "window_len", "window_size"):
            try:
                v = data.get(key, None)
                if v is not None:
                    T = int(v)
                    if T > 0:
                        return T, F_default, f"data.{key}"
            except Exception:
                pass

    return T_default, F_default, "default(33,32)"


def _wants_center_target(config: Dict[str, Any]) -> bool:
    """
    Decide whether we should build a center-target decoder output (32,)
    instead of a window reconstruction output (T,32).
    """
    data = config.get("data", {}) or {}
    if not isinstance(data, dict):
        data = {}

    target_mode = str(data.get("target_mode", "")).strip().lower()
    predict_center = data.get("predict_center", None)
    predict_window = data.get("predict_window", None)

    # Strong signals
    if target_mode == "center":
        return True
    if predict_center is True:
        return True

    # If explicitly reconstructing window, do not use center
    if target_mode in ("window", "full", "sequence", "reconstruct"):
        return False
    if predict_window is True:
        return False

    # Default: keep prior behavior (historically you were window-based in this repo),
    # but for your preference you should set target_mode/predict_center in YAML.
    return False


def build_vae(config: Dict[str, Any]) -> "VAE":
    """
    Assembles the VAE.
    Fixes variable registration by forcing a build pass.
    Supports center-target decoding when configured.
    """
    # Lazy imports to prevent early TF initialization
    import tensorflow as tf  # noqa: F401
    from tensorflow import keras
    from tensorflow.keras import layers

    from models.vae_decoder import build_decoder
    from models.vae_model import VAE
    from models.sampling import Sampling
    from models.encoder_factory import build_encoder_inputs, build_encoder

    # 1) Configuration
    model_type = str(config.get("model_type", "vae"))
    latent_dim = int(config.get("latent_dim", 16))
    beta = float(config.get("beta", 1.0))

    # Resolve input (encoder window) shape
    # Prefer explicit config["input_shape"], else (T,32) from receptive_field.
    T, F, tf_src = _resolve_input_TF(config)
    input_shape = tuple(config["input_shape"]) if "input_shape" in config else (T, F)

    if (not isinstance(input_shape, tuple)) or len(input_shape) != 2:
        raise ValueError(f"[VAE_BUILDER] input_shape must be (T,F). Got: {input_shape}")

    # Decide decoder (target) shape
    center_target = _wants_center_target(config)
    if center_target:
        # Old behavior: predict a single 32-bit word
        decoder_output_shape = (int(input_shape[1]),)  # (32,)
    else:
        # Window reconstruction
        decoder_output_shape = input_shape  # (T,32)

    # Helpful debug prints
    dbg = (config.get("debug", {}) or {}) if isinstance(config.get("debug", {}), dict) else {}
    if bool(dbg.get("print_vae_builder", True)):
        print(
            f"[VAE_BUILDER] model_type={model_type}  latent_dim={latent_dim}  beta={beta}",
            flush=True,
        )
        print(
            f"[VAE_BUILDER] encoder_input_shape={input_shape} (src={tf_src})  center_target={center_target} "
            f"decoder_output_shape={decoder_output_shape}",
            flush=True,
        )

    # 2) Build Encoder Trunk
    enc_inputs = build_encoder_inputs(config)
    enc_out, enc_meta = build_encoder(config, enc_inputs)

    if bool(dbg.get("print_vae_builder", True)):
        print(
            f"[VAE_BUILDER] encoder inputs={_input_names(enc_inputs)} enc_out.shape={getattr(enc_out, 'shape', None)} "
            f"enc_meta={enc_meta}",
            flush=True,
        )

    # 3) Latent Space (Mean/Var)
    # If encoder returns sequence (B,T,D) pool -> (B,D)
    if hasattr(enc_out, "shape") and len(enc_out.shape) == 3:
        pooled = layers.GlobalAveragePooling1D(name="enc_seq_pool")(enc_out)
    else:
        pooled = enc_out

    z_mean = layers.Dense(latent_dim, name="z_mean")(pooled)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(pooled)
    z = Sampling(name="z")([z_mean, z_log_var])

    # 4) Wrap Encoder
    encoder_model = keras.Model(enc_inputs, [z_mean, z_log_var, z], name=f"encoder_{model_type}")

    # 5) Build Decoder
    # IMPORTANT: output shape must match the training target shape
    decoder_model = build_decoder(output_shape=decoder_output_shape, latent_dim=latent_dim, config=config)

    # 6) Instantiate VAE
    vae = VAE(encoder=encoder_model, decoder=decoder_model, beta=beta)

    # 7) CRITICAL FIX: Force Variable Registration
    # This triggers the VAE.build() dummy pass, creating the weights
    # so that load_weights() has targets to write to.
    try:
        # VAE.build expects encoder input shape (Batch=None, T, F)
        batch_input_shape = (None,) + tuple(input_shape)

        print(f"[DEBUG] var_counts before build: trainable={len(vae.trainable_variables)}", flush=True)
        vae.build(batch_input_shape)

        nparams = vae.count_params()
        print(f"[DEBUG] var_counts after build:  trainable_params={nparams:,}", flush=True)

        if nparams < 1000:
            print(
                "[WARN] Param count is very low. Check if encoder layers are wrapped in a Model "
                "and that encoder_factory builds a tracked trunk.",
                flush=True,
            )
    except Exception as e:
        print(f"[WARN] VAE build/count failed: {e}", flush=True)

    return vae
