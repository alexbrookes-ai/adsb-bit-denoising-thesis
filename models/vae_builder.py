# models/vae_builder.py
# ----------------------------------------------------------------------
# VAE builder (repo-native)
#
# DROP-IN (updated 2026-01-19)
#
# Preserves:
# - Lazy TF/Keras imports (module import won't init TF)
# - Existing build_vae() behavior + loss-config guardrail
# - Optional MDN/MoE decoder plumbing via build_decoder(..., config=config)
#
# NEW (debug/guardrails for "all models evaluate identically"):
# - Prints a short "build signature" (inputs, param count, model_type, decoder type)
# - Warns if model_type looks like a GNN but no adjacency input is present
#   (common cause: encoder_factory/build_encoder_inputs not adding adj input)
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING, List

if TYPE_CHECKING:
    # Type-only import (does not execute at runtime)
    from models.vae_model import VAE


def _maybe_pool_time(x, name: str):
    """
    If x is (B, T, D) (rank-3), reduce over time to (B, D).
    If x is already (B, D), return as-is.
    """
    # Lazy import (prevents TF init at module import time)
    from tensorflow.keras import layers

    r = getattr(getattr(x, "shape", None), "rank", None)
    if r == 3:
        return layers.GlobalAveragePooling1D(name=name)(x)
    return x


def _apply_loss_cfg_best_effort(config: Dict[str, Any]) -> None:
    """
    Ensure training/losses.py uses this run's loss config.

    IMPORTANT:
    - This config is GLOBAL inside training/losses.py.
    - exp0 runs multiple trainings sequentially, so it MUST re-apply before each train_one().
    - Calling it here is safe, and provides a second guardrail in case train_one changes.
    """
    loss_cfg = config.get("loss", {})
    if not isinstance(loss_cfg, dict):
        loss_cfg = {}
        config["loss"] = loss_cfg

    # Lazy import (training.losses typically imports TF)
    import training.losses as _losses_mod

    configure = getattr(_losses_mod, "configure_loss", None)
    if callable(configure):
        try:
            configure(loss_cfg)
        except Exception as e:
            print(f"[WARN] training.losses.configure_loss(loss_cfg) failed in build_vae: {e}")


def _input_names(inputs: List[Any]) -> List[str]:
    out = []
    try:
        for t in (inputs or []):
            n = getattr(t, "name", None)
            if isinstance(n, str) and n:
                out.append(n)
            else:
                out.append(str(type(t)))
    except Exception:
        pass
    return out


def _looks_like_gnn(model_type: str, config: Dict[str, Any]) -> bool:
    """
    Best-effort heuristic: treat as "gnn" if model_type contains 'gnn' OR
    encoder config explicitly suggests graph usage.
    """
    mt = (model_type or "").lower()
    if "gnn" in mt:
        return True

    enc = config.get("encoder", {})
    if isinstance(enc, dict):
        et = str(enc.get("type", "")).lower()
        if "gnn" in et or "graph" in et:
            return True
        if bool(enc.get("use_adjacency", False)):
            return True

    mdl = config.get("model", {})
    if isinstance(mdl, dict):
        enc2 = mdl.get("encoder", {})
        if isinstance(enc2, dict):
            et2 = str(enc2.get("type", "")).lower()
            if "gnn" in et2 or "graph" in et2:
                return True
            if bool(enc2.get("use_adjacency", False)):
                return True

    return False


def _has_adjacency_input(enc_inputs: List[Any]) -> bool:
    """
    Heuristic: adjacency input typically has 'adj' in the name.
    """
    try:
        for t in (enc_inputs or []):
            n = str(getattr(t, "name", "")).lower()
            if "adj" in n:
                return True
    except Exception:
        pass
    return False


def _decoder_type_from_config(config: Dict[str, Any]) -> str:
    """
    Best-effort: discover decoder type for logging.
    """
    d = config.get("decoder", None)
    if isinstance(d, dict):
        t = d.get("type", d.get("decoder_type", None))
        if isinstance(t, str) and t.strip():
            return t.strip()

    m = config.get("model", None)
    if isinstance(m, dict):
        d2 = m.get("decoder", None)
        if isinstance(d2, dict):
            t = d2.get("type", d2.get("decoder_type", None))
            if isinstance(t, str) and t.strip():
                return t.strip()

    # fallback
    t = config.get("decoder_type", None)
    if isinstance(t, str) and t.strip():
        return t.strip()

    return "mlp"


def build_vae(config: Dict[str, Any]) -> "VAE":
    """
    Assemble encoder, decoder, and VAE model from config.

    Expected keys:
      - model_type (str)
      - input_shape (list/tuple): [T, 32]
      - latent_dim (int) optional
      - beta (float) optional
      - loss (dict) optional: recon_type, soft_value_lambda, huber_delta, ...
      - decoder (dict) optional:
          type: "mlp" (default) | "mdn_moe"
          n_components: int (for mdn_moe)
          hidden / dropout / l2 / temperature (optional knobs)
    """
    if not isinstance(config, dict):
        raise TypeError(f"build_vae expects config dict; got {type(config)}")

    # Apply loss config early (guardrail).
    _apply_loss_cfg_best_effort(config)

    # Lazy TF/Keras import (critical)
    from tensorflow import keras
    from tensorflow.keras import layers

    # Lazy repo imports (many of these touch TF/Keras)
    from models.vae_decoder import build_decoder
    from models.vae_model import VAE
    from models.sampling import Sampling
    from models.encoder_factory import build_encoder_inputs, build_encoder

    model_type = str(config.get("model_type", "vae"))
    input_shape = tuple(config["input_shape"])  # required by your runner
    latent_dim = int(config.get("latent_dim", 16))
    beta = float(config.get("beta", 1.0))

    # ---------------------------
    # Encoder (unified)
    # ---------------------------
    enc_inputs = build_encoder_inputs(config)
    enc_seq, _ = build_encoder(config, enc_inputs)

    def _is_temporal_encoder(config: Dict[str, Any]) -> bool:
        """
        Temporal encoders intentionally build topology internally (masked attention),
        so they will NOT have an explicit adj_in.
        """
        enc = config.get("encoder", {})
        if isinstance(enc, dict):
            et = str(enc.get("type", "")).lower()
            if et.startswith("temporal") or "temporal" in et:
                return True
            # If someone uses a nonstandard name, allow explicit opt-out:
            tg = enc.get("temporal_graph", None)
            if isinstance(tg, dict) and tg:
                return True
        return False


    # Guardrail: adjacency only required for explicit graph-input variants
    looks_gnn = _looks_like_gnn(model_type, config)
    has_adj = _has_adjacency_input(enc_inputs)
    is_temporal = _is_temporal_encoder(config)

    if looks_gnn and (not has_adj) and (not is_temporal):
        print(
            "[WARN] build_vae(): model looks like a GNN but no adjacency input was created.\n"
            f"       model_type={model_type}\n"
            f"       enc_inputs={_input_names(enc_inputs)}\n"
            "       This often means encoder_factory.build_encoder_inputs() is not adding adj_in,\n"
            "       so your 'gnn' models may be functionally identical to CNN models."
        )
    elif looks_gnn and (not has_adj) and is_temporal:
        # Optional: leave a breadcrumb so greps show intent.
        et = str((config.get("encoder", {}) or {}).get("type", ""))
        print(
            "[INFO] build_vae(): temporal encoder uses INTERNAL topology mask (no adj_in expected).\n"
            f"       encoder.type={et}\n"
            f"       enc_inputs={_input_names(enc_inputs)}"
        )


    # ---------------------------
    # VAE latent head
    # ---------------------------
    pooled_enc = _maybe_pool_time(enc_seq, "enc_seq_pool")
    z_mean = layers.Dense(latent_dim, name="z_mean")(pooled_enc)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(pooled_enc)
    z = Sampling(name="z")([z_mean, z_log_var])

    encoder_model = keras.Model(
        enc_inputs,
        [z_mean, z_log_var, z],
        name=f"encoder_{model_type}",
    )

    # ---------------------------
    # Decoder
    # ---------------------------
    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim, config=config)

    # ---------------------------
    # VAE wrapper
    # ---------------------------
    vae = VAE(encoder_model, decoder, beta=beta)

    # ---------------------------
    # Debug signature (helps detect "always building the same thing")
    # ---------------------------
    try:
        dec_t = _decoder_type_from_config(config)
        nparams = vae.count_params() if hasattr(vae, "count_params") else None
        print(
            f"[INFO] build_vae(): model_type={model_type} decoder={dec_t} "
            f"input_shape={input_shape} latent_dim={latent_dim} beta={beta}"
        )
        print(f"[INFO] build_vae(): inputs={_input_names(encoder_model.inputs)}")
        if nparams is not None:
            print(f"[INFO] build_vae(): total_params={int(nparams):,}")
    except Exception:
        pass

    # Optional sanity print: what does losses.py think is active?
    try:
        import training.losses as _losses_mod
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            print(f"[INFO] build_vae(): losses.py live recon_type={_losses_mod._LOSS_CFG.get('recon_type')}")
    except Exception:
        pass

    return vae
