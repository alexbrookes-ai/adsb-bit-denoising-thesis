# models/vae_builder.py
# ----------------------------------------------------------------------
# VAE builder (repo-native)
#
# FIX (loss sweep correctness + repo layout):
# - Use the actual repo modules:
#     * models/vae_decoder.py -> build_decoder
#     * models/encoder_factory.py -> build_encoder_inputs, build_encoder
#     * models/vae_model.py -> VAE
#     * models/sampling.py -> Sampling
# - Apply per-run loss config via training.losses.configure_loss(config['loss'])
#   (global module config used by training/losses.py reconstruction_loss).
# - Do NOT require separate YAMLs per loss; exp0 injects config['loss'] per run.
#
# NEW (MDN decoder plumbing, backwards compatible):
# - Pass full config into build_decoder(..., config=config) so decoder can
#   optionally switch to mdn_moe while default remains the original MLP.
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict

from tensorflow import keras
from tensorflow.keras import layers

from models.vae_decoder import build_decoder
from models.vae_model import VAE
from models.sampling import Sampling

# Unified encoder factory (handles cnn / gnn / hybrids ± attention)
from models.encoder_factory import build_encoder_inputs, build_encoder

# Loss configuration (global, set once per run)
import training.losses as _losses_mod


def _maybe_pool_time(x, name: str):
    """
    If x is (B, T, D) (rank-3), reduce over time to (B, D).
    If x is already (B, D), return as-is.
    """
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

    configure = getattr(_losses_mod, "configure_loss", None)
    if callable(configure):
        try:
            configure(loss_cfg)
        except Exception as e:
            print(f"[WARN] training.losses.configure_loss(loss_cfg) failed in build_vae: {e}")


def build_vae(config: Dict[str, Any]) -> VAE:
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

    model_type = str(config.get("model_type", "vae"))
    input_shape = tuple(config["input_shape"])  # required by your runner
    latent_dim = int(config.get("latent_dim", 16))
    beta = float(config.get("beta", 1.0))

    # ---------------------------
    # Encoder (unified)
    # ---------------------------
    enc_inputs = build_encoder_inputs(config)
    enc_seq, _ = build_encoder(config, enc_inputs)

    # ---------------------------
    # VAE latent head
    # ---------------------------
    # 1. Force pooling of the encoder features immediately
    # This collapses (B, 33, D) -> (B, D)
    pooled_enc = _maybe_pool_time(enc_seq, "enc_seq_pool")

    # 2. Project the FLAT features to the latent space
    z_mean = layers.Dense(latent_dim, name="z_mean")(pooled_enc)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(pooled_enc)

    # 3. Sample - This is now guaranteed to be (Batch, latent_dim)
    z = Sampling(name="z")([z_mean, z_log_var])

    encoder_model = keras.Model(
        enc_inputs,
        [z_mean, z_log_var, z],
        name=f"encoder_{model_type}",
    )

    # ---------------------------
    # Decoder
    # ---------------------------
    # NEW: pass config for optional MDN/MoE decoder; default remains MLP.
    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim, config=config)

    # ---------------------------
    # VAE wrapper
    # ---------------------------
    vae = VAE(encoder_model, decoder, beta=beta)

    # Optional sanity print: what does losses.py think is active?
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            print(f"[INFO] build_vae(): losses.py live recon_type={_losses_mod._LOSS_CFG.get('recon_type')}")
    except Exception:
        pass

    return vae
