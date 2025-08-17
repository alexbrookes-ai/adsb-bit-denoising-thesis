# models/vae_builder.py

from tensorflow import keras
from tensorflow.keras import layers

from models.vae_decoder import build_decoder
from models.vae_model import VAE
from models.sampling import Sampling

# Unified encoder factory (handles cnn / gnn / hybrids ± attention)
from models.encoder_factory import build_encoder_inputs, build_encoder


def _maybe_pool_time(x, name: str):
    """
    If x is (B, T, D) (rank-3), reduce over time to (B, D).
    If x is already (B, D), return as-is.
    """
    r = getattr(x.shape, "rank", None)
    if r == 3:
        return layers.GlobalAveragePooling1D(name=name)(x)
    return x


def build_vae(config):
    """
    Assemble encoder, decoder, and VAE model from config.

    Keys used:
      - model_type: one of
          "cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn", "gnn", "gnn_attn"
      - input_shape: (T, 32)
      - encoder.gnn_input_shape (or top-level gnn_input_shape): (T-1, V, V)
          required for *cnn_gnn*, *cnn_gnn_attn*, *gnn*, *gnn_attn*
      - latent_dim: int (default 16)
      - beta: float (default 1.0)

    Notes:
      • All encoder variants are built via models.encoder_factory:
            enc_inputs = build_encoder_inputs(config)        # dict of Keras Inputs
            enc_seq, enc_meta = build_encoder(config, enc_inputs)
        where enc_seq has shape (B, T, D) or (B, D).
      • Any local/cross attention for *_attn models is applied inside the factory
        for apples-to-apples parity.
    """
    model_type  = config["model_type"]
    input_shape = tuple(config["input_shape"])
    latent_dim  = int(config.get("latent_dim", 16))
    beta        = float(config.get("beta", 1.0))

    # ---------------------------
    # Encoder (unified)
    # ---------------------------
    enc_inputs = build_encoder_inputs(config)           # {"x_in": ..., "adj_in": ...} or {"x_in": ...}
    enc_seq, _ = build_encoder(config, enc_inputs)      # (B,T,D) or (B,D)

    # ---------------------------
    # VAE latent head
    # ---------------------------
    z_mean    = layers.Dense(latent_dim, name="z_mean")(enc_seq)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(enc_seq)

    # Ensure vector latents regardless of encoder output rank
    z_mean    = _maybe_pool_time(z_mean,    "z_mean_pool")
    z_log_var = _maybe_pool_time(z_log_var, "z_log_var_pool")

    z = Sampling(name="z")([z_mean, z_log_var])

    encoder_model = keras.Model(enc_inputs, [z_mean, z_log_var, z],
                                name=f"encoder_{model_type}")

    # ---------------------------
    # Decoder (shared across variants)
    # ---------------------------
    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim)

    # ---------------------------
    # Assemble VAE
    # ---------------------------
    return VAE(encoder_model, decoder, beta=beta)



