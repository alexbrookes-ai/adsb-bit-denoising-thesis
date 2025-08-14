# models/vae_builder.py

from tensorflow import keras
from tensorflow.keras import layers

from models.cnn_encoder import build_cnn_encoder
from models.cnn_gnn_encoder import build_multi_encoder
from models.vae_decoder import build_decoder
from models.vae_model import VAE

# NEW: imports for GNN variants
from models.sampling import Sampling
from models.gnn import build_gnn_backbone, apply_local_attn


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
    """
    model_type  = config["model_type"]
    input_shape = tuple(config["input_shape"])
    latent_dim  = int(config.get("latent_dim", 16))
    beta        = float(config.get("beta", 1.0))

    # ---------------------------
    # CNN-only variants
    # ---------------------------
    if model_type == "cnn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=False)

    elif model_type == "cnn_attn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=True)

    # ---------------------------
    # CNN+GNN variants
    # ---------------------------
    elif model_type in ("cnn_gnn", "cnn_gnn_attn"):
        # Prefer encoder-scoped shape; fall back to top-level for back-compat
        enc_cfg = dict(config.get("encoder", {}))
        gshape = enc_cfg.get("gnn_input_shape") or config.get("gnn_input_shape")
        if gshape is None:
            raise ValueError(
                "For model_type starting with 'cnn_gnn', provide "
                "'encoder.gnn_input_shape' = (T-1, V, V)."
            )

        encoder = build_multi_encoder(
            cnn_input_shape=input_shape,
            gnn_input_shape=tuple(gshape),
            latent_dim=latent_dim,
            use_cross_attention=(model_type == "cnn_gnn_attn"),
        )

    # ---------------------------
    # GNN-only variants
    # ---------------------------
    elif model_type in ("gnn", "gnn_attn"):
        # GNN backbone returns (inputs, feature_vector)
        # Inputs are [bits, adjacency] matching shapes prepared in exp1_run.py
        enc_inputs, enc_feat = build_gnn_backbone(config)

        if model_type == "gnn_attn":
            # Optional local temporal attention over encoder features
            enc_feat = apply_local_attn(enc_feat, config)

        # Standard VAE head
        z_mean    = layers.Dense(latent_dim, name="z_mean")(enc_feat)
        z_log_var = layers.Dense(latent_dim, name="z_log_var")(enc_feat)
        z         = Sampling()([z_mean, z_log_var])
        encoder   = keras.Model(enc_inputs, [z_mean, z_log_var, z],
                                name=f"encoder_{model_type}")

    else:
        raise ValueError(
            "Invalid model_type. Must be one of: "
            "cnn, cnn_attn, cnn_gnn, cnn_gnn_attn, gnn, gnn_attn."
        )

    # Decoder stays the same for all variants
    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim)
    return VAE(encoder, decoder, beta=beta)

