from models.cnn_encoder import build_cnn_encoder
from models.cnn_gnn_encoder import build_multi_encoder
from models.vae_decoder import build_decoder
from models.vae_model import VAE

def build_vae(config):
    """
    Assemble encoder, decoder, and VAE model from config.

    Keys used:
      - model_type: "cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn"
      - input_shape: (T, 32)
      - encoder.gnn_input_shape (or top-level gnn_input_shape): (T-1, 35, 35) for *cnn_gnn* types
      - latent_dim: int (default 16)
      - beta: float (default 1.0)
    """
    model_type  = config["model_type"]
    input_shape = tuple(config["input_shape"])
    latent_dim  = int(config.get("latent_dim", 16))
    beta        = float(config.get("beta", 1.0))

    if model_type == "cnn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=False)

    elif model_type == "cnn_attn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=True)

    elif model_type in ("cnn_gnn", "cnn_gnn_attn"):
        # Prefer encoder-scoped shape; fall back to top-level for back-compat
        enc_cfg = dict(config.get("encoder", {}))
        gshape = enc_cfg.get("gnn_input_shape") or config.get("gnn_input_shape")
        if gshape is None:
            raise ValueError(
                "For model_type starting with 'cnn_gnn', provide "
                "'encoder.gnn_input_shape' = (T-1, 35, 35)."
            )

        encoder = build_multi_encoder(
            cnn_input_shape=input_shape,
            gnn_input_shape=tuple(gshape),          # <-- use this name
            latent_dim=latent_dim,
            use_cross_attention=(model_type == "cnn_gnn_attn"),
        )

    else:
        raise ValueError("Invalid model_type. Must be one of: cnn, cnn_attn, cnn_gnn, cnn_gnn_attn.")

    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim)
    return VAE(encoder, decoder, beta=beta)
