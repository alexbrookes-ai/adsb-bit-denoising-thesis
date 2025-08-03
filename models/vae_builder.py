from models.cnn_encoder import build_cnn_encoder
from models.cnn_gnn_encoder import build_multi_encoder
from models.vae_decoder import build_decoder
from models.vae_model import VAE

def build_vae(config):
    """
    Assembles encoder, decoder, and VAE model from config dict.

    Config keys:
        - model_type: "cnn", "cnn_attn", "cnn_gnn", or "cnn_gnn_attn"
        - input_shape: (time_steps, 32)
        - gnn_input_shape: (time_steps, num_nodes, node_dim) — required if model_type starts with "cnn_gnn"
        - latent_dim: int (default: 16)
        - beta: float (default: 1.0)

    Returns:
        VAE model: keras.Model instance
    """
    model_type = config["model_type"]
    input_shape = config["input_shape"]
    latent_dim = config.get("latent_dim", 16)
    beta = config.get("beta", 1.0)

    if model_type == "cnn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=False)

    elif model_type == "cnn_attn":
        encoder = build_cnn_encoder(input_shape, latent_dim, use_attention=True)

    elif model_type == "cnn_gnn":
        gnn_input_shape = config["gnn_input_shape"]
        encoder = build_multi_encoder(input_shape, gnn_input_shape, latent_dim, use_cross_attention=False)

    elif model_type == "cnn_gnn_attn":
        gnn_input_shape = config["gnn_input_shape"]
        encoder = build_multi_encoder(input_shape, gnn_input_shape, latent_dim, use_cross_attention=True)

    else:
        raise ValueError(f"Invalid model_type '{model_type}'. Must be one of: cnn, cnn_attn, cnn_gnn, cnn_gnn_attn.")

    decoder = build_decoder(output_shape=input_shape, latent_dim=latent_dim)
    return VAE(encoder, decoder, beta=beta)
