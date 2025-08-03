# Experiment defaults — override in script if needed
DEFAULT_CONFIG = {
    "model_type": "cnn",  # Options: "cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn"
    "input_shape": (33, 32),
    "gnn_input_shape": (33, 27, 4),
    "latent_dim": 16,
    "beta": 1.0,
    "receptive_field": 33,
    "batch_size": 32,
    "epochs": 20,
    "ber_limit": 30,
}

# Global paths
DATA_DIR = "data"
MODEL_DIR = "results/vae_models"
EVAL_LOG_PATH = "results/eval_log.csv"
