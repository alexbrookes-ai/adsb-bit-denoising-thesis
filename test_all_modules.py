import numpy as np
import tensorflow as tf
import pandas as pd
import time

# --- Try all key imports ---
def test_imports():
    from models.vae_builder import build_vae
    from models.vae_model import VAE
    from models.cnn_encoder import build_cnn_encoder
    from models.cnn_gnn_encoder import build_multi_encoder
    from models.vae_decoder import build_decoder
    from models.transformer_layers import add_local_attention, add_cross_modal_attention
    from models.sampling import Sampling

    from training.losses import reconstruction_loss, kl_divergence, vae_loss
    from data_processing.preprocess import reformat_lat_only_bitmaps, create_rolling_tensor
    from data_processing.bit_utils import float_to_bitstring, tensor_to_float
    from data_processing.graph_builder import build_graph_transition
    from utils.logger import log_result_csv
    from utils.visualization import plot_scatter_time_series
    from utils.config import DEFAULT_CONFIG

    print("[✓] All modules imported successfully")

# --- Dummy data for function testing ---
def test_model_building():
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU to avoid cuDNN issues

    from models.vae_builder import build_vae
    config = {
        "model_type": "cnn",
        "input_shape": (4, 32),  # smaller input for test
        "latent_dim": 4,
        "beta": 1.0
    }
    vae = build_vae(config)
    dummy_input = tf.random.uniform((1, 4, 32))  # smaller batch and shape
    dummy_output = vae(dummy_input, training=False)

    assert dummy_output.shape == (1, 4, 32)
    print("[✓] VAE forward pass (cnn) works")

def test_loss_functions():
    from training.losses import reconstruction_loss, kl_divergence, vae_loss

    batch_size = 2
    time_steps = 4
    features = 32
    latent_dim = 4

    y_true = tf.random.uniform((batch_size, time_steps, features), maxval=2, dtype=tf.int32)
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.random.uniform((batch_size, time_steps, features))
    z_mean = tf.random.normal((batch_size, latent_dim))
    z_log_var = tf.random.normal((batch_size, latent_dim))

    total, recon, kl = vae_loss(y_true, y_pred, z_mean, z_log_var)
    assert total.numpy() > 0
    print("[✓] Loss functions return valid output")


def test_bit_utils():
    from data_processing.bit_utils import float_to_bitstring, tensor_to_float
    val = 1.5
    bit_str = float_to_bitstring(val)
    assert len(bit_str) == 32
    tensor = tf.convert_to_tensor([[int(b) for b in bit_str]])
    float_val = tensor_to_float(tensor)
    assert np.issubdtype(float_val.numpy().dtype, np.floating)
    print("[✓] Bit conversion utilities work")

def test_graph_builder():
    from data_processing.graph_builder import build_graph_transition
    G = build_graph_transition(1.0, 1.5)
    assert G.number_of_nodes() > 0 and G.number_of_edges() > 0
    print("[✓] Graph builder constructs a valid graph")

def test_utils():
    from utils.logger import log_result_csv
    from utils.visualization import plot_scatter_time_series
    log_result_csv("results/_test_log.csv", "cnn", 33, 30, 0.01234)

    target = np.random.normal(size=100)
    pred = target + np.random.normal(scale=0.05, size=100)
    plot_scatter_time_series(target, pred)
    print("[✓] Logging and visualization utilities work")

# --- Main runner ---
import time

def main():
    print("[•] Testing module imports..."); time.sleep(0.2)
    test_imports()

    print("[•] Testing CNN-VAE forward pass..."); time.sleep(0.2)
    test_model_forward_pass()

    print("[•] Testing loss functions..."); time.sleep(0.2)
    test_loss_functions()

    print("[•] Testing bit conversion utilities..."); time.sleep(0.2)
    test_bit_utils()

    print("[•] Testing graph builder..."); time.sleep(0.2)
    test_graph_builder()

    #print("[•] Testing utils..."); time.sleep(0.2)
    #test_utils()

    print("[✓] All tests passed successfully")


if __name__ == "__main__":
    main()
