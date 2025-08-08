# test_all_modules.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # force CPU to avoid CUDA init + OOM

import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")  # no GUI windows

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

def test_vae_forward_pass():
    from models.vae_builder import build_vae
    config = {
        "model_type": "cnn",
        "input_shape": (4, 32),  # tiny for smoke test
        "latent_dim": 4,
        "beta": 1.0
    }
    vae = build_vae(config)
    dummy_input = tf.random.uniform((1, 4, 32))
    out = vae(dummy_input, training=False)
    assert out.shape == (1, 4, 32)
    print("[✓] VAE forward pass (cnn) works")

def test_loss_functions():
    from training.losses import vae_loss
    batch_size, time_steps, features, latent_dim = 2, 4, 32, 4
    y_true = tf.cast(tf.random.uniform((batch_size, time_steps, features), maxval=2, dtype=tf.int32), tf.float32)
    y_pred = tf.random.uniform((batch_size, time_steps, features))
    z_mean = tf.random.normal((batch_size, latent_dim))
    z_log_var = tf.random.normal((batch_size, latent_dim))
    total, recon, kl = vae_loss(y_true, y_pred, z_mean, z_log_var)
    _ = float(total.numpy())  # ensure it’s a scalar
    print("[✓] Loss functions return valid output")

def test_bit_utils():
    from data_processing.bit_utils import float_to_bitstring, tensor_to_float
    val = 1.5
    bit_str = float_to_bitstring(val)
    assert isinstance(bit_str, str) and len(bit_str) == 32

    # Make a 1x32 tensor of 0/1 from the bitstring
    bits = tf.convert_to_tensor([[int(b) for b in bit_str]], dtype=tf.int32)
    recovered = tensor_to_float(bits)
    # Accept numpy floating types
    assert np.issubdtype(recovered.numpy().dtype, np.floating)
    print("[✓] Bit conversion utilities work")

def test_graph_builder():
    # Keep it minimal; just ensure it returns a non-empty graph
    from data_processing.graph_builder import build_graph_transition
    G = build_graph_transition(1.0, 1.25)
    assert G.number_of_nodes() > 0 and G.number_of_edges() > 0
    print("[✓] Graph builder constructs a valid graph")

def test_utils():
    # Logger: write a tiny CSV row to a temp path
    from utils.logger import log_result_csv
    tmp_path = "results/_selftest_log.csv"
    os.makedirs("results", exist_ok=True)
    log_result_csv(tmp_path, "cnn", 4, 30, 0.01234)

    # Visualization: generate a plot offscreen (Agg) and save it
    from utils.visualization import plot_scatter_time_series
    import matplotlib.pyplot as plt
    target = np.linspace(0, 1, 20)
    pred = target + np.random.normal(scale=0.02, size=20)
    plot_scatter_time_series(target, pred, label="SelfTest", time_step=0.5)
    # Save current figure quietly
    plt.savefig("results/_selftest_plot.png", bbox_inches="tight")
    plt.close("all")
    print("[✓] Logging and visualization utilities work")

def main():
    print("[•] Testing module imports...")
    test_imports()

    print("[•] Testing CNN-VAE forward pass...")
    test_vae_forward_pass()

    print("[•] Testing loss functions...")
    test_loss_functions()

    print("[•] Testing bit conversion utilities...")
    test_bit_utils()

    print("[•] Testing graph builder...")
    test_graph_builder()

    print("[•] Testing utils (logger + viz)...")
    test_utils()

    print("\n✅ All tests passed successfully.")

if __name__ == "__main__":
    main()
