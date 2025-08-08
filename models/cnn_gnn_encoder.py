# models/cnn_gnn_encoder.py
from keras import layers, Model, Input, regularizers
from models.sampling import Sampling
from models.transformer_layers import add_cross_modal_attention
from models.gnn_blocks import build_gnn_branch  # <-- fixed import (file is gnn_block.py)

def build_cnn_gnn_encoder(input_shape, latent_dim=16, use_cross_attention=False):
    """
    Single-input CNN+GNN encoder for VAE.

    Input:
      - shape: (T, 32) per sample (T = receptive field; 32 = bit positions)

    CNN branch: captures local time×bit patterns.
    GNN branch: implements graph transition features with buckets per the scheme,
                returns a (B, T, Fg) sequence for fusion.  :contentReference[oaicite:5]{index=5}
    """
    l2 = regularizers.l2(1e-4)
    time_steps, bit_dim = input_shape

    # ---- Input shared by both branches ----
    inputs = Input(shape=input_shape, name="encoder_input")  # (B, T, 32)

    # ================= CNN BRANCH =================
    x_cnn = layers.Reshape((time_steps, bit_dim, 1), name="cnn_to_HW1")(inputs)

    # Kernels: temporal (k,1), cross-bit (1,3), local (3,3)
    time5 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_time5")(x_cnn)
    time9 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2,
                          dilation_rate=(2, 1), name="cnn_time9_dilated")(x_cnn)
    bit3  = layers.Conv2D(16, (1, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_bit3")(x_cnn)
    sq3   = layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_square3")(x_cnn)

    x_cnn = layers.Concatenate(name="cnn_concat")([time5, time9, bit3, sq3])         # (B, T, 32, 112)
    x_cnn = layers.Dropout(0.2, name="cnn_dropout")(x_cnn)
    x_cnn = layers.Conv2D(64, (1, 1), activation="relu", kernel_regularizer=l2, name="cnn_fuse_1x1")(x_cnn)
    x_cnn = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_local")(x_cnn)
    x_cnn = layers.Dropout(0.2, name="cnn_post_dropout")(x_cnn)

    cnn_seq = layers.Reshape((time_steps, -1), name="cnn_to_sequence")(x_cnn)  # (B, T, Fc)
    cnn_vec = layers.Flatten(name="cnn_flatten")(x_cnn)                         # (B, Fc_flat)

    # ================= GNN BRANCH =================
    node_feats = layers.Reshape((time_steps, bit_dim, 1), name="gnn_node_feats")(inputs)  # (B, T, 32, 1)

    # NEW: build_gnn_branch returns a SEQUENCE (B, T, Fg) implementing the rules + buckets
    gnn_seq = build_gnn_branch(node_feats, out_dim=64)                         # (B, T, Fg)
    gnn_vec = layers.GlobalAveragePooling1D(name="gnn_gap_time")(gnn_seq)      # (B, Fg)

    # ================= FUSION =================
    if use_cross_attention:
        fused = add_cross_modal_attention(cnn_seq, gnn_seq)  # expect (B, T, F*)
        # accept tuple outputs (e.g., (y, attn_weights))
        fused = fused[0] if isinstance(fused, (list, tuple)) else fused
        x = layers.GlobalAveragePooling1D(name="fusion_gap_time")(fused)
    else:
        x = layers.Concatenate(name="fusion_concat")([cnn_vec, gnn_vec])

    # ================= LATENT HEADS =================
    x = layers.Dense(64, activation="relu", name="pre_latent_dense")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(inputs=inputs, outputs=[z_mean, z_log_var, z], name="cnn_gnn_encoder")

# Back-compat wrapper for older imports
def build_multi_encoder(cnn_input_shape, gnn_input_shape=None, latent_dim=16, use_cross_attention=False):
    return build_cnn_gnn_encoder(
        input_shape=cnn_input_shape,
        latent_dim=latent_dim,
        use_cross_attention=use_cross_attention,
    )
