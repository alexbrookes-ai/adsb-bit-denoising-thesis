# models/cnn_gnn_encoder.py
import tensorflow as tf
from keras import layers, Model, Input, regularizers
from models.sampling import Sampling
from models.transformer_layers import add_cross_modal_attention
from models.gnn_blocks import build_gnn_branch  # returns (B,T,Fg) or (B,T,N,Fg) or (B,Fg)

def _is_tensorlike(t):
    """True for both tf.Tensor and Keras symbolic tensors (KerasTensor)."""
    return (t is not None) and (tf.is_tensor(t) or getattr(t, "_keras_history", None) is not None)

def _first_tensor(x, name="gnn"):
    """Return the first tensor-like (tf.Tensor or KerasTensor) from x (or from a list/tuple)."""
    if _is_tensorlike(x):
        return x
    if isinstance(x, (list, tuple)):
        for item in x:
            if _is_tensorlike(item):
                return item
    raise ValueError(f"{name}: expected a tensor-like; got {type(x)}")

def build_cnn_gnn_encoder(input_shape, latent_dim=16, use_cross_attention=False):
    """
    Single-input CNN+GNN encoder for VAE.
    Input per sample: (T, 32)
    """
    l2 = regularizers.l2(1e-4)
    time_steps, bit_dim = input_shape

    # ------------------------------------------------------------------
    # Single input used by both branches
    # ------------------------------------------------------------------
    inputs = Input(shape=input_shape, name="encoder_input")  # (B, T, 32)

    # ==================================================================
    # CNN BRANCH  (operates on (time, bit))
    # ==================================================================
    x_cnn = layers.Reshape((time_steps, bit_dim, 1), name="cnn_to_HW1")(inputs)

    # Temporal (k,1), dilated temporal, cross-bit (1,3), local square (3,3)
    time5 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_time5")(x_cnn)
    time9 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2,
                          dilation_rate=(2, 1), name="cnn_time9_dilated")(x_cnn)
    bit3  = layers.Conv2D(16, (1, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_bit3")(x_cnn)
    sq3   = layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_square3")(x_cnn)

    x_cnn = layers.Concatenate(name="cnn_concat")([time5, time9, bit3, sq3])  # (B, T, 32, 112)
    x_cnn = layers.Dropout(0.2, name="cnn_dropout")(x_cnn)
    x_cnn = layers.Conv2D(64, (1, 1), activation="relu", kernel_regularizer=l2, name="cnn_fuse_1x1")(x_cnn)
    x_cnn = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_local")(x_cnn)
    x_cnn = layers.Dropout(0.2, name="cnn_post_dropout")(x_cnn)

    # Two views: sequence (keep time) and vector (flatten)
    cnn_seq = layers.Reshape((time_steps, -1), name="cnn_to_sequence")(x_cnn)  # (B, T, Fc)
    cnn_vec = layers.Flatten(name="cnn_flatten")(x_cnn)                         # (B, Fc_flat)

    # ==================================================================
    # GNN BRANCH  (bits = nodes; features evolve over time)
    # ==================================================================
    node_feats = layers.Reshape((time_steps, bit_dim, 1), name="gnn_node_feats")(inputs)  # (B,T,N=32,F=1)

    gnn_raw = build_gnn_branch(node_feats)
    gnn_out = _first_tensor(gnn_raw, name="gnn")

    # Robust rank detection: works for Tensors and KerasTensors (where .shape is a tuple)
    rank = len(gnn_out.shape)

    if rank == 4:
        # (B, T, N, Fg) → pool nodes to get a sequence
        gnn_seq = layers.Lambda(lambda z: tf.reduce_mean(z, axis=2), name="gnn_pool_nodes")(gnn_out)  # (B,T,Fg)
        gnn_vec = layers.GlobalAveragePooling1D(name="gnn_gap_time")(gnn_seq)                          # (B,Fg)
    elif rank == 3:
        # (B, T, Fg) sequence output
        gnn_seq = gnn_out
        gnn_vec = layers.GlobalAveragePooling1D(name="gnn_gap_time")(gnn_seq)                          # (B,Fg)
    elif rank == 2:
        # (B, Fg) vector only
        gnn_seq = None
        gnn_vec = gnn_out
    else:
        raise ValueError(f"Unexpected GNN output rank {rank}; got shape {gnn_out.shape}")

    # ==================================================================
    # FUSION
    # ==================================================================
    if use_cross_attention:
        if gnn_seq is None:
            gnn_seq = layers.RepeatVector(time_steps, name="gnn_repeat_time")(gnn_vec)  # (B,T,Fg)

        # (B,T,d_model)
        fused = add_cross_modal_attention(cnn_seq, gnn_seq)  
        fused = _first_tensor(fused, name="fusion")
        fused_vec = layers.GlobalAveragePooling1D(name="fusion_gap_time")(fused)  # (B, d_model)

        # IMPORTANT: keep the original high-capacity vectors
        x = layers.Concatenate(name="fusion_concat_keep_backbone")([cnn_vec, gnn_vec, fused_vec])
    else:
        # Simple vector concat if no attention
        x = layers.Concatenate(name="fusion_concat")([cnn_vec, gnn_vec])  # (B, Fc_flat + Fg)

    # ==================================================================
    # LATENT HEADS
    # ==================================================================
    x = layers.Dense(64, activation="relu", name="pre_latent_dense")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(inputs=inputs, outputs=[z_mean, z_log_var, z], name="cnn_gnn_encoder")


# Back-compat wrapper for vae_builder
def build_multi_encoder(cnn_input_shape, gnn_input_shape=None, latent_dim=16, use_cross_attention=False):
    return build_cnn_gnn_encoder(
        input_shape=cnn_input_shape,
        latent_dim=latent_dim,
        use_cross_attention=use_cross_attention,
    )
