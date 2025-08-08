from keras import layers, Model, Input, regularizers
from models.sampling import Sampling
from models.transformer_layers import add_cross_modal_attention
from models.gnn_blocks import build_gnn_branch  # should accept (B, T, N, F) and return (B,T,Fg) or (B,Fg)


def build_cnn_gnn_encoder(input_shape, latent_dim=16, use_cross_attention=False):
    """
    Single-input CNN+GNN encoder for VAE.

    Input:
      - shape: (T, 32) per sample (T = receptive field length; 32 = bit positions)

    Branches:
      - CNN branch operates on (time, bit) grids using Conv2D, then exposes:
          * cnn_seq: (B, T, Fc)   for attention (keeps time axis)
          * cnn_vec: (B, Fc_flat) for concat fusion
      - GNN branch treats the 32 bits as nodes with features over time:
          node_feats: (B, T, N=32, F=1)  -> build_gnn_branch(...)
          It may return either:
            * (B, T, Fg)  sequence output (preferred), or
            * (B, Fg)     already-reduced vector.

    Fusion:
      - If use_cross_attention and both branches provide sequences, run cross-modal
        attention over time and then pool. Otherwise, fall back to vector concat.

    Returns:
      Keras Model(inputs=one tensor (T,32), outputs=[z_mean, z_log_var, z])
    """
    l2 = regularizers.l2(1e-4)
    time_steps, bit_dim = input_shape

    # ------------------------------------------------------------------
    # Single input used to derive BOTH branches
    # ------------------------------------------------------------------
    inputs = Input(shape=input_shape, name="encoder_input")  # (B, T, 32)

    # ==================================================================
    # CNN BRANCH  (operates on (time, bit))
    # ==================================================================
    # Expand channel for Conv2D: (B, T, 32, 1)
    x_cnn = layers.Reshape((time_steps, bit_dim, 1), name="cnn_to_HW1")(inputs)

    # Inception-ish stem to capture:
    #  - per-bit temporal (k,1)
    #  - cross-bit at a time (1,3)
    #  - local time×bit (3,3)
    time5 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_time5")(x_cnn)
    time9 = layers.Conv2D(32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2,
                          dilation_rate=(2, 1), name="cnn_time9_dilated")(x_cnn)
    bit3  = layers.Conv2D(16, (1, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_bit3")(x_cnn)
    sq3   = layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_square3")(x_cnn)

    x_cnn = layers.Concatenate(name="cnn_concat")([time5, time9, bit3, sq3])        # (B, T, 32, 112)
    x_cnn = layers.Dropout(0.2, name="cnn_dropout")(x_cnn)
    x_cnn = layers.Conv2D(64, (1, 1), activation="relu", kernel_regularizer=l2, name="cnn_fuse_1x1")(x_cnn)  # (B, T, 32, 64)
    x_cnn = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_local")(x_cnn)
    x_cnn = layers.Dropout(0.2, name="cnn_post_dropout")(x_cnn)

    # Two views: sequence (keep time) and vector (flatten)
    cnn_seq = layers.Reshape((time_steps, -1), name="cnn_to_sequence")(x_cnn)  # (B, T, Fc)
    cnn_vec = layers.Flatten(name="cnn_flatten")(x_cnn)                         # (B, Fc_flat)

    # ==================================================================
    # GNN BRANCH  (bits = nodes; features evolve over time)
    # ==================================================================
    # Node features: reuse input bits as features: (B, T, N=32, F=1)
    node_feats = layers.Reshape((time_steps, bit_dim, 1), name="gnn_node_feats")(inputs)

    # build_gnn_branch should return either (B,T,Fg) or (B,Fg)
    gnn_out = build_gnn_branch(node_feats)

    # Normalize GNN outputs to both a sequence (if available) and a vector
    if isinstance(gnn_out, (list, tuple)):
        candidates = [o for o in gnn_out if hasattr(o, "shape")]
        if not candidates:
            raise ValueError("build_gnn_branch returned no tensor-like outputs.")
        gnn_out = candidates[0]

    rank_gnn = len(gnn_out.shape)
    if rank_gnn == 3:
        # (B, T, Fg)
        gnn_seq = gnn_out
        gnn_vec = layers.GlobalAveragePooling1D(name="gnn_gap_time")(gnn_seq)  # (B, Fg)
    elif rank_gnn == 2:
        # (B, Fg)
        gnn_seq = None
        gnn_vec = gnn_out
    else:
        raise ValueError(f"Unexpected GNN output rank {rank_gnn}; expected 2 or 3.")

    # ==================================================================
    # FUSION
    # ==================================================================
    if use_cross_attention and (gnn_seq is not None):
        # Cross-modal attention over time using sequences
        fused = add_cross_modal_attention(cnn_seq, gnn_seq)
        if isinstance(fused, (list, tuple)):
            candidates = [o for o in fused if hasattr(o, "shape")]
            if not candidates:
                raise ValueError("add_cross_modal_attention returned no tensor-like outputs.")
            fused = candidates[0]

        rank_f = len(fused.shape)
        if rank_f == 3:
            x = layers.GlobalAveragePooling1D(name="fusion_gap_time")(fused)  # (B, F_fused)
        elif rank_f == 2:
            x = fused
        else:
            raise ValueError(f"Unexpected fusion output rank {rank_f}; expected 2 or 3.")
    else:
        # Simple vector concat if no (or incompatible) attention
        x = layers.Concatenate(name="fusion_concat")([cnn_vec, gnn_vec])  # (B, Fc_flat + Fg)

    # ==================================================================
    # LATENT HEADS
    # ==================================================================
    x = layers.Dense(64, activation="relu", name="pre_latent_dense")(x)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(inputs=inputs, outputs=[z_mean, z_log_var, z], name="cnn_gnn_encoder")


# -----------------------------------------------------------------------------
# Backward-compat shim for older imports: keep vae_builder working unchanged.
# -----------------------------------------------------------------------------
def build_multi_encoder(cnn_input_shape, gnn_input_shape=None, latent_dim=16, use_cross_attention=False):
    """
    Back-compat wrapper to match the old signature used by vae_builder:
        build_multi_encoder(cnn_input_shape, gnn_input_shape, latent_dim, use_cross_attention)

    We now build a single-input encoder from cnn_input_shape (T,32) and ignore
    gnn_input_shape because the GNN branch derives its node features internally.
    """
    return build_cnn_gnn_encoder(
        input_shape=cnn_input_shape,
        latent_dim=latent_dim,
        use_cross_attention=use_cross_attention,
    )

