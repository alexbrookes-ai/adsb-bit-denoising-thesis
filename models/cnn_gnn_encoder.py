# models/cnn_gnn_encoder.py
import tensorflow as tf
from keras import layers, Model, Input, regularizers, initializers

from models.sampling import Sampling
from models.transformer_layers import add_cross_modal_attention
from models.gnn_blocks import build_gnn_branch  # must accept interlayer_adj input, returns (B, T_gnn, Fg)
from models.custom_layers.scalar_gate import ScalarGate  # learnable gate


def build_cnn_gnn_encoder(cnn_input_shape, gnn_adj_shape=None, latent_dim=16, use_cross_attention=False):
    """
    Two-input CNN+GNN encoder for VAE.

    Inputs:
      - CNN bits: (T, 32)
      - GNN inter-layer adj: (T-1, 35, 35)   edges from time t-1 -> t (35 nodes = 32 bits + 3 buckets)

    Notes:
      * When use_cross_attention=True, we align sequences by dropping the first CNN step so that
        CNN seq length = T-1 matches the GNN seq length coming from adjacencies.
    """
    l2 = regularizers.l2(1e-4)

    time_steps, bit_dim = cnn_input_shape
    if gnn_adj_shape is None:
        gnn_adj_shape = (time_steps - 1, 35, 35)

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    bits_in = Input(shape=cnn_input_shape, name="encoder_input")          # (B, T, 32)
    adj_in  = Input(shape=gnn_adj_shape, name="interlayer_adj")           # (B, T-1, 35, 35)

    # ==================================================================
    # CNN BRANCH
    # ==================================================================
    x_cnn = layers.Reshape((time_steps, bit_dim, 1), name="cnn_to_HW1")(bits_in)

    time5 = layers.Conv2D(32, (5, 1), padding="same", activation="relu",
                          kernel_regularizer=l2, name="cnn_time5")(x_cnn)
    time9 = layers.Conv2D(32, (5, 1), padding="same", activation="relu",
                          kernel_regularizer=l2, dilation_rate=(2, 1),
                          name="cnn_time9_dilated")(x_cnn)
    bit3  = layers.Conv2D(16, (1, 3), padding="same", activation="relu",
                          kernel_regularizer=l2, name="cnn_bit3")(x_cnn)
    sq3   = layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                          kernel_regularizer=l2, name="cnn_square3")(x_cnn)

    x_cnn = layers.Concatenate(name="cnn_concat")([time5, time9, bit3, sq3])   # (B, T, 32, 112)
    x_cnn = layers.Dropout(0.2, name="cnn_dropout")(x_cnn)
    x_cnn = layers.Conv2D(64, (1, 1), activation="relu", kernel_regularizer=l2, name="cnn_fuse_1x1")(x_cnn)
    x_cnn = layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="cnn_local")(x_cnn)
    x_cnn = layers.Dropout(0.2, name="cnn_post_dropout")(x_cnn)

    cnn_seq = layers.Reshape((time_steps, -1), name="cnn_to_sequence")(x_cnn)  # (B, T, Fc)
    cnn_vec = layers.GlobalAveragePooling2D(name="cnn_gap_hw")(x_cnn)          # (B, 64)
    cnn_vec = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="cnn_vec_proj")(cnn_vec)  # (B,128)
    cnn_vec = layers.Dropout(0.05, name="cnn_vec_dropout")(cnn_vec)

    # ==================================================================
    # GNN BRANCH (driven by inter-layer adjacencies)
    # ==================================================================
    gnn_seq = build_gnn_branch(interlayer_adj=adj_in, out_dim=128, name_prefix="gnn")  # (B, T-1, 128)

    gnn_seq = ScalarGate(
        init_p=0.7,
        learnable_temperature=True,
        temp_l2=1e-6,
        name="gate_gnn_seq"
    )(gnn_seq)
    gnn_vec = layers.GlobalAveragePooling1D(name="gnn_gap_time")(gnn_seq)      # (B,128)
    gnn_vec = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="gnn_vec_proj")(gnn_vec)

    # ==================================================================
    # FUSION
    # ==================================================================
    if use_cross_attention:
        # Align lengths: CNN (T) -> (T-1) to match GNN sequence over edges (t-1 -> t)
        cnn_seq_aligned = layers.Lambda(lambda t: t[:, 1:, :], name="cnn_drop_t0")(cnn_seq)  # (B, T-1, Fc)

        # Project to shared width; give unique names to avoid collisions
        d_model = 64
        cnn_seq_p = layers.TimeDistributed(
            layers.Dense(d_model, use_bias=False, kernel_regularizer=l2), name="attn_cnn_seq_proj"
        )(cnn_seq_aligned)
        gnn_seq_p = layers.TimeDistributed(
            layers.Dense(d_model, use_bias=False, kernel_regularizer=l2), name="attn_gnn_seq_proj"
        )(gnn_seq)

        cnn_seq_p = layers.LayerNormalization(epsilon=1e-5, name="attn_cnn_seq_ln")(cnn_seq_p)
        gnn_seq_p = layers.LayerNormalization(epsilon=1e-5, name="attn_gnn_seq_ln")(gnn_seq_p)

        fused = add_cross_modal_attention(cnn_seq_p, gnn_seq_p)
        if isinstance(fused, (list, tuple)):
            fused = fused[0]

        fused = layers.LayerNormalization(epsilon=1e-5, name="attn_fused_seq_ln")(fused)
        fused_vec = layers.GlobalAveragePooling1D(name="fusion_gap_time")(fused)  # (B, d_model)

        fused_vec = ScalarGate(
            init_p=0.5,
            learnable_temperature=True,
            temp_l2=1e-6,
            name="gate_fused_vec"
        )(fused_vec)

        x = layers.Concatenate(name="fusion_concat_keep_backbone")([cnn_vec, gnn_vec, fused_vec])  # (B, 128+128+64)
    else:
        x = layers.Concatenate(name="fusion_concat")([cnn_vec, gnn_vec])

    x = layers.LayerNormalization(epsilon=1e-5, name="fusion_norm")(x)

    # Light fusion MLP
    x = layers.Dense(256, activation="relu", kernel_regularizer=l2, name="fusion_fc1")(x)
    x = layers.Dropout(0.1, name="fusion_fc1_dropout")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=l2, name="fusion_fc2")(x)
    x = layers.LayerNormalization(epsilon=1e-5, name="fusion_mlp_norm")(x)

    # ==================================================================
    # LATENT HEADS
    # ==================================================================
    x = layers.Dense(64, activation="relu", name="pre_latent_dense")(x)
    x = layers.Dropout(0.1, name="pre_latent_drop")(x)
    x = layers.Activation("tanh", name="pre_latent_tanh")(x)

    z_mean = layers.Dense(
        latent_dim, name="z_mean",
        kernel_initializer="zeros", bias_initializer="zeros"
    )(x)
    z_log_var_pre = layers.Dense(
        latent_dim, name="z_log_var_pre",
        kernel_initializer="zeros", bias_initializer=initializers.Constant(-2.0)
    )(x)
    z_log_var = layers.Lambda(lambda t: tf.clip_by_value(t, -8.0, 8.0), name="z_log_var")(z_log_var_pre)

    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(inputs=[bits_in, adj_in], outputs=[z_mean, z_log_var, z], name="cnn_gnn_encoder")


# Back-compat wrapper for vae_builder
def build_multi_encoder(cnn_input_shape, gnn_input_shape=None, latent_dim=16, use_cross_attention=False):
    if gnn_input_shape is None:
        T, _ = cnn_input_shape
        gnn_input_shape = (T - 1, 35, 35)
    return build_cnn_gnn_encoder(
        cnn_input_shape=cnn_input_shape,
        gnn_adj_shape=gnn_input_shape,
        latent_dim=latent_dim,
        use_cross_attention=use_cross_attention,
    )

