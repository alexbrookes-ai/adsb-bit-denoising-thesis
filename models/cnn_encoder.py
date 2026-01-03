from keras import layers, Model, Input, regularizers
import tensorflow as tf
from models.sampling import Sampling
from models.transformer_layers import add_local_attention  # must accept (B, T, F) if use_attention=True


def build_cnn_encoder(input_shape, latent_dim=16, use_attention=False):
    """
    Encoder for VAE operating on (time, bit) grids of per-timestep 32-bit patterns.

    Input convention:
      - inputs shape: (T, 32)
        T = receptive_field length (e.g., 33)
        32 = bit positions (bit_0 ... bit_31)

    Design goals:
      1) Look *along time for the same bit* (per-bit temporal trends, oscillations, flips).
      2) Look *across neighboring bits at a single time* (cross-bit structure).
      3) Look at *local time×bit neighborhoods* (coordinated local patterns).

    Implemented with an Inception-style stem:
      - (k, 1)  : time-only kernels -> per-bit over k timesteps, no cross-bit mixing.
      - (1, 3)  : bit-only kernels  -> neighbors in bit index at the same time.
      - (3, 3)  : square local      -> small joint neighborhood in time and bit.
      - (5, 1) with dilation=(2,1) approximates a longer temporal field (~9 steps) cheaply.

    If use_attention=True:
      - Reshape to a short sequence (B, T, F) and apply local attention over time.
      - Be robust to attention layers that return (output, weights) tuples.
      - Pool over time if a 3D sequence is returned; skip pooling if already reduced to (B, F).
    """
    l2 = regularizers.l2(1e-4)
    time_steps, bit_dim = input_shape

    def _attn_cfg_for_rf(T: int):
        # Keep AoA unchanged (T=33 uses defaults by returning None)
        # Scale only when RF grows (AoO, e.g., 132)
        if T <= 40:
            return None

        # Reasonable first upscale for AoO:
        # - d_model: 128 -> 256 (or 384 if you want more)
        # - heads:   4   -> 8
        # - ff_dim:  256 -> 512 (or 768)
        return dict(
            d_model=256,
            num_heads=8,
            ff_dim=1024,
            dropout=0.1,
        )


    # (B, T, 32)
    inputs = Input(shape=input_shape, name="encoder_input")

    # Expand channel dim for Conv2D: (B, T, 32, 1)
    x = layers.Reshape((time_steps, bit_dim, 1), name="to_HW1")(inputs)

    # ---------------------------
    # Inception-style multi-branch stem
    # ---------------------------
    # 1) Per-bit temporal: (k,1) scans along time axis only for each bit independently.
    time5 = layers.Conv2D(
        32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2, name="conv_time5"
    )(x)

    # Dilated temporal to extend temporal receptive field (~9 steps) without extra params.
    time9 = layers.Conv2D(
        32, (5, 1), padding="same", activation="relu", kernel_regularizer=l2,
        dilation_rate=(2, 1), name="conv_time9_dilated"
    )(x)

    # 2) Cross-bit at fixed time: (1,3) scans neighboring bits at the same timestep.
    bit3 = layers.Conv2D(
        16, (1, 3), padding="same", activation="relu", kernel_regularizer=l2, name="conv_bit3"
    )(x)

    # 3) Local joint neighborhood: (3,3) captures short time×bit interactions.
    square3 = layers.Conv2D(
        32, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="conv_square3"
    )(x)

    # Concatenate the different views, then fuse with a 1x1 conv
    x = layers.Concatenate(name="stem_concat")([time5, time9, bit3, square3])  # (B, T, 32, 112)
    x = layers.Dropout(0.2, name="stem_dropout")(x)
    x = layers.Conv2D(64, (1, 1), activation="relu", kernel_regularizer=l2, name="stem_fuse_1x1")(x)  # (B, T, 32, 64)

    # Optional light local conv to deepen features (keeps locality & params small)
    x = layers.Conv2D(
        64, (3, 3), padding="same", activation="relu", kernel_regularizer=l2, name="conv_local_deepen"
    )(x)
    x = layers.Dropout(0.2, name="post_local_dropout")(x)

    if use_attention:
        # Reshape to a short sequence over time: tokens=T (33), features=32*64
        x_seq = layers.Reshape((time_steps, -1), name="to_sequence_TF")(x)  # (B, T, F)

        # Apply local attention over time; implementation may return (output, weights)
        cfg = _attn_cfg_for_rf(time_steps)
        if cfg is None:
            # AoA: unchanged defaults
            attn_out = add_local_attention(x_seq)
        else:
            # AoO: scaled attention
            attn_out = add_local_attention(x_seq, name="local_attn_ooscaled", **cfg)


        # Normalize to a single tensor if a tuple/list is returned
        if isinstance(attn_out, (list, tuple)):
            candidates = [o for o in attn_out if hasattr(o, "shape")]
            if not candidates:
                raise ValueError("add_local_attention returned no tensor-like outputs.")
            attn_out = candidates[0]

        # Aggregate depending on rank: (B,T,F') -> pool; (B,F') -> already reduced
        rank = len(attn_out.shape)
        if rank == 3:
            if cfg is None:
                # AoA: unchanged
                x = layers.GlobalAveragePooling1D(name="gap_time")(attn_out)
            else:
                # AoO: learned weighted pooling over time (better than mean for long T)
                w = layers.Dense(1, activation=None, name="pool_score_ooscaled")(attn_out)  # (B,T,1)
                w = layers.Softmax(axis=1, name="pool_softmax_ooscaled")(w)                 # (B,T,1)
                x = layers.Lambda(lambda tw: tf.reduce_sum(tw[0] * tw[1], axis=1),
                                name="pool_weighted_ooscaled")([attn_out, w])

        elif rank == 2:
            x = attn_out  # already (B, F')
        else:
            raise ValueError(f"Unexpected attention output rank {rank}; expected 2 or 3.")
    else:
        # No attention: flatten the spatiotemporal map
        x = layers.Flatten(name="flatten_spatiotemporal")(x)  # (B, T*32*64)

    # Small bottleneck before latent heads
    x = layers.Dense(64, activation="relu", name="pre_latent_dense")(x)

    # Latent heads
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling(name="z")([z_mean, z_log_var])

    return Model(inputs, [z_mean, z_log_var, z], name="cnn_encoder")
