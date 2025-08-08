# models/gnn_blocks.py
import tensorflow as tf
from keras import layers

def build_gnn_branch(
    inputs,
    out_dim: int = 64,
    num_heads: int = 4,
    d_node: int = 64,
    ff_dim: int = 128,
    dropout: float = 0.1,
    name_prefix: str = "gnn",
):
    """
    Inputs
      - inputs: (B, T, N=32, F=1) bit states over time (float 0/1 from bitmaps)

    Output
      - (B, T, out_dim) sequence features for fusion/attention

    Design:
      1) Node-mixing per time slice with MultiHeadAttention over the 32 bits (nodes).
         This is a graph-ish message passing without external GNN libs.
      2) Soft rule features (no hard threshold) that reflect:
         - exponent/fraction 'hold', increase/decrease mass, residual 'bucket' flows
         - sign hold/flip probability proxies
      3) Fuse node-mixed track with rule features and project to out_dim.
    """
    if len(inputs.shape) != 4:
        raise ValueError(f"{name_prefix}: expected (B,T,N,F) rank-4, got {inputs.shape}")

    # Static dims if available
    T_static = inputs.shape[1]
    N_static = inputs.shape[2]  # expected 32

    # =============== Track A: Node mixing per time step (attend over nodes) ===============
    # (B,T,N,F) -> (B,T,N,d_node) via a small MLP
    x_nodes = layers.Dense(d_node, name=f"{name_prefix}_node_proj")(inputs)

    # Multi-head attention across nodes, for each time step independently.
    # Shape trick: (B,T,N,d) -> (B*T, N, d), run MHA, then reshape back.
    def merge_bt(x):
        b = tf.shape(x)[0]
        t = tf.shape(x)[1]
        n = tf.shape(x)[2]
        d = tf.shape(x)[3]
        return tf.reshape(x, (b * t, n, d))

    def unmerge_bt(x):
        b_t = tf.shape(x)[0]
        n = tf.shape(x)[1]
        d = tf.shape(x)[2]
        # Use static T if known; otherwise infer at runtime
        if T_static is not None:
            t = T_static
            b = b_t // t
        else:
            # fall back to reading T from a saved tensor on the side if needed
            # here we assume T is known at build time; if not, raise for clarity
            raise ValueError(f"{name_prefix}: time dimension T must be static for unmerge.")
        return tf.reshape(x, (b, t, n, d))

    x_bt = layers.Lambda(merge_bt, name=f"{name_prefix}_mergeBT")(x_nodes)  # (B*T, N, d_node)

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=max(1, d_node // num_heads),
        dropout=dropout,
        name=f"{name_prefix}_mha_nodes",
    )(x_bt, x_bt, x_bt)  # (B*T, N, d_node)

    # Residual + norm + FFN
    x_bt = layers.Add(name=f"{name_prefix}_res1")([x_bt, attn])
    x_bt = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_ln1")(x_bt)
    f_bt = layers.Dense(ff_dim, activation="relu", name=f"{name_prefix}_ff1")(x_bt)
    f_bt = layers.Dropout(dropout, name=f"{name_prefix}_drop1")(f_bt)
    f_bt = layers.Dense(d_node, name=f"{name_prefix}_ff2")(f_bt)
    x_bt = layers.Add(name=f"{name_prefix}_res2")([x_bt, f_bt])
    x_bt = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_ln2")(x_bt)

    # Back to (B,T,N,d_node)
    x_nodes = layers.Lambda(unmerge_bt, name=f"{name_prefix}_unmergeBT")(x_bt)

    # Pool across nodes -> (B,T,d_node)
    node_seq = layers.Lambda(lambda z: tf.reduce_mean(z, axis=2), name=f"{name_prefix}_mean_nodes")(x_nodes)

    # =============== Track B: Soft rule features (no hard threshold) ===============
    def soft_rule_feats(x):
        # x: (B,T,N,1) -> squeeze last dim
        x = tf.squeeze(x, axis=-1)
