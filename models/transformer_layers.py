from keras import layers

# =========================
# Local (self) attention
# =========================
def add_local_attention(
    x,
    *,
    num_heads: int = 4,
    d_model: int = 128,
    ff_dim: int = 256,
    dropout: float = 0.1,
    name: str = "local_attn",
):
    """
    Transformer-style self-attention over a 1D sequence.

    Expects:
      x: (B, T, F) or (B, T). If (B, T) it will be promoted to (B, T, 1).

    Returns:
      (B, T, d_model); caller can pool or flatten downstream.
    """
    # Normalize to (B, T, F)
    if len(x.shape) == 2:
        # (B, T) -> (B, T, 1)
        x = layers.Reshape((-1, 1), name=f"{name}_ensure_feat")(x)
    elif len(x.shape) != 3:
        raise ValueError(f"{name} expects rank-2 or rank-3 tensor, got rank-{len(x.shape)} with shape {x.shape}")

    # Project to model dim
    h = layers.Dense(d_model, name=f"{name}_proj")(x)  # (B, T, d)

    # Self-attention
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout,
        name=f"{name}_mha",
    )(query=h, value=h, key=h)  # (B, T, d)

    # Residual + norm
    h = layers.Add(name=f"{name}_res1")([h, attn])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)

    # Position-wise FFN
    f = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(h)
    f = layers.Dropout(dropout, name=f"{name}_drop")(f)
    f = layers.Dense(d_model, name=f"{name}_ffn2")(f)

    # Residual + norm
    y = layers.Add(name=f"{name}_res2")([h, f])
    y = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(y)

    return y  # (B, T, d_model)


# =========================
# Cross-modal attention
# =========================
def add_cross_modal_attention(
    cnn_seq,
    gnn_seq,
    *,
    num_heads: int = 4,
    d_model: int = 128,
    ff_dim: int = 256,
    dropout: float = 0.1,
    name: str = "xattn",
):
    """
    Cross-modal attention over time: CNN attends to GNN.

    Expects:
      cnn_seq: (B, T, Fc)
      gnn_seq: (B, T, Fg)
      (T must match; we align along the time axis.)

    Returns:
      fused_seq: (B, T, d_model)
    """
    if len(cnn_seq.shape) == 2:
        cnn_seq = layers.Reshape((-1, 1), name=f"{name}_cnn_expand")(cnn_seq)  # (B, 1, Fc) -> degenerate time
    if len(gnn_seq.shape) == 2:
        gnn_seq = layers.Reshape((-1, 1), name=f"{name}_gnn_expand")(gnn_seq)  # (B, 1, Fg)

    if len(cnn_seq.shape) != 3 or len(gnn_seq.shape) != 3:
        raise ValueError(f"{name} expects rank-3 sequences: got {cnn_seq.shape=} and {gnn_seq.shape=}")

    # Optionally you could add logic to reconcile different T; for now, require equality.
    # Keras shapes can be None at build-time, so only strict check if both are known.
    if (cnn_seq.shape[1] is not None) and (gnn_seq.shape[1] is not None) and (cnn_seq.shape[1] != gnn_seq.shape[1]):
        raise ValueError(f"{name}: time dimensions must match, got Tcnn={cnn_seq.shape[1]} vs Tgnn={gnn_seq.shape[1]}")

    # Project both to the same model dimension
    q = layers.Dense(d_model, name=f"{name}_cnn_proj")(cnn_seq)  # (B, T, d)
    kv = layers.Dense(d_model, name=f"{name}_gnn_proj")(gnn_seq) # (B, T, d)

    # Cross attention: query = CNN, key/value = GNN
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=d_model // num_heads,
        dropout=dropout,
        name=f"{name}_mha",
    )(query=q, value=kv, key=kv)  # (B, T, d)

    # Residual + norm
    h = layers.Add(name=f"{name}_res1")([q, attn])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(h)

    # Position-wise FFN
    f = layers.Dense(ff_dim, activation="relu", name=f"{name}_ffn1")(h)
    f = layers.Dropout(dropout, name=f"{name}_drop")(f)
    f = layers.Dense(d_model, name=f"{name}_ffn2")(f)

    # Residual + norm
    y = layers.Add(name=f"{name}_res2")([h, f])
    y = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(y)

    return y  # (B, T, d_model)
