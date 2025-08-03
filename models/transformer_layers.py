from keras import layers

# ----- Local Self-Attention -----
def add_local_attention(x, num_heads=4, key_dim=32, ff_dim=128):
    """
    Adds local Transformer-style self-attention to a 1D input.

    Args:
        x: Input tensor of shape (batch_size, seq_len)
        num_heads: Number of attention heads
        key_dim: Dimensionality of query/key vectors
        ff_dim: Hidden layer size for feedforward block

    Returns:
        Tensor with self-attention applied
    """
    # Reshape to (batch, seq_len, 1) if needed
    if len(x.shape) == 2:
        x = layers.Reshape((x.shape[-1], 1))(x)

    attention_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    attention_out = layers.Add()([x, attention_out])  # Residual
    attention_out = layers.LayerNormalization()(attention_out)

    ff = layers.Dense(ff_dim, activation="relu")(attention_out)
    ff = layers.Dense(x.shape[-1])(ff)
    out = layers.Add()([attention_out, ff])  # Residual
    out = layers.LayerNormalization()(out)

    return layers.Flatten()(out)

# ----- Cross-Modal Attention -----
def add_cross_modal_attention(cnn_output, gnn_output, num_heads=4, key_dim=32, ff_dim=128):
    """
    Fuses CNN and GNN feature vectors using cross-modal attention.

    Args:
        cnn_output: Tensor from CNN branch (batch, dim)
        gnn_output: Tensor from GNN branch (batch, dim)
        num_heads: Number of attention heads
        key_dim: Dim of query/key vectors

    Returns:
        Tensor fused by attention
    """
    # Project both inputs to the same shape (batch, 1, dim)
    cnn_proj = layers.Reshape((1, cnn_output.shape[-1]))(cnn_output)
    gnn_proj = layers.Reshape((1, gnn_output.shape[-1]))(gnn_output)

    # Cross attention: CNN queries GNN
    attn_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(
        query=cnn_proj, value=gnn_proj, key=gnn_proj
    )
    combined = layers.Add()([cnn_proj, attn_out])
    combined = layers.LayerNormalization()(combined)

    ff = layers.Dense(ff_dim, activation="relu")(combined)
    ff = layers.Dense(cnn_output.shape[-1])(ff)
    out = layers.Add()([combined, ff])
    out = layers.LayerNormalization()(out)

    return layers.Flatten()(out)
