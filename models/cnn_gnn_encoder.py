from keras import layers, Model, Input, regularizers
from models.sampling import Sampling
from models.cnn_encoder import build_cnn_encoder
from models.transformer_layers import add_cross_modal_attention
from models.gnn_blocks import build_gnn_branch  # To be implemented separately

def build_multi_encoder(cnn_input_shape, gnn_input_shape, latent_dim=16, use_cross_attention=False):
    """
    Multi-head encoder: CNN + GNN branches, optionally fused with cross-attention.

    Args:
        cnn_input_shape: Shape of CNN input, e.g., (33, 32)
        gnn_input_shape: Shape of GNN input, e.g., (33, num_nodes, node_dim)
        latent_dim: Dimension of latent space
        use_cross_attention: Whether to apply cross-attention fusion

    Returns:
        Keras Model: encoder that outputs [z_mean, z_log_var, z]
    """
    # CNN branch
    cnn_input = Input(shape=cnn_input_shape, name="cnn_input")  # (time, 32)
    x_cnn = layers.Reshape((cnn_input_shape[0], cnn_input_shape[1], 1))(cnn_input)

    x_cnn = layers.Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu")(x_cnn)
    x_cnn = layers.Dropout(0.2)(x_cnn)
    x_cnn = layers.Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu")(x_cnn)
    x_cnn = layers.Flatten()(x_cnn)

    # GNN branch
    gnn_input = Input(shape=gnn_input_shape, name="gnn_input")  # (time, num_nodes, features)
    x_gnn = build_gnn_branch(gnn_input)  # Returns a flat vector

    # Fuse branches
    if use_cross_attention:
        fused = add_cross_modal_attention(x_cnn, x_gnn)
    else:
        fused = layers.Concatenate()([x_cnn, x_gnn])

    x = layers.Dense(64, activation="relu")(fused)
    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])

    return Model(inputs=[cnn_input, gnn_input], outputs=[z_mean, z_log_var, z], name="cnn_gnn_encoder")
