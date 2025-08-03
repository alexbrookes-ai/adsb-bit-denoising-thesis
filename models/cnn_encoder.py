from keras import layers, Model, Input, regularizers
from data_processing.bit_utils import float_to_bitstring
from models.sampling import Sampling
from models.transformer_layers import add_local_attention  # Optional

def build_cnn_encoder(input_shape, latent_dim=16, use_attention=False):
    """
    CNN-only encoder for VAE.

    Args:
        input_shape: (time_steps, 32) — input tensor shape per sample
        latent_dim: Dimensionality of latent space
        use_attention: Whether to apply local attention (for Experiment 3)

    Returns:
        Keras Model: encoder that outputs [z_mean, z_log_var, z]
    """
    inputs = Input(shape=input_shape)  # (time_steps, 32)

    # Expand dims for Conv2D: (batch, time_steps, 32, 1)
    x = layers.Reshape((input_shape[0], input_shape[1], 1))(inputs)

    # CNN stack
    x = layers.Conv2D(32, kernel_size=(3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv2D(64, kernel_size=(3, 3), padding="same", activation="relu",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Flatten()(x)

    if use_attention:
        x = add_local_attention(x, units=128)

    x = layers.Dense(64, activation="relu")(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])

    return Model(inputs, [z_mean, z_log_var, z], name="cnn_encoder")
