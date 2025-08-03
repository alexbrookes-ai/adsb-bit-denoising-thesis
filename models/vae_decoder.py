from keras import layers, Model, Input, regularizers

def build_decoder(output_shape, latent_dim=16):
    """
    Builds a decoder that maps latent z to (time_steps, 32) bit-level predictions.

    Args:
        output_shape: Tuple, expected output shape (e.g., (33, 32))
        latent_dim: Dimensionality of latent space

    Returns:
        Keras Model
    """
    time_steps, bit_dim = output_shape
    output_dim = time_steps * bit_dim

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(latent_inputs)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(output_dim, activation="sigmoid")(x)
    x = layers.Reshape((time_steps, bit_dim))(x)

    return Model(latent_inputs, x, name="vae_decoder")
