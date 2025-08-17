# models/sampling.py
import tensorflow as tf
from keras import layers

class Sampling(layers.Layer):
    """
    Reparameterization trick:
      z = z_mean + exp(0.5 * z_log_var) * epsilon
    Supports vector latents [B, D] and sequence latents [B, T, D].
    Output shape matches z_mean exactly.
    """
    def call(self, inputs):
        z_mean, z_log_var = inputs
        # Ensure tensors (will be KerasTensors under graph mode)
        z_mean = tf.convert_to_tensor(z_mean)
        z_log_var = tf.convert_to_tensor(z_log_var)

        # Sample epsilon with same shape as z_mean
        epsilon = tf.random.normal(shape=tf.shape(z_mean), dtype=z_mean.dtype)
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    def compute_output_shape(self, input_shape):
        # Mirror z_mean's shape
        return input_shape[0]

    def get_config(self):
        return super().get_config()

