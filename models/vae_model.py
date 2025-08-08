import tensorflow as tf
from keras import Model, ops
from keras.metrics import Mean
from training.losses import vae_loss
from models.sampling import Sampling  # In case needed for config loading


class VAE(Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        """
        Variational Autoencoder model with custom training and evaluation logic.

        Args:
            encoder: Keras model that returns [z_mean, z_log_var, z]
            decoder: Keras model that maps z → reconstruction
            beta: Weighting factor for KL divergence
        """
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta

        self.total_loss_tracker = Mean(name="total_loss")
        self.recon_loss_tracker = Mean(name="reconstruction_loss")
        self.kl_loss_tracker = Mean(name="kl_loss")

    @property
    def metrics(self):
        # Keras will reset_state() on these between epochs
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        # Unpack (x, y) — adjust if you’re passing dicts
        x, y = data

        # Use TensorFlow's tape, not keras.ops
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstruction = self.decoder(z, training=True)

            # Your custom loss should return (total, recon, kl)
            total_loss, recon_loss, kl_loss = vae_loss(
                y, reconstruction, z_mean, z_log_var, beta=self.beta
            )

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    def call(self, inputs, training=False):
        """
        Forward pass: returns reconstruction from input data.
        """
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def eval(self, x, y):
        """
        Returns total loss (reconstruction + KL) for evaluation.
        """
        z_mean, z_log_var, z = self.encoder(x, training=False)
        reconstruction = self.decoder(z, training=False)
        total_loss, _, _ = vae_loss(
            y, reconstruction, z_mean, z_log_var, beta=self.beta
        )
        return total_loss

    def test_eval(self, x, y):
        """
        Returns RMSE for test-time reporting.
        Shape assumptions: y and reconstruction are (N, rf, 32).
        """
        reconstruction = self(x, training=False)
        # RMSE over (rf, 32) per sample, then mean across batch
        per_sample_mse = ops.mean(ops.square(y - reconstruction), axis=[1, 2])
        return ops.mean(ops.sqrt(per_sample_mse))

    # Serialization of a subclassed Model that holds submodels is tricky.
    # Save encoder/decoder separately as you’re already doing.
    def get_config(self):
        # Only keep lightweight, serializable hyperparams here.
        return {"beta": float(self.beta)}

    @classmethod
    def from_config(cls, config):
        # Encoder/decoder must be provided by the caller; this is a stub.
        raise NotImplementedError(
            "Use VAE(encoder, decoder, beta=...) directly; "
            "save/load encoder and decoder separately."
        )

