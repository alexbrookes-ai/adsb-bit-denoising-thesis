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
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        x, y = data

        with ops.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstruction = self.decoder(z, training=True)
            total_loss, recon_loss, kl_loss = vae_loss(
                y, reconstruction, z_mean, z_log_var, beta=self.beta
            )

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))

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
        total_loss, _, _ = vae_loss(y, reconstruction, z_mean, z_log_var, beta=self.beta)
        return total_loss

    def test_eval(self, x, y):
        """
        Returns RMSE for test-time reporting.
        """
        reconstruction = self(x, training=False)
        return ops.mean(ops.sqrt(ops.mean(ops.square(y - reconstruction), axis=[1, 2])))

    def get_config(self):
        return {
            "encoder": self.encoder,
            "decoder": self.decoder,
            "beta": self.beta
        }

    @staticmethod
    def from_config(config):
        return VAE(**config)
