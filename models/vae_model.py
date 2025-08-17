# models/vae_model.py
import tensorflow as tf
from keras import Model, ops
from keras.metrics import Mean
from training.losses import vae_loss
from models.sampling import Sampling  # kept for config/loader compatibility


def _as_named_inputs(x):
    """
    Normalize inputs to the encoder's expected named dict:
      - {"x_in": X, "adj_in": A} if GNN
      - {"x_in": X} for CNN-only
    Accepts legacy forms: raw tensor, (X, A), [X, A], or (X,).
    """
    if isinstance(x, dict):
        return x
    if isinstance(x, (tuple, list)):
        if len(x) >= 2:
            return {"x_in": x[0], "adj_in": x[1]}
        elif len(x) == 1:
            return {"x_in": x[0]}
        else:
            raise ValueError("Empty input sequence provided to VAE.")
    # raw tensor -> x_in
    return {"x_in": x}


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
        self.beta = float(beta)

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

    # -------------------------
    # Train / Test steps
    # -------------------------
    def train_step(self, data):
        # Unpack (x, y) — x can be dict / (X,A) / X
        x, y = data
        x = _as_named_inputs(x)

        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstruction = self.decoder(z, training=True)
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

    def test_step(self, data):
        # Enables validation during fit(..., validation_data=...)
        x, y = data
        x = _as_named_inputs(x)

        z_mean, z_log_var, z = self.encoder(x, training=False)
        reconstruction = self.decoder(z, training=False)
        total_loss, recon_loss, kl_loss = vae_loss(
            y, reconstruction, z_mean, z_log_var, beta=self.beta
        )

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    # -------------------------
    # Forward + helpers
    # -------------------------
    def call(self, inputs, training=False):
        """
        Forward pass: returns reconstruction from input data.
        Accepts dict or legacy tuple/list/raw tensor inputs.
        """
        inputs = _as_named_inputs(inputs)
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def eval(self, x, y):
        """
        Returns total loss (reconstruction + KL) for evaluation.
        """
        x = _as_named_inputs(x)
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

    # -------------------------
    # Serialization notes
    # -------------------------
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

