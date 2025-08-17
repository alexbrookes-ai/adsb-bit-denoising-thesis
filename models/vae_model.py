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


def _pool_time_if_sequence(t):
    """If t is (B,T,D), average over time -> (B,D); else return as-is."""
    # Prefer static rank when available
    if getattr(t, "shape", None) is not None and t.shape.rank == 3:
        return tf.reduce_mean(t, axis=1)
    # Dynamic fallback
    try:
        return tf.cond(
            tf.equal(tf.rank(t), 3),
            lambda: tf.reduce_mean(t, axis=1),
            lambda: t,
        )
    except Exception:
        return t


class VAE(Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        """
        Variational Autoencoder with:
          • Named-input normalization for encoders ({"x_in": ..., "adj_in": ...})
          • Time pooling of latent parameters so decoder always gets (B, D)
        """
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)

        # Reparameterization (we'll resample from the pooled params)
        self.reparam = Sampling(name="reparam")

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
    # Internal helper
    # -------------------------
    def _encode_pool_and_sample(self, x, training: bool):
        """Run encoder, pool latent params over time if needed, then sample a vector latent."""
        z_mean, z_log_var, _z_raw = self.encoder(x, training=training)
        z_mean_v = _pool_time_if_sequence(z_mean)
        z_log_v  = _pool_time_if_sequence(z_log_var)
        z_vec    = self.reparam([z_mean_v, z_log_v])  # (B, D)
        return z_mean_v, z_log_v, z_vec

    # -------------------------
    # Train / Test steps
    # -------------------------
    def train_step(self, data):
        # Unpack (x, y) — x can be dict / (X,A) / X
        x, y = data
        x = _as_named_inputs(x)

        with tf.GradientTape() as tape:
            z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=True)
            reconstruction = self.decoder(z_vec, training=True)
            total_loss, recon_loss, kl_loss = vae_loss(
                y, reconstruction, z_mean_v, z_log_v, beta=self.beta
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
        x, y = data
        x = _as_named_inputs(x)

        z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=False)
        reconstruction = self.decoder(z_vec, training=False)
        total_loss, recon_loss, kl_loss = vae_loss(
            y, reconstruction, z_mean_v, z_log_v, beta=self.beta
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
        _, _, z_vec = self._encode_pool_and_sample(inputs, training=training)
        return self.decoder(z_vec, training=training)

    def eval(self, x, y):
        """Returns total loss (reconstruction + KL) for evaluation."""
        x = _as_named_inputs(x)
        z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=False)
        reconstruction = self.decoder(z_vec, training=False)
        total_loss, _, _ = vae_loss(y, reconstruction, z_mean_v, z_log_v, beta=self.beta)
        return total_loss

    def test_eval(self, x, y):
        """Returns RMSE for test-time reporting. Assumes y & recon are (N, rf, 32)."""
        reconstruction = self(x, training=False)
        per_sample_mse = ops.mean(ops.square(y - reconstruction), axis=[1, 2])
        return ops.mean(ops.sqrt(per_sample_mse))

    # -------------------------
    # Serialization notes
    # -------------------------
    def get_config(self):
        return {"beta": float(self.beta)}

