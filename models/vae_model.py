# ----------------------------------------------------------------------
# VAE wrapper (Updated 2026-02-17 - LOSS CALL FIX)
# ----------------------------------------------------------------------

from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.metrics import Mean
import training.losses as losses

def _as_named_inputs(x):
    """Normalizes various input formats into a standard dictionary."""
    if isinstance(x, dict):
        if "x_in" in x or "adj_in" in x: 
            return x
        if "x" in x: 
            return {"x_in": x["x"]}
        return x
    if isinstance(x, (tuple, list)):
        if len(x) >= 2: 
            return {"x_in": x[0], "adj_in": x[1]}
        return {"x_in": x[0]}
    return {"x_in": x}

class VAE(Model):
    def __init__(self, encoder, decoder, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        # Assigning to self.encoder/decoder is CRITICAL for Keras variable tracking
        self.encoder = encoder 
        self.decoder = decoder
        self.beta = float(beta)

        self.total_loss_tracker = Mean(name="total_loss")
        self.recon_loss_tracker = Mean(name="reconstruction_loss")
        self.kl_loss_tracker = Mean(name="kl_loss")
        self._built_once = False

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def build(self, input_shape):
        """Forces variable registration via a concrete dummy pass (x_in + optional adj_in)."""
        if self._built_once:
            return

        # 1) Determine encoder input signature (names)
        try:
            enc_inputs = getattr(self.encoder, "inputs", None)  # list of KerasTensors if Functional
            enc_names = [getattr(t, "name", "") for t in (enc_inputs or [])]
        except Exception:
            enc_inputs, enc_names = None, []

        expects_adj = any("adj_in" in (n or "") for n in enc_names)

        # 2) Extract x_in shape for dummy pass
        if isinstance(input_shape, dict):
            core_shape = input_shape.get("x_in", input_shape.get("x", None))
            if core_shape is None:
                core_shape = list(input_shape.values())[0]
        else:
            core_shape = input_shape  # typically (None, T, F)

        # 3) Convert (None, T, F) to concrete (B, T, F)
        static_shape = [s if (s is not None and not isinstance(s, str)) else 1 for s in core_shape]
        if len(static_shape) != 3:
            raise ValueError(f"[VAE.build] Expected input shape (B,T,F), got {static_shape}")

        B, T, F = static_shape[0], static_shape[1], static_shape[2]

        # 4) Dummy pass to initialize all sub-layer weights
        try:
            dummy_x = tf.zeros((B, T, F), dtype=tf.float32)

            if expects_adj:
                # Must match encoder_factory: adj_in shape = (T-1, 4, 4)
                dummy_adj = tf.zeros((B, max(0, T - 1), 4, 4), dtype=tf.float32)
                _ = self.call({"x_in": dummy_x, "adj_in": dummy_adj}, training=False)
            else:
                _ = self.call({"x_in": dummy_x}, training=False)

        except Exception as e:
            print(f"[VAE.build] Warning: Dummy pass failed (this may be okay): {e}")

        self._built_once = True
        super().build(input_shape)


    def call(self, inputs, training: bool = False):
        x_in = _as_named_inputs(inputs)

        # 1. Encode: Expects (z_mean, z_log_var, z)
        res = self.encoder(x_in, training=training)
        z_mean, z_log_var, z = res[0], res[1], res[2]

        # 2. Sequence Pooling: Ensure z is 2D (Batch, Latent_Dim)
        # If encoder output is (B, T, D), we mean-pool across time
        if len(z.shape) == 3:
            z = tf.reduce_mean(z, axis=1)
            z_mean = tf.reduce_mean(z_mean, axis=1)
            z_log_var = tf.reduce_mean(z_log_var, axis=1)

        # 3. Decode: Reconstruct from latent space
        decoder_out = self.decoder(z, training=training)

        # 4. Return simple reconstruction (no MDN)
        return {
            "recon_x": decoder_out,
            "z_mean": z_mean, 
            "z_log_var": z_log_var
        }

    def train_step(self, data):
        # Handle (x, y) or (x, y, sample_weight)
        if isinstance(data, tuple):
            if len(data) == 3: 
                x, y, sw = data
            elif len(data) == 2: 
                x, y, sw = data[0], data[1], None
            else: 
                x, y, sw = data[0], None, None
        else:
            x, y, sw = data, None, None

        with tf.GradientTape() as tape:
            y_pred = self(x, training=True)
            loss = self.compute_loss(y, y_pred)
            if sw is not None:
                loss = loss * tf.cast(sw, loss.dtype)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {m.name: m.result() for m in self.metrics}

    def compute_loss(self, y_true, y_pred):
        """
        Unified VAE loss calculation using custom logic from losses.py.
        
        CRITICAL FIX: Only pass the 4 required arguments to vae_loss().
        No MDN-specific arguments (gate_log_pi, expert_logits).
        """
        # Call vae_loss with ONLY the 4 standard arguments
        total, recon, kl = losses.vae_loss(
            y_true, 
            y_pred["recon_x"], 
            y_pred["z_mean"], 
            y_pred["z_log_var"], 
            beta=self.beta
        )
        
        self.total_loss_tracker.update_state(total)
        self.recon_loss_tracker.update_state(recon)
        self.kl_loss_tracker.update_state(kl)
        return total

    def test_step(self, data):
        if isinstance(data, tuple): 
            x, y = data[0], data[1]
        else: 
            x, y = data, None
            
        y_pred = self(x, training=False)
        self.compute_loss(y, y_pred)
        return {m.name: m.result() for m in self.metrics}

    def predict_step(self, data):
        """
        FIX: Ensures that model.predict() returns the reconstruction tensor
        instead of the internal dictionary.
        """
        # Unpack data; Keras predict_step usually gets (x,) or (x, y, sw)
        if isinstance(data, tuple):
            x = data[0]
        else:
            x = data
            
        y_pred = self(x, training=False)
        return y_pred["recon_x"]

    # Placeholder for configuration updates
    def set_loss_cfg(self, cfg): pass
    def configure_loss(self, cfg): pass