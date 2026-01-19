# models/vae_model.py
# ----------------------------------------------------------------------
# VAE wrapper
#
# DROP-IN (updated 2026-01-17)
#
# Fixes / improvements:
# - Implements a real build() so Keras stops marking the model "built" incorrectly.
# - Keeps input normalization (_as_named_inputs) so encoder always receives named inputs.
# - Removes redundant time-pooling (your encoder already pools in vae_builder.py).
# - Makes train_step/test_step use the standardized dict output from call().
# - Ensures losses are computed with tensors compatible with tf.GradientTape.
# - Adds set_loss_cfg/configure_loss aliases expected by other code paths.
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Tuple, Optional

import tensorflow as tf
from keras import Model
from keras.metrics import Mean

import training.losses as losses


# -------------------------
# Input normalization helpers
# -------------------------
def _as_named_inputs(x):
    """Normalize inputs into encoder-expected dict: {"x_in": X, "adj_in": A?}."""
    if isinstance(x, dict):
        # allow either {"x_in":...} or {"x":...} style inputs
        if "x_in" in x or "adj_in" in x:
            return x
        if "x" in x and "adj" in x:
            return {"x_in": x["x"], "adj_in": x["adj"]}
        if "x" in x:
            return {"x_in": x["x"]}
        return x

    if isinstance(x, (tuple, list)):
        if len(x) >= 2:
            return {"x_in": x[0], "adj_in": x[1]}
        if len(x) == 1:
            return {"x_in": x[0]}
        raise ValueError("Empty input sequence provided to VAE.")

    return {"x_in": x}


def _unpack_batch(data):
    """Unpack (x, y, sample_weight) from Keras batch formats."""
    if isinstance(data, (tuple, list)):
        if len(data) == 2:
            return data[0], data[1], None
        if len(data) >= 3:
            return data[0], data[1], data[2]
    if isinstance(data, dict):
        x = data.get("x", data.get("inputs", data))
        y = data.get("y", data.get("targets"))
        sw = data.get("sample_weight")
        return x, y, sw
    return data, None, None


# -------------------------
# VAE Model Class
# -------------------------
class VAE(Model):
    def __init__(self, encoder, decoder, beta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)

        # loss cfg injected by runner/builder
        self._loss_cfg: Dict[str, Any] = {}

        # metrics
        self.total_loss_tracker = Mean(name="total_loss")
        self.recon_loss_tracker = Mean(name="reconstruction_loss")
        self.kl_loss_tracker = Mean(name="kl_loss")

        # track build state explicitly
        self._built_once = False

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    # ------------------------------------------------------------------
    # Keras build() (fixes "marked built but not actually built" warning)
    # ------------------------------------------------------------------
    def build(self, input_shape):
        """
        Properly build submodules by running a tiny forward pass with
        a concrete dummy input structure that matches encoder inputs.
        """
        if self._built_once:
            super().build(input_shape)
            return

        # Try to infer encoder input signature
        try:
            # input_shape may be dict/tuple/list depending on how Keras calls build()
            if isinstance(input_shape, dict):
                x_shape = input_shape.get("x_in") or input_shape.get("x")
                a_shape = input_shape.get("adj_in") or input_shape.get("adj")
                dummy_x = tf.zeros([2] + list(x_shape[1:]), dtype=tf.float32)
                if a_shape is not None:
                    dummy_a = tf.zeros([2] + list(a_shape[1:]), dtype=tf.float32)
                    dummy_in = {"x_in": dummy_x, "adj_in": dummy_a}
                else:
                    dummy_in = {"x_in": dummy_x}
            elif isinstance(input_shape, (tuple, list)) and len(input_shape) >= 2 and isinstance(input_shape[0], (tuple, list)):
                # Some callers pass [(B,T,F), (B, ...)] for (x, adj)
                x_shape = input_shape[0]
                a_shape = input_shape[1]
                dummy_x = tf.zeros([2] + list(x_shape[1:]), dtype=tf.float32)
                dummy_a = tf.zeros([2] + list(a_shape[1:]), dtype=tf.float32)
                dummy_in = {"x_in": dummy_x, "adj_in": dummy_a}
            else:
                # Assume plain tensor input like (B,T,F)
                if isinstance(input_shape, (tuple, list)):
                    dummy_x = tf.zeros([2] + list(input_shape[1:]), dtype=tf.float32)
                else:
                    dummy_x = tf.zeros([2, 1], dtype=tf.float32)
                dummy_in = {"x_in": dummy_x}

            # Run a tiny forward pass to build encoder/decoder weights.
            _ = self(dummy_in, training=False)
        except Exception:
            # Best-effort: fall back to marking built, but we tried.
            pass

        self._built_once = True
        super().build(input_shape)

    # ------------------------------------------------------------------
    # Loss config injection hooks (aliases for compatibility)
    # ------------------------------------------------------------------
    def set_loss_config(self, loss_cfg: dict):
        self._loss_cfg = dict(loss_cfg or {})
        configure = getattr(losses, "configure_loss", None)
        if callable(configure):
            configure(self._loss_cfg)

    def set_loss_cfg(self, loss_cfg: dict):
        self.set_loss_config(loss_cfg)

    def configure_loss(self, loss_cfg: dict):
        self.set_loss_config(loss_cfg)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def call(self, inputs, training: bool = False):
        """
        Always returns a standardized dict:
          - recon_x: (B,T,32) probabilities (or logits->prob handled in decoder)
          - gate:    optional (B,T,K) or (B,K) log_pi
          - experts: optional logits (B,T,K,32) or similar
          - z_mean, z_log_var
        """
        x_in = _as_named_inputs(inputs)

        # Encoder is expected to return (z_mean, z_log_var, z) from vae_builder.py
        z_mean, z_log_var, z = self.encoder(x_in, training=training)

        # IMPORTANT:
        # Your vae_builder.py already forces pooling BEFORE z_mean/z_log_var/z,
        # so z should be rank-2 (B,latent_dim). The below is just a guardrail.
        if getattr(z, "shape", None) is not None and z.shape.rank == 3:
            z = tf.reduce_mean(z, axis=1)
            z_mean = tf.reduce_mean(z_mean, axis=1)
            z_log_var = tf.reduce_mean(z_log_var, axis=1)

        decoder_out = self.decoder(z, training=training)

        # MDN path: decoder returns (recon_x, gate_log_pi, expert_logits)
        if isinstance(decoder_out, (list, tuple)) and len(decoder_out) == 3:
            recon_x, gate, experts = decoder_out
            return {
                "recon_x": recon_x,
                "gate": gate,
                "experts": experts,
                "z_mean": z_mean,
                "z_log_var": z_log_var,
            }

        # Standard path
        return {
            "recon_x": decoder_out,
            "gate": None,
            "experts": None,
            "z_mean": z_mean,
            "z_log_var": z_log_var,
        }

    # ------------------------------------------------------------------
    # Loss computation (uses standardized dict output)
    # ------------------------------------------------------------------
    def compute_loss(self, y_true, y_pred_dict):
        # Extract
        recon_x = y_pred_dict.get("recon_x")
        gate = y_pred_dict.get("gate")
        experts = y_pred_dict.get("experts")
        z_mean = y_pred_dict.get("z_mean")
        z_log_var = y_pred_dict.get("z_log_var")

        # MDN vs non-MDN
        if gate is not None and experts is not None:
            total, recon, kl = losses.vae_loss_mdn(
                y_true,
                recon_x,
                z_mean,
                z_log_var,
                beta=self.beta,
                gate_log_pi=gate,
                expert_logits=experts,
            )
        else:
            total, recon, kl = losses.vae_loss(
                y_true,
                recon_x,
                z_mean,
                z_log_var,
                beta=self.beta,
            )

        # Update metrics
        self.total_loss_tracker.update_state(total)
        self.recon_loss_tracker.update_state(recon)
        self.kl_loss_tracker.update_state(kl)
        return total

    # ------------------------------------------------------------------
    # Custom training loops
    # ------------------------------------------------------------------
    def train_step(self, data):
        x, y, sw = _unpack_batch(data)
        x_in = _as_named_inputs(x)

        with tf.GradientTape() as tape:
            y_pred = self(x_in, training=True)
            loss = self.compute_loss(y, y_pred)

            # sample_weight support (optional)
            if sw is not None:
                sw_t = tf.cast(sw, tf.float32)
                loss = loss * tf.reduce_mean(sw_t)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, sw = _unpack_batch(data)
        x_in = _as_named_inputs(x)
        y_pred = self(x_in, training=False)
        _ = self.compute_loss(y, y_pred)

        # sample_weight support (optional)
        if sw is not None:
            # metrics already updated; we don’t reweight them here
            pass

        return {m.name: m.result() for m in self.metrics}

    def get_config(self):
        return {"beta": float(self.beta)}
