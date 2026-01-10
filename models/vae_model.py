# models/vae_model.py
# ----------------------------------------------------------------------
# VAE wrapper
#
# DROP-IN (updated 2026-01-09 + MDN NLL support)
#
# Adds (NEW):
# - True MDN/MoE Bernoulli mixture likelihood (log-sum-exp over components)
#   when training.losses recon_type == "mdn_moe_nll".
#   This requires decoder to expose (as tensors from the forward pass graph):
#     - decoder.mdn_gate_log_pi   : (B,K) log-softmax mixture weights
#     - decoder.mdn_expert_logits : (B,K,T,32) expert Bernoulli logits
#
# Compatibility:
# - Decoder output remains (B,T,32) mixed probs so exp1_run.py/eval unchanged.
# - Non-MDN recon losses remain unchanged and graph-safe (switch_case in losses.py).
# ----------------------------------------------------------------------

import tensorflow as tf
from keras import Model, ops
from keras.metrics import Mean

import training.losses as losses
from models.sampling import Sampling  # kept for config/loader compatibility


# -------------------------
# Input normalization helpers
# -------------------------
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
    return {"x_in": x}


def _pool_time_if_sequence(t):
    """If t is (B,T,D), average over time -> (B,D); else return as-is."""
    if getattr(t, "shape", None) is not None and t.shape.rank == 3:
        return tf.reduce_mean(t, axis=1)
    # Fallback if shape is dynamic
    try:
        return tf.cond(
            tf.equal(tf.rank(t), 3),
            lambda: tf.reduce_mean(t, axis=1),
            lambda: t,
        )
    except Exception:
        return t


def _unpack_batch(data):
    """
    Supports:
      - (x, y)
      - (x, y, sample_weight)
      - {"x":..., "y":...} or {"inputs":..., "targets":...} (best-effort)
      - Keras sometimes passes ((x,...), y) as well; we handle that too.

    Returns: (x, y, sample_weight_or_None)
    """
    if isinstance(data, (tuple, list)):
        if len(data) == 2:
            return data[0], data[1], None
        if len(data) >= 3:
            return data[0], data[1], data[2]
        raise ValueError("Empty batch provided to train/test step.")

    if isinstance(data, dict):
        for xk in ("x", "inputs", "input", "features"):
            if xk in data:
                x = data[xk]
                break
        else:
            x = data

        y = None
        for yk in ("y", "targets", "target", "labels"):
            if yk in data:
                y = data[yk]
                break
        sw = data.get("sample_weight", None)
        if y is None:
            raise ValueError("Dict batch did not contain targets (y/targets/labels).")
        return x, y, sw

    raise TypeError(f"Unsupported batch type: {type(data)}")


# -------------------------
# Recon type helper(s)
# -------------------------
def _recon_type(loss_cfg: dict) -> str:
    try:
        return str((loss_cfg or {}).get("recon_type", "")).lower().strip()
    except Exception:
        return ""


def _is_mdn_nll_recon_type(loss_cfg: dict) -> bool:
    # Must match your losses.py id map / string
    rt = _recon_type(loss_cfg)
    return rt in ("mdn_moe_nll",)


class VAE(Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        """
        Variational Autoencoder with:
          • Named-input normalization for encoders ({"x_in": ..., "adj_in": ...})
          • Time pooling of latent parameters so decoder always gets (B, D)
          • Loss-config injection hooks for per-run sweeps (exp0/exp1/exp2)
          • NEW: MDN/MoE Bernoulli mixture NLL option (mdn_moe_nll)
        """
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)

        self.reparam = Sampling(name="reparam")
        self._loss_cfg = {}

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

    # -------------------------
    # Loss config injection hooks
    # -------------------------
    def set_loss_config(self, loss_cfg: dict):
        if loss_cfg is None:
            loss_cfg = {}
        if not isinstance(loss_cfg, dict):
            raise TypeError(f"loss_cfg must be a dict; got {type(loss_cfg)}")

        self._loss_cfg = dict(loss_cfg)

        configure = getattr(losses, "configure_loss", None)
        if callable(configure):
            try:
                configure(self._loss_cfg)
                reset_sv = getattr(losses, "reset_soft_value_warmup", None)
                if callable(reset_sv):
                    reset_sv()
            except Exception as e:
                print(f"[WARN] VAE.set_loss_config: losses.configure_loss(loss_cfg) failed: {e}")

    set_loss_cfg = set_loss_config
    configure_loss = set_loss_config

    # -------------------------
    # Internal helpers
    # -------------------------
    def _encode_pool_and_sample(self, x, training: bool):
        enc_out = self.encoder(x, training=training)

        if isinstance(enc_out, (list, tuple)) and len(enc_out) >= 2:
            z_mean = enc_out[0]
            z_log_var = enc_out[1]
        elif isinstance(enc_out, dict) and ("z_mean" in enc_out) and ("z_log_var" in enc_out):
            z_mean = enc_out["z_mean"]
            z_log_var = enc_out["z_log_var"]
        else:
            raise ValueError(
                "Encoder output format not understood. Expected (z_mean, z_log_var, ...) or dict with "
                "'z_mean' and 'z_log_var'."
            )

        z_mean_v = _pool_time_if_sequence(z_mean)
        z_log_v = _pool_time_if_sequence(z_log_var)
        z_vec = self.reparam([z_mean_v, z_log_v])  # (B, D)
        return z_mean_v, z_log_v, z_vec

    def _kl_loss(self, z_mean_v, z_log_v):
        kl = -0.5 * tf.reduce_sum(
            1.0 + z_log_v - tf.square(z_mean_v) - tf.exp(z_log_v),
            axis=-1,
        )
        return tf.reduce_mean(kl)

    def _current_loss_cfg(self) -> dict:
        # Prefer model-injected cfg, fallback to losses module globals if present.
        if isinstance(getattr(self, "_loss_cfg", None), dict) and self._loss_cfg:
            return self._loss_cfg
        try:
            if hasattr(losses, "_LOSS_CFG") and isinstance(losses._LOSS_CFG, dict):
                return losses._LOSS_CFG
        except Exception:
            pass
        return {}

    def _get_mdn_tensors_from_decoder(self):
        """
        MDN tensors MUST come from the current forward pass graph.
        In your mdn decoder, you attached:
          decoder.mdn_gate_log_pi   (a Tensor)
          decoder.mdn_expert_logits (a Tensor)
        """
        gate_log_pi = getattr(self.decoder, "mdn_gate_log_pi", None)
        expert_logits = getattr(self.decoder, "mdn_expert_logits", None)
        return gate_log_pi, expert_logits

    # -------------------------
    # Train / Test steps
    # -------------------------
    def train_step(self, data):
        x, y, sample_weight = _unpack_batch(data)
        x = _as_named_inputs(x)
        loss_cfg = self._current_loss_cfg()

        with tf.GradientTape() as tape:
            z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=True)
            reconstruction = self.decoder(z_vec, training=True)  # (B,T,32)

            if _is_mdn_nll_recon_type(loss_cfg):
                gate_log_pi, expert_logits = self._get_mdn_tensors_from_decoder()

                if expert_logits is None or gate_log_pi is None:
                    raise RuntimeError("MDN tensors not available from decoder.")

                total_loss, recon_loss, kl_loss = losses.vae_loss_mdn(
                    y_true=y,
                    y_pred=reconstruction,
                    z_mean=z_mean_v,
                    z_log_var=z_log_v,
                    beta=self.beta,
                    gate_log_pi=gate_log_pi,
                    expert_logits=expert_logits,
                )
            else:
                total_loss, recon_loss, kl_loss = losses.vae_loss(
                    y, reconstruction, z_mean_v, z_log_v, beta=self.beta
                )

            if sample_weight is not None:
                sw = ops.cast(sample_weight, "float32")
                sw = ops.mean(sw)
                total_loss = total_loss * sw
                recon_loss = recon_loss * sw
                kl_loss = kl_loss * sw

        trainable_weights = self.trainable_weights
        gradients = tape.gradient(total_loss, trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, trainable_weights))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.recon_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


    def test_step(self, data):
        x, y, sample_weight = _unpack_batch(data)
        x = _as_named_inputs(x)
        loss_cfg = self._current_loss_cfg()

        z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=False)
        reconstruction = self.decoder(z_vec, training=False)

        if _is_mdn_nll_recon_type(loss_cfg):
            gate_log_pi, expert_logits = self._get_mdn_tensors_from_decoder()

            if expert_logits is None:
                raise RuntimeError(
                    "recon_type=mdn_moe_nll requested but decoder.mdn_expert_logits is None in test_step."
                )
            if gate_log_pi is None:
                raise RuntimeError(
                    "recon_type=mdn_moe_nll requested but decoder.mdn_gate_log_pi is None in test_step."
                )

            total_loss, recon_loss, kl_loss = losses.vae_loss_mdn(
                y_true=y,
                y_pred=reconstruction,
                z_mean=z_mean_v,
                z_log_var=z_log_v,
                beta=self.beta,
                gate_log_pi=gate_log_pi,
                expert_logits=expert_logits,
            )
        else:
            total_loss, recon_loss, kl_loss = losses.vae_loss(
                y, reconstruction, z_mean_v, z_log_v, beta=self.beta
            )

        if sample_weight is not None:
            sw = tf.cast(sample_weight, tf.float32)
            sw = ops.mean(sw)
            total_loss = total_loss * sw
            recon_loss = recon_loss * sw
            kl_loss = kl_loss * sw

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
        inputs = _as_named_inputs(inputs)
        _, _, z_vec = self._encode_pool_and_sample(inputs, training=training)
        return self.decoder(z_vec, training=training)

    def eval(self, x, y):
        x = _as_named_inputs(x)
        z_mean_v, z_log_v, z_vec = self._encode_pool_and_sample(x, training=False)
        reconstruction = self.decoder(z_vec, training=False)

        loss_cfg = self._current_loss_cfg()
        if _is_mdn_nll_recon_type(loss_cfg):
            gate_log_pi, expert_logits = self._get_mdn_tensors_from_decoder()
            if gate_log_pi is None or expert_logits is None:
                raise RuntimeError("MDN eval requested but mdn tensors were not available from decoder.")
            total_loss, _, _ = losses.vae_loss_mdn(
                y_true=y,
                y_pred=reconstruction,
                z_mean=z_mean_v,
                z_log_var=z_log_v,
                beta=self.beta,
                gate_log_pi=gate_log_pi,
                expert_logits=expert_logits,
            )
            return total_loss

        total_loss, _, _ = losses.vae_loss(y, reconstruction, z_mean_v, z_log_v, beta=self.beta)
        return total_loss

    def test_eval(self, x, y):
        # Keeps your legacy "RMSE on probs" evaluator
        reconstruction = self(_as_named_inputs(x), training=False)
        per_sample_mse = ops.mean(ops.square(y - reconstruction), axis=[1, 2])
        return ops.mean(ops.sqrt(per_sample_mse))

    def get_config(self):
        return {"beta": float(self.beta)}
