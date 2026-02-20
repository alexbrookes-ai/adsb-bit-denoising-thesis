# models/vae_decoder.py
# ----------------------------------------------------------------------
# Decoder builders for repo-native VAE
#
# DROP-IN (updated 2026-02-17, rev J)
#
# Adds:
# - Support output_shape=(32,) for center-target mode.
#   * MLP decoder returns (B,32)
# - MDN-MoE remains supported for window output (B,T,32).
#   For center output, MDN-MoE is disabled by default (raises a clear error).
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import tensorflow as tf
from keras import Model, Input, layers, regularizers


# ----------------------------
# Optional: stable MDN Bernoulli NLL
# ----------------------------
def mdn_bernoulli_nll(y_true, gate_log_pi, expert_logits, eps: float = 1e-6):
    """
    y_true:        (B,T,32) in {0,1} or [0,1]
    gate_log_pi:   (B,K) log-softmax weights
    expert_logits: (B,K,T,32) logits
    returns: scalar mean negative log-likelihood
    """
    y = tf.cast(y_true >= 0.5, tf.float32)
    p = tf.sigmoid(expert_logits)
    p = tf.clip_by_value(p, eps, 1.0 - eps)

    y4 = tf.expand_dims(y, axis=1)  # (B,1,T,32)
    loglik_per_bit = y4 * tf.math.log(p) + (1.0 - y4) * tf.math.log(1.0 - p)  # (B,K,T,32)
    loglik_k = tf.reduce_sum(loglik_per_bit, axis=[2, 3])  # (B,K)
    log_mix = tf.reduce_logsumexp(gate_log_pi + loglik_k, axis=1)  # (B,)
    return -tf.reduce_mean(log_mix)


# ----------------------------
# Helpers
# ----------------------------
def _get_decoder_cfg(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    dec = config.get("decoder", {})
    return dec if isinstance(dec, dict) else {}


def _mlp_decoder_window(output_shape: Tuple[int, int], latent_dim: int) -> Model:
    """Legacy decoder: z -> (T,32) bit probabilities via sigmoid."""
    time_steps, bit_dim = int(output_shape[0]), int(output_shape[1])
    output_dim = time_steps * bit_dim

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc1")(latent_inputs)
    x = layers.Dropout(0.2, name="dec_do1")(x)

    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc2")(x)
    x = layers.Dropout(0.2, name="dec_do2")(x)

    x = layers.Dense(output_dim, activation="sigmoid", name="dec_out")(x)
    x = layers.Reshape((time_steps, bit_dim), name="dec_reshape")(x)

    dec = Model(latent_inputs, x, name="vae_decoder")

    # For uniformity
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


def _mlp_decoder_center(bit_dim: int, latent_dim: int) -> Model:
    """Center-target decoder: z -> (32,) bit probabilities via sigmoid."""
    bit_dim = int(bit_dim)

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc1")(latent_inputs)
    x = layers.Dropout(0.2, name="dec_do1")(x)

    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc2")(x)
    x = layers.Dropout(0.2, name="dec_do2")(x)

    x = layers.Dense(bit_dim, activation="sigmoid", name="dec_out")(x)  # (B,32)

    dec = Model(latent_inputs, x, name="vae_decoder_center")

    # For uniformity
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


def _mdn_moe_bernoulli_decoder(
    output_shape: Tuple[int, int],
    latent_dim: int,
    n_components: int,
    hidden: Tuple[int, int] = (256, 256),
    dropout: float = 0.1,
    l2: float = 1e-4,
    temperature: float = 1.0,
) -> Model:
    """
    MDN-MoE Bernoulli decoder for WINDOW output:
      - output: mixture mean probability (B,T,32)
      - also returns gate_log_pi (B,K) and expert_logits (B,K,T,32)
    """
    T, D = int(output_shape[0]), int(output_shape[1])
    K = int(max(1, n_components))
    out_dim = T * D

    z_in = Input(shape=(latent_dim,), name="z")

    x = z_in
    for i, h in enumerate(hidden):
        x = layers.Dense(int(h), activation="relu", kernel_regularizer=regularizers.l2(l2), name=f"mdn_trunk_fc{i+1}")(x)
        if dropout and float(dropout) > 0:
            x = layers.Dropout(float(dropout), name=f"mdn_trunk_do{i+1}")(x)

    gate_logits = layers.Dense(K, name="mdn_gate_logits")(x)  # (B,K)
    if float(temperature) != 1.0:
        gate_logits = layers.Lambda(lambda t: t / float(temperature), name="mdn_gate_temp")(gate_logits)
    gate_log_pi = layers.Lambda(lambda t: tf.nn.log_softmax(t, axis=-1), name="mdn_gate_log_pi")(gate_logits)

    expert_logits_flat = layers.Dense(K * out_dim, name="mdn_expert_logits_flat")(x)  # (B, K*out_dim)
    expert_logits = layers.Reshape((K, T, D), name="mdn_expert_logits")(expert_logits_flat)  # (B,K,T,D)

    probs_k = layers.Lambda(lambda t: tf.nn.sigmoid(t), name="mdn_expert_probs")(expert_logits)
    weights = layers.Lambda(lambda t: tf.nn.softmax(t, axis=-1), name="mdn_gate_pi")(gate_logits)

    def _mix(args):
        w, pk = args  # w:(B,K), pk:(B,K,T,D)
        w4 = tf.reshape(w, (-1, K, 1, 1))
        return tf.reduce_sum(w4 * pk, axis=1)

    mixed_probs = layers.Lambda(_mix, name="mdn_mixed_probs")([weights, probs_k])  # (B,T,D)

    dec = Model(inputs=z_in, outputs=[mixed_probs, gate_log_pi, expert_logits], name="vae_decoder_mdn_moe")
    dec.mdn_n_components = K
    return dec


# ----------------------------
# Public builder
# ----------------------------
def build_decoder(
    output_shape: Union[Tuple[int, int], Tuple[int]],
    latent_dim: int = 16,
    config: Optional[Dict[str, Any]] = None,
) -> Model:
    """
    Builds a decoder mapping z -> bit probabilities.

    output_shape:
      - window mode: (T,32) -> returns (B,T,32)
      - center mode: (32,)  -> returns (B,32)
    """
    output_shape = tuple(output_shape)
    dec_cfg = _get_decoder_cfg(config)
    dec_type = str(dec_cfg.get("type", "mlp")).lower().strip()

    # --- Center-target ---
    if len(output_shape) == 1:
        bit_dim = int(output_shape[0])

        if dec_type in ("mdn", "mdn_moe", "moe_mdn", "mdn-bernoulli", "mdn_bernoulli"):
            raise ValueError(
                "[vae_decoder] mdn_moe currently supports only window output_shape=(T,32). "
                f"Got center output_shape={output_shape}. Use decoder.type=mlp for center mode."
            )

        return _mlp_decoder_center(bit_dim=bit_dim, latent_dim=int(latent_dim))

    # --- Window reconstruction ---
    if len(output_shape) != 2:
        raise ValueError(f"[vae_decoder] output_shape must be (T,32) or (32,). Got {output_shape}")

    if dec_type in ("mdn", "mdn_moe", "moe_mdn", "mdn-bernoulli", "mdn_bernoulli"):
        K = int(dec_cfg.get("n_components", dec_cfg.get("K", 8)))
        hidden = dec_cfg.get("hidden", (256, 256))
        if isinstance(hidden, (list, tuple)):
            hidden = tuple(int(x) for x in hidden)
        else:
            hidden = (256, 256)

        dropout = float(dec_cfg.get("dropout", 0.1))
        l2 = float(dec_cfg.get("l2", 1e-4))
        temperature = float(dec_cfg.get("temperature", 1.0))

        return _mdn_moe_bernoulli_decoder(
            output_shape=output_shape,  # (T,32)
            latent_dim=int(latent_dim),
            n_components=K,
            hidden=hidden,
            dropout=dropout,
            l2=l2,
            temperature=temperature,
        )

    return _mlp_decoder_window(output_shape=output_shape, latent_dim=int(latent_dim))
