# models/vae_decoder.py
# ----------------------------------------------------------------------
# Decoder builders for repo-native VAE
#
# DROP-IN (updated 2026-01-09)
#
# Backward compatible:
# - Default behavior remains the original MLP decoder producing (B,T,32) probs.
#
# New (optional):
# - MDN-MoE Bernoulli decoder that ALSO produces (B,T,32) probs (mixture-mean),
#   while exposing mixture params for "true MDN likelihood" training:
#     * decoder.mdn_gate_log_pi   : (B,K) log-softmax weights
#     * decoder.mdn_expert_logits : (B,K,T,32) expert Bernoulli logits
#
# How to enable (via config passed from vae_builder):
#   config["decoder"]["type"] = "mdn_moe"
#   config["decoder"]["n_components"] = 8
#
# Notes:
# - We keep the decoder output compatible with all existing code paths
#   (eval decoding bits, tensor_to_float, etc.).
# - True MDN training (logsumexp over components) will be implemented in
#   models/vae_model.py + training/losses.py. This file just provides params.
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import tensorflow as tf
from keras import Model, Input, layers, regularizers


# ----------------------------
# Optional: stable MDN Bernoulli NLL (can be moved to training/losses.py later)
# ----------------------------
def mdn_bernoulli_nll(y_true, gate_log_pi, expert_logits, eps: float = 1e-6):
    """
    y_true:        (B,T,32) in {0,1} or [0,1] (we'll treat >=0.5 as 1)
    gate_log_pi:   (B,K) log-softmax of mixture weights
    expert_logits: (B,K,T,32) logits for each component Bernoulli
    returns: scalar mean negative log-likelihood
    """
    y = tf.cast(y_true >= 0.5, tf.float32)  # (B,T,32)

    # Convert logits -> probs, then clip (OK, but logits-stable version is better;
    # we will implement the logits-stable version in training/losses.py.)
    p = tf.sigmoid(expert_logits)
    p = tf.clip_by_value(p, eps, 1.0 - eps)

    # Expand y to (B,1,T,32) to broadcast over K
    y4 = tf.expand_dims(y, axis=1)  # (B,1,T,32)

    # log p(y|k) per bit
    loglik_per_bit = y4 * tf.math.log(p) + (1.0 - y4) * tf.math.log(1.0 - p)  # (B,K,T,32)

    # Sum over T and bits -> (B,K)
    loglik_k = tf.reduce_sum(loglik_per_bit, axis=[2, 3])  # (B,K)

    # Mix: logsumexp_k (log pi_k + loglik_k) -> (B,)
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


def _mlp_decoder(output_shape: Tuple[int, int], latent_dim: int) -> Model:
    """Original decoder: z -> (T,32) bit probabilities via sigmoid."""
    time_steps, bit_dim = output_shape
    output_dim = int(time_steps) * int(bit_dim)

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="dec_fc1",
    )(latent_inputs)
    x = layers.Dropout(0.2, name="dec_do1")(x)

    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="dec_fc2",
    )(x)
    x = layers.Dropout(0.2, name="dec_do2")(x)

    x = layers.Dense(output_dim, activation="sigmoid", name="dec_out")(x)
    x = layers.Reshape((time_steps, bit_dim), name="dec_reshape")(x)

    dec = Model(latent_inputs, x, name="vae_decoder")

    # For uniformity, ensure MDN attrs exist but are None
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
    MDN-MoE Bernoulli decoder:
      - gate_logits: (B,K)
      - expert_logits: (B,K,T,32)
      - output: mixture mean probability (B,T,32)
    Exposes mdn params on the returned Keras Model for loss plumbing.
    """
    T, D = output_shape
    K = int(max(1, n_components))
    out_dim = int(T) * int(D)

    z_in = Input(shape=(latent_dim,), name="z")

    # Shared trunk
    x = z_in
    for i, h in enumerate(hidden):
        x = layers.Dense(
            int(h),
            activation="relu",
            kernel_regularizer=regularizers.l2(l2),
            name=f"mdn_trunk_fc{i+1}",
        )(x)
        if dropout and float(dropout) > 0:
            x = layers.Dropout(float(dropout), name=f"mdn_trunk_do{i+1}")(x)

    # Gating network: logits -> log_pi
    gate_logits = layers.Dense(K, name="mdn_gate_logits")(x)  # (B,K)
    if float(temperature) != 1.0:
        gate_logits = layers.Lambda(
            lambda t: t / float(temperature),
            name="mdn_gate_temp",
        )(gate_logits)
    gate_log_pi = layers.Lambda(lambda t: tf.nn.log_softmax(t, axis=-1), name="mdn_gate_log_pi")(gate_logits)

    # Experts: produce K separate Bernoulli logits over (T*D)
    # We produce (B, K*out_dim) then reshape to (B,K,T,D)
    expert_logits_flat = layers.Dense(K * out_dim, name="mdn_expert_logits_flat")(x)  # (B,K*out_dim)
    expert_logits = layers.Reshape((K, T, D), name="mdn_expert_logits")(expert_logits_flat)  # (B,K,T,D)

    # Mixture mean probabilities for compatibility with existing eval pipeline
    # probs_k = sigmoid(logits_k) -> (B,K,T,D)
    probs_k = layers.Lambda(lambda t: tf.nn.sigmoid(t), name="mdn_expert_probs")(expert_logits)

    # weights = softmax(gate_logits) -> (B,K)
    weights = layers.Lambda(lambda t: tf.nn.softmax(t, axis=-1), name="mdn_gate_pi")(gate_logits)

    # weighted sum over K -> (B,T,D)
    def _mix(args):
        w, pk = args  # w:(B,K), pk:(B,K,T,D)
        w4 = tf.reshape(w, (-1, K, 1, 1))
        return tf.reduce_sum(w4 * pk, axis=1)

    mixed_probs = layers.Lambda(_mix, name="mdn_mixed_probs")([weights, probs_k])  # (B,T,D)

    dec = Model(z_in, mixed_probs, name="vae_decoder_mdn_moe")

    # Expose MDN params for "true MDN likelihood" in train_step
    dec.mdn_gate_log_pi = gate_log_pi
    dec.mdn_expert_logits = expert_logits
    dec.mdn_n_components = K

    return dec


# ----------------------------
# Public builder
# ----------------------------
def build_decoder(output_shape, latent_dim: int = 16, config: Optional[Dict[str, Any]] = None) -> Model:
    """
    Builds a decoder that maps latent z to (time_steps, 32) bit-level predictions.

    Args:
        output_shape: Tuple, expected output shape (e.g., (33, 32))
        latent_dim: Dimensionality of latent space
        config: full run config (optional). If provided, we read:
            config["decoder"]["type"] in {"mlp", "mdn_moe"}
            config["decoder"]["n_components"] (int) for mdn_moe
            config["decoder"]["hidden"] (list/tuple) optional
            config["decoder"]["dropout"] (float) optional
            config["decoder"]["l2"] (float) optional
            config["decoder"]["temperature"] (float) optional

    Returns:
        Keras Model producing (B,T,32) probabilities.
    """
    output_shape = tuple(output_shape)
    dec_cfg = _get_decoder_cfg(config)
    dec_type = str(dec_cfg.get("type", "mlp")).lower().strip()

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
            output_shape=output_shape,
            latent_dim=int(latent_dim),
            n_components=K,
            hidden=hidden,
            dropout=dropout,
            l2=l2,
            temperature=temperature,
        )

    # Default / legacy
    return _mlp_decoder(output_shape=output_shape, latent_dim=int(latent_dim))
