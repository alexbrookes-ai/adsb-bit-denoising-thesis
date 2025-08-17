# training/losses.py
from keras.losses import binary_crossentropy
from keras import ops


def _reduce_over_time_and_bits(t):
    """
    Reduce a tensor over time and bit dimensions, returning per-sample scalars.
    Accepts shapes like (B, T, 32) or (B, T) or (B, 32) or (B,).
    """
    ndim = ops.ndim(t)
    if ndim is None:
        # Fallback: try to sum over typical axes
        return ops.sum(t, axis=(1, 2)) if hasattr(t, "shape") and len(t.shape) >= 3 else ops.sum(t, axis=1)
    if ndim >= 3:
        return ops.sum(t, axis=(1, 2))  # sum over time and bits -> (B,)
    if ndim == 2:
        return ops.sum(t, axis=1)       # sum over the remaining axis -> (B,)
    # ndim == 1
    return t                             # already (B,)


def reconstruction_loss(y_true, y_pred):
    """
    Binary cross-entropy reconstruction loss.

    Args:
        y_true: (B, T, 32) or (B, 32) ground-truth bits in {0,1}
        y_pred: same shape as y_true, probabilities in [0,1]
                (if your decoder outputs logits, apply sigmoid there)

    Returns:
        Scalar mean reconstruction loss over the batch.
    """
    # Keras' binary_crossentropy returns per-sample loss; shape typically (B, T) for inputs (B, T, 32),
    # but we handle both possibilities defensively.
    bce = binary_crossentropy(y_true, y_pred)  # shape: (B, T) or (B, T, 32) or (B,)
    per_sample = _reduce_over_time_and_bits(bce)  # (B,)
    return ops.mean(per_sample)


def kl_divergence(z_mean, z_log_var):
    """
    KL divergence term for diagonal Gaussian latents.

    Args:
        z_mean: (B, D) or (B, T, D)
        z_log_var: same shape as z_mean

    Returns:
        Scalar mean KL over the batch (and time, if present).
    """
    kl = -0.5 * (1.0 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var))
    per_sample = _reduce_over_time_and_bits(kl)  # (B,)
    return ops.mean(per_sample)


def vae_loss(y_true, y_pred, z_mean, z_log_var, beta: float = 1.0):
    """
    Combined VAE loss.

    Args:
        y_true: ground-truth bits
        y_pred: predicted bits (probabilities)
        z_mean: latent mean
        z_log_var: latent log-variance
        beta: KL weighting factor

    Returns:
        (total_loss, recon_loss, kl_loss) — all scalars
    """
    recon = reconstruction_loss(y_true, y_pred)
    kl = kl_divergence(z_mean, z_log_var)
    total = recon + float(beta) * kl
    return total, recon, kl
