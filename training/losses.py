from keras.losses import binary_crossentropy
from keras import ops

def reconstruction_loss(y_true, y_pred):
    """
    Computes binary crossentropy loss across time and bit dimensions.

    Args:
        y_true: Tensor of shape (batch, time, 32)
        y_pred: Same shape as y_true

    Returns:
        Mean per-batch reconstruction loss
    """
    bce = binary_crossentropy(y_true, y_pred)  # shape (batch, time, 32)
    return ops.mean(ops.sum(bce, axis=[1, 2]))  # mean over batch

def kl_divergence(z_mean, z_log_var):
    """
    Computes KL divergence for VAE latent space.

    Args:
        z_mean: Tensor of shape (batch, latent_dim)
        z_log_var: Same shape as z_mean

    Returns:
        Mean per-batch KL divergence
    """
    kl = -0.5 * (1 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var))
    return ops.mean(ops.sum(kl, axis=1))  # mean over batch

def vae_loss(y_true, y_pred, z_mean, z_log_var, beta=1.0):
    """
    Combined VAE loss.

    Args:
        y_true: Ground truth bits
        y_pred: Predicted bits
        z_mean: Latent mean
        z_log_var: Latent log variance
        beta: KL weighting factor

    Returns:
        Total loss
    """
    recon = reconstruction_loss(y_true, y_pred)
    kl = kl_divergence(z_mean, z_log_var)
    return recon + beta * kl, recon, kl
