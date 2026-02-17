# models/vae_builder.py
# ----------------------------------------------------------------------
# VAE builder (Updated for Weight-Loading Fix 2026-02-16)
# ----------------------------------------------------------------------

from __future__ import annotations
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from models.vae_model import VAE

def _input_names(inputs: List[Any]) -> List[str]:
    out = []
    try:
        for t in (inputs or []):
            n = getattr(t, "name", None)
            out.append(n if isinstance(n, str) and n else str(type(t)))
    except: pass
    return out

def build_vae(config: Dict[str, Any]) -> "VAE":
    """
    Assembles the VAE. 
    Fixes variable registration by forcing a build pass.
    """
    # Lazy imports to prevent early TF initialization
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    
    from models.vae_decoder import build_decoder
    from models.vae_model import VAE
    from models.sampling import Sampling
    from models.encoder_factory import build_encoder_inputs, build_encoder

    # 1. Configuration
    model_type = str(config.get("model_type", "vae"))
    input_shape = tuple(config["input_shape"])  # e.g., (100, 2)
    latent_dim = int(config.get("latent_dim", 16))
    beta = float(config.get("beta", 1.0))

    # 2. Build Encoder Trunk
    # We pass the full config. encoder_factory.build_encoder now handles 
    # the creation of the Model object internally to track variables.
    enc_inputs = build_encoder_inputs(config)
    
    # We expect build_encoder to return the processed sequence tensor
    # If your encoder_factory was updated, this tensor is part of a tracked Model
    enc_seq, _ = build_encoder(config, enc_inputs)

    # 3. Latent Space (Mean/Var)
    # Ensure we pool from (Batch, Time, Dim) to (Batch, Dim)
    if len(enc_seq.shape) == 3:
        pooled = layers.GlobalAveragePooling1D(name="enc_seq_pool")(enc_seq)
    else:
        pooled = enc_seq

    z_mean = layers.Dense(latent_dim, name="z_mean")(pooled)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(pooled)
    z = Sampling(name="z")([z_mean, z_log_var])

    # 4. Wrap Encoder
    encoder_model = keras.Model(
        enc_inputs, 
        [z_mean, z_log_var, z], 
        name=f"encoder_{model_type}"
    )

    # 5. Build Decoder
    decoder_model = build_decoder(output_shape=input_shape, latent_dim=latent_dim, config=config)

    # 6. Instantiate VAE
    vae = VAE(encoder=encoder_model, decoder=decoder_model, beta=beta)

    # 7. CRITICAL FIX: Force Variable Registration
    # This triggers the VAE.build() dummy pass, creating the weights 
    # so that load_weights() has targets to write to.
    try:
        # Construct dummy input shape: (Batch=None, Time, Feat)
        batch_input_shape = (None,) + input_shape
        
        print(f"[DEBUG] var_counts before build: trainable={len(vae.trainable_variables)}")
        vae.build(batch_input_shape)
        
        nparams = vae.count_params()
        print(f"[DEBUG] var_counts after build:  trainable_params={nparams:,}")
        
        if nparams < 1000:
            print("[WARN] Param count is very low. Check if encoder layers are wrapped in a Model.")
    except Exception as e:
        print(f"[WARN] VAE build/count failed: {e}")

    return vae