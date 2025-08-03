import os
import tensorflow as tf
from models.vae_builder import build_vae
from data_processing.preprocess import reformat_lat_only_bitmaps
from training.losses import reconstruction_loss, kl_divergence
import pandas as pd
import gzip
import random
import re

# ----- CONFIGURATION -----
config = {
    "model_type": "cnn",  # "cnn", "cnn_attn", "cnn_gnn", "cnn_gnn_attn"
    "input_shape": (33, 32),
    "gnn_input_shape": (33, 27, 4),  # Required if using cnn_gnn variant
    "latent_dim": 16,
    "beta": 1.0,
    "receptive_field": 33,
    "batch_size": 32,
    "epochs": 20,
    "ber_limit": 30
}

DATA_DIR = "Data"
NOISE_DIR = os.path.join(DATA_DIR, "test")
CLEAN_DIR = os.path.join(DATA_DIR, "Clean_LLA")
SAVE_DIR = "Results/VAE_models"
os.makedirs(SAVE_DIR, exist_ok=True)


# ----- DATA LOADING -----
def load_train_val(clean_dir, noise_dir, ber_limit, receptive_field):
    valid_files = [
        f for f in os.listdir(noise_dir)
        if re.search(r'BER\d{2}\.gz$', f) and int(f[-8:-3].replace("BER", "")) <= ber_limit
    ]
    if not valid_files:
        raise FileNotFoundError("No valid test files found below BER limit")

    selected = random.choice(valid_files)
    base_name = selected.split(".csv")[0]

    with gzip.open(os.path.join(noise_dir, selected), 'rt') as fn:
        noisy_df = pd.read_csv(fn)

    clean_match = next((f for f in os.listdir(clean_dir) if f.startswith(base_name)), None)
    if not clean_match:
        raise FileNotFoundError(f"No matching clean file found for {base_name}")

    with gzip.open(os.path.join(clean_dir, clean_match), 'rt') as fc:
        clean_df = pd.read_csv(fc)

    return reformat_lat_only_bitmaps(noisy_df, clean_df, receptive_field)


# ----- MAIN SCRIPT -----
def main():
    print("[INFO] Loading data...")
    X_train, y_train = load_train_val(CLEAN_DIR, NOISE_DIR, config["ber_limit"], config["receptive_field"])

    print("[INFO] Building model...")
    vae = build_vae(config)
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipvalue=0.01))

    print("[INFO] Training...")
    vae.fit(
        X_train,
        y_train,
        batch_size=config["batch_size"],
        epochs=config["epochs"]
    )

    print("[INFO] Saving model weights...")
    encoder_path = os.path.join(SAVE_DIR, f"encoder_{config['receptive_field']}autoencoder.keras")
    decoder_path = os.path.join(SAVE_DIR, f"decoder_{config['receptive_field']}autoencoder.keras")
    vae.encoder.save(encoder_path)
    vae.decoder.save(decoder_path)

    print("[DONE] Model training complete.")


if __name__ == "__main__":
    main()
