import os
import re
import gzip
import random
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from keras.models import load_model
from models.vae_model import VAE
from models.sampling import Sampling
from data_processing.preprocess import reformat_lat_only_bitmaps
from data_processing.bit_utils import tensor_to_float

from utils.config import RECEPTIVE_FIELD, BER_LIMIT, EVAL_LOG_PATH, MODEL_DIR, MODEL_TYPE
from utils.logger import log_result_csv
from utils.visualization import plot_scatter_time_series

# ----- MODEL PATHS -----
ENCODER_PATH = os.path.join(MODEL_DIR, f"encoder_{RECEPTIVE_FIELD}autoencoder.keras")
DECODER_PATH = os.path.join(MODEL_DIR, f"decoder_{RECEPTIVE_FIELD}autoencoder.keras")

CLEAN_DIR = os.path.join("data", "Clean_LLA")
NOISE_DIR = os.path.join("data", "test")


# ----- DATA LOADING -----
def load_test_pair(clean_dir, noise_dir, ber_limit, receptive_field):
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


# ----- MAIN -----
def main():
    print("[INFO] Loading test data...")
    X_test, y_test = load_test_pair(CLEAN_DIR, NOISE_DIR, BER_LIMIT, RECEPTIVE_FIELD)

    print("[INFO] Loading model...")
    encoder = load_model(ENCODER_PATH, custom_objects={"Sampling": Sampling})
    decoder = load_model(DECODER_PATH)
    vae = VAE(encoder, decoder)

    print("[INFO] Running inference...")
    y_pred = vae(X_test, training=False)

    print("[INFO] Converting to float...")
    target_float = tensor_to_float(y_test)
    pred_float = tensor_to_float(y_pred)

    print("[INFO] Plotting result...")
    plot_scatter_time_series(target_float.numpy(), pred_float.numpy(), label="Latitude")

    print("[INFO] Calculating RMSE...")
    rmse = tf.sqrt(tf.reduce_mean(tf.square(target_float - pred_float)))
    print(f"[RESULT] RMSE: {rmse.numpy():.6f}")

    print("[INFO] Logging result...")
    log_result_csv(EVAL_LOG_PATH, MODEL_TYPE, RECEPTIVE_FIELD, BER_LIMIT, rmse.numpy())
    print(f"[LOGGED] {EVAL_LOG_PATH}")


if __name__ == "__main__":
    main()
