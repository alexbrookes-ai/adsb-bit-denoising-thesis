import os
import csv
from datetime import datetime

def log_result_csv(path, model_type, receptive_field, ber_limit, rmse):
    """
    Logs evaluation results to a CSV file.

    Args:
        path: Path to the log file
        model_type: One of the 4 experiment variants
        receptive_field: Sliding window size
        ber_limit: BER value used for test data
        rmse: Root Mean Squared Error from evaluation
    """
    header = ["timestamp", "model_type", "receptive_field", "ber_limit", "rmse"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = [timestamp, model_type, receptive_field, ber_limit, f"{rmse:.6f}"]

    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)
