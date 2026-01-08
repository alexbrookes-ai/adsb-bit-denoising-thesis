# data_processing/audit_dataset.py
"""
Audit script for BER-noised datasets.

Computes for each BER threshold:
  - True BER: actual bit error rate
  - Error Frequency: average distance between consecutive bit errors
  - Reports mean and variance across all files in that BER category
"""

import os
import re
import argparse
from collections import defaultdict
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd


BER_RE = re.compile(r"BER(\d{2})")


def parse_ber_from_filename(filename: str) -> int:
    """Extract BER value from filename (e.g., 'foo_BER10.npz' -> 10)"""
    m = BER_RE.search(filename)
    if m:
        return int(m.group(1))
    return None


def compute_bit_errors(noisy_u32: np.ndarray, clean_u32: np.ndarray) -> Tuple[int, int]:
    """
    Compute total bit errors and total bits.
    Returns: (num_errors, total_bits)
    """
    N = min(len(noisy_u32), len(clean_u32))
    if N == 0:
        return 0, 0
    
    # XOR to find differing bits
    xor = np.bitwise_xor(noisy_u32[:N], clean_u32[:N])
    
    # Count bits (unpack to uint8, then to bits)
    xor_u8 = xor.view(np.uint8)
    num_errors = int(np.unpackbits(xor_u8).sum())
    total_bits = N * 32
    
    return num_errors, total_bits


def compute_error_distances(noisy_u32: np.ndarray, clean_u32: np.ndarray) -> List[int]:
    """
    Compute distances between consecutive bit errors.
    Returns list of distances (in bits) between consecutive errors.
    """
    N = min(len(noisy_u32), len(clean_u32))
    if N == 0:
        return []
    
    # Find all error positions
    xor = np.bitwise_xor(noisy_u32[:N], clean_u32[:N])
    
    error_positions = []
    for i, val in enumerate(xor):
        if val == 0:
            continue
        # Find which bits are set in this uint32
        for bit_pos in range(32):
            if (val >> (31 - bit_pos)) & 1:
                error_positions.append(i * 32 + bit_pos)
    
    # Compute distances between consecutive errors
    if len(error_positions) < 2:
        return []
    
    distances = np.diff(error_positions).tolist()
    return distances


def load_npz_file(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load noisy and clean uint32 arrays from NPZ file."""
    try:
        with np.load(path) as data:
            noisy = np.asarray(data["lat_u32"], dtype=np.uint32)
            clean = np.asarray(data["clean_lat_u32"], dtype=np.uint32)
        return noisy, clean
    except Exception as e:
        print(f"  [WARNING] Failed to load {path}: {e}")
        return None, None


def audit_directory(data_dir: str, label: str) -> pd.DataFrame:
    """
    Audit all NPZ files in a directory.
    Returns DataFrame with per-file metrics.
    """
    if not os.path.isdir(data_dir):
        print(f"[WARNING] Directory not found: {data_dir}")
        return pd.DataFrame()
    
    print(f"\n{'='*60}")
    print(f"Auditing: {label}")
    print(f"Path: {data_dir}")
    print(f"{'='*60}")
    
    # Find all NPZ files
    npz_files = []
    for fname in os.listdir(data_dir):
        if fname.endswith(".npz") and BER_RE.search(fname):
            npz_files.append(os.path.join(data_dir, fname))
    
    if not npz_files:
        print(f"[WARNING] No NPZ files with BER label found in {data_dir}")
        return pd.DataFrame()
    
    print(f"Found {len(npz_files)} NPZ files")
    
    results = []
    
    for fpath in sorted(npz_files):
        fname = os.path.basename(fpath)
        ber_label = parse_ber_from_filename(fname)
        
        if ber_label is None:
            continue
        
        noisy, clean = load_npz_file(fpath)
        if noisy is None or clean is None:
            continue
        
        # Compute metrics
        num_errors, total_bits = compute_bit_errors(noisy, clean)
        
        if total_bits == 0:
            continue
        
        true_ber = num_errors / total_bits
        
        # Compute error distances
        distances = compute_error_distances(noisy, clean)
        avg_distance = np.mean(distances) if distances else np.nan
        
        results.append({
            "filename": fname,
            "ber_label": ber_label,
            "num_samples": len(noisy),
            "total_bits": total_bits,
            "num_errors": num_errors,
            "true_ber": true_ber,
            "true_ber_percent": true_ber * 100,
            "avg_error_distance": avg_distance,
            "num_error_pairs": len(distances),
        })
    
    return pd.DataFrame(results)


def print_summary_stats(df: pd.DataFrame, label: str):
    """Print summary statistics grouped by BER label."""
    if df.empty:
        print(f"\n[WARNING] No data to summarize for {label}")
        return
    
    print(f"\n{'='*60}")
    print(f"SUMMARY STATISTICS: {label}")
    print(f"{'='*60}\n")
    
    grouped = df.groupby("ber_label")
    
    summary_rows = []
    
    for ber, group in grouped:
        n_files = len(group)
        
        # BER statistics
        ber_mean = group["true_ber_percent"].mean()
        ber_std = group["true_ber_percent"].std()
        ber_min = group["true_ber_percent"].min()
        ber_max = group["true_ber_percent"].max()
        
        # Error distance statistics (ignore NaN from files with <2 errors)
        dist_data = group["avg_error_distance"].dropna()
        if len(dist_data) > 0:
            dist_mean = dist_data.mean()
            dist_std = dist_data.std()
            dist_min = dist_data.min()
            dist_max = dist_data.max()
        else:
            dist_mean = dist_std = dist_min = dist_max = np.nan
        
        summary_rows.append({
            "BER_Label": ber,
            "N_Files": n_files,
            "BER_Mean_%": ber_mean,
            "BER_Std_%": ber_std,
            "BER_Min_%": ber_min,
            "BER_Max_%": ber_max,
            "Dist_Mean_bits": dist_mean,
            "Dist_Std_bits": dist_std,
            "Dist_Min_bits": dist_min,
            "Dist_Max_bits": dist_max,
        })
    
    summary_df = pd.DataFrame(summary_rows)
    
    # Format output
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    pd.set_option('display.float_format', lambda x: f'{x:.4f}')
    
    print(summary_df.to_string(index=False))
    print()
    
    # Additional insights
    print(f"{'─'*60}")
    print("INTERPRETATION:")
    print(f"{'─'*60}")
    for _, row in summary_df.iterrows():
        ber_label = int(row["BER_Label"])
        ber_actual = row["BER_Mean_%"]
        ber_std = row["BER_Std_%"]
        dist = row["Dist_Mean_bits"]
        
        print(f"\nBER{ber_label:02d}:")
        print(f"  Target BER:  {ber_label}%")
        print(f"  Actual BER:  {ber_actual:.3f}% ± {ber_std:.3f}%")
        
        delta = abs(ber_actual - ber_label)
        if delta < 0.5:
            status = "✓ EXCELLENT"
        elif delta < 1.0:
            status = "✓ Good"
        else:
            status = "⚠ Check"
        print(f"  Deviation:   {delta:.3f}% ({status})")
        
        if not np.isnan(dist):
            expected_dist = 100.0 / ber_label if ber_label > 0 else float('inf')
            print(f"  Avg Error Distance: {dist:.1f} bits (expected ~{expected_dist:.1f} bits)")
    
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Audit BER-noised datasets for true BER and error frequency"
    )
    parser.add_argument(
        "--train_dir",
        type=str,
        default="data/Train_Validation",
        help="Path to training data directory"
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default="data/Test",
        help="Path to test data directory"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/audit_report.csv",
        help="Path to save detailed audit report (CSV)"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("DATASET AUDIT SCRIPT")
    print("="*60)
    
    # Audit training data
    train_df = audit_directory(args.train_dir, "TRAINING DATA")
    print_summary_stats(train_df, "TRAINING DATA")
    
    # Audit test data
    test_df = audit_directory(args.test_dir, "TEST DATA")
    print_summary_stats(test_df, "TEST DATA")
    
    # Save detailed report
    if not train_df.empty or not test_df.empty:
        train_df["split"] = "train"
        test_df["split"] = "test"
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        combined_df.to_csv(args.output, index=False)
        print(f"\n[INFO] Detailed report saved to: {args.output}")
    
    print("\n" + "="*60)
    print("AUDIT COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()