# data_processing/redataset_u32.py
import os
import gzip
import json
import hashlib
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd


# -----------------------------
# Paths / config
# -----------------------------

@dataclass(frozen=True)
class DatasetSpec:
    legacy_root: str                 # e.g. "0_legacy_data_folder/Sample_Data"
    out_root: str                    # e.g. "data/datasets/lla_u32_v1"
    ber_values: Tuple[int, ...] = (10, 20, 30, 40)
    max_rows: int = 3600
    seed: int = 1337

    # noise mix weights (single-pass mixing)
    mixed_uniform_weight: float = 0.50
    mixed_burst_weight: float = 0.50

    # burst profile
    burst_num_peaks_range: Tuple[int, int] = (3, 25)    # per file
    burst_width_bits_range: Tuple[int, int] = (128, 4096)  # peak widths in bits
    burst_peak_amp_range: Tuple[float, float] = (2.0, 12.0) # multiplicative on base p (clipped later)


# -----------------------------
# I/O helpers
# -----------------------------

def _list_gz_csv_files(folder: str) -> List[str]:
    files = []
    for fn in os.listdir(folder):
        if fn.endswith(".gz"):
            files.append(os.path.join(folder, fn))
    files.sort()
    return files

def _read_clean_lat_u32(clean_gz_csv_path: str, max_rows: int) -> Tuple[np.ndarray, int]:
    with gzip.open(clean_gz_csv_path, "rt") as f:
        df = pd.read_csv(f, usecols=["lat"])
    if len(df) > max_rows:
        df = df.iloc[:max_rows]
    lat_f32 = np.asarray(df["lat"].values, dtype=np.float32)
    lat_u32 = lat_f32.view(np.uint32)
    return lat_u32, int(lat_u32.shape[0])

def _copy_clean_file(src_path: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    # Copy bytes (gzipped CSV already)
    with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
        fout.write(fin.read())


# -----------------------------
# Bit ops (bit-exact)
# -----------------------------

def _xor_bitcount_u32(a: np.ndarray, b: np.ndarray) -> int:
    """Total number of differing bits between two uint32 arrays."""
    x = np.bitwise_xor(a, b).view(np.uint8)
    # unpack bits per byte, sum
    return int(np.unpackbits(x, axis=0).sum())

def _empirical_ber_u32(noisy_u32: np.ndarray, clean_u32: np.ndarray) -> float:
    N = min(int(noisy_u32.shape[0]), int(clean_u32.shape[0]))
    if N <= 0:
        return float("nan")
    diff = _xor_bitcount_u32(noisy_u32[:N], clean_u32[:N])
    return diff / (N * 32.0)

def _uniform_flip_u32(clean_u32: np.ndarray, ber_percent: int, rng: np.random.RandomState) -> np.ndarray:
    p = float(ber_percent) / 100.0
    N = int(clean_u32.shape[0])
    # mask: (N,32)
    m = (rng.rand(N, 32) < p).astype(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)  # MSB->LSB
    flip = (m << shifts).sum(axis=1).astype(np.uint32)
    return np.bitwise_xor(clean_u32, flip).astype(np.uint32, copy=False)

def _burst_prob_vector(total_bits: int, p_base: float, rng: np.random.RandomState, spec: DatasetSpec) -> np.ndarray:
    """
    Build a per-bit probability vector with bursts:
    - start with p_base
    - add peaks (Gaussian-ish via exp(-|x|/w)) with random widths/amplitudes
    - clip to [0, 1]
    - renormalize mean to p_base (then clip again)
    """
    p = np.full(total_bits, p_base, dtype=np.float32)

    num_peaks = rng.randint(spec.burst_num_peaks_range[0], spec.burst_num_peaks_range[1] + 1)
    for _ in range(num_peaks):
        c = rng.randint(0, total_bits)
        w = rng.randint(spec.burst_width_bits_range[0], spec.burst_width_bits_range[1] + 1)
        amp = rng.uniform(spec.burst_peak_amp_range[0], spec.burst_peak_amp_range[1])

        # window region
        lo = max(0, c - 4 * w)
        hi = min(total_bits, c + 4 * w)
        x = np.arange(lo, hi, dtype=np.float32)
        # Laplace-like bump (fast, heavy-tailed)
        bump = np.exp(-np.abs(x - float(c)) / float(max(1, w))).astype(np.float32)
        p[lo:hi] += (amp * p_base) * bump

    # clip then renormalize mean back to p_base
    p = np.clip(p, 0.0, 1.0)
    mean = float(p.mean()) if total_bits > 0 else p_base
    if mean > 0:
        p *= (p_base / mean)
    p = np.clip(p, 0.0, 1.0)
    return p

def _burst_flip_u32(clean_u32: np.ndarray, ber_percent: int, rng: np.random.RandomState, spec: DatasetSpec) -> np.ndarray:
    p_base = float(ber_percent) / 100.0
    N = int(clean_u32.shape[0])
    total_bits = N * 32

    p = _burst_prob_vector(total_bits, p_base, rng, spec)
    flips = (rng.rand(total_bits).astype(np.float32) < p)

    flips = flips.reshape(N, 32).astype(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    flip = (flips << shifts).sum(axis=1).astype(np.uint32)
    return np.bitwise_xor(clean_u32, flip).astype(np.uint32, copy=False)

def _mixed_flip_u32(clean_u32: np.ndarray, ber_percent: int, rng: np.random.RandomState, spec: DatasetSpec) -> np.ndarray:
    """
    Single-pass "mixed" probability field:
      p = w_u * p_uniform + w_b * p_burst
    then renormalize mean to target and clip.
    """
    p_target = float(ber_percent) / 100.0
    N = int(clean_u32.shape[0])
    total_bits = N * 32

    # uniform component
    p_u = np.full(total_bits, p_target, dtype=np.float32)

    # burst component with mean ~ p_target
    p_b = _burst_prob_vector(total_bits, p_target, rng, spec)

    p = (spec.mixed_uniform_weight * p_u) + (spec.mixed_burst_weight * p_b)
    p = np.clip(p, 0.0, 1.0)
    mean = float(p.mean()) if total_bits > 0 else p_target
    if mean > 0:
        p *= (p_target / mean)
    p = np.clip(p, 0.0, 1.0)

    flips = (rng.rand(total_bits).astype(np.float32) < p).reshape(N, 32).astype(np.uint32)
    shifts = np.arange(31, -1, -1, dtype=np.uint32)
    flip = (flips << shifts).sum(axis=1).astype(np.uint32)
    return np.bitwise_xor(clean_u32, flip).astype(np.uint32, copy=False)


# -----------------------------
# Main generation
# -----------------------------

def _stable_file_seed(path: str, base_seed: int) -> int:
    h = hashlib.sha256(path.encode("utf-8")).digest()
    v = int.from_bytes(h[:4], "big", signed=False)
    return (v ^ int(base_seed)) & 0xFFFFFFFF

def generate(spec: DatasetSpec) -> None:
    legacy_files = _list_gz_csv_files(spec.legacy_root)
    if not legacy_files:
        raise FileNotFoundError(f"No .gz files found in {spec.legacy_root}")

    clean_out = os.path.join(spec.out_root, "clean_csv")
    noisy_out = os.path.join(spec.out_root, "noisy_u32")
    os.makedirs(clean_out, exist_ok=True)
    os.makedirs(noisy_out, exist_ok=True)

    manifest_rows: List[Dict] = []

    for src_path in legacy_files:
        base_name = os.path.basename(src_path)
        clean_dst_path = os.path.join(clean_out, base_name)
        _copy_clean_file(src_path, clean_dst_path)

        clean_u32, N = _read_clean_lat_u32(src_path, spec.max_rows)
        if N <= 0:
            continue

        file_seed = _stable_file_seed(src_path, spec.seed)

        for ber in spec.ber_values:
            for noise_type in ("uniform", "burst", "mixed"):
                rng = np.random.RandomState((file_seed ^ (ber * 1009) ^ hash(noise_type)) & 0xFFFFFFFF)

                if noise_type == "uniform":
                    noisy_u32 = _uniform_flip_u32(clean_u32, ber, rng)
                elif noise_type == "burst":
                    noisy_u32 = _burst_flip_u32(clean_u32, ber, rng, spec)
                else:
                    noisy_u32 = _mixed_flip_u32(clean_u32, ber, rng, spec)

                emp = _empirical_ber_u32(noisy_u32, clean_u32)

                out_dir = os.path.join(noisy_out, noise_type, f"BER{ber:02d}")
                os.makedirs(out_dir, exist_ok=True)

                stem = base_name
                # strip common suffixes for nicer names
                if stem.endswith(".csv.gz"):
                    stem = stem[:-7]
                elif stem.endswith(".gz"):
                    stem = stem[:-3]

                out_name = f"{stem}_{noise_type}_BER{ber:02d}.npz"
                out_path = os.path.join(out_dir, out_name)

                np.savez_compressed(
                    out_path,
                    lat_u32=noisy_u32.astype(np.uint32, copy=False),
                    clean_lat_u32=clean_u32.astype(np.uint32, copy=False),
                    ber_label=np.int32(ber),
                    empirical_ber=np.float32(emp),
                    noise_type=np.array(noise_type),
                    source_clean_csv=np.array(clean_dst_path),
                    seed=np.uint32(file_seed),
                    N=np.int32(N),
                )

                manifest_rows.append({
                    "source_clean_csv": clean_dst_path,
                    "noise_npz": out_path,
                    "noise_type": noise_type,
                    "ber_label": ber,
                    "empirical_ber": float(emp),
                    "N": N,
                    "seed": int(file_seed),
                })

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(spec.out_root, "manifest.csv")
    manifest.to_csv(manifest_path, index=False)

    # also write a tiny config snapshot
    with open(os.path.join(spec.out_root, "dataset_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec.__dict__, f, indent=2)

    print(f"[OK] Wrote manifest: {manifest_path}")
    print(f"[OK] Rows: {len(manifest)}")


if __name__ == "__main__":
    # Adjust these two paths for your repo layout
    spec = DatasetSpec(
        legacy_root=os.path.join("0_legacy_data_folder", "Sample_Data"),
        out_root=os.path.join("data", "datasets", "lla_u32_v1"),
        ber_values=(10, 20, 30, 40),
        max_rows=3600,
        seed=1337,
    )
    generate(spec)
