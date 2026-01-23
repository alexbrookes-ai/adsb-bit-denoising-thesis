#!/usr/bin/env python3
"""
data_processing/bit_histograms_clean_vs_noisy.py
----------------------------------------------------------------------
Normalized per-bit histograms (0/1 rates) for clean vs noisy datasets.

This version fixes pairing: it does NOT assume BER token is at end of filename.
It pairs noisy↔clean by a canonicalized basename key and extracts BER from the
FULL PATH (filename or parent dirs), case-insensitive.

Uses:
  data_processing.loader.load_one_pair_by_paths(noise_path, clean_path, receptive_field)
which returns:
  X:          (N, rf, 32) noisy windows (bits)
  Y:          (N, rf, 32) clean windows (bits)
  y_bits_flat (N, 32)     clean bits per timestep (center target)

Modes:
  --mode center : noisy uses X[:, rf//2, :], clean uses y_bits_flat
  --mode all    : noisy uses all positions in X (flattened); clean uses all positions in Y (flattened)

Important:
- For .npz noisy files, loader.py contains embedded clean (clean_lat_u32), so
  we allow clean_path to be "" if no matching clean CSV exists.
"""

from __future__ import annotations

import os
import sys
import re
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# Ensure repo root is on sys.path so "import data_processing" works when running:
#   python3 data_processing/bit_histograms_clean_vs_noisy.py ...
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_processing import loader as dp_loader


KNOWN_EXTS = (".csv.gz", ".csv", ".gz", ".npz")

# BER detection: permissive, case-insensitive, works in filenames or directory names.
BER_RE = re.compile(r"ber[_\- ]?(\d{1,3})", re.IGNORECASE)

# Tokens commonly appearing in noisy/train/val file names that we want to ignore for matching.
NOISY_TOKENS_RE = re.compile(
    r"(?:^|[_\-\s])(?:noisy|noise|train|validation|val|trainvalidation|train_validation|tv)(?:$|[_\-\s])",
    re.IGNORECASE,
)


def _list_files_recursive(root: str) -> List[str]:
    out: List[str] = []
    for r, _, files in os.walk(root):
        for fn in files:
            if fn.endswith(KNOWN_EXTS):
                out.append(os.path.join(r, fn))
    return out


def _strip_known_exts(name: str) -> str:
    for ext in KNOWN_EXTS:
        if name.endswith(ext):
            return name[: -len(ext)]
    return os.path.splitext(name)[0]


def _extract_ber_from_path(path: str) -> Optional[int]:
    """
    Find BER level from anywhere in the path (case-insensitive).
    Returns last match if multiple.
    """
    matches = BER_RE.findall(path)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except Exception:
        return None


def _canonical_key_from_path(path: str) -> str:
    """
    Build a robust matching key from a file path:
      - take basename
      - strip extension(s)
      - remove "BERxx" tokens
      - remove noisy/train/val tokens
      - normalize separators
    """
    bn = os.path.basename(path)
    base = _strip_known_exts(bn)

    # remove BER tokens anywhere
    base = BER_RE.sub("", base)

    # remove noisy/train/val tokens
    base = NOISY_TOKENS_RE.sub("_", base)

    # normalize separators: keep alnum, convert others to underscore
    base = re.sub(r"[^A-Za-z0-9]+", "_", base)

    # collapse underscores
    base = re.sub(r"_+", "_", base).strip("_").lower()
    return base


def _prefer_clean_path(existing: str, candidate: str) -> str:
    """
    If multiple clean files map to the same key, choose a preferred one.
    Preference: .csv.gz > .csv > .gz > .npz (though clean is usually csv).
    """
    def score(p: str) -> int:
        p = p.lower()
        if p.endswith(".csv.gz"):
            return 4
        if p.endswith(".csv"):
            return 3
        if p.endswith(".gz"):
            return 2
        if p.endswith(".npz"):
            return 1
        return 0

    if not existing:
        return candidate
    return candidate if score(candidate) > score(existing) else existing


def discover_pairs(
    noise_dir: str,
    clean_dir: Optional[str],
    ber_levels: Optional[List[int]],
    max_files_per_ber: int,
    seed: int,
    allow_npz_without_clean: bool,
    debug_examples: int = 8,
) -> List[Tuple[str, str, int]]:
    """
    Robust pairing:
      - Build clean index by canonical key (if clean_dir provided).
      - For each noisy file, compute key and look up clean.
      - If noisy is .npz and allow_npz_without_clean=True, allow clean_path="" even if not found.
      - BER extracted from full path. If not found, ber=-1 and filtered out unless ber_levels is None.

    Returns: list of (noisy_path, clean_path, ber)
    """
    rng = np.random.default_rng(seed)

    noise_files = _list_files_recursive(noise_dir)

    clean_index: Dict[str, str] = {}
    if clean_dir:
        for cf in _list_files_recursive(clean_dir):
            k = _canonical_key_from_path(cf)
            clean_index[k] = _prefer_clean_path(clean_index.get(k, ""), cf)

    # Track debug stats
    missing_clean: List[str] = []
    missing_ber: List[str] = []

    per_ber: Dict[int, List[Tuple[str, str, int]]] = {}

    for nf in noise_files:
        ber = _extract_ber_from_path(nf)
        if ber is None:
            # If ber_levels specified, we can't confidently place this file; skip.
            if ber_levels is not None:
                missing_ber.append(nf)
                continue
            ber = -1

        if ber_levels is not None and ber not in ber_levels:
            continue

        key = _canonical_key_from_path(nf)
        clean_path = clean_index.get(key, "")

        if not clean_path:
            # If noise is NPZ, loader can still work because it embeds clean_lat_u32
            if allow_npz_without_clean and nf.lower().endswith(".npz"):
                clean_path = ""
            else:
                missing_clean.append(nf)
                continue

        per_ber.setdefault(ber, []).append((nf, clean_path, ber))

    # Downsample per BER
    out: List[Tuple[str, str, int]] = []
    for ber, pairs in sorted(per_ber.items(), key=lambda kv: kv[0]):
        if len(pairs) > max_files_per_ber:
            idx = rng.choice(len(pairs), size=max_files_per_ber, replace=False)
            pairs = [pairs[i] for i in idx]
        out.extend(pairs)

    # Debug summary (always useful when pairing is tricky)
    print("\n=== Pair discovery summary ===")
    print(f"Noise dir: {noise_dir}")
    print(f"Clean dir: {clean_dir if clean_dir else '(none)'}")
    print(f"Noise files scanned: {len(noise_files)}")
    print(f"Unique clean keys indexed: {len(clean_index)}")
    print(f"Pairs discovered (before per-BER cap): {sum(len(v) for v in per_ber.values())}")
    for ber, pairs in sorted(per_ber.items(), key=lambda kv: kv[0]):
        print(f"  BER {ber}: {len(pairs)} pairs")

    if missing_ber:
        print(f"[WARN] Noise files with no BER token in path (skipped because --ber_levels set): {len(missing_ber)}")
        for p in missing_ber[:debug_examples]:
            print("  example(no_ber):", p)

    if missing_clean:
        print(f"[WARN] Noise files with no matching clean (skipped): {len(missing_clean)}")
        for p in missing_clean[:debug_examples]:
            print("  example(no_clean):", p)

    print("=== End summary ===\n")
    return out


def bernoulli_entropy(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def bernoulli_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    q = np.clip(q, eps, 1.0 - eps)
    return p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))


def _sample_rows_tf(t: tf.Tensor, max_rows: int, seed: int) -> tf.Tensor:
    n = tf.shape(t)[0]
    max_rows = int(max_rows)
    if max_rows <= 0:
        return t
    if tf.executing_eagerly():
        n_int = int(n.numpy())
        if n_int <= max_rows:
            return t
        idx = tf.random.stateless_shuffle(tf.range(n_int), seed=[seed, 1337])[:max_rows]
        return tf.gather(t, idx, axis=0)
    idx = tf.random.stateless_shuffle(tf.range(n), seed=[seed, 1337])[:max_rows]
    return tf.gather(t, idx, axis=0)


def accumulate_bit_counts(
    pairs: List[Tuple[str, str, int]],
    receptive_field: int,
    mode: str,
    max_windows_per_file: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ones_clean = np.zeros(32, dtype=np.int64)
    tot_clean = np.zeros(32, dtype=np.int64)
    ones_noisy = np.zeros(32, dtype=np.int64)
    tot_noisy = np.zeros(32, dtype=np.int64)

    rf = int(receptive_field)
    c = rf // 2

    for i, (noisy_path, clean_path, ber) in enumerate(pairs):
        try:
            X, Y, y_bits_flat = dp_loader.load_one_pair_by_paths(noisy_path, clean_path, rf)

            if X.shape.rank != 3 or int(X.shape[-1]) != 32:
                raise ValueError(f"Unexpected X shape {X.shape} from {noisy_path}")
            if Y.shape.rank != 3 or int(Y.shape[-1]) != 32:
                raise ValueError(f"Unexpected Y shape {Y.shape} from {clean_path if clean_path else noisy_path}")
            if y_bits_flat.shape.rank != 2 or int(y_bits_flat.shape[-1]) != 32:
                raise ValueError(f"Unexpected y_bits_flat shape {y_bits_flat.shape} from {clean_path if clean_path else noisy_path}")

            if max_windows_per_file > 0:
                X = _sample_rows_tf(X, max_windows_per_file, seed + i)
                Y = _sample_rows_tf(Y, max_windows_per_file, seed + i + 999)
                y_bits_flat = _sample_rows_tf(y_bits_flat, max_windows_per_file, seed + i + 1999)

            if mode == "center":
                noisy_bits = tf.cast(X[:, c, :] > 0.5, tf.int64)      # (N, 32)
                clean_bits = tf.cast(y_bits_flat > 0.5, tf.int64)     # (N, 32)
            elif mode == "all":
                noisy_bits = tf.cast(tf.reshape(X, [-1, 32]) > 0.5, tf.int64)  # (N*rf, 32)
                clean_bits = tf.cast(tf.reshape(Y, [-1, 32]) > 0.5, tf.int64)  # (N*rf, 32)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            ones_noisy += tf.reduce_sum(noisy_bits, axis=0).numpy().astype(np.int64)
            tot_noisy += int(noisy_bits.shape[0])

            ones_clean += tf.reduce_sum(clean_bits, axis=0).numpy().astype(np.int64)
            tot_clean += int(clean_bits.shape[0])

            if (i + 1) % 10 == 0:
                print(f"[INFO] Processed {i+1}/{len(pairs)} file pairs...")

        except Exception as e:
            print(
                "[WARN] Skipping pair due to error:\n"
                f"  noisy={noisy_path}\n"
                f"  clean={clean_path if clean_path else '(none / embedded)'}\n"
                f"  ber={ber}\n"
                f"  err={repr(e)}"
            )

    return ones_clean, tot_clean, ones_noisy, tot_noisy


def plot_bit_probs(p1_clean: np.ndarray, p1_noisy: np.ndarray, title: str, save_path: Optional[str]):
    bits = np.arange(32)
    p0_clean = 1.0 - p1_clean
    p0_noisy = 1.0 - p1_noisy
    delta = p1_noisy - p1_clean

    plt.figure(figsize=(12, 10))

    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(bits, p1_clean, marker="o", label="Clean: P(bit=1)")
    ax1.plot(bits, p1_noisy, marker="o", label="Noisy: P(bit=1)")
    ax1.set_title(title)
    ax1.set_ylabel("Probability")
    ax1.set_xticks(bits)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(bits, p0_clean, marker="o", label="Clean: P(bit=0)")
    ax2.plot(bits, p0_noisy, marker="o", label="Noisy: P(bit=0)")
    ax2.set_ylabel("Probability")
    ax2.set_xticks(bits)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    ax3 = plt.subplot(3, 1, 3)
    ax3.bar(bits, delta)
    ax3.set_ylabel("ΔP(1) = Noisy - Clean")
    ax3.set_xlabel("Bit index (0..31)")
    ax3.set_xticks(bits)
    ax3.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"[OK] Saved plot to: {save_path}")

    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", type=str, default="", help="Directory containing CLEAN files (can be empty if noise npz embeds clean)")
    ap.add_argument("--noise_dir", type=str, required=True, help="Directory containing NOISY files")
    ap.add_argument("--receptive_field", type=int, default=33)
    ap.add_argument("--ber_levels", type=str, default="10,20,30,40", help="Comma-separated BERs to include. Use empty string to disable filtering.")
    ap.add_argument("--max_files_per_ber", type=int, default=20)
    ap.add_argument("--max_windows_per_file", type=int, default=50000, help="Cap windows per file (0 disables)")
    ap.add_argument("--mode", type=str, choices=["center", "all"], default="center")
    ap.add_argument("--allow_npz_without_clean", action="store_true", help="Allow .npz noisy files to run without matching clean CSV")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--save_png", type=str, default="", help="If set, save plot PNG to this path")
    args = ap.parse_args()

    clean_dir = args.clean_dir.strip() or None

    ber_levels: Optional[List[int]]
    if args.ber_levels.strip() == "":
        ber_levels = None
    else:
        ber_levels = [int(x) for x in args.ber_levels.split(",") if x.strip() != ""]

    pairs = discover_pairs(
        noise_dir=args.noise_dir,
        clean_dir=clean_dir,
        ber_levels=ber_levels,
        max_files_per_ber=int(args.max_files_per_ber),
        seed=int(args.seed),
        allow_npz_without_clean=bool(args.allow_npz_without_clean),
    )

    if not pairs:
        raise RuntimeError(
            "No file pairs discovered.\n"
            "Look at the printed 'Pair discovery summary' above—especially the 'no_ber' and 'no_clean' examples.\n"
            "Common fixes:\n"
            "  - if Train_Validation is mostly .npz, add --allow_npz_without_clean\n"
            "  - if BER isn't present in paths, set --ber_levels \"\" to disable BER filtering\n"
        )

    ones_c, tot_c, ones_n, tot_n = accumulate_bit_counts(
        pairs=pairs,
        receptive_field=int(args.receptive_field),
        mode=str(args.mode),
        max_windows_per_file=int(args.max_windows_per_file),
        seed=int(args.seed),
    )

    tot_c = np.maximum(tot_c, 1)
    tot_n = np.maximum(tot_n, 1)

    p1_clean = ones_c / tot_c
    p1_noisy = ones_n / tot_n

    H_clean = bernoulli_entropy(p1_clean)
    H_noisy = bernoulli_entropy(p1_noisy)
    kl_cn = bernoulli_kl(p1_clean, p1_noisy)

    print("\n=== Summary ===")
    print(f"Mode: {args.mode}")
    print(f"Counted samples per bit (clean): {int(tot_c[0])}")
    print(f"Counted samples per bit (noisy): {int(tot_n[0])}")
    print(f"Mean |ΔP(1)| across bits: {float(np.mean(np.abs(p1_noisy - p1_clean))):.6f}")
    print(f"Mean entropy per bit (clean): {float(np.mean(H_clean)):.4f} bits")
    print(f"Mean entropy per bit (noisy): {float(np.mean(H_noisy)):.4f} bits")
    print(f"Mean KL(clean || noisy): {float(np.mean(kl_cn)):.6f} nats")

    title = "Per-bit normalized histograms (clean vs noisy)"
    if ber_levels is not None:
        title += f" | BER in {{{', '.join(map(str, ber_levels))}}}"
    else:
        title += " | BER=ALL/UNKNOWN"
    title += f" | mode={args.mode}"

    save_path = args.save_png.strip() or None
    plot_bit_probs(p1_clean, p1_noisy, title=title, save_path=save_path)


if __name__ == "__main__":
    main()
