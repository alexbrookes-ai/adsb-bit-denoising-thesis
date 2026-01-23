#!/usr/bin/env python3
"""
data_processing/float_histograms_clean_vs_noisy.py
----------------------------------------------------------------------
Normalized float-value histograms for clean vs noisy datasets, with a
dedicated "NaN bucket" for NaN values.

Pairs noisy↔clean robustly (same logic as bit_histograms_clean_vs_noisy.py):
- Does NOT assume BER token is at end of filename.
- Extracts BER from FULL PATH (filename or parent dirs), case-insensitive.
- Pairs noisy↔clean by a canonicalized basename key.

Loads data via:
  data_processing.loader.load_one_pair_by_paths(noise_path, clean_path, receptive_field)

Then converts bitfields -> float32 using:
  data_processing.bit_utils.tensor_to_float

Histogram semantics:
- Values are aggregated from either:
    --mode center : noisy uses X[:, rf//2, :], clean uses y_bits_flat
    --mode all    : noisy uses all positions in X (flattened), clean uses all positions in Y (flattened)
- Normalized histogram (probability mass sums to 1) for:
    - clean finite values
    - noisy finite values
- Additionally, each dataset gets a dedicated "NaN" bucket whose mass equals:
    (#NaN) / (total count including NaN, excluding +/-inf unless --include_inf)

Notes:
- If you have legacy float ranges that are huge, consider setting --clip_min/--clip_max.
- If bins are specified, they apply only to finite numeric values; NaNs go to the NaN bucket.

Example:
  python3 data_processing/float_histograms_clean_vs_noisy.py \
    --noise_dir data/Train_Validation \
    --clean_dir data/datasets/lla_u32_v1/clean_csv \
    --allow_npz_without_clean \
    --mode center \
    --ber_levels 10,20,30,40 \
    --max_files_per_ber 20 \
    --max_windows_per_file 200000 \
    --bins 200 \
    --clip_min -90 --clip_max 90 \
    --save_png results/float_hist_clean_vs_noisy.png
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

# Ensure repo root on sys.path
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_processing import loader as dp_loader
from data_processing.bit_utils import tensor_to_float


KNOWN_EXTS = (".csv.gz", ".csv", ".gz", ".npz")

BER_RE = re.compile(r"ber[_\- ]?(\d{1,3})", re.IGNORECASE)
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
    matches = BER_RE.findall(path)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except Exception:
        return None


def _canonical_key_from_path(path: str) -> str:
    bn = os.path.basename(path)
    base = _strip_known_exts(bn)
    base = BER_RE.sub("", base)
    base = NOISY_TOKENS_RE.sub("_", base)
    base = re.sub(r"[^A-Za-z0-9]+", "_", base)
    base = re.sub(r"_+", "_", base).strip("_").lower()
    return base


def _prefer_clean_path(existing: str, candidate: str) -> str:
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
    rng = np.random.default_rng(seed)

    noise_files = _list_files_recursive(noise_dir)

    clean_index: Dict[str, str] = {}
    if clean_dir:
        for cf in _list_files_recursive(clean_dir):
            k = _canonical_key_from_path(cf)
            clean_index[k] = _prefer_clean_path(clean_index.get(k, ""), cf)

    missing_clean: List[str] = []
    missing_ber: List[str] = []

    per_ber: Dict[int, List[Tuple[str, str, int]]] = {}

    for nf in noise_files:
        ber = _extract_ber_from_path(nf)
        if ber is None:
            if ber_levels is not None:
                missing_ber.append(nf)
                continue
            ber = -1

        if ber_levels is not None and ber not in ber_levels:
            continue

        key = _canonical_key_from_path(nf)
        clean_path = clean_index.get(key, "")

        if not clean_path:
            if allow_npz_without_clean and nf.lower().endswith(".npz"):
                clean_path = ""
            else:
                missing_clean.append(nf)
                continue

        per_ber.setdefault(ber, []).append((nf, clean_path, ber))

    out: List[Tuple[str, str, int]] = []
    for ber, pairs in sorted(per_ber.items(), key=lambda kv: kv[0]):
        if len(pairs) > max_files_per_ber:
            idx = rng.choice(len(pairs), size=max_files_per_ber, replace=False)
            pairs = [pairs[i] for i in idx]
        out.extend(pairs)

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


def _bits_to_float_flat(bits_2d_or_3d: tf.Tensor) -> np.ndarray:
    """
    Convert bits -> float and return a 1D numpy array.
    Accepts:
      - (N,32)
      - (N,T,32)
    """
    f = tensor_to_float(bits_2d_or_3d)
    f = tf.reshape(f, [-1])
    return f.numpy().astype(np.float32, copy=False)


def accumulate_float_values(
    pairs: List[Tuple[str, str, int]],
    receptive_field: int,
    mode: str,
    max_windows_per_file: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      clean_vals_1d, noisy_vals_1d  (both float32 arrays, include NaN/Inf if present)
    """
    rf = int(receptive_field)
    c = rf // 2

    clean_chunks: List[np.ndarray] = []
    noisy_chunks: List[np.ndarray] = []

    for i, (noisy_path, clean_path, ber) in enumerate(pairs):
        try:
            X, Y, y_bits_flat = dp_loader.load_one_pair_by_paths(noisy_path, clean_path, rf)

            if max_windows_per_file > 0:
                X = _sample_rows_tf(X, max_windows_per_file, seed + i)
                Y = _sample_rows_tf(Y, max_windows_per_file, seed + i + 999)
                y_bits_flat = _sample_rows_tf(y_bits_flat, max_windows_per_file, seed + i + 1999)

            if mode == "center":
                noisy_bits = tf.cast(X[:, c, :] > 0.5, tf.float32)   # (N,32)
                clean_bits = tf.cast(y_bits_flat > 0.5, tf.float32)  # (N,32)
                noisy_f = _bits_to_float_flat(noisy_bits)
                clean_f = _bits_to_float_flat(clean_bits)
            elif mode == "all":
                noisy_bits = tf.cast(tf.reshape(X, [-1, 32]) > 0.5, tf.float32)
                clean_bits = tf.cast(tf.reshape(Y, [-1, 32]) > 0.5, tf.float32)
                noisy_f = _bits_to_float_flat(noisy_bits)
                clean_f = _bits_to_float_flat(clean_bits)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            noisy_chunks.append(noisy_f)
            clean_chunks.append(clean_f)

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

    if not clean_chunks or not noisy_chunks:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    clean_vals = np.concatenate(clean_chunks, axis=0)
    noisy_vals = np.concatenate(noisy_chunks, axis=0)
    return clean_vals, noisy_vals


def _normalized_hist_with_nan_bucket(
    values: np.ndarray,
    bins: int,
    range_min: Optional[float],
    range_max: Optional[float],
    clip_min: Optional[float],
    clip_max: Optional[float],
    include_inf: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Returns:
      hist_probs: (bins+1,)  last entry is NaN bucket probability
      bin_edges: (bins+1,)   edges for numeric bins (NaN bucket has no edge)
      nan_prob: float        same as last entry
    """
    v = np.asarray(values, dtype=np.float32)

    # Separate NaN
    nan_mask = np.isnan(v)
    nan_count = int(np.sum(nan_mask))

    # Handle inf
    if include_inf:
        finite_mask = ~nan_mask  # include +/-inf in numeric
    else:
        finite_mask = np.isfinite(v) & (~nan_mask)

    finite = v[finite_mask]

    # Optional clipping (applies to numeric only)
    if clip_min is not None:
        finite = np.maximum(finite, float(clip_min))
    if clip_max is not None:
        finite = np.minimum(finite, float(clip_max))

    # Determine histogram range (numeric bins only)
    if range_min is not None and range_max is not None:
        rmin, rmax = float(range_min), float(range_max)
    else:
        if finite.size == 0:
            rmin, rmax = -1.0, 1.0
        else:
            rmin, rmax = float(np.min(finite)), float(np.max(finite))
            if not np.isfinite(rmin) or not np.isfinite(rmax) or rmin == rmax:
                rmin, rmax = -1.0, 1.0

    counts, edges = np.histogram(finite, bins=int(bins), range=(rmin, rmax))

    total = int(finite.size) + nan_count
    if total <= 0:
        probs = np.zeros(int(bins) + 1, dtype=np.float64)
        return probs, edges, 0.0

    probs_numeric = counts.astype(np.float64) / float(total)
    nan_prob = float(nan_count) / float(total)

    probs = np.concatenate([probs_numeric, np.array([nan_prob], dtype=np.float64)], axis=0)
    return probs, edges, nan_prob


def plot_float_histograms(
    clean_probs: np.ndarray,
    noisy_probs: np.ndarray,
    bin_edges: np.ndarray,
    title: str,
    save_path: Optional[str],
):
    """
    Plots two normalized histograms over the same numeric bins, plus a NaN bucket.
    We render as bar charts; NaN bucket is an extra bar at x = last+1.
    """
    bins = len(bin_edges) - 1
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    # x positions: numeric centers + one extra for NaN
    x_num = centers
    # Place NaN bucket just to the right of last numeric center
    nan_x = centers[-1] + (centers[-1] - centers[-2] if bins > 1 else 1.0)

    plt.figure(figsize=(12, 6))

    # For numeric bins, choose a reasonable bar width
    if bins > 1:
        width = (centers[1] - centers[0]) * 0.9
    else:
        width = 0.9

    # Numeric bars
    plt.bar(x_num - width * 0.25, clean_probs[:-1], width=width * 0.5, label="Clean (finite)")
    plt.bar(x_num + width * 0.25, noisy_probs[:-1], width=width * 0.5, label="Noisy (finite)")

    # NaN bucket bars
    plt.bar([nan_x - width * 0.25], [clean_probs[-1]], width=width * 0.5, label="Clean (NaN)")
    plt.bar([nan_x + width * 0.25], [noisy_probs[-1]], width=width * 0.5, label="Noisy (NaN)")

    plt.title(title)
    plt.ylabel("Probability mass (normalized)")

    # Tick labels: keep it readable
    xticks = list(np.linspace(centers[0], centers[-1], num=min(8, bins)).tolist()) + [nan_x]
    xticklabels = [f"{t:.1f}" for t in xticks[:-1]] + ["NaN"]
    plt.xticks(xticks, xticklabels, rotation=0)

    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"[OK] Saved plot to: {save_path}")

    plt.show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", type=str, default="", help="Directory containing CLEAN files (optional if noise npz embeds clean)")
    ap.add_argument("--noise_dir", type=str, required=True, help="Directory containing NOISY files")
    ap.add_argument("--receptive_field", type=int, default=33)

    ap.add_argument("--ber_levels", type=str, default="10,20,30,40", help="Comma-separated BERs to include. Empty disables filtering.")
    ap.add_argument("--max_files_per_ber", type=int, default=20)
    ap.add_argument("--max_windows_per_file", type=int, default=50000, help="Cap windows per file (0 disables)")
    ap.add_argument("--mode", type=str, choices=["center", "all"], default="center")
    ap.add_argument("--allow_npz_without_clean", action="store_true")

    # Histogram controls
    ap.add_argument("--bins", type=int, default=200, help="Number of numeric bins (NaN is extra bucket)")
    ap.add_argument("--range_min", type=float, default=None, help="Histogram min (numeric only). If unset, use data min.")
    ap.add_argument("--range_max", type=float, default=None, help="Histogram max (numeric only). If unset, use data max.")
    ap.add_argument("--clip_min", type=float, default=None, help="Clip numeric values below this before histogram.")
    ap.add_argument("--clip_max", type=float, default=None, help="Clip numeric values above this before histogram.")
    ap.add_argument("--include_inf", action="store_true", help="Include +/-inf in numeric bins instead of excluding.")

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
            "Common fixes:\n"
            "  - if Train_Validation is mostly .npz, add --allow_npz_without_clean\n"
            "  - if BER isn't present in paths, set --ber_levels \"\" to disable BER filtering\n"
        )

    clean_vals, noisy_vals = accumulate_float_values(
        pairs=pairs,
        receptive_field=int(args.receptive_field),
        mode=str(args.mode),
        max_windows_per_file=int(args.max_windows_per_file),
        seed=int(args.seed),
    )

    if clean_vals.size == 0 or noisy_vals.size == 0:
        raise RuntimeError("No float values accumulated (all pairs may have failed). Check warnings above.")

    clean_probs, edges, clean_nan = _normalized_hist_with_nan_bucket(
        clean_vals,
        bins=int(args.bins),
        range_min=args.range_min,
        range_max=args.range_max,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        include_inf=bool(args.include_inf),
    )
    noisy_probs, _, noisy_nan = _normalized_hist_with_nan_bucket(
        noisy_vals,
        bins=int(args.bins),
        range_min=args.range_min,
        range_max=args.range_max,
        clip_min=args.clip_min,
        clip_max=args.clip_max,
        include_inf=bool(args.include_inf),
    )

    # Summary
    def _pct(x: float) -> str:
        return f"{100.0 * x:.4f}%"

    print("\n=== Float histogram summary ===")
    print(f"Mode: {args.mode}")
    print(f"Total clean samples (incl NaN): {int(clean_vals.size)}")
    print(f"Total noisy samples (incl NaN): {int(noisy_vals.size)}")
    print(f"Clean NaN mass: {_pct(clean_nan)}")
    print(f"Noisy NaN mass: {_pct(noisy_nan)}")
    print("Numeric-bin mass (clean):", f"{float(np.sum(clean_probs[:-1])):.6f}")
    print("Numeric-bin mass (noisy):", f"{float(np.sum(noisy_probs[:-1])):.6f}")
    print("NaN-bin mass (clean):", f"{float(clean_probs[-1]):.6f}")
    print("NaN-bin mass (noisy):", f"{float(noisy_probs[-1]):.6f}")

    title = "Normalized float histogram (clean vs noisy) + NaN bucket"
    if ber_levels is not None:
        title += f" | BER in {{{', '.join(map(str, ber_levels))}}}"
    else:
        title += " | BER=ALL/UNKNOWN"
    title += f" | mode={args.mode}"

    save_path = args.save_png.strip() or None
    plot_float_histograms(clean_probs, noisy_probs, edges, title=title, save_path=save_path)


if __name__ == "__main__":
    main()
