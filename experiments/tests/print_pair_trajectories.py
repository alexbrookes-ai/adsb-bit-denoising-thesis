#!/usr/bin/env python3
"""
experiments/tests/bit_pair_viz.py
----------------------------------------------------------------------
Headless visualization: bit-view of (noisy, clean-target) trajectory pairing.

Creates a PNG with:
  - noisy bit-view on top
  - clean/target bit-view on bottom
Bits are ordered 31 -> 0 on the y-axis (31 at top, 0 at bottom).
Time is on x-axis.

Supports:
  - noisy .npz containing u32 / float32 / (T,32) bits
  - clean target as .csv.gz/.csv (float columns) or .npz
  - pairing shift modes: same | next | center (shift by step or step//2)

Outputs into ./tmp/pair_viz (inside current working directory by default).

Example:
  python3 experiments/tests/bit_pair_viz.py \
    --noise_dir data/Train_Validation \
    --clean_dir data/datasets/lla_u32_v1/clean_csv \
    --noisy_file 2021-10-01_Designator-A306_Description-L2J_Category-A5_0800_burst_BER10.npz \
    --pair_mode same \
    --step 16 \
    --start 0 \
    --window 256 \
    --max_T 1024 \
    --out_dir ./tmp/pair_viz
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
import sys
from typing import List, Optional, Tuple

import numpy as np

# matplotlib is typically available in your environment; headless savefig does not need tkinter.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# -------------------------------
# CLI
# -------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Headless noisy/clean bit-view pairing visualization (PNG).")

    ap.add_argument("--noise_dir", required=True, help="Directory containing noisy .npz")
    ap.add_argument("--clean_dir", required=True, help="Directory containing clean targets (.csv.gz/.csv or .npz)")
    ap.add_argument("--noisy_file", required=True, help="Noisy file basename (e.g., ..._BER10.npz)")
    ap.add_argument("--clean_file", default=None, help="Optional override clean basename")

    ap.add_argument("--pair_mode", default="same", choices=["same", "next", "center"])
    ap.add_argument("--step", type=int, default=16, help="Step size used for next/center shift")
    ap.add_argument("--max_T", type=int, default=0, help="Optional cap on length (0 = no cap)")

    ap.add_argument("--start", type=int, default=0, help="Window start index (for highlighting)")
    ap.add_argument("--window", type=int, default=256, help="Window length (for highlighting)")

    ap.add_argument("--csv_col", type=int, default=None, help="Force clean CSV column index (0-based)")
    ap.add_argument("--csv_col_name", type=str, default=None, help="Force clean CSV column name (header required)")

    ap.add_argument("--dpi", type=int, default=140, help="PNG dpi")
    ap.add_argument("--out_dir", default="./tmp/pair_viz", help="Output dir (default inside cwd)")
    ap.add_argument("--out_name", default=None, help="Optional output filename (png). Default is derived.")
    ap.add_argument("--no_highlight", action="store_true", help="Disable window highlight box")

    ap.add_argument("--list_files", action="store_true", help="List noisy files in --noise_dir and exit")

    return ap.parse_args()


def safe_print(line: str) -> None:
    try:
        print(line)
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)


# -------------------------------
# Noisy NPZ -> u32 series
# -------------------------------

_PREFERRED_KEYS = [
    "noisy", "clean",
    "x_noisy", "x_clean",
    "x", "y",
    "data", "values",
    "u32", "arr_0",
]

def _load_npz_array(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if not z.files:
            raise ValueError(f"NPZ has no arrays: {path}")
        for k in _PREFERRED_KEYS:
            if k in z.files:
                return z[k]
        return z[z.files[0]]

def _bits_to_u32(bits_2d: np.ndarray) -> np.ndarray:
    b = (bits_2d > 0.5).astype(np.uint32)  # (T,32)
    w = (1 << np.arange(32, dtype=np.uint32))
    return (b * w).sum(axis=1).astype(np.uint32)

def _to_u32_series(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)

    # bits matrix (T,32)
    if a.ndim == 2 and a.shape[1] == 32:
        return _bits_to_u32(a)

    # (T,1) -> (T,)
    if a.ndim == 2 and a.shape[1] == 1:
        a = a[:, 0]

    if a.ndim != 1:
        a = a.reshape(-1)

    if a.dtype == np.uint32:
        return a
    if a.dtype == np.int32:
        return a.view(np.uint32)
    if a.dtype == np.float32:
        return a.view(np.uint32)
    if a.dtype == np.float64:
        return a.astype(np.float32).view(np.uint32)
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.uint32)

    raise TypeError(f"Unsupported dtype for uint32 conversion: {a.dtype}")

def load_u32_from_npz(path: str) -> np.ndarray:
    arr = _load_npz_array(path)
    return _to_u32_series(arr)


# -------------------------------
# Clean CSV(.gz) robust loading
# -------------------------------

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def _open_text(path: str):
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, "rt", newline="")

def _sniff_csv(path: str, n_lines: int = 50) -> str:
    lines = []
    with _open_text(path) as f:
        for _ in range(n_lines):
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if line:
                lines.append(line)

    joined = "\n".join(lines[:10])
    if "," in joined:
        return "comma"
    if "\t" in joined:
        return "tab"
    if re.search(r"\s+", joined):
        return "space"
    return "unknown"

def _parse_float_token(tok: str) -> Optional[float]:
    if tok is None:
        return None
    s = str(tok).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        m = _NUM_RE.search(s)
        if not m:
            return None
        try:
            return float(m.group(0))
        except Exception:
            return None

def _read_rows(path: str, dialect_name: str) -> Tuple[Optional[List[str]], List[List[str]]]:
    rows: List[List[str]] = []
    header: Optional[List[str]] = None

    with _open_text(path) as f:
        if dialect_name == "comma":
            r = csv.reader(f)
            for row in r:
                if row:
                    rows.append([c.strip() for c in row])
        elif dialect_name == "tab":
            r = csv.reader(f, delimiter="\t")
            for row in r:
                if row:
                    rows.append([c.strip() for c in row])
        else:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(re.split(r"\s+", line))

    if not rows:
        return None, []

    first = rows[0]
    numeric_count = sum(1 for t in first if _parse_float_token(t) is not None)
    if numeric_count < max(1, len(first) // 2):
        header = first
        rows = rows[1:]

    return header, rows

def _choose_best_numeric_column(rows: List[List[str]], max_check: int = 500) -> int:
    if not rows:
        raise ValueError("No rows to choose from")

    ncols = max(len(r) for r in rows)
    scores = [0] * ncols
    counts = [0] * ncols

    for r in rows[:max_check]:
        for j in range(ncols):
            if j >= len(r):
                continue
            counts[j] += 1
            if _parse_float_token(r[j]) is not None:
                scores[j] += 1

    best_j = 0
    best_rate = -1.0
    for j in range(ncols):
        if counts[j] == 0:
            continue
        rate = scores[j] / counts[j]
        # tie-break: prefer later cols (time/id often first)
        if (rate > best_rate) or (rate == best_rate and j > best_j):
            best_rate = rate
            best_j = j

    if best_rate <= 0.05:
        raise ValueError("Could not find a numeric column with reasonable parse rate")

    return best_j

def load_float32_from_csv_like(
    path: str,
    *,
    force_col: Optional[int],
    force_col_name: Optional[str],
) -> Tuple[np.ndarray, int, Optional[str]]:
    dialect = _sniff_csv(path)
    header, rows = _read_rows(path, dialect)

    if not rows:
        raise ValueError(f"No data rows found in CSV: {path}")

    used_col: int
    used_name: Optional[str] = None

    if force_col_name is not None:
        if header is None:
            raise ValueError("--csv_col_name provided but header not detected")
        hn = [h.strip() for h in header]
        if force_col_name not in hn:
            raise ValueError(f"--csv_col_name '{force_col_name}' not found in header: {hn}")
        used_col = hn.index(force_col_name)
        used_name = force_col_name
    elif force_col is not None:
        used_col = int(force_col)
        used_name = header[used_col] if (header is not None and used_col < len(header)) else None
    else:
        used_col = _choose_best_numeric_column(rows)
        used_name = header[used_col] if (header is not None and used_col < len(header)) else None

    vals: List[float] = []
    for r in rows:
        if used_col >= len(r):
            continue
        v = _parse_float_token(r[used_col])
        if v is not None:
            vals.append(v)

    if not vals:
        raise ValueError(f"No numeric values parsed for column {used_col} in {path}")

    return np.asarray(vals, dtype=np.float32), used_col, used_name

def load_u32_from_clean_path(
    path: str,
    *,
    csv_col: Optional[int],
    csv_col_name: Optional[str],
) -> Tuple[np.ndarray, dict]:
    meta = {"path": path, "type": None, "used_col": None, "used_name": None}

    if path.endswith(".npz"):
        meta["type"] = "npz"
        u32 = load_u32_from_npz(path)
        return u32, meta

    if path.endswith(".csv") or path.endswith(".csv.gz") or path.endswith(".csv_clean.gz"):
        meta["type"] = "csv"
        f32, used_col, used_name = load_float32_from_csv_like(
            path, force_col=csv_col, force_col_name=csv_col_name
        )
        meta["used_col"] = used_col
        meta["used_name"] = used_name
        return f32.view(np.uint32), meta

    raise TypeError(f"Unsupported clean file type: {path}")


# -------------------------------
# Pair resolution
# -------------------------------

def _strip_noise_suffixes(noisy_name: str) -> str:
    stem = os.path.splitext(noisy_name)[0]
    stem = re.sub(r"_BER\d{1,3}$", "", stem)
    for tag in ("_burst", "_mixed", "_uniform", "_gauss", "_flip", "_noise"):
        if stem.endswith(tag):
            stem = stem[: -len(tag)]
    return stem

def resolve_clean_path(noisy_path: str, clean_dir: str, clean_file_override: Optional[str]) -> str:
    if clean_file_override:
        p = os.path.join(clean_dir, os.path.basename(clean_file_override))
        if not os.path.exists(p):
            raise FileNotFoundError(f"--clean_file not found: {p}")
        return p

    noisy_name = os.path.basename(noisy_path)
    base = _strip_noise_suffixes(noisy_name)

    for cand in (f"{base}.csv.gz", f"{base}.csv", f"{base}.npz"):
        p = os.path.join(clean_dir, cand)
        if os.path.exists(p):
            return p

    raise FileNotFoundError(
        "Could not resolve clean pair for noisy file.\n"
        f"  noisy: {noisy_name}\n"
        f"  tried base: {base}\n"
        f"  clean_dir: {clean_dir}\n"
        f"  expected: {base}.csv.gz"
    )


# -------------------------------
# Pair alignment
# -------------------------------

def align_clean_u32(clean_u32: np.ndarray, noisy_len: int, pair_mode: str, step: int) -> np.ndarray:
    c = clean_u32.copy()

    # length match
    if c.shape[0] < noisy_len:
        c = np.pad(c, (0, noisy_len - c.shape[0]), mode="edge")
    elif c.shape[0] > noisy_len:
        c = c[:noisy_len]

    if pair_mode == "same":
        return c

    if pair_mode == "next":
        k = max(1, int(step))
        out = np.empty_like(c)
        out[:-k] = c[k:]
        out[-k:] = c[-1]
        return out

    if pair_mode == "center":
        k = max(1, int(step) // 2)
        out = np.empty_like(c)
        out[:-k] = c[k:]
        out[-k:] = c[-1]
        return out

    return c


# -------------------------------
# u32 -> bit image (32, T)
# -------------------------------

def u32_to_bits_2d(u32: np.ndarray) -> np.ndarray:
    """
    Returns bits as uint8 array with shape (32, T),
    where row 0 is bit 31, row 31 is bit 0.
    """
    x = u32.astype(np.uint32)
    # shape (T, 32) bits0..31
    bits = ((x[:, None] >> np.arange(32, dtype=np.uint32)) & 1).astype(np.uint8)
    # reverse so top row is bit31
    bits = bits[:, ::-1]          # (T,32) bit31..bit0
    return bits.T                 # (32,T)


# -------------------------------
# Plot
# -------------------------------

def plot_pair_bits(
    noisy_bits: np.ndarray,
    clean_bits: np.ndarray,
    *,
    start: int,
    window: int,
    highlight: bool,
    title: str,
    out_path: str,
    dpi: int,
) -> None:
    # (32,T)
    assert noisy_bits.shape[0] == 32 and clean_bits.shape[0] == 32
    T = min(noisy_bits.shape[1], clean_bits.shape[1])
    noisy_bits = noisy_bits[:, :T]
    clean_bits = clean_bits[:, :T]

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(max(10, T / 120), 6.5), constrained_layout=True)

    # Use simple grayscale: 0->white, 1->black
    axes[0].imshow(noisy_bits, aspect="auto", interpolation="nearest", cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(clean_bits, aspect="auto", interpolation="nearest", cmap="gray", vmin=0, vmax=1)

    axes[0].set_title("Noisy bits (bit 31 at top, bit 0 at bottom)")
    axes[1].set_title("Target/clean bits (paired)")

    for ax in axes:
        ax.set_ylabel("bit (31→0)")
        ax.set_yticks([0, 8, 16, 24, 31])
        ax.set_yticklabels(["31", "23", "15", "7", "0"])
        ax.set_xlim(0, T - 1)

    axes[1].set_xlabel("time index")

    if highlight:
        s = max(0, int(start))
        e = min(T, s + max(1, int(window)))
        w = max(1, e - s)
        # Rectangle in image coords: x=s, y=0, width=w, height=32
        for ax in axes:
            ax.add_patch(Rectangle((s, -0.5), w, 33.0, fill=False, linewidth=1.5))

    if title:
        fig.suptitle(title, fontsize=12)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


# -------------------------------
# main
# -------------------------------

def main() -> None:
    args = parse_args()

    noise_dir = os.path.abspath(args.noise_dir)
    clean_dir = os.path.abspath(args.clean_dir)

    if args.list_files:
        if not os.path.isdir(noise_dir):
            raise FileNotFoundError(f"noise_dir not found: {noise_dir}")
        files = [f for f in os.listdir(noise_dir) if f.endswith(".npz")]
        for f in sorted(files):
            safe_print(f)
        return

    noisy_file = os.path.basename(args.noisy_file)
    noisy_path = os.path.join(noise_dir, noisy_file)
    if not os.path.exists(noisy_path):
        raise FileNotFoundError(f"Noisy file not found: {noisy_path}")

    clean_path = resolve_clean_path(noisy_path, clean_dir, args.clean_file)

    noisy_u32 = load_u32_from_npz(noisy_path)
    if args.max_T and args.max_T > 0 and noisy_u32.shape[0] > args.max_T:
        noisy_u32 = noisy_u32[: args.max_T]

    clean_u32, meta = load_u32_from_clean_path(
        clean_path, csv_col=args.csv_col, csv_col_name=args.csv_col_name
    )
    clean_u32 = align_clean_u32(clean_u32, noisy_u32.shape[0], args.pair_mode, args.step)

    noisy_bits = u32_to_bits_2d(noisy_u32)
    clean_bits = u32_to_bits_2d(clean_u32)

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.out_name:
        out_name = args.out_name
        if not out_name.lower().endswith(".png"):
            out_name += ".png"
    else:
        stem = os.path.splitext(noisy_file)[0]
        out_name = f"{stem}__pairmode-{args.pair_mode}__start-{int(args.start)}__win-{int(args.window)}.png"

    out_path = os.path.join(out_dir, out_name)

    title = (
        f"{noisy_file}\n"
        f"clean={os.path.basename(clean_path)} | pair_mode={args.pair_mode} | step={args.step}"
    )
    if meta.get("type") == "csv":
        title += f" | clean_csv_col={meta.get('used_col')} ({meta.get('used_name')})"

    plot_pair_bits(
        noisy_bits=noisy_bits,
        clean_bits=clean_bits,
        start=args.start,
        window=args.window,
        highlight=(not args.no_highlight),
        title=title,
        out_path=out_path,
        dpi=args.dpi,
    )

    safe_print(f"[OK] Wrote PNG: {out_path}")
    safe_print(f"[OK] Output dir (inside cwd): {out_dir}")


if __name__ == "__main__":
    main()
