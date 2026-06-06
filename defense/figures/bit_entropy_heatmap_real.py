# thesis_visuals/bit_entropy_heatmap_real.py
"""
IEEE-754 Bit Entropy Heatmap from Real ADS-B Trajectories -- Thesis Figure
===========================================================================
Reads real flight tracks from the clean ADS-B dataset (data/Clean/*.gz).
Each file is one complete aircraft flight (lat/lon/alt_geom, no track ID).

Because each file covers a full flight (Δlat typically 12–25°), the script
uses a sliding-window segmenter to extract sub-flight windows of varying
lengths from each track.  Each window's Δlat determines which bin it falls
into, populating all bins from real data.

  Window lengths tried per flight: WIN_LENGTHS (points)
  Stride between windows: WIN_STRIDE (points)
  Windows with Δlat outside BIN_EDGES are discarded.

Within each window the Shannon entropy of every IEEE-754 bit is computed,
then averaged across all windows in the same Δlat bin.

Column auto-detection
---------------------
  Latitude column : any column whose name contains 'lat' (case-insensitive)
  Track ID column : not expected; each file is one flight.

Usage (from ANT_Center_Git root):
    python thesis_visuals/bit_entropy_heatmap_real.py
    python thesis_visuals/bit_entropy_heatmap_real.py --peek
    python thesis_visuals/bit_entropy_heatmap_real.py --max_files 50
    python thesis_visuals/bit_entropy_heatmap_real.py \\
        --data_root data --out thesis_visuals/bit_entropy_real.png
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

# -- Defaults -----------------------------------------------------------------
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUTPUT    = Path("thesis_visuals/bit_entropy_heatmap_real.png")
LAT_MIN, LAT_MAX  = -90.0, 90.0
MAX_FILES         = None   # set to e.g. 50 to limit during development

# Sliding window parameters
# Multiple lengths are used so every Δlat bin gets populated from real data.
# Each length is applied with WIN_STRIDE overlap across the full flight.
WIN_LENGTHS = [5, 10, 20, 40, 80, 160, 320]   # window sizes in samples
WIN_STRIDE  = 5                                 # step between window starts

# Δlat bin definitions (degrees)
BIN_EDGES  = np.array([0.0, 0.25, 0.75, 1.5, 3.0, 6.0, 12.0, 25.0])
BIN_LABELS = [
    r"$<0.25°$",
    r"$0.25$–$0.75°$",
    r"$0.75$–$1.5°$",
    r"$1.5$–$3°$",
    r"$3$–$6°$",
    r"$6$–$12°$",
    r"$12$–$25°$",
]
# -----------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Column detection
# ---------------------------------------------------------------------------

def detect_columns(clean_dir: Path) -> str:
    """Peek at the first .gz file and return the latitude column name."""
    gz_files = sorted(clean_dir.glob("*.gz"))
    if not gz_files:
        raise FileNotFoundError(f"No .gz files found in {clean_dir}")

    with gzip.open(gz_files[0], "rt") as f:
        header = f.readline().strip()

    cols = [c.strip() for c in header.split(",")]
    print(f"  Columns in {gz_files[0].name}:")
    print(f"    {cols}\n")

    lat_col = next((c for c in cols if "lat" in c.lower()), None)
    if lat_col is None:
        raise ValueError(f"No latitude column found in {cols}")
    print(f"  Latitude column : '{lat_col}'")
    print(f"  Each file is one complete flight (no track ID column needed)")
    return lat_col


# ---------------------------------------------------------------------------
# Bit manipulation
# ---------------------------------------------------------------------------

def lat_to_bits(lat_arr: np.ndarray) -> np.ndarray:
    """
    Convert float32 latitude array → (N, 32) uint8 binary matrix, MSB-first.
      col 0       = sign bit
      cols 1-8    = biased exponent (MSB first)
      cols 9-31   = mantissa (MSB first)
    """
    f32 = lat_arr.astype(np.float32)
    u32 = np.frombuffer(f32.tobytes(), dtype=np.uint32)
    return np.unpackbits(u32.view(np.uint8).reshape(-1, 4), axis=1)


def within_track_entropy(bit_matrix: np.ndarray) -> np.ndarray:
    """Shannon entropy per bit over a (T, 32) binary matrix → (32,) array."""
    p1 = bit_matrix.mean(axis=0)
    p0 = 1.0 - p1
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(
            (p1 > 0) & (p1 < 1),
            -(p0 * np.log2(np.where(p0 > 0, p0, 1.0))
              + p1 * np.log2(np.where(p1 > 0, p1, 1.0))),
            0.0,
        )
    return h


# ---------------------------------------------------------------------------
# Data loading and windowed segmentation
# ---------------------------------------------------------------------------

def load_and_segment(
    data_root: Path,
    lat_col: str,
    max_files: int | None,
    win_lengths: list[int],
    win_stride: int,
) -> list[np.ndarray]:
    """
    Read each flight file and extract sliding windows of multiple lengths.

    For each window length W and stride S, windows [0:W], [S:S+W], [2S:2S+W]…
    are extracted from the full flight latitude sequence.  Each window becomes
    one candidate track; its Δlat determines which bin it will fall into.

    Returns a list of float32 arrays, one per valid window.
    """
    clean_dir = data_root / "Clean"
    gz_files  = sorted(clean_dir.glob("*.gz"))
    if max_files is not None:
        gz_files = gz_files[:max_files]

    print(f"  Source dir   : {clean_dir}")
    print(f"  Files        : {len(gz_files)}")
    print(f"  Window sizes : {win_lengths} samples")
    print(f"  Stride       : {win_stride} samples\n")

    windows = []
    skipped = 0

    for fi, fpath in enumerate(gz_files):
        try:
            with gzip.open(fpath, "rt") as f:
                df = pd.read_csv(f, usecols=[lat_col])

            lats = (pd.to_numeric(df[lat_col], errors="coerce")
                    .dropna()
                    .pipe(lambda s: s[s.between(LAT_MIN, LAT_MAX)])
                    .to_numpy(dtype=np.float32))

            if len(lats) == 0:
                continue

            # Slide each window length across this flight
            for W in win_lengths:
                if W > len(lats):
                    continue
                for start in range(0, len(lats) - W + 1, win_stride):
                    windows.append(lats[start : start + W])

        except Exception as e:
            print(f"    [WARN] {fpath.name}: {e}")
            skipped += 1

        if (fi + 1) % 50 == 0 or fi == len(gz_files) - 1:
            print(f"    [{fi+1}/{len(gz_files)}]  windows so far: {len(windows):,}")

    print(f"\n  Files read   : {len(gz_files) - skipped}/{len(gz_files)}"
          f"  ({skipped} skipped)")
    print(f"  Total windows: {len(windows):,}")
    return windows


# ---------------------------------------------------------------------------
# Entropy computation
# ---------------------------------------------------------------------------

def compute_entropy_matrix(
    windows: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bin windows by their Δlat and compute mean within-window bit entropy.

    Returns
    -------
    entropy_mat : (n_bins, 32) float64
    bin_counts  : (n_bins,) int
    """
    n_bins      = len(BIN_LABELS)
    entropy_acc = [[] for _ in range(n_bins)]

    for lats in windows:
        delta   = float(lats.max() - lats.min())
        bin_idx = int(np.searchsorted(BIN_EDGES[1:], delta))
        bin_idx = min(bin_idx, n_bins - 1)
        bits    = lat_to_bits(lats)
        entropy_acc[bin_idx].append(within_track_entropy(bits))

    entropy_mat = np.zeros((n_bins, 32))
    bin_counts  = np.zeros(n_bins, dtype=int)

    for bi in range(n_bins):
        if entropy_acc[bi]:
            entropy_mat[bi] = np.mean(entropy_acc[bi], axis=0)
            bin_counts[bi]  = len(entropy_acc[bi])

    print("\n-- Window counts per Δlat bin " + "-" * 29)
    for bi, lab in enumerate(BIN_LABELS):
        bar = "█" * min(bin_counts[bi] // 100, 50)
        print(f"  {lab:>15s}  {bin_counts[bi]:>8,}  {bar}")
    print()

    return entropy_mat, bin_counts


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_entropy_heatmap(
    entropy_mat: np.ndarray,
    bin_counts: np.ndarray,
    output: Path,
):
    BG      = "#ffffff"
    FG      = "#1a1a2a"
    DIV_COL = "#374151"

    cmap = LinearSegmentedColormap.from_list(
        "bit_entropy",
        ["#1e3a5f", "#dbeafe", "#d97706"],
        N=256,
    )

    n_bins = entropy_mat.shape[0]

    # Y-tick labels include track counts
    ytick_labels = [
        f"{lab}  (n={bin_counts[bi]:,})"
        for bi, lab in enumerate(BIN_LABELS)
    ]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # Grey out bins with no data
    plot_data = entropy_mat.copy()
    for bi in range(n_bins):
        if bin_counts[bi] == 0:
            plot_data[bi] = np.nan

    im = ax.imshow(
        plot_data,
        aspect="auto",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
        origin="upper",
    )

    ax.set_facecolor("#e5e7eb")   # grey shows through for NaN rows

    # ---- IEEE-754 field boundary lines ------------------------------------
    for x in [0.5, 8.5]:
        ax.axvline(x, color=DIV_COL, linewidth=1.4, zorder=5)

    # ---- field annotation bar above heatmap --------------------------------
    ax.set_xlim(-0.5, 31.5)
    ax.set_ylim(n_bins - 0.5, -0.5)

    BAR_H = 0.55
    field_spans = [
        (0,  0,  "Sign",              "#374151"),
        (1,  8,  "Exponent (8 bits)", "#1e3a5f"),
        (9,  31, "Mantissa (23 bits)","#92400e"),
    ]
    for x0, x1, label, fc in field_spans:
        rect = Rectangle(
            (x0 - 0.5, -BAR_H - 0.05), x1 - x0 + 1, BAR_H,
            transform=ax.transData, clip_on=False,
            facecolor=fc, edgecolor="white", linewidth=0.8, zorder=6,
        )
        ax.add_patch(rect)
        ax.text(
            (x0 + x1) / 2, -BAR_H / 2 - 0.05, label,
            ha="center", va="center",
            fontsize=8.5, color="white", fontweight="500",
            transform=ax.transData, clip_on=False, zorder=7,
        )

    # ---- axes ticks and labels ---------------------------------------------
    ax.set_xticks(range(32))
    ax.set_xticklabels([str(i) for i in range(32)], fontsize=7, color=FG)
    ax.set_xlabel("Bit position (MSB = 0)", fontsize=10, color=FG, labelpad=8)

    ax.set_yticks(range(n_bins))
    ax.set_yticklabels(ytick_labels, fontsize=8.5, color=FG)
    ax.set_ylabel(
        r"Total latitude excursion $\Delta\mathrm{lat}$ per track",
        fontsize=10, color=FG, labelpad=8,
    )

    ax.tick_params(colors=FG, which="both", length=3)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
        spine.set_linewidth(0.6)

    # ---- colorbar ----------------------------------------------------------
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Shannon entropy (bits)", fontsize=9, color=FG, labelpad=8)
    cbar.ax.tick_params(colors=FG, labelsize=8)
    cbar.outline.set_edgecolor("#cccccc")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0.00\n(frozen)", "0.25", "0.50", "0.75", "1.00\n(max)"])



    # ---- title -------------------------------------------------------------
    ax.set_title(
        "IEEE-754 Bit Entropy of Real ADS-B Latitude Tracks\n"
        r"by Track Latitude Excursion (clean dataset, noiseless)",
        fontsize=11, fontweight="bold", color=FG, pad=22,
    )

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=BG)
    print(f"  Figure saved: {output}")
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="IEEE-754 bit entropy heatmap from real ADS-B trajectories")
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out",       type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--peek",      action="store_true",
                        help="Print detected column names and exit")
    parser.add_argument("--max_files", type=int, default=MAX_FILES,
                        help="Limit number of .gz files read (useful for dev)")
    parser.add_argument("--stride",    type=int, default=WIN_STRIDE,
                        help=f"Stride between windows (default {WIN_STRIDE})")
    parser.add_argument("--lat_col",   type=str, default=None,
                        help="Override auto-detected latitude column name")
    args = parser.parse_args()

    clean_dir = args.data_root / "Clean"

    print("\n" + "=" * 60)
    print("  IEEE-754 Bit Entropy -- Real ADS-B Trajectories")
    print("=" * 60)
    print(f"\n  Data root   : {args.data_root.resolve()}")
    print(f"  Output      : {args.out.resolve()}\n")

    lat_col = detect_columns(clean_dir)
    if args.lat_col:
        lat_col = args.lat_col
        print(f"  Lat col override : '{lat_col}'")

    if args.peek:
        return

    print(f"\n  max_files   : {args.max_files or 'all'}")
    print(f"  stride      : {args.stride}")
    print(f"  win lengths : {WIN_LENGTHS}\n")

    windows = load_and_segment(
        data_root   = args.data_root,
        lat_col     = lat_col,
        max_files   = args.max_files,
        win_lengths = WIN_LENGTHS,
        win_stride  = args.stride,
    )

    if not windows:
        print("[ERROR] No windows extracted. Check data path and column name.")
        return

    entropy_mat, bin_counts = compute_entropy_matrix(windows)
    plot_entropy_heatmap(entropy_mat, bin_counts, args.out)

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()