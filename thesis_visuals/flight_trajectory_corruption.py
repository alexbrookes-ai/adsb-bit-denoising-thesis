# thesis_visuals/flight_trajectory_corruption.py
"""
Flight Trajectory Corruption Visualisation -- Thesis Figure
============================================================
Selects one clean ADS-B flight track from data/Clean/*.gz, applies
synthetic bit-level corruption at all four experimental BER levels
(10%, 20%, 30%, 40%), and produces a two-panel figure:

  Left  -- Latitude vs. time, y-axis restricted to the lower-48 bounds
            (24°N–49°N).  Values outside this range are drawn but clipped
            visually, making the pole-pinned outliers visible as flat lines
            at the axis boundary.
  Right -- World map (Robinson projection) with all five conditions
            overlaid: clean (black) through BER 40% (red).

Usage (from ANT_Center_Git root):
    python thesis_visuals/flight_trajectory_corruption.py
    python thesis_visuals/flight_trajectory_corruption.py \\
        --data_root data --out thesis_visuals/flight_corruption.png \\
        --flight_idx 2 --seed 42
"""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.ticker as ticker

# ── Defaults ──────────────────────────────────────────────────────────
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUTPUT    = Path("thesis_visuals/flight_corruption.png")
FLIGHT_IDX        = 2        # 0-based index into sorted file list
SEED              = 42
BER_LEVELS        = [0.10, 0.20, 0.30, 0.40]
MAX_TRACK_PTS     = 400
# Lower-48 latitude bounds for the left panel y-axis
LAT_LO48, LAT_HI48 = 24.0, 49.5
# ──────────────────────────────────────────────────────────────────────


# ── Bit manipulation ───────────────────────────────────────────────────

def lat_to_bits(lat_arr: np.ndarray) -> np.ndarray:
    f32 = lat_arr.astype(np.float32)
    u32 = np.frombuffer(f32.tobytes(), dtype=np.uint32)
    return np.unpackbits(u32.view(np.uint8).reshape(-1, 4), axis=1)


def bits_to_lat(bits: np.ndarray) -> np.ndarray:
    packed = np.packbits(bits, axis=1)
    u32    = packed.view(np.uint32).reshape(-1)
    return np.frombuffer(u32.tobytes(), dtype=np.float32).copy()


def corrupt_bits(bits: np.ndarray, ber: float,
                 rng: np.random.Generator) -> np.ndarray:
    flips = rng.random(bits.shape) < ber
    return np.where(flips, 1 - bits, bits).astype(np.uint8)


def decode_corrupted(bits: np.ndarray, pin: float = 90.0) -> np.ndarray:
    raw = bits_to_lat(bits).astype(np.float64)
    bad = ~np.isfinite(raw)
    if bad.any():
        raw[bad] = np.where(raw[bad] > 0, pin, -pin)
    return np.clip(raw, -pin, pin)


# ── Synthetic longitude ────────────────────────────────────────────────

def make_longitude(n_pts: int, lon_start: float,
                   lon_end: float) -> np.ndarray:
    return np.linspace(lon_start, lon_end, n_pts)


# ── Data loading ───────────────────────────────────────────────────────

def load_flight(data_root: Path, flight_idx: int,
                rng: np.random.Generator,
                max_pts: int = MAX_TRACK_PTS):
    clean_dir = data_root / "Clean"
    gz_files  = sorted(clean_dir.glob("*.gz"))
    if not gz_files:
        raise FileNotFoundError(f"No .gz files in {clean_dir}")

    # Detect lat column
    with gzip.open(gz_files[0], "rt") as f:
        header = f.readline().strip()
    cols    = [c.strip() for c in header.split(",")]
    lat_col = next((c for c in cols if "lat" in c.lower()), None)
    if lat_col is None:
        raise ValueError(f"No lat column in {cols}")

    idx   = min(flight_idx, len(gz_files) - 1)
    fpath = gz_files[idx]
    print(f"  Loading flight: {fpath.name}")

    with gzip.open(fpath, "rt") as f:
        df = pd.read_csv(f, usecols=[lat_col])
    lats = (pd.to_numeric(df[lat_col], errors="coerce")
            .dropna()
            .pipe(lambda s: s[s.between(-90, 90)])
            .to_numpy(dtype=np.float32))

    if len(lats) > max_pts:
        idx_sub = np.linspace(0, len(lats) - 1, max_pts, dtype=int)
        lats    = lats[idx_sub]

    print(f"  Points    : {len(lats)}")
    print(f"  Lat range : [{lats.min():.2f}, {lats.max():.2f}]°")
    return lats


# ── Condition style table ──────────────────────────────────────────────
# Drawn bottom-to-top so clean sits on top.
# (label, color, lw_left, lw_map, alpha, zorder)
CONDITIONS = [
    ("BER 40%", "#dc2626", 0.8,  0.7,  0.55,  5),
    ("BER 30%", "#D97706", 0.9,  0.8,  0.65,  6),
    ("BER 20%", "#16A34A", 1.0,  0.9,  0.74,  7),
    ("BER 10%", "#2563EB", 1.1,  1.0,  0.83,  8),
    ("Clean",   "#1a1a2a", 1.6,  1.6,  0.95, 10),
]

C_PINNED  = "#f59e0b"


# ── Main figure ────────────────────────────────────────────────────────

def _draw_panel(ax, t_obs, lats_clean, all_lats, ylim, title,
                show_xlabel, show_ref_lines, FG, BG):
    """Draw one panel (shared logic for top and bottom)."""
    ax.set_facecolor(BG)

    # Corrupted: scatter points, highest BER drawn first
    for (label, color, _, _, alpha, zorder), lats_c in zip(
            CONDITIONS[:-1], all_lats[:-1]):
        ax.scatter(t_obs, lats_c, color=color, s=25, alpha=alpha * 0.7,
                   linewidths=0, zorder=zorder)

    # Clean: solid line on top
    _, clean_color, clean_lw, _, clean_alpha, clean_z = CONDITIONS[-1]
    ax.plot(t_obs, lats_clean, color=clean_color, linewidth=clean_lw,
            alpha=clean_alpha, zorder=clean_z)

    ax.set_ylim(*ylim)
    lo, hi = ylim
    span = hi - lo
    ax.axhspan(lo, lo + span * 0.015, color="#e5e7eb", alpha=0.6, zorder=0)
    ax.axhspan(hi - span * 0.015, hi, color="#e5e7eb", alpha=0.6, zorder=0)

    if show_ref_lines:
        for lat_ref, lab, va in [(24.5, "24.5°N (S. Florida)", "bottom"),
                                  (49.0, "49°N (N. border)",    "top")]:
            ax.axhline(lat_ref, color="#cccccc", linewidth=0.7,
                       linestyle=":", zorder=0)
            offset = 0.15 if va == "bottom" else -0.15
            ax.text(t_obs[-1] * 0.005, lat_ref + offset, lab,
                    fontsize=7.5, color="#9ca3af", va=va)

    ax.set_title(title, fontsize=10, color=FG, pad=6)
    if show_xlabel:
        ax.set_xlabel("Observation number", fontsize=11, color=FG, labelpad=6)
    ax.set_ylabel("Latitude (°)", fontsize=11, color=FG, labelpad=6)
    ax.tick_params(colors=FG, labelsize=9)
    ax.yaxis.set_major_locator(ticker.AutoLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.xaxis.set_major_locator(ticker.AutoLocator())
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.5, zorder=0)
    ax.grid(axis="x", color="#f3f4f6", linewidth=0.4, zorder=0)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
    ax.set_axisbelow(True)


def plot_figure(lats_clean, all_lats, output: Path):
    BG  = "#ffffff"
    FG  = "#1a1a2a"
    t_obs = np.arange(len(lats_clean))

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 9), facecolor=BG,
        gridspec_kw={"hspace": 0.38})
    fig.patch.set_facecolor(BG)

    # ── Top panel: full ±90° ──────────────────────────────────────────
    _draw_panel(ax_top, t_obs, lats_clean, all_lats,
                ylim=(-90, 90),
                title="Full latitude range (±90°) — pole-pinned outliers visible",
                show_xlabel=False, show_ref_lines=False, FG=FG, BG=BG)

    for lat_ref, lab, va in [(90, "90°N (N. Pole)", "top"),
                              (-90, "90°S (S. Pole)", "bottom")]:
        ax_top.axhline(lat_ref, color="#dc2626", linewidth=0.6,
                       linestyle="--", zorder=0, alpha=0.5)
        ax_top.text(t_obs[-1] * 0.005, lat_ref - 3 if lat_ref > 0 else lat_ref + 3,
                    lab, fontsize=7.5, color="#dc2626", alpha=0.7, va=va)

    # ── Bottom panel: lower-48 zoom ───────────────────────────────────
    _draw_panel(ax_bot, t_obs, lats_clean, all_lats,
                ylim=(LAT_LO48, LAT_HI48),
                title="Zoomed to contiguous US bounds (24°–49.5°N) — "
                      "pole-pinned outliers clipped to axis edges",
                show_xlabel=True, show_ref_lines=True, FG=FG, BG=BG)

    # ── Legend on bottom panel ────────────────────────────────────────
    clean_label, clean_color, clean_lw, _, clean_alpha, _ = CONDITIONS[-1]
    leg_handles = [
        mlines.Line2D([], [], color=clean_color, lw=clean_lw,
                      alpha=clean_alpha, label="Clean trajectory"),
    ] + [
        mlines.Line2D([], [], color=c, marker="o", markersize=5,
                      linestyle="none", alpha=alpha * 0.9, label=label)
        for label, c, _, _, alpha, _ in reversed(CONDITIONS[:-1])
    ]
    leg = ax_bot.legend(handles=leg_handles, loc="lower right", fontsize=9,
                  framealpha=1.0, facecolor="white", edgecolor="#cccccc")
    leg.set_zorder(20)

    fig.suptitle(
        "Effect of IEEE-754 Bit Corruption on a Real ADS-B Latitude Track",
        fontsize=12, fontweight="bold", color=FG, y=1.01)

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=BG)
    print(f"\n  Figure saved: {output}")
    plt.show()
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Flight trajectory corruption visualisation")
    parser.add_argument("--data_root",  type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out",        type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--flight_idx", type=int,  default=FLIGHT_IDX,
                        help="0-based index of flight file to use (default 2)")
    parser.add_argument("--seed",       type=int,  default=SEED)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    print("\n" + "=" * 60)
    print("  Flight Trajectory Corruption Visualisation")
    print("=" * 60)
    print(f"\n  Data root  : {args.data_root.resolve()}")
    print(f"  Output     : {args.out.resolve()}")
    print(f"  Flight idx : {args.flight_idx}")
    print(f"  BER levels : {[f'{b:.0%}' for b in BER_LEVELS]}")
    print(f"  Seed       : {args.seed}\n")

    lats_clean = load_flight(args.data_root, args.flight_idx, rng)

    bits_clean = lat_to_bits(lats_clean)

    # Build all_lats in CONDITIONS draw order (highest BER first, clean last)
    ber_reversed = list(reversed(BER_LEVELS))   # [0.40, 0.30, 0.20, 0.10]
    all_lats = [
        decode_corrupted(corrupt_bits(bits_clean, ber, rng))
        for ber in ber_reversed
    ] + [lats_clean]

    plot_figure(lats_clean, all_lats, args.out)

    print("=" * 60)
    print("  Done.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()