# thesis_visuals/lat_histogram.py
"""
Latitude Distribution -- Thesis Figures
========================================
Reads latitude from gzip-compressed CSVs in data/Clean/ and produces two
separate figures:

  lat_histogram.png   -- frequency histogram with mean/sigma annotations
  lat_histogram_globe.png -- vertical globe density strip with land polygons

Usage (from ANT_Center_Git root):
    python thesis_visuals/lat_histogram.py
    python thesis_visuals/lat_histogram.py --data_root data --out thesis_visuals/lat_histogram.png
    python thesis_visuals/lat_histogram.py --out_globe thesis_visuals/lat_globe.png
    python thesis_visuals/lat_histogram.py --peek          # show column names and exit
    python thesis_visuals/lat_histogram.py --json          # also write lat_histogram.json
    python thesis_visuals/lat_histogram.py --no-globe      # skip the globe figure
"""

import argparse
import gzip
import json
from pathlib import Path

import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.patches import Patch, FancyArrowPatch, Ellipse
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D


# -- Defaults -----------------------------------------------------------------
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUTPUT    = Path("thesis_visuals/lat_histogram.png")
LAT_MIN, LAT_MAX  = -90.0, 90.0
BIN_SIZE          = 5   # degrees
# -----------------------------------------------------------------------------


def detect_lat_column(clean_dir: Path) -> str:
    """Open the first gz file and return the name of the latitude column."""
    gz_files = sorted(clean_dir.glob("*.gz"))
    if not gz_files:
        raise FileNotFoundError(f"No .gz files found in {clean_dir}")
    with gzip.open(gz_files[0], "rt") as f:
        header = f.readline().strip()
    cols = [c.strip() for c in header.split(",")]
    print(f"  Columns in {gz_files[0].name}:")
    print(f"    {cols}\n")
    lat_cols = [c for c in cols if "lat" in c.lower()]
    if not lat_cols:
        raise ValueError(f"No latitude column found. Columns: {cols}")
    print(f"  Using column: '{lat_cols[0]}'")
    return lat_cols[0]


def collect_clean_latitudes(data_root: Path) -> np.ndarray:
    clean_dir = data_root / "Clean"

    if not clean_dir.is_dir():
        print(f"  [ERROR] Directory not found: {clean_dir}")
        return np.array([], dtype=np.float32)

    gz_files = sorted(clean_dir.glob("*.gz"))
    print(f"  Source dir : {clean_dir}")
    print(f"  Files found: {len(gz_files)}\n")

    lat_col  = detect_lat_column(clean_dir)
    all_lats = []
    skipped  = 0

    for fpath in gz_files:
        try:
            with gzip.open(fpath, "rt") as f:
                df = pd.read_csv(f, usecols=[lat_col])
            vals = pd.to_numeric(df[lat_col], errors="coerce").dropna().values
            mask = (vals >= LAT_MIN) & (vals <= LAT_MAX)
            all_lats.append(vals[mask].astype(np.float32))
        except Exception as e:
            print(f"    [WARN] {fpath.name}: {e}")
            skipped += 1

    print(f"  Loaded : {len(gz_files) - skipped}/{len(gz_files)} files"
          f"  ({skipped} skipped)")

    return (np.concatenate(all_lats) if all_lats
            else np.array([], dtype=np.float32))


# ---------------------------------------------------------------------------
# Globe panel helpers
# ---------------------------------------------------------------------------

# Natural Earth 110m land polygons (GeoJSON, ~100 KB)
_NE_LAND_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_110m_land.geojson"
)
# jsdelivr mirror (no raw.github needed — jsdelivr is on the CSP allowlist)
_NE_LAND_URL_CDN = (
    "https://cdn.jsdelivr.net/npm/world-atlas@2/land-110m.json"
)


def _fetch_land_geojson() -> list | None:
    """
    Return a list of polygon ring arrays  [ np.ndarray(N,2), ... ]
    where each array is in (lon, lat) degree coordinates.

    Tries the jsdelivr world-atlas TopoJSON first (smaller, faster), then
    falls back to the Natural Earth GeoJSON mirror.  Returns None on failure
    so the caller can degrade gracefully.
    """
    # -- attempt 1: world-atlas TopoJSON (topojson decode is manual but simple)
    try:
        import json as _json
        with urllib.request.urlopen(_NE_LAND_URL_CDN, timeout=8) as resp:
            topo = _json.loads(resp.read())

        # TopoJSON arc decode
        arcs_raw = topo["arcs"]          # list of arc coordinate arrays
        scale    = topo["transform"]["scale"]
        translate = topo["transform"]["translate"]

        def decode_arc(arc):
            pts = []
            x, y = 0, 0
            for dx, dy in arc:
                x += dx; y += dy
                pts.append((x * scale[0] + translate[0],
                             y * scale[1] + translate[1]))
            return np.array(pts, dtype=np.float32)

        decoded = [decode_arc(a) for a in arcs_raw]

        def resolve_arcs(arc_indices):
            """Concatenate arcs (negative index = reversed) into one ring."""
            parts = []
            for idx in arc_indices:
                if idx >= 0:
                    parts.append(decoded[idx])
                else:
                    parts.append(decoded[~idx][::-1])
            return np.concatenate(parts)

        rings = []
        geom = topo["objects"]["land"]
        for feature in geom["geometries"]:
            if feature["type"] == "Polygon":
                for arc_seq in feature["arcs"]:
                    rings.append(resolve_arcs(arc_seq))
            elif feature["type"] == "MultiPolygon":
                for poly in feature["arcs"]:
                    for arc_seq in poly:
                        rings.append(resolve_arcs(arc_seq))
        print(f"  Land polygons: {len(rings)} rings loaded (world-atlas CDN)")
        return rings

    except Exception as e:
        print(f"  [WARN] world-atlas CDN failed ({e}), trying GeoJSON fallback...")

    # -- attempt 2: Natural Earth GeoJSON
    try:
        import json as _json
        with urllib.request.urlopen(_NE_LAND_URL, timeout=12) as resp:
            gj = _json.loads(resp.read())

        rings = []
        for feat in gj["features"]:
            geom = feat["geometry"]
            polys = ([geom["coordinates"]]
                     if geom["type"] == "Polygon"
                     else geom["coordinates"])
            for poly in polys:
                rings.append(np.array(poly[0], dtype=np.float32))
        print(f"  Land polygons: {len(rings)} rings loaded (GeoJSON fallback)")
        return rings

    except Exception as e:
        print(f"  [WARN] Land polygon fetch failed: {e}. Globe will show ocean only.")
        return None


def _ring_to_axes(ring: np.ndarray) -> np.ndarray:
    """
    Project a geographic ring (lon, lat) → axes coords (x, lat).

    Projection: equal-area vertical strip.
      x_axes  = (lon / 180) * chord(lat)
      y_axes  = lat
    where chord(lat) = sqrt(1 - (lat/90)^2) is the half-width of the
    globe ellipse at that latitude (semi-axes a=1, b=90 in data coords).

    This stretches the continents horizontally to stay inside the ellipse,
    giving a recognisable silhouette that correctly aligns with the density
    bars which use the same chord formula.
    """
    lon = ring[:, 0]
    lat = ring[:, 1]
    frac  = np.clip(lat / 90.0, -1, 1)
    chord = np.sqrt(np.maximum(0.0, 1.0 - frac**2))
    x     = (lon / 180.0) * chord
    return np.column_stack([x, lat])


def _make_path_from_ring(projected: np.ndarray) -> MplPath:
    """Build a closed matplotlib Path from a projected ring array."""
    verts = np.vstack([projected, projected[:1]])   # close the ring
    codes = (
        [MplPath.MOVETO]
        + [MplPath.LINETO] * (len(projected) - 1)
        + [MplPath.CLOSEPOLY]
    )
    return MplPath(verts, codes)


def draw_globe_panel(ax, bin_edges: np.ndarray, counts: np.ndarray,
                     mean_lat: float, std_lat: float):
    """
    Draw a circular globe with land polygons and a latitude density strip.

    Axes coordinate system:
      x  in [-1, 1]   (normalised half-width)
      y  in [-1, 1]   (normalised half-height; lat mapped as y = lat/90)

    set_aspect('equal') + a square figure produce a true circle.
    All lat values are converted to y = lat/90 before drawing.

    Parameters
    ----------
    ax         : matplotlib Axes
    bin_edges  : left edges of each 5-deg bin, shape (N,)
    counts     : sample count per bin, shape (N,)
    mean_lat   : mean latitude (degrees)
    std_lat    : standard deviation (degrees)
    """
    BG       = "#ffffff"
    OCEAN    = "#dbeafe"
    LAND     = "#c8d5b9"
    LAND_EDG = "#8fad7a"
    STRIP    = "#d97706"
    GRID_C   = "#93c5fd"
    MEAN_COL = "#dc2626"
    SIGMA_C  = "#fbbf24"

    def lat2y(lat):
        """Latitude in degrees → normalised y in [-1, 1]."""
        return np.asarray(lat) / 90.0

    ax.set_facecolor(BG)
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-1.22, 1.22)
    ax.set_aspect("equal")          # true circle
    ax.axis("off")

    # ---- ocean fill (unit circle) ------------------------------------------
    circle_bg = plt.Circle((0, 0), 1.0,
                            facecolor=OCEAN, edgecolor=GRID_C,
                            linewidth=0.8, zorder=1)
    ax.add_patch(circle_bg)

    # ---- clip path (unit circle) -------------------------------------------
    theta     = np.linspace(0, 2 * np.pi, 360)
    circ_verts = np.column_stack([np.cos(theta), np.sin(theta)])
    circ_codes = (
        [MplPath.MOVETO]
        + [MplPath.LINETO] * 358
        + [MplPath.CLOSEPOLY]
    )
    clip_mplpath = MplPath(circ_verts, circ_codes)
    clip_patch   = PathPatch(clip_mplpath, transform=ax.transData,
                             facecolor="none", edgecolor="none", zorder=0)
    ax.add_patch(clip_patch)

    # ---- land polygons -----------------------------------------------------
    # _ring_to_axes returns (x, lat); we rescale lat→y here.
    land_rings = _fetch_land_geojson()
    if land_rings:
        for ring in land_rings:
            try:
                proj = _ring_to_axes(ring)           # shape (N, 2): col0=x, col1=lat
                proj[:, 1] = lat2y(proj[:, 1])       # rescale lat → y
                path = _make_path_from_ring(proj)
                pp   = PathPatch(path, facecolor=LAND, edgecolor=LAND_EDG,
                                 linewidth=0.3, zorder=2,
                                 transform=ax.transData)
                pp.set_clip_path(clip_patch)
                ax.add_patch(pp)
            except Exception:
                continue

    # ---- sigma band --------------------------------------------------------
    y_lo = float(lat2y(mean_lat - std_lat))
    y_hi = float(lat2y(mean_lat + std_lat))
    sigma_rect = mpatches.Rectangle(
        (-1, y_lo), 2, y_hi - y_lo,
        facecolor=SIGMA_C, alpha=0.22, zorder=3)
    sigma_rect.set_clip_path(clip_patch)
    ax.add_patch(sigma_rect)

    # ---- latitude grid lines (parallels) -----------------------------------
    for lat in range(-60, 90, 30):
        y     = float(lat2y(lat))
        chord = np.sqrt(max(0.0, 1.0 - y**2))
        ax.plot([-chord, chord], [y, y],
                color=GRID_C, linewidth=0.5, zorder=4, alpha=0.7)

    # ---- density strips ----------------------------------------------------
    max_count = counts.max() if counts.max() > 0 else 1
    norm      = counts / max_count

    for i, lat_lo in enumerate(bin_edges):
        lat_mid = lat_lo + BIN_SIZE / 2.0
        y_mid   = float(lat2y(lat_mid))
        y_lo_b  = float(lat2y(lat_lo))
        y_hi_b  = float(lat2y(lat_lo + BIN_SIZE))
        chord   = np.sqrt(max(0.0, 1.0 - y_mid**2))
        hw      = norm[i] * chord
        alpha   = 0.25 + norm[i] * 0.70
        bin_h   = (y_hi_b - y_lo_b) * 0.92   # small gap between bands
        rect = mpatches.Rectangle(
            (-hw, y_lo_b), 2 * hw, bin_h,
            facecolor=STRIP, alpha=alpha, zorder=5)
        rect.set_clip_path(clip_patch)
        ax.add_patch(rect)

    # ---- mean line ---------------------------------------------------------
    y_mean     = float(lat2y(mean_lat))
    chord_mean = np.sqrt(max(0.0, 1.0 - y_mean**2))
    ax.plot([-chord_mean, chord_mean], [y_mean, y_mean],
            color=MEAN_COL, linewidth=1.5, linestyle="--", zorder=7)

    # ---- circle outline on top ---------------------------------------------
    circle_out = plt.Circle((0, 0), 1.0,
                             facecolor="none", edgecolor="#60a5fa",
                             linewidth=1.2, zorder=8)
    ax.add_patch(circle_out)

    # ---- latitude tick labels (right edge) ---------------------------------
    for lat in range(-60, 90, 30):
        y     = float(lat2y(lat))
        chord = np.sqrt(max(0.0, 1.0 - y**2))
        label = ("0°" if lat == 0
                 else f"{lat}°N" if lat > 0
                 else f"{-lat}°S")
        ax.text(chord + 0.05, y, label,
                va="center", ha="left", fontsize=7.5, color="#4b5563")

    ax.set_title(
        "ADS-B Clean Dataset — Latitude Density on Globe",
        fontsize=11, fontweight="bold", color="#1a1a2a", pad=10)


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------

def _compute_stats(lats: np.ndarray):
    """Return (mean, std, n, min, max, bin_edges, bins_full, counts)."""
    mean_lat = float(lats.mean())
    std_lat  = float(lats.std())
    n_obs    = len(lats)
    data_min = float(lats.min())
    data_max = float(lats.max())
    bin_edges = np.arange(LAT_MIN, LAT_MAX, BIN_SIZE)
    bins_full = np.arange(LAT_MIN, LAT_MAX + BIN_SIZE, BIN_SIZE)
    counts, _ = np.histogram(lats, bins=bins_full)
    return mean_lat, std_lat, n_obs, data_min, data_max, bin_edges, bins_full, counts


def plot_histogram(lats: np.ndarray, output: Path, export_json: bool = False):
    """Save the frequency histogram as a standalone figure."""
    mean_lat, std_lat, n_obs, data_min, data_max, bin_edges, bins_full, counts = \
        _compute_stats(lats)

    print(f"\n-- Latitude Statistics " + "-"*36)
    print(f"  N observations  : {n_obs:>12,}")
    print(f"  Mean            : {mean_lat:>+12.4f} deg")
    print(f"  Std             : {std_lat:>12.4f} deg")
    print(f"  Min / Max       : {data_min:>+.2f} / {data_max:>+.2f} deg")
    print("-"*60 + "\n")

    # -- optional JSON export ------------------------------------------------
    if export_json:
        json_path = output.with_suffix(".json")
        payload = {
            "n_obs":          n_obs,
            "mean_lat":       round(mean_lat, 6),
            "std_lat":        round(std_lat,  6),
            "min_lat":        round(data_min, 6),
            "max_lat":        round(data_max, 6),
            "bin_size_deg":   BIN_SIZE,
            "bin_left_edges": bin_edges.tolist(),
            "counts":         counts.tolist(),
        }
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"  JSON saved  : {json_path}")

    BG        = "#ffffff"
    FG        = "#1a1a2a"
    BAR_COL   = "#2563EB"
    BAR_EDGE  = "#1e40af"
    MEAN_COL  = "#dc2626"
    SIGMA_COL = "#fbbf24"

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    ax.hist(lats, bins=bins_full,
            color=BAR_COL, edgecolor=BAR_EDGE, linewidth=0.4, zorder=3)
    ax.axvspan(mean_lat - std_lat, mean_lat + std_lat,
               alpha=0.18, color=SIGMA_COL, zorder=2)
    ax.axvline(mean_lat, color=MEAN_COL, linewidth=1.6,
               linestyle="--", zorder=5)

    ax.set_xlim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Latitude (deg)", fontsize=11, color=FG, labelpad=6)
    ax.set_ylabel("Sample Count",   fontsize=11, color=FG, labelpad=6)
    ax.set_title("Clean Dataset -- Latitude Distribution",
                 fontsize=13, fontweight="bold", color=FG, pad=10)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(15))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(colors=FG, which="both", labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.6, zorder=1)
    ax.set_axisbelow(True)

    legend_elements = [
        Patch(facecolor=BAR_COL, edgecolor=BAR_EDGE,
              label="Sample count (5 deg bin)"),
        Line2D([0], [0], color=MEAN_COL, linewidth=1.6, linestyle="--",
               label=f"Mean = {mean_lat:+.3f} deg"),
        Patch(facecolor=SIGMA_COL, alpha=0.35,
              label=f"\u00b11\u03c3  ({std_lat:.3f} deg)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              fontsize=9, framealpha=0.9,
              facecolor="white", edgecolor="#cccccc")

    stats_txt = (
        f"N = {n_obs:,}\n"
        f"\u03bc = {mean_lat:+.4f} deg\n"
        f"\u03c3 = {std_lat:.4f} deg\n"
        f"Range: [{data_min:.1f}, {data_max:.1f}] deg"
    )
    ax.text(0.98, 0.97, stats_txt, transform=ax.transAxes,
            fontsize=8.5, color=FG, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                      edgecolor="#cccccc", alpha=0.9),
            linespacing=1.6)

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=BG)
    print(f"  Histogram saved : {output}")
    plt.show()
    plt.close(fig)


def plot_globe(lats: np.ndarray, output: Path):
    """Save the globe density view as a standalone figure."""
    mean_lat, std_lat, _, _, _, bin_edges, _, counts = _compute_stats(lats)

    BG = "#ffffff"

    # Square canvas — set_aspect('equal') inside draw_globe_panel produces a
    # true circle only when the figure itself is square.
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    draw_globe_panel(ax, bin_edges, counts, mean_lat, std_lat)

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=300, bbox_inches="tight", facecolor=BG)
    print(f"  Globe saved     : {output}")
    plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Latitude distribution histogram + globe density view")
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out",       type=Path, default=DEFAULT_OUTPUT,
                        help="Output path for the histogram PNG")
    parser.add_argument("--out_globe", type=Path, default=None,
                        help="Output path for the globe PNG "
                             "(default: <out stem>_globe.png)")
    parser.add_argument("--peek",      action="store_true",
                        help="Print column names from first file and exit")
    parser.add_argument("--json",      action="store_true",
                        help="Also write a JSON sidecar with bin counts and stats")
    parser.add_argument("--no-globe",  dest="globe", action="store_false",
                        help="Skip the globe figure")
    parser.set_defaults(globe=True)
    args = parser.parse_args()

    clean_dir = args.data_root / "Clean"

    if args.peek:
        detect_lat_column(clean_dir)
        return

    globe_out = args.out_globe or args.out.with_name(
        args.out.stem + "_globe" + args.out.suffix)

    print("\n" + "="*60)
    print("  Latitude Distribution -- Thesis Figures")
    print("="*60)
    print(f"\n  Data root  : {args.data_root.resolve()}")
    print(f"  Histogram  : {args.out.resolve()}")
    if args.globe:
        print(f"  Globe      : {globe_out.resolve()}")
    print(f"  JSON       : {'yes' if args.json else 'no'}")
    print(f"  Bins       : {BIN_SIZE} deg each  "
          f"({int((LAT_MAX - LAT_MIN) / BIN_SIZE)} total)\n")

    lats = collect_clean_latitudes(args.data_root)

    if lats.size == 0:
        print("[ERROR] No valid latitude values found.")
        return

    plot_histogram(lats, args.out, export_json=args.json)

    if args.globe:
        plot_globe(lats, globe_out)

    print("\n" + "="*60)
    print("  Done.")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()