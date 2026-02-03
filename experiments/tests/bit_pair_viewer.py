#!/usr/bin/env python3
"""
experiments/tests/bit_pair_viewer.py
----------------------------------------------------------------------
Bit Pair Viewer (NO tkinter)

UPDATED (2026-02-03):
- Clean targets can be .csv.gz/.csv containing MANY columns (typical AFIT clean CSV).
- Auto-detects delimiter + header and selects a numeric column automatically.
- You can override selection with:
    --csv_col <index>
    --csv_col_name <name>
- Adds --csv_preview to print a small sniff report and exit (debug).

Clean CSV interpretation:
- Selected column is parsed to float32 (with robust cleaning), then viewed as uint32.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import re
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -------------------------------
# CLI
# -------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Bit-pair viewer (no tkinter)")

    ap.add_argument("--noise_dir", required=True, help="Directory with noisy .npz")
    ap.add_argument("--clean_dir", required=True, help="Directory with clean targets (.csv.gz/.csv or .npz)")

    ap.add_argument("--window", type=int, default=256, help="Window length (time steps)")
    ap.add_argument("--step", type=int, default=16, help="Step size (for strip and pair_mode shifting)")
    ap.add_argument("--pair_mode", type=str, default="same", choices=["same", "next", "center"])

    # Web mode
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8008)

    # File listing
    ap.add_argument("--list_files", action="store_true")

    # Headless mode
    ap.add_argument("--noisy_file", default=None, help="Noisy filename (basename)")
    ap.add_argument("--clean_file", default=None, help="Clean filename override (basename)")
    ap.add_argument("--start", type=int, default=0)

    # Headless outputs
    ap.add_argument("--out_png", default=None, help="Write a single PNG")
    ap.add_argument("--make_strip", action="store_true")
    ap.add_argument("--strip_frames", type=int, default=40)
    ap.add_argument("--strip_out_dir", default="/tmp/pair_strip")
    ap.add_argument("--strip_prefix", default="frame")

    ap.add_argument("--max_T", type=int, default=4096)

    # CSV selection
    ap.add_argument("--csv_col", type=int, default=None, help="Force CSV column index (0-based)")
    ap.add_argument("--csv_col_name", type=str, default=None, help="Force CSV column name (header required)")
    ap.add_argument("--csv_preview", action="store_true", help="Print CSV sniff + candidate columns then exit")

    return ap.parse_args()


# -------------------------------
# Noisy NPZ loading + uint32 conversion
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

    if a.ndim == 2 and a.shape[1] == 32:
        return _bits_to_u32(a)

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


def _sniff_csv(path: str, n_lines: int = 50) -> Tuple[str, List[str]]:
    """
    Returns: (dialect_name, sample_lines)
    dialect_name is one of: 'comma', 'tab', 'space', 'unknown'
    """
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
    # crude delimiter sniff
    if "," in joined:
        return "comma", lines
    if "\t" in joined:
        return "tab", lines
    # space-separated numeric columns
    if re.search(r"\s+", joined):
        return "space", lines
    return "unknown", lines


def _parse_float_token(tok: str) -> Optional[float]:
    """
    Robust parse:
    - strips whitespace
    - extracts first numeric substring if needed
    """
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
    """
    Returns (header_or_None, rows_as_tokens)
    """
    rows: List[List[str]] = []
    header: Optional[List[str]] = None

    with _open_text(path) as f:
        if dialect_name == "comma":
            r = csv.reader(f)
            for row in r:
                if not row:
                    continue
                rows.append([c.strip() for c in row])
        elif dialect_name == "tab":
            r = csv.reader(f, delimiter="\t")
            for row in r:
                if not row:
                    continue
                rows.append([c.strip() for c in row])
        else:
            # space/unknown: split on whitespace
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(re.split(r"\s+", line))

    if not rows:
        return None, []

    # header detection: if first row has any non-numeric tokens, treat as header
    first = rows[0]
    numeric_count = sum(1 for t in first if _parse_float_token(t) is not None)
    if numeric_count < max(1, len(first) // 2):
        header = first
        rows = rows[1:]

    return header, rows


def _choose_best_numeric_column(rows: List[List[str]], max_check: int = 500) -> int:
    """
    Pick the column with the highest parse success rate.
    """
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

    # choose highest success rate, tie-break by later columns (often time/id first)
    best_j = 0
    best_rate = -1.0
    for j in range(ncols):
        if counts[j] == 0:
            continue
        rate = scores[j] / counts[j]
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
) -> Tuple[np.ndarray, int, Optional[str], Optional[List[str]]]:
    """
    Returns:
      (float32_array, used_col_index, used_col_name_or_None, header_or_None)
    """
    dialect_name, sample_lines = _sniff_csv(path)
    header, rows = _read_rows(path, dialect_name)

    if not rows:
        raise ValueError(f"No data rows found in CSV: {path}")

    # Determine column index
    used_col = None
    used_name = None

    if force_col_name is not None:
        if header is None:
            raise ValueError("--csv_col_name provided but CSV header not detected")
        # normalize header tokens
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

    # Parse the selected column
    vals: List[float] = []
    for r in rows:
        if used_col >= len(r):
            continue
        v = _parse_float_token(r[used_col])
        if v is None:
            continue
        vals.append(v)

    if not vals:
        # Provide a helpful hint with first few row tokens
        preview = "\n".join([str(rows[i][: min(8, len(rows[i]))]) for i in range(min(5, len(rows)))])
        raise ValueError(
            f"No numeric rows parsed from CSV column {used_col}.\n"
            f"  path: {path}\n"
            f"  header: {header}\n"
            f"  first rows: \n{preview}\n"
        )

    return np.asarray(vals, dtype=np.float32), used_col, used_name, header


def load_u32_from_clean_path(
    path: str,
    *,
    csv_col: Optional[int],
    csv_col_name: Optional[str],
    csv_preview: bool,
) -> np.ndarray:
    if path.endswith(".npz"):
        return load_u32_from_npz(path)

    if path.endswith(".csv") or path.endswith(".csv.gz"):
        f32, used_col, used_name, header = load_float32_from_csv_like(
            path,
            force_col=csv_col,
            force_col_name=csv_col_name,
        )
        if csv_preview:
            print("[CSV_PREVIEW]")
            print(f"  path: {path}")
            print(f"  header: {header}")
            print(f"  used_col: {used_col}")
            print(f"  used_name: {used_name}")
            print(f"  parsed_rows: {len(f32)}")
            print(f"  first5: {f32[:5]}")
        return f32.view(np.uint32)

    raise TypeError(f"Unsupported clean file type: {path}")


# -------------------------------
# Pairing resolution
# -------------------------------

def _strip_noise_suffixes(noisy_name: str) -> str:
    stem = os.path.splitext(noisy_name)[0]
    stem = re.sub(r"_BER\d{1,3}$", "", stem)
    for tag in ("_burst", "_mixed", "_uniform", "_gauss", "_flip", "_noise"):
        if stem.endswith(tag):
            stem = stem[: -len(tag)]
    return stem


def _resolve_clean_path_heuristic(noisy_path: str, clean_dir: str) -> str:
    noisy_name = os.path.basename(noisy_path)
    base = _strip_noise_suffixes(noisy_name)

    candidates = [
        f"{base}.csv.gz",
        f"{base}.csv",
        f"{base}.npz",
    ]
    for c in candidates:
        p = os.path.join(clean_dir, c)
        if os.path.exists(p):
            return p

    raise FileNotFoundError(
        "Could not resolve clean pair for noisy file.\n"
        f"  noisy: {noisy_name}\n"
        f"  tried base: {base}\n"
        f"  clean_dir: {clean_dir}\n"
        f"  expected like: {base}.csv.gz"
    )


def resolve_clean_path(noisy_path: str, clean_dir: str, clean_file_override: Optional[str]) -> str:
    if clean_file_override:
        p = os.path.join(clean_dir, os.path.basename(clean_file_override))
        if not os.path.exists(p):
            raise FileNotFoundError(f"--clean_file not found: {p}")
        return p
    return _resolve_clean_path_heuristic(noisy_path, clean_dir)


# -------------------------------
# Alignment + bit-matrix
# -------------------------------

def align_clean_u32(clean_u32: np.ndarray, noisy_len: int, pair_mode: str, step: int) -> np.ndarray:
    c = clean_u32.copy()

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


def u32_to_bit_image(u32: np.ndarray) -> np.ndarray:
    x = u32.astype(np.uint32)
    rows = [((x >> bit) & 1).astype(np.uint8) for bit in range(31, -1, -1)]
    return np.stack(rows, axis=0)


# -------------------------------
# Plotting
# -------------------------------

def render_frame_png(
    noisy_bits: np.ndarray,
    clean_bits: np.ndarray,
    *,
    noisy_name: str,
    clean_name: str,
    pair_mode: str,
    start: int,
    window: int,
) -> bytes:
    T = noisy_bits.shape[1]
    start = max(0, min(int(start), max(0, T - 1)))
    end = min(T, start + int(window))

    fig = plt.figure(figsize=(16, 9), dpi=140)
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    ax1.imshow(noisy_bits, aspect="auto", interpolation="nearest", origin="upper")
    ax2.imshow(clean_bits, aspect="auto", interpolation="nearest", origin="upper")

    for ax, title in ((ax1, f"Noisy: {noisy_name}"), (ax2, f"Clean: {clean_name}")):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("bit (31..0)")
        ax.set_xlabel("time index")
        ax.set_yticks([0, 7, 15, 23, 31])
        ax.set_yticklabels(["31", "24", "16", "8", "0"])
        ax.axvspan(start, end, alpha=0.18)

    fig.suptitle(f"pair_mode={pair_mode} | window=[{start}:{end}) | T={T}", x=0.01, ha="left", fontsize=12)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# -------------------------------
# Cache
# -------------------------------

@dataclass
class CachedBits:
    noisy_file: str
    clean_file: str
    noisy_bits: np.ndarray
    clean_bits: np.ndarray

_CACHE: Dict[str, CachedBits] = {}


def load_bits_pair(
    noise_dir: str,
    clean_dir: str,
    noisy_file: str,
    clean_file_override: Optional[str],
    pair_mode: str,
    step: int,
    max_T: int,
    csv_col: Optional[int],
    csv_col_name: Optional[str],
    csv_preview: bool,
) -> CachedBits:
    key = f"{noisy_file}::{clean_file_override or ''}::{pair_mode}::{step}::{max_T}::{csv_col}::{csv_col_name}::{int(csv_preview)}"
    if key in _CACHE:
        return _CACHE[key]

    noisy_path = os.path.join(noise_dir, noisy_file)
    clean_path = resolve_clean_path(noisy_path, clean_dir, clean_file_override)

    noisy_u32 = load_u32_from_npz(noisy_path)
    if max_T and noisy_u32.shape[0] > int(max_T):
        noisy_u32 = noisy_u32[: int(max_T)]

    clean_u32 = load_u32_from_clean_path(
        clean_path,
        csv_col=csv_col,
        csv_col_name=csv_col_name,
        csv_preview=csv_preview,
    )
    clean_u32 = align_clean_u32(clean_u32, noisy_u32.shape[0], pair_mode, int(step))

    cb = CachedBits(
        noisy_file=noisy_file,
        clean_file=os.path.basename(clean_path),
        noisy_bits=u32_to_bit_image(noisy_u32),
        clean_bits=u32_to_bit_image(clean_u32),
    )
    _CACHE[key] = cb
    return cb


# -------------------------------
# Web mode
# -------------------------------

def run_web_server(args: argparse.Namespace) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

    noise_dir = os.path.abspath(args.noise_dir)
    clean_dir = os.path.abspath(args.clean_dir)

    noisy_files = sorted(fn for fn in os.listdir(noise_dir) if fn.endswith(".npz"))
    clean_files = sorted(fn for fn in os.listdir(clean_dir) if fn.endswith(".csv.gz") or fn.endswith(".csv") or fn.endswith(".npz"))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            try:
                u = urlparse(self.path)
                path = u.path
                qs = parse_qs(u.query)

                if path == "/api/files":
                    body = json.dumps({"noisy": noisy_files, "clean": clean_files}).encode("utf-8")
                    return self._send(200, body, "application/json")

                if path == "/frame.png":
                    noisy_file = qs.get("file", [None])[0]
                    clean_file = qs.get("clean", [None])[0]
                    if not noisy_file:
                        return self._send(400, b"missing file", "text/plain")

                    start = int(qs.get("start", [0])[0])
                    window = int(qs.get("window", [args.window])[0])
                    step = int(qs.get("step", [args.step])[0])
                    pair_mode = str(qs.get("pair_mode", [args.pair_mode])[0])

                    cb = load_bits_pair(
                        noise_dir, clean_dir, noisy_file, clean_file,
                        pair_mode, step, args.max_T,
                        args.csv_col, args.csv_col_name, False
                    )
                    png = render_frame_png(
                        cb.noisy_bits, cb.clean_bits,
                        noisy_name=cb.noisy_file,
                        clean_name=cb.clean_file,
                        pair_mode=pair_mode,
                        start=start,
                        window=window,
                    )
                    return self._send(200, png, "image/png")

                if path == "/":
                    return self._send(200, _INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")

                return self._send(404, b"not found", "text/plain")

            except Exception as e:
                body = (f"error: {e}\n\n{traceback.format_exc()}").encode("utf-8")
                return self._send(500, body, "text/plain")

        def log_message(self, fmt: str, *a) -> None:
            return

    httpd = HTTPServer((args.host, int(args.port)), Handler)
    print(f"[WEB] Serving on http://{args.host}:{args.port}")
    httpd.serve_forever()


_INDEX_HTML = r"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Bit Pair Viewer</title>
  <style>
    body { font-family: sans-serif; margin: 18px; }
    .row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    label { font-size: 14px; }
    select, input { font-size: 14px; padding: 4px; }
    img { margin-top: 14px; max-width: 100%; border: 1px solid #ddd; }
    .hint { color: #555; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>Bit Pair Viewer</h2>

  <div class="row">
    <label>Noisy file:
      <select id="fileSel"></select>
    </label>

    <label>Clean override (optional):
      <select id="cleanSel">
        <option value="">(auto-pair)</option>
      </select>
    </label>

    <label>pair_mode:
      <select id="pairMode">
        <option value="same">same</option>
        <option value="next">next</option>
        <option value="center">center</option>
      </select>
    </label>

    <label>window:
      <input id="window" type="number" value="256" min="1" step="1" />
    </label>

    <label>step:
      <input id="step" type="number" value="16" min="1" step="1" />
    </label>

    <label>start:
      <input id="start" type="number" value="0" min="0" step="1" />
    </label>

    <button id="btn">Refresh</button>
  </div>

  <div class="hint">Use <b>Left/Right</b> arrows to move start by "step".</div>

  <img id="frame" alt="frame will appear here" />

<script>
async function loadFiles() {
  const r = await fetch('/api/files');
  const obj = await r.json();
  const files = obj.noisy || [];
  const clean = obj.clean || [];

  const sel = document.getElementById('fileSel');
  sel.innerHTML = '';
  for (const f of files) {
    const opt = document.createElement('option');
    opt.value = f;
    opt.textContent = f;
    sel.appendChild(opt);
  }

  const csel = document.getElementById('cleanSel');
  for (const c of clean) {
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = c;
    csel.appendChild(opt);
  }

  if (files.length > 0) sel.value = files[0];
}

function refresh() {
  const f = document.getElementById('fileSel').value;
  const c = document.getElementById('cleanSel').value;
  const pm = document.getElementById('pairMode').value;
  const w = document.getElementById('window').value;
  const s = document.getElementById('step').value;
  const st = document.getElementById('start').value;

  let url = `/frame.png?file=${encodeURIComponent(f)}&pair_mode=${encodeURIComponent(pm)}&window=${w}&step=${s}&start=${st}&_=${Date.now()}`;
  if (c) url += `&clean=${encodeURIComponent(c)}`;
  document.getElementById('frame').src = url;
}

document.getElementById('btn').addEventListener('click', refresh);
document.getElementById('fileSel').addEventListener('change', () => {
  document.getElementById('start').value = 0;
  refresh();
});
document.getElementById('cleanSel').addEventListener('change', refresh);
document.getElementById('pairMode').addEventListener('change', refresh);

document.addEventListener('keydown', (e) => {
  if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
  const step = parseInt(document.getElementById('step').value || '1', 10);
  const startEl = document.getElementById('start');
  let start = parseInt(startEl.value || '0', 10);
  if (e.key === 'ArrowLeft') start = Math.max(0, start - step);
  if (e.key === 'ArrowRight') start = start + step;
  startEl.value = String(start);
  refresh();
});

loadFiles().then(refresh);
</script>
</body>
</html>
"""


# -------------------------------
# Utilities
# -------------------------------

def list_noisy_files(noise_dir: str) -> None:
    files = sorted(fn for fn in os.listdir(noise_dir) if fn.endswith(".npz"))
    try:
        for fn in files:
            print(fn)
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        sys.exit(0)


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


# -------------------------------
# Main
# -------------------------------

def main() -> None:
    args = parse_args()

    noise_dir = os.path.abspath(args.noise_dir)
    clean_dir = os.path.abspath(args.clean_dir)

    if args.list_files:
        list_noisy_files(noise_dir)
        return

    # CSV preview mode (sniff only) if user provides a noisy file
    if args.csv_preview:
        if not args.noisy_file:
            raise SystemExit("--csv_preview requires --noisy_file (so we can find the paired clean file)")
        noisy_path = os.path.join(noise_dir, os.path.basename(args.noisy_file))
        clean_path = resolve_clean_path(noisy_path, clean_dir, args.clean_file)
        _ = load_u32_from_clean_path(clean_path, csv_col=args.csv_col, csv_col_name=args.csv_col_name, csv_preview=True)
        return

    headless_requested = bool(args.noisy_file) or bool(args.make_strip) or (args.out_png is not None)

    if headless_requested:
        if not args.noisy_file:
            raise SystemExit("ERROR: headless mode requires --noisy_file")

        noisy_file = os.path.basename(args.noisy_file)
        cb = load_bits_pair(
            noise_dir, clean_dir, noisy_file, args.clean_file,
            args.pair_mode, int(args.step), int(args.max_T),
            args.csv_col, args.csv_col_name, False
        )

        T = cb.noisy_bits.shape[1]
        window = int(args.window)
        start0 = int(args.start)
        step = int(args.step)
        max_start = max(0, T - window)

        if args.make_strip:
            out_dir = os.path.abspath(args.strip_out_dir)
            ensure_dir(out_dir)
            n_frames = int(args.strip_frames)

            for i in range(n_frames):
                start = min(max_start, max(0, start0 + i * step))
                png = render_frame_png(
                    cb.noisy_bits, cb.clean_bits,
                    noisy_name=cb.noisy_file,
                    clean_name=cb.clean_file,
                    pair_mode=args.pair_mode,
                    start=start,
                    window=window,
                )
                out_path = os.path.join(out_dir, f"{args.strip_prefix}_{i:04d}_start{start}.png")
                with open(out_path, "wb") as f:
                    f.write(png)
                if (i + 1) % 10 == 0 or i == n_frames - 1:
                    print(f"[OK] wrote {i+1}/{n_frames}: {out_path}")

            print(f"[DONE] strip saved under: {out_dir}")
            return

        out_png = args.out_png or "/tmp/pair_frame.png"
        start = min(max_start, max(0, start0))
        png = render_frame_png(
            cb.noisy_bits, cb.clean_bits,
            noisy_name=cb.noisy_file,
            clean_name=cb.clean_file,
            pair_mode=args.pair_mode,
            start=start,
            window=window,
        )
        ensure_dir(os.path.dirname(os.path.abspath(out_png)) or ".")
        with open(out_png, "wb") as f:
            f.write(png)
        print(f"[OK] wrote: {os.path.abspath(out_png)}")
        return

    run_web_server(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[FATAL] {e}")
        print(traceback.format_exc())
        raise
