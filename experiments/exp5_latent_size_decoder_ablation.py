#!/usr/bin/env python3
"""
experiments/exp5_latent_size_decoder_ablation.py
----------------------------------------------------------------------
Experiment 5: Latent compression vs Decoder capacity ablation

GRID:
  - decoders: deep_forest, mlp   (default)
  - latent sizes: small (base config), medium, large  (default: small,64,128,256)

Fixed:
  - encoder: temporal_chain_dilated_attn_depth4_attn
  - latent variant: z_denoiser_mlp
  - prior: kl
  - trainer: STANDARD (no round-robin, no hard mining)
  - loss: RMSE
  - eval: stratified multi-file, same eval_bers for all runs
  - split_salt used to stabilize splits across runs

Notes:
- "small" means: do NOT override latent dimension -> uses whatever base YAML config provides.
- medium/large explicitly set z-dim via several alias keys to avoid schema drift.
- Best-effort disables adjacency everywhere to avoid adj_in mismatch.
- Example bit plots generated from exported eval .npz artifacts:
    - noisy + clean are flipped (bit31 at top)
    - prediction (+ prob, if present) are NOT flipped
  This fixes the "pred/prob upside down" issue WITHOUT touching noisy/clean.

PATCH (2026-02-16 rev F - UPDATED FOR NEW VAE BUILDER):
- COMPATIBILITY: Updated to work with new encoder_factory.py and vae_builder.py
- NEW: encoder_factory now wraps trunk in Model for proper variable tracking
- NEW: VAE builder includes explicit build() call for weight initialization
- CRITICAL: The new VAE builder automatically handles variable registration via build()
- CRITICAL: encoder_factory wraps encoder trunk in Model internally for proper tracking
- FIX: runner_flags_set now uses RunnerInfo.flags (removes undefined detected_flags bug).
- Forces unbuffered runner: python -u + PYTHONUNBUFFERED=1.
- Exp4-like printouts: extracts and prints last epoch/val metric line each refresh
  (helps even when Keras progress bars are written with carriage returns).
- Best-effort injects a runner verbosity flag (verbose=2) if the runner exposes one.
- WATCHDOG: Detects stalled runs (no log growth for N seconds) and auto-retries.
- UNBUFFERED: All print() statements use flush=True for real-time output.
- MEMORY: Sets TensorFlow memory management env vars to prevent OOM hangs.

WHAT CHANGED:
1. No code changes needed in this experiment script!
2. The new vae_builder.py now calls vae.build() internally after assembly
3. The new encoder_factory.py wraps the trunk in a Model for proper variable tracking
4. Weight loading will now work correctly without "orphan weights" warnings
5. The VAE.predict_step() now properly returns recon_x instead of dictionary

The experiment script continues to work as-is because:
- It only provides config overrides via JSON
- The runner (exp_runner.py) handles model instantiation via build_vae()
- build_vae() now includes the critical build() and Model wrapping fixes
"""

from __future__ import annotations

import os
import sys
import re
import json
import csv
import time
import math
import shutil
import argparse
import subprocess
from dataclasses import dataclass
from datetime import datetime
from collections import deque
from typing import Dict, List, Optional, Tuple, Any

# Force unbuffered output for this script
os.environ['PYTHONUNBUFFERED'] = '1'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

# ----------------------------- paths -----------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ----------------------------- fixed model combo knobs -----------------------------
_DEFAULT_ENCODER = "temporal_chain_dilated_attn_depth4_attn"
_FIXED_LATENT = "z_denoiser_mlp"
_DEFAULT_DECODERS = ["deep_forest", "mlp"]

# ----------------------------- optional deps (bit plots) -----------------------------
BITPLOTS_AVAILABLE = True
try:
    import numpy as np  # type: ignore
except Exception:
    BITPLOTS_AVAILABLE = False
    np = None  # type: ignore

try:
    import matplotlib  # type: ignore
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore
except Exception:
    BITPLOTS_AVAILABLE = False
    plt = None  # type: ignore


# ----------------------------- helpers -----------------------------
def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _write_json(path: str, obj: dict) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _safe_rm(path: str) -> None:
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def _csv_read_rows(path: str) -> List[dict]:
    rows: List[dict] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", newline="", encoding="utf-8", errors="ignore") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(dict(row))
    return rows


def _csv_write_rows(path: str, rows: List[dict], fieldnames: List[str]) -> None:
    _ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            out = {k: row.get(k, "") for k in fieldnames}
            w.writerow(out)


def _mean_std(values: List[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(values) / float(n)
    var = sum((x - m) ** 2 for x in values) / float(n)  # ddof=0
    return m, var ** 0.5


def _is_float(x: Any) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def _is_finite_float(x: Any) -> bool:
    try:
        v = float(x)
        return math.isfinite(v)
    except Exception:
        return False


def _deep_set(d: dict, keys: List[str], value: Any) -> None:
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


def _pick_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


# ----------------------------- live tail -----------------------------
_EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


def _tail_last_lines(path: str, n: int) -> List[str]:
    if n <= 0:
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return list(deque(f, maxlen=n))
    except Exception:
        return []


def _extract_last_epochish_line(lines: List[str]) -> Optional[str]:
    """
    Exp4-like hint line: try to surface the most recent epoch/val metric line.
    This is intentionally permissive because different trainers print different formats.
    """
    for i in range(len(lines) - 1, -1, -1):
        s = lines[i].strip()
        if not s:
            continue
        if _EPOCH_RE.search(s):
            return s
        # common metric line patterns
        if ("val_" in s and "loss" in s) or ("val_" in s and "rmse" in s):
            return s
        if ("val_reconstruction_loss" in s) or ("val_total_loss" in s):
            return s
        if (" - " in s and ("loss" in s or "rmse" in s) and "val" in s):
            return s
    return None


def _clear_screen() -> None:
    try:
        os.system("clear")
    except Exception:
        pass


def _run_with_live_tail_watchdog(
    cmd: List[str],
    run_dir: str,
    cwd: Optional[str],
    refresh_s: float,
    tail_lines: int,
    clear_every_s: float,
    live_tail: bool,
    stall_timeout_s: float = 300.0,  # 5 minutes of no log growth = stall
    max_retries: int = 2,
) -> Tuple[float, int]:
    """
    Run subprocess with watchdog that detects stalls and auto-retries.
    
    Stall detection: If log file doesn't grow for stall_timeout_s seconds,
    kill the process and retry up to max_retries times.
    
    Returns (elapsed_seconds, return_code)
    """
    total_start = time.time()
    
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            print(f"\n{'='*78}", flush=True)
            print(f"[WATCHDOG] Retry attempt {attempt}/{max_retries}", flush=True)
            print(f"{'='*78}\n", flush=True)
        
        _ensure_dir(run_dir)
        log_path = os.path.join(run_dir, "runner.log")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        
        # TensorFlow memory management to prevent OOM hangs
        env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        env["TF_GPU_THREAD_MODE"] = "gpu_private"

        t0 = time.time()
        last_size = -1
        last_growth_time = time.time()

        with open(log_path, "a", encoding="utf-8", errors="replace") as log_f:
            if attempt > 1:
                log_f.write("\n" + "=" * 78 + "\n")
                log_f.write(f"[RETRY] Attempt {attempt} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log_f.write("=" * 78 + "\n")
            else:
                log_f.write("\n" + "=" * 78 + "\n")
                log_f.write(f"[LAUNCH] {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log_f.write("[CWD] " + str(cwd if cwd else os.getcwd()) + "\n")
                log_f.write("[CMD] " + " ".join(cmd) + "\n")
                log_f.write("=" * 78 + "\n")
            log_f.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                env=env,
            )

        if not live_tail:
            rc = proc.wait()
            return float(time.time() - total_start), int(rc)

        last_print = 0.0
        last_clear = time.time()
        stalled = False

        while True:
            rc = proc.poll()
            now = time.time()

            # Check log size for growth (stall detection)
            try:
                size = os.path.getsize(log_path)
            except Exception:
                size = -1

            if size >= 0 and last_size >= 0:
                if size > last_size:
                    # Log grew - reset stall timer
                    last_growth_time = now
                    last_size = size
                elif (now - last_growth_time) > stall_timeout_s and rc is None:
                    # STALL DETECTED
                    print(f"\n{'='*78}", flush=True)
                    print(f"[WATCHDOG] STALL DETECTED", flush=True)
                    print(f"[WATCHDOG] No log growth for {stall_timeout_s:.0f}s", flush=True)
                    print(f"[WATCHDOG] Last size: {last_size} bytes", flush=True)
                    print(f"[WATCHDOG] Killing stalled process (pid={proc.pid})", flush=True)
                    print(f"{'='*78}\n", flush=True)
                    
                    try:
                        proc.terminate()
                        time.sleep(2)
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                    except Exception as e:
                        print(f"[WATCHDOG] Error killing process: {e}", flush=True)
                    
                    stalled = True
                    break
            elif size >= 0:
                last_size = size
                last_growth_time = now

            # Periodic status refresh
            if refresh_s > 0 and (now - last_print) >= refresh_s:
                last_print = now

                if clear_every_s and clear_every_s > 0 and (now - last_clear) >= clear_every_s:
                    _clear_screen()
                    last_clear = now

                if size >= 0:
                    growth = f" log_bytes={size}" if last_size < 0 else f" log_bytes={size} (+{size - last_size})"
                else:
                    growth = ""
                
                idle_time = now - last_growth_time
                idle_str = f" idle={idle_time:.0f}s" if idle_time > 60 else ""

                lines = _tail_last_lines(log_path, tail_lines)
                rel_log = os.path.relpath(log_path, REPO_ROOT) if os.path.isabs(log_path) else log_path

                last_epochish = _extract_last_epochish_line(lines)
                if last_epochish:
                    print(f"\n[EPOCH] {last_epochish}", flush=True)

                print(f"\n--- live tail: {rel_log} (last {tail_lines} lines) ---", flush=True)
                for ln in lines:
                    print(ln, end="" if ln.endswith("\n") else "\n", flush=True)

                print(f"\n[STATUS] pid={proc.pid} elapsed={now - t0:.1f}s rc={'RUNNING' if rc is None else rc}{growth}{idle_str}", flush=True)

            # Process finished
            if rc is not None:
                lines = _tail_last_lines(log_path, tail_lines)
                rel_log = os.path.relpath(log_path, REPO_ROOT) if os.path.isabs(log_path) else log_path

                last_epochish = _extract_last_epochish_line(lines)
                if last_epochish:
                    print(f"\n[EPOCH] {last_epochish}", flush=True)

                print(f"\n--- final tail: {rel_log} (last {tail_lines} lines) ---", flush=True)
                for ln in lines:
                    print(ln, end="" if ln.endswith("\n") else "\n", flush=True)
                print(f"\n[EXIT] rc={rc} full log: {rel_log}", flush=True)

                if rc == 0:
                    return float(time.time() - total_start), int(rc)
                elif attempt < max_retries:
                    print(f"\n[WATCHDOG] Non-zero exit code {rc}, retrying...", flush=True)
                    time.sleep(5)
                    break  # retry
                else:
                    return float(time.time() - total_start), int(rc)

            time.sleep(0.2)
        
        # Handle stall retry
        if stalled and attempt < max_retries:
            print(f"[WATCHDOG] Retrying after stall (attempt {attempt + 1}/{max_retries})...", flush=True)
            time.sleep(5)
            continue
        elif stalled:
            print(f"[WATCHDOG] Max retries ({max_retries}) reached after stall", flush=True)
            return float(time.time() - total_start), -9999  # Special code for stall

    return float(time.time() - total_start), -9999


# ----------------------------- runner handling -----------------------------
@dataclass
class RunnerInfo:
    runner_path: str
    python_exe: str
    help_text: str
    flags: List[str]


def _detect_runner(args_runner: Optional[str]) -> str:
    if args_runner:
        rp = os.path.abspath(args_runner)
        if not os.path.exists(rp):
            raise FileNotFoundError(f"--runner not found: {rp}")
        return rp

    cand = os.path.join(REPO_ROOT, "experiments", "exp_runner.py")
    if not os.path.exists(cand):
        raise FileNotFoundError("experiments/exp_runner.py not found.")
    return cand


def _get_runner_info(runner_path: str, python_exe: str) -> RunnerInfo:
    try:
        proc = subprocess.run(
            [python_exe, runner_path, "-h"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
        help_text = proc.stdout or ""
    except Exception as e:
        help_text = f"[WARN] Could not get help for runner: {e}"

    found = re.findall(r"(?<!\w)(--[A-Za-z0-9][A-Za-z0-9_\-]*)", help_text)
    seen = set()
    uniq: List[str] = []
    for f in found:
        if f not in seen:
            seen.add(f)
            uniq.append(f)

    return RunnerInfo(runner_path=runner_path, python_exe=python_exe, help_text=help_text, flags=uniq)


def _runner_supports(ri: RunnerInfo, flag: str) -> bool:
    return flag in set(ri.flags)


def _pick_disable_adjacency_flag(ri: RunnerInfo) -> Optional[str]:
    candidates = [
        "--no_adjacency",
        "--disable_adjacency",
        "--no_adj",
        "--adjacency_off",
        "--no_graph",
    ]
    for f in candidates:
        if _runner_supports(ri, f):
            return f
    return None


def _maybe_add_verbose_flag(cmd: List[str], runner_flags: set[str]) -> List[str]:
    """
    Prefer per-epoch newline logging for tailing.
    We try several common flag names and only add one if present in exp_runner.py -h.
    """
    already = any(a.startswith("--verbose") or "verbose" in a for a in cmd)
    if already:
        return cmd

    candidates = [
        "--fit_verbose",
        "--keras_verbose",
        "--verbose",
        "--progress_verbose",
    ]
    for f in candidates:
        if f in runner_flags:
            return cmd + [f, "2"]  # verbose=2 => one line per epoch
    return cmd


def _run_subprocess(
    cmd: List[str],
    cwd: Optional[str],
    run_dir: str,
    refresh_s: float,
    tail_lines: int,
    clear_every_s: float,
    live_tail: bool,
    stall_timeout_s: float = 300.0,
    max_retries: int = 2,
) -> float:
    seconds, rc = _run_with_live_tail_watchdog(
        cmd=cmd,
        run_dir=run_dir,
        cwd=cwd,
        refresh_s=refresh_s,
        tail_lines=tail_lines,
        clear_every_s=clear_every_s,
        live_tail=live_tail,
        stall_timeout_s=stall_timeout_s,
        max_retries=max_retries,
    )
    if rc != 0:
        if rc == -9999:
            raise RuntimeError(f"Process stalled after {max_retries} retries")
        raise subprocess.CalledProcessError(returncode=rc, cmd=cmd)
    return float(seconds)


# ----------------------------- bit plots -----------------------------
def _unpack_u32_to_Tx32(u32: "np.ndarray") -> "np.ndarray":
    u = np.asarray(u32, dtype=np.uint32).reshape(-1)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)
    return bits


def _as_Tx32(arr: "np.ndarray") -> Optional["np.ndarray"]:
    if not isinstance(arr, np.ndarray):
        return None

    if arr.ndim == 3:
        if arr.shape[-1] == 32:
            return _as_Tx32(arr[0])
        if arr.shape[1] == 32 and arr.shape[2] != 32:
            return _as_Tx32(arr[0].T)
        return None

    if arr.ndim == 2:
        if arr.shape[1] == 32:
            return arr
        if arr.shape[0] == 32:
            return arr.T
        return None

    if arr.ndim == 1:
        if arr.dtype in (np.uint32, np.int32):
            return _unpack_u32_to_Tx32(arr.astype(np.uint32, copy=False))
        if arr.dtype == np.float32:
            u = arr.view(np.uint32)
            return _unpack_u32_to_Tx32(u)
        if arr.dtype == np.float64:
            u = arr.astype(np.float32).view(np.uint32)
            return _unpack_u32_to_Tx32(u)
        return None

    return None


def _save_panels_png(
    *,
    noisy_tx32: "np.ndarray",
    clean_tx32: "np.ndarray",
    pred_tx32: "np.ndarray",
    prob_tx32: Optional["np.ndarray"],
    out_png: str,
    title: str,
) -> None:
    """
    Save a single image:
      - Always: NOISY | CLEAN/TARGET | PRED
      - Optional: + PROB (if present)

    Conventions:
      - noisy/clean flipped to show bit31 at top
      - pred/prob NOT flipped
    """
    _ensure_dir(os.path.dirname(out_png))

    def _to_img(tx32: "np.ndarray", flip_bits_axis: bool) -> "np.ndarray":
        img = tx32.T  # (32,T)
        if flip_bits_axis:
            img = img[::-1, :]
        return img

    img_noisy = _to_img(noisy_tx32, flip_bits_axis=True)
    img_clean = _to_img(clean_tx32, flip_bits_axis=True)
    img_pred = _to_img(pred_tx32, flip_bits_axis=False)
    img_prob = _to_img(prob_tx32, flip_bits_axis=False) if prob_tx32 is not None else None

    ncols = 4 if img_prob is not None else 3
    fig = plt.figure(figsize=(5.2 * ncols, 4))
    gs = fig.add_gridspec(1, ncols, wspace=0.08)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    axs = [ax0, ax1, ax2]

    ax0.imshow(img_noisy, aspect="auto", interpolation="nearest")
    ax1.imshow(img_clean, aspect="auto", interpolation="nearest")
    ax2.imshow(img_pred, aspect="auto", interpolation="nearest")

    ax0.set_title("noisy")
    ax1.set_title("clean/target")
    ax2.set_title("prediction")

    if img_prob is not None:
        ax3 = fig.add_subplot(gs[0, 3])
        ax3.imshow(img_prob, aspect="auto", interpolation="nearest")
        ax3.set_title("probability")
        axs.append(ax3)

    for ax in axs:
        ax.set_xlabel("time")
        ax.set_yticks([])

    fig.suptitle(title, y=1.02, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _rank_npz_name(fn: str) -> int:
    f = fn.lower()
    if "eval_bits" in f:
        return 0
    if "eval" in f and "bit" in f:
        return 1
    if "bits" in f:
        return 2
    return 9


def _pick_npz_candidates(out_dir: str) -> List[str]:
    hits: List[str] = []
    for dp, _, fns in os.walk(out_dir):
        for fn in fns:
            if fn.endswith(".npz"):
                hits.append(os.path.join(dp, fn))
    hits = sorted(set(hits), key=lambda p: (_rank_npz_name(os.path.basename(p)), os.path.basename(p)))
    return hits


def _make_example_bit_plots(
    out_dir: str,
    *,
    max_npz: int = 2,
) -> List[str]:
    created: List[str] = []
    cand = _pick_npz_candidates(out_dir)
    if not cand:
        print(f"[BITPLOTS][INFO] No .npz files found in {out_dir}", flush=True)
        print(f"[BITPLOTS][INFO] Runner may not export eval bits; if supported, pass --eval_save_bits_npz", flush=True)
        return created

    plot_dir = os.path.join(out_dir, "tmp_bit_plots")
    _ensure_dir(plot_dir)

    used_npz = 0
    for npz_path in cand:
        if used_npz >= int(max_npz):
            break

        try:
            data = np.load(npz_path, allow_pickle=False)
        except Exception:
            continue

        keys = list(data.keys())
        if not keys:
            continue

        def _pick_key(role: str) -> Optional[str]:
            role = role.lower()
            if role == "noisy":
                prefs = ["noisy", "x_noisy", "x", "input"]
            elif role == "clean":
                prefs = ["clean", "target", "y", "x_clean", "gt", "truth"]
            elif role == "pred":
                prefs = ["pred", "y_pred", "recon", "reconstruction", "output"]
            elif role == "prob":
                prefs = ["prob", "probability", "y_prob", "pred_prob", "recon_prob", "probs", "p_pred"]
            else:
                return None

            best = None
            best_rank = 999
            for k in keys:
                kk = str(k).lower()
                for r, token in enumerate(prefs):
                    if token in kk:
                        if r < best_rank:
                            best_rank = r
                            best = k
                        break
            return best

        k_noisy = _pick_key("noisy")
        k_clean = _pick_key("clean")
        k_pred = _pick_key("pred")
        k_prob = _pick_key("prob")

        if not (k_noisy and k_clean and k_pred):
            print(f"[BITPLOTS][DEBUG] Missing required triptych keys in {os.path.basename(npz_path)}", flush=True)
            print(f"  noisy={k_noisy} clean={k_clean} pred={k_pred} prob={k_prob}", flush=True)
            continue

        try:
            a_noisy = data[k_noisy]
            a_clean = data[k_clean]
            a_pred = data[k_pred]
            a_prob = data[k_prob] if (k_prob in keys) else None
        except Exception:
            continue

        tx_noisy = _as_Tx32(a_noisy)
        tx_clean = _as_Tx32(a_clean)
        tx_pred = _as_Tx32(a_pred)
        tx_prob = _as_Tx32(a_prob) if a_prob is not None else None

        if tx_noisy is None or tx_clean is None or tx_pred is None:
            print(f"[BITPLOTS][DEBUG] Unplottable arrays in {os.path.basename(npz_path)}", flush=True)
            continue

        T = min(tx_noisy.shape[0], tx_clean.shape[0], tx_pred.shape[0])
        if tx_prob is not None:
            T = min(T, tx_prob.shape[0])

        tx_noisy = tx_noisy[:T]
        tx_clean = tx_clean[:T]
        tx_pred = tx_pred[:T]
        if tx_prob is not None:
            tx_prob = tx_prob[:T]

        base = os.path.basename(npz_path).replace(".npz", "")
        out_png = os.path.join(plot_dir, f"{base}__panels.png")
        title = (
            f"{os.path.basename(npz_path)} :: {k_noisy} | {k_clean} | {k_pred}"
            + (f" | {k_prob}" if k_prob else "")
            + f" (T={T})"
        )

        try:
            _save_panels_png(
                noisy_tx32=tx_noisy,
                clean_tx32=tx_clean,
                pred_tx32=tx_pred,
                prob_tx32=tx_prob,
                out_png=out_png,
                title=title,
            )
            created.append(out_png)
            used_npz += 1
        except Exception as e:
            print(f"[BITPLOTS][ERROR] panels save failed: {e}", flush=True)
            continue

    return created


# ----------------------------- eval artifact helpers -----------------------------
def _maybe_delete_eval_artifacts(output_dir: str) -> None:
    for fn in [
        "eval_per_file.csv",
        "eval_per_ber.csv",
        "eval_per_ber_bootstrap.csv",
        "eval_samples.csv",
        "eval_bits.npz",
        "eval_bits_bootstrap.npz",
    ]:
        _safe_rm(os.path.join(output_dir, fn))


def _eval_artifacts_match_requested(output_dir: str, requested_n_per_ber: Optional[int]) -> bool:
    per_ber = os.path.join(output_dir, "eval_per_ber.csv")
    per_file = os.path.join(output_dir, "eval_per_file.csv")
    if not (os.path.exists(per_ber) and os.path.exists(per_file)):
        return False
    if requested_n_per_ber is None:
        return True

    rows = _csv_read_rows(per_ber)
    if not rows:
        return False

    ok_any = False
    for r in rows:
        key = None
        for k in ("count", "n_eval", "files_per_ber"):
            if k in r:
                key = k
                break
        if key is None or not _is_float(r.get(key, "")):
            continue

        c = int(float(r[key]))
        ok_any = True
        if c < int(requested_n_per_ber):
            return False

    return ok_any


def _load_effective_output_dir(run_dir: str) -> str:
    eff = os.path.join(run_dir, "effective_config.json")
    if not os.path.exists(eff):
        return run_dir
    try:
        with open(eff, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        if isinstance(cfg, dict):
            if isinstance(cfg.get("output_dir"), str) and cfg["output_dir"].strip():
                return cfg["output_dir"]
            paths = cfg.get("paths", {})
            if isinstance(paths, dict) and isinstance(paths.get("output_dir"), str) and paths["output_dir"].strip():
                return paths["output_dir"]
    except Exception:
        pass
    return run_dir


def _collect_eval_rows(output_dir: str) -> List[dict]:
    path = os.path.join(output_dir, "eval_per_file.csv")
    if not os.path.exists(path):
        return []
    return _csv_read_rows(path)


# ----------------------------- override injection -----------------------------
def _inject_monitor_override(payload: dict, monitor: str) -> None:
    _deep_set(payload, ["training", "monitor"], monitor)
    _deep_set(payload, ["callbacks", "monitor"], monitor)
    _deep_set(payload, ["early_stop", "monitor"], monitor)
    _deep_set(payload, ["training", "early_stop_monitor"], monitor)


def _force_rmse_everywhere(payload: dict) -> None:
    payload["loss"] = {
        "recon_type": "rmse",
        "loss_type": "rmse",
        "name": "rmse",
        "metric": "rmse",
        "objective": "rmse",
    }
    payload["recon_type"] = "rmse"
    payload["loss_type"] = "rmse"

    payload.setdefault("evaluation", {})
    if isinstance(payload["evaluation"], dict):
        payload["evaluation"]["eval_mode"] = "rmse"
        payload["evaluation"]["metric_mode"] = "rmse"
        payload["evaluation"]["force_rmse"] = True
        payload["evaluation"]["use_stratified"] = True
        payload["evaluation"]["save_eval_bits"] = True
        payload["evaluation"]["dump_eval_bits"] = True
        payload["evaluation"]["write_eval_bits_npz"] = True
        payload["evaluation"]["save_bits_npz"] = True

    payload["eval_mode"] = "rmse"
    payload["metric_mode"] = "rmse"
    payload["force_rmse"] = True
    payload["eval_use_stratified"] = True


def _force_standard_trainer(payload: dict) -> None:
    payload.setdefault("training", {})
    tr = payload["training"]
    if not isinstance(tr, dict):
        tr = {}
        payload["training"] = tr

    tr["trainer"] = "standard"
    tr["trainer_type"] = "standard"
    tr["train_loop"] = "standard"
    tr["mode"] = "standard"

    tr["round_robin"] = {"enabled": False}
    tr.pop("round_robin_enabled", None)
    payload.pop("round_robin", None)
    payload.pop("train_curriculum", None)
    payload.pop("curriculum", None)

    payload.pop("hard_mining", None)
    tr["hard_mining"] = False
    tr["hard_mining_enabled"] = False
    tr["use_hard_mining"] = False
    tr["hm_enabled"] = False


def _force_early_stopping(payload: dict, patience: int, min_delta: float, restore_best: int) -> None:
    payload.setdefault("training", {})
    tr = payload["training"]
    if not isinstance(tr, dict):
        tr = {}
        payload["training"] = tr

    tr["early_stop"] = True
    tr["early_stop_enabled"] = True
    tr["use_early_stop"] = True

    tr["early_stop_patience"] = int(patience)
    tr["early_stop_min_delta"] = float(min_delta)
    tr["early_stop_restore_best"] = int(restore_best)

    tr["patience"] = int(patience)
    tr["min_delta"] = float(min_delta)
    tr["restore_best"] = int(restore_best)

    payload["early_stop"] = True
    payload["early_stop_patience"] = int(patience)
    payload["early_stop_min_delta"] = float(min_delta)
    payload["early_stop_restore_best"] = int(restore_best)

    payload.setdefault("callbacks", {})
    if isinstance(payload["callbacks"], dict):
        payload["callbacks"]["early_stop"] = True
        payload["callbacks"]["early_stop_patience"] = int(patience)
        payload["callbacks"]["early_stop_min_delta"] = float(min_delta)
        payload["callbacks"]["early_stop_restore_best"] = int(restore_best)


def _force_multi_file_train(payload: dict, train_files_per_ber: int, val_files_per_ber: int) -> None:
    tcap = int(train_files_per_ber)
    vcap = int(val_files_per_ber)

    payload.setdefault("training", {})
    tr = payload["training"]
    if isinstance(tr, dict):
        tr["train_files_per_ber"] = tcap
        tr["val_files_per_ber"] = vcap
        tr["train_max_files_per_ber"] = tcap
        tr["val_max_files_per_ber"] = vcap
        tr["train_n_files_per_ber"] = tcap
        tr["val_n_files_per_ber"] = vcap

    payload.setdefault("data", {})
    dat = payload["data"]
    if isinstance(dat, dict):
        dat["train_files_per_ber"] = tcap
        dat["val_files_per_ber"] = vcap
        dat["train_max_files_per_ber"] = tcap
        dat["val_max_files_per_ber"] = vcap
        dat["train_n_files_per_ber"] = tcap
        dat["val_n_files_per_ber"] = vcap


def _force_multi_file_eval(payload: dict, eval_n_per_ber: Optional[int]) -> None:
    payload["eval_use_single_file"] = False
    payload.setdefault("evaluation", {})
    if isinstance(payload["evaluation"], dict):
        payload["evaluation"]["use_single_file"] = False
        payload["evaluation"]["eval_use_single_file"] = False
        payload["evaluation"]["single_file"] = False

    payload.setdefault("data", {})
    if isinstance(payload["data"], dict):
        payload["data"]["eval_use_single_file"] = False
        payload["data"]["use_single_file"] = False

    if eval_n_per_ber is None:
        return
    n = int(eval_n_per_ber)

    payload.setdefault("evaluation", {})
    if isinstance(payload["evaluation"], dict):
        payload["evaluation"]["n_per_ber"] = n
        payload["evaluation"]["eval_n_per_ber"] = n
        payload["evaluation"]["files_per_ber"] = n

    payload["eval_n_per_ber"] = n
    payload["n_per_ber"] = n

    payload.setdefault("data", {})
    if isinstance(payload["data"], dict):
        payload["data"]["eval_n_per_ber"] = n
        payload["data"]["eval_files_per_ber"] = n
        payload["data"]["files_per_ber"] = n


def _apply_latent_variant_z_denoiser_mlp(payload: dict) -> None:
    payload["prior"] = {"type": "kl"}
    payload["latent"] = {"variant": "z_denoiser_mlp"}
    payload["latent_denoiser"] = {"enabled": True, "type": "mlp", "residual": True}
    _deep_set(payload, ["model", "latent_variant"], "z_denoiser_mlp")
    _deep_set(payload, ["model", "prior_type"], "kl")
    _deep_set(payload, ["model", "latent_denoiser_type"], "mlp")
    _deep_set(payload, ["model", "latent_denoiser_enabled"], True)
    _deep_set(payload, ["latent_denoiser", "hidden_mult"], 2.0)
    _deep_set(payload, ["latent_denoiser", "n_layers"], 3)


def _set_latent_dim_aliases(payload: dict, zdim: int) -> None:
    _deep_set(payload, ["latent", "z_dim"], int(zdim))
    _deep_set(payload, ["latent", "dim"], int(zdim))
    _deep_set(payload, ["latent", "latent_dim"], int(zdim))
    _deep_set(payload, ["model", "z_dim"], int(zdim))
    _deep_set(payload, ["model", "latent_dim"], int(zdim))
    _deep_set(payload, ["encoder", "latent_dim"], int(zdim))
    _deep_set(payload, ["vae", "z_dim"], int(zdim))
    _deep_set(payload, ["vae", "latent_dim"], int(zdim))
    _deep_set(payload, ["prior", "z_dim"], int(zdim))


def _set_train_eval_bers(payload: dict, train_bers: List[int], eval_bers: List[int]) -> None:
    payload.setdefault("data", {})
    if isinstance(payload["data"], dict):
        payload["data"]["train_bers"] = list(map(int, train_bers))
        payload["data"]["eval_bers"] = list(map(int, eval_bers))
        payload["data"]["validation_bers"] = list(map(int, train_bers))
        payload["data"]["val_bers"] = list(map(int, train_bers))

    payload.setdefault("training", {})
    if isinstance(payload["training"], dict):
        payload["training"]["train_bers"] = list(map(int, train_bers))
        payload["training"]["val_bers"] = list(map(int, train_bers))
        payload["training"]["validation_bers"] = list(map(int, train_bers))

    payload.setdefault("evaluation", {})
    if isinstance(payload["evaluation"], dict):
        payload["evaluation"]["eval_bers"] = list(map(int, eval_bers))


def _disable_adjacency_everywhere(payload: dict) -> None:
    payload["adjacency"] = {"enabled": False}
    payload["use_adjacency"] = False
    payload["adjacency_enabled"] = False
    payload["graph_enabled"] = False

    for base in (["training"], ["data"], ["evaluation"], ["encoder"]):
        _deep_set(payload, base + ["use_adjacency"], False)
        _deep_set(payload, base + ["adjacency_enabled"], False)
        _deep_set(payload, base + ["graph_enabled"], False)

    _deep_set(payload, ["encoder", "graph", "enabled"], False)
    _deep_set(payload, ["encoder", "adjacency", "enabled"], False)


def _inject_temporal_chain_dilated_depth4_attn_knobs(payload: dict) -> None:
    payload.setdefault("encoder", {})
    enc = payload["encoder"]
    if not isinstance(enc, dict):
        enc = {}
        payload["encoder"] = enc

    enc.setdefault("temporal_graph", {})
    tg = enc["temporal_graph"]
    if isinstance(tg, dict):
        tg["enabled"] = True
        tg["topology"] = "chain_dilated"
        tg["dilations"] = [1, 2, 4, 8]
        tg.setdefault("rel_time_encoding", {})
        if isinstance(tg["rel_time_encoding"], dict):
            tg["rel_time_encoding"]["enabled"] = True
            tg["rel_time_encoding"]["mode"] = "rel_dt"

    enc["readout"] = "attn"
    enc.setdefault("readout_attn", {})
    if isinstance(enc["readout_attn"], dict):
        enc["readout_attn"].setdefault("attn_dim", 64)
        enc["readout_attn"].setdefault("dropout", 0.0)

    enc.setdefault("message_passing", {})
    if isinstance(enc["message_passing"], dict):
        enc["message_passing"].setdefault("depth", 4)
        enc["message_passing"].setdefault("n_layers", 4)

    enc.setdefault("gnn", {})
    if isinstance(enc["gnn"], dict):
        enc["gnn"].setdefault("depth", 4)
        enc["gnn"].setdefault("n_layers", 4)

    enc.setdefault("depth", 4)
    enc.setdefault("n_layers", 4)


def _override_payload(
    *,
    out_root_rel: str,
    run_name: str,
    seed: int,
    split_salt: str,
    encoder: str,
    decoder: str,
    eval_n_per_ber: Optional[int],
    monitor_metric: str,
    train_files_per_ber: int,
    val_files_per_ber: int,
    train_bers: List[int],
    eval_bers: List[int],
    latent_size_tag: str,
    latent_dim_override: Optional[int],
    early_stop_patience: int,
    early_stop_min_delta: float,
    early_stop_restore_best: int,
) -> dict:
    output_dir_rel = os.path.join(out_root_rel, run_name)

    payload: dict = {
        "seed": int(seed),
        "paths": {
            "out_root": out_root_rel,
            "output_dir": output_dir_rel,
            "clean_dir": os.path.join("data", "Clean"),
            "noise_dir": os.path.join("data", "Train_Validation"),
        },
        "output_dir": output_dir_rel,
        "discovery": {"mode": "npz", "salt": str(split_salt)},
        "encoder": {"type": str(encoder)},
        "decoder": {"type": str(decoder)},
        "model": {
            "encoder": str(encoder),
            "decoder": str(decoder),
            "encoder_type": str(encoder),
            "decoder_type": str(decoder),
            "latent_variant": "z_denoiser_mlp",
            "prior_type": "kl",
            "latent_size_tag": str(latent_size_tag),
        },
    }

    _inject_monitor_override(payload, monitor=str(monitor_metric))
    _force_rmse_everywhere(payload)
    _force_standard_trainer(payload)
    _force_early_stopping(
        payload,
        patience=int(early_stop_patience),
        min_delta=float(early_stop_min_delta),
        restore_best=int(early_stop_restore_best),
    )
    _force_multi_file_train(payload, int(train_files_per_ber), int(val_files_per_ber))
    _force_multi_file_eval(payload, eval_n_per_ber=eval_n_per_ber)

    _apply_latent_variant_z_denoiser_mlp(payload)

    if latent_dim_override is not None:
        _set_latent_dim_aliases(payload, int(latent_dim_override))

    _set_train_eval_bers(payload, train_bers=list(train_bers), eval_bers=list(eval_bers))

    if str(encoder) == _DEFAULT_ENCODER:
        _inject_temporal_chain_dilated_depth4_attn_knobs(payload)

    _disable_adjacency_everywhere(payload)
    return payload


# ----------------------------- config selection -----------------------------
def _base_config_default(args_config: Optional[str]) -> str:
    if args_config:
        p = os.path.abspath(args_config)
        if not os.path.exists(p):
            raise FileNotFoundError(f"--config not found: {p}")
        return p

    cfg_dir = os.path.join(REPO_ROOT, "experiments", "configs")
    candidates = [
        os.path.join(cfg_dir, "exp1_gnn_temporal32_base_attn.yaml"),
        os.path.join(cfg_dir, "exp1_gnn_temporal32_base.yaml"),
        os.path.join(cfg_dir, "exp1_gnn_temporal32.yaml"),
        os.path.join(cfg_dir, "exp1_temporal32.yaml"),
        os.path.join(cfg_dir, "exp1_gnn.yaml"),
        os.path.join(cfg_dir, "exp1.yaml"),
    ]
    pick = _pick_first_existing(candidates)
    if not pick:
        raise FileNotFoundError(f"Could not find a base config. Tried: {candidates}")
    return pick


# ----------------------------- summarization -----------------------------
def _summarize_grid(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    def _pick_used_metric(r: dict) -> Optional[float]:
        raw = r.get("rmse", "")
        if _is_finite_float(raw):
            return float(raw)
        for k in ("rmse_trim5", "trim5", "rmse_q75", "q75"):
            if _is_finite_float(r.get(k, "")):
                return float(r[k])
        return None

    by_cell: Dict[Tuple[str, str, int], List[float]] = {}
    for r in rows:
        dec = str(r.get("decoder", ""))
        ltag = str(r.get("latent_size", ""))
        if not dec or not ltag:
            continue
        if not _is_float(r.get("ber", "")):
            continue
        ber = int(float(r["ber"]))
        used = _pick_used_metric(r)
        if used is None:
            continue
        by_cell.setdefault((dec, ltag, ber), []).append(float(used))

    summary_cells: List[dict] = []
    for (dec, ltag, ber), vals in sorted(by_cell.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        m, s = _mean_std(vals)
        summary_cells.append(
            {
                "decoder": dec,
                "latent_size": ltag,
                "eval_ber": int(ber),
                "mean_used": float(m),
                "std_used": float(s),
                "count_used": int(len(vals)),
            }
        )

    by_overall: Dict[Tuple[str, str], List[float]] = {}
    by_ber_means: Dict[Tuple[str, str], List[float]] = {}
    for row in summary_cells:
        key = (row["decoder"], row["latent_size"])
        by_ber_means.setdefault(key, []).append(float(row["mean_used"]))
    for (dec, ltag, _ber), vals in by_cell.items():
        by_overall.setdefault((dec, ltag), []).extend(vals)

    summary_overall: List[dict] = []
    for (dec, ltag), vals in sorted(by_overall.items(), key=lambda t: (t[0][0], t[0][1])):
        m, s = _mean_std(vals)
        ber_means = by_ber_means.get((dec, ltag), [])
        mom = sum(ber_means) / float(len(ber_means)) if ber_means else float("nan")
        summary_overall.append(
            {
                "decoder": dec,
                "latent_size": ltag,
                "overall_mean_used": float(m),
                "overall_std_used": float(s),
                "overall_count_used": int(len(vals)),
                "mean_of_ber_means_used": float(mom),
            }
        )

    return summary_cells, summary_overall


# ----------------------------- CLI -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Exp5: latent size x decoder ablation (compression vs capacity)")

    ap.add_argument("--encoder", type=str, default=_DEFAULT_ENCODER)
    ap.add_argument("--latent", type=str, default=_FIXED_LATENT)

    ap.add_argument("--decoders", type=str, default="deep_forest,mlp", help="Comma-separated decoders. Default: deep_forest,mlp")

    ap.add_argument("--train_bers", type=str, default="10,20,30,40")
    ap.add_argument("--eval_bers", type=str, default="10,20,30,40")

    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--split_salt", type=str, default="exp5_latent_size_decoder_ablation")

    ap.add_argument("--eval_n_per_ber", type=int, default=20)
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--force_eval", action="store_true")

    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)

    ap.add_argument("--train_files_per_ber", type=int, default=128)
    ap.add_argument("--val_files_per_ber", type=int, default=32)

    ap.add_argument("--gpus", type=str, default="0")
    ap.add_argument("--monitor_metric", type=str, default="val_reconstruction_loss")

    ap.add_argument("--early_stop_patience", type=int, default=10)
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0)
    ap.add_argument("--early_stop_restore_best", type=int, default=1)
    ap.add_argument("--early_stop_monitor", type=str, default=None, help="Alias for --monitor_metric")

    ap.add_argument("--no_bit_plots", action="store_true")
    ap.add_argument("--bit_plots_max_npz", type=int, default=2)

    ap.add_argument("--refresh_s", type=float, default=5.0)
    ap.add_argument("--tail_lines", type=int, default=120)
    ap.add_argument("--clear_every_s", type=float, default=120.0)
    ap.add_argument("--no_live_tail", action="store_true")

    # Watchdog settings
    ap.add_argument("--stall_timeout_s", type=float, default=300.0, 
                    help="Seconds of no log growth before considering process stalled. Default: 300 (5 min)")
    ap.add_argument("--max_retries", type=int, default=2,
                    help="Maximum retry attempts for stalled runs. Default: 2")

    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--runner", default=None)
    ap.add_argument("--config", default=None)

    ap.add_argument(
        "--latent_sizes",
        type=str,
        default="small,64,128,256",
        help="Comma-separated latent sizes. Use 'small' to mean base-config size.",
    )

    ap.add_argument("--out_root_rel", type=str, default=os.path.join("results", "exp5", "latent_size_decoder_ablation"))
    return ap.parse_args()


def _parse_int_list(csv_s: str) -> List[int]:
    parts = [p.strip() for p in str(csv_s).split(",") if p.strip()]
    out: List[int] = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"Bad list token '{p}' (expected ints like 10,20,30,40)")
        out.append(int(p))
    return out


def _parse_decoders(csv_s: str) -> List[str]:
    parts = [p.strip() for p in str(csv_s).split(",") if p.strip()]
    return parts if parts else list(_DEFAULT_DECODERS)


def _parse_latent_sizes(csv_s: str) -> List[str]:
    parts = [p.strip() for p in str(csv_s).split(",") if p.strip()]
    return parts if parts else ["small", "64", "256"]


def _latent_tag_to_dim(tag: str) -> Tuple[str, Optional[int]]:
    t = str(tag).strip().lower()
    if t in {"small", "base", "current"}:
        return "small", None
    if t.isdigit():
        v = int(t)
        if v <= 0:
            raise ValueError(f"latent size must be >0, got {v}")
        return str(v), v
    raise ValueError(f"Bad latent size token '{tag}'. Use 'small' or an int like 64,256")


def _build_run_name(
    *,
    encoder: str,
    decoder: str,
    latent: str,
    latent_size: str,
    seed: int,
    repeat_idx: int,
    repeats: int,
    eval_only: bool,
) -> str:
    if eval_only or repeats <= 1:
        return f"exp5_{encoder}_{decoder}_{latent}__z{latent_size}_s{seed}"
    return f"exp5_{encoder}_{decoder}_{latent}__z{latent_size}_r{repeat_idx}_s{seed}"


# ----------------------------- main -----------------------------
def main():
    args = parse_args()

    if getattr(args, "early_stop_monitor", None):
        args.monitor_metric = args.early_stop_monitor

    encoder = str(args.encoder).strip()
    latent = str(args.latent).strip()
    if encoder != _DEFAULT_ENCODER:
        raise ValueError(f"Exp5 is locked to encoder='{_DEFAULT_ENCODER}'. Got --encoder={encoder}")
    if latent != _FIXED_LATENT:
        raise ValueError(f"Exp5 is locked to latent='{_FIXED_LATENT}'. Got --latent={latent}")

    decoders = _parse_decoders(args.decoders)
    latent_sizes = _parse_latent_sizes(args.latent_sizes)

    train_bers = _parse_int_list(args.train_bers)
    eval_bers = _parse_int_list(args.eval_bers)

    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    out_root_rel = str(args.out_root_rel)
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()
    bit_plots_enabled = (not bool(args.no_bit_plots)) and BITPLOTS_AVAILABLE

    print(f"--- Starting Exp5 Latent Size x Decoder Ablation [Batch: {batch_tag}] ---", flush=True)
    print(f"encoder={encoder} latent={latent}", flush=True)
    print(f"decoders={decoders}", flush=True)
    print(f"latent_sizes={latent_sizes}  (small=base config)", flush=True)
    print(f"train_bers={train_bers} eval_bers={eval_bers}", flush=True)
    print(f"repeats={repeats} base_seed={seed0} split_salt={args.split_salt}", flush=True)
    print(f"eval_n_per_ber={args.eval_n_per_ber}", flush=True)
    print(f"train caps: train_files_per_ber={args.train_files_per_ber} val_files_per_ber={args.val_files_per_ber}", flush=True)
    print(f"early_stop: patience={args.early_stop_patience} min_delta={args.early_stop_min_delta} restore_best={args.early_stop_restore_best}", flush=True)
    print(f"monitor_metric={args.monitor_metric}", flush=True)
    print(f"watchdog: stall_timeout={args.stall_timeout_s}s max_retries={args.max_retries}", flush=True)
    print(f"out_root={out_root_abs}", flush=True)
    print(f"\n[COMPATIBILITY] Updated for new VAE builder (2026-02-16 rev F)", flush=True)
    print(f"[INFO] encoder_factory now wraps trunk in Model for variable tracking", flush=True)
    print(f"[INFO] VAE builder includes explicit build() call for weight initialization", flush=True)
    
    if (not bool(args.no_bit_plots)) and (not BITPLOTS_AVAILABLE):
        print("[BITPLOTS][WARN] numpy/matplotlib not available -> bit plots DISABLED (training will proceed).", flush=True)

    if args.clean and os.path.isdir(out_root_abs):
        print(f"[WARN] Cleaning {out_root_abs}...", flush=True)
        _safe_rm(out_root_abs)
    _ensure_dir(out_root_abs)

    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}", flush=True)
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags", flush=True)

    base_cfg = _base_config_default(args.config)
    print(f"[INFO] Base config: {base_cfg}", flush=True)

    disable_adj_flag = _pick_disable_adjacency_flag(ri)
    if disable_adj_flag:
        print(f"[INFO] Runner supports adjacency disable flag: {disable_adj_flag}", flush=True)
    else:
        print("[INFO] Runner has no known CLI adjacency-disable flag; relying on config_override keys only.", flush=True)

    runner_flags_set = set(ri.flags)

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []

    for decoder in decoders:
        for ltag in latent_sizes:
            latent_size_tag, latent_dim_override = _latent_tag_to_dim(ltag)

            for r in range(1, repeats + 1):
                seed = seed0 if (repeats <= 1) else (seed0 + (r - 1))
                run_name = _build_run_name(
                    encoder=encoder,
                    decoder=decoder,
                    latent=latent,
                    latent_size=latent_size_tag,
                    seed=seed,
                    repeat_idx=r,
                    repeats=repeats,
                    eval_only=bool(args.eval_only),
                )
                run_dir = os.path.join(out_root_abs, run_name)
                _ensure_dir(run_dir)

                override = _override_payload(
                    out_root_rel=out_root_rel,
                    run_name=run_name,
                    seed=seed,
                    split_salt=str(args.split_salt),
                    encoder=encoder,
                    decoder=str(decoder),
                    eval_n_per_ber=int(args.eval_n_per_ber) if args.eval_n_per_ber is not None else None,
                    monitor_metric=str(args.monitor_metric),
                    train_files_per_ber=int(args.train_files_per_ber),
                    val_files_per_ber=int(args.val_files_per_ber),
                    train_bers=list(train_bers),
                    eval_bers=list(eval_bers),
                    latent_size_tag=str(latent_size_tag),
                    latent_dim_override=latent_dim_override,
                    early_stop_patience=int(args.early_stop_patience),
                    early_stop_min_delta=float(args.early_stop_min_delta),
                    early_stop_restore_best=int(args.early_stop_restore_best),
                )
                override_path = os.path.join(run_dir, "config_override.json")
                _write_json(override_path, override)

                eff_dir = _load_effective_output_dir(run_dir)

                if args.eval_only and not args.force_eval:
                    if _eval_artifacts_match_requested(eff_dir, int(args.eval_n_per_ber)):
                        print(f"\n[SKIP] {run_name} (existing eval matches n_per_ber={args.eval_n_per_ber})", flush=True)
                        eval_rows = _collect_eval_rows(eff_dir)
                        for row in eval_rows:
                            row["encoder"] = encoder
                            row["decoder"] = str(decoder)
                            row["latent"] = latent
                            row["latent_size"] = str(latent_size_tag)
                            row["repeat"] = r
                            row["seed"] = seed
                            row["run_name"] = run_name
                        all_eval_rows.extend(eval_rows)

                        manifest_rows.append(
                            {
                                "run_name": run_name,
                                "encoder": encoder,
                                "decoder": str(decoder),
                                "latent": latent,
                                "latent_size": str(latent_size_tag),
                                "repeat": r,
                                "seed": seed,
                                "status": "skipped_existing_eval",
                                "seconds": 0.0,
                                "run_dir": eff_dir,
                            }
                        )
                        continue

                if args.eval_only and args.force_eval:
                    _maybe_delete_eval_artifacts(eff_dir)

                cmd = [
                    python_exe,
                    "-u",
                    runner_path,
                    "--config",
                    base_cfg,
                    "--config_override",
                    override_path,
                    "--run_name",
                    run_name,
                ]

                # Add a runner verbosity flag if available (per-epoch printing)
                cmd = _maybe_add_verbose_flag(cmd, runner_flags_set)

                if args.gpus is not None and _runner_supports(ri, "--gpus"):
                    cmd += ["--gpus", str(args.gpus)]
                if args.epochs is not None and _runner_supports(ri, "--epochs"):
                    cmd += ["--epochs", str(int(args.epochs))]
                if args.batch_size is not None and _runner_supports(ri, "--batch_size"):
                    cmd += ["--batch_size", str(int(args.batch_size))]
                if args.max_train_windows is not None and _runner_supports(ri, "--max_train_windows"):
                    cmd += ["--max_train_windows", str(int(args.max_train_windows))]

                if args.eval_n_per_ber is not None and _runner_supports(ri, "--eval_n_per_ber"):
                    cmd += ["--eval_n_per_ber", str(int(args.eval_n_per_ber))]

                if _runner_supports(ri, "--eval_save_bits_npz"):
                    cmd += ["--eval_save_bits_npz"]

                if disable_adj_flag:
                    cmd += [disable_adj_flag]

                if args.eval_only and _runner_supports(ri, "--eval_only"):
                    cmd += ["--eval_only"]

                mode = "EVAL_ONLY" if args.eval_only else "TRAIN_EVAL"
                print(f"\n[RUN:{mode}] {run_name}", flush=True)
                print(f"  decoder={decoder} latent_size={latent_size_tag} (override={latent_dim_override})", flush=True)
                print(f"  train_bers={train_bers} eval_bers={eval_bers}", flush=True)
                print("[CMD] " + " ".join(cmd), flush=True)
                print(f"[LOG] {os.path.relpath(os.path.join(run_dir, 'runner.log'), REPO_ROOT)}", flush=True)

                status = "ok"
                seconds = 0.0
                try:
                    seconds = _run_subprocess(
                        cmd=cmd,
                        cwd=REPO_ROOT,
                        run_dir=run_dir,
                        refresh_s=float(args.refresh_s),
                        tail_lines=int(args.tail_lines),
                        clear_every_s=float(args.clear_every_s),
                        live_tail=(not bool(args.no_live_tail)),
                        stall_timeout_s=float(args.stall_timeout_s),
                        max_retries=int(args.max_retries),
                    )
                except RuntimeError as e:
                    status = "stalled"
                    print(f"[ERROR] {run_name}: {status}: {e}", flush=True)
                except subprocess.CalledProcessError as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}", flush=True)
                except Exception as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}", flush=True)

                eff_dir = _load_effective_output_dir(run_dir)

                eval_rows = _collect_eval_rows(eff_dir)
                for row in eval_rows:
                    row["encoder"] = encoder
                    row["decoder"] = str(decoder)
                    row["latent"] = latent
                    row["latent_size"] = str(latent_size_tag)
                    row["repeat"] = r
                    row["seed"] = seed
                    row["run_name"] = run_name
                all_eval_rows.extend(eval_rows)

                if bit_plots_enabled and status == "ok":
                    try:
                        bit_pngs = _make_example_bit_plots(eff_dir, max_npz=int(args.bit_plots_max_npz))
                        if bit_pngs:
                            print(f"[BITPLOTS] {run_name}: Created {len(bit_pngs)} plot(s)", flush=True)
                            for p in bit_pngs[:12]:
                                print(f"  {os.path.relpath(p, REPO_ROOT)}", flush=True)
                    except Exception as e:
                        print(f"[BITPLOTS][ERROR] {run_name}: {e}", flush=True)

                manifest_rows.append(
                    {
                        "run_name": run_name,
                        "encoder": encoder,
                        "decoder": str(decoder),
                        "latent": latent,
                        "latent_size": str(latent_size_tag),
                        "repeat": r,
                        "seed": seed,
                        "status": status,
                        "seconds": float(seconds),
                        "run_dir": eff_dir,
                    }
                )

    print("\n--- Saving Exp5 manifests / summaries ---", flush=True)
    manifest_path = os.path.join(out_root_abs, "run_manifest.csv")
    _csv_write_rows(
        manifest_path,
        manifest_rows,
        fieldnames=["run_name", "encoder", "decoder", "latent", "latent_size", "repeat", "seed", "status", "seconds", "run_dir"],
    )
    print(f"[SAVED] {manifest_path}", flush=True)

    if not all_eval_rows:
        print("[WARN] No eval_per_file rows collected. No summaries written.", flush=True)
        print("[OK] Exp5 complete.", flush=True)
        return

    per_file_runs_path = os.path.join(out_root_abs, "summary_per_file_runs.csv")
    base_cols = [
        "decoder",
        "latent_size",
        "repeat",
        "seed",
        "run_name",
        "encoder",
        "latent",
        "bootstrap",
        "file",
        "ber",
        "rmse",
        "rmse_trim5",
        "rmse_q75",
        "trim5",
        "q75",
        "mae",
        "samples",
    ]
    fixed_rows = [{k: r.get(k, "") for k in base_cols} for r in all_eval_rows]
    _csv_write_rows(per_file_runs_path, fixed_rows, fieldnames=base_cols)
    print(f"[SAVED] {per_file_runs_path}", flush=True)

    summary_cells, summary_overall = _summarize_grid(all_eval_rows)

    heatmap_path = os.path.join(out_root_abs, "summary_by_decoder_latent_and_ber.csv")
    _csv_write_rows(
        heatmap_path,
        summary_cells,
        fieldnames=["decoder", "latent_size", "eval_ber", "mean_used", "std_used", "count_used"],
    )
    print(f"[SAVED] {heatmap_path}", flush=True)

    overall_path = os.path.join(out_root_abs, "summary_overall_by_decoder_latent.csv")
    _csv_write_rows(
        overall_path,
        summary_overall,
        fieldnames=["decoder", "latent_size", "overall_mean_used", "overall_std_used", "overall_count_used", "mean_of_ber_means_used"],
    )
    print(f"[SAVED] {overall_path}", flush=True)

    print("\n[OK] Exp5 complete.", flush=True)


if __name__ == "__main__":
    main()