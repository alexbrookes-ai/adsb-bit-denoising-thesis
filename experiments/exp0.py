#!/usr/bin/env python3
"""
experiments/exp0.py
----------------------------------------------------------------------
Experiment 0: Reconstruction loss sweep (old-model compatible)

UPDATED DROP-IN (2026-02-18, rev B)  [Option B: Rolling console dashboard]

WHAT CHANGED vs your prior exp0:
- Fixes "command window overflow" by using a rolling dashboard:
    * terminal is periodically cleared and re-drawn with ONLY the last N lines
    * full, unfiltered runner output is ALWAYS saved to:
        <exp_dir>/<run_name>/runner.log
- Removes any reliance on exp_runner supporting --out_root_rel (it does NOT).
    * exp_runner will write outputs to whatever base YAML config specifies.
    * This exp0 *finds* the actual output_dir by parsing exp_runner logs:
        "[PATHS] Output dir: <...>"
      and then uses that directory for bitplots / summaries.
- Still sweeps ONLY the recon loss via config_override.json:
    loss.recon_type = {rmse,mse,mae,bce,huber}
  while keeping VAE total loss (recon + KL) internal behavior unchanged.
- Evaluation reporting is forced to RMSE if your runner supports "forced" behavior;
  otherwise this exp0 does best-effort tags and depends on your evaluator.

REQUIRES (same as before):
- experiments/exp_runner.py supports:
    --config, --config_override, --run_name
    --epochs, --batch_size, --max_train_windows
    --train_files_per_ber, --val_files_per_ber
    --eval_n_per_ber
    --no_round_robin
    --eval_save_bits_npz (optional but recommended)
- Your exp_runner prints:
    [PATHS] Output dir: <...>
  (as shown in your logs)

----------------------------------------------------------------------
"""

from __future__ import annotations

import os
import sys
import json
import time
import shutil
import argparse
import subprocess
import re
from collections import deque
from typing import Dict, Any, List, Optional, Tuple


# Repo root = one level above experiments/
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP_RUNNER = os.path.join(REPO_ROOT, "experiments", "exp_runner.py")


# -----------------------------
# Bitplot helper (from eval_bits.npz)
# -----------------------------
def _make_bitplots_from_eval_bits(npz_path: str, out_dir: str) -> None:
    """
    Create example bit plots from eval_bits.npz written by exp_runner.py.

    Expects keys (best-effort; missing keys are skipped):
      noisy_bits : (T,32) uint8
      clean_bits : (T,32) uint8
      pred_bits  : (T,32) uint8
      pred_probs : (T,32) float32

    Writes:
      <out_dir>/bitplots/noisy_bits.png
      <out_dir>/bitplots/clean_bits.png
      <out_dir>/bitplots/pred_bits.png
      <out_dir>/bitplots/pred_probs.png
    """
    import numpy as np

    try:
        import matplotlib
        matplotlib.use("Agg")  # headless-safe
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[EXP0][BITPLOTS][WARN] matplotlib unavailable; skipping plots: {e}")
        return

    if not os.path.exists(npz_path):
        print(f"[EXP0][BITPLOTS][WARN] Missing eval_bits.npz: {npz_path}")
        return

    try:
        d = np.load(npz_path, allow_pickle=False)
    except Exception as e:
        print(f"[EXP0][BITPLOTS][WARN] Failed to load {npz_path}: {e}")
        return

    plots_dir = os.path.join(out_dir, "bitplots")
    os.makedirs(plots_dir, exist_ok=True)

    def _get(name: str):
        return d[name] if name in d.files else None

    noisy = _get("noisy_bits")
    clean = _get("clean_bits")
    pred_bits = _get("pred_bits")
    pred_probs = _get("pred_probs")

    def _norm_Tx32(a, *, want_float: bool = False):
        if a is None:
            return None
        a = np.asarray(a)

        # Accept (32,T) or (T,32)
        if a.ndim == 2 and a.shape[0] == 32 and a.shape[1] != 32:
            a = a.T

        if a.ndim != 2 or a.shape[1] != 32:
            return None

        if want_float:
            return a.astype(np.float32, copy=False)
        return a.astype(np.uint8, copy=False)

    noisy = _norm_Tx32(noisy, want_float=True)
    clean = _norm_Tx32(clean, want_float=True)
    pred_bits = _norm_Tx32(pred_bits, want_float=True)
    pred_probs = _norm_Tx32(pred_probs, want_float=True)

    def _save_im(a, title: str, filename: str, vmin=None, vmax=None):
        if a is None:
            return
        img = a.T  # (32,T) for imshow
        plt.figure()
        plt.imshow(img, aspect="auto", vmin=vmin, vmax=vmax)
        plt.title(title)
        plt.xlabel("t")
        plt.ylabel("bit (31 at top)")
        outp = os.path.join(plots_dir, filename)
        plt.tight_layout()
        plt.savefig(outp, dpi=200)
        plt.close()
        print(f"[EXP0][BITPLOTS] Saved: {outp}")

    _save_im(noisy, "Noisy bits", "noisy_bits.png", vmin=0.0, vmax=1.0)
    _save_im(clean, "Clean bits", "clean_bits.png", vmin=0.0, vmax=1.0)
    _save_im(pred_bits, "Pred bits (thresholded)", "pred_bits.png", vmin=0.0, vmax=1.0)
    _save_im(pred_probs, "Pred probs", "pred_probs.png", vmin=0.0, vmax=1.0)


# -----------------------------
# Utilities
# -----------------------------
def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def _read_csv_first_rows(csv_path: str, n: int = 5) -> List[str]:
    if not os.path.exists(csv_path):
        return []
    out = []
    try:
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(n):
                line = f.readline()
                if not line:
                    break
                out.append(line.rstrip("\n"))
    except Exception:
        return []
    return out


def _default_losses() -> List[str]:
    # Keep aligned with training/losses.py support.
    return ["rmse", "mse", "mae", "bce", "huber"]


def _sanitize_name(s: str) -> str:
    s = str(s).strip().lower()
    keep = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def _infer_gpu_env(gpus: Optional[str]) -> Dict[str, str]:
    env = dict(os.environ)
    if gpus is None:
        return env
    env["CUDA_VISIBLE_DEVICES"] = str(gpus)
    return env


def _clear_screen() -> None:
    # ANSI clear screen + move cursor home
    sys.stdout.write("\x1b[2J\x1b[H")
    sys.stdout.flush()


def _shorten_path(p: str, max_len: int = 90) -> str:
    p = str(p)
    if len(p) <= max_len:
        return p
    # keep tail
    return "..." + p[-(max_len - 3):]


def _parse_output_dir_from_text(text: str) -> Optional[str]:
    """
    Parse exp_runner's output dir from logs like:
      [PATHS] Output dir: results/exp0
    Return absolute path if possible; otherwise None.
    """
    # Prefer last occurrence
    pat = re.compile(r"^\[PATHS\]\s+Output dir:\s+(.*)\s*$", re.MULTILINE)
    matches = pat.findall(text)
    if not matches:
        return None
    outp = matches[-1].strip()
    # runner prints relative to repo root (typically). Make absolute if relative.
    if not os.path.isabs(outp):
        outp = os.path.abspath(os.path.join(REPO_ROOT, outp))
    return outp


def _parse_quick_status(line: str) -> Optional[str]:
    """
    Best-effort extraction of a concise status from common runner/trainer lines.
    This is purely cosmetic for the dashboard header line.
    """
    s = line.strip()

    # Epoch progress / improvements
    if s.lower().startswith("epoch "):
        return s

    # Keras per-epoch summary line (verbose=2)
    # Example: "8/8 - 11s - 1s/step - kl_loss: ... - val_reconstruction_loss: 0.6156 ..."
    if "val_reconstruction_loss" in s or "val_total_loss" in s:
        return s

    # Eval section hints
    if s.startswith("[EVAL]") or s.startswith("[SUMMARY]"):
        return s

    # Warnings/errors
    if "error" in s.lower() or "warn" in s.lower():
        return s

    return None


def _run_with_rolling_dashboard(
    cmd: List[str],
    *,
    env: Dict[str, str],
    cwd: str,
    log_path: str,
    run_name: str,
    loss_name: str,
    refresh_s: float,
    tail_lines: int,
    header_lines: int = 7,
) -> str:
    """
    Run exp_runner, write FULL output to log_path, and redraw terminal periodically
    with only last tail_lines lines (never overflows terminal).
    Returns full captured stdout text for parsing.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    assert proc.stdout is not None

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    captured: List[str] = []
    tail = deque(maxlen=int(max(50, tail_lines)))

    t0 = time.time()
    last_draw = 0.0
    quick_status: Optional[str] = None

    def draw(final: bool = False):
        nonlocal last_draw
        now = time.time()
        if (not final) and (now - last_draw) < max(0.05, float(refresh_s)):
            return
        last_draw = now

        elapsed = now - t0
        _clear_screen()

        hdr: List[str] = []
        hdr.append(f"[EXP0][DASH] run={run_name}  loss={loss_name}  elapsed={elapsed:.1f}s")
        hdr.append(f"[EXP0][DASH] log={_shorten_path(log_path)}")
        if quick_status:
            hdr.append(f"[EXP0][DASH] status={quick_status}")
        hdr.append("-" * 100)

        # pad header to a stable size (less flicker)
        while len(hdr) < header_lines:
            hdr.append("")

        sys.stdout.write("\n".join(hdr[:header_lines]) + "\n")

        # Show tail
        lines = list(tail)[-int(tail_lines):]
        sys.stdout.write("".join(lines))
        if not lines or not lines[-1].endswith("\n"):
            sys.stdout.write("\n")
        sys.stdout.flush()

    with open(log_path, "w", encoding="utf-8") as lf:
        for line in proc.stdout:
            captured.append(line)
            lf.write(line)
            tail.append(line)

            st = _parse_quick_status(line)
            if st:
                quick_status = st

            # redraw occasionally
            draw(final=False)

    rc = proc.wait()
    draw(final=True)

    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output="".join(captured))

    return "".join(captured)


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Experiment 0: sweep reconstruction losses using exp_runner.py")

    ap.add_argument("--config", required=True, help="Base YAML config for the OLD model design")
    ap.add_argument("--out_root_rel", default="results/exp0/loss_sweep", help="Output root (relative to repo root)")
    ap.add_argument("--exp_name", default="exp0_loss_sweep", help="Experiment name (folder under out_root_rel)")

    ap.add_argument("--losses", default=",".join(_default_losses()),
                    help="Comma-separated recon losses to sweep (e.g., 'rmse,mse,bce,huber')")
    ap.add_argument("--repeats", type=int, default=1, help="Repeats per loss")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed (repeat index offsets this)")

    # Press-run defaults (safe-ish)
    ap.add_argument("--epochs", type=int, default=16, help="Default epochs")
    ap.add_argument("--batch_size", type=int, default=32, help="Default batch size")
    ap.add_argument("--max_train_windows", type=int, default=2000, help="Default cap for training windows (mem safety)")
    ap.add_argument("--train_files_per_ber", type=int, default=128, help="Default training files per BER (mem safety)")
    ap.add_argument("--val_files_per_ber", type=int, default=32, help="Default val files per BER (mem safety)")
    ap.add_argument("--eval_n_per_ber", type=int, default=20, help="Default eval samples per BER")

    ap.add_argument("--gpus", default="0", help="CUDA_VISIBLE_DEVICES value (e.g., '0' or '0,1'). Use '' for CPU.")
    ap.add_argument("--refresh_s", type=float, default=0.5, help="Dashboard refresh cadence (seconds)")
    ap.add_argument("--tail_lines", type=int, default=120, help="Number of runner lines to show in dashboard tail")
    ap.add_argument("--keep_existing", action="store_true", help="Do not delete existing exp folder")

    # Runner toggles
    ap.add_argument("--no_early_stop", action="store_true", help="Disable early stopping in exp_runner")
    ap.add_argument("--early_stop_patience", type=int, default=100, help="Early stop patience (if enabled)")
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Early stop min_delta")
    ap.add_argument("--early_stop_restore_best", type=int, default=1, help="Restore best weights (0/1)")

    # Always export eval_bits.npz so we can plot
    ap.add_argument("--no_bitplots", action="store_true", help="Skip generating PNG bitplots")
    ap.add_argument("--no_eval_bits_npz", action="store_true", help="Do not ask runner to export eval_bits.npz")

    # Summary CSV
    ap.add_argument("--write_summary", action="store_true", help="Write a sweep summary CSV (best-effort)")

    return ap.parse_args()


# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()

    if not os.path.exists(EXP_RUNNER):
        raise FileNotFoundError(f"Could not find exp_runner.py at: {EXP_RUNNER}")

    losses = [x.strip() for x in str(args.losses).split(",") if x.strip()]
    if not losses:
        losses = _default_losses()

    out_root = os.path.abspath(os.path.join(REPO_ROOT, str(args.out_root_rel)))
    exp_dir = os.path.join(out_root, _sanitize_name(args.exp_name))

    if os.path.exists(exp_dir) and (not args.keep_existing):
        print(f"[EXP0] Removing existing exp dir: {exp_dir}")
        shutil.rmtree(exp_dir, ignore_errors=True)

    _ensure_dir(exp_dir)
    print(f"[EXP0] Output root: {exp_dir}")
    print(f"[EXP0] Loss sweep: {losses}")
    print(f"[EXP0] repeats={args.repeats}  seed={args.seed}")
    print(f"[EXP0] defaults: epochs={args.epochs}  batch={args.batch_size}  max_train_windows={args.max_train_windows}")
    print(f"[EXP0] caps: train_files_per_ber={args.train_files_per_ber}  val_files_per_ber={args.val_files_per_ber}  eval_n_per_ber={args.eval_n_per_ber}")

    env = _infer_gpu_env(args.gpus)

    summary_rows: List[Dict[str, Any]] = []

    for loss_name in losses:
        loss_tag = _sanitize_name(loss_name)

        for rep in range(int(args.repeats)):
            run_seed = int(args.seed) + rep
            run_name = f"{loss_tag}_rep{rep}_s{run_seed}"

            # "Stage dir" = exp0-controlled folder for overrides + runner.log
            run_stage_dir = os.path.join(exp_dir, run_name)
            _ensure_dir(run_stage_dir)

            # Write overrides for exp_runner
            # - loss.recon_type controls training recon component
            overrides: Dict[str, Any] = {
                "seed": run_seed,
                "loss": {"recon_type": str(loss_name).strip().lower()},
                "training": {
                    "epochs": int(args.epochs),
                    "batch_size": int(args.batch_size),
                    "max_train_windows": int(args.max_train_windows),
                    "train_files_per_ber": int(args.train_files_per_ber),
                    "val_files_per_ber": int(args.val_files_per_ber),
                },
                "data": {
                    "train_files_per_ber": int(args.train_files_per_ber),
                    "val_files_per_ber": int(args.val_files_per_ber),
                },
                "evaluation": {
                    "n_per_ber": int(args.eval_n_per_ber),
                    # best-effort flags; harmless if unused
                    "report_metric": "rmse",
                    "force_rmse_report": True,
                },
                # Some stacks read this legacy knob
                "monitor": "val_reconstruction_loss" if str(loss_name).strip().lower() == "rmse" else "val_total_loss",
            }

            if bool(args.no_early_stop):
                overrides["early_stop"] = {"enabled": False}
            else:
                overrides["early_stop"] = {
                    "enabled": True,
                    "patience": int(args.early_stop_patience),
                    "min_delta": float(args.early_stop_min_delta),
                    "restore_best_weights": bool(int(args.early_stop_restore_best)),
                }

            override_path = os.path.join(run_stage_dir, "config_override.json")
            _write_json(override_path, overrides)

            cmd = [
                sys.executable,
                EXP_RUNNER,
                "--config", os.path.abspath(os.path.join(REPO_ROOT, args.config)),
                "--config_override", override_path,
                "--run_name", run_name,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--max_train_windows", str(args.max_train_windows),
                "--train_files_per_ber", str(args.train_files_per_ber),
                "--val_files_per_ber", str(args.val_files_per_ber),
                "--eval_n_per_ber", str(args.eval_n_per_ber),
                "--no_round_robin",
            ]

            if bool(args.no_early_stop):
                cmd.append("--no_early_stop")
            else:
                cmd += [
                    "--early_stop_patience", str(args.early_stop_patience),
                    "--early_stop_min_delta", str(args.early_stop_min_delta),
                    "--early_stop_restore_best", str(args.early_stop_restore_best),
                ]

            if not bool(args.no_eval_bits_npz):
                cmd.append("--eval_save_bits_npz")

            # Per-run full log
            log_path = os.path.join(run_stage_dir, "runner.log")

            print(f"\n[EXP0] ===============================================================")
            print(f"[EXP0] Run: {run_name}")
            print(f"[EXP0] recon_type={loss_name}  seed={run_seed}")
            print(f"[EXP0] override: {override_path}")
            print(f"[EXP0] runner.log: {log_path}")
            print(f"[EXP0] cmd:\n  " + " \\\n  ".join(cmd))
            print(f"[EXP0] ===============================================================\n")

            t0 = time.time()
            try:
                # Rolling dashboard is inside this call.
                stdout_text = _run_with_rolling_dashboard(
                    cmd,
                    env=env,
                    cwd=REPO_ROOT,
                    log_path=log_path,
                    run_name=run_name,
                    loss_name=str(loss_name).strip().lower(),
                    refresh_s=float(args.refresh_s),
                    tail_lines=int(args.tail_lines),
                )
            except subprocess.CalledProcessError as e:
                # Print a compact failure note (dashboard already showed tail)
                _clear_screen()
                print(f"[EXP0][ERROR] Run failed: {run_name} (rc={e.returncode})")
                print(f"[EXP0][ERROR] See log: {log_path}")
                # continue sweep
                continue

            dt = time.time() - t0
            _clear_screen()
            print(f"[EXP0] Completed: {run_name}  elapsed={dt:.1f}s")
            print(f"[EXP0] Log: {log_path}")

            # Discover actual output dir produced by exp_runner
            run_out_dir = _parse_output_dir_from_text(stdout_text)

            if run_out_dir is None:
                # Best-effort fallback: check if the run_stage_dir itself has eval artifacts
                # (some setups could write locally, but your logs show results/... elsewhere)
                run_out_dir = run_stage_dir
                print(f"[EXP0][WARN] Could not parse runner output_dir from logs; using stage dir: {run_out_dir}")
            else:
                print(f"[EXP0] Parsed runner output_dir: {run_out_dir}")

            # Generate bitplots if eval_bits.npz exists
            if not bool(args.no_bitplots):
                npz_path = os.path.join(run_out_dir, "eval_bits.npz")
                _make_bitplots_from_eval_bits(npz_path, run_out_dir)

            # Best-effort summary from eval_per_ber.csv
            eval_per_ber = os.path.join(run_out_dir, "eval_per_ber.csv")
            head = _read_csv_first_rows(eval_per_ber, n=3)
            if head:
                print("[EXP0][DEBUG] eval_per_ber.csv head:")
                for ln in head:
                    print("  " + ln)
            else:
                print(f"[EXP0][WARN] Missing eval_per_ber.csv at: {eval_per_ber}")

            if bool(args.write_summary):
                summary_rows.append({
                    "run_name": run_name,
                    "loss_recon_type": str(loss_name).strip().lower(),
                    "seed": run_seed,
                    "elapsed_s": float(dt),
                    "stage_dir": run_stage_dir,
                    "runner_log": log_path,
                    "out_dir": run_out_dir,
                    "eval_per_ber_csv": eval_per_ber if os.path.exists(eval_per_ber) else "",
                    "eval_bits_npz": os.path.join(run_out_dir, "eval_bits.npz")
                    if os.path.exists(os.path.join(run_out_dir, "eval_bits.npz")) else "",
                })

            # small pause between runs (lets you notice completion)
            time.sleep(0.25)

    if bool(args.write_summary):
        import csv
        summary_path = os.path.join(exp_dir, "exp0_sweep_summary.csv")
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "run_name", "loss_recon_type", "seed", "elapsed_s",
                "stage_dir", "runner_log", "out_dir",
                "eval_per_ber_csv", "eval_bits_npz"
            ]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
        print(f"\n[EXP0] Wrote sweep summary: {summary_path}")

    print(f"\n[EXP0] DONE. Stage outputs under: {exp_dir}\n")


if __name__ == "__main__":
    main()
