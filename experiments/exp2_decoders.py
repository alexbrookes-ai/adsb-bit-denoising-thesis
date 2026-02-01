#!/usr/bin/env python3
"""
experiments/exp2_decoders.py
----------------------------------------------------------------------
Experiment 2: Decoder ablations + cnn+mlp baseline + optional pressure test compare.

UPDATED DROP-IN (2026-02-01, rev E)

Requested changes:
- ALWAYS uses exp_runner.py (no fallback to exp1_run.py).
- Round-robin training ENABLED by default (passes --round_robin to exp_runner.py).
- Early stopping ENABLED by default (exp_runner.py default). You can disable with --no_early_stop.
- Encoder sweep axis fixed to: ["cnn", "gnn_sef_base"].
- Keeps: forced out_root results/exp2/decoder_sweep, per-run output_dir via config_override,
  decoder-aware artifact detection, optional pressure_test compare, terminal log tailing.

Notes:
- We still write:
    training.monitor = <monitor_metric>
    early_stop.monitor = <monitor_metric>
  because exp_runner.py will normalize val_loss -> val_total_loss anyway, but we keep it explicit.
"""

from __future__ import annotations

import os
import sys
import json
import csv
import time
import shutil
import argparse
import subprocess
from dataclasses import dataclass
from datetime import datetime
from collections import deque
from typing import Dict, List, Optional, Tuple, Any


# Repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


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
    var = sum((x - m) ** 2 for x in values) / float(n)
    return m, var ** 0.5


def _is_float(x: Any) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def _pick_first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None


def _deep_set(d: dict, keys: List[str], value: Any) -> None:
    """Set nested d[keys[0]]...[keys[-1]] = value, creating dicts as needed."""
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


# ----------------------------- terminal throttling -----------------------------

def _tail_last_lines(path: str, n: int) -> List[str]:
    if n <= 0:
        return []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return list(deque(f, maxlen=n))
    except Exception:
        return []


def _clear_screen() -> None:
    try:
        os.system("clear")
    except Exception:
        pass


def _run_with_live_tail(
    cmd: List[str],
    run_dir: str,
    cwd: Optional[str],
    refresh_s: float,
    tail_lines: int,
    clear_every_s: float,
    live_tail: bool,
) -> Tuple[float, int]:
    """
    Runs cmd, writes full stdout/stderr to <run_dir>/runner.log, and optionally
    prints only the last tail_lines to the terminal every refresh_s seconds.
    Returns (seconds, rc).
    """
    _ensure_dir(run_dir)
    log_path = os.path.join(run_dir, "runner.log")

    t0 = time.time()
    with open(log_path, "a", encoding="utf-8", errors="replace") as log_f:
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
            env=os.environ.copy(),
        )

    if not live_tail:
        rc = proc.wait()
        return float(time.time() - t0), int(rc)

    last_print = 0.0
    last_clear = time.time()

    while True:
        rc = proc.poll()
        now = time.time()

        if refresh_s > 0 and (now - last_print) >= refresh_s:
            last_print = now

            if clear_every_s and clear_every_s > 0 and (now - last_clear) >= clear_every_s:
                _clear_screen()
                last_clear = now

            lines = _tail_last_lines(log_path, tail_lines)
            rel_log = os.path.relpath(log_path, REPO_ROOT) if os.path.isabs(log_path) else log_path

            print(f"\n--- live tail: {rel_log} (last {tail_lines} lines) ---")
            for ln in lines:
                print(ln, end="" if ln.endswith("\n") else "\n")
            print(f"\n[STATUS] pid={proc.pid} elapsed={now - t0:.1f}s rc={'RUNNING' if rc is None else rc}")

        if rc is not None:
            lines = _tail_last_lines(log_path, tail_lines)
            rel_log = os.path.relpath(log_path, REPO_ROOT) if os.path.isabs(log_path) else log_path

            print(f"\n--- final tail: {rel_log} (last {tail_lines} lines) ---")
            for ln in lines:
                print(ln, end="" if ln.endswith("\n") else "\n")
            print(f"\n[EXIT] rc={rc} full log: {rel_log}")

            return float(time.time() - t0), int(rc)

        time.sleep(0.2)


# ----------------------------- runner handling -----------------------------

@dataclass
class RunnerInfo:
    runner_path: str
    python_exe: str
    help_text: str
    flags: List[str]


def _detect_runner(args_runner: Optional[str]) -> str:
    """
    Prefer exp_runner.py only. If missing, raise (we don't want silent fallback).
    """
    if args_runner:
        rp = os.path.abspath(args_runner)
        if not os.path.exists(rp):
            raise FileNotFoundError(f"--runner not found: {rp}")
        return rp

    cand = os.path.join(REPO_ROOT, "experiments", "exp_runner.py")
    if not os.path.exists(cand):
        raise FileNotFoundError(
            "experiments/exp_runner.py not found. This exp2 script requires exp_runner.py."
        )
    return cand


def _get_runner_info(runner_path: str, python_exe: str) -> RunnerInfo:
    """Calls: python runner.py -h, then tokenizes for flags."""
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

    flags = []
    for tok in help_text.replace("\n", " ").split():
        if tok.startswith("--") and len(tok) > 2:
            t = tok.strip(",)];")
            if t.startswith("--"):
                flags.append(t)

    seen = set()
    uniq = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            uniq.append(f)

    return RunnerInfo(runner_path=runner_path, python_exe=python_exe, help_text=help_text, flags=uniq)


def _runner_supports(ri: RunnerInfo, flag: str) -> bool:
    return flag in set(ri.flags)


def _run_subprocess(
    cmd: List[str],
    cwd: Optional[str],
    run_dir: str,
    refresh_s: float,
    tail_lines: int,
    clear_every_s: float,
    live_tail: bool,
) -> float:
    seconds, rc = _run_with_live_tail(
        cmd=cmd,
        run_dir=run_dir,
        cwd=cwd,
        refresh_s=refresh_s,
        tail_lines=tail_lines,
        clear_every_s=clear_every_s,
        live_tail=live_tail,
    )
    if rc != 0:
        raise subprocess.CalledProcessError(returncode=rc, cmd=cmd)
    return float(seconds)


def _add_round_robin_flag_if_supported(cmd: List[str], ri: RunnerInfo) -> List[str]:
    """
    New exp_runner.py uses --round_robin. Keep a small alias list just in case.
    """
    rr_candidates = [
        "--round_robin",
        "--round_robin_training",
        "--use_round_robin",
        "--round_robin_train",
        "--rr_train",
    ]
    for f in rr_candidates:
        if _runner_supports(ri, f):
            return cmd + [f]
    # If runner doesn't advertise RR, do not add unknown flag.
    return cmd


# ----------------------------- output validation -----------------------------

def _print_tree(root: str, max_files: int = 120) -> None:
    try:
        print(f"[DEBUG] Listing artifacts under: {root}")
        shown = 0
        for dirpath, _, filenames in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            rel = "." if rel == "." else rel
            for fn in sorted(filenames):
                print(f"  {rel}/{fn}")
                shown += 1
                if shown >= max_files:
                    print("  ... (truncated)")
                    return
    except Exception as e:
        print(f"[DEBUG WARN] Could not walk dir tree: {e}")


def _find_any(run_dir: str, patterns: List[str]) -> List[str]:
    import glob
    hits: List[str] = []
    for pat in patterns:
        hits.extend(glob.glob(os.path.join(run_dir, pat)))
    return sorted(set(hits))


def _expected_artifact_patterns(decoder: str) -> List[str]:
    """
    Decoder-aware artifact expectations:
    - Keras-ish models: weights.h5 or .keras
    - deep_forest / sklearn-ish models: pkl/joblib (and also keras patterns just in case)
    """
    d = str(decoder).lower()

    keras_pats = [
        "ckpt/*.weights.h5",
        "ckpt/*.keras",
        "*.weights.h5",
        "*.keras",
        "ckpt/*.h5",
        "*.h5",
    ]
    skl_pats = [
        "ckpt/*.joblib",
        "ckpt/*.pkl",
        "*.joblib",
        "*.pkl",
    ]

    if "deep_forest" in d or d in {"deepforest", "df", "forest"}:
        return skl_pats + keras_pats

    return keras_pats


def _has_required_artifact(run_dir: str, decoder: str) -> bool:
    return len(_find_any(run_dir, _expected_artifact_patterns(decoder))) > 0


def _debug_log_save_lines(run_dir: str, max_lines: int = 200) -> None:
    """
    Best-effort: print lines from runner.log that mention checkpoint/save/monitor.
    """
    try:
        log_path = os.path.join(run_dir, "runner.log")
        if not os.path.exists(log_path):
            return
        keys = (
            "modelcheckpoint", "checkpoint", "ckpt", "save", "saved", "weights",
            ".keras", "joblib", ".pkl", "val_total_loss", "val_loss",
            "early_stop", "monitor"
        )
        out = []
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for ln in f:
                l = ln.lower()
                if any(k in l for k in keys):
                    out.append(ln.rstrip("\n"))
                    if len(out) >= max_lines:
                        break
        if out:
            print("[DEBUG] runner.log save/checkpoint/monitor hints (first matches):")
            for ln in out:
                print("  " + ln)
    except Exception:
        pass


# ----------------------------- exp2 logic -----------------------------

_ALLOWED_ENCODERS = {"cnn", "gnn_sef_base"}


def _build_run_name(
    encoder: str,
    decoder: str,
    seed: int,
    repeat_idx: Optional[int],
    repeats: int,
    eval_only: bool,
) -> str:
    # Standardize on r{idx}_s{seed} naming for repeats so other tooling can glob reliably.
    if repeats <= 1 or repeat_idx is None:
        return f"exp2_{encoder}_{decoder}_s{seed}"
    return f"exp2_{encoder}_{decoder}_r{repeat_idx}_s{seed}"


def _inject_monitor_override(payload: dict, monitor: str) -> None:
    """
    Minimal + schema-aligned override for exp_runner.py:
      - training.monitor
      - early_stop.monitor
    exp_runner.py will normalize val_loss -> val_total_loss anyway.
    """
    _deep_set(payload, ["training", "monitor"], monitor)
    _deep_set(payload, ["early_stop", "monitor"], monitor)


def _override_payload(
    out_root_rel: str,
    run_name: str,
    seed: int,
    encoder: str,
    decoder: str,
    eval_n_per_ber: Optional[int],
    *,
    monitor_metric: str,
) -> dict:
    """
    Keep encoder/decoder as dicts (ModelBuilder expects dict) and force
    output_dir explicitly per-run. Also force NPZ discovery and dirs.
    """
    output_dir_rel = os.path.join(out_root_rel, run_name)

    payload = {
        "seed": int(seed),
        "paths": {
            "out_root": out_root_rel,
            "output_dir": output_dir_rel,
            "clean_dir": os.path.join("data", "datasets", "lla_u32_v1"),
            "noise_dir": os.path.join("data", "Train_Validation"),
        },
        "output_dir": output_dir_rel,
        "discovery": {"mode": "npz"},
        "encoder": {"type": str(encoder)},
        "decoder": {"type": str(decoder)},
        "model": {
            "encoder": str(encoder),
            "decoder": str(decoder),
            "encoder_type": str(encoder),
            "decoder_type": str(decoder),
        },
    }

    _inject_monitor_override(payload, monitor=str(monitor_metric))

    if eval_n_per_ber is not None:
        payload.setdefault("evaluation", {})
        payload["evaluation"]["n_per_ber"] = int(eval_n_per_ber)

    return payload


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
        if "count" not in r:
            continue
        if not _is_float(r["count"]):
            continue
        c = int(float(r["count"]))
        ok_any = True
        if c < int(requested_n_per_ber):
            return False

    return ok_any


def _maybe_delete_eval_artifacts(output_dir: str) -> None:
    for fn in [
        "eval_per_file.csv",
        "eval_per_ber.csv",
        "eval_per_ber_bootstrap.csv",
        "eval_samples.csv",
    ]:
        _safe_rm(os.path.join(output_dir, fn))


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


def _summarize(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    by_ber: Dict[Tuple[str, str, int], List[float]] = {}
    for r in rows:
        enc = str(r.get("encoder", ""))
        dec = str(r.get("decoder", ""))
        if not enc or not dec:
            continue
        if not _is_float(r.get("ber", "")) or not _is_float(r.get("rmse", "")):
            continue
        ber = int(float(r["ber"]))
        rmse = float(r["rmse"])
        if rmse != rmse:
            continue
        by_ber.setdefault((enc, dec, ber), []).append(rmse)

    summary_per_ber = []
    for (enc, dec, ber), vals in sorted(by_ber.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        m, s = _mean_std(vals)
        summary_per_ber.append({
            "encoder": enc,
            "decoder": dec,
            "ber": int(ber),
            "mean": float(m),
            "std": float(s),
            "count": int(len(vals)),
        })

    by_overall: Dict[Tuple[str, str], List[float]] = {}
    for (enc, dec, _ber), vals in by_ber.items():
        by_overall.setdefault((enc, dec), []).extend(vals)

    by_ber_means: Dict[Tuple[str, str], List[float]] = {}
    for row in summary_per_ber:
        by_ber_means.setdefault((row["encoder"], row["decoder"]), []).append(float(row["mean"]))

    summary_overall = []
    for (enc, dec), vals in sorted(by_overall.items(), key=lambda t: (t[0][0], t[0][1])):
        m, s = _mean_std(vals)
        ber_means = by_ber_means.get((enc, dec), [])
        mom = sum(ber_means) / float(len(ber_means)) if ber_means else float("nan")
        summary_overall.append({
            "encoder": enc,
            "decoder": dec,
            "overall_mean": float(m),
            "overall_std": float(s),
            "overall_count": int(len(vals)),
            "mean_of_ber_means": float(mom),
        })

    return summary_per_ber, summary_overall


# ----------------------------- pressure test -----------------------------

def _detect_pressure_test_script(path_override: Optional[str]) -> str:
    if path_override:
        p = os.path.abspath(path_override)
        if not os.path.exists(p):
            raise FileNotFoundError(f"--pressure_test_script not found: {p}")
        return p
    p = os.path.join(REPO_ROOT, "experiments", "exp2_pressure_test_compare.py")
    if not os.path.exists(p):
        raise FileNotFoundError(
            "Missing experiments/exp2_pressure_test_compare.py. "
            "Provide --pressure_test_script <path>."
        )
    return p


def _run_pressure_test_compare(
    *,
    python_exe: str,
    script_path: str,
    out_root_abs: str,
    batch_tag: str,
    counts_by_ber: str,
    noise_glob: str,
    gpus: str,
    max_repeats: int,
    force: bool,
    # Encoder name strings must match this script's run_name patterns.
    gnn_encoder_name: str,
) -> None:
    """
    Runs the compare script using the *fresh exp2 run dirs*.
    """
    pt_out = os.path.join(out_root_abs, f"pressure_test_compare_{batch_tag}")
    if force and os.path.isdir(pt_out):
        _safe_rm(pt_out)
    _ensure_dir(pt_out)

    # IMPORTANT: match the run_name patterns produced by this script (r{idx}_s{seed}).
    gnn_mlp_runs = os.path.join(out_root_abs, f"exp2_{gnn_encoder_name}_mlp_r*_s*")
    gnn_df_runs = os.path.join(out_root_abs, f"exp2_{gnn_encoder_name}_deep_forest_r*_s*")
    cnn_mlp_runs = os.path.join(out_root_abs, "exp2_cnn_mlp_r*_s*")

    # If repeats==1 the runs are exp2_*_s{seed}
    gnn_mlp_runs_fallback = os.path.join(out_root_abs, f"exp2_{gnn_encoder_name}_mlp_s*")
    gnn_df_runs_fallback = os.path.join(out_root_abs, f"exp2_{gnn_encoder_name}_deep_forest_s*")
    cnn_mlp_runs_fallback = os.path.join(out_root_abs, "exp2_cnn_mlp_s*")

    def _pick_glob(primary: str, fallback: str) -> str:
        import glob as _glob
        if len(_glob.glob(primary)) > 0:
            return primary
        return fallback

    gnn_mlp_runs = _pick_glob(gnn_mlp_runs, gnn_mlp_runs_fallback)
    gnn_df_runs = _pick_glob(gnn_df_runs, gnn_df_runs_fallback)
    cnn_mlp_runs = _pick_glob(cnn_mlp_runs, cnn_mlp_runs_fallback)

    cmd = [
        python_exe,
        script_path,
        "--noise_dir", os.path.join(REPO_ROOT, "data", "Train_Validation"),
        "--clean_dir", os.path.join(REPO_ROOT, "data", "datasets", "lla_u32_v1"),
        "--out_root", pt_out,
        "--counts_by_ber", str(counts_by_ber),
        "--noise_glob", str(noise_glob),
        "--gnn_mlp_runs", gnn_mlp_runs,
        "--gnn_df_runs", gnn_df_runs,
        "--cnn_mlp_runs", cnn_mlp_runs,
        "--gpus", str(gpus),
    ]
    if max_repeats and int(max_repeats) > 0:
        cmd += ["--max_repeats", str(int(max_repeats))]

    print("\n--- Running pressure test compare ---")
    print(f"[PRESSURE_OUT] {os.path.relpath(pt_out, REPO_ROOT)}")
    print("[CMD] " + " ".join(cmd))

    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    if proc.returncode != 0:
        raise RuntimeError(f"Pressure test compare failed with rc={proc.returncode}")
    print("[OK] Pressure test compare complete.")


# ----------------------------- CLI -----------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Exp2: decoder ablation sweep (+ baseline) + pressure test")

    ap.add_argument("--decoders", nargs="+", required=True, help="Decoder names (e.g., deep_forest mdn_moe)")

    ap.add_argument(
        "--encoders",
        nargs="+",
        default=None,
        help="Optional override. Only allowed: cnn gnn_sef_base. Default: both.",
    )

    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (training seeds per combo)")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed")

    ap.add_argument("--eval_n_per_ber", type=int, default=10, help="Files per BER for evaluation sampling")
    ap.add_argument("--eval_only", action="store_true", help="Only run evaluation (no training) if supported by runner")
    ap.add_argument("--force_eval", action="store_true", help="Force re-evaluation (delete eval artifacts first)")

    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)
    ap.add_argument("--ao_k", type=int, default=None)
    ap.add_argument("--ao_stride", type=int, default=None)

    ap.add_argument("--eval_use_single_file", action="store_true", help="Runner legacy option")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Runner option")

    ap.add_argument("--clean", action="store_true", help="Delete the exp2 output root before running")
    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py)")

    ap.add_argument("--cnn_config", default=None, help="Override base YAML for cnn encoder")
    ap.add_argument("--gnn_config", default=None, help="Override base YAML for gnn_sef_base encoder")

    # Monitor metric override (for callbacks + early stop)
    ap.add_argument(
        "--monitor_metric",
        type=str,
        default="val_total_loss",
        help="Metric to monitor (default: val_total_loss). 'val_loss' will be mapped by runner anyway.",
    )

    # Early stopping pass-through (exp_runner.py default-on)
    ap.add_argument("--no_early_stop", action="store_true",
                    help="If runner supports it, disable early stopping (default is enabled).")
    ap.add_argument("--early_stop_patience", type=int, default=None)
    ap.add_argument("--early_stop_min_delta", type=float, default=None)
    ap.add_argument("--early_stop_restore_best", type=int, default=None)

    # Round-robin knobs (optional pass-through)
    ap.add_argument("--rr_batches_per_turn", type=int, default=None)
    ap.add_argument("--rr_steps_per_epoch", type=int, default=None)
    ap.add_argument("--rr_force_rotate_steps", type=int, default=None)
    ap.add_argument("--rr_shuffle_within_pair", action="store_true")

    # Terminal throttling
    ap.add_argument("--refresh_s", type=float, default=5.0, help="How often to refresh tail output (seconds).")
    ap.add_argument("--tail_lines", type=int, default=80, help="How many log lines to show per refresh.")
    ap.add_argument("--clear_every_s", type=float, default=120.0,
                    help="How often to clear the terminal (seconds). Use 0 to disable.")
    ap.add_argument("--no_live_tail", action="store_true",
                    help="Disable live tail printing; still writes full logs to runner.log.")

    # Pressure test compare
    ap.add_argument("--pressure_test", action="store_true",
                    help="After sweep, run exp2_pressure_test_compare.py on the fresh runs.")
    ap.add_argument("--pressure_test_force", action="store_true",
                    help="Delete the pressure_test output dir (for this batch tag) before running.")
    ap.add_argument("--pressure_test_script", default=None,
                    help="Override path to exp2_pressure_test_compare.py")
    ap.add_argument("--pressure_counts_by_ber", type=str, default="10:100,20:150,30:250,40:300")
    ap.add_argument("--pressure_noise_glob", type=str, default="*.npz")
    ap.add_argument("--pressure_gpus", type=str, default="0",
                    help="CUDA_VISIBLE_DEVICES index string for pressure test script. Use '' for CPU.")
    ap.add_argument("--pressure_max_repeats", type=int, default=0,
                    help="If >0, cap repeats per model in pressure test.")

    # Strictness
    ap.add_argument("--fail_if_missing_weights", action="store_true",
                    help="Fail the sweep if a run finishes without expected artifacts present (decoder-aware).")

    ap.add_argument("--out_root_rel", type=str, default=os.path.join("results","exp2","decoder_sweep"),
                help="Override exp2 output root (relative to repo).")


    return ap.parse_args()


# ----------------------------- main -----------------------------

def main():
    args = parse_args()

    # Fixed encoders by default, but allow explicit subset override.
    if args.encoders is None:
        encoders = ["cnn", "gnn_sef_base"]
    else:
        encoders = [str(x) for x in args.encoders]
        bad = [e for e in encoders if e not in _ALLOWED_ENCODERS]
        if bad:
            raise ValueError(
                f"Unsupported encoders in this decoder sweep: {bad}. "
                f"Allowed encoders are exactly: {sorted(_ALLOWED_ENCODERS)}"
            )

    decoders = [str(x) for x in args.decoders]

    # Always ensure baseline exists:
    if "mlp" not in decoders:
        print("[INFO] Forcing decoder 'mlp' into the sweep to guarantee cnn+mlp baseline.")
        decoders.append("mlp")

    # If pressure test is requested, ensure deep_forest exists (pressure compare expects it)
    if args.pressure_test and ("deep_forest" not in decoders):
        print("[INFO] Pressure test enabled -> forcing decoder 'deep_forest' into the sweep for comparison.")
        decoders.append("deep_forest")

    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    # Forced NEW exp2 out_root
    out_root_rel = args.out_root_rel
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()

    print(f"--- Starting Exp2 Decoder Sweep [Batch: {batch_tag}] ---")
    print(f"Encoders: {encoders} (fixed sweep axis)")
    print(f"Decoders: {decoders} (mlp forced on; deep_forest forced if pressure_test)")
    print(f"Seed: {seed0}")
    print(f"Repeats: {repeats}")
    print(f"Eval n_per_ber: {args.eval_n_per_ber}")
    print(f"Eval only: {bool(args.eval_only)}")
    print(f"Round-robin: ENABLED (passes --round_robin when supported)")
    print(f"Early stopping: {'DISABLED' if args.no_early_stop else 'ENABLED'} (runner default-on)")
    print(f"Monitor metric: {args.monitor_metric} (written to training.monitor + early_stop.monitor in override)")
    print(f"Out root: {out_root_abs} (forced via override: {out_root_rel})")
    print(f"[TAIL] refresh_s={args.refresh_s} tail_lines={args.tail_lines} clear_every_s={args.clear_every_s} live_tail={not args.no_live_tail}")

    if args.clean and os.path.isdir(out_root_abs):
        print(f"[WARN] Cleaning {out_root_abs}...")
        _safe_rm(out_root_abs)
    _ensure_dir(out_root_abs)

    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags")

    # Determine runner base configs for encoders (robust pick-first-existing).
    def _base_config_for_encoder(enc: str) -> str:
        cfg_dir = os.path.join(REPO_ROOT, "experiments", "configs")

        if enc == "cnn":
            if args.cnn_config:
                p = os.path.abspath(args.cnn_config)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"--cnn_config not found: {p}")
                return p

            candidates = [
                os.path.join(cfg_dir, "exp1_cnn.yaml"),
                os.path.join(cfg_dir, "exp1_cnn_attn.yaml"),
                os.path.join(cfg_dir, "exp1.yaml"),
            ]
            pick = _pick_first_existing(candidates)
            if not pick:
                raise FileNotFoundError(f"Could not find a cnn base config. Tried: {candidates}")
            return pick

        if enc == "gnn_sef_base":
            if args.gnn_config:
                p = os.path.abspath(args.gnn_config)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"--gnn_config not found: {p}")
                return p

            # Best-effort: prefer a specifically-named SEF config if present, else fall back.
            candidates = [
                os.path.join(cfg_dir, "exp1_gnn_sef_base.yaml"),
                os.path.join(cfg_dir, "exp1_gnn_attn_swx4_s33.yaml"),
                os.path.join(cfg_dir, "exp1_gnn_w8_base.yaml"),
                os.path.join(cfg_dir, "exp1_gnn.yaml"),
                os.path.join(cfg_dir, "exp1_gnn_attn.yaml"),
            ]
            pick = _pick_first_existing(candidates)
            if not pick:
                raise FileNotFoundError(f"Could not find a gnn_sef_base base config. Tried: {candidates}")
            return pick

        raise ValueError(f"Unexpected encoder: {enc}")

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []
    missing_artifact_runs: List[str] = []

    # Sweep
    for enc in encoders:
        base_cfg = _base_config_for_encoder(enc)
        print(f"[INFO] Base config for encoder '{enc}': {base_cfg}")

        for dec in decoders:
            for r in range(1, repeats + 1):
                seed = seed0 if repeats <= 1 else (seed0 + (r - 1))
                run_name = _build_run_name(enc, dec, seed, r, repeats, eval_only=args.eval_only)

                run_dir = os.path.join(out_root_abs, run_name)
                _ensure_dir(run_dir)

                override = _override_payload(
                    out_root_rel=out_root_rel,
                    run_name=run_name,
                    seed=seed,
                    encoder=enc,
                    decoder=dec,
                    eval_n_per_ber=int(args.eval_n_per_ber) if args.eval_n_per_ber is not None else None,
                    monitor_metric=str(args.monitor_metric),
                )
                override_path = os.path.join(run_dir, "config_override.json")
                _write_json(override_path, override)

                eff_dir = _load_effective_output_dir(run_dir)

                if args.eval_only and not args.force_eval:
                    if _eval_artifacts_match_requested(eff_dir, int(args.eval_n_per_ber)):
                        print(f"\n[SKIP] {run_name} (existing eval matches n_per_ber={args.eval_n_per_ber})")

                        eval_rows = _collect_eval_rows(eff_dir)
                        for row in eval_rows:
                            row["encoder"] = enc
                            row["decoder"] = dec
                            row["repeat"] = r
                            row["seed"] = seed
                            row["run_name"] = run_name
                        all_eval_rows.extend(eval_rows)

                        has_art = _has_required_artifact(eff_dir, dec)

                        manifest_rows.append({
                            "run_name": run_name,
                            "encoder": enc,
                            "decoder": dec,
                            "repeat": r,
                            "seed": seed,
                            "status": "skipped_existing_eval",
                            "seconds": 0.0,
                            "run_dir": eff_dir,
                            "has_artifact": str(bool(has_art)),
                        })
                        continue

                if args.eval_only and args.force_eval:
                    _maybe_delete_eval_artifacts(eff_dir)

                cmd = [
                    python_exe,
                    ri.runner_path,
                    "--config", base_cfg,
                    "--config_override", override_path,
                    "--run_name", run_name,
                ]

                # Round-robin: ENABLE by default when supported
                cmd = _add_round_robin_flag_if_supported(cmd, ri)

                # RR knobs pass-through (optional)
                if args.rr_batches_per_turn is not None and _runner_supports(ri, "--rr_batches_per_turn"):
                    cmd += ["--rr_batches_per_turn", str(int(args.rr_batches_per_turn))]
                if args.rr_steps_per_epoch is not None and _runner_supports(ri, "--rr_steps_per_epoch"):
                    cmd += ["--rr_steps_per_epoch", str(int(args.rr_steps_per_epoch))]
                if args.rr_force_rotate_steps is not None and _runner_supports(ri, "--rr_force_rotate_steps"):
                    cmd += ["--rr_force_rotate_steps", str(int(args.rr_force_rotate_steps))]
                if args.rr_shuffle_within_pair and _runner_supports(ri, "--rr_shuffle_within_pair"):
                    cmd += ["--rr_shuffle_within_pair"]

                # Pass-through runner CLI flags when supported
                if args.ao_k is not None and _runner_supports(ri, "--ao_k"):
                    cmd += ["--ao_k", str(int(args.ao_k))]
                if args.ao_stride is not None and _runner_supports(ri, "--ao_stride"):
                    cmd += ["--ao_stride", str(int(args.ao_stride))]

                if args.epochs is not None and _runner_supports(ri, "--epochs"):
                    cmd += ["--epochs", str(int(args.epochs))]
                if args.batch_size is not None and _runner_supports(ri, "--batch_size"):
                    cmd += ["--batch_size", str(int(args.batch_size))]
                if args.max_train_windows is not None and _runner_supports(ri, "--max_train_windows"):
                    cmd += ["--max_train_windows", str(int(args.max_train_windows))]

                if args.eval_n_per_ber is not None and _runner_supports(ri, "--eval_n_per_ber"):
                    cmd += ["--eval_n_per_ber", str(int(args.eval_n_per_ber))]

                if args.eval_use_single_file and _runner_supports(ri, "--eval_use_single_file"):
                    cmd += ["--eval_use_single_file"]
                if args.eval_save_bits_npz and _runner_supports(ri, "--eval_save_bits_npz"):
                    cmd += ["--eval_save_bits_npz"]

                # Early stop pass-through (runner default-on)
                if args.no_early_stop and _runner_supports(ri, "--no_early_stop"):
                    cmd += ["--no_early_stop"]
                if args.early_stop_patience is not None and _runner_supports(ri, "--early_stop_patience"):
                    cmd += ["--early_stop_patience", str(int(args.early_stop_patience))]
                if args.early_stop_min_delta is not None and _runner_supports(ri, "--early_stop_min_delta"):
                    cmd += ["--early_stop_min_delta", str(float(args.early_stop_min_delta))]
                if args.early_stop_restore_best is not None and _runner_supports(ri, "--early_stop_restore_best"):
                    cmd += ["--early_stop_restore_best", str(int(args.early_stop_restore_best))]

                # Always pass early_stop_monitor when supported, matching monitor_metric
                if _runner_supports(ri, "--early_stop_monitor"):
                    cmd += ["--early_stop_monitor", str(args.monitor_metric)]

                if args.eval_only:
                    if _runner_supports(ri, "--eval_only"):
                        cmd += ["--eval_only"]
                    else:
                        print(f"\n[WARN] --eval_only requested but runner does not support it. Running train+eval for {run_name}.")

                mode = "EVAL_ONLY" if args.eval_only else "TRAIN_EVAL"
                print(f"\n[RUN:{mode}] {run_name} (encoder={enc}, decoder={dec})")
                print("[CMD] " + " ".join(cmd))
                print(f"[LOG] {os.path.relpath(os.path.join(run_dir, 'runner.log'), REPO_ROOT)}")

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
                    )
                except subprocess.CalledProcessError as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")
                except Exception as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")

                eff_dir = _load_effective_output_dir(run_dir)

                # Artifact existence check (decoder-aware)
                has_art = _has_required_artifact(eff_dir, dec)
                if not has_art:
                    msg = f"[WARN] Missing expected artifact(s) for run={run_name} decoder={dec} at {eff_dir}"
                    print(msg)
                    pats = _expected_artifact_patterns(dec)
                    print(f"[DEBUG] Expected patterns for decoder '{dec}': {pats}")
                    _print_tree(eff_dir, max_files=120)
                    _debug_log_save_lines(run_dir, max_lines=160)
                    if args.fail_if_missing_weights and status == "ok":
                        status = "missing_artifact"
                        missing_artifact_runs.append(f"{run_name} -> {eff_dir}")

                # Collect eval rows if present
                eval_rows = _collect_eval_rows(eff_dir)
                for row in eval_rows:
                    row["encoder"] = enc
                    row["decoder"] = dec
                    row["repeat"] = r
                    row["seed"] = seed
                    row["run_name"] = run_name
                all_eval_rows.extend(eval_rows)

                manifest_rows.append({
                    "run_name": run_name,
                    "encoder": enc,
                    "decoder": dec,
                    "repeat": r,
                    "seed": seed,
                    "status": status,
                    "seconds": float(seconds),
                    "run_dir": eff_dir,
                    "has_artifact": str(bool(has_art)),
                })

    # Save manifest + summaries
    print("\n--- Saving Exp2 manifests / summaries ---")
    manifest_path = os.path.join(out_root_abs, "run_manifest.csv")
    _csv_write_rows(
        manifest_path,
        manifest_rows,
        fieldnames=["run_name", "encoder", "decoder", "repeat", "seed", "status", "seconds", "run_dir", "has_artifact"],
    )
    print(f"[SAVED] {manifest_path}")

    if not all_eval_rows:
        print("[WARN] No eval_per_file rows collected. No summaries written.")
        if args.fail_if_missing_weights and missing_artifact_runs:
            msg = (
                "One or more runs finished without expected artifacts:\n  - "
                + "\n  - ".join(missing_artifact_runs)
                + "\n\nFailing because --fail_if_missing_weights was set."
            )
            raise RuntimeError(msg)
        print("[OK] Exp2 complete.")
        return

    per_file_runs_path = os.path.join(out_root_abs, "summary_per_file_runs.csv")
    base_cols = ["encoder", "decoder", "repeat", "seed", "run_name", "bootstrap", "file", "ber", "rmse", "mae", "samples"]
    fixed_rows = [{k: r.get(k, "") for k in base_cols} for r in all_eval_rows]
    _csv_write_rows(per_file_runs_path, fixed_rows, fieldnames=base_cols)
    print(f"[SAVED] {per_file_runs_path}")

    summary_per_ber, summary_overall = _summarize([
        {"encoder": r.get("encoder", ""), "decoder": r.get("decoder", ""), "ber": r.get("ber", ""), "rmse": r.get("rmse", "")}
        for r in all_eval_rows
    ])

    per_ber_path = os.path.join(out_root_abs, "summary_per_ber.csv")
    _csv_write_rows(per_ber_path, summary_per_ber, fieldnames=["encoder", "decoder", "ber", "mean", "std", "count"])
    print(f"[SAVED] {per_ber_path}")

    overall_path = os.path.join(out_root_abs, "summary_overall.csv")
    _csv_write_rows(
        overall_path,
        summary_overall,
        fieldnames=["encoder", "decoder", "overall_mean", "overall_std", "overall_count", "mean_of_ber_means"],
    )
    print(f"[SAVED] {overall_path}")

    print("\n[SUMMARY] Per-BER RMSE (mean ± std):")
    print(" encoder        decoder  ber     mean      std  count")
    for row in summary_per_ber:
        print(
            f"{row['encoder']:>8} {row['decoder']:>13} {int(row['ber']):>4} "
            f"{float(row['mean']):>8.6f} {float(row['std']):>8.6f} {int(row['count']):>6}"
        )

    print("\n[SUMMARY] Overall RMSE across all evaluated files:")
    print(" encoder        decoder  overall_mean  overall_std  overall_count  mean_of_ber_means")
    for row in summary_overall:
        print(
            f"{row['encoder']:>8} {row['decoder']:>13} "
            f"{float(row['overall_mean']):>12.6f} {float(row['overall_std']):>11.6f} "
            f"{int(row['overall_count']):>13} {float(row['mean_of_ber_means']):>17.6f}"
        )

    # Pressure test compare (optional)
    if args.pressure_test:
        script_path = _detect_pressure_test_script(args.pressure_test_script)
        _run_pressure_test_compare(
            python_exe=python_exe,
            script_path=script_path,
            out_root_abs=out_root_abs,
            batch_tag=batch_tag,
            counts_by_ber=str(args.pressure_counts_by_ber),
            noise_glob=str(args.pressure_noise_glob),
            gpus=str(args.pressure_gpus),
            max_repeats=int(args.pressure_max_repeats),
            force=bool(args.pressure_test_force),
            gnn_encoder_name="gnn_sef_base",
        )

    # Fail at end if requested
    if args.fail_if_missing_weights and missing_artifact_runs:
        msg = (
            "One or more runs finished without expected artifacts:\n  - "
            + "\n  - ".join(missing_artifact_runs)
            + "\n\nFailing because --fail_if_missing_weights was set."
        )
        raise RuntimeError(msg)

    print("\n[OK] Exp2 complete.")


if __name__ == "__main__":
    main()
