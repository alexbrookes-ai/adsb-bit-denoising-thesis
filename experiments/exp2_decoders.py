#!/usr/bin/env python3
"""
experiments/exp2_decoders.py
----------------------------------------------------------------------
Experiment 2: Decoder ablations using a FIXED temporal encoder:
  - temporal_chain_dilated_attn_depth4_attn

UPDATED DROP-IN (2026-02-10, rev J)

This revision adds MoE/MDN blow-up prevention rails (recommended for mdn_moe):
- New CLI: --moe_safe (enables safety rails only for decoders whose name contains "moe" or "mdn")
- Optimizer rails: LR override, global grad clipnorm, optional LR warmup steps
- Numeric rails: MDN sigma floor/cap, stable mixture math flags, eps clamps
- Gating rails: temperature init->final anneal, entropy/load-balance regularizer weight
- Optional per-sample loss clip "seatbelt"

Also keeps prior rev I safety:
- Caps train/val files per BER (defaults train=128, val=32) to avoid memcg OOM
- RMSE recon loss, STANDARD trainer
- Forced multi-file evaluation
- Example bit plots after eval
- Uses: data/Clean and data/Train_Validation.

NOTE:
This script mirrors MoE/MDN keys across multiple likely schema locations to survive
config schema drift. Your model/runner will ignore unknown keys safely.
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

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required for exp2_decoders bit plots") from e

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise RuntimeError("matplotlib is required for exp2_decoders bit plots") from e


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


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
    cur = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    cur[keys[-1]] = value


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
        raise FileNotFoundError(
            "experiments/exp_runner.py not found. This exp2 script requires exp_runner.py."
        )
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


def _as_Tx32(arr: np.ndarray) -> Optional[np.ndarray]:
    if not isinstance(arr, np.ndarray):
        return None
    if arr.ndim == 2 and arr.shape[1] == 32:
        return arr
    if arr.ndim == 3 and arr.shape[-1] == 32:
        return arr[0]
    return None


def _save_bitview_png(*, tx32: np.ndarray, out_png: str, title: str) -> None:
    _ensure_dir(os.path.dirname(out_png))
    img = tx32.T
    img = img[::-1, :]
    plt.figure(figsize=(12, 4))
    plt.imshow(img, aspect="auto", interpolation="nearest")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("bit (31→0)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def _rank_npz_name(fn: str) -> int:
    f = fn.lower()
    if "eval_bits" in f:
        return 0
    if "eval" in f and "bit" in f:
        return 1
    if "bits" in f:
        return 2
    return 9


def _pick_npz_candidates(out_dir: str, recursive: bool = True) -> List[str]:
    hits: List[str] = []
    if recursive:
        for dp, _, fns in os.walk(out_dir):
            for fn in fns:
                if fn.endswith(".npz"):
                    hits.append(os.path.join(dp, fn))
    else:
        try:
            for fn in os.listdir(out_dir):
                if fn.endswith(".npz"):
                    hits.append(os.path.join(out_dir, fn))
        except Exception:
            return []

    hits = sorted(set(hits), key=lambda p: (_rank_npz_name(os.path.basename(p)), os.path.basename(p)))
    return hits


def _make_example_bit_plots(
    out_dir: str,
    *,
    max_npz: int = 2,
    max_arrays: int = 6,
) -> List[str]:
    created: List[str] = []
    cand = _pick_npz_candidates(out_dir, recursive=True)
    if not cand:
        return created

    plot_dir = os.path.join(out_dir, "tmp_bit_plots")
    _ensure_dir(plot_dir)

    used_npz = 0
    used_arrays = 0

    for npz_path in cand:
        if used_npz >= int(max_npz) or used_arrays >= int(max_arrays):
            break
        try:
            data = np.load(npz_path, allow_pickle=False)
        except Exception:
            continue

        keys = list(data.keys())
        if not keys:
            continue

        def _k_rank(k: str) -> int:
            kk = k.lower()
            if "noisy" in kk:
                return 0
            if "clean" in kk or "target" in kk:
                return 1
            if "pred" in kk:
                return 2
            if "prob" in kk or kk.startswith("p_"):
                return 3
            return 9

        keys = sorted(keys, key=_k_rank)

        any_plotted = False
        for k in keys:
            if used_arrays >= int(max_arrays):
                break
            try:
                arr = data[k]
            except Exception:
                continue
            if not isinstance(arr, np.ndarray):
                continue
            tx32 = _as_Tx32(arr)
            if tx32 is None:
                continue

            base = os.path.basename(npz_path).replace(".npz", "")
            safe_k = "".join([c if (c.isalnum() or c in ("_", "-")) else "_" for c in str(k)])[:60]
            out_png = os.path.join(plot_dir, f"{base}__{safe_k}.png")
            title = f"{os.path.basename(npz_path)} :: {k}  (T={tx32.shape[0]})"

            try:
                _save_bitview_png(tx32=tx32, out_png=out_png, title=title)
                created.append(out_png)
                used_arrays += 1
                any_plotted = True
            except Exception:
                continue

        if any_plotted:
            used_npz += 1

    return created


_DEFAULT_ENCODER = "temporal_chain_dilated_attn_depth4_attn"
_ALLOWED_ENCODERS = {"cnn", _DEFAULT_ENCODER}


def _build_run_name(
    encoder: str,
    decoder: str,
    seed: int,
    repeat_idx: Optional[int],
    repeats: int,
    eval_only: bool,
) -> str:
    if repeats <= 1 or repeat_idx is None:
        return f"exp2_{encoder}_{decoder}_s{seed}"
    return f"exp2_{encoder}_{decoder}_r{repeat_idx}_s{seed}"


def _inject_monitor_override(payload: dict, monitor: str) -> None:
    _deep_set(payload, ["training", "monitor"], monitor)
    _deep_set(payload, ["early_stop", "monitor"], monitor)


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


def _force_multi_file_train(payload: dict, train_files_per_ber: int, val_files_per_ber: int) -> None:
    """
    Force training/validation file caps per BER bucket.

    IMPORTANT:
      - Setting <= 0 means "ALL files per BER bucket" (can memcg-OOM).
      - Use sane caps (e.g., 128/32) under k8s/container memory limits.
    """
    tcap = int(train_files_per_ber)
    vcap = int(val_files_per_ber)

    payload.setdefault("training", {})
    tr = payload["training"]
    if isinstance(tr, dict):
        # primary keys
        tr["train_files_per_ber"] = tcap
        tr["val_files_per_ber"] = vcap

        # aliases often seen in configs/runners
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


# -------------------------------
# MoE/MDN Blow-up prevention rails
# -------------------------------
def _looks_like_moe_or_mdn(decoder: str) -> bool:
    d = str(decoder).lower()
    return ("moe" in d) or ("mdn" in d) or ("mixture" in d)


def _force_moe_mdn_stability(
    payload: dict,
    decoder: str,
    *,
    lr: float,
    clipnorm: float,
    sigma_min: float,
    sigma_max: float,
    gate_temp: float,
    gate_temp_final: float,
    gate_temp_anneal_steps: int,
    gate_entropy_weight: float,
    loss_clip: float,
    lr_warmup_steps: int,
) -> None:
    """
    Sweep-level safety rails for MoE/MDN decoders to prevent NaN/Inf blow-ups.
    Mirrors keys into multiple likely schema locations to survive drift.
    """
    if not _looks_like_moe_or_mdn(decoder):
        return

    # -------------------------
    # Optimizer / training rails
    # -------------------------
    payload.setdefault("training", {})
    tr = payload["training"] if isinstance(payload["training"], dict) else {}
    payload["training"] = tr

    # LR override + clipnorm
    tr["learning_rate"] = float(lr)
    tr["lr"] = float(lr)
    tr["clipnorm"] = float(clipnorm)
    tr["grad_clipnorm"] = float(clipnorm)
    tr["gradient_clipnorm"] = float(clipnorm)

    # common top-level aliases
    payload["learning_rate"] = float(lr)
    payload["lr"] = float(lr)
    payload["clipnorm"] = float(clipnorm)

    tr.setdefault("optimizer", {})
    if isinstance(tr["optimizer"], dict):
        tr["optimizer"].setdefault("type", "adam")
        tr["optimizer"]["lr"] = float(lr)
        tr["optimizer"]["learning_rate"] = float(lr)
        tr["optimizer"]["clipnorm"] = float(clipnorm)

    payload.setdefault("optimizer", {})
    if isinstance(payload["optimizer"], dict):
        payload["optimizer"]["lr"] = float(lr)
        payload["optimizer"]["learning_rate"] = float(lr)
        payload["optimizer"]["clipnorm"] = float(clipnorm)

    # Warmup keys (harmless if runner ignores)
    if int(lr_warmup_steps) > 0:
        tr.setdefault("lr_schedule", {})
        if isinstance(tr["lr_schedule"], dict):
            tr["lr_schedule"]["warmup_steps"] = int(lr_warmup_steps)
            tr["lr_schedule"].setdefault("type", "linear_warmup")
        if isinstance(payload.get("optimizer", None), dict):
            payload["optimizer"]["warmup_steps"] = int(lr_warmup_steps)

    # Loss clipping as a seatbelt
    if float(loss_clip) and float(loss_clip) > 0:
        tr["loss_clip"] = float(loss_clip)
        payload["loss_clip"] = float(loss_clip)
        payload.setdefault("loss", {})
        if isinstance(payload["loss"], dict):
            payload["loss"]["clip"] = float(loss_clip)
            payload["loss"]["loss_clip"] = float(loss_clip)

    # -------------------------
    # MDN / MoE numeric safety
    # -------------------------
    # Many possible schema locations; set all.
    mdn_targets = [
        ["decoder", "mdn"],
        ["decoder", "params", "mdn"],
        ["decoder", "mdn_params"],
        ["model", "decoder", "mdn"],
        ["mdn"],
    ]
    for base in mdn_targets:
        _deep_set(payload, base + ["sigma_min"], float(sigma_min))
        _deep_set(payload, base + ["sigma_floor"], float(sigma_min))
        _deep_set(payload, base + ["sigma_max"], float(sigma_max))
        _deep_set(payload, base + ["sigma_cap"], float(sigma_max))

        # Encourage stable mixture math
        _deep_set(payload, base + ["stable_logsumexp"], True)
        _deep_set(payload, base + ["use_logsumexp"], True)
        _deep_set(payload, base + ["safe_log_prob"], True)
        _deep_set(payload, base + ["eps"], 1e-8)

        # If implementation supports clamping log_sigma directly
        _deep_set(payload, base + ["clamp_log_sigma"], True)
        _deep_set(payload, base + ["log_sigma_min"], float(np.log(max(float(sigma_min), 1e-12))))
        # ensure log_sigma_max > log_sigma_min
        _deep_set(payload, base + ["log_sigma_max"], float(np.log(max(float(sigma_max), float(sigma_min) * 2.0))))

    moe_targets = [
        ["decoder", "moe"],
        ["decoder", "params", "moe"],
        ["model", "decoder", "moe"],
        ["moe"],
        ["gating"],
    ]
    for base in moe_targets:
        _deep_set(payload, base + ["temperature"], float(gate_temp))
        _deep_set(payload, base + ["temp_init"], float(gate_temp))
        _deep_set(payload, base + ["temp_final"], float(gate_temp_final))
        _deep_set(payload, base + ["temp_anneal_steps"], int(gate_temp_anneal_steps))

        # Encourage balanced routing early
        _deep_set(payload, base + ["entropy_weight"], float(gate_entropy_weight))
        _deep_set(payload, base + ["load_balance_weight"], float(gate_entropy_weight))
        _deep_set(payload, base + ["router_z_loss"], float(gate_entropy_weight))


def _override_payload(
    out_root_rel: str,
    run_name: str,
    seed: int,
    encoder: str,
    decoder: str,
    eval_n_per_ber: Optional[int],
    *,
    monitor_metric: str,
    train_files_per_ber: int,
    val_files_per_ber: int,
    # MoE/MDN safety flags
    moe_safe: bool,
    moe_lr: float,
    moe_clipnorm: float,
    mdn_sigma_min: float,
    mdn_sigma_max: float,
    gate_temp: float,
    gate_temp_final: float,
    gate_temp_anneal_steps: int,
    gate_entropy_weight: float,
    loss_clip: float,
    lr_warmup_steps: int,
) -> dict:
    output_dir_rel = os.path.join(out_root_rel, run_name)

    payload = {
        "seed": int(seed),
        "paths": {
            "out_root": out_root_rel,
            "output_dir": output_dir_rel,
            "clean_dir": os.path.join("data", "Clean"),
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
    _force_rmse_everywhere(payload)
    _force_standard_trainer(payload)

    # Critical: cap train/val files per BER to avoid memcg OOM
    _force_multi_file_train(payload, train_files_per_ber=int(train_files_per_ber), val_files_per_ber=int(val_files_per_ber))

    # eval multi-file + mirror aliases
    _force_multi_file_eval(payload, eval_n_per_ber=eval_n_per_ber)

    # MoE/MDN blow-up prevention rails
    if bool(moe_safe):
        _force_moe_mdn_stability(
            payload,
            decoder=str(decoder),
            lr=float(moe_lr),
            clipnorm=float(moe_clipnorm),
            sigma_min=float(mdn_sigma_min),
            sigma_max=float(mdn_sigma_max),
            gate_temp=float(gate_temp),
            gate_temp_final=float(gate_temp_final),
            gate_temp_anneal_steps=int(gate_temp_anneal_steps),
            gate_entropy_weight=float(gate_entropy_weight),
            loss_clip=float(loss_clip),
            lr_warmup_steps=int(lr_warmup_steps),
        )

    if str(encoder) == _DEFAULT_ENCODER:
        _inject_temporal_chain_dilated_depth4_attn_knobs(payload)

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


def parse_args():
    ap = argparse.ArgumentParser(description="Exp2: decoder ablation sweep (temporal encoder)")

    ap.add_argument("--decoders", nargs="+", required=True, help="Decoder names (e.g., deep_forest mdn_moe)")
    ap.add_argument(
        "--encoders",
        nargs="+",
        default=None,
        help=f"Allowed: cnn {_DEFAULT_ENCODER}. Default: [{_DEFAULT_ENCODER}]",
    )

    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed")

    ap.add_argument("--eval_n_per_ber", type=int, default=10, help="Files per BER for evaluation sampling")
    ap.add_argument("--eval_only", action="store_true", help="Only run evaluation if supported by runner")
    ap.add_argument("--force_eval", action="store_true", help="Force re-evaluation (delete eval artifacts first)")

    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)

    # Caps to avoid memcg OOM; set 0 for ALL (not recommended)
    ap.add_argument("--train_files_per_ber", type=int, default=128,
                    help="Train files per BER bucket. 0 means ALL (may OOM under memcg). Default: 128")
    ap.add_argument("--val_files_per_ber", type=int, default=32,
                    help="Val files per BER bucket. 0 means ALL (may OOM under memcg). Default: 32")

    ap.add_argument("--clean", action="store_true", help="Delete the exp2 output root before running")
    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py)")
    ap.add_argument("--gpus", type=str, default="0", help="Pass-through to runner if supported.")

    ap.add_argument("--monitor_metric", type=str, default="val_reconstruction_loss")

    ap.add_argument("--no_early_stop", action="store_true")
    ap.add_argument("--early_stop_patience", type=int, default=None)
    ap.add_argument("--early_stop_min_delta", type=float, default=None)
    ap.add_argument("--early_stop_restore_best", type=int, default=None)

    ap.add_argument("--no_bit_plots", action="store_true")
    ap.add_argument("--bit_plots_max_npz", type=int, default=2)
    ap.add_argument("--bit_plots_max_arrays", type=int, default=6)

    ap.add_argument("--refresh_s", type=float, default=5.0)
    ap.add_argument("--tail_lines", type=int, default=80)
    ap.add_argument("--clear_every_s", type=float, default=120.0)
    ap.add_argument("--no_live_tail", action="store_true")

    ap.add_argument("--fail_if_missing_weights", action="store_true")

    ap.add_argument("--out_root_rel", type=str, default=os.path.join("results", "exp2", "decoder_sweep"))

    ap.add_argument("--cnn_config", default=None)
    ap.add_argument("--temporal_config", default=None)

    # -------------------------
    # MoE / MDN safety controls
    # -------------------------
    ap.add_argument("--moe_safe", action="store_true",
                    help="Enable MoE/MDN stability rails (applies only to decoders containing 'moe' or 'mdn').")
    ap.add_argument("--moe_lr", type=float, default=3e-4,
                    help="Learning rate override for MoE/MDN decoders. Default: 3e-4")
    ap.add_argument("--moe_clipnorm", type=float, default=1.0,
                    help="Global grad clipnorm for MoE/MDN decoders. Default: 1.0")
    ap.add_argument("--mdn_sigma_min", type=float, default=1e-3,
                    help="MDN sigma floor. Default: 1e-3")
    ap.add_argument("--mdn_sigma_max", type=float, default=10.0,
                    help="MDN sigma cap. Default: 10.0")
    ap.add_argument("--gate_temp", type=float, default=2.0,
                    help="Gate temperature init. Default: 2.0")
    ap.add_argument("--gate_temp_final", type=float, default=1.0,
                    help="Gate temperature final. Default: 1.0")
    ap.add_argument("--gate_temp_anneal_steps", type=int, default=20000,
                    help="Gate temperature anneal steps. Default: 20000")
    ap.add_argument("--gate_entropy_weight", type=float, default=1e-3,
                    help="Entropy/load-balance regularizer weight. Default: 1e-3")
    ap.add_argument("--loss_clip", type=float, default=200.0,
                    help="Per-sample loss clip for MoE/MDN. 0 disables. Default: 200")
    ap.add_argument("--lr_warmup_steps", type=int, default=2000,
                    help="LR warmup steps for MoE/MDN. 0 disables. Default: 2000")

    return ap.parse_args()


def main():
    args = parse_args()

    encoders = [_DEFAULT_ENCODER] if args.encoders is None else [str(x) for x in args.encoders]
    bad = [e for e in encoders if e not in _ALLOWED_ENCODERS]
    if bad:
        raise ValueError(f"Unsupported encoders: {bad}. Allowed: {sorted(_ALLOWED_ENCODERS)}")

    decoders = [str(x) for x in args.decoders]
    if "mlp" not in decoders:
        print("[INFO] Forcing decoder 'mlp' into the sweep to guarantee baseline.")
        decoders.append("mlp")

    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    out_root_rel = args.out_root_rel
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()
    bit_plots_enabled = not bool(args.no_bit_plots)

    print(f"--- Starting Exp2 Decoder Sweep [Batch: {batch_tag}] ---")
    print(f"Encoders: {encoders}")
    print(f"Decoders: {decoders}")
    print(f"Seed: {seed0} | Repeats: {repeats}")
    print(f"Eval n_per_ber: {args.eval_n_per_ber}")
    print(f"TRAIN caps per BER: train_files_per_ber={args.train_files_per_ber}, val_files_per_ber={args.val_files_per_ber}")
    print("EVAL: forced multi-file per BER (single-file disabled)")
    print(f"Out root: {out_root_abs}")
    if args.moe_safe:
        print("[MOE_SAFE] enabled:",
              f"lr={args.moe_lr} clipnorm={args.moe_clipnorm} sigma=[{args.mdn_sigma_min},{args.mdn_sigma_max}]",
              f"gate_temp={args.gate_temp}->{args.gate_temp_final} @ {args.gate_temp_anneal_steps} steps",
              f"entropy_w={args.gate_entropy_weight} loss_clip={args.loss_clip} warmup={args.lr_warmup_steps}")

    if args.clean and os.path.isdir(out_root_abs):
        print(f"[WARN] Cleaning {out_root_abs}...")
        _safe_rm(out_root_abs)
    _ensure_dir(out_root_abs)

    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags")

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

        if enc == _DEFAULT_ENCODER:
            if args.temporal_config:
                p = os.path.abspath(args.temporal_config)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"--temporal_config not found: {p}")
                return p

            candidates = [
                os.path.join(cfg_dir, "exp1_gnn_temporal32_base_attn.yaml"),
                os.path.join(cfg_dir, "exp1_gnn_temporal32_base.yaml"),
                os.path.join(cfg_dir, "exp1_gnn_temporal32.yaml"),
                os.path.join(cfg_dir, "exp1_temporal32.yaml"),
                os.path.join(cfg_dir, "exp1_gnn.yaml"),
            ]
            pick = _pick_first_existing(candidates)
            if not pick:
                raise FileNotFoundError(f"Could not find a temporal base config. Tried: {candidates}")
            return pick

        raise ValueError(f"Unexpected encoder: {enc}")

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []
    missing_artifact_runs: List[str] = []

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
                    train_files_per_ber=int(args.train_files_per_ber),
                    val_files_per_ber=int(args.val_files_per_ber),
                    moe_safe=bool(args.moe_safe),
                    moe_lr=float(args.moe_lr),
                    moe_clipnorm=float(args.moe_clipnorm),
                    mdn_sigma_min=float(args.mdn_sigma_min),
                    mdn_sigma_max=float(args.mdn_sigma_max),
                    gate_temp=float(args.gate_temp),
                    gate_temp_final=float(args.gate_temp_final),
                    gate_temp_anneal_steps=int(args.gate_temp_anneal_steps),
                    gate_entropy_weight=float(args.gate_entropy_weight),
                    loss_clip=float(args.loss_clip),
                    lr_warmup_steps=int(args.lr_warmup_steps),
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

                if args.no_early_stop and _runner_supports(ri, "--no_early_stop"):
                    cmd += ["--no_early_stop"]
                if args.early_stop_patience is not None and _runner_supports(ri, "--early_stop_patience"):
                    cmd += ["--early_stop_patience", str(int(args.early_stop_patience))]
                if args.early_stop_min_delta is not None and _runner_supports(ri, "--early_stop_min_delta"):
                    cmd += ["--early_stop_min_delta", str(float(args.early_stop_min_delta))]
                if args.early_stop_restore_best is not None and _runner_supports(ri, "--early_stop_restore_best"):
                    cmd += ["--early_stop_restore_best", str(int(args.early_stop_restore_best))]

                if _runner_supports(ri, "--early_stop_monitor"):
                    cmd += ["--early_stop_monitor", str(args.monitor_metric)]

                if args.eval_only and _runner_supports(ri, "--eval_only"):
                    cmd += ["--eval_only"]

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

                has_art = _has_required_artifact(eff_dir, dec)
                if not has_art:
                    print(f"[WARN] Missing expected artifact(s) for run={run_name} decoder={dec} at {eff_dir}")
                    print(f"[DEBUG] Expected patterns: {_expected_artifact_patterns(dec)}")
                    _print_tree(eff_dir, max_files=120)
                    _debug_log_save_lines(run_dir, max_lines=160)
                    if args.fail_if_missing_weights and status == "ok":
                        status = "missing_artifact"
                        missing_artifact_runs.append(f"{run_name} -> {eff_dir}")

                eval_rows = _collect_eval_rows(eff_dir)
                for row in eval_rows:
                    row["encoder"] = enc
                    row["decoder"] = dec
                    row["repeat"] = r
                    row["seed"] = seed
                    row["run_name"] = run_name
                all_eval_rows.extend(eval_rows)

                if bit_plots_enabled and status == "ok":
                    bit_pngs: List[str] = []
                    try:
                        bit_pngs = _make_example_bit_plots(
                            eff_dir,
                            max_npz=int(args.bit_plots_max_npz),
                            max_arrays=int(args.bit_plots_max_arrays),
                        )
                    except Exception:
                        bit_pngs = []
                    if bit_pngs:
                        print(f"[BITPLOTS] {run_name}:")
                        for p in bit_pngs[:12]:
                            print(f"  {p}")
                    else:
                        print(f"[BITPLOTS] {run_name}: no (T,32)/(N,T,32) arrays found in npz artifacts")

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
            raise RuntimeError(
                "Runs finished without expected artifacts:\n  - " + "\n  - ".join(missing_artifact_runs)
            )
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

    if args.fail_if_missing_weights and missing_artifact_runs:
        raise RuntimeError(
            "Runs finished without expected artifacts:\n  - " + "\n  - ".join(missing_artifact_runs)
        )

    print("\n[OK] Exp2 complete.")


if __name__ == "__main__":
    main()
