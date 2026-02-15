#!/usr/bin/env python3
"""
experiments/exp4_ber_train_specialization.py
----------------------------------------------------------------------
Experiment 4: Training distribution ablation (generalist vs BER-specialists)
(ROBUST DROP-IN, 2026-02-14)  [UPDATED 2026-02-14 rev B: fixed model combo + training-only changes]

WHAT THIS SCRIPT ENFORCES (per your requirement):
- Model combo is FIXED to the same high-ROI combo used previously:
    encoder = temporal_chain_dilated_attn_depth4_attn   (default)
    latent  = z_denoiser_mlp
    decoder = deep_forest
- The ONLY thing that differs across runs is the TRAINING DISTRIBUTION:
    baseline: train on [10,20,30,40]
    specialists: train on [10] (and/or [20],[30],[40] depending on specialize_bers)
  Evaluation is the same for all runs (eval_bers fixed).

Robustness retained:
- Uses exp_runner.py as subprocess (process isolation).
- Forces RMSE loss + stratified multi-file eval.
- Forces STANDARD trainer (no round-robin, no hard mining).
- Best-effort disables adjacency everywhere (+ optional runner CLI flag if supported) to avoid adj_in mismatch.
- Example bit plots generated from exported eval .npz artifacts (prediction/prob flipped ONLY) if runner supports export.

NOTE:
- This script *does not* modify the model beyond what’s necessary to lock the combo and set training bers.
- It will try to pass --eval_save_bits_npz if the runner supports it; otherwise it still runs, just no bitplots.

"""

from __future__ import annotations

import os
import sys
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

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required for bit plots") from e

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as e:
    raise RuntimeError("matplotlib is required for bit plots") from e


# ----------------------------- paths -----------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ----------------------------- fixed model combo -----------------------------
_DEFAULT_ENCODER = "temporal_chain_dilated_attn_depth4_attn"
_FIXED_DECODER = "deep_forest"
_FIXED_LATENT = "z_denoiser_mlp"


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


# ----------------------------- bit plots (same behavior as Exp3/Exp4-A) -----------------------------
def _unpack_u32_to_Tx32(u32: np.ndarray) -> np.ndarray:
    u = np.asarray(u32, dtype=np.uint32).reshape(-1)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)
    return bits


def _as_Tx32(arr: np.ndarray) -> Optional[np.ndarray]:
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


def _save_bitview_png(*, tx32: np.ndarray, out_png: str, title: str, flip_bits_axis: bool) -> None:
    _ensure_dir(os.path.dirname(out_png))
    img = tx32.T  # (32,T)
    if flip_bits_axis:
        img = img[::-1, :]  # show bit31 at top
    plt.figure(figsize=(12, 4))
    plt.imshow(img, aspect="auto", interpolation="nearest")
    plt.title(title)
    plt.xlabel("time")
    plt.ylabel("bit axis")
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
    max_arrays: int = 6,
) -> List[str]:
    created: List[str] = []
    cand = _pick_npz_candidates(out_dir)
    if not cand:
        print(f"[BITPLOTS][INFO] No .npz files found in {out_dir}")
        print(f"[BITPLOTS][INFO] Runner may not export eval bits; if supported, pass --eval_save_bits_npz")
        return created

    plot_dir = os.path.join(out_dir, "tmp_bit_plots")
    _ensure_dir(plot_dir)

    used_npz = 0
    used_arrays = 0
    debug_printed = False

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

            kk = str(k).lower()
            flip_bits_axis = True
            # Critical behavior: flip ONLY prediction/prob differently to fix upside-down prediction artifacts.
            if ("pred" in kk) or ("prob" in kk) or kk.startswith("p_"):
                flip_bits_axis = False

            title = f"{os.path.basename(npz_path)} :: {k}  (T={tx32.shape[0]})"
            try:
                _save_bitview_png(tx32=tx32, out_png=out_png, title=title, flip_bits_axis=flip_bits_axis)
                created.append(out_png)
                used_arrays += 1
                any_plotted = True
            except Exception:
                continue

        if not any_plotted and not debug_printed:
            try:
                print(f"[BITPLOTS][DEBUG] No plottable arrays in: {os.path.basename(npz_path)}")
                for k in keys[:30]:
                    try:
                        a = data[k]
                        if isinstance(a, np.ndarray):
                            print(f"  key={k} shape={a.shape} dtype={a.dtype}")
                        else:
                            print(f"  key={k} type={type(a)}")
                    except Exception:
                        pass
            except Exception:
                pass
            debug_printed = True

        if any_plotted:
            used_npz += 1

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


# ----------------------------- override injection (fixed combo + training-only changes) -----------------------------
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

        # FIXED combo
        "encoder": {"type": str(encoder)},
        "decoder": {"type": str(decoder)},
        "model": {
            "encoder": str(encoder),
            "decoder": str(decoder),
            "encoder_type": str(encoder),
            "decoder_type": str(decoder),
            "latent_variant": "z_denoiser_mlp",
            "prior_type": "kl",
        },
    }

    _inject_monitor_override(payload, monitor=str(monitor_metric))
    _force_rmse_everywhere(payload)
    _force_standard_trainer(payload)
    _force_multi_file_train(payload, int(train_files_per_ber), int(val_files_per_ber))
    _force_multi_file_eval(payload, eval_n_per_ber=eval_n_per_ber)

    # FIXED latent behavior
    _apply_latent_variant_z_denoiser_mlp(payload)

    # TRAINING DISTRIBUTION (this is the ablation)
    _set_train_eval_bers(payload, train_bers=list(train_bers), eval_bers=list(eval_bers))

    # Temporal knobs (kept consistent)
    if str(encoder) == _DEFAULT_ENCODER:
        _inject_temporal_chain_dilated_depth4_attn_knobs(payload)

    # Prevent adj_in mismatch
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
def _summarize_heatmap(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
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
        tc = str(r.get("train_condition", ""))
        tb = str(r.get("train_bers", ""))
        if not tc or not tb:
            continue
        if not _is_float(r.get("ber", "")):
            continue
        ber = int(float(r["ber"]))
        used = _pick_used_metric(r)
        if used is None:
            continue
        by_cell.setdefault((tc, tb, ber), []).append(float(used))

    summary_cells: List[dict] = []
    for (tc, tb, ber), vals in sorted(by_cell.items(), key=lambda t: (t[0][0], t[0][2])):
        m, s = _mean_std(vals)
        summary_cells.append({
            "train_condition": tc,
            "train_bers": tb,
            "eval_ber": int(ber),
            "mean_used": float(m),
            "std_used": float(s),
            "count_used": int(len(vals)),
        })

    by_overall: Dict[Tuple[str, str], List[float]] = {}
    by_ber_means: Dict[Tuple[str, str], List[float]] = {}
    for row in summary_cells:
        key = (row["train_condition"], row["train_bers"])
        by_ber_means.setdefault(key, []).append(float(row["mean_used"]))
    for (tc, tb, _ber), vals in by_cell.items():
        by_overall.setdefault((tc, tb), []).extend(vals)

    summary_overall: List[dict] = []
    for (tc, tb), vals in sorted(by_overall.items(), key=lambda t: t[0][0]):
        m, s = _mean_std(vals)
        ber_means = by_ber_means.get((tc, tb), [])
        mom = sum(ber_means) / float(len(ber_means)) if ber_means else float("nan")
        summary_overall.append({
            "train_condition": tc,
            "train_bers": tb,
            "overall_mean_used": float(m),
            "overall_std_used": float(s),
            "overall_count_used": int(len(vals)),
            "mean_of_ber_means_used": float(mom),
        })

    return summary_cells, summary_overall


# ----------------------------- CLI -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Exp4: BER training specialization ablation (generalist vs specialists)")

    # FIXED combo knobs (kept as args for transparency, but validated/forced)
    ap.add_argument("--encoder", type=str, default=_DEFAULT_ENCODER,
                    help=f"Fixed encoder type string. Default: {_DEFAULT_ENCODER}")
    ap.add_argument("--decoder", type=str, default=_FIXED_DECODER,
                    help=f"Fixed decoder type string. Default: {_FIXED_DECODER}")
    ap.add_argument("--latent", type=str, default=_FIXED_LATENT,
                    help=f"Fixed latent variant. Default: {_FIXED_LATENT}")

    # Training distribution ablation
    ap.add_argument("--train_bers_all", type=str, default="10,20,30,40",
                    help="Baseline train BERs (comma-separated). Default: 10,20,30,40")
    ap.add_argument("--specialize_bers", type=str, default="10,20,30,40",
                    help="Specialist BERs to run (comma-separated). Default: 10,20,30,40")
    ap.add_argument("--eval_bers", type=str, default="10,20,30,40",
                    help="Eval BERs for every run (comma-separated). Default: 10,20,30,40")

    ap.add_argument("--repeats", type=int, default=5, help="Number of repeats (seeds). Default: 5")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed. Default: 1337")
    ap.add_argument("--split_salt", type=str, default="exp4_ber_train_specialization",
                    help="Salt forwarded to discovery/split logic to stabilize splits across runs.")

    ap.add_argument("--eval_n_per_ber", type=int, default=20, help="Files per BER for evaluation sampling. Default: 20")
    ap.add_argument("--eval_only", action="store_true", help="Only run evaluation if supported by runner.")
    ap.add_argument("--force_eval", action="store_true", help="Force re-evaluation (delete eval artifacts first).")

    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)

    ap.add_argument("--train_files_per_ber", type=int, default=128,
                    help="Train files per BER bucket. 0 means ALL (may OOM). Default: 128")
    ap.add_argument("--val_files_per_ber", type=int, default=32,
                    help="Val files per BER bucket. 0 means ALL (may OOM). Default: 32")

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
    ap.add_argument("--tail_lines", type=int, default=120)
    ap.add_argument("--clear_every_s", type=float, default=120.0)
    ap.add_argument("--no_live_tail", action="store_true")

    ap.add_argument("--clean", action="store_true", help="Delete output root before running.")
    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py).")
    ap.add_argument("--config", default=None, help="Base config path. If omitted, will auto-pick a likely temporal config.")

    ap.add_argument("--out_root_rel", type=str, default=os.path.join("results", "exp4", "ber_train_specialization"))
    ap.add_argument("--fail_if_missing_weights", action="store_true",
                    help="Fail at end if any run reports ok but missing expected artifacts (best-effort for deep_forest).")

    return ap.parse_args()


def _parse_int_list(csv_s: str) -> List[int]:
    parts = [p.strip() for p in str(csv_s).split(",") if p.strip()]
    out: List[int] = []
    for p in parts:
        if not p.isdigit():
            raise ValueError(f"Bad BER list token '{p}' (expected ints like 10,20,30,40)")
        out.append(int(p))
    return out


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


def _find_any(run_dir: str, patterns: List[str]) -> List[str]:
    import glob
    hits: List[str] = []
    for pat in patterns:
        hits.extend(glob.glob(os.path.join(run_dir, pat)))
    return sorted(set(hits))


def _has_required_artifact(run_dir: str, decoder: str) -> bool:
    return len(_find_any(run_dir, _expected_artifact_patterns(decoder))) > 0


def _build_run_name(
    *,
    encoder: str,
    decoder: str,
    latent: str,
    train_condition: str,
    train_bers: List[int],
    seed: int,
    repeat_idx: int,
    repeats: int,
    eval_only: bool,
) -> str:
    tb = "-".join(str(x) for x in train_bers)
    if eval_only or repeats <= 1:
        return f"exp4_{encoder}_{decoder}_{latent}__{train_condition}_tb{tb}_s{seed}"
    return f"exp4_{encoder}_{decoder}_{latent}__{train_condition}_tb{tb}_r{repeat_idx}_s{seed}"


# ----------------------------- main -----------------------------
def main():
    args = parse_args()

    # Enforce fixed combo
    encoder = str(args.encoder).strip()
    decoder = str(args.decoder).strip()
    latent = str(args.latent).strip()

    if encoder != _DEFAULT_ENCODER:
        raise ValueError(f"Exp4 is locked to encoder='{_DEFAULT_ENCODER}'. Got --encoder={encoder}")
    if decoder != _FIXED_DECODER:
        raise ValueError(f"Exp4 is locked to decoder='{_FIXED_DECODER}'. Got --decoder={decoder}")
    if latent != _FIXED_LATENT:
        raise ValueError(f"Exp4 is locked to latent='{_FIXED_LATENT}'. Got --latent={latent}")

    baseline_train_bers = _parse_int_list(args.train_bers_all)
    specialist_bers = _parse_int_list(args.specialize_bers)
    eval_bers = _parse_int_list(args.eval_bers)

    # Conditions: baseline + each specialist
    conditions: List[Tuple[str, List[int]]] = [("baseline", baseline_train_bers)]
    for b in specialist_bers:
        conditions.append((f"train{b}", [int(b)]))

    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    out_root_rel = str(args.out_root_rel)
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()
    bit_plots_enabled = not bool(args.no_bit_plots)

    print(f"--- Starting Exp4 BER Train Specialization [Batch: {batch_tag}] ---")
    print(f"FIXED model combo: encoder={encoder} decoder={decoder} latent={latent}")
    print(f"Baseline train_bers: {baseline_train_bers}")
    print(f"Specialist bers:     {specialist_bers}")
    print(f"Eval bers (all runs): {eval_bers}")
    print(f"Repeats: {repeats} base_seed: {seed0}")
    print(f"Split salt: {args.split_salt}")
    print(f"Eval n_per_ber: {args.eval_n_per_ber}")
    print(f"Train caps per BER: train_files_per_ber={args.train_files_per_ber} val_files_per_ber={args.val_files_per_ber}")
    print(f"Out root: {out_root_abs}")

    if args.clean and os.path.isdir(out_root_abs):
        print(f"[WARN] Cleaning {out_root_abs}...")
        _safe_rm(out_root_abs)
    _ensure_dir(out_root_abs)

    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags")

    base_cfg = _base_config_default(args.config)
    print(f"[INFO] Base config: {base_cfg}")

    disable_adj_flag = _pick_disable_adjacency_flag(ri)
    if disable_adj_flag:
        print(f"[INFO] Runner supports adjacency disable flag: {disable_adj_flag}")
    else:
        print("[INFO] Runner has no known CLI adjacency-disable flag; relying on config_override keys only.")

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []
    missing_artifact_runs: List[str] = []

    for (train_condition, train_bers) in conditions:
        for r in range(1, repeats + 1):
            seed = seed0 if (repeats <= 1) else (seed0 + (r - 1))
            run_name = _build_run_name(
                encoder=encoder,
                decoder=decoder,
                latent=latent,
                train_condition=train_condition,
                train_bers=train_bers,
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
                decoder=decoder,
                eval_n_per_ber=int(args.eval_n_per_ber) if args.eval_n_per_ber is not None else None,
                monitor_metric=str(args.monitor_metric),
                train_files_per_ber=int(args.train_files_per_ber),
                val_files_per_ber=int(args.val_files_per_ber),
                train_bers=list(train_bers),
                eval_bers=list(eval_bers),
            )
            override_path = os.path.join(run_dir, "config_override.json")
            _write_json(override_path, override)

            eff_dir = _load_effective_output_dir(run_dir)

            if args.eval_only and not args.force_eval:
                if _eval_artifacts_match_requested(eff_dir, int(args.eval_n_per_ber)):
                    print(f"\n[SKIP] {run_name} (existing eval matches n_per_ber={args.eval_n_per_ber})")
                    eval_rows = _collect_eval_rows(eff_dir)
                    for row in eval_rows:
                        row["encoder"] = encoder
                        row["decoder"] = decoder
                        row["latent"] = latent
                        row["train_condition"] = train_condition
                        row["train_bers"] = ",".join(str(x) for x in train_bers)
                        row["repeat"] = r
                        row["seed"] = seed
                        row["run_name"] = run_name
                    all_eval_rows.extend(eval_rows)

                    has_art = _has_required_artifact(eff_dir, decoder)
                    manifest_rows.append({
                        "run_name": run_name,
                        "train_condition": train_condition,
                        "train_bers": ",".join(str(x) for x in train_bers),
                        "encoder": encoder,
                        "decoder": decoder,
                        "latent": latent,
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

            if _runner_supports(ri, "--eval_save_bits_npz"):
                cmd += ["--eval_save_bits_npz"]

            if disable_adj_flag:
                cmd += [disable_adj_flag]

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
            print(f"\n[RUN:{mode}] {run_name}")
            print(f"  train_condition={train_condition} train_bers={train_bers} eval_bers={eval_bers}")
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

            has_art = _has_required_artifact(eff_dir, decoder)
            if not has_art:
                print(f"[WARN] Missing expected artifact(s) for run={run_name} decoder={decoder} at {eff_dir}")
                print(f"[WARN] Expected patterns: {_expected_artifact_patterns(decoder)}")
                if args.fail_if_missing_weights and status == "ok":
                    status = "missing_artifact"
                    missing_artifact_runs.append(f"{run_name} -> {eff_dir}")

            eval_rows = _collect_eval_rows(eff_dir)
            for row in eval_rows:
                row["encoder"] = encoder
                row["decoder"] = decoder
                row["latent"] = latent
                row["train_condition"] = train_condition
                row["train_bers"] = ",".join(str(x) for x in train_bers)
                row["repeat"] = r
                row["seed"] = seed
                row["run_name"] = run_name
            all_eval_rows.extend(eval_rows)

            if bit_plots_enabled and status == "ok":
                try:
                    bit_pngs = _make_example_bit_plots(
                        eff_dir,
                        max_npz=int(args.bit_plots_max_npz),
                        max_arrays=int(args.bit_plots_max_arrays),
                    )
                    if bit_pngs:
                        print(f"[BITPLOTS] {run_name}: Created {len(bit_pngs)} plot(s)")
                        for p in bit_pngs[:12]:
                            print(f"  {os.path.relpath(p, REPO_ROOT)}")
                except Exception as e:
                    print(f"[BITPLOTS][ERROR] {run_name}: {e}")

            manifest_rows.append({
                "run_name": run_name,
                "train_condition": train_condition,
                "train_bers": ",".join(str(x) for x in train_bers),
                "encoder": encoder,
                "decoder": decoder,
                "latent": latent,
                "repeat": r,
                "seed": seed,
                "status": status,
                "seconds": float(seconds),
                "run_dir": eff_dir,
                "has_artifact": str(bool(has_art)),
            })

    print("\n--- Saving Exp4 manifests / summaries ---")
    manifest_path = os.path.join(out_root_abs, "run_manifest.csv")
    _csv_write_rows(
        manifest_path,
        manifest_rows,
        fieldnames=[
            "run_name", "train_condition", "train_bers", "encoder", "decoder", "latent",
            "repeat", "seed", "status", "seconds", "run_dir", "has_artifact",
        ],
    )
    print(f"[SAVED] {manifest_path}")

    if not all_eval_rows:
        print("[WARN] No eval_per_file rows collected. No summaries written.")
        if args.fail_if_missing_weights and missing_artifact_runs:
            raise RuntimeError("Runs finished without expected artifacts:\n  - " + "\n  - ".join(missing_artifact_runs))
        print("[OK] Exp4 complete.")
        return

    per_file_runs_path = os.path.join(out_root_abs, "summary_per_file_runs.csv")
    base_cols = [
        "train_condition", "train_bers", "repeat", "seed", "run_name",
        "encoder", "decoder", "latent",
        "bootstrap", "file", "ber",
        "rmse", "rmse_trim5", "rmse_q75", "trim5", "q75",
        "mae", "samples",
    ]
    fixed_rows = [{k: r.get(k, "") for k in base_cols} for r in all_eval_rows]
    _csv_write_rows(per_file_runs_path, fixed_rows, fieldnames=base_cols)
    print(f"[SAVED] {per_file_runs_path}")

    summary_cells, summary_overall = _summarize_heatmap(all_eval_rows)

    heatmap_path = os.path.join(out_root_abs, "summary_by_train_condition_and_ber.csv")
    _csv_write_rows(
        heatmap_path,
        summary_cells,
        fieldnames=["train_condition", "train_bers", "eval_ber", "mean_used", "std_used", "count_used"],
    )
    print(f"[SAVED] {heatmap_path}")

    overall_path = os.path.join(out_root_abs, "summary_overall_by_train_condition.csv")
    _csv_write_rows(
        overall_path,
        summary_overall,
        fieldnames=[
            "train_condition", "train_bers",
            "overall_mean_used", "overall_std_used", "overall_count_used",
            "mean_of_ber_means_used",
        ],
    )
    print(f"[SAVED] {overall_path}")

    if args.fail_if_missing_weights and missing_artifact_runs:
        raise RuntimeError("Runs finished without expected artifacts:\n  - " + "\n  - ".join(missing_artifact_runs))

    print("\n[OK] Exp4 complete.")


if __name__ == "__main__":
    main()
