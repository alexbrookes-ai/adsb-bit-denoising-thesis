#!/usr/bin/env python3
"""
experiments/exp2_decoders.py
----------------------------------------------------------------------
Experiment 2: Decoder ablations (ROBUST DROP-IN, updated 2026-01-19)

Goal:
- Train ONE model per (encoder, decoder, repeat)
- Evaluate each model on stratified samples per BER
- Report mean/std across repeats per (encoder, decoder, ber)

Key robustness fixes:
1) Forces output_root via config_override:
     paths.out_root = "results/exp2/decoders"

2) Uses exp_runner.py by default (falls back to exp1_run.py if needed)
   and auto-detects runner flags via `python runner.py -h`.

3) Fixes schema mismatch that caused:
     TypeError: 'str' object does not support item assignment
   when ModelBuilder expects config["encoder"] to be a dict.
   We ALWAYS write encoder/decoder overrides as dicts:
     encoder: {"type": "..."}   decoder: {"type": "..."}
   and also tag model.{encoder,decoder,encoder_type,decoder_type} for compatibility.

4) Skip logic is SAFE:
   - Only skips if eval artifacts exist AND match the requested --eval_n_per_ber
   - Optional sample export artifact is also considered if present

5) force_eval:
   - Deletes eval CSV artifacts (and eval_samples.csv if present) before re-running
   - Prevents stale eval outputs from being reused

Outputs (under results/exp2/decoders):
  run_manifest.csv
  summary_per_ber.csv
  summary_overall.csv
  summary_per_file_runs.csv

Usage examples:
  Train+eval:
    python3 experiments/exp2_decoders.py --encoders cnn cnn_attn --decoders deep_forest mdn_moe --repeats 10 --eval_n_per_ber 100

  Eval only (re-use trained weights if runner supports it):
    python3 experiments/exp2_decoders.py --encoders cnn cnn_attn --decoders deep_forest mdn_moe --eval_n_per_ber 100 --eval_only

  Force re-eval (regenerate eval CSVs):
    python3 experiments/exp2_decoders.py --encoders cnn cnn_attn --decoders deep_forest mdn_moe --eval_n_per_ber 100 --eval_only --force_eval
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


def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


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


def _safe_basename(p: str) -> str:
    try:
        return os.path.basename(p)
    except Exception:
        return str(p)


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
    # population std (ddof=0) to match your evaluator defaults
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


# ----------------------------- runner handling -----------------------------

@dataclass
class RunnerInfo:
    runner_path: str
    python_exe: str
    help_text: str
    flags: List[str]


def _detect_runner(args_runner: Optional[str]) -> str:
    """
    Prefer exp_runner.py, fallback to exp1_run.py.
    """
    if args_runner:
        return os.path.abspath(args_runner)

    cand1 = os.path.join(REPO_ROOT, "experiments", "exp_runner.py")
    if os.path.exists(cand1):
        return cand1

    cand2 = os.path.join(REPO_ROOT, "experiments", "exp1_run.py")
    return cand2


def _get_runner_info(runner_path: str, python_exe: str) -> RunnerInfo:
    """
    Calls: python runner.py -h
    Parses available flags: tokens starting with '--' from help output.
    """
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
            # strip punctuation like ',' ')' etc
            t = tok.strip(",)];")
            if t.startswith("--"):
                flags.append(t)
    # unique preserve order
    seen = set()
    uniq = []
    for f in flags:
        if f not in seen:
            seen.add(f)
            uniq.append(f)

    return RunnerInfo(runner_path=runner_path, python_exe=python_exe, help_text=help_text, flags=uniq)


def _runner_supports(ri: RunnerInfo, flag: str) -> bool:
    return flag in set(ri.flags)


def _run_subprocess(cmd: List[str], cwd: Optional[str] = None) -> float:
    t0 = time.time()
    subprocess.run(cmd, cwd=cwd, check=True)
    return float(time.time() - t0)


# ----------------------------- exp2 logic -----------------------------

def _build_run_name(encoder: str, decoder: str, seed: int, repeat_idx: Optional[int], repeats: int, eval_only: bool) -> str:
    # Keep names stable for eval_only (so it hits the trained dir)
    if eval_only or repeats <= 1 or repeat_idx is None:
        return f"exp2_{encoder}_{decoder}_s{seed}"
    return f"exp2_{encoder}_{decoder}_r{repeat_idx}_s{seed}"


def _override_payload(
    out_root_rel: str,
    seed: int,
    encoder: str,
    decoder: str,
    eval_n_per_ber: Optional[int],
) -> dict:
    """
    CRITICAL: keep encoder/decoder as dicts (ModelBuilder expects dict)
    while still tagging model.{encoder,decoder,*} to satisfy other codepaths.
    """
    payload = {
        "seed": int(seed),
        "paths": {
            "out_root": out_root_rel,
        },
        # Schema-safe overrides:
        "encoder": {"type": str(encoder)},
        "decoder": {"type": str(decoder)},
        # Compatibility tags (harmless if unused):
        "model": {
            "encoder": str(encoder),
            "decoder": str(decoder),
            "encoder_type": str(encoder),
            "decoder_type": str(decoder),
        },
    }

    if eval_n_per_ber is not None:
        payload.setdefault("evaluation", {})
        payload["evaluation"]["n_per_ber"] = int(eval_n_per_ber)

    return payload


def _eval_artifacts_match_requested(run_dir: str, requested_n_per_ber: Optional[int]) -> bool:
    """
    Returns True only if eval artifacts exist and (if requested_n_per_ber provided)
    each BER row reports count >= requested_n_per_ber.

    This prevents the stale "count=10" being reused when you ask for 100.
    """
    per_ber = os.path.join(run_dir, "eval_per_ber.csv")
    per_file = os.path.join(run_dir, "eval_per_file.csv")
    if not (os.path.exists(per_ber) and os.path.exists(per_file)):
        return False

    if requested_n_per_ber is None:
        return True

    rows = _csv_read_rows(per_ber)
    if not rows:
        return False

    # expected: columns include "ber" and "count"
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


def _maybe_delete_eval_artifacts(run_dir: str) -> None:
    for fn in [
        "eval_per_file.csv",
        "eval_per_ber.csv",
        "eval_per_ber_bootstrap.csv",
        "eval_samples.csv",
    ]:
        _safe_rm(os.path.join(run_dir, fn))


def _load_effective_output_dir(run_dir: str) -> str:
    """
    Read <run_dir>/effective_config.json and try to discover output_dir/paths.output_dir.
    Fallback to run_dir.
    """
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


def _collect_eval_rows(run_dir: str) -> List[dict]:
    """
    Reads eval_per_file.csv from a run directory.
    """
    path = os.path.join(run_dir, "eval_per_file.csv")
    if not os.path.exists(path):
        return []
    rows = _csv_read_rows(path)
    return rows


def _summarize(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    """
    Build:
      - summary_per_ber: (encoder, decoder, ber) -> mean/std/count of rmse
      - summary_overall: (encoder, decoder) -> mean/std/count overall + mean_of_ber_means
    """
    # group by (enc, dec, ber)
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
        if rmse != rmse:  # nan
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

    # overall per (enc, dec)
    by_overall: Dict[Tuple[str, str], List[float]] = {}
    for (enc, dec, ber), vals in by_ber.items():
        by_overall.setdefault((enc, dec), []).extend(vals)

    # mean_of_ber_means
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


# ----------------------------- CLI -----------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Exp2: decoder ablation sweep")

    ap.add_argument("--encoders", nargs="+", required=True, help="Encoder names (e.g., cnn cnn_attn)")
    ap.add_argument("--decoders", nargs="+", required=True, help="Decoder names (e.g., deep_forest mdn_moe)")

    ap.add_argument("--repeats", type=int, default=1, help="Number of repeats (training seeds per combo)")
    ap.add_argument("--seed", type=int, default=1337, help="Base seed")

    ap.add_argument("--eval_n_per_ber", type=int, default=10, help="Files per BER for evaluation sampling")
    ap.add_argument("--eval_only", action="store_true", help="Only run evaluation (no training) if supported by runner")
    ap.add_argument("--force_eval", action="store_true", help="Force re-evaluation (delete eval artifacts first)")

    # passthrough knobs
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_train_windows", type=int, default=None)
    ap.add_argument("--ao_k", type=int, default=None)
    ap.add_argument("--ao_stride", type=int, default=None)

    ap.add_argument("--eval_use_single_file", action="store_true", help="Runner legacy option")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Runner option")

    ap.add_argument("--clean", action="store_true", help="Delete the exp2 output root before running")

    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py)")

    return ap.parse_args()


# ----------------------------- main -----------------------------

def main():
    args = parse_args()

    encoders = [str(x) for x in args.encoders]
    decoders = [str(x) for x in args.decoders]
    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    # Force exp2 out_root (relative, repo-root style)
    out_root_rel = os.path.join("results", "exp2", "decoders")
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()

    print(f"--- Starting Exp2 Decoder Sweep [Batch: {batch_tag}] ---")
    print(f"Encoders: {encoders}")
    print(f"Decoders: {decoders}")
    print(f"Seed: {seed0}")
    print(f"Repeats: {repeats}")
    print(f"Eval n_per_ber: {args.eval_n_per_ber}")
    print(f"Eval only: {bool(args.eval_only)}")
    print(f"Out root: {out_root_abs} (forced via override: {out_root_rel})")

    if args.clean and os.path.isdir(out_root_abs):
        print(f"[WARN] Cleaning {out_root_abs}...")
        _safe_rm(out_root_abs)
    _ensure_dir(out_root_abs)

    runner_path = _detect_runner(args.runner)
    python_exe = sys.executable  # use same python env
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags")

    # Determine runner base configs for encoders
    # (consistent with your repo: exp1_cnn.yaml / exp1_cnn_attn.yaml)
    def _base_config_for_encoder(enc: str) -> str:
        if enc == "cnn_attn":
            return os.path.join(REPO_ROOT, "experiments", "configs", "exp1_cnn_attn.yaml")
        # default cnn
        return os.path.join(REPO_ROOT, "experiments", "configs", "exp1_cnn.yaml")

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []

    # Sweep
    for enc in encoders:
        for dec in decoders:
            for r in range(1, repeats + 1):
                # seed per repeat
                seed = seed0 if (args.eval_only or repeats <= 1) else (seed0 + (r - 1))
                run_name = _build_run_name(enc, dec, seed, r, repeats, eval_only=args.eval_only)
                run_dir = os.path.join(out_root_abs, run_name)
                _ensure_dir(run_dir)

                # write override
                override = _override_payload(
                    out_root_rel=out_root_rel,
                    seed=seed,
                    encoder=enc,
                    decoder=dec,
                    eval_n_per_ber=int(args.eval_n_per_ber) if args.eval_n_per_ber is not None else None,
                )
                override_path = os.path.join(run_dir, "config_override.json")
                _write_json(override_path, override)

                # Skip logic (only for eval_only; for training sweeps you may want to retrain)
                if args.eval_only and not args.force_eval:
                    if _eval_artifacts_match_requested(run_dir, int(args.eval_n_per_ber)):
                        print(f"\n[SKIP] {run_name} (found existing eval artifacts matching n_per_ber={args.eval_n_per_ber})")
                        # collect existing eval rows for summary
                        eff_dir = _load_effective_output_dir(run_dir)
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
                            "status": "skipped_existing_eval",
                            "seconds": 0.0,
                            "run_dir": run_dir,
                        })
                        continue

                # Force eval: delete stale eval artifacts so they cannot be reused
                if args.eval_only and args.force_eval:
                    eff_dir = _load_effective_output_dir(run_dir)
                    _maybe_delete_eval_artifacts(eff_dir)

                base_cfg = _base_config_for_encoder(enc)
                cmd = [python_exe, ri.runner_path, "--config", base_cfg, "--config_override", override_path, "--run_name", run_name]

                # passthrough options if runner supports them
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

                # eval_only: only pass if runner supports it
                if args.eval_only:
                    if _runner_supports(ri, "--eval_only"):
                        cmd += ["--eval_only"]
                    else:
                        print(f"\n[WARN] --eval_only requested but runner does not support it. Running full train+eval for {run_name}.")

                # Run
                mode = "EVAL_ONLY" if args.eval_only else "TRAIN_EVAL"
                print(f"\n[RUN:{mode}] {run_name} (encoder={enc}, decoder={dec})")
                print("[CMD] " + " ".join(cmd))

                status = "ok"
                seconds = 0.0
                try:
                    seconds = _run_subprocess(cmd, cwd=REPO_ROOT)
                except subprocess.CalledProcessError as e:
                    status = f"run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")
                except Exception as e:
                    status = f"run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")

                # Discover actual output dir (in case runner resolves differently)
                eff_dir = _load_effective_output_dir(run_dir)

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
                })

    # Save manifest + summaries
    print("\n--- Saving Exp2 manifests / summaries ---")
    manifest_path = os.path.join(out_root_abs, "run_manifest.csv")
    _csv_write_rows(
        manifest_path,
        manifest_rows,
        fieldnames=["run_name", "encoder", "decoder", "repeat", "seed", "status", "seconds", "run_dir"],
    )
    print(f"[SAVED] {manifest_path}")

    if not all_eval_rows:
        print("[WARN] No eval_per_file rows collected. No summaries written.")
        print("[OK] Exp2 complete.")
        return

    # Save per-file across runs
    per_file_runs_path = os.path.join(out_root_abs, "summary_per_file_runs.csv")
    # ensure stable columns
    base_cols = ["encoder", "decoder", "repeat", "seed", "run_name", "bootstrap", "file", "ber", "rmse", "mae", "samples"]
    # fill missing keys
    fixed_rows = []
    for r in all_eval_rows:
        fixed_rows.append({k: r.get(k, "") for k in base_cols})
    _csv_write_rows(per_file_runs_path, fixed_rows, fieldnames=base_cols)
    print(f"[SAVED] {per_file_runs_path}")

    # Build summaries
    summary_per_ber, summary_overall = _summarize([
        {
            "encoder": r.get("encoder", ""),
            "decoder": r.get("decoder", ""),
            "ber": r.get("ber", ""),
            "rmse": r.get("rmse", ""),
        }
        for r in all_eval_rows
    ])

    per_ber_path = os.path.join(out_root_abs, "summary_per_ber.csv")
    _csv_write_rows(per_ber_path, summary_per_ber, fieldnames=["encoder", "decoder", "ber", "mean", "std", "count"])
    print(f"[SAVED] {per_ber_path}")

    overall_path = os.path.join(out_root_abs, "summary_overall.csv")
    _csv_write_rows(overall_path, summary_overall, fieldnames=["encoder", "decoder", "overall_mean", "overall_std", "overall_count", "mean_of_ber_means"])
    print(f"[SAVED] {overall_path}")

    # Print quick console summaries
    print("\n[SUMMARY] Per-BER RMSE (mean ± std):")
    print(" encoder     decoder  ber     mean      std  count")
    for row in summary_per_ber:
        print(
            f"{row['encoder']:>8} {row['decoder']:>11} {int(row['ber']):>4} "
            f"{float(row['mean']):>8.6f} {float(row['std']):>8.6f} {int(row['count']):>6}"
        )

    print("\n[SUMMARY] Overall RMSE across all evaluated files:")
    print(" encoder     decoder  overall_mean  overall_std  overall_count  mean_of_ber_means")
    for row in summary_overall:
        print(
            f"{row['encoder']:>8} {row['decoder']:>11} "
            f"{float(row['overall_mean']):>12.6f} {float(row['overall_std']):>11.6f} "
            f"{int(row['overall_count']):>13} {float(row['mean_of_ber_means']):>17.6f}"
        )

    print("\n[OK] Exp2 complete.")


if __name__ == "__main__":
    main()
