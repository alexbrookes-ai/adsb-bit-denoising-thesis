#!/usr/bin/env python3
"""
experiments/exp3_latent_round1.py
----------------------------------------------------------------------
Experiment 3 (Round 1): Latent-space / prior ablations (ROBUST DROP-IN, 2026-01-19)

Narrative goal (Round 1: minimal structure fixes):
- Encoder fixed to cnn (no attention)
- Sweep decoders: mlp, deep_forest
- Sweep latent variants:
    1) kl              : standard KL prior baseline
    2) z_denoiser_mlp   : insert an MLP denoiser in latent (z -> z_tilde)
    3) cond_gauss_prior : context/conditional Gaussian prior (mu(x), sigma(x))

Goal:
- Train ONE model per (decoder, latent_variant, repeat)
- Evaluate each model on stratified samples per BER
- Report mean/std across repeats per (decoder, latent_variant, ber)

Key robustness features (ported from exp2):
1) Forces output_root via config_override:
     paths.out_root = "results/exp3/latent_round1"

2) Uses exp_runner.py by default (falls back to exp1_run.py if needed)
   and auto-detects runner flags via `python runner.py -h`.

3) Keeps encoder/decoder overrides schema-safe (dicts), plus model.* tags.

4) Skip logic is SAFE:
   - Only skips if eval artifacts exist AND match requested --eval_n_per_ber

5) force_eval deletes eval artifacts before re-running.

6) Records variant_applied=yes/no by inspecting effective_config.json
   (best-effort; won't crash if schema differs).

Outputs (under results/exp3/latent_round1):
  run_manifest.csv
  summary_per_ber.csv
  summary_overall.csv
  summary_per_file_runs.csv

Usage examples:
  Train+eval:
    python3 experiments/exp3_latent_round1.py --decoders mlp deep_forest --latents kl z_denoiser_mlp cond_gauss_prior --repeats 10 --eval_n_per_ber 100

  Eval only:
    python3 experiments/exp3_latent_round1.py --decoders mlp deep_forest --latents kl z_denoiser_mlp cond_gauss_prior --eval_n_per_ber 100 --eval_only

  Force re-eval:
    python3 experiments/exp3_latent_round1.py --decoders mlp deep_forest --latents kl z_denoiser_mlp cond_gauss_prior --eval_n_per_ber 100 --eval_only --force_eval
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


def _run_subprocess(cmd: List[str], cwd: Optional[str] = None) -> float:
    t0 = time.time()
    subprocess.run(cmd, cwd=cwd, check=True)
    return float(time.time() - t0)


# ----------------------------- exp3 logic -----------------------------

def _build_run_name(decoder: str, latent: str, seed: int, repeat_idx: Optional[int], repeats: int, eval_only: bool) -> str:
    # Keep names stable for eval_only (so it hits the trained dir)
    if eval_only or repeats <= 1 or repeat_idx is None:
        return f"exp3_cnn_{decoder}_{latent}_s{seed}"
    return f"exp3_cnn_{decoder}_{latent}_r{repeat_idx}_s{seed}"


def _override_payload(
    out_root_rel: str,
    seed: int,
    decoder: str,
    latent_variant: str,
    eval_n_per_ber: Optional[int],
) -> dict:
    """
    CRITICAL: keep encoder/decoder as dicts (ModelBuilder expects dict)
    while also tagging model.* for compatibility.

    For latent variants, we write a few common patterns:
      - prior: {type: ...}
      - latent_denoiser: {type: ..., enabled: True}
      - model.prior_type / model.latent_variant etc.

    If your repo uses different keys, these will be ignored safely, but we also
    add tags to make it easier to map in builder code later.
    """
    payload: dict = {
        "seed": int(seed),
        "paths": {"out_root": out_root_rel},

        # Fixed encoder for this round:
        "encoder": {"type": "cnn"},
        "decoder": {"type": str(decoder)},

        # Compatibility tags:
        "model": {
            "encoder": "cnn",
            "decoder": str(decoder),
            "encoder_type": "cnn",
            "decoder_type": str(decoder),

            # Latent/prior tags:
            "latent_variant": str(latent_variant),
            "prior_type": str(latent_variant),
        },
    }

    # Variant-specific knobs (best-effort, schema-safe dicts)
    if latent_variant == "kl":
        payload["prior"] = {"type": "kl"}  # baseline
        payload["latent"] = {"variant": "kl"}

    elif latent_variant == "z_denoiser_mlp":
        payload["prior"] = {"type": "kl"}  # keep baseline prior
        payload["latent"] = {"variant": "z_denoiser_mlp"}
        payload["latent_denoiser"] = {
            "enabled": True,
            "type": "mlp",
        }
        # Some repos nest this:
        payload.setdefault("model", {})
        payload["model"]["latent_denoiser_type"] = "mlp"

    elif latent_variant == "cond_gauss_prior":
        payload["prior"] = {
            "type": "conditional_gaussian",
            "enabled": True,
        }
        payload["latent"] = {"variant": "cond_gauss_prior"}
        payload.setdefault("model", {})
        payload["model"]["prior_family"] = "conditional_gaussian"

    else:
        # Unknown variant: keep baseline prior but tag it
        payload["prior"] = {"type": "kl"}
        payload["latent"] = {"variant": str(latent_variant)}

    if eval_n_per_ber is not None:
        payload.setdefault("evaluation", {})
        payload["evaluation"]["n_per_ber"] = int(eval_n_per_ber)

    return payload


def _eval_artifacts_match_requested(run_dir: str, requested_n_per_ber: Optional[int]) -> bool:
    per_ber = os.path.join(run_dir, "eval_per_ber.csv")
    per_file = os.path.join(run_dir, "eval_per_file.csv")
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
    path = os.path.join(run_dir, "eval_per_file.csv")
    if not os.path.exists(path):
        return []
    return _csv_read_rows(path)


def _variant_applied_flag(run_dir: str, latent_variant: str) -> str:
    """
    Best-effort detection: check effective_config.json for keys that likely capture the variant.
    Returns "yes" / "no" / "unknown".
    """
    eff = os.path.join(run_dir, "effective_config.json")
    if not os.path.exists(eff):
        return "unknown"

    try:
        with open(eff, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return "unknown"

    if not isinstance(cfg, dict):
        return "unknown"

    # Candidate locations we wrote:
    candidates = [
        ("latent.variant", lambda d: d.get("latent", {}).get("variant") if isinstance(d.get("latent", {}), dict) else None),
        ("model.latent_variant", lambda d: d.get("model", {}).get("latent_variant") if isinstance(d.get("model", {}), dict) else None),
        ("prior.type", lambda d: d.get("prior", {}).get("type") if isinstance(d.get("prior", {}), dict) else None),
        ("model.prior_type", lambda d: d.get("model", {}).get("prior_type") if isinstance(d.get("model", {}), dict) else None),
    ]

    found_any = False
    for _, getter in candidates:
        v = getter(cfg)
        if isinstance(v, str) and v.strip():
            found_any = True
            # loose match
            if latent_variant in v or v in latent_variant:
                return "yes"

    return "no" if found_any else "unknown"


def _summarize(rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    """
    summary_per_ber: (decoder, latent, ber) -> mean/std/count rmse
    summary_overall: (decoder, latent) -> mean/std/count overall + mean_of_ber_means
    """
    by_ber: Dict[Tuple[str, str, int], List[float]] = {}

    for r in rows:
        dec = str(r.get("decoder", ""))
        lat = str(r.get("latent", ""))
        if not dec or not lat:
            continue
        if not _is_float(r.get("ber", "")) or not _is_float(r.get("rmse", "")):
            continue
        ber = int(float(r["ber"]))
        rmse = float(r["rmse"])
        if rmse != rmse:
            continue
        by_ber.setdefault((dec, lat, ber), []).append(rmse)

    summary_per_ber = []
    for (dec, lat, ber), vals in sorted(by_ber.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        m, s = _mean_std(vals)
        summary_per_ber.append({
            "encoder": "cnn",
            "decoder": dec,
            "latent": lat,
            "ber": int(ber),
            "mean": float(m),
            "std": float(s),
            "count": int(len(vals)),
        })

    by_overall: Dict[Tuple[str, str], List[float]] = {}
    for (dec, lat, _ber), vals in by_ber.items():
        by_overall.setdefault((dec, lat), []).extend(vals)

    by_ber_means: Dict[Tuple[str, str], List[float]] = {}
    for row in summary_per_ber:
        by_ber_means.setdefault((row["decoder"], row["latent"]), []).append(float(row["mean"]))

    summary_overall = []
    for (dec, lat), vals in sorted(by_overall.items(), key=lambda t: (t[0][0], t[0][1])):
        m, s = _mean_std(vals)
        ber_means = by_ber_means.get((dec, lat), [])
        mom = sum(ber_means) / float(len(ber_means)) if ber_means else float("nan")
        summary_overall.append({
            "encoder": "cnn",
            "decoder": dec,
            "latent": lat,
            "overall_mean": float(m),
            "overall_std": float(s),
            "overall_count": int(len(vals)),
            "mean_of_ber_means": float(mom),
        })

    return summary_per_ber, summary_overall


# ----------------------------- CLI -----------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Exp3 Round1: latent/prior ablation sweep (cnn fixed)")

    ap.add_argument("--decoders", nargs="+", default=["mlp", "deep_forest"],
                    help="Decoder names (default: mlp deep_forest)")

    ap.add_argument("--latents", nargs="+", default=["kl", "z_denoiser_mlp", "cond_gauss_prior"],
                    help="Latent variants (default: kl z_denoiser_mlp cond_gauss_prior)")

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

    ap.add_argument("--clean", action="store_true", help="Delete the exp3 output root before running")
    ap.add_argument("--runner", default=None, help="Override runner path (default: experiments/exp_runner.py)")

    return ap.parse_args()


# ----------------------------- main -----------------------------

def main():
    args = parse_args()

    decoders = [str(x) for x in args.decoders]
    latents = [str(x) for x in args.latents]
    repeats = max(1, int(args.repeats))
    seed0 = int(args.seed)

    out_root_rel = os.path.join("results", "exp3", "latent_round1")
    out_root_abs = os.path.join(REPO_ROOT, out_root_rel)

    batch_tag = _now_tag()

    print(f"--- Starting Exp3 Latent Round1 Sweep [Batch: {batch_tag}] ---")
    print("Encoder: ['cnn'] (fixed)")
    print(f"Decoders: {decoders}")
    print(f"Latents:  {latents}")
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
    python_exe = sys.executable
    ri = _get_runner_info(runner_path, python_exe)
    print(f"[INFO] Using runner: {ri.runner_path}")
    print(f"[INFO] Runner flags detected: {len(ri.flags)} flags")

    base_cfg = os.path.join(REPO_ROOT, "experiments", "configs", "exp1_cnn.yaml")

    manifest_rows: List[dict] = []
    all_eval_rows: List[dict] = []

    for dec in decoders:
        for lat in latents:
            for r in range(1, repeats + 1):
                seed = seed0 if (args.eval_only or repeats <= 1) else (seed0 + (r - 1))
                run_name = _build_run_name(dec, lat, seed, r, repeats, eval_only=args.eval_only)
                run_dir = os.path.join(out_root_abs, run_name)
                _ensure_dir(run_dir)

                override = _override_payload(
                    out_root_rel=out_root_rel,
                    seed=seed,
                    decoder=dec,
                    latent_variant=lat,
                    eval_n_per_ber=int(args.eval_n_per_ber) if args.eval_n_per_ber is not None else None,
                )
                override_path = os.path.join(run_dir, "config_override.json")
                _write_json(override_path, override)

                if args.eval_only and not args.force_eval:
                    if _eval_artifacts_match_requested(run_dir, int(args.eval_n_per_ber)):
                        print(f"\n[SKIP] {run_name} (existing eval artifacts match n_per_ber={args.eval_n_per_ber})")
                        eff_dir = _load_effective_output_dir(run_dir)
                        eval_rows = _collect_eval_rows(eff_dir)
                        for row in eval_rows:
                            row["encoder"] = "cnn"
                            row["decoder"] = dec
                            row["latent"] = lat
                            row["repeat"] = r
                            row["seed"] = seed
                            row["run_name"] = run_name
                        all_eval_rows.extend(eval_rows)

                        manifest_rows.append({
                            "run_name": run_name,
                            "encoder": "cnn",
                            "decoder": dec,
                            "latent": lat,
                            "repeat": r,
                            "seed": seed,
                            "status": "skipped_existing_eval",
                            "seconds": 0.0,
                            "variant_applied": _variant_applied_flag(eff_dir, lat),
                            "run_dir": eff_dir,
                        })
                        continue

                if args.eval_only and args.force_eval:
                    eff_dir = _load_effective_output_dir(run_dir)
                    _maybe_delete_eval_artifacts(eff_dir)

                cmd = [python_exe, ri.runner_path, "--config", base_cfg, "--config_override", override_path, "--run_name", run_name]

                # passthrough options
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

                if args.eval_only:
                    if _runner_supports(ri, "--eval_only"):
                        cmd += ["--eval_only"]
                    else:
                        print(f"\n[WARN] --eval_only requested but runner does not support it. Running full train+eval for {run_name}.")

                mode = "EVAL_ONLY" if args.eval_only else "TRAIN_EVAL"
                print(f"\n[RUN:{mode}] {run_name} (decoder={dec}, latent={lat})")
                print("[CMD] " + " ".join(cmd))

                status = "ok"
                seconds = 0.0
                try:
                    seconds = _run_subprocess(cmd, cwd=REPO_ROOT)
                except subprocess.CalledProcessError as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")
                except Exception as e:
                    status = "run_failed"
                    print(f"[ERROR] {run_name}: {status}: {e}")

                eff_dir = _load_effective_output_dir(run_dir)

                eval_rows = _collect_eval_rows(eff_dir)
                for row in eval_rows:
                    row["encoder"] = "cnn"
                    row["decoder"] = dec
                    row["latent"] = lat
                    row["repeat"] = r
                    row["seed"] = seed
                    row["run_name"] = run_name
                all_eval_rows.extend(eval_rows)

                manifest_rows.append({
                    "run_name": run_name,
                    "encoder": "cnn",
                    "decoder": dec,
                    "latent": lat,
                    "repeat": r,
                    "seed": seed,
                    "status": status,
                    "seconds": float(seconds),
                    "variant_applied": _variant_applied_flag(eff_dir, lat),
                    "run_dir": eff_dir,
                })

    print("\n--- Saving Exp3 manifests / summaries ---")
    manifest_path = os.path.join(out_root_abs, "run_manifest.csv")
    _csv_write_rows(
        manifest_path,
        manifest_rows,
        fieldnames=["run_name", "encoder", "decoder", "latent", "repeat", "seed", "status", "seconds", "variant_applied", "run_dir"],
    )
    print(f"[SAVED] {manifest_path}")

    if not all_eval_rows:
        print("[WARN] No eval_per_file rows collected. No summaries written.")
        print("[OK] Exp3 complete.")
        return

    per_file_runs_path = os.path.join(out_root_abs, "summary_per_file_runs.csv")
    base_cols = ["encoder", "decoder", "latent", "repeat", "seed", "run_name", "bootstrap", "file", "ber", "rmse", "mae", "samples"]
    fixed_rows = [{k: r.get(k, "") for k in base_cols} for r in all_eval_rows]
    _csv_write_rows(per_file_runs_path, fixed_rows, fieldnames=base_cols)
    print(f"[SAVED] {per_file_runs_path}")

    summary_per_ber, summary_overall = _summarize([
        {
            "decoder": r.get("decoder", ""),
            "latent": r.get("latent", ""),
            "ber": r.get("ber", ""),
            "rmse": r.get("rmse", ""),
        }
        for r in all_eval_rows
    ])

    per_ber_path = os.path.join(out_root_abs, "summary_per_ber.csv")
    _csv_write_rows(per_ber_path, summary_per_ber, fieldnames=["encoder", "decoder", "latent", "ber", "mean", "std", "count"])
    print(f"[SAVED] {per_ber_path}")

    overall_path = os.path.join(out_root_abs, "summary_overall.csv")
    _csv_write_rows(overall_path, summary_overall,
                    fieldnames=["encoder", "decoder", "latent", "overall_mean", "overall_std", "overall_count", "mean_of_ber_means"])
    print(f"[SAVED] {overall_path}")

    print("\n[SUMMARY] Per-BER RMSE (mean ± std):")
    print(" decoder        latent        ber     mean      std  count")
    for row in summary_per_ber:
        print(
            f"{row['decoder']:>11} {row['latent']:>14} {int(row['ber']):>4} "
            f"{float(row['mean']):>8.6f} {float(row['std']):>8.6f} {int(row['count']):>6}"
        )

    print("\n[SUMMARY] Overall RMSE across all evaluated files:")
    print(" decoder        latent        overall_mean  overall_std  overall_count  mean_of_ber_means")
    for row in summary_overall:
        print(
            f"{row['decoder']:>11} {row['latent']:>14} "
            f"{float(row['overall_mean']):>12.6f} {float(row['overall_std']):>11.6f} "
            f"{int(row['overall_count']):>13} {float(row['mean_of_ber_means']):>17.6f}"
        )

    print("\n[OK] Exp3 complete.")


if __name__ == "__main__":
    main()
