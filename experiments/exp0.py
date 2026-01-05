# experiments/exp0.py
# ----------------------------------------------------------------------
# Experiment 0: Loss sweep runner (NO per-loss YAMLs)
# - Loads ONE generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)
# - Sweeps multiple recon losses by injecting cfg["loss"] per run
# - Forces stable per-run loss application (configure_loss + clear_session)
# - Builds/uses a FIXED eval manifest so every run is evaluated identically
# - Disables curriculum and (best-effort) disables early stopping / LR plateau
# ----------------------------------------------------------------------

import os, sys, copy, argparse, random, glob, csv
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Repo path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# TF/Keras (import early to match your environment behavior)
import tensorflow as tf  # noqa: F401
from keras import backend as K  # noqa: F401

# Loss module hooks (global config lives here)
import training.losses as _losses_mod
from training.losses import configure_loss as _configure_loss

# Use the canonical runner helpers
from experiments.exp1_run import load_yaml, deep_update, ensure_dirs, train_one

# ----------------------------------------------------------------------
# Loss config: per-run application
# ----------------------------------------------------------------------
def _apply_loss_cfg_for_run(run_cfg: dict):
    """
    Ensure training/losses.py uses the intended loss settings for THIS run.
    Prevents "label-only" sweeps where the recon_type changes in logs but
    the model trains with some stale/previous loss config.

    Also reduces stale tf.function traces by clearing Keras session.
    """
    loss_cfg = run_cfg.get("loss", {})
    if not isinstance(loss_cfg, dict):
        loss_cfg = {}
        run_cfg["loss"] = loss_cfg

    # Clear session to reduce traced-graph reuse across loss variants.
    try:
        K.clear_session()
    except Exception:
        pass

    # Reset any warmup counters (best-effort).
    try:
        reset_fn = getattr(_losses_mod, "reset_soft_value_warmup", None)
        if callable(reset_fn):
            reset_fn()
        elif hasattr(_losses_mod, "_SV_STEP"):
            v = getattr(_losses_mod, "_SV_STEP")
            if hasattr(v, "assign"):
                v.assign(0)
    except Exception:
        pass

    # Apply the loss config to training/losses.py globals.
    try:
        _configure_loss(loss_cfg)
    except Exception as e:
        print(f"[WARN] configure_loss(loss_cfg) failed: {e}")

    # Best-effort: confirm what losses.py thinks is active
    req = str(loss_cfg.get("recon_type", "")).strip()
    live = ""
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            live = str(_losses_mod._LOSS_CFG.get("recon_type", "")).strip()
    except Exception:
        live = ""

    rid = ""
    try:
        if hasattr(_losses_mod, "_LOSS_CFG") and isinstance(_losses_mod._LOSS_CFG, dict):
            # not required, but handy for debugging
            rid = str(_losses_mod._LOSS_CFG.get("recon_type_id", ""))
    except Exception:
        rid = ""

    print(f"[INFO] Applied loss cfg: requested recon_type='{req}'  losses.py recon_type='{live}'" + (f"  recon_type_id={rid}" if rid else ""))


def _with_loss(cfg: dict, loss_cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    c["loss"] = copy.deepcopy(loss_cfg) if isinstance(loss_cfg, dict) else {}
    return c


# ----------------------------------------------------------------------
# Training controls (make exp0 deterministic and comparable)
# ----------------------------------------------------------------------
def _force_disable_curriculum(run_cfg: dict) -> dict:
    """
    Disable any curriculum/warmup flags. exp1_run.py expects train_curriculum to be dict (or absent),
    not a bool, so we set a dict with enabled=False.
    """
    # Kill obvious legacy booleans
    for k in [
        "curriculum_warmup",
        "use_curriculum_warmup",
        "warmup",
        "enable_warmup",
        "curriculum",
        "use_curriculum",
        "curriculum_enabled",
        "per_epoch_curriculum",
        "use_per_epoch_curriculum",
        "random_file_each_epoch",
        "reload_file_each_epoch",
    ]:
        if k in run_cfg:
            run_cfg[k] = False

    tc = run_cfg.get("train_curriculum", None)
    if isinstance(tc, dict):
        tc["enabled"] = False
        tc["per_epoch"] = False
        run_cfg["train_curriculum"] = tc
    else:
        run_cfg["train_curriculum"] = {"enabled": False, "per_epoch": False}

    if isinstance(run_cfg.get("train"), dict):
        tr = run_cfg["train"]
        for k in ["curriculum", "train_curriculum", "warmup"]:
            if k in tr:
                if isinstance(tr[k], dict):
                    tr[k]["enabled"] = False
                    tr[k]["per_epoch"] = False
                else:
                    tr[k] = {"enabled": False, "per_epoch": False}
        run_cfg["train"] = tr

    return run_cfg


def _force_fixed_epoch_budget(run_cfg: dict, epochs: int) -> dict:
    """
    Force epochs in config and best-effort disable any early-stop/lr-plateau knobs
    (exp1_run.py will need to honor these; we still set them here).
    """
    run_cfg["epochs"] = int(epochs)

    # Best-effort flags (in case exp1_run respects them now or later)
    run_cfg["use_early_stopping"] = False
    run_cfg["early_stopping"] = False
    run_cfg["enable_early_stopping"] = False
    run_cfg["do_early_stop"] = False

    # Canonical knobs matching your YAML structure
    es = run_cfg.get("early_stop", {}) if isinstance(run_cfg.get("early_stop", {}), dict) else {}
    es["enabled"] = False
    run_cfg["early_stop"] = es

    lp = run_cfg.get("lr_plateau", {}) if isinstance(run_cfg.get("lr_plateau", {}), dict) else {}
    lp["enabled"] = False
    run_cfg["lr_plateau"] = lp

    if isinstance(run_cfg.get("train"), dict):
        for k in ["use_early_stopping", "early_stopping", "enable_early_stopping", "do_early_stop"]:
            run_cfg["train"][k] = False

    return run_cfg


def _make_balanced_ber_sequence(bers: List[int], epochs: int, seed: int) -> List[int]:
    """
    Return a length=epochs list where each BER is represented equally (as equally as possible),
    then shuffled deterministically by seed.
    """
    bers = [int(b) for b in bers]
    epochs = int(epochs)
    if epochs <= 0:
        raise ValueError(f"epochs must be positive; got {epochs}")
    if len(bers) == 0:
        raise ValueError("bers must be non-empty")

    reps = (epochs + len(bers) - 1) // len(bers)
    seq = (bers * reps)[:epochs]
    rng = random.Random(int(seed))
    rng.shuffle(seq)
    return seq


# ----------------------------------------------------------------------
# Fixed eval manifest generation
# ----------------------------------------------------------------------
def _guess_dirs_from_cfg(cfg: dict) -> Tuple[str, str]:
    """
    Try to infer directories used by exp1_run.py from the YAML config.
    Falls back to the repo's conventional paths.
    """
    clean_dir = cfg.get("clean_dir") or cfg.get("data", {}).get("clean_dir") or os.path.join("data", "Clean_LLA")
    noise_dir = cfg.get("train_noise_dir") or cfg.get("data", {}).get("train_noise_dir") or os.path.join("data", "Train_Validation")
    return clean_dir, noise_dir


def _noise_to_clean_path(noise_path: str, clean_dir: str) -> str:
    """
    Map: <...>/<prefix>.csv_*_BERXX.gz  ->  <clean_dir>/<prefix>.csv_clean.gz
    """
    base = os.path.basename(noise_path)
    if ".csv_" in base:
        prefix = base.split(".csv_", 1)[0]
        clean_name = prefix + ".csv_clean.gz"
    else:
        prefix = base.replace(".gz", "")
        clean_name = prefix + "_clean.gz"
    return os.path.join(clean_dir, clean_name)


def _build_fixed_eval_manifest(
    clean_dir: str,
    noise_dir: str,
    bers: List[int],
    k_per_ber: int,
    seed: int,
    out_csv: str,
):
    """
    Create a fixed eval manifest so every trained model is evaluated on the same trajectories.
    Output CSV columns: ber,noise_path,clean_path
    """
    bers = [int(b) for b in bers]
    k_per_ber = int(k_per_ber)
    if k_per_ber <= 0:
        raise ValueError(f"k_per_ber must be positive; got {k_per_ber}")

    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"noise_dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"clean_dir not found: {clean_dir}")

    rng = random.Random(int(seed))

    rows = []
    for ber in bers:
        pats = [
            os.path.join(noise_dir, f"*BER{ber}*.csv*.gz"),
            os.path.join(noise_dir, f"*BER{ber}*.gz"),
        ]
        cand = []
        for p in pats:
            cand.extend(glob.glob(p))
        cand = sorted(set(cand))

        if len(cand) == 0:
            raise RuntimeError(f"No noise candidates found for BER{ber} in {noise_dir}")

        rng.shuffle(cand)
        picked = cand[: min(k_per_ber, len(cand))]

        kept = 0
        for noise_path in picked:
            clean_path = _noise_to_clean_path(noise_path, clean_dir)
            if not os.path.isfile(clean_path):
                continue
            rows.append({"ber": ber, "noise_path": noise_path, "clean_path": clean_path})
            kept += 1

        if kept == 0:
            raise RuntimeError(
                f"Found noise files for BER{ber} but none had matching clean pairs in {clean_dir}.\n"
                f"Example expected clean name: {_noise_to_clean_path(cand[0], clean_dir)}"
            )

    ensure_dirs(os.path.dirname(out_csv))
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ber", "noise_path", "clean_path"])
        w.writeheader()
        w.writerows(rows)

    return rows


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--config", required=True, help="Path to generic CNN YAML (e.g., experiments/configs/exp1_cnn.yaml)")
    ap.add_argument("--out_root", default=os.path.join("results", "exp0_loss"), help="Output root")

    ap.add_argument("--repeats", type=int, default=10, help="Independent runs per loss (different seeds)")
    ap.add_argument("--seed_base", type=int, default=1337, help="Base seed; actual seed = seed_base + r")

    ap.add_argument("--epochs", type=int, default=30, help="Train for exactly this many epochs (fixed cap).")
    ap.add_argument("--bers", type=str, default="10,20,30,40", help="Comma-separated BERs (for balanced per-epoch schedule).")
    ap.add_argument("--ber_limit", type=int, default=40, help="Max BER allowed during training file selection.")

    ap.add_argument("--eval_manifest", type=str, default="",
                    help="Optional path to eval manifest CSV (ber,noise_path,clean_path). If empty, auto-generate.")
    ap.add_argument("--eval_k_per_ber", type=int, default=5, help="If generating manifest: trajectories per BER (default: 5).")
    ap.add_argument("--eval_seed", type=int, default=2026, help="If generating manifest: RNG seed (default: 2026).")
    ap.add_argument("--regen_eval_manifest", action="store_true", help="Regenerate manifest even if it exists.")

    # Loss sweep selection (defaults are what you asked for: value-aware & structure-aware options included)
    ap.add_argument("--include_soft_value", action="store_true",
                    help="Also include bce_soft_value in the sweep (legacy float-domain regularizer). Default: off.")

    args = ap.parse_args()

    cfg_path = args.config
    base_dir = os.path.dirname(cfg_path)
    cfg = load_yaml(cfg_path)

    base_yaml = os.path.join(base_dir, "base.yaml")
    if os.path.isfile(base_yaml):
        cfg = deep_update(load_yaml(base_yaml), cfg)

    # Force CNN-only (sweep is about loss functions, not encoders)
    cfg["model_type"] = "cnn"

    ensure_dirs(args.out_root)

    bers = [int(x.strip()) for x in args.bers.split(",") if x.strip()]
    if not bers:
        raise ValueError(f"Invalid --bers '{args.bers}'")

    # ----------------------------
    # Build / load fixed eval set
    # ----------------------------
    clean_dir, noise_dir = _guess_dirs_from_cfg(cfg)

    if args.eval_manifest:
        eval_manifest_path = args.eval_manifest
        if not os.path.isfile(eval_manifest_path):
            raise FileNotFoundError(f"--eval_manifest not found: {eval_manifest_path}")
        eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")
    else:
        eval_manifest_path = os.path.join(args.out_root, "eval_manifest.csv")
        if args.regen_eval_manifest or (not os.path.isfile(eval_manifest_path)):
            eval_rows = _build_fixed_eval_manifest(
                clean_dir=clean_dir,
                noise_dir=noise_dir,
                bers=bers,
                k_per_ber=args.eval_k_per_ber,
                seed=args.eval_seed,
                out_csv=eval_manifest_path,
            )
        else:
            eval_rows = pd.read_csv(eval_manifest_path).to_dict(orient="records")

    eval_n = int(len(eval_rows))
    if eval_n <= 0:
        raise RuntimeError(f"Eval manifest is empty: {eval_manifest_path}")

    print(f"[INFO] Fixed eval manifest: {eval_manifest_path} (n={eval_n}, k_per_ber={args.eval_k_per_ber})")

    # ----------------------------
    # Loss variants (NO YAML duplication)
    # ----------------------------
    # NOTE: you can tune weights/lambdas here centrally and exp0 will apply them per run.
    loss_variants = [
        ("mse", {"recon_type": "mse"}),
        ("bce", {"recon_type": "bce"}),

        # Recommended: value-aware + structure-aware without float decode
        ("bce_ieee_weighted", {
            "recon_type": "bce_ieee_weighted",
            "ieee_weighted_scope": "all",
            "ieee_field_weights": {
                "sign": 6.0,
                "exp_msb": 10.0,
                "exp_lsb": 6.0,
                "mant_msb": 2.0,
                "mant_lsb": 1.0,
            },
        }),

        # Strongest of the two: also discourages exp==255 (Inf/NaN) at center by default
        ("bce_ieee_weighted_validexp", {
            "recon_type": "bce_ieee_weighted_validexp",
            "ieee_weighted_scope": "all",
            "validexp_scope": "center",
            "validexp_lambda": 0.02,
            "ieee_field_weights": {
                "sign": 6.0,
                "exp_msb": 10.0,
                "exp_lsb": 6.0,
                "mant_msb": 2.0,
                "mant_lsb": 1.0,
            },
        }),
    ]

    if args.include_soft_value:
        loss_variants.append((
            "bce_soft_value",
            {
                "recon_type": "bce_soft_value",
                "soft_value_scope": "center",
                "soft_value_lambda": 0.01,
                "huber_delta": 0.25,
                "soft_value_normalize": "divide_by_scale",
                "soft_value_scale": 90.0,
                "soft_value_clip_err_abs": 2.0,
                "soft_value_clip_abs": 90.0,
                "soft_value_warmup_steps": 200,
                "soft_value_debug": True,
                "soft_value_debug_every": 200,
            },
        ))

    rows = []

    # ----------------------------
    # Sweep
    # ----------------------------
    for tag, loss_cfg in loss_variants:
        for r in range(int(args.repeats)):
            seed = int(args.seed_base + r)

            run_cfg = _with_loss(cfg, loss_cfg)
            run_cfg["seed"] = seed

            # Force training selection constraints
            run_cfg["ber_limit"] = int(args.ber_limit)

            # Fixed budget + disable curriculum
            run_cfg = _force_fixed_epoch_budget(run_cfg, args.epochs)
            run_cfg = _force_disable_curriculum(run_cfg)

            # Optional: provide an epoch BER schedule (only used if exp1_run consumes it)
            run_cfg["epoch_ber_sequence"] = _make_balanced_ber_sequence(bers, args.epochs, seed)

            # Force identical evaluation across all runs (exp1_run already checks these keys)
            run_cfg["eval_manifest"] = eval_manifest_path
            run_cfg["eval_manifest_path"] = eval_manifest_path
            run_cfg["eval_pairs_csv"] = eval_manifest_path
            run_cfg["eval_n_files"] = eval_n
            run_cfg["eval_noise_files"] = [str(x["noise_path"]) for x in eval_rows]
            run_cfg["eval_clean_files"] = [str(x["clean_path"]) for x in eval_rows]
            run_cfg["eval_bers"] = [int(x["ber"]) for x in eval_rows]

            run_name = f"cnn_{tag}_seed{seed}"
            out_dir = os.path.join(args.out_root, run_name)
            ensure_dirs(out_dir)

            print(f"\n[RUN] {run_name}")
            print(
                f"[INFO] epochs={run_cfg.get('epochs')} ber_limit={run_cfg.get('ber_limit')} "
                f"loss={run_cfg.get('loss', {})}"
            )

            # CRITICAL: apply loss cfg now (pre-trace) for this run
            _apply_loss_cfg_for_run(run_cfg)

            # Train + eval using exp1_run.py
            rmse, _ = train_one(run_cfg, out_dir)

            row = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "variant": run_name,
                "recon_type": run_cfg.get("loss", {}).get("recon_type", ""),
                "beta": run_cfg.get("beta", ""),
                "receptive_field": run_cfg.get("receptive_field", ""),
                "ber_limit": run_cfg.get("ber_limit", ""),
                "bers": ",".join(str(b) for b in bers),
                "epochs": run_cfg.get("epochs", ""),
                "seed": run_cfg.get("seed", ""),
                "eval_manifest": eval_manifest_path,
                "eval_n": eval_n,
                "rmse_single": float(rmse) if np.isfinite(rmse) else np.nan,
                "rmse_is_finite": bool(np.isfinite(rmse)),
                "out_dir": out_dir,
            }

            # Log per-run config snippet (useful to confirm the loss knobs actually varied)
            for k in ["validexp_lambda", "validexp_scope", "ieee_weighted_scope"]:
                if k in run_cfg.get("loss", {}):
                    row[k] = run_cfg["loss"][k]

            rows.append(row)
            pd.DataFrame([row]).to_csv(os.path.join(out_dir, "eval.csv"), index=False)

    # ----------------------------
    # Aggregate logs
    # ----------------------------
    df = pd.DataFrame(rows)
    df["rmse_single"] = pd.to_numeric(df["rmse_single"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    summary_path = os.path.join(args.out_root, "loss_sweep_summary.csv")
    if os.path.isfile(summary_path):
        try:
            df_prev = pd.read_csv(summary_path)
            df = pd.concat([df_prev, df], ignore_index=True)
        except Exception:
            pass
    df.to_csv(summary_path, index=False)
    print(f"\n[LOGGED] {summary_path}")

    stats = (
        df.groupby("recon_type")["rmse_single"]
          .agg(n="count", mean="mean", std="std", var="var", min="min", max="max")
          .reset_index()
          .sort_values("mean")
    )
    stats_path = os.path.join(args.out_root, "loss_sweep_stats.csv")
    stats.to_csv(stats_path, index=False)

    print("\n[STATS]")
    print(stats)
    print(f"[LOGGED] {stats_path}")


if __name__ == "__main__":
    main()
