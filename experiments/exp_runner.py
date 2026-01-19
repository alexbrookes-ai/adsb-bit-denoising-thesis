#!/usr/bin/env python3
"""
experiments/exp_runner.py
----------------------------------------------------------------------
Main experiment runner - orchestrates training and evaluation.

Refactored from exp1_run.py (2026-01-11) into modular components.

DIRECTORY STRUCTURE:
--------------------
This runner coordinates multiple specialized modules:

experiments/
├── exp_runner.py              ← You are here (main orchestrator)
├── core/                      ← Infrastructure (GPU, config, paths, loss)
│   ├── environment.py         - TensorFlow/GPU setup
│   ├── config_manager.py      - YAML/JSON config loading & merging
│   ├── paths.py               - Path resolution & output directories
│   └── loss_config.py         - Loss function configuration
├── data/                      ← Data discovery & preprocessing
│   ├── file_discovery.py      - BER-aware noise/clean file pairing
│   ├── sampling.py            - Stratified sampling for evaluation
│   ├── superwindow.py         - Attention over Observations (AoO) packing
│   └── dataset_builder.py     - TensorFlow dataset creation
├── builders/                  ← Model building utilities
│   ├── model_builder.py       - VAE construction orchestration
│   ├── adjacency.py           - GNN adjacency matrix generation
│   └── callbacks.py           - Training callbacks (checkpoints, early stop)
├── trainers/                  ← Training strategies
│   ├── standard_trainer.py    - Standard fit() training
│   └── curriculum_trainer.py  - Per-epoch curriculum training
└── exp_evaluation/            ← Training-time evaluation
    └── evaluator.py           - Stratified evaluation & metrics

UNCHANGED REPO MODULES (used by above):
---------------------------------------
models/                        ← VAE architectures (vae_model.py, encoders, decoders)
training/                      ← Loss functions (losses.py)
data_processing/               ← Data loaders (loader.py, bit_utils.py)
utils/                         ← Utilities (adjacency_builder.py)
evaluation/                    ← Final analysis scripts (separate from exp_evaluation/)

DROP-IN (updated 2026-01-19)

Fixes / Guardrails:
- Injects resolved paths (output_dir, clean_dir, noise_dir) into config BEFORE
  saving effective_config.json. This prevents downstream modules from seeing
  output_dir=None and skipping writes.
- Also injects run_name into config for traceability.
- Adds post-train / post-eval checks to ensure expected artifacts exist
  (ckpt + eval CSVs). If missing, prints a short directory listing to make the
  failure mode obvious.

Training sampling correctness (carried):
- Standard training defaults to BER-balanced sampling (equal representation
  across BER buckets) via FileDiscovery.get_train_data(balance_by_ber=True),
  UNLESS per-epoch curriculum learning is enabled.
- CLI --max_train_windows is injected into config['training']['max_train_windows']
  so FileDiscovery (and trainers) can honor the cap consistently.

NEW:
- Adds --eval_only: skip training, load best weights if present, run evaluation.
  This enables exp2_decoders.py --eval_only to work without retraining.
"""

import os
import sys
import argparse
from typing import Optional


# Add repo root to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    """Parse command line arguments."""
    ap = argparse.ArgumentParser(description="Experiment runner for VAE training/evaluation")

    # Core config
    ap.add_argument("--config", required=True, help="Path to base YAML config")
    ap.add_argument("--config_override", default=None, help="Path to JSON config overrides")
    ap.add_argument("--run_name", default=None, help="Override output run name/directory")

    # Superwindow (AoO) overrides
    ap.add_argument("--ao_k", type=int, default=None, help="Override superwindow k")
    ap.add_argument("--ao_stride", type=int, default=None, help="Override superwindow stride")

    # Training overrides
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs")
    ap.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    ap.add_argument("--max_train_windows", type=int, default=None,
                    help="Cap training windows (memory safety)")

    # Evaluation overrides
    ap.add_argument("--eval_n_per_ber", type=int, default=None,
                    help="Stratified sample size per BER")
    ap.add_argument("--eval_use_single_file", action="store_true",
                    help="Legacy mode: eval only on single val file")
    ap.add_argument("--eval_save_bits_npz", action="store_true",
                    help="Export y_pred/y_true bits for exp0 metrics")

    # NEW: evaluation-only mode (skip training)
    ap.add_argument("--eval_only", action="store_true",
                    help="Skip training; load best weights if present; run evaluation only.")

    return ap.parse_args()


def _print_dir_tree(root: str, max_files: int = 120) -> None:
    """Best-effort debug listing (kept short)."""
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


def _inject_resolved_paths_into_config(config: dict, path_mgr, out_dir: str) -> None:
    """
    CRITICAL:
    Many downstream modules read output_dir/clean_dir/noise_dir from config
    (not from constructor args). If these are missing, they may skip writing.
    """
    if not isinstance(config, dict):
        return

    config["run_name"] = getattr(path_mgr, "run_name", config.get("run_name"))
    config["output_dir"] = out_dir

    paths = config.setdefault("paths", {})
    if isinstance(paths, dict):
        paths["output_dir"] = out_dir
        paths["clean_dir"] = getattr(path_mgr, "clean_dir", paths.get("clean_dir"))
        paths["noise_dir"] = getattr(path_mgr, "noise_dir", paths.get("noise_dir"))

    # Keep top-level mirrors too (some code uses these)
    if "clean_dir" not in config:
        config["clean_dir"] = getattr(path_mgr, "clean_dir", None)
    if "noise_dir" not in config:
        config["noise_dir"] = getattr(path_mgr, "noise_dir", None)


def _inject_cli_training_overrides_into_config(config: dict, args) -> None:
    """
    Ensure CLI overrides are visible to modules that read config directly
    (e.g., FileDiscovery BER-balancing logic and DatasetBuilder).
    """
    if not isinstance(config, dict):
        return

    tr_cfg = config.setdefault("training", {})
    if isinstance(tr_cfg, dict):
        if args.epochs is not None:
            tr_cfg["epochs"] = int(args.epochs)
        if args.batch_size is not None:
            tr_cfg["batch_size"] = int(args.batch_size)
        if args.max_train_windows is not None:
            tr_cfg["max_train_windows"] = int(args.max_train_windows)

    # evaluation passthrough mirrors (some modules read config['evaluation'])
    ev_cfg = config.setdefault("evaluation", {})
    if isinstance(ev_cfg, dict):
        if args.eval_n_per_ber is not None:
            ev_cfg["n_per_ber"] = int(args.eval_n_per_ber)
        if args.eval_save_bits_npz:
            ev_cfg["save_bits_npz"] = True

    # AoO passthrough mirrors (some modules read config['superwindow'])
    sw_cfg = config.setdefault("superwindow", {})
    if isinstance(sw_cfg, dict):
        if args.ao_k is not None:
            sw_cfg["ao_k"] = int(args.ao_k)
        if args.ao_stride is not None:
            sw_cfg["ao_stride"] = int(args.ao_stride)


def _find_best_weights_path(out_dir: str) -> Optional[str]:
    """
    Best-effort checkpoint discovery.

    Priority:
      1) <out_dir>/ckpt/best.weights.h5
      2) newest *.weights.h5 under <out_dir>/ckpt/
    """
    ckpt_dir = os.path.join(out_dir, "ckpt")
    p1 = os.path.join(ckpt_dir, "best.weights.h5")
    if os.path.exists(p1):
        return p1

    if not os.path.isdir(ckpt_dir):
        return None

    try:
        cands = [
            os.path.join(ckpt_dir, fn)
            for fn in os.listdir(ckpt_dir)
            if fn.endswith(".weights.h5")
        ]
        if not cands:
            return None
        cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return cands[0]
    except Exception:
        return None


def main():
    """Main experiment pipeline."""
    # 1. Setup environment (GPU, threads, etc.)
    from experiments.core.environment import setup_environment
    setup_environment()

    # 2. Parse arguments
    args = parse_args()

    # 3. Load and configure
    from experiments.core.config_manager import ConfigManager
    from experiments.core.paths import PathManager
    from experiments.data.file_discovery import FileDiscovery
    from experiments.builders.model_builder import ModelBuilder
    from experiments.trainers.standard_trainer import StandardTrainer
    from experiments.trainers.curriculum_trainer import CurriculumTrainer
    from experiments.exp_evaluation.evaluator import Evaluator

    config_mgr = ConfigManager(args.config)
    config_mgr.apply_overrides(args)
    config = config_mgr.config

    # Ensure CLI overrides are written into config dict for downstream modules
    _inject_cli_training_overrides_into_config(config, args)

    # 4. Setup paths and output directory
    path_mgr = PathManager(config, args.run_name)
    out_dir = path_mgr.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Inject resolved dirs into config BEFORE saving effective config
    _inject_resolved_paths_into_config(config, path_mgr, out_dir)

    # Save effective config (now contains output_dir/paths.output_dir/etc.)
    config_mgr.save_effective_config(out_dir)

    print(f"\n{'='*70}")
    print(f"Experiment: {path_mgr.run_name}")
    print(f"Output: {out_dir}")
    print(f"{'='*70}\n")

    # 5. Discover and prepare data
    file_discovery = FileDiscovery(
        noise_dir=path_mgr.noise_dir,
        clean_dir=path_mgr.clean_dir,
        config=config
    )

    # Get initial data for model shape initialization
    init_data = file_discovery.get_init_data()

    # 6. Build model
    model_builder = ModelBuilder(config, init_data)
    vae = model_builder.build()

    # ------------------------------------------------------------------
    # NEW: Eval-only mode (skip training, load weights if available)
    # ------------------------------------------------------------------
    if bool(getattr(args, "eval_only", False)):
        print("[INFO] Eval-only mode: skipping training")

        wpath = _find_best_weights_path(out_dir)
        if wpath:
            print(f"[INFO] Loading weights: {wpath}")
            try:
                vae.load_weights(wpath)
            except Exception as e:
                print(f"[WARN] Failed to load weights from {wpath}: {e}")
        else:
            print("[WARN] No checkpoint weights found. "
                  "Evaluation will run with current model weights (likely random).")
            ckpt_dir = os.path.join(out_dir, "ckpt")
            if os.path.isdir(ckpt_dir):
                _print_dir_tree(ckpt_dir, max_files=60)

        evaluator = Evaluator(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir,
            use_single_file=args.eval_use_single_file
        )
        evaluator.evaluate()

        # Post-eval guardrail: ensure eval CSV exists
        eval_per_ber = os.path.join(out_dir, "eval_per_ber.csv")
        eval_per_file = os.path.join(out_dir, "eval_per_file.csv")
        if not os.path.exists(eval_per_ber):
            print(f"[WARN] Missing expected artifact: {eval_per_ber}")
            print("[WARN] This will cause exp2 aggregation to produce no summary_per_ber.csv.")
            _print_dir_tree(out_dir)
        else:
            print(f"[OK] Found eval_per_ber.csv: {eval_per_ber}")

        if not os.path.exists(eval_per_file):
            print(f"[WARN] Missing expected artifact: {eval_per_file}")

        print(f"\n{'='*70}")
        print(f"[DONE] Eval-only complete!")
        print(f"Results saved to: {out_dir}")
        print(f"{'='*70}\n")
        return

    # 7. Train
    curriculum_config = config.get("train_curriculum", {}) or {}
    use_curriculum = (
        bool(curriculum_config.get("enabled", False)) and
        bool(curriculum_config.get("per_epoch", False))
    )

    # Default to BER-balanced training unless curriculum is enabled
    tr_cfg = config.setdefault("training", {})
    if isinstance(tr_cfg, dict) and ("balance_ber" not in tr_cfg):
        tr_cfg["balance_ber"] = (not use_curriculum)

    if use_curriculum:
        trainer = CurriculumTrainer(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir
        )
    else:
        # Standard mode: request BER-balanced training set by default
        train_data = file_discovery.get_train_data(
            balance_by_ber=bool((config.get("training", {}) or {}).get("balance_ber", True))
        )
        trainer = StandardTrainer(
            vae=vae,
            config=config,
            train_data=train_data,
            out_dir=out_dir
        )

    trainer.train()

    # Guardrail: show what trainer believes best_weights_path is
    if getattr(trainer, "best_weights_path", None):
        print(f"[INFO] trainer.best_weights_path={trainer.best_weights_path}")

    # Reload best weights if available
    if getattr(trainer, "best_weights_path", None) and os.path.exists(trainer.best_weights_path):
        print(f"\n[INFO] Reloading best weights from {trainer.best_weights_path}")
        try:
            vae.load_weights(trainer.best_weights_path)
        except Exception as e:
            print(f"[WARN] Failed to load best weights: {e}")
    else:
        # Fallback: try to discover weights under out_dir/ckpt
        wpath = _find_best_weights_path(out_dir)
        if wpath:
            print(f"\n[INFO] Reloading discovered weights from {wpath}")
            try:
                vae.load_weights(wpath)
            except Exception as e:
                print(f"[WARN] Failed to load discovered weights: {e}")

    # 8. Evaluate
    evaluator = Evaluator(
        vae=vae,
        config=config,
        file_discovery=file_discovery,
        out_dir=out_dir,
        use_single_file=args.eval_use_single_file
    )
    evaluator.evaluate()

    # Post-eval guardrail: ensure eval CSV exists
    eval_per_ber = os.path.join(out_dir, "eval_per_ber.csv")
    eval_per_file = os.path.join(out_dir, "eval_per_file.csv")
    if not os.path.exists(eval_per_ber):
        print(f"[WARN] Missing expected artifact: {eval_per_ber}")
        print("[WARN] This will cause exp2 aggregation to produce no summary_per_ber.csv.")
        _print_dir_tree(out_dir)
    else:
        print(f"[OK] Found eval_per_ber.csv: {eval_per_ber}")

    if not os.path.exists(eval_per_file):
        print(f"[WARN] Missing expected artifact: {eval_per_file}")

    # Optional: also check ckpt existence
    ckpt_dir = os.path.join(out_dir, "ckpt")
    if not os.path.isdir(ckpt_dir):
        print(f"[WARN] Missing ckpt dir: {ckpt_dir} (callbacks may be disabled or not writing)")

    print(f"\n{'='*70}")
    print(f"[DONE] Experiment complete!")
    print(f"Results saved to: {out_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
