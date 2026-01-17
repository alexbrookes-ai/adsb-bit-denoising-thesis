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
"""

import os
import sys
import argparse
from datetime import datetime

# Add repo root to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.core.environment import setup_environment
from experiments.core.config_manager import ConfigManager
from experiments.core.paths import PathManager
from experiments.data.file_discovery import FileDiscovery
from experiments.builders.model_builder import ModelBuilder
from experiments.trainers.standard_trainer import StandardTrainer
from experiments.trainers.curriculum_trainer import CurriculumTrainer
from experiments.exp_evaluation.evaluator import Evaluator


def parse_args():
    """Parse command line arguments."""
    ap = argparse.ArgumentParser(description="Experiment runner for VAE training")
    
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
    
    return ap.parse_args()


def main():
    """Main experiment pipeline."""
    # 1. Setup environment (GPU, threads, etc.)
    setup_environment()
    
    # 2. Parse arguments
    args = parse_args()
    
    # 3. Load and configure
    config_mgr = ConfigManager(args.config)
    config_mgr.apply_overrides(args)
    config = config_mgr.config
    
    # 4. Setup paths and output directory
    path_mgr = PathManager(config, args.run_name)
    out_dir = path_mgr.out_dir
    
    # Save effective config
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
    
    # 7. Train
    curriculum_config = config.get("train_curriculum", {})
    use_curriculum = (
        curriculum_config.get("enabled", False) and 
        curriculum_config.get("per_epoch", False)
    )
    
    if use_curriculum:
        trainer = CurriculumTrainer(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir
        )
    else:
        trainer = StandardTrainer(
            vae=vae,
            config=config,
            train_data=file_discovery.get_train_data(),
            out_dir=out_dir
        )
    
    trainer.train()
    
    # Reload best weights if available
    if trainer.best_weights_path and os.path.exists(trainer.best_weights_path):
        print(f"\n[INFO] Reloading best weights from {trainer.best_weights_path}")
        try:
            vae.load_weights(trainer.best_weights_path)
        except Exception as e:
            print(f"[WARN] Failed to load best weights: {e}")
    
    # 8. Evaluate
    evaluator = Evaluator(
        vae=vae,
        config=config,
        file_discovery=file_discovery,
        out_dir=out_dir,
        use_single_file=args.eval_use_single_file
    )
    
    evaluator.evaluate()
    
    print(f"\n{'='*70}")
    print(f"[DONE] Experiment complete!")
    print(f"Results saved to: {out_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()