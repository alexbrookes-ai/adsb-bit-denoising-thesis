"""
experiments/core/config_manager.py
----------------------------------------------------------------------
Configuration loading, merging, and validation.
"""

import os
import json
import yaml
import random
import numpy as np
import tensorflow as tf
from typing import Optional


class ConfigManager:
    """Manages experiment configuration loading and merging."""

    def __init__(self, config_path: str):
        """
        Initialize config manager.

        Args:
            config_path: Path to base YAML config file
        """
        self.config_path = config_path
        self.config = self._load_yaml(config_path)
        self._set_defaults()

        # NOTE:
        # We DO NOT set seeds here anymore, because config_override / CLI overrides
        # can change the seed. We set seeds after apply_overrides().
        # (If some code relies on a seed early, it should read config['seed']
        #  but global RNG state should be set after overrides.)
        seed = int(self.config.get("seed", 1337))
        print(f"[CONFIG] Loaded base config (seed={seed})")

    def _load_yaml(self, path: str) -> dict:
        """Load YAML config file."""
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}

    def _set_defaults(self):
        """Set conservative defaults for memory safety."""
        if "training" not in self.config:
            self.config["training"] = {}

        # Keep your prior defaults
        self.config["training"].setdefault("batch_size", 16)
        self.config.setdefault("performance", {})
        self.config["performance"].setdefault("gpu_mem_cap_mb", 28000)

        # Sensible training/eval defaults to support your new behavior
        self.config["training"].setdefault("balance_ber", True)
        self.config.setdefault("evaluation", {})
        self.config["evaluation"].setdefault("n_per_ber", 100)

    def _set_seed(self):
        """Set random seeds for reproducibility (TF/NumPy/Python)."""
        seed = int(self.config.get("seed", 1337))
        tf.random.set_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        print(f"[CONFIG] Random seed set to {seed}")

    def apply_overrides(self, args):
        """
        Apply config overrides from file and CLI args.

        Args:
            args: Argparse namespace with override arguments
        """
        # File-based overrides (JSON)
        if args.config_override and os.path.isfile(args.config_override):
            with open(args.config_override, "r") as f:
                overrides = json.load(f)
                self.config = self._deep_update(self.config, overrides)
                print(f"[CONFIG] Applied overrides from {args.config_override}")

        # CLI argument overrides (highest priority)
        self._apply_cli_overrides(args)

        # CRITICAL: set seeds AFTER all overrides are applied
        self._set_seed()

    def _apply_cli_overrides(self, args):
        """Apply CLI argument overrides to config."""
        # -------------------------
        # Training overrides
        # -------------------------
        if getattr(args, "epochs", None) is not None:
            self.config.setdefault("training", {})["epochs"] = int(args.epochs)

        if getattr(args, "batch_size", None) is not None:
            self.config.setdefault("training", {})["batch_size"] = int(args.batch_size)

        # IMPORTANT: your balanced training code reads training.max_train_windows
        if getattr(args, "max_train_windows", None) is not None:
            self.config.setdefault("training", {})["max_train_windows"] = int(args.max_train_windows)

        # -------------------------
        # Superwindow overrides
        # -------------------------
        if getattr(args, "ao_k", None) is not None:
            sw = self.config.setdefault("attn_superwindow", {})
            sw["num_windows"] = int(args.ao_k)
            self.config["use_superwindow_packing"] = True

        if getattr(args, "ao_stride", None) is not None:
            sw = self.config.setdefault("attn_superwindow", {})
            sw["stride"] = int(args.ao_stride)

        # -------------------------
        # Evaluation overrides
        # -------------------------
        if getattr(args, "eval_n_per_ber", None) is not None:
            self.config.setdefault("evaluation", {})["n_per_ber"] = int(args.eval_n_per_ber)

        if getattr(args, "eval_save_bits_npz", False):
            self.config.setdefault("evaluation", {})["save_bits_npz"] = True

    def _deep_update(self, base: dict, upd: dict) -> dict:
        """Recursively update nested dictionaries."""
        for k, v in (upd or {}).items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                self._deep_update(base[k], v)
            else:
                base[k] = v
        return base

    def save_effective_config(self, out_dir: str):
        """Save the effective merged config to output directory."""
        os.makedirs(out_dir, exist_ok=True)
        config_path = os.path.join(out_dir, "effective_config.json")
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=2, sort_keys=True)
        print(f"[CONFIG] Saved effective config to {config_path}")

    def get_variant_name(self) -> str:
        """Extract variant name from config filename."""
        import re
        basename = os.path.basename(self.config_path)
        match = re.match(r"exp1_(.+?)\.ya?ml$", basename)
        return match.group(1) if match else basename.replace(".yaml", "").replace(".yml", "")
