"""
experiments/core/config_manager.py
----------------------------------------------------------------------
Configuration loading, merging, and validation.

DROP-IN (updated 2026-02-02)

What this update fixes / adds:
- Aligns superwindow CLI overrides with the canonical schema:
    config['superwindow']['ao_k'], config['superwindow']['ao_stride']
  while still writing legacy aliases (attn_superwindow) for backward compatibility.
- Adds CLI override support for:
    * round robin training flags/knobs
    * early stopping flags/knobs
    * (optional) hard mining knobs under training.hard_mining
- Keeps deterministic seeding AFTER all overrides are applied.
"""

from __future__ import annotations

import os
import json
import yaml
import random
from typing import Any, Dict, Optional

import numpy as np
import tensorflow as tf


class ConfigManager:
    """Manages experiment configuration loading and merging."""

    def __init__(self, config_path: str):
        """
        Initialize config manager.

        Args:
            config_path: Path to base YAML config file
        """
        self.config_path = config_path
        self.config: Dict[str, Any] = self._load_yaml(config_path)
        self._set_defaults()

        # NOTE:
        # Do NOT set RNG seeds here because CLI / config_override can change seed.
        seed = int(self.config.get("seed", 1337))
        print(f"[CONFIG] Loaded base config (seed={seed})")

    # -------------------------------------------------------------------------
    # IO + defaults
    # -------------------------------------------------------------------------

    def _load_yaml(self, path: str) -> Dict[str, Any]:
        """Load YAML config file."""
        if not os.path.isfile(path):
            raise FileNotFoundError(f"[CONFIG][ERROR] YAML config not found: {path}")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return data or {}

    def _set_defaults(self) -> None:
        """Set conservative defaults for memory safety and sane behavior."""
        cfg = self.config

        # training defaults
        tr = cfg.setdefault("training", {})
        if isinstance(tr, dict):
            tr.setdefault("batch_size", 16)
            tr.setdefault("balance_ber", True)  # standard trainer default

        # performance defaults
        perf = cfg.setdefault("performance", {})
        if isinstance(perf, dict):
            perf.setdefault("gpu_mem_cap_mb", 28000)

        # evaluation defaults
        ev = cfg.setdefault("evaluation", {})
        if isinstance(ev, dict):
            ev.setdefault("n_per_ber", 100)

        # early stopping defaults (runner may override)
        es = cfg.setdefault("early_stop", {})
        if isinstance(es, dict):
            es.setdefault("enabled", True)
            es.setdefault("monitor", "val_total_loss")
            es.setdefault("patience", 5)
            es.setdefault("min_delta", 0.0)
            es.setdefault("restore_best_weights", True)

        # superwindow defaults (canonical schema)
        sw = cfg.setdefault("superwindow", {})
        if isinstance(sw, dict):
            sw.setdefault("ao_k", 1)
            sw.setdefault("ao_stride", -1)

        # round robin defaults container
        rr = (cfg.setdefault("training", {}) if isinstance(cfg.get("training", {}), dict) else {})
        if isinstance(rr, dict):
            rr2 = rr.setdefault("round_robin", {})
            if isinstance(rr2, dict):
                rr2.setdefault("enabled", False)

        # hard mining defaults container (used by new trainer)
        hm = (cfg.setdefault("training", {}) if isinstance(cfg.get("training", {}), dict) else {})
        if isinstance(hm, dict):
            hm2 = hm.setdefault("hard_mining", {})
            if isinstance(hm2, dict):
                hm2.setdefault("enabled", False)
                hm2.setdefault("k_candidates", 256)
                hm2.setdefault("n_selected", 64)
                hm2.setdefault("hard_frac", 0.25)
                hm2.setdefault("score_loss", "huber")
                hm2.setdefault("huber_delta", 1.0)
                hm2.setdefault("ignore_top_frac", 0.0)

    def _set_seed(self) -> None:
        """Set random seeds for reproducibility (TF/NumPy/Python)."""
        seed = int(self.config.get("seed", 1337))
        tf.random.set_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        print(f"[CONFIG] Random seed set to {seed}")

    # -------------------------------------------------------------------------
    # Overrides
    # -------------------------------------------------------------------------

    def apply_overrides(self, args) -> None:
        """
        Apply config overrides from file and CLI args.

        Args:
            args: Argparse namespace with override arguments
        """
        # File-based overrides (JSON)
        if getattr(args, "config_override", None) and os.path.isfile(args.config_override):
            with open(args.config_override, "r") as f:
                overrides = json.load(f)
            self.config = self._deep_update(self.config, overrides)
            print(f"[CONFIG] Applied overrides from {args.config_override}")

        # CLI argument overrides (highest priority)
        self._apply_cli_overrides(args)

        # CRITICAL: set seeds AFTER all overrides are applied
        self._set_seed()

    def _apply_cli_overrides(self, args) -> None:
        """Apply CLI argument overrides to config."""
        cfg = self.config

        # -------------------------
        # Training overrides
        # -------------------------
        tr = cfg.setdefault("training", {})
        if not isinstance(tr, dict):
            tr = {}
            cfg["training"] = tr

        if getattr(args, "epochs", None) is not None:
            tr["epochs"] = int(args.epochs)

        if getattr(args, "batch_size", None) is not None:
            tr["batch_size"] = int(args.batch_size)

        if getattr(args, "max_train_windows", None) is not None:
            tr["max_train_windows"] = int(args.max_train_windows)

        # -------------------------
        # Superwindow overrides (CANONICAL: config['superwindow'])
        # -------------------------
        sw = cfg.setdefault("superwindow", {})
        if not isinstance(sw, dict):
            sw = {}
            cfg["superwindow"] = sw

        # Legacy alias maintained for older modules that still read attn_superwindow
        sw_legacy = cfg.setdefault("attn_superwindow", {})
        if not isinstance(sw_legacy, dict):
            sw_legacy = {}
            cfg["attn_superwindow"] = sw_legacy

        if getattr(args, "ao_k", None) is not None:
            sw["ao_k"] = int(args.ao_k)
            # legacy
            sw_legacy["num_windows"] = int(args.ao_k)

        if getattr(args, "ao_stride", None) is not None:
            sw["ao_stride"] = int(args.ao_stride)
            # legacy
            sw_legacy["stride"] = int(args.ao_stride)

        # -------------------------
        # Round-robin overrides
        # -------------------------
        rr = tr.setdefault("round_robin", {})
        if not isinstance(rr, dict):
            rr = {}
            tr["round_robin"] = rr

        if bool(getattr(args, "round_robin", False)):
            rr["enabled"] = True

        if getattr(args, "rr_batches_per_turn", None) is not None:
            rr["batches_per_turn"] = int(args.rr_batches_per_turn)

        if getattr(args, "rr_steps_per_epoch", None) is not None:
            rr["steps_per_epoch"] = int(args.rr_steps_per_epoch)

        if getattr(args, "rr_force_rotate_steps", None) is not None:
            rr["force_rotate_steps"] = int(args.rr_force_rotate_steps)

        if bool(getattr(args, "rr_shuffle_within_pair", False)):
            rr["shuffle_within_pair"] = True

        # -------------------------
        # Early stopping overrides
        # -------------------------
        es = cfg.setdefault("early_stop", {})
        if not isinstance(es, dict):
            es = {}
            cfg["early_stop"] = es

        if bool(getattr(args, "no_early_stop", False)):
            es["enabled"] = False
        else:
            # If flag exists in args, default behavior is enabled unless explicitly disabled.
            # Keep existing config value if caller didn't define flags.
            if "enabled" not in es:
                es["enabled"] = True

        if getattr(args, "early_stop_patience", None) is not None:
            es["patience"] = int(args.early_stop_patience)

        if getattr(args, "early_stop_monitor", None) is not None:
            mon = str(args.early_stop_monitor).strip()
            # Backward compat: repo often does not emit val_loss
            if mon == "val_loss":
                mon = "val_total_loss"
            es["monitor"] = mon

        if getattr(args, "early_stop_min_delta", None) is not None:
            es["min_delta"] = float(args.early_stop_min_delta)

        if getattr(args, "early_stop_restore_best", None) is not None:
            es["restore_best_weights"] = bool(int(args.early_stop_restore_best))

        # -------------------------
        # Evaluation overrides
        # -------------------------
        ev = cfg.setdefault("evaluation", {})
        if not isinstance(ev, dict):
            ev = {}
            cfg["evaluation"] = ev

        if getattr(args, "eval_n_per_ber", None) is not None:
            ev["n_per_ber"] = int(args.eval_n_per_ber)

        if bool(getattr(args, "eval_save_bits_npz", False)):
            ev["save_bits_npz"] = True

        # -------------------------
        # (Optional) Hard mining overrides
        # -------------------------
        # These flags may not exist yet in argparse; we only apply them if present.
        hm = tr.setdefault("hard_mining", {})
        if not isinstance(hm, dict):
            hm = {}
            tr["hard_mining"] = hm

        # Enable flag
        if getattr(args, "hard_mining", None) is not None:
            hm["enabled"] = bool(getattr(args, "hard_mining"))

        # Knobs (only if args define them)
        if getattr(args, "hard_k_candidates", None) is not None:
            hm["k_candidates"] = int(args.hard_k_candidates)
        if getattr(args, "hard_n_selected", None) is not None:
            hm["n_selected"] = int(args.hard_n_selected)
        if getattr(args, "hard_frac", None) is not None:
            hm["hard_frac"] = float(args.hard_frac)
        if getattr(args, "hard_score_loss", None) is not None:
            hm["score_loss"] = str(args.hard_score_loss).strip()
        if getattr(args, "hard_huber_delta", None) is not None:
            hm["huber_delta"] = float(args.hard_huber_delta)
        if getattr(args, "hard_ignore_top_frac", None) is not None:
            hm["ignore_top_frac"] = float(args.hard_ignore_top_frac)

    # -------------------------------------------------------------------------
    # Utils
    # -------------------------------------------------------------------------

    def _deep_update(self, base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
        """Recursively update nested dictionaries."""
        for k, v in (upd or {}).items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                self._deep_update(base[k], v)
            else:
                base[k] = v
        return base

    def save_effective_config(self, out_dir: str) -> None:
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
