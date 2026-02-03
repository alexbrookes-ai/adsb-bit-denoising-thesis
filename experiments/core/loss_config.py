"""
experiments/core/loss_config.py
----------------------------------------------------------------------
Loss configuration management.

DROP-IN (updated 2026-02-02)

What this update fixes / adds:
- Ensures config['loss'] exists and is a dict; also pulls legacy top-level keys
  INTO config['loss'] (not only mirroring outwards).
- Canonicalizes recon_type string (strip/lower).
- Resets soft-value warmup counters (same as before, but safer).
- Calls training.losses.configure_loss(loss_cfg) if present.
- Mirrors selected loss keys to top-level for legacy modules (same as before).
- Verifies live loss config if training.losses exposes _LOSS_CFG.
"""

from __future__ import annotations

from typing import Any, Dict

import training.losses as losses_mod


class LossConfigurator:
    """Manages loss configuration."""

    # Keys we support in both legacy top-level and nested loss cfg
    _LOSS_KEYS = [
        "recon_type",
        "soft_value_lambda",
        "huber_delta",
        "soft_value_normalize",
        "soft_value_scale",
        "ieee_weight_sign",
        "ieee_weight_exp",
        "ieee_weight_mant",
        "ieee_bit_weights_32",   # important for bitexp
        "brier_lambda",
        "entropy_lambda",
        "validfloat_lambda",
    ]

    @staticmethod
    def configure(config: Dict[str, Any]) -> None:
        """Configure losses based on config."""
        if not isinstance(config, dict):
            raise TypeError(f"[LOSS][ERROR] config must be dict, got {type(config)}")

        loss_cfg = config.get("loss", {})
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}
            config["loss"] = loss_cfg

        # 1) Pull legacy top-level keys into loss_cfg (so runner policy sees it)
        LossConfigurator._pull_from_top_level(config, loss_cfg)

        # 2) Canonicalize
        LossConfigurator._canonicalize(loss_cfg)

        # 3) Reset warmup / stateful counters (soft-value schedules)
        LossConfigurator._reset_warmup()

        # 4) Delegate to training.losses if it exposes configure_loss()
        configure_fn = getattr(losses_mod, "configure_loss", None)
        if callable(configure_fn):
            try:
                configure_fn(loss_cfg)
            except Exception as e:
                print(f"[WARN] Loss configuration failed in training.losses.configure_loss: {e}")

        # 5) Mirror loss keys back to top-level for legacy compatibility
        LossConfigurator._mirror_to_top_level(config, loss_cfg)

        # 6) Verify
        LossConfigurator._verify_config(config)

    @staticmethod
    def _pull_from_top_level(config: Dict[str, Any], loss_cfg: Dict[str, Any]) -> None:
        """
        If older configs/CLI overrides wrote loss params at top-level, move them
        into config['loss'] unless config['loss'] already specifies them.
        """
        for k in LossConfigurator._LOSS_KEYS:
            if k not in loss_cfg and k in config:
                loss_cfg[k] = config[k]

        # Additional legacy spellings / aliases
        # - Some older configs used 'loss_type' or top-level 'recon_type' only.
        if "recon_type" not in loss_cfg:
            lt = config.get("loss_type", None)
            if isinstance(lt, str) and lt.strip():
                loss_cfg["recon_type"] = lt.strip()

        # - Some older code uses 'recon' or 'reconstruction' naming; best effort only.
        if "recon_type" not in loss_cfg:
            for alt in ("recon", "reconstruction", "reconstruction_type"):
                v = config.get(alt, None)
                if isinstance(v, str) and v.strip():
                    loss_cfg["recon_type"] = v.strip()
                    break

    @staticmethod
    def _canonicalize(loss_cfg: Dict[str, Any]) -> None:
        """
        Canonicalize common fields (mainly recon_type).
        """
        rt = loss_cfg.get("recon_type", None)
        if isinstance(rt, str):
            loss_cfg["recon_type"] = rt.strip().lower()

    @staticmethod
    def _mirror_to_top_level(config: Dict[str, Any], loss_cfg: Dict[str, Any]) -> None:
        """Mirror loss keys to top level for legacy compatibility."""
        for k in LossConfigurator._LOSS_KEYS:
            if k in loss_cfg:
                config[k] = loss_cfg[k]

    @staticmethod
    def _reset_warmup() -> None:
        """Reset soft-value warmup counter."""
        reset_fn = getattr(losses_mod, "reset_soft_value_warmup", None)
        if callable(reset_fn):
            try:
                reset_fn()
                return
            except Exception:
                pass

        # Try direct variable access (best effort)
        for name in ("_SV_STEP", "SV_STEP", "_soft_value_step"):
            if hasattr(losses_mod, name):
                try:
                    v = getattr(losses_mod, name)
                    if hasattr(v, "assign"):
                        v.assign(0)
                        return
                except Exception:
                    pass

    @staticmethod
    def _verify_config(config: Dict[str, Any]) -> None:
        """Verify loss configuration was applied."""
        loss_cfg = config.get("loss", {})
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}

        requested = str(loss_cfg.get("recon_type", "")).strip().lower()

        # Print and check live config, if training.losses exposes it
        live_cfg = getattr(losses_mod, "_LOSS_CFG", None)
        if isinstance(live_cfg, dict):
            live = str(live_cfg.get("recon_type", "")).strip().lower()
            print(f"[LOSS] Requested: '{requested}', Live: '{live}'")

            if requested and live and live != requested:
                print("[WARN] Loss mismatch! This may indicate a label-only sweep or "
                      "a configure_loss() path that ignores config['loss'].")
        else:
            # Still helpful to print requested
            if requested:
                print(f"[LOSS] Requested recon_type: '{requested}' (no live _LOSS_CFG exposed)")
