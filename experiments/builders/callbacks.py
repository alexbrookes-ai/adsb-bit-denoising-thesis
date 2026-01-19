#!/usr/bin/env python3
"""
experiments/builders/callbacks.py
----------------------------------------------------------------------
Training callbacks. (DROP-IN)

Fixes:
- Monitor the correct validation metric produced by your VAE training loop.
  Your logs show: val_total_loss / val_reconstruction_loss / val_kl_loss
  (NOT val_loss), so callbacks were silently no-op'ing.

Behavior:
- Default monitor: val_total_loss (mode="min")
- Fallback: val_reconstruction_loss, then val_kl_loss, then val_loss
- Still weights-only checkpoints to avoid "unbuilt model" save issues.
"""

import os
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


class CallbackFactory:
    """Creates training callbacks."""

    @staticmethod
    def _pick_monitor(config: dict) -> tuple[str, str]:
        """
        Choose a monitor metric that matches your logged keys.
        Returns (monitor_name, mode).

        Priority:
          1) config callbacks.monitor if provided
          2) val_total_loss (your runner prints this)
          3) val_reconstruction_loss
          4) val_kl_loss
          5) val_loss (legacy)
        """
        cb_cfg = config.get("callbacks", {}) or {}
        user_mon = cb_cfg.get("monitor", None)
        user_mode = cb_cfg.get("mode", None)

        if user_mon:
            mon = str(user_mon)
            mode = str(user_mode or ("max" if "acc" in mon.lower() else "min")).lower()
            if mode not in ("min", "max"):
                mode = "min"
            return mon, mode

        # Your training prints total_loss/reconstruction_loss/kl_loss and their val_*
        for mon in ("val_total_loss", "val_reconstruction_loss", "val_kl_loss", "val_loss"):
            return mon, "min"

        return "val_total_loss", "min"

    @staticmethod
    def make_callbacks(out_dir: str, config: dict):
        """
        Create callbacks and return (callbacks_list, best_weights_path).
        """
        os.makedirs(out_dir, exist_ok=True)

        ckpt_cfg = config.get("checkpoints", {}) or {}
        es_cfg = config.get("early_stop", {}) or {}
        lp_cfg = config.get("lr_plateau", {}) or {}

        callbacks = []
        best_weights_path = None

        monitor, mode = CallbackFactory._pick_monitor(config)

        # Checkpoint (weights-only to avoid unbuilt model issues)
        if bool(ckpt_cfg.get("enabled", True)):
            ckpt_dir = os.path.join(out_dir, "ckpt")
            os.makedirs(ckpt_dir, exist_ok=True)
            best_weights_path = os.path.join(ckpt_dir, "best.weights.h5")

            callbacks.append(
                ModelCheckpoint(
                    best_weights_path,
                    monitor=monitor,
                    mode=mode,
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=1,
                )
            )

        # Early stopping
        if bool(es_cfg.get("enabled", True)):
            callbacks.append(
                EarlyStopping(
                    monitor=monitor,
                    patience=int(es_cfg.get("patience", 8)),
                    mode=mode,
                    restore_best_weights=False,  # Load manually from checkpoint
                    verbose=1,
                )
            )

        # Learning rate plateau
        if bool(lp_cfg.get("enabled", True)):
            callbacks.append(
                ReduceLROnPlateau(
                    monitor=monitor,
                    factor=float(lp_cfg.get("factor", 0.5)),
                    patience=int(lp_cfg.get("patience", 1)),
                    min_lr=float(lp_cfg.get("min_lr", 1e-6)),
                    mode=mode,
                    verbose=1,
                )
            )

        print(f"[CALLBACKS] monitor={monitor} mode={mode} "
              f"(ckpt={ckpt_cfg.get('enabled', True)}, "
              f"early_stop={es_cfg.get('enabled', True)}, "
              f"lr_plateau={lp_cfg.get('enabled', True)})")

        return callbacks, best_weights_path
