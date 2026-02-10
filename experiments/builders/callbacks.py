#!/usr/bin/env python3
"""
experiments/builders/callbacks.py
----------------------------------------------------------------------

Training callbacks. (DROP-IN)

Fixes:
- Honor monitor settings coming from exp_runner / wrappers (training.* and callbacks.*)
- If recon_type is RMSE, default monitor becomes val_reconstruction_loss (repo policy)
- Avoid silent fallback to val_total_loss when runner intended val_reconstruction_loss
"""

import os
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


def _get(cfg: dict, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


class CallbackFactory:
    """Creates training callbacks."""

    @staticmethod
    def _infer_default_monitor(config: dict) -> str:
        # Policy: RMSE recon -> monitor recon loss, else monitor total loss for VAE.
        recon = _get(config, "loss", "recon_type", default=None)
        if isinstance(recon, str) and recon.lower() == "rmse":
            return "val_reconstruction_loss"
        return "val_total_loss"

    @staticmethod
    def _resolve_monitor(config: dict) -> tuple[str, str]:
        """
        Returns (monitor_name, mode).

        Precedence (highest -> lowest):
          1) training.early_stop_monitor / training.ckpt_monitor (if present)
          2) training.monitor
          3) callbacks.monitor
          4) default inferred from loss.recon_type (rmse -> val_reconstruction_loss)
        """
        tr_cfg = _get(config, "training", default={}) or {}
        cb_cfg = _get(config, "callbacks", default={}) or {}

        # Prefer explicit training monitors (your wrappers tend to set these)
        mon = (
            tr_cfg.get("early_stop_monitor")
            or tr_cfg.get("ckpt_monitor")
            or tr_cfg.get("monitor")
            or cb_cfg.get("monitor")
        )

        if not mon:
            mon = CallbackFactory._infer_default_monitor(config)

        mon = str(mon)

        # Mode: explicit callbacks.mode if present, else infer from name
        mode = cb_cfg.get("mode", None)
        if mode:
            mode = str(mode).lower()
        else:
            mode = "max" if "acc" in mon.lower() else "min"
        if mode not in ("min", "max"):
            mode = "min"

        return mon, mode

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

        monitor, mode = CallbackFactory._resolve_monitor(config)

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
                    restore_best_weights=False,  # load manually from checkpoint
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

        print(
            f"[CALLBACKS] monitor={monitor} mode={mode} "
            f"(ckpt={ckpt_cfg.get('enabled', True)}, "
            f"early_stop={es_cfg.get('enabled', True)}, "
            f"lr_plateau={lp_cfg.get('enabled', True)})"
        )

        return callbacks, best_weights_path
