# experiments/builders/callbacks.py

import os
from typing import Any, Dict, List, Optional, Tuple

import tensorflow as tf


def _get_recon_type(config: Dict[str, Any]) -> Optional[str]:
    """Best-effort recon_type detection across common config shapes."""
    if not isinstance(config, dict):
        return None
    loss = config.get("loss", {}) or {}
    if isinstance(loss, dict):
        rt = loss.get("recon_type", None) or loss.get("reconstruction", None) or loss.get("type", None)
        if isinstance(rt, str) and rt.strip():
            return rt.strip().lower()
    return None


def _resolve_monitor(config: Dict[str, Any]) -> str:
    """
    Single source of truth for callback monitoring.

    Resolution order:
      1) training.monitor
      2) early_stop.monitor
      3) top-level monitor
      4) callbacks.monitor (common alt)
      5) early_stop_monitor (common alt)
      6) fallback:
         - if loss.recon_type == "rmse" -> val_reconstruction_loss
         - else -> val_total_loss

    Backward compat:
      - val_loss -> val_total_loss
    """
    tr = (config.get("training", {}) or {}) if isinstance(config, dict) else {}
    es = (config.get("early_stop", {}) or {}) if isinstance(config, dict) else {}
    cb = (config.get("callbacks", {}) or {}) if isinstance(config, dict) else {}

    candidates: List[Optional[str]] = []

    if isinstance(tr, dict):
        candidates.append(tr.get("monitor", None))
        # some older wrappers store it here
        candidates.append(tr.get("early_stop_monitor", None))
    if isinstance(es, dict):
        candidates.append(es.get("monitor", None))
    candidates.append(config.get("monitor", None))
    if isinstance(cb, dict):
        candidates.append(cb.get("monitor", None))
    # some CLIs/wrappers store it as a flat key
    candidates.append(config.get("early_stop_monitor", None))

    monitor: Optional[str] = None
    for c in candidates:
        if isinstance(c, str) and c.strip():
            monitor = c.strip()
            break

    # Backward compat mapping
    if monitor == "val_loss":
        monitor = "val_total_loss"

    # Fallback policy (critical): if nothing specified, prefer recon metric for RMSE runs
    if not monitor:
        recon_type = _get_recon_type(config)
        if recon_type == "rmse":
            monitor = "val_reconstruction_loss"
        else:
            monitor = "val_total_loss"

    return monitor


class CallbackFactory:
    @staticmethod
    def make_callbacks(out_dir: str, config: Dict[str, Any]) -> Tuple[List[tf.keras.callbacks.Callback], Optional[str]]:
        os.makedirs(out_dir, exist_ok=True)
        ckpt_dir = os.path.join(out_dir, "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)

        # --- resolve monitor from config (DO NOT override explicit user config) ---
        monitor = _resolve_monitor(config)

        # early stop config
        es = (config.get("early_stop", {}) or {})
        es_enabled = bool(es.get("enabled", True))
        es_patience = int(es.get("patience", 10))
        es_min_delta = float(es.get("min_delta", 0.0))
        es_mode = str(es.get("mode", "min")).strip() or "min"
        es_restore = bool(es.get("restore_best_weights", True))

        # lr plateau config
        lr_plateau = (config.get("lr_plateau", {}) or {})
        lr_enabled = bool(lr_plateau.get("enabled", False))

        best_weights_path = os.path.join(ckpt_dir, "best.weights.h5")
        cbs: List[tf.keras.callbacks.Callback] = []

        # ReduceLROnPlateau (only if enabled)
        if lr_enabled:
            cbs.append(
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor=monitor,
                    factor=float(lr_plateau.get("factor", 0.5)),
                    patience=int(lr_plateau.get("patience", max(2, es_patience // 3))),
                    min_lr=float(lr_plateau.get("min_lr", 1e-6)),
                    cooldown=int(lr_plateau.get("cooldown", 1)),
                    mode=es_mode,
                    verbose=1,
                )
            )

        # EarlyStopping (only if enabled)
        if es_enabled:
            cbs.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    patience=es_patience,
                    min_delta=es_min_delta,
                    restore_best_weights=es_restore,
                    mode=es_mode,
                    verbose=1,
                )
            )

        # ModelCheckpoint (weights-only; matches exp_runner reload logic)
        cbs.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=best_weights_path,
                monitor=monitor,
                save_best_only=True,
                save_weights_only=True,
                mode=es_mode,
                verbose=1,
            )
        )

        # Print the truth so your dashboard reflects reality
        print(
            f"[CALLBACKS] monitor={monitor} mode={es_mode} "
            f"(ckpt=True, early_stop={es_enabled}, lr_plateau={lr_enabled})"
        )

        return cbs, best_weights_path
