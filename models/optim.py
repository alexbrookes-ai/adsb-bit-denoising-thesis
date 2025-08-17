# models/optim.py
from __future__ import annotations

import math
import tensorflow as tf


class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Cosine decay with a linear warmup.
      peak_lr:      LR at the end of warmup (and the max LR overall)
      warmup_steps: number of warmup steps (>= 0)
      total_steps:  total training steps (warmup + decay region)
      alpha:        final LR fraction of peak_lr at the end of decay (0..1)
    """
    def __init__(self, peak_lr: float, warmup_steps: int, total_steps: int, alpha: float = 0.0, name: str | None = None):
        super().__init__()
        self.peak_lr = float(peak_lr)
        self.warmup_steps = int(max(0, warmup_steps))
        self.total_steps = int(max(1, total_steps))
        self.alpha = float(max(0.0, min(1.0, alpha)))
        self.name = name or "warmup_cosine"

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        ws = tf.cast(self.warmup_steps, tf.float32)
        ts = tf.cast(self.total_steps, tf.float32)
        lr_peak = tf.constant(self.peak_lr, dtype=tf.float32)

        # Linear warmup
        warm = tf.where(ws > 0.0, lr_peak * (step / ws), lr_peak)

        # Cosine decay after warmup
        # Progress in [0,1] across the decay region
        decay_steps = tf.maximum(ts - ws, 1.0)
        prog = tf.clip_by_value((step - ws) / decay_steps, 0.0, 1.0)
        cosine = 0.5 * (1.0 + tf.cos(tf.constant(math.pi, tf.float32) * prog))
        decayed = (self.alpha + (1.0 - self.alpha) * cosine) * lr_peak

        return tf.where(step < ws, warm, decayed)

    def get_config(self):
        return {
            "peak_lr": self.peak_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "alpha": self.alpha,
            "name": self.name,
        }


def _build_lr(config: dict, default_lr: float, total_steps: int | None):
    """
    Resolve a learning-rate or schedule from config.
    Supports:
      learning_rate: float
      lr_schedule:
        type: cosine | warmup_cosine
        initial_lr: <float> (optional; default = learning_rate/default)
        decay_steps: <int>  (optional; default = total_steps)
        alpha: <float>      (optional; final LR fraction; default 0.0)
        warmup_steps: <int> (for warmup_cosine; default 0)
    """
    lr = float(config.get("learning_rate", default_lr))
    sch = config.get("lr_schedule")
    if not sch:
        return lr

    stype = str(sch.get("type", "")).lower()
    initial_lr = float(sch.get("initial_lr", lr))
    decay_steps = int(sch.get("decay_steps", total_steps or 0))
    if decay_steps <= 0 and total_steps is not None:
        decay_steps = int(total_steps)
    if decay_steps <= 0:
        # Fallback to constant if we still don't know steps
        return initial_lr

    if stype == "cosine":
        alpha = float(sch.get("alpha", 0.0))
        return tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=initial_lr,
            decay_steps=decay_steps,
            alpha=alpha,
            name="cosine_decay",
        )
    if stype == "warmup_cosine":
        alpha = float(sch.get("alpha", 0.0))
        warmup_steps = int(sch.get("warmup_steps", 0))
        return WarmupCosine(
            peak_lr=initial_lr,
            warmup_steps=warmup_steps,
            total_steps=decay_steps,
            alpha=alpha,
            name="warmup_cosine",
        )

    # Unknown schedule -> constant
    return initial_lr


def make_optimizer(config: dict, use_attn: bool = False, *, total_steps: int | None = None):
    """
    Factory for the experiment optimizers.

    YAML knobs:
      optimizer: adamw | adam           (default: adamw if available else adam)
      learning_rate: <float>            (default: 5e-4 if attn else 1e-3)
      lr_schedule: { ... }              (see _build_lr)
      weight_decay: <float>             (default: 1e-4; only for AdamW)
      clipnorm: <float>                 (default: 1.0)
      clipvalue: <float>                (optional; off by default)
      epsilon: <float>                  (optional; passed if supported)
      amsgrad: <bool>                   (for Adam; default False)
    """
    default_lr = 5e-4 if use_attn else 1e-3
    lr = _build_lr(config, default_lr, total_steps)

    opt_name = str(config.get("optimizer", "adamw")).lower()
    wd = float(config.get("weight_decay", 1e-4))
    clipnorm = config.get("clipnorm", 1.0)
    clipvalue = config.get("clipvalue", None)
    epsilon = config.get("epsilon", None)
    amsgrad = bool(config.get("amsgrad", False))

    # Common kwargs
    common_kwargs = {}
    if clipnorm is not None:
        common_kwargs["clipnorm"] = float(clipnorm)
    if clipvalue is not None:
        common_kwargs["clipvalue"] = float(clipvalue)
    if epsilon is not None:
        common_kwargs["epsilon"] = float(epsilon)

    # Try AdamW first (preferred), then fall back to Adam.
    if opt_name in ("adamw", "adam_w", "adam-w"):
        try:
            return tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=wd, **common_kwargs)
        except Exception:
            # TF < 2.11 sometimes has experimental.AdamW
            try:
                return tf.keras.optimizers.experimental.AdamW(learning_rate=lr, weight_decay=wd, **common_kwargs)
            except Exception:
                # Fall through to Adam without weight decay
                pass

    # Adam fallback (or explicitly requested)
    try:
        return tf.keras.optimizers.Adam(learning_rate=lr, amsgrad=amsgrad, **common_kwargs)
    except Exception:
        # Legacy namespace fallback on some TF versions
        return tf.keras.optimizers.legacy.Adam(learning_rate=lr, **common_kwargs)
