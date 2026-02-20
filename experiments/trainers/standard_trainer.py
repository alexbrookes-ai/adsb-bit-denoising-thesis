#!/usr/bin/env python3
"""
experiments/trainers/standard_trainer.py
----------------------------------------------------------------------

Standard training loop (single file, fit() method).

DROP-IN (updated 2026-02-17)  [REV: deterministic feeder + deterministic split + center-target guardrail]

WHAT'S NEW (determinism-focused):
- Deterministic train/val split:
    * Uses a local NumPy RNG seeded from config['seed'] (or 1337).
    * Prevents "RNG state drift" from other modules altering np.random state.
- Deterministic tf.data feeding (optional, config-driven):
    * training.shuffle (default True) controls whether training dataset shuffles.
    * dataset.reshuffle_each_iteration (default True) controls epoch-to-epoch reshuffling.
    * dataset.deterministic (default False) sets tf.data.Options().experimental_deterministic = True
      and (by default) disables reshuffle_each_iteration unless explicitly overridden.
- Extra debug prints for determinism knobs:
    * prints split seed + first few indices
    * prints dataset shuffle config

Keeps:
- Center-target guardrail:
    * If config requests center-target prediction (target_mode=center or predict_center=true),
      but Y comes in as (N, W, 32), slices Y to center frame -> (N, 32).
- Lightweight batch-shape debug prints (first batch).
- Uses NumPy indexing for train/val splits.
- Uses DatasetBuilder to create tf.data datasets.
- Uses SuperwindowPacker + AdjacencyBuilder to produce (X, Y, A) training windows.
- Uses CallbackFactory for checkpoints / early stop / LR scheduling (repo-native).
- Writes:
    * training_history.csv
    * last.weights.h5
- Prints warnings if expected checkpoint artifact wasn't produced.

This file MUST export:
    StandardTrainer
because exp_runner.py imports:
    from experiments.trainers.standard_trainer import StandardTrainer

Config knobs (all optional):
  seed: int
  training:
    epochs: int
    batch_size: int
    val_split: float
    shuffle: bool            # training dataset shuffle (default True)
  dataset:
    deterministic: bool      # tf.data deterministic ordering (default False)
    reshuffle_each_iteration: bool  # default True; if deterministic=True and not set, defaults False

Notes:
- This only addresses feeder/split nondeterminism.
  GPU op nondeterminism (TF_DETERMINISTIC_OPS / enable_op_determinism) is handled in environment.py.
----------------------------------------------------------------------

"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import tensorflow as tf

from experiments.builders.callbacks import CallbackFactory
from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder


class StandardTrainer:
    """Standard training loop using model.fit()."""

    def __init__(self, vae: tf.keras.Model, config: Dict[str, Any], train_data: Dict[str, Any], out_dir: str):
        self.vae = vae
        self.config = config or {}
        self.train_data = train_data or {}
        self.out_dir = str(out_dir)

        self.best_weights_path: Optional[str] = None
        self.history: Optional[tf.keras.callbacks.History] = None

        tr_cfg = (self.config.get("training", {}) or {})
        self.epochs = int(tr_cfg.get("epochs", 30))
        self.batch_size = int(tr_cfg.get("batch_size", 32))
        self.val_split = float(tr_cfg.get("val_split", 0.1))

        # Determinism: prefer config seed
        try:
            self.seed = int(self.config.get("seed", 1337))
        except Exception:
            self.seed = 1337

        # Training shuffle knob (default: True)
        try:
            self.shuffle_train = bool(tr_cfg.get("shuffle", True))
        except Exception:
            self.shuffle_train = True

        # Dataset-level determinism knobs (forwarded to DatasetBuilder through config,
        # but we also use them here for clear debug output).
        ds_cfg = (self.config.get("dataset", {}) or {})
        self.ds_deterministic = bool(ds_cfg.get("deterministic", False))
        if "reshuffle_each_iteration" in ds_cfg:
            self.ds_reshuffle_each_iteration = bool(ds_cfg.get("reshuffle_each_iteration", True))
        else:
            # If user asked for deterministic tf.data and didn't specify,
            # prefer no reshuffle to stabilize epoch ordering.
            self.ds_reshuffle_each_iteration = (not self.ds_deterministic)

    # -------------------------
    # Helpers
    # -------------------------
    def _save_history_csv(self, history_obj: Optional[tf.keras.callbacks.History]) -> None:
        if history_obj is None:
            return
        hist = getattr(history_obj, "history", None)
        if not isinstance(hist, dict) or not hist:
            return

        path = os.path.join(self.out_dir, "training_history.csv")
        keys = sorted(hist.keys())

        n = 0
        for k in keys:
            v = hist.get(k, [])
            try:
                n = max(n, len(v))
            except Exception:
                pass
        if n <= 0:
            return

        os.makedirs(self.out_dir, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch"] + keys)
            for i in range(n):
                row = [i + 1]
                for k in keys:
                    v = hist.get(k, [])
                    row.append(v[i] if i < len(v) else "")
                w.writerow(row)

        print(f"[TRAIN] Saved history: {path}")

    def _split_train_val(self, N: int, val_split: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Deterministic train/val split using a local RNG seeded by config['seed'].

        This prevents nondeterminism caused by:
          - global np.random state drift
          - earlier code calling np.random.* before split
        """
        if N <= 1:
            raise ValueError(f"Not enough training windows: N={N}")

        # Guardrail: if split requested but val_n computed as 0, force 1
        val_n = int(N * val_split)
        if 0.0 < val_split < 1.0 and val_n == 0:
            val_n = 1

        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(N)

        if val_n > 0:
            train_idx = perm[:-val_n]
            val_idx = perm[-val_n:]
        else:
            train_idx = perm
            val_idx = np.array([], dtype=np.int64)

        # Debug (small)
        try:
            head = np.asarray(train_idx[:10]).tolist()
            print(f"[TRAIN][SPLIT] seed={self.seed} N={N} val_n={val_n} train_idx[:10]={head}")
        except Exception:
            print(f"[TRAIN][SPLIT] seed={self.seed} N={N} val_n={val_n}")

        return train_idx.astype(np.int64), val_idx.astype(np.int64)

    def _want_center_target(self) -> bool:
        """Decide if we should train against center-frame labels (Y as (N,32))."""
        cfg = self.config or {}

        # Prefer data.* but allow top-level mirrors
        data = cfg.get("data", {}) or {}
        if not isinstance(data, dict):
            data = {}

        target_mode = str(data.get("target_mode", cfg.get("target_mode", "")) or "").strip().lower()
        predict_center = bool(data.get("predict_center", cfg.get("predict_center", False)))
        predict_window = bool(data.get("predict_window", cfg.get("predict_window", False)))

        # If explicitly window, do NOT center-slice
        if predict_window:
            return False

        # Center if either says so
        return (target_mode == "center") or predict_center

    def _infer_center_index(self, W: int) -> int:
        """Prefer encoder.temporal_graph.center_index if present; else W//2."""
        try:
            enc = self.config.get("encoder", {}) or {}
            if isinstance(enc, dict):
                tg = enc.get("temporal_graph", {}) or {}
                if isinstance(tg, dict) and tg.get("center_index", None) is not None:
                    c = int(tg["center_index"])
                    return max(0, min(W - 1, c))
        except Exception:
            pass
        return int(W // 2)

    def _maybe_center_slice_Y(self, X_sw: np.ndarray, Y_sw: np.ndarray) -> np.ndarray:
        """
        If center-target requested and Y is (N,W,32), slice to (N,32).
        Leaves Y untouched for already-center labels or window-target.
        """
        if not self._want_center_target():
            return Y_sw

        if not isinstance(Y_sw, np.ndarray):
            Y_sw = np.asarray(Y_sw)

        # Expect either (N,32) or (N,W,32)
        if Y_sw.ndim == 3 and Y_sw.shape[-1] == 32:
            W = int(Y_sw.shape[1])
            c = self._infer_center_index(W)
            print(f"[TRAIN][CENTER_TARGET] Slicing Y from (N,W,32) -> (N,32) at center_index={c} (W={W})")
            return Y_sw[:, c, :]

        # If it's already (N,32), fine.
        if Y_sw.ndim == 2 and Y_sw.shape[-1] == 32:
            print("[TRAIN][CENTER_TARGET] Y already has shape (N,32); no slicing needed.")
            return Y_sw

        # Otherwise: don't guess silently; print and pass through (will likely error downstream)
        print(
            f"[TRAIN][CENTER_TARGET][WARN] Unexpected Y shape for center-target: {Y_sw.shape} (ndim={Y_sw.ndim}). "
            "Leaving unchanged."
        )
        return Y_sw

    def _debug_one_batch(self, ds: tf.data.Dataset, tag: str) -> None:
        try:
            for xb, yb in ds.take(1):
                tf.print(f"[DEBUG][{tag}] batch x shape:", tf.shape(xb), "y shape:", tf.shape(yb))
        except Exception as e:
            print(f"[DEBUG WARN] Could not inspect one batch for {tag}: {e}")

    def _print_determinism_summary(self) -> None:
        print("[TRAIN][DETERMINISM]")
        print(f"  seed={self.seed}")
        print(f"  training.shuffle={self.shuffle_train}")
        print(f"  dataset.deterministic={self.ds_deterministic}")
        print(f"  dataset.reshuffle_each_iteration={self.ds_reshuffle_each_iteration}")

    # -------------------------
    # Main entry
    # -------------------------
    def train(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        print(f"\n[TRAIN] Starting standard training: epochs={self.epochs}, batch_size={self.batch_size}")
        self._print_determinism_summary()

        # Ensure DatasetBuilder sees our determinism choices (do not mutate caller config deeply)
        # but we will mirror safe defaults into config['dataset'] if missing, for consistency.
        ds_cfg = (self.config.get("dataset", {}) or {})
        if not isinstance(ds_cfg, dict):
            ds_cfg = {}
        if "deterministic" not in ds_cfg:
            ds_cfg["deterministic"] = bool(self.ds_deterministic)
        if "reshuffle_each_iteration" not in ds_cfg:
            ds_cfg["reshuffle_each_iteration"] = bool(self.ds_reshuffle_each_iteration)
        self.config["dataset"] = ds_cfg

        # Required keys from pipeline
        if "X" not in self.train_data or "Y" not in self.train_data:
            raise KeyError(f"train_data missing keys. Have: {list(self.train_data.keys())}, need: ['X','Y']")

        X = self.train_data["X"]
        Y = self.train_data["Y"]

        variant = str(self.config.get("model_type", ""))

        # Pack into superwindows
        packer = SuperwindowPacker(self.config)
        (X_sw, Y_sw), _ = packer.pack(X, Y, variant)

        # Build adjacency if applicable
        adj_builder = AdjacencyBuilder(self.config)
        A_all = adj_builder.build(X_sw, variant)

        # Convert to NumPy for safe indexing
        X_sw = np.asarray(X_sw)
        Y_sw = np.asarray(Y_sw)
        if A_all is not None:
            A_all = np.asarray(A_all)

        # Center-target guardrail
        Y_sw = self._maybe_center_slice_Y(X_sw, Y_sw)

        # Debug shapes pre-split
        print(
            f"[TRAIN][DEBUG] X_sw.shape={getattr(X_sw, 'shape', None)}  "
            f"Y_sw.shape={getattr(Y_sw, 'shape', None)}  "
            f"A_all.shape={getattr(A_all, 'shape', None) if A_all is not None else None}"
        )

        N = int(len(X_sw))
        train_idx, val_idx = self._split_train_val(N, self.val_split)

        X_train = X_sw[train_idx]
        Y_train = Y_sw[train_idx]
        A_train = A_all[train_idx] if A_all is not None else None

        if val_idx.size > 0:
            X_val = X_sw[val_idx]
            Y_val = Y_sw[val_idx]
            A_val = A_all[val_idx] if A_all is not None else None
        else:
            X_val, Y_val, A_val = None, None, None

        # tf.data datasets
        builder = DatasetBuilder(self.config)

        ds_train = builder.make_tf_dataset(
            X_train, Y_train, A_train, self.batch_size, shuffle=bool(self.shuffle_train)
        )

        ds_val = None
        if X_val is not None:
            ds_val = builder.make_tf_dataset(X_val, Y_val, A_val, self.batch_size, shuffle=False)

        # Batch-shape debug (first batch)
        self._debug_one_batch(ds_train, "train")
        if ds_val is not None:
            self._debug_one_batch(ds_val, "val")

        # Callbacks (checkpoint / early stop / LR plateau)
        callbacks, self.best_weights_path = CallbackFactory.make_callbacks(self.out_dir, self.config)

        print(f"[TRAIN] Train windows: {len(X_train)} | Val windows: {len(X_val) if X_val is not None else 0}")
        self.history = self.vae.fit(
            ds_train,
            validation_data=ds_val,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=2,
        )

        # Always save last weights (fallback)
        last_path = os.path.join(self.out_dir, "last.weights.h5")
        try:
            self.vae.save_weights(last_path)
            print(f"[TRAIN] Saved last weights: {last_path}")
        except Exception as e:
            print(f"[TRAIN WARN] Could not save last weights: {e}")

        # Save history
        self._save_history_csv(self.history)

        # Checkpoint sanity
        if self.best_weights_path:
            if os.path.exists(self.best_weights_path):
                print(f"[TRAIN] Best weights exist: {self.best_weights_path}")
            else:
                print(f"[TRAIN WARN] best_weights_path set but file missing: {self.best_weights_path}")
        else:
            print("[TRAIN WARN] CallbackFactory did not return best_weights_path (no checkpoint path set?)")

        print("[TRAIN] Standard training complete")


__all__ = ["StandardTrainer"]
