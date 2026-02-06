#!/usr/bin/env python3
"""
experiments/trainers/standard_trainer.py
----------------------------------------------------------------------

Standard training loop (single file, fit() method).

DROP-IN (updated 2026-02-05)

Behavior:
- Uses NumPy indexing for train/val splits (avoids accidental large tf.gather tensors).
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
        if N <= 1:
            raise ValueError(f"Not enough training windows: N={N}")

        # Guardrail: if split requested but val_n computed as 0, force 1
        val_n = int(N * val_split)
        if 0.0 < val_split < 1.0 and val_n == 0:
            val_n = 1

        perm = np.random.permutation(N)
        if val_n > 0:
            train_idx = perm[:-val_n]
            val_idx = perm[-val_n:]
        else:
            train_idx = perm
            val_idx = np.array([], dtype=np.int64)

        return train_idx.astype(np.int64), val_idx.astype(np.int64)

    # -------------------------
    # Main entry
    # -------------------------
    def train(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)
        print(f"\n[TRAIN] Starting standard training: epochs={self.epochs}, batch_size={self.batch_size}")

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
        ds_train = builder.make_tf_dataset(X_train, Y_train, A_train, self.batch_size, shuffle=True)

        ds_val = None
        if X_val is not None:
            ds_val = builder.make_tf_dataset(X_val, Y_val, A_val, self.batch_size, shuffle=False)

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
