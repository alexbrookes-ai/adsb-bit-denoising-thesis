"""
Standard training (single file, fit() method).

DROP-IN (updated 2026-01-17)

Changes:
- Avoids tf.gather() for splits (prevents accidental large Tensor materialization / GPU placement).
  Uses NumPy indexing and lets tf.data handle conversion.
- Writes training artifacts:
    * training_history.csv
    * last.weights.h5
- Safer val_split handling (val_n >= 1 when possible).
- Prints a short warning if no checkpoint file was produced.
"""

from __future__ import annotations

import os
import csv
import numpy as np
import tensorflow as tf

from experiments.builders.callbacks import CallbackFactory
from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder


class StandardTrainer:
    """Standard training loop using fit()."""

    def __init__(self, vae, config: dict, train_data: dict, out_dir: str):
        self.vae = vae
        self.config = config
        self.train_data = train_data
        self.out_dir = out_dir
        self.best_weights_path = None
        self.history = None

        tr_cfg = (config.get("training", {}) or {})
        self.epochs = int(tr_cfg.get("epochs", 30))
        self.batch_size = int(tr_cfg.get("batch_size", 32))
        self.val_split = float(tr_cfg.get("val_split", 0.1))

    def _save_history_csv(self, history_obj) -> None:
        """Save Keras History.history dict to CSV."""
        if history_obj is None:
            return
        hist = getattr(history_obj, "history", None)
        if not isinstance(hist, dict) or not hist:
            return

        path = os.path.join(self.out_dir, "training_history.csv")
        keys = sorted(hist.keys())

        # Determine max length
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

    def train(self):
        """Run standard training."""
        os.makedirs(self.out_dir, exist_ok=True)
        print(f"\n[TRAIN] Starting standard training: {self.epochs} epochs")

        # Process data
        X, Y = self.train_data["X"], self.train_data["Y"]
        variant = str(self.config.get("model_type", ""))

        # Apply transformations
        packer = SuperwindowPacker(self.config)
        (X_sw, Y_sw), _ = packer.pack(X, Y, variant)

        adj_builder = AdjacencyBuilder(self.config)
        A_all = adj_builder.build(X_sw, variant)

        # Ensure numpy arrays for safe indexing (no big tf.gather tensors)
        X_sw = np.asarray(X_sw)
        Y_sw = np.asarray(Y_sw)
        if A_all is not None:
            A_all = np.asarray(A_all)

        # Split train/val
        N = int(len(X_sw))
        if N <= 1:
            raise ValueError(f"Not enough training windows: N={N}")

        # Compute val_n with guardrail
        val_n = int(N * self.val_split)
        if 0.0 < self.val_split < 1.0 and val_n == 0:
            val_n = 1  # ensure val exists if split requested

        perm = np.random.permutation(N)
        if val_n > 0:
            train_idx = perm[:-val_n]
            val_idx = perm[-val_n:]
        else:
            train_idx = perm
            val_idx = np.array([], dtype=np.int64)

        X_train = X_sw[train_idx]
        Y_train = Y_sw[train_idx]
        A_train = A_all[train_idx] if A_all is not None else None

        if val_idx.size > 0:
            X_val = X_sw[val_idx]
            Y_val = Y_sw[val_idx]
            A_val = A_all[val_idx] if A_all is not None else None
        else:
            X_val, Y_val, A_val = None, None, None

        # Create datasets
        builder = DatasetBuilder(self.config)
        ds_train = builder.make_tf_dataset(X_train, Y_train, A_train, self.batch_size, shuffle=True)

        ds_val = None
        if X_val is not None:
            ds_val = builder.make_tf_dataset(X_val, Y_val, A_val, self.batch_size, shuffle=False)

        # Callbacks
        callbacks, self.best_weights_path = CallbackFactory.make_callbacks(self.out_dir, self.config)

        # Train
        print(f"[TRAIN] Train: {len(X_train)}, Val: {len(X_val) if X_val is not None else 0}")

        self.history = self.vae.fit(
            ds_train,
            validation_data=ds_val,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=2
        )

        # Always save last weights as a fallback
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

        print("[TRAIN] Standard training complete")
