"""
TF dataset construction.

DROP-IN (updated 2026-02-17)  [REV: deterministic tf.data options + deterministic shuffle controls]

Keeps the exact same public API:
    * load_pair(noise_path, clean_path) -> dict(X, Y, meta, input_shape)
    * make_tf_dataset(X, Y, A, batch_size, shuffle) -> tf.data.Dataset

What changed (to address nondeterminism / "random remainder bits" suspicion):
- Adds config-driven tf.data determinism controls:
    dataset:
      deterministic: bool                  # default False
      reshuffle_each_iteration: bool       # default True (unless deterministic=True and not set -> defaults False)
      shuffle_seed: int | None             # default uses config['seed']
      shuffle_buffer: int                 # default 4096
      prefetch: int | 'AUTOTUNE'           # default AUTOTUNE
      drop_remainder: bool                # default False (keeps all samples)
- When dataset.deterministic=True:
    * Applies tf.data.Options().experimental_deterministic = True
    * Defaults reshuffle_each_iteration=False (unless user explicitly sets it)
    * Uses a fixed shuffle seed (still respects 'shuffle' argument)
- Adds lightweight, explicit debug prints for dataset knobs (one-line).
- Keeps dtype casting rules: float-like -> float32, ints/bools preserved (bitfields).

Notes:
- This makes feeding and ordering deterministic; it does not by itself make GPU math deterministic.
  Deterministic GPU ops should be enabled in environment setup (TF_DETERMINISTIC_OPS / enable_op_determinism).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from typing import Optional, Any


class DatasetBuilder:
    """Builds TensorFlow datasets from numpy arrays."""

    def __init__(self, config: dict):
        self.config = config or {}
        self.receptive_field = int(
            self.config.get("receptive_field", (self.config.get("training", {}) or {}).get("receptive_field", 33))
        )

        # Optional dataset knobs (safe defaults)
        ds_cfg = (self.config.get("dataset", {}) or {})
        if not isinstance(ds_cfg, dict):
            ds_cfg = {}

        self.shuffle_buffer = int(ds_cfg.get("shuffle_buffer", 4096))

        # Prefetch: allow int, None, or 'AUTOTUNE'
        pf = ds_cfg.get("prefetch", tf.data.AUTOTUNE)
        if isinstance(pf, str) and pf.strip().lower() == "autotune":
            pf = tf.data.AUTOTUNE
        self.prefetch = pf

        # Determinism knobs
        self.deterministic = bool(ds_cfg.get("deterministic", False))

        # reshuffle_each_iteration default:
        #   - if explicitly provided, honor it
        #   - else if deterministic=True => default False (stable epoch ordering)
        #   - else default True (good mixing)
        if "reshuffle_each_iteration" in ds_cfg:
            self.reshuffle_each_iteration = bool(ds_cfg.get("reshuffle_each_iteration", True))
        else:
            self.reshuffle_each_iteration = (not self.deterministic)

        # Drop remainder (off by default)
        self.drop_remainder = bool(ds_cfg.get("drop_remainder", False))

        # Use config seed if available for deterministic dataset shuffles
        try:
            base_seed = int(self.config.get("seed", 1337))
        except Exception:
            base_seed = 1337

        # Optional override for shuffle seed
        ss = ds_cfg.get("shuffle_seed", None)
        if ss is None:
            self.seed = base_seed
        else:
            try:
                self.seed = int(ss)
            except Exception:
                self.seed = base_seed

        # One-line debug (kept short)
        print(
            "[DATASET] "
            f"deterministic={self.deterministic} "
            f"shuffle_buffer={self.shuffle_buffer} "
            f"seed={self.seed} "
            f"reshuffle_each_iteration={self.reshuffle_each_iteration} "
            f"drop_remainder={self.drop_remainder} "
            f"prefetch={'AUTOTUNE' if self.prefetch is tf.data.AUTOTUNE else self.prefetch}"
        )

    def load_pair(self, noise_path: str, clean_path: str) -> dict:
        """
        Load a noise/clean pair.

        Returns:
            dict with keys: X, Y, meta, input_shape
        """
        from data_processing.loader import load_one_pair_by_paths

        ret = load_one_pair_by_paths(noise_path, clean_path, self.receptive_field)
        X, Y, meta = self._normalize_loader_return(ret)

        X = self._as_numpy(X, name="X")
        Y = self._as_numpy(Y, name="Y")

        self._validate_pair_shapes(X, Y, noise_path=noise_path, clean_path=clean_path)

        # input_shape expected by your ModelBuilder: (T, V) e.g. (33, 32)
        input_shape = (int(X.shape[1]), int(X.shape[2]))

        return {
            "X": X,
            "Y": Y,
            "meta": meta,
            "input_shape": input_shape,
        }

    @staticmethod
    def _normalize_loader_return(ret):
        """Normalize various return formats to (X, Y, meta)."""
        meta = {}

        # Case: ((X, Y), meta, ...)
        if isinstance(ret, tuple) and len(ret) >= 1:
            if isinstance(ret[0], (tuple, list)) and len(ret[0]) == 2:
                X, Y = ret[0]
                if len(ret) >= 2 and isinstance(ret[1], dict):
                    meta = ret[1]
                return X, Y, meta

        # Case: (X, Y, ...)
        if isinstance(ret, tuple) and len(ret) >= 2:
            X, Y = ret[0], ret[1]
            if len(ret) >= 3 and isinstance(ret[2], dict):
                meta = ret[2]
            return X, Y, meta

        raise ValueError(f"Unexpected loader return: {type(ret)}")

    @staticmethod
    def _as_numpy(x, name: str):
        """Convert tensors/lists to numpy arrays safely."""
        if isinstance(x, np.ndarray):
            return x
        # TensorFlow tensor / EagerTensor
        try:
            if hasattr(x, "numpy"):
                return np.asarray(x.numpy())
        except Exception:
            pass
        return np.asarray(x)

    @staticmethod
    def _validate_pair_shapes(X: np.ndarray, Y: np.ndarray, noise_path: str = "", clean_path: str = "") -> None:
        """
        Validate shapes are as expected:
          X: (N, T, V)
          Y: (N, ...)  (at least first dim N must match)
        """
        if X.ndim != 3:
            raise ValueError(
                f"Expected X to have ndim=3 (N,T,V), got shape={X.shape} "
                f"(noise={noise_path}, clean={clean_path})"
            )
        if Y.ndim < 1:
            raise ValueError(
                f"Expected Y to have at least ndim=1 (N,...), got shape={Y.shape} "
                f"(noise={noise_path}, clean={clean_path})"
            )
        if int(X.shape[0]) != int(Y.shape[0]):
            raise ValueError(
                f"Mismatched first dimension: X.shape[0]={X.shape[0]} != Y.shape[0]={Y.shape[0]} "
                f"(noise={noise_path}, clean={clean_path})"
            )
        if int(X.shape[1]) <= 0 or int(X.shape[2]) <= 0:
            raise ValueError(f"Invalid X shape (T,V)={X.shape[1:]} (noise={noise_path}, clean={clean_path})")

    @staticmethod
    def _maybe_cast_float32(arr: np.ndarray) -> np.ndarray:
        """
        If array is floating-point but not float32, cast to float32.
        Keeps ints/bools as-is (you may be using bitfields).
        """
        if not isinstance(arr, np.ndarray):
            return arr
        if arr.dtype.kind == "f" and arr.dtype != np.float32:
            return arr.astype(np.float32, copy=False)
        return arr

    def _apply_tfdata_options(self, ds: tf.data.Dataset) -> tf.data.Dataset:
        """
        Apply tf.data.Options determinism controls if enabled.
        """
        if not self.deterministic:
            return ds
        try:
            opts = tf.data.Options()
            # TF uses this flag name; on older TF it may still exist. Best-effort.
            opts.experimental_deterministic = True
            ds = ds.with_options(opts)
        except Exception as e:
            print(f"[DATASET][WARN] Could not set tf.data deterministic options: {e}")
        return ds

    def make_tf_dataset(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A: Optional[np.ndarray],
        batch_size: int,
        shuffle: bool
    ) -> tf.data.Dataset:
        """Create TF dataset from arrays."""
        X = self._as_numpy(X, name="X")
        Y = self._as_numpy(Y, name="Y")

        X = self._maybe_cast_float32(X)
        Y = self._maybe_cast_float32(Y)

        if A is not None:
            A = self._as_numpy(A, name="A")
            A = self._maybe_cast_float32(A)

            if int(A.shape[0]) != int(X.shape[0]):
                raise ValueError(f"Mismatched A vs X first dim: A={A.shape} X={X.shape}")

            ds = tf.data.Dataset.from_tensor_slices(((X, A), Y))
        else:
            ds = tf.data.Dataset.from_tensor_slices((X, Y))

        # Apply deterministic ordering at the pipeline level (when enabled)
        ds = self._apply_tfdata_options(ds)

        if shuffle and len(X) > 0:
            buf = min(int(len(X)), int(self.shuffle_buffer))
            # seed provides run-level determinism; reshuffle_each_iteration controls epoch ordering
            ds = ds.shuffle(
                buffer_size=buf,
                seed=int(self.seed),
                reshuffle_each_iteration=bool(self.reshuffle_each_iteration),
            )

        ds = ds.batch(int(batch_size), drop_remainder=bool(self.drop_remainder))

        # Prefetch last
        if self.prefetch is None:
            return ds
        return ds.prefetch(self.prefetch)
