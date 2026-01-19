"""
TF dataset construction.

DROP-IN (updated 2026-01-18)

Updates / Guardrails:
- Keeps the exact same public API:
    * load_pair(noise_path, clean_path) -> dict(X, Y, meta, input_shape)
    * make_tf_dataset(X, Y, A, batch_size, shuffle) -> tf.data.Dataset
- Normalizes loader return formats robustly and ensures X/Y are numpy arrays.
- Adds lightweight shape validation (helps catch silent loader issues early).
- Ensures dtypes are TensorFlow-friendly (defaults to float32 if float-like).
- Uses a deterministic shuffle seed if config['seed'] present, while still
  reshuffling each iteration (TF uses seed + counter internally).
- Avoids huge shuffle buffers (caps at 4096 by default).
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from typing import Optional


class DatasetBuilder:
    """Builds TensorFlow datasets from numpy arrays."""

    def __init__(self, config: dict):
        self.config = config or {}
        self.receptive_field = int(
            self.config.get("receptive_field", (self.config.get("training", {}) or {}).get("receptive_field", 33))
        )

        # Optional dataset knobs (safe defaults)
        ds_cfg = (self.config.get("dataset", {}) or {})
        self.shuffle_buffer = int(ds_cfg.get("shuffle_buffer", 4096))
        self.prefetch = ds_cfg.get("prefetch", tf.data.AUTOTUNE)

        # Use config seed if available for deterministic dataset shuffles
        try:
            self.seed = int(self.config.get("seed", 1337))
        except Exception:
            self.seed = 1337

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

        if shuffle and len(X) > 0:
            buf = min(int(len(X)), int(self.shuffle_buffer))
            # seed provides run-level determinism; reshuffle_each_iteration keeps epochs mixed
            ds = ds.shuffle(buf, seed=self.seed, reshuffle_each_iteration=True)

        return ds.batch(int(batch_size)).prefetch(self.prefetch)
