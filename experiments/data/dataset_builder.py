"""
TF dataset construction.
"""
import numpy as np
import tensorflow as tf
from typing import Tuple, Optional


class DatasetBuilder:
    """Builds TensorFlow datasets from numpy arrays."""
    
    def __init__(self, config: dict):
        self.config = config
        self.receptive_field = int(
            config.get("receptive_field", config.get("training", {}).get("receptive_field", 33))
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
        
        return {
            "X": X,
            "Y": Y,
            "meta": meta,
            "input_shape": (X.shape[1], X.shape[2])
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
    
    def make_tf_dataset(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        A: Optional[np.ndarray],
        batch_size: int,
        shuffle: bool
    ) -> tf.data.Dataset:
        """Create TF dataset from arrays."""
        if A is None:
            ds = tf.data.Dataset.from_tensor_slices((X, Y))
        else:
            ds = tf.data.Dataset.from_tensor_slices(((X, A), Y))
        
        if shuffle and len(X) > 0:
            ds = ds.shuffle(min(len(X), 4096), reshuffle_each_iteration=True)
        
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)