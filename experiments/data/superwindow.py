"""
Superwindow packing (Attention over Observations).
"""
import numpy as np
from typing import Tuple


class SuperwindowPacker:
    """Handles superwindow packing for attention models."""
    
    def __init__(self, config: dict):
        self.config = config
        self.enabled = bool(config.get("use_superwindow_packing", False))
        
        if self.enabled:
            sw = config.get("attn_superwindow", {}) or {}
            self.k = int(sw.get("num_windows", 3))
            self.stride = int(sw.get("stride", 1))
            self.mode = str(sw.get("mode", "concat")).lower()
            self.center_mode = str(sw.get("center_mode", "middle")).lower()
            self.pad_mode = str(sw.get("pad_mode", "edge")).lower()
    
    def should_pack(self, variant: str) -> bool:
        """Check if packing should be applied based on variant."""
        return self.enabled and "attn" in str(variant)
    
    def pack(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        variant: str
    ) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[int, int]]:
        """
        Pack data into superwindows if applicable.
        
        Returns:
            ((X_packed, Y_packed), (new_T, F))
        """
        if not self.should_pack(variant):
            return (X, Y), (X.shape[1], X.shape[2])
        
        base_T = X.shape[1]
        
        if self.mode == "pad":
            new_T = base_T + (self.k - 1) * self.stride
            X_sw = self._pack_pad(X, new_T)
            Y_sw = self._pack_pad(Y, new_T)
        else:  # concat
            new_T = self.k * base_T
            X_sw = self._pack_concat(X, base_T)
            Y_sw = self._pack_concat(Y, base_T)
        
        print(f"[SUPERWINDOW] {self.mode.upper()}: k={self.k}, stride={self.stride} -> T={new_T}")
        
        # Update config
        self.config["receptive_field"] = new_T
        self.config.setdefault("encoder", {})["input_length"] = new_T
        
        return (X_sw, Y_sw), (new_T, X.shape[2])
    
    def _pack_pad(self, X: np.ndarray, new_T: int) -> np.ndarray:
        """Pad-based packing (legacy mode)."""
        base_T = X.shape[1]
        pad = new_T - base_T
        left = pad // 2
        right = pad - left
        return np.pad(X, ((0, 0), (left, right), (0, 0)), mode='edge')
    
    def _pack_concat(self, X: np.ndarray, base_T: int) -> np.ndarray:
        """Concatenation-based packing (true context extension)."""
        N, T, F = X.shape
        
        # Determine center offset
        if self.center_mode == "left":
            mid = 0
        elif self.center_mode == "right":
            mid = self.k - 1
        else:
            mid = self.k // 2
        
        # Build indices for neighbor windows
        idx = np.arange(N, dtype=np.int64)[:, None] + \
              (np.arange(self.k, dtype=np.int64)[None, :] - mid) * self.stride
        
        # Handle boundaries
        if self.pad_mode == "wrap":
            idx = np.mod(idx, N)
            chunks = X[idx]
        elif self.pad_mode == "zeros":
            chunks = np.zeros((N, self.k, base_T, F), dtype=X.dtype)
            valid = (idx >= 0) & (idx < N)
            for j in range(self.k):
                m = valid[:, j]
                if np.any(m):
                    chunks[m, j, :, :] = X[idx[m, j]]
        else:  # edge
            idx = np.clip(idx, 0, N - 1)
            chunks = X[idx]
        
        return chunks.reshape(N, self.k * base_T, F).astype(np.float32)