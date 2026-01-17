"""
GNN adjacency matrix construction.
"""
import numpy as np
import tensorflow as tf
from utils.adjacency_builder import AdjacencyConfig, build_interlayer_adjacency


class AdjacencyBuilder:
    """Builds GNN adjacency matrices."""
    
    def __init__(self, config: dict):
        self.config = config
    
    def should_build(self, variant: str) -> bool:
        """Check if adjacency is needed for this variant."""
        return any(tag in str(variant) for tag in ("cnn_gnn", "gnn"))
    
    def build(self, X: np.ndarray, variant: str) -> np.ndarray:
        """Build adjacency matrix if needed."""
        if not self.should_build(variant):
            return None
        
        T_used = X.shape[1]
        print(f"[ADJACENCY] Building for T={T_used}")
        
        # Handle word-node splitting if configured
        X_for_adj = self._apply_wording(X)
        
        # Build adjacency
        cfg = self._get_adjacency_config()
        A = build_interlayer_adjacency(X_for_adj, cfg=cfg)
        
        print(f"[ADJACENCY] Built shape={A.shape}, dtype={A.dtype}")
        
        # Update encoder config
        self.config.setdefault("encoder", {})["gnn_input_shape"] = list(A.shape[1:])
        
        return A
    
    def _get_adjacency_config(self) -> AdjacencyConfig:
        """Get adjacency configuration."""
        adj_cfg = self.config.get("adjacency", {}) or {}
        return AdjacencyConfig(
            bit_order=adj_cfg.get("bit_order", "msb_first"),
            add_identity_for_unchanged=bool(adj_cfg.get("add_identity_for_unchanged", True)),
            bucket_persistence=float(adj_cfg.get("bucket_persistence", 1.0)),
            dtype=np.dtype(self.config.get("adjacency_dtype", "float32")),
        )
    
    def _apply_wording(self, X: np.ndarray) -> np.ndarray:
        """Apply word-node transformation if configured."""
        wording = self.config.get("gnn_wording", {}) or {}
        mode = str(wording.get("mode", "")).lower().strip()
        
        if not mode:
            return X
        
        try:
            from models.gnn_blocks import bits_to_word_nodes
        except ImportError:
            print("[WARN] gnn_blocks.bits_to_word_nodes not available")
            return X
        
        bit_order = str(wording.get("bit_order", "msb_first"))
        X_words = bits_to_word_nodes(tf.convert_to_tensor(X), mode=mode, bit_order=bit_order)
        X_words = X_words.numpy().astype(np.float32)
        
        B, T, N, Fw = X_words.shape
        X_transformed = X_words.reshape(B, T, N * Fw)
        
        print(f"[ADJACENCY] Wording '{mode}': nodes={N}, feat={Fw}")
        return X_transformed