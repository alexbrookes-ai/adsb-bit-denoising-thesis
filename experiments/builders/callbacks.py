"""
Training callbacks.
"""
import os
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint


class CallbackFactory:
    """Creates training callbacks."""
    
    @staticmethod
    def make_callbacks(out_dir: str, config: dict):
        """
        Create callbacks and return (callbacks_list, best_weights_path).
        """
        os.makedirs(out_dir, exist_ok=True)
        
        ckpt_cfg = config.get("checkpoints", {}) or {}
        es_cfg = config.get("early_stop", {}) or {}
        lp_cfg = config.get("lr_plateau", {}) or {}
        
        callbacks = []
        best_weights_path = None
        
        # Checkpoint (weights-only to avoid unbuilt model issues)
        if ckpt_cfg.get("enabled", True):
            ckpt_dir = os.path.join(out_dir, "ckpt")
            os.makedirs(ckpt_dir, exist_ok=True)
            best_weights_path = os.path.join(ckpt_dir, "best.weights.h5")
            
            callbacks.append(
                ModelCheckpoint(
                    best_weights_path,
                    monitor="val_loss",
                    mode="min",
                    save_best_only=True,
                    save_weights_only=True,
                    verbose=1
                )
            )
        
        # Early stopping
        if es_cfg.get("enabled", True):
            callbacks.append(
                EarlyStopping(
                    monitor="val_loss",
                    patience=int(es_cfg.get("patience", 8)),
                    mode="min",
                    restore_best_weights=False,  # Load manually from checkpoint
                    verbose=1
                )
            )
        
        # Learning rate plateau
        if lp_cfg.get("enabled", True):
            callbacks.append(
                ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=float(lp_cfg.get("factor", 0.5)),
                    patience=int(lp_cfg.get("patience", 1)),
                    min_lr=float(lp_cfg.get("min_lr", 1e-6)),
                    mode="min",
                    verbose=1
                )
            )
        
        return callbacks, best_weights_path