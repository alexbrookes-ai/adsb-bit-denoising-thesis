"""
Standard training (single file, fit() method).
"""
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
        
        # Get training config
        self.epochs = int(config.get("training", {}).get("epochs", 50))
        self.batch_size = int(config.get("training", {}).get("batch_size", 32))
        self.val_split = float(config.get("training", {}).get("val_split", 0.1))
    
    def train(self):
        """Run standard training."""
        print(f"\n[TRAIN] Starting standard training: {self.epochs} epochs")
        
        # Process data
        X, Y = self.train_data["X"], self.train_data["Y"]
        variant = str(self.config.get("model_type", ""))
        
        # Apply transformations
        packer = SuperwindowPacker(self.config)
        (X_sw, Y_sw), _ = packer.pack(X, Y, variant)
        
        adj_builder = AdjacencyBuilder(self.config)
        A_all = adj_builder.build(X_sw, variant)
        
        # Split train/val
        N = len(X_sw)
        val_n = int(N * self.val_split)
        
        perm = np.random.permutation(N)
        train_idx = perm[:-val_n] if val_n > 0 else perm
        val_idx = perm[-val_n:] if val_n > 0 else []
        
        X_train = tf.gather(X_sw, train_idx, axis=0)
        Y_train = tf.gather(Y_sw, train_idx, axis=0)
        A_train = A_all[train_idx] if A_all is not None else None
        
        if len(val_idx) > 0:
            X_val = tf.gather(X_sw, val_idx, axis=0)
            Y_val = tf.gather(Y_sw, val_idx, axis=0)
            A_val = A_all[val_idx] if A_all is not None else None
        else:
            X_val, Y_val, A_val = None, None, None
        
        # Create datasets
        builder = DatasetBuilder(self.config)
        ds_train = builder.make_tf_dataset(X_train, Y_train, A_train, self.batch_size, shuffle=True)
        
        if X_val is not None:
            ds_val = builder.make_tf_dataset(X_val, Y_val, A_val, self.batch_size, shuffle=False)
        else:
            ds_val = None
        
        # Callbacks
        callbacks, self.best_weights_path = CallbackFactory.make_callbacks(self.out_dir, self.config)
        
        # Train
        print(f"[TRAIN] Train: {len(X_train)}, Val: {len(X_val) if X_val is not None else 0}")
        
        self.vae.fit(
            ds_train,
            validation_data=ds_val,
            epochs=self.epochs,
            callbacks=callbacks,
            verbose=2
        )
        
        print("[TRAIN] Standard training complete")