"""
Per-epoch curriculum training.
"""
import os
from experiments.builders.callbacks import CallbackFactory
from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder


class CurriculumTrainer:
    """Per-epoch curriculum training."""
    
    def __init__(self, vae, config: dict, file_discovery, out_dir: str):
        self.vae = vae
        self.config = config
        self.file_discovery = file_discovery
        self.out_dir = out_dir
        self.best_weights_path = None
        
        # Get config
        self.epochs = int(config.get("training", {}).get("epochs", 50))
        self.batch_size = int(config.get("training", {}).get("batch_size", 32))
        self.val_split = float(config.get("training", {}).get("val_split", 0.1))
        
        curriculum = config.get("train_curriculum", {})
        self.ber_limit = int(curriculum.get("ber_limit", 100))
        
        # Early stopping
        es_cfg = config.get("early_stop", {}) or {}
        self.es_patience = int(es_cfg.get("patience", 8))
        
        # Setup checkpoint path
        ckpt_dir = os.path.join(out_dir, "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        self.best_weights_path = os.path.join(ckpt_dir, "best.weights.h5")
    
    def train(self):
        """Run per-epoch curriculum training."""
        print(f"\n[CURRICULUM] Starting per-epoch training: {self.epochs} epochs")
        
        best_val_loss = float("inf")
        patience_counter = 0
        seed = int(self.config.get("seed", 1337))
        
        builder = DatasetBuilder(self.config)
        packer = SuperwindowPacker(self.config)
        adj_builder = AdjacencyBuilder(self.config)
        variant = str(self.config.get("model_type", ""))
        
        for ep in range(self.epochs):
            # Pick file for this epoch
            noise_path = self.file_discovery.pick_noise_file(
                ber_limit=self.ber_limit,
                pick_tag=f"epoch_{ep}",
                seed=seed + ep
            )
            clean_path = self.file_discovery.find_clean_counterpart(noise_path)
            
            # Load data
            data = builder.load_pair(noise_path, clean_path)
            X, Y = data["X"], data["Y"]
            
            # Transform
            (X_sw, Y_sw), _ = packer.pack(X, Y, variant)
            A = adj_builder.build(X_sw, variant)
            
            # Split
            cut = int(len(X_sw) * (1 - self.val_split))
            X_t, Y_t = X_sw[:cut], Y_sw[:cut]
            X_v, Y_v = X_sw[cut:], Y_sw[cut:]
            A_t = A[:cut] if A is not None else None
            A_v = A[cut:] if A is not None else None
            
            # Datasets
            ds_t = builder.make_tf_dataset(X_t, Y_t, A_t, self.batch_size, shuffle=True)
            ds_v = builder.make_tf_dataset(X_v, Y_v, A_v, self.batch_size, shuffle=False)
            
            # Train one epoch
            print(f"\n-- Epoch {ep+1}/{self.epochs} | {os.path.basename(noise_path)}")
            hist = self.vae.fit(ds_t, validation_data=ds_v, epochs=1, verbose=2)
            
            # Check improvement
            val_loss = hist.history.get("val_loss", [float("inf")])[0]
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.vae.save_weights(self.best_weights_path)
                print(f"   [CKPT] New best: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.es_patience:
                    print(f"   [STOP] Early stopping at epoch {ep+1}")
                    break
        
        print("[CURRICULUM] Training complete")