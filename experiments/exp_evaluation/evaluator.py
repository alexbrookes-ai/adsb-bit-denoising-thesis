"""
experiments/evaluation/evaluator.py
----------------------------------------------------------------------
Model evaluation with stratified sampling.
"""

import os
import math
import numpy as np
import tensorflow as tf
from typing import Optional

from experiments.data.sampling import StratifiedSampler
from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder
from data_processing.bit_utils import tensor_to_float

try:
    import pandas as pd
except ImportError:
    pd = None


class Evaluator:
    """Handles model evaluation."""
    
    def __init__(
        self,
        vae,
        config: dict,
        file_discovery,
        out_dir: str,
        use_single_file: bool = False
    ):
        self.vae = vae
        self.config = config
        self.file_discovery = file_discovery
        self.out_dir = out_dir
        self.use_single_file = use_single_file
        
        # Get eval config
        eval_cfg = config.get("evaluation", {}) or {}
        self.n_per_ber = int(eval_cfg.get("n_per_ber", 10))
        self.ber_levels = eval_cfg.get("ber_levels", [0, 40, 60, 80])
        self.batch_size = int(config.get("training", {}).get("batch_size", 32))
        self.save_bits = bool(eval_cfg.get("save_bits_npz", False))
        self.bits_cap = int(eval_cfg.get("bits_cap", 100000))
        
        # Helpers
        self.builder = DatasetBuilder(config)
        self.packer = SuperwindowPacker(config)
        self.adj_builder = AdjacencyBuilder(config)
        self.variant = str(config.get("model_type", ""))
    
    def evaluate(self):
        """Run full evaluation."""
        print("\n" + "="*70)
        print("EVALUATION")
        print("="*70)
        
        # Get files to evaluate
        files_map = self._get_evaluation_files()
        
        if not files_map or all(len(v) == 0 for v in files_map.values()):
            print("[WARN] No files to evaluate")
            return
        
        # Evaluate each file
        results = []
        for ber in sorted(files_map.keys()):
            files = files_map[ber]
            if not files:
                continue
            
            print(f"\n--- BER {ber} ({len(files)} files) ---")
            for fpath in files:
                result = self._evaluate_file(fpath, ber)
                if result:
                    results.append(result)
        
        # Save results
        self._save_results(results)
        
        print("\n[EVAL] Evaluation complete")
    
    def _get_evaluation_files(self) -> dict:
        """Get files for evaluation."""
        if self.use_single_file:
            # Legacy: use one file
            print("[EVAL] Single-file mode")
            try:
                fpath = self.file_discovery.pick_noise_file(
                    ber_limit=100,
                    pick_tag="eval_single"
                )
                return {999: [fpath]}
            except Exception as e:
                print(f"[WARN] Could not pick eval file: {e}")
                return {}
        else:
            # Stratified sampling
            print(f"[EVAL] Stratified sampling: {self.n_per_ber} files/BER")
            sampler = StratifiedSampler(
                self.file_discovery,
                seed=int(self.config.get("seed", 42))
            )
            return sampler.sample_files(self.n_per_ber, self.ber_levels)
    
    def _evaluate_file(self, fpath: str, ber: int) -> Optional[dict]:
        """Evaluate a single file."""
        try:
            # Load data
            clean_path = self.file_discovery.find_clean_counterpart(fpath)
            data = self.builder.load_pair(fpath, clean_path)
            X, Y = data["X"], data["Y"]
            
            # Transform
            (X_sw, Y_sw), _ = self.packer.pack(X, Y, self.variant)
            A = self.adj_builder.build(X_sw, self.variant)
            
            # Create dataset
            ds = self.builder.make_tf_dataset(
                X_sw, Y_sw, A, self.batch_size, shuffle=False
            )
            
            # Evaluate
            metrics = self._compute_metrics(ds, X_sw, Y_sw, A, fpath)
            
            result = {
                "file": os.path.basename(fpath),
                "ber": ber,
                "rmse": metrics["rmse"],
                "mae": metrics["mae"],
                "samples": metrics["count"]
            }
            
            print(f"    {os.path.basename(fpath)}: RMSE={metrics['rmse']:.4f}")
            return result
            
        except Exception as e:
            print(f"[ERR] Failed evaluating {os.path.basename(fpath)}: {e}")
            return None
    
    def _compute_metrics(self, ds, X_sw, Y_sw, A, fpath) -> dict:
        """Compute evaluation metrics."""
        mse_sum = 0.0
        mae_sum = 0.0
        count = 0
        
        stored_preds = []
        stored_trues = []
        
        for batch in ds:
            # Unpack batch
            if A is not None:
                bx, by = batch[0][0], batch[1]
                ba = batch[0][1]
                preds = self.vae((bx, ba), training=False)
            else:
                bx, by = batch[0], batch[1]
                preds = self.vae(bx, training=False)
            
            # Extract reconstruction
            recon = preds[0] if isinstance(preds, (list, tuple)) else preds
            
            # Convert bits to floats
            pred_floats = tensor_to_float(recon)
            true_floats = tensor_to_float(by)
            
            # Update metrics
            diff = pred_floats - true_floats
            mse_sum += np.sum(diff**2)
            mae_sum += np.sum(np.abs(diff))
            count += tf.size(pred_floats).numpy()
            
            # Store bits if requested
            if self.save_bits and len(stored_preds) * self.batch_size * X_sw.shape[1] < self.bits_cap:
                stored_preds.append(recon.numpy().astype(np.float16))
                stored_trues.append(by.numpy().astype(np.float16))
        
        # Save bits
        if self.save_bits and stored_preds:
            self._save_bits(fpath, stored_preds, stored_trues)
        
        # Compute final metrics
        rmse = math.sqrt(mse_sum / count) if count > 0 else 0.0
        mae = mae_sum / count if count > 0 else 0.0
        
        return {"rmse": rmse, "mae": mae, "count": count}
    
    def _save_bits(self, fpath: str, preds: list, trues: list):
        """Save bit predictions and ground truth."""
        cat_p = np.concatenate(preds, axis=0)
        cat_t = np.concatenate(trues, axis=0)
        
        npz_name = os.path.basename(fpath).replace(".npz", "").replace(".csv", "") + "_eval_bits.npz"
        npz_path = os.path.join(self.out_dir, npz_name)
        
        np.savez_compressed(npz_path, y_pred=cat_p, y_true=cat_t)
        print(f"      Saved bits: {npz_name}")
    
    def _save_results(self, results: list):
        """Save evaluation results to CSV."""
        if not results:
            print("[WARN] No results to save")
            return
        
        if pd is None:
            print("[WARN] pandas not available, skipping CSV save")
            return
        
        # Per-file results
        df = pd.DataFrame(results)
        csv_file = os.path.join(self.out_dir, "eval_per_file.csv")
        df.to_csv(csv_file, index=False)
        print(f"\n[EVAL] Saved per-file results: {csv_file}")
        
        # Per-BER summary
        grp = df.groupby("ber")["rmse"].agg(["mean", "std", "count"]).reset_index()
        csv_ber = os.path.join(self.out_dir, "eval_per_ber.csv")
        grp.to_csv(csv_ber, index=False)
        
        print("\n[SUMMARY] Per-BER RMSE:")
        print(grp.to_string(index=False))
        print(f"\n[EVAL] Saved per-BER summary: {csv_ber}")