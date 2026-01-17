"""
experiments/core/paths.py
----------------------------------------------------------------------
Path management and output directory setup.
"""

import os
from datetime import datetime
from typing import Optional


class PathManager:
    """Manages experiment paths and output directories."""
    
    def __init__(self, config: dict, run_name: Optional[str] = None):
        """
        Initialize path manager.
        
        Args:
            config: Configuration dictionary
            run_name: Optional override for run name
        """
        self.config = config
        self._setup_paths(run_name)
    
    def _setup_paths(self, run_name: Optional[str]):
        """Setup and validate all paths."""
        paths = self.config.get("paths", {}) or {}
        data_cfg = self.config.get("data", {}) or {}
        
        # Output root
        self.out_root = paths.get("out_root", "results/exp1")
        
        # Clean data directory
        self.clean_dir = paths.get(
            "clean_dir",
            data_cfg.get("clean_dir", "data/clean")
        )
        
        # Noise data directory
        self.noise_dir = paths.get(
            "noise_dir",
            data_cfg.get("train_noise_dir", data_cfg.get("noise_dir", "data/noise"))
        )
        
        # Generate run name
        if run_name:
            self.run_name = run_name
        else:
            # Extract variant from config
            variant = self._get_variant_name()
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.run_name = f"{variant}_{timestamp}"
        
        # Create output directory
        self.out_dir = os.path.join(self.out_root, self.run_name)
        os.makedirs(self.out_dir, exist_ok=True)
        
        print(f"[PATHS] Clean dir: {self.clean_dir}")
        print(f"[PATHS] Noise dir: {self.noise_dir}")
        print(f"[PATHS] Output dir: {self.out_dir}")
    
    def _get_variant_name(self) -> str:
        """Extract variant name from model type."""
        model_type = self.config.get("model_type", "experiment")
        # Remove common prefixes/suffixes
        variant = str(model_type).replace("exp1_", "").replace(".yaml", "").replace(".yml", "")
        return variant or "experiment"
    
    @staticmethod
    def ensure_dirs(*paths):
        """Ensure directories exist."""
        for p in paths:
            if p:
                os.makedirs(p, exist_ok=True)