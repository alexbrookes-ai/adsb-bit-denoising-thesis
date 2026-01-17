"""
Stratified sampling for evaluation.
"""
import os
import numpy as np
from typing import Dict, List, Optional


class StratifiedSampler:
    """Stratified random sampling by BER level."""
    
    def __init__(self, file_discovery, seed: int = 42):
        self.file_discovery = file_discovery
        self.rng = np.random.RandomState(seed)
    
    def sample_files(
        self,
        n_per_ber: int,
        ber_levels: Optional[List[int]] = None
    ) -> Dict[int, List[str]]:
        """
        Sample n files per BER level.
        
        Returns:
            Dict mapping BER -> list of file paths
        """
        all_files = self.file_discovery.get_all_noise_files()
        
        # Group by BER
        files_by_ber: Dict[int, List[str]] = {}
        for fpath in all_files:
            ber = self.file_discovery._extract_ber(os.path.basename(fpath))
            if ber is None:
                continue
            if ber_levels is not None and ber not in ber_levels:
                continue
            files_by_ber.setdefault(ber, []).append(fpath)
        
        # Sort files within each BER for reproducibility
        for ber in files_by_ber:
            files_by_ber[ber].sort()
        
        # Sample
        sampled: Dict[int, List[str]] = {}
        for ber, files in files_by_ber.items():
            n_available = len(files)
            n_to_sample = min(n_per_ber, n_available)
            if n_to_sample <= 0:
                sampled[ber] = []
                continue
            idx = self.rng.choice(n_available, size=n_to_sample, replace=False)
            sampled[ber] = [files[i] for i in sorted(idx)]
        
        return sampled