"""
Stratified sampling for evaluation.

DROP-IN (updated 2026-01-18)

Updates / New behavior:
- Supports BOTH:
  1) "single sample" mode (original behavior): sample n files per BER once
  2) "bootstrap" mode: produce R independent stratified resamples for evaluation
     without retraining the model (your desired "10x eval" behavior).

Key points:
- Sampling is deterministic given (seed, bootstrap_id).
- Sampling is stratified by BER, and can optionally stratify by noise_type.
- Returns stable ordering (sorted) for reproducibility.
- Skips missing BER buckets gracefully.

API:
- sample_files(n_per_ber, ber_levels=None, noise_type=None) -> {ber: [paths]}
- sample_files_bootstrap(n_per_ber, repeats, ber_levels=None, noise_type=None)
    -> List[{ber: [paths]}] length=repeats
"""

from __future__ import annotations

import os
import numpy as np
from typing import Dict, List, Optional, Any


class StratifiedSampler:
    """Stratified random sampling by BER level."""

    def __init__(self, file_discovery, seed: int = 42):
        self.file_discovery = file_discovery
        self.seed = int(seed)

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _rng(self, bootstrap_id: int = 0) -> np.random.Generator:
        # Use Generator for modern reproducibility; vary by bootstrap_id
        # Keep it stable across processes (no reliance on global state).
        s = (int(self.seed) * 1000003 + int(bootstrap_id) * 9176) & 0xFFFFFFFF
        return np.random.default_rng(s)

    def _group_files_by_ber(
        self,
        ber_levels: Optional[List[int]] = None,
        noise_type: Optional[str] = None,
    ) -> Dict[int, List[str]]:
        all_files = self.file_discovery.get_all_noise_files()

        files_by_ber: Dict[int, List[str]] = {}
        type_pattern = None
        if noise_type:
            type_pattern = f"_{noise_type.lower().strip()}_"

        for fpath in all_files:
            base = os.path.basename(fpath)

            if type_pattern and type_pattern not in base.lower():
                continue

            ber = self.file_discovery._extract_ber(base)
            if ber is None:
                continue

            if ber_levels is not None:
                try:
                    if int(ber) not in set(int(b) for b in ber_levels):
                        continue
                except Exception:
                    # if ber_levels has weird types, just ignore the filter
                    pass

            files_by_ber.setdefault(int(ber), []).append(fpath)

        # Sort files within each BER for reproducibility
        for ber in files_by_ber:
            files_by_ber[ber].sort()

        return files_by_ber

    # -----------------------------
    # Public API
    # -----------------------------
    def sample_files(
        self,
        n_per_ber: int,
        ber_levels: Optional[List[int]] = None,
        noise_type: Optional[str] = None,
        bootstrap_id: int = 0,
    ) -> Dict[int, List[str]]:
        """
        Sample n files per BER level (single draw).

        Args:
            n_per_ber: number of files per BER bucket
            ber_levels: optional list of BERs to include
            noise_type: optional filter (uniform/burst/mixed)
            bootstrap_id: changes RNG stream (used internally for bootstrap)

        Returns:
            Dict mapping BER -> list of file paths
        """
        n_per_ber = int(n_per_ber)
        rng = self._rng(bootstrap_id=bootstrap_id)

        files_by_ber = self._group_files_by_ber(ber_levels=ber_levels, noise_type=noise_type)

        sampled: Dict[int, List[str]] = {}
        for ber, files in sorted(files_by_ber.items(), key=lambda t: t[0]):
            n_available = int(len(files))
            n_to_sample = min(n_per_ber, n_available)

            if n_to_sample <= 0:
                sampled[int(ber)] = []
                continue

            if n_to_sample == n_available:
                picked = list(files)
            else:
                idx = rng.choice(n_available, size=n_to_sample, replace=False)
                picked = [files[i] for i in sorted(idx.tolist())]

            sampled[int(ber)] = picked

        return sampled

    def sample_files_bootstrap(
        self,
        n_per_ber: int,
        repeats: int,
        ber_levels: Optional[List[int]] = None,
        noise_type: Optional[str] = None,
    ) -> List[Dict[int, List[str]]]:
        """
        Produce multiple stratified resamples (bootstrap-style) for evaluation.

        This is intended to be used like:
          repeats=10 -> evaluate the SAME trained model 10 times with different
          stratified samples to get mean/std, without retraining.

        Returns:
            list of sampled dicts, length=repeats
        """
        repeats = int(repeats)
        if repeats <= 0:
            return []

        out: List[Dict[int, List[str]]] = []
        for r in range(repeats):
            out.append(
                self.sample_files(
                    n_per_ber=int(n_per_ber),
                    ber_levels=ber_levels,
                    noise_type=noise_type,
                    bootstrap_id=int(r),
                )
            )
        return out
