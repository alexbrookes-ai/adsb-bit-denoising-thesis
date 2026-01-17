"""
experiments/data/file_discovery.py
----------------------------------------------------------------------
BER-aware file discovery and pairing logic.
"""

import os
import re
import hashlib
from typing import List, Optional, Tuple

# Patterns and constants
BER_TOKEN_RE = re.compile(r"BER(\d{1,3})(?=[^/]*$)")
LEGACY_NOISE_EXTS = (".gv", ".csv.gz", ".csv", ".gz")
NPZ_EXT = (".npz",)


class FileDiscovery:
    """Handles noise/clean file discovery and pairing."""
    
    def __init__(self, noise_dir: str, clean_dir: str, config: dict):
        """
        Initialize file discovery.
        
        Args:
            noise_dir: Directory containing noisy files
            clean_dir: Directory containing clean reference files
            config: Configuration dictionary
        """
        self.noise_dir = noise_dir
        self.clean_dir = self._canonical_clean_dir(clean_dir)
        self.config = config
        self.seed = int(config.get("seed", 1337))
        
        # Detect file format (prefer NPZ over legacy)
        self.exts, self.mode = self._detect_format()
        print(f"[DISCOVERY] Mode: {self.mode}, Extensions: {self.exts}")
    
    def _canonical_clean_dir(self, clean_dir: str) -> str:
        """Normalize clean directory path."""
        if not clean_dir:
            return clean_dir
        cd = os.path.abspath(clean_dir)
        # Check for nested clean_csv subdirectory
        maybe = os.path.join(cd, "clean_csv")
        if os.path.isdir(maybe):
            return maybe
        return cd
    
    def _detect_format(self) -> Tuple[Tuple[str, ...], str]:
        """Detect whether to use NPZ or legacy format."""
        npz_files = self._walk_noise_files(NPZ_EXT)
        if npz_files:
            return NPZ_EXT, "npz"
        return LEGACY_NOISE_EXTS, "legacy"
    
    def _walk_noise_files(self, exts: Tuple[str, ...]) -> List[str]:
        """Walk noise directory and find files with BER tags."""
        out = []
        for root, _, files in os.walk(self.noise_dir):
            for f in files:
                if not f.endswith(exts):
                    continue
                if self._extract_ber(f) is None:
                    continue
                out.append(os.path.join(root, f))
        return sorted(out)
    
    @staticmethod
    def _extract_ber(filename: str) -> Optional[int]:
        """Extract BER value from filename."""
        m = BER_TOKEN_RE.search(filename)
        return int(m.group(1)) if m else None
    
    def get_all_noise_files(self) -> List[str]:
        """Get all noise files with BER tags."""
        return self._walk_noise_files(self.exts)
    
    def find_clean_counterpart(self, noise_path: str) -> str:
        """
        Find matching clean file for a noise file.
        
        Args:
            noise_path: Path to noisy file
            
        Returns:
            Path to matching clean file
            
        Raises:
            FileNotFoundError: If no matching clean file found
        """
        if noise_path.endswith(".npz"):
            return self._clean_from_npz(noise_path)
        else:
            return self._find_clean_legacy(noise_path)
    
    def _clean_from_npz(self, noise_npz_path: str) -> str:
        """Find clean file from NPZ metadata or by name matching."""
        import numpy as np
        
        # Try reading source pointer from NPZ
        src = None
        try:
            z = np.load(noise_npz_path, allow_pickle=True)
            if "source_clean_csv" in z.files:
                src = str(z["source_clean_csv"].tolist() if isinstance(z["source_clean_csv"], np.ndarray) else z["source_clean_csv"])
        except Exception as e:
            raise RuntimeError(f"Failed reading npz: {noise_npz_path} ({e})")
        
        # Check if source path exists
        if src:
            if os.path.isfile(src):
                return src
            # Try in clean_dir
            basename = os.path.basename(src)
            candidate = os.path.join(self.clean_dir, basename)
            if os.path.isfile(candidate):
                return candidate
        
        # Fallback: name-based matching
        base = os.path.basename(noise_npz_path)
        stem = re.sub(r"_(uniform|burst|mixed)_BER\d{1,3}\.npz$", "", base)
        
        candidates = []
        for fn in os.listdir(self.clean_dir):
            if fn.endswith((".csv.gz", ".gz", ".csv")) and (fn.startswith(stem) or stem in fn):
                candidates.append(os.path.join(self.clean_dir, fn))
        
        if len(candidates) == 1:
            return candidates[0]
        
        # Prefer exact prefix match
        exact = [c for c in candidates if os.path.basename(c).startswith(stem)]
        if len(exact) == 1:
            return exact[0]
        
        raise FileNotFoundError(
            f"No unique clean file for npz '{base}' (stem='{stem}', found {len(candidates)} candidates)"
        )
    
    def _find_clean_legacy(self, noise_path: str) -> str:
        """Find clean file using legacy name-based matching."""
        noise_name = os.path.basename(noise_path)
        prefixes = self._derive_clean_prefixes(noise_name)
        candidates = os.listdir(self.clean_dir)
        
        # Try exact prefix matches
        for pref in prefixes:
            matches = [f for f in candidates if f.startswith(pref) and f.endswith((".csv.gz", ".gz", ".csv"))]
            if matches:
                return os.path.join(self.clean_dir, self._pick_best_by_ext(matches))
        
        # Try partial matches
        for pref in prefixes:
            matches = [f for f in candidates if f.startswith(pref)]
            if matches:
                return os.path.join(self.clean_dir, self._pick_best_by_ext(matches))
        
        raise FileNotFoundError(f"No matching clean file for noise '{noise_name}' (tried prefixes: {prefixes})")
    
    @staticmethod
    def _derive_clean_prefixes(noise_name: str) -> List[str]:
        """Derive possible clean file prefixes from noise filename."""
        root = re.sub(r"\.(csv\.gz|csv|gz|gv|npz)$", "", noise_name)
        root_no_ber = re.sub(r"_BER\d+.*$", "", root)
        demod = re.sub(r"(?:\.csv)?_(uniform|mixed|burst)$", ".csv", root_no_ber)
        
        prefixes = [root_no_ber]
        if demod != root_no_ber:
            prefixes.append(demod)
        if demod.endswith(".csv"):
            prefixes.append(demod[:-4])
        
        conservative = re.sub(r"(\.csv)?(_uniform|_mixed|_burst)?$", "", root_no_ber)
        if conservative not in prefixes:
            prefixes.append(conservative)
        
        # Deduplicate while preserving order
        seen, out = set(), []
        for p in prefixes:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out
    
    @staticmethod
    def _pick_best_by_ext(matches: List[str]) -> str:
        """Pick best file from matches based on extension priority."""
        priority = {".csv.gz": 0, ".gz": 1, ".csv": 2, ".gv": 3}
        def score(name: str) -> int:
            for ext, pr in priority.items():
                if name.endswith(ext):
                    return pr
            return 99
        return sorted(matches, key=score)[0]
    
    def pick_noise_file(
        self,
        ber_limit: int,
        ber_exact: Optional[int] = None,
        noise_type: Optional[str] = None,
        pick_tag: str = "train"
    ) -> str:
        """
        Pick a noise file based on BER criteria.
        
        Args:
            ber_limit: Maximum BER to consider
            ber_exact: If set, try to match this exact BER
            noise_type: If set, filter by noise type (uniform/burst/mixed)
            pick_tag: Tag for deterministic selection
            
        Returns:
            Path to selected noise file
        """
        files = self.get_all_noise_files()
        
        # Extract BER values
        with_ber = [(p, self._extract_ber(os.path.basename(p))) for p in files]
        with_ber = [(p, b) for (p, b) in with_ber if b is not None]
        
        if not with_ber:
            raise FileNotFoundError(f"No BER-tagged noise files found in {self.noise_dir}")
        
        # Filter by noise type if specified
        if noise_type:
            type_pattern = f"_{noise_type.lower().strip()}_"
            with_ber = [(p, b) for (p, b) in with_ber if type_pattern in os.path.basename(p).lower()]
            if not with_ber:
                print(f"[WARN] No files with noise_type='{noise_type}', using any type")
                with_ber = [(p, self._extract_ber(os.path.basename(p))) for p in files]
                with_ber = [(p, b) for (p, b) in with_ber if b is not None]
        
        # Select based on BER criteria
        if ber_exact is not None:
            valid = self._select_by_exact_ber(with_ber, ber_exact)
        else:
            valid = self._select_by_ber_limit(with_ber, ber_limit)
        
        # Deterministic selection from valid candidates
        chosen = self._stable_pick(sorted(valid), self.seed, ber_exact or ber_limit, pick_tag)
        print(f"[DISCOVERY] Selected: {os.path.basename(chosen)}")
        return chosen
    
    @staticmethod
    def _select_by_exact_ber(with_ber: List[Tuple[str, int]], target: int) -> List[str]:
        """Select files matching exact BER or closest match."""
        # Try exact match first
        exact = [p for (p, b) in with_ber if b == target]
        if exact:
            return exact
        
        # Try best ≤ target
        leq = [(p, b) for (p, b) in with_ber if b <= target]
        if leq:
            best_b = max(b for (_, b) in leq)
            return [p for (p, b) in leq if b == best_b]
        
        # Fallback: closest to target
        closest_b = min((b for (_, b) in with_ber), key=lambda b: abs(b - target))
        return [p for (p, b) in with_ber if b == closest_b]
    
    @staticmethod
    def _select_by_ber_limit(with_ber: List[Tuple[str, int]], limit: int) -> List[str]:
        """Select files with BER ≤ limit."""
        valid = [p for (p, b) in with_ber if b <= limit]
        if valid:
            return valid
        
        # No files ≤ limit: use minimum BER
        min_b = min(b for (_, b) in with_ber)
        return [p for (p, b) in with_ber if b == min_b]
    
    @staticmethod
    def _stable_pick(paths: List[str], seed: int, ber: int, tag: str) -> str:
        """Deterministically pick one path using hash-based selection."""
        if not paths:
            raise ValueError("_stable_pick called with empty list")
        h = hashlib.sha256(f"{seed}|{ber}|{tag}".encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % len(paths)
        return paths[idx]
    
    def get_init_data(self):
        """Get initial data for model shape initialization."""
        from .dataset_builder import DatasetBuilder
        
        # Pick a moderate BER file for initialization
        init_noise = self.pick_noise_file(ber_limit=40, pick_tag="init")
        init_clean = self.find_clean_counterpart(init_noise)
        
        print(f"[DISCOVERY] Init data: {os.path.basename(init_noise)}")
        
        builder = DatasetBuilder(self.config)
        return builder.load_pair(init_noise, init_clean)
    
    def get_train_data(self):
        """Get training data (for standard non-curriculum training)."""
        from .dataset_builder import DatasetBuilder
        
        curriculum = self.config.get("train_curriculum", {})
        ber_limit = int(curriculum.get("ber_limit", 100))
        noise_type = curriculum.get("noise_type", None)
        
        train_noise = self.pick_noise_file(
            ber_limit=ber_limit,
            noise_type=noise_type,
            pick_tag="train"
        )
        train_clean = self.find_clean_counterpart(train_noise)
        
        builder = DatasetBuilder(self.config)
        return builder.load_pair(train_noise, train_clean)