"""
experiments/data/file_discovery.py
----------------------------------------------------------------------
BER-aware file discovery and pairing logic.

DROP-IN (updated 2026-01-18)

New behavior:
- Standard training (non-curriculum):
    - Builds a balanced training set across BER buckets.
    - Each BER bucket is equally represented at the WINDOW level (not just file count).
    - ALSO stratifies *within* each BER bucket by sampling windows per-file (prevents
      a single "easy/hard" file from dominating a BER bucket).
- Curriculum training:
    - Preserves legacy behavior: picks ONE training file based on ber_limit/noise_type.

Config knobs (all optional):
- training.balance_ber: bool (default True)  -> enable BER-balanced training in standard mode
- training.train_bers:  list[int]            -> explicit BER buckets to use (e.g., [10,20,30,40])
- training.train_noise_type: str|None        -> restrict to noise type during training (uniform/burst/mixed)
- training.train_files_per_ber: int          -> how many files to sample per BER bucket (default 1)
- training.train_windows_per_file: int|None  -> cap sampled windows PER FILE (default None = use all)
- training.train_windows_per_ber: int|None   -> cap sampled windows PER BER bucket before final balancing
- training.max_train_windows: int|None       -> cap total windows AFTER balancing across BER buckets
- training.seed: int                         -> uses config['seed'] if present

Notes:
- If a requested BER bucket has no files, it is skipped (with a warning).
- If only one BER bucket exists, falls back to that bucket.
- Returns dict with keys: X, Y, and ber (window-aligned labels).
"""

import os
import re
import hashlib
from typing import List, Optional, Tuple, Dict, Any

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
        out: List[str] = []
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
                src = str(
                    z["source_clean_csv"].tolist()
                    if isinstance(z["source_clean_csv"], np.ndarray)
                    else z["source_clean_csv"]
                )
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

        candidates: List[str] = []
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

    # ---------------------------------------------------------------------
    # Selection helpers
    # ---------------------------------------------------------------------
    def _group_noise_by_ber(self, noise_type: Optional[str] = None) -> Dict[int, List[str]]:
        """Return dict: ber -> [noise_paths] optionally filtered by noise_type."""
        files = self.get_all_noise_files()
        grouped: Dict[int, List[str]] = {}
        for p in files:
            base = os.path.basename(p)
            b = self._extract_ber(base)
            if b is None:
                continue
            if noise_type:
                type_pattern = f"_{noise_type.lower().strip()}_"
                if type_pattern not in base.lower():
                    continue
            grouped.setdefault(int(b), []).append(p)
        # sort each bucket for deterministic ordering
        for b in list(grouped.keys()):
            grouped[b] = sorted(grouped[b])
        return grouped

    @staticmethod
    def _stable_pick(paths: List[str], seed: int, ber: int, tag: str) -> str:
        """Deterministically pick one path using hash-based selection."""
        if not paths:
            raise ValueError("_stable_pick called with empty list")
        h = hashlib.sha256(f"{seed}|{ber}|{tag}".encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % len(paths)
        return paths[idx]

    def _stable_pick_k(self, paths: List[str], k: int, seed: int, ber: int, tag: str) -> List[str]:
        """
        Deterministically pick up to k unique paths from a list (stable shuffle via hash).
        """
        if k <= 0:
            return []
        if len(paths) <= k:
            return list(paths)

        # stable pseudo-shuffle using hash(seed|ber|tag|path)
        scored = []
        for p in paths:
            h = hashlib.sha256(f"{seed}|{ber}|{tag}|{os.path.basename(p)}".encode("utf-8")).digest()
            key = int.from_bytes(h[:8], "big")
            scored.append((key, p))
        scored.sort(key=lambda t: t[0])
        return [p for (_, p) in scored[:k]]

    @staticmethod
    def _rng_from_tokens(*tokens: Any):
        """
        Create a deterministic numpy RNG from arbitrary tokens.
        Keeps sampling stable across runs given the same tokens.
        """
        import numpy as np

        s = "|".join(str(t) for t in tokens)
        h = hashlib.sha256(s.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "big") & 0xFFFFFFFFFFFFFFFF
        return np.random.default_rng(seed)

    # ---------------------------------------------------------------------
    # Existing API: single-file pick (kept for init + curriculum / legacy)
    # ---------------------------------------------------------------------
    def pick_noise_file(
        self,
        ber_limit: int,
        ber_exact: Optional[int] = None,
        noise_type: Optional[str] = None,
        pick_tag: str = "train"
    ) -> str:
        """
        Pick a noise file based on BER criteria.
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
            filtered = [(p, b) for (p, b) in with_ber if type_pattern in os.path.basename(p).lower()]
            if filtered:
                with_ber = filtered
            else:
                print(f"[WARN] No files with noise_type='{noise_type}', using any type")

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
        exact = [p for (p, b) in with_ber if b == target]
        if exact:
            return exact

        leq = [(p, b) for (p, b) in with_ber if b <= target]
        if leq:
            best_b = max(b for (_, b) in leq)
            return [p for (p, b) in leq if b == best_b]

        closest_b = min((b for (_, b) in with_ber), key=lambda b: abs(b - target))
        return [p for (p, b) in with_ber if b == closest_b]

    @staticmethod
    def _select_by_ber_limit(with_ber: List[Tuple[str, int]], limit: int) -> List[str]:
        """Select files with BER ≤ limit."""
        valid = [p for (p, b) in with_ber if b <= limit]
        if valid:
            return valid
        min_b = min(b for (_, b) in with_ber)
        return [p for (p, b) in with_ber if b == min_b]

    # ---------------------------------------------------------------------
    # Data getters
    # ---------------------------------------------------------------------
    def get_init_data(self):
        """Get initial data for model shape initialization."""
        from .dataset_builder import DatasetBuilder

        init_noise = self.pick_noise_file(ber_limit=40, pick_tag="init")
        init_clean = self.find_clean_counterpart(init_noise)

        print(f"[DISCOVERY] Init data: {os.path.basename(init_noise)}")

        builder = DatasetBuilder(self.config)
        return builder.load_pair(init_noise, init_clean)

    def get_train_data(self, balance_by_ber: Optional[bool] = None):
        """
        Get training data.

        Behavior:
        - If curriculum training enabled (enabled && per_epoch): return a single picked file (legacy).
        - Else: build a BER-balanced training set unless disabled.

        Returns:
            dict with keys:
              X, Y, ber (window-aligned BER labels)
        """
        from .dataset_builder import DatasetBuilder
        import numpy as np

        builder = DatasetBuilder(self.config)

        # Detect curriculum mode (preserve legacy behavior)
        curriculum = self.config.get("train_curriculum", {}) or {}
        use_curriculum = bool(curriculum.get("enabled", False)) and bool(curriculum.get("per_epoch", False))

        tr_cfg = (self.config.get("training", {}) or {})

        # default: balance in standard mode, off in curriculum
        if balance_by_ber is None:
            balance_by_ber = bool(tr_cfg.get("balance_ber", (not use_curriculum)))

        # -------------------------
        # Curriculum mode (UNCHANGED)
        # -------------------------
        if use_curriculum or (not balance_by_ber):
            # If not balancing, keep the previous behavior (single-file pick),
            # because your upstream code was built around that.
            ber_limit = int(curriculum.get("ber_limit", 100))
            noise_type = curriculum.get("noise_type", None) or tr_cfg.get("train_noise_type", None)

            train_noise = self.pick_noise_file(
                ber_limit=ber_limit,
                noise_type=noise_type,
                pick_tag="train"
            )
            train_clean = self.find_clean_counterpart(train_noise)
            out = builder.load_pair(train_noise, train_clean)

            # Attach BER labels if possible
            try:
                b = self._extract_ber(os.path.basename(train_noise)) or -1
            except Exception:
                b = -1
            X = np.asarray(out.get("X"))
            out["ber"] = np.full((len(X),), int(b), dtype=np.int32)
            return out

        # -------------------------
        # Standard mode: BER-balanced + within-BER file stratification
        # -------------------------
        # Determine which BER buckets to use
        train_bers = tr_cfg.get("train_bers", None)
        train_noise_type = tr_cfg.get("train_noise_type", None)
        files_per_ber = int(tr_cfg.get("train_files_per_ber", 1))

        # cap sampled windows per file (prevents single file dominating within a BER bucket)
        windows_per_file = tr_cfg.get("train_windows_per_file", None)
        try:
            windows_per_file = int(windows_per_file) if windows_per_file is not None else None
        except Exception:
            windows_per_file = None

        # optional cap per BER bucket before final balancing (memory safety + file-mix control)
        windows_per_ber = tr_cfg.get("train_windows_per_ber", None)
        try:
            windows_per_ber = int(windows_per_ber) if windows_per_ber is not None else None
        except Exception:
            windows_per_ber = None

        # total window cap (applied after balancing)
        max_train_windows = tr_cfg.get("max_train_windows", None)
        try:
            max_train_windows = int(max_train_windows) if max_train_windows is not None else None
        except Exception:
            max_train_windows = None

        grouped = self._group_noise_by_ber(noise_type=train_noise_type)

        if train_bers is None:
            bers = sorted(grouped.keys())
        else:
            bers = []
            for b in train_bers:
                try:
                    bers.append(int(b))
                except Exception:
                    pass
            bers = sorted(list(dict.fromkeys(bers)))  # dedupe preserve order
            missing = [b for b in bers if b not in grouped]
            if missing:
                print(f"[WARN] Requested train_bers missing in noise_dir: {missing}. They will be skipped.")

        # keep only available
        bers = [b for b in bers if b in grouped and len(grouped[b]) > 0]
        if not bers:
            raise FileNotFoundError(
                f"No BER buckets available for training in {self.noise_dir} (noise_type={train_noise_type})"
            )

        # Deterministically choose K files per BER
        chosen_pairs: List[Tuple[str, str, int]] = []
        for b in bers:
            paths = grouped[b]
            pick_tag = f"train_balanced_{b}"
            picks = self._stable_pick_k(paths, files_per_ber, self.seed, b, pick_tag)
            for noise_path in picks:
                clean_path = self.find_clean_counterpart(noise_path)
                chosen_pairs.append((noise_path, clean_path, int(b)))

        print("[DISCOVERY] Training (balanced) selected files per BER:")
        by_b: Dict[int, List[str]] = {}
        for noise_path, _, b in chosen_pairs:
            by_b.setdefault(b, []).append(os.path.basename(noise_path))
        for b in sorted(by_b.keys()):
            print(f"  BER{b}: {len(by_b[b])} files")

        # Load per-BER pools with within-BER per-file sampling
        per_ber_X: Dict[int, Any] = {}
        per_ber_Y: Dict[int, Any] = {}

        for b in sorted(by_b.keys()):
            X_list = []
            Y_list = []
            # keep deterministic ordering of files within BER bucket
            file_pairs = [(n, c, bb) for (n, c, bb) in chosen_pairs if bb == b]
            file_pairs.sort(key=lambda t: os.path.basename(t[0]))

            for noise_path, clean_path, bb in file_pairs:
                try:
                    d = builder.load_pair(noise_path, clean_path)
                    X = np.asarray(d.get("X"))
                    Y = np.asarray(d.get("Y"))
                    if len(X) == 0:
                        continue

                    # ---- Within-BER stratification: cap windows per file (deterministic) ----
                    if windows_per_file is not None and windows_per_file > 0 and len(X) > windows_per_file:
                        rng = self._rng_from_tokens(self.seed, "train_windows_per_file", bb, os.path.basename(noise_path))
                        idx = rng.choice(len(X), size=int(windows_per_file), replace=False)
                        X = X[idx]
                        Y = Y[idx]

                    X_list.append(X)
                    Y_list.append(Y)
                except Exception as e:
                    print(f"[WARN] Failed load_pair for {os.path.basename(noise_path)}: {e}")
                    continue

            if not X_list:
                print(f"[WARN] BER{b}: produced 0 windows after loading/sampling; skipping bucket.")
                continue

            Xb = np.concatenate(X_list, axis=0)
            Yb = np.concatenate(Y_list, axis=0)

            # ---- Optional cap per BER bucket (deterministic) ----
            if windows_per_ber is not None and windows_per_ber > 0 and len(Xb) > windows_per_ber:
                rng = self._rng_from_tokens(self.seed, "train_windows_per_ber", b)
                idx = rng.choice(len(Xb), size=int(windows_per_ber), replace=False)
                Xb = Xb[idx]
                Yb = Yb[idx]

            per_ber_X[b] = Xb
            per_ber_Y[b] = Yb

        bers_final = sorted(per_ber_X.keys())
        if not bers_final:
            raise ValueError("No training windows produced in balanced mode (all loads empty/failed).")

        # Final balancing across BER at WINDOW level
        if len(bers_final) == 1:
            b0 = bers_final[0]
            X_all = per_ber_X[b0]
            Y_all = per_ber_Y[b0]
            ber_all = np.full((len(X_all),), int(b0), dtype=np.int32)

            # Apply max_train_windows if requested (deterministic)
            if max_train_windows is not None and max_train_windows > 0 and len(X_all) > max_train_windows:
                rng = self._rng_from_tokens(self.seed, "max_train_windows_single_ber", b0)
                idx = rng.choice(len(X_all), size=int(max_train_windows), replace=False)
                X_all = X_all[idx]
                Y_all = Y_all[idx]
                ber_all = ber_all[idx]

            print(f"[TRAIN] Single-BER training bucket: BER{b0} windows={len(ber_all)}")
            return {"X": X_all, "Y": Y_all, "ber": ber_all}

        # Determine per-BER take after balancing
        avail = {b: int(len(per_ber_X[b])) for b in bers_final}
        min_avail = min(avail.values())

        if max_train_windows is None:
            per_take = min_avail
            per_take_by = {b: per_take for b in bers_final}
        else:
            # Split max_train_windows across BER buckets as evenly as possible
            nb = len(bers_final)
            base = int(max_train_windows) // nb if max_train_windows > 0 else 0
            rem = int(max_train_windows) - base * nb if max_train_windows and max_train_windows > 0 else 0
            per_take_by = {}
            for i, b in enumerate(sorted(bers_final)):
                take = base + (1 if i < rem else 0)
                take = max(0, int(take))
                # ensure at least 1 per bucket if budget allows
                if max_train_windows and max_train_windows > 0 and take == 0:
                    take = 1
                per_take_by[b] = min(take, avail[b])

            # if user asked for a large budget, still limited by min_avail
            # (keeps buckets balanced when possible)
            # We intentionally do NOT force equal counts here if budget split differs.
            # If you want strict equality, set max_train_windows divisible by nb.
            if all(per_take_by[b] > 0 for b in bers_final):
                # also cap by min_avail to avoid imbalance when budget is large
                cap = min(min_avail, max(per_take_by.values()))
                for b in bers_final:
                    per_take_by[b] = min(per_take_by[b], cap)

        # Sample per BER bucket deterministically
        X_out = []
        Y_out = []
        ber_out = []

        for b in sorted(bers_final):
            Xb = per_ber_X[b]
            Yb = per_ber_Y[b]
            take = int(per_take_by.get(b, 0))
            if take <= 0 or len(Xb) == 0:
                continue

            if take >= len(Xb):
                sel = None  # take all
            else:
                rng = self._rng_from_tokens(self.seed, "final_balance", b)
                sel = rng.choice(len(Xb), size=take, replace=False)

            if sel is None:
                Xs = Xb
                Ys = Yb
            else:
                Xs = Xb[sel]
                Ys = Yb[sel]

            X_out.append(Xs)
            Y_out.append(Ys)
            ber_out.append(np.full((len(Xs),), int(b), dtype=np.int32))

        if not X_out:
            raise ValueError("No training windows after final BER balancing (unexpected).")

        X_all = np.concatenate(X_out, axis=0)
        Y_all = np.concatenate(Y_out, axis=0)
        ber_all = np.concatenate(ber_out, axis=0)

        # Shuffle final training set deterministically (mix across BER + within BER)
        rng = self._rng_from_tokens(self.seed, "final_shuffle")
        perm = rng.permutation(len(X_all))
        X_all = X_all[perm]
        Y_all = Y_all[perm]
        ber_all = ber_all[perm]

        # Print final distribution
        uniq, cnt = np.unique(ber_all, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(uniq.tolist(), cnt.tolist())}
        print(f"[TRAIN] Balanced BER window distribution: {dist} (total={len(ber_all)})")

        return {"X": X_all, "Y": Y_all, "ber": ber_all}
