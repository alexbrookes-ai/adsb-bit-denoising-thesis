#!/usr/bin/env python3
"""
experiments/data/file_discovery.py
----------------------------------------------------------------------

BER-aware file discovery and pairing logic.

DROP-IN (updated 2026-02-10)

What this drop-in guarantees
----------------------------
1) Runtime train/val split from ONE noisy pool (noise_dir)
   - noise_dir may be a single folder (e.g., data/Train_Validation) containing ALL noisy trajectories
   - We split the noisy files at runtime into train/val using a deterministic RNG:
       default: train=80%, val=20%
   - Split is STRATIFIED BY BER (each BER bucket is split independently)
   - Split is DETERMINISTIC given:
       - config["seed"]
       - sorted file list
       - val_fraction
       - optional split_salt
       - optional noise_type filter
   - Split is computed ONCE and cached per (seed, val_fraction, split_salt, noise_type_filter, exts, mode)

2) get_train_data() behavior
   - If training.round_robin.enabled is True, get_train_data() ALWAYS returns a MULTI-BER bundle
     (never single-file), even if balance_by_ber=False is passed.
   - Supports multi-BER UNBALANCED bundles (still returns window-aligned 'ber').
   - Carries through optional 'adj' returned by DatasetBuilder.load_pair(), with correct alignment
     under sampling, concatenation, shuffle, and slicing.
   - IMPORTANT: when round_robin is disabled, balance_by_ber=False yields UNBALANCED MULTI-BER
     (not single-file), unless curriculum-per-epoch is enabled.

3) Exposes APIs for trainers/runners
   - select_training_files_per_ber(bers, noise_type=..., val_fraction=..., seed=..., split_salt=...)
   - select_validation_files_per_ber(bers, noise_type=..., val_fraction=..., seed=..., split_salt=...)
   - get_all_noise_files_train(...)
   - get_all_noise_files_val(...)
   - plus compatibility aliases used by older trainers:
       get_all_noise_files(), list_noise_files(), discover_noise_files(), all_noise_files()

Fixes vs 2026-02-02
-------------------
- train_files_per_ber semantics improved:
    * training.train_files_per_ber <= 0 now means "ALL files in that BER bucket" (after train/val split),
      rather than selecting 0 files (which was useless and caused "1 file per BER" unless overridden).
- Logs now include the effective train_files_per_ber value.

Config keys supported (all optional)
------------------------------------
seed: int (default 1337)

training:
  ber_levels: list[int] | None        # (also supports train_bers)
  train_bers: list[int] | None
  train_noise_type: str | None
  train_files_per_ber: int (default 1; <=0 => ALL)
  train_windows_per_file: int | None
  train_windows_per_ber: int | None
  max_train_windows: int | None
  balance_ber: bool (default True)
  round_robin:
    enabled: bool (default False)

validation:
  fraction: float (default 0.2)       # (also supports val_fraction)
  val_fraction: float
  split_salt: str (default "")

Backward-compat (optional):
evaluation:
  val_fraction: float
"""

from __future__ import annotations

import os
import re
import hashlib
from typing import List, Optional, Tuple, Dict, Any

BER_TOKEN_RE = re.compile(r"BER(\d{1,3})(?=[^/]*$)", re.IGNORECASE)
LEGACY_NOISE_EXTS = (".gv", ".csv.gz", ".csv", ".gz")
NPZ_EXT = (".npz",)


def _lower_exts(exts: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(e.lower() for e in exts)


class FileDiscovery:
    """Handles noise/clean file discovery and pairing, plus deterministic runtime train/val split."""

    def __init__(self, noise_dir: str, clean_dir: str, config: dict):
        self.noise_dir = noise_dir
        self.clean_dir = self._canonical_clean_dir(clean_dir)
        self.config = config or {}
        self.seed = int(self.config.get("seed", 1337))

        # Split defaults (may be overridden at call-time)
        self._val_fraction_default = self._get_val_fraction_default()
        self._split_salt_default = self._get_split_salt_default()

        # Cache for split results:
        # key: (seed, val_fraction, split_salt, noise_type_lower_or_None, exts, mode)
        # val: (train_by_ber, val_by_ber)
        self._split_cache: Dict[Tuple[Any, ...], Tuple[Dict[int, List[str]], Dict[int, List[str]]]] = {}

        # Optional cache for file listing (by exts)
        self._all_noise_files_cache: Dict[Tuple[str, ...], List[str]] = {}

        self.exts, self.mode = self._detect_format()
        print(f"[DISCOVERY] Mode: {self.mode}, Extensions: {self.exts}")
        print(
            f"[DISCOVERY] Runtime split defaults: train={(1.0 - self._val_fraction_default):.2f}, "
            f"val={self._val_fraction_default:.2f}, salt='{self._split_salt_default}'"
        )

    # ----------------------------- split defaults -----------------------------

    def _get_val_fraction_default(self) -> float:
        # Prefer validation.fraction / validation.val_fraction, else evaluation.val_fraction, else 0.2
        v_cfg = self.config.get("validation", {}) or {}
        e_cfg = self.config.get("evaluation", {}) or {}
        frac = v_cfg.get("fraction", v_cfg.get("val_fraction", e_cfg.get("val_fraction", 0.2)))
        try:
            frac = float(frac)
        except Exception:
            frac = 0.2
        # Clamp
        if frac < 0.0:
            frac = 0.0
        if frac > 0.9:
            frac = 0.9
        return frac

    def _get_split_salt_default(self) -> str:
        v_cfg = self.config.get("validation", {}) or {}
        salt = v_cfg.get("split_salt", "")
        return str(salt) if salt is not None else ""

    def _get_val_fraction_dynamic(self) -> float:
        # Reads current config (in case config was mutated post-init)
        v_cfg = self.config.get("validation", {}) or {}
        e_cfg = self.config.get("evaluation", {}) or {}
        frac = v_cfg.get("fraction", v_cfg.get("val_fraction", e_cfg.get("val_fraction", None)))
        if frac is None:
            return float(self._val_fraction_default)
        try:
            frac = float(frac)
        except Exception:
            return float(self._val_fraction_default)
        return float(min(max(frac, 0.0), 0.9))

    def _get_split_salt_dynamic(self) -> str:
        v_cfg = self.config.get("validation", {}) or {}
        salt = v_cfg.get("split_salt", None)
        if salt is None:
            return str(self._split_salt_default)
        return str(salt)

    # ----------------------------- paths / format -----------------------------

    def _canonical_clean_dir(self, clean_dir: str) -> str:
        if not clean_dir:
            return clean_dir
        cd = os.path.abspath(clean_dir)
        maybe = os.path.join(cd, "clean_csv")
        if os.path.isdir(maybe):
            return maybe
        return cd

    def _detect_format(self) -> Tuple[Tuple[str, ...], str]:
        """
        If any NPZ exists anywhere under noise_dir, prefer NPZ mode.
        IMPORTANT: This detection does NOT require BER token in filename.
        """
        npz_files = self._walk_noise_files_uncached(NPZ_EXT, require_ber=False)
        if npz_files:
            return NPZ_EXT, "npz"
        return LEGACY_NOISE_EXTS, "legacy"

    def _walk_noise_files_uncached(self, exts: Tuple[str, ...], *, require_ber: bool = True) -> List[str]:
        out: List[str] = []
        exts_l = _lower_exts(tuple(exts))
        for root, _, files in os.walk(self.noise_dir):
            for f in files:
                if not f.lower().endswith(exts_l):
                    continue
                if require_ber and (self._extract_ber(f) is None):
                    continue
                out.append(os.path.join(root, f))
        return sorted(out)

    def _walk_noise_files(self, exts: Tuple[str, ...]) -> List[str]:
        # cheap cache keyed by extension tuple (normalized to lowercase)
        key = _lower_exts(tuple(exts))
        if key in self._all_noise_files_cache:
            return list(self._all_noise_files_cache[key])
        files = self._walk_noise_files_uncached(exts, require_ber=True)
        self._all_noise_files_cache[key] = list(files)
        return files

    @staticmethod
    def _extract_ber(filename: str) -> Optional[int]:
        m = BER_TOKEN_RE.search(filename)
        return int(m.group(1)) if m else None

    # ---- compatibility aliases used by other modules ----
    def extract_ber(self, filename: str) -> Optional[int]:
        return self._extract_ber(filename)

    def get_ber_from_name(self, filename: str) -> Optional[int]:
        return self._extract_ber(filename)

    def get_all_noise_files(self) -> List[str]:
        return self._walk_noise_files(self.exts)

    def list_noise_files(self) -> List[str]:
        return self.get_all_noise_files()

    def discover_noise_files(self) -> List[str]:
        return self.get_all_noise_files()

    def all_noise_files(self) -> List[str]:
        return self.get_all_noise_files()

    # ----------------------------- clean pairing -----------------------------

    def find_clean_counterpart(self, noise_path: str) -> str:
        if noise_path.lower().endswith(".npz"):
            return self._clean_from_npz(noise_path)
        return self._find_clean_legacy(noise_path)

    def _clean_from_npz(self, noise_npz_path: str) -> str:
        import numpy as np

        src: Optional[str] = None
        try:
            z = np.load(noise_npz_path, allow_pickle=True)
            if "source_clean_csv" in z.files:
                v = z["source_clean_csv"]
                if isinstance(v, np.ndarray):
                    try:
                        src = str(v.tolist())
                    except Exception:
                        src = str(v)
                else:
                    src = str(v)
        except Exception as e:
            raise RuntimeError(f"Failed reading npz: {noise_npz_path} ({e})")

        # If stored path exists, use it
        if src:
            src = src.strip().strip("'").strip('"')
            if os.path.isfile(src):
                return src
            # try basename within clean_dir
            basename = os.path.basename(src)
            candidate = os.path.join(self.clean_dir, basename)
            if os.path.isfile(candidate):
                return candidate

        # fall back to stem heuristics (BER token optional)
        base = os.path.basename(noise_npz_path)
        stem = re.sub(r"_(uniform|burst|mixed)_BER\d{1,3}\.npz$", "", base, flags=re.IGNORECASE)
        stem = re.sub(r"\.npz$", "", stem, flags=re.IGNORECASE)

        candidates: List[str] = []
        try:
            for fn in os.listdir(self.clean_dir):
                fn_l = fn.lower()
                if fn_l.endswith((".csv.gz", ".gz", ".csv")) and (fn.startswith(stem) or stem in fn):
                    candidates.append(os.path.join(self.clean_dir, fn))
        except FileNotFoundError:
            raise FileNotFoundError(f"clean_dir not found: {self.clean_dir}")

        if len(candidates) == 1:
            return candidates[0]

        exact = [c for c in candidates if os.path.basename(c).startswith(stem)]
        if len(exact) == 1:
            return exact[0]

        raise FileNotFoundError(
            f"No unique clean file for npz '{base}' (stem='{stem}', found {len(candidates)} candidates)"
        )

    def _find_clean_legacy(self, noise_path: str) -> str:
        noise_name = os.path.basename(noise_path)
        prefixes = self._derive_clean_prefixes(noise_name)
        candidates = os.listdir(self.clean_dir)

        for pref in prefixes:
            matches = [f for f in candidates if f.startswith(pref) and f.lower().endswith((".csv.gz", ".gz", ".csv"))]
            if matches:
                return os.path.join(self.clean_dir, self._pick_best_by_ext(matches))

        for pref in prefixes:
            matches = [f for f in candidates if f.startswith(pref)]
            if matches:
                return os.path.join(self.clean_dir, self._pick_best_by_ext(matches))

        raise FileNotFoundError(f"No matching clean file for noise '{noise_name}' (tried prefixes: {prefixes})")

    @staticmethod
    def _derive_clean_prefixes(noise_name: str) -> List[str]:
        root = re.sub(r"\.(csv\.gz|csv|gz|gv|npz)$", "", noise_name, flags=re.IGNORECASE)
        root_no_ber = re.sub(r"_BER\d+.*$", "", root, flags=re.IGNORECASE)
        demod = re.sub(r"(?:\.csv)?_(uniform|mixed|burst)$", ".csv", root_no_ber, flags=re.IGNORECASE)

        prefixes = [root_no_ber]
        if demod != root_no_ber:
            prefixes.append(demod)
        if demod.endswith(".csv"):
            prefixes.append(demod[:-4])

        conservative = re.sub(r"(\.csv)?(_uniform|_mixed|_burst)?$", "", root_no_ber, flags=re.IGNORECASE)
        if conservative not in prefixes:
            prefixes.append(conservative)

        seen, out = set(), []
        for p in prefixes:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out

    @staticmethod
    def _pick_best_by_ext(matches: List[str]) -> str:
        priority = {".csv.gz": 0, ".gz": 1, ".csv": 2, ".gv": 3}

        def score(name: str) -> int:
            nl = name.lower()
            for ext, pr in priority.items():
                if nl.endswith(ext):
                    return pr
            return 99

        return sorted(matches, key=score)[0]

    # ----------------------------- grouping -----------------------------

    def _group_noise_by_ber(self, noise_type: Optional[str] = None) -> Dict[int, List[str]]:
        files = self.get_all_noise_files()
        grouped: Dict[int, List[str]] = {}
        type_pattern = None
        if noise_type:
            type_pattern = f"_{noise_type.lower().strip()}_"

        for p in files:
            base = os.path.basename(p)
            b = self._extract_ber(base)
            if b is None:
                continue
            if type_pattern and (type_pattern not in base.lower()):
                continue
            grouped.setdefault(int(b), []).append(p)

        for b in list(grouped.keys()):
            grouped[b] = sorted(grouped[b])
        return grouped

    # ----------------------------- deterministic helpers -----------------------------

    @staticmethod
    def _stable_pick(paths: List[str], seed: int, ber: int, tag: str) -> str:
        if not paths:
            raise ValueError("_stable_pick called with empty list")
        h = hashlib.sha256(f"{seed}|{ber}|{tag}".encode("utf-8")).digest()
        idx = int.from_bytes(h[:4], "big") % len(paths)
        return paths[idx]

    def _stable_pick_k(self, paths: List[str], k: int, seed: int, ber: int, tag: str) -> List[str]:
        """
        Stable deterministic selection of k files from 'paths'.

        Semantics:
          - k <= 0  => ALL paths (after split + optional noise_type filter)
          - k >= len(paths) => ALL paths
          - else => pick k stable-hashed by (seed, ber, tag, basename)
        """
        if paths is None:
            return []
        paths = list(paths)

        try:
            k_int = int(k)
        except Exception:
            k_int = 1

        if k_int <= 0:
            return list(paths)
        if len(paths) <= k_int:
            return list(paths)

        scored = []
        for p in paths:
            h = hashlib.sha256(f"{seed}|{ber}|{tag}|{os.path.basename(p)}".encode("utf-8")).digest()
            key = int.from_bytes(h[:8], "big")
            scored.append((key, p))
        scored.sort(key=lambda t: t[0])
        return [p for (_, p) in scored[:k_int]]

    @staticmethod
    def _rng_from_tokens(*tokens: Any):
        import numpy as np

        s = "|".join(str(t) for t in tokens)
        h = hashlib.sha256(s.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "big") & 0xFFFFFFFFFFFFFFFF
        return np.random.default_rng(seed)

    # ----------------------------- runtime split -----------------------------

    def _split_key(
        self,
        *,
        seed: int,
        val_fraction: float,
        split_salt: str,
        noise_type: Optional[str],
    ) -> Tuple[Any, ...]:
        nt = (noise_type.lower().strip() if isinstance(noise_type, str) and noise_type.strip() else None)
        return (int(seed), float(val_fraction), str(split_salt), nt, _lower_exts(tuple(self.exts)), self.mode)

    def _ensure_split(
        self,
        *,
        seed: int,
        val_fraction: float,
        split_salt: str,
        noise_type: Optional[str] = None,
    ) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
        """
        Deterministically split the noisy file pool into train/val, stratified by BER.

        Returns:
          (train_by_ber, val_by_ber)
        """
        # Clamp
        try:
            vf = float(val_fraction)
        except Exception:
            vf = float(self._val_fraction_default)
        vf = float(min(max(vf, 0.0), 0.9))

        key = self._split_key(seed=seed, val_fraction=vf, split_salt=split_salt, noise_type=noise_type)
        if key in self._split_cache:
            return self._split_cache[key]

        grouped = self._group_noise_by_ber(noise_type=noise_type)

        train_by_ber: Dict[int, List[str]] = {}
        val_by_ber: Dict[int, List[str]] = {}

        # Use stable per-BER RNG so BER buckets are independent.
        for ber in sorted(grouped.keys()):
            flist = sorted(grouped[ber])
            n = len(flist)
            if n == 0:
                continue

            rng = self._rng_from_tokens(seed, split_salt, "split", ber)
            perm = rng.permutation(n)

            # Compute val count; keep at least one train when possible.
            n_val = int(round(vf * n))

            if n >= 2:
                n_val = max(1, min(n - 1, n_val)) if vf > 0.0 else 0
            else:
                n_val = 0  # only one file -> keep in train

            val_idx = perm[:n_val]
            trn_idx = perm[n_val:]

            val_by_ber[int(ber)] = [flist[int(i)] for i in val_idx]
            train_by_ber[int(ber)] = [flist[int(i)] for i in trn_idx]

        self._split_cache[key] = (train_by_ber, val_by_ber)

        # Print split summary once per computed key
        try:
            tr_ct = {b: len(train_by_ber.get(b, [])) for b in sorted(train_by_ber.keys())}
            va_ct = {b: len(val_by_ber.get(b, [])) for b in sorted(val_by_ber.keys())}
            print(f"[DISCOVERY] Split computed (seed={seed}, val_fraction={vf}, salt='{split_salt}', noise_type={noise_type}):")
            for b in sorted(set(list(tr_ct.keys()) + list(va_ct.keys()))):
                print(f"  BER{b}: train_files={tr_ct.get(b, 0)}  val_files={va_ct.get(b, 0)}")
        except Exception:
            pass

        return train_by_ber, val_by_ber

    def _get_val_fraction(self, val_fraction: Optional[float]) -> float:
        if val_fraction is None:
            return float(self._get_val_fraction_dynamic())
        try:
            return float(min(max(float(val_fraction), 0.0), 0.9))
        except Exception:
            return float(self._get_val_fraction_dynamic())

    def _get_split_salt(self, split_salt: Optional[str]) -> str:
        if split_salt is None:
            return str(self._get_split_salt_dynamic())
        return str(split_salt)

    # ----------------------------- public selection APIs -----------------------------

    def select_training_files_per_ber(
        self,
        bers: List[int],
        *,
        noise_type: Optional[str] = None,
        seed: Optional[int] = None,
        val_fraction: Optional[float] = None,
        split_salt: Optional[str] = None,
    ) -> Dict[int, List[str]]:
        """Returns training file paths per BER, based on deterministic runtime split."""
        s = int(self.seed if seed is None else seed)
        vf = self._get_val_fraction(val_fraction)
        salt = self._get_split_salt(split_salt)
        train_by_ber, _ = self._ensure_split(seed=s, val_fraction=vf, split_salt=salt, noise_type=noise_type)

        out: Dict[int, List[str]] = {}
        for b in bers:
            try:
                bb = int(b)
            except Exception:
                continue
            out[bb] = list(train_by_ber.get(bb, []))
        return out

    def select_validation_files_per_ber(
        self,
        bers: List[int],
        *,
        noise_type: Optional[str] = None,
        seed: Optional[int] = None,
        val_fraction: Optional[float] = None,
        split_salt: Optional[str] = None,
    ) -> Dict[int, List[str]]:
        """Returns validation file paths per BER, based on deterministic runtime split."""
        s = int(self.seed if seed is None else seed)
        vf = self._get_val_fraction(val_fraction)
        salt = self._get_split_salt(split_salt)
        _, val_by_ber = self._ensure_split(seed=s, val_fraction=vf, split_salt=salt, noise_type=noise_type)

        out: Dict[int, List[str]] = {}
        for b in bers:
            try:
                bb = int(b)
            except Exception:
                continue
            out[bb] = list(val_by_ber.get(bb, []))
        return out

    def get_all_noise_files_train(
        self,
        *,
        noise_type: Optional[str] = None,
        seed: Optional[int] = None,
        val_fraction: Optional[float] = None,
        split_salt: Optional[str] = None,
    ) -> List[str]:
        """Flattened list of ALL training noise files across all BERs, based on runtime split."""
        s = int(self.seed if seed is None else seed)
        vf = self._get_val_fraction(val_fraction)
        salt = self._get_split_salt(split_salt)
        train_by_ber, _ = self._ensure_split(seed=s, val_fraction=vf, split_salt=salt, noise_type=noise_type)
        out: List[str] = []
        for b in sorted(train_by_ber.keys()):
            out.extend(train_by_ber[b])
        return out

    def get_all_noise_files_val(
        self,
        *,
        noise_type: Optional[str] = None,
        seed: Optional[int] = None,
        val_fraction: Optional[float] = None,
        split_salt: Optional[str] = None,
    ) -> List[str]:
        """Flattened list of ALL validation noise files across all BERs, based on runtime split."""
        s = int(self.seed if seed is None else seed)
        vf = self._get_val_fraction(val_fraction)
        salt = self._get_split_salt(split_salt)
        _, val_by_ber = self._ensure_split(seed=s, val_fraction=vf, split_salt=salt, noise_type=noise_type)
        out: List[str] = []
        for b in sorted(val_by_ber.keys()):
            out.extend(val_by_ber[b])
        return out

    # ----------------------------- legacy single-file picker -----------------------------

    def pick_noise_file(
        self,
        ber_limit: int,
        ber_exact: Optional[int] = None,
        noise_type: Optional[str] = None,
        pick_tag: str = "train",
    ) -> str:
        files = self.get_all_noise_files()
        with_ber = [(p, self._extract_ber(os.path.basename(p))) for p in files]
        with_ber = [(p, b) for (p, b) in with_ber if b is not None]

        if not with_ber:
            raise FileNotFoundError(f"No BER-tagged noise files found in {self.noise_dir}")

        if noise_type:
            type_pattern = f"_{noise_type.lower().strip()}_"
            filtered = [(p, b) for (p, b) in with_ber if type_pattern in os.path.basename(p).lower()]
            if filtered:
                with_ber = filtered
            else:
                print(f"[WARN] No files with noise_type='{noise_type}', using any type")

        if ber_exact is not None:
            valid = self._select_by_exact_ber(with_ber, int(ber_exact))
        else:
            valid = self._select_by_ber_limit(with_ber, int(ber_limit))

        chosen = self._stable_pick(sorted(valid), self.seed, int(ber_exact or ber_limit), pick_tag)
        print(f"[DISCOVERY] Selected: {os.path.basename(chosen)}")
        return chosen

    @staticmethod
    def _select_by_exact_ber(with_ber: List[Tuple[str, int]], target: int) -> List[str]:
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
        valid = [p for (p, b) in with_ber if b <= limit]
        if valid:
            return valid
        min_b = min(b for (_, b) in with_ber)
        return [p for (p, b) in with_ber if b == min_b]

    # ----------------------------- init data -----------------------------

    def get_init_data(self):
        from .dataset_builder import DatasetBuilder

        init_noise = self.pick_noise_file(ber_limit=40, pick_tag="init")
        init_clean = self.find_clean_counterpart(init_noise)

        print(f"[DISCOVERY] Init data: {os.path.basename(init_noise)}")

        builder = DatasetBuilder(self.config)
        return builder.load_pair(init_noise, init_clean)

    # ----------------------------- training data bundle -----------------------------

    def _infer_train_bers(self) -> Optional[List[int]]:
        tr_cfg = (self.config.get("training", {}) or {})

        # support multiple key names
        cand = tr_cfg.get("ber_levels", None)
        if cand is None:
            cand = tr_cfg.get("train_bers", None)

        if isinstance(cand, (list, tuple)) and cand:
            out = []
            for b in cand:
                try:
                    out.append(int(b))
                except Exception:
                    continue
            if out:
                # preserve order but dedupe
                seen = set()
                uniq = []
                for b in out:
                    if b not in seen:
                        uniq.append(b)
                        seen.add(b)
                return uniq
        return None

    def get_train_data(self, balance_by_ber: Optional[bool] = None):
        """
        Get training data.

        Round-robin behavior:
        - If training.round_robin.enabled is True, ALWAYS returns MULTI-BER bundle
          (never single-file), regardless of balance_by_ber argument.
        - balance_by_ber then controls whether we equalize window counts per BER.

        Non-round-robin behavior:
        - If curriculum-per-epoch is enabled: preserve legacy single-file selection.
        - Otherwise: multi-BER is used; balance_by_ber controls balancing.

        Returns: dict with keys X, Y, ber, and optionally adj.
        """
        from .dataset_builder import DatasetBuilder
        import numpy as np

        builder = DatasetBuilder(self.config)

        tr_cfg = (self.config.get("training", {}) or {})
        rr_cfg = (tr_cfg.get("round_robin", {}) or {})
        rr_enabled = bool(rr_cfg.get("enabled", False))

        curriculum = self.config.get("train_curriculum", {}) or {}
        use_curriculum = bool(curriculum.get("enabled", False)) and bool(curriculum.get("per_epoch", False))

        # Default balancing:
        if balance_by_ber is None:
            balance_by_ber = bool(tr_cfg.get("balance_ber", (not use_curriculum)))

        # If NOT RR enabled, preserve legacy single-file behavior ONLY for per-epoch curriculum.
        if (not rr_enabled) and use_curriculum:
            ber_limit = int(curriculum.get("ber_limit", 100))
            noise_type = curriculum.get("noise_type", None) or tr_cfg.get("train_noise_type", None)

            train_noise = self.pick_noise_file(
                ber_limit=ber_limit,
                noise_type=noise_type,
                pick_tag="train",
            )
            train_clean = self.find_clean_counterpart(train_noise)
            out = builder.load_pair(train_noise, train_clean)

            try:
                b = self._extract_ber(os.path.basename(train_noise)) or -1
            except Exception:
                b = -1

            X = np.asarray(out.get("X"))
            out["ber"] = np.full((len(X),), int(b), dtype=np.int32)
            return out

        # -------------------------
        # Multi-BER build (RR enabled OR standard mode)
        # Uses the runtime TRAIN split.
        # -------------------------
        train_bers = self._infer_train_bers()
        train_noise_type = tr_cfg.get("train_noise_type", None)

        # NOTE: <=0 means ALL files in bucket (after split)
        raw_fpb = tr_cfg.get("train_files_per_ber", 1)
        try:
            files_per_ber = int(raw_fpb)
        except Exception:
            files_per_ber = 1

        windows_per_file = tr_cfg.get("train_windows_per_file", None)
        try:
            windows_per_file = int(windows_per_file) if windows_per_file is not None else None
        except Exception:
            windows_per_file = None

        windows_per_ber = tr_cfg.get("train_windows_per_ber", None)
        try:
            windows_per_ber = int(windows_per_ber) if windows_per_ber is not None else None
        except Exception:
            windows_per_ber = None

        max_train_windows = tr_cfg.get("max_train_windows", None)
        try:
            max_train_windows = int(max_train_windows) if max_train_windows is not None else None
        except Exception:
            max_train_windows = None

        # Determine BERs available
        grouped_all = self._group_noise_by_ber(noise_type=train_noise_type)
        if train_bers is None:
            bers = sorted(grouped_all.keys())
        else:
            bers = sorted([b for b in train_bers if int(b) in grouped_all])

        # Runtime split selection (train side) - read val_fraction/salt dynamically from current config
        vf_dyn = self._get_val_fraction_dynamic()
        salt_dyn = self._get_split_salt_dynamic()

        train_by_ber = self.select_training_files_per_ber(
            bers,
            noise_type=train_noise_type,
            seed=self.seed,
            val_fraction=vf_dyn,
            split_salt=salt_dyn,
        )

        # Remove empty buckets
        bers = [b for b in bers if b in train_by_ber and len(train_by_ber[b]) > 0]
        if not bers:
            raise FileNotFoundError(
                f"No BER buckets available for TRAINING after runtime split in {self.noise_dir} "
                f"(noise_type={train_noise_type})"
            )

        print(f"[DISCOVERY] training.train_files_per_ber={files_per_ber} (<=0 means ALL files per BER bucket)")

        chosen_pairs: List[Tuple[str, str, int]] = []
        for b in bers:
            paths = sorted(train_by_ber.get(b, []))
            pick_tag = f"train_multi_trainSplit_{b}"
            picks = self._stable_pick_k(paths, files_per_ber, self.seed, b, pick_tag)
            for noise_path in picks:
                clean_path = self.find_clean_counterpart(noise_path)
                chosen_pairs.append((noise_path, clean_path, int(b)))

        print("[DISCOVERY] TRAIN split selected files per BER:")
        by_b: Dict[int, List[str]] = {}
        for noise_path, _, b in chosen_pairs:
            by_b.setdefault(b, []).append(os.path.basename(noise_path))
        for b in sorted(by_b.keys()):
            print(f"  BER{b}: {len(by_b[b])} files")

        # Load per-BER pools
        per_ber_X: Dict[int, Any] = {}
        per_ber_Y: Dict[int, Any] = {}
        per_ber_adj: Dict[int, Any] = {}
        adj_present_for_all = True  # if any bucket lacks adj, we drop adj entirely

        for b in sorted(by_b.keys()):
            X_list, Y_list, A_list = [], [], []
            file_pairs = [(n, c, bb) for (n, c, bb) in chosen_pairs if bb == b]
            file_pairs.sort(key=lambda t: os.path.basename(t[0]))

            for noise_path, clean_path, bb in file_pairs:
                try:
                    d = builder.load_pair(noise_path, clean_path)
                    X = np.asarray(d.get("X"))
                    Y = np.asarray(d.get("Y"))
                    A = d.get("adj", None)

                    if len(X) == 0:
                        continue

                    if windows_per_file is not None and windows_per_file > 0 and len(X) > windows_per_file:
                        rng = self._rng_from_tokens(self.seed, "train_windows_per_file", bb, os.path.basename(noise_path))
                        idx = rng.choice(len(X), size=int(windows_per_file), replace=False)
                        X = X[idx]
                        Y = Y[idx]
                        if A is not None:
                            A = np.asarray(A)[idx]

                    X_list.append(X)
                    Y_list.append(Y)
                    if A is not None:
                        A_list.append(np.asarray(A))
                    else:
                        # if any file in bucket lacks adj, treat bucket as lacking adj
                        pass
                except Exception as e:
                    print(f"[WARN] Failed load_pair for {os.path.basename(noise_path)}: {e}")
                    continue

            if not X_list:
                print(f"[WARN] BER{b}: produced 0 windows after loading/sampling; skipping bucket.")
                continue

            Xb = np.concatenate(X_list, axis=0)
            Yb = np.concatenate(Y_list, axis=0)

            Ab_full = None
            if A_list:
                Ab_full = np.concatenate(A_list, axis=0)
                if len(Ab_full) != len(Xb):
                    print(f"[WARN] BER{b}: adj length mismatch (adj={len(Ab_full)} X={len(Xb)}); dropping adj entirely.")
                    Ab_full = None
                    adj_present_for_all = False
            else:
                adj_present_for_all = False

            if windows_per_ber is not None and windows_per_ber > 0 and len(Xb) > windows_per_ber:
                rng = self._rng_from_tokens(self.seed, "train_windows_per_ber", b)
                idx = rng.choice(len(Xb), size=int(windows_per_ber), replace=False)
                Xb = Xb[idx]
                Yb = Yb[idx]
                if Ab_full is not None:
                    Ab_full = Ab_full[idx]

            per_ber_X[b] = Xb
            per_ber_Y[b] = Yb
            if Ab_full is not None:
                per_ber_adj[b] = Ab_full

        bers_final = sorted(per_ber_X.keys())
        if not bers_final:
            raise ValueError("No training windows produced in multi-BER mode (all loads empty/failed).")

        # Build output (balanced or unbalanced)
        X_out, Y_out, ber_out = [], [], []
        adj_out: List[np.ndarray] = []

        if balance_by_ber and len(bers_final) > 1:
            avail = {b: int(len(per_ber_X[b])) for b in bers_final}
            min_avail = min(avail.values())

            if max_train_windows is None:
                per_take_by = {b: min_avail for b in bers_final}
            else:
                nb = len(bers_final)
                base = int(max_train_windows) // nb if max_train_windows > 0 else 0
                rem = int(max_train_windows) - base * nb if max_train_windows and max_train_windows > 0 else 0
                per_take_by = {}
                for i, b in enumerate(sorted(bers_final)):
                    take = base + (1 if i < rem else 0)
                    take = max(1, int(take)) if max_train_windows and max_train_windows > 0 else 0
                    per_take_by[b] = min(take, avail[b])
                cap = min(min_avail, max(per_take_by.values()))
                for b in bers_final:
                    per_take_by[b] = min(per_take_by[b], cap)

            for b in sorted(bers_final):
                Xb, Yb = per_ber_X[b], per_ber_Y[b]
                Ab = per_ber_adj.get(b, None) if adj_present_for_all else None
                take = int(per_take_by.get(b, 0))
                if take <= 0:
                    continue

                if take >= len(Xb):
                    sel = None
                else:
                    rng = self._rng_from_tokens(self.seed, "final_balance", b)
                    sel = rng.choice(len(Xb), size=take, replace=False)

                Xs = Xb if sel is None else Xb[sel]
                Ys = Yb if sel is None else Yb[sel]
                X_out.append(Xs)
                Y_out.append(Ys)
                ber_out.append(np.full((len(Xs),), int(b), dtype=np.int32))

                if Ab is not None:
                    As = Ab if sel is None else Ab[sel]
                    adj_out.append(As)

        else:
            # Unbalanced multi-BER:
            for b in sorted(bers_final):
                Xb, Yb = per_ber_X[b], per_ber_Y[b]
                Ab = per_ber_adj.get(b, None) if adj_present_for_all else None
                X_out.append(Xb)
                Y_out.append(Yb)
                ber_out.append(np.full((len(Xb),), int(b), dtype=np.int32))
                if Ab is not None:
                    adj_out.append(Ab)

        X_all = np.concatenate(X_out, axis=0)
        Y_all = np.concatenate(Y_out, axis=0)
        ber_all = np.concatenate(ber_out, axis=0)

        A_all = None
        if adj_present_for_all and adj_out:
            A_all = np.concatenate(adj_out, axis=0)
            if len(A_all) != len(X_all):
                print("[WARN] adj length mismatch after concat; dropping adj to avoid misalignment.")
                A_all = None

        # Deterministic shuffle
        rng = self._rng_from_tokens(self.seed, "final_shuffle")
        perm = rng.permutation(len(X_all))
        X_all = X_all[perm]
        Y_all = Y_all[perm]
        ber_all = ber_all[perm]
        if A_all is not None:
            A_all = A_all[perm]

        # Apply max_train_windows (deterministic slice)
        if max_train_windows is not None and max_train_windows > 0 and len(X_all) > max_train_windows:
            X_all = X_all[:max_train_windows]
            Y_all = Y_all[:max_train_windows]
            ber_all = ber_all[:max_train_windows]
            if A_all is not None:
                A_all = A_all[:max_train_windows]

        uniq, cnt = np.unique(ber_all, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(uniq.tolist(), cnt.tolist())}
        print(f"[TRAIN] Multi-BER window distribution: {dist} (total={len(ber_all)}) balance_by_ber={bool(balance_by_ber)}")

        out = {"X": X_all, "Y": Y_all, "ber": ber_all}
        if A_all is not None:
            out["adj"] = A_all
        return out
