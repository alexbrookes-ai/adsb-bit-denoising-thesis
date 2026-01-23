#!/usr/bin/env python3
"""
experiments/trainers/round_robin_trainer.py
----------------------------------------------------------------------

Round-robin trainer for multi-BER training, designed to match your intended
runtime behavior:

What this trainer guarantees
----------------------------
1) Runtime trajectory-level train/val split
   - Splits *noisy trajectory files* into train/val at runtime
   - Stratified by BER
   - Deterministic given config seed (+ optional split_salt)
   - Uses FileDiscovery's split APIs if available:
       - select_training_files_per_ber(...)
       - select_validation_files_per_ber(...)
     otherwise falls back to internal split logic.

2) Consecutive exposure per trajectory, then rotation
   - For each BER "turn", trains `batches_per_turn` consecutive batches from a
     single trajectory stream (a consecutive window block).
   - Then rotates to the next BER (round robin).
   - Within a BER, rotates to a new trajectory when:
       - the trajectory windows are exhausted, OR
       - force_rotate_steps (batches) is hit (optional).

3) Memory safety
   - Loads only ONE trajectory at a time per BER (lazy).
   - Caps windows per loaded trajectory to prevent huge resident arrays.

4) AoO / superwindow pack-once guard
   - If DatasetBuilder returns base windows but the model expects packed windows,
     we pack.
   - If DatasetBuilder already returns the model-expected T, we do NOT pack.

5) Optional adjacency support
   - If the model expects adjacency (or config indicates GNN), we build adjacency
     per loaded trajectory block (and for validation).

6) Early stopping + checkpointing
   - Always writes best weights to: <out_dir>/ckpt/best.weights.h5
   - EarlyStopping enabled only if validation exists AND early_stop.enabled=True

DROP-IN (updated 2026-01-21)
"""

from __future__ import annotations

import os
import math
import time
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Iterator

import numpy as np
import tensorflow as tf

from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder


# --------------------------
# Small helpers
# --------------------------

def _safe_str(x: Any) -> str:
    try:
        return str(x)
    except Exception:
        return "<?>"


def _get(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _infer_int(config: dict, paths: List[Tuple[str, ...]], default: int) -> int:
    for p in paths:
        try:
            v = _get(config, *p, default=None)
            if v is None:
                continue
            return int(v)
        except Exception:
            continue
    return int(default)


def _infer_float(config: dict, paths: List[Tuple[str, ...]], default: float) -> float:
    for p in paths:
        try:
            v = _get(config, *p, default=None)
            if v is None:
                continue
            return float(v)
        except Exception:
            continue
    return float(default)


def _infer_base_T(config: dict) -> int:
    return _infer_int(
        config,
        paths=[
            ("data", "receptive_field"),
            ("data", "window_len"),
            ("receptive_field",),
            ("training", "receptive_field"),
        ],
        default=33,
    )


def _infer_superwindow_params(config: dict) -> Tuple[int, int]:
    ao_k = _infer_int(
        config,
        paths=[
            ("attention", "ao_k"),
            ("superwindow", "ao_k"),
            ("superwindow", "k"),
            ("data", "superwindow_k"),
            ("model", "superwindow", "k"),
        ],
        default=1,
    )
    ao_stride = _infer_int(
        config,
        paths=[
            ("attention", "ao_stride"),
            ("superwindow", "ao_stride"),
            ("superwindow", "stride"),
            ("data", "superwindow_stride"),
            ("model", "superwindow", "stride"),
        ],
        default=-1,
    )
    return int(ao_k), int(ao_stride)


def _model_input_names(vae) -> List[str]:
    names: List[str] = []
    try:
        inputs = getattr(vae, "inputs", None)
        if isinstance(inputs, (list, tuple)):
            for inp in inputs:
                try:
                    nm = _safe_str(getattr(inp, "name", ""))
                    base = nm.split(":")[0]
                    if base:
                        names.append(base)
                except Exception:
                    continue
        else:
            enc = getattr(vae, "encoder", None)
            enc_inputs = getattr(enc, "inputs", None) if enc is not None else None
            if isinstance(enc_inputs, (list, tuple)):
                for inp in enc_inputs:
                    try:
                        nm = _safe_str(getattr(inp, "name", ""))
                        base = nm.split(":")[0]
                        if base:
                            names.append(base)
                    except Exception:
                        continue
    except Exception:
        pass

    out: List[str] = []
    for n in names:
        if n not in out:
            out.append(n)
    return out


def _resolve_input_keys(vae) -> Tuple[str, Optional[str]]:
    """
    Determine the model's expected input dict keys.
    Defaults to ("x_in", "adj_in") if ambiguous.
    """
    names = _model_input_names(vae)
    x_key = None
    adj_key = None

    # Prefer explicit x_in
    for n in names:
        b = n.split(":")[0]
        if b == "x_in" or b.endswith("x_in") or "x_in" in b:
            x_key = b
            break
    if x_key is None and names:
        x_key = names[0].split(":")[0]
    if x_key is None:
        x_key = "x_in"

    # Prefer explicit adj_in
    for n in names:
        b = n.split(":")[0]
        if b == "adj_in" or b.endswith("adj_in") or ("adj" in b and b != x_key):
            adj_key = b
            break

    return x_key, adj_key


def _model_expects_adjacency(vae) -> bool:
    try:
        names = _model_input_names(vae)
        return any(("adj" in n) for n in names)
    except Exception:
        return False


def _requires_adjacency_from_config(config: dict) -> bool:
    try:
        mt = _safe_str(config.get("model_type", "")).lower()
        if "gnn" in mt:
            return True
    except Exception:
        pass
    try:
        enc = _get(config, "model", "encoder", "type", default=None)
        if isinstance(enc, str) and enc.strip().lower() == "gnn":
            return True
    except Exception:
        pass
    for k in ("encoder", "encoder_type", "encoder.type"):
        try:
            v = config.get(k, None)
            if isinstance(v, str) and v.strip().lower() == "gnn":
                return True
        except Exception:
            pass
    return False


def _get_model_expected_T(vae) -> Optional[int]:
    """
    Best-effort infer model expected time dimension from inputs.
    """
    try:
        inputs = getattr(vae, "inputs", None)
        if isinstance(inputs, (list, tuple)) and inputs:
            for inp in inputs:
                try:
                    nm = _safe_str(getattr(inp, "name", ""))
                    base = nm.split(":")[0]
                    if base.endswith("x_in") or base == "x_in":
                        t = inp.shape[1]
                        return int(t) if t is not None else None
                except Exception:
                    continue
            try:
                t = inputs[0].shape[1]
                return int(t) if t is not None else None
            except Exception:
                pass
    except Exception:
        pass

    try:
        enc = getattr(vae, "encoder", None)
        shp = getattr(enc, "input_shape", None) if enc is not None else None
        if shp is None:
            return None
        if isinstance(shp, (list, tuple)) and shp and isinstance(shp[0], (list, tuple)):
            return int(shp[0][1])
        if isinstance(shp, (list, tuple)) and len(shp) >= 2:
            return int(shp[1])
    except Exception:
        pass

    return None


def _unpack_packer_result(res: Any) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(res, tuple):
        if len(res) == 2:
            a, b = res
            # Some packers return ((X, Y), meta)
            if isinstance(a, (tuple, list)) and len(a) == 2 and not isinstance(b, np.ndarray):
                return np.asarray(a[0]), np.asarray(a[1])
            return np.asarray(a), np.asarray(b)
        if len(res) >= 3:
            return np.asarray(res[0]), np.asarray(res[1])
    raise ValueError(f"[RR][ERROR] Unexpected SuperwindowPacker.pack() return type: {type(res)}")


def _stable_rng_seed(*tokens: Any) -> int:
    """
    Stable 32-bit seed from tokens.
    """
    s = "|".join(str(t) for t in tokens)
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") & 0xFFFFFFFF


# --------------------------
# Core RR trainer
# --------------------------

@dataclass
class _FileCursor:
    """Tracks where we are within a trajectory's window array."""
    noise_path: str
    X: np.ndarray
    Y: np.ndarray
    A: Optional[np.ndarray]
    pos: int = 0
    batches_used: int = 0


class RoundRobinTrainer:
    """
    Round-robin training across BER buckets with consecutive exposure per trajectory.

    Semantics:
      - Split trajectory files into train/val at runtime (file-level, deterministic).
      - Each "turn": choose next BER in ber_order.
      - Train batches_per_turn consecutive batches from current trajectory of that BER.
      - Rotate to next trajectory file within that BER when exhausted or force_rotate_batches hit.
      - Validation dataset is built from held-out trajectories (val_files) so val_loss exists.
      - Early stopping monitors val_loss (or configured monitor) if validation exists.
    """

    def __init__(self, vae, config: dict, file_discovery, out_dir: str):
        self.vae = vae
        self.config = config or {}
        self.file_discovery = file_discovery
        self.out_dir = out_dir

        tr_cfg = self.config.get("training", {}) or {}
        rr_cfg = (tr_cfg.get("round_robin", {}) or {})

        # Core training knobs
        self.epochs = int(tr_cfg.get("epochs", 10))
        self.batch_size = int(tr_cfg.get("batch_size", 32))
        self.max_train_windows = int(tr_cfg.get("max_train_windows", 256))

        # Round-robin knobs
        self.batches_per_turn = int(rr_cfg.get("batches_per_turn", 8))
        self.steps_per_epoch = rr_cfg.get("steps_per_epoch", None)
        self.force_rotate_batches = rr_cfg.get("force_rotate_steps", None)  # interpret as batches
        self.shuffle_within_pair = bool(rr_cfg.get("shuffle_within_pair", False))
        self.ber_order_override = rr_cfg.get("ber_order", None)

        # Noise type filter (optional; helps if directory mixes types)
        self.train_noise_type = tr_cfg.get("train_noise_type", None)

        # Split knobs (prefer FileDiscovery config conventions)
        self.base_seed = int(self.config.get("seed", 1337))
        self.val_fraction = _infer_float(
            self.config,
            paths=[
                ("validation", "fraction"),
                ("validation", "val_fraction"),
                ("evaluation", "val_fraction"),
            ],
            default=0.2,
        )
        self.val_fraction = float(min(max(self.val_fraction, 0.0), 0.9))
        self.min_val_files_per_ber = int(_get(self.config, "validation", "min_val_files_per_ber", default=1) or 1)
        self.split_salt = str(_get(self.config, "validation", "split_salt", default="") or "")

        # Training BERs (accept multiple schema variants)
        self.train_bers = self._infer_train_bers(tr_cfg)

        # Superwindow diagnostics + pack guard
        self.model_type = _safe_str(self.config.get("model_type", ""))
        self.base_T = int(_infer_base_T(self.config))
        self.cfg_ao_k, self.cfg_ao_stride = _infer_superwindow_params(self.config)
        if self.cfg_ao_stride <= 0:
            self.cfg_ao_stride = int(self.base_T)
        self.cfg_expected_T = int(self.base_T * self.cfg_ao_k) if int(self.cfg_ao_k) > 1 else int(self.base_T)
        self.model_expected_T = _get_model_expected_T(self.vae)

        # Builders
        self.builder = DatasetBuilder(self.config)
        self.packer = SuperwindowPacker(self.config)
        self.adj_builder = AdjacencyBuilder(self.config)

        # adjacency requirement
        self.adj_required = bool(_model_expects_adjacency(self.vae)) or bool(_requires_adjacency_from_config(self.config))

        # Input key mapping
        self.x_key, self.adj_key = _resolve_input_keys(self.vae)
        if self.adj_required and not self.adj_key:
            # fall back to canonical
            self.adj_key = "adj_in"

        # checkpoint paths
        self.ckpt_dir = os.path.join(self.out_dir, "ckpt")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.best_weights_path = os.path.join(self.ckpt_dir, "best.weights.h5")

        # derive steps_per_epoch default: 1 full pass through ber_order per epoch
        if self.steps_per_epoch is None:
            self.steps_per_epoch = int(self.batches_per_turn) * max(1, len(self.train_bers))

    # --------------------------
    # Config inference
    # --------------------------

    @staticmethod
    def _infer_train_bers(tr_cfg: dict) -> List[int]:
        candidates = []
        for k in ("ber_levels", "train_bers", "bers", "ber"):
            v = tr_cfg.get(k, None)
            if isinstance(v, (list, tuple)) and v:
                candidates = [int(x) for x in v]
                break
        if not candidates:
            candidates = [10, 20, 30, 40]
        # de-dupe preserve order
        out: List[int] = []
        for b in candidates:
            bb = int(b)
            if bb not in out:
                out.append(bb)
        return out

    # --------------------------
    # Discovery / pairing
    # --------------------------

    def _find_clean_counterpart(self, noise_path: str) -> str:
        fd = self.file_discovery
        for meth in ("find_clean_counterpart", "get_clean_counterpart", "match_clean_file", "find_clean"):
            if hasattr(fd, meth):
                try:
                    return getattr(fd, meth)(noise_path)
                except Exception:
                    pass
        return noise_path

    def _extract_ber(self, noise_path: str) -> Optional[int]:
        fd = self.file_discovery
        for meth in ("extract_ber", "_extract_ber", "get_ber_from_name"):
            if hasattr(fd, meth):
                try:
                    b = getattr(fd, meth)(noise_path)
                    if b is None:
                        return None
                    return int(b)
                except Exception:
                    pass

        s = os.path.basename(noise_path).lower()
        i = s.find("ber")
        if i < 0:
            return None
        j = i + 3
        digs = []
        while j < len(s) and s[j].isdigit():
            digs.append(s[j])
            j += 1
        if not digs:
            return None
        try:
            return int("".join(digs))
        except Exception:
            return None

    def _list_all_noise_files(self) -> List[str]:
        fd = self.file_discovery
        for meth in ("get_all_noise_files", "all_noise_files", "list_noise_files", "discover_noise_files"):
            if hasattr(fd, meth):
                try:
                    files = list(getattr(fd, meth)() or [])
                    return files
                except Exception:
                    pass
        raise RuntimeError("[RR][ERROR] Could not list noise files from FileDiscovery (no supported method found).")

    def _filter_by_noise_type(self, files: List[str], noise_type: Optional[str]) -> List[str]:
        if not noise_type:
            return files
        nt = str(noise_type).lower().strip()
        if not nt:
            return files
        keep: List[str] = []
        token = f"_{nt}_"
        for p in files:
            if token in os.path.basename(p).lower():
                keep.append(p)
        return keep if keep else files

    def _group_files_by_ber(self, files: List[str]) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for p in files:
            b = self._extract_ber(p)
            if b is None:
                continue
            if b not in self.train_bers:
                continue
            out.setdefault(int(b), []).append(p)
        for b in list(out.keys()):
            out[b] = sorted(out[b])
        return out

    def _split_train_val_files_fallback(
        self,
        files_by_ber: Dict[int, List[str]],
        *,
        seed: int,
        val_fraction: float,
        split_salt: str,
    ) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
        """
        Fallback deterministic split if FileDiscovery doesn't expose split APIs.
        Stratified by BER.
        """
        train: Dict[int, List[str]] = {}
        val: Dict[int, List[str]] = {}

        for ber in sorted(files_by_ber.keys()):
            files = list(files_by_ber[ber])
            if not files:
                continue

            # stable RNG per BER (salt changes permutation deterministically)
            rs = np.random.RandomState(_stable_rng_seed(seed, split_salt, "split", ber))
            rs.shuffle(files)

            if len(files) < 2 or val_fraction <= 0.0:
                train[ber] = files
                val[ber] = []
                if len(files) < 2:
                    print(f"[RR][WARN] BER={ber}: only {len(files)} file(s); cannot isolate validation for this BER.")
                continue

            n_val = int(round(len(files) * float(val_fraction)))
            n_val = max(self.min_val_files_per_ber, n_val)
            n_val = min(n_val, len(files) - 1)  # leave at least one train file

            val[ber] = files[:n_val]
            train[ber] = files[n_val:]

        return train, val

    def _select_train_val_files(
        self,
    ) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
        """
        Prefer FileDiscovery's deterministic split APIs if present.
        Otherwise do internal stratified split.
        """
        fd = self.file_discovery

        # Prefer FileDiscovery's split API if available (your updated file_discovery.py does this)
        if hasattr(fd, "select_training_files_per_ber") and hasattr(fd, "select_validation_files_per_ber"):
            try:
                train_by_ber = fd.select_training_files_per_ber(
                    self.train_bers,
                    noise_type=self.train_noise_type,
                    seed=self.base_seed,
                    val_fraction=self.val_fraction,
                    split_salt=self.split_salt,
                )
                val_by_ber = fd.select_validation_files_per_ber(
                    self.train_bers,
                    noise_type=self.train_noise_type,
                    seed=self.base_seed,
                    val_fraction=self.val_fraction,
                    split_salt=self.split_salt,
                )
                # normalize lists + sort
                trn: Dict[int, List[str]] = {}
                val: Dict[int, List[str]] = {}
                for b in self.train_bers:
                    bb = int(b)
                    trn[bb] = sorted(list(train_by_ber.get(bb, []) or []))
                    val[bb] = sorted(list(val_by_ber.get(bb, []) or []))
                return trn, val
            except Exception as e:
                print(f"[RR][WARN] FileDiscovery split APIs failed; falling back to internal split. err={e}")

        # Fallback: list + group + split
        all_files = self._list_all_noise_files()
        all_files = self._filter_by_noise_type(all_files, self.train_noise_type)
        files_by_ber = self._group_files_by_ber(all_files)
        return self._split_train_val_files_fallback(
            files_by_ber,
            seed=self.base_seed,
            val_fraction=self.val_fraction,
            split_salt=self.split_salt,
        )

    # --------------------------
    # Data loading + pack guard + adjacency
    # --------------------------

    def _pack_once_guard(self, X: np.ndarray, Y: np.ndarray, src: str) -> Tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim < 2:
            raise ValueError(f"[RR][ERROR] X has invalid rank: X.shape={X.shape} src={src}")

        cur_T = int(X.shape[1])

        # If we can infer model expected T, pack only if needed.
        if self.model_expected_T is not None:
            want_T = int(self.model_expected_T)
            if cur_T == want_T:
                return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

            res = self.packer.pack(X, Y, model_type=self.model_type)
            X_sw, Y_sw = _unpack_packer_result(res)
            out_T = int(X_sw.shape[1]) if X_sw.ndim >= 2 else -1

            if out_T != want_T:
                raise ValueError(
                    "[RR][ERROR] Superwindow pack guard failed to match model expected T.\n"
                    f"  src={src}\n"
                    f"  model_expected_T={want_T}\n"
                    f"  before_pack_T={cur_T} after_pack_T={out_T}\n"
                    f"  X_before_shape={tuple(X.shape)} X_after_shape={tuple(X_sw.shape)}\n"
                    f"  base_T={self.base_T} cfg_ao_k={self.cfg_ao_k} cfg_ao_stride={self.cfg_ao_stride} cfg_expected_T={self.cfg_expected_T}\n"
                )
            return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

        # Fallback if model_expected_T unknown:
        # If it already matches configured expectation (especially for ao_k>1), do nothing.
        if cur_T == int(self.cfg_expected_T) and int(self.cfg_ao_k) > 1:
            return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

        # Otherwise, pack.
        res = self.packer.pack(X, Y, model_type=self.model_type)
        X_sw, Y_sw = _unpack_packer_result(res)
        out_T = int(X_sw.shape[1]) if X_sw.ndim >= 2 else -1

        if int(self.cfg_ao_k) > 1 and out_T != int(self.cfg_expected_T):
            raise ValueError(
                "[RR][ERROR] Superwindow pack produced unexpected T (fallback).\n"
                f"  src={src}\n"
                f"  before_pack_T={cur_T} after_pack_T={out_T}\n"
                f"  base_T={self.base_T} cfg_expected_T={self.cfg_expected_T}\n"
                f"  X_before_shape={tuple(X.shape)} X_after_shape={tuple(X_sw.shape)}"
            )

        return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

    def _load_windows_for_file(self, noise_path: str, *, cap_windows: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
        clean_path = self._find_clean_counterpart(noise_path)

        data = self.builder.load_pair(noise_path, clean_path)
        if not isinstance(data, dict) or "X" not in data or "Y" not in data:
            raise ValueError(f"[RR][ERROR] DatasetBuilder.load_pair must return dict with keys X,Y. got={type(data)}")

        X, Y = data["X"], data["Y"]
        X, Y = self._pack_once_guard(X, Y, src=os.path.basename(noise_path))

        # cap windows to control memory + ensure consecutive exposure (no shuffle)
        if cap_windows is not None and len(X) > cap_windows:
            # choose a random start, take a consecutive block (deterministic per file)
            rs = np.random.RandomState(_stable_rng_seed(self.base_seed, "cap", os.path.basename(noise_path)))
            start = int(rs.randint(0, max(1, len(X) - cap_windows)))
            X = X[start:start + cap_windows]
            Y = Y[start:start + cap_windows]

        # optional shuffle within pair (NOT recommended for "consecutive")
        if self.shuffle_within_pair and len(X) > 1:
            rs = np.random.RandomState(_stable_rng_seed(self.base_seed, "shuffle_pair", os.path.basename(noise_path)))
            idx = np.arange(len(X))
            rs.shuffle(idx)
            X = X[idx]
            Y = Y[idx]

        return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

    def _build_adjacency(self, X: np.ndarray) -> np.ndarray:
        # AdjacencyBuilder API varies; handle both common signatures.
        try:
            try:
                A = self.adj_builder.build(X, self.model_type)
            except TypeError:
                A = self.adj_builder.build(X, model_type=self.model_type)
        except Exception as e:
            raise RuntimeError(
                "[RR][ERROR] Failed to build adjacency.\n"
                f"  X_shape={tuple(X.shape)} model_type={self.model_type}\n"
                f"  err={e}"
            ) from e
        return np.asarray(A, dtype=np.float32)

    # --------------------------
    # Validation dataset build
    # --------------------------

    def _build_val_dataset(self, val_files_by_ber: Dict[int, List[str]]) -> Tuple[Optional[tf.data.Dataset], int]:
        Xs: List[np.ndarray] = []
        Ys: List[np.ndarray] = []

        # keep validation small but representative
        max_val_windows_total = int(_get(self.config, "validation", "max_val_windows_total", default=2048) or 2048)
        per_ber = max(64, max_val_windows_total // max(1, len(self.train_bers)))

        used_files = 0
        for ber in self.train_bers:
            files = val_files_by_ber.get(int(ber), []) or []
            if not files:
                continue

            # use up to 1-2 val files per BER (cheap + stable)
            for noise_path in files[:2]:
                Xv, Yv = self._load_windows_for_file(noise_path, cap_windows=per_ber)
                if len(Xv) == 0:
                    continue
                Xs.append(Xv)
                Ys.append(Yv)
                used_files += 1

        if not Xs:
            print("[RR][WARN] No validation windows built (no val files available). "
                  "Early stopping on val_loss will be disabled automatically.")
            return None, 0

        X_all = np.concatenate(Xs, axis=0)
        Y_all = np.concatenate(Ys, axis=0)

        A_all = None
        if self.adj_required:
            t0 = time.time()
            A_all = self._build_adjacency(X_all)
            print(f"[RR] Built VAL adjacency A shape={A_all.shape} in {time.time()-t0:.2f}s")

        # sanity check time dimension
        if self.model_expected_T is not None:
            data_T = int(X_all.shape[1]) if X_all.ndim >= 2 else -1
            if int(self.model_expected_T) != int(data_T):
                raise ValueError(f"[RR][ERROR] Model expects T={self.model_expected_T} but VAL data has T={data_T}.")

        # build tf.data
        if A_all is not None:
            x_pack = {self.x_key: X_all, self.adj_key: A_all}  # type: ignore[arg-type]
        else:
            x_pack = {self.x_key: X_all}

        ds = tf.data.Dataset.from_tensor_slices((x_pack, Y_all))
        ds = ds.batch(self.batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

        val_steps = int(math.ceil(len(X_all) / max(1, self.batch_size)))
        print(f"[RR] Validation: files_used={used_files} windows={len(X_all)} val_steps={val_steps}")
        return ds, val_steps

    # --------------------------
    # Callbacks (EarlyStopping + Checkpoint)
    # --------------------------

    def _make_callbacks(self, *, has_validation: bool) -> List[tf.keras.callbacks.Callback]:
        cbs: List[tf.keras.callbacks.Callback] = []

        es_cfg = self.config.get("early_stop", {}) or {}
        enabled = bool(es_cfg.get("enabled", False)) and bool(has_validation)

        monitor = str(es_cfg.get("monitor", "val_loss"))
        patience = int(es_cfg.get("patience", 5))
        min_delta = float(es_cfg.get("min_delta", 0.0))
        restore_best = bool(es_cfg.get("restore_best_weights", True))

        # Always checkpoint best
        cbs.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=self.best_weights_path,
                monitor=monitor if has_validation else "loss",
                save_best_only=True,
                save_weights_only=True,
                mode="min",
                verbose=1,
            )
        )

        if enabled:
            cbs.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor=monitor,
                    patience=patience,
                    min_delta=min_delta,
                    restore_best_weights=restore_best,
                    mode="min",
                    verbose=1,
                )
            )
            print(f"[RR] EarlyStopping ENABLED: monitor={monitor} patience={patience} min_delta={min_delta} "
                  f"restore_best={restore_best}")
        else:
            if bool(es_cfg.get("enabled", False)) and not has_validation:
                print("[RR][WARN] early_stop.enabled=True but no validation data exists -> EarlyStopping disabled.")
            else:
                print("[RR] EarlyStopping disabled.")

        return cbs

    # --------------------------
    # Training generator (consecutive batches + rotation)
    # --------------------------

    @staticmethod
    def _make_file_lists(train_files_by_ber: Dict[int, List[str]], train_bers: List[int]) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for ber in train_bers:
            out[int(ber)] = list(train_files_by_ber.get(int(ber), []) or [])
        return out

    def train(self):
        # 1) select train/val files (prefer FileDiscovery APIs)
        train_files_by_ber, val_files_by_ber = self._select_train_val_files()

        print("[RR] File split summary (trajectory-level):")
        for ber in self.train_bers:
            tr = train_files_by_ber.get(int(ber), []) or []
            va = val_files_by_ber.get(int(ber), []) or []
            print(f"  BER{int(ber):>2}: train_files={len(tr):>3} val_files={len(va):>3}")

        # 2) build validation dataset once (held-out trajectories)
        val_ds, val_steps = self._build_val_dataset(val_files_by_ber)
        has_val = (val_ds is not None and val_steps > 0)

        # 3) decide BER order
        if isinstance(self.ber_order_override, (list, tuple)) and self.ber_order_override:
            ber_order = [int(b) for b in self.ber_order_override if int(b) in self.train_bers]
        else:
            ber_order = list(self.train_bers)

        # filter out BERs with no train files
        ber_order = [b for b in ber_order if len(train_files_by_ber.get(int(b), []) or []) > 0]
        if not ber_order:
            raise RuntimeError("[RR][ERROR] No training files available for any requested BERs.")

        # 4) steps_per_epoch semantics:
        rr_cfg = ((self.config.get("training", {}) or {}).get("round_robin", {}) or {})
        user_set_steps = ("steps_per_epoch" in rr_cfg and rr_cfg.get("steps_per_epoch") is not None)
        if not user_set_steps:
            self.steps_per_epoch = int(self.batches_per_turn) * max(1, len(ber_order))

        # 5) file lists + per-BER deterministic permutation iterators
        file_lists = self._make_file_lists(train_files_by_ber, ber_order)
        perm: Dict[int, List[str]] = {int(b): [] for b in ber_order}
        perm_i: Dict[int, int] = {int(b): 0 for b in ber_order}
        perm_round: Dict[int, int] = {int(b): 0 for b in ber_order}

        def _next_noise_path_for_ber(ber: int) -> str:
            files = list(file_lists[int(ber)] or [])
            if not files:
                raise RuntimeError(f"[RR][ERROR] No train files for BER={ber}")

            # ensure permutation exists
            if not perm[int(ber)] or perm_i[int(ber)] >= len(perm[int(ber)]):
                r = perm_round[int(ber)]
                rs = np.random.RandomState(_stable_rng_seed(self.base_seed, self.split_salt, "perm", ber, r))
                tmp = list(files)
                rs.shuffle(tmp)
                perm[int(ber)] = tmp
                perm_i[int(ber)] = 0
                perm_round[int(ber)] = r + 1

            p = perm[int(ber)][perm_i[int(ber)]]
            perm_i[int(ber)] += 1
            return p

        # 6) current loaded trajectory per BER
        cur: Dict[int, Optional[_FileCursor]] = {int(b): None for b in ber_order}

        def _load_next_for_ber(ber: int) -> _FileCursor:
            noise_path = _next_noise_path_for_ber(int(ber))

            # cap windows per trajectory so we don’t explode memory,
            # but still get consecutive exposure.
            cap = max(64, int(self.max_train_windows) // max(1, len(ber_order)))
            X, Y = self._load_windows_for_file(noise_path, cap_windows=cap)
            A = self._build_adjacency(X) if self.adj_required else None
            return _FileCursor(noise_path=noise_path, X=X, Y=Y, A=A, pos=0, batches_used=0)

        def _next_batch(fc: _FileCursor) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
            start = fc.pos
            end = min(len(fc.X), start + self.batch_size)
            if start >= len(fc.X):
                raise StopIteration

            xb = fc.X[start:end]
            yb = fc.Y[start:end]
            fc.pos = end
            fc.batches_used += 1

            if fc.A is not None:
                ab = fc.A[start:end]
                return {self.x_key: xb, self.adj_key: ab}, yb  # type: ignore[misc]
            return {self.x_key: xb}, yb

        def rr_generator() -> Iterator[Tuple[Dict[str, np.ndarray], np.ndarray]]:
            """
            Infinite generator:
              - for each turn: pick next BER
              - train batches_per_turn consecutive batches from current trajectory
              - rotate trajectory when exhausted or force_rotate_batches hit
            """
            turn = 0
            while True:
                ber = int(ber_order[turn % len(ber_order)])
                turn += 1

                if cur[ber] is None:
                    cur[ber] = _load_next_for_ber(ber)

                for _ in range(int(self.batches_per_turn)):
                    fc = cur[ber]
                    assert fc is not None

                    # rotate if forced
                    if self.force_rotate_batches is not None and fc.batches_used >= int(self.force_rotate_batches):
                        cur[ber] = _load_next_for_ber(ber)
                        fc = cur[ber]
                        assert fc is not None

                    try:
                        yield _next_batch(fc)
                    except StopIteration:
                        # exhausted -> load next trajectory and try again
                        cur[ber] = _load_next_for_ber(ber)
                        fc = cur[ber]
                        assert fc is not None
                        yield _next_batch(fc)

        # 7) output_signature (batch dimension None)
        # probe one trajectory to pin shapes
        probe_ber = int(ber_order[0])
        probe = _load_next_for_ber(probe_ber)
        x_shape = tuple(probe.X.shape[1:])  # (T, V)
        y_shape = tuple(probe.Y.shape[1:])  # (V,) or similar
        a_shape = tuple(probe.A.shape[1:]) if probe.A is not None else None

        out_sig_x: Dict[str, tf.TensorSpec] = {
            self.x_key: tf.TensorSpec(shape=(None,) + x_shape, dtype=tf.float32)
        }
        if self.adj_required:
            if a_shape is None:
                raise RuntimeError("[RR][ERROR] Model requires adjacency but adjacency probe is None.")
            out_sig_x[self.adj_key] = tf.TensorSpec(shape=(None,) + a_shape, dtype=tf.float32)  # type: ignore[index]

        out_sig = (out_sig_x, tf.TensorSpec(shape=(None,) + y_shape, dtype=tf.float32))

        rr_ds = tf.data.Dataset.from_generator(rr_generator, output_signature=out_sig)
        rr_ds = rr_ds.prefetch(tf.data.AUTOTUNE)

        # 8) callbacks
        callbacks = self._make_callbacks(has_validation=has_val)

        print("[RR] Training plan:")
        print(f"     ber_order={ber_order}")
        print(f"     batches_per_turn={self.batches_per_turn} steps_per_epoch={self.steps_per_epoch} batch_size={self.batch_size}")
        print(f"     epochs(max)={self.epochs} (upper bound; early stop may stop earlier if val exists)")
        print(f"     force_rotate_batches={self.force_rotate_batches}")
        print(f"     shuffle_within_pair={self.shuffle_within_pair}")
        print(f"     adj_required={self.adj_required} model_inputs={_model_input_names(self.vae)}")
        print(f"     input_keys: x_key='{self.x_key}' adj_key='{self.adj_key}'")
        print(f"     best_weights_path={self.best_weights_path}")
        print(f"     x_shape={x_shape} y_shape={y_shape} a_shape={a_shape}")

        # 9) fit
        self.vae.fit(
            rr_ds,
            epochs=int(self.epochs),
            steps_per_epoch=int(self.steps_per_epoch),
            validation_data=val_ds if has_val else None,
            validation_steps=int(val_steps) if has_val else None,
            callbacks=callbacks,
            verbose=1,
        )
