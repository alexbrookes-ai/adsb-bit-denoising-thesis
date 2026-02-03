#!/usr/bin/env python3
"""
experiments/trainers/hard_mining_trainer.py
----------------------------------------------------------------------

Hard-mining trainer for multi-BER training.

PATCH (2026-02-02b):
- Enforce adjacency caching per loaded trajectory (no rebuilds inside training turns).
- Skip non-finite predictions before scoring (prevents HM poisoning).
- Skip non-finite train_on_batch losses (prevents train_loss inf/nan).
- Lightweight debug: non-finite fraction + max|pred| for candidate scoring.
"""

from __future__ import annotations

import os
import math
import time
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import tensorflow as tf

from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder

from experiments.data.hard_window_mining import (
    mine_hard_examples,
    parse_hard_mining_config,
    sample_candidate_indices,
)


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

def _stable_rng_seed(*tokens: Any) -> int:
    s = "|".join(str(t) for t in tokens)
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:4], "big") & 0xFFFFFFFF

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
    names = _model_input_names(vae)
    x_key = None
    adj_key = None

    for n in names:
        b = n.split(":")[0]
        if b == "x_in" or b.endswith("x_in") or "x_in" in b:
            x_key = b
            break
    if x_key is None and names:
        x_key = names[0].split(":")[0]
    if x_key is None:
        x_key = "x_in"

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
    return False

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

def _get_model_expected_T(vae) -> Optional[int]:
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
            if isinstance(a, (tuple, list)) and len(a) == 2 and not isinstance(b, np.ndarray):
                return np.asarray(a[0]), np.asarray(a[1])
            return np.asarray(a), np.asarray(b)
        if len(res) >= 3:
            return np.asarray(res[0]), np.asarray(res[1])
    raise ValueError(f"[HM][ERROR] Unexpected SuperwindowPacker.pack() return type: {type(res)}")

def _infer_recon_type(config: dict) -> str:
    loss_cfg = config.get("loss", {}) or {}
    if isinstance(loss_cfg, dict):
        rt = loss_cfg.get("recon_type", None)
        if isinstance(rt, str) and rt.strip():
            return rt.strip().lower()
    rt2 = config.get("recon_type", None)
    if isinstance(rt2, str) and rt2.strip():
        return rt2.strip().lower()
    rt3 = config.get("loss_type", None)
    if isinstance(rt3, str) and rt3.strip():
        return rt3.strip().lower()
    return ""

def _default_monitor_for_config(config: dict) -> str:
    if _infer_recon_type(config) == "rmse":
        return "val_reconstruction_loss"
    return "val_total_loss"

def _resolve_monitor_metric(config: dict) -> str:
    tr = config.get("training", {}) or {}
    es = config.get("early_stop", {}) or {}

    monitor = None
    if isinstance(tr, dict):
        monitor = tr.get("monitor", None)
    if (not monitor) and isinstance(es, dict):
        monitor = es.get("monitor", None)
    if not monitor:
        monitor = config.get("monitor", None)

    if not isinstance(monitor, str) or not monitor.strip():
        monitor = _default_monitor_for_config(config)

    monitor = monitor.strip()
    if monitor == "val_loss":
        monitor = "val_total_loss"
    return monitor

def _metric_candidates_for_monitor(monitor: str) -> List[str]:
    m = (monitor or "").strip()
    cands: List[str] = []
    if m:
        cands.append(m)
        if m.startswith("val_"):
            cands.append(m[len("val_"):])
        cands.append(m.replace("val_", ""))
    cands.extend(["loss", "total_loss", "reconstruction_loss", "kl_loss"])
    out: List[str] = []
    for k in cands:
        if k and k not in out:
            out.append(k)
    return out

def _extract_first_finite_metric(d: Dict[str, Any], keys: List[str]) -> Optional[float]:
    for k in keys:
        if k in d:
            try:
                v = d[k]
                if isinstance(v, np.ndarray):
                    if v.size == 1:
                        v = float(v.reshape(()))
                    else:
                        v = float(np.mean(v))
                else:
                    v = float(v)
                if np.isfinite(v):
                    return float(v)
            except Exception:
                continue
    return None


# --------------------------
# State for current trajectory
# --------------------------

@dataclass
class _TrajState:
    noise_path: str
    X: np.ndarray
    Y: np.ndarray
    A: Optional[np.ndarray]
    epoch_loaded: int
    turns_used: int = 0


class HardMiningTrainer:
    def __init__(self, vae, config: dict, file_discovery, out_dir: str):
        self.vae = vae
        self.config = config or {}
        self.file_discovery = file_discovery
        self.out_dir = out_dir

        tr_cfg = self.config.get("training", {}) or {}
        rr_cfg = (tr_cfg.get("round_robin", {}) or {})

        self.epochs = int(tr_cfg.get("epochs", 10))
        self.batch_size = int(tr_cfg.get("batch_size", 32))
        self.max_train_windows = int(tr_cfg.get("max_train_windows", 256))

        self.base_seed = int(self.config.get("seed", 1337))
        self.train_noise_type = tr_cfg.get("train_noise_type", None)

        self.train_bers = self._infer_train_bers(tr_cfg)
        self.ber_order_override = rr_cfg.get("ber_order", None)

        hm = parse_hard_mining_config(self.config)
        self.k_candidates = int(hm.k_candidates)
        self.n_selected = int(hm.n_selected)
        self.score_loss = str(hm.score_loss).lower().strip()
        self.huber_delta = float(hm.huber_delta)
        self.ignore_top_frac = float(min(max(hm.ignore_top_frac, 0.0), 0.9))

        hm_cfg = (tr_cfg.get("hard_mining", {}) or {})
        self.hard_frac = float(hm_cfg.get("hard_frac", 0.75))
        self.warmup_steps = int(hm_cfg.get("warmup_steps", 0))
        self.turns_before_reload = int(hm_cfg.get("turns_before_reload", 1))
        self.turns_per_epoch = int(hm_cfg.get("turns_per_epoch", max(1, len(self.train_bers))))

        if self.k_candidates < 1:
            raise ValueError("[HM][ERROR] hard_mining.k_candidates must be >= 1.")
        if self.n_selected < 1:
            raise ValueError("[HM][ERROR] hard_mining.n_selected must be >= 1.")
        if self.k_candidates < self.n_selected:
            raise ValueError("[HM][ERROR] hard_mining.k_candidates must be >= hard_mining.n_selected.")
        if not (0.0 < float(self.hard_frac) <= 1.0):
            raise ValueError("[HM][ERROR] hard_mining.hard_frac must be in (0,1].")
        if self.turns_before_reload < 1:
            raise ValueError("[HM][ERROR] hard_mining.turns_before_reload must be >= 1.")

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

        self.model_type = _safe_str(self.config.get("model_type", ""))
        self.base_T = int(_infer_base_T(self.config))
        self.cfg_ao_k, self.cfg_ao_stride = _infer_superwindow_params(self.config)
        if self.cfg_ao_stride <= 0:
            self.cfg_ao_stride = int(self.base_T)
        self.cfg_expected_T = int(self.base_T * self.cfg_ao_k) if int(self.cfg_ao_k) > 1 else int(self.base_T)
        self.model_expected_T = _get_model_expected_T(self.vae)

        self.builder = DatasetBuilder(self.config)
        self.packer = SuperwindowPacker(self.config)
        self.adj_builder = AdjacencyBuilder(self.config)

        self.adj_required = bool(_model_expects_adjacency(self.vae)) or bool(_requires_adjacency_from_config(self.config))

        self.x_key, self.adj_key = _resolve_input_keys(self.vae)
        if self.adj_required and not self.adj_key:
            self.adj_key = "adj_in"

        self.ckpt_dir = os.path.join(self.out_dir, "ckpt")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.best_weights_path = os.path.join(self.ckpt_dir, "best.weights.h5")

        self.global_step = 0
        self._printed_dict_output_keys = False
        self._printed_train_metric_keys = False
        self._printed_eval_metric_keys = False

        # Guard knobs (configurable but safe defaults)
        self.skip_nonfinite_pred = bool(_get(self.config, "training", "hard_mining", "skip_nonfinite_pred", default=True))
        self.skip_nonfinite_loss = bool(_get(self.config, "training", "hard_mining", "skip_nonfinite_loss", default=True))
        self.pred_abs_cap = float(_get(self.config, "training", "hard_mining", "pred_abs_cap", default=1e9) or 1e9)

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
        raise RuntimeError("[HM][ERROR] Could not list noise files from FileDiscovery (no supported method found).")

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
        train: Dict[int, List[str]] = {}
        val: Dict[int, List[str]] = {}

        for ber in sorted(files_by_ber.keys()):
            files = list(files_by_ber[ber])
            if not files:
                continue

            rs = np.random.RandomState(_stable_rng_seed(seed, split_salt, "split", ber))
            rs.shuffle(files)

            if len(files) < 2 or val_fraction <= 0.0:
                train[ber] = files
                val[ber] = []
                continue

            n_val = int(round(len(files) * float(val_fraction)))
            n_val = max(self.min_val_files_per_ber, n_val)
            n_val = min(n_val, len(files) - 1)

            val[ber] = files[:n_val]
            train[ber] = files[n_val:]

        return train, val

    def _select_train_val_files(self) -> Tuple[Dict[int, List[str]], Dict[int, List[str]]]:
        fd = self.file_discovery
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
                trn: Dict[int, List[str]] = {}
                val: Dict[int, List[str]] = {}
                for b in self.train_bers:
                    bb = int(b)
                    trn[bb] = sorted(list(train_by_ber.get(bb, []) or []))
                    val[bb] = sorted(list(val_by_ber.get(bb, []) or []))
                return trn, val
            except Exception as e:
                print(f"[HM][WARN] FileDiscovery split APIs failed; falling back to internal split. err={e}")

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
            raise ValueError(f"[HM][ERROR] X has invalid rank: X.shape={X.shape} src={src}")

        cur_T = int(X.shape[1])

        if self.model_expected_T is not None:
            want_T = int(self.model_expected_T)
            if cur_T == want_T:
                return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

            res = self.packer.pack(X, Y, model_type=self.model_type)
            X_sw, Y_sw = _unpack_packer_result(res)
            out_T = int(X_sw.shape[1]) if X_sw.ndim >= 2 else -1
            if out_T != want_T:
                raise ValueError(
                    "[HM][ERROR] Superwindow pack guard failed.\n"
                    f"  src={src}\n"
                    f"  model_expected_T={want_T}\n"
                    f"  before_pack_T={cur_T} after_pack_T={out_T}\n"
                    f"  X_before_shape={tuple(X.shape)} X_after_shape={tuple(X_sw.shape)}\n"
                )
            return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

        if cur_T == int(self.cfg_expected_T) and int(self.cfg_ao_k) > 1:
            return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

        res = self.packer.pack(X, Y, model_type=self.model_type)
        X_sw, Y_sw = _unpack_packer_result(res)
        return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

    def _load_windows_for_file(self, noise_path: str, *, cap_windows: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
        clean_path = self._find_clean_counterpart(noise_path)
        data = self.builder.load_pair(noise_path, clean_path)
        if not isinstance(data, dict) or "X" not in data or "Y" not in data:
            raise ValueError(f"[HM][ERROR] DatasetBuilder.load_pair must return dict with keys X,Y. got={type(data)}")

        X, Y = data["X"], data["Y"]
        X, Y = self._pack_once_guard(X, Y, src=os.path.basename(noise_path))

        if cap_windows is not None and len(X) > cap_windows:
            rs = np.random.RandomState(_stable_rng_seed(self.base_seed, "cap", os.path.basename(noise_path)))
            start = int(rs.randint(0, max(1, len(X) - cap_windows)))
            X = X[start:start + cap_windows]
            Y = Y[start:start + cap_windows]

        return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)

    def _build_adjacency(self, X: np.ndarray) -> np.ndarray:
        try:
            try:
                A = self.adj_builder.build(X, self.model_type)
            except TypeError:
                A = self.adj_builder.build(X, model_type=self.model_type)
        except Exception as e:
            raise RuntimeError(
                "[HM][ERROR] Failed to build adjacency.\n"
                f"  X_shape={tuple(X.shape)} model_type={self.model_type}\n"
                f"  err={e}"
            ) from e
        return np.asarray(A, dtype=np.float32)

    # --------------------------
    # Validation dataset
    # --------------------------

    def _build_val_dataset(self, val_files_by_ber: Dict[int, List[str]]) -> Tuple[Optional[tf.data.Dataset], int]:
        Xs: List[np.ndarray] = []
        Ys: List[np.ndarray] = []

        max_val_windows_total = int(_get(self.config, "validation", "max_val_windows_total", default=2048) or 2048)
        per_ber = max(64, max_val_windows_total // max(1, len(self.train_bers)))

        used_files = 0
        for ber in self.train_bers:
            files = val_files_by_ber.get(int(ber), []) or []
            for noise_path in files[:2]:
                Xv, Yv = self._load_windows_for_file(noise_path, cap_windows=per_ber)
                if len(Xv) == 0:
                    continue
                Xs.append(Xv)
                Ys.append(Yv)
                used_files += 1

        if not Xs:
            print("[HM][WARN] No validation windows built -> EarlyStopping disabled.")
            return None, 0

        X_all = np.concatenate(Xs, axis=0)
        Y_all = np.concatenate(Ys, axis=0)

        A_all = None
        if self.adj_required:
            t0 = time.time()
            A_all = self._build_adjacency(X_all)
            print(f"[HM] Built VAL adjacency A shape={A_all.shape} in {time.time()-t0:.2f}s")

        if self.model_expected_T is not None:
            data_T = int(X_all.shape[1]) if X_all.ndim >= 2 else -1
            if int(self.model_expected_T) != int(data_T):
                raise ValueError(f"[HM][ERROR] Model expects T={self.model_expected_T} but VAL data has T={data_T}.")

        if A_all is not None:
            x_pack = {self.x_key: X_all, self.adj_key: A_all}  # type: ignore[arg-type]
        else:
            x_pack = {self.x_key: X_all}

        ds = tf.data.Dataset.from_tensor_slices((x_pack, Y_all))
        ds = ds.batch(self.batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)

        val_steps = int(math.ceil(len(X_all) / max(1, self.batch_size)))
        print(f"[HM] Validation: files_used={used_files} windows={len(X_all)} val_steps={val_steps}")
        return ds, val_steps

    # --------------------------
    # Scoring utilities
    # --------------------------

    @staticmethod
    def _tensorlike_to_tensor(v: Any) -> Optional[tf.Tensor]:
        if isinstance(v, tf.Tensor):
            return v
        if isinstance(v, np.ndarray):
            return tf.convert_to_tensor(v)
        try:
            if tf.is_tensor(v):
                return tf.convert_to_tensor(v)
        except Exception:
            pass
        return None

    def _predict_reconstruction(self, x_pack: Dict[str, tf.Tensor]) -> tf.Tensor:
        out = self.vae(x_pack, training=False)

        t = self._tensorlike_to_tensor(out)
        if t is not None:
            return t

        if isinstance(out, (list, tuple)) and out:
            for v in out:
                tv = self._tensorlike_to_tensor(v)
                if tv is not None:
                    return tv

        if isinstance(out, dict):
            if not self._printed_dict_output_keys:
                try:
                    print(f"[HM] VAE output dict keys: {list(out.keys())}")
                except Exception:
                    pass
                self._printed_dict_output_keys = True

            preferred = (
                "recon_x",
                "recon", "reconstruction", "x_hat", "x_recon", "x_reconstructed",
                "y_hat", "y_pred", "y", "decoded", "output", "outputs",
            )
            for k in preferred:
                if k in out:
                    tv = self._tensorlike_to_tensor(out.get(k))
                    if tv is not None:
                        return tv

            for _, v in out.items():
                tv = self._tensorlike_to_tensor(v)
                if tv is not None:
                    return tv

        raise ValueError(f"[HM][ERROR] Could not extract reconstruction tensor from vae output type={type(out)}")

    def _compute_candidate_scores_np(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        _, scores = mine_hard_examples(
            y_true=y_true,
            y_pred=y_pred,
            n_selected=1,
            hard_frac=1.0,
            score_loss=self.score_loss,
            huber_delta=self.huber_delta,
            ignore_top_frac=0.0,
            reduce="mean",
            nan_to=None,
        )
        return np.asarray(scores, dtype=np.float32)

    def _select_from_candidates(
        self,
        cand_idx: np.ndarray,
        scores: np.ndarray,
        *,
        ber: int,
        noise_path: str,
    ) -> np.ndarray:
        cand_idx = np.asarray(cand_idx, dtype=np.int64)
        scores = np.asarray(scores, dtype=np.float32)

        k = int(len(cand_idx))
        n = int(self.n_selected)
        if k <= n:
            return cand_idx

        order = np.argsort(scores)
        if float(self.ignore_top_frac) > 0.0:
            cut = int(round((1.0 - float(self.ignore_top_frac)) * k))
            cut = max(1, min(cut, k))
            order = order[:cut]

        n_hard = int(math.floor(n * float(self.hard_frac)))
        n_hard = max(0, min(n_hard, n))
        n_rand = n - n_hard

        hard_sel = np.array([], dtype=np.int64)
        if n_hard > 0:
            hard_order = order[-n_hard:]
            hard_sel = cand_idx[hard_order]

        leftover_mask = np.ones(k, dtype=bool)
        if n_hard > 0:
            leftover_mask[hard_order] = False
        leftover = cand_idx[leftover_mask]

        rand_sel = np.array([], dtype=np.int64)
        if n_rand > 0 and len(leftover) > 0:
            rs = np.random.RandomState(_stable_rng_seed(self.base_seed, "hm_rand", self.global_step, ber, os.path.basename(noise_path)))
            rr = rs.choice(len(leftover), size=min(n_rand, len(leftover)), replace=False)
            rand_sel = leftover[rr]

        sel = np.concatenate([hard_sel, rand_sel], axis=0)
        if len(sel) == 0:
            sel = cand_idx[np.argsort(scores)[-n:]]
        return np.asarray(sel, dtype=np.int64)

    # --------------------------
    # Main training entry
    # --------------------------

    def train(self):
        train_files_by_ber, val_files_by_ber = self._select_train_val_files()

        print("[HM] File split summary (trajectory-level):")
        for ber in self.train_bers:
            tr = train_files_by_ber.get(int(ber), []) or []
            va = val_files_by_ber.get(int(ber), []) or []
            print(f"  BER{int(ber):>2}: train_files={len(tr):>3} val_files={len(va):>3}")

        val_ds, val_steps = self._build_val_dataset(val_files_by_ber)
        has_val = (val_ds is not None and val_steps > 0)

        es_cfg = self.config.get("early_stop", {}) or {}
        es_enabled = bool(es_cfg.get("enabled", False)) and bool(has_val)
        monitor = _resolve_monitor_metric(self.config)
        patience = int(es_cfg.get("patience", 5))
        min_delta = float(es_cfg.get("min_delta", 0.0))
        restore_best = bool(es_cfg.get("restore_best_weights", True))

        if isinstance(self.ber_order_override, (list, tuple)) and self.ber_order_override:
            ber_order = [int(b) for b in self.ber_order_override if int(b) in self.train_bers]
        else:
            ber_order = list(self.train_bers)

        ber_order = [b for b in ber_order if len(train_files_by_ber.get(int(b), []) or []) > 0]
        if not ber_order:
            raise RuntimeError("[HM][ERROR] No training files available for any requested BERs.")

        file_lists: Dict[int, List[str]] = {int(b): list(train_files_by_ber.get(int(b), []) or []) for b in ber_order}
        perm: Dict[int, List[str]] = {int(b): [] for b in ber_order}
        perm_i: Dict[int, int] = {int(b): 0 for b in ber_order}
        perm_round: Dict[int, int] = {int(b): 0 for b in ber_order}

        def _next_noise_path_for_ber(ber: int) -> str:
            files = list(file_lists[int(ber)] or [])
            if not files:
                raise RuntimeError(f"[HM][ERROR] No train files for BER={ber}")
            if (not perm[int(ber)]) or (perm_i[int(ber)] >= len(perm[int(ber)])):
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

        # Current loaded trajectory per BER (A is cached per trajectory)
        cur: Dict[int, Optional[_TrajState]] = {int(b): None for b in ber_order}

        def _load_next_traj(ber: int, epoch_idx: int) -> _TrajState:
            noise_path = _next_noise_path_for_ber(int(ber))
            cap = max(64, int(self.max_train_windows) // max(1, len(ber_order)))
            X, Y = self._load_windows_for_file(noise_path, cap_windows=cap)

            # CACHE adjacency ONCE HERE (never rebuild inside turn loop)
            A = None
            if self.adj_required:
                t0 = time.time()
                A = self._build_adjacency(X)
                print(f"[HM] Built TRAIN adjacency A shape={A.shape} in {time.time()-t0:.2f}s (cached)")

            return _TrajState(noise_path=noise_path, X=X, Y=Y, A=A, epoch_loaded=epoch_idx, turns_used=0)

        print("[HM] Training plan:")
        print(f"     ber_order={ber_order}")
        print(f"     epochs(max)={self.epochs}")
        print(f"     turns_per_epoch={self.turns_per_epoch} (default ~ len(ber_order))")
        print(f"     hard_mining: k_candidates={self.k_candidates} n_selected={self.n_selected} hard_frac={self.hard_frac}")
        print(f"     score_loss={self.score_loss} huber_delta={self.huber_delta} ignore_top_frac={self.ignore_top_frac}")
        print(f"     warmup_steps={self.warmup_steps} turns_before_reload={self.turns_before_reload}")
        print(f"     adj_required={self.adj_required} model_inputs={_model_input_names(self.vae)}")
        print(f"     input_keys: x_key='{self.x_key}' adj_key='{self.adj_key}'")
        print(f"     best_weights_path={self.best_weights_path}")
        print(f"     early_stop: enabled={es_enabled} monitor={monitor} patience={patience} min_delta={min_delta} restore_best={restore_best}")

        mon_keys = _metric_candidates_for_monitor(monitor)

        def _eval_val_monitor() -> float:
            if not has_val:
                return float("inf")
            try:
                res = self.vae.evaluate(val_ds, steps=int(val_steps), verbose=0, return_dict=True)
                if isinstance(res, dict):
                    if not self._printed_eval_metric_keys:
                        try:
                            print(f"[HM] evaluate() metric keys: {list(res.keys())}")
                        except Exception:
                            pass
                        self._printed_eval_metric_keys = True

                    v = _extract_first_finite_metric(res, mon_keys)
                    if v is not None:
                        return float(v)

                if isinstance(res, (float, int)) and np.isfinite(res):
                    return float(res)
            except Exception:
                pass
            return float("inf")

        train_loss_keys = ["loss", "total_loss", "reconstruction_loss", "kl_loss"]

        best_mon = float("inf")
        es_wait = 0

        for epoch in range(int(self.epochs)):
            t0_epoch = time.time()
            epoch_losses: List[float] = []

            for turn in range(int(self.turns_per_epoch)):
                ber = int(ber_order[(epoch * self.turns_per_epoch + turn) % len(ber_order)])

                st = cur.get(int(ber), None)
                if st is None or int(st.turns_used) >= int(self.turns_before_reload):
                    st = _load_next_traj(int(ber), epoch)
                    cur[int(ber)] = st

                nW = int(len(st.X))
                if nW < 2:
                    st.turns_used += 1
                    continue

                rs = np.random.RandomState(_stable_rng_seed(self.base_seed, "hm_candidates_rng", self.global_step, ber, os.path.basename(st.noise_path)))
                cand_idx = sample_candidate_indices(
                    total_windows=nW,
                    k_candidates=int(self.k_candidates),
                    rng=rs,
                    replace=False,
                )
                if cand_idx.size == 0:
                    st.turns_used += 1
                    continue

                Xc = st.X[cand_idx]
                Yc = st.Y[cand_idx]

                # Slice cached adjacency (DO NOT rebuild)
                if st.A is not None:
                    Ac = st.A[cand_idx]
                    x_pack = {self.x_key: tf.convert_to_tensor(Xc), self.adj_key: tf.convert_to_tensor(Ac)}  # type: ignore[misc]
                else:
                    x_pack = {self.x_key: tf.convert_to_tensor(Xc)}

                y_pred = self._predict_reconstruction(x_pack)
                y_pred_np = np.asarray(y_pred.numpy(), dtype=np.float32)

                # Guard: skip candidate set if predictions are non-finite or absurd
                if self.skip_nonfinite_pred:
                    finite_mask = np.isfinite(y_pred_np).all(axis=tuple(range(1, y_pred_np.ndim))) if y_pred_np.ndim > 1 else np.isfinite(y_pred_np)
                    frac_bad = 1.0 - float(np.mean(finite_mask)) if finite_mask.size else 0.0
                    max_abs = float(np.nanmax(np.abs(y_pred_np))) if y_pred_np.size else 0.0
                    if frac_bad > 0.0 or (max_abs > float(self.pred_abs_cap)):
                        print(f"[HM][WARN] turn skip: nonfinite_pred_frac={frac_bad:.3f} max_abs_pred={max_abs:.3e} ber={ber}")
                        st.turns_used += 1
                        self.global_step += 1
                        continue

                scores = self._compute_candidate_scores_np(np.asarray(Yc, dtype=np.float32), y_pred_np)

                if int(self.global_step) < int(self.warmup_steps):
                    rsw = np.random.RandomState(_stable_rng_seed(self.base_seed, "hm_warmup", self.global_step, ber))
                    sel_idx = rsw.choice(cand_idx, size=min(int(self.n_selected), int(len(cand_idx))), replace=False)
                else:
                    sel_idx = self._select_from_candidates(cand_idx, scores, ber=ber, noise_path=st.noise_path)

                Xs = st.X[sel_idx]
                Ys = st.Y[sel_idx]
                As = st.A[sel_idx] if st.A is not None else None

                n_sel = int(len(Xs))
                if n_sel < 1:
                    st.turns_used += 1
                    self.global_step += 1
                    continue

                rs2 = np.random.RandomState(_stable_rng_seed(self.base_seed, "hm_sel_shuffle", self.global_step, ber))
                perm_sel = np.arange(n_sel)
                rs2.shuffle(perm_sel)
                Xs = Xs[perm_sel]
                Ys = Ys[perm_sel]
                if As is not None:
                    As = As[perm_sel]

                mb_losses: List[float] = []
                for i0 in range(0, n_sel, int(self.batch_size)):
                    i1 = min(n_sel, i0 + int(self.batch_size))
                    xb = tf.convert_to_tensor(Xs[i0:i1])
                    yb = tf.convert_to_tensor(Ys[i0:i1])

                    if As is not None:
                        ab = tf.convert_to_tensor(As[i0:i1])
                        x_batch = {self.x_key: xb, self.adj_key: ab}  # type: ignore[misc]
                    else:
                        x_batch = {self.x_key: xb}

                    out = self.vae.train_on_batch(x_batch, yb, return_dict=True)

                    if isinstance(out, dict):
                        if not self._printed_train_metric_keys:
                            try:
                                print(f"[HM] train_on_batch() metric keys: {list(out.keys())}")
                            except Exception:
                                pass
                            self._printed_train_metric_keys = True

                        v = _extract_first_finite_metric(out, train_loss_keys)
                        if v is not None and np.isfinite(v):
                            mb_losses.append(float(v))
                        elif (not np.isfinite(v if v is not None else np.nan)) and self.skip_nonfinite_loss:
                            # skip this minibatch quietly
                            continue
                    else:
                        try:
                            v = float(out) if out is not None else float("nan")
                            if np.isfinite(v):
                                mb_losses.append(float(v))
                        except Exception:
                            pass

                if mb_losses:
                    epoch_losses.append(float(np.mean(mb_losses)))

                st.turns_used += 1
                self.global_step += 1

            mean_train = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            dt = time.time() - t0_epoch

            val_mon = _eval_val_monitor() if has_val else float("inf")
            cur_mon = float(val_mon) if (has_val and str(monitor).startswith("val")) else float(mean_train)

            improved = (cur_mon + float(min_delta)) < float(best_mon)
            if improved:
                best_mon = float(cur_mon)
                es_wait = 0
                try:
                    self.vae.save_weights(self.best_weights_path)
                    print(
                        f"[HM] Epoch {epoch+1}/{self.epochs}: "
                        f"train_loss={mean_train:.6f} {monitor}={val_mon:.6f} "
                        f"(BEST -> saved) dt={dt:.1f}s"
                    )
                except Exception as e:
                    print(f"[HM][WARN] Failed to save best weights: {e}")
            else:
                es_wait += 1
                print(
                    f"[HM] Epoch {epoch+1}/{self.epochs}: "
                    f"train_loss={mean_train:.6f} {monitor}={val_mon:.6f} "
                    f"wait={es_wait}/{patience} dt={dt:.1f}s"
                )

            if es_enabled and es_wait >= int(patience):
                print(f"[HM] Early stopping triggered at epoch={epoch+1} (monitor={monitor}).")
                break

        if bool(restore_best) and os.path.exists(self.best_weights_path):
            try:
                self.vae.load_weights(self.best_weights_path)
                print(f"[HM] Restored best weights from: {self.best_weights_path}")
            except Exception as e:
                print(f"[HM][WARN] Failed to restore best weights: {e}")

        print(f"[HM][DONE] Training complete. best_weights_path={self.best_weights_path}")
