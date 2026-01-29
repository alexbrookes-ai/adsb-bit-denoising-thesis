#!/usr/bin/env python3
"""
experiments/exp_evaluation/evaluator.py
----------------------------------------------------------------------
Model evaluation with stratified sampling.

DROP-IN (updated 2026-01-28)

Core behavior:
- Evaluator ALWAYS computes float-domain RMSE by decoding predicted center bits
  (or center float) and comparing to decoded clean center float.
- Training loss can vary (MSE/BCE/etc.), but evaluation metric stays consistent.

Fixes retained:
1) CRITICAL FIX (RMSE path shape bug):
   - Previous RMSE accumulator could convert an entire (T,32) window into a
     1056-length vector (T*32) and then compare against a 32-length vector.
   - We now ALWAYS center-slice to (B,32) before bits->float conversion.

2) CRITICAL FIX (AoO / Superwindow double-pack during EVAL):
   - Some pipelines already return AoO-packed windows (T = rf * ao_k).
   - Evaluator previously called SuperwindowPacker again, multiplying T twice.
   - We now use model_expected_T as authoritative and pack at most once.

3) Standardizes model calling to named inputs:
      {"x_in": X, "adj_in": A}  or {"x_in": X}

NEW (this drop):
- Adds robust RMSE variants computed from per-sample squared error over VALID samples:
    * rmse_trim5:  5% trimmed RMSE (drops worst 5% largest SE)
    * rmse_q75:    sqrt(75th percentile of SE)
- Adds these to:
    * eval_per_file.csv  (per file metrics)
    * eval_per_ber.csv   (aggregated mean/std/min/max per BER)

Outputs:
  - eval_per_file.csv
  - eval_per_ber.csv
"""

from __future__ import annotations

import os
import math
import traceback
from typing import Optional, Dict, List, Tuple, Any

import numpy as np
import tensorflow as tf

from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder

# Needed for RMSE evaluation (bits -> float)
from data_processing.bit_utils import tensor_to_float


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


def _infer_str(config: dict, paths: List[Tuple[str, ...]], default: str = "") -> str:
    for p in paths:
        try:
            v = _get(config, *p, default=None)
            if v is None:
                continue
            return str(v)
        except Exception:
            continue
    return str(default)


def _model_input_names(vae) -> List[str]:
    """
    Return Keras model input base names (e.g., ["x_in", "adj_in"]).
    """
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


def _model_expects_adjacency(vae) -> bool:
    try:
        return "adj_in" in _model_input_names(vae)
    except Exception:
        return False


def _requires_adjacency_from_config(config: dict) -> bool:
    """
    Best-effort heuristic detection if model likely needs adjacency.
    """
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
    Best-effort: return model's expected time dimension for x_in.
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
    """
    SuperwindowPacker.pack() return shapes vary across versions.
    Normalize into (X_sw, Y_sw) and ignore meta.
    """
    if isinstance(res, tuple):
        if len(res) == 2:
            a, b = res
            # ((X,Y), meta)
            if isinstance(a, (tuple, list)) and len(a) == 2 and not isinstance(b, np.ndarray):
                return np.asarray(a[0]), np.asarray(a[1])
            # (X,Y)
            return np.asarray(a), np.asarray(b)
        if len(res) >= 3:
            return np.asarray(res[0]), np.asarray(res[1])
    raise ValueError(f"[EVAL][ERROR] Unexpected SuperwindowPacker.pack() return type: {type(res)}")


def _extract_recon(pred: Any) -> tf.Tensor:
    """
    Robustly extract reconstruction/probabilities tensor from various model outputs.
    """
    if isinstance(pred, tf.Tensor):
        return pred
    if isinstance(pred, (list, tuple)) and pred:
        if isinstance(pred[0], tf.Tensor):
            return pred[0]
    if isinstance(pred, dict):
        for k in ("recon", "reconstruction", "x_hat", "y_hat", "logits", "probs", "mu"):
            v = pred.get(k, None)
            if isinstance(v, tf.Tensor):
                return v
        for v in pred.values():
            if isinstance(v, tf.Tensor):
                return v
    raise ValueError(f"[EVAL][ERROR] Could not extract recon tensor from model output type={type(pred)}")


def _maybe_sigmoid_bits(x: tf.Tensor) -> tf.Tensor:
    """
    If x looks like logits (outside [0,1]), apply sigmoid. Otherwise passthrough.
    """
    try:
        mn = tf.reduce_min(x)
        mx = tf.reduce_max(x)
        if (mn < 0.0) or (mx > 1.0):
            return tf.sigmoid(x)
        return x
    except Exception:
        return tf.sigmoid(x)


def _center_slice_bits(arr: Any) -> Any:
    """
    Center-slice a bits tensor/array to (B,32).

    Accepted shapes:
      - (B,32)                 -> unchanged
      - (B,T,32)               -> take center timestep -> (B,32)

    This is the CRITICAL fix for the 1056-vs-32 crash.
    """
    if isinstance(arr, tf.Tensor):
        r = arr.shape.rank
        if r == 2:
            return arr
        if r == 3:
            t = tf.shape(arr)[1]
            c = t // 2
            return arr[:, c, :]
        raise ValueError(f"[EVAL][ERROR] Unsupported tensor rank for bits: rank={r} shape={arr.shape}")

    a = np.asarray(arr)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        c = a.shape[1] // 2
        return a[:, c, :]
    raise ValueError(f"[EVAL][ERROR] Unsupported array rank for bits: ndim={a.ndim} shape={a.shape}")


def _bits_to_center_float(bits_32: tf.Tensor) -> tf.Tensor:
    """
    bits_32: (B,32) float32 in [0,1] or logits.
    Returns: (B,) float32
    """
    bits_32 = tf.cast(bits_32, tf.float32)
    bits_32 = _maybe_sigmoid_bits(bits_32)
    y = tensor_to_float(bits_32)        # repo helper (rounds internally)
    y = tf.reshape(y, [-1])             # ensure (B,)
    return y


def _pred_to_center_float(y_pred_any: tf.Tensor) -> tf.Tensor:
    """
    Convert model output to center-float (B,).

    Supported cases:
      - float: (B,), (B,1), (B,T,1) -> take center timestep if windowed
      - bits/logits: (B,32), (B,T,32) -> center-slice then bits->float
    """
    yp = y_pred_any
    r = yp.shape.rank

    # Float-like
    if r == 1:
        return tf.cast(yp, tf.float32)
    if r == 2 and yp.shape[-1] == 1:
        return tf.reshape(tf.cast(yp, tf.float32), [-1])
    if r == 3 and yp.shape[-1] == 1:
        t = tf.shape(yp)[1]
        c = t // 2
        return tf.reshape(tf.cast(yp[:, c, :], tf.float32), [-1])

    # Bits/logits
    yp_bits = _center_slice_bits(yp)
    yp_bits = tf.cast(yp_bits, tf.float32)
    return _bits_to_center_float(yp_bits)


# --------------------------
# Robust RMSE variants
# --------------------------

def _rmse_from_se(se: np.ndarray) -> float:
    """RMSE from per-sample squared error array."""
    se = np.asarray(se, dtype=np.float64)
    se = se[np.isfinite(se)]
    if se.size == 0:
        return float("nan")
    return float(math.sqrt(float(se.mean())))


def _trimmed_rmse_from_se(se: np.ndarray, trim_frac: float = 0.05) -> float:
    """
    Trimmed RMSE: drop the worst trim_frac fraction of samples (by largest SE),
    then compute RMSE on the remaining.
    """
    se = np.asarray(se, dtype=np.float64)
    se = se[np.isfinite(se)]
    if se.size == 0:
        return float("nan")

    trim_frac = float(trim_frac)
    trim_frac = 0.0 if trim_frac < 0.0 else (0.99 if trim_frac >= 1.0 else trim_frac)

    k = int(np.floor((1.0 - trim_frac) * se.size))
    k = max(1, k)

    se_sorted = np.sort(se)              # ascending
    se_kept = se_sorted[:k]              # keep best (1-trim)% samples
    return _rmse_from_se(se_kept)


def _q_rmse_from_se(se: np.ndarray, q: float = 0.75) -> float:
    """Quantile RMSE: sqrt(quantile_q(SE))."""
    se = np.asarray(se, dtype=np.float64)
    se = se[np.isfinite(se)]
    if se.size == 0:
        return float("nan")

    q = float(q)
    q = 0.0 if q < 0.0 else (1.0 if q > 1.0 else q)
    return float(math.sqrt(float(np.quantile(se, q))))


class Evaluator:
    """Handles model evaluation (RMSE + robust variants)."""

    def __init__(
        self,
        vae,
        config: dict,
        file_discovery,
        out_dir: str,
        use_single_file: bool = False,
    ):
        self.vae = vae
        self.config = config
        self.file_discovery = file_discovery
        self.out_dir = out_dir
        self.use_single_file = use_single_file

        eval_cfg = config.get("evaluation", {}) or {}
        self.n_per_ber = int(eval_cfg.get("n_per_ber", 10))
        self.eval_batch_size = int(eval_cfg.get("batch_size", 32))

        # BER levels for evaluation
        self.ber_levels = eval_cfg.get("ber_levels", None)
        if isinstance(self.ber_levels, (list, tuple)) and self.ber_levels:
            self.ber_levels = [int(b) for b in self.ber_levels]
        else:
            self.ber_levels = None  # auto-detect

        self.base_seed = int(config.get("seed", 42))
        self.model_type = _safe_str(config.get("model_type", ""))

        # Builders
        self.builder = DatasetBuilder(config)
        self.packer = SuperwindowPacker(config)
        self.adj_builder = AdjacencyBuilder(config)

        # Model-derived expectations
        self.model_expected_T = _get_model_expected_T(self.vae)
        self.model_inputs = _model_input_names(self.vae)
        self.adj_required = bool(_model_expects_adjacency(self.vae)) or bool(_requires_adjacency_from_config(config))

        # Diagnostics only
        self.base_T = _infer_int(
            config,
            paths=[
                ("data", "receptive_field"),
                ("data", "window_len"),
                ("receptive_field",),
                ("training", "receptive_field"),
            ],
            default=33,
        )
        self.cfg_ao_k = _infer_int(
            config,
            paths=[
                ("attention", "ao_k"),
                ("superwindow", "k"),
                ("data", "superwindow_k"),
                ("model", "superwindow", "k"),
            ],
            default=1,
        )

        # RMSE-only (forced) but we report robust variants too
        self.eval_mode = "rmse"

    # --------------------------
    # File selection helpers
    # --------------------------

    def _extract_ber(self, path: str) -> Optional[int]:
        fd = self.file_discovery
        for meth in ("extract_ber", "_extract_ber", "get_ber_from_name"):
            if hasattr(fd, meth):
                try:
                    b = getattr(fd, meth)(path)
                    return None if b is None else int(b)
                except Exception:
                    pass
        s = os.path.basename(path).lower()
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

    def _find_clean_counterpart(self, noise_path: str) -> str:
        fd = self.file_discovery
        for meth in ("find_clean_counterpart", "get_clean_counterpart", "match_clean_file", "find_clean"):
            if hasattr(fd, meth):
                try:
                    return getattr(fd, meth)(noise_path)
                except Exception:
                    pass
        return noise_path

    def _list_all_noise_files(self) -> List[str]:
        fd = self.file_discovery
        for meth in ("get_all_noise_files", "all_noise_files", "list_noise_files", "discover_noise_files"):
            if hasattr(fd, meth):
                try:
                    return list(getattr(fd, meth)() or [])
                except Exception:
                    pass
        return []

    def _auto_detect_ber_levels(self) -> List[int]:
        files = self._list_all_noise_files()
        bers = sorted({b for b in (self._extract_ber(p) for p in files) if b is not None})
        return bers

    def _select_eval_files_per_ber(self, bers: List[int], seed: int) -> Dict[int, List[str]]:
        """
        Prefer FileDiscovery helper if available. Else stratify by parsing filenames.
        """
        fd = self.file_discovery
        for meth in ("select_eval_files_per_ber", "pick_eval_files_per_ber", "sample_eval_files_per_ber"):
            if hasattr(fd, meth):
                try:
                    out = getattr(fd, meth)(bers, self.n_per_ber, seed)
                    if isinstance(out, dict) and out:
                        return {int(k): list(v) for k, v in out.items()}
                except TypeError:
                    try:
                        out = getattr(fd, meth)(bers, self.n_per_ber)
                        if isinstance(out, dict) and out:
                            return {int(k): list(v) for k, v in out.items()}
                    except Exception:
                        pass
                except Exception:
                    pass

        files = self._list_all_noise_files()
        by_ber: Dict[int, List[str]] = {}
        for p in files:
            b = self._extract_ber(p)
            if b is None or int(b) not in bers:
                continue
            by_ber.setdefault(int(b), []).append(p)

        rs = np.random.RandomState(int(seed))
        out: Dict[int, List[str]] = {}
        for b in bers:
            cand = sorted(by_ber.get(int(b), []))
            if not cand:
                out[int(b)] = []
                continue
            if self.use_single_file:
                out[int(b)] = [cand[0]]
                continue
            k = min(int(self.n_per_ber), len(cand))
            idx = rs.choice(len(cand), size=k, replace=False)
            out[int(b)] = [cand[i] for i in idx]
        return out

    # --------------------------
    # Packing + inputs
    # --------------------------

    def _pack_once_guard(self, X: np.ndarray, Y: np.ndarray, src: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prevent AoO superwindow being applied twice during evaluation.

        - If model_expected_T known and X already matches it -> skip packing.
        - Else pack exactly once and validate output matches model_expected_T (if known).
        """
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.ndim < 2:
            raise ValueError(f"[EVAL][ERROR] X has invalid rank: X.shape={X.shape} src={src}")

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
                    "[EVAL][ERROR] Superwindow pack guard failed to match model expected T.\n"
                    f"  src={src}\n"
                    f"  model_expected_T={want_T}\n"
                    f"  before_pack_T={cur_T} after_pack_T={out_T}\n"
                    f"  X_before_shape={tuple(X.shape)} X_after_shape={tuple(X_sw.shape)}\n"
                    f"  base_T={self.base_T} cfg_ao_k={self.cfg_ao_k}\n"
                    "  NOTE: This is the classic double-pack symptom (e.g., 132 -> 528)."
                )

            return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

        # No model_expected_T: do one pack only (best effort).
        res = self.packer.pack(X, Y, model_type=self.model_type)
        X_sw, Y_sw = _unpack_packer_result(res)
        return np.asarray(X_sw, dtype=np.float32), np.asarray(Y_sw, dtype=np.float32)

    def _make_inputs(self, Xb: np.ndarray, Ab: Optional[np.ndarray]) -> Dict[str, tf.Tensor]:
        x = tf.convert_to_tensor(Xb, dtype=tf.float32)
        if Ab is not None:
            a = tf.convert_to_tensor(Ab, dtype=tf.float32)
            return {"x_in": x, "adj_in": a}
        return {"x_in": x}

    # --------------------------
    # RMSE accumulators (RMSE-only evaluator)
    # --------------------------

    @tf.function
    def _batch_rmse_accumulators(self, y_true_bits: tf.Tensor, y_pred_any: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Return (sum_sq, n_valid) comparing decoded center-floats.

        y_true_bits can be (B,32) or (B,T,32) -> center-sliced to (B,32)
        y_pred_any may be bits/logits or float-like (see _pred_to_center_float).
        """
        y_true_bits = _center_slice_bits(y_true_bits)
        y_true_bits = tf.cast(y_true_bits, tf.float32)
        y_true_f = _bits_to_center_float(y_true_bits)   # (B,)

        mu = _pred_to_center_float(tf.cast(y_pred_any, tf.float32))  # (B,)

        mu_valid = tf.math.is_finite(mu) & tf.math.is_finite(y_true_f)
        mu_v = tf.boolean_mask(mu, mu_valid)
        yt_v = tf.boolean_mask(y_true_f, mu_valid)

        diff = mu_v - yt_v
        sum_sq = tf.reduce_sum(tf.square(diff))
        n_valid = tf.cast(tf.size(diff), tf.float32)
        return sum_sq, n_valid

    # --------------------------
    # File eval (RMSE + robust variants)
    # --------------------------

    def _eval_one_file_rmse(self, noise_path: str) -> Tuple[float, float, float, int]:
        """
        Returns: (rmse, rmse_trim5, rmse_q75, n_valid)
        Robust metrics are computed from per-valid-sample squared error.
        """
        clean_path = self._find_clean_counterpart(noise_path)
        data = self.builder.load_pair(noise_path, clean_path)
        if not isinstance(data, dict) or "X" not in data or "Y" not in data:
            raise ValueError(f"[EVAL][ERROR] DatasetBuilder.load_pair must return dict with keys X,Y. got={type(data)}")

        X, Y = data["X"], data["Y"]
        X, Y = self._pack_once_guard(X, Y, src=os.path.basename(noise_path))

        A = None
        if self.adj_required:
            A = self.adj_builder.build(X, self.model_type)
            A = np.asarray(A, dtype=np.float32)

        n = int(len(X))
        if n <= 0:
            return float("nan"), float("nan"), float("nan"), 0

        sum_sq = 0.0
        n_valid = 0.0

        # Collect per-valid-sample squared error (small: 3600 per file)
        se_chunks: List[np.ndarray] = []

        bs = max(1, int(self.eval_batch_size))
        for i in range(0, n, bs):
            Xb = X[i:i + bs]
            Yb = Y[i:i + bs]
            Ab = A[i:i + bs] if A is not None else None

            inputs = self._make_inputs(Xb, Ab)
            pred = self.vae(inputs, training=False)
            recon = _extract_recon(pred)

            # Accumulate RMSE via existing safe path
            ss, nv = self._batch_rmse_accumulators(
                tf.convert_to_tensor(Yb, tf.float32),
                tf.cast(recon, tf.float32),
            )
            sum_sq += float(ss.numpy())
            n_valid += float(nv.numpy())

            # ALSO collect SE for robust metrics, using exact same float decode + validity logic
            y_true_bits = _center_slice_bits(tf.convert_to_tensor(Yb, tf.float32))
            y_true_bits = tf.cast(y_true_bits, tf.float32)
            y_true_f = _bits_to_center_float(y_true_bits)  # (B,)

            mu = _pred_to_center_float(tf.cast(recon, tf.float32))  # (B,)

            mu_valid = tf.math.is_finite(mu) & tf.math.is_finite(y_true_f)
            mu_v = tf.boolean_mask(mu, mu_valid)
            yt_v = tf.boolean_mask(y_true_f, mu_valid)

            diff = mu_v - yt_v
            se = tf.square(diff)  # (n_valid_batch,)

            se_np = se.numpy()
            if se_np.size > 0:
                se_chunks.append(np.asarray(se_np, dtype=np.float64))

        if n_valid <= 0:
            return float("nan"), float("nan"), float("nan"), 0

        rmse = math.sqrt(sum_sq / n_valid)

        if len(se_chunks) == 0:
            rmse_trim5 = float("nan")
            rmse_q75 = float("nan")
        else:
            se_all = np.concatenate(se_chunks, axis=0)
            rmse_trim5 = _trimmed_rmse_from_se(se_all, trim_frac=0.05)
            rmse_q75 = _q_rmse_from_se(se_all, q=0.75)

        return float(rmse), float(rmse_trim5), float(rmse_q75), int(n_valid)

    # --------------------------
    # Public API
    # --------------------------

    def evaluate(self) -> None:
        os.makedirs(self.out_dir, exist_ok=True)

        bers = self.ber_levels
        if bers is None:
            bers = self._auto_detect_ber_levels()
            print(f"[EVAL] Auto-detected BER levels: {bers}")
        else:
            bers = [int(b) for b in bers]
            print(f"[EVAL] Using configured BER levels: {bers}")

        print(f"[EVAL] Eval mode: rmse (forced)")
        print(f"[EVAL] Stratified sampling: {self.n_per_ber} files/BER (seed={self.base_seed})")

        files_per_ber = self._select_eval_files_per_ber(bers, seed=self.base_seed)

        rows: List[Dict[str, Any]] = []

        for ber in bers:
            ber = int(ber)
            files = files_per_ber.get(ber, []) or []
            print(f"\n--- BER {ber} ({len(files)} files) ---")
            for p in files:
                try:
                    rmse, rmse_trim5, rmse_q75, n_valid = self._eval_one_file_rmse(p)
                    print(
                        f"    {os.path.basename(p)}: "
                        f"RMSE={rmse:.6f}  TRIM5={rmse_trim5:.6f}  Q75={rmse_q75:.6f}  (n={n_valid})"
                    )
                    rows.append(
                        {
                            "ber": ber,
                            "file": os.path.basename(p),
                            "rmse": float(rmse),
                            "rmse_trim5": float(rmse_trim5),
                            "rmse_q75": float(rmse_q75),
                            "n": int(n_valid),
                        }
                    )
                except Exception as e:
                    print(f"    [ERR] Failed evaluating {os.path.basename(p)}: {e}")
                    traceback.print_exc()
                    continue

        if not rows:
            print("[WARN] No results to save")
            return

        # Save per-file + per-BER
        try:
            import pandas as pd
            df = pd.DataFrame(rows)

            per_file_path = os.path.join(self.out_dir, "eval_per_file.csv")
            df.to_csv(per_file_path, index=False)
            print(f"\n[EVAL] Saved per-file results: {per_file_path}")

            g = df.groupby("ber", as_index=False)
            per_ber = g.agg(
                mean_rmse=("rmse", "mean"),
                std_rmse=("rmse", "std"),
                n=("rmse", "count"),
                min=("rmse", "min"),
                max=("rmse", "max"),

                mean_rmse_trim5=("rmse_trim5", "mean"),
                std_rmse_trim5=("rmse_trim5", "std"),
                min_rmse_trim5=("rmse_trim5", "min"),
                max_rmse_trim5=("rmse_trim5", "max"),

                mean_rmse_q75=("rmse_q75", "mean"),
                std_rmse_q75=("rmse_q75", "std"),
                min_rmse_q75=("rmse_q75", "min"),
                max_rmse_q75=("rmse_q75", "max"),
            )

            print("\n[SUMMARY] Per-BER (RMSE / TRIM5 / Q75):")
            print(per_ber.to_string(index=False))

            per_ber_path = os.path.join(self.out_dir, "eval_per_ber.csv")
            per_ber.to_csv(per_ber_path, index=False)
            print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")

        except Exception as e:
            print(f"[EVAL][ERROR] Failed saving CSV outputs: {e}")
            traceback.print_exc()

        print("\n[EVAL] Evaluation complete")

    # Back-compat aliases
    def run(self) -> None:
        self.evaluate()

    def eval(self) -> None:
        self.evaluate()