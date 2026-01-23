#!/usr/bin/env python3
"""
experiments/exp_evaluation/evaluator.py
----------------------------------------------------------------------
Model evaluation with stratified sampling.

DROP-IN (updated 2026-01-21)

Fixes:
1) CRITICAL FIX (RMSE path shape bug):
   - Previous RMSE accumulator could convert an entire (T,32) window into a
     1056-length vector (T*32) and then compare against a 32-length vector,
     causing: "Dimensions must be equal, but are 1056 and 32".
   - We now ALWAYS center-slice to (B,32) before bits->float conversion.

2) CRITICAL FIX (AoO / Superwindow double-pack during EVAL):
   - Some pipelines (esp. AoO) already return AoO-packed windows (T = rf * ao_k).
   - Evaluator previously called SuperwindowPacker again, multiplying T twice.
   - We now use model_expected_T as authoritative and pack at most once.

3) Standardizes model calling to named inputs:
      {"x_in": X, "adj_in": A}  or {"x_in": X}

Outputs:
  - eval_per_file.csv
  - eval_per_ber.csv

Schema:
  A) BCE + bit_acc:
     columns include: ber, mean_bce, std_bce, count_bce, mean_acc, std_acc, count_acc
  B) RMSE:
     columns include: ber, mean_rmse, std_rmse, n, min, max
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
        for k in ("recon", "reconstruction", "x_hat", "y_hat", "logits", "probs"):
            v = pred.get(k, None)
            if isinstance(v, tf.Tensor):
                return v
        for v in pred.values():
            if isinstance(v, tf.Tensor):
                return v
    raise ValueError(f"[EVAL][ERROR] Could not extract recon tensor from model output type={type(pred)}")


def _is_probabilistic_bits_tensor(x: tf.Tensor) -> bool:
    """
    Heuristic: treat as probabilistic bits if last dim is 32 and values are mostly in [0,1].
    """
    try:
        if x.shape.rank is None:
            return False
        if x.shape.rank < 2:
            return False
        if x.shape[-1] != 32:
            return False
        # value-range check (cheap)
        mn = tf.reduce_min(x)
        mx = tf.reduce_max(x)
        return bool((mn >= -0.25) and (mx <= 1.25))
    except Exception:
        return False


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
    # tensor_to_float is your repo helper (rounds internally)
    y = tensor_to_float(bits_32)
    # Normalize to (B,)
    y = tf.reshape(y, [-1])
    return y


def _infer_eval_mode(config: dict) -> str:
    """
    Decide whether to evaluate using BCE+bit_acc or RMSE (decoded float).

    Rule:
      - If recon_type indicates BCE/CE -> "bce_acc"
      - Else (mse/mae/unknown) -> "rmse"

    This matches your exp0 loss sweep expectation (mse wants RMSE reporting),
    while still supporting newer bit-probability evaluation.
    """
    recon_type = _infer_str(
        config,
        paths=[
            ("loss_cfg", "recon_type"),
            ("losses", "recon_type"),
            ("loss", "recon_type"),
            ("recon_type",),
        ],
        default="",
    ).strip().lower()

    if recon_type in ("bce", "binary_crossentropy", "xent", "crossentropy", "ce"):
        return "bce_acc"
    # default for mse/mae/huber/unknown:
    return "rmse"


class Evaluator:
    """Handles model evaluation."""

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

        # Bootstrap options (optional)
        self.bootstrap_repeats = int(eval_cfg.get("bootstrap_repeats", 1))
        self.bootstrap_seed_stride = int(eval_cfg.get("bootstrap_seed_stride", 1000))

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

        # Decide eval mode
        self.eval_mode = _infer_eval_mode(config)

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
    # BCE + bit_acc metrics
    # --------------------------

    @tf.function
    def _batch_bce_and_acc(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Returns (sum_bce, sum_correct, n_bits) for the batch.
        """
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        bce_elem = tf.keras.backend.binary_crossentropy(y_true, y_pred)  # elementwise
        sum_bce = tf.reduce_sum(bce_elem)

        y_hat = tf.cast(y_pred > 0.5, tf.float32)
        sum_correct = tf.reduce_sum(tf.cast(tf.equal(y_hat, y_true), tf.float32))

        n_bits = tf.cast(tf.size(bce_elem), tf.float32)
        return sum_bce, sum_correct, n_bits

    # --------------------------
    # RMSE accumulators
    # --------------------------

    @tf.function
    def _batch_rmse_accumulators(self, y_true_bits: tf.Tensor, y_pred_any: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Return (sum_sq, n_valid) comparing decoded center-floats.

        CRITICAL:
          y_true_bits must be center-sliced to (B,32) before conversion
          y_pred_any may be bits/logits (B,32) or (B,T,32), or float (B,1)/(B,)
        """
        # Center-slice true bits to (B,32)
        y_true_bits = _center_slice_bits(y_true_bits)
        y_true_bits = tf.cast(y_true_bits, tf.float32)
        y_true_f = _bits_to_center_float(y_true_bits)  # (B,)

        # Convert predictions to floats
        yp = y_pred_any
        yp_rank = yp.shape.rank

        # If pred already float-like
        if yp_rank == 1:
            mu = tf.cast(yp, tf.float32)
        elif yp_rank == 2 and (yp.shape[-1] == 1):
            mu = tf.reshape(tf.cast(yp, tf.float32), [-1])
        elif yp_rank == 3 and (yp.shape[-1] == 1):
            t = tf.shape(yp)[1]
            c = t // 2
            mu = tf.reshape(tf.cast(yp[:, c, :], tf.float32), [-1])
        else:
            # Treat as bits/logits; center-slice to (B,32) then bits->float
            yp_bits = _center_slice_bits(yp)
            yp_bits = tf.cast(yp_bits, tf.float32)
            mu = _bits_to_center_float(yp_bits)

        # Valid mask
        mu_valid = tf.math.is_finite(mu) & tf.math.is_finite(y_true_f)
        mu_v = tf.boolean_mask(mu, mu_valid)
        yt_v = tf.boolean_mask(y_true_f, mu_valid)

        diff = mu_v - yt_v
        sum_sq = tf.reduce_sum(tf.square(diff))
        n_valid = tf.cast(tf.size(diff), tf.float32)
        return sum_sq, n_valid

    # --------------------------
    # File eval
    # --------------------------

    def _eval_one_file_bce(self, noise_path: str) -> Tuple[float, float, int]:
        """
        Returns: (bce_mean, acc_mean, n_bits)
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
            return float("nan"), float("nan"), 0

        sum_bce = 0.0
        sum_correct = 0.0
        sum_bits = 0.0

        bs = max(1, int(self.eval_batch_size))
        for i in range(0, n, bs):
            Xb = X[i:i + bs]
            Yb = Y[i:i + bs]
            Ab = A[i:i + bs] if A is not None else None

            inputs = self._make_inputs(Xb, Ab)
            pred = self.vae(inputs, training=False)
            recon = _extract_recon(pred)

            # If recon is windowed, compare windowed; if center-only, center-slice Y
            if recon.shape.rank == 2 and recon.shape[-1] == 32:
                Yb_use = _center_slice_bits(tf.convert_to_tensor(Yb, tf.float32))
            else:
                Yb_use = tf.convert_to_tensor(Yb, tf.float32)

            recon = _maybe_sigmoid_bits(tf.cast(recon, tf.float32))

            sb, sc, nb = self._batch_bce_and_acc(tf.cast(Yb_use, tf.float32), recon)
            sum_bce += float(sb.numpy())
            sum_correct += float(sc.numpy())
            sum_bits += float(nb.numpy())

        if sum_bits <= 0:
            return float("nan"), float("nan"), 0

        return float(sum_bce / sum_bits), float(sum_correct / sum_bits), int(sum_bits)

    def _eval_one_file_rmse(self, noise_path: str) -> Tuple[float, int]:
        """
        Returns: (rmse, n_valid)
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
            return float("nan"), 0

        sum_sq = 0.0
        n_valid = 0.0

        bs = max(1, int(self.eval_batch_size))
        for i in range(0, n, bs):
            Xb = X[i:i + bs]
            Yb = Y[i:i + bs]
            Ab = A[i:i + bs] if A is not None else None

            inputs = self._make_inputs(Xb, Ab)
            pred = self.vae(inputs, training=False)
            recon = _extract_recon(pred)

            ss, nv = self._batch_rmse_accumulators(
                tf.convert_to_tensor(Yb, tf.float32),
                tf.cast(recon, tf.float32),
            )
            sum_sq += float(ss.numpy())
            n_valid += float(nv.numpy())

        if n_valid <= 0:
            return float("nan"), 0

        rmse = math.sqrt(sum_sq / n_valid)
        return float(rmse), int(n_valid)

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

        print(f"[EVAL] Eval mode: {self.eval_mode}")
        print(f"[EVAL] Stratified sampling: {self.n_per_ber} files/BER (seed={self.base_seed})")

        files_per_ber = self._select_eval_files_per_ber(bers, seed=self.base_seed)

        rows: List[Dict[str, Any]] = []

        for ber in bers:
            ber = int(ber)
            files = files_per_ber.get(ber, []) or []
            print(f"\n--- BER {ber} ({len(files)} files) ---")
            for p in files:
                try:
                    if self.eval_mode == "bce_acc":
                        bce, acc, n_bits = self._eval_one_file_bce(p)
                        print(f"    {os.path.basename(p)}: BCE={bce:.6f}  bit_acc={acc:.4f}  (bits={n_bits})")
                        rows.append(
                            {
                                "ber": ber,
                                "file": os.path.basename(p),
                                "bce": float(bce),
                                "bit_acc": float(acc),
                                "n_bits": int(n_bits),
                            }
                        )
                    else:
                        rmse, n_valid = self._eval_one_file_rmse(p)
                        print(f"    {os.path.basename(p)}: RMSE={rmse:.6f}  (n={n_valid})")
                        rows.append(
                            {
                                "ber": ber,
                                "file": os.path.basename(p),
                                "rmse": float(rmse),
                                "n": int(n_valid),
                            }
                        )
                except Exception as e:
                    print(f"    [ERR] Failed evaluating {os.path.basename(p)}: {e}")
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

            if self.eval_mode == "bce_acc":
                g = df.groupby("ber", as_index=False)
                per_ber = g.agg(
                    mean_bce=("bce", "mean"),
                    std_bce=("bce", "std"),
                    count_bce=("bce", "count"),
                    mean_acc=("bit_acc", "mean"),
                    std_acc=("bit_acc", "std"),
                    count_acc=("bit_acc", "count"),
                )
                print("\n[SUMMARY] Per-BER (BCE + bit_acc):")
                print(per_ber.to_string(index=False))
                per_ber_path = os.path.join(self.out_dir, "eval_per_ber.csv")
                per_ber.to_csv(per_ber_path, index=False)
                print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")
            else:
                g = df.groupby("ber", as_index=False)
                per_ber = g.agg(
                    mean_rmse=("rmse", "mean"),
                    std_rmse=("rmse", "std"),
                    n=("rmse", "count"),
                    min=("rmse", "min"),
                    max=("rmse", "max"),
                )
                print("\n[SUMMARY] Per-BER (RMSE):")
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
