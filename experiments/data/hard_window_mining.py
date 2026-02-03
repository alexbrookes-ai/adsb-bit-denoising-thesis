#!/usr/bin/env python3
"""
experiments/data/hard_window_mining.py
----------------------------------------------------------------------

Hard-window mining utilities for trajectory-window training.

Core idea:
- Sample K candidate windows (per BER turn / per trajectory chunk).
- Score each candidate window by per-window reconstruction error:
    - MSE  (default)
    - Huber (recommended if outliers exist)
- Select N hardest (or top fraction) and return their indices.

This module is intentionally model-agnostic:
- It does NOT call tf / keras models.
- It operates on already-prepared (X, Y, [pred]) arrays.

The trainer is responsible for:
- choosing candidates (K sampling),
- obtaining predictions (y_pred) for scoring,
- calling mine_hard_examples(...),
- forming the training minibatch(es) from selected windows.

DROP-IN (updated 2026-02-02)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


# -----------------------------------------------------------------------------
# Config container (optional convenience)
# -----------------------------------------------------------------------------

@dataclass
class HardMiningConfig:
    k_candidates: int = 256
    n_selected: int = 64            # if <=0, uses hard_frac instead
    hard_frac: float = 0.25         # used when n_selected <=0
    score_loss: str = "huber"       # "mse" | "huber"
    huber_delta: float = 1.0
    ignore_top_frac: float = 0.0    # e.g. 0.01 ignores the top 1% worst windows
    seed: int = 1337


def _safe_float(x: Any, default: float) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def _safe_int(x: Any, default: int) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)


def _normalize_loss_name(name: Any) -> str:
    if not isinstance(name, str):
        return "mse"
    s = name.strip().lower()
    if s in ("huber", "smooth_l1", "smoothl1"):
        return "huber"
    if s in ("mse", "l2", "sq", "squared"):
        return "mse"
    return s


def _huber_per_element(err: np.ndarray, delta: float) -> np.ndarray:
    """
    Elementwise huber on error (y_pred - y_true), not on absolute.
    huber(e) = 0.5*e^2 if |e| <= d else d*(|e| - 0.5*d)
    """
    d = float(delta)
    if d <= 0.0:
        # delta<=0 makes no sense; fall back to MSE-like quadratic
        return 0.5 * (err ** 2)
    ae = np.abs(err)
    quad = np.minimum(ae, d)
    lin = ae - quad
    return 0.5 * (quad ** 2) + d * lin


def score_windows(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    score_loss: str = "mse",
    huber_delta: float = 1.0,
    reduce: str = "mean",
    nan_to: Optional[float] = None,
) -> np.ndarray:
    """
    Compute a scalar score per window.

    Inputs:
      y_true: (B, ...) array
      y_pred: (B, ...) array

    Returns:
      scores: (B,) float array. Higher = worse.

    Non-finite handling:
      - If nan_to is None: non-finite scores become +inf (so they get selected as "hard")
      - Else: non-finite scores are replaced with nan_to
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)

    if yt.shape != yp.shape:
        raise ValueError(
            f"[HARD_MINING][ERROR] y_true and y_pred shape mismatch: {yt.shape} vs {yp.shape}"
        )

    loss = _normalize_loss_name(score_loss)
    err = (yp - yt).astype(np.float32)

    if loss == "huber":
        per_elem = _huber_per_element(err, delta=float(huber_delta))
    elif loss == "mse":
        per_elem = err ** 2
    else:
        raise ValueError(
            f"[HARD_MINING][ERROR] Unsupported score_loss='{score_loss}'. Use 'mse' or 'huber'."
        )

    # reduce across non-batch dims
    if per_elem.ndim == 1:
        per_win = per_elem
    else:
        axes = tuple(range(1, per_elem.ndim))
        r = str(reduce).strip().lower()
        if r == "mean":
            per_win = per_elem.mean(axis=axes)
        elif r == "sum":
            per_win = per_elem.sum(axis=axes)
        else:
            raise ValueError(
                f"[HARD_MINING][ERROR] Unsupported reduce='{reduce}'. Use 'mean' or 'sum'."
            )

    scores = np.asarray(per_win, dtype=np.float32)

    # Non-finite guard
    bad = ~np.isfinite(scores)
    if np.any(bad):
        fill = float("inf") if nan_to is None else float(nan_to)
        scores = scores.copy()
        scores[bad] = fill

    return scores


def select_hard_indices(
    scores: np.ndarray,
    *,
    n_selected: int,
    hard_frac: float,
    ignore_top_frac: float = 0.0,
) -> np.ndarray:
    """
    Select indices of the "hardest" windows (largest scores).

    - If n_selected > 0: selects exactly n_selected (capped to [1, B]).
    - Else: selects ceil(hard_frac * B) (capped to [1, B]).
    - If ignore_top_frac > 0: first drop the worst ceil(ignore_top_frac * B) windows,
      then select from the remainder. (Helps avoid extreme outliers.)
    """
    s = np.asarray(scores, dtype=np.float32)
    if s.ndim != 1:
        raise ValueError(f"[HARD_MINING][ERROR] scores must be 1D. got shape={s.shape}")

    B = int(s.shape[0])
    if B <= 0:
        return np.zeros((0,), dtype=np.int64)

    # Optional: ignore very worst outliers
    keep_mask = np.ones((B,), dtype=bool)
    ig = float(ignore_top_frac)
    if ig > 0.0:
        ig = max(0.0, min(0.95, ig))
        n_ignore = int(np.ceil(ig * B))
        if 0 < n_ignore < B:
            worst_first = np.argsort(-s)  # worst -> best
            drop = worst_first[:n_ignore]
            keep_mask[drop] = False

    kept = np.where(keep_mask)[0].astype(np.int64)
    if kept.size == 0:
        kept = np.arange(B, dtype=np.int64)

    # How many to pick?
    if int(n_selected) > 0:
        n_pick = int(n_selected)
    else:
        hf = max(0.0, min(1.0, float(hard_frac)))
        n_pick = int(np.ceil(hf * kept.size))

    n_pick = max(1, min(n_pick, kept.size))

    # Pick top n_pick by score among kept
    s_kept = s[kept]

    if n_pick == kept.size:
        idx_local = np.argsort(-s_kept)
    else:
        part = np.argpartition(-s_kept, kth=n_pick - 1)[:n_pick]
        idx_local = part[np.argsort(-s_kept[part])]

    return kept[idx_local].astype(np.int64)


def mine_hard_examples(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_selected: int = 64,
    hard_frac: float = 0.25,
    score_loss: str = "huber",
    huber_delta: float = 1.0,
    ignore_top_frac: float = 0.0,
    reduce: str = "mean",
    nan_to: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience wrapper:
      - compute scores per window
      - select hard indices

    Returns:
      hard_idx: (N,) int64 indices into batch dimension
      scores:   (B,) float32 scores for all candidates
    """
    scores = score_windows(
        y_true=y_true,
        y_pred=y_pred,
        score_loss=score_loss,
        huber_delta=huber_delta,
        reduce=reduce,
        nan_to=nan_to,
    )
    hard_idx = select_hard_indices(
        scores,
        n_selected=int(n_selected),
        hard_frac=float(hard_frac),
        ignore_top_frac=float(ignore_top_frac),
    )
    return hard_idx, scores


def sample_candidate_indices(
    total_windows: int,
    k_candidates: int,
    *,
    rng: Optional[np.random.RandomState] = None,
    seed: Optional[int] = None,
    replace: bool = False,
) -> np.ndarray:
    """
    Utility: sample K candidate indices from [0, total_windows).

    - If replace=False and K >= total_windows -> returns all windows.
    - If rng is None, uses RandomState(seed if provided else 1337).
    """
    n = int(total_windows)
    k = int(k_candidates)

    if n <= 0 or k <= 0:
        return np.zeros((0,), dtype=np.int64)

    if (not replace) and k >= n:
        return np.arange(n, dtype=np.int64)

    if rng is None:
        rng = np.random.RandomState(1337 if seed is None else int(seed))

    idx = rng.choice(n, size=k, replace=bool(replace))
    return np.asarray(idx, dtype=np.int64)


def parse_hard_mining_config(config: Dict[str, Any]) -> HardMiningConfig:
    """
    Pull defaults from config['training']['hard_mining'] if present.
    """
    hm: Dict[str, Any] = {}
    try:
        tr = config.get("training", {}) or {}
        hm = tr.get("hard_mining", {}) or {}
        if not isinstance(hm, dict):
            hm = {}
    except Exception:
        hm = {}

    return HardMiningConfig(
        k_candidates=_safe_int(hm.get("k_candidates", 256), 256),
        n_selected=_safe_int(hm.get("n_selected", 64), 64),
        hard_frac=_safe_float(hm.get("hard_frac", 0.25), 0.25),
        score_loss=str(hm.get("score_loss", "huber")),
        huber_delta=_safe_float(hm.get("huber_delta", 1.0), 1.0),
        ignore_top_frac=_safe_float(hm.get("ignore_top_frac", 0.0), 0.0),
        seed=_safe_int(hm.get("seed", config.get("seed", 1337)), 1337),
    )
