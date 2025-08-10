# utils/adjacency_builder.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class AdjacencyConfig:
    """
    Configuration for building inter-layer adjacency (t-1 -> t) for IEEE-754 float32.

    bit_order:
        "msb_first"  -> [0]=sign, [1..8]=exponent (MSB->LSB), [9..31]=fraction (MSB->LSB)
        "lsb_first"  -> [31]=sign, [23..30]=exponent (LSB->MSB), [0..22]=fraction (LSB->MSB)
    add_identity_for_unchanged:
        If True, add identity edges for bits that do not change between t-1 and t.
    bucket_persistence:
        If >0, add bucket_{t-1} -> bucket_t with this weight every step.
    dtype:
        Output dtype for adjacency matrices.
    eps:
        Small numerical epsilon for comparisons.
    """
    bit_order: str = "msb_first"
    add_identity_for_unchanged: bool = True
    bucket_persistence: float = 1.0
    dtype: np.dtype = np.float32
    eps: float = 1e-12


def _index_slices_32bit(order: str) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Return (sign_idx, exponent_indices, fraction_indices) as numpy arrays of positions in [0..31].
    """
    if order not in ("msb_first", "lsb_first"):
        raise ValueError(f"bit_order must be 'msb_first' or 'lsb_first', got {order}")

    if order == "msb_first":
        sign_idx = 0
        exp_idx = np.arange(1, 9)          # 8 bits
        frac_idx = np.arange(9, 32)        # 23 bits
    else:  # lsb_first
        sign_idx = 31
        exp_idx = np.arange(23, 31)        # 23..30 inclusive (8 bits, LSB->MSB)
        frac_idx = np.arange(0, 23)        # 0..22 inclusive (23 bits, LSB->MSB)
    return sign_idx, exp_idx, frac_idx


def _value_weights(order: str) -> Tuple[dict, dict, dict]:
    """
    Build per-subgraph value weights (v_i) ensuring the monotonic properties used by the rules.

    Returns three dicts mapping absolute bit index -> value weight (float).
    - Exponent: weights 2^k within its field (monotone: higher > sum lower).
    - Fraction: weights 2^{-(k+1)} within its field (monotone decreasing).
    - Sign: single bit weight = 1.0.
    """
    sign_idx, exp_idx, frac_idx = _index_slices_32bit(order)

    # Exponent weights
    exp_weights = {}
    if order == "msb_first":
        for k, b in enumerate(exp_idx):
            exp_weights[int(b)] = float(2 ** (len(exp_idx) - 1 - k))
    else:
        for k, b in enumerate(exp_idx):
            exp_weights[int(b)] = float(2 ** k)

    # Fraction (mantissa) weights
    frac_weights = {}
    if order == "msb_first":
        for k, b in enumerate(frac_idx):
            frac_weights[int(b)] = float(2 ** (-(k + 1)))
    else:
        n = len(frac_idx)
        for k, b in enumerate(frac_idx):
            frac_weights[int(b)] = float(2 ** (-(n - k)))

    # Sign weight
    sign_weights = {int(sign_idx): 1.0}
    return sign_weights, exp_weights, frac_weights


def _bucket_indices() -> Tuple[int, int, int]:
    """
    Absolute node indices for buckets in the 35-node layer.
    0..31 are bits, 32=sign_bucket, 33=exp_bucket, 34=frac_bucket
    """
    return 32, 33, 34


def _greedy_pack(lower_vals: List[Tuple[int, float]], target_val: float) -> List[Tuple[int, float]]:
    """
    Choose a subset of (idx, value) from lower_vals whose sum <= target_val, using a greedy
    descending-by-value strategy. Returns the chosen pairs.
    """
    chosen = []
    running = 0.0
    for idx, v in lower_vals:
        if running + v <= target_val:
            chosen.append((idx, v))
            running += v
        if running >= target_val:
            break
    return chosen


def _route_subgraph_transition(
    adj: np.ndarray,
    prev_bits: np.ndarray,
    curr_bits: np.ndarray,
    field_indices: np.ndarray,
    field_weights: dict,
    bucket_prev: int,
    bucket_curr: int,
    cfg: AdjacencyConfig,
):
    """
    Apply Rules 1-3 for one subgraph (exponent or fraction). Mutates adj in place.

    adj: (35,35) inter-layer adjacency for this (t-1 -> t) step.
    prev_bits, curr_bits: (32,) arrays of 0/1.
    field_indices: 1D array of absolute bit indices belonging to this subgraph.
    field_weights: dict bit_idx -> value weight.
    bucket_prev, bucket_curr: absolute bucket indices for t-1 and t layers respectively.
    """
    in_field_prev = prev_bits[field_indices]
    in_field_curr = curr_bits[field_indices]
    one_to_zero = field_indices[(in_field_prev == 1) & (in_field_curr == 0)]
    zero_to_one = field_indices[(in_field_prev == 0) & (in_field_curr == 1)]

    # Rule 1: identity edges for unchanged bits (optional)
    if cfg.add_identity_for_unchanged:
        unchanged = field_indices[in_field_prev == in_field_curr]
        for b in unchanged:
            adj[int(b), int(b)] += 1.0  # bit_{t-1} -> bit_t

    # Quick exits
    if len(one_to_zero) == 0 and len(zero_to_one) == 0:
        # Bucket persistence still applies below
        if cfg.bucket_persistence > 0:
            adj[bucket_prev, bucket_curr] += cfg.bucket_persistence
        return

    w = field_weights

    prev_sum = float(np.sum(in_field_prev * np.array([w[int(b)] for b in field_indices])))
    curr_sum = float(np.sum(in_field_curr * np.array([w[int(b)] for b in field_indices])))

    if curr_sum > prev_sum:
        # Increase: many lower -> one higher + residual from bucket_prev
        L = [(int(i), w[int(i)]) for i in one_to_zero]
        H = [(int(j), w[int(j)]) for j in zero_to_one]
        L_sorted = sorted(L, key=lambda kv: kv[1], reverse=True)
        for j, vj in sorted(H, key=lambda kv: kv[1], reverse=True):
            donors = [(i, vi) for (i, vi) in L_sorted if vi < vj]
            chosen = _greedy_pack(donors, vj)
            used = sum(vi for _, vi in chosen)
            for i, vi in chosen:
                adj[i, j] += vi
            residual = vj - used
            if residual > cfg.eps:
                adj[bucket_prev, j] += residual

    elif curr_sum < prev_sum:
        # Decrease: many higher -> one lower + residual to bucket_curr
        Hprime = [(int(j), w[int(j)]) for j in one_to_zero]   # sources (turned off)
        Lprime = [(int(i), w[int(i)]) for i in zero_to_one]   # targets (turned on)
        H_sorted = sorted(Hprime, key=lambda kv: kv[1], reverse=True)
        for i, vi in sorted(Lprime, key=lambda kv: kv[1], reverse=True):
            sources = [(j, vj) for (j, vj) in H_sorted if vj > vi]
            chosen = _greedy_pack(sources, vi)
            used = sum(vj for _, vj in chosen)
            for j, vj in chosen:
                adj[j, i] += vj
            residual = vi - used
            if residual > cfg.eps:
                adj[i, bucket_curr] += residual
    else:
        # Same total value, redistribution only
        L = [(int(i), w[int(i)]) for i in one_to_zero]
        H = [(int(j), w[int(j)]) for j in zero_to_one]
        L_sorted = sorted(L, key=lambda kv: kv[1], reverse=True)
        for j, vj in sorted(H, key=lambda kv: kv[1], reverse=True):
            donors = [(i, vi) for (i, vi) in L_sorted if vi <= vj]
            chosen = _greedy_pack(donors, vj)
            for i, vi in chosen:
                adj[i, j] += vi

    # Bucket persistence
    if cfg.bucket_persistence > 0:
        adj[bucket_prev, bucket_curr] += cfg.bucket_persistence


def _route_sign_transition(
    adj: np.ndarray,
    prev_bits: np.ndarray,
    curr_bits: np.ndarray,
    sign_idx: int,
    sign_bucket_prev: int,
    sign_bucket_curr: int,
    cfg: AdjacencyConfig,
):
    prev = int(prev_bits[sign_idx])
    curr = int(curr_bits[sign_idx])
    if cfg.add_identity_for_unchanged and prev == curr:
        adj[sign_idx, sign_idx] += 1.0
    if prev != curr:
        # draw s_{t-1} -> sign_bucket_t, and sign_bucket_{t-1} -> s_t
        adj[sign_idx, sign_bucket_curr] += 1.0
        adj[sign_bucket_prev, sign_idx] += 1.0
    # Bucket persistence
    if cfg.bucket_persistence > 0:
        adj[sign_bucket_prev, sign_bucket_curr] += cfg.bucket_persistence


def build_interlayer_adjacency_single(
    bits_tminus1: np.ndarray,
    bits_t: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
    Build a single (35,35) inter-layer adjacency from time t-1 to t.

    bits_tminus1, bits_t: shape (32,), values in {0,1} or floats in [0,1] (thresholded at >0.5)
    returns: A (35,35) adjacency where rows index t-1 nodes and columns index t nodes.
    """
    bits_tminus1 = (np.asarray(bits_tminus1).reshape(-1) > 0.5).astype(np.int8)
    bits_t       = (np.asarray(bits_t).reshape(-1)       > 0.5).astype(np.int8)
    if bits_tminus1.shape[0] != 32 or bits_t.shape[0] != 32:
        raise ValueError("bits_tminus1 and bits_t must be shape (32,)")

    # Prepare indices and weights
    sign_idx, exp_idx, frac_idx = _index_slices_32bit(cfg.bit_order)
    sign_w, exp_w, frac_w = _value_weights(cfg.bit_order)
    sb, eb, fb = _bucket_indices()

    # Initialize adjacency
    adj = np.zeros((35, 35), dtype=cfg.dtype)

    # Route sign
    _route_sign_transition(adj, bits_tminus1, bits_t, sign_idx, sb, sb, cfg)

    # Route exponent
    _route_subgraph_transition(
        adj, bits_tminus1, bits_t, exp_idx, exp_w, bucket_prev=eb, bucket_curr=eb, cfg=cfg
    )

    # Route fraction
    _route_subgraph_transition(
        adj, bits_tminus1, bits_t, frac_idx, frac_w, bucket_prev=fb, bucket_curr=fb, cfg=cfg
    )

    return adj


def build_interlayer_adjacency_sequence(
    bits_seq: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
    Build inter-layer adjacency for a sequence of bits.

    bits_seq: (T, 32) array of {0,1} or floats in [0,1] (thresholded at >0.5)
    returns: (T-1, 35, 35)
    """
    bits_seq = np.asarray(bits_seq)
    if bits_seq.ndim != 2 or bits_seq.shape[1] != 32:
        raise ValueError("bits_seq must be shape (T, 32)")

    T = bits_seq.shape[0]
    out = np.zeros((T - 1, 35, 35), dtype=cfg.dtype)
    for t in range(T - 1):
        out[t] = build_interlayer_adjacency_single(bits_seq[t], bits_seq[t + 1], cfg)
    return out


def build_batch_interlayer_adjacency(
    bits_batch: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
    Build inter-layer adjacency for a batch of sequences.

    bits_batch: (B, T, 32) array of {0,1} or floats in [0,1] (thresholded at >0.5)
    returns: (B, T-1, 35, 35)
    """
    bits_batch = np.asarray(bits_batch)
    if bits_batch.ndim != 3 or bits_batch.shape[2] != 32:
        raise ValueError("bits_batch must be shape (B, T, 32)")

    B, T, _ = bits_batch.shape
    out = np.zeros((B, T - 1, 35, 35), dtype=cfg.dtype)
    for b in range(B):
        out[b] = build_interlayer_adjacency_sequence(bits_batch[b], cfg)
    return out


# -------------------------------------------------------------------------
# Convenience entry point (what exp1_run.py imports)
# -------------------------------------------------------------------------
def build_interlayer_adjacency(
    bits: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
    Compatibility wrapper.

    Accepts:
      - (B, T, 32) -> returns (B, T-1, 35, 35)
      - (T, 32)    -> returns (1, T-1, 35, 35)  (batch dimension=1)

    Bits may be {0,1} or floats in [0,1]; values are thresholded at >0.5.
    """
    arr = np.asarray(bits)
    if arr.ndim == 3 and arr.shape[-1] == 32:
        return build_batch_interlayer_adjacency(arr, cfg)
    if arr.ndim == 2 and arr.shape[-1] == 32:
        return build_interlayer_adjacency_sequence(arr, cfg)[None, ...]
    raise ValueError(f"Expected (B,T,32) or (T,32); got shape {arr.shape}")


__all__ = [
    "AdjacencyConfig",
    "build_interlayer_adjacency",
    "build_batch_interlayer_adjacency",
    "build_interlayer_adjacency_sequence",
    "build_interlayer_adjacency_single",
]
