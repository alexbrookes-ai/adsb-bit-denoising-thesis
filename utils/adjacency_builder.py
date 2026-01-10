# utils/adjacency_builder.py
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List


@dataclass
class AdjacencyConfig:
    """
    Configuration for building inter-layer adjacency (t-1 -> t).

    Two supported input “node layouts”:

    (A) IEEE-754 bit layout (classic):
        Input bits shape: (T,32) or (B,T,32)
        Output adjacency: (T-1,35,35) or (B,T-1,35,35)
        Nodes: 0..31 are bits, 32=sign_bucket, 33=exp_bucket, 34=frac_bucket

    (B) Word-node layout (NEW):
        Input bits shape: (T,N,8) or (B,T,N,8) OR packed (T,N*8) / (B,T,N*8)
        Output adjacency: (T-1,N,N) or (B,T-1,N,N)
        Nodes: N “word nodes”, each represented by 8 bits.

    bit_order:
        For IEEE-754:
          "msb_first"  -> [0]=sign, [1..8]=exponent (MSB->LSB), [9..31]=fraction (MSB->LSB)
          "lsb_first"  -> [31]=sign, [23..30]=exponent (LSB->MSB), [0..22]=fraction (LSB->MSB)
        For word-nodes (8-bit words):
          Controls bit significance when converting an 8-bit word to an int:
          - msb_first: first bit is MSB
          - lsb_first: first bit is LSB

    add_identity_for_unchanged:
        IEEE mode: add identity edges for bits that do not change between t-1 and t.
        Word mode: add identity edges for words that do not change between t-1 and t.

    bucket_persistence:
        IEEE mode: add bucket_{t-1} -> bucket_t with this weight every step.
        Word mode: if >0, add identity persistence (i->i) with this extra weight each step.
                 (There are no separate “bucket” nodes in word mode.)

    wordnode_coupling_mode (Word mode only):
        - "none":               diagonal-only (legacy behavior)
        - "changed_to_changed": only changed nodes send to changed nodes (off-diagonal)
        - "all_to_changed":     all nodes send to changed nodes (off-diagonal)

    wordnode_coupling_alpha (Word mode only):
        Total off-diagonal mass *per changed target node* to distribute across allowed sources.
        The mass is evenly split across allowed sources (excluding self).

    dtype:
        Output dtype for adjacency matrices.

    eps:
        Small numerical epsilon for comparisons.
    """
    bit_order: str = "msb_first"
    add_identity_for_unchanged: bool = True
    bucket_persistence: float = 1.0
    # --- NEW (word-node coupling) ---
    wordnode_coupling_mode: str = "changed_to_changed"
    wordnode_coupling_alpha: float = 0.1
    # -------------------------------
    dtype: np.dtype = np.float32
    eps: float = 1e-12


# =============================================================================
# IEEE-754 (32-bit) adjacency (original behavior)
# =============================================================================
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
        adj[sign_idx, sign_bucket_curr] += 1.0
        adj[sign_bucket_prev, sign_idx] += 1.0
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

    sign_idx, exp_idx, frac_idx = _index_slices_32bit(cfg.bit_order)
    _, exp_w, frac_w = _value_weights(cfg.bit_order)
    sb, eb, fb = _bucket_indices()

    adj = np.zeros((35, 35), dtype=cfg.dtype)

    _route_sign_transition(adj, bits_tminus1, bits_t, sign_idx, sb, sb, cfg)
    _route_subgraph_transition(adj, bits_tminus1, bits_t, exp_idx, exp_w, bucket_prev=eb, bucket_curr=eb, cfg=cfg)
    _route_subgraph_transition(adj, bits_tminus1, bits_t, frac_idx, frac_w, bucket_prev=fb, bucket_curr=fb, cfg=cfg)

    return adj


def build_interlayer_adjacency_sequence(
    bits_seq: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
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


# =============================================================================
# Word-node adjacency (NEW)
# =============================================================================
def _to_word_ints(bits_8: np.ndarray, order: str) -> np.ndarray:
    """
    bits_8: (..., 8) in {0,1} or floats; returns uint8 ints with bit significance per order.
    """
    b = (np.asarray(bits_8) > 0.5).astype(np.uint8)
    if b.shape[-1] != 8:
        raise ValueError(f"_to_word_ints expected last dim=8, got {b.shape}")

    if order not in ("msb_first", "lsb_first"):
        raise ValueError(f"bit_order must be 'msb_first' or 'lsb_first', got {order}")

    if order == "msb_first":
        weights = (1 << np.arange(7, -1, -1, dtype=np.uint8))
    else:
        weights = (1 << np.arange(0, 8, dtype=np.uint8))

    # safe upcast for multiply
    return np.sum(b.astype(np.uint16) * weights.astype(np.uint16), axis=-1).astype(np.uint8)


def _ensure_wordnode_view(arr: np.ndarray) -> np.ndarray:
    """
    Accepts:
      - (B,T,N,8) or (T,N,8)
      - packed (B,T,N*8) or (T,N*8)  (interpreted as N words of 8 bits)
    Returns:
      - (B,T,N,8)
    """
    a = np.asarray(arr)
    if a.ndim == 4 and a.shape[-1] == 8:
        # (B,T,N,8)
        return a
    if a.ndim == 3 and a.shape[-1] == 8:
        # (T,N,8) -> add batch
        return a[None, ...]
    if a.ndim == 3 and (a.shape[-1] % 8 == 0) and a.shape[-1] != 32:
        # (B,T,N*8) packed
        B, T, D = a.shape
        N = D // 8
        return a.reshape(B, T, N, 8)
    if a.ndim == 2 and (a.shape[-1] % 8 == 0) and a.shape[-1] != 32:
        # (T,N*8) packed
        T, D = a.shape
        N = D // 8
        return a.reshape(1, T, N, 8)
    raise ValueError(f"Expected word-node shapes (B,T,N,8)/(T,N,8) or packed (B,T,N*8)/(T,N*8); got {a.shape}")


def build_wordnode_adjacency(
    bits_words: np.ndarray,
    cfg: AdjacencyConfig = AdjacencyConfig(),
) -> np.ndarray:
    """
    Build inter-layer adjacency for word-node sequences.

    Input:
      bits_words:
        - (B,T,N,8) or (T,N,8)
        - OR packed (B,T,N*8) / (T,N*8)

    Output:
      - (B,T-1,N,N)

    Base rule (always):
      - start with identity edges i->i = 1.0 each step

    Optional boosts:
      - if cfg.add_identity_for_unchanged: unchanged words get +1.0 on diagonal
      - if cfg.bucket_persistence > 0: diagonal gets +bucket_persistence each step

    Optional coupling (NEW; makes it a real graph, not just per-node scaling):
      cfg.wordnode_coupling_mode:
        - "none":               no off-diagonal edges
        - "changed_to_changed": changed nodes send to changed nodes (excluding self)
        - "all_to_changed":     all nodes send to changed nodes (excluding self)

      cfg.wordnode_coupling_alpha:
        For each changed target j, distribute total mass alpha evenly across allowed sources i!=j:
          A[i, j] += alpha / K   (K = number of allowed sources for that target)
    """
    bw = _ensure_wordnode_view(bits_words)  # (B,T,N,8)
    B, T, N, _ = bw.shape
    if T < 2:
        raise ValueError(f"Need T>=2 to build inter-layer adjacency; got T={T}")

    out = np.zeros((B, T - 1, N, N), dtype=cfg.dtype)

    # word ints: (B,T,N)
    w = _to_word_ints(bw, order=cfg.bit_order)

    mode = (cfg.wordnode_coupling_mode or "none").lower().strip()
    alpha = float(cfg.wordnode_coupling_alpha)

    for b in range(B):
        for t in range(T - 1):
            prev = w[b, t]     # (N,)
            curr = w[b, t + 1] # (N,)
            same = (prev == curr)
            changed = ~same

            A = out[b, t]

            # Base identity
            np.fill_diagonal(A, 1.0)

            # Optional unchanged boost
            if cfg.add_identity_for_unchanged:
                idx = np.where(same)[0]
                if idx.size:
                    A[idx, idx] += 1.0

            # Optional persistence boost (diagonal)
            if cfg.bucket_persistence > 0:
                np.fill_diagonal(A, np.diag(A) + cfg.bucket_persistence)

            # Optional off-diagonal coupling (the important part)
            if alpha > 0 and mode != "none" and N > 1:
                tgt_idx = np.where(changed)[0]
                if tgt_idx.size:
                    if mode == "all_to_changed":
                        src_all = np.arange(N)
                        for j in tgt_idx:
                            src = src_all[src_all != j]
                            K = int(src.size)
                            if K > 0:
                                A[src, j] += (alpha / K)
                    elif mode == "changed_to_changed":
                        src_changed = np.where(changed)[0]
                        for j in tgt_idx:
                            src = src_changed[src_changed != j]
                            K = int(src.size)
                            if K > 0:
                                A[src, j] += (alpha / K)
                    else:
                        raise ValueError(
                            f"Unknown wordnode_coupling_mode '{cfg.wordnode_coupling_mode}'. "
                            f"Expected 'none', 'changed_to_changed', or 'all_to_changed'."
                        )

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

    IEEE mode:
      - (B, T, 32) -> returns (B, T-1, 35, 35)
      - (T, 32)    -> returns (1, T-1, 35, 35)

    Word-node mode (NEW):
      - (B, T, N, 8) -> returns (B, T-1, N, N)
      - (T, N, 8)    -> returns (1, T-1, N, N)
      - packed (B, T, N*8) -> returns (B, T-1, N, N)  (only when N*8 != 32)
      - packed (T, N*8)    -> returns (1, T-1, N, N)  (only when N*8 != 32)

    Bits may be {0,1} or floats in [0,1]; values are thresholded at >0.5.
    """
    arr = np.asarray(bits)

    # IEEE fast path
    if arr.ndim == 3 and arr.shape[-1] == 32:
        return build_batch_interlayer_adjacency(arr, cfg)
    if arr.ndim == 2 and arr.shape[-1] == 32:
        return build_interlayer_adjacency_sequence(arr, cfg)[None, ...]

    # Word-node path
    return build_wordnode_adjacency(arr, cfg)


__all__ = [
    "AdjacencyConfig",
    "build_interlayer_adjacency",
    "build_batch_interlayer_adjacency",
    "build_interlayer_adjacency_sequence",
    "build_interlayer_adjacency_single",
    "build_wordnode_adjacency",
]
