# models/gnn_blocks.py
from itertools import count
from typing import Any, Dict, Optional

from keras import layers, ops


# -----------------------------------------------------------------------------
# Small utility layers
# -----------------------------------------------------------------------------
class NodeEmbedding(layers.Layer):
    """
    Trainable per-node embedding for N nodes.

    - If num_nodes is an int: creates a (N, D) table and tiles to (B, T, N, D).
    - If num_nodes is None: creates a (max_nodes, D) table and slices first N at call-time
      where N is inferred from the reference tensor (typically adjacency with shape (..., N, N)).

    Input is used only to read (B, T, N).
    Output shape: (B, T, N, D).
    """
    def __init__(
        self,
        num_nodes: Optional[int],
        emb_dim: int,
        *,
        max_nodes: int = 64,
        name="node_emb",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.num_nodes = None if num_nodes is None else int(num_nodes)
        self.emb_dim = int(emb_dim)
        self.max_nodes = int(max_nodes)

    def build(self, input_shape):
        # If dynamic, build a larger table and slice at call().
        table_n = self.num_nodes if self.num_nodes is not None else self.max_nodes
        if table_n <= 0:
            raise ValueError(f"{self.name}: table_n must be >0, got {table_n}")
        self.table = self.add_weight(
            name="table",
            shape=(table_n, self.emb_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, ref):
        # ref is usually adjacency: (B, T, N, N) OR anything with (B, T, ...)
        b = ops.shape(ref)[0]
        t = ops.shape(ref)[1]

        if self.num_nodes is not None:
            n = self.num_nodes
        else:
            # Infer N from ref: prefer last dim if it's an (.., N, N) adjacency.
            # Fallback: if not available, use max_nodes.
            ref_shape = ops.shape(ref)
            # If rank>=4 and last two dims equal, treat as adjacency.
            # ops.shape returns dynamic; compare by construction: just take last dim.
            n = ref_shape[-1]
            # Safety clip to table size
            n = ops.minimum(n, ops.shape(self.table)[0])

        # Slice table to N
        e = self.table[:n, :]                  # (N, D)
        e = ops.expand_dims(e, axis=0)         # (1, N, D)
        e = ops.expand_dims(e, axis=0)         # (1, 1, N, D)
        e = ops.tile(e, (b, t, 1, 1))          # (B, T, N, D)
        return e

    def compute_output_shape(self, input_shape):
        # Cannot know N if dynamic; Keras will infer at runtime.
        if self.num_nodes is None:
            return (input_shape[0], input_shape[1], None, self.emb_dim)
        return (input_shape[0], input_shape[1], self.num_nodes, self.emb_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "num_nodes": self.num_nodes,
            "emb_dim": self.emb_dim,
            "max_nodes": self.max_nodes,
        })
        return cfg


class NodeAttentionPooling(layers.Layer):
    """
    Attention pooling over nodes for each (B, T, N, D) -> (B, T, D).
    Produces a per-node weight distribution (softmax over N) at each time step.
    """
    def __init__(self, attn_dim: int = 64, dropout: float = 0.0, name="node_attn_pool", **kwargs):
        super().__init__(name=name, **kwargs)
        self.attn_dim = int(attn_dim)
        self.dropout = float(dropout)

        self.proj = layers.Dense(self.attn_dim, activation="tanh", name=f"{name}_proj")
        self.drop = layers.Dropout(self.dropout, name=f"{name}_drop") if self.dropout > 0 else None
        self.score = layers.Dense(1, activation=None, name=f"{name}_score")

    def call(self, x, training=None):
        # x: (B, T, N, D)
        h = self.proj(x)  # (B, T, N, attn_dim)
        if self.drop is not None:
            h = self.drop(h, training=training)
        s = self.score(h)  # (B, T, N, 1)
        w = ops.softmax(s, axis=2)  # (B, T, N, 1)
        y = ops.sum(w * x, axis=2)  # (B, T, D)
        return y

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"attn_dim": self.attn_dim, "dropout": self.dropout})
        return cfg


def _graph_stats(adj_btij, eps=1e-8):
    """
    Compute simple, per-step graph statistics from inter-layer adjacency.

    Args:
      adj_btij: (B, T-1, N, N) edges i(t-1) -> j(t)

    Returns:
      deg_in:   (B, T-1, N, 1)   in-degree for current nodes j
      edge_sum: (B, T-1, 1, 1)   total edge mass per time step
    """
    deg_in = ops.sum(adj_btij, axis=-2, keepdims=True)  # (B, T-1, 1, N)
    deg_in = ops.transpose(deg_in, (0, 1, 3, 2))        # (B, T-1, N, 1)

    edge_sum = ops.sum(adj_btij, axis=(-2, -1), keepdims=True)  # (B, T-1, 1, 1)
    edge_sum = ops.maximum(edge_sum, eps)
    return deg_in, edge_sum


def _to_cfg_dict(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {} if cfg is None else dict(cfg)


def _get_nested(cfg: Dict[str, Any], path: str, default=None):
    cur = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _activation_layer(act: str, name: str):
    a = (act or "").lower().strip()
    if a in ("relu",):
        return layers.Activation("relu", name=name)
    if a in ("tanh", "sigmoid", "gelu", "swish"):
        return layers.Activation(a, name=name)
    if a in ("leaky_relu", "leaky-relu", "lrelu"):
        return layers.LeakyReLU(alpha=0.2, name=name)
    return layers.LeakyReLU(alpha=0.2, name=name)


def bits_to_word_nodes(bits_bt32, mode: str = "four_8bit_words", bit_order: str = "msb_first"):
    """
    Convert per-timestep 32-bit tensor into word-nodes.

    Args:
      bits_bt32: (B, T, 32) float/bool/0-1
      mode:
        - "four_8bit_words": (B, T, 4, 8)
        - "sign_exp_frac_padded": (B, T, 5, 8) sign(1)+pad, exp(8), frac(23)->(8,8,7)+pad
      bit_order:
        - "msb_first" assumes [sign | exponent | fraction] = [0 | 1:9 | 9:32]
        - "lsb_first" will reverse the last axis before splitting
    """
    x = ops.cast(bits_bt32, "float32")  # (B,T,32)
    bo = (bit_order or "msb_first").lower().strip()
    if bo == "lsb_first":
        x = ops.flip(x, axis=-1)

    m = (mode or "four_8bit_words").lower().strip()

    if m == "four_8bit_words":
        y = ops.reshape(x, (ops.shape(x)[0], ops.shape(x)[1], 4, 8))
        return y

    if m == "sign_exp_frac_padded":
        sign = x[..., 0:1]
        sign_pad = ops.zeros_like(x[..., 0:7])
        sign8 = ops.concatenate([sign, sign_pad], axis=-1)

        exp8 = x[..., 1:9]

        frac = x[..., 9:32]
        frac1 = frac[..., 0:8]
        frac2 = frac[..., 8:16]
        frac3 = frac[..., 16:23]
        frac3_pad = ops.zeros_like(x[..., 0:1])
        frac3_8 = ops.concatenate([frac3, frac3_pad], axis=-1)

        y = ops.stack([sign8, exp8, frac1, frac2, frac3_8], axis=2)
        return y

    raise ValueError(f"Unknown gnn_wording.mode '{mode}'. Expected 'four_8bit_words' or 'sign_exp_frac_padded'.")


def _align_node_x_to_adj(node_x_btnf, adj_btnn):
    """
    Ensure node features have time dimension T-1 to match interlayer adjacency.
    - adj is (B, T-1, N, N)
    - node_x can be (B, T, N, F) or (B, T-1, N, F)

    If node_x is (B, T, N, F), we take the current timestep features (t=1..T-1),
    aligning with edges i(t-1)->j(t).
    """
    if node_x_btnf is None:
        return None

    t_adj = adj_btnn.shape[1]
    t_x = node_x_btnf.shape[1]
    if (t_adj is not None) and (t_x is not None) and (t_adj == t_x):
        return node_x_btnf

    def _slice_to_tminus1(xs):
        x, a = xs
        t1 = ops.shape(a)[1]
        return x[:, 1:1 + t1, :, :]

    return layers.Lambda(_slice_to_tminus1, name="gnn_align_node_x")([node_x_btnf, adj_btnn])


_GNN_UID = count(1)
_PREFIX_COUNTS = {}


def _unique_prefix(prefix):
    if prefix is None:
        return f"gnn{next(_GNN_UID)}"
    k = str(prefix)
    n = _PREFIX_COUNTS.get(k, 0) + 1
    _PREFIX_COUNTS[k] = n
    return k if n == 1 else f"{k}_{n}"


def build_gnn_branch(
    interlayer_adj,
    out_dim: int = 128,
    name_prefix: Optional[str] = None,
    *,
    node_x=None,
    bits_bt32=None,
    cfg: Optional[Dict[str, Any]] = None,
):
    """
    Build an adjacency-driven temporal GNN branch.

    Returns:
      gnn_seq: (B, T-1, out_dim)
    """
    name_prefix = _unique_prefix(name_prefix)
    cfg = _to_cfg_dict(cfg)

    # ---- Adjacency cast ----
    A = layers.Lambda(lambda x: ops.cast(x, "float32"),
                      name=f"{name_prefix}_castA32")(interlayer_adj)  # (B, T-1, N, N)

    N_static = A.shape[-1]
    N = int(N_static) if N_static is not None else None

    # ---- Build node_x if needed ----
    if node_x is None and bits_bt32 is not None:
        mode = _get_nested(cfg, "gnn_wording.mode", "four_8bit_words")
        bit_order = _get_nested(cfg, "gnn_wording.bit_order", "msb_first")
        node_x = layers.Lambda(
            lambda b: bits_to_word_nodes(b, mode=mode, bit_order=bit_order),
            name=f"{name_prefix}_bits_to_nodes",
        )(bits_bt32)  # (B, T, Nw, 8)

    node_x = None if node_x is None else layers.Lambda(lambda x: ops.cast(x, "float32"),
                                                       name=f"{name_prefix}_castX32")(node_x)

    node_x = _align_node_x_to_adj(node_x, A)  # (B, T-1, N?, F)

    # If still None, fall back to legacy node-id embedding only
    use_legacy = node_x is None

    # ---- Hyperparams from cfg ----
    hidden_dims = _get_nested(cfg, "encoder.gnn_hidden_dims", [64, 64])
    act_name = _get_nested(cfg, "encoder.gnn_activation", "leaky_relu")
    dropout = float(_get_nested(cfg, "encoder.gnn_dropout", 0.2))
    use_ln = bool(_get_nested(cfg, "encoder.gnn_layer_norm", True))
    readout = str(_get_nested(cfg, "encoder.readout", "mean")).lower().strip()

    use_node_id_emb = bool(_get_nested(cfg, "encoder.use_node_id_embedding", not use_legacy))

    # Determine node feature width
    if use_legacy:
        F = int(_get_nested(cfg, "encoder.node_emb_dim", 32))
    else:
        F_static = node_x.shape[-1]
        F = int(F_static) if F_static is not None else 8

    node_emb_dim = int(_get_nested(cfg, "encoder.node_emb_dim", F))

    # ---- Node base features ----
    if use_legacy:
        # Use dynamic N embedding if N not statically known.
        max_nodes = int(_get_nested(cfg, "encoder.max_nodes", 64))
        base = NodeEmbedding(N, node_emb_dim, max_nodes=max_nodes, name=f"{name_prefix}_node_emb")(A)
        node_feats = base  # (B,T-1,N,Emb)
    else:
        # Project node_x to emb_dim
        node_feats = layers.Dense(node_emb_dim, activation=None,
                                  name=f"{name_prefix}_x_proj")(node_x)  # (B,T-1,Nx,Emb)

        if use_node_id_emb:
            # Dynamic ID embedding sliced to adjacency N (NOT a fixed fallback N).
            max_nodes = int(_get_nested(cfg, "encoder.max_nodes", 64))
            id_emb = NodeEmbedding(N, node_emb_dim, max_nodes=max_nodes, name=f"{name_prefix}_id_emb")(A)

            # If node_feats has Nx != N (like 32 vs 35), align by padding/cropping to N
            def _align_nodes(xs):
                nf, refA = xs
                nA = ops.shape(refA)[-1]
                nF = ops.shape(nf)[2]
                # pad if nF < nA
                pad = ops.maximum(nA - nF, 0)
                nf2 = ops.pad(nf, ((0, 0), (0, 0), (0, pad), (0, 0)))
                # crop if nF > nA
                nf2 = nf2[:, :, :nA, :]
                return nf2

            node_feats = layers.Lambda(_align_nodes, name=f"{name_prefix}_align_node_feats")([node_feats, A])
            node_feats = layers.Add(name=f"{name_prefix}_x_plus_id")([node_feats, id_emb])

        node_feats = _activation_layer(act_name, name=f"{name_prefix}_x_act")(node_feats)

    # ---- One-step message passing using inter-layer adjacency ----
    A_T = layers.Lambda(lambda x: ops.transpose(x, (0, 1, 3, 2)),
                        name=f"{name_prefix}_adj_T")(A)  # (B, T-1, N, N)
    msg = layers.Lambda(lambda xs: ops.matmul(xs[0], xs[1]),
                        name=f"{name_prefix}_messages")([A_T, node_feats])  # (B, T-1, N, Emb)

    # ---- Graph stats ----
    deg_in, edge_sum = _graph_stats(A)
    deg_in_norm = layers.Lambda(lambda x: x[0] / x[1],
                                name=f"{name_prefix}_deg_in_norm")([deg_in, edge_sum])

    # ---- Combine features ----
    node_feats2 = layers.Concatenate(axis=-1, name=f"{name_prefix}_node_feats")(
        [msg, node_feats, deg_in_norm]
    )

    # ---- MLP over nodes ----
    h = node_feats2
    for li, hd in enumerate(hidden_dims):
        h = layers.Dense(int(hd), activation=None, name=f"{name_prefix}_dense{li+1}")(h)
        h = _activation_layer(act_name, name=f"{name_prefix}_act{li+1}")(h)
        if dropout > 0:
            h = layers.Dropout(dropout, name=f"{name_prefix}_drop{li+1}")(h)
        if use_ln:
            h = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_ln{li+1}")(h)

    # ---- Readout (nodes -> temporal sequence) ----
    if readout == "sum":
        g_pool = layers.Lambda(lambda z: ops.sum(z, axis=2),
                               name=f"{name_prefix}_pool_sum")(h)
    elif readout == "attn":
        attn_dim = int(_get_nested(cfg, "encoder.readout_attn.attn_dim",
                                   _get_nested(cfg, "encoder.readout_attn.head_dim", 64)))
        attn_drop = float(_get_nested(cfg, "encoder.readout_attn.dropout", 0.0))
        g_pool = NodeAttentionPooling(attn_dim=attn_dim, dropout=attn_drop,
                                      name=f"{name_prefix}_pool_attn")(h)
    else:
        g_pool = layers.Lambda(lambda z: ops.mean(z, axis=2),
                               name=f"{name_prefix}_pool_mean")(h)

    # ---- Project to out_dim ----
    g_pool = layers.Dense(int(out_dim), activation=None,
                          name=f"{name_prefix}_out_proj")(g_pool)
    g_pool = _activation_layer(act_name, name=f"{name_prefix}_out_act")(g_pool)
    if use_ln:
        g_pool = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_seq_ln")(g_pool)

    return layers.Lambda(lambda t: t, name=f"{name_prefix}_out")(g_pool)
