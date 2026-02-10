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
            n = ref_shape[-1]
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


class EdgeWeighting(layers.Layer):
    """
    Learn per-edge weights from node features.

    Produces either:
      - scalar weights: (B, T, N, N, 1)
      - vector gates:   (B, T, N, N, D) where D = node feature dim

    Supported modes:
      - "scalar_softmax": attention-like scalar weights normalized over src neighbors
      - "scalar_sigmoid": independent scalar gates in [0,1] (less stable)
      - "vector_sigmoid": feature-wise gates in [0,1] for each edge and channel
    """
    def __init__(self, mode: str, hidden: int = 64, dropout: float = 0.0, name="edge_weighting", **kwargs):
        super().__init__(name=name, **kwargs)
        self.mode = (mode or "scalar_softmax").lower().strip()
        self.hidden = int(hidden)
        self.dropout = float(dropout)

        self.proj = layers.Dense(self.hidden, activation="tanh", name=f"{name}_proj")
        self.drop = layers.Dropout(self.dropout, name=f"{name}_drop") if self.dropout > 0 else None
        self.head = None

    def build(self, input_shape):
        # input_shape: (B,T,N,N,2D)
        twoD = int(input_shape[-1])
        D = max(twoD // 2, 1)
        out = D if self.mode.startswith("vector") else 1
        self.head = layers.Dense(out, activation=None, name=f"{self.name}_head")
        super().build(input_shape)

    def call(self, pair_btij2d, mask_btij=None, training=None):
        # pair_btij2d: (B,T,N,N,2D) where axis2=dst, axis3=src
        h = self.proj(pair_btij2d)
        if self.drop is not None:
            h = self.drop(h, training=training)
        s = self.head(h)  # (B,T,N,N,1) or (B,T,N,N,D)

        if self.mode == "scalar_softmax":
            if mask_btij is not None:
                # mask: 1 for allowed edges, 0 for disallowed
                big_neg = ops.cast(-1e9, s.dtype)
                s = ops.where(mask_btij[..., None] > 0.0, s, big_neg)
            return ops.softmax(s, axis=3)

        if self.mode == "scalar_sigmoid":
            w = ops.sigmoid(s)
            if mask_btij is not None:
                w = w * mask_btij[..., None]
            return w

        if self.mode == "vector_sigmoid":
            g = ops.sigmoid(s)
            if mask_btij is not None:
                g = g * mask_btij[..., None]
            return g

        raise ValueError(f"{self.name}: unknown mode '{self.mode}'")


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


# -----------------------------------------------------------------------------
# Relative-time encoding (NEW)
# -----------------------------------------------------------------------------
def _append_rel_time_encoding(node_feats_btnf, adj_btnn, *, node_emb_dim: int, cfg: Dict[str, Any], name_prefix: str):
    """
    Optionally append a relative-time feature to node features and project back to node_emb_dim.

    node_feats_btnf: (B, T-1, N, F)
    adj_btnn:        (B, T-1, N, N)

    Config (all optional):
      encoder.time_encoding.mode: "none" | "scalar"
      encoder.time_encoding.project_back: bool (default True)
    """
    te_cfg = _get_nested(cfg, "encoder.time_encoding", {}) or {}
    mode = str(te_cfg.get("mode", "none")).lower().strip()
    if mode in ("", "none", "off", "false", "0"):
        return node_feats_btnf

    if mode != "scalar":
        raise ValueError(f"{name_prefix}: encoder.time_encoding.mode '{mode}' not supported (use 'scalar' or 'none').")

    B = ops.shape(adj_btnn)[0]
    Tm1 = ops.shape(adj_btnn)[1]          # T-1
    N = ops.shape(adj_btnn)[-1]

    # Relative time in [0,1], stable at small T.
    t = ops.cast(ops.arange(Tm1), "float32")  # (Tm1,)
    denom = ops.cast(ops.maximum(Tm1 - 1, 1), "float32")
    rt = t / denom  # (Tm1,)

    # Broadcast to (B, Tm1, N, 1)
    rt = ops.reshape(rt, (1, Tm1, 1, 1))
    rt = ops.tile(rt, (B, 1, N, 1))

    h = layers.Concatenate(axis=-1, name=f"{name_prefix}_time_concat")([node_feats_btnf, rt])

    project_back = bool(te_cfg.get("project_back", True))
    if project_back:
        h = layers.Dense(int(node_emb_dim), activation=None, name=f"{name_prefix}_time_proj")(h)
        act_name = _get_nested(cfg, "encoder.gnn_activation", "leaky_relu")
        h = _activation_layer(act_name, name=f"{name_prefix}_time_act")(h)
        use_ln = bool(_get_nested(cfg, "encoder.gnn_layer_norm", True))
        if use_ln:
            h = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_time_ln")(h)

    return h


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
        sign = x[..., 0:1]  # (B,T,1) in {0,1}
        ones8 = ops.ones_like(x[..., 0:8])  # (B,T,8)
        sign8 = ones8 * sign  # sign=1 -> all ones, sign=0 -> all zeros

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
                pad = ops.maximum(nA - nF, 0)
                nf2 = ops.pad(nf, ((0, 0), (0, 0), (0, pad), (0, 0)))
                nf2 = nf2[:, :, :nA, :]
                return nf2

            node_feats = layers.Lambda(_align_nodes, name=f"{name_prefix}_align_node_feats")([node_feats, A])
            node_feats = layers.Add(name=f"{name_prefix}_x_plus_id")([node_feats, id_emb])

        node_feats = _activation_layer(act_name, name=f"{name_prefix}_x_act")(node_feats)

    # ---- Optional relative-time encoding (NEW; default OFF) ----
    node_feats = _append_rel_time_encoding(
        node_feats,
        A,
        node_emb_dim=node_emb_dim,
        cfg=cfg,
        name_prefix=name_prefix,
    )

    # ---- One-step message passing using inter-layer adjacency ----
    # A is edges i(t-1) -> j(t) with shape (B,T-1,N,N).
    # We aggregate src=i into dst=j, so we use A_T (dst,src) for aggregation.
    A_T = layers.Lambda(lambda x: ops.transpose(x, (0, 1, 3, 2)),
                        name=f"{name_prefix}_adj_T")(A)  # (B, T-1, N, N)

    edge_mode = str(_get_nested(cfg, "encoder.edge_weighting.mode", "none")).lower().strip()
    edge_hidden = int(_get_nested(cfg, "encoder.edge_weighting.hidden", 64))
    edge_drop = float(_get_nested(cfg, "encoder.edge_weighting.dropout", 0.0))

    if edge_mode in ("none", "", "off"):
        msg = layers.Lambda(lambda xs: ops.matmul(xs[0], xs[1]),
                            name=f"{name_prefix}_messages")([A_T, node_feats])  # (B,T-1,N,Emb)
    else:
        # Pairwise features: concat([src || dst]) -> (B,T,N(dst),N(src),2D)
        def _pairwise_concat(nf):
            # nf: (B,T,N,D)
            dst = ops.expand_dims(nf, axis=3)  # (B,T,N,1,D)
            src = ops.expand_dims(nf, axis=2)  # (B,T,1,N,D)
            b = ops.shape(nf)[0]
            t = ops.shape(nf)[1]
            n = ops.shape(nf)[2]
            d = ops.shape(nf)[3]
            dst = ops.broadcast_to(dst, (b, t, n, n, d))
            src = ops.broadcast_to(src, (b, t, n, n, d))
            return ops.concatenate([src, dst], axis=-1)  # (B,T,N,N,2D)

        pair = layers.Lambda(_pairwise_concat, name=f"{name_prefix}_edge_pair")(node_feats)

        # Mask is adjacency in (dst,src) orientation.
        mask = A_T  # (B,T-1,N,N)

        W = EdgeWeighting(
            mode=edge_mode,
            hidden=edge_hidden,
            dropout=edge_drop,
            name=f"{name_prefix}_edge_w",
        )(pair, mask_btij=mask)

        if edge_mode.startswith("vector"):
            # Vector gate:
            # msg(dst,:) = sum_src A_T(dst,src) * (gate(dst,src,:) * h_src(:))
            def _vector_msg(xs):
                aT, nf, g = xs  # aT: (B,T,N,N), nf: (B,T,N,D), g: (B,T,N,N,D)
                b = ops.shape(nf)[0]
                t = ops.shape(nf)[1]
                n = ops.shape(nf)[2]
                d = ops.shape(nf)[3]
                src = ops.expand_dims(nf, axis=2)              # (B,T,1,N,D)
                src = ops.broadcast_to(src, (b, t, n, n, d))   # (B,T,N,N,D)
                m = g * src                                    # (B,T,N,N,D)
                w = ops.expand_dims(aT, axis=-1)               # (B,T,N,N,1)
                m = w * m
                return ops.sum(m, axis=3)                       # sum over src -> (B,T,N,D)

            msg = layers.Lambda(_vector_msg, name=f"{name_prefix}_messages_vec")([A_T, node_feats, W])

        else:
            # Scalar weights:
            # msg = (A_T * w) @ node_feats
            def _scalar_msg(xs):
                aT, nf, w = xs  # w: (B,T,N,N,1)
                aW = aT * ops.squeeze(w, axis=-1)  # (B,T,N,N)
                return ops.matmul(aW, nf)          # (B,T,N,D)

            msg = layers.Lambda(_scalar_msg, name=f"{name_prefix}_messages_w")([A_T, node_feats, W])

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
