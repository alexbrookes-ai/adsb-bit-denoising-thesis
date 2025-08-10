# models/gnn_blocks.py
from itertools import count
from keras import layers, ops

# -----------------------------------------------------------------------------
# Small utility layers
# -----------------------------------------------------------------------------
class NodeEmbedding(layers.Layer):
    """
    Trainable per-node embedding for N nodes.
    Input is used only to read (B, T); output shape: (B, T, N, D).
    """
    def __init__(self, num_nodes: int, emb_dim: int, name="node_emb", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_nodes = int(num_nodes)
        self.emb_dim = int(emb_dim)

    def build(self, input_shape):
        self.table = self.add_weight(
            name="table",
            shape=(self.num_nodes, self.emb_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        # x: (B, T, N, N) or anything with B,T in dims 0,1
        b = ops.shape(x)[0]
        t = ops.shape(x)[1]
        e = ops.expand_dims(self.table, axis=0)   # (1, N, D)
        e = ops.expand_dims(e, axis=0)            # (1, 1, N, D)
        e = ops.tile(e, (b, t, 1, 1))             # (B, T, N, D)
        return e

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.num_nodes, self.emb_dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_nodes": self.num_nodes, "emb_dim": self.emb_dim})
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
    # In-degree for current nodes j: sum over prev i
    deg_in = ops.sum(adj_btij, axis=-2, keepdims=True)  # (B, T-1, 1, N)
    deg_in = ops.transpose(deg_in, (0, 1, 3, 2))        # (B, T-1, N, 1)

    # Total edge mass per step (scalar for each (B,t))
    edge_sum = ops.sum(adj_btij, axis=(-2, -1), keepdims=True)  # (B, T-1, 1, 1)
    edge_sum = ops.maximum(edge_sum, eps)
    return deg_in, edge_sum


# -----------------------------------------------------------------------------
# Unique prefix handling (prevents global name collisions in Keras 3)
# -----------------------------------------------------------------------------
_GNN_UID = count(1)
_PREFIX_COUNTS = {}

def _unique_prefix(prefix):
    if prefix is None:
        return f"gnn{next(_GNN_UID)}"
    k = str(prefix)
    n = _PREFIX_COUNTS.get(k, 0) + 1
    _PREFIX_COUNTS[k] = n
    return k if n == 1 else f"{k}_{n}"


# -----------------------------------------------------------------------------
# Main GNN branch (adjacency-driven)
# -----------------------------------------------------------------------------
def build_gnn_branch(interlayer_adj, out_dim=128, name_prefix=None):
    """
    Build an adjacency-driven temporal GNN branch.

    Args:
      interlayer_adj: (B, T-1, 35, 35) adjacency mapping nodes at t-1 -> nodes at t
      out_dim: output feature width per time step (for encoder fusion)
      name_prefix: base name prefix for layers. If reused, a numeric suffix is added.

    Returns:
      gnn_seq: (B, T-1, out_dim)
    """
    name_prefix = _unique_prefix(name_prefix)

    # Ensure dtype and pick up static N
    A = layers.Lambda(lambda x: ops.cast(x, "float32"),
                      name=f"{name_prefix}_cast32")(interlayer_adj)          # (B, T-1, N, N)
    N_static = A.shape[-1]
    N = int(N_static) if N_static is not None else 35

    EMB = 32   # node embedding width
    H   = 128  # hidden width after message aggregation

    # 1) Per-node embeddings (same table for all steps; tiled to (B, T-1))
    node_emb = NodeEmbedding(N, EMB, name=f"{name_prefix}_node_emb")(A)      # (B, T-1, N, EMB)

    # 2) One-step message aggregation using the inter-layer adjacency
    A_T = layers.Lambda(lambda x: ops.transpose(x, (0, 1, 3, 2)),
                        name=f"{name_prefix}_adj_transpose")(A)              # (B, T-1, N, N)
    msg = layers.Lambda(lambda xs: ops.matmul(xs[0], xs[1]),
                        name=f"{name_prefix}_messages")([A_T, node_emb])     # (B, T-1, N, EMB)

    # 3) Simple graph statistics per step (in-degree, total mass)
    deg_in, edge_sum = _graph_stats(A)                                       # (B,T-1,N,1), (B,T-1,1,1)
    deg_in_norm = layers.Lambda(lambda x: x[0] / x[1],
                                name=f"{name_prefix}_deg_in_norm")([deg_in, edge_sum])

    # 4) Per-node feature projection  (concat last dim = 2*EMB + 1 = 65)
    node_feats = layers.Concatenate(axis=-1, name=f"{name_prefix}_node_feats")(
        [msg, node_emb, deg_in_norm]
    )  # -> (B, T-1, N, 2*EMB + 1)

    node_feats = layers.Dense(H, activation="relu", name=f"{name_prefix}_proj1")(node_feats)
    node_feats = layers.Dropout(0.1, name=f"{name_prefix}_drop1")(node_feats)
    node_feats = layers.Dense(H, activation="relu", name=f"{name_prefix}_proj2")(node_feats)
    node_feats = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_node_ln")(node_feats)

    # 5) Pool nodes -> temporal sequence and project to out_dim
    g_pool = layers.Lambda(lambda z: ops.mean(z, axis=2),
                           name=f"{name_prefix}_pool_nodes")(node_feats)     # (B, T-1, H)
    g_pool = layers.Dense(out_dim, activation="relu",
                          name=f"{name_prefix}_out_proj")(g_pool)            # (B, T-1, out_dim)
    g_pool = layers.LayerNormalization(epsilon=1e-5, name=f"{name_prefix}_seq_ln")(g_pool)

    return layers.Lambda(lambda t: t, name=f"{name_prefix}_out")(g_pool)     # (B, T-1, out_dim)
