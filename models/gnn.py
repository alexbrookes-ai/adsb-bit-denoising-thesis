# models/gnn.py
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow as tf

# ----- Lightweight GNN blocks (no external deps) -----
class GraphConv(layers.Layer):
    def __init__(self, units, activation=None, dropout=0.0, layer_norm=False, **kw):
        super().__init__(**kw)
        self.units = units
        self.lin = layers.Dense(units, use_bias=False)
        self.act = layers.LeakyReLU(0.1) if activation in (None, "leaky_relu") else layers.Activation(activation)
        self.do = layers.Dropout(dropout)
        self.ln = layers.LayerNormalization() if layer_norm else None

    def call(self, inputs, training=False):
        # X: (N, T-1, V, F), A: (N, T-1, V, V)
        X, A = inputs
        H = self.lin(X)                                 # (N, T-1, V, U)
        H = tf.einsum("ntvw,ntvu->ntwu", A, H)          # (N, T-1, V, U)  messages from v -> w
        if self.ln is not None:
            H = self.ln(H)
        H = self.act(H)
        H = self.do(H, training=training)
        return H

def make_gnn_stack(hidden_dims, num_layers, activation, dropout, layer_norm):
    stack = []
    for i in range(num_layers):
        units = hidden_dims[min(i, len(hidden_dims) - 1)]
        stack.append(
            GraphConv(units, activation=activation, dropout=dropout,
                      layer_norm=layer_norm, name=f"gconv_{i+1}")
        )
    return stack

# ----- Temporal readout (node -> time -> vector) -----
class TemporalReadout(layers.Layer):
    """Pool nodes per timestep then pool over time. mode='mean' or 'attn'."""
    def __init__(self, mode="mean", **kw):
        super().__init__(**kw)
        self.mode = mode
        if mode == "attn":
            self.score = layers.Dense(1)
            self.softmax_nodes = layers.Softmax(axis=2)

    def call(self, seq_nodes):
        # seq_nodes: (N, T-1, V, D)
        if self.mode == "attn":
            q = self.score(seq_nodes)                         # (N, T-1, V, 1)
            w = self.softmax_nodes(q)                         # (N, T-1, V, 1)
            h_t = tf.reduce_sum(w * seq_nodes, axis=2)        # (N, T-1, D)
        else:
            h_t = tf.reduce_mean(seq_nodes, axis=2)           # (N, T-1, D)
        h = tf.reduce_mean(h_t, axis=1)                       # (N, D)
        return h

# ----- Local temporal self-attention for gnn_attn -----
class LocalSelfAttention1D(layers.Layer):
    def __init__(self, window=9, num_heads=4, key_dim=32, ff_dim=64, dropout=0.1, **kw):
        super().__init__(**kw)
        self.window = window
        self.mha = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)
        self.ffn = keras.Sequential([layers.Dense(ff_dim, activation="gelu"), layers.Dense(ff_dim)])
        self.do = layers.Dropout(dropout)
        self.ln1 = layers.LayerNormalization()
        self.ln2 = layers.LayerNormalization()

    def call(self, x, training=False):
        # x: (N, T, D)
        T = tf.shape(x)[1]
        w = self.window
        pads = w // 2
        x_pad = tf.pad(x, [[0, 0], [pads, pads], [0, 0]])
        outs = []
        for t in tf.range(T):
            seg = x_pad[:, t:t + w, :]
            attn = self.mha(seg, seg, training=training)
            y = self.ln1(seg + self.do(attn, training=training))
            y = self.ln2(y + self.do(self.ffn(y), training=training))
            outs.append(tf.reduce_mean(y, axis=1, keepdims=True))  # (N, 1, D)
        out = tf.concat(outs, axis=1)  # (N, T, D)
        return out

# ----- Public builders used by vae_builder -----
def build_gnn_backbone(config):
    """
    Returns: inputs, features
      inputs: [inp_bits, inp_adj]
        - inp_bits shape: (receptive_field, 32)
        - inp_adj  shape: (receptive_field-1, V, V)
      features: (N, D)
    """
    rf = int(config["receptive_field"])
    V = int(config["encoder"].get("gnn_input_shape", [rf - 1, 35, 35])[1])  # default V=35

    inp_bits = keras.Input(shape=(rf, 32), name="inp_bits")
    inp_adj  = keras.Input(shape=(rf - 1, V, V), name="inp_adj")

    # Node features per time step: bits as single feature per node.
    # Align node count to adjacency's V.
    x_bits = inp_bits[:, :-1, :]  # (N, T-1, 32)
    if V != 32:
        if V > 32:
            x_bits = layers.Lambda(
                lambda t: tf.pad(t, [[0, 0], [0, 0], [0, V - 32]]),
                name="pad_nodes_to_V"
            )(x_bits)
        else:
            x_bits = layers.Lambda(lambda t: t[:, :, :V], name="crop_nodes_to_V")(x_bits)

    x_bits = layers.Lambda(lambda t: tf.expand_dims(t, -1), name="add_feat_dim")(x_bits)  # (N, T-1, V, 1)

    ed = config.get("encoder", {})
    g_stack = make_gnn_stack(
        hidden_dims=ed.get("gnn_hidden_dims", [64, 64]),
        num_layers=int(ed.get("gnn_num_layers", 2)),
        activation=ed.get("gnn_activation", "leaky_relu"),
        dropout=float(ed.get("gnn_dropout", 0.2)),
        layer_norm=bool(ed.get("gnn_layer_norm", True)),
    )

    h = x_bits
    for layer in g_stack:
        h = layer([h, inp_adj])  # (N, T-1, V, D)

    # time×node -> vector
    readout_mode = ed.get("readout", "mean")
    if readout_mode == "attn":
        h_vec = TemporalReadout(mode="attn", name="temporal_readout_attn")(h)
    else:
        h_seq = layers.Lambda(lambda t: tf.reduce_mean(t, axis=2), name="node_mean")(h)      # (N, T-1, D)
        h_vec = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1), name="time_mean")(h_seq)  # (N, D)

    return [inp_bits, inp_adj], h_vec

def apply_local_attn(features, config):
    """Apply local temporal attention to a feature vector by expanding a length-1 time axis."""
    feat_seq = layers.Lambda(lambda t: tf.expand_dims(t, 1), name="expand_time")(features)  # (N, 1, D)
    attn = LocalSelfAttention1D(
        window=int(config["attn"].get("window", 9)),
        num_heads=int(config["attn"].get("num_heads", 4)),
        key_dim=int(config["attn"].get("key_dim", 32)),
        ff_dim=int(config["attn"].get("ff_dim", 64)),
        dropout=float(config["attn"].get("dropout", 0.1)),
        name="gnn_local_attn",
    )(feat_seq)
    return layers.Lambda(lambda t: tf.squeeze(t, axis=1), name="squeeze_time")(attn)


