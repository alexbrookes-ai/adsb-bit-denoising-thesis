# models/vae_decoder.py
# ----------------------------------------------------------------------
# Decoder builders for repo-native VAE
#
# DROP-IN (updated 2026-03-02, rev M)
#
# Adds / Fixes:
# 1) Strict decoder type handling:
#    - If decoder.type is MISSING / None / ""  -> defaults to "mlp" (legacy behavior)
#    - If decoder.type is PRESENT but unknown -> RAISES ValueError (no silent MLP fallback)
#
# 2) Keeps rev L MDN stability fix:
#    - mdn_bernoulli_nll reshapes into unified (B,*,T,32) form (no tf.cond on rank)
#
# 3) Implements a differentiable "deep_forest" decoder (Neural Decision Forest style):
#    - Works with Keras backprop (end-to-end trainable)
#    - Supports both:
#        * center output: (B,32)
#        * window output: (B,T,32)
#
# Decoder types supported (case-insensitive):
#   - "mlp"
#   - "mdn_moe"  (and aliases: "mdn", "moe_mdn", "mdn-bernoulli", "mdn_bernoulli")
#   - "deep_forest" (and aliases: "deepforest", "df", "neural_forest", "ndf")
#
# Config knobs (under config["decoder"]):
#   MLP:
#     - (no knobs; fixed 128->256->out + dropout 0.2, l2=1e-4)
#
#   MDN-MoE:
#     - n_components / K (default 8)
#     - hidden (default (256,256))
#     - dropout (default 0.1)
#     - l2 (default 1e-4)
#     - temperature (default 1.0)
#
#   Deep Forest (differentiable):
#     - n_trees (default 8)
#     - depth (default 4)          # tree depth; leaves = 2^depth
#     - temperature (default 1.0)  # gating temperature
#     - trunk_hidden (default ())  # optional MLP trunk before forest
#     - trunk_dropout (default 0.0)
#     - l2 (default 1e-4)
# ----------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import tensorflow as tf
from keras import Model, Input, layers, regularizers


# ----------------------------
# Stable MDN Bernoulli NLL (center OR window) — NO tf.cond on rank
# ----------------------------
def mdn_bernoulli_nll(y_true, gate_log_pi, expert_logits, eps: float = 1e-6):
    """
    Accepts:
      Center mode:
        y_true        (B,32)   or (B,1,32)
        gate_log_pi   (B,K) log-softmax weights
        expert_logits (B,K,32)
      Window mode:
        y_true        (B,T,32)
        gate_log_pi   (B,K)
        expert_logits (B,K,T,32)

    Returns:
      scalar mean negative log-likelihood.
    """
    y = tf.cast(y_true >= 0.5, tf.float32)

    # --- Normalize y into (B,T,32) for BOTH center and window ---
    y3 = tf.reshape(y, (tf.shape(y)[0], -1, tf.shape(y)[-1]))  # (B,T,32)

    # --- Normalize expert_logits into (B,K,T,32) for BOTH center and window ---
    elog4 = tf.reshape(
        expert_logits,
        (tf.shape(expert_logits)[0], tf.shape(expert_logits)[1], -1, tf.shape(expert_logits)[-1]),
    )  # (B,K,T,32)

    p = tf.sigmoid(elog4)
    p = tf.clip_by_value(p, eps, 1.0 - eps)

    # Broadcast y to (B,1,T,32) to match (B,K,T,32)
    y4 = tf.expand_dims(y3, axis=1)  # (B,1,T,32)

    loglik_per_bit = y4 * tf.math.log(p) + (1.0 - y4) * tf.math.log(1.0 - p)  # (B,K,T,32)
    loglik_k = tf.reduce_sum(loglik_per_bit, axis=[2, 3])  # (B,K)

    # gate_log_pi is log-softmax already: (B,K)
    log_mix = tf.reduce_logsumexp(gate_log_pi + loglik_k, axis=1)  # (B,)
    return -tf.reduce_mean(log_mix)


# ----------------------------
# Helpers
# ----------------------------
def _get_decoder_cfg(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    dec = config.get("decoder", {})
    return dec if isinstance(dec, dict) else {}


def _as_tuple_ints(x: Any, default: Tuple[int, ...]) -> Tuple[int, ...]:
    if isinstance(x, (list, tuple)) and len(x) > 0:
        out = []
        for v in x:
            try:
                out.append(int(v))
            except Exception:
                pass
        return tuple(out) if out else default
    return default


def _dec_type_from_cfg(dec_cfg: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Returns (dec_type, was_explicitly_set).

    Policy:
      - If decoder.type is missing / None / "" -> ("mlp", False)
      - Else -> (normalized string, True)
    """
    raw = dec_cfg.get("type", None)
    if raw is None:
        return "mlp", False
    s = str(raw).strip().lower()
    if not s:
        return "mlp", False
    return s, True


# ----------------------------
# MLP decoders
# ----------------------------
def _mlp_decoder_window(output_shape: Tuple[int, int], latent_dim: int) -> Model:
    """Legacy decoder: z -> (T,32) bit probabilities via sigmoid."""
    time_steps, bit_dim = int(output_shape[0]), int(output_shape[1])
    output_dim = time_steps * bit_dim

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc1")(latent_inputs)
    x = layers.Dropout(0.2, name="dec_do1")(x)

    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc2")(x)
    x = layers.Dropout(0.2, name="dec_do2")(x)

    x = layers.Dense(output_dim, activation="sigmoid", name="dec_out")(x)
    x = layers.Reshape((time_steps, bit_dim), name="dec_reshape")(x)

    dec = Model(latent_inputs, x, name="vae_decoder_window")
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


def _mlp_decoder_center(bit_dim: int, latent_dim: int) -> Model:
    """Center-target decoder: z -> (32,) bit probabilities via sigmoid."""
    bit_dim = int(bit_dim)

    latent_inputs = Input(shape=(latent_dim,), name="z")

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc1")(latent_inputs)
    x = layers.Dropout(0.2, name="dec_do1")(x)

    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dec_fc2")(x)
    x = layers.Dropout(0.2, name="dec_do2")(x)

    x = layers.Dense(bit_dim, activation="sigmoid", name="dec_out")(x)  # (B,32)

    dec = Model(latent_inputs, x, name="vae_decoder_center")
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


# ----------------------------
# MDN-MoE Bernoulli decoders
# ----------------------------
def _mdn_moe_bernoulli_decoder_window(
    output_shape: Tuple[int, int],
    latent_dim: int,
    n_components: int,
    hidden: Tuple[int, int] = (256, 256),
    dropout: float = 0.1,
    l2: float = 1e-4,
    temperature: float = 1.0,
) -> Model:
    """
    MDN-MoE Bernoulli decoder for WINDOW output:
      outputs: [mixed_probs, gate_log_pi, expert_logits]
        mixed_probs   (B,T,32)
        gate_log_pi   (B,K)   log-softmax
        expert_logits (B,K,T,32)
    """
    T, D = int(output_shape[0]), int(output_shape[1])
    K = int(max(1, n_components))
    out_dim = T * D

    z_in = Input(shape=(latent_dim,), name="z")

    x = z_in
    for i, h in enumerate(hidden):
        x = layers.Dense(int(h), activation="relu", kernel_regularizer=regularizers.l2(l2), name=f"mdn_trunk_fc{i+1}")(x)
        if dropout and float(dropout) > 0:
            x = layers.Dropout(float(dropout), name=f"mdn_trunk_do{i+1}")(x)

    gate_logits = layers.Dense(K, name="mdn_gate_logits")(x)  # (B,K)
    if float(temperature) != 1.0:
        gate_logits = layers.Lambda(lambda t: t / float(temperature), name="mdn_gate_temp")(gate_logits)
    gate_log_pi = layers.Lambda(lambda t: tf.nn.log_softmax(t, axis=-1), name="mdn_gate_log_pi")(gate_logits)

    expert_logits_flat = layers.Dense(K * out_dim, name="mdn_expert_logits_flat")(x)  # (B, K*out_dim)
    expert_logits = layers.Reshape((K, T, D), name="mdn_expert_logits")(expert_logits_flat)  # (B,K,T,32)

    probs_k = layers.Lambda(lambda t: tf.nn.sigmoid(t), name="mdn_expert_probs")(expert_logits)
    weights = layers.Lambda(lambda t: tf.nn.softmax(t, axis=-1), name="mdn_gate_pi")(gate_logits)  # (B,K)

    def _mix(args):
        w, pk = args  # w:(B,K), pk:(B,K,T,D)
        w4 = tf.reshape(w, (-1, K, 1, 1))
        return tf.reduce_sum(w4 * pk, axis=1)

    mixed_probs = layers.Lambda(_mix, name="mdn_mixed_probs")([weights, probs_k])  # (B,T,32)

    dec = Model(inputs=z_in, outputs=[mixed_probs, gate_log_pi, expert_logits], name="vae_decoder_mdn_moe_window")
    dec.mdn_n_components = K
    return dec


def _mdn_moe_bernoulli_decoder_center(
    bit_dim: int,
    latent_dim: int,
    n_components: int,
    hidden: Tuple[int, int] = (256, 256),
    dropout: float = 0.1,
    l2: float = 1e-4,
    temperature: float = 1.0,
) -> Model:
    """
    MDN-MoE Bernoulli decoder for CENTER output:
      outputs: [mixed_probs, gate_log_pi, expert_logits]
        mixed_probs   (B,32)
        gate_log_pi   (B,K)   log-softmax
        expert_logits (B,K,32)
    """
    D = int(bit_dim)
    K = int(max(1, n_components))

    z_in = Input(shape=(latent_dim,), name="z")

    x = z_in
    for i, h in enumerate(hidden):
        x = layers.Dense(int(h), activation="relu", kernel_regularizer=regularizers.l2(l2), name=f"mdn_trunk_fc{i+1}")(x)
        if dropout and float(dropout) > 0:
            x = layers.Dropout(float(dropout), name=f"mdn_trunk_do{i+1}")(x)

    gate_logits = layers.Dense(K, name="mdn_gate_logits")(x)  # (B,K)
    if float(temperature) != 1.0:
        gate_logits = layers.Lambda(lambda t: t / float(temperature), name="mdn_gate_temp")(gate_logits)
    gate_log_pi = layers.Lambda(lambda t: tf.nn.log_softmax(t, axis=-1), name="mdn_gate_log_pi")(gate_logits)

    expert_logits_flat = layers.Dense(K * D, name="mdn_expert_logits_flat")(x)  # (B, K*32)
    expert_logits = layers.Reshape((K, D), name="mdn_expert_logits")(expert_logits_flat)  # (B,K,32)

    probs_k = layers.Lambda(lambda t: tf.nn.sigmoid(t), name="mdn_expert_probs")(expert_logits)
    weights = layers.Lambda(lambda t: tf.nn.softmax(t, axis=-1), name="mdn_gate_pi")(gate_logits)  # (B,K)

    def _mix(args):
        w, pk = args  # w:(B,K), pk:(B,K,D)
        w3 = tf.reshape(w, (-1, K, 1))
        return tf.reduce_sum(w3 * pk, axis=1)

    mixed_probs = layers.Lambda(_mix, name="mdn_mixed_probs")([weights, probs_k])  # (B,32)

    dec = Model(inputs=z_in, outputs=[mixed_probs, gate_log_pi, expert_logits], name="vae_decoder_mdn_moe_center")
    dec.mdn_n_components = K
    return dec


# ----------------------------
# Deep Forest (Differentiable Neural Decision Forest)
# ----------------------------
class _NeuralDecisionTree(layers.Layer):
    """
    A single differentiable binary decision tree.

    - depth = d
      internal nodes = 2^d - 1
      leaves         = 2^d

    For each input x:
      decisions p_i = sigmoid((w_i·x + b_i)/temperature) for internal nodes
      leaf_prob(l) = Π over nodes on path:
                      p_i  if go-right at node i
                      1-p_i if go-left at node i
    Output probabilities are a mixture over leaves:
      out_probs = Σ_l leaf_prob(l) * sigmoid(leaf_logits[l, :])
    """

    def __init__(self, out_dim: int, depth: int = 4, temperature: float = 1.0, l2: float = 1e-4, **kwargs):
        super().__init__(**kwargs)
        self.out_dim = int(out_dim)
        self.depth = int(max(1, depth))
        self.temperature = float(temperature) if float(temperature) > 0 else 1.0
        self.l2 = float(l2)

        self.n_leaves = 2 ** self.depth
        self.n_internal = self.n_leaves - 1

        # Precompute routing masks for leaves -> internal nodes
        # We index internal nodes in level-order (heap indexing: node 0 is root).
        # For each leaf, determine at each depth whether we went left (0) or right (1).
        left = [[0] * self.n_internal for _ in range(self.n_leaves)]
        right = [[0] * self.n_internal for _ in range(self.n_leaves)]

        for leaf in range(self.n_leaves):
            node = 0
            for lvl in range(self.depth):
                bit = (leaf >> (self.depth - 1 - lvl)) & 1  # 0=left, 1=right
                if bit == 0:
                    left[leaf][node] = 1
                    node = 2 * node + 1
                else:
                    right[leaf][node] = 1
                    node = 2 * node + 2

        self._left_mask = tf.constant(left, dtype=tf.float32)   # (L, I)
        self._right_mask = tf.constant(right, dtype=tf.float32) # (L, I)

        # Parameters (created in build)
        self._gate = None
        self._leaf_logits = None

    def build(self, input_shape):
        in_dim = int(input_shape[-1])

        # Internal node gates: (in_dim -> n_internal)
        self._gate = layers.Dense(
            self.n_internal,
            activation=None,
            kernel_regularizer=regularizers.l2(self.l2),
            name=f"{self.name}_gate",
        )

        # Leaf logits: (n_leaves, out_dim)
        # Initialized near 0 => sigmoid ~0.5
        self._leaf_logits = self.add_weight(
            name=f"{self.name}_leaf_logits",
            shape=(self.n_leaves, self.out_dim),
            initializer="zeros",
            trainable=True,
            regularizer=regularizers.l2(self.l2),
        )
        super().build(input_shape)

    def call(self, x, training: bool = False):
        # decisions: (B, I)
        gate_logits = self._gate(x)
        if self.temperature != 1.0:
            gate_logits = gate_logits / self.temperature

        p = tf.sigmoid(gate_logits)
        # avoid log(0)
        eps = tf.constant(1e-6, dtype=p.dtype)
        p = tf.clip_by_value(p, eps, 1.0 - eps)

        logp = tf.math.log(p)           # (B,I)
        log1mp = tf.math.log(1.0 - p)   # (B,I)

        # leaf log-prob: (B, L)
        # log_leaf[b,l] = sum_i right[l,i]*logp[b,i] + left[l,i]*log1mp[b,i]
        # Use matmul: (B,I) x (I,L) => (B,L)
        right_T = tf.transpose(self._right_mask)  # (I,L)
        left_T = tf.transpose(self._left_mask)    # (I,L)

        log_leaf = tf.matmul(logp, right_T) + tf.matmul(log1mp, left_T)  # (B,L)
        leaf_prob = tf.exp(log_leaf)  # (B,L) ; should sum to ~1 per row

        # leaf probs -> output probs
        leaf_probs = tf.sigmoid(self._leaf_logits)  # (L,out_dim)
        out = tf.matmul(leaf_prob, leaf_probs)      # (B,out_dim)
        return out


def _deep_forest_decoder_core(
    *,
    out_dim: int,
    latent_dim: int,
    n_trees: int,
    depth: int,
    temperature: float,
    trunk_hidden: Tuple[int, ...],
    trunk_dropout: float,
    l2: float,
    name: str,
) -> Model:
    z_in = Input(shape=(latent_dim,), name="z")

    x = z_in
    # Optional trunk MLP (helps expressivity before tree gating)
    for i, h in enumerate(trunk_hidden):
        x = layers.Dense(int(h), activation="relu", kernel_regularizer=regularizers.l2(l2), name=f"{name}_trunk_fc{i+1}")(x)
        if trunk_dropout and float(trunk_dropout) > 0:
            x = layers.Dropout(float(trunk_dropout), name=f"{name}_trunk_do{i+1}")(x)

    # Forest: average of trees
    trees = []
    for t in range(int(max(1, n_trees))):
        tree = _NeuralDecisionTree(
            out_dim=int(out_dim),
            depth=int(depth),
            temperature=float(temperature),
            l2=float(l2),
            name=f"{name}_tree{t+1}",
        )
        trees.append(tree(x))

    if len(trees) == 1:
        out = trees[0]
    else:
        out = layers.Average(name=f"{name}_avg")(trees)

    # Ensure [0,1] range (tree already outputs probs, but clamp gently for safety)
    out = layers.Lambda(lambda p: tf.clip_by_value(tf.cast(p, tf.float32), 0.0, 1.0), name=f"{name}_clip")(out)

    dec = Model(z_in, out, name=name)
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


def _deep_forest_decoder_center(
    bit_dim: int,
    latent_dim: int,
    *,
    n_trees: int = 8,
    depth: int = 4,
    temperature: float = 1.0,
    trunk_hidden: Tuple[int, ...] = (),
    trunk_dropout: float = 0.0,
    l2: float = 1e-4,
) -> Model:
    return _deep_forest_decoder_core(
        out_dim=int(bit_dim),
        latent_dim=int(latent_dim),
        n_trees=int(n_trees),
        depth=int(depth),
        temperature=float(temperature),
        trunk_hidden=tuple(trunk_hidden),
        trunk_dropout=float(trunk_dropout),
        l2=float(l2),
        name="vae_decoder_deep_forest_center",
    )


def _deep_forest_decoder_window(
    output_shape: Tuple[int, int],
    latent_dim: int,
    *,
    n_trees: int = 8,
    depth: int = 4,
    temperature: float = 1.0,
    trunk_hidden: Tuple[int, ...] = (),
    trunk_dropout: float = 0.0,
    l2: float = 1e-4,
) -> Model:
    T, D = int(output_shape[0]), int(output_shape[1])
    out_dim = T * D

    core = _deep_forest_decoder_core(
        out_dim=int(out_dim),
        latent_dim=int(latent_dim),
        n_trees=int(n_trees),
        depth=int(depth),
        temperature=float(temperature),
        trunk_hidden=tuple(trunk_hidden),
        trunk_dropout=float(trunk_dropout),
        l2=float(l2),
        name="vae_decoder_deep_forest_window_flat",
    )

    z_in = core.inputs[0]
    flat = core.outputs[0]  # (B, T*D)
    out = layers.Reshape((T, D), name="df_reshape")(flat)
    dec = Model(z_in, out, name="vae_decoder_deep_forest_window")
    dec.mdn_gate_log_pi = None
    dec.mdn_expert_logits = None
    dec.mdn_n_components = 0
    return dec


# ----------------------------
# Public builder
# ----------------------------
def build_decoder(
    output_shape: Union[Tuple[int, int], Tuple[int]],
    latent_dim: int = 16,
    config: Optional[Dict[str, Any]] = None,
) -> Model:
    """
    output_shape:
      - window mode: (T,32)
          * mlp        -> (B,T,32)
          * mdn_moe    -> [mixed_probs(B,T,32), gate_log_pi(B,K), expert_logits(B,K,T,32)]
          * deep_forest-> (B,T,32)
      - center mode: (32,)
          * mlp        -> (B,32)
          * mdn_moe    -> [mixed_probs(B,32), gate_log_pi(B,K), expert_logits(B,K,32)]
          * deep_forest-> (B,32)

    Strict type policy:
      - decoder.type missing/None/"" -> defaults to "mlp"
      - decoder.type present but unknown -> raises ValueError
    """
    output_shape = tuple(output_shape)
    dec_cfg = _get_decoder_cfg(config)

    dec_type, explicit = _dec_type_from_cfg(dec_cfg)

    # --- normalize aliases ---
    mdn_aliases = {"mdn", "mdn_moe", "moe_mdn", "mdn-bernoulli", "mdn_bernoulli"}
    df_aliases = {"deep_forest", "deepforest", "df", "neural_forest", "ndf"}

    is_mdn = dec_type in mdn_aliases
    is_mlp = dec_type in {"mlp", "dense"}
    is_df = dec_type in df_aliases

    if explicit and not (is_mdn or is_mlp or is_df):
        valid = sorted(list({"mlp", "mdn_moe", "deep_forest"} | mdn_aliases | df_aliases))
        raise ValueError(
            f"[vae_decoder] Unknown decoder.type='{dec_type}'. "
            f"Refusing silent fallback. Valid types/aliases: {valid}"
        )

    # ----------------------------
    # MDN knobs
    # ----------------------------
    K = int(dec_cfg.get("n_components", dec_cfg.get("K", 8)))
    hidden = dec_cfg.get("hidden", (256, 256))
    hidden = _as_tuple_ints(hidden, default=(256, 256))
    mdn_dropout = float(dec_cfg.get("dropout", 0.1))
    mdn_l2 = float(dec_cfg.get("l2", 1e-4))
    mdn_temperature = float(dec_cfg.get("temperature", 1.0))

    # ----------------------------
    # Deep forest knobs
    # ----------------------------
    df_trees = int(dec_cfg.get("n_trees", dec_cfg.get("trees", 8)))
    df_depth = int(dec_cfg.get("depth", 4))
    df_temperature = float(dec_cfg.get("temperature", 1.0))
    df_l2 = float(dec_cfg.get("l2", 1e-4))
    trunk_hidden = _as_tuple_ints(dec_cfg.get("trunk_hidden", dec_cfg.get("df_trunk_hidden", ())), default=())
    trunk_dropout = float(dec_cfg.get("trunk_dropout", dec_cfg.get("df_trunk_dropout", 0.0)))

    # --- Center-target ---
    if len(output_shape) == 1:
        bit_dim = int(output_shape[0])

        if is_mdn:
            return _mdn_moe_bernoulli_decoder_center(
                bit_dim=bit_dim,
                latent_dim=int(latent_dim),
                n_components=K,
                hidden=hidden if len(hidden) else (256, 256),
                dropout=mdn_dropout,
                l2=mdn_l2,
                temperature=mdn_temperature,
            )

        if is_df:
            return _deep_forest_decoder_center(
                bit_dim=bit_dim,
                latent_dim=int(latent_dim),
                n_trees=df_trees,
                depth=df_depth,
                temperature=df_temperature,
                trunk_hidden=trunk_hidden,
                trunk_dropout=trunk_dropout,
                l2=df_l2,
            )

        # default (mlp) if not explicit or explicit mlp
        return _mlp_decoder_center(bit_dim=bit_dim, latent_dim=int(latent_dim))

    # --- Window reconstruction ---
    if len(output_shape) != 2:
        raise ValueError(f"[vae_decoder] output_shape must be (T,32) or (32,). Got {output_shape}")

    if is_mdn:
        return _mdn_moe_bernoulli_decoder_window(
            output_shape=output_shape,  # (T,32)
            latent_dim=int(latent_dim),
            n_components=K,
            hidden=hidden if len(hidden) else (256, 256),
            dropout=mdn_dropout,
            l2=mdn_l2,
            temperature=mdn_temperature,
        )

    if is_df:
        return _deep_forest_decoder_window(
            output_shape=output_shape,  # (T,32)
            latent_dim=int(latent_dim),
            n_trees=df_trees,
            depth=df_depth,
            temperature=df_temperature,
            trunk_hidden=trunk_hidden,
            trunk_dropout=trunk_dropout,
            l2=df_l2,
        )

    return _mlp_decoder_window(output_shape=output_shape, latent_dim=int(latent_dim))