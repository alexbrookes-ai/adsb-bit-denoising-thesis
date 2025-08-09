# models/gnn_blocks.py
from keras import layers, ops


def build_gnn_branch(inputs, out_dim=64, name_prefix="gnn"):
    """
    Inputs:  (B, T, N=32, F=1) with bit layout:
             [0]=sign, [1:9]=exponent(8 bits), [9:32]=fraction(23 bits)
    Returns: (B, T, out_dim)

    Per original scheme:
      - Same-index "hold" flow, plus residual "bucket_in" (inc) and "bucket_out" (dec)
        for exponent and fraction with fixed bit weights.
      - Sign hold/flip indicators.
      - Strict per-edge conservation: L=prev*w, H=curr*w; hold=min(L,H);
        inc=max(H-L,0); dec=max(L-H,0).
    """

    # ---------- helper: force (B,T,C); declare output_shape so Keras doesn't guess ----------
    def _to3d(name):
        def _fn(t):
            # If rank-4 (B,T,1,C) -> squeeze axis=-2; else pass-through.
            return ops.squeeze(t, axis=-2) if len(t.shape) == 4 else t

        def _out_shape(s):
            # s is a TensorShape/tuple. Map (B,T,1,C)->(B,T,C).
            try:
                dims = tuple(s)
            except TypeError:
                dims = s.as_list() if hasattr(s, "as_list") else s
            if len(dims) == 4:
                return (dims[0], dims[1], dims[3])
            return dims
        return layers.Lambda(_fn, name=name, output_shape=_out_shape)

    # ---------- fixed bit weights ----------
    exp_w = ops.array([2.0**7, 2.0**6, 2.0**5, 2.0**4, 2.0**3, 2.0**2, 2.0**1, 2.0**0], dtype="float32")  # (8,)
    fra_w = ops.array([2.0 ** (-(j + 1)) for j in range(23)], dtype="float32")                             # (23,)

    # ---------- time shift ----------
    x = layers.Lambda(lambda t: ops.squeeze(t, -1), name=f"{name_prefix}_squeeze")(inputs)  # (B,T,32)
    prev_trunc = layers.Lambda(lambda t: t[:, :-1, :], name=f"{name_prefix}_prev_trunc")(x)
    zero_t     = layers.Lambda(lambda t: ops.zeros_like(t[:, :1, :]), name=f"{name_prefix}_zero_t")(x)
    x_prev     = layers.Concatenate(axis=1, name=f"{name_prefix}_prev_concat")([zero_t, prev_trunc])
    x_curr     = x

    # ---------- split bits ----------
    s_prev = layers.Lambda(lambda t: t[:, :, 0],   name=f"{name_prefix}_s_prev")(x_prev)  # (B,T)
    s_curr = layers.Lambda(lambda t: t[:, :, 0],   name=f"{name_prefix}_s_curr")(x_curr)
    e_prev = layers.Lambda(lambda t: t[:, :, 1:9], name=f"{name_prefix}_e_prev")(x_prev)  # (B,T,8)
    e_curr = layers.Lambda(lambda t: t[:, :, 1:9], name=f"{name_prefix}_e_curr")(x_curr)
    f_prev = layers.Lambda(lambda t: t[:, :, 9:],  name=f"{name_prefix}_f_prev")(x_prev)  # (B,T,23)
    f_curr = layers.Lambda(lambda t: t[:, :, 9:],  name=f"{name_prefix}_f_curr")(x_curr)

    # binarize
    _bin = lambda t: ops.cast(t > 0.5, "float32")
    e_prev_b = layers.Lambda(_bin, name=f"{name_prefix}_e_prev_b")(e_prev)
    e_curr_b = layers.Lambda(_bin, name=f"{name_prefix}_e_curr_b")(e_curr)
    f_prev_b = layers.Lambda(_bin, name=f"{name_prefix}_f_prev_b")(f_prev)
    f_curr_b = layers.Lambda(_bin, name=f"{name_prefix}_f_curr_b")(f_curr)

    # ---------- per-subgraph router (returns 6 tensors) ----------
    # outputs: hold(B,T,K), inc(B,T,K), dec(B,T,K), hold_mass(B,T,1), bin(B,T,1), bout(B,T,1)
    def _route_fn_factory(weights_vec, K):
        w = weights_vec

        def _fn(tensors):
            prev_b, curr_b = tensors  # (B,T,K)
            w_b = ops.reshape(w, (1, 1, K))
            L = prev_b * w_b
            H = curr_b * w_b
            hold = ops.minimum(L, H)
            inc  = ops.maximum(H - L, 0.0)
            dec  = ops.maximum(L - H, 0.0)
            hold_mass  = ops.sum(hold, axis=-1, keepdims=True)   # (B,T,1)
            bucket_in  = ops.sum(inc,  axis=-1, keepdims=True)   # (B,T,1)
            bucket_out = ops.sum(dec,  axis=-1, keepdims=True)   # (B,T,1)
            return [hold, inc, dec, hold_mass, bucket_in, bucket_out]

        out_shapes = [
            (None, None, K),  # hold
            (None, None, K),  # inc
            (None, None, K),  # dec
            (None, None, 1),  # hold_mass
            (None, None, 1),  # bucket_in
            (None, None, 1),  # bucket_out
        ]
        return _fn, out_shapes

    # exponent
    exp_fn, exp_shapes = _route_fn_factory(exp_w, 8)
    (e_hold, e_inc, e_dec, e_hold_mass, e_bin, e_bout) = layers.Lambda(
        exp_fn, name=f"{name_prefix}_exp_route", output_shape=exp_shapes
    )([e_prev_b, e_curr_b])

    # fraction
    fra_fn, fra_shapes = _route_fn_factory(fra_w, 23)
    (f_hold, f_inc, f_dec, f_hold_mass, f_bin, f_bout) = layers.Lambda(
        fra_fn, name=f"{name_prefix}_frac_route", output_shape=fra_shapes
    )([f_prev_b, f_curr_b])

    # flatten per-bit flows outside Lambda
    exp_flows = layers.Concatenate(axis=-1, name=f"{name_prefix}_exp_flows")([e_hold, e_inc, e_dec])  # (B,T,24) or (B,T,1,24)
    fra_flows = layers.Concatenate(axis=-1, name=f"{name_prefix}_fra_flows")([f_hold, f_inc, f_dec])  # (B,T,69) or (B,T,1,69)

    # --- normalize to 3D (B,T,C); Keras now knows shapes thanks to output_shape above ---
    exp_flows   = _to3d(f"{name_prefix}_exp_flows_3d")(exp_flows)
    fra_flows   = _to3d(f"{name_prefix}_fra_flows_3d")(fra_flows)
    e_hold_mass = _to3d(f"{name_prefix}_e_hold_mass_3d")(e_hold_mass)
    f_hold_mass = _to3d(f"{name_prefix}_f_hold_mass_3d")(f_hold_mass)
    e_bin       = _to3d(f"{name_prefix}_e_bin_3d")(e_bin)
    e_bout      = _to3d(f"{name_prefix}_e_bout_3d")(e_bout)
    f_bin       = _to3d(f"{name_prefix}_f_bin_3d")(f_bin)
    f_bout      = _to3d(f"{name_prefix}_f_bout_3d")(f_bout)

    # sign features
    s_prev_b = layers.Lambda(_bin, name=f"{name_prefix}_s_prev_b")(s_prev)  # (B,T)
    s_curr_b = layers.Lambda(_bin, name=f"{name_prefix}_s_curr_b")(s_curr)
    s_hold = layers.Lambda(lambda t: t[0] * t[1], name=f"{name_prefix}_sign_hold")([s_prev_b, s_curr_b])  # (B,T)
    s_flip = layers.Lambda(
        lambda t: ops.cast(ops.not_equal(t[0], t[1]), "float32"),
        name=f"{name_prefix}_sign_flip"
    )([s_prev_b, s_curr_b])
    s_hold = layers.Lambda(lambda t: ops.expand_dims(t, -1), name=f"{name_prefix}_sign_hold_exp")(s_hold)  # (B,T,1)
    s_flip = layers.Lambda(lambda t: ops.expand_dims(t, -1), name=f"{name_prefix}_sign_flip_exp")(s_flip)  # (B,T,1)

    # pack raw features (all (B,T,C))
    feats = layers.Concatenate(axis=-1, name=f"{name_prefix}_concat_feats")([
        exp_flows, fra_flows,               # 24 + 69
        e_hold_mass, f_hold_mass,           # 1 + 1
        e_bin, e_bout, f_bin, f_bout,       # 4
        s_hold, s_flip,                     # 2
    ])  # ~101 channels

    # light temporal mixer -> (B, T, out_dim)
    x = layers.Conv1D(96, 3, padding="same", activation="relu", name=f"{name_prefix}_conv")(feats)
    x = layers.Dropout(0.1, name=f"{name_prefix}_drop")(x)
    x = layers.Dense(out_dim, activation="relu", name=f"{name_prefix}_proj")(x)

    # keep symbolic
    return layers.Lambda(lambda t: t, name=f"{name_prefix}_out")(x)

