# models/xca_blocks.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from keras import layers, ops


@dataclass
class XCAConfig:
    d_model: int = 64
    num_heads: int = 4
    dropout: float = 0.0
    mlp_hidden: int = 128
    mlp_layers: int = 2
    use_layernorm: bool = True


def _mlp(
    x,
    *,
    hidden: int,
    layers_n: int,
    dropout: float,
    name: str,
):
    h = x
    for i in range(max(1, int(layers_n))):
        h = layers.Dense(int(hidden), name=f"{name}_dense{i}")(h)
        h = layers.Activation("gelu", name=f"{name}_gelu{i}")(h)
        if float(dropout) > 0.0:
            h = layers.Dropout(float(dropout), name=f"{name}_drop{i}")(h)
    return h


def _split_past_center_future(x) -> Tuple[ops.Tensor, ops.Tensor, ops.Tensor]:
    """
    x: (B, T, F)
    Returns:
      past:   (B, T_p, F)
      center: (B, F)
      future: (B, T_f, F)
    """
    t = int(x.shape[1])
    if t is None or t < 3:
        raise ValueError(f"x_in must have time dimension >=3; got shape={x.shape}")
    c = t // 2
    past = x[:, :c, :]
    center = x[:, c, :]
    future = x[:, c + 1 :, :]
    return past, center, future


class CrossAttnSummarizer(layers.Layer):
    """
    Cross-attention where query = center token, keys/values = window tokens.
    Produces a single summary vector (B, d_model).
    """
    def __init__(self, cfg: XCAConfig, name: str):
        super().__init__(name=name)
        self.cfg = cfg
        self.q_proj = layers.Dense(cfg.d_model, name="q_proj")
        self.kv_proj = layers.Dense(cfg.d_model, name="kv_proj")
        self.mha = layers.MultiHeadAttention(
            num_heads=int(cfg.num_heads),
            key_dim=int(cfg.d_model // cfg.num_heads),
            dropout=float(cfg.dropout),
            name="mha",
        )
        self.ln = layers.LayerNormalization(name="ln") if cfg.use_layernorm else None

    def call(self, center, tokens, training: Optional[bool] = None):
        # center: (B, F)
        # tokens: (B, T_w, F)
        q = self.q_proj(center)[:, None, :]     # (B, 1, d)
        kv = self.kv_proj(tokens)               # (B, T_w, d)
        attn = self.mha(query=q, value=kv, key=kv, training=training)  # (B, 1, d)
        y = attn[:, 0, :]                       # (B, d)
        if self.ln is not None:
            y = self.ln(y, training=training)
        return y


class XCAEncoder(layers.Layer):
    """
    Variants:
      - "xca_past_mlp"                 : past-only cross-attn summary -> MLP
      - "xca_bidir_mlp"                : past + future summaries -> MLP (optionally gated inside MLP)
      - "xca_bidir_fuseattn_mlp"       : build small token set and run fusion attention -> MLP

    Output: (B, d_model) encoder embedding (to feed your decoder head).
    """
    def __init__(self, variant: str, cfg: XCAConfig, name: str = "xca_encoder"):
        super().__init__(name=name)
        self.variant = str(variant)
        self.cfg = cfg

        # Shared projections for center/tokens
        self.in_proj = layers.Dense(cfg.d_model, name="in_proj")
        self.center_proj = layers.Dense(cfg.d_model, name="center_proj")

        # Per-branch cross-attn
        self.past_attn = CrossAttnSummarizer(cfg, name="past_attn")
        self.future_attn = CrossAttnSummarizer(cfg, name="future_attn")

        # Fusion attention (only used in variant 3)
        self.fuse_mha = layers.MultiHeadAttention(
            num_heads=int(cfg.num_heads),
            key_dim=int(cfg.d_model // cfg.num_heads),
            dropout=float(cfg.dropout),
            name="fuse_mha",
        )
        self.fuse_ln = layers.LayerNormalization(name="fuse_ln") if cfg.use_layernorm else None

        # Final MLP + output proj
        self.out_mlp_hidden = int(cfg.mlp_hidden)
        self.out_mlp_layers = int(cfg.mlp_layers)
        self.drop = float(cfg.dropout)
        self.out_proj = layers.Dense(cfg.d_model, name="out_proj")
        self.out_ln = layers.LayerNormalization(name="out_ln") if cfg.use_layernorm else None

    def call(self, x_in, training: Optional[bool] = None, **kwargs):
        # x_in: (B, T, F)
        past, center, future = _split_past_center_future(x_in)

        past_tok = self.in_proj(past)
        future_tok = self.in_proj(future)
        center_e = self.center_proj(center)

        if self.variant == "xca_past_mlp":
            m_p = self.past_attn(center, past, training=training)
            z = ops.concatenate([m_p, center_e], axis=-1)

        elif self.variant == "xca_bidir_mlp":
            m_p = self.past_attn(center, past, training=training)
            m_f = self.future_attn(center, future, training=training)
            z = ops.concatenate([m_p, m_f, center_e], axis=-1)

        elif self.variant == "xca_bidir_fuseattn_mlp":
            # Token-level fusion: fusion query = center_e, keys/values = all window tokens
            # Build tokens in d_model space
            tokens = ops.concatenate([past_tok, future_tok], axis=1)  # (B, T-1, d)
            q = center_e[:, None, :]                                 # (B, 1, d)
            fused = self.fuse_mha(query=q, value=tokens, key=tokens, training=training)  # (B,1,d)
            fused = fused[:, 0, :]                                   # (B,d)
            if self.fuse_ln is not None:
                fused = self.fuse_ln(fused, training=training)
            z = ops.concatenate([fused, center_e], axis=-1)

        else:
            raise ValueError(f"Unknown XCAEncoder variant: {self.variant}")

        h = _mlp(z, hidden=self.out_mlp_hidden, layers_n=self.out_mlp_layers, dropout=self.drop, name="fusion_mlp")
        y = self.out_proj(h)
        if self.out_ln is not None:
            y = self.out_ln(y, training=training)
        return y
