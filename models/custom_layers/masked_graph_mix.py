# models/custom_layers/masked_graph_mix.py
from typing import Optional, Union
import numpy as np
from keras import layers, ops, initializers

class MaskedGraphMix(layers.Layer):
    """
    Message passing along nodes (bits) using a learnable weight matrix
    masked by a fixed adjacency. Mixes across N, then projects features.

      Input:  (B,T,N,F)
      Output: (B,T,N,H)
    """
    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int,
        mask: Union[np.ndarray, list],   # adjacency, shape (N, N)
        activation: Optional[str] = "relu",
        dropout: float = 0.0,
        name: str = "graph_mix",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.N = int(num_nodes)
        self.H = int(hidden_dim)

        # Store a numpy copy for serialization; accept array-like or eager tensor.
        if hasattr(mask, "numpy"):   # eager tensor case
            self._mask_numpy = mask.numpy().astype("float32")
        else:
            self._mask_numpy = np.array(mask, dtype="float32")

        self.act_name = activation if activation else None
        self.dp_rate = float(dropout) if dropout and dropout > 0 else 0.0

        self.activation_layer = layers.Activation(self.act_name) if self.act_name else None
        self.dropout_layer = layers.Dropout(self.dp_rate) if self.dp_rate > 0 else None
        self.norm = layers.LayerNormalization(epsilon=1e-5)

        # Will be created in build()
        self.W = None
        self.proj = None
        self.res_proj = None
        self._mask = None

    def build(self, input_shape):
        # Non-trainable mask weight for portability/serialization
        self._mask = self.add_weight(
            name="mask",
            shape=(self.N, self.N),
            initializer=initializers.Constant(self._mask_numpy),
            trainable=False,
        )

        # Learnable node-to-node mixing weights
        self.W = self.add_weight(
            name="W_nodes",
            shape=(self.N, self.N),
            initializer="glorot_uniform",
            trainable=True,
        )

        in_F = int(input_shape[-1])
        self.proj = layers.Dense(self.H, activation=None, name="proj")
        self.res_proj = None if in_F == self.H else layers.Dense(self.H, activation=None, name="res_proj")

        super().build(input_shape)

    def call(self, x, training=None):
        # x: (B,T,N,F)
        # Clip masked weights to keep early training stable.
        Wm = ops.clip(self.W * self._mask, -2.0, 2.0)  # (N,N)

        # Mix across node dimension N, keep features separate:
        # tensordot along N -> (B,T,F,N), then transpose to (B,T,N,F)
        y_nf = ops.tensordot(x, Wm, axes=[[2], [0]])
        y = ops.transpose(y_nf, (0, 1, 3, 2))

        # Project features to H and add residual
        y = self.proj(y)                                   # (B,T,N,H)
        r = x if self.res_proj is None else self.res_proj(x)  # (B,T,N,H)
        y = y + r

        if self.activation_layer is not None:
            y = self.activation_layer(y)
        y = self.norm(y)
        if self.dropout_layer is not None:
            y = self.dropout_layer(y, training=training)
        return y

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], self.N, self.H)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "num_nodes": self.N,
            "hidden_dim": self.H,
            "mask": self._mask_numpy.tolist(),
            "activation": self.act_name,
            "dropout": self.dp_rate,
            "name": self.name,
        })
        return cfg

    @classmethod
    def from_config(cls, config):
        # Rehydrate numpy mask
        mask_list = config.pop("mask")
        config["mask"] = np.array(mask_list, dtype="float32")
        return cls(**config)

