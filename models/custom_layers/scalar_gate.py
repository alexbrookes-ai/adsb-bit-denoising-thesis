# models/custom_layers/scalar_gate.py
import tensorflow as tf
from tensorflow.keras import layers

def logit_from_p(p: float) -> float:
    # clip avoids inf at 0/1
    p = float(min(max(p, 1e-6), 1 - 1e-6))
    return float(tf.math.log(p) - tf.math.log(1.0 - p))

class ScalarGate(layers.Layer):
    """
    Scalar gate: y = sigmoid(gate_logit / tau) * x

    Args:
        init_p: initial gate probability in (0,1).
        temperature: initial temperature tau (>0). tau<1 sharpens, tau>1 smooths.
        learnable_temperature: if True, tau is learned (positive via exp()).
        temp_l2: tiny L2 regularizer strength on log(tau) (centers tau at 1.0).
        temperature_bounds: (lo, hi) clamp for tau during forward pass.
    """
    def __init__(
        self,
        init_p: float = 0.5,
        temperature: float = 1.0,
        learnable_temperature: bool = False,
        temp_l2: float = 1e-6,
        temperature_bounds=(0.1, 10.0),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.init_p = float(init_p)
        self.init_temperature = float(max(temperature, 1e-6))
        self.learnable_temperature = bool(learnable_temperature)
        self.temp_l2 = float(temp_l2)
        self.temperature_bounds = tuple(temperature_bounds)

    def build(self, input_shape):
        # Gate logit (trainable)
        init_logit = logit_from_p(self.init_p)  # 0.5->0.0, 0.7->~0.847, 0.9->~2.197
        self.gate_logit = self.add_weight(
            name="gate_logit",
            shape=(),
            initializer=tf.keras.initializers.Constant(init_logit),
            trainable=True,
        )

        # Temperature (optionally trainable, kept positive via exp)
        if self.learnable_temperature:
            self.log_tau = self.add_weight(
                name="log_temperature",
                shape=(),
                initializer=tf.keras.initializers.Constant(tf.math.log(self.init_temperature)),
                trainable=True,
            )
        else:
            # Store as a non-trainable tensor
            self.log_tau = tf.constant(tf.math.log(self.init_temperature), dtype=tf.float32)

        super().build(input_shape)

    def call(self, x):
        # Recover tau and clamp to a safe range
        tau = tf.exp(self.log_tau)
        lo, hi = self.temperature_bounds
        tau = tf.clip_by_value(tau, lo, hi)

        # Gate value
        g = tf.sigmoid(self.gate_logit / tau)

        # Tiny L2 on log(tau) => centers tau at 1.0 (since log(1)=0)
        if self.learnable_temperature and self.temp_l2 > 0.0:
            self.add_loss(self.temp_l2 * tf.square(self.log_tau))

        return g * x

    def get_config(self):
        base = super().get_config()
        base.update({
            "init_p": self.init_p,
            "temperature": self.init_temperature,
            "learnable_temperature": self.learnable_temperature,
            "temp_l2": self.temp_l2,
            "temperature_bounds": self.temperature_bounds,
        })
        return base

