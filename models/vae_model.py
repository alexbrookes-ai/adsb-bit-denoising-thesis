# models/vae_model.py
import tensorflow as tf
from keras import Model, ops
from keras.metrics import Mean
import training.losses as losses
from models.sampling import Sampling

# -------------------------
# Input normalization helpers
# -------------------------
def _as_named_inputs(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, (tuple, list)):
        if len(x) >= 2:
            return {"x_in": x[0], "adj_in": x[1]}
        elif len(x) == 1:
            return {"x_in": x[0]}
        else:
            raise ValueError("Empty input sequence provided to VAE.")
    return {"x_in": x}

def _pool_time_if_sequence(t):
    if getattr(t, "shape", None) is not None and t.shape.rank == 3:
        return tf.reduce_mean(t, axis=1)
    try:
        return tf.cond(
            tf.equal(tf.rank(t), 3),
            lambda: tf.reduce_mean(t, axis=1),
            lambda: t,
        )
    except Exception:
        return t

def _unpack_batch(data):
    if isinstance(data, (tuple, list)):
        if len(data) == 2:
            return data[0], data[1], None
        if len(data) >= 3:
            return data[0], data[1], data[2]
    if isinstance(data, dict):
        x = data.get("x", data.get("inputs", data))
        y = data.get("y", data.get("targets"))
        sw = data.get("sample_weight")
        return x, y, sw
    return data, None, None

def _recon_type(loss_cfg: dict) -> str:
    try:
        return str((loss_cfg or {}).get("recon_type", "")).lower().strip()
    except Exception:
        return ""

def _is_mdn_nll_recon_type(loss_cfg: dict) -> bool:
    return _recon_type(loss_cfg) in ("mdn_moe_nll",)

# -------------------------
# VAE Model Class
# -------------------------
class VAE(Model):
    def __init__(self, encoder, decoder, beta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = float(beta)
        self.reparam = Sampling(name="reparam")
        self._loss_cfg = {}

        self.total_loss_tracker = Mean(name="total_loss")
        self.recon_loss_tracker = Mean(name="reconstruction_loss")
        self.kl_loss_tracker = Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
        ]

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None):
        import training.losses as losses_mod
        
        # 1. Flexible Unpacking
        if isinstance(y_pred, dict):
            recon_x = y_pred.get("recon_x")
            gate, experts = y_pred.get("gate"), y_pred.get("experts")
            z_mean = y_pred.get("z_mean", getattr(self, "z_mean", None))
            z_log_var = y_pred.get("z_log_var", getattr(self, "z_log_var", None))
        else:
            # Standard fallback (Deep Forest / baseline)
            recon_x, gate, experts = y_pred, None, None
            z_mean = getattr(self, "z_mean", None)
            z_log_var = getattr(self, "z_log_var", None)

        # 2. Select Loss Path
        if gate is not None and experts is not None:
            total_loss, recon_loss, kl_loss = losses_mod.vae_loss_mdn(
                y, recon_x, z_mean, z_log_var, beta=getattr(self, "beta", 1.0),
                gate_log_pi=gate, expert_logits=experts
            )
        else:
            total_loss, recon_loss, kl_loss = losses_mod.vae_loss(
                y, recon_x, z_mean, z_log_var, beta=getattr(self, "beta", 1.0)
            )

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return total_loss

    def train_step(self, data):
        x, y, sw = _unpack_batch(data)
        
        # FIX: Ensure x matches the encoder's expected input name ('x_in')
        x_input = _as_named_inputs(x)
        
        with tf.GradientTape() as tape:
            y_pred = self(x_input, training=True)
            loss = self.compute_loss(x_input, y, y_pred, sample_weight=sw)
        
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y, sw = _unpack_batch(data)
        x_input = _as_named_inputs(x) # Add this
        y_pred = self(x_input, training=False)
        self.compute_loss(x_input, y, y_pred, sample_weight=sw)
        return {m.name: m.result() for m in self.metrics}

    def set_loss_config(self, loss_cfg: dict):
        self._loss_cfg = dict(loss_cfg or {})
        configure = getattr(losses, "configure_loss", None)
        if callable(configure):
            configure(self._loss_cfg)

    def call(self, inputs, training=False):
        # 1. Encode
        z_mean, z_log_var, z = self.encoder(inputs, training=training)

        # 2. Time Pooling
        if len(z.shape) == 3:
            z = tf.reduce_mean(z, axis=1)
            z_mean = tf.reduce_mean(z_mean, axis=1)
            z_log_var = tf.reduce_mean(z_log_var, axis=1)

        # 3. Decode
        decoder_output = self.decoder(z, training=training)

        # 4. Standardized Dict Output
        if isinstance(decoder_output, (list, tuple)) and len(decoder_output) == 3:
            # MDN Path
            return {
                "recon_x": decoder_output[0],
                "gate": decoder_output[1],
                "experts": decoder_output[2],
                "z_mean": z_mean,
                "z_log_var": z_log_var
            }
        
        # Standard Path (MLP / Deep Forest)
        return {
            "recon_x": decoder_output,
            "gate": None,
            "experts": None,
            "z_mean": z_mean,
            "z_log_var": z_log_var
        }

    def _encode_pool_and_sample(self, x, training: bool):
        enc_out = self.encoder(x, training=training)
        if isinstance(enc_out, (list, tuple)):
            z_mean, z_log_var = enc_out[0], enc_out[1]
        else:
            z_mean, z_log_var = enc_out["z_mean"], enc_out["z_log_var"]

        z_mean_v = _pool_time_if_sequence(z_mean)
        z_log_v = _pool_time_if_sequence(z_log_var)
        z_vec = self.reparam([z_mean_v, z_log_v])
        return z_mean_v, z_log_v, z_vec

    def get_config(self):
        return {"beta": float(self.beta)}