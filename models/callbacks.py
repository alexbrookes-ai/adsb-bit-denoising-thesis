# models/callbacks.py
import os
import csv
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import tensorflow as tf
from keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger,
    TensorBoard,
    TerminateOnNaN,
)

# Optional import; used to find ScalarGate layers robustly
try:
    from models.custom_layers.scalar_gate import ScalarGate
except Exception:
    ScalarGate = None  # fallback: we will also match by name "gate_*"


def _get_current_lr(optimizer) -> float:
    """Resolve optimizer LR whether it's a float, tensor, schedule, etc."""
    lr = optimizer.learning_rate
    try:
        lr_t = tf.convert_to_tensor(lr)
        return float(tf.keras.backend.get_value(lr_t))
    except Exception:
        try:
            return float(lr.numpy())
        except Exception:
            try:
                return float(lr)
            except Exception:
                return float(tf.keras.backend.get_value(getattr(optimizer, "lr", lr)))


# ---- recursive layer traversal ---------------------------------------------

def _is_keras_layer(x) -> bool:
    return isinstance(x, (tf.keras.layers.Layer, tf.keras.Model))

def _walk_layers(root) -> Iterable[tf.keras.layers.Layer]:
    """
    Yield all sublayers (recursively) of a Keras Model/Layer.
    Handles nested Models, wrappers (TimeDistributed), RNN cells, and common
    custom attributes like 'encoder'/'decoder'.
    """
    seen = set()

    def visit(layer):
        lid = id(layer)
        if lid in seen or not _is_keras_layer(layer):
            return
        seen.add(lid)
        yield layer

        # Standard container of sublayers (Sequential/Model, custom Models)
        if hasattr(layer, "layers"):
            for sub in getattr(layer, "layers", []):
                if _is_keras_layer(sub):
                    yield from visit(sub)

        # Common wrapper/holder attributes that point to a single layer/model
        for attr in ("layer", "cell", "encoder", "decoder", "backbone", "base_layer", "model"):
            sub = getattr(layer, attr, None)
            if _is_keras_layer(sub):
                yield from visit(sub)

        # Some wrappers keep inner layers in a list-like attr (rare, but cheap to check)
        for attr in ("submodules", "children", "blocks"):
            sub = getattr(layer, attr, None)
            if isinstance(sub, (list, tuple)):
                for s in sub:
                    if _is_keras_layer(s):
                        yield from visit(s)

    if _is_keras_layer(root):
        yield from visit(root)


class LRLogger(tf.keras.callbacks.Callback):
    """Logs learning rate to stdout and TensorBoard."""
    def __init__(self, tb_writer=None):
        super().__init__()
        self.tb_writer = tb_writer

    def on_epoch_end(self, epoch, logs=None):
        lr = _get_current_lr(self.model.optimizer)
        print(f"[LR] epoch={epoch:03d} lr={lr:.6g}")
        if self.tb_writer is not None:
            with self.tb_writer.as_default():
                tf.summary.scalar("lr", lr, step=epoch)
                self.tb_writer.flush()


class NaNInfHalt(tf.keras.callbacks.Callback):
    """Stops training if any logged metric is NaN or inf (TerminateOnNaN only covers NaN)."""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for k, v in logs.items():
            try:
                if v is not None and not np.isfinite(v):
                    print(f"[HALT] metric {k} became non-finite ({v}); stopping.")
                    self.model.stop_training = True
                    return
            except Exception:
                pass


class GateTracker(tf.keras.callbacks.Callback):
    """
    Tracks ScalarGate layers over epochs.
    - Prints gate values each epoch.
    - Writes CSV to <run_dir>/gate_log.csv
    - Logs to TensorBoard (scalars under 'gates/<layer_name>')
    """
    def __init__(self, run_dir: Path, gate_layer_names: Optional[Iterable[str]] = None):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.csv_path = self.run_dir / "gate_log.csv"
        self.tb_writer = tf.summary.create_file_writer(str(self.run_dir / "tb"))
        self.gate_layer_names = set(gate_layer_names) if gate_layer_names else None
        self._layers: List[tf.keras.layers.Layer] = []
        self._csv_header_written = False

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    def _is_gate_layer(self, layer) -> bool:
        if self.gate_layer_names:
            return layer.name in self.gate_layer_names
        if ScalarGate is not None and isinstance(layer, ScalarGate):
            return True
        return getattr(layer, "name", "").lower().startswith("gate_")

    @staticmethod
    def _sigmoid(x: float) -> float:
        try:
            return float(1.0 / (1.0 + np.exp(-float(x))))
        except Exception:
            return float("nan")

    def _extract_gate_value(self, layer) -> Optional[float]:
        """
        Try to infer an effective gate value in [0,1].
        Prefer scalar variables (assumed as logits) -> apply sigmoid.
        """
        # Variables (trainable and non-trainable)
        for var in list(layer.trainable_variables) + list(layer.non_trainable_variables):
            try:
                shape = tuple(var.shape.as_list())
            except Exception:
                shape = tuple(var.shape)
            if shape in [(), (1,)]:
                val = float(tf.keras.backend.get_value(var))
                return self._sigmoid(val)

        # Fallback: single scalar weight via get_weights()
        try:
            weights = layer.get_weights()
            if len(weights) == 1:
                w = np.array(weights[0])
                if w.shape in [(), (1,)]:
                    return self._sigmoid(float(w.reshape(-1)[0]))
        except Exception:
            pass

        return None

    def on_train_begin(self, logs=None):
        # Discover gate layers recursively across the whole model graph
        all_layers = list(_walk_layers(self.model))

        if self.gate_layer_names:
            # Keep only requested names that actually exist
            chosen = [ly for ly in all_layers if getattr(ly, "name", None) in self.gate_layer_names]
        else:
            chosen = [ly for ly in all_layers if self._is_gate_layer(ly)]

        # Deduplicate while preserving order
        seen = set()
        self._layers = []
        for ly in chosen:
            if id(ly) not in seen:
                seen.add(id(ly))
                self._layers.append(ly)

        if not self._layers:
            print("[GateTracker] No gate layers found.")
        else:
            names = ", ".join([ly.name for ly in self._layers])
            print(f"[GateTracker] Tracking gates: {names}")

    def on_epoch_end(self, epoch, logs=None):
        if not self._layers:
            return

        row = {"epoch": int(epoch)}
        msg_parts = []
        for ly in self._layers:
            gv = self._extract_gate_value(ly)
            key = ly.name
            row[key] = np.nan if gv is None else float(gv)
            msg_parts.append(f"{key}={row[key]:.4f}" if gv is not None else f"{key}=NA")

            # TensorBoard scalar
            with self.tb_writer.as_default():
                if gv is not None:
                    tf.summary.scalar(f"gates/{key}", row[key], step=epoch)

        self.tb_writer.flush()
        print("[GATES]", ", ".join(msg_parts))

        # Write CSV
        write_header = not self._csv_header_written and not self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch"] + [ly.name for ly in self._layers])
            if write_header:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)


def build_callbacks(
    run_dir: str,
    monitor: str = "loss",
    mode: str = "min",
    patience: int = 12,
    save_best: bool = True,
    tensorboard: bool = True,
    log_lr: bool = True,
    gate_names: Optional[Iterable[str]] = None,
) -> List[tf.keras.callbacks.Callback]:
    """
    Factory that assembles a sensible default callback stack for our VAEs.

    Args:
        run_dir: directory for logs/checkpoints.
        monitor: metric to monitor (e.g., "loss", "val_loss", "reconstruction_loss", "val_reconstruction_loss").
        mode: "min" or "max".
        patience: EarlyStopping/ReduceLROnPlateau patience.
        save_best: whether to save best checkpoint.
        tensorboard: enable TensorBoard logging.
        log_lr: log learning rate each epoch.
        gate_names: optional iterable of gate layer names to track; if None, auto-detect.

    Returns:
        List of callbacks.
    """
    run_dir = Path(run_dir)
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)
    (run_dir / "tb").mkdir(parents=True, exist_ok=True)

    cbs: List[tf.keras.callbacks.Callback] = []

    # Always include CSV logging of metrics
    cbs.append(CSVLogger(str(run_dir / "training_log.csv"), append=True))

    # Terminate on NaN, and custom halt on inf
    cbs.append(TerminateOnNaN())
    cbs.append(NaNInfHalt())

    # LR scheduler + logging
    cbs.append(
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=max(2, patience // 3),
            min_lr=1e-6,
            cooldown=1,
            verbose=1,
            mode=mode,
        )
    )

    # Early stopping with weight restore
    cbs.append(
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            mode=mode,
            verbose=1,
        )
    )

    # Best checkpoint
    if save_best:
        cbs.append(
            ModelCheckpoint(
                filepath=str(run_dir / "ckpt" / "best.keras"),
                monitor=monitor,
                save_best_only=True,
                save_weights_only=False,
                mode=mode,
                verbose=1,
            )
        )

    # TensorBoard
    tb_cb = None
    if tensorboard:
        tb_cb = TensorBoard(
            log_dir=str(run_dir / "tb"),
            histogram_freq=0,
            write_graph=False,
            write_images=False,
            profile_batch=0,
            update_freq="epoch",
        )
        cbs.append(tb_cb)

    # LR logger (to TB + stdout)
    if log_lr:
        tb_writer = getattr(tb_cb, "_writers", {}).get("train") if tb_cb is not None else None
        cbs.append(LRLogger(tb_writer))

    # Gate tracker (auto-detects if names not provided)
    cbs.append(GateTracker(run_dir=run_dir, gate_layer_names=gate_names))

    return cbs

