#!/usr/bin/env python3
"""
Model building and compilation.

DROP-IN (updated 2026-01-17)

Changes:
- Forces Keras compile(jit_compile=False) to avoid surprise XLA compilation.
- Adds optional config knobs:
    training.run_eagerly (default False)
    training.steps_per_execution (default 1)
- Keeps TF/Keras imports lazy.
- Warmup uses the encoder’s preferred input style (named vs tuple) to avoid warnings.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from experiments.core.loss_config import LossConfigurator
from experiments.builders.adjacency import AdjacencyBuilder
from experiments.data.superwindow import SuperwindowPacker


class ModelBuilder:
    """Builds and compiles VAE models."""

    def __init__(self, config: Dict[str, Any], init_data: Dict[str, Any]):
        self.config = config
        self.init_data = init_data
        self.variant = self._get_variant()

        # Process data transformations (should not import TF)
        self.superwindow = SuperwindowPacker(config)
        self.adjacency = AdjacencyBuilder(config)

    def _get_variant(self) -> str:
        return str(self.config.get("model_type", "vae"))

    def build(self):
        # Import TF/Keras-touching stuff lazily (critical)
        from models.vae_builder import build_vae

        # 1) Apply superwindow packing
        X, Y = self.init_data["X"], self.init_data["Y"]
        (X_sw, Y_sw), (time_steps, feats) = self.superwindow.pack(X, Y, self.variant)

        # 2) Build adjacency if needed
        A = self.adjacency.build(X_sw, self.variant)

        # 3) Update config with input shape
        self.config["input_shape"] = [int(time_steps), int(feats)]
        self.config.setdefault("encoder", {})["input_length"] = int(time_steps)
        self.config["encoder"]["input_channels"] = int(feats)

        # 4) Configure loss (global losses.py config + config normalization)
        LossConfigurator.configure(self.config)

        # 5) Build VAE
        vae = build_vae(self.config)

        # 6) Inject loss config into model (best-effort)
        self._inject_loss_config(vae)

        # 7) Compile (force NO XLA)
        optimizer = self._make_optimizer()
        train_cfg = (self.config.get("training", {}) or {})
        run_eagerly = bool(train_cfg.get("run_eagerly", False))
        steps_per_execution = int(train_cfg.get("steps_per_execution", 1) or 1)

        try:
            vae.compile(
                optimizer=optimizer,
                jit_compile=False,
                run_eagerly=run_eagerly,
                steps_per_execution=steps_per_execution,
            )
        except TypeError:
            # Older Keras may not support some kwargs
            vae.compile(optimizer=optimizer, run_eagerly=run_eagerly)

        # 8) Warmup forward pass (use correct input structure)
        self._warmup_forward_pass(vae, X_sw, A)

        print(f"[MODEL] Built {self.variant} with input_shape={self.config['input_shape']}")
        return vae

    def _make_optimizer(self):
        import keras
        opt_cfg = self.config.get("optimizer", {}) or {}
        lr = float(opt_cfg.get("learning_rate", 1e-3))
        clipnorm = float(opt_cfg.get("clipnorm", 1.0))
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)

    def _inject_loss_config(self, vae) -> None:
        loss_cfg = self.config.get("loss", {})
        if not isinstance(loss_cfg, dict) or not loss_cfg:
            return

        for method_name in ["set_loss_config", "set_loss_cfg", "configure_loss"]:
            method = getattr(vae, method_name, None)
            if callable(method):
                try:
                    method(loss_cfg)
                    print(f"[MODEL] Loss injected via {method_name}()")
                    return
                except Exception as e:
                    print(f"[WARN] {method_name}() failed: {e}")

        for attr in ["cfg", "config", "_config", "hparams"]:
            if hasattr(vae, attr):
                try:
                    obj = getattr(vae, attr)
                    if isinstance(obj, dict):
                        obj.setdefault("loss", {}).update(loss_cfg)
                        setattr(vae, attr, obj)
                        print(f"[MODEL] Loss injected into vae.{attr}")
                        return
                except Exception as e:
                    print(f"[WARN] Injection into {attr} failed: {e}")

    # -------------------------------
    # Warmup helpers
    # -------------------------------
    def _detect_encoder_input_style(self, vae, dummy_x, dummy_a) -> Tuple[str, Optional[str]]:
        enc = getattr(vae, "encoder", None)
        if enc is None:
            return "raw", None

        try:
            if dummy_a is not None:
                enc({"x_in": dummy_x, "adj_in": dummy_a}, training=False)
            else:
                enc({"x_in": dummy_x}, training=False)
            return "named", "encoder accepts dict with x_in[/adj_in]"
        except Exception:
            pass

        try:
            if dummy_a is not None:
                enc((dummy_x, dummy_a), training=False)
                return "tuple", "encoder accepts tuple (x, adj)"
            else:
                enc(dummy_x, training=False)
                return "raw", "encoder accepts raw tensor"
        except Exception:
            pass

        return "raw", "could not infer; will fall back to tuple/raw"

    def _warmup_forward_pass(self, vae, X_sw, A) -> None:
        print("[MODEL] Warmup forward pass...")
        try:
            dummy_x = X_sw[:2]
            dummy_a = A[:2] if A is not None else None

            style, detail = self._detect_encoder_input_style(vae, dummy_x, dummy_a)
            if detail:
                print(f"[MODEL] Warmup input style: {style} ({detail})")

            if style == "named":
                if dummy_a is not None:
                    vae({"x_in": dummy_x, "adj_in": dummy_a}, training=False)
                else:
                    vae({"x_in": dummy_x}, training=False)
            else:
                if dummy_a is not None:
                    vae((dummy_x, dummy_a), training=False)
                else:
                    vae(dummy_x, training=False)

            print("[MODEL] Warmup successful")
        except Exception as e:
            print(f"[WARN] Warmup failed: {e}")
