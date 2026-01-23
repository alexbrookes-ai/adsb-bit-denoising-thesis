#!/usr/bin/env python3
"""
experiments/builders/model_builder.py
----------------------------------------------------------------------
Model building and compilation.

DROP-IN (updated 2026-01-19)

Primary goal of this update:
- Prevent "silent fallback" where a GNN run accidentally builds/evaluates a CNN-like
  model (often due to missing/overwritten encoder config keys), producing identical
  eval CSVs across different run dirs.

Key changes:
- Normalizes encoder/decoder config: propagates encoder_type/decoder_type into
  config['encoder']['type'] / config['decoder']['type'] when missing.
- For GNN-like variants, enforces adjacency wiring:
    - Builds adjacency (A) and FAILS FAST if A is None (unless explicitly allowed).
    - Validates the built encoder expects adjacency (by inspecting encoder inputs).
- Adds strong debug prints:
    - resolved encoder/decoder tags
    - parameter counts
    - adjacency presence + shape
- Keeps TF/Keras imports lazy.
- Forces compile(jit_compile=False) + optional run_eagerly/steps_per_execution.
- Warmup uses the model’s preferred input style (named dict vs tuple vs raw).

Compatible with:
- models/vae_builder.py (your lazy-import builder)
- experiments/builders/adjacency.py and experiments/data/superwindow.py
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

    # ------------------------------------------------------------------
    # Variant + config normalization
    # ------------------------------------------------------------------
    def _get_variant(self) -> str:
        # Prefer top-level model_type, fall back to config['model']['model_type']
        v = self.config.get("model_type", None)
        if isinstance(v, str) and v.strip():
            return v.strip()
        m = self.config.get("model", {}) or {}
        v2 = m.get("model_type", None)
        if isinstance(v2, str) and v2.strip():
            return v2.strip()
        return "vae"

    def _resolve_encoder_tag(self, cfg: Dict[str, Any]) -> str:
        # Try common locations
        m = cfg.get("model", {}) or {}
        enc = m.get("encoder", None)
        if isinstance(enc, dict):
            for k in ("type", "name", "encoder_type"):
                v = enc.get(k, None)
                if isinstance(v, str) and v.strip():
                    return v.strip()

        enc2 = cfg.get("encoder", None)
        if isinstance(enc2, dict):
            for k in ("type", "name", "encoder_type"):
                v = enc2.get(k, None)
                if isinstance(v, str) and v.strip():
                    return v.strip()

        for k in ("encoder_type", "encoder", "encoder_name"):
            v = cfg.get(k, None)
            if isinstance(v, str) and v.strip():
                return v.strip()

        # Fallback: if variant looks like gnn, assume gnn-ish
        if "gnn" in str(cfg.get("model_type", "")).lower():
            return "gnn"
        return "unknown"

    def _resolve_decoder_tag(self, cfg: Dict[str, Any]) -> str:
        m = cfg.get("model", {}) or {}
        dec = m.get("decoder", None)
        if isinstance(dec, dict):
            for k in ("type", "name", "decoder_type"):
                v = dec.get(k, None)
                if isinstance(v, str) and v.strip():
                    return v.strip()

        dec2 = cfg.get("decoder", None)
        if isinstance(dec2, dict):
            for k in ("type", "name", "decoder_type"):
                v = dec2.get(k, None)
                if isinstance(v, str) and v.strip():
                    return v.strip()

        for k in ("decoder_type", "decoder", "decoder_name"):
            v = cfg.get(k, None)
            if isinstance(v, str) and v.strip():
                return v.strip()

        return "unknown"

    def _normalize_encoder_decoder_config(self) -> None:
        """
        Make sure encoder/decoder "type" lives where repo code most often expects:
          cfg['encoder']['type'] and cfg['decoder']['type'].

        This is the #1 place silent fallbacks happen when YAMLs use top-level
        encoder_type/decoder_type or nested model.encoder but downstream expects cfg['encoder'].
        """
        cfg = self.config

        # --- encoder ---
        enc_tag = self._resolve_encoder_tag(cfg)
        enc_cfg = cfg.get("encoder", None)
        if not isinstance(enc_cfg, dict):
            enc_cfg = {}
            cfg["encoder"] = enc_cfg

        if "type" not in enc_cfg and isinstance(enc_tag, str) and enc_tag != "unknown":
            enc_cfg["type"] = enc_tag

        # also copy top-level encoder_type into encoder.type if present
        top_enc = cfg.get("encoder_type", None)
        if "type" not in enc_cfg and isinstance(top_enc, str) and top_enc.strip():
            enc_cfg["type"] = top_enc.strip()

        # --- decoder ---
        dec_tag = self._resolve_decoder_tag(cfg)
        dec_cfg = cfg.get("decoder", None)
        if not isinstance(dec_cfg, dict):
            dec_cfg = {}
            cfg["decoder"] = dec_cfg

        if "type" not in dec_cfg and isinstance(dec_tag, str) and dec_tag != "unknown":
            dec_cfg["type"] = dec_tag

        top_dec = cfg.get("decoder_type", None)
        if "type" not in dec_cfg and isinstance(top_dec, str) and top_dec.strip():
            dec_cfg["type"] = top_dec.strip()

        # If variant suggests a GNN, set a few common "use adjacency" toggles
        # (harmless if unused, crucial if code checks one of these flags).
        v = str(cfg.get("model_type", "")).lower()
        if "gnn" in v:
            for k in ("use_adjacency", "with_adjacency", "expects_adjacency", "gnn_enabled"):
                enc_cfg.setdefault(k, True)

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self):
        # Import TF/Keras-touching stuff lazily (critical)
        from models.vae_builder import build_vae

        # 0) Normalize config to avoid silent fallbacks
        self._normalize_encoder_decoder_config()

        # 1) Apply superwindow packing
        X, Y = self.init_data["X"], self.init_data["Y"]
        (X_sw, Y_sw), (time_steps, feats) = self.superwindow.pack(X, Y, self.variant)

        # 2) Build adjacency if needed
        A = self.adjacency.build(X_sw, self.variant)

        # 3) Update config with input shape
        self.config["input_shape"] = [int(time_steps), int(feats)]
        enc_cfg = self.config.setdefault("encoder", {})
        if isinstance(enc_cfg, dict):
            enc_cfg["input_length"] = int(time_steps)
            enc_cfg["input_channels"] = int(feats)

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

        # 8) Guardrails + debug
        self._debug_model_summary(vae, A)

        # 9) Hard enforce adjacency wiring for GNN-like variants
        self._enforce_variant_wiring(vae, A)

        # 10) Warmup forward pass (use correct input structure)
        self._warmup_forward_pass(vae, X_sw, A)

        print(f"[MODEL] Built variant={self.variant}  input_shape={self.config['input_shape']}")
        return vae

    # ------------------------------------------------------------------
    # Optimizer / loss injection
    # ------------------------------------------------------------------
    def _make_optimizer(self):
        # Keep import lazy and TF-compatible
        from tensorflow import keras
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

    # ------------------------------------------------------------------
    # Debug + enforcement
    # ------------------------------------------------------------------
    def _count_params_safe(self, model) -> int:
        try:
            return int(model.count_params())
        except Exception:
            return -1

    def _debug_model_summary(self, vae, A) -> None:
        enc_tag = self._resolve_encoder_tag(self.config)
        dec_tag = self._resolve_decoder_tag(self.config)
        v = str(self.config.get("model_type", self.variant))

        n_total = self._count_params_safe(vae)
        n_enc = self._count_params_safe(getattr(vae, "encoder", None)) if hasattr(vae, "encoder") else -1
        n_dec = self._count_params_safe(getattr(vae, "decoder", None)) if hasattr(vae, "decoder") else -1

        a_shape = None
        try:
            if A is not None:
                a_shape = tuple(getattr(A, "shape", ()))
        except Exception:
            a_shape = None

        print(
            "[MODEL] Config tags: "
            f"model_type={v}  encoder={enc_tag}  decoder={dec_tag}  "
            f"adjacency={'yes' if A is not None else 'no'}"
            + (f" shape={a_shape}" if a_shape else "")
        )
        print(f"[MODEL] Param counts: total={n_total}  encoder={n_enc}  decoder={n_dec}")

    def _encoder_expects_adjacency(self, vae) -> bool:
        enc = getattr(vae, "encoder", None)
        if enc is None:
            return False

        try:
            ins = getattr(enc, "inputs", []) or []
        except Exception:
            ins = []

        for t in ins:
            try:
                name = str(getattr(t, "name", "")).lower()
                if "adj" in name or "graph" in name or "a_in" in name:
                    return True
            except Exception:
                pass

        # Secondary heuristic: multiple inputs often means (x, adj)
        try:
            return len(ins) >= 2
        except Exception:
            return False

    def _enforce_variant_wiring(self, vae, A) -> None:
        """
        FAIL FAST if a GNN-like variant is built without adjacency wiring.
        This is the most common root cause of "gnn results identical to cnn".
        """
        v = str(self.config.get("model_type", self.variant)).lower()
        strict = bool((self.config.get("training", {}) or {}).get("strict_variant_checks", True))

        if "gnn" not in v:
            return

        allow_null_A = False
        try:
            enc_cfg = self.config.get("encoder", {}) or {}
            allow_null_A = bool(enc_cfg.get("allow_null_adjacency", False))
        except Exception:
            allow_null_A = False

        if A is None and not allow_null_A:
            msg = (
                f"[ERR] Variant '{v}' expects adjacency, but AdjacencyBuilder returned A=None.\n"
                "This will often cause a non-graph fallback (and identical eval CSVs).\n"
                "Fix: ensure adjacency is enabled/configured for this model_type, or set:\n"
                "  encoder.allow_null_adjacency: true (NOT recommended)\n"
            )
            if strict:
                raise RuntimeError(msg)
            print(msg)

        expects_adj = self._encoder_expects_adjacency(vae)
        if not expects_adj and not allow_null_A:
            msg = (
                f"[ERR] Built variant '{v}' but encoder does NOT appear to accept adjacency input.\n"
                "Likely config normalization/fallback built a non-GNN encoder.\n"
                "Fix: ensure encoder type is correctly set (encoder.type) and encoder_factory\n"
                "adds an adj_in Input for gnn variants.\n"
            )
            if strict:
                raise RuntimeError(msg)
            print(msg)

    # ------------------------------------------------------------------
    # Warmup helpers
    # ------------------------------------------------------------------
    def _detect_encoder_input_style(self, vae, dummy_x, dummy_a) -> Tuple[str, Optional[str]]:
        enc = getattr(vae, "encoder", None)
        if enc is None:
            return "raw", None

        # 1) named dict
        try:
            if dummy_a is not None:
                enc({"x_in": dummy_x, "adj_in": dummy_a}, training=False)
            else:
                enc({"x_in": dummy_x}, training=False)
            return "named", "encoder accepts dict with x_in[/adj_in]"
        except Exception:
            pass

        # 2) tuple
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
