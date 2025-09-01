# models/registry.py
"""
Custom object registry for model (de)serialization.

Drop this file at: ANT_Center_Git/models/registry.py

Import this module BEFORE calling keras.models.load_model(...) so that
all custom objects are registered and deserializable.

We register under multiple keys:
  - Plain name: "SinePositionalEncoding", "Sampling", "GraphConv", "LocalSelfAttention1D"
  - Namespaced: "ANT", "Custom" (covers various save-time package choices)
"""

from __future__ import annotations

import os

# Keras 3 first, TF 2.x fallback
try:
    from keras.saving import register_keras_serializable
except Exception:  # pragma: no cover
    from tensorflow.keras.utils import register_keras_serializable  # type: ignore

# Optional TF2 fallback map
try:
    from tensorflow.keras.utils import get_custom_objects as _get_custom_objects  # type: ignore
except Exception:  # Keras 3 no longer uses this
    _get_custom_objects = None


def _vlog(msg: str):
    if os.environ.get("EXP1_VERBOSE_REGISTRY", "0") == "1":
        print(f"[REGISTRY] {msg}")


# --- Import your modules so their own decorators/side effects run ---
# These imports should not raise even if some modules are absent in a given variant.
_sampling = None
_gnn = None
_transformers = None

try:
    from models.sampling import Sampling as _Sampling  # noqa: F401
    _sampling = _Sampling
    _vlog("Imported models.sampling.Sampling")
except Exception as e:
    _vlog(f"models.sampling not available: {e}")

try:
    from models.gnn import GraphConv as _GraphConv, LocalSelfAttention1D as _LocalSelfAttention1D  # noqa: F401
    _gnn = (_GraphConv, _LocalSelfAttention1D)
    _vlog("Imported models.gnn.{GraphConv, LocalSelfAttention1D}")
except Exception as e:
    _vlog(f"models.gnn not available: {e}")

try:
    from models.transformer_layers import SinePositionalEncoding as _SPE  # noqa: F401
    _transformers = _SPE
    _vlog("Imported models.transformer_layers.SinePositionalEncoding")
except Exception as e:
    _vlog(f"models.transformer_layers not available: {e}")


def _register_many(cls, base_name: str):
    """
    Register a class under several keys to maximize deserialization compatibility.
    """
    # Keras 3 registry keys
    try:
        register_keras_serializable(package="")(cls)  # sometimes saved without a package
    except Exception:
        pass
    try:
        register_keras_serializable(package="ANT", name=base_name)(cls)
    except Exception:
        pass
    try:
        register_keras_serializable(package="Custom", name=base_name)(cls)
    except Exception:
        pass

    # TF 2.x custom objects fallback
    if _get_custom_objects is not None:
        try:
            _get_custom_objects()[base_name] = cls
        except Exception:
            pass


# --- Re-register under plain & namespaced keys (belt-and-suspenders) ---

if _transformers is not None:
    _register_many(_transformers, "SinePositionalEncoding")
    _vlog("Registered SinePositionalEncoding under multiple keys")

if _sampling is not None:
    _register_many(_sampling, "Sampling")
    _vlog("Registered Sampling under multiple keys")

if _gnn is not None:
    _GraphConv, _LocalSelfAttention1D = _gnn
    _register_many(_GraphConv, "GraphConv")
    _register_many(_LocalSelfAttention1D, "LocalSelfAttention1D")
    _vlog("Registered GraphConv and LocalSelfAttention1D under multiple keys")


# Public no-op function you can call to ensure this file was imported.
def ensure_registry_loaded():
    """Call this in scripts to make intent explicit."""
    _vlog("Registry loaded and custom objects registered.")
