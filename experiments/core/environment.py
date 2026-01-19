"""
experiments/core/environment.py
----------------------------------------------------------------------
Environment setup: TensorFlow, GPU, threads, etc.

DROP-IN (updated 2026-01-17)

Key fixes:
- Hard-disable XLA auto-clustering (env + tf.config + Keras compile will also do it).
- Disable Grappler layout optimizer to avoid:
    meta_optimizer.cc layout failed ... TransposeNHWCToNCHW-LayoutOptimizer
  and to prevent surprise graph compilation stalls.
- Keep TF import lazy and after env vars are set.
"""

from __future__ import annotations

import os


def _set_env_defaults():
    """
    Set TF-related env vars BEFORE tensorflow is imported anywhere.
    Safe to call multiple times.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    # Disable XLA auto-jit / auto-clustering
    # (Keras compile(jit_compile=False) is still recommended as an extra guard)
    os.environ.setdefault("TF_ENABLE_XLA", "0")
    os.environ.setdefault("TF_XLA_FLAGS", "--tf_xla_auto_jit=0 --tf_xla_enable_xla_devices=false")

    # Avoid GPU thread contention weirdness
    os.environ.setdefault("TF_GPU_THREAD_MODE", "gpu_private")

    # Optional: can reduce CPU variability/noise (leave commented unless you want it)
    # os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

    # Optional allocator choice (can help fragmentation on some systems)
    # os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")


def setup_environment(intra_threads=8, inter_threads=8, gpu_mem_growth=True, disable_layout_optimizer=True):
    """
    Setup TensorFlow environment BEFORE any other tensorflow/keras imports happen.

    Args:
        intra_threads: Intra-op parallelism threads
        inter_threads: Inter-op parallelism threads
        gpu_mem_growth: Enable GPU memory growth
        disable_layout_optimizer: Disable Grappler layout optimizer (recommended)
    """
    _set_env_defaults()

    import tensorflow as tf

    # GPU memory growth (must occur early)
    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus and gpu_mem_growth:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[ENV] GPU memory growth enabled for {len(gpus)} device(s)")
    except Exception as e:
        print(f"[ENV WARN] GPU config failed: {e}")

    # Threads (must occur early)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(intra_threads))
        tf.config.threading.set_inter_op_parallelism_threads(int(inter_threads))
        print(f"[ENV] Threads: intra={intra_threads}, inter={inter_threads}")
    except Exception as e:
        print(f"[ENV WARN] Thread config failed: {e}")

    # Disable XLA JIT (extra guardrail)
    try:
        tf.config.optimizer.set_jit(False)
    except Exception as e:
        print(f"[ENV WARN] Could not disable JIT: {e}")

    # Disable Grappler layout optimizer (fixes your exact LayoutOptimizer error)
    if disable_layout_optimizer:
        try:
            tf.config.optimizer.set_experimental_options({
                "layout_optimizer": False,
            })
            print("[ENV] Grappler layout_optimizer disabled")
        except Exception as e:
            print(f"[ENV WARN] Could not disable layout_optimizer: {e}")

    # Keep default graph mode (fast), but allow toggling elsewhere
    try:
        tf.config.run_functions_eagerly(False)
    except Exception as e:
        print(f"[ENV WARN] Could not set eager/graph mode: {e}")

    print("[ENV] TensorFlow environment initialized")


def apply_performance_config(config: dict):
    """
    Apply performance settings from config (best effort).
    NOTE: Thread settings typically cannot be changed after TF initialization.
    """
    perf = config.get("performance", {})
    if not isinstance(perf, dict):
        return

    _set_env_defaults()
    import tensorflow as tf

    intra = int(perf.get("intra_threads", 8))
    inter = int(perf.get("inter_threads", 8))

    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
        print(f"[PERF] Threads updated: intra={intra}, inter={inter}")
    except Exception as e:
        print(f"[PERF WARN] Could not update threads (likely TF already initialized): {e}")

    # Optional: allow disabling layout optimizer from config too
    disable_layout = perf.get("disable_layout_optimizer", None)
    if disable_layout is not None:
        try:
            tf.config.optimizer.set_experimental_options({"layout_optimizer": (not bool(disable_layout))})
            print(f"[PERF] layout_optimizer set to {not bool(disable_layout)}")
        except Exception as e:
            print(f"[PERF WARN] Could not set layout_optimizer option: {e}")

    gpu_mem_mb = int(perf.get("gpu_mem_cap_mb", 0))
    if gpu_mem_mb > 0:
        print(f"[PERF] Target GPU memory limit: {gpu_mem_mb} MB (growth enabled)")
