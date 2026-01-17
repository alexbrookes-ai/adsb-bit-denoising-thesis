"""
experiments/core/environment.py
----------------------------------------------------------------------
Environment setup: TensorFlow, GPU, threads, etc.
"""

import os
import tensorflow as tf


def setup_environment(intra_threads=8, inter_threads=8, gpu_mem_growth=True):
    """
    Setup TensorFlow environment before any other imports.
    
    Args:
        intra_threads: Intra-op parallelism threads
        inter_threads: Inter-op parallelism threads
        gpu_mem_growth: Enable GPU memory growth
    """
    # 1. Set environment flags FIRST
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    os.environ["TF_ENABLE_XLA"] = "0"
    os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"
    
    # 2. Configure GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus and gpu_mem_growth:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"[ENV] GPU memory growth enabled for {len(gpus)} device(s)")
        except Exception as e:
            print(f"[ENV WARN] GPU config failed: {e}")
    
    # 3. Set threading
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra_threads)
        tf.config.threading.set_inter_op_parallelism_threads(inter_threads)
        print(f"[ENV] Threads: intra={intra_threads}, inter={inter_threads}")
    except Exception as e:
        print(f"[ENV WARN] Thread config failed: {e}")
    
    # 4. Disable JIT for stability
    tf.config.optimizer.set_jit(False)
    tf.config.run_functions_eagerly(False)
    
    print("[ENV] TensorFlow environment initialized")


def apply_performance_config(config: dict):
    """
    Apply performance settings from config (if not already done).
    
    Args:
        config: Config dictionary with optional 'performance' section
    """
    perf = config.get("performance", {})
    if not isinstance(perf, dict):
        return
    
    intra = int(perf.get("intra_threads", 8))
    inter = int(perf.get("inter_threads", 8))
    
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
        print(f"[PERF] Threads updated: intra={intra}, inter={inter}")
    except Exception as e:
        print(f"[PERF WARN] Could not update threads: {e}")
    
    # GPU memory cap (optional, already using growth)
    gpu_mem_mb = int(perf.get("gpu_mem_cap_mb", 0))
    if gpu_mem_mb > 0:
        print(f"[PERF] Target GPU memory limit: {gpu_mem_mb} MB (growth enabled)")