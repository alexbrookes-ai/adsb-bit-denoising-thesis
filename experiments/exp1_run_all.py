# experiments/exp1_run_all.py
import os
import sys
import argparse
import subprocess
from datetime import datetime

VARIANTS = [
    "exp1_cnn.yaml",
    "exp1_cnn_attn.yaml",
    "exp1_cnn_gnn.yaml",
    "exp1_cnn_gnn_attn.yaml",
]

VARIANT_DIRNAME = {
    "exp1_cnn.yaml": "cnn",
    "exp1_cnn_attn.yaml": "cnn_attn",
    "exp1_cnn_gnn.yaml": "cnn_gnn",
    "exp1_cnn_gnn_attn.yaml": "cnn_gnn_attn",
}

def run_variant(python_bin, runner_path, config_path, extra_args):
    cmd = [python_bin, runner_path, "--config", config_path] + extra_args
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    env = os.environ.copy()  # keep CUDA_VISIBLE_DEVICES etc for GPU use
    # Unbuffered child output helps debug crashes
    env.setdefault("PYTHONUNBUFFERED", "1")
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"Run failed for {config_path} with exit code {proc.returncode}")

def read_variant_result(out_root, variant_dir):
    import os
    import pandas as pd  # defer heavy imports until after runs
    eval_csv = os.path.join(out_root, variant_dir, "eval.csv")
    if not os.path.isfile(eval_csv):
        return None
    try:
        df = pd.read_csv(eval_csv)
        if "rmse" in df.columns and len(df) > 0:
            return float(df.iloc[-1]["rmse"])
    except Exception:
        pass
    return None

def main():
    parser = argparse.ArgumentParser(description="Run Experiment 1 for all encoder variants.")
    parser.add_argument("--configs_dir", default="experiments/configs", help="Directory with exp1_* YAMLs.")
    parser.add_argument("--out_root", default="results/exp1", help="Output root for experiment results.")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter to use.")
    # Pass-through overrides to child
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--latent_dim", type=int)
    parser.add_argument("--beta", type=float)
    args = parser.parse_args()

    runner = os.path.join("experiments", "exp1_run.py")
    if not os.path.isfile(runner):
        raise SystemExit(f"exp1_run.py not found at {runner}")

    extra = []
    if args.epochs is not None: extra += ["--epochs", str(args.epochs)]
    if args.batch_size is not None: extra += ["--batch_size", str(args.batch_size)]
    if args.latent_dim is not None: extra += ["--latent_dim", str(args.latent_dim)]
    if args.beta is not None: extra += ["--beta", str(args.beta)]

    os.makedirs(args.out_root, exist_ok=True)

    # Run each variant
    results = []
    for cfg_name in VARIANTS:
        cfg_path = os.path.join(args.configs_dir, cfg_name)
        if not os.path.isfile(cfg_path):
            print(f"[WARN] Missing config: {cfg_path} — skipping", flush=True)
            continue

        run_variant(args.python, runner, cfg_path, extra)

        # Read per-variant result (deferred pandas import inside helper)
        variant_dir = VARIANT_DIRNAME[cfg_name]
        rmse = read_variant_result(args.out_root, variant_dir)
        results.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "variant": variant_dir,
            "rmse": rmse if rmse is not None else float("nan"),
        })

    # Write summary (now use pandas)
    import pandas as pd
    summary_csv = os.path.join(args.out_root, "summary.csv")
    df = pd.DataFrame(results, columns=["timestamp", "variant", "rmse"])
    if os.path.isfile(summary_csv):
        old = pd.read_csv(summary_csv)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(summary_csv, index=False)

    print("\n=== Experiment 1 Summary ===", flush=True)
    latest_chunk = df.tail(len(results))
    print(latest_chunk.to_string(index=False), flush=True)
    print(f"\n[WROTE] {summary_csv}", flush=True)

if __name__ == "__main__":
    # Early heartbeat to confirm we got this far before any heavy import
    print("[BOOT] exp1_run_all starting...", flush=True)
    main()

