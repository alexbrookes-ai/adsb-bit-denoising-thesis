# experiments/exp1_compare.py
# ----------------------------------------------------------------------
# Paired apples-to-apples (AoA) vs apples-to-oranges (AoO) runner
# for Experiment 1 using exp1_run.train_one.
#
# AoA:  force NO superwindow packing for all variants (incl. *attn*)
# AoO:  pack ONLY attention variants with --aoo-k / --aoo-stride
#
# Usage examples:
#   python experiments/exp1_compare.py \
#       --configs experiments/configs/exp1_cnn.yaml \
#                 experiments/configs/exp1_cnn_attn.yaml \
#                 experiments/configs/exp1_gnn.yaml \
#                 experiments/configs/exp1_gnn_attn.yaml \
#       --aoo-k 4 --aoo-stride 33 --seed 1337
#
#   # override common knobs:
#   --epochs 30 --batch-size 64 --max-train-windows 256
#   --clean-dir data/Clean_LLA --noise-dir data/Test
#
# Writes a compact summary CSV/JSON to results/exp1/ao_summary_*.*
# and also appends per-run eval logs like exp1_run.main does.
# ----------------------------------------------------------------------

import os, sys, argparse, json, csv, copy
from datetime import datetime

# Ensure repo root is importable when run as a script
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Local imports from your repo
from experiments.exp1_run import (
    deep_update, load_yaml, ensure_dirs, variant_name, train_one
)
from utils.logger import log_result_csv

# We will temporarily monkey-patch this during AoA runs
import experiments.exp1_run as exp1


def _load_merged_config(config_path: str) -> dict:
    cfg_dir = os.path.dirname(config_path)
    base_path = os.path.join(cfg_dir, "base.yaml")
    base_cfg = load_yaml(base_path)
    var_cfg = load_yaml(config_path)
    return deep_update(base_cfg, var_cfg)


def _apply_common_overrides(cfg: dict, args):
    # Scalar overrides
    if args.epochs is not None:            cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:        cfg["batch_size"] = int(args.batch_size)
    if args.latent_dim is not None:        cfg["latent_dim"] = int(args.latent_dim)
    if args.beta is not None:              cfg["beta"] = float(args.beta)
    if args.max_train_windows is not None: cfg["max_train_windows"] = int(args.max_train_windows)
    if args.gpu_memory_limit_mb is not None: cfg["gpu_memory_limit_mb"] = int(args.gpu_memory_limit_mb)
    if args.use_mixed_precision:           cfg["use_mixed_precision"] = True
    if args.seed is not None:              cfg["seed"] = int(args.seed)

    # Data dir overrides
    if args.clean_dir is not None: cfg.setdefault("data", {})["clean_dir"] = args.clean_dir
    if args.noise_dir is not None: cfg.setdefault("data", {})["noise_dir"] = args.noise_dir

    # Normalize out_root
    cfg.setdefault("paths", {}).setdefault("out_root", os.path.join("results", "exp1"))


def _run_aoa(cfg_in: dict) -> tuple[float, int, str]:
    """
    Run AoA: force NO packing for any variant (even *attn*).
    Returns: (rmse, effective_rf, out_dir)
    """
    cfg = copy.deepcopy(cfg_in)

    # Make sure base receptive_field is respected
    # (If the YAML already has it, we keep it; otherwise default to 33.)
    base_rf = int(cfg.get("receptive_field", 33))
    cfg["receptive_field"] = base_rf

    # Disable AoO suffix
    cfg.pop("_ao_suffix", None)

    # Compute out_dir (same convention as exp1_run.main for AoA)
    var = variant_name(cfg["model_type"])
    out_root = cfg["paths"]["out_root"]
    out_dir = os.path.join(out_root, var)
    ensure_dirs(out_dir, os.path.join(out_dir, "logs"))

    # --- Monkey-patch packing OFF (attention or not) only for this call ---
    orig_packer = exp1._maybe_pack_superwindows

    def _no_pack(X, Y, input_shape, config, variant):
        # Do not mutate config["_sw_meta"]; return shapes unchanged
        return (X, Y), input_shape

    exp1._maybe_pack_superwindows = _no_pack
    try:
        rmse = train_one(cfg, out_dir)
    finally:
        # Restore original behavior
        exp1._maybe_pack_superwindows = orig_packer

    # Effective RF after the run (AoA should remain base_rf)
    eff_rf = int(cfg.get("receptive_field", base_rf))
    return rmse, eff_rf, out_dir


def _run_aoo(cfg_in: dict, k: int, stride: int) -> tuple[float, int, str]:
    """
    Run AoO: pack ONLY attention variants with (k, stride).
    Non-attn variants will naturally skip packing inside exp1_run.
    Returns: (rmse, effective_rf, out_dir)
    """
    cfg = copy.deepcopy(cfg_in)

    # Configure AoO packing for attention models
    sw = cfg.setdefault("attn_superwindow", {})
    sw["num_windows"] = int(k)
    sw["stride"] = int(stride)

    # Add suffix so outputs don't collide with AoA
    cfg["_ao_suffix"] = f"_swx{k}_s{stride}"

    var = variant_name(cfg["model_type"])
    out_root = cfg["paths"]["out_root"]
    var_with_suffix = var + cfg["_ao_suffix"]
    out_dir = os.path.join(out_root, var_with_suffix)
    ensure_dirs(out_dir, os.path.join(out_dir, "logs"))

    rmse = train_one(cfg, out_dir)

    # Effective RF after run (train_one propagates it if packing changed T)
    eff_rf = int(cfg.get("receptive_field", 0))
    return rmse, eff_rf, out_dir


def _is_attn_model(model_type: str) -> bool:
    return "attn" in (model_type or "").lower()


def _write_pair_summary(rows: list[dict], out_dir_root: str):
    ensure_dirs(os.path.join("results", "exp1"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join("results", "exp1", f"ao_summary_{ts}.csv")
    json_path = os.path.join("results", "exp1", f"ao_summary_{ts}.json")

    # Human-friendly console print
    print("\n=== Apples-to-Apples / Apples-to-Oranges Summary ===")
    print("Mode  Variant                    RF  AoK  Stride        RMSE  Dir")
    print("-----------------------------------------------------------------")
    for r in rows:
        print(f"{r['mode']:<5} {r['variant']:<24} {r['rf']:>3} "
              f"{(r['k'] if r['k'] else '-'):>4} {(r['stride'] if r['stride'] else '-'):>7} "
              f"{r['rmse']:>10.6f}  {r['dir']}")
    print()

    # CSV
    fieldnames = ["mode", "variant", "rf", "k", "stride", "rmse", "dir"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # JSON
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[WROTE] {csv_path}")
    print(f"[WROTE] {json_path}")


def main():
    p = argparse.ArgumentParser(description="Paired AoA vs AoO comparer for Experiment 1")
    p.add_argument("--configs", nargs="+", required=True,
                   help="Variant YAMLs (e.g., experiments/configs/exp1_cnn.yaml ...)")
    p.add_argument("--aoo-k", type=int, default=4, help="AoO superwindows (k) for *attn* variants")
    p.add_argument("--aoo-stride", type=int, default=33, help="AoO stride for *attn* variants")
    p.add_argument("--seed", type=int, default=1337, help="Seed applied to both runs to align data choice/split")

    # Common overrides (forwarded into config)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, dest="batch_size")
    p.add_argument("--latent-dim", type=int, dest="latent_dim")
    p.add_argument("--beta", type=float)
    p.add_argument("--max-train-windows", type=int, dest="max_train_windows")
    p.add_argument("--gpu-memory-limit-mb", type=int, dest="gpu_memory_limit_mb")
    p.add_argument("--use-mixed-precision", action="store_true")

    p.add_argument("--clean-dir", type=str)
    p.add_argument("--noise-dir", type=str)

    args = p.parse_args()

    rows = []
    for cfg_path in args.configs:
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        # Load and prep config
        base_cfg = _load_merged_config(cfg_path)
        _apply_common_overrides(base_cfg, args)

        # Derive names/paths
        variant = variant_name(base_cfg["model_type"])

        # -----------------------
        # AoA (force NO packing)
        # -----------------------
        rmse_aoa, rf_aoa, dir_aoa = _run_aoa(base_cfg)

        # Log per-run just like exp1_run.main would
        log_result_csv(os.path.join("results", "eval_log.csv"),
                       base_cfg["model_type"], rf_aoa, base_cfg["ber_limit"], rmse_aoa)
        log_result_csv(os.path.join(dir_aoa, "eval.csv"),
                       base_cfg["model_type"], rf_aoa, base_cfg["ber_limit"], rmse_aoa)

        rows.append({
            "mode": "AoA",
            "variant": variant,
            "rf": rf_aoa,
            "k": None,
            "stride": None,
            "rmse": rmse_aoa,
            "dir": dir_aoa,
        })

        # -----------------------
        # AoO (pack only *attn*)
        # -----------------------
        if _is_attn_model(base_cfg["model_type"]):
            rmse_aoo, rf_aoo, dir_aoo = _run_aoo(base_cfg, args.aoo_k, args.aoo_stride)

            log_result_csv(os.path.join("results", "eval_log.csv"),
                           base_cfg["model_type"], rf_aoo, base_cfg["ber_limit"], rmse_aoo)
            log_result_csv(os.path.join(dir_aoo, "eval.csv"),
                           base_cfg["model_type"], rf_aoo, base_cfg["ber_limit"], rmse_aoo)

            rows.append({
                "mode": "AoO",
                "variant": f"{variant}_swx{args.aoo_k}_s{args.aoo_stride}",
                "rf": rf_aoo,
                "k": args.aoo_k,
                "stride": args.aoo_stride,
                "rmse": rmse_aoo,
                "dir": dir_aoo,
            })

    _write_pair_summary(rows, os.path.join("results", "exp1"))


if __name__ == "__main__":
    main()
