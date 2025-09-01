# ----------------------------------------------------------------------
# experiments/exp1_compare.py
#
# Paired AoA vs AoO runner with multi-BER and repeats support.
#
# What’s new:
#   --bers 10 20 30 40     # exact BERs to evaluate
#   --repeats 5            # N independent runs per BER per variant (seed bumps)
# Each run writes to a unique dir via suffix:  *_berXX_rR
# Outputs:
#   - RAW summary: results/exp1/ao_summary_<ts>.{csv,json}
#   - Aggregated:  results/exp1/ao_summary_agg_<ts>.csv  (mean±std over repeats)
# ----------------------------------------------------------------------

import os, sys, argparse, json, csv, copy
from datetime import datetime
import numpy as np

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


def _run_aoa(cfg_in: dict, extra_suffix: str = "") -> tuple[float, int, str]:
    """
    Run AoA: force NO packing for any variant (even *attn*).
    Returns: (rmse, effective_rf, out_dir)
    """
    cfg = copy.deepcopy(cfg_in)

    # Make sure base receptive_field is respected
    base_rf = int(cfg.get("receptive_field", 33))
    cfg["receptive_field"] = base_rf

    # Disable AoO suffix
    cfg.pop("_ao_suffix", None)

    # Compute out_dir (same convention as exp1_run.main for AoA), plus unique suffix
    var = variant_name(cfg["model_type"])
    out_root = cfg["paths"]["out_root"]
    out_dir = os.path.join(out_root, var + extra_suffix)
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


def _run_aoo(cfg_in: dict, k: int, stride: int, extra_suffix: str = "") -> tuple[float, int, str]:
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
    var_with_suffix = var + cfg["_ao_suffix"] + extra_suffix
    out_dir = os.path.join(out_root, var_with_suffix)
    ensure_dirs(out_dir, os.path.join(out_dir, "logs"))

    rmse = train_one(cfg, out_dir)

    # Effective RF after run (train_one propagates it if packing changed T)
    eff_rf = int(cfg.get("receptive_field", 0))
    return rmse, eff_rf, out_dir


def _is_attn_model(model_type: str) -> bool:
    return "attn" in (model_type or "").lower()


def _write_pair_summary(rows: list[dict]):
    ensure_dirs(os.path.join("results", "exp1"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join("results", "exp1", f"ao_summary_{ts}.csv")
    json_path = os.path.join("results", "exp1", f"ao_summary_{ts}.json")

    # Human-friendly console print (RAW)
    print("\n=== Apples-to-Apples / Apples-to-Oranges (RAW) ===")
    print("Mode  Variant                    RF  AoK  Stride   BER  Rep        RMSE  Dir")
    print("----------------------------------------------------------------------------")
    for r in rows:
        print(f"{r['mode']:<5} {r['variant']:<24} {r['rf']:>3} "
              f"{(r['k'] if r['k'] else '-'):>4} {(r['stride'] if r['stride'] else '-'):>7} "
              f"{r['ber']:>4} {r['repeat']:>4} {r['rmse']:>10.6f}  {r['dir']}")
    print()

    # CSV (RAW)
    fieldnames = ["mode", "variant", "rf", "k", "stride", "ber", "repeat", "rmse", "dir"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # JSON (RAW)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[WROTE] {csv_path}")
    print(f"[WROTE] {json_path}")

    # --- Aggregated (mean ± std over repeats) ---
    from collections import defaultdict
    groups = defaultdict(list)
    for r in rows:
        key = (r["mode"], r["variant"], r["ber"], r["k"], r["stride"], r["rf"])
        groups[key].append(r["rmse"])

    agg_rows = []
    for (mode, variant, ber, k, stride, rf), vals in groups.items():
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg_rows.append({
            "mode": mode, "variant": variant, "rf": rf,
            "k": k, "stride": stride, "ber": ber,
            "n": len(vals), "mean_rmse": mu, "std_rmse": sd
        })

    agg_csv = os.path.join("results", "exp1", f"ao_summary_agg_{ts}.csv")
    with open(agg_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mode","variant","rf","k","stride","ber","n","mean_rmse","std_rmse"])
        w.writeheader()
        for a in agg_rows:
            w.writerow(a)
    print(f"[WROTE] {agg_csv}")

    print("\n=== Aggregated (mean ± std) ===")
    print("Mode  Variant                    BER   n      mean±std")
    print("-----------------------------------------------")
    for a in sorted(agg_rows, key=lambda x: (x["mode"], x["variant"], x["ber"])):
        print(f"{a['mode']:<5} {a['variant']:<24} {a['ber']:>3}%  {a['n']:>3}   {a['mean_rmse']:.6f} ± {a['std_rmse']:.6f}")


def main():
    p = argparse.ArgumentParser(description="Paired AoA vs AoO comparer for Experiment 1")
    p.add_argument("--configs", nargs="+", required=True,
                   help="Variant YAMLs (e.g., experiments/configs/exp1_cnn.yaml ...)")
    p.add_argument("--aoo-k", type=int, default=4, help="AoO superwindows (k) for *attn* variants")
    p.add_argument("--aoo-stride", type=int, default=33, help="AoO stride for *attn* variants")
    p.add_argument("--seed", type=int, default=1337, help="Base seed; repeats add +rep")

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

    # NEW: multi-BER + repeats
    p.add_argument("--bers", type=int, nargs="+", default=[40],
                   help="Exact BER%% values to test (e.g., --bers 10 20 30 40)")
    p.add_argument("--repeats", type=int, default=1,
                   help="Independent runs per BER per variant (varying seed/file)")

    args = p.parse_args()

    rows = []
    for cfg_path in args.configs:
        if not os.path.isfile(cfg_path):
            raise FileNotFoundError(f"Config not found: {cfg_path}")

        # Load and prep config
        base_cfg = _load_merged_config(cfg_path)
        _apply_common_overrides(base_cfg, args)

        # Identify variant label (no suffix here; suffix added per-run)
        variant = variant_name(base_cfg["model_type"])

        for ber in args.bers:
            for rep in range(1, args.repeats + 1):
                # vary seed per repeat so random.choice picks different files
                cfg_run = copy.deepcopy(base_cfg)
                cfg_run["seed"] = int(args.seed or 1337) + rep
                cfg_run["ber_exact"] = int(ber)
                cfg_run["ber_limit"] = int(ber)  # for consistent logging fields
                extra_suffix = f"_ber{int(ber)}_r{rep}"

                # -----------------------
                # AoA (force NO packing)
                # -----------------------
                rmse_aoa, rf_aoa, dir_aoa = _run_aoa(cfg_run, extra_suffix=extra_suffix)

                # Log per-run just like exp1_run.main would
                log_result_csv(os.path.join("results", "eval_log.csv"),
                               cfg_run["model_type"], rf_aoa, ber, rmse_aoa)
                log_result_csv(os.path.join(dir_aoa, "eval.csv"),
                               cfg_run["model_type"], rf_aoa, ber, rmse_aoa)

                rows.append({
                    "mode": "AoA",
                    "variant": variant,   # logical name (no AoO suffix)
                    "rf": rf_aoa,
                    "k": None,
                    "stride": None,
                    "ber": int(ber),
                    "repeat": rep,
                    "rmse": rmse_aoa,
                    "dir": dir_aoa,
                })

                # -----------------------
                # AoO (pack only *attn*)
                # -----------------------
                if _is_attn_model(cfg_run["model_type"]):
                    rmse_aoo, rf_aoo, dir_aoo = _run_aoo(cfg_run, args.aoo_k, args.aoo_stride, extra_suffix=extra_suffix)

                    log_result_csv(os.path.join("results", "eval_log.csv"),
                                   cfg_run["model_type"], rf_aoo, ber, rmse_aoo)
                    log_result_csv(os.path.join(dir_aoo, "eval.csv"),
                                   cfg_run["model_type"], rf_aoo, ber, rmse_aoo)

                    rows.append({
                        "mode": "AoO",
                        "variant": f"{variant}_swx{args.aoo_k}_s{args.aoo_stride}",
                        "rf": rf_aoo,
                        "k": args.aoo_k,
                        "stride": args.aoo_stride,
                        "ber": int(ber),
                        "repeat": rep,
                        "rmse": rmse_aoo,
                        "dir": dir_aoo,
                    })

    _write_pair_summary(rows)


if __name__ == "__main__":
    main()
