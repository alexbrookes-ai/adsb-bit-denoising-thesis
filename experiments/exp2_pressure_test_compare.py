#!/usr/bin/env python3
"""
experiments/exp2_pressure_test_compare.py
----------------------------------------------------------------------
Pressure test: compare decoders + baseline on a shared HARD eval manifest.

Fixes (2026-01-27):
1) Adds repo-root to sys.path so `import experiments.*` works even when
   launched as: python3 experiments/exp2_pressure_test_compare.py

2) Fixes baseline_identity always-0 bug by using stronger NPZ key selection:
   - noise: prefer ["noisy","x_noisy","x","windows",...]
   - clean: prefer ["clean","y_clean","y","targets",...]
   and ensures they are loaded from the correct file.

3) Makes paired-dominance printing robust when n==0 (no finite overlap).

Model loading:
- Rebuilds model from each run's effective_config.json and loads weights from:
    <run_dir>/ckpt/best.weights.h5
  (fallback: newest <run_dir>/ckpt/*.weights.h5)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Ensure repo root is importable (fixes: No module named 'experiments')
# ---------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------
# Utilities
# ---------------------------

def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def parse_counts_by_ber(s: str) -> Dict[int, int]:
    out: Dict[int, int] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        ber_s, n_s = part.split(":")
        out[int(ber_s.strip())] = int(n_s.strip())
    if not out:
        raise ValueError("counts_by_ber parsed empty dict.")
    return out


def find_paths_recursive(root: Path, pattern: str) -> List[Path]:
    return [Path(p) for p in glob(str(root / "**" / pattern), recursive=True)]


def guess_ber_from_filename(path: Path) -> Optional[int]:
    m = re.search(r"BER(\d+)", path.name, flags=re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def stable_id_from_noise_path(noise_path: Path) -> str:
    return str(noise_path).replace(os.sep, "/")


def _print_tree(root: Path, max_files: int = 80) -> None:
    try:
        _eprint(f"[DEBUG] Listing artifacts under: {root}")
        shown = 0
        for dirpath, _, filenames in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            rel = "." if rel == "." else rel
            for fn in sorted(filenames):
                _eprint(f"  {rel}/{fn}")
                shown += 1
                if shown >= max_files:
                    _eprint("  ... (truncated)")
                    return
    except Exception as e:
        _eprint(f"[DEBUG WARN] Could not walk dir tree: {e}")


# ---------------------------
# Manifest building
# ---------------------------

def build_pressure_manifest_simple(
    noise_dir: Path,
    clean_dir: Path,
    counts_by_ber: Dict[int, int],
    seed: int,
    out_csv: Path,
    noise_glob: str = "*.npz",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    noise_files = find_paths_recursive(noise_dir, noise_glob)
    if not noise_files:
        raise FileNotFoundError(f"No noise files found under: {noise_dir} (glob={noise_glob})")

    by_ber: Dict[int, List[Path]] = {ber: [] for ber in counts_by_ber.keys()}
    for nf in noise_files:
        ber = guess_ber_from_filename(nf)
        if ber in by_ber:
            by_ber[ber].append(nf)

    for ber, lst in by_ber.items():
        if len(lst) == 0:
            raise FileNotFoundError(f"No noise files found for BER{ber} under {noise_dir}")

    def pair_clean(nf: Path) -> Path:
        exact = find_paths_recursive(clean_dir, nf.name)
        if len(exact) == 1:
            return exact[0]

        base = re.sub(r"_?BER\d+", "", nf.stem, flags=re.IGNORECASE)
        candidates = find_paths_recursive(clean_dir, base + "*.npz")
        if len(candidates) == 1:
            return candidates[0]

        candidates2 = find_paths_recursive(clean_dir, base + ".npz")
        if len(candidates2) == 1:
            return candidates2[0]

        raise FileNotFoundError(
            "Could not uniquely pair clean file for:\n"
            f"  noise: {nf}\n"
            f"  exact matches: {len(exact)}\n"
            f"  candidates (base='{base}*'): {len(candidates)}\n"
            f"  candidates2 (base='{base}.npz'): {len(candidates2)}\n"
        )

    rows: List[Dict[str, str]] = []
    for ber, n_take in counts_by_ber.items():
        pool = by_ber[ber]
        idx = rng.choice(len(pool), size=min(n_take, len(pool)), replace=False)
        chosen = [pool[i] for i in idx]
        for nf in chosen:
            cf = pair_clean(nf)
            rows.append(
                dict(
                    id=stable_id_from_noise_path(nf),
                    ber=str(ber),
                    noise_path=str(nf),
                    clean_path=str(cf),
                )
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["ber", "id"]).reset_index(drop=True)
    ensure_dir(out_csv.parent)
    df.to_csv(out_csv, index=False)
    return df


# ---------------------------
# Baseline (identity) eval
# ---------------------------

def _npz_pick_array(npz: np.lib.npyio.NpzFile, preferred: List[str]) -> np.ndarray:
    keys = list(npz.keys())
    for k in preferred:
        if k in npz:
            return npz[k]
    if not keys:
        raise ValueError("NPZ contains no arrays.")
    return npz[keys[0]]


def _extract_window_centers(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim == 1:
        return a.reshape(-1)
    if a.ndim >= 2:
        win_axis = 1
        c = a.shape[win_axis] // 2
        sl = [slice(None)] * a.ndim
        sl[win_axis] = c
        out = a[tuple(sl)]
        return np.asarray(out).reshape(-1)
    return a.reshape(-1)


def baseline_identity_rmse_per_traj(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """
    Identity baseline: predict noisy center value as clean center value.
    """
    out_rows = []

    for row in manifest_df.itertuples(index=False):
        noise_path = Path(row.noise_path)
        clean_path = Path(row.clean_path)

        try:
            nz = np.load(noise_path)
            cz = np.load(clean_path)

            # Stronger key preferences so we don't accidentally pick the same thing.
            noisy_arr = _npz_pick_array(
                nz, preferred=["noisy", "x_noisy", "x", "windows", "data", "arr_0"]
            )
            clean_arr = _npz_pick_array(
                cz, preferred=["clean", "y_clean", "y", "targets", "data", "arr_0"]
            )

            noisy_center = _extract_window_centers(noisy_arr).astype(np.float64)
            clean_center = _extract_window_centers(clean_arr).astype(np.float64)

            n = min(len(noisy_center), len(clean_center))
            if n == 0:
                raise ValueError("Empty center arrays after extraction.")
            noisy_center = noisy_center[:n]
            clean_center = clean_center[:n]

            diff = noisy_center - clean_center
            rmse = float(np.sqrt(np.mean(diff * diff)))
            is_fin = bool(np.isfinite(rmse))

        except Exception as e:
            _eprint(
                f"[baseline_identity] ERROR on id={row.id} ber={row.ber}\n"
                f"  noise={noise_path}\n"
                f"  clean={clean_path}\n"
                f"  err={e}"
            )
            rmse = float("nan")
            is_fin = False

        out_rows.append(dict(id=str(row.id), ber=int(row.ber), rmse=rmse, is_finite=is_fin))

    return pd.DataFrame(out_rows)


# ---------------------------
# Model rebuild from effective_config + weights
# ---------------------------

@dataclass(frozen=True)
class ModelSpec:
    tag: str
    run_glob: str


def discover_repeat_dirs(run_glob: str) -> List[Path]:
    dirs = [Path(p) for p in glob(run_glob)]
    dirs = [d for d in dirs if d.is_dir()]
    dirs.sort()
    if not dirs:
        raise FileNotFoundError(f"No run dirs found for glob: {run_glob}")
    return dirs


def load_effective_config_from_run_dir(run_dir: Path) -> Dict[str, Any]:
    p = run_dir / "effective_config.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing effective_config.json under run dir: {run_dir}")
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"effective_config.json did not parse to a dict: {p}")
    return cfg


def _inject_paths_for_rebuild(cfg: Dict[str, Any], run_dir: Path, clean_dir: Path, noise_dir: Path) -> None:
    cfg["output_dir"] = str(run_dir)
    paths = cfg.setdefault("paths", {})
    if isinstance(paths, dict):
        paths["output_dir"] = str(run_dir)
        paths["clean_dir"] = str(clean_dir)
        paths["noise_dir"] = str(noise_dir)
    cfg["clean_dir"] = str(clean_dir)
    cfg["noise_dir"] = str(noise_dir)


def _normalize_encoder_decoder_types(cfg: Dict[str, Any]) -> None:
    if not isinstance(cfg, dict):
        return
    model = cfg.get("model", {}) or {}

    enc = cfg.get("encoder", None)
    if not isinstance(enc, dict):
        enc = {}
        cfg["encoder"] = enc
    if "type" not in enc or not str(enc.get("type", "")).strip():
        cands: List[str] = []
        me = model.get("encoder", None)
        if isinstance(me, dict):
            for k in ("type", "encoder_type", "name"):
                v = me.get(k, None)
                if isinstance(v, str) and v.strip():
                    cands.append(v.strip())
        for k in ("encoder_type", "encoder_name"):
            v = cfg.get(k, None)
            if isinstance(v, str) and v.strip():
                cands.append(v.strip())
        v = cfg.get("encoder", None)
        if isinstance(v, str) and v.strip():
            cands.append(v.strip())
        if cands:
            enc["type"] = cands[0]

    dec = cfg.get("decoder", None)
    if not isinstance(dec, dict):
        dec = {}
        cfg["decoder"] = dec
    if "type" not in dec or not str(dec.get("type", "")).strip():
        cands2: List[str] = []
        md = model.get("decoder", None)
        if isinstance(md, dict):
            for k in ("type", "decoder_type", "name"):
                v = md.get(k, None)
                if isinstance(v, str) and v.strip():
                    cands2.append(v.strip())
        for k in ("decoder_type", "decoder_name"):
            v = cfg.get(k, None)
            if isinstance(v, str) and v.strip():
                cands2.append(v.strip())
        v = cfg.get("decoder", None)
        if isinstance(v, str) and v.strip():
            cands2.append(v.strip())
        if cands2:
            dec["type"] = cands2[0]


def find_weights_in_run_dir(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "ckpt"
    p1 = ckpt_dir / "best.weights.h5"
    if p1.exists():
        return p1
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing ckpt dir under run dir: {run_dir}")
    cands = sorted(list(ckpt_dir.glob("*.weights.h5")), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No *.weights.h5 found under: {ckpt_dir}")
    return cands[0]


def build_vae_from_effective_config_and_load(
    *,
    run_dir: Path,
    clean_dir: Path,
    noise_dir: Path,
):
    cfg = load_effective_config_from_run_dir(run_dir)
    _inject_paths_for_rebuild(cfg, run_dir=run_dir, clean_dir=clean_dir, noise_dir=noise_dir)
    _normalize_encoder_decoder_types(cfg)

    # These imports now work because repo root is on sys.path.
    from experiments.data.file_discovery import FileDiscovery
    from experiments.builders.model_builder import ModelBuilder

    fd = FileDiscovery(noise_dir=str(noise_dir), clean_dir=str(clean_dir), config=cfg)
    init_data = fd.get_init_data()

    builder = ModelBuilder(cfg, init_data)
    vae = builder.build()

    wpath = find_weights_in_run_dir(run_dir)
    try:
        vae.load_weights(str(wpath))
    except Exception as e:
        _print_tree(run_dir / "ckpt", max_files=60)
        raise RuntimeError(
            f"Failed to load weights for run_dir={run_dir}\n  weights={wpath}\n  err={e}"
        ) from e

    return vae, cfg


# ---------------------------
# Manifest-driven eval for a model (in-process)
# ---------------------------

def _np_load_first(npz_path: Path) -> np.ndarray:
    z = np.load(npz_path)
    keys = list(z.keys())
    if not keys:
        raise ValueError(f"NPZ has no arrays: {npz_path}")
    return z[keys[0]]


def _extract_pred_mu_center(model_out: Any) -> np.ndarray:
    x = model_out
    if isinstance(x, dict):
        for k in ("mu", "mean", "y_pred", "pred", "yhat"):
            if k in x:
                x = x[k]
                break
        else:
            x = next(iter(x.values()))
    if isinstance(x, (tuple, list)):
        if len(x) == 0:
            raise ValueError("Model output was empty tuple/list.")
        x = x[0]
    a = np.asarray(x)
    return a.reshape(-1)


def eval_model_rmse_per_traj(
    *,
    vae,
    manifest_df: pd.DataFrame,
) -> pd.DataFrame:
    out_rows: List[Dict[str, Any]] = []

    import tensorflow as tf

    for row in manifest_df.itertuples(index=False):
        noise_path = Path(row.noise_path)
        clean_path = Path(row.clean_path)

        try:
            noisy_arr = _np_load_first(noise_path)
            clean_arr = _np_load_first(clean_path)

            noisy_center = _extract_window_centers(noisy_arr).astype(np.float32)
            clean_center = _extract_window_centers(clean_arr).astype(np.float32)

            n = min(len(noisy_center), len(clean_center))
            if n == 0:
                raise ValueError("Empty extracted center series.")
            noisy_center = noisy_center[:n]
            clean_center = clean_center[:n]

            if np.asarray(noisy_arr).ndim >= 2:
                x_in = np.asarray(noisy_arr)
            else:
                x_in = noisy_center.reshape(-1, 1)

            x_tf = tf.convert_to_tensor(x_in)

            try:
                y_out = vae(x_tf, training=False)
            except TypeError:
                y_out = vae(x_tf)

            pred = _extract_pred_mu_center(y_out).astype(np.float64)

            m = min(len(pred), len(clean_center))
            if m == 0:
                raise ValueError("Empty prediction after extraction.")
            pred = pred[:m]
            y = clean_center[:m].astype(np.float64)

            diff = pred - y
            rmse = float(np.sqrt(np.mean(diff * diff)))
            is_fin = bool(np.isfinite(rmse))

        except Exception as e:
            _eprint(
                f"[model_eval] ERROR on id={row.id} ber={row.ber}\n"
                f"  noise={noise_path}\n"
                f"  clean={clean_path}\n"
                f"  err={e}"
            )
            rmse = float("nan")
            is_fin = False

        out_rows.append(dict(id=str(row.id), ber=int(row.ber), rmse=rmse, is_finite=is_fin))

    return pd.DataFrame(out_rows)


# ---------------------------
# Scoring
# ---------------------------

def tail_metrics(rmse: np.ndarray) -> Dict[str, float]:
    rmse = rmse[np.isfinite(rmse)]
    if rmse.size == 0:
        return dict(
            count=0,
            mean=np.nan,
            std=np.nan,
            median=np.nan,
            p90=np.nan,
            p95=np.nan,
            p99=np.nan,
            max=np.nan,
            worst5_mean=np.nan,
        )
    rmse_sorted = np.sort(rmse)
    k5 = max(1, int(np.ceil(0.05 * rmse_sorted.size)))
    worst5_mean = float(np.mean(rmse_sorted[-k5:]))

    return dict(
        count=int(rmse.size),
        mean=float(np.mean(rmse)),
        std=float(np.std(rmse, ddof=1)) if rmse.size >= 2 else 0.0,
        median=float(np.quantile(rmse, 0.50)),
        p90=float(np.quantile(rmse, 0.90)),
        p95=float(np.quantile(rmse, 0.95)),
        p99=float(np.quantile(rmse, 0.99)),
        max=float(np.max(rmse)),
        worst5_mean=worst5_mean,
    )


def summarize_model(df: pd.DataFrame, model_tag: str) -> pd.DataFrame:
    rows = []

    def add_row(scope: str, sub: pd.DataFrame) -> None:
        rmse = sub["rmse"].to_numpy()
        fin = sub["is_finite"].to_numpy()
        m = tail_metrics(rmse)
        rows.append(
            dict(
                model=model_tag,
                scope=scope,
                n_total=int(len(sub)),
                nonfinite=int(np.sum(~fin)),
                nonfinite_rate=float(np.mean(~fin)) if len(sub) else np.nan,
                **m,
            )
        )

    add_row("ALL", df)
    for ber in sorted(df["ber"].unique()):
        add_row(f"BER{ber}", df[df["ber"] == ber])

    return pd.DataFrame(rows)


def compute_ensemble_mean_per_id(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["id", "ber"], as_index=False)["rmse"].mean()
    g = g.rename(columns={"rmse": "rmse_ens_mean"})
    g["is_finite"] = np.isfinite(g["rmse_ens_mean"].to_numpy())
    return g


def paired_dominance(a: pd.DataFrame, b: pd.DataFrame, a_name: str, b_name: str) -> pd.DataFrame:
    j = a.merge(b, on=["id", "ber"], how="inner", suffixes=("_a", "_b"))
    j = j[np.isfinite(j["rmse_ens_mean_a"]) & np.isfinite(j["rmse_ens_mean_b"])].copy()
    if j.empty:
        return pd.DataFrame([dict(a=a_name, b=b_name, scope="ALL", n=0)])

    j["delta"] = j["rmse_ens_mean_a"] - j["rmse_ens_mean_b"]  # <0 => A better

    def row_for(sub: pd.DataFrame, scope: str) -> Dict[str, float]:
        d = sub["delta"].to_numpy()
        return dict(
            a=a_name,
            b=b_name,
            scope=scope,
            n=int(len(sub)),
            a_wins_rate=float(np.mean(d < 0.0)),
            median_delta=float(np.quantile(d, 0.50)),
            p95_delta=float(np.quantile(d, 0.95)),
            p99_delta=float(np.quantile(d, 0.99)),
            max_delta=float(np.max(d)),
            min_delta=float(np.min(d)),
        )

    rows = [row_for(j, "ALL")]
    for ber in sorted(j["ber"].unique()):
        rows.append(row_for(j[j["ber"] == ber], f"BER{ber}"))
    return pd.DataFrame(rows)


# ---------------------------
# Main
# ---------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise_dir", type=str, required=True)
    ap.add_argument("--clean_dir", type=str, required=True)
    ap.add_argument("--out_root", type=str, default="results/pressure_test_compare")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--counts_by_ber", type=str, default="10:100,20:150,30:250,40:300")
    ap.add_argument("--noise_glob", type=str, default="*.npz")

    ap.add_argument("--gnn_mlp_runs", type=str, required=True)
    ap.add_argument("--gnn_df_runs", type=str, required=True)
    ap.add_argument("--cnn_mlp_runs", type=str, required=True)

    ap.add_argument("--gpus", type=str, default="0")
    ap.add_argument("--max_repeats", type=int, default=0)

    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus)

    noise_dir = Path(args.noise_dir).resolve()
    clean_dir = Path(args.clean_dir).resolve()
    out_root = Path(args.out_root).resolve()
    ensure_dir(out_root)

    counts_by_ber = parse_counts_by_ber(args.counts_by_ber)

    manifest_csv = out_root / "manifest_pressure.csv"
    manifest_df = build_pressure_manifest_simple(
        noise_dir=noise_dir,
        clean_dir=clean_dir,
        counts_by_ber=counts_by_ber,
        seed=args.seed,
        out_csv=manifest_csv,
        noise_glob=args.noise_glob,
    )
    print(f"[OK] Wrote manifest: {manifest_csv} (n={len(manifest_df)})")

    baseline_df = baseline_identity_rmse_per_traj(manifest_df)
    baseline_df["model"] = "baseline_identity"
    baseline_df["repeat"] = -1

    specs = [
        ModelSpec("gnn_w8_base+mlp", args.gnn_mlp_runs),
        ModelSpec("gnn_w8_base+deep_forest", args.gnn_df_runs),
        ModelSpec("cnn+mlp", args.cnn_mlp_runs),
    ]

    all_eval_rows: List[pd.DataFrame] = [baseline_df]

    per_model_root = out_root / "per_model"
    ensure_dir(per_model_root)

    for spec in specs:
        run_dirs = discover_repeat_dirs(spec.run_glob)
        if args.max_repeats and args.max_repeats > 0:
            run_dirs = run_dirs[: int(args.max_repeats)]

        model_root = per_model_root / spec.tag
        if model_root.exists():
            shutil.rmtree(model_root)
        ensure_dir(model_root)

        for k, rd in enumerate(run_dirs):
            print(f"[LOAD] {spec.tag} repeat {k}: {rd}")
            try:
                vae, _ = build_vae_from_effective_config_and_load(
                    run_dir=rd,
                    clean_dir=clean_dir,
                    noise_dir=noise_dir,
                )
            except Exception as e:
                _eprint(f"[ERR] Failed to rebuild/load model for {spec.tag} repeat {k}\n  run_dir={rd}\n  err={e}")
                df_fail = manifest_df[["id", "ber"]].copy()
                df_fail["rmse"] = np.nan
                df_fail["is_finite"] = False
                df_fail["model"] = spec.tag
                df_fail["repeat"] = k
                norm_out = model_root / f"repeat_{k}_per_traj_rmse.csv"
                df_fail.to_csv(norm_out, index=False)
                all_eval_rows.append(df_fail)
                continue

            df = eval_model_rmse_per_traj(vae=vae, manifest_df=manifest_df)
            df["model"] = spec.tag
            df["repeat"] = k

            norm_out = model_root / f"repeat_{k}_per_traj_rmse.csv"
            df.to_csv(norm_out, index=False)
            print(f"[OK] {spec.tag} repeat {k}: {norm_out} (n={len(df)})")

            all_eval_rows.append(df)

            try:
                import tensorflow as tf
                tf.keras.backend.clear_session()
            except Exception:
                pass

    all_df = pd.concat(all_eval_rows, ignore_index=True)

    summary_frames = []
    for model in sorted(all_df["model"].unique()):
        summary_frames.append(summarize_model(all_df[all_df["model"] == model], model))
    summary = pd.concat(summary_frames, ignore_index=True)
    summary_csv = out_root / "summary_by_model.csv"
    summary.to_csv(summary_csv, index=False)
    print(f"\n[OK] Wrote summary: {summary_csv}")

    ens: Dict[str, pd.DataFrame] = {}
    for model in sorted(all_df["model"].unique()):
        ens[model] = compute_ensemble_mean_per_id(all_df[all_df["model"] == model])

    pairs = [
        ("gnn_w8_base+deep_forest", "gnn_w8_base+mlp"),
        ("gnn_w8_base+mlp", "cnn+mlp"),
        ("gnn_w8_base+deep_forest", "cnn+mlp"),
        ("gnn_w8_base+mlp", "baseline_identity"),
        ("gnn_w8_base+deep_forest", "baseline_identity"),
        ("cnn+mlp", "baseline_identity"),
    ]
    pd_rows = []
    for a, b in pairs:
        if a in ens and b in ens:
            pd_rows.append(paired_dominance(ens[a], ens[b], a, b))
    pd_df = pd.concat(pd_rows, ignore_index=True) if pd_rows else pd.DataFrame()
    paired_csv = out_root / "paired_dominance.csv"
    pd_df.to_csv(paired_csv, index=False)
    print(f"[OK] Wrote paired dominance: {paired_csv}\n")

    def print_tail(model: str, scope: str) -> None:
        row = summary[(summary["model"] == model) & (summary["scope"] == scope)]
        if row.empty:
            print(f"{model} {scope}: (no data)")
            return
        r = row.iloc[0].to_dict()
        print(
            f"{model:24s} {scope:6s} "
            f"mean={r['mean']:.3f} p95={r['p95']:.3f} p99={r['p99']:.3f} "
            f"max={r['max']:.3f} worst5%={r['worst5_mean']:.3f} "
            f"nonfinite={int(r['nonfinite'])}/{int(r['n_total'])}"
        )

    print("=== Tail metrics (pressure test) ===")
    for scope in ["ALL"] + [f"BER{b}" for b in sorted(counts_by_ber.keys())]:
        print(f"\n-- {scope} --")
        for m in ["gnn_w8_base+mlp", "gnn_w8_base+deep_forest", "cnn+mlp", "baseline_identity"]:
            if m in summary["model"].unique():
                print_tail(m, scope)

    if not pd_df.empty:
        print("\n=== Paired dominance (A wins rate; delta = A - B) ===")
        for _, r in pd_df[pd_df["scope"] == "ALL"].iterrows():
            # Robust: skip empty overlaps
            if int(r.get("n", 0)) == 0:
                print(f"{r['a']:24s} vs {r['b']:24s} n=0 (no finite overlap)")
                continue
            print(
                f"{r['a']:24s} vs {r['b']:24s} "
                f"win_rate={float(r['a_wins_rate']):.3f} "
                f"medianΔ={float(r['median_delta']):.3f} p95Δ={float(r['p95_delta']):.3f} p99Δ={float(r['p99_delta']):.3f}"
            )

    print("\n[Done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())