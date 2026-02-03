#!/usr/bin/env python3
"""
experiments/tests/tiny_overfit.py
----------------------------------------------------------------------
Tiny overfit diagnostic for exp_runner.py (duplicate-traj train/val).

Key fixes (2026-02-03):
  1) Prevents exp_runner.py from auto-enabling hard-mining / round-robin when
     base.yaml contains HM/RR knobs. JSON overrides deep-merge, so knobs persist
     unless explicitly nulled. This script NULLS all HM/RR knobs.
  2) Fixes output_dir duplication by passing --run_name as a simple name (no slashes)
     and controlling paths.out_root explicitly.
  3) Adds --no_early_stop compatibility on this test script (it still defaults OFF).

Usage example (your command still works):
  python3 experiments/tests/tiny_overfit.py \
    --config experiments/configs/base.yaml \
    --noise_dir data/Train_Validation \
    --clean_dir data/datasets/lla_u32_v1/clean_csv \
    --epochs 200 --batch_size 32 --max_train_windows 256 \
    --eval_n_per_ber 1 --no_early_stop
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple, List


REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_RUNNER = REPO_ROOT / "experiments" / "exp_runner.py"


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr)


def _find_files_recursive(root: Path, exts: Optional[List[str]] = None) -> List[Path]:
    if not root.exists():
        return []
    files: List[Path] = []
    for p in root.rglob("*"):
        if p.is_file():
            if exts is None:
                files.append(p)
            else:
                if p.suffix.lower() in exts:
                    files.append(p)
    files.sort()
    return files


def _pick_noisy_file(
    noise_dir: Path,
    *,
    noisy_file: Optional[str] = None,
    prefer_contains: Optional[str] = None,
) -> Path:
    if noisy_file:
        p = Path(noisy_file)
        if p.is_absolute() and p.exists():
            return p.resolve()

        rel = (noise_dir / noisy_file)
        if rel.exists() and rel.is_file():
            return rel.resolve()

        matches = [q for q in noise_dir.rglob("*") if q.is_file() and q.name == noisy_file]
        matches.sort()
        if matches:
            return matches[0].resolve()

        raise FileNotFoundError(f"--noisy_file not found: {noisy_file} (searched under {noise_dir})")

    preferred_exts = [".npz", ".npy", ".csv", ".parquet"]
    cands = _find_files_recursive(noise_dir, exts=preferred_exts)
    if not cands:
        cands = _find_files_recursive(noise_dir, exts=None)
    if not cands:
        raise FileNotFoundError(f"No files found under noise_dir={noise_dir}")

    if prefer_contains:
        for p in cands:
            if prefer_contains in p.name:
                return p

    return cands[0]


def _normalize_noisy_stem_to_clean_candidates(noisy_stem: str) -> List[str]:
    s = noisy_stem

    # Strip trailing BER with optional burst prefix:
    #   *_burst_BER10
    #   *_BER10
    s1 = re.sub(r"(?:_burst)?_ber\d+$", "", s, flags=re.IGNORECASE)

    # Strip trailing "_burst" tag
    s2 = re.sub(r"_burst$", "", s, flags=re.IGNORECASE)

    # Strip from first occurrence of "_burst" onwards (last resort)
    s3 = re.sub(r"(_burst.*)$", "", s, flags=re.IGNORECASE)

    cands: List[str] = []
    for cand in (s, s1, s2, s3):
        cand = cand.strip("_")
        if cand and cand not in cands:
            cands.append(cand)
    return cands


def _match_clean_by_basename(
    clean_dir: Path,
    noisy_path: Path,
    *,
    clean_basename_override: Optional[str] = None,
) -> Path:
    if clean_basename_override:
        target_stems = [clean_basename_override]
    else:
        target_stems = _normalize_noisy_stem_to_clean_candidates(noisy_path.stem)

    # Exact stem match (any extension)
    for stem in target_stems:
        exact = []
        for p in clean_dir.rglob("*"):
            if p.is_file() and p.stem == stem:
                exact.append(p)
        exact.sort()
        if exact:
            return exact[0]

    # Loose containment (last resort)
    loose = []
    for p in clean_dir.rglob("*"):
        if not p.is_file():
            continue
        for stem in target_stems:
            if p.stem in stem or stem in p.stem:
                loose.append(p)
                break
    loose.sort()
    if loose:
        _eprint("[WARN] Clean match not exact; using loose stem containment match:")
        _eprint(f"       noisy stem: {noisy_path.stem}")
        _eprint(f"       stem candidates: {target_stems}")
        _eprint(f"       clean cand: {loose[0].name}")
        return loose[0]

    raise FileNotFoundError(
        "Could not find clean file matching noisy basename.\n"
        f"  noisy stem: {noisy_path.stem}\n"
        f"  stem candidates: {target_stems}\n"
        f"  clean_dir: {clean_dir}"
    )


def _copy_pair_twice(
    noisy_src: Path, clean_src: Path, out_noise_dir: Path, out_clean_dir: Path
) -> Tuple[Path, Path, Path, Path]:
    out_noise_dir.mkdir(parents=True, exist_ok=True)
    out_clean_dir.mkdir(parents=True, exist_ok=True)

    n1 = out_noise_dir / noisy_src.name
    n2 = out_noise_dir / f"{noisy_src.stem}__dup{noisy_src.suffix}"

    # Preserve full suffixes (e.g., .csv.gz)
    clean_name = clean_src.name
    if clean_name.endswith(".csv.gz"):
        base = clean_name[:-7]
        c1 = out_clean_dir / clean_name
        c2 = out_clean_dir / f"{base}__dup.csv.gz"
    else:
        c1 = out_clean_dir / clean_name
        c2 = out_clean_dir / f"{clean_src.stem}__dup{clean_src.suffix}"

    shutil.copy2(noisy_src, n1)
    shutil.copy2(noisy_src, n2)
    shutil.copy2(clean_src, c1)
    shutil.copy2(clean_src, c2)

    return n1, n2, c1, c2


def _run(cmd: list[str], cwd: Path) -> int:
    print("[CMD]")
    print("  " + " ".join(cmd))
    print("")
    proc = subprocess.run(cmd, cwd=str(cwd))
    return int(proc.returncode)


def _read_eval_rmse(out_dir: Path) -> Optional[float]:
    p = out_dir / "eval_per_ber.csv"
    if not p.exists():
        return None

    lines = p.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    if len(lines) < 2:
        return None

    header = [h.strip() for h in lines[0].split(",")]
    row = [x.strip() for x in lines[1].split(",")]

    rmse_cols = [i for i, h in enumerate(header) if "rmse" in h.lower()]
    if not rmse_cols:
        return None

    preferred = None
    for name in ("mean_rmse", "rmse", "mean_of_mean_rmse"):
        for i in rmse_cols:
            if header[i].lower() == name:
                preferred = i
                break
        if preferred is not None:
            break

    col = preferred if preferred is not None else rmse_cols[0]
    try:
        return float(row[col])
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Tiny overfit diagnostic (duplicate-traj train/val).")

    ap.add_argument("--config", required=True, help="Path to base YAML config used by exp_runner.py")
    ap.add_argument("--noise_dir", required=True, help="Original noisy dataset root")
    ap.add_argument("--clean_dir", required=True, help="Original clean dataset root")

    ap.add_argument("--prefer_contains", default=None, help="Prefer a noisy filename containing this substring")
    ap.add_argument("--noisy_file", default=None, help="Explicit noisy file (absolute, relative, or basename).")
    ap.add_argument(
        "--clean_basename",
        default=None,
        help="Explicit clean basename/stem (no extension), e.g. '..._0800'",
    )

    ap.add_argument("--out_root", default="results/tiny_overfit", help="Output root for tiny-overfit runs (repo-relative).")
    ap.add_argument("--run_name", default=None, help="Run name folder under out_root")

    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_train_windows", type=int, default=256)
    ap.add_argument("--eval_n_per_ber", type=int, default=1)

    ap.add_argument("--keep_tmp", action="store_true", help="Keep temporary mini dataset dir (debug).")

    # Early stop control:
    # - default: OFF
    # - enable: --early_stop
    # - compat disable: --no_early_stop (accepted; wins)
    ap.add_argument("--early_stop", action="store_true", help="Enable early stopping (default: off).")
    ap.add_argument("--no_early_stop", action="store_true", help="(compat) Disable early stopping (default already off).")

    return ap.parse_args()


def main() -> None:
    args = parse_args()

    if not EXP_RUNNER.exists():
        raise FileNotFoundError(f"exp_runner.py not found at expected path: {EXP_RUNNER}")

    noise_dir = Path(args.noise_dir).resolve()
    clean_dir = Path(args.clean_dir).resolve()
    cfg = Path(args.config).resolve()

    if not cfg.exists():
        raise FileNotFoundError(f"config not found: {cfg}")
    if not noise_dir.exists():
        raise FileNotFoundError(f"noise_dir not found: {noise_dir}")
    if not clean_dir.exists():
        raise FileNotFoundError(f"clean_dir not found: {clean_dir}")

    noisy_src = _pick_noisy_file(noise_dir, noisy_file=args.noisy_file, prefer_contains=args.prefer_contains)
    clean_src = _match_clean_by_basename(clean_dir, noisy_src, clean_basename_override=args.clean_basename)

    print("[TINY_OVERFIT] Selected pair:")
    print(f"  noisy: {noisy_src}")
    print(f"  clean: {clean_src}")
    print("")

    results_dir = (REPO_ROOT / "results").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="tiny_overfit_", dir=str(results_dir)))
    mini_noise = tmp_root / "noise"
    mini_clean = tmp_root / "clean"

    n1, n2, c1, c2 = _copy_pair_twice(noisy_src, clean_src, mini_noise, mini_clean)

    print("[TINY_OVERFIT] Mini dataset created:")
    print(f"  mini_noise: {mini_noise}")
    print(f"    - {n1.name}")
    print(f"    - {n2.name}")
    print(f"  mini_clean: {mini_clean}")
    print(f"    - {c1.name}")
    print(f"    - {c2.name}")
    print("")

    out_root_abs = (REPO_ROOT / args.out_root).resolve()
    out_root_abs.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name if args.run_name else f"tiny_overfit__{noisy_src.stem}"
    # IMPORTANT: run_name must be a simple folder name (no slashes) to avoid duplication
    run_name = run_name.replace("/", "__").replace("\\", "__")

    out_dir_abs = (out_root_abs / run_name).resolve()

    # Early stopping: default OFF
    enable_early_stop = bool(args.early_stop) and (not bool(args.no_early_stop))

    # ---- Null out all HM/RR knobs so exp_runner does NOT auto-enable them ----
    rr_null = {
        "enabled": False,
        "batches_per_turn": None,
        "steps_per_epoch": None,
        "force_rotate_steps": None,
        "shuffle_within_pair": None,
        "ber_order": None,
    }
    hm_null = {
        "enabled": False,
        "k_candidates": None,
        "n_selected": None,
        "hard_frac": None,
        "score_loss": None,
        "huber_delta": None,
        "warmup_steps": None,
        "ignore_top_frac": None,
        "turns_before_reload": None,
        "turns_per_epoch": None,
        "ber_order": None,
    }

    override = {
        "paths": {
            "noise_dir": mini_noise.as_posix(),
            "clean_dir": mini_clean.as_posix(),
            "out_root": out_root_abs.as_posix(),
            "output_dir": out_dir_abs.as_posix(),
        },
        "noise_dir": mini_noise.as_posix(),
        "clean_dir": mini_clean.as_posix(),
        "output_dir": out_dir_abs.as_posix(),
        "training": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "max_train_windows": int(args.max_train_windows),
            "balance_ber": True,  # keep StandardTrainer path
            "round_robin": rr_null,
            "hard_mining": hm_null,
        },
        "train_curriculum": {"enabled": False, "per_epoch": False},
        "evaluation": {"n_per_ber": int(args.eval_n_per_ber)},
        "early_stop": {"enabled": bool(enable_early_stop)},
    }

    override_json = tmp_root / "config_override.json"
    override_json.write_text(json.dumps(override, indent=2), encoding="utf-8")

    # Run exp_runner; pass run_name as a simple name
    cmd = [
        sys.executable,
        str(EXP_RUNNER),
        "--config", str(cfg),
        "--config_override", str(override_json),
        "--run_name", run_name,
        "--epochs", str(int(args.epochs)),
        "--batch_size", str(int(args.batch_size)),
        "--max_train_windows", str(int(args.max_train_windows)),
        "--eval_n_per_ber", str(int(args.eval_n_per_ber)),
    ]

    if not enable_early_stop:
        cmd.append("--no_early_stop")

    rc = _run(cmd, cwd=REPO_ROOT)
    if rc != 0:
        _eprint(f"[ERROR] exp_runner exited with code {rc}")
        if not args.keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)
        sys.exit(rc)

    print(f"[TINY_OVERFIT] Output dir (expected): {out_dir_abs}")

    rmse = _read_eval_rmse(out_dir_abs)
    if rmse is None:
        _eprint("[WARN] Could not read RMSE from eval_per_ber.csv (missing or unexpected format).")
        _eprint(f"       Please check: {out_dir_abs / 'eval_per_ber.csv'}")
    else:
        print(f"[TINY_OVERFIT] First-row eval RMSE parsed from eval_per_ber.csv: {rmse:.6f}")
        if rmse < 5.0:
            print("[TINY_OVERFIT][OK] RMSE collapsed (pipeline can learn on identical train/val).")
        else:
            print("[TINY_OVERFIT][WARN] RMSE did NOT collapse (suspect pairing/metric/learning issue).")

    if args.keep_tmp:
        print(f"[TINY_OVERFIT] Keeping tmp mini-dataset dir: {tmp_root}")
    else:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
