# data_processing/split_train_test.py
# ----------------------------------------------------------------------
# Split u32 NPZ BER-noised trajectories into:
#   data/Train_Validation/
#   data/Test/
#
# For the new dataset layout produced by data_processing/redataset_u32.py:
#   data/datasets/lla_u32_v1/noisy_u32/<noise_type>/BERXX/*.npz
#
# Key behaviors:
# - Discovers *.npz containing "BER##" under noise_root (recursive)
# - Groups by "trajectory key" so all BER + noise_type variants of one
#   trajectory remain in the same split
# - Writes a *flat* output directory (no subfolders) because exp1_run.py
#   uses os.listdir(noise_dir) and does not walk recursively.
# - Default is COPY (safe); supports --move or --link (symlink) to avoid duplication
# ----------------------------------------------------------------------

import os
import re
import shutil
import argparse
from collections import defaultdict
from typing import Dict, List


# New noise artifacts are NPZ
NOISE_EXTS = (".npz",)
BER_RE = re.compile(r"BER(\d{1,3})")  # BER10, BER40, etc.


def _is_noise_file(fn: str) -> bool:
    if not fn.endswith(NOISE_EXTS):
        return False
    return BER_RE.search(fn) is not None


def _trajectory_key_from_noise_filename(fn: str) -> str:
    """
    Derive a stable "trajectory id" key from a u32 NPZ noise filename so that
    all BER variants and noise-type variants stay together.

    Expected NPZ naming from redataset_u32.py:
      <stem>_<noise_type>_BERXX.npz
    where noise_type in {uniform, burst, mixed}

    We want the key to be just <stem>.
    """
    base = fn

    # strip extension
    if base.endswith(".npz"):
        base = base[:-4]

    # remove trailing _BERxx (and anything after)
    base = re.sub(r"_BER\d+.*$", "", base)

    # remove trailing noise type tags
    base = re.sub(r"(_uniform|_mixed|_burst)$", "", base)

    return base


def _walk_noise_files(noise_root: str) -> List[str]:
    out: List[str] = []
    for root, _, files in os.walk(noise_root):
        for f in files:
            if _is_noise_file(f):
                out.append(os.path.join(root, f))
    return sorted(out)


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _safe_unlink(path: str):
    try:
        if os.path.islink(path) or os.path.isfile(path):
            os.unlink(path)
    except Exception:
        pass


def _place_file(src: str, dst: str, move: bool, link: bool):
    """
    Copy/move/link src -> dst.
    - If dst exists, overwrite it (safe for repeated runs).
    - link uses symlink (fast, no duplication). Falls back to copy on failure.
    """
    _ensure_dir(os.path.dirname(dst))

    if os.path.abspath(src) == os.path.abspath(dst):
        return

    # Overwrite behavior
    if os.path.exists(dst) or os.path.islink(dst):
        _safe_unlink(dst)

    if link:
        try:
            os.symlink(os.path.abspath(src), dst)
            return
        except Exception:
            # fallback to copy
            pass

    if move:
        shutil.move(src, dst)
    else:
        shutil.copy2(src, dst)


def split_noise_into_train_test(
    noise_root: str,
    out_train: str,
    out_test: str,
    test_frac: float,
    seed: int,
    move: bool,
    link: bool,
):
    noise_root = os.path.abspath(noise_root)
    out_train = os.path.abspath(out_train)
    out_test = os.path.abspath(out_test)

    if not os.path.isdir(noise_root):
        raise FileNotFoundError(f"noise_root not found: {noise_root}")

    if move and link:
        raise ValueError("Choose only one: --move or --link (not both).")

    _ensure_dir(out_train)
    _ensure_dir(out_test)

    noise_files = _walk_noise_files(noise_root)
    if not noise_files:
        raise RuntimeError(
            f"No NPZ noise files with BER token found under: {noise_root}\n"
            f"Expected files like: <traj>_uniform_BER40.npz"
        )

    # Group by trajectory key so all BER + noise_type variants stay together
    groups: Dict[str, List[str]] = defaultdict(list)
    for p in noise_files:
        key = _trajectory_key_from_noise_filename(os.path.basename(p))
        groups[key].append(p)

    keys = sorted(groups.keys())
    n_keys = len(keys)

    # Deterministic shuffle
    import random
    rng = random.Random(int(seed))
    rng.shuffle(keys)

    n_test = int(round(float(test_frac) * n_keys))
    n_test = max(1, n_test) if n_keys > 1 else 0
    test_keys = set(keys[:n_test])
    train_keys = set(keys[n_test:])

    # Execute placement (flat output)
    n_train_files = 0
    n_test_files = 0

    # Optional: collision guard. If two src files share the same basename (rare),
    # we suffix with a short counter.
    used_names_train = set()
    used_names_test = set()

    def _unique_name(target_set: set, basename: str) -> str:
        if basename not in target_set:
            target_set.add(basename)
            return basename
        stem, ext = os.path.splitext(basename)
        k = 2
        while True:
            cand = f"{stem}__dup{k}{ext}"
            if cand not in target_set:
                target_set.add(cand)
                return cand
            k += 1

    for key, files in groups.items():
        is_test = key in test_keys
        target_dir = out_test if is_test else out_train
        name_set = used_names_test if is_test else used_names_train

        for src in files:
            bn = os.path.basename(src)
            bn = _unique_name(name_set, bn)
            dst = os.path.join(target_dir, bn)
            _place_file(src, dst, move=move, link=link)
            if is_test:
                n_test_files += 1
            else:
                n_train_files += 1

    mode = "MOVE" if move else ("LINK" if link else "COPY")
    print(f"[INFO] noise_root     : {noise_root}")
    print(f"[INFO] out_train      : {out_train}")
    print(f"[INFO] out_test       : {out_test}")
    print(f"[INFO] mode           : {mode}")
    print(f"[INFO] seed           : {seed}")
    print(f"[INFO] test_frac      : {test_frac}")
    print(f"[INFO] trajectories   : total={n_keys}  train={len(train_keys)}  test={len(test_keys)}")
    print(f"[INFO] noise files    : train={n_train_files}  test={n_test_files}  total={n_train_files + n_test_files}")
    print("[DONE] Split complete.")


def main():
    ap = argparse.ArgumentParser(description="Split u32 NPZ BER-noise files into Train_Validation and Test (flat dirs).")
    ap.add_argument(
        "--noise_root",
        type=str,
        required=True,
        help="Folder containing u32 NPZ noise files (searched recursively), e.g. data/datasets/lla_u32_v1/noisy_u32",
    )
    ap.add_argument("--data_root", type=str, default="data", help="Repo data root (default: ./data).")
    ap.add_argument("--test_frac", type=float, default=0.25, help="Fraction of trajectories to assign to Test.")
    ap.add_argument("--seed", type=int, default=2026, help="Deterministic split seed.")
    ap.add_argument("--move", action="store_true", help="Move instead of copy (destructive).")
    ap.add_argument("--link", action="store_true", help="Symlink instead of copy (fast, no duplication).")
    args = ap.parse_args()

    data_root = os.path.abspath(args.data_root)
    out_train = os.path.join(data_root, "Train_Validation")
    out_test = os.path.join(data_root, "Test")

    split_noise_into_train_test(
        noise_root=args.noise_root,
        out_train=out_train,
        out_test=out_test,
        test_frac=float(args.test_frac),
        seed=int(args.seed),
        move=bool(args.move),
        link=bool(args.link),
    )


if __name__ == "__main__":
    main()
