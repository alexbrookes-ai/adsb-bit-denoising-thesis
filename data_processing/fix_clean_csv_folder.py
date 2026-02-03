#!/usr/bin/env python3
"""
data_processing/fix_clean_csv_folder.py
----------------------------------------------------------------------
Fix dataset clean_csv folder when the original copy source was wrong.

What this script does (by default):
1) Moves the existing <dataset_root>/clean_csv to a timestamped backup folder.
2) Rebuilds <dataset_root>/clean_csv by copying *.gz from --clean_source_root.
3) Updates <dataset_root>/manifest.csv to point source_clean_csv to the new files.
4) Updates every *.npz under <dataset_root>/noisy_u32/** to store the new source_clean_csv path.

Typical usage:
  python3 data_processing/fix_clean_csv_folder.py \
    --dataset_root data/datasets/lla_u32_v1 \
    --clean_source_root 0_legacy_dataset/Clean_LLA

Dry-run:
  python3 data_processing/fix_clean_csv_folder.py \
    --dataset_root data/datasets/lla_u32_v1 \
    --clean_source_root 0_legacy_dataset/Clean_LLA \
    --dry_run

Notes:
- This script assumes basenames match between clean files and whatever names exist in manifest/npz.
- It copies files byte-for-byte (gzipped CSV preserved).
"""

import argparse
import os
import shutil
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _list_gz_files(folder: str) -> List[str]:
    files = []
    for fn in os.listdir(folder):
        if fn.endswith(".gz"):
            files.append(os.path.join(folder, fn))
    files.sort()
    return files


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _copy_file(src: str, dst: str, *, dry_run: bool) -> None:
    _ensure_dir(os.path.dirname(dst))
    if dry_run:
        return
    shutil.copyfile(src, dst)


def _move_dir(src_dir: str, dst_dir: str, *, dry_run: bool) -> None:
    if not os.path.isdir(src_dir):
        return
    if dry_run:
        return
    shutil.move(src_dir, dst_dir)


def _walk_npz_files(root_dir: str) -> List[str]:
    out = []
    for r, _, fns in os.walk(root_dir):
        for fn in fns:
            if fn.endswith(".npz"):
                out.append(os.path.join(r, fn))
    out.sort()
    return out


def _safe_npz_rewrite_source(npz_path: str, new_source_clean_csv: str, *, dry_run: bool) -> bool:
    """
    Rewrite a compressed NPZ to update 'source_clean_csv' field while preserving other arrays.
    Returns True if updated, False if field not present.
    """
    try:
        with np.load(npz_path, allow_pickle=True) as z:
            keys = list(z.keys())
            if "source_clean_csv" not in keys:
                return False

            data = {k: z[k] for k in keys}

        # Overwrite field (store as numpy array of string like original code)
        data["source_clean_csv"] = np.array(new_source_clean_csv)

        if dry_run:
            return True

        tmp_path = npz_path + ".tmp"
        np.savez_compressed(tmp_path, **data)
        os.replace(tmp_path, npz_path)
        return True
    except Exception as e:
        print(f"[WARN] Failed to update npz: {npz_path} ({e})")
        return False


def _build_basename_map(clean_source_root: str) -> Dict[str, str]:
    """
    Map basename -> full path for clean source gz files.
    """
    files = _list_gz_files(clean_source_root)
    m = {}
    for p in files:
        m[os.path.basename(p)] = p
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True, help="e.g. data/datasets/lla_u32_v1")
    ap.add_argument("--clean_source_root", required=True, help="e.g. 0_legacy_dataset/Clean_LLA")
    ap.add_argument("--dry_run", action="store_true", help="Print actions, do not modify files")
    ap.add_argument("--no_backup", action="store_true", help="Do not backup old clean_csv; overwrite in place")
    ap.add_argument("--skip_manifest", action="store_true", help="Do not update manifest.csv")
    ap.add_argument("--skip_npz", action="store_true", help="Do not update noisy_u32 npz metadata")
    args = ap.parse_args()

    dataset_root = os.path.abspath(args.dataset_root)
    clean_source_root = os.path.abspath(args.clean_source_root)

    clean_dst_dir = os.path.join(dataset_root, "clean_csv")
    manifest_path = os.path.join(dataset_root, "manifest.csv")
    noisy_u32_root = os.path.join(dataset_root, "noisy_u32")

    if not os.path.isdir(dataset_root):
        print(f"[ERR] dataset_root not found: {dataset_root}")
        return 2
    if not os.path.isdir(clean_source_root):
        print(f"[ERR] clean_source_root not found: {clean_source_root}")
        return 2

    src_map = _build_basename_map(clean_source_root)
    if not src_map:
        print(f"[ERR] No *.gz files found in: {clean_source_root}")
        return 2

    print(f"[INFO] dataset_root       = {dataset_root}")
    print(f"[INFO] clean_source_root = {clean_source_root}")
    print(f"[INFO] dry_run           = {args.dry_run}")
    print(f"[INFO] found clean files = {len(src_map)}")

    # 1) Backup or prepare destination
    if os.path.isdir(clean_dst_dir) and not args.no_backup:
        backup_dir = os.path.join(dataset_root, f"clean_csv_BAD_{_timestamp()}")
        print(f"[DO] backup: {clean_dst_dir} -> {backup_dir}")
        _move_dir(clean_dst_dir, backup_dir, dry_run=args.dry_run)

    _ensure_dir(clean_dst_dir)

    # 2) Copy correct clean files
    copied = 0
    for base, src_path in sorted(src_map.items()):
        dst_path = os.path.join(clean_dst_dir, base)
        print(f"[DO] copy: {src_path} -> {dst_path}")
        _copy_file(src_path, dst_path, dry_run=args.dry_run)
        copied += 1

    print(f"[OK] clean_csv rebuilt (copied {copied} files)")

    # 3) Update manifest.csv (recommended)
    if not args.skip_manifest:
        if not os.path.isfile(manifest_path):
            print(f"[WARN] manifest.csv not found: {manifest_path} (skipping)")
        else:
            print(f"[INFO] updating manifest.csv: {manifest_path}")
            man = pd.read_csv(manifest_path)

            if "source_clean_csv" not in man.columns:
                print("[WARN] manifest.csv missing 'source_clean_csv' column (skipping)")
            else:
                missing = 0
                new_paths = []
                for v in man["source_clean_csv"].astype(str).tolist():
                    base = os.path.basename(v)
                    if base in src_map:
                        new_paths.append(os.path.join(clean_dst_dir, base))
                    else:
                        # keep original if we can't map it
                        new_paths.append(v)
                        missing += 1

                man["source_clean_csv"] = new_paths
                if missing > 0:
                    print(f"[WARN] manifest: {missing} rows had basenames not found in clean_source_root (left unchanged)")

                if args.dry_run:
                    print("[DRY] would write updated manifest.csv")
                else:
                    man.to_csv(manifest_path, index=False)
                    print("[OK] wrote updated manifest.csv")

    # 4) Update NPZ metadata (recommended)
    if not args.skip_npz:
        if not os.path.isdir(noisy_u32_root):
            print(f"[WARN] noisy_u32 root not found: {noisy_u32_root} (skipping npz update)")
        else:
            npz_files = _walk_npz_files(noisy_u32_root)
            print(f"[INFO] npz files found under noisy_u32: {len(npz_files)}")

            updated = 0
            no_field = 0
            for npz_path in npz_files:
                # Determine basename by reading current source_clean_csv (fast) and mapping by basename
                try:
                    with np.load(npz_path, allow_pickle=True) as z:
                        if "source_clean_csv" not in z:
                            no_field += 1
                            continue
                        cur = str(z["source_clean_csv"])
                        base = os.path.basename(cur)
                except Exception:
                    # If we can't read it, attempt fallback using manifest-like basename inference from filename is risky
                    print(f"[WARN] could not read source_clean_csv from {npz_path} (skipping)")
                    continue

                if base not in src_map:
                    # Leave unchanged (we can't confidently map)
                    continue

                new_src = os.path.join(clean_dst_dir, base)
                ok = _safe_npz_rewrite_source(npz_path, new_src, dry_run=args.dry_run)
                if ok:
                    updated += 1

            print(f"[OK] npz source_clean_csv updated: {updated}")
            if no_field > 0:
                print(f"[INFO] npz missing source_clean_csv field: {no_field}")

    print("[DONE] clean_csv fix complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
