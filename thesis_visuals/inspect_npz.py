# thesis_visuals/inspect_npz.py
"""
Usage: python thesis_visuals/inspect_npz.py <path_to_file>
"""
import sys, os, gzip, zipfile
import numpy as np

if len(sys.argv) < 2:
    print("Usage: python inspect_npz.py <path_to_file>")
    sys.exit(1)

path = sys.argv[1]
print(f"\nInspecting: {path}\n{'='*60}")
print(f"File size: {os.path.getsize(path)} bytes")

with open(path, 'rb') as f:
    magic = f.read(6)
print(f"Magic bytes: {magic.hex()} → {magic}\n")

# Standard npz (zip)
try:
    with zipfile.ZipFile(path, 'r') as z:
        print(f"ZIP members: {z.namelist()}")
        for name in z.namelist():
            with z.open(name) as f:
                arr = np.load(f, allow_pickle=True)
                flat = arr.flatten()
                # If object array, unwrap
                if arr.dtype == object:
                    inner = arr.item() if arr.ndim == 0 else flat[0]
                    arr2 = np.asarray(inner)
                    print(f"  '{name}': object-wrapped → inner dtype={arr2.dtype}, shape={arr2.shape}, first3={arr2.flatten()[:3]}")
                else:
                    print(f"  '{name}': dtype={arr.dtype}, shape={arr.shape}, first3={flat[:3]}")
    sys.exit(0)
except Exception as e:
    print(f"ZIP failed: {e}")

# Gzip npy
try:
    with gzip.open(path, 'rb') as f:
        arr = np.load(f, allow_pickle=True)
    print(f"GZIP npy: dtype={arr.dtype}, shape={arr.shape}, first3={arr.flatten()[:3]}")
    sys.exit(0)
except Exception as e:
    print(f"GZIP failed: {e}")

# Raw npy
try:
    arr = np.load(path, allow_pickle=True)
    print(f"Raw npy: dtype={arr.dtype}, shape={arr.shape}, first3={arr.flatten()[:3]}")
except Exception as e:
    print(f"Raw npy failed: {e}")

print(f"\n{'='*60}\n")