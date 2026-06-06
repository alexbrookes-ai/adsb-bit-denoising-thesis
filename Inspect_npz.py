#!/usr/bin/env python3
"""
Quick diagnostic: print the keys and array shapes inside a .npz file.
Usage: python inspect_npz.py <path_to_file.npz>
"""
import sys
import numpy as np

path = sys.argv[1]
print(f"File: {path}")
z = np.load(path, allow_pickle=True)
print(f"Keys: {z.files}")
for k in z.files:
    arr = z[k]
    if hasattr(arr, 'shape'):
        print(f"  {k}: shape={arr.shape}  dtype={arr.dtype}")
    else:
        print(f"  {k}: type={type(arr)}  value={repr(arr)[:200]}")