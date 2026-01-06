# data_processing/pairs.py
import os
import re
from typing import List, Tuple, Optional

# Accept: ..._BER10.csv.gz, ..._BER10.gz, ..._BER10.npz, etc.
_BER_RE = re.compile(r"BER(\d{2})(?:\D|$)")

def _parse_ber(filename: str) -> Optional[int]:
    m = _BER_RE.search(filename)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def _strip_noise_suffix(filename: str) -> str:
    """
    Map noise filename -> base stem used to find the clean file.

    Handles common patterns:
      foo_mixed_BER10.npz      -> foo
      foo_uniform_BER20.csv.gz -> foo
      foo_BER30.csv.gz         -> foo
      foo.csv.gz               -> foo
    """
    name = filename

    # remove compression / extension suffixes
    for suf in (".csv.gz", ".gz", ".npz", ".csv"):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break

    # remove trailing _<type>_BERxx or _BERxx
    name = re.sub(r"_(?:mixed|uniform|burst)_BER\d{2}$", "", name)
    name = re.sub(r"_BER\d{2}$", "", name)

    return name

def _build_clean_index(clean_dir: str) -> dict[str, str]:
    """
    Build mapping stem -> clean_path for fast, deterministic matching.
    Stem is the filename without .csv.gz/.gz/.csv/.npz suffixes.
    """
    idx: dict[str, str] = {}
    for f in os.listdir(clean_dir):
        if not (f.endswith(".gz") or f.endswith(".csv") or f.endswith(".csv.gz")):
            continue

        stem = f
        for suf in (".csv.gz", ".gz", ".csv"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
                break

        # Keep first match; if duplicates exist, prefer exact .csv.gz
        path = os.path.join(clean_dir, f)
        if stem not in idx:
            idx[stem] = path
        else:
            # deterministic preference
            if idx[stem].endswith(".csv.gz"):
                continue
            if f.endswith(".csv.gz"):
                idx[stem] = path
    return idx

def list_file_pairs(clean_dir: str, noise_dir: str, ber_limit: int) -> List[Tuple[str, str]]:
    """
    Returns [(noise_path, clean_path), ...] for all noise files with BER <= ber_limit.
    Supports legacy noise (.gz) and new bit-exact noise (.npz).
    """
    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"Noise dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"Clean dir not found: {clean_dir}")

    clean_index = _build_clean_index(clean_dir)

    pairs: list[tuple[str, str]] = []
    for nf in os.listdir(noise_dir):
        if nf.startswith("."):
            continue
        ber = _parse_ber(nf)
        if ber is None or ber > int(ber_limit):
            continue

        stem = _strip_noise_suffix(nf)
        clean_path = clean_index.get(stem)
        if clean_path is None:
            continue

        pairs.append((os.path.join(noise_dir, nf), clean_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching noise/clean pairs found with BER≤{ber_limit} in {noise_dir} / {clean_dir}"
        )
    return pairs

def list_file_pairs_eq(clean_dir: str, noise_dir: str, ber_exact: int) -> List[Tuple[str, str]]:
    """
    Returns [(noise_path, clean_path), ...] for all noise files with BER == ber_exact.
    Supports legacy noise (.gz) and new bit-exact noise (.npz).
    """
    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"Noise dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"Clean dir not found: {clean_dir}")

    clean_index = _build_clean_index(clean_dir)

    pairs: list[tuple[str, str]] = []
    for nf in os.listdir(noise_dir):
        if nf.startswith("."):
            continue
        ber = _parse_ber(nf)
        if ber is None or ber != int(ber_exact):
            continue

        stem = _strip_noise_suffix(nf)
        clean_path = clean_index.get(stem)
        if clean_path is None:
            continue

        pairs.append((os.path.join(noise_dir, nf), clean_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching noise/clean pairs found with BER=={ber_exact} in {noise_dir} / {clean_dir}"
        )
    return pairs
