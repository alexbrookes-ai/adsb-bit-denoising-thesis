# data_processing/pairs.py
import os
import re
from typing import List, Tuple

_BER_RE = re.compile(r"BER(\d{2})\.gz$")

def _parse_ber(filename: str) -> int | None:
    m = _BER_RE.search(filename)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None

def _match_clean(noise_filename: str, clean_dir: str) -> str | None:
    base = noise_filename.split(".csv")[0]
    for f in os.listdir(clean_dir):
        if f.startswith(base):
            return os.path.join(clean_dir, f)
    return None

def list_file_pairs(clean_dir: str, noise_dir: str, ber_limit: int) -> List[Tuple[str, str]]:
    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"Noise dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"Clean dir not found: {clean_dir}")

    pairs: list[tuple[str, str]] = []
    for nf in os.listdir(noise_dir):
        ber = _parse_ber(nf)
        if ber is None or ber > int(ber_limit):
            continue
        clean_path = _match_clean(nf, clean_dir)
        if clean_path is None:
            continue
        pairs.append((os.path.join(noise_dir, nf), clean_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching noise/clean pairs found with BER≤{ber_limit} in {noise_dir} / {clean_dir}"
        )
    return pairs

def list_file_pairs_eq(clean_dir: str, noise_dir: str, ber_exact: int) -> List[Tuple[str, str]]:
    if not os.path.isdir(noise_dir):
        raise FileNotFoundError(f"Noise dir not found: {noise_dir}")
    if not os.path.isdir(clean_dir):
        raise FileNotFoundError(f"Clean dir not found: {clean_dir}")

    pairs: list[tuple[str, str]] = []
    for nf in os.listdir(noise_dir):
        ber = _parse_ber(nf)
        if ber is None or ber != int(ber_exact):
            continue
        clean_path = _match_clean(nf, clean_dir)
        if clean_path is None:
            continue
        pairs.append((os.path.join(noise_dir, nf), clean_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching noise/clean pairs found with BER=={ber_exact} in {noise_dir} / {clean_dir}"
        )
    return pairs
