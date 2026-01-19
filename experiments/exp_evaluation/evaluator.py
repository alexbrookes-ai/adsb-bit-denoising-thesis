#!/usr/bin/env python3
"""
experiments/exp_evaluation/evaluator.py
----------------------------------------------------------------------
Model evaluation with stratified sampling.

DROP-IN (updated 2026-01-19)

Fixes (carried + new):
- Handles VAE dict outputs: {"recon_x": ..., "gate": ..., ...}
- Uses robust input calling: tries named dict -> tuple -> raw tensor
- Robust dataset batch unpacking
- Always writes CSVs (pandas optional; falls back to csv module)
- More reliable save_bits cap accounting

NEW (numeric stability + correctness):
- Sanitizes decoded floats (nan/inf -> finite) and clips to physical bounds
  (defaults to latitude [-90, 90], configurable via evaluation.clip_min/max)
- Accumulates metrics in float64 and avoids overflow in diff*diff
- Logs (once per file) when non-finite/clipped values were observed

CRITICAL FIX (per-BER count correctness when bootstrap_repeats == 1):
- When bootstrap_repeats<=1, eval_per_ber.csv aggregates directly across
  per-file RMSEs so count reflects number of files evaluated (e.g., 10).

NEW (hypothesis testing support):
- Optionally writes per-sample decoded float pairs for shrinkage/tail diagnostics:
    eval_samples.csv with columns:
      encoder, decoder, bootstrap, ber, file, y_true, y_pred
- Controlled by evaluation.save_samples_csv (default True).
- Caps to prevent runaway size:
    evaluation.samples_cap_total (default 250000 rows)
    evaluation.samples_cap_per_file (default 25000 rows)
"""

from __future__ import annotations

import os
import math
import csv
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import tensorflow as tf

from experiments.data.sampling import StratifiedSampler
from experiments.data.dataset_builder import DatasetBuilder
from experiments.data.superwindow import SuperwindowPacker
from experiments.builders.adjacency import AdjacencyBuilder
from data_processing.bit_utils import tensor_to_float

try:
    import pandas as pd
except Exception:
    pd = None


def _ensure_dir(p: str) -> None:
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass


def _safe_basename(p: str) -> str:
    try:
        return os.path.basename(p)
    except Exception:
        return str(p)


def _extract_recon(preds):
    """
    Accepts:
      - dict with key 'recon_x'
      - tuple/list where recon is first element
      - tensor
    Returns: recon tensor
    """
    if isinstance(preds, dict):
        if "recon_x" in preds:
            return preds["recon_x"]
        # fallback if older key(s)
        for k in ("recon", "y_pred", "pred"):
            if k in preds:
                return preds[k]
        raise ValueError(f"Model returned dict without recon_x (keys={list(preds.keys())})")

    if isinstance(preds, (tuple, list)):
        if len(preds) == 0:
            raise ValueError("Model returned empty tuple/list.")
        return preds[0]

    return preds


def _try_predict(vae, bx, ba=None):
    """
    Try calling the model in a few common input styles:
      1) named dict: {"x_in": bx, "adj_in": ba}
      2) tuple: (bx, ba)
      3) raw: bx
    """
    # 1) named dict
    try:
        if ba is not None:
            return vae({"x_in": bx, "adj_in": ba}, training=False)
        return vae({"x_in": bx}, training=False)
    except Exception:
        pass

    # 2) tuple
    try:
        if ba is not None:
            return vae((bx, ba), training=False)
        return vae(bx, training=False)
    except Exception:
        pass

    # 3) raw last resort
    if ba is not None:
        raise ValueError("Model could not be called with adjacency (named/tuple failed).")
    return vae(bx, training=False)


def _as_numpy(x) -> np.ndarray:
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)


def _sanitize_float_array(
    arr: np.ndarray,
    clip_min: float,
    clip_max: float,
) -> Tuple[np.ndarray, int, int]:
    """
    Ensure decoded floats are safe for metric accumulation.

    - Casts to float64
    - Replaces NaN/inf with finite values
    - Clips to [clip_min, clip_max]

    Returns: (sanitized_arr, n_nonfinite, n_clipped)
    """
    x = np.asarray(arr, dtype=np.float64)

    nonfinite = ~np.isfinite(x)
    n_nonfinite = int(np.sum(nonfinite))
    if n_nonfinite:
        # Deterministic mapping:
        #  - NaN -> 0
        #  - +inf -> clip_max
        #  - -inf -> clip_min
        x = np.nan_to_num(x, nan=0.0, posinf=clip_max, neginf=clip_min)

    x_clipped = np.clip(x, clip_min, clip_max)
    n_clipped = int(np.sum(x != x_clipped))
    return x_clipped, n_nonfinite, n_clipped


class Evaluator:
    """Handles model evaluation."""

    def __init__(
        self,
        vae,
        config: dict,
        file_discovery,
        out_dir: str,
        use_single_file: bool = False,
    ):
        self.vae = vae
        self.config = config
        self.file_discovery = file_discovery
        self.out_dir = out_dir
        self.use_single_file = use_single_file

        _ensure_dir(self.out_dir)

        # Eval config
        eval_cfg = config.get("evaluation", {}) or {}
        self.n_per_ber = int(eval_cfg.get("n_per_ber", 10))

        # ber_levels:
        raw_levels = eval_cfg.get("ber_levels", None)
        if isinstance(raw_levels, (list, tuple)) and len(raw_levels) > 0:
            try:
                self.ber_levels = [int(b) for b in raw_levels]
            except Exception:
                self.ber_levels = None
        else:
            self.ber_levels = None

        # Bootstrap evaluation (NO retraining)
        self.bootstrap_repeats = int(eval_cfg.get("bootstrap_repeats", 1))
        self.bootstrap_seed_stride = int(eval_cfg.get("bootstrap_seed_stride", 100000))

        # Numeric safety: decoded float sanitization/clipping.
        self.clip_min = float(eval_cfg.get("clip_min", -90.0))
        self.clip_max = float(eval_cfg.get("clip_max", 90.0))
        if self.clip_min > self.clip_max:
            self.clip_min, self.clip_max = self.clip_max, self.clip_min

        tr_cfg = config.get("training", {}) or {}
        self.batch_size = int(tr_cfg.get("batch_size", 32))

        self.save_bits = bool(eval_cfg.get("save_bits_npz", False))
        self.bits_cap = int(eval_cfg.get("bits_cap", 100000))  # approx total elements stored

        # ---- NEW: per-sample float export (hypothesis testing) ----
        self.save_samples_csv = bool(eval_cfg.get("save_samples_csv", True))
        self.samples_cap_total = int(eval_cfg.get("samples_cap_total", 250000))
        self.samples_cap_per_file = int(eval_cfg.get("samples_cap_per_file", 25000))
        self._sample_rows: List[dict] = []
        self._sample_rows_total = 0
        self._sample_rows_skipped = 0

        # Best-effort tags (useful for aggregation scripts)
        self._tag_encoder = "unknown"
        self._tag_decoder = "unknown"
        try:
            mcfg = (config.get("model", {}) or {})
            enc = mcfg.get("encoder") or mcfg.get("encoder_type") or config.get("encoder") or config.get("encoder_type")
            dec = mcfg.get("decoder") or mcfg.get("decoder_type") or config.get("decoder") or config.get("decoder_type")
            if isinstance(enc, str) and enc.strip():
                self._tag_encoder = enc.strip()
            if isinstance(dec, str) and dec.strip():
                self._tag_decoder = dec.strip()
        except Exception:
            pass

        # Helpers
        self.builder = DatasetBuilder(config)
        self.packer = SuperwindowPacker(config)
        self.adj_builder = AdjacencyBuilder(config)
        self.variant = str(config.get("model_type", ""))

        # Base seed for evaluation sampling
        self.base_seed = int(self.config.get("seed", 42))

    # -----------------------------
    # Public entrypoint
    # -----------------------------
    def evaluate(self):
        """Run full evaluation (optionally bootstrap-repeated)."""
        print("\n" + "=" * 70)
        print("EVALUATION")
        print("=" * 70)

        if self.use_single_file:
            print("[EVAL] Single-file mode (bootstrap disabled)")
            files_map = self._get_evaluation_files(seed=self.base_seed)
            results = self._run_one_pass(files_map, bootstrap_idx=None)
            self._save_results(results, bootstrap_rows=None)
            self._save_samples_csv_if_any()
            print("\n[EVAL] Evaluation complete")
            return

        B = max(1, int(self.bootstrap_repeats))

        # ---- CRITICAL FIX: if B==1, treat as NON-bootstrap and aggregate per-file RMSEs ----
        if B == 1:
            print(f"[EVAL] Stratified sampling: {self.n_per_ber} files/BER (no bootstrap)")
            files_map = self._get_evaluation_files(seed=self.base_seed)
            results = self._run_one_pass(files_map, bootstrap_idx=0)
            self._save_results(results, bootstrap_rows=None)
            self._save_samples_csv_if_any()
            print("\n[EVAL] Evaluation complete")
            return

        print(f"[EVAL] Bootstrap stratified eval: B={B} repeats, {self.n_per_ber} files/BER each")

        all_results: List[dict] = []
        all_boot_rows: List[dict] = []

        for b in range(B):
            seed_b = int(self.base_seed) + int(self.bootstrap_seed_stride) * int(b)
            print(f"\n[EVAL] Bootstrap {b+1}/{B} (seed={seed_b})")
            files_map = self._get_evaluation_files(seed=seed_b)

            if not files_map or all(len(v) == 0 for v in files_map.values()):
                print("[WARN] No files to evaluate for this bootstrap (skipping)")
                continue

            results_b = self._run_one_pass(files_map, bootstrap_idx=b)
            all_results.extend(results_b)

            boot_rows_b = self._aggregate_bootstrap(results_b)
            all_boot_rows.extend(boot_rows_b)

        if not all_results:
            print("[WARN] No results to save (all bootstraps empty?)")
            return

        self._save_results(all_results, bootstrap_rows=all_boot_rows)
        self._save_samples_csv_if_any()
        print("\n[EVAL] Evaluation complete")

    # -----------------------------
    # Sampling / file selection
    # -----------------------------
    def _iter_noise_files(self) -> List[str]:
        """
        Robustly obtain all noise files from FileDiscovery with minimal assumptions.
        """
        fd = self.file_discovery
        for meth in ("get_all_noise_files", "all_noise_files", "list_noise_files", "discover_noise_files"):
            if hasattr(fd, meth):
                try:
                    out = getattr(fd, meth)()
                    if out:
                        return list(out)
                except Exception:
                    pass
        # Last resort: try common attribute names
        for attr in ("noise_files", "_noise_files"):
            if hasattr(fd, attr):
                try:
                    out = getattr(fd, attr)
                    if out:
                        return list(out)
                except Exception:
                    pass
        return []

    def _extract_ber_from_filename(self, fname: str) -> Optional[int]:
        """
        Best-effort BER extraction:
          - Prefer FileDiscovery helper(s) if present
          - Otherwise fall back to simple pattern search "berXX"
        """
        fd = self.file_discovery
        # Prefer FileDiscovery extractor if exists
        for meth in ("extract_ber", "_extract_ber", "get_ber_from_name"):
            if hasattr(fd, meth):
                try:
                    b = getattr(fd, meth)(fname)
                    if b is None:
                        return None
                    return int(b)
                except Exception:
                    pass

        # Fallback: parse "ber10" / "BER_20" / etc.
        s = fname.lower()
        i = s.find("ber")
        if i < 0:
            return None
        # scan digits after "ber"
        j = i + 3
        digits = []
        while j < len(s) and s[j].isdigit():
            digits.append(s[j])
            j += 1
        if not digits:
            return None
        try:
            return int("".join(digits))
        except Exception:
            return None

    def _detect_ber_levels(self) -> List[int]:
        """Auto-detect BER levels present in noise_dir from filenames."""
        levels = set()
        for p in self._iter_noise_files():
            b = self._extract_ber_from_filename(os.path.basename(p))
            if b is not None:
                levels.add(int(b))
        return sorted(levels)

    def _get_evaluation_files(self, seed: int) -> dict:
        if self.use_single_file:
            print("[EVAL] Single-file mode")
            try:
                # Prefer FileDiscovery's picker if it exists
                if hasattr(self.file_discovery, "pick_noise_file"):
                    fpath = self.file_discovery.pick_noise_file(ber_limit=100, pick_tag="eval_single")
                else:
                    # fallback: just take first noise file
                    files = self._iter_noise_files()
                    if not files:
                        raise RuntimeError("No noise files found for single-file eval.")
                    fpath = files[0]
                return {999: [fpath]}
            except Exception as e:
                print(f"[WARN] Could not pick eval file: {e}")
                return {}

        ber_levels = self.ber_levels
        if ber_levels is None:
            ber_levels = self._detect_ber_levels()
            if not ber_levels:
                print("[WARN] Could not auto-detect ber_levels; no BER-tagged files?")
                return {}
            print(f"[EVAL] Auto-detected BER levels: {ber_levels}")

        print(f"[EVAL] Stratified sampling: {self.n_per_ber} files/BER (seed={seed})")
        sampler = StratifiedSampler(self.file_discovery, seed=int(seed))
        return sampler.sample_files(self.n_per_ber, ber_levels)

    # -----------------------------
    # Per-file evaluation
    # -----------------------------
    def _run_one_pass(self, files_map: dict, bootstrap_idx: Optional[int]) -> List[dict]:
        """Evaluate a single stratified draw (one bootstrap pass)."""
        results: List[dict] = []
        for ber in sorted(files_map.keys()):
            files = files_map.get(ber, [])
            if not files:
                continue

            print(f"\n--- BER {ber} ({len(files)} files) ---")
            for fpath in files:
                r = self._evaluate_file(fpath, ber, bootstrap_idx=bootstrap_idx)
                if r is not None:
                    results.append(r)
        return results

    def _find_clean_counterpart(self, noise_path: str) -> str:
        """
        Robustly resolve clean counterpart for a given noise file.
        """
        fd = self.file_discovery
        for meth in ("find_clean_counterpart", "get_clean_counterpart", "match_clean_file", "find_clean"):
            if hasattr(fd, meth):
                try:
                    return getattr(fd, meth)(noise_path)
                except Exception:
                    pass
        # fallback: try identity (some loaders can infer clean path)
        return noise_path

    def _evaluate_file(self, fpath: str, ber: int, bootstrap_idx: Optional[int]) -> Optional[dict]:
        try:
            clean_path = self._find_clean_counterpart(fpath)
            data = self.builder.load_pair(fpath, clean_path)
            X, Y = data["X"], data["Y"]

            (X_sw, Y_sw), _ = self.packer.pack(X, Y, self.variant)
            A = self.adj_builder.build(X_sw, self.variant)

            ds = self.builder.make_tf_dataset(X_sw, Y_sw, A, self.batch_size, shuffle=False)
            metrics = self._compute_metrics(ds, fpath, ber, bootstrap_idx=bootstrap_idx)

            out = {
                "file": _safe_basename(fpath),
                "ber": int(ber),
                "rmse": float(metrics["rmse"]),
                "mae": float(metrics["mae"]),
                "samples": int(metrics["count"]),
                "bootstrap": int(bootstrap_idx) if bootstrap_idx is not None else 0,
            }

            print(f"    {_safe_basename(fpath)}: RMSE={out['rmse']:.4f}  (n={out['samples']})")
            return out

        except Exception as e:
            print(f"[ERR] Failed evaluating {_safe_basename(fpath)}: {e}")
            return None

    # -----------------------------
    # Hypothesis-test per-sample export
    # -----------------------------
    def _maybe_collect_samples(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        fpath: str,
        ber: int,
        bootstrap_idx: Optional[int],
        per_file_counter: List[int],
    ) -> None:
        """
        Collect per-sample rows for hypothesis testing.

        Caps:
          - total rows: self.samples_cap_total
          - per file:   self.samples_cap_per_file

        per_file_counter is a single-element list so we can mutate it across batches.
        """
        if not self.save_samples_csv:
            return
        if self.samples_cap_total <= 0 or self.samples_cap_per_file <= 0:
            return
        if self._sample_rows_total >= self.samples_cap_total:
            self._sample_rows_skipped += int(np.size(y_true))
            return

        yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
        yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        n = min(int(yt.size), int(yp.size))
        if n <= 0:
            return

        remaining_total = int(self.samples_cap_total - self._sample_rows_total)
        remaining_file = int(self.samples_cap_per_file - per_file_counter[0])
        take = int(min(n, remaining_total, remaining_file))
        if take <= 0:
            self._sample_rows_skipped += int(n)
            return

        base = _safe_basename(fpath)
        bidx = int(bootstrap_idx) if bootstrap_idx is not None else 0

        for i in range(take):
            self._sample_rows.append(
                {
                    "encoder": self._tag_encoder,
                    "decoder": self._tag_decoder,
                    "bootstrap": bidx,
                    "ber": int(ber),
                    "file": base,
                    "y_true": float(yt[i]),
                    "y_pred": float(yp[i]),
                }
            )

        self._sample_rows_total += take
        per_file_counter[0] += take

        if take < n:
            self._sample_rows_skipped += int(n - take)

    # -----------------------------
    # Metric computation
    # -----------------------------
    def _compute_metrics(self, ds, fpath: str, ber: int, bootstrap_idx: Optional[int]) -> Dict[str, Any]:
        mse_sum = np.float64(0.0)
        mae_sum = np.float64(0.0)
        count = 0

        stored_preds = []
        stored_trues = []
        stored_elems = 0  # approx elements stored

        warned = False
        per_file_sample_count = [0]  # mutable counter for cap enforcement

        for batch in ds:
            bx, by, ba = self._unpack_batch(batch)

            preds = _try_predict(self.vae, bx, ba=ba)
            recon_bits = _extract_recon(preds)

            # Convert bits -> floats (repo utility)
            pred_f = tensor_to_float(recon_bits)
            true_f = tensor_to_float(by)

            pred_np = _as_numpy(pred_f)
            true_np = _as_numpy(true_f)

            pred_np, n_nf_p, n_clip_p = _sanitize_float_array(pred_np, self.clip_min, self.clip_max)
            true_np, n_nf_t, n_clip_t = _sanitize_float_array(true_np, self.clip_min, self.clip_max)

            if (n_nf_p or n_nf_t or n_clip_p or n_clip_t) and not warned:
                warned = True
                base = _safe_basename(fpath)
                print(
                    f"      [WARN] Sanitized decoded floats in {base}: "
                    f"pred(nonfinite={n_nf_p}, clipped={n_clip_p}), "
                    f"true(nonfinite={n_nf_t}, clipped={n_clip_t}). "
                    f"Using clip=[{self.clip_min},{self.clip_max}]."
                )

            # Per-sample export (capped)
            self._maybe_collect_samples(
                y_true=true_np,
                y_pred=pred_np,
                fpath=fpath,
                ber=int(ber),
                bootstrap_idx=bootstrap_idx,
                per_file_counter=per_file_sample_count,
            )

            diff = (pred_np - true_np).astype(np.float64, copy=False)
            mse_sum += np.sum(diff * diff, dtype=np.float64)
            mae_sum += np.sum(np.abs(diff), dtype=np.float64)
            count += int(diff.size)

            # Store bits (optional)
            if self.save_bits and stored_elems < self.bits_cap:
                try:
                    rb = recon_bits.numpy().astype(np.float16, copy=False)
                    tb = by.numpy().astype(np.float16, copy=False)
                    stored_preds.append(rb)
                    stored_trues.append(tb)
                    stored_elems += int(rb.size) + int(tb.size)
                except Exception as e:
                    print(f"      [WARN] save_bits failed on batch for {_safe_basename(fpath)}: {e}")

        if self.save_bits and stored_preds:
            self._save_bits(fpath, stored_preds, stored_trues, bootstrap_idx=bootstrap_idx)

        if count <= 0:
            return {"rmse": 0.0, "mae": 0.0, "count": 0}

        rmse = float(math.sqrt(float(mse_sum / np.float64(count))))
        mae = float(mae_sum / np.float64(count))

        if not np.isfinite(rmse) or not np.isfinite(mae):
            base = _safe_basename(fpath)
            print(f"      [ERR] Non-finite metric after sanitization in {base}: rmse={rmse}, mae={mae}, count={count}.")
            rmse = float("inf") if not np.isfinite(rmse) else rmse
            mae = float("inf") if not np.isfinite(mae) else mae

        return {"rmse": rmse, "mae": mae, "count": count}

    def _unpack_batch(self, batch) -> Tuple[tf.Tensor, tf.Tensor, Optional[tf.Tensor]]:
        """
        Supports common dataset yields:
          - (x, y)
          - ((x, a), y)
          - ({...}, y)
        Returns: (bx, by, ba_or_None)
        """
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            x = batch[0]
            y = batch[1]

            if isinstance(x, dict):
                bx = x.get("x_in", x.get("x", None))
                ba = x.get("adj_in", x.get("adj", None))
                if bx is None:
                    raise ValueError("Batch dict input missing x_in/x.")
                return bx, y, ba

            if isinstance(x, (tuple, list)) and len(x) >= 2:
                return x[0], y, x[1]

            return x, y, None

        raise ValueError(f"Unexpected batch structure: type={type(batch)}")

    # -----------------------------
    # Artifact saves
    # -----------------------------
    def _save_bits(self, fpath: str, preds: list, trues: list, bootstrap_idx: Optional[int]) -> None:
        cat_p = np.concatenate(preds, axis=0)
        cat_t = np.concatenate(trues, axis=0)

        base = _safe_basename(fpath).replace(".npz", "").replace(".csv", "")
        btag = f"_b{int(bootstrap_idx)}" if bootstrap_idx is not None else ""
        npz_name = f"{base}{btag}_eval_bits.npz"
        npz_path = os.path.join(self.out_dir, npz_name)

        np.savez_compressed(npz_path, y_pred=cat_p, y_true=cat_t)
        print(f"      Saved bits: {npz_name}")

    def _save_samples_csv_if_any(self) -> None:
        """
        Writes eval_samples.csv if enabled and any rows were collected.
        Uses pandas if available, otherwise csv module.
        """
        if not self.save_samples_csv:
            return
        if not self._sample_rows:
            return

        out_path = os.path.join(self.out_dir, "eval_samples.csv")
        _ensure_dir(self.out_dir)

        cols = ["encoder", "decoder", "bootstrap", "ber", "file", "y_true", "y_pred"]

        try:
            if pd is not None:
                df = pd.DataFrame(self._sample_rows)
                for c in cols:
                    if c not in df.columns:
                        df[c] = ""
                df = df[cols]
                df.to_csv(out_path, index=False)
            else:
                with open(out_path, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader()
                    for r in self._sample_rows:
                        w.writerow({k: r.get(k, "") for k in cols})

            msg = f"[OK] Wrote eval_samples.csv: {out_path} (rows={len(self._sample_rows)})"
            if self._sample_rows_skipped:
                msg += f"  [skipped={self._sample_rows_skipped} due to caps]"
            print(msg)
        except Exception as e:
            print(f"[WARN] Failed to write eval_samples.csv: {e}")

    # -----------------------------
    # Aggregation + CSV writing
    # -----------------------------
    def _aggregate_bootstrap(self, results: List[dict]) -> List[dict]:
        """
        Build per-bootstrap-per-BER summary rows from per-file results.
        Output rows: bootstrap, ber, mean, std, count
        """
        if not results:
            return []

        by = {}
        for r in results:
            b = int(r.get("bootstrap", 0))
            ber = int(r.get("ber", -1))
            rmse = float(r.get("rmse", 0.0))
            by.setdefault((b, ber), []).append(rmse)

        rows = []
        for (b, ber), vals in sorted(by.items(), key=lambda t: (t[0][0], t[0][1])):
            arr = np.asarray(vals, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                mean = float("inf")
                std = float("nan")
                n = 0
            else:
                mean = float(np.mean(arr))
                std = float(np.std(arr, ddof=0))
                n = int(arr.size)

            rows.append({"bootstrap": b, "ber": ber, "mean": mean, "std": std, "count": n})
        return rows

    def _save_results(self, results: list, bootstrap_rows: Optional[List[dict]]) -> None:
        if not results:
            print("[WARN] No results to save")
            return

        _ensure_dir(self.out_dir)

        per_file_path = os.path.join(self.out_dir, "eval_per_file.csv")
        per_ber_boot_path = os.path.join(self.out_dir, "eval_per_ber_bootstrap.csv")
        per_ber_path = os.path.join(self.out_dir, "eval_per_ber.csv")

        # --- pandas path ---
        if pd is not None:
            df = pd.DataFrame(results)
            df.to_csv(per_file_path, index=False)
            print(f"\n[EVAL] Saved per-file results: {per_file_path}")

            if bootstrap_rows is not None and len(bootstrap_rows) > 0:
                dfb = pd.DataFrame(bootstrap_rows)
                dfb.to_csv(per_ber_boot_path, index=False)
                print(f"[EVAL] Saved per-bootstrap per-BER: {per_ber_boot_path}")

                dfb2 = dfb[np.isfinite(dfb["mean"].to_numpy(dtype=np.float64))]
                agg = dfb2.groupby("ber")["mean"].agg(["mean", "std", "count"]).reset_index()
                agg.to_csv(per_ber_path, index=False)

                print("\n[SUMMARY] Per-BER RMSE across bootstraps (mean of means ± std):")
                print(agg.to_string(index=False))
                print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")
                return

            # No bootstrap: aggregate across files
            grp = df.groupby("ber")["rmse"].agg(["mean", "std", "count"]).reset_index()
            grp.to_csv(per_ber_path, index=False)

            print("\n[SUMMARY] Per-BER RMSE:")
            print(grp.to_string(index=False))
            print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")
            return

        # --- csv fallback ---
        keys = ["bootstrap", "file", "ber", "rmse", "mae", "samples"]
        with open(per_file_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow({k: r.get(k, "") for k in keys})
        print(f"\n[EVAL] Saved per-file results: {per_file_path}")

        if bootstrap_rows is not None and len(bootstrap_rows) > 0:
            with open(per_ber_boot_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["bootstrap", "ber", "mean", "std", "count"])
                w.writeheader()
                for row in bootstrap_rows:
                    w.writerow(row)
            print(f"[EVAL] Saved per-bootstrap per-BER: {per_ber_boot_path}")

            by_ber = {}
            for row in bootstrap_rows:
                ber = int(row["ber"])
                mean = float(row["mean"])
                if np.isfinite(mean):
                    by_ber.setdefault(ber, []).append(mean)

            rows = []
            for ber in sorted(by_ber.keys()):
                vals = np.asarray(by_ber[ber], dtype=np.float64)
                mean = float(np.mean(vals)) if vals.size else float("inf")
                std = float(np.std(vals, ddof=0)) if vals.size else float("nan")
                rows.append({"ber": ber, "mean": mean, "std": std, "count": int(vals.size)})

            with open(per_ber_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["ber", "mean", "std", "count"])
                w.writeheader()
                for row in rows:
                    w.writerow(row)

            print("\n[SUMMARY] Per-BER RMSE across bootstraps (mean of means ± std):")
            for row in rows:
                print(f" ber={row['ber']:>4}  mean={row['mean']:.6f}  std={row['std']:.6f}  n_boot={row['count']}")
            print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")
            return

        # no bootstrap: aggregate across files
        by_ber = {}
        for r in results:
            b = int(r.get("ber", 0))
            by_ber.setdefault(b, []).append(float(r.get("rmse", 0.0)))

        rows = []
        for b in sorted(by_ber.keys()):
            vals = np.asarray(by_ber[b], dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            mean = float(np.mean(vals)) if vals.size else float("inf")
            std = float(np.std(vals, ddof=0)) if vals.size else float("nan")
            rows.append({"ber": b, "mean": mean, "std": std, "count": int(vals.size)})

        with open(per_ber_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["ber", "mean", "std", "count"])
            w.writeheader()
            for row in rows:
                w.writerow(row)

        print("\n[SUMMARY] Per-BER RMSE:")
        for row in rows:
            print(f" ber={row['ber']:>4}  mean={row['mean']:.6f}  std={row['std']:.6f}  n_files={row['count']}")
        print(f"\n[EVAL] Saved per-BER summary: {per_ber_path}")
