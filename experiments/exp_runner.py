#!/usr/bin/env python3
"""
experiments/exp_runner.py
----------------------------------------------------------------------
Main experiment runner - orchestrates training and evaluation.

Refactored from exp1_run.py (2026-01-11) into modular components.

DROP-IN (updated 2026-02-02; + hard-mining trainer support; + RMSE recon default + RMSE-aware monitor override)
PATCHED (2026-02-13): Added _export_eval_bits_npz to save bit-level predictions for visualization
PATCHED (2026-02-13): Robust eval-bit export:
  - Handles named input style {"x_in": ...} (per warmup log)
  - Extracts reconstruction/probabilities from VAE outputs that may be tensor/tuple/list/dict
  - Supports recon shapes (B,W,32) OR (B,32)

What this drop-in fixes / adds:
- Forces reconstruction loss to RMSE when loss.recon_type is unspecified (repo policy).
- Early stopping + checkpoint monitoring defaults to reconstruction loss (RMSE)
  when the experiment is configured for RMSE reconstruction.
    * Default monitor becomes: "val_reconstruction_loss"
    * Backward compat: maps "val_loss" -> "val_total_loss" (still)
    * If user explicitly sets a monitor via CLI (--early_stop_monitor), it is respected.
- Additionally: if recon is RMSE and config pins monitor to val_total_loss (legacy default),
  automatically flips config monitor(s) to val_reconstruction_loss UNLESS CLI monitor override is present.
- Resolved monitor is mirrored into BOTH:
    - early_stop.monitor
    - training.monitor
- Adds HardMiningTrainer wiring:
    * CLI flags: --hard_mining and hm_* overrides
    * Config injection: training.hard_mining.*
    * Trainer selection branch: curriculum -> hard_mining -> round_robin -> standard
    * Guardrail if both hard_mining and round_robin are enabled (hard_mining wins)
- Exports eval_bits.npz when requested via config or CLI flags
"""

from __future__ import annotations

import os
import sys
import argparse
from typing import Optional, Any, Dict


# Add repo root to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def parse_args():
    """Parse command line arguments."""
    ap = argparse.ArgumentParser(description="Experiment runner for VAE training/evaluation")

    # Core config
    ap.add_argument("--config", required=True, help="Path to base YAML config")
    ap.add_argument("--config_override", default=None, help="Path to JSON config overrides")
    ap.add_argument("--run_name", default=None, help="Override output run name/directory")

    # Superwindow (AoO) overrides
    ap.add_argument("--ao_k", type=int, default=None, help="Override superwindow k")
    ap.add_argument("--ao_stride", type=int, default=None, help="Override superwindow stride")

    # Training overrides
    ap.add_argument("--epochs", type=int, default=None, help="Override epochs")
    ap.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    ap.add_argument("--max_train_windows", type=int, default=None, help="Cap training windows (memory safety)")

    # Round-robin training
    ap.add_argument(
        "--round_robin",
        action="store_true",
        help="Enable round-robin training (trajectory streams by BER).",
    )
    ap.add_argument(
        "--rr_batches_per_turn",
        type=int,
        default=None,
        help="Batches per BER before switching (round robin).",
    )
    ap.add_argument(
        "--rr_steps_per_epoch",
        type=int,
        default=None,
        help="Steps per epoch for round robin (overrides derived).",
    )
    ap.add_argument(
        "--rr_force_rotate_steps",
        type=int,
        default=None,
        help="Force rotate trajectory after N steps even if not exhausted.",
    )
    ap.add_argument(
        "--rr_shuffle_within_pair",
        action="store_true",
        help="Shuffle within a single trajectory pair (NOT recommended for 'consecutive').",
    )

    # ------------------------------------------------------------------
    # Hard-mining training (trajectory-aware window selection)
    # ------------------------------------------------------------------
    ap.add_argument(
        "--hard_mining",
        action="store_true",
        help="Enable hard-mining trainer (select N hardest windows from K candidates per BER turn).",
    )
    ap.add_argument("--hm_k_candidates", type=int, default=None, help="Override training.hard_mining.k_candidates")
    ap.add_argument("--hm_n_selected", type=int, default=None, help="Override training.hard_mining.n_selected")
    ap.add_argument("--hm_hard_frac", type=float, default=None, help="Override training.hard_mining.hard_frac")
    ap.add_argument(
        "--hm_score_loss",
        type=str,
        default=None,
        help="Override training.hard_mining.score_loss ('mse'|'huber')",
    )
    ap.add_argument("--hm_huber_delta", type=float, default=None, help="Override training.hard_mining.huber_delta")
    ap.add_argument("--hm_warmup_steps", type=int, default=None, help="Override training.hard_mining.warmup_steps")
    ap.add_argument("--hm_ignore_top_frac", type=float, default=None, help="Override training.hard_mining.ignore_top_frac")
    ap.add_argument("--hm_turns_before_reload", type=int, default=None, help="Override training.hard_mining.turns_before_reload")
    ap.add_argument("--hm_turns_per_epoch", type=int, default=None, help="Override training.hard_mining.turns_per_epoch")

    # Early stopping (DEFAULT ON unless --no_early_stop)
    ap.add_argument("--no_early_stop", action="store_true", help="Disable early stopping (default: enabled).")
    ap.add_argument("--early_stop_patience", type=int, default=None, help="Override early_stop.patience")
    ap.add_argument(
        "--early_stop_monitor",
        type=str,
        default=None,
        help="Override early_stop.monitor (default: auto; prefers val_reconstruction_loss for RMSE)",
    )
    ap.add_argument("--early_stop_min_delta", type=float, default=None, help="Override early_stop.min_delta")
    ap.add_argument(
        "--early_stop_restore_best",
        type=int,
        default=None,
        help="Override early_stop.restore_best_weights (0/1)",
    )

    # Evaluation overrides
    ap.add_argument("--eval_n_per_ber", type=int, default=None, help="Stratified sample size per BER")
    ap.add_argument("--eval_use_single_file", action="store_true", help="Legacy mode: eval only on single val file")
    ap.add_argument("--eval_save_bits_npz", action="store_true", help="Export y_pred/y_true bits for exp0 metrics")

    # Evaluation-only mode
    ap.add_argument("--eval_only", action="store_true", help="Skip training; load best weights if present; eval only.")

    return ap.parse_args()


def _print_dir_tree(root: str, max_files: int = 120) -> None:
    """Best-effort debug listing (kept short)."""
    try:
        print(f"[DEBUG] Listing artifacts under: {root}")
        shown = 0
        for dirpath, _, filenames in os.walk(root):
            rel = os.path.relpath(dirpath, root)
            rel = "." if rel == "." else rel
            for fn in sorted(filenames):
                print(f"  {rel}/{fn}")
                shown += 1
                if shown >= max_files:
                    print("  ... (truncated)")
                    return
    except Exception as e:
        print(f"[DEBUG WARN] Could not walk dir tree: {e}")


def _inject_resolved_paths_into_config(config: dict, path_mgr, out_dir: str) -> None:
    """
    CRITICAL:
    Many downstream modules read output_dir/clean_dir/noise_dir from config
    (not from constructor args). If these are missing, they may skip writing.
    """
    if not isinstance(config, dict):
        return

    config["run_name"] = getattr(path_mgr, "run_name", config.get("run_name"))
    config["output_dir"] = out_dir

    paths = config.setdefault("paths", {})
    if isinstance(paths, dict):
        paths["output_dir"] = out_dir
        paths["clean_dir"] = getattr(path_mgr, "clean_dir", paths.get("clean_dir"))
        paths["noise_dir"] = getattr(path_mgr, "noise_dir", paths.get("noise_dir"))

    # Keep top-level mirrors too (some code uses these)
    if "clean_dir" not in config:
        config["clean_dir"] = getattr(path_mgr, "clean_dir", None)
    if "noise_dir" not in config:
        config["noise_dir"] = getattr(path_mgr, "noise_dir", None)


def _infer_recon_type(config: dict) -> str:
    """
    Best-effort inference of reconstruction type from config.

    We check:
      - config['loss']['recon_type']
      - config['recon_type']
      - config['loss_type'] (fallback)
    """
    if not isinstance(config, dict):
        return ""

    loss_cfg = config.get("loss", {}) or {}
    recon_type = ""
    if isinstance(loss_cfg, dict):
        rt = loss_cfg.get("recon_type", None)
        if isinstance(rt, str) and rt.strip():
            recon_type = rt.strip()

    if not recon_type:
        rt = config.get("recon_type", None)
        if isinstance(rt, str) and rt.strip():
            recon_type = rt.strip()

    if not recon_type:
        lt = config.get("loss_type", None)
        if isinstance(lt, str) and lt.strip():
            recon_type = lt.strip()

    return str(recon_type).strip().lower()


def _set_default_recon_rmse_if_unspecified(config: dict) -> None:
    """
    Repo policy: if recon_type is unspecified, default to RMSE.

    This ensures:
      - losses.py uses rmse
      - monitor policy can resolve to val_reconstruction_loss
    """
    if not isinstance(config, dict):
        return

    loss_cfg = config.get("loss", None)
    if loss_cfg is None or not isinstance(loss_cfg, dict):
        loss_cfg = {}
        config["loss"] = loss_cfg

    rt = loss_cfg.get("recon_type", None)
    if not isinstance(rt, str) or not rt.strip():
        loss_cfg["recon_type"] = "rmse"
        print("[LOSS][INFO] Set reconstruction loss to 'rmse' (default (loss.recon_type was unspecified)).")


def _default_monitor_for_config(config: dict) -> str:
    """
    Policy:
    - If recon is RMSE, prefer monitoring val_reconstruction_loss
    - Otherwise monitor val_total_loss

    (This assumes the repo logs:
      - val_reconstruction_loss
      - val_total_loss
    which matches your printed training logs.)
    """
    recon = _infer_recon_type(config)
    if recon == "rmse":
        return "val_reconstruction_loss"
    return "val_total_loss"


def _resolve_monitor_metric(config: dict) -> str:
    """
    Decide what metric callbacks should monitor.

    Resolution order (highest -> lowest priority):
      1) training.monitor
      2) early_stop.monitor
      3) top-level config.monitor
      4) policy default (RMSE -> val_reconstruction_loss, else val_total_loss)

    Backward compat:
      - "val_loss" -> "val_total_loss" (repo does not emit val_loss)
    """
    if not isinstance(config, dict):
        return "val_total_loss"

    training = config.get("training", {}) or {}
    early_stop = config.get("early_stop", {}) or {}

    monitor = None
    if isinstance(training, dict):
        monitor = training.get("monitor", None)

    if (not monitor) and isinstance(early_stop, dict):
        monitor = early_stop.get("monitor", None)

    if (not monitor):
        monitor = config.get("monitor", None)

    if not isinstance(monitor, str) or not monitor.strip():
        monitor = _default_monitor_for_config(config)

    monitor = monitor.strip()

    # Backward compat: repo doesn't emit val_loss; use val_total_loss.
    if monitor == "val_loss":
        monitor = "val_total_loss"

    return monitor


def _rmse_monitor_override_if_legacy_total_loss(config: dict, args) -> None:
    """
    If recon is RMSE, prefer val_reconstruction_loss.

    BUT:
      - Respect an explicit CLI override (--early_stop_monitor).
      - Treat config monitor=val_total_loss as a legacy default and flip it.
    """
    if not isinstance(config, dict):
        return

    if getattr(args, "early_stop_monitor", None) is not None:
        # Explicit CLI override wins; do nothing.
        return

    if _infer_recon_type(config) != "rmse":
        return

    tr = config.get("training", {}) or {}
    es = config.get("early_stop", {}) or {}

    tr_mon = tr.get("monitor", None) if isinstance(tr, dict) else None
    es_mon = es.get("monitor", None) if isinstance(es, dict) else None
    top_mon = config.get("monitor", None)

    flipped = False

    if isinstance(tr_mon, str) and tr_mon.strip() == "val_total_loss" and isinstance(tr, dict):
        tr["monitor"] = "val_reconstruction_loss"
        flipped = True

    if isinstance(es_mon, str) and es_mon.strip() == "val_total_loss" and isinstance(es, dict):
        es["monitor"] = "val_reconstruction_loss"
        flipped = True

    if isinstance(top_mon, str) and top_mon.strip() == "val_total_loss":
        config["monitor"] = "val_reconstruction_loss"
        flipped = True

    if flipped:
        print("[MONITOR][INFO] RMSE recon detected -> flipped legacy monitor 'val_total_loss' to 'val_reconstruction_loss' (no CLI override).")

    config["training"] = tr
    config["early_stop"] = es


def _inject_cli_training_overrides_into_config(config: dict, args) -> None:
    """Ensure CLI overrides are visible to modules that read config directly."""
    if not isinstance(config, dict):
        return

    tr_cfg = config.setdefault("training", {})
    if isinstance(tr_cfg, dict):
        if args.epochs is not None:
            tr_cfg["epochs"] = int(args.epochs)
        if args.batch_size is not None:
            tr_cfg["batch_size"] = int(args.batch_size)
        if args.max_train_windows is not None:
            tr_cfg["max_train_windows"] = int(args.max_train_windows)

        # Round-robin injection
        rr = tr_cfg.setdefault("round_robin", {})
        if isinstance(rr, dict):
            if bool(getattr(args, "round_robin", False)):
                rr["enabled"] = True
            if args.rr_batches_per_turn is not None:
                rr["batches_per_turn"] = int(args.rr_batches_per_turn)
            if args.rr_steps_per_epoch is not None:
                rr["steps_per_epoch"] = int(args.rr_steps_per_epoch)
            if args.rr_force_rotate_steps is not None:
                rr["force_rotate_steps"] = int(args.rr_force_rotate_steps)
            if bool(getattr(args, "rr_shuffle_within_pair", False)):
                rr["shuffle_within_pair"] = True

        # Hard-mining injection
        hm = tr_cfg.setdefault("hard_mining", {})
        if isinstance(hm, dict):
            if bool(getattr(args, "hard_mining", False)):
                hm["enabled"] = True

            if args.hm_k_candidates is not None:
                hm["k_candidates"] = int(args.hm_k_candidates)
            if args.hm_n_selected is not None:
                hm["n_selected"] = int(args.hm_n_selected)
            if args.hm_hard_frac is not None:
                hm["hard_frac"] = float(args.hm_hard_frac)
            if args.hm_score_loss is not None:
                hm["score_loss"] = str(args.hm_score_loss).strip()
            if args.hm_huber_delta is not None:
                hm["huber_delta"] = float(args.hm_huber_delta)
            if args.hm_warmup_steps is not None:
                hm["warmup_steps"] = int(args.hm_warmup_steps)
            if args.hm_ignore_top_frac is not None:
                hm["ignore_top_frac"] = float(args.hm_ignore_top_frac)
            if args.hm_turns_before_reload is not None:
                hm["turns_before_reload"] = int(args.hm_turns_before_reload)
            if args.hm_turns_per_epoch is not None:
                hm["turns_per_epoch"] = int(args.hm_turns_per_epoch)

    # Early stopping (DEFAULT ON unless --no_early_stop)
    es_cfg = config.setdefault("early_stop", {})
    if isinstance(es_cfg, dict):
        es_cfg["enabled"] = (not bool(getattr(args, "no_early_stop", False)))

        if args.early_stop_patience is not None:
            es_cfg["patience"] = int(args.early_stop_patience)

        # CLI override wins if provided
        if args.early_stop_monitor is not None:
            es_cfg["monitor"] = str(args.early_stop_monitor).strip()
            if es_cfg["monitor"] == "val_loss":
                es_cfg["monitor"] = "val_total_loss"

        if args.early_stop_min_delta is not None:
            es_cfg["min_delta"] = float(args.early_stop_min_delta)
        if args.early_stop_restore_best is not None:
            es_cfg["restore_best_weights"] = bool(int(args.early_stop_restore_best))

    ev_cfg = config.setdefault("evaluation", {})
    if isinstance(ev_cfg, dict):
        if args.eval_n_per_ber is not None:
            ev_cfg["n_per_ber"] = int(args.eval_n_per_ber)
        if args.eval_save_bits_npz:
            ev_cfg["save_bits_npz"] = True

    sw_cfg = config.setdefault("superwindow", {})
    if isinstance(sw_cfg, dict):
        if args.ao_k is not None:
            sw_cfg["ao_k"] = int(args.ao_k)
        if args.ao_stride is not None:
            sw_cfg["ao_stride"] = int(args.ao_stride)

    # If RMSE recon is active, flip legacy monitor=val_total_loss unless CLI monitor override is present
    _rmse_monitor_override_if_legacy_total_loss(config, args)

    # Mirror resolved monitor into BOTH training.monitor and early_stop.monitor
    monitor = _resolve_monitor_metric(config)

    tr_cfg = config.setdefault("training", {})
    if isinstance(tr_cfg, dict):
        tr_cfg["monitor"] = monitor

    es_cfg = config.setdefault("early_stop", {})
    if isinstance(es_cfg, dict):
        es_cfg["monitor"] = monitor


def _normalize_encoder_decoder_types(config: Dict[str, Any]) -> None:
    """
    Prevent silent fallbacks by ensuring the "type" ends up in the canonical spot
    most repo code expects:
      config['encoder']['type']
      config['decoder']['type']
    """
    if not isinstance(config, dict):
        return

    model = config.get("model", {}) or {}

    # ---- encoder ----
    enc_cfg = config.get("encoder", None)
    if not isinstance(enc_cfg, dict):
        enc_cfg = {}
        config["encoder"] = enc_cfg

    candidates = []

    me = model.get("encoder", None)
    if isinstance(me, dict):
        for k in ("type", "encoder_type", "name"):
            v = me.get(k, None)
            if isinstance(v, str) and v.strip():
                candidates.append(v.strip())

    for k in ("encoder_type", "encoder_name"):
        v = config.get(k, None)
        if isinstance(v, str) and v.strip():
            candidates.append(v.strip())

    v = config.get("encoder", None)
    if isinstance(v, str) and v.strip():
        candidates.append(v.strip())

    if "type" not in enc_cfg and candidates:
        enc_cfg["type"] = candidates[0]

    mt = str(config.get("model_type", "")).lower()
    if "gnn" in mt and ("type" not in enc_cfg or not str(enc_cfg.get("type", "")).strip()):
        enc_cfg["type"] = "gnn"

    # ---- decoder ----
    dec_cfg = config.get("decoder", None)
    if not isinstance(dec_cfg, dict):
        dec_cfg = {}
        config["decoder"] = dec_cfg

    dcands = []
    md = model.get("decoder", None)
    if isinstance(md, dict):
        for k in ("type", "decoder_type", "name"):
            v = md.get(k, None)
            if isinstance(v, str) and v.strip():
                dcands.append(v.strip())

    for k in ("decoder_type", "decoder_name"):
        v = config.get(k, None)
        if isinstance(v, str) and v.strip():
            dcands.append(v.strip())

    v = config.get("decoder", None)
    if isinstance(v, str) and v.strip():
        dcands.append(v.strip())

    if "type" not in dec_cfg and dcands:
        dec_cfg["type"] = dcands[0]


def _debug_print_identity(config: Dict[str, Any], out_dir: str) -> None:
    """Print what we think we are building/evaluating."""
    mt = str(config.get("model_type", "unknown"))
    enc = (config.get("encoder", {}) or {}).get("type", "unknown")
    dec = (config.get("decoder", {}) or {}).get("type", "unknown")
    seed = config.get("seed", None)

    print("[RUN] Identity:")
    print(f"      model_type = {mt}")
    print(f"      encoder.type = {enc}")
    print(f"      decoder.type = {dec}")
    print(f"      seed = {seed}")
    print(f"      output_dir = {out_dir}")


def _find_best_weights_path(out_dir: str) -> Optional[str]:
    """
    Best-effort checkpoint discovery.

    Priority:
      1) <out_dir>/ckpt/best.weights.h5
      2) newest *.weights.h5 under <out_dir>/ckpt/
    """
    ckpt_dir = os.path.join(out_dir, "ckpt")
    p1 = os.path.join(ckpt_dir, "best.weights.h5")
    if os.path.exists(p1):
        return p1

    if not os.path.isdir(ckpt_dir):
        return None

    try:
        cands = [
            os.path.join(ckpt_dir, fn)
            for fn in os.listdir(ckpt_dir)
            if fn.endswith(".weights.h5")
        ]
        if not cands:
            return None
        cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return cands[0]
    except Exception:
        return None


def _has_any_rr_knobs(rr_cfg: dict) -> bool:
    if not isinstance(rr_cfg, dict):
        return False
    # knobs that imply RR was intended even if enabled wasn't set
    for k in ("batches_per_turn", "steps_per_epoch", "force_rotate_steps", "shuffle_within_pair", "ber_order"):
        if k in rr_cfg and rr_cfg.get(k) is not None:
            return True
    return False


def _has_any_hm_knobs(hm_cfg: dict) -> bool:
    if not isinstance(hm_cfg, dict):
        return False
    for k in (
        "k_candidates",
        "n_selected",
        "hard_frac",
        "score_loss",
        "huber_delta",
        "warmup_steps",
        "ignore_top_frac",
        "turns_before_reload",
        "turns_per_epoch",
        "ber_order",
    ):
        if k in hm_cfg and hm_cfg.get(k) is not None:
            return True
    return False


def _finalize_round_robin_enablement(config: dict, args) -> bool:
    """
    Make RR harder to accidentally leave "off" when the user clearly intended it.
    Also force balance_ber=False when RR is enabled.
    """
    tr_cfg = config.get("training", {}) or {}
    if not isinstance(tr_cfg, dict):
        return False

    rr_cfg = tr_cfg.get("round_robin", {}) or {}
    if not isinstance(rr_cfg, dict):
        rr_cfg = {}
        tr_cfg["round_robin"] = rr_cfg

    cli_rr = bool(getattr(args, "round_robin", False))
    cli_rr_knob = any(
        getattr(args, nm, None) is not None
        for nm in ("rr_batches_per_turn", "rr_steps_per_epoch", "rr_force_rotate_steps")
    ) or bool(getattr(args, "rr_shuffle_within_pair", False))

    cfg_rr_enabled = bool(rr_cfg.get("enabled", False))
    cfg_rr_knobs = _has_any_rr_knobs(rr_cfg)

    # If any RR knob is set but enabled wasn't explicitly true, auto-enable with warning.
    if (cli_rr_knob or cfg_rr_knobs) and (not cfg_rr_enabled) and (not cli_rr):
        rr_cfg["enabled"] = True
        cfg_rr_enabled = True
        print(
            "[RR][WARN] training.round_robin had RR knobs set but enabled was not true. "
            "Auto-enabling round-robin to match intent."
        )

    # CLI flag always wins
    if cli_rr and not cfg_rr_enabled:
        rr_cfg["enabled"] = True
        cfg_rr_enabled = True

    # If RR enabled, force balance_ber off (RR controls sampling/streaming)
    if cfg_rr_enabled:
        if tr_cfg.get("balance_ber", None) is not False:
            if "balance_ber" in tr_cfg:
                print(
                    "[RR][INFO] Round-robin enabled -> forcing training.balance_ber=False "
                    "(RR streams across files; avoid FileDiscovery.get_train_data bundles)."
                )
            tr_cfg["balance_ber"] = False

    config["training"] = tr_cfg
    return bool(cfg_rr_enabled)


def _finalize_hard_mining_enablement(config: dict, args) -> bool:
    """
    Make hard-mining harder to accidentally leave "off" when the user clearly intended it.
    Also force balance_ber=False when hard-mining is enabled.
    """
    tr_cfg = config.get("training", {}) or {}
    if not isinstance(tr_cfg, dict):
        return False

    hm_cfg = tr_cfg.get("hard_mining", {}) or {}
    if not isinstance(hm_cfg, dict):
        hm_cfg = {}
        tr_cfg["hard_mining"] = hm_cfg

    cli_hm = bool(getattr(args, "hard_mining", False))
    cli_hm_knob = any(
        getattr(args, nm, None) is not None
        for nm in (
            "hm_k_candidates",
            "hm_n_selected",
            "hm_hard_frac",
            "hm_score_loss",
            "hm_huber_delta",
            "hm_warmup_steps",
            "hm_ignore_top_frac",
            "hm_turns_before_reload",
            "hm_turns_per_epoch",
        )
    )

    cfg_hm_enabled = bool(hm_cfg.get("enabled", False))
    cfg_hm_knobs = _has_any_hm_knobs(hm_cfg)

    if (cli_hm_knob or cfg_hm_knobs) and (not cfg_hm_enabled) and (not cli_hm):
        hm_cfg["enabled"] = True
        cfg_hm_enabled = True
        print(
            "[HM][WARN] training.hard_mining had HM knobs set but enabled was not true. "
            "Auto-enabling hard-mining to match intent."
        )

    if cli_hm and not cfg_hm_enabled:
        hm_cfg["enabled"] = True
        cfg_hm_enabled = True

    if cfg_hm_enabled:
        if tr_cfg.get("balance_ber", None) is not False:
            if "balance_ber" in tr_cfg:
                print(
                    "[HM][INFO] Hard-mining enabled -> forcing training.balance_ber=False "
                    "(HM streams across files/BERs; avoid FileDiscovery.get_train_data bundles)."
                )
            tr_cfg["balance_ber"] = False

    config["training"] = tr_cfg
    return bool(cfg_hm_enabled)


def _print_training_mode_summary(config: dict) -> None:
    tr_cfg = config.get("training", {}) or {}
    rr_cfg = (tr_cfg.get("round_robin", {}) or {}) if isinstance(tr_cfg, dict) else {}
    hm_cfg = (tr_cfg.get("hard_mining", {}) or {}) if isinstance(tr_cfg, dict) else {}
    cur_cfg = config.get("train_curriculum", {}) or {}

    use_curriculum = bool(cur_cfg.get("enabled", False)) and bool(cur_cfg.get("per_epoch", False))
    use_hm = bool(hm_cfg.get("enabled", False))
    use_rr = bool(rr_cfg.get("enabled", False))

    mode = "standard"
    if use_curriculum:
        mode = "curriculum"
    elif use_hm:
        mode = "hard_mining"
    elif use_rr:
        mode = "round_robin"

    print("[TRAINING_MODE]")
    print(f"  mode={mode}")
    if use_hm:
        print(f"  hm.k_candidates={hm_cfg.get('k_candidates', None)}")
        print(f"  hm.n_selected={hm_cfg.get('n_selected', None)}")
        print(f"  hm.hard_frac={hm_cfg.get('hard_frac', None)}")
        print(f"  hm.score_loss={hm_cfg.get('score_loss', None)}")
        print(f"  hm.huber_delta={hm_cfg.get('huber_delta', None)}")
        print(f"  hm.warmup_steps={hm_cfg.get('warmup_steps', None)}")
        print(f"  hm.ignore_top_frac={hm_cfg.get('ignore_top_frac', None)}")
        print(f"  hm.turns_before_reload={hm_cfg.get('turns_before_reload', None)}")
        print(f"  hm.turns_per_epoch={hm_cfg.get('turns_per_epoch', None)}")
    if use_rr:
        print(f"  rr.batches_per_turn={rr_cfg.get('batches_per_turn', None)}")
        print(f"  rr.steps_per_epoch={rr_cfg.get('steps_per_epoch', None)}")
        print(f"  rr.force_rotate_steps={rr_cfg.get('force_rotate_steps', None)}")
        print(f"  rr.shuffle_within_pair={rr_cfg.get('shuffle_within_pair', None)}")
    print(f"  training.epochs={tr_cfg.get('epochs', None) if isinstance(tr_cfg, dict) else None}")
    print(f"  training.batch_size={tr_cfg.get('batch_size', None) if isinstance(tr_cfg, dict) else None}")
    print(f"  training.max_train_windows={tr_cfg.get('max_train_windows', None) if isinstance(tr_cfg, dict) else None}")
    print(f"  training.balance_ber={tr_cfg.get('balance_ber', None) if isinstance(tr_cfg, dict) else None}")


def _extract_reconstruction_from_model_output(out, expect_last_dim: int = 32):
    """
    Robustly extract the reconstruction/probabilities tensor from arbitrary VAE outputs.

    Supports:
      - Tensor: return directly
      - (tuple/list): try common positions, then scan for a tensor with last-dim=expect_last_dim
      - dict: try common keys, then scan values for tensor with last-dim=expect_last_dim
    """
    import tensorflow as tf

    def _is_tensor(x):
        return tf.is_tensor(x)

    def _shape_last_dim(x):
        try:
            s = x.shape
            if s is None or len(s) == 0:
                return None
            return s[-1]
        except Exception:
            return None

    # Tensor direct
    if _is_tensor(out):
        return out

    # Dict outputs
    if isinstance(out, dict):
        # common key names across custom VAEs / Keras models
        key_priority = [
            "reconstruction", "recon", "x_recon", "x_hat", "xhat",
            "y_pred", "pred", "decoded", "decoder_output", "output",
            "probs", "p", "p_bits", "bit_probs",
        ]
        for k in key_priority:
            if k in out and _is_tensor(out[k]):
                return out[k]

        # scan values for plausible tensor
        candidates = []
        for k, v in out.items():
            if _is_tensor(v):
                ld = _shape_last_dim(v)
                score = 2 if ld == expect_last_dim else 1
                candidates.append((score, ld, k, v))
        if candidates:
            candidates.sort(key=lambda t: (t[0], t[1] == expect_last_dim), reverse=True)
            return candidates[0][3]

    # Tuple/list outputs
    if isinstance(out, (tuple, list)):
        # common patterns: (recon, z_mean, z_log_var) or (recon, kl) etc.
        for idx in [0, 1]:
            if idx < len(out) and _is_tensor(out[idx]):
                return out[idx]

        candidates = []
        for i, v in enumerate(out):
            if _is_tensor(v):
                ld = _shape_last_dim(v)
                score = 2 if ld == expect_last_dim else 1
                candidates.append((score, ld, i, v))
        if candidates:
            candidates.sort(key=lambda t: (t[0], t[1] == expect_last_dim), reverse=True)
            return candidates[0][3]

    dbg = {"type": type(out).__name__}
    if isinstance(out, dict):
        dbg["keys"] = list(out.keys())
        dbg["tensor_keys"] = [k for k, v in out.items() if hasattr(v, "shape")]
    elif isinstance(out, (tuple, list)):
        dbg["len"] = len(out)
        dbg["elem_types"] = [type(x).__name__ for x in out]
        dbg["elem_shapes"] = [getattr(x, "shape", None) for x in out]
    raise RuntimeError(f"Could not extract reconstruction from model outputs: {dbg}")


def _export_eval_bits_npz(vae, file_discovery, config: dict, out_dir: str) -> None:
    """
    Export an example evaluation pair (noisy/clean) and model predictions as bit arrays.

    Writes: <out_dir>/eval_bits.npz with:
      - noisy_bits : (T,32) uint8
      - clean_bits : (T,32) uint8
      - pred_bits  : (T,32) uint8
      - pred_probs : (T,32) float32   (NaNs filled)
      - meta_*     : strings/ints for debugging
    """
    import os
    import re
    import csv
    import glob
    import gzip
    import numpy as np
    import tensorflow as tf

    print("[EVAL_BITS] Exporting bit-level predictions to NPZ...")

    # -------------------- helpers --------------------
    def _get_paths_from_config() -> tuple[str, str]:
        noise_dir = ""
        clean_dir = ""
        if isinstance(config, dict):
            paths = config.get("paths", {}) or {}
            if isinstance(paths, dict):
                noise_dir = str(paths.get("noise_dir", "") or "")
                clean_dir = str(paths.get("clean_dir", "") or "")
            # fallbacks (some code mirrors at top-level)
            noise_dir = noise_dir or str(config.get("noise_dir", "") or "")
            clean_dir = clean_dir or str(config.get("clean_dir", "") or "")

        # file_discovery fallbacks
        noise_dir = noise_dir or getattr(file_discovery, "noise_dir", "") or ""
        clean_dir = clean_dir or getattr(file_discovery, "clean_dir", "") or ""

        def _abs(p: str) -> str:
            if not p:
                return p
            return p if os.path.isabs(p) else os.path.abspath(os.path.join(REPO_ROOT, p))

        return _abs(noise_dir), _abs(clean_dir)

    def _read_eval_csv_rows(csv_path: str) -> list[dict]:
        rows = []
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
                r = csv.DictReader(f)
                for row in r:
                    rows.append(dict(row))
        except Exception:
            return []
        return rows

    def _first_present(row: dict, keys: list[str]) -> str:
        for k in keys:
            v = row.get(k, "")
            if isinstance(v, str) and v.strip():
                return v.strip()
        return ""

    def _resolve_existing_path(p: str, *, noise_dir: str, clean_dir: str) -> str:
        """
        Resolve p if it's absolute, relative, or basename.
        Try: as-is, join noise_dir, join clean_dir, join REPO_ROOT, recursive search.
        """
        if not p:
            return ""

        if os.path.isabs(p) and os.path.exists(p):
            return p

        candidates = [
            p,
            os.path.join(noise_dir, p) if noise_dir else "",
            os.path.join(clean_dir, p) if clean_dir else "",
            os.path.join(out_dir, p),
            os.path.join(REPO_ROOT, p),
        ]
        for c in candidates:
            if c and os.path.exists(c):
                return os.path.abspath(c)

        base = os.path.basename(p)
        if base:
            for root in (noise_dir, clean_dir):
                if root and os.path.isdir(root):
                    hit = glob.glob(os.path.join(root, "**", base), recursive=True)
                    if hit:
                        return os.path.abspath(hit[0])

        return ""

    def _find_matching_clean(noisy_npz_path: str, clean_dir: str) -> str:
        """
        Infer clean file by stem-matching in clean_dir.

        Handles noisy names like:
        ..._<time>_<noiseType>_BER20.npz
        where clean names are typically:
        ..._<time>.csv_clean.gz (no noiseType, no BER)
        """
        import os, re, glob

        if not clean_dir or not os.path.isdir(clean_dir):
            return ""

        noisy_base = os.path.splitext(os.path.basename(noisy_npz_path))[0]

        stem1 = re.sub(r"_BER\d+$", "", noisy_base)
        stem2 = re.sub(r"_(burst|mixed|uniform)$", "", stem1)

        stems = []
        for s in (stem1, stem2):
            if s and s not in stems:
                stems.append(s)

        exts = [".csv_clean.gz", ".csv.gz", ".csv", ".npz"]

        for s in stems:
            for ext in exts:
                p = os.path.join(clean_dir, f"{s}{ext}")
                if os.path.exists(p):
                    return os.path.abspath(p)

        for s in stems:
            for ext in exts:
                pat = os.path.join(clean_dir, "**", f"{s}*{ext}")
                hits = glob.glob(pat, recursive=True)
                if hits:
                    hits.sort()
                    return os.path.abspath(hits[0])

        return ""

    def _unpack_u32_to_Tx32(u32: np.ndarray) -> np.ndarray:
        u = np.asarray(u32, dtype=np.uint32).reshape(-1)
        shifts = np.arange(32, dtype=np.uint32)[None, :]
        bits = ((u[:, None] >> shifts) & np.uint32(1)).astype(np.uint8)
        return bits  # (T,32) bit0..bit31

    def _as_Tx32_bits(arr: np.ndarray) -> np.ndarray | None:
        """
        Accept representations and return (T,32):
          - (T,32) or (32,T)
          - (N,T,32) or (N,32,T) -> first sample
          - (T,) uint32 -> unpack
          - (T,) float32/float64 -> view as uint32 then unpack
        """
        if not isinstance(arr, np.ndarray):
            return None

        if arr.ndim == 3:
            if arr.shape[-1] == 32:
                return _as_Tx32_bits(arr[0])
            if arr.shape[1] == 32:
                return _as_Tx32_bits(arr[0].T)
            return None

        if arr.ndim == 2:
            if arr.shape[1] == 32:
                return arr.astype(np.uint8, copy=False) if arr.dtype != np.uint8 else arr
            if arr.shape[0] == 32:
                return arr.T.astype(np.uint8, copy=False) if arr.dtype != np.uint8 else arr.T
            return None

        if arr.ndim == 1:
            if arr.dtype in (np.uint32, np.int32):
                return _unpack_u32_to_Tx32(arr.astype(np.uint32, copy=False))
            if arr.dtype == np.float32:
                return _unpack_u32_to_Tx32(arr.view(np.uint32))
            if arr.dtype == np.float64:
                return _unpack_u32_to_Tx32(arr.astype(np.float32).view(np.uint32))
            return None

        return None

    def _load_bits_from_npz(npz_path: str) -> np.ndarray | None:
        data = np.load(npz_path, allow_pickle=False)
        keys_priority = [
            "noisy_bits", "clean_bits", "pred_bits",
            "bits", "x_bits", "y_bits",
            "u32", "x_u32", "y_u32",
            "noisy", "clean", "x", "y",
            "traj", "trajectory",
        ]
        for k in keys_priority:
            if k in data:
                tx32 = _as_Tx32_bits(data[k])
                if tx32 is not None:
                    return tx32
        for k in data.files:
            tx32 = _as_Tx32_bits(data[k])
            if tx32 is not None:
                return tx32
        return None

    def _load_bits_from_csv(csv_path: str) -> np.ndarray | None:
        """
        Load a 1-col float trajectory from csv(/gz), convert to float32->u32->bits.
        We take the first numeric column.
        """
        def _read_text(p: str) -> str:
            if p.endswith(".gz"):
                with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
                    return f.read()
            with open(p, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

        try:
            txt = _read_text(csv_path)
        except Exception:
            return None

        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        if not lines:
            return None

        has_header = any(c.isalpha() for c in lines[0])
        start = 1 if has_header else 0

        vals = []
        for ln in lines[start:]:
            parts = [p.strip() for p in ln.split(",")]
            picked = None
            for p in parts:
                try:
                    picked = float(p)
                    break
                except Exception:
                    continue
            if picked is None:
                continue
            vals.append(picked)

        if not vals:
            return None

        f32 = np.asarray(vals, dtype=np.float32)
        u32 = f32.view(np.uint32)
        return _unpack_u32_to_Tx32(u32)

    def _infer_window_and_stride() -> tuple[int, int]:
        W = None
        try:
            ish = getattr(vae, "input_shape", None)
            if isinstance(ish, (list, tuple)) and len(ish) >= 3:
                W = ish[1]
        except Exception:
            W = None
        if not isinstance(W, int) or W <= 0:
            W = 33  # your printed build says [33,32]

        stride = 1
        if isinstance(config, dict):
            for path in (("data", "stride"), ("training", "stride"), ("superwindow", "stride")):
                cur = config
                ok = True
                for k in path:
                    if not isinstance(cur, dict) or k not in cur:
                        ok = False
                        break
                    cur = cur[k]
                if ok:
                    try:
                        stride = int(cur)
                        break
                    except Exception:
                        pass
        stride = max(1, int(stride))
        return int(W), int(stride)

    def _call_model_and_get_probs(x_in: tf.Tensor) -> tf.Tensor:
        """
        Call VAE with named-input fallback and extract reconstruction/probs robustly.
        """
        try:
            out = vae({"x_in": x_in}, training=False)
        except Exception:
            out = vae(x_in, training=False)

        recon = _extract_reconstruction_from_model_output(out, expect_last_dim=32)
        return recon

    def _predict_full_traj_probs(noisy_bits_Tx32: np.ndarray) -> np.ndarray:
        """
        Sliding-window inference; stitch center predictions back to (T,32).
        Supports recon shapes:
          - (B,W,32): use center index
          - (B,32): treat as already "center"
        """
        W, stride = _infer_window_and_stride()
        T = int(noisy_bits_Tx32.shape[0])
        C = int(W // 2)

        x = noisy_bits_Tx32.astype(np.float32, copy=False)

        # Small case: pad to W and run once
        if T < W:
            pad = W - T
            xpad = np.pad(x, ((0, pad), (0, 0)), mode="edge")
            x_in = tf.convert_to_tensor(xpad[None, :, :], dtype=tf.float32)

            recon = _call_model_and_get_probs(x_in)  # could be (1,W,32) or (1,32)
            rb = recon.numpy()

            if rb.ndim == 3:
                # (1,W,32)
                return rb[0, :T, :].astype(np.float32)
            if rb.ndim == 2:
                # (1,32) -> broadcast across time (best-effort)
                return np.repeat(rb[0:1, :], repeats=T, axis=0).astype(np.float32)

            raise RuntimeError(f"Unexpected recon shape in T<W export: {getattr(recon, 'shape', None)}")

        n_win = 1 + (T - W) // stride

        # stride trick view for windows: (n_win, W, 32)
        s0, s1 = x.strides
        win_view = np.lib.stride_tricks.as_strided(
            x,
            shape=(n_win, W, 32),
            strides=(s0 * stride, s0, s1),
            writeable=False,
        )

        pred_probs = np.full((T, 32), np.nan, dtype=np.float32)

        bs = 64
        for i0 in range(0, n_win, bs):
            xb = win_view[i0:i0 + bs]
            x_in = tf.convert_to_tensor(xb, dtype=tf.float32)

            recon = _call_model_and_get_probs(x_in)
            rb = recon.numpy()

            bsz = rb.shape[0]
            idx = (np.arange(i0, i0 + bsz) * stride + C).astype(np.int64)
            valid = (idx >= 0) & (idx < T)
            idx = idx[valid]
            if idx.size == 0:
                continue

            # Align rb to idx count (handle last short batch / filtering)
            if rb.ndim == 3:
                # (B,W,32) -> pick center step (clamp if needed)
                center = min(C, rb.shape[1] - 1)
                rb2 = rb[valid, center, :]  # (n_valid,32)
                pred_probs[idx, :] = rb2[: idx.shape[0], :]
            elif rb.ndim == 2:
                # (B,32) -> already center
                rb2 = rb[valid, :]
                pred_probs[idx, :] = rb2[: idx.shape[0], :]
            else:
                raise RuntimeError(f"Unexpected recon batch shape during export: {rb.shape}")

        # Fill NaNs by copying noisy bits as probabilities {0,1}
        nan_mask = ~np.isfinite(pred_probs)
        if np.any(nan_mask):
            pred_probs[nan_mask] = x[nan_mask]

        return pred_probs.astype(np.float32)

    # -------------------- locate example noisy/clean --------------------
    noise_dir, clean_dir = _get_paths_from_config()

    eval_csv = os.path.join(out_dir, "eval_per_file.csv")
    if not os.path.exists(eval_csv):
        print("[EVAL_BITS][WARN] No eval_per_file.csv found, skipping NPZ export")
        return

    rows = _read_eval_csv_rows(eval_csv)
    if not rows:
        print("[EVAL_BITS][WARN] eval_per_file.csv had no rows, skipping NPZ export")
        return

    noisy_path = ""
    for r in rows:
        noisy_hint = _first_present(r, ["file", "noisy_file", "noisy_path", "noisy", "noisy_fpath", "path"])
        noisy_path = _resolve_existing_path(noisy_hint, noise_dir=noise_dir, clean_dir=clean_dir)
        if noisy_path:
            break

    if not noisy_path:
        print("[EVAL_BITS][WARN] Could not resolve any noisy eval file path from eval_per_file.csv")
        print(f"[EVAL_BITS][DEBUG] First-row keys: {list(rows[0].keys())[:40]}")
        print(f"[EVAL_BITS][DEBUG] noise_dir={noise_dir}")
        return

    # clean path: prefer explicit columns, else infer by stem match
    clean_hint = _first_present(rows[0], ["clean_file", "clean_path", "clean", "target_file", "target_path"])
    clean_path = _resolve_existing_path(clean_hint, noise_dir=noise_dir, clean_dir=clean_dir) if clean_hint else ""
    if not clean_path:
        clean_path = _find_matching_clean(noisy_path, clean_dir)

    if not clean_path:
        print("[EVAL_BITS][WARN] Could not resolve matching clean file for noisy:")
        print(f"  noisy={noisy_path}")
        print(f"[EVAL_BITS][DEBUG] clean_dir={clean_dir}")
        return

    print(f"[EVAL_BITS] Example noisy: {os.path.basename(noisy_path)}")
    print(f"[EVAL_BITS] Example clean: {os.path.basename(clean_path)}")

    # -------------------- load bits --------------------
    noisy_bits = _load_bits_from_npz(noisy_path)
    if noisy_bits is None:
        print("[EVAL_BITS][WARN] Failed to load noisy bits from npz")
        return

    if clean_path.endswith(".npz"):
        clean_bits = _load_bits_from_npz(clean_path)
    else:
        clean_bits = _load_bits_from_csv(clean_path)

    if clean_bits is None:
        print("[EVAL_BITS][WARN] Failed to load clean bits from clean file")
        return

    T = min(int(noisy_bits.shape[0]), int(clean_bits.shape[0]))
    noisy_bits = noisy_bits[:T, :]
    clean_bits = clean_bits[:T, :]

    # -------------------- predict (windowed -> full traj) --------------------
    try:
        pred_probs = _predict_full_traj_probs(noisy_bits)[:T, :]
        pred_bits = (pred_probs > 0.5).astype(np.uint8)
    except Exception as e:
        print(f"[EVAL_BITS][WARN] Sliding-window prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # -------------------- save --------------------
    npz_path = os.path.join(out_dir, "eval_bits.npz")
    W, stride = _infer_window_and_stride()
    np.savez(
        npz_path,
        noisy_bits=noisy_bits.astype(np.uint8),
        clean_bits=clean_bits.astype(np.uint8),
        pred_bits=pred_bits.astype(np.uint8),
        pred_probs=pred_probs.astype(np.float32),
        meta_noisy_file=str(noisy_path),
        meta_clean_file=str(clean_path),
        meta_window=int(W),
        meta_stride=int(stride),
        meta_center=int(W // 2),
    )
    print(f"[EVAL_BITS] Saved: {npz_path}")
    print(f"[EVAL_BITS] Shape: (T={T}, 32)  window={W} stride={stride}")


def main():
    """Main experiment pipeline."""
    # 1) Setup environment (GPU, threads, etc.)
    from experiments.core.environment import setup_environment
    setup_environment()

    # 2) Parse arguments
    args = parse_args()

    # 3) Load and configure
    from experiments.core.config_manager import ConfigManager
    from experiments.core.paths import PathManager
    from experiments.data.file_discovery import FileDiscovery
    from experiments.builders.model_builder import ModelBuilder
    from experiments.trainers.standard_trainer import StandardTrainer
    from experiments.trainers.curriculum_trainer import CurriculumTrainer
    from experiments.exp_evaluation.evaluator import Evaluator

    config_mgr = ConfigManager(args.config)
    config_mgr.apply_overrides(args)
    config = config_mgr.config

    # ------------------------------------------------------------------
    # Recon loss policy: if unspecified, default to RMSE
    # (do this BEFORE CLI injection so monitor policy sees rmse)
    # ------------------------------------------------------------------
    _set_default_recon_rmse_if_unspecified(config)

    # Ensure CLI overrides are written into config dict for downstream modules
    _inject_cli_training_overrides_into_config(config, args)

    # Normalize encoder/decoder type fields to prevent silent fallback
    _normalize_encoder_decoder_types(config)

    # Finalize HM enablement + force balance_ber=False when HM is on
    _finalize_hard_mining_enablement(config, args)

    # Finalize RR enablement + force balance_ber=False when RR is on
    _finalize_round_robin_enablement(config, args)

    # 4) Setup paths and output directory
    path_mgr = PathManager(config, args.run_name)
    out_dir = path_mgr.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # Inject resolved dirs into config BEFORE saving effective config
    _inject_resolved_paths_into_config(config, path_mgr, out_dir)

    # Save effective config (now contains output_dir/paths.output_dir/etc.)
    config_mgr.save_effective_config(out_dir)

    print(f"\n{'=' * 70}")
    print(f"Experiment: {path_mgr.run_name}")
    print(f"Output: {out_dir}")
    print(f"{'=' * 70}\n")

    _debug_print_identity(config, out_dir)
    _print_training_mode_summary(config)

    # ------------------------------------------------------------------
    # Callbacks monitor: resolve ONCE, print it, and persist into config
    # so CallbackFactory sees the same truth.
    # ------------------------------------------------------------------
    _cb_monitor = _resolve_monitor_metric(config)
    print(f"[RUNNER] callbacks monitor metric: {_cb_monitor}")

    # Persist into config for builders/callbacks.py (single source of truth)
    if isinstance(config, dict):
        tr = config.get("training")
        if not isinstance(tr, dict):
            tr = {}
            config["training"] = tr
        tr["monitor"] = _cb_monitor

    # 5) Discover and prepare data
    file_discovery = FileDiscovery(
        noise_dir=path_mgr.noise_dir,
        clean_dir=path_mgr.clean_dir,
        config=config
    )

    # Get initial data for model shape initialization
    init_data = file_discovery.get_init_data()

    # 6) Build model
    model_builder = ModelBuilder(config, init_data)
    vae = model_builder.build()

    # ------------------------------------------------------------------
    # Eval-only mode (skip training, load weights if available)
    # ------------------------------------------------------------------
    if bool(getattr(args, "eval_only", False)):
        print("[INFO] Eval-only mode: skipping training")

        wpath = _find_best_weights_path(out_dir)
        if wpath:
            print(f"[INFO] Loading weights: {wpath}")
            try:
                vae.load_weights(wpath)
            except Exception as e:
                print(f"[WARN] Failed to load weights from {wpath}: {e}")
        else:
            print("[WARN] No checkpoint weights found. "
                  "Evaluation will run with current model weights (likely random).")
            ckpt_dir = os.path.join(out_dir, "ckpt")
            if os.path.isdir(ckpt_dir):
                _print_dir_tree(ckpt_dir, max_files=60)

        evaluator = Evaluator(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir,
            use_single_file=args.eval_use_single_file
        )
        evaluator.evaluate()

        # Export eval bits if requested (config or CLI)
        ev_cfg = config.get("evaluation", {}) or {}
        if bool(args.eval_save_bits_npz) or ev_cfg.get("save_bits_npz") or ev_cfg.get("dump_eval_bits") or ev_cfg.get("write_eval_bits_npz"):
            _export_eval_bits_npz(vae, file_discovery, config, out_dir)

        # Post-eval guardrail: ensure eval CSV exists
        eval_per_ber = os.path.join(out_dir, "eval_per_ber.csv")
        eval_per_file = os.path.join(out_dir, "eval_per_file.csv")
        if not os.path.exists(eval_per_ber):
            print(f"[WARN] Missing expected artifact: {eval_per_ber}")
            _print_dir_tree(out_dir)
        else:
            print(f"[OK] Found eval_per_ber.csv: {eval_per_ber}")

        if not os.path.exists(eval_per_file):
            print(f"[WARN] Missing expected artifact: {eval_per_file}")

        print(f"\n{'=' * 70}")
        print(f"[DONE] Eval-only complete!")
        print(f"Results saved to: {out_dir}")
        print(f"{'=' * 70}\n")
        return

    # 7) Train
    curriculum_config = config.get("train_curriculum", {}) or {}
    use_curriculum = (
        bool(curriculum_config.get("enabled", False)) and
        bool(curriculum_config.get("per_epoch", False))
    )

    tr_cfg = (config.get("training", {}) or {})
    rr_cfg = (tr_cfg.get("round_robin", {}) or {}) if isinstance(tr_cfg, dict) else {}
    hm_cfg = (tr_cfg.get("hard_mining", {}) or {}) if isinstance(tr_cfg, dict) else {}

    use_round_robin = bool(rr_cfg.get("enabled", False))
    use_hard_mining = bool(hm_cfg.get("enabled", False))

    if use_hard_mining and use_round_robin:
        print("[WARN] Both hard_mining and round_robin are enabled. "
              "Using hard_mining trainer and ignoring round_robin trainer selection.")

    # Default balance_ber behavior:
    # - curriculum: usually unbalanced by design (handled inside curriculum trainer)
    # - HM: forced False (handled by _finalize_hard_mining_enablement)
    # - RR: forced False (handled by _finalize_round_robin_enablement)
    # - standard: default True
    tr_cfg = config.setdefault("training", {})
    if isinstance(tr_cfg, dict) and ("balance_ber" not in tr_cfg):
        tr_cfg["balance_ber"] = (not use_curriculum) and (not use_round_robin) and (not use_hard_mining)

    if use_curriculum:
        trainer = CurriculumTrainer(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir
        )
    elif use_hard_mining:
        from experiments.trainers.hard_mining_trainer import HardMiningTrainer
        trainer = HardMiningTrainer(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir
        )
    elif use_round_robin:
        from experiments.trainers.round_robin_trainer import RoundRobinTrainer
        trainer = RoundRobinTrainer(
            vae=vae,
            config=config,
            file_discovery=file_discovery,
            out_dir=out_dir
        )
    else:
        # StandardTrainer uses a *prebuilt* training bundle (may select few files if train_files_per_ber is low).
        train_data = file_discovery.get_train_data(
            balance_by_ber=bool((config.get("training", {}) or {}).get("balance_ber", True))
        )
        trainer = StandardTrainer(
            vae=vae,
            config=config,
            train_data=train_data,
            out_dir=out_dir
        )

    trainer.train()

    # Guardrail: show what trainer believes best_weights_path is
    if getattr(trainer, "best_weights_path", None):
        print(f"[INFO] trainer.best_weights_path={trainer.best_weights_path}")

    # Reload best weights if available
    if getattr(trainer, "best_weights_path", None) and os.path.exists(trainer.best_weights_path):
        print(f"\n[INFO] Reloading best weights from {trainer.best_weights_path}")
        try:
            vae.load_weights(trainer.best_weights_path)
        except Exception as e:
            print(f"[WARN] Failed to load best weights: {e}")
    else:
        wpath = _find_best_weights_path(out_dir)
        if wpath:
            print(f"\n[INFO] Reloading discovered weights from {wpath}")
            try:
                vae.load_weights(wpath)
            except Exception as e:
                print(f"[WARN] Failed to load discovered weights: {e}")

    # 8) Evaluate
    evaluator = Evaluator(
        vae=vae,
        config=config,
        file_discovery=file_discovery,
        out_dir=out_dir,
        use_single_file=args.eval_use_single_file
    )
    evaluator.evaluate()

    # Export eval bits if requested (config or CLI)
    ev_cfg = config.get("evaluation", {}) or {}
    if bool(args.eval_save_bits_npz) or ev_cfg.get("save_bits_npz") or ev_cfg.get("dump_eval_bits") or ev_cfg.get("write_eval_bits_npz"):
        _export_eval_bits_npz(vae, file_discovery, config, out_dir)

    # Post-eval guardrail: ensure eval CSV exists
    eval_per_ber = os.path.join(out_dir, "eval_per_ber.csv")
    eval_per_file = os.path.join(out_dir, "eval_per_file.csv")
    if not os.path.exists(eval_per_ber):
        print(f"[WARN] Missing expected artifact: {eval_per_ber}")
        _print_dir_tree(out_dir)
    else:
        print(f"[OK] Found eval_per_ber.csv: {eval_per_ber}")

    if not os.path.exists(eval_per_file):
        print(f"[WARN] Missing expected artifact: {eval_per_file}")

    ckpt_dir = os.path.join(out_dir, "ckpt")
    if not os.path.isdir(ckpt_dir):
        print(f"[WARN] Missing ckpt dir: {ckpt_dir} (callbacks may be disabled or not writing)")

    print(f"\n{'=' * 70}")
    print(f"[DONE] Experiment complete!")
    print(f"Results saved to: {out_dir}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
