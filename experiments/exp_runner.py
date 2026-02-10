#!/usr/bin/env python3
"""
experiments/exp_runner.py
----------------------------------------------------------------------
Main experiment runner - orchestrates training and evaluation.

Refactored from exp1_run.py (2026-01-11) into modular components.

DROP-IN (updated 2026-02-02; + hard-mining trainer support; + RMSE recon default + RMSE-aware monitor override)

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
    ap.add_argument("--hm_score_loss", type=str, default=None, help="Override training.hard_mining.score_loss ('mse'|'huber')")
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

    # Backward compat: repo doesn’t emit val_loss; use val_total_loss.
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

    # Reload best weights if available (contamination guardrail is preserved by out_dir scoping)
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
