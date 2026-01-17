"""
Loss configuration management.
"""
import training.losses as losses_mod


class LossConfigurator:
    """Manages loss configuration."""
    
    @staticmethod
    def configure(config: dict):
        """Configure losses based on config."""
        loss_cfg = config.get("loss", {})
        if not isinstance(loss_cfg, dict):
            loss_cfg = {}
            config["loss"] = loss_cfg
        
        # Mirror to top level for compatibility
        LossConfigurator._mirror_to_top_level(config, loss_cfg)
        
        # Reset warmup
        LossConfigurator._reset_warmup()
        
        # Call configure_loss if available
        configure_fn = getattr(losses_mod, "configure_loss", None)
        if callable(configure_fn):
            try:
                configure_fn(loss_cfg)
            except Exception as e:
                print(f"[WARN] Loss configuration failed: {e}")
        
        # Verify
        LossConfigurator._verify_config(config)
    
    @staticmethod
    def _mirror_to_top_level(config: dict, loss_cfg: dict):
        """Mirror loss keys to top level for legacy compatibility."""
        keys = [
            "recon_type", "soft_value_lambda", "huber_delta",
            "soft_value_normalize", "soft_value_scale",
            "ieee_weight_sign", "ieee_weight_exp", "ieee_weight_mant",
            "brier_lambda", "entropy_lambda", "validfloat_lambda"
        ]
        for k in keys:
            if k in loss_cfg:
                config[k] = loss_cfg[k]
    
    @staticmethod
    def _reset_warmup():
        """Reset soft-value warmup counter."""
        reset_fn = getattr(losses_mod, "reset_soft_value_warmup", None)
        if callable(reset_fn):
            try:
                reset_fn()
                return
            except:
                pass
        
        # Try direct variable access
        for name in ["_SV_STEP", "SV_STEP", "_soft_value_step"]:
            if hasattr(losses_mod, name):
                try:
                    v = getattr(losses_mod, name)
                    if hasattr(v, "assign"):
                        v.assign(0)
                except:
                    pass
    
    @staticmethod
    def _verify_config(config: dict):
        """Verify loss configuration was applied."""
        loss_cfg = config.get("loss", {})
        requested = str(loss_cfg.get("recon_type", "")).lower()
        
        if hasattr(losses_mod, "_LOSS_CFG") and isinstance(losses_mod._LOSS_CFG, dict):
            live = str(losses_mod._LOSS_CFG.get("recon_type", "")).lower()
            print(f"[LOSS] Requested: '{requested}', Live: '{live}'")
            
            if requested and live and live != requested:
                print(f"[WARN] Loss mismatch! This may indicate label-only sweep issue.")