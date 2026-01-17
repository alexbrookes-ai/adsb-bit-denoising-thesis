"""
Model building and compilation.
"""
import keras
from models.vae_builder import build_vae
from experiments.core.loss_config import LossConfigurator
from experiments.builders.adjacency import AdjacencyBuilder
from experiments.data.superwindow import SuperwindowPacker


class ModelBuilder:
    """Builds and compiles VAE models."""
    
    def __init__(self, config: dict, init_data: dict):
        self.config = config
        self.init_data = init_data
        self.variant = self._get_variant()
        
        # Process data transformations
        self.superwindow = SuperwindowPacker(config)
        self.adjacency = AdjacencyBuilder(config)
    
    def _get_variant(self) -> str:
        """Get model variant name."""
        return str(self.config.get("model_type", "vae"))
    
    def build(self):
        """Build and compile the model."""
        # 1. Apply superwindow packing
        X, Y = self.init_data["X"], self.init_data["Y"]
        (X_sw, Y_sw), (time_steps, feats) = self.superwindow.pack(X, Y, self.variant)
        
        # 2. Build adjacency if needed
        A = self.adjacency.build(X_sw, self.variant)
        
        # 3. Update config with input shape
        self.config["input_shape"] = [time_steps, feats]
        self.config.setdefault("encoder", {})["input_length"] = time_steps
        self.config["encoder"]["input_channels"] = feats
        
        # 4. Configure loss
        LossConfigurator.configure(self.config)
        
        # 5. Build VAE
        vae = build_vae(self.config)
        
        # 6. Inject loss config into model
        self._inject_loss_config(vae)
        
        # 7. Compile
        optimizer = self._make_optimizer()
        vae.compile(optimizer=optimizer)
        
        # 8. Warmup forward pass
        self._warmup_forward_pass(vae, X_sw, A)
        
        print(f"[MODEL] Built {self.variant} with input_shape={self.config['input_shape']}")
        return vae
    
    def _make_optimizer(self):
        """Create optimizer from config."""
        opt_cfg = self.config.get("optimizer", {}) or {}
        lr = float(opt_cfg.get("learning_rate", 1e-3))
        clipnorm = float(opt_cfg.get("clipnorm", 1.0))
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    
    def _inject_loss_config(self, vae):
        """Inject loss config into model."""
        loss_cfg = self.config.get("loss", {})
        if not loss_cfg:
            return
        
        # Try various injection methods
        for method_name in ["set_loss_config", "set_loss_cfg", "configure_loss"]:
            method = getattr(vae, method_name, None)
            if callable(method):
                try:
                    method(loss_cfg)
                    print(f"[MODEL] Loss injected via {method_name}()")
                    return
                except Exception as e:
                    print(f"[WARN] {method_name}() failed: {e}")
        
        # Try config attribute injection
        for attr in ["cfg", "config", "_config", "hparams"]:
            if hasattr(vae, attr):
                try:
                    obj = getattr(vae, attr)
                    if isinstance(obj, dict):
                        obj.setdefault("loss", {}).update(loss_cfg)
                        setattr(vae, attr, obj)
                        print(f"[MODEL] Loss injected into vae.{attr}")
                        return
                except Exception as e:
                    print(f"[WARN] Injection into {attr} failed: {e}")
    
    def _warmup_forward_pass(self, vae, X_sw, A):
        """Warmup forward pass to build weights."""
        print("[MODEL] Warmup forward pass...")
        try:
            dummy_x = X_sw[:2]
            if A is not None:
                vae((dummy_x, A[:2]))
            else:
                vae(dummy_x)
            print("[MODEL] Warmup successful")
        except Exception as e:
            print(f"[WARN] Warmup failed: {e}")