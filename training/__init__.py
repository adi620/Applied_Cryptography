# Lazy imports to support both PyTorch and sklearn-only environments
try:
    import torch
    from .trainer import Trainer, EarlyStopping
    from .experiment import run_single, run_auto, run_full_experiment
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .sklearn_experiment import run_sklearn_single, run_sklearn_auto, run_sklearn_full
