"""Model registry — lazy imports support torch-free environments."""

try:
    import torch
    from .logistic_regression import LogisticRegressionModel
    from .mlp import MLPModel
    from .cnn import CNNModel
    from .mine import MINEWrapper

    MODEL_REGISTRY = {
        "LogisticRegression": LogisticRegressionModel,
        "MLP":               MLPModel,
        "CNN":               CNNModel,
        "MINE":              MINEWrapper,
    }
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    MODEL_REGISTRY  = {}

# Always available (sklearn)
from .sklearn_models import SklearnLogisticRegression, SklearnMLP

SKLEARN_MODEL_REGISTRY = {
    "LogisticRegression": SklearnLogisticRegression,
    "MLP":               SklearnMLP,
}
