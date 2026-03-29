"""Evaluation metrics — works without PyTorch (numpy-only)."""

import numpy as np

try:
    import torch
    def bitwise_accuracy(y_pred_logits, y_true):
        """Bit-level accuracy from raw logits (PyTorch tensors)."""
        y_pred = (torch.sigmoid(y_pred_logits) >= 0.5).float()
        return (y_pred == y_true).float().mean().item()

    def hamming_distance(y_pred_logits, y_true):
        """Mean Hamming distance (PyTorch tensors)."""
        y_pred = (torch.sigmoid(y_pred_logits) >= 0.5).float()
        return (y_pred != y_true).float().sum(dim=1).mean().item()

except ImportError:
    def bitwise_accuracy(y_pred_logits, y_true):
        raise RuntimeError("PyTorch not available — use numpy_bitwise_accuracy")
    def hamming_distance(y_pred_logits, y_true):
        raise RuntimeError("PyTorch not available — use numpy_hamming_distance")


def numpy_bitwise_accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Numpy version: works without PyTorch."""
    return float(np.mean(y_pred == y_true))


def numpy_hamming_distance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Numpy mean Hamming distance per sample."""
    return float(np.mean(np.sum(y_pred != y_true, axis=1)))


def is_learning(bit_acc: float, n_bits: int = 64, threshold: float = 0.52) -> bool:
    """Return True if accuracy is meaningfully above random guessing."""
    return bit_acc > threshold
