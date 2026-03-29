"""
Scikit-learn based models — work without PyTorch.
Automatically adapt output layer size to output_bits.
"""

import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from typing import Dict


class SklearnLogisticRegression:
    """
    One Logistic Regression classifier per output bit.
    Adapts automatically to any output_bits value.
    """
    name = "LogisticRegression"

    def __init__(self, input_bits: int, output_bits: int):
        self.input_bits  = input_bits
        self.output_bits = output_bits
        self.scaler = StandardScaler()
        self.clfs   = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_s = self.scaler.fit_transform(X)
        self.clfs        = []
        self.const_preds = []  # constant value for degenerate (single-class) bits
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for b in range(self.output_bits):
                col    = y[:, b].astype(int)
                unique = np.unique(col)
                if len(unique) < 2:
                    # All samples share same bit value -- skip classifier
                    self.clfs.append(None)
                    self.const_preds.append(int(unique[0]))
                else:
                    clf = LogisticRegression(max_iter=200, C=1.0, solver="lbfgs")
                    clf.fit(X_s, col)
                    self.clfs.append(clf)
                    self.const_preds.append(None)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s   = self.scaler.transform(X)
        preds = np.zeros((len(X), self.output_bits), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for b, (clf, const) in enumerate(zip(self.clfs, self.const_preds)):
                if clf is None:
                    preds[:, b] = float(const)
                else:
                    preds[:, b] = clf.predict(X_s)
        return preds


class SklearnMLP:
    """
    MLPRegressor (multi-output) for cipher bit prediction.
    Much faster than per-bit MLPClassifier while adapting to any output_bits.
    """
    name = "MLP"

    def __init__(self, input_bits: int, output_bits: int):
        self.input_bits  = input_bits
        self.output_bits = output_bits
        self.scaler = StandardScaler()
        self.model  = MLPRegressor(
            hidden_layer_sizes=(256, 128),
            activation="relu",
            max_iter=8,
            batch_size=256,
            learning_rate_init=1e-3,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=2,
            random_state=42,
            verbose=False,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_s = self.scaler.fit_transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_s, y.astype(float))

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s  = self.scaler.transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = self.model.predict(X_s)
        return (raw > 0.5).astype(np.float32)


class RandomBaseline:
    """
    Uniform random bit predictor -- theoretical accuracy ~0.50.
    Included in all plots and CSVs as a lower-bound sanity check.
    """
    name = "RandomBaseline"

    def __init__(self, input_bits: int, output_bits: int, seed: int = 42):
        self.output_bits = output_bits
        self.rng         = np.random.default_rng(seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        pass   # nothing to train

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.rng.integers(0, 2, size=(len(X), self.output_bits),
                                 dtype=np.int32).astype(np.float32)


def evaluate_sklearn(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """Return bit accuracy and mean Hamming distance."""
    y_pred  = model.predict(X_test)
    y_true  = y_test.astype(np.float32)
    bit_acc = float(np.mean(y_pred == y_true))
    hamming = float(np.mean(np.sum(y_pred != y_true, axis=1)))
    return {"bit_accuracy": bit_acc, "hamming": hamming}
