"""
Training loop with early stopping, evaluation, and result logging.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from typing import Tuple, Dict, List, Optional

from utils.metrics import bitwise_accuracy, hamming_distance
from utils.config import DEVICE, BATCH_SIZE, MAX_EPOCHS, LR, WEIGHT_DECAY, EARLY_STOP_PATIENCE


class EarlyStopping:
    """Stop training if validation loss doesn't improve for `patience` epochs."""

    def __init__(self, patience: int = 3, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class Trainer:
    """
    Manages model training, evaluation, and result collection.

    Args:
        model: PyTorch nn.Module
        lr: learning rate
        batch_size: mini-batch size
        max_epochs: max training epochs
        patience: early stopping patience
        device: torch device
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = LR,
        batch_size: int = BATCH_SIZE,
        max_epochs: int = MAX_EPOCHS,
        patience: int = EARLY_STOP_PATIENCE,
        device: torch.device = DEVICE,
    ):
        self.model      = model.to(device)
        self.device     = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience   = patience
        self.criterion  = nn.BCEWithLogitsLoss()
        self.optimizer  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    def _make_loaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> Tuple[DataLoader, DataLoader]:
        def to_tensor(a): return torch.tensor(a, dtype=torch.float32)
        train_ds = TensorDataset(to_tensor(X_train), to_tensor(y_train))
        val_ds   = TensorDataset(to_tensor(X_val),   to_tensor(y_val))
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
        val_dl   = DataLoader(val_ds,   batch_size=self.batch_size, shuffle=False, num_workers=0, pin_memory=False)
        return train_dl, val_dl

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        verbose: bool = True,
    ) -> Dict:
        """
        Train the model and return result dict with loss curves and metrics.
        """
        train_dl, val_dl = self._make_loaders(X_train, y_train, X_val, y_val)
        early_stop = EarlyStopping(self.patience)

        train_losses: List[float] = []
        val_losses:   List[float] = []
        best_val_acc  = 0.0
        t0 = time.time()

        for epoch in range(1, self.max_epochs + 1):
            # ── Train ──────────────────────────────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            for Xb, yb in train_dl:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(Xb)
                loss   = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item() * len(Xb)
            avg_train_loss = epoch_loss / len(train_dl.dataset)
            train_losses.append(avg_train_loss)

            # ── Validate ───────────────────────────────────────────────────────
            self.model.eval()
            val_loss = 0.0
            all_logits, all_labels = [], []
            with torch.no_grad():
                for Xb, yb in val_dl:
                    Xb, yb = Xb.to(self.device), yb.to(self.device)
                    logits  = self.model(Xb)
                    val_loss += self.criterion(logits, yb).item() * len(Xb)
                    all_logits.append(logits.cpu())
                    all_labels.append(yb.cpu())
            avg_val_loss = val_loss / len(val_dl.dataset)
            val_losses.append(avg_val_loss)

            all_logits = torch.cat(all_logits)
            all_labels = torch.cat(all_labels)
            val_acc   = bitwise_accuracy(all_logits, all_labels)
            val_hdist = hamming_distance(all_logits, all_labels)

            if val_acc > best_val_acc:
                best_val_acc = val_acc

            if verbose:
                print(f"    Epoch {epoch:2d}/{self.max_epochs} | "
                      f"train_loss={avg_train_loss:.4f} | "
                      f"val_loss={avg_val_loss:.4f} | "
                      f"bit_acc={val_acc:.4f} | "
                      f"hamming={val_hdist:.2f}")

            if early_stop(avg_val_loss):
                if verbose:
                    print(f"    Early stopping at epoch {epoch}")
                break

        elapsed = time.time() - t0
        return {
            "train_losses":  train_losses,
            "val_losses":    val_losses,
            "best_val_acc":  best_val_acc,
            "final_val_acc": val_acc,
            "final_hamming": val_hdist,
            "epochs_run":    len(train_losses),
            "elapsed_sec":   elapsed,
        }

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> Dict:
        """Evaluate trained model on test set."""
        X_t = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(y_test, dtype=torch.float32).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)
        acc   = bitwise_accuracy(logits, y_t)
        hdist = hamming_distance(logits, y_t)
        loss  = self.criterion(logits, y_t).item()
        return {"test_acc": acc, "test_hamming": hdist, "test_loss": loss}
