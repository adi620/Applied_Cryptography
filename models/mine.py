"""
Mutual Information Neural Estimator (MINE) structure.
Used to estimate I(plaintext ; ciphertext) as rounds increase.
Measures information leakage rather than direct prediction accuracy.
"""

import torch
import torch.nn as nn


class MINENetwork(nn.Module):
    """
    MINE (Mutual Information Neural Estimator) — Belghazi et al., 2018.
    Estimates the MI lower bound via the Donsker-Varadhan representation.

    Usage: compute T(x, y) for joint samples and marginal samples,
    then MI ≈ E[T(x,y)] - log(E[exp(T(x,y̅))])
    """

    def __init__(self, x_dim: int, y_dim: int, hidden: int = 256):
        super().__init__()
        self.name = "MINE"
        self.net = nn.Sequential(
            nn.Linear(x_dim + y_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute T(x, y) for MINE estimation."""
        xy = torch.cat([x, y], dim=1)
        return self.net(xy)

    def mutual_information(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> float:
        """
        Estimate MI between x and y using MINE.
        Assumes the network has been trained.
        """
        with torch.no_grad():
            # Joint samples
            t_joint = self.forward(x, y)
            # Marginal samples: shuffle y
            idx = torch.randperm(len(y))
            t_marginal = self.forward(x, y[idx])
            mi = t_joint.mean() - torch.log(torch.exp(t_marginal).mean() + 1e-8)
        return mi.item()


class MINEWrapper(nn.Module):
    """
    Wrapper that uses a MINE network to also perform bit prediction.
    Combines MINE MI estimation with an MLP decoder head.
    This allows comparison on the same metrics as other models.
    """

    def __init__(self, input_bits: int, output_bits: int, hidden: int = 256):
        super().__init__()
        self.name = "MINE"
        self.mine = MINENetwork(input_bits, output_bits, hidden)
        # MLP decoder head for bit prediction (to enable fair comparison)
        self.decoder = nn.Sequential(
            nn.Linear(input_bits, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, output_bits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returns bit predictions (for loss computation)."""
        return self.decoder(x)

    def estimate_mi(self, x: torch.Tensor, y: torch.Tensor) -> float:
        return self.mine.mutual_information(x, y)
