"""
Multi-Layer Perceptron model for cipher learnability.
Main model: deeper network with batch norm and dropout.
"""

import torch
import torch.nn as nn


class MLPModel(nn.Module):
    """
    3-hidden-layer MLP with BatchNorm and Dropout.
    Input:  (N, input_bits)
    Output: (N, output_bits) — raw logits
    """

    def __init__(
        self,
        input_bits: int,
        output_bits: int,
        hidden_dims: list = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]

        layers = []
        prev = input_bits
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, output_bits))
        self.net = nn.Sequential(*layers)
        self.name = "MLP"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
