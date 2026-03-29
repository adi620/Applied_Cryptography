"""
1D Convolutional Neural Network for cipher learnability.
Treats the bit-string as a 1D sequence and applies conv layers.
"""

import torch
import torch.nn as nn


class CNNModel(nn.Module):
    """
    1D CNN treating plaintext bits as a sequence.
    Input:  (N, input_bits)
    Output: (N, output_bits) — raw logits
    """

    def __init__(self, input_bits: int, output_bits: int, dropout: float = 0.2):
        super().__init__()
        self.input_bits  = input_bits
        self.output_bits = output_bits
        self.name = "CNN"

        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=8, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=4, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        conv_out = 128 * 16
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_bits),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, input_bits) → reshape to (N, 1, input_bits) for Conv1d
        x = x.unsqueeze(1)
        x = self.conv_layers(x)
        return self.fc(x)
