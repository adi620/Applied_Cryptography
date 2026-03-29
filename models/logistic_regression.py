"""
Logistic Regression baseline model for cipher learnability.
Treats each output bit as an independent binary classification problem.
"""

import torch
import torch.nn as nn


class LogisticRegressionModel(nn.Module):
    """
    Independent logistic regression per output bit.
    Input:  (N, input_bits)
    Output: (N, output_bits)  — raw logits
    """

    def __init__(self, input_bits: int, output_bits: int):
        super().__init__()
        self.linear = nn.Linear(input_bits, output_bits)
        self.name = "LogisticRegression"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)
