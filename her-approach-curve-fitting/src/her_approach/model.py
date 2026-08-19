from __future__ import annotations

import torch
import torch.nn as nn


class TipCurrentNet(nn.Module):
    """Surrogate for i_T(dis_z, kto, ktr, kso, ksr, f, Ra).

    Architecture matches ``actraining_kto_le15.ipynb`` (v4, Tanh shared trunk).
    """

    def __init__(self, input_dim: int = 7, hidden: int = 32):
        super().__init__()
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.task1_head = nn.Sequential(
            nn.Linear(hidden, 16),
            nn.Tanh(),
            nn.Linear(16, 8),
            nn.Sigmoid(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.task1_head(self.shared_layers(x))
