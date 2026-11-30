"""Shared CNN architecture for Fashion-MNIST (SPEC D4, SPEC 8.1, ROADMAP T1.3).

Single source of truth imported by both training (Member 1) and
latency benchmarking (Member 3).
"""

import torch
import torch.nn as nn


class CNN(nn.Module):
    """Lightweight CNN matching SPEC Decision D4.

    Architecture:
        Conv(1->32, 3x3, pad 1) -> ReLU -> MaxPool(2)
        -> Conv(32->64, 3x3, pad 1) -> ReLU -> MaxPool(2)
        -> Flatten -> Linear(64*7*7 -> 128) -> ReLU -> Linear(128 -> 10)
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
