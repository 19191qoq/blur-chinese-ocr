"""Character classifier for continuous-blur Chinese text (3796-class Net)."""
import torch
from torch import nn


def stage(inp, out, stride=1):
    return [nn.Conv2d(inp, out, 3, stride, 1, bias=False), nn.BatchNorm2d(out), nn.SiLU()]


class Net(nn.Module):
    """Single-character classifier: input (N, 1, 16, 16) float in [0, 1], output (N, vocab)."""

    def __init__(self, n):
        super().__init__()
        self.cnn = nn.Sequential(
            *stage(1, 32), *stage(32, 48), *stage(48, 64, 2), *stage(64, 80),
            *stage(80, 128, 2), *stage(128, 144), *stage(144, 128),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 16, 512, bias=False),
            nn.BatchNorm1d(512), nn.SiLU(), nn.Linear(512, n),
        )

    def forward(self, x):
        x = x.float()
        x = (x - x.mean((2, 3), keepdim=True)) / (x.var((2, 3), correction=0, keepdim=True) + 0.00006).sqrt()
        return self.head(self.cnn(x))
