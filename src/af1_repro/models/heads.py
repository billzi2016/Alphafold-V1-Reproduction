"""Distogram / torsion 输出头。"""

from __future__ import annotations

import torch
from torch import nn


class DistogramHead(nn.Module):
    def __init__(self, pair_dim: int, num_bins: int) -> None:
        super().__init__()
        self.head = nn.Linear(pair_dim, num_bins)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        logits = self.head(pair_repr)
        # 距离分布在 i-j 与 j-i 上应保持对称，因此这里显式做一次对称化。
        return 0.5 * (logits + logits.transpose(1, 2))


class BackgroundDistogramHead(nn.Module):
    def __init__(self, pair_dim: int, num_bins: int) -> None:
        super().__init__()
        self.head = nn.Linear(pair_dim, num_bins)

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        logits = self.head(pair_repr)
        return 0.5 * (logits + logits.transpose(1, 2))


class TorsionHead(nn.Module):
    def __init__(self, seq_dim: int, num_bins: int) -> None:
        super().__init__()
        self.head = nn.Linear(seq_dim, num_bins)

    def forward(self, seq_repr: torch.Tensor) -> torch.Tensor:
        # torsion 是逐残基目标，因此直接从 residue embedding 预测。
        return self.head(seq_repr)
