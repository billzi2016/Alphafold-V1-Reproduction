"""AlphaFold v1 模型组装。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from af1_repro.models.heads import BackgroundDistogramHead, DistogramHead, TorsionHead
from af1_repro.models.trunk import AF1Trunk


@dataclass(slots=True)
class AF1ModelConfig:
    input_dim: int
    seq_dim: int = 128
    pair_dim: int = 128
    num_pair_blocks: int = 4
    distogram_bins: int = 64
    torsion_bins: int = 36


class AF1Model(nn.Module):
    """最小可训练 AF1 模型。

    当前版本先把真实训练闭环打通，后续可逐层替换成更接近论文结构的模块。
    这种推进方式的重点是：每一层替换都建立在已有训练与测试闭环之上。
    """

    def __init__(self, config: AF1ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = AF1Trunk(
            input_dim=config.input_dim,
            seq_dim=config.seq_dim,
            pair_dim=config.pair_dim,
            num_pair_blocks=config.num_pair_blocks,
        )
        self.distogram_head = DistogramHead(config.pair_dim, config.distogram_bins)
        self.background_head = BackgroundDistogramHead(config.pair_dim, config.distogram_bins)
        self.torsion_head = TorsionHead(config.seq_dim, config.torsion_bins)

    def forward(self, residue_features: torch.Tensor) -> dict[str, torch.Tensor]:
        seq_repr, pair_repr = self.trunk(residue_features)
        return {
            "distogram_logits": self.distogram_head(pair_repr),
            "background_distogram_logits": self.background_head(pair_repr),
            "torsion_logits": self.torsion_head(seq_repr),
            "seq_repr": seq_repr,
            "pair_repr": pair_repr,
        }
