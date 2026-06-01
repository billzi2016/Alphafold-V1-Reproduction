"""AlphaFold v1 主干网络。"""

from __future__ import annotations

import torch
from torch import nn


class ResidualPairBlock(nn.Module):
    """作用于 pair representation 的残差块。"""

    def __init__(self, pair_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(pair_dim)
        self.ffn = nn.Sequential(
            nn.Linear(pair_dim, pair_dim * 2),
            nn.GELU(),
            nn.Linear(pair_dim * 2, pair_dim),
        )

    def forward(self, pair_repr: torch.Tensor) -> torch.Tensor:
        return pair_repr + self.ffn(self.norm(pair_repr))


class AF1Trunk(nn.Module):
    """最小可训练的 AlphaFold v1 风格主干。

    这里先采用“单残基表征 + 成对表征”的双流结构，为后续接近论文实现
    保留接口。虽然当前版本还不是完整 AF1 网络，但张量流向、pair map
    组织方式和多头输出接口已经对齐到后续可扩展的形式。
    """

    def __init__(
        self,
        input_dim: int,
        seq_dim: int = 128,
        pair_dim: int = 128,
        num_pair_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, seq_dim)
        self.left_proj = nn.Linear(seq_dim, pair_dim)
        self.right_proj = nn.Linear(seq_dim, pair_dim)
        self.pair_blocks = nn.ModuleList(
            [ResidualPairBlock(pair_dim=pair_dim) for _ in range(num_pair_blocks)]
        )

    def forward(self, residue_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入 `[B, N, C]`，输出单残基与成对表征。"""
        # 先把逐残基特征投影到统一隐藏维度，得到后续 torsion 头会直接使用的
        # residue embedding。
        seq_repr = self.input_proj(residue_features)
        # pair 表征采用左右线性投影后做广播相加，形成 `[B, N, N, pair_dim]`
        # 的成对张量。这是把 1D 表征提升到 2D residue pair 空间的关键步骤。
        left = self.left_proj(seq_repr).unsqueeze(2)
        right = self.right_proj(seq_repr).unsqueeze(1)
        pair_repr = left + right
        # 多个残差块在 pair map 上迭代更新，使距离头和背景距离头看到更丰富
        # 的 residue-residue 关系。
        for block in self.pair_blocks:
            pair_repr = block(pair_repr)
        return seq_repr, pair_repr
