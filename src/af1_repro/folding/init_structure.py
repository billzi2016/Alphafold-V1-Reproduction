"""初始结构构建逻辑。"""

from __future__ import annotations

import torch


def initialize_extended_chain(length: int, spacing: float = 3.8) -> torch.Tensor:
    """生成沿 x 轴展开的初始主链坐标。"""
    coords = torch.zeros((length, 3), dtype=torch.float32)
    coords[:, 0] = torch.arange(length, dtype=torch.float32) * spacing
    return coords
