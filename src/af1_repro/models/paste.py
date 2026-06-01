"""Crop paste 逻辑。"""

from __future__ import annotations

import torch


def paste_pair_crops(
    crops: list[torch.Tensor],
    starts: list[int],
    full_length: int,
) -> torch.Tensor:
    """把多个局部 pair crop 还原到完整矩阵。

    每个 crop 的形状为 `[crop_len, crop_len, C]`。多个 crop 可能覆盖同一区域，
    这里采用逐元素平均的方式融合，后续如果需要更贴近论文中的加权策略，
    只需要替换这一层的融合规则即可。
    """

    if len(crops) != len(starts):
        raise ValueError("crops 与 starts 数量必须一致。")
    if not crops:
        raise ValueError("至少需要一个 crop。")

    channels = crops[0].shape[-1]
    device = crops[0].device
    merged = torch.zeros((full_length, full_length, channels), device=device)
    counts = torch.zeros((full_length, full_length, 1), device=device)

    for crop, start in zip(crops, starts, strict=True):
        crop_len = crop.shape[0]
        end = start + crop_len
        merged[start:end, start:end] += crop
        counts[start:end, start:end] += 1

    counts = counts.clamp_min(1.0)
    return merged / counts
