"""训练损失定义。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """对可变长样本计算带 mask 的交叉熵。"""
    num_classes = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, num_classes),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    if mask is None:
        return loss.mean()
    masked = loss * mask.to(loss.dtype)
    denom = mask.sum().clamp_min(1)
    return masked.sum() / denom


def compute_af1_losses(
    outputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    lengths: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """计算当前阶段的三类核心监督损失。"""
    batch_size, seq_len, _, _ = outputs["distogram_logits"].shape
    device = outputs["distogram_logits"].device

    pair_mask = None
    torsion_mask = None
    if lengths is not None:
        # 所有样本在 batch 内都会被补齐到同一长度，因此计算 loss 时必须用
        # 原始长度恢复有效区域掩码，避免 padding 位置污染监督信号。
        residue_mask = (
            torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1).to(device)
        )
        pair_mask = residue_mask.unsqueeze(1) & residue_mask.unsqueeze(2)
        torsion_mask = residue_mask

    distogram = masked_cross_entropy(
        outputs["distogram_logits"],
        labels["distogram_bins"],
        pair_mask,
    )
    background = masked_cross_entropy(
        outputs["background_distogram_logits"],
        labels["background_distogram_bins"],
        pair_mask,
    )
    torsion = masked_cross_entropy(
        outputs["torsion_logits"],
        labels["torsion_bins"],
        torsion_mask,
    )
    total = distogram + background + torsion
    return {
        "loss": total,
        "distogram_loss": distogram,
        "background_distogram_loss": background,
        "torsion_loss": torsion,
        "batch_size": torch.tensor(batch_size, device=device),
    }
