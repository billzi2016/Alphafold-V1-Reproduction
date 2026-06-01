"""训练与验证循环。"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from af1_repro.training.losses import compute_af1_losses


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """把 batch 中的张量移动到目标设备。"""
    return {
        "features": {key: value.to(device) for key, value in batch["features"].items()},
        "labels": {key: value.to(device) for key, value in batch["labels"].items()},
        "metadata": batch["metadata"],
        "lengths": batch["lengths"].to(device),
    }


def train_step(
    model: nn.Module,
    batch: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """执行一步真实训练。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = move_batch_to_device(batch, device)
    # 当前训练入口统一消费 `residue_features`，后续如果补更多输入通道，
    # 也应从这里集中接入，保证训练循环保持稳定。
    outputs = model(batch["features"]["residue_features"])
    losses = compute_af1_losses(outputs, batch["labels"], batch["lengths"])
    losses["loss"].backward()
    optimizer.step()
    return {key: float(value.detach().cpu()) for key, value in losses.items()}


@torch.no_grad()
def validation_step(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """执行一步验证。"""
    model.eval()
    batch = move_batch_to_device(batch, device)
    outputs = model(batch["features"]["residue_features"])
    losses = compute_af1_losses(outputs, batch["labels"], batch["lengths"])
    return {key: float(value.detach().cpu()) for key, value in losses.items()}
