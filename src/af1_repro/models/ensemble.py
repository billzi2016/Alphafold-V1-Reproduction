"""Replica ensemble 逻辑。"""

from __future__ import annotations

import torch


def average_replica_logits(replica_logits: list[torch.Tensor]) -> torch.Tensor:
    """对多个 replica 的 logits 做均值聚合。"""
    if not replica_logits:
        raise ValueError("replica_logits 不能为空。")
    stacked = torch.stack(replica_logits, dim=0)
    return stacked.mean(dim=0)
