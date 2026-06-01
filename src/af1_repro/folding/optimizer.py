"""Folding 优化器。"""

from __future__ import annotations

import torch

from af1_repro.folding.restraints import PairDistanceRestraint, restraint_loss


def optimize_structure(
    initial_coords: torch.Tensor,
    restraints: list[PairDistanceRestraint],
    steps: int = 200,
    learning_rate: float = 1e-2,
    restarts: int = 1,
) -> tuple[torch.Tensor, list[float]]:
    """基于 pair distance restraint 优化三维坐标。"""
    best_coords = initial_coords.detach().clone()
    best_loss = float("inf")
    best_history: list[float] = []

    for restart in range(restarts):
        coords = initial_coords.detach().clone()
        # noisy restart 用小扰动打破坏局部极值，保留与 AF1 folding 思路一致的
        # 多起点优化特征。
        coords += 0.1 * restart * torch.randn_like(coords)
        coords.requires_grad_(True)
        optimizer = torch.optim.Adam([coords], lr=learning_rate)
        history: list[float] = []

        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = restraint_loss(coords, restraints)
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach().cpu()))

        if history and history[-1] < best_loss:
            best_loss = history[-1]
            best_coords = coords.detach().clone()
            best_history = history

    return best_coords, best_history
