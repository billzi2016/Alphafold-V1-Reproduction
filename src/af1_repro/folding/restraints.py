"""结构约束定义。"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(slots=True)
class PairDistanceRestraint:
    i: int
    j: int
    target_distance: float
    weight: float


def restraint_loss(coords: torch.Tensor, restraints: list[PairDistanceRestraint]) -> torch.Tensor:
    if not restraints:
        return torch.tensor(0.0, device=coords.device)
    losses = []
    for restraint in restraints:
        distance = torch.linalg.norm(coords[restraint.i] - coords[restraint.j])
        losses.append(restraint.weight * (distance - restraint.target_distance) ** 2)
    return torch.stack(losses).mean()
