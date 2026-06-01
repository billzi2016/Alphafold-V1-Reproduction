"""Distogram 到 potential 的转换。"""

from __future__ import annotations

import numpy as np

from af1_repro.folding.restraints import PairDistanceRestraint


def distogram_bin_centers(num_bins: int, min_distance: float = 2.0, max_distance: float = 22.0) -> np.ndarray:
    edges = np.linspace(min_distance, max_distance, num_bins + 1, dtype=np.float32)
    return 0.5 * (edges[:-1] + edges[1:])


def expected_distance_map(distogram_logits: np.ndarray) -> np.ndarray:
    """把 distogram logits 转成期望距离图。"""
    logits = distogram_logits - np.max(distogram_logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    centers = distogram_bin_centers(distogram_logits.shape[-1])
    return np.sum(probs * centers[None, None, :], axis=-1).astype(np.float32)


def build_pair_restraints(
    expected_distances: np.ndarray,
    min_sequence_separation: int = 2,
    top_k: int | None = None,
) -> list[PairDistanceRestraint]:
    """从距离图中抽取 pair 约束。"""
    seq_len = expected_distances.shape[0]
    restraints: list[PairDistanceRestraint] = []
    for i in range(seq_len):
        for j in range(i + min_sequence_separation, seq_len):
            restraints.append(
                PairDistanceRestraint(
                    i=i,
                    j=j,
                    target_distance=float(expected_distances[i, j]),
                    weight=1.0,
                )
            )
    restraints.sort(key=lambda item: item.target_distance)
    if top_k is not None:
        restraints = restraints[:top_k]
    return restraints
