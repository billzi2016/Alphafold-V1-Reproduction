"""Contact map 评估。"""

from __future__ import annotations

import numpy as np


def contact_map(coords: np.ndarray, threshold: float = 8.0) -> np.ndarray:
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    return (distances <= threshold).astype(np.int64)


def contact_precision(pred_coords: np.ndarray, true_coords: np.ndarray, threshold: float = 8.0) -> float:
    pred_contacts = contact_map(pred_coords, threshold=threshold)
    true_contacts = contact_map(true_coords, threshold=threshold)
    upper = np.triu_indices(pred_contacts.shape[0], k=1)
    pred_flat = pred_contacts[upper]
    true_flat = true_contacts[upper]
    predicted_positive = pred_flat == 1
    if not np.any(predicted_positive):
        return 0.0
    correct = np.sum(true_flat[predicted_positive] == 1)
    return float(correct / np.sum(predicted_positive))


def rr_lines_from_distogram_logits(
    distogram_logits: np.ndarray,
    min_distance: float = 2.0,
    max_distance: float = 22.0,
    contact_threshold: float = 8.0,
) -> list[str]:
    """从 distogram logits 导出 RR 风格 contact 列表。"""
    logits = distogram_logits - np.max(distogram_logits, axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    edges = np.linspace(min_distance, max_distance, distogram_logits.shape[-1] + 1, dtype=np.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    contact_bins = centers <= contact_threshold
    lines: list[str] = []
    for i in range(distogram_logits.shape[0]):
        for j in range(i + 1, distogram_logits.shape[1]):
            score = float(np.sum(probs[i, j, contact_bins]))
            lines.append(f"{i + 1} {j + 1} 0 8.0 {score:.6f}")
    return lines
