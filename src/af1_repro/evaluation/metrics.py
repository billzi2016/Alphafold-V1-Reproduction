"""结构评估指标。"""

from __future__ import annotations

import numpy as np

from af1_repro.evaluation.structure import kabsch_align


def rmsd(pred: np.ndarray, target: np.ndarray) -> float:
    aligned = kabsch_align(pred, target)
    return float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))


def tm_score(pred: np.ndarray, target: np.ndarray) -> float:
    aligned = kabsch_align(pred, target)
    length = target.shape[0]
    # d0 使用 TM-score 常见长度相关尺度，使不同长度蛋白的分数可比较。
    d0 = max(1.24 * np.cbrt(max(length - 15, 1)) - 1.8, 0.5)
    distances = np.linalg.norm(aligned - target, axis=1)
    score = np.mean(1.0 / (1.0 + (distances / d0) ** 2))
    return float(score)


def gdt_ts(pred: np.ndarray, target: np.ndarray) -> float:
    aligned = kabsch_align(pred, target)
    distances = np.linalg.norm(aligned - target, axis=1)
    cutoffs = [1.0, 2.0, 4.0, 8.0]
    fractions = [np.mean(distances <= cutoff) for cutoff in cutoffs]
    return float(np.mean(fractions))


def lddt(pred: np.ndarray, target: np.ndarray, cutoff: float = 15.0) -> float:
    pred_dist = np.linalg.norm(pred[:, None, :] - pred[None, :, :], axis=-1)
    target_dist = np.linalg.norm(target[:, None, :] - target[None, :, :], axis=-1)
    # lDDT 只在局部邻域内比较距离差异，因此用 target 距离阈值筛选有效对。
    mask = (target_dist > 0) & (target_dist < cutoff)
    if not np.any(mask):
        return 0.0
    error = np.abs(pred_dist - target_dist)
    score = (
        (error < 0.5).astype(np.float32)
        + (error < 1.0).astype(np.float32)
        + (error < 2.0).astype(np.float32)
        + (error < 4.0).astype(np.float32)
    ) / 4.0
    return float(np.mean(score[mask]))
