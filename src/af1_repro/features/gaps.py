"""Gap 与 deletion 特征构建逻辑。"""

from __future__ import annotations

import numpy as np


def gap_matrix(msa: np.ndarray, gap_index: int) -> np.ndarray:
    """构建 gap 指示矩阵。"""
    return (msa == gap_index).astype(np.float32)


def deletion_probability(msa: np.ndarray, gap_index: int, weights: np.ndarray) -> np.ndarray:
    """计算每个位置的 gap 概率。"""
    gaps = gap_matrix(msa, gap_index)
    total_weight = max(float(np.sum(weights)), 1e-8)
    return (gaps * weights[:, None]).sum(axis=0) / total_weight
