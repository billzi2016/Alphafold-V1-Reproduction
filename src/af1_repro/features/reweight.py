"""序列重加权逻辑。"""

from __future__ import annotations

import numpy as np


def compute_sequence_weights(msa: np.ndarray, identity_threshold: float = 0.8) -> np.ndarray:
    """根据序列相似度为 MSA 计算重加权系数。

    这里采用 AF 系方法中常见的重加权形式：对每条序列统计与其相似度超过阈值
    的邻居数量，然后取倒数作为权重。这样可以降低冗余同源序列对 profile 的
    过度影响。
    """

    if msa.ndim != 2:
        raise ValueError("MSA 必须是二维数组 [num_alignments, seq_len]。")

    num_alignments, seq_len = msa.shape
    weights = np.zeros(num_alignments, dtype=np.float32)
    for i in range(num_alignments):
        equal_fraction = np.mean(msa == msa[i], axis=1)
        neighbors = np.sum(equal_fraction >= identity_threshold)
        weights[i] = 1.0 / max(float(neighbors), 1.0)
    return weights


def effective_alignment_count(weights: np.ndarray) -> float:
    """返回 MSA 的有效序列数。"""
    return float(np.sum(weights))
