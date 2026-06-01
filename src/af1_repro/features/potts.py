"""Potts 相关特征构建逻辑。"""

from __future__ import annotations

import numpy as np


def one_hot_msa(msa: np.ndarray, num_classes: int) -> np.ndarray:
    eye = np.eye(num_classes, dtype=np.float32)
    return eye[msa]


def pseudo_bias(profile: np.ndarray) -> np.ndarray:
    """用信息熵近似每个位置的偏置特征。"""
    entropy = -np.sum(profile * np.log(np.clip(profile, 1e-8, None)), axis=1)
    return entropy.astype(np.float32)


def pseudo_covariance(msa: np.ndarray, weights: np.ndarray, num_classes: int) -> np.ndarray:
    """计算简化的加权共变矩阵。"""
    encoded = one_hot_msa(msa, num_classes).reshape(msa.shape[0], -1)
    normalized_weights = weights / max(float(np.sum(weights)), 1e-8)
    mean = np.sum(encoded * normalized_weights[:, None], axis=0, keepdims=True)
    centered = encoded - mean
    covariance = (centered * normalized_weights[:, None]).T @ centered
    return covariance.astype(np.float32)


def pseudo_frob(covariance: np.ndarray, seq_len: int, num_classes: int) -> np.ndarray:
    """把共变矩阵压缩成位置对的 Frobenius 范数特征。"""
    pair_scores = np.zeros((seq_len, seq_len), dtype=np.float32)
    for i in range(seq_len):
        for j in range(seq_len):
            block = covariance[
                i * num_classes : (i + 1) * num_classes,
                j * num_classes : (j + 1) * num_classes,
            ]
            pair_scores[i, j] = float(np.linalg.norm(block, ord="fro"))
    return pair_scores


def pseudolikelihood(profile: np.ndarray) -> np.ndarray:
    """用对数 profile 近似位置条件似然特征。"""
    return np.log(np.clip(profile, 1e-8, None)).astype(np.float32)
