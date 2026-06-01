"""Profile 特征构建逻辑。"""

from __future__ import annotations

import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY-"
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}


def encode_msa(msa_sequences: list[str]) -> np.ndarray:
    """把字符 MSA 编码成整数矩阵。"""
    if not msa_sequences:
        raise ValueError("MSA 不能为空。")
    seq_len = len(msa_sequences[0])
    encoded = np.zeros((len(msa_sequences), seq_len), dtype=np.int64)
    for row, sequence in enumerate(msa_sequences):
        if len(sequence) != seq_len:
            raise ValueError("MSA 中所有序列长度必须一致。")
        encoded[row] = [AA_TO_INDEX.get(residue, AA_TO_INDEX["-"]) for residue in sequence]
    return encoded


def weighted_profile(msa: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """按序列权重计算每个位置的氨基酸分布。"""
    if msa.shape[0] != weights.shape[0]:
        raise ValueError("MSA 与权重长度不一致。")
    seq_len = msa.shape[1]
    profile = np.zeros((seq_len, len(AA_ALPHABET)), dtype=np.float32)
    total_weight = max(float(np.sum(weights)), 1e-8)
    for aa_index in range(len(AA_ALPHABET)):
        mask = msa == aa_index
        profile[:, aa_index] = np.sum(mask * weights[:, None], axis=0) / total_weight
    return profile


def non_gapped_profile(profile: np.ndarray) -> np.ndarray:
    """去除 gap 通道并重新归一化。"""
    non_gap = profile[:, :-1]
    denom = np.sum(non_gap, axis=1, keepdims=True)
    output = np.zeros_like(non_gap)
    valid = denom.squeeze(-1) > 0
    output[valid] = non_gap[valid] / denom[valid]
    output[~valid] = 1.0 / non_gap.shape[1]
    return output.astype(np.float32)


def profile_with_prior(profile: np.ndarray, prior: np.ndarray | None = None, strength: float = 1.0) -> np.ndarray:
    """加入先验分布以稳定小样本 MSA。"""
    if prior is None:
        prior = np.full((profile.shape[1],), 1.0 / profile.shape[1], dtype=np.float32)
    mixed = profile + strength * prior[None, :]
    mixed /= np.sum(mixed, axis=1, keepdims=True)
    return mixed.astype(np.float32)
