"""特征张量组织逻辑。"""

from __future__ import annotations

import numpy as np

from af1_repro.features.gaps import deletion_probability, gap_matrix
from af1_repro.features.potts import pseudo_bias, pseudo_covariance, pseudo_frob, pseudolikelihood
from af1_repro.features.profiles import (
    AA_ALPHABET,
    AA_TO_INDEX,
    encode_msa,
    non_gapped_profile,
    profile_with_prior,
    weighted_profile,
)
from af1_repro.features.reweight import compute_sequence_weights, effective_alignment_count


def sequence_to_one_hot(sequence: str) -> np.ndarray:
    """把主序列编码成 one-hot。"""
    one_hot = np.zeros((len(sequence), len(AA_ALPHABET)), dtype=np.float32)
    for idx, residue in enumerate(sequence):
        one_hot[idx, AA_TO_INDEX.get(residue, AA_TO_INDEX["-"])] = 1.0
    return one_hot


def build_feature_tensors(sequence: str, msa_sequences: list[str]) -> dict[str, np.ndarray]:
    """从序列和 MSA 构建训练/推理所需的核心特征。

    当前版本优先实现可验证、可训练的核心张量字段，后续可继续补充更多
    与原论文一致的附加特征。
    """

    # 所有统计量都从真实 MSA 出发计算，不在这里手工伪造任何字段。
    msa = encode_msa(msa_sequences)
    weights = compute_sequence_weights(msa)
    profile = weighted_profile(msa, weights)
    non_gap = non_gapped_profile(profile)
    prof_prior = profile_with_prior(profile)
    prof_prior_wo_gaps = non_gapped_profile(prof_prior)
    covariance = pseudo_covariance(msa, weights, len(AA_ALPHABET))
    seq_len = msa.shape[1]
    gap_idx = AA_TO_INDEX["-"]

    # `residue_features` 当前采用加入先验后的 non-gap profile，保证最小模型
    # 已经能够从真实统计特征中学习；其余字段保留为可审计的显式输入。
    features = {
        "aatype": sequence_to_one_hot(sequence),
        "sequence": np.asarray([AA_TO_INDEX.get(residue, gap_idx) for residue in sequence], dtype=np.int64),
        "residue_features": prof_prior_wo_gaps.astype(np.float32),
        "deletion_probability": deletion_probability(msa, gap_idx, weights).astype(np.float32),
        "gap_matrix": gap_matrix(msa, gap_idx).astype(np.float32),
        "hmm_profile": profile.astype(np.float32),
        "non_gapped_profile": non_gap.astype(np.float32),
        "num_alignments": np.full((seq_len,), msa.shape[0], dtype=np.float32),
        "profile_with_prior": prof_prior.astype(np.float32),
        "profile_with_prior_without_gaps": prof_prior_wo_gaps.astype(np.float32),
        "pseudo_bias": pseudo_bias(profile).astype(np.float32),
        "pseudo_frob": pseudo_frob(covariance, seq_len, len(AA_ALPHABET)).astype(np.float32),
        "pseudolikelihood": pseudolikelihood(profile).astype(np.float32),
        "residue_index": np.arange(seq_len, dtype=np.int64),
        "reweighted_profile": weighted_profile(msa, weights).astype(np.float32),
        "seq_length": np.asarray([seq_len], dtype=np.int64),
        "effective_alignments": np.asarray([effective_alignment_count(weights)], dtype=np.float32),
    }
    return features
