"""批处理拼接逻辑。"""

from __future__ import annotations

from typing import Any

import torch

from af1_repro.datasets.features import FeatureRecord


def _pad_sequence_tensor(tensors: list[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    """把不同长度的张量补齐到同一长度。

    AlphaFold v1 的输入通常是按残基长度变化的。这里统一采用右侧补齐，
    让 batch 内的所有样本都能进入同一个前向图，同时保留原始长度信息。
    """

    max_len = max(tensor.shape[0] for tensor in tensors)
    padded: list[torch.Tensor] = []
    for tensor in tensors:
        if tensor.ndim == 1:
            output = torch.full((max_len,), pad_value, dtype=tensor.dtype)
            output[: tensor.shape[0]] = tensor
        elif tensor.ndim == 2:
            output = torch.full((max_len, tensor.shape[1]), pad_value, dtype=tensor.dtype)
            output[: tensor.shape[0], :] = tensor
        elif tensor.ndim == 3:
            output = torch.full(
                (max_len, max_len, tensor.shape[2]),
                pad_value,
                dtype=tensor.dtype,
            )
            output[: tensor.shape[0], : tensor.shape[1], :] = tensor
        else:
            raise ValueError(f"暂不支持 ndim={tensor.ndim} 的张量补齐。")
        padded.append(output)
    return torch.stack(padded, dim=0)


def collate_feature_records(records: list[FeatureRecord]) -> dict[str, Any]:
    """把样本列表拼成一个 batch。"""
    feature_batch: dict[str, torch.Tensor] = {}
    label_batch: dict[str, torch.Tensor] = {}
    metadata_batch: list[dict[str, Any]] = []

    feature_keys = records[0].features.keys()
    label_keys = records[0].labels.keys()

    for key in feature_keys:
        feature_batch[key] = _pad_sequence_tensor([record.features[key] for record in records])
    for key in label_keys:
        label_batch[key] = _pad_sequence_tensor([record.labels[key] for record in records])

    metadata_batch.extend(record.metadata for record in records)

    lengths = torch.tensor([record.features["residue_index"].shape[0] for record in records])
    return {
        "features": feature_batch,
        "labels": label_batch,
        "metadata": metadata_batch,
        "lengths": lengths,
    }
