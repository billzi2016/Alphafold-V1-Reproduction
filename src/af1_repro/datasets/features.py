"""特征样本读取与张量转换。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(slots=True)
class FeatureRecord:
    """一条已经张量化的训练/推理样本。

    这里把输入特征、监督标签和元信息拆开保存，便于训练阶段按需读取。
    对 AlphaFold v1 这类多头预测模型来说，这种分层结构比把所有字段塞进
    一个松散字典更容易维护。
    """

    features: dict[str, torch.Tensor]
    labels: dict[str, torch.Tensor]
    metadata: dict[str, Any]


def _to_tensor(value: np.ndarray) -> torch.Tensor:
    if value.dtype.kind in {"i", "u"}:
        return torch.from_numpy(value.astype(np.int64, copy=False))
    if value.dtype.kind == "b":
        return torch.from_numpy(value.astype(np.bool_, copy=False))
    return torch.from_numpy(value.astype(np.float32, copy=False))


def load_feature_record(path: str | Path) -> FeatureRecord:
    """从 `.npz` 文件加载一条样本记录。"""
    payload = np.load(Path(path), allow_pickle=False)
    features: dict[str, torch.Tensor] = {}
    labels: dict[str, torch.Tensor] = {}
    metadata: dict[str, Any] = {}

    for key in payload.files:
        value = payload[key]
        if key.startswith("feature__"):
            features[key.removeprefix("feature__")] = _to_tensor(value)
        elif key.startswith("label__"):
            labels[key.removeprefix("label__")] = _to_tensor(value)
        elif key.startswith("meta__"):
            metadata[key.removeprefix("meta__")] = value.tolist()
        else:
            raise KeyError(f"未知字段前缀: {key}")

    return FeatureRecord(features=features, labels=labels, metadata=metadata)
