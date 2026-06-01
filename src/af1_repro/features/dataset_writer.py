"""数据集写出逻辑。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def write_feature_record(
    path: str | Path,
    features: dict[str, np.ndarray],
    labels: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """把一条样本写成 `.npz` 文件。

    采用统一字段前缀可以避免训练阶段出现“同名输入/标签混淆”的问题，
    后续扩充字段时也不需要改变读取逻辑。
    """

    payload: dict[str, Any] = {}
    for key, value in features.items():
        payload[f"feature__{key}"] = value
    for key, value in (labels or {}).items():
        payload[f"label__{key}"] = value
    for key, value in (metadata or {}).items():
        payload[f"meta__{key}"] = np.asarray(value)

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
