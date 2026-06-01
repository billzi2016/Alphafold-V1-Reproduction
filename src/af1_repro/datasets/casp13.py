"""CASP13/公开样本数据集读取逻辑。"""

from __future__ import annotations

from pathlib import Path

import yaml
from torch.utils.data import Dataset

from af1_repro.datasets.features import FeatureRecord, load_feature_record


class Casp13FeatureDataset(Dataset[FeatureRecord]):
    """基于 manifest 的样本数据集。

    这里不直接绑定某一种数据库格式，而是约定 manifest 中每条记录都指向
    一个已经张量化的样本文件。这样后续无论是 CASP13、公开训练集还是
    用户自建数据，只要遵守同一份 manifest 规范都可以复用训练入口。
    """

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path)
        payload = yaml.safe_load(self.manifest_path.read_text(encoding="utf-8")) or {}
        self.samples = list(payload.get("samples", []))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> FeatureRecord:
        entry = self.samples[index]
        sample_path = Path(entry["path"])
        return load_feature_record(sample_path)
