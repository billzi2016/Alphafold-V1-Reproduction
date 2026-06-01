"""数据 manifest 数据结构。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ResourceEntry:
    name: str
    path: str
    version: str = ""
    sha256: str = ""


def write_manifest(path: str | Path, entries: list[ResourceEntry]) -> None:
    payload = {"resources": [asdict(entry) for entry in entries]}
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return list(data.get("resources", []))


def append_sample_manifest(path: str | Path, sample_path: str | Path, metadata: dict[str, Any] | None = None) -> None:
    """向样本 manifest 追加一条记录。"""
    manifest_path = Path(path)
    payload: dict[str, Any] = {}
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
    samples = list(payload.get("samples", []))
    samples.append({"path": str(sample_path), **(metadata or {})})
    payload["samples"] = samples
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
