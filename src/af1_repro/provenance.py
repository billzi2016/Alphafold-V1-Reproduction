"""记录运行来源、输入输出和配置快照。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from af1_repro.utils.io import write_json


@dataclass(slots=True)
class ProvenanceRecord:
    """记录一次运行的关键上下文，方便后续追溯。"""

    command: list[str]
    config_paths: list[str]
    inputs: dict[str, str]
    outputs: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write(self, path: str | Path) -> None:
        write_json(path, self.to_dict())

