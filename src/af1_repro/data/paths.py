"""项目路径发现与规范化。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ProjectPaths:
    project_root: Path
    configs_dir: Path
    data_dir: Path
    outputs_dir: Path
    src_dir: Path
    tests_dir: Path

    @classmethod
    def discover(cls, start: str | Path | None = None) -> "ProjectPaths":
        current = Path(start or __file__).resolve()
        for candidate in [current, *current.parents]:
            if (candidate / "PRD.md").exists() and (candidate / "TASKS.md").exists():
                root = candidate
                break
        else:
            raise FileNotFoundError("未找到包含 PRD.md 和 TASKS.md 的项目根目录。")
        return cls(
            project_root=root,
            configs_dir=root / "configs",
            data_dir=root / "data",
            outputs_dir=root / "outputs",
            src_dir=root / "src",
            tests_dir=root / "tests",
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "project_root": str(self.project_root),
            "configs_dir": str(self.configs_dir),
            "data_dir": str(self.data_dir),
            "outputs_dir": str(self.outputs_dir),
            "src_dir": str(self.src_dir),
            "tests_dir": str(self.tests_dir),
        }

