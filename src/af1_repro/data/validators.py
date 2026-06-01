"""数据库与资源校验逻辑。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def validate_database_config(config: dict[str, Any]) -> list[str]:
    """检查数据库配置中的路径是否存在。"""
    messages: list[str] = []
    databases = config.get("databases", {})
    if not isinstance(databases, dict):
        raise TypeError("`databases` 字段必须是映射结构。")

    for name, entry in databases.items():
        if not isinstance(entry, dict):
            raise TypeError(f"数据库配置 `{name}` 必须是映射结构。")
        path = Path(entry.get("path", ""))
        version = entry.get("version", "")
        exists = path.exists()
        status = "OK" if exists else "MISSING"
        messages.append(f"{name}\t{status}\t{path}\t{version}")
    return messages


def enforce_large_resource_policy(size_bytes: int, limit_gb: int = 10) -> bool:
    """判断资源是否触发大文件挂载策略。"""
    limit_bytes = limit_gb * 1024 * 1024 * 1024
    return size_bytes > limit_bytes

