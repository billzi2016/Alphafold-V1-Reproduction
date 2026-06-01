"""外部命令调用封装。"""

from __future__ import annotations

import subprocess


def run_checked(command: list[str]) -> subprocess.CompletedProcess[str]:
    """执行外部命令并在失败时抛出异常。"""
    return subprocess.run(command, check=True, text=True, capture_output=True)

