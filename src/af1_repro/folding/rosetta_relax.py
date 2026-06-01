"""Rosetta relax 接口。"""

from __future__ import annotations

from pathlib import Path

from af1_repro.utils.subprocess import run_checked


def rosetta_relax_available(binary_path: str | Path | None) -> bool:
    return bool(binary_path) and Path(binary_path).exists()


def run_rosetta_relax(binary_path: str | Path, input_pdb: str | Path, output_pdb: str | Path) -> str:
    """调用外部 Rosetta relax 二进制。

    只有在用户本地已安装并显式提供 binary 时才会执行。
    """

    if not rosetta_relax_available(binary_path):
        raise FileNotFoundError("未找到可用的 Rosetta relax 二进制。")
    result = run_checked(
        [
            str(binary_path),
            "-s",
            str(input_pdb),
            "-out:path:all",
            str(Path(output_pdb).parent),
        ]
    )
    return result.stdout
