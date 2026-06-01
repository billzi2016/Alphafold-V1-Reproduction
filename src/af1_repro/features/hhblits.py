"""HHblits 特征构建入口。"""

from __future__ import annotations

from pathlib import Path

from af1_repro.utils.subprocess import run_checked


def run_hhblits(
    fasta_path: str | Path,
    database_path: str | Path,
    output_a3m_path: str | Path,
    iterations: int = 3,
) -> str:
    """调用 HHblits 生成 A3M。"""
    result = run_checked(
        [
            "hhblits",
            "-i",
            str(fasta_path),
            "-d",
            str(database_path),
            "-oa3m",
            str(output_a3m_path),
            "-n",
            str(iterations),
        ]
    )
    return result.stdout
