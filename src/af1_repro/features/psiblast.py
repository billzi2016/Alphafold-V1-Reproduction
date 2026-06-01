"""PSI-BLAST 特征构建入口。"""

from __future__ import annotations

from pathlib import Path

from af1_repro.utils.subprocess import run_checked


def run_psiblast(
    fasta_path: str | Path,
    database_path: str | Path,
    output_pssm_path: str | Path,
    iterations: int = 3,
) -> str:
    """调用 PSI-BLAST 生成 PSSM。"""
    result = run_checked(
        [
            "psiblast",
            "-query",
            str(fasta_path),
            "-db",
            str(database_path),
            "-num_iterations",
            str(iterations),
            "-out_ascii_pssm",
            str(output_pssm_path),
        ]
    )
    return result.stdout
