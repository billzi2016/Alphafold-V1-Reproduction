"""FASTA 文件解析。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from af1_repro.fasta.sanitize import sanitize_sequence


@dataclass(slots=True)
class FastaEntry:
    """表示一条 FASTA 记录。"""

    header: str
    sequence: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def parse_fasta_text(text: str) -> list[FastaEntry]:
    """解析 FASTA 文本。"""
    entries: list[FastaEntry] = []
    header: str | None = None
    sequence_parts: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                entries.append(
                    FastaEntry(header=header, sequence=sanitize_sequence("".join(sequence_parts)))
                )
            header = line[1:].strip() or "unnamed"
            sequence_parts = []
        else:
            if header is None:
                raise ValueError("FASTA 内容必须以 `>` 开头。")
            sequence_parts.append(line)

    if header is not None:
        entries.append(FastaEntry(header=header, sequence=sanitize_sequence("".join(sequence_parts))))

    if not entries:
        raise ValueError("未在 FASTA 内容中解析到任何序列。")
    return entries


def parse_fasta_file(path: str | Path) -> list[FastaEntry]:
    fasta_path = Path(path)
    return parse_fasta_text(fasta_path.read_text(encoding="utf-8"))

