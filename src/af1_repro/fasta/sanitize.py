"""序列清洗逻辑。"""

from __future__ import annotations

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def sanitize_sequence(sequence: str) -> str:
    """清洗 FASTA 序列，去掉空白并转成大写。"""
    cleaned = "".join(sequence.split()).upper()
    invalid = sorted(set(cleaned) - VALID_AA)
    if invalid:
        invalid_chars = ",".join(invalid)
        raise ValueError(f"序列包含非法字符: {invalid_chars}")
    return cleaned

