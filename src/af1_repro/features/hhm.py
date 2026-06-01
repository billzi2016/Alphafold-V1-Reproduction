"""HHM 解析逻辑。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class HhmRecord:
    """一条 HHM 记录。

    `emissions` 对应每个残基位置的 profile 数值，当前解析逻辑保留前 20 个
    氨基酸通道。`transitions` 保留该位点的转移分数，便于后续扩展到更完整的
    HMM 特征。
    """

    residue: str
    emissions: np.ndarray
    transitions: np.ndarray


def read_hhm_lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8").splitlines()


def _token_to_float(token: str) -> float:
    """把 HHM 文本中的 token 转成浮点数。

    HH-suite 文本里常见的 `*` 表示缺失或极小概率，这里统一映射成 0。
    其余数值保持原样，以免在没有官方内部缩放细节的情况下引入过度假设。
    """

    if token == "*":
        return 0.0
    return float(token)


def parse_hhm_records(lines: list[str]) -> list[HhmRecord]:
    """解析 HHM 文本中的逐位点记录。

    当前实现支持两行一组的标准位点块：
    1. 第一行包含残基与 20 个 emission 分数
    2. 第二行包含 transition 分数

    解析到 `//` 时停止。
    """

    records: list[HhmRecord] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line or line.startswith("#") or line.startswith("HMM") or line.startswith("NULL"):
            continue
        if line == "//":
            break

        tokens = line.split()
        # 标准记录首位通常是残基字符和位置编号；如果不满足最小长度则跳过。
        if len(tokens) < 22:
            continue
        residue = tokens[0]
        # 这里取前 20 个 emission 通道，避免把后续统计字段混进 profile。
        emissions = np.asarray([_token_to_float(token) for token in tokens[2:22]], dtype=np.float32)

        if index >= len(lines):
            break
        transition_line = lines[index].strip()
        index += 1
        transition_tokens = transition_line.split()
        transitions = np.asarray(
            [_token_to_float(token) for token in transition_tokens],
            dtype=np.float32,
        )
        records.append(HhmRecord(residue=residue, emissions=emissions, transitions=transitions))
    return records


def parse_hhm_profile(path: str | Path) -> np.ndarray:
    """把 HHM 文件解析成 `[seq_len, 20]` 的 emission 矩阵。"""
    records = parse_hhm_records(read_hhm_lines(path))
    if not records:
        raise ValueError(f"未能从 HHM 文件中解析到任何记录: {path}")
    return np.stack([record.emissions for record in records], axis=0)
