"""评估报告输出。"""

from __future__ import annotations

import csv
from pathlib import Path

from af1_repro.utils.io import write_json


def write_metrics_json(path: str | Path, metrics: dict[str, float]) -> None:
    write_json(path, metrics)


def write_metrics_csv(path: str | Path, metrics: dict[str, float]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, value])


def write_metrics_markdown(path: str | Path, metrics: dict[str, float]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Evaluation Report", "", "| Metric | Value |", "| --- | ---: |"]
    for key, value in metrics.items():
        lines.append(f"| {key} | {value:.6f} |")
    output_path.write_text("\n".join(lines), encoding="utf-8")
