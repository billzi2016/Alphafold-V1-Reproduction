"""结构导出逻辑。"""

from __future__ import annotations

from pathlib import Path

import torch


def write_ca_pdb(path: str | Path, coords: torch.Tensor, residue_name: str = "GLY") -> None:
    """把坐标导出成仅含 CA 的简化 PDB。"""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, xyz in enumerate(coords.detach().cpu().numpy(), start=1):
        lines.append(
            "ATOM  {atom_id:5d}  CA  {res:>3s} A{res_id:4d}    "
            "{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C".format(
                atom_id=idx,
                res=residue_name,
                res_id=idx,
                x=float(xyz[0]),
                y=float(xyz[1]),
                z=float(xyz[2]),
            )
        )
    lines.append("END")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
