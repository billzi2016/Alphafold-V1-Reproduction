"""PDB 解析与结构对齐。"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_ca_coordinates(path: str | Path) -> np.ndarray:
    """从 PDB 中提取 CA 坐标。"""
    coords: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            coords.append([x, y, z])
    if not coords:
        raise ValueError(f"未在 {path} 中找到 CA 原子。")
    return np.asarray(coords, dtype=np.float32)


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    return np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)


def pseudo_torsion_angles(coords: np.ndarray) -> np.ndarray:
    """基于连续四个 CA 点计算伪二面角。"""
    length = coords.shape[0]
    angles = np.zeros((length,), dtype=np.float32)
    if length < 4:
        return angles
    for i in range(1, length - 2):
        p0, p1, p2, p3 = coords[i - 1 : i + 3]
        b0 = p1 - p0
        b1 = p2 - p1
        b2 = p3 - p2
        b1 /= np.linalg.norm(b1) + 1e-8
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        x = np.dot(v, w)
        y = np.dot(np.cross(b1, v), w)
        angles[i] = np.arctan2(y, x)
    return angles


def kabsch_align(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """对 pred 做刚体对齐。"""
    pred_centered = pred - pred.mean(axis=0, keepdims=True)
    target_centered = target - target.mean(axis=0, keepdims=True)
    covariance = pred_centered.T @ target_centered
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = u @ vt
    aligned = pred_centered @ rotation + target.mean(axis=0, keepdims=True)
    return aligned.astype(np.float32)
