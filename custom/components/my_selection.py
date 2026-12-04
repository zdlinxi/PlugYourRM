# custom/components/my_selection.py
"""选板：从预测出的 4 块板里挑"最正对自车"的那块。

判据：板法向 n 与"板 -> 自车中心"方向的夹角余弦最大。
（自车在 G 系原点，所以方向就是 -位置。）
"""
from __future__ import annotations

import math

import numpy as np


def pick_facing_plate(plates, self_pos=None):
    """plates: [(pos(3,), normal_angle)] -> (选中位置, 法向角, 得分)；
    全部背离时返回得分最高的那个。"""
    if not plates:
        return None, None, -1.0
    origin = np.zeros(3) if self_pos is None else np.asarray(self_pos, float)
    best_pos, best_ang, best_score = None, None, -1e9
    for pos, ang in plates:
        normal = np.array([math.cos(ang), math.sin(ang), 0.0])
        to_self = origin - pos
        to_self[2] = 0.0
        dist = float(np.linalg.norm(to_self))
        if dist < 1e-6:
            continue
        score = float(normal @ (to_self / dist))
        if score > best_score:
            best_pos, best_ang, best_score = pos, ang, score
    return best_pos, best_ang, best_score