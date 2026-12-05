# custom/components/my_fire_control.py
"""火控：判"这一帧该不该扣扳机"。

边界：这里只产出 fire 推荐。冷却、KP8、单发判据归电控（sim/managers/control_manager.py）。

判据（按顺序）：
    1) 瞄点角速度不过大  —— 目标在急转/滤波器还在收敛时不打（减少乱打）
    2) 板朝向自车        —— 板法向与"板 -> 自车"方向余弦 >= facing_min_cos
    3) 云台已到位        —— 当前云台指向与目标指向角误差 <= aim_tol_deg
    4) 能量机关          —— 灯臂点亮（armor.lit）
"""
from __future__ import annotations

import math

import numpy as np

from core.entities.property.entity_types import TargetType


def facing_cos(normal_angle, plate_pos, self_pos=None):
    """板法向朝向自车的程度：1=正对，0=垂直，-1=背对。"""
    origin = np.zeros(3) if self_pos is None else np.asarray(self_pos, float)
    n = np.array([math.cos(float(normal_angle)),
                  math.sin(float(normal_angle)), 0.0])
    to_self = origin - np.asarray(plate_pos, float)
    to_self[2] = 0.0
    dist = float(np.linalg.norm(to_self))
    if dist < 1e-6:
        return -1.0
    return float(n @ (to_self / dist))


def gimbal_error_deg(yaw, pitch_up, self_state):
    """当前云台指向 vs 目标指向的角误差（度）。

    符号：云台状态里 pitch 低头为正，ShotSolution 里 pitch 抬头为正。
    """
    cur_yaw = float(self_state.gimbal.rpy[2])
    cur_pitch_up = -float(self_state.gimbal.rpy[1])
    dyaw = abs((float(yaw) - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi)
    dpitch = abs(float(pitch_up) - cur_pitch_up)
    return math.degrees(math.hypot(dyaw, dpitch))


def decide_fire(*, target_type, plate_pos, normal_angle, yaw, pitch_up,
                self_state, lit=False, yaw_rate=0.0, pitch_rate=0.0,
                facing_min_cos=0.5, aim_tol_deg=3.0, rate_max_rad=3.0):
    """返回 (fire, reason)。reason 用于调试面板显示"为什么没打"。"""
    if plate_pos is None:
        return False, "no_target"

    if target_type is TargetType.RUNE:
        return (True, "rune_lit") if lit else (False, "rune_dark")

    # 1) 瞄点在急转（目标机动突变 / 滤波器收敛中 / 预测跳变）-> 先不打
    rate = math.hypot(float(yaw_rate), float(pitch_rate))
    if rate_max_rad > 0.0 and rate > rate_max_rad:
        return False, f"rate({rate:.1f}rad/s)"

    # 2) 板是否朝向自车
    score = facing_cos(normal_angle, plate_pos)
    if score < facing_min_cos:
        return False, f"not_facing({score:.2f})"

    # 3) 云台是否到位
    err = gimbal_error_deg(yaw, pitch_up, self_state)
    if err > aim_tol_deg:
        return False, f"aiming({err:.1f}deg)"

    return True, "ok"