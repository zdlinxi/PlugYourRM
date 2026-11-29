# custom/schemes/your_scheme/your_pose_solver.py
"""我的位姿解算：一帧检测进，一帧观测出。

链路：像素 → 单板 PnP（ippe）→ C' 系位姿 → 平移到 G 系 → Observation
"""
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.algorithms.math.transform import (
    abs_camera_to_gimbal,
    gimbal_to_world,
    rpy_to_R,
)
from core.bus.dataflow import ArmorObservation, Observation
from core.entities.property.entity_types import EntityType
from core.interfaces.pose_solver import PoseSolver, register_pose_solver
from custom.components.armor_solvers import get_solver


@register_pose_solver("yours")
class YourPoseSolver(PoseSolver):
    description = "我的方案：ippe PnP + C'→G 换系"

    def __init__(self):
        self.solver = get_solver(cfg.sim.pnp_method)   # 默认 "ippe"
        self.frame = str(cfg.sim.frame).upper()        # "G" 或 "W"

    def solve(self, frame, self_state) -> Observation:
        # 相机系 -> 绝对方向系：R^{C'}_{C1}，直接由相机绝对姿态得到
        R_camera_to_abs = rpy_to_R(self_state.camera.rpy)

        # C' 与 G 轴向一致，只差平移：相机光心在云台系下的位置
        camera_pos_world = np.asarray(self_state.camera.pos, float)
        gimbal_pos_world = np.asarray(self_state.gimbal.pos, float)
        camera_pos_gimbal = camera_pos_world - gimbal_pos_world

        armors = []
        for det in frame.detections:
            # 圆靶（能量机关灯臂）是例外：有 center，不走 PnP。M0 先跳过。
            if det.center is not None:
                continue

            # 板安装俯仰：车朝上 -15°，前哨朝下 +15°（配置里是度）
            tilt_deg = (cfg.outpost.armor_tilt
                        if det.entity_type == EntityType.Outpost
                        else cfg.robot.armor_tilt)

            pos_c, rpy = self.solver.estimate(
                camera_k=self_state.camera.K,
                armor_size=det.armor_size,
                image_points_2d=det.image_points_2d,
                rot_camera_to_abs_camera=R_camera_to_abs,
                mount_pitch=math.radians(float(tilt_deg)),
            )
            if pos_c is None:          # 板在相机背后 / 退化，丢弃
                continue

            # C' → G：纯平移（轴向一致）
            pos_g, _ = abs_camera_to_gimbal(
                pos_c, rpy_to_R(rpy), camera_pos_gimbal=camera_pos_gimbal,
            )
            # 若把 cfg.sim.frame 改成 "W"，再补一次 G → W 的平移
            if self.frame == "W":
                pos_g, _ = gimbal_to_world(
                    pos_g, rpy_to_R(rpy), gimbal_pos_world=gimbal_pos_world,
                )

            armors.append(ArmorObservation(
                entity_type=det.entity_type,
                rel_pos=np.asarray(pos_g, float),
                rel_rpy=np.asarray(rpy, float),
                armor_size=det.armor_size,
                image_points_2d=det.image_points_2d,
                lit=det.lit,
            ))

        return Observation(armors, float(frame.timestamp))