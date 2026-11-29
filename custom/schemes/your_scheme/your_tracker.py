# custom/schemes/your_scheme/your_tracker.py
"""我的跟踪器：一帧观测进，一帧预测出。

M1 最小自瞄：挑第一块板 → 算云台 yaw/pitch → 发 ShotSolution（云台只认它）。
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from config import cfg
from core.bus import PublicMessages, debug_plot, public_bus
from core.bus.dataflow import Prediction, ShotSolution
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker


@register_tracker("yours")
class YourTracker(Tracker):
    description = "我的方案：M1 最小自瞄（第一块板 + 无提前量 + 无脑开火）"

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()

    # ---------------------------------------------------------------- 主入口
    def step(self, obs, self_state) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        armor = obs.obs_armors[0]

        # G 系：rel_pos 已相对云台中心；W 系要先减 gimbal.pos
        rel = np.asarray(armor.rel_pos, float)
        if self.frame == "W":
            rel = rel - np.asarray(self_state.gimbal.pos, float)

        dx, dy, dz = (float(v) for v in rel)
        yaw = math.atan2(dy, dx)                              # 绝对系云台 yaw
        pitch_up = math.atan2(dz, math.hypot(dx, dy))         # 抬头为正
        target_type = self._target_type(armor.entity_type)

        # 1) 给渲染的预测：M1 不做前推，就用当前观测位置
        pred = Prediction(
            target_type=target_type,
            center=rel.copy(),
            armors=[rel.copy()],
            timestamp=obs.timestamp,
            is_tracking=True,
        )

        # 2) 驱动云台：云台只认 CONTROL 通道上的 ShotSolution
        #    timestamp 必须等于这一帧 obs.timestamp（配对键）
        solution = ShotSolution(
            yaw=yaw,
            pitch=pitch_up,
            yaw_rate=0.0,          # M1 不做前馈，靠电控 PID 跟
            pitch_rate=0.0,
            fire=True,             # 无脑推荐开火，物理检查归电控
            fire_mode="auto",
            timestamp=obs.timestamp,
        )
        public_bus().publish(PublicMessages.CONTROL, solution)

        # 3) 曲线面板：obs/pred 四条线要自己发（cmd/act 是仿真器直读的）
        debug_plot(obs_yaw=yaw, obs_pitch=pitch_up,
                   pred_yaw=yaw, pred_pitch=pitch_up)

        return [pred]

    # ---------------------------------------------------------------- 工具
    @staticmethod
    def _target_type(entity_type) -> TargetType:
        if entity_type == EntityType.Rune:
            return TargetType.RUNE
        if entity_type == EntityType.Outpost:
            return TargetType.OUTPOST
        return TargetType.ROBOT