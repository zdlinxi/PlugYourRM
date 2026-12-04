# custom/schemes/your_scheme/your_tracker.py
"""我的跟踪器：一帧观测进，一帧预测出。

M3（建模 + 选板）：板观测 -> 车心/偏航估计 -> 前推 -> 预测 4 块板 -> 选正对的板
                  -> 弹道解算 -> ShotSolution。
"""
from __future__ import annotations

from typing import List

import numpy as np

from config import cfg
from core.bus import PublicMessages, debug_plot, public_bus
from core.bus.dataflow import Prediction, ShotSolution
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker
from custom.components.my_ballistic import BallisticSolver
from custom.components.my_selection import pick_facing_plate
from custom.components.my_vehicle import CarStateEstimator, VehicleModel


@register_tracker("yours")
class YourTracker(Tracker):
    description = "我的方案：车辆模型 + 车心/偏航估计 + 选板 + 弹道解算"

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()
        self.ballistic = BallisticSolver()
        self.fire_delay = float(cfg.sim.bullet.fire_delay)
        self._models = {}
        self.car = None
        self.last_delay = 0.0

    # ---------------------------------------------------------------- 工具
    def _model_for(self, entity_type):
        """机器人用车辆模型；前哨站/符暂不支持（返回 None 走兜底）。"""
        if entity_type in (EntityType.Outpost, EntityType.Rune):
            return None
        model = self._models.get(entity_type)
        if model is None:
            model = VehicleModel(entity_type)
            self._models[entity_type] = model
        return model

    def _pick_armor(self, obs, model):
        """关联：多块可见板里，挑"反推车心"离当前估计最近的那块。"""
        armors = obs.obs_armors
        if len(armors) == 1 or self.car is None or not self.car.ready:
            return armors[0]
        best, best_d = armors[0], 1e9
        for a in armors:
            if self._model_for(a.entity_type) is not model:
                continue
            p = np.asarray(a.rel_pos, float)
            psi = float(a.rel_rpy[2])
            parity = 0 if p[2] < 0.0 else 1
            center = model.center_from_plate(p, psi, parity)
            d = float(np.linalg.norm(center - self.car.center))
            if d < best_d:
                best, best_d = a, d
        return best

    def _muzzle_rel(self, self_state):
        muzzle = np.asarray(self_state.muzzle.pos, float)
        if self.frame == "G":
            muzzle = muzzle - np.asarray(self_state.gimbal.pos, float)
        return muzzle

    def _publish(self, yaw, pitch_up, obs, armor, aim, target_type, plates=None):
        armors = [aim] if plates is None else [aim] + [p for p, _a in plates]
        pred = Prediction(
            target_type=target_type,
            center=np.asarray(aim, float).copy(),
            armors=[np.asarray(p, float).copy() for p in armors],
            timestamp=obs.timestamp,
            is_tracking=True,
        )
        public_bus().publish(PublicMessages.CONTROL, ShotSolution(
            yaw=float(yaw), pitch=float(pitch_up), yaw_rate=0.0, pitch_rate=0.0,
            fire=True, fire_mode="auto", timestamp=obs.timestamp))
        return pred

    # ---------------------------------------------------------------- 主入口
    def reset(self) -> None:
        self.car = None
        self.last_delay = 0.0

    def step(self, obs, self_state) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        muzzle = self._muzzle_rel(self_state)

        # ---- 兜底：前哨站/符 ----
        armor0 = obs.obs_armors[0]
        model = self._model_for(armor0.entity_type)
        if model is None:
            return self._fallback(obs, armor0, muzzle)

        # ---- 关联 + 车心/偏航估计 ----
        armor = self._pick_armor(obs, model)
        if self.car is None or self.car.model is not model:
            self.car = CarStateEstimator(model)
        ps = np.asarray(armor.rel_pos, float)
        if not self.car.update(ps, float(armor.rel_rpy[2]), obs.timestamp):
            return []

        target_type = self._target_type(armor.entity_type)

        # ---- 观测曲线的角度（当前观测板）----
        sol_obs = self.ballistic.solve(ps, muzzle)
        if sol_obs is None:
            return []
        yaw_obs, pitch_obs, fly0 = sol_obs

        # ---- 前推 -> 预测 4 块板 -> 选正对的板 ----
        tau = fly0 + self.fire_delay
        plates = self.car.predict_plates(tau)
        aim, _ang, _score = pick_facing_plate(plates)
        if aim is None:
            return []

        sol = self.ballistic.solve(aim, muzzle)
        if sol is None:
            sol = (yaw_obs, pitch_obs, fly0)
        yaw, pitch_up, fly = sol
        self.last_delay = float(fly + self.fire_delay)

        debug_plot(obs_yaw=float(yaw_obs), obs_pitch=float(pitch_obs),
                   pred_yaw=float(yaw), pred_pitch=float(pitch_up))

        return [self._publish(yaw, pitch_up, obs, armor, aim,
                             target_type, plates)]

    # ---------------------------------------------------------------- 兜底
    def _fallback(self, obs, armor, muzzle):
        aim = np.asarray(armor.rel_pos, float)
        sol = self.ballistic.solve(aim, muzzle)
        if sol is None:
            return []
        yaw, pitch_up, _fly = sol
        target_type = self._target_type(armor.entity_type)
        debug_plot(obs_yaw=float(yaw), obs_pitch=float(pitch_up),
                   pred_yaw=float(yaw), pred_pitch=float(pitch_up))
        return [self._publish(yaw, pitch_up, obs, armor, aim, target_type)]

    @staticmethod
    def _target_type(entity_type) -> TargetType:
        if entity_type == EntityType.Rune:
            return TargetType.RUNE
        if entity_type == EntityType.Outpost:
            return TargetType.OUTPOST
        return TargetType.ROBOT