# custom/schemes/your_scheme/your_tracker.py
"""我的跟踪器：一帧观测进，一帧预测出。

M3：板观测 -> 车心/偏航估计 -> 前推 -> 预测 4 块板 -> 选正对的板
   -> 弹道解算 -> 视线角速度前馈 -> 火控判断 -> ShotSolution。
"""
from __future__ import annotations

import math
from typing import List

import numpy as np

from config import cfg
from core.bus import PublicMessages, debug_plot, debug_text, public_bus
from core.bus.dataflow import Prediction, ShotSolution
from core.entities.property.entity_types import EntityType, TargetType
from core.interfaces.tracker import Tracker, register_tracker
from custom.components.my_ballistic import BallisticSolver
from custom.components.my_fire_control import decide_fire
from custom.components.my_selection import pick_facing_plate
from custom.components.my_vehicle import CarStateEstimator, VehicleModel


@register_tracker("yours")
class YourTracker(Tracker):
    description = "我的方案：车辆模型 + 车心/偏航估计 + 选板 + 前馈 + 火控"

    # ---- 火控阈值（调参就改这三个）----
    FACING_MIN_COS = 0.5      # 板法向与视线余弦下限：0.5≈±60°，0.7≈±45°
    AIM_TOL_DEG = 3.0         # 云台到位容差（度）
    RATE_MAX_RAD = 3.0        # 瞄点角速度上限（rad/s），超了不打

    def __init__(self):
        self.frame = str(cfg.sim.frame).upper()
        self.ballistic = BallisticSolver()
        self.fire_delay = float(cfg.sim.bullet.fire_delay)
        self._models = {}
        self.car = None
        self.last_delay = 0.0
        self._last_reason = None

    # ---------------------------------------------------------------- 工具
    def _model_for(self, entity_type):
        if entity_type in (EntityType.Outpost, EntityType.Rune):
            return None
        model = self._models.get(entity_type)
        if model is None:
            model = VehicleModel(entity_type)
            self._models[entity_type] = model
        return model

    def _pick_armor(self, obs, model):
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

    def _report_hold(self, reason):
        if reason != self._last_reason and reason != "ok":
            debug_text(f"hold: {reason}", color=(255, 160, 0))
        self._last_reason = reason

    def _publish(self, yaw, pitch_up, yaw_rate, pitch_rate, obs, aim,
                 target_type, plates=None, fire=True):
        armors = [np.asarray(aim, float).copy()]
        for p, _ang in (plates or ()):
            if float(np.linalg.norm(np.asarray(p, float) - aim)) > 1e-9:
                armors.append(np.asarray(p, float).copy())

        pred = Prediction(
            target_type=target_type,
            center=np.asarray(aim, float).copy(),
            armors=armors,
            timestamp=obs.timestamp,
            is_tracking=True,
            aim_rate=np.array([float(yaw_rate), float(pitch_rate)]),
        )
        public_bus().publish(PublicMessages.CONTROL, ShotSolution(
            yaw=float(yaw),
            pitch=float(pitch_up),
            yaw_rate=float(yaw_rate),      # 视线角速度前馈：治伺服滞后
            pitch_rate=float(pitch_rate),
            fire=bool(fire),
            fire_mode="auto",
            timestamp=obs.timestamp,
        ))
        return pred

    @staticmethod
    def _target_type(entity_type) -> TargetType:
        if entity_type == EntityType.Rune:
            return TargetType.RUNE
        if entity_type == EntityType.Outpost:
            return TargetType.OUTPOST
        return TargetType.ROBOT

    # ---------------------------------------------------------------- 视线角速度
    @staticmethod
    def _line_rate(aim, muzzle, plate_vel):
        """瞄点视线（枪口 -> 瞄点）的角速度 (yaw_rate, pitch_rate)，rad/s。"""
        d = np.asarray(aim, float) - np.asarray(muzzle, float)
        v = np.asarray(plate_vel, float)
        h2 = d[0] ** 2 + d[1] ** 2
        if h2 < 1e-12:
            return 0.0, 0.0
        h = math.sqrt(h2)
        yaw_rate = (d[0] * v[1] - d[1] * v[0]) / h2
        h_dot = (d[0] * v[0] + d[1] * v[1]) / h
        den = h2 + d[2] ** 2
        pitch_rate = (v[2] * h - d[2] * h_dot) / den if den > 1e-12 else 0.0
        return float(yaw_rate), float(pitch_rate)

    # ---------------------------------------------------------------- 生命周期
    def reset(self) -> None:
        self.car = None
        self.last_delay = 0.0
        self._last_reason = None

    # ---------------------------------------------------------------- 主入口
    def step(self, obs, self_state) -> List[Prediction]:
        if obs is None or not obs.obs_armors:
            return []

        muzzle = self._muzzle_rel(self_state)

        # ---- 兜底：前哨站 / 能量机关 ----
        armor0 = obs.obs_armors[0]
        model = self._model_for(armor0.entity_type)
        if model is None:
            return self._fallback(obs, armor0, self_state, muzzle)

        # ---- 关联 + 车心/偏航估计 ----
        armor = self._pick_armor(obs, model)
        if self.car is None or self.car.model is not model:
            self.car = CarStateEstimator(model)
        plate_pos = np.asarray(armor.rel_pos, float)
        psi = float(armor.rel_rpy[2])
        new_obs = self.car.update(plate_pos, psi, obs.timestamp)
        if not self.car.ready:
            return []

        target_type = self._target_type(armor.entity_type)

        # ---- 观测角度（曲线面板 obs）----
        sol_obs = self.ballistic.solve(plate_pos, muzzle)
        if sol_obs is None:
            return []
        yaw_obs, pitch_obs, fly0 = sol_obs

        # ---- 前推 -> 预测 4 块板 -> 选正对的板 ----
        tau = float(fly0) + self.fire_delay
        plates = self.car.predict_plates(tau)
        aim, ang_sel, _score = pick_facing_plate(plates)
        if aim is None:
            return []

        # ---- 弹道解算 ----
        sol = self.ballistic.solve(aim, muzzle)
        if sol is None:
            return []
        yaw, pitch_up, fly = sol
        self.last_delay = float(fly + self.fire_delay)

        # ---- 前馈：瞄点（选中板在命中时刻）的视线角速度 ----
        center_pred, _yaw_pred = self.car.predict(tau)
        omega = float(getattr(self.car, "omega", 0.0))
        r_vec = np.asarray(aim, float) - center_pred
        plate_vel = np.asarray(self.car.vel, float) + np.array(
            [-omega * r_vec[1], omega * r_vec[0], 0.0])
        yaw_rate, pitch_rate = self._line_rate(aim, muzzle, plate_vel)

        # ---- 火控 ----
        fire, reason = decide_fire(
            target_type=target_type,
            plate_pos=aim,
            normal_angle=ang_sel,
            yaw=yaw,
            pitch_up=pitch_up,
            self_state=self_state,
            lit=bool(armor.lit),
            yaw_rate=yaw_rate,
            pitch_rate=pitch_rate,
            facing_min_cos=self.FACING_MIN_COS,
            aim_tol_deg=self.AIM_TOL_DEG,
            rate_max_rad=self.RATE_MAX_RAD,
        )
        if new_obs:
            self._report_hold(reason)

        debug_plot(obs_yaw=float(yaw_obs), obs_pitch=float(pitch_obs),
                   pred_yaw=float(yaw), pred_pitch=float(pitch_up))

        # 每个 tick 都发，避免云台在传感器帧之间拿到旧指令
        return [self._publish(yaw, pitch_up, yaw_rate, pitch_rate, obs, aim,
                              target_type, plates, fire=fire)]

    # ---------------------------------------------------------------- 兜底
    def _fallback(self, obs, armor, self_state, muzzle):
        """前哨站 / 能量机关：无车辆模型，直接瞄当前观测板。"""
        aim = np.asarray(armor.rel_pos, float)
        sol = self.ballistic.solve(aim, muzzle)
        if sol is None:
            return []
        yaw, pitch_up, _fly = sol
        target_type = self._target_type(armor.entity_type)

        fire, reason = decide_fire(
            target_type=target_type,
            plate_pos=aim,
            normal_angle=float(armor.rel_rpy[2]),
            yaw=yaw,
            pitch_up=pitch_up,
            self_state=self_state,
            lit=bool(armor.lit),
            facing_min_cos=self.FACING_MIN_COS,
            aim_tol_deg=self.AIM_TOL_DEG,
            rate_max_rad=self.RATE_MAX_RAD,
        )
        self._report_hold(reason)

        debug_plot(obs_yaw=float(yaw), obs_pitch=float(pitch_up),
                   pred_yaw=float(yaw), pred_pitch=float(pitch_up))

        return [self._publish(yaw, pitch_up, 0.0, 0.0, obs, aim,
                              target_type, fire=fire)]