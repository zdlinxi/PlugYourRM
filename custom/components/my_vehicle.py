# custom/components/my_vehicle.py
"""车辆模型 + 车心/偏航估计（M3 建模层）。

几何来自 core/entities/rigids/chassis.py：
    4 块板，安装角 i*90°
    半径 r_i = length/2 (i 偶) 或 width/2 (i 奇)
    高度 dz_i = low_height - ref_z (i 偶) 或 high_height - ref_z (i 奇)
    板法向水平角 psi = 车体偏航 + i*90°
    车心 = 板位置 - r_i*[cos psi, sin psi, 0] - [0, 0, dz_i]

奇偶歧义：只看到一块板时无法知道它属于 length 轴还是 width 轴（半径差 5cm、
高度差 5cm）。做法：按"槽位标号"累积观测 z 均值，几帧后判定奇偶，避免单帧误判。
"""
from __future__ import annotations

import math

import numpy as np

from config import cfg
from core.entities.property.entity_types import EntityType
from custom.components.my_ekf import ConstantVelocityEKF

_SLOT = math.pi / 2.0
_MAX_CENTER_JUMP = 0.5      # 车心观测突变 -> 换目标，重初始化
_MAX_DT = 0.2


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class VehicleModel:
    """纯几何：车心 <-> 装甲板。"""

    def __init__(self, entity_type=EntityType.Infantry):
        name = EntityType.get_name(entity_type)
        c = cfg.robot[name]
        self.count = int(c.armor_count)
        self.length = float(c.length)
        self.width = float(c.width)
        self.low = float(c.low_height)
        self.high = float(c.high_height)
        self.ref_z = (self.low + self.high) / 2.0

    def radius(self, parity):
        return self.length / 2.0 if parity == 0 else self.width / 2.0

    def dz(self, parity):
        return (self.low if parity == 0 else self.high) - self.ref_z

    def center_from_plate(self, plate_pos, psi, parity):
        r = self.radius(parity)
        dz = self.dz(parity)
        return np.array([plate_pos[0] - r * math.cos(psi),
                         plate_pos[1] - r * math.sin(psi),
                         plate_pos[2] - dz])

    def plate_from_center(self, center, yaw, slot, parity):
        ang = yaw + slot * _SLOT
        r = self.radius(parity)
        return np.array([center[0] + r * math.cos(ang),
                         center[1] + r * math.sin(ang),
                         center[2] + self.dz(parity)]), ang


class CarStateEstimator:
    """车心 EKF(CV) + 偏航 KF(2 状态) + 槽位跟踪 + 奇偶学习。"""

    def __init__(self, model, sigma_psi=0.05, sigma_alpha=5.0):
        self.model = model
        self.center_ekf = ConstantVelocityEKF(sigma_p=0.02, sigma_a=2.0)
        self.sigma_psi = float(sigma_psi)
        self.sigma_alpha = float(sigma_alpha)
        self.reset()

    def reset(self):
        self.center_ekf.reset()
        self.yaw = None
        self.omega = 0.0
        self.P = np.diag([0.1 ** 2, 3.0 ** 2])
        self.t = None
        self.slot = 0
        self.ready = False
        self._z_sum = {}
        self._z_cnt = {}
        self._parity = {}

    # ---------------------------------------------------------------- 内部
    def _parity_of(self, slot):
        return self._parity.get(slot, slot % 2)

    def _observe_z(self, slot, z):
        self._z_sum[slot] = self._z_sum.get(slot, 0.0) + float(z)
        self._z_cnt[slot] = self._z_cnt.get(slot, 0) + 1
        if self._z_cnt[slot] >= 3:          # 攒够 3 帧再定奇偶，抗单帧噪声
            self._parity[slot] = 0 if (self._z_sum[slot] / self._z_cnt[slot]) < 0 else 1

    def _slot_from(self, psi, yaw_ref):
        return min(range(self.model.count),
                   key=lambda i: abs(wrap(psi - yaw_ref - i * _SLOT)))

    def _center_obs(self, plate_pos, psi, slot):
        return self.model.center_from_plate(
            plate_pos, psi, self._parity_of(slot))

    # ---------------------------------------------------------------- 主入口
    def update(self, plate_pos, psi, t):
        plate_pos = np.asarray(plate_pos, float)
        psi = float(psi)
        t = float(t)

        if not self.ready:
            self.yaw = psi
            self.slot = self._slot_from(psi, self.yaw)
            self.yaw -= self.slot * _SLOT
            self.t = t
            self._observe_z(self.slot, plate_pos[2])
            self.center_ekf.update(
                self._center_obs(plate_pos, psi, self.slot), t)
            self.ready = True
            return True

        dt = t - self.t
        if dt <= 1e-9:                       # 同一帧重复 tick
            return False
        if dt > _MAX_DT:
            self.reset()
            return self.update(plate_pos, psi, t)

        yaw_pred = self.yaw + self.omega * dt
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.sigma_alpha ** 2
        Q = q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                          [dt ** 3 / 2.0, dt ** 2]])
        self.P = F @ self.P @ F.T + Q

        slot = self._slot_from(psi, yaw_pred)
        y = wrap(psi - slot * _SLOT - yaw_pred)
        S = self.P[0, 0] + self.sigma_psi ** 2
        K = self.P[:, 0] / S
        self.yaw = yaw_pred + float(K[0]) * y
        self.omega = self.omega + float(K[1]) * y
        self.P = (np.eye(2) - np.outer(K, [1.0, 0.0])) @ self.P

        center_obs = self._center_obs(plate_pos, psi, slot)
        if float(np.linalg.norm(center_obs - self.center_ekf.pos)) > _MAX_CENTER_JUMP:
            self.reset()
            return self.update(plate_pos, psi, t)

        self._observe_z(slot, plate_pos[2])
        self.center_ekf.update(center_obs, t)
        self.slot = slot
        self.t = t
        return True

    # ---------------------------------------------------------------- 预测
    def predict(self, tau):
        center = self.center_ekf.pos + self.center_ekf.vel * tau
        return center, self.yaw + self.omega * tau

    def predict_plates(self, tau):
        """前推到 t+tau，返回 4 块板的 [(位置, 法向水平角), ...]。"""
        center, yaw = self.predict(tau)
        out = []
        for slot in range(self.model.count):
            pos, ang = self.model.plate_from_center(
                center, yaw, slot, self._parity_of(slot))
            out.append((pos, ang))
        return out

    @property
    def center(self):
        return self.center_ekf.pos

    @property
    def vel(self):
        return self.center_ekf.vel