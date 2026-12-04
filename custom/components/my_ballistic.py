# custom/schemes/your_scheme/your_ballistic.py
"""自写弹道解算：瞄准点 + 枪口位置 -> 云台 yaw / pitch / 飞行时间。

物理模型与 core/entities/rigids/bullet.py 一致（重力 + 二次阻力）：
    a = -k·|v|·v + (0, 0, -g),   k = 0.5·rho·A·Cd / m
正问题前向积分；反问题对发射角二分（打靶法）。
积分步长取 1/sim_fps，与仿真自身的弹丸积分一致。
"""
from __future__ import annotations

import math

from config import cfg


class BallisticSolver:
    def __init__(self):
        spec = cfg.bullet._17mm
        self.speed = float(spec.speed)
        self.gravity = float(cfg.sim.gravity)
        area = math.pi * (float(spec.caliber) / 2.0) ** 2
        self.k = (0.5 * float(cfg.sim.air_density) * area
                  * float(spec.drag_cd) / float(spec.mass))
        self.dt = 1.0 / float(getattr(cfg.sim, "sim_fps", 200.0))
        self.max_t = 3.0

    # ---------------------------------------------------------------- 正演
    def shoot(self, pitch, x_target):
        """给定发射俯仰角，返回弹道在水平距离 x_target 处的高度与飞行时间。"""
        vx = self.speed * math.cos(pitch)
        vz = self.speed * math.sin(pitch)
        x = z = t = 0.0
        dt = self.dt
        while t < self.max_t:
            sp = math.hypot(vx, vz)
            vx += (-self.k * sp * vx) * dt
            vz += (-self.k * sp * vz - self.gravity) * dt
            nx = x + vx * dt
            nz = z + vz * dt
            if nx >= x_target:
                frac = (x_target - x) / (nx - x) if nx > x else 0.0
                return z + frac * (nz - z), t + frac * dt
            x, z, t = nx, nz, t + dt
        return None, None

    # ---------------------------------------------------------------- 反解
    def solve_pitch(self, x_target, dz):
        """二分打靶：找发射角，使弹道在 x_target 处高度正好等于 dz。"""
        geo = math.atan2(dz, x_target)
        if x_target < 1e-6:
            return geo
        lo = geo - math.radians(1.0)          # 保证 f(lo) < 0
        hi = lo + math.radians(30.0)          # 保证 f(hi) > 0
        z_lo, _ = self.shoot(lo, x_target)
        z_hi, _ = self.shoot(hi, x_target)
        if z_lo is None or z_hi is None or (z_lo - dz) * (z_hi - dz) > 0.0:
            return geo                        # 括号失败 -> 退化为几何视线角
        for _ in range(24):                   # 30° / 2^24，远超精度需求
            mid = 0.5 * (lo + hi)
            z_mid, _ = self.shoot(mid, x_target)
            if z_mid is None or z_mid < dz:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # ---------------------------------------------------------------- 完整解
    def solve(self, aim_rel, muzzle_rel):
        """瞄准点、枪口在同一表达系下 -> (yaw, pitch_up, fly_time)；无解返回 None。"""
        dx = float(aim_rel[0]) - float(muzzle_rel[0])
        dy = float(aim_rel[1]) - float(muzzle_rel[1])
        dz = float(aim_rel[2]) - float(muzzle_rel[2])
        x_h = math.hypot(dx, dy)
        if x_h < 1e-6:
            return None
        yaw = math.atan2(dy, dx)
        pitch = self.solve_pitch(x_h, dz)
        _z, fly = self.shoot(pitch, x_h)
        if fly is None:
            return None
        return yaw, float(pitch), float(fly)