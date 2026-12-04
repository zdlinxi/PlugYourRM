# custom/components/my_ekf.py
"""自写 EKF：匀速直线（CV）模型，状态 [x, y, z, vx, vy, vz]。

状态:  x = [px, py, pz, vx, vy, vz]
过程:  p_k = p_{k-1} + v * dt,  v_k = v_{k-1}   （dt 取自观测时间戳）
观测:  z = p                                  （obs.armors[0].rel_pos）

两条保护（针对"同一辆车换了块装甲板"）：
    - max_jump: 相邻观测位置跳变过大 -> 视为换板，重定位但保留速度
    - gate_chi2 + n_gated_max: 马氏门限拒野值；连续被拒太多 -> 判定跟丢，
      用最新观测重定位（同样保留速度），避免滤波器锁在旧板上越漂越远
"""
from __future__ import annotations

import numpy as np


class ConstantVelocityEKF:
    def __init__(self, *, sigma_p=0.02, sigma_a=2.0,
                 sigma_p0=0.05, sigma_v0=3.0,
                 max_jump=0.25, max_dt=0.2,
                 gate_chi2=25.0, n_gated_max=5):
        self.sigma_p = float(sigma_p)
        self.sigma_a = float(sigma_a)
        self.sigma_p0 = float(sigma_p0)
        self.sigma_v0 = float(sigma_v0)
        self.max_jump = float(max_jump)
        self.max_dt = float(max_dt)
        self.gate_chi2 = float(gate_chi2)
        self.n_gated_max = int(n_gated_max)
        self._I3 = np.eye(3)
        self.gated = 0        # 累计被拒野值数
        self.resets = 0       # 累计重定位次数
        self.reset()

    # ---------------------------------------------------------------- 状态
    def reset(self) -> None:
        self.x = np.zeros(6)
        self.P = np.eye(6)
        self.t = None
        self.ready = False
        self.gated = 0
        self.resets = 0
        self._n_gated = 0     # 连续被拒计数

    @property
    def pos(self):
        return self.x[:3].copy()

    @property
    def vel(self):
        return self.x[3:].copy()

    # ---------------------------------------------------------------- 主入口
    def update(self, pos, t):
        """喂一帧观测 -> (位置估计, 速度估计, 本帧是否用了新观测)。"""
        pos = np.asarray(pos, float)
        t = float(t)

        if not self.ready:
            self._reinit(pos, t, keep_vel=False)
            return self.pos, self.vel, True

        dt = t - self.t
        if dt <= 1e-9:                       # 同一 timestamp 的重复 tick
            return self.pos, self.vel, False

        if dt > self.max_dt:                 # 观测断太久
            self._reinit(pos, t, keep_vel=True)
            return self.pos, self.vel, True

        if float(np.linalg.norm(pos - self.x[:3])) > self.max_jump:
            self._reinit(pos, t, keep_vel=True)   # 换了一块板
            return self.pos, self.vel, True

        self._predict(dt)
        accepted = self._correct(pos)
        self.t = t
        if accepted:
            self._n_gated = 0
        else:
            self._n_gated += 1
            if self._n_gated >= self.n_gated_max:     # 连续跟丢 -> 重新锁定
                self._reinit(pos, t, keep_vel=True)
        return self.pos, self.vel, True

    # ---------------------------------------------------------------- 内部
    def _reinit(self, pos, t, *, keep_vel):
        vel = self.x[3:].copy() if (keep_vel and self.ready) else np.zeros(3)
        self.x = np.zeros(6)
        self.x[:3] = pos
        self.x[3:] = vel
        self.P = np.diag(np.r_[
            np.full(3, self.sigma_p0 ** 2),
            np.full(3, self.sigma_v0 ** 2),
        ])
        self.t = t
        self.ready = True
        self._n_gated = 0
        self.resets += 1

    def _predict(self, dt):
        F = np.eye(6)
        F[:3, 3:] = self._I3 * dt
        self.x = F @ self.x

        q = self.sigma_a ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = np.zeros((6, 6))
        Q[:3, :3] = self._I3 * (dt4 / 4.0) * q
        Q[:3, 3:] = self._I3 * (dt3 / 2.0) * q
        Q[3:, :3] = self._I3 * (dt3 / 2.0) * q
        Q[3:, 3:] = self._I3 * dt2 * q
        self.P = F @ self.P @ F.T + Q

    def _correct(self, z):
        """返回是否接受了这次观测。"""
        H = np.zeros((3, 6))
        H[:, :3] = self._I3
        R = self._I3 * self.sigma_p ** 2

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)

        if self.gate_chi2 > 0.0 and float(y @ S_inv @ y) > self.gate_chi2:
            self.gated += 1
            return False

        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True