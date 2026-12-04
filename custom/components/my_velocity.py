# custom/components/my_velocity.py
"""自写速度估计：滑动窗口一阶最小二乘（匀速直线模型）。

为什么不用相邻两帧差分：
    sigma_v ~= sqrt(2)*sigma_p/dt，sensor_fps=50 时 dt=20ms，
    位置噪声 1cm 就变成 0.7 m/s 的速度噪声，比靶车速度还大。
    最小二乘用 N 帧一起拟合，把噪声摊薄。

为什么在 G 系里直接对 rel_pos 求导就够了：
    G 系原点随云台平动、轴向与世界一致，
    d(rel_pos)/dt = v_target - v_self，
    恰好就是"延迟后目标相对枪口的位置"需要的那项。
"""
from __future__ import annotations

from collections import deque

import numpy as np


class WindowVelocityEstimator:
    def __init__(self, window: int = 6, max_jump: float = 0.6):
        self.window = int(window)
        self.max_jump = float(max_jump)
        self._t = deque(maxlen=self.window)
        self._p = deque(maxlen=self.window)
        self.vel = np.zeros(3)

    def reset(self) -> None:
        self._t.clear()
        self._p.clear()
        self.vel = np.zeros(3)

    def update(self, pos, t):
        """新观测到达时调用 -> (速度估计, 本次是否真的更新了)。"""
        pos = np.asarray(pos, float)
        t = float(t)

        if self._t and (t - self._t[-1]) <= 1e-6:
            return self.vel, False              # 同一帧的重复 tick

        if self._p and float(np.linalg.norm(pos - self._p[-1])) > self.max_jump:
            self.reset()                        # 位置突变：换了一块板

        self._t.append(t)
        self._p.append(pos)
        if len(self._t) < 3:
            return self.vel, False

        ts = np.asarray(self._t, float)
        ps = np.stack(list(self._p))
        ts = ts - ts.mean()
        denom = float(ts @ ts)
        if denom < 1e-12:
            return self.vel, False
        self.vel = (ts @ (ps - ps.mean(axis=0))) / denom
        return self.vel, True