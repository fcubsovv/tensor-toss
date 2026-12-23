"""Статистика окна покоя и детектор покоя для ZARU/калибровки."""

import math
from collections import deque

from .math3d import Vec3
from .noise import G0, REST_GYRO_MAX_RAD_S, NoiseLimits

WINDOW_S = 0.5
# Разрыв длиннее этого начинает новое окно (например, после обрыва связи).
MAX_GAP_S = 0.25


class SampleWindow:
    """Окно фиксированной длительности со статистикой за O(1) и проверкой покоя."""

    def __init__(self, odr_hz: float, limits: NoiseLimits):
        self.maxlen = max(1, int(round(odr_hz * WINDOW_S)))
        self._limits = limits
        self._items = deque()
        self._sum_a = [0.0, 0.0, 0.0]
        self._sum_g = [0.0, 0.0, 0.0]
        self._sum_aa = [0.0, 0.0, 0.0]
        self._sum_gg = [0.0, 0.0, 0.0]

    def clear(self) -> None:
        self._items.clear()
        for i in range(3):
            self._sum_a[i] = self._sum_aa[i] = 0.0
            self._sum_g[i] = self._sum_gg[i] = 0.0

    def _accumulate(self, item, sign: float) -> None:
        for i in range(3):
            a = item[i]
            g = item[3 + i]
            self._sum_a[i] += sign * a
            self._sum_aa[i] += sign * a * a
            self._sum_g[i] += sign * g
            self._sum_gg[i] += sign * g * g

    def add(self, acc: Vec3, gyro: Vec3) -> None:
        if len(self._items) == self.maxlen:
            self._accumulate(self._items.popleft(), -1.0)
        item = (acc.x, acc.y, acc.z, gyro.x, gyro.y, gyro.z)
        self._items.append(item)
        self._accumulate(item, 1.0)

    @property
    def count(self) -> int:
        return len(self._items)

    @property
    def full(self) -> bool:
        return len(self._items) >= self.maxlen

    def mean_acc(self) -> Vec3:
        n = len(self._items)
        return Vec3(
            self._sum_a[0] / n,
            self._sum_a[1] / n,
            self._sum_a[2] / n,
        )

    def mean_gyro(self) -> Vec3:
        n = len(self._items)
        return Vec3(
            self._sum_g[0] / n,
            self._sum_g[1] / n,
            self._sum_g[2] / n,
        )

    def _max_std(self, sums, sumsq) -> float:
        n = len(self._items)
        best = 0.0
        for i in range(3):
            mean = sums[i] / n
            var = max(0.0, sumsq[i] / n - mean * mean)
            best = max(best, math.sqrt(var))
        return best

    def std_acc(self) -> float:
        return self._max_std(self._sum_a, self._sum_aa)

    def std_gyro(self) -> float:
        return self._max_std(self._sum_g, self._sum_gg)

    @property
    def steady(self) -> bool:
        """True, когда разброс отсчётов согласуется с шумом датчика."""
        if self.count < 2:
            return False
        return (
            self.std_gyro() <= self._limits.rest_gyro_std
            and self.std_acc() <= self._limits.rest_acc_std
        )

    def is_resting(self, gyro_bias: Vec3, acc_bias: Vec3) -> bool:
        if not self.full or not self.steady:
            return False
        if abs(self.mean_gyro() - gyro_bias) > REST_GYRO_MAX_RAD_S:
            return False
        a = self.mean_acc() - acc_bias
        return abs(abs(a) - G0) <= self._limits.acc_gate
