"""Stationary-window statistics and rest detection for ZARU/calibration."""

import math
from collections import deque

from .math3d import Vec3
from .noise import G0, REST_GYRO_MAX_RAD_S, NoiseLimits

WINDOW_S = 0.5
# A gap longer than this starts a fresh window (e.g. after a dropped link).
MAX_GAP_S = 0.25


class SampleWindow:
    """Fixed-duration window with O(1) means and standard deviations."""

    def __init__(self, maxlen: int):
        self.maxlen = max(1, maxlen)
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


class RestDetector:
    """Half-second window with quiet-window and rest checks."""

    def __init__(self, odr_hz: float, limits: NoiseLimits):
        self._window = SampleWindow(int(round(odr_hz * WINDOW_S)))
        self._limits = limits

    @property
    def has_samples(self) -> bool:
        return self._window.count > 0

    @property
    def steady(self) -> bool:
        """True when sample spread is consistent with sensor noise."""
        w = self._window
        if w.count < 2:
            return False
        return (
            w.std_gyro() <= self._limits.rest_gyro_std
            and w.std_acc() <= self._limits.rest_acc_std
        )

    @property
    def mean_acc(self) -> Vec3:
        return self._window.mean_acc()

    @property
    def mean_gyro(self) -> Vec3:
        return self._window.mean_gyro()

    def add(self, acc: Vec3, gyro: Vec3) -> None:
        self._window.add(acc, gyro)

    def clear(self) -> None:
        self._window.clear()

    def is_resting(self, gyro_bias: Vec3, acc_bias: Vec3) -> bool:
        w = self._window
        if not w.full or not self.steady:
            return False
        if abs(w.mean_gyro() - gyro_bias) > REST_GYRO_MAX_RAD_S:
            return False
        a = w.mean_acc() - acc_bias
        return abs(abs(a) - G0) <= self._limits.acc_gate
