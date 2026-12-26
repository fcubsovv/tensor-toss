"""Окно синхронизированных отсчётов датчиков (данные без алгоритмов)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_FLIGHT_SAMPLES = 5


@dataclass(frozen=True)
class Flight:
    """Окно свободного полёта: t (N,), gyro и acc (M, N, 3) в осях датчиков."""

    t: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray
    sensor_ids: tuple[int, ...] | None = None

    def __post_init__(self):
        t = np.asarray(self.t, float)
        gyro = np.asarray(self.gyro, float)
        acc = np.asarray(self.acc, float)
        if t.ndim != 1:
            raise ValueError("t must have shape (N,)")
        if gyro.ndim != 3 or gyro.shape[2] != 3 or acc.shape != gyro.shape:
            raise ValueError("gyro and acc must have shape (M, N, 3)")
        if gyro.shape[1] != len(t):
            raise ValueError("time and samples have different lengths")
        ids = self.sensor_ids
        if ids is not None:
            ids = tuple(int(x) for x in ids)
            if len(ids) != gyro.shape[0]:
                raise ValueError("sensor_ids must match the number of sensors")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "gyro", gyro)
        object.__setattr__(self, "acc", acc)
        object.__setattr__(self, "sensor_ids", ids)

    @property
    def n_sensors(self) -> int:
        return self.gyro.shape[0]

    def between(self, start: float, end: float) -> "Flight":
        """Окно полёта [start, end] по времени t, с."""
        mask = (self.t >= start) & (self.t <= end)
        if np.count_nonzero(mask) < MIN_FLIGHT_SAMPLES:
            raise ValueError("window has fewer than 5 samples")
        return Flight(
            self.t[mask],
            self.gyro[:, mask, :],
            self.acc[:, mask, :],
            self.sensor_ids,
        )
