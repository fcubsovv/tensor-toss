"""Общие численные примитивы для identification и experiment."""
from __future__ import annotations

import numpy as np

DEFAULT_SAVGOL_TIME_S = 0.04
MIN_SAVGOL_WINDOW = 5


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Полуинтервалы [start, end) непрерывных True-серий."""
    mask = np.asarray(mask, bool)
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [
        (int(edges[k]), int(edges[k + 1]))
        for k in range(0, len(edges), 2)
    ]


def odd_window(
    t: np.ndarray,
    time_s: float = DEFAULT_SAVGOL_TIME_S,
    *,
    minimum: int = MIN_SAVGOL_WINDOW,
) -> int:
    """Нечётная ширина окна Савицкого–Голея по времени записи."""
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("time step must be positive")
    window = max(int(minimum), int(round(float(time_s) / dt)))
    if window % 2 == 0:
        window -= 1
    return max(window, int(minimum))


def rms(values: np.ndarray) -> float:
    """Среднеквадратичное значение элементов массива."""
    return float(np.sqrt(np.mean(np.square(np.asarray(values, float)))))
