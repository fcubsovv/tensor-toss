"""Чтение длинного CSV, который пишет host/tensor_toss (`--csv`), в Flight."""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from .flight import Flight

_COLUMNS = ("ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s")


def load_host_csv(path: str, *, fs: float | None = None) -> Flight:
    """Прочитать CSV формата t_us,sensor,ax_m_s2,... и привести датчики к общей сетке.

    Датчики могут иметь разные метки времени; каналы линейно интерполируются
    на общую равномерную сетку в перекрытии интервалов. fs по умолчанию —
    медианный шаг по всем датчикам.
    """
    rows: dict[int, list[list[float]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ("t_us", "sensor", *_COLUMNS)
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in required):
            raise ValueError("not a host CSV: missing required columns")
        for row in reader:
            try:
                sid = int(row["sensor"])
                values = [float(row[c]) for c in _COLUMNS]
            except (TypeError, ValueError):
                continue
            rows[sid].append([float(row["t_us"]), *values])

    if not rows:
        raise ValueError("host CSV has no numeric samples")

    t0_us = min(min(item[0] for item in data) for data in rows.values())
    channels = {}
    for sid, data in rows.items():
        arr = np.asarray(data, float)
        arr = arr[np.argsort(arr[:, 0])]
        _, index = np.unique(arr[:, 0], return_index=True)
        arr = arr[index]
        t = (arr[:, 0] - t0_us) * 1e-6
        channels[sid] = (t, arr[:, 1:4], arr[:, 4:7])

    if fs is None:
        steps = [np.median(np.diff(t)) for t, _, _ in channels.values() if len(t) > 1]
        if not steps:
            raise ValueError("need at least two samples per sensor")
        fs = 1.0 / float(np.median(steps))
    if fs <= 0:
        raise ValueError("fs must be positive")

    start = max(t[0] for t, _, _ in channels.values())
    end = min(t[-1] for t, _, _ in channels.values())
    if end <= start:
        raise ValueError("sensor time ranges do not overlap")
    n = int(np.floor((end - start) * fs + 1e-9)) + 1
    grid = start + np.arange(n) / fs

    acc, gyro = [], []
    for sid in sorted(channels):
        t, a, g = channels[sid]
        acc.append(np.column_stack([np.interp(grid, t, a[:, j]) for j in range(3)]))
        gyro.append(np.column_stack([np.interp(grid, t, g[:, j]) for j in range(3)]))
    return Flight(grid, np.stack(gyro), np.stack(acc))
