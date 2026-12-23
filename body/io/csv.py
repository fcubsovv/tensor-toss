"""Чтение длинного CSV host (`--csv`) и приведение каналов к общему Flight."""
from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterable, Mapping

import numpy as np

from ..core.flight import Flight

_COLUMNS = ("ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s")
HOST_CSV_HEADER = ("t_us", "sensor", *_COLUMNS)
Channel = tuple[np.ndarray, np.ndarray, np.ndarray]  # t_s, acc (N,3), gyro (N,3)


def flight_from_channels(
    channels: Mapping[int, Channel],
    *,
    fs: float | None = None,
) -> Flight:
    """Привести каналы датчиков (t, acc, gyro) к общей равномерной сетке.

    Датчики могут иметь разные метки времени; каналы линейно интерполируются
    на общую равномерную сетку в перекрытии интервалов. fs по умолчанию —
    медианный шаг по всем датчикам.
    """
    if not channels:
        raise ValueError("no sensor channels")

    prepared: dict[int, Channel] = {}
    for sid, (t, acc, gyro) in channels.items():
        t = np.asarray(t, float)
        acc = np.asarray(acc, float)
        gyro = np.asarray(gyro, float)
        if t.ndim != 1 or acc.shape != (len(t), 3) or gyro.shape != (len(t), 3):
            raise ValueError("channel arrays must have shapes (N,), (N,3), (N,3)")
        order = np.argsort(t)
        t, acc, gyro = t[order], acc[order], gyro[order]
        _, index = np.unique(t, return_index=True)
        prepared[int(sid)] = (t[index], acc[index], gyro[index])

    if fs is None:
        steps = [
            np.median(np.diff(t))
            for t, _, _ in prepared.values()
            if len(t) > 1
        ]
        if not steps:
            raise ValueError("need at least two samples per sensor")
        fs = 1.0 / float(np.median(steps))
    if fs <= 0:
        raise ValueError("fs must be positive")

    start = max(t[0] for t, _, _ in prepared.values())
    end = min(t[-1] for t, _, _ in prepared.values())
    if end <= start:
        raise ValueError("sensor time ranges do not overlap")
    n = int(np.floor((end - start) * fs + 1e-9)) + 1
    grid = start + np.arange(n) / fs

    acc_out, gyro_out, ids = [], [], []
    for sid in sorted(prepared):
        t, acc, gyro = prepared[sid]
        acc_out.append(np.column_stack(
            [np.interp(grid, t, acc[:, j]) for j in range(3)]
        ))
        gyro_out.append(np.column_stack(
            [np.interp(grid, t, gyro[:, j]) for j in range(3)]
        ))
        ids.append(sid)
    return Flight(grid, np.stack(gyro_out), np.stack(acc_out), tuple(ids))


def load_host_csv(path: str, *, fs: float | None = None) -> Flight:
    """Прочитать CSV формата t_us,sensor,ax_m_s2,... и привести датчики к общей сетке."""
    rows: dict[int, list[list[float]]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = HOST_CSV_HEADER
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
        channels[sid] = (
            (arr[:, 0] - t0_us) * 1e-6,
            arr[:, 1:4],
            arr[:, 4:7],
        )
    return flight_from_channels(channels, fs=fs)


def write_host_csv(path: str, rows: Iterable[tuple[float, int, tuple | None, tuple | None]]) -> None:
    """Записать длинный CSV host из строк (t_us, sensor, acc, gyro).

    Отсутствующие компоненты acc/gyro записываются пустыми полями; такой
    файл затем читается `load_host_csv` с пропуском неполных строк.
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HOST_CSV_HEADER)
        for t_us, sid, acc, gyro in rows:
            a = acc if acc is not None else ("", "", "")
            g = gyro if gyro is not None else ("", "", "")
            writer.writerow([f"{float(t_us):.0f}", int(sid), *a, *g])
