"""Форма тензора инерции и геометрия датчиков по свободному полёту.

Система тела B — оси первого активного датчика (первая строка Flight),
начало координат — сам этот датчик.
`fit_flights` возвращает Body с тензором I_C, нормированным на tr(I_C)=1,
положениями датчиков p_i в B (p_0=0), центром масс c в B и диагностикой.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.flight import MIN_FLIGHT_SAMPLES, Flight
from ..core.kinematics import rotation_from_vectors
from ..core.model import Body, SensorArray
from .geometry import identify_geometry
from .inertia import identify_shape

DEFAULT_TRIM_S = 0.0
# Ширина сглаживания производной угловой скорости задаётся временем,
# а не числом отсчётов, чтобы не зависеть от ODR.
DEFAULT_SAVGOL_TIME_S = 0.04
MIN_SAVGOL_WINDOW = 5


@dataclass(frozen=True)
class FlightFit:
    """Форма тела без масштаба и диагностика качества."""

    body: Body
    diagnostics: dict


def _rms(values: np.ndarray) -> float:
    """СКО всех элементов массива."""
    return float(np.sqrt(np.mean(np.square(values))))


def _default_savgol_window(flights: list[Flight]) -> int:
    steps = [
        float(np.median(np.diff(f.t)))
        for f in flights
        if len(f.t) > 1
    ]
    if not steps:
        return MIN_SAVGOL_WINDOW
    window = max(
        MIN_SAVGOL_WINDOW,
        int(round(DEFAULT_SAVGOL_TIME_S / float(np.median(steps)))),
    )
    if window % 2 == 0:
        window -= 1
    return max(window, MIN_SAVGOL_WINDOW)


def _trim_mask(t: np.ndarray, trim: float) -> np.ndarray:
    if trim <= 0:
        return np.ones(len(t), bool)
    mask = (t >= t[0] + trim) & (t <= t[-1] - trim)
    if np.count_nonzero(mask) < MIN_FLIGHT_SAMPLES:
        raise ValueError("flight is too short after trimming")
    return mask


def _to_body(
    flight: Flight,
    mask: np.ndarray,
    rotations: np.ndarray,
    gyro_bias: np.ndarray,
    acc_bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Привести gyro/acc окна к осям B: v_B = (v_S - bias_S) @ C_i."""
    gyro_sensor = flight.gyro[:, mask, :] - gyro_bias[:, None, :]
    acc_sensor = flight.acc[:, mask, :] - acc_bias[:, None, :]
    gyro_body = np.einsum("mni,mij->mnj", gyro_sensor, rotations)
    acc_body = np.einsum("mni,mij->mnj", acc_sensor, rotations)
    return flight.t[mask], gyro_body, acc_body


def fit_flights(
    flights: Flight | list[Flight],
    *,
    rotations: np.ndarray | None = None,
    gyro_bias: np.ndarray | None = None,
    acc_bias: np.ndarray | None = None,
    trim: float = DEFAULT_TRIM_S,
    savgol_window: int | None = None,
) -> FlightFit:
    """Определить форму I_C, ЦМ и положения датчиков по окнам свободного полёта.

    rotations: C_i (B -> S_i); если None, оцениваются по общей угловой скорости
    (нужно возбуждение вращением и вычтенные смещения гироскопов).
    gyro_bias, acc_bias: (M, 3) смещения в осях датчиков.
    """
    flights = [flights] if isinstance(flights, Flight) else list(flights)
    if not flights:
        raise ValueError("at least one flight is required")
    m = flights[0].n_sensors
    if any(f.n_sensors != m for f in flights):
        raise ValueError("all flights must have the same number of sensors")
    id_sets = [
        f.sensor_ids if f.sensor_ids is not None else tuple(range(f.n_sensors))
        for f in flights
    ]
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError("all flights must use the same sensor_ids")

    masks = [_trim_mask(f.t, trim) for f in flights]
    gb = np.zeros((m, 3)) if gyro_bias is None else np.asarray(gyro_bias, float)
    ab = np.zeros((m, 3)) if acc_bias is None else np.asarray(acc_bias, float)
    if gb.shape != (m, 3) or ab.shape != (m, 3):
        raise ValueError("biases must have shape (M, 3)")

    if rotations is None:
        rotations = np.tile(np.eye(3), (m, 1, 1))
        if m > 1:
            gyro_ref = np.concatenate([f.gyro[0][mask] - gb[0]
                                       for f, mask in zip(flights, masks)])
            for i in range(1, m):
                gyro_i = np.concatenate([f.gyro[i][mask] - gb[i]
                                         for f, mask in zip(flights, masks)])
                rotations[i] = rotation_from_vectors(gyro_ref, gyro_i)
    else:
        rotations = np.asarray(rotations, float)
        if rotations.shape != (m, 3, 3):
            raise ValueError("rotations must have shape (M, 3, 3)")

    converted = [_to_body(f, mask, rotations, gb, ab)
                 for f, mask in zip(flights, masks)]
    if savgol_window is None:
        savgol_window = _default_savgol_window(flights)
    I, shape_diag = identify_shape([(t, gyro[0]) for t, gyro, _ in converted])
    positions, cm, geometry_diag = identify_geometry(
        converted, savgol_window=savgol_window,
    )

    rotation_parts = [(gyro[i] - gyro[0]).ravel()
                      for _, gyro, _ in converted for i in range(1, m)]
    rotation_residual = (_rms(np.concatenate(rotation_parts))
                         if rotation_parts else 0.0)
    body = Body(I, mass=None, cm=cm, sensors=SensorArray(rotations, positions))
    diagnostics = {
        "n_flights": len(flights),
        "n_samples": int(sum(len(t) for t, _, _ in converted)),
        **shape_diag,
        **geometry_diag,
        "rotation_residual": rotation_residual,
    }
    return FlightFit(body, diagnostics)
