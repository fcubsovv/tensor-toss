"""Идентификация формы тензора инерции и геометрии датчиков по свободному полёту.

Система тела B — оси датчика A (sensor 0), начало координат — сам датчик A.
Для твёрдого тела в свободном полёте (внешний момент равен нулю):
    I eps + omega x (I omega) = 0            (уравнение Эйлера; I с точностью до масштаба)
    a_i = ([eps]_x + [omega]_x^2) rho_i      (акселерометр в точке rho_i = p_i - c)
Разности a_i - a_j сокращают общее поступательное ускорение, поэтому
относительные положения датчиков p_i устойчивы к сопротивлению среды.

`fit_flights` возвращает Body с тензором I_C, нормированным на tr(I_C)=1,
положениями датчиков p_i в B (p_0=0), центром масс c в B и диагностикой.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from .model import Body, SensorArray
from .tensor import INERTIA_BASIS, from_components


@dataclass(frozen=True)
class Flight:
    """Окно свободного полёта: t (N,), gyro и acc (M, N, 3) в осях датчиков."""

    t: np.ndarray
    gyro: np.ndarray
    acc: np.ndarray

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
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "gyro", gyro)
        object.__setattr__(self, "acc", acc)

    @property
    def n_sensors(self) -> int:
        return self.gyro.shape[0]

    def between(self, start: float, end: float) -> "Flight":
        """Окно полёта [start, end] по времени t, с."""
        mask = (self.t >= start) & (self.t <= end)
        if np.count_nonzero(mask) < 5:
            raise ValueError("window has fewer than 5 samples")
        return Flight(self.t[mask], self.gyro[:, mask, :], self.acc[:, mask, :])


@dataclass(frozen=True)
class FlightFit:
    """Форма тела без масштаба и диагностика качества."""

    body: Body
    diagnostics: dict


def _rms(values: np.ndarray) -> float:
    """СКО всех элементов массива."""
    return float(np.sqrt(np.mean(np.square(values))))


def _rotation_from_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R, минимизирующая |b - a @ R.T|^2 для строковых векторов (Кабш/Вахба)."""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def _orientations(t: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Интегрирование q_dot = 1/2 q (x) [0, omega] по угловой скорости тела omega."""
    Rs = np.empty((len(t), 3, 3))
    rot = Rotation.identity()
    Rs[0] = rot.as_matrix()
    for k in range(len(t) - 1):
        step = 0.5 * (omega[k] + omega[k + 1]) * (t[k + 1] - t[k])
        rot = rot * Rotation.from_rotvec(step)
        Rs[k + 1] = rot.as_matrix()
    return Rs


def _skew(v: np.ndarray) -> np.ndarray:
    """Матрица [v]_x: [v]_x u = v x u."""
    v = np.asarray(v, float)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = np.zeros_like(x)
    return np.stack([
        np.stack([zero, -z, y], axis=-1),
        np.stack([z, zero, -x], axis=-1),
        np.stack([-y, x, zero], axis=-1),
    ], axis=-2)


def _shape_system(t: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Центрированная система R(t) I omega(t) = L0 для одного окна полёта.

    Столбцы отвечают шести компонентам I в базисе INERTIA_BASIS, строки —
    компонентам вектора R(t) (E_a omega(t)). Центрирование по времени
    исключает неизвестный постоянный момент импульса L0.
    """
    R = _orientations(t, omega)
    basis_momentum = np.einsum("aij,nj->nai", INERTIA_BASIS, omega)
    columns = np.einsum("nij,naj->nia", R, basis_momentum)
    centered = columns - columns.mean(axis=0)
    return centered.reshape(-1, 6)


def _rivals_matrices(t: np.ndarray, omega: np.ndarray, window: int) -> np.ndarray:
    """M(omega, eps) = [eps]_x + [omega]_x^2; eps — производная Савицкого–Голея."""
    n = len(t)
    win = min(window, n)
    if win % 2 == 0:
        win -= 1
    if win < 5:
        raise ValueError("need at least 5 samples for the derivative")
    dt = float(np.median(np.diff(t)))
    eps = savgol_filter(omega, win, 3, deriv=1, delta=dt, axis=0)
    omega_skew = _skew(omega)
    return _skew(eps) + omega_skew @ omega_skew


def _trim_mask(t: np.ndarray, trim: float) -> np.ndarray:
    if trim <= 0:
        return np.ones(len(t), bool)
    mask = (t >= t[0] + trim) & (t <= t[-1] - trim)
    if np.count_nonzero(mask) < 5:
        raise ValueError("flight is too short after trimming")
    return mask


def _identify_shape(flights: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, dict]:
    """Форма I_C (tr=1) по нескольким окнам полёта."""
    blocks = []
    for t, omega in flights:
        A = _shape_system(t, omega)
        norm = float(np.linalg.norm(A))
        if norm == 0.0:
            raise ValueError("flight has no rotational excitation")
        blocks.append(A / norm)
    system = np.vstack(blocks)

    _, s, Vt = np.linalg.svd(system, full_matrices=False)
    components = Vt[-1]
    I = from_components(components)
    trace = float(np.trace(I))
    if trace < 0:
        I = -I
        trace = -trace
    if trace <= 0:
        raise ValueError("inertia shape is degenerate")
    I /= trace

    # s[-1] — нулевое направление общего масштаба; условие — по пяти
    # компонентам формы.
    diagnostics = {
        "shape_condition": float(s[0] / max(s[-2], 1e-15)),
        "shape_residual": float(np.linalg.norm(system @ components)
                                / max(np.linalg.norm(system), 1e-15)),
        "shape_rank": int(np.sum(s > 1e-3 * s[0])) if s[0] > 0 else 0,
    }
    return I, diagnostics


def _identify_geometry(
    flights: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    savgol_window: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ЦМ и относительные положения датчиков по формуле Ривальса.

    Абсолютные rho_i = p_i - c находятся из a_i = M rho_i, относительные
    p_i - p_0 — из разностей a_i - a_0, где общее ускорение сокращается.
    """
    m = flights[0][2].shape[0]
    M_parts = []
    acc_parts = []
    for t, gyro, acc in flights:
        M_parts.append(_rivals_matrices(t, gyro[0], savgol_window).reshape(-1, 3))
        acc_parts.append(acc.reshape(m, -1))
    M = np.vstack(M_parts)
    acc = np.concatenate(acc_parts, axis=1)

    singular = np.linalg.svd(M, compute_uv=False)
    rho = np.linalg.lstsq(M, acc.T, rcond=None)[0].T
    cm_residual = _rms(acc - rho @ M.T)

    positions = np.zeros((m, 3))
    if m > 1:
        diffs = acc[1:] - acc[0]
        positions[1:] = np.linalg.lstsq(M, diffs.T, rcond=None)[0].T
        position_residual = _rms(diffs - positions[1:] @ M.T)
    else:
        position_residual = 0.0

    cm = np.mean(positions - rho, axis=0)
    diagnostics = {
        "geometry_condition": float(singular[0] / max(singular[-1], 1e-15)),
        "cm_residual": cm_residual,
        "position_residual": position_residual,
    }
    return positions, cm, diagnostics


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
    trim: float = 0.0,
    savgol_window: int = 31,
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
                rotations[i] = _rotation_from_vectors(gyro_ref, gyro_i)
    else:
        rotations = np.asarray(rotations, float)
        if rotations.shape != (m, 3, 3):
            raise ValueError("rotations must have shape (M, 3, 3)")

    converted = [_to_body(f, mask, rotations, gb, ab)
                 for f, mask in zip(flights, masks)]
    I, shape_diag = _identify_shape([(t, gyro[0]) for t, gyro, _ in converted])
    positions, cm, geometry_diag = _identify_geometry(converted, savgol_window)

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
