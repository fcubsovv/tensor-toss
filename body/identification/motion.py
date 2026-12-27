"""Приближённая поступательная траектория ЦМ по акселерометрам и гироскопам.

В свободном полёте собственное ускорение датчика i:
    a_i = M(omega, eps) rho_i + a_ext,
где a_ext — собственное ускорение ЦМ (специфическая сила). В мировых осях
координатное ускорение ЦМ: R_WB a_ext + g_vec. Ориентация привязывается к
гравитации по последнему покою (или квазистатическому участку) перед броском,
после чего интегрирование начинается с нулевой скорости.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.constants import STANDARD_GRAVITY
from ..core.flight import Flight
from ..core.kinematics import orientations, rotation_from_vectors
from .geometry import rivals_matrices

DEFAULT_SAVGOL_TIME_S = 0.04
MIN_SAVGOL_WINDOW = 5


@dataclass(frozen=True)
class MotionModel:
    """Подготовленные кинематические поля всей записи в осях тела B."""

    t: np.ndarray
    omega: np.ndarray
    acc_body: np.ndarray
    a_ext: np.ndarray
    orientation: np.ndarray


@dataclass(frozen=True)
class Trajectory:
    """Участок свободного полёта в мировой системе (z вверх, старт в нуле)."""

    t: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    orientation: np.ndarray
    release_velocity: np.ndarray
    anchor_kind: str
    anchor_span_s: tuple[float, float] | None
    diagnostics: dict


def integrate_motion(
    t: np.ndarray,
    world_acc: np.ndarray,
    *,
    start_position: np.ndarray | None = None,
    start_velocity: np.ndarray | None = None,
    end_position: np.ndarray | None = None,
    end_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Интегрировать ускорение ЦМ в мировой системе методом трапеций.

    Позиция/скорость на границах можно задать для приближённого участка
    вне свободного полёта: известные граничные условия выполняются точно,
    а измеренное ускорение сохраняется с гладкой полиномиальной поправкой
    (линейной по времени). Если заданы только конечные позиция и скорость,
    интегрирование выполняется назад по времени.
    """
    t = np.asarray(t, float)
    acc = np.asarray(world_acc, float)
    if t.ndim != 1 or len(t) < 2 or acc.shape != (len(t), 3):
        raise ValueError("t and world_acc shapes are invalid")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(acc))):
        raise ValueError("t and world_acc must be finite")
    dt = np.diff(t)
    if np.any(dt <= 0.0):
        raise ValueError("t must be strictly increasing")
    if (start_position is None) != (start_velocity is None):
        # Позиция и скорость начала задаются вместе.
        raise ValueError("start_position and start_velocity must be paired")

    if start_position is None:
        if end_position is None or end_velocity is None:
            raise ValueError("need start pose or end pose")
        t_rev = t[-1] - t[::-1]
        pos_rev, vel_rev = integrate_motion(
            t_rev,
            acc[::-1],
            start_position=np.asarray(end_position, float),
            start_velocity=-np.asarray(end_velocity, float),
            end_velocity=(
                None if start_velocity is None
                else -np.asarray(start_velocity, float)
            ),
        )
        return pos_rev[::-1], -vel_rev[::-1]

    p0 = np.asarray(start_position, float)
    v0 = np.asarray(start_velocity, float)
    if p0.shape != (3,) or v0.shape != (3,):
        raise ValueError("boundary position/velocity must have shape (3,)")
    if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(v0))):
        raise ValueError("boundary position/velocity must be finite")
    if (end_position is None) != (end_velocity is None):
        if end_position is not None:
            raise ValueError("end_position requires end_velocity")

    def raw_integrate(accel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        position = np.zeros((len(t), 3))
        velocity = np.zeros((len(t), 3))
        position[0] = p0
        velocity[0] = v0
        for k in range(1, len(t)):
            step = float(t[k] - t[k - 1])
            velocity[k] = velocity[k - 1] + 0.5 * (
                accel[k] + accel[k - 1]
            ) * step
            position[k] = position[k - 1] + 0.5 * (
                velocity[k] + velocity[k - 1]
            ) * step
        return position, velocity

    if end_position is None and end_velocity is None:
        return raw_integrate(acc)

    duration = float(t[-1] - t[0])
    position_raw, velocity_raw = raw_integrate(acc)
    if end_position is not None:
        p1 = np.asarray(end_position, float)
        v1 = np.asarray(end_velocity, float)
        if p1.shape != (3,) or v1.shape != (3,):
            raise ValueError("boundary position/velocity must have shape (3,)")
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(v1))):
            raise ValueError("boundary position/velocity must be finite")
        dp = p1 - position_raw[-1]
        dv = v1 - velocity_raw[-1]
        tau = t - t[0]
        coeff_b = 6.0 * dv / duration ** 2 - 12.0 * dp / duration ** 3
        coeff_a = -2.0 * dv / duration + 6.0 * dp / duration ** 2
        position = position_raw + (
            0.5 * tau[:, None] ** 2 * coeff_a[None, :]
            + (tau[:, None] ** 3 / 6.0) * coeff_b[None, :]
        )
        velocity = velocity_raw + (
            tau[:, None] * coeff_a[None, :]
            + 0.5 * tau[:, None] ** 2 * coeff_b[None, :]
        )
        return position, velocity

    if end_velocity is not None:
        v1 = np.asarray(end_velocity, float)
        if v1.shape != (3,):
            raise ValueError("end_velocity must have shape (3,)")
        if not np.all(np.isfinite(v1)):
            raise ValueError("end_velocity must be finite")
        dv = v1 - velocity_raw[-1]
        tau = t - t[0]
        coeff_a = dv / duration
        position = position_raw + 0.5 * tau[:, None] ** 2 * coeff_a[None, :]
        velocity = velocity_raw + tau[:, None] * coeff_a[None, :]
        return position, velocity

    return position_raw, velocity_raw


def body_kinematics(
    flight: Flight,
    body,
    gyro_bias: np.ndarray | None = None,
    acc_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Привести gyro/acc всех датчиков к осям B (строчные векторы @ C_i)."""
    if body.sensors is None:
        raise ValueError("body sensor geometry is required")
    m = flight.n_sensors
    gb = np.zeros((m, 3)) if gyro_bias is None else np.asarray(gyro_bias, float)
    ab = np.zeros((m, 3)) if acc_bias is None else np.asarray(acc_bias, float)
    if gb.shape != (m, 3) or ab.shape != (m, 3):
        raise ValueError("biases must have shape (M, 3)")
    rotations = body.sensors.rotations
    if rotations.shape != (m, 3, 3):
        raise ValueError("sensor rotations do not match flight sensors")
    omega_sensors = np.einsum(
        "mni,mij->mnj", flight.gyro - gb[:, None, :], rotations,
    )
    omega = omega_sensors.mean(axis=0)
    acc_body = np.einsum(
        "mni,mij->mnj", flight.acc - ab[:, None, :], rotations,
    )
    return omega, acc_body


def apply_acc_calibration(
    flight: Flight,
    *,
    scale: np.ndarray | None = None,
    bias_sensor: np.ndarray | None = None,
) -> Flight:
    """Покомпонентная калибровка acc в осях датчиков: (a - b) / s.

    gyro, время и метки датчиков не меняются; результат пригоден для
    передачи в `detect_flights`/`fit_flights` с известными поворотами C_i.
    """
    m = flight.n_sensors
    s = np.ones((m, 3)) if scale is None else np.asarray(scale, float)
    b = np.zeros((m, 3)) if bias_sensor is None else np.asarray(bias_sensor, float)
    if s.shape == (m,):
        s = np.repeat(s[:, None], 3, axis=1)
    if s.shape != (m, 3) or b.shape != (m, 3):
        raise ValueError("scale and bias_sensor must have shapes (M,) or (M, 3)")
    if not np.all(np.isfinite(s)) or np.any(s == 0.0):
        raise ValueError("acc calibration scales must be finite and non-zero")
    if not np.all(np.isfinite(b)):
        raise ValueError("acc calibration biases must be finite")
    acc = (flight.acc - b[:, None, :]) / s[:, None, :]
    return Flight(flight.t, flight.gyro, acc, flight.sensor_ids)


def _savgol_window(t: np.ndarray, time_s: float = DEFAULT_SAVGOL_TIME_S) -> int:
    dt = float(np.median(np.diff(t)))
    window = max(MIN_SAVGOL_WINDOW, int(round(time_s / dt)))
    if window % 2 == 0:
        window -= 1
    return max(window, MIN_SAVGOL_WINDOW)


def external_acceleration_body(
    t: np.ndarray,
    omega: np.ndarray,
    acc_body: np.ndarray,
    body,
    *,
    savgol_time_s: float = DEFAULT_SAVGOL_TIME_S,
) -> np.ndarray:
    """Собственное ускорение ЦМ a_ext в B: среднее (a_i - M rho_i) по датчикам."""
    if body.sensors is None:
        raise ValueError("body sensor geometry is required")
    t = np.asarray(t, float)
    window = _savgol_window(t, savgol_time_s)
    matrices = rivals_matrices(t, omega, window)
    rho = body.sensors.positions - body.cm
    parts = [
        acc_body[i] - np.einsum("nij,j->ni", matrices, rho[i])
        for i in range(acc_body.shape[0])
    ]
    return np.mean(parts, axis=0)


def prepare_motion(
    flight: Flight,
    body,
    gyro_bias: np.ndarray | None = None,
    *,
    acc_bias: np.ndarray | None = None,
    savgol_time_s: float = DEFAULT_SAVGOL_TIME_S,
) -> MotionModel:
    """Посчитать omega_B, ускорения в B, a_ext и относительную ориентацию."""
    t = np.asarray(flight.t, float)
    if len(t) < MIN_SAVGOL_WINDOW:
        raise ValueError("at least 5 samples are required for motion analysis")
    omega, acc_body = body_kinematics(flight, body, gyro_bias, acc_bias)
    a_ext = external_acceleration_body(
        t, omega, acc_body, body, savgol_time_s=savgol_time_s,
    )
    orientation = orientations(t - t[0], omega)
    return MotionModel(t.copy(), omega, acc_body, a_ext, orientation)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def _rest_anchor(
    t: np.ndarray,
    rest_windows_s: Sequence[tuple[float, float]],
    start_s: float,
    previous_end_s: float | None,
    i0: int,
    max_pre_s: float,
) -> tuple[int, int] | None:
    """Последнее окно строгого покоя перед броском (индексы [a, b))."""
    candidates = []
    for a, b in rest_windows_s:
        lo = int(np.searchsorted(t, float(a), "left"))
        hi = int(np.searchsorted(t, float(b), "right"))
        if hi <= lo or hi > i0:
            continue
        end_s = float(t[hi - 1])
        if start_s - end_s > max_pre_s + 1e-9:
            continue
        if previous_end_s is not None and end_s < previous_end_s - 1e-6:
            continue
        candidates.append((lo, hi))
    return candidates[-1] if candidates else None


def _quasi_anchor(
    t: np.ndarray,
    a_ext: np.ndarray,
    omega: np.ndarray,
    start_s: float,
    previous_end_s: float | None,
    max_pre_s: float,
    acc_tol_g: float,
    gyro_max_rad_s: float | None,
    min_anchor_s: float,
) -> tuple[int, int] | None:
    """Последний квазистатический участок перед броском (|a_ext| ~ g)."""
    n = len(t)
    lo_time = max(float(t[0]), start_s - max_pre_s)
    if previous_end_s is not None:
        lo_time = max(lo_time, previous_end_s)
    lo = int(np.searchsorted(t, lo_time, "left"))
    hi = int(np.searchsorted(t, start_s - 0.015, "left"))
    if hi - lo < 3:
        return None
    mag = np.linalg.norm(a_ext[lo:hi], axis=1)
    mask = np.abs(mag - STANDARD_GRAVITY) < acc_tol_g * STANDARD_GRAVITY
    if gyro_max_rad_s is not None:
        mask &= np.linalg.norm(omega[lo:hi], axis=1) < gyro_max_rad_s
    dt = float(np.median(np.diff(t)))
    runs = [
        (lo + a, lo + b)
        for a, b in _runs(mask)
        if (b - a) * dt >= min_anchor_s
    ]
    return runs[-1] if runs else None


def _up_direction(a_ext: np.ndarray, a: int, b: int, dt: float) -> np.ndarray:
    k = max(1, min(b - a, int(round(0.05 / dt))))
    up = np.mean(a_ext[max(a, b - k):b], axis=0)
    norm = float(np.linalg.norm(up))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 1.0])
    return up / norm


def _nearest_rest_up(
    t: np.ndarray,
    a_ext: np.ndarray,
    rest_windows_s: Sequence[tuple[float, float]],
    start_s: float,
) -> np.ndarray | None:
    """Направление вверх по ближайшему покою (для ориентации без опоры)."""
    best = None
    dt = float(np.median(np.diff(t)))
    for a, b in rest_windows_s:
        lo = int(np.searchsorted(t, float(a), "left"))
        hi = int(np.searchsorted(t, float(b), "right"))
        if hi <= lo:
            continue
        centre = 0.5 * (float(a) + float(b))
        distance = abs(centre - start_s)
        if best is None or distance < best[0]:
            best = (distance, lo, hi)
    if best is None:
        return None
    _, lo, hi = best
    return _up_direction(a_ext, lo, hi, dt)


def trajectory_window(
    model: MotionModel,
    *,
    start_s: float,
    end_s: float,
    rest_windows_s: Sequence[tuple[float, float]] = (),
    previous_window_end_s: float | None = None,
    max_pre_s: float = 1.8,
    quasi_acc_tol_g: float = 0.15,
    quasi_gyro_max_rad_s: float | None = 8.0,
    min_anchor_s: float = 0.025,
    fallback_pre_s: float = 0.30,
) -> Trajectory:
    """Восстановить траекторию окна [start_s, end_s] в мировой системе."""
    t = model.t
    n = len(t)
    dt = float(np.median(np.diff(t)))
    i0 = int(np.searchsorted(t, start_s, "left"))
    i1 = min(n - 1, int(np.searchsorted(t, end_s, "right")) - 1)
    if i0 >= n or i1 < i0:
        raise ValueError("trajectory window is outside the record")
    if i1 - i0 + 1 < 5:
        raise ValueError("trajectory window has too few samples")

    rest_list = [(float(a), float(b)) for a, b in rest_windows_s]
    anchor = _rest_anchor(
        t, rest_list, start_s, previous_window_end_s, i0, max_pre_s,
    )
    anchor_kind = "rest" if anchor is not None else "quasi"
    if anchor is None:
        anchor = _quasi_anchor(
            t, model.a_ext, model.omega, start_s, previous_window_end_s,
            max_pre_s, quasi_acc_tol_g, quasi_gyro_max_rad_s, min_anchor_s,
        )
        if anchor is None:
            anchor = _quasi_anchor(
                t, model.a_ext, model.omega, start_s, previous_window_end_s,
                max_pre_s, max(quasi_acc_tol_g, 0.25), None, min_anchor_s,
            )
    if anchor is not None:
        ar, br = anchor
        ia = br - 1
        up = _up_direction(model.a_ext, ar, br, dt)
        world_anchor = rotation_from_vectors(up[None, :], np.array([[0.0, 0.0, 1.0]]))
        q_world = world_anchor @ model.orientation[ia].T
        i_start = ia
        anchor_span = (float(t[ar]), float(t[br - 1]))
    else:
        anchor_kind = "none"
        prev_idx = 0
        if previous_window_end_s is not None:
            prev_idx = int(np.searchsorted(t, previous_window_end_s, "right"))
        i_start = min(i0, max(prev_idx, i0 - int(round(fallback_pre_s / dt))))
        up = _nearest_rest_up(t, model.a_ext, rest_list, start_s)
        if up is None:
            q_world = np.eye(3)
        else:
            # Use the same gravity alignment at the nearest rest, then propagate.
            ia_ref = 0
            best_distance = np.inf
            for a, b in rest_list:
                lo = int(np.searchsorted(t, float(a), "left"))
                hi = int(np.searchsorted(t, float(b), "right"))
                if hi <= lo:
                    continue
                distance = abs(0.5 * (float(a) + float(b)) - start_s)
                if distance < best_distance:
                    best_distance = distance
                    ia_ref = hi - 1
            world_anchor = rotation_from_vectors(
                up[None, :], np.array([[0.0, 0.0, 1.0]]),
            )
            q_world = world_anchor @ model.orientation[ia_ref].T
        anchor_span = None

    orientation = np.einsum("ij,njk->nik", q_world, model.orientation)
    world_acc = np.einsum("nij,nj->ni", orientation, model.a_ext)
    world_acc[:, 2] -= STANDARD_GRAVITY

    idx = np.arange(i_start, i1 + 1)
    tt = t[idx]
    aa = world_acc[idx]
    velocity = np.zeros((len(idx), 3))
    position = np.zeros((len(idx), 3))
    for k in range(1, len(idx)):
        step = float(tt[k] - tt[k - 1])
        velocity[k] = velocity[k - 1] + 0.5 * (aa[k] + aa[k - 1]) * step
        position[k] = (
            position[k - 1] + 0.5 * (velocity[k] + velocity[k - 1]) * step
        )

    skip = i0 - i_start
    t_rel = tt[skip:] - tt[skip]
    return Trajectory(
        t=t_rel,
        position=position[skip:] - position[skip],
        velocity=velocity[skip:],
        orientation=orientation[i0:i1 + 1].copy(),
        release_velocity=velocity[skip].copy(),
        anchor_kind=anchor_kind,
        anchor_span_s=anchor_span,
        diagnostics={
            "release_index": int(i0),
            "end_index": int(i1),
            "anchor_kind": anchor_kind,
            "integration_s": float(t[i1] - t[i_start]),
        },
    )
