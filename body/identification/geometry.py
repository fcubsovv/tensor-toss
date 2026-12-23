"""Геометрия датчиков и центра масс по свободному полёту.

Для твёрдого тела в свободном полёте собственное ускорение точки rho_i
относительно центра масс:
    a_i = M(omega, eps) rho_i,
    M(omega, eps) = [eps]_x + [omega]_x^2,
где eps = d omega / dt оценивается Савицким–Голеем.
Разности a_i - a_0 сокращают общее поступательное ускорение и дают
относительные положения датчиков p_i - p_0.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from ..core.kinematics import skew

SAVGOL_POLYORDER = 3
MIN_DERIVATIVE_SAMPLES = 5
CONDITION_FLOOR = 1e-15
MIN_GEOMETRY_SAMPLES = 5


def rivals_matrices(
    t: np.ndarray,
    omega: np.ndarray,
    window: int,
    *,
    polyorder: int = SAVGOL_POLYORDER,
) -> np.ndarray:
    """M(omega, eps) = [eps]_x + [omega]_x^2; eps — производная Савицкого–Голея."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    n = len(t)
    if n < MIN_DERIVATIVE_SAMPLES:
        raise ValueError("need at least 5 samples for the derivative")
    win = min(window, n)
    if win % 2 == 0:
        win -= 1
    if win < MIN_DERIVATIVE_SAMPLES:
        raise ValueError("need at least 5 samples for the derivative")
    dt = float(np.median(np.diff(t)))
    eps = savgol_filter(omega, win, polyorder, deriv=1, delta=dt, axis=0)
    omega_skew = skew(omega)
    return skew(eps) + omega_skew @ omega_skew


def identify_geometry(
    flights: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    savgol_window: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """ЦМ и относительные положения датчиков по формуле Ривальса.

    Абсолютные rho_i = p_i - c находятся из a_i = M rho_i, относительные
    p_i - p_0 — из разностей a_i - a_0, где общее ускорение сокращается.
    """
    if not flights:
        raise ValueError("at least one flight is required")
    m = flights[0][2].shape[0]
    if m == 0:
        raise ValueError("at least one sensor is required")
    if any(len(t) < MIN_GEOMETRY_SAMPLES for t, _, _ in flights):
        raise ValueError("flight has too few samples for geometry identification")

    M_parts = []
    acc_parts = []
    for t, gyro, acc in flights:
        M_parts.append(rivals_matrices(t, gyro[0], savgol_window).reshape(-1, 3))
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
        "geometry_condition": float(singular[0] / max(singular[-1], CONDITION_FLOOR)),
        "cm_residual": cm_residual,
        "position_residual": position_residual,
    }
    return positions, cm, diagnostics


def _rms(values: np.ndarray) -> float:
    """СКО всех элементов массива."""
    return float(np.sqrt(np.mean(np.square(values))))
