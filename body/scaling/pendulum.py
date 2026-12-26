"""Совместное восстановление масштаба и ЦМ по нескольким осям маятника."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from ..core.constants import STANDARD_GRAVITY
from ..core.model import Body
from .inertia import ScaleResult

PENDULUM_SCALE_MAX_NFEV = 2000
PENDULUM_SCALE_MIN_LAMBDA = 1e-12


@dataclass(frozen=True)
class PendulumAxis:
    """Физический маятник вокруг закреплённой оси в B (pivot — точка на оси)."""

    axis: np.ndarray
    pivot: np.ndarray
    omega0: float
    label: str = ""


def pendulum_scale(
    shape: Body,
    mass: float,
    measurements: Sequence[PendulumAxis],
    *,
    cm0: np.ndarray | None = None,
    g: float = STANDARD_GRAVITY,
) -> ScaleResult:
    """Совместно найти масштаб lambda и ЦМ c по >= 4 осям физического маятника.

    Для каждой оси d = |(E - n n^T)(pivot - c)| и
        lambda (n^T I_shape n) + m d^2 = m g d / omega0^2.
    Неизвестны lambda и три компоненты c — четыре скаляра, поэтому нужно
    не менее четырёх независимых осей.
    """
    measurements = list(measurements)
    if len(measurements) < 4:
        raise ValueError("at least 4 pendulum axes are required")
    if mass <= 0:
        raise ValueError("mass must be positive")

    axes = np.array([np.asarray(m.axis, float) for m in measurements])
    norms = np.linalg.norm(axes, axis=1)
    if np.any(norms == 0):
        raise ValueError("pendulum axis must be nonzero")
    axes = axes / norms[:, None]
    pivots = np.array([np.asarray(m.pivot, float) for m in measurements])
    omega2 = np.array([float(m.omega0) ** 2 for m in measurements])
    if np.any(omega2 <= 0):
        raise ValueError("pendulum frequencies must be positive")
    projections = np.einsum("ki,ij,kj->k", axes, shape.inertia, axes)
    if np.any(projections <= 0):
        raise ValueError("shape projection on pendulum axis must be positive")

    def perpendicular(c: np.ndarray) -> np.ndarray:
        """Расстояния d_k от ЦМ c до осей (перпендикуляры к n_k)."""
        r = pivots - c
        return np.linalg.norm(r - axes * np.sum(axes * r, axis=1)[:, None], axis=1)

    def equation(x: np.ndarray) -> np.ndarray:
        """lambda (n^T I_shape n) + m d^2 - m g d / omega0^2 = 0."""
        lam, c = x[0], x[1:4]
        d = perpendicular(c)
        return lam * projections + mass * (d * d - g * d / omega2)

    def initial_guess(c: np.ndarray) -> np.ndarray:
        d = perpendicular(c)
        lam = np.median(mass * (g * d / omega2 - d * d) / projections)
        return np.concatenate(([max(float(lam), PENDULUM_SCALE_MIN_LAMBDA)], c))

    starts = [np.zeros(3), pivots.mean(axis=0)]
    if cm0 is not None:
        starts.insert(0, np.asarray(cm0, float))
    lo, hi = pivots.min(axis=0), pivots.max(axis=0)
    starts += [np.array([x, y, z]) for x in (lo[0], hi[0])
               for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    bounds = ([0.0, -np.inf, -np.inf, -np.inf],
              [np.inf, np.inf, np.inf, np.inf])
    best = min(
        (least_squares(equation, initial_guess(c), bounds=bounds,
                       x_scale="jac", max_nfev=PENDULUM_SCALE_MAX_NFEV)
         for c in starts),
        key=lambda opt: opt.cost,
    )

    factor = float(best.x[0])
    body = Body(shape.inertia * factor, mass, best.x[1:4], shape.sensors)
    rms = float(np.sqrt(np.mean(equation(best.x) ** 2)))
    return ScaleResult(body, factor, None, rms)
