"""Абсолютный масштаб тензора по моментам вдоль осей и подвесам."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..core.constants import STANDARD_GRAVITY
from ..core.model import Body
from .oscillation import AxisMoment


@dataclass(frozen=True)
class ScaleResult:
    """Абсолютная модель тела и диагностика привязки масштаба.

    consistency — максимальный относительный разброс по осям для scale_inertia
    или СКО невязки уравнения (кг*м^2) для pendulum_scale.
    """

    body: Body
    factor: float
    relative_error: float | None = None
    consistency: float | None = None


def _trifilar_period_moment(mass: float, period: float, R: float, L: float,
                            g: float) -> float:
    return mass * g * R ** 2 * period ** 2 / (4 * np.pi ** 2 * L)


def trifilar_moment(
    period_body: float,
    mass_body: float,
    period_platform: float,
    mass_platform: float,
    R: float,
    L: float,
    *,
    offset: float = 0.0,
    g: float = STANDARD_GRAVITY,
) -> float:
    """Момент тела относительно оси подвеса (пустая платформа вычтена).

    offset — горизонтальное смещение ЦМ тела от оси подвеса; вычитается
    m_body * offset^2, чтобы получить момент относительно ЦМ.
    """
    if min(mass_body, mass_platform, period_body, period_platform, R, L) <= 0:
        raise ValueError("masses, periods, R and L must be positive")
    total = _trifilar_period_moment(mass_body + mass_platform, period_body, R, L, g)
    platform = _trifilar_period_moment(mass_platform, period_platform, R, L, g)
    return float(total - platform - mass_body * offset ** 2)


def torsion_constant(period_ref: float, inertia_ref: float) -> float:
    """Жёсткость крутильного подвеса по эталону: kappa = 4 pi^2 I_ref / T_ref^2."""
    if period_ref <= 0 or inertia_ref <= 0:
        raise ValueError("period and reference inertia must be positive")
    return float(4 * np.pi ** 2 * inertia_ref / period_ref ** 2)


def torsion_moment(period: float, kappa: float) -> float:
    """Момент тела по периоду и жёсткости подвеса: I = kappa T^2 / (4 pi^2)."""
    if period <= 0 or kappa <= 0:
        raise ValueError("period and torsion constant must be positive")
    return float(kappa * period ** 2 / (4 * np.pi ** 2))


def scale_inertia(
    shape: Body,
    measurements: Sequence[AxisMoment],
    *,
    mass: float | None = None,
) -> ScaleResult:
    """Взвешенный МНК для множителя lambda по моментам вдоль осей."""
    measurements = list(measurements)
    if not measurements:
        raise ValueError("at least one axis measurement is required")

    axes = np.array([np.asarray(item.axis, float) for item in measurements])
    norms = np.linalg.norm(axes, axis=1)
    if np.any(norms == 0):
        raise ValueError("measurement axis must be nonzero")
    axes = axes / norms[:, None]
    moments = np.array([float(item.moment) for item in measurements])
    sigmas = np.array([float(item.sigma) for item in measurements])
    if not np.all(np.isfinite(moments)) or not np.all(np.isfinite(sigmas)):
        raise ValueError("moments and sigmas must be finite")
    if np.any(moments <= 0) or np.any(sigmas < 0):
        raise ValueError("moments must be positive and sigmas non-negative")

    projections = np.einsum("ki,ij,kj->k", axes, shape.inertia, axes)
    if np.any(projections <= 0):
        raise ValueError("shape projection on measurement axis must be positive")
    measured = sigmas > 0
    weights = np.ones_like(projections)
    weights[measured] = 1.0 / sigmas[measured] ** 2
    factor = float(np.sum(weights * projections * moments)
                   / np.sum(weights * projections ** 2))
    if factor <= 0:
        raise ValueError("inertia scale factor is not positive")
    consistency = float(np.max(np.abs(moments / projections - factor)) / factor)
    if np.any(measured):
        den = float(np.sum(projections[measured] ** 2 / sigmas[measured] ** 2))
        relative_error = float(np.sqrt(1.0 / den) / factor)
    else:
        relative_error = None
    body = Body(shape.inertia * factor,
                mass if mass is not None else shape.mass,
                shape.cm, shape.sensors)
    return ScaleResult(body, factor, relative_error, consistency)
