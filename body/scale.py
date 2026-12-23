"""Абсолютный масштаб тензора инерции по опытам с колебаниями.

Каждый опыт даёт момент относительно единичной оси n в системе тела B:
  физический маятник:  I_C(n) = m g d / omega0^2 - m d^2;
  трифиляр:            I = m_total g R^2 T0^2 / (4 pi^2 L);
  крутильный подвес:   I = kappa T0^2 / (4 pi^2),
                       kappa = 4 pi^2 I_ref / T_ref^2.
Если форма I_shape из полёта известна с точностью до множителя,
    lambda = I_n / (n^T I_shape n),   I = lambda I_shape.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit, least_squares

from .model import Body

G0 = 9.80665


@dataclass(frozen=True)
class Oscillation:
    """Параметры затухающего колебания; axis=None для скалярного сигнала."""

    omega0: float
    omega0_error: float
    gamma: float
    rms: float
    axis: np.ndarray | None = None

    @property
    def period(self) -> float:
        """Период колебаний."""
        return 2 * np.pi / self.omega0


@dataclass(frozen=True)
class AxisMoment:
    """Измеренный момент относительно единичной оси n в B."""

    axis: np.ndarray
    moment: float
    sigma: float = 0.0
    label: str = ""


@dataclass(frozen=True)
class PendulumAxis:
    """Физический маятник вокруг закреплённой оси в B (pivot — точка на оси)."""

    axis: np.ndarray
    pivot: np.ndarray
    omega0: float
    label: str = ""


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


def _damped(t: np.ndarray, a_cos: float, a_sin: float, omega_d: float,
            gamma: float, offset: float, drift: float) -> np.ndarray:
    """Затухающая синусоида exp(-gamma t)(A cos(wd t)+B sin(wd t))+c0+c1 t."""
    return (np.exp(-gamma * t)
            * (a_cos * np.cos(omega_d * t) + a_sin * np.sin(omega_d * t))
            + offset + drift * t)


def axis_from_gyro(omega: np.ndarray) -> np.ndarray:
    """Единичная ось вращения n из omega_B(t) ~ scalar(t) n (SVD)."""
    omega = np.asarray(omega, float)
    if omega.ndim != 2 or omega.shape[1] != 3:
        raise ValueError("omega must have shape (N, 3)")
    _, s, Vt = np.linalg.svd(omega, full_matrices=False)
    if s[0] < 1e-12:
        raise ValueError("angular velocity is zero")
    axis = Vt[0]
    k = int(np.argmax(np.abs(axis)))
    return axis if axis[k] >= 0 else -axis


def fit_oscillation(t: np.ndarray, omega: np.ndarray) -> Oscillation:
    """Фитирование затухающей синусоиды по скалярному сигналу или omega(t)."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    if omega.ndim == 2:
        if omega.shape[1] != 3:
            raise ValueError("omega must have shape (N, 3) or (N,)")
        axis = axis_from_gyro(omega)
        signal = omega @ axis
    elif omega.ndim == 1:
        axis = None
        signal = omega
    else:
        raise ValueError("omega must have shape (N, 3) or (N,)")
    if len(t) < 10 or len(signal) != len(t):
        raise ValueError("need at least 10 matching samples")

    tt = t - t[0]
    y = signal - np.mean(signal)
    if not np.any(y):
        raise ValueError("signal has no oscillation")

    # Грубая частота по пику спектра, затем МНК для начальных амплитуд.
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(tt) * 8))))
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=nfft))
    freq = np.fft.rfftfreq(nfft, float(np.median(np.diff(t))))
    omega_d0 = 2 * np.pi * freq[np.argmax(spectrum[1:]) + 1]
    gamma0 = 0.02 * omega_d0
    basis = np.column_stack([
        np.exp(-gamma0 * tt) * np.cos(omega_d0 * tt),
        np.exp(-gamma0 * tt) * np.sin(omega_d0 * tt),
    ])
    a0, b0 = np.linalg.lstsq(basis, y, rcond=None)[0]
    p0 = [a0, b0, omega_d0, gamma0, np.mean(signal), 0.0]
    popt, pcov = curve_fit(
        _damped, tt, signal, p0=p0,
        bounds=([-np.inf, -np.inf, 1e-4, 0.0, -np.inf, -np.inf],
                [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]),
        maxfev=20000,
    )

    _, _, omega_d, gamma, _, _ = popt
    omega0 = float(np.hypot(omega_d, gamma))
    rms = float(np.sqrt(np.mean((_damped(tt, *popt) - signal) ** 2)))
    perr = np.sqrt(np.maximum(np.diag(pcov), 0.0))
    omega0_error = float(np.hypot(omega_d * perr[2], gamma * perr[3]) / omega0)
    return Oscillation(omega0, omega0_error, float(gamma), rms, axis)


def physical_pendulum(
    fit: Oscillation,
    mass: float,
    distance: float,
    *,
    distance_error: float = 0.0,
    g: float = G0,
) -> AxisMoment:
    """Момент относительно ЦМ вдоль оси маятника по фиту колебания."""
    if fit.axis is None:
        raise ValueError("3-axis gyro data is needed to determine the axis")
    if mass <= 0 or distance <= 0:
        raise ValueError("mass and distance must be positive")
    omega2 = fit.omega0 ** 2
    I_pivot = mass * g * distance / omega2
    moment = I_pivot - mass * distance ** 2
    if moment <= 0:
        raise ValueError("pendulum moment about CM is not positive")
    rel = fit.omega0_error / fit.omega0
    sigma = float(np.hypot(
        2 * I_pivot * rel,
        mass * (g / omega2 - 2 * distance) * distance_error,
    ))
    return AxisMoment(fit.axis, float(moment), sigma)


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
    g: float = G0,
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


def pendulum_scale(
    shape: Body,
    mass: float,
    measurements: Sequence[PendulumAxis],
    *,
    cm0: np.ndarray | None = None,
    g: float = G0,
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
        return np.concatenate(([max(float(lam), 1e-12)], c))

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
                       x_scale="jac", max_nfev=2000)
         for c in starts),
        key=lambda opt: opt.cost,
    )

    factor = float(best.x[0])
    body = Body(shape.inertia * factor, mass, best.x[1:4], shape.sensors)
    rms = float(np.sqrt(np.mean(equation(best.x) ** 2)))
    return ScaleResult(body, factor, None, rms)
