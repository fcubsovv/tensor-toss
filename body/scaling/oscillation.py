"""Колебания и физический маятник: ось вращения, частота, момент."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from ..core.constants import STANDARD_GRAVITY

MIN_OSCILLATION_SAMPLES = 10
SPECTRUM_OVERSAMPLING = 8
MIN_FFT_SIZE = 4096
INITIAL_DAMPING_RATIO = 0.02
CURVE_FIT_MAXFEV = 20000
MIN_OMEGA_D = 1e-4
AXIS_SINGULAR_FLOOR = 1e-12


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
    if s[0] < AXIS_SINGULAR_FLOOR:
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
    if len(t) < MIN_OSCILLATION_SAMPLES or len(signal) != len(t):
        raise ValueError("need at least 10 matching samples")

    tt = t - t[0]
    y = signal - np.mean(signal)
    if not np.any(y):
        raise ValueError("signal has no oscillation")

    # Грубая частота по пику спектра, затем МНК для начальных амплитуд.
    nfft = max(
        MIN_FFT_SIZE,
        1 << int(np.ceil(np.log2(len(tt) * SPECTRUM_OVERSAMPLING))),
    )
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)), n=nfft))
    freq = np.fft.rfftfreq(nfft, float(np.median(np.diff(t))))
    omega_d0 = 2 * np.pi * freq[np.argmax(spectrum[1:]) + 1]
    gamma0 = INITIAL_DAMPING_RATIO * omega_d0
    basis = np.column_stack([
        np.exp(-gamma0 * tt) * np.cos(omega_d0 * tt),
        np.exp(-gamma0 * tt) * np.sin(omega_d0 * tt),
    ])
    a0, b0 = np.linalg.lstsq(basis, y, rcond=None)[0]
    p0 = [a0, b0, omega_d0, gamma0, np.mean(signal), 0.0]
    popt, pcov = curve_fit(
        _damped, tt, signal, p0=p0,
        bounds=([-np.inf, -np.inf, MIN_OMEGA_D, 0.0, -np.inf, -np.inf],
                [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]),
        maxfev=CURVE_FIT_MAXFEV,
    )

    if not np.all(np.isfinite(popt)):
        raise ValueError("oscillation fit did not converge")
    _, _, omega_d, gamma, _, _ = popt
    omega0 = float(np.hypot(omega_d, gamma))
    rms = float(np.sqrt(np.mean((_damped(tt, *popt) - signal) ** 2)))
    diag = np.diag(pcov)
    if np.all(np.isfinite(diag)):
        perr = np.sqrt(np.maximum(diag, 0.0))
        omega0_error = float(
            np.hypot(omega_d * perr[2], gamma * perr[3]) / omega0
        )
    else:
        omega0_error = 0.0
    return Oscillation(omega0, omega0_error, float(gamma), rms, axis)


def physical_pendulum(
    fit: Oscillation,
    mass: float,
    distance: float,
    *,
    distance_error: float = 0.0,
    g: float = STANDARD_GRAVITY,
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
