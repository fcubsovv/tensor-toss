"""Синтетический свободный полёт твёрдого тела для тестов и примеров.

Уравнение Эйлера в осях тела B: I eps + omega x (I omega) = 0.
Собственное ускорение датчика i в точке rho_i от ЦМ:
    a_i = eps x rho_i + omega x (omega x rho_i)
(в свободном полёте гравитация сокращается). Повороты C_i переводят B -> S_i.
"""
from __future__ import annotations

import numpy as np

from ..core.flight import Flight


def _euler_rhs(omega: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    """Правая часть уравнения Эйлера: eps = -I^{-1} (omega x I omega)."""
    return np.linalg.solve(inertia, -np.cross(omega, inertia @ omega))


def simulate_flight(
    inertia: np.ndarray,
    omega0: np.ndarray,
    rho: np.ndarray,
    *,
    duration: float = 0.6,
    fs: float = 800.0,
    rotations: np.ndarray | None = None,
    gyro_bias: np.ndarray | None = None,
    acc_bias: np.ndarray | None = None,
    gyro_noise: float = 0.0,
    acc_noise: float = 0.0,
    external_acc: np.ndarray | None = None,
    seed: int = 0,
) -> Flight:
    """Сгенерировать окно свободного полёта с M датчиками.

    inertia: тензор относительно ЦМ в B, кг*м^2.
    omega0: начальная угловая скорость в B, рад/с.
    rho: (M, 3) смещения датчиков от ЦМ в B, м.
    rotations: (M, 3, 3) матрицы C_i (B -> S_i); по умолчанию единичные.
    gyro_bias, acc_bias: (M, 3) смещения в осях датчиков.
    external_acc: (N, 3) общее поступательное ускорение в B (например, сопротивление).
    Возвращает Flight с t, gyro и acc в осях датчиков.
    """
    inertia = np.asarray(inertia, float)
    omega0 = np.asarray(omega0, float)
    rho = np.asarray(rho, float)
    if inertia.shape != (3, 3) or omega0.shape != (3,):
        raise ValueError("inertia must be (3, 3) and omega0 must be (3,)")
    if rho.ndim != 2 or rho.shape[1] != 3:
        raise ValueError("rho must have shape (M, 3)")
    m = len(rho)
    n = int(round(duration * fs))
    if n < 5:
        raise ValueError("flight needs at least 5 samples")

    t = np.arange(n) / fs
    dt = 1.0 / fs
    omega = np.empty((n, 3))
    eps = np.empty((n, 3))
    omega[0] = omega0
    for k in range(n):
        w = omega[k]
        eps[k] = _euler_rhs(w, inertia)
        if k < n - 1:
            k1 = _euler_rhs(w, inertia)
            k2 = _euler_rhs(w + 0.5 * dt * k1, inertia)
            k3 = _euler_rhs(w + 0.5 * dt * k2, inertia)
            k4 = _euler_rhs(w + dt * k3, inertia)
            omega[k + 1] = w + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    if rotations is None:
        rotations = np.tile(np.eye(3), (m, 1, 1))
    rotations = np.asarray(rotations, float)
    if rotations.shape != (m, 3, 3):
        raise ValueError("rotations must have shape (M, 3, 3)")

    def bias_array(value, name):
        if value is None:
            return np.zeros((m, 3))
        arr = np.asarray(value, float)
        if arr.shape != (m, 3):
            raise ValueError(f"{name} must have shape (M, 3)")
        return arr

    gb = bias_array(gyro_bias, "gyro_bias")
    ab = bias_array(acc_bias, "acc_bias")
    if external_acc is not None:
        external_acc = np.asarray(external_acc, float)
        if external_acc.shape != (n, 3):
            raise ValueError("external_acc must have shape (N, 3)")

    gyro = np.empty((m, n, 3))
    acc = np.empty((m, n, 3))
    for i in range(m):
        r = rho[i]
        proper = np.cross(eps, r) + np.cross(omega, np.cross(omega, r))
        if external_acc is not None:
            proper = proper + external_acc
        acc[i] = proper @ rotations[i].T + ab[i]
        gyro[i] = omega @ rotations[i].T + gb[i]

    rng = np.random.default_rng(seed)
    if gyro_noise:
        gyro += rng.normal(0.0, gyro_noise, gyro.shape)
    if acc_noise:
        acc += rng.normal(0.0, acc_noise, acc.shape)
    return Flight(t, gyro, acc)
