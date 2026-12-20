"""Синтетическая модель свободного полёта твёрдого тела для проверки алгоритмов.

Модель:
- I в системе отсчёта опорного датчика B (произвольный симметричный тензор).
- Свободный полёт: I * eps + omega x (I omega) = 0, eps = omega_dot.
- Кватернион q: B -> W, интегрируется из omega.
- Акселерометр i в точке rho_i (координаты B): a_i = eps x rho_i + omega x (omega x rho_i)
  (собственное ускорение в свободном полёте; гравитация сокращается).
- Опционально: шум, смещения, повороты осей датчиков C_i (B -> sensor_i),
  внешний момент (например, вязкое трение) для тестов нежёсткости.
"""
from __future__ import annotations

import numpy as np

from .mathutils import integrate_orientation, quat_to_rotmat, skew


def euler_rhs(omega: np.ndarray, I: np.ndarray, tau: np.ndarray | None = None) -> np.ndarray:
    L = I @ omega
    rhs = -np.cross(omega, L)
    if tau is not None:
        rhs = rhs + tau
    return np.linalg.solve(I, rhs)


def predict_torque_free(I: np.ndarray, omega0: np.ndarray, duration: float,
                        fs: float = 800.0) -> dict:
    """Предсказание свободного вращения по тензору I и начальной omega0."""
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    dt = 1.0 / fs
    omega = np.empty((n, 3))
    omega[0] = omega0
    for k in range(n - 1):
        w = omega[k]
        def f(ww):
            return euler_rhs(ww, I)
        k1 = f(w)
        k2 = f(w + 0.5 * dt * k1)
        k3 = f(w + 0.5 * dt * k2)
        k4 = f(w + dt * k3)
        omega[k + 1] = w + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    qs = integrate_orientation(t, omega)
    return {'t': t, 'omega': omega, 'quat': qs}


def simulate_rigid_flight(
    I: np.ndarray,
    omega0: np.ndarray,
    rho_sensors: np.ndarray,
    duration: float = 0.6,
    fs: float = 800.0,
    sensor_rotations: list[np.ndarray] | None = None,
    tau_fn=None,
    gyro_noise: float = 0.0,
    acc_noise: float = 0.0,
    gyro_bias: np.ndarray | None = None,
    acc_bias: np.ndarray | None = None,
    seed: int = 0,
):
    """Возвращает dict с t, omega (B, рад/с), acc (M,N,3 в осях датчиков),
    gyro (M,N,3 в осях датчиков), quat, R, rho, I, eps."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    dt = 1.0 / fs
    omega = np.empty((n, 3))
    eps = np.empty((n, 3))
    omega[0] = omega0
    # RK4 для омеги; eps вычисляем в каждой точке
    for k in range(n):
        w = omega[k]
        tau = tau_fn(t[k], w) if tau_fn is not None else None
        eps[k] = euler_rhs(w, I, tau)
        if k < n - 1:
            def f(ww, tk):
                tt = tau_fn(tk, ww) if tau_fn is not None else None
                return euler_rhs(ww, I, tt)
            k1 = f(w, t[k])
            k2 = f(w + 0.5 * dt * k1, t[k] + 0.5 * dt)
            k3 = f(w + 0.5 * dt * k2, t[k] + 0.5 * dt)
            k4 = f(w + dt * k3, t[k] + dt)
            omega[k + 1] = w + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    qs = integrate_orientation(t, omega)
    Rs = np.array([quat_to_rotmat(q) for q in qs])
    m = len(rho_sensors)
    accs = np.empty((m, n, 3))
    gyros = np.empty((m, n, 3))
    if sensor_rotations is None:
        sensor_rotations = [np.eye(3) for _ in range(m)]
    for i in range(m):
        rho = np.asarray(rho_sensors[i], float)
        C = np.asarray(sensor_rotations[i], float)  # B -> sensor_i
        for k in range(n):
            w = omega[k]
            proper_B = np.cross(eps[k], rho) + np.cross(w, np.cross(w, rho))
            # датчик измеряет проекцию на свои оси: C * v_B
            accs[i, k] = C @ proper_B
            gyros[i, k] = C @ w
        if acc_bias is not None:
            accs[i] += acc_bias[i]
        if gyro_bias is not None:
            gyros[i] += gyro_bias[i]
        if acc_noise:
            accs[i] += rng.normal(0.0, acc_noise, accs[i].shape)
        if gyro_noise:
            gyros[i] += rng.normal(0.0, gyro_noise, gyros[i].shape)
    return {
        't': t, 'omega': omega, 'eps': eps, 'quat': qs, 'R': Rs,
        'acc': accs, 'gyro': gyros, 'rho': np.asarray(rho_sensors),
        'I': I, 'sensor_rotations': sensor_rotations,
    }
