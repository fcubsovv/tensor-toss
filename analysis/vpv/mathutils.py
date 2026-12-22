"""Базовая математика: кватернионы, интегрирование ориентации, производные."""
from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y],
                     [z, 0.0, -x],
                     [-y, x, 0.0]])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a*b, кватернионы [w, x, y, z]."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    """Кватернион поворота на вектор rv (ось*угол, рад)."""
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = rv / angle
    s = np.sin(0.5 * angle)
    return np.array([np.cos(0.5 * angle), *(axis * s)])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Матрица R, переводящая координаты из body в world: x_w = R x_b."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def integrate_orientation(t: np.ndarray, omega_body: np.ndarray,
                          q0: np.ndarray | None = None) -> np.ndarray:
    """Интегрирует qdot = 0.5 q (x) [0, omega_body]. Возвращает (N,4) кватернионы
    [w,x,y,z], q[0] = q0, R(q) переводит body -> world."""
    n = len(t)
    qs = np.empty((n, 4))
    q = np.array([1.0, 0.0, 0.0, 0.0]) if q0 is None else np.asarray(q0, float).copy()
    q /= np.linalg.norm(q)
    qs[0] = q
    for k in range(n - 1):
        dt = t[k + 1] - t[k]
        # средняя угловая скорость на шаге (лучше, чем чисто левая)
        w = 0.5 * (omega_body[k] + omega_body[k + 1])
        dq = quat_from_rotvec(w * dt)
        q = quat_mul(q, dq)
        q /= np.linalg.norm(q)
        qs[k + 1] = q
    return qs


def rotations_from_quats(qs: np.ndarray) -> np.ndarray:
    return np.array([quat_to_rotmat(q) for q in qs])


def savgol_deriv(t: np.ndarray, x: np.ndarray, window: int = 31,
                 polyorder: int = 3) -> np.ndarray:
    """Производная x(t) с гладким фильтром Савицкого-Голея.
    x: (N,) или (N,3). Возвращает ту же форму."""
    from scipy.signal import savgol_filter
    n = len(t)
    win = min(window, n if n % 2 == 1 else n - 1)
    if win <= polyorder:
        win = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
    dt = np.median(np.diff(t))
    return savgol_filter(x, window_length=win, polyorder=polyorder,
                         deriv=1, delta=dt, axis=0)


def smooth(t: np.ndarray, x: np.ndarray, window: int = 31,
           polyorder: int = 3) -> np.ndarray:
    from scipy.signal import savgol_filter
    n = len(t)
    win = min(window, n if n % 2 == 1 else n - 1)
    if win <= polyorder:
        win = polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3
    return savgol_filter(x, window_length=win, polyorder=polyorder, axis=0)


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Линейная интерполяция на равномерную сетку с частотой fs."""
    from scipy.interpolate import interp1d
    t0, t1 = float(t[0]), float(t[-1])
    n = int(np.floor((t1 - t0) * fs)) + 1
    tu = t0 + np.arange(n) / fs
    f = interp1d(t, x, axis=0, kind='linear', bounds_error=False, fill_value='extrapolate')
    return tu, f(tu)


def rotation_between_vector_sets(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Находит R in SO(3), минимизирующую sum |b_k - R a_k|^2 (Вахба/Кабша).
    a, b: (N,3). Используется для калибровки взаимной ориентации датчиков:
    если b = omega_j, a = omega_i, то omega_j = R omega_i."""
    H = b.T @ a
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R
