"""Кинематика вращения: кососимметричная матрица, ориентация, Wahba."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def skew(v: np.ndarray) -> np.ndarray:
    """Матрица [v]_x: [v]_x u = v x u."""
    v = np.asarray(v, float)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = np.zeros_like(x)
    return np.stack([
        np.stack([zero, -z, y], axis=-1),
        np.stack([z, zero, -x], axis=-1),
        np.stack([-y, x, zero], axis=-1),
    ], axis=-2)


def rotation_from_vectors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """R, минимизирующая |b - a @ R.T|^2 для строковых векторов (Кабш/Вахба)."""
    H = np.asarray(a, float).T @ np.asarray(b, float)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return R


def orientations(t: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Интегрирование q_dot = 1/2 q (x) [0, omega] по угловой скорости тела omega."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    Rs = np.empty((len(t), 3, 3))
    rot = Rotation.identity()
    Rs[0] = rot.as_matrix()
    for k in range(len(t) - 1):
        step = 0.5 * (omega[k] + omega[k + 1]) * (t[k + 1] - t[k])
        rot = rot * Rotation.from_rotvec(step)
        Rs[k + 1] = rot.as_matrix()
    return Rs
