"""Локализация центра масс по данным акселерометров в свободном полёте.

В свободном полёте (нет контакта, сопротивление воздуха мало):
    a_i = eps x rho_i + omega x (omega x rho_i) = M(omega, eps) rho_i,
где a_i — собственное ускорение i-го датчика, rho_i — вектор от ЦМ к датчику i
в системе опорного датчика, eps = omega_dot.

M(w, eps) = [eps]_x + [w]_x^2,   [w]_x^2 = w w^T - |w|^2 E.
"""
from __future__ import annotations

import numpy as np

from .mathutils import savgol_deriv, skew


def rival_matrix(omega: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """M(w,eps): (3,3) для одного отсчёта."""
    w = np.asarray(omega, float)
    return skew(np.asarray(eps, float)) + np.outer(w, w) - np.dot(w, w) * np.eye(3)


def identify_cm_offsets(
    t: np.ndarray,
    omega: np.ndarray,
    acc_list: list[np.ndarray],
    *,
    sensor_rotations: list[np.ndarray] | None = None,
    window: int = 31,
    polyorder: int = 3,
    exclude_edges_s: float = 0.02,
    reg: float = 1e-9,
) -> dict:
    """Оценивает rho_i для каждого датчика.

    omega: (N,3) рад/с в системе опорного датчика B.
    acc_list: список (N,3) собственных ускорений i-го датчика в его осях.
    sensor_rotations: C_i (B -> sensor_i) для перевода a_i в систему B.
    Возвращает rho (M,3), ковариации/ошибки, сингулярные числа, невязки.
    """
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    eps = savgol_deriv(t, omega, window=window, polyorder=polyorder)
    mask = np.ones(len(t), bool)
    if exclude_edges_s > 0:
        mask = (t >= t[0] + exclude_edges_s) & (t <= t[-1] - exclude_edges_s)
    if np.count_nonzero(mask) < 8:
        mask = np.ones(len(t), bool)
    w = omega[mask]
    e = eps[mask]
    n = len(w)
    Ms = np.array([rival_matrix(w[k], e[k]) for k in range(n)])  # (N,3,3)
    Mstack = Ms.reshape(-1, 3)
    sv = np.linalg.svd(Mstack, compute_uv=False)
    rho = np.empty((len(acc_list), 3))
    residuals = []
    for i, acc in enumerate(acc_list):
        a = np.asarray(acc, float)[mask]
        if sensor_rotations is not None:
            C = np.asarray(sensor_rotations[i], float)
            a = a @ C  # C @ v для каждой строки: v^T C^T = (a_rows @ C)_row? проверим: (C v)_row = v_row @ C.T; поэтому a @ C даёт v^T C^T = C v
        b = a.reshape(-1)
        # регуляризованный МНК
        A = Mstack
        rho[i] = np.linalg.solve(A.T @ A + reg * np.eye(3), A.T @ b)
        r = b - A @ rho[i]
        residuals.append(r)
    # ковариация из объединённой невязки / степеней свободы (грубая оценка)
    M = len(acc_list)
    dof = max(3 * n * M - 3 * M, 1)
    rms = float(np.sqrt(np.sum(np.concatenate(residuals) ** 2) / dof))
    cov = np.linalg.inv(Mstack.T @ Mstack + reg * np.eye(3)) * rms ** 2
    return {
        'rho': rho,
        'cov': cov,
        'sigma': np.sqrt(np.maximum(np.diag(cov), 0.0)),
        'singular_values': sv,
        'condition_number': float(sv[0] / max(sv[-1], 1e-15)),
        'residual_rms': rms,
        'residuals': np.array(residuals).reshape(M, n, 3),
        'notes': 'rho_i — от ЦМ к датчику i; для относительных расстояний берите rho_i - rho_j.',
    }


def relative_positions_from_accels(
    t: np.ndarray,
    omega: np.ndarray,
    acc_a: np.ndarray,
    acc_b: np.ndarray,
    *,
    R_ba: np.ndarray | None = None,
    **kwargs,
) -> dict:
    """Оценка d = rho_b - rho_a (от A к B) по разности ускорений.

    Работает и при наличии внешней силы: общее поступательное ускорение
    сокращается в разности a_b - a_a. Если R_ba задана (перевод из осей A в B),
    сначала приводятся к одной системе.
    """
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    eps = savgol_deriv(t, omega, window=kwargs.pop('window', 31),
                       polyorder=kwargs.pop('polyorder', 3))
    exclude = kwargs.pop('exclude_edges_s', 0.02)
    mask = (t >= t[0] + exclude) & (t <= t[-1] - exclude)
    if np.count_nonzero(mask) < 8:
        mask = np.ones(len(t), bool)
    a = np.asarray(acc_a, float)[mask]
    b = np.asarray(acc_b, float)[mask]
    if R_ba is not None:
        # переводим b в оси A: a_A = R_ba.T a_b (если R_ba: A -> B)
        b = b @ R_ba
    diff = b - a
    w = omega[mask]
    e = eps[mask]
    Ms = np.array([rival_matrix(w[k], e[k]) for k in range(len(w))])
    A = Ms.reshape(-1, 3)
    sol, *_ = np.linalg.lstsq(A, diff.reshape(-1), rcond=None)
    res = diff.reshape(-1) - A @ sol
    return {
        'd_ab': sol,
        'residual_rms': float(np.sqrt(np.mean(res ** 2))),
        'singular_values': np.linalg.svd(A, compute_uv=False),
    }
