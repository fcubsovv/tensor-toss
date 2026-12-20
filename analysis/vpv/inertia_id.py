"""Идентификация тензора инерции по свободному полёту.

Два независимых алгоритма:
1) `identify_inertia_euler` — дифференциальная форма:
   I * omega_dot + omega x (I omega) = 0. Линейна по 6 компонентам I.
2) `identify_inertia_momentum` — интегральная форма без дифференцирования:
   R(t) I omega(t) = L0 = const (в инерциальной системе).
   Проецируем на подпространство, ортогональное L0 (центрирование по времени),
   получаем однородную систему по 6 компонентам I.

Оба метода дают тензор с точностью до общего множителя (форма, не масштаб!).
Масштаб задаётся независимо: маятник/крутильные колебания + масса.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mathutils import integrate_orientation, quat_to_rotmat, savgol_deriv


def inertia_matrix(theta: np.ndarray) -> np.ndarray:
    """theta = [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]."""
    xx, yy, zz, xy, xz, yz = theta
    return np.array([[xx, xy, xz],
                     [xy, yy, yz],
                     [xz, yz, zz]], float)


def inertia_vector(I: np.ndarray) -> np.ndarray:
    return np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]], float)


def _linear_map_L(omega: np.ndarray) -> np.ndarray:
    """Матрица G(w) такая, что I w = G(w) theta. omega: (N,3) -> (N,3,6)."""
    wx, wy, wz = omega[:, 0], omega[:, 1], omega[:, 2]
    n = len(omega)
    G = np.zeros((n, 3, 6))
    G[:, 0, 0] = wx
    G[:, 0, 3] = wy
    G[:, 0, 4] = wz
    G[:, 1, 1] = wy
    G[:, 1, 3] = wx
    G[:, 1, 5] = wz
    G[:, 2, 2] = wz
    G[:, 2, 4] = wx
    G[:, 2, 5] = wy
    return G


def _normalize_trace(theta: np.ndarray) -> tuple[np.ndarray, float]:
    """Нормирует I на единичный след, возвращает (theta_norm, trace)."""
    I = inertia_matrix(theta)
    tr = float(np.trace(I))
    if tr < 0:
        tr = -tr
        theta = -theta
    return theta / tr, tr


def _solve_homogeneous_svd(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (theta наименьшего сингулярного вектора, сингулярные числа)."""
    # масштабирование строк для устойчивости
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    _, s, Vt = np.linalg.svd(A / norms, full_matrices=False)
    theta = Vt[-1]
    return theta, s


def _inertia_diagnostics(theta: np.ndarray) -> dict:
    I = inertia_matrix(theta)
    w, V = np.linalg.eigh(I)
    # сортируем по возрастанию
    idx = np.argsort(w)
    w = w[idx]
    V = V[:, idx]
    # ориентируем собственные векторы детерминированно (знак)
    for j in range(3):
        k = np.argmax(np.abs(V[:, j]))
        if V[k, j] < 0:
            V[:, j] *= -1
    # треугольные неравенства для главных моментов
    tri = {
        'I1+I2-I3': float(w[0] + w[1] - w[2]),
        'I1+I3-I2': float(w[0] + w[2] - w[1]),
        'I2+I3-I1': float(w[1] + w[2] - w[0]),
    }
    return {
        'I_norm': I,
        'eigenvalues': w,
        'ratios': w / w[2] if w[2] != 0 else w,
        'eigenvectors': V,
        'positive_definite': bool(np.all(w > 0)),
        'triangle': tri,
    }


def identify_inertia_momentum(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    exclude_edges_s: float = 0.02,
    dt_max: float = 0.01,
) -> dict:
    """Интегральный метод: R(t) I omega(t) = const.

    omega: (N,3) в системе опорного датчика (рад/с).
    Возвращает нормированный на tr=1 тензор и диагностику.
    """
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    qs = integrate_orientation(t, omega)
    Rs = np.array([quat_to_rotmat(q) for q in qs])
    mask = np.ones(len(t), bool)
    if exclude_edges_s > 0:
        t0, t1 = t[0] + exclude_edges_s, t[-1] - exclude_edges_s
        mask = (t >= t0) & (t <= t1)
    if np.count_nonzero(mask) < 8:
        mask = np.ones(len(t), bool)
    R = Rs[mask]
    w = omega[mask]
    G = _linear_map_L(w)  # (N,3,6)
    RG = np.einsum('nij,njk->nik', R, G)  # (N,3,6)
    # убираем неизвестную константу L0 центрированием по времени
    RG_centered = RG - RG.mean(axis=0, keepdims=True)
    A = RG_centered.reshape(-1, 6)
    theta, s = _solve_homogeneous_svd(A)
    theta_n, tr = _normalize_trace(theta)
    diag = _inertia_diagnostics(theta_n)
    # невязка
    res = A @ theta_n
    # относительная невязка: ||res|| / (||RG_centered|| * ||theta_n||)
    rel = float(np.linalg.norm(res) / max(np.linalg.norm(A), 1e-15))
    diag.update({
        'method': 'momentum_conservation',
        'theta_norm': theta_n,
        'singular_values': s,
        'rank_ratio': float(s[-1] / s[0]) if s[0] > 0 else 0.0,
        'condition_number': float(s[0] / max(s[-1], 1e-15)),
        'relative_residual': rel,
        'trace_arbitrary': tr,
        'n_samples': int(mask.sum()),
    })
    return diag


def identify_inertia_euler(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    window: int = 31,
    polyorder: int = 3,
    exclude_edges_s: float = 0.02,
) -> dict:
    """Дифференциальный метод: I omega_dot + omega x (I omega)=0."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    omega_dot = savgol_deriv(t, omega, window=window, polyorder=polyorder)
    mask = np.ones(len(t), bool)
    if exclude_edges_s > 0:
        mask = (t >= t[0] + exclude_edges_s) & (t <= t[-1] - exclude_edges_s)
    if np.count_nonzero(mask) < 8:
        mask = np.ones(len(t), bool)
    w = omega[mask]
    wd = omega_dot[mask]
    N = len(w)
    G = _linear_map_L(w)
    Gd = _linear_map_L(wd)
    # I wd = G(wd) theta; (w x L)_i = eps_ijk w_j L_k, L = G(w) theta.
    A = np.zeros((3 * N, 6))
    for k in range(N):
        wx, wy, wz = w[k]
        Lmat = G[k]  # (3,6): L = Lmat theta
        cross_mat = np.array([
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ])  # w x L = cross_mat @ L
        A[3 * k:3 * k + 3] = Gd[k] + cross_mat @ Lmat
    theta, s = _solve_homogeneous_svd(A)
    theta_n, tr = _normalize_trace(theta)
    diag = _inertia_diagnostics(theta_n)
    res = A @ theta_n
    diag.update({
        'method': 'euler_local',
        'theta_norm': theta_n,
        'singular_values': s,
        'rank_ratio': float(s[-1] / s[0]) if s[0] > 0 else 0.0,
        'condition_number': float(s[0] / max(s[-1], 1e-15)),
        'relative_residual': float(np.linalg.norm(res) / max(np.linalg.norm(A), 1e-15)),
        'trace_arbitrary': tr,
        'n_samples': int(N),
    })
    return diag


def compare_inertias(result_a: dict, result_b: dict) -> float:
    """Максимальное различие главных отношений (нормированных на сумму)."""
    ea = result_a['eigenvalues'] / np.sum(result_a['eigenvalues'])
    eb = result_b['eigenvalues'] / np.sum(result_b['eigenvalues'])
    return float(np.max(np.abs(ea - eb)))


def excitation_metric(t: np.ndarray, omega: np.ndarray) -> dict:
    """Оценка возбуждённости движения для идентифицируемости I.

    Для чистого вращения вокруг одной оси rank системы < 5 и тензор не определяется.
    Возвращает сингулярные числа и ранг матрицы метода моментов.
    """
    qs = integrate_orientation(t, omega)
    Rs = np.array([quat_to_rotmat(q) for q in qs])
    G = _linear_map_L(omega)
    RG = np.einsum('nij,njk->nik', Rs, G)
    A = (RG - RG.mean(axis=0, keepdims=True)).reshape(-1, 6)
    s = np.linalg.svd(A, compute_uv=False)
    s = s / max(s[0], 1e-15)
    return {
        'singular_values': s,
        'rank_ratio': float(s[-1]),
        'effective_rank': float(np.sum(s > 1e-3)),
    }
