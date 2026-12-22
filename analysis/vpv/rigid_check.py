"""Проверка жёсткости / люфта по нескольким IMU.

Для жёсткого тела в любой системе отсчёта (даже при внешних силах):
    omega_j = R_ji @ omega_i
    a_j - a_i = eps_i x d_ij + omega_i x (omega_i x d_ij)  (в осях i)
    a_j - a_i = M(omega_i, eps_i) @ d_ij
где d_ij — вектор от датчика i к датчику j в осях i.
Отклонение от этих соотношений = люфт/изгиб/нежёсткость/рассинхрон.
"""
from __future__ import annotations

import numpy as np

from .cm_location import relative_positions_from_accels
from .mathutils import savgol_deriv, smooth


def rigid_residual(
    t: np.ndarray,
    omega_i: np.ndarray,
    acc_i: np.ndarray,
    acc_j: np.ndarray,
    R_ji: np.ndarray,
    d_ij: np.ndarray,
    *,
    window: int = 31,
    polyorder: int = 3,
) -> dict:
    """Невязка кинематики жёсткого тела по паре датчиков.

    omega_i, acc_i, acc_j — в осях датчика i; R_ji переводит вектор из осей i в оси j
    (omega_j = R_ji omega_i). Для перевода a_j в оси i используем R_ji.T.
    d_ij — положение j относительно i в осях i.
    """
    t = np.asarray(t, float)
    w = np.asarray(omega_i, float)
    ai = np.asarray(acc_i, float)
    aj = np.asarray(acc_j, float)
    eps = savgol_deriv(t, w, window=window, polyorder=polyorder)
    aj_i = aj @ R_ji  # row-вектор: v_i = R_ji^T v_j  => v_i^T = v_j^T R_ji
    M = np.zeros((len(t), 3, 3))
    for k in range(len(t)):
        wk = w[k]
        M[k] = np.array([
            [0, -eps[k, 2], eps[k, 1]],
            [eps[k, 2], 0, -eps[k, 0]],
            [-eps[k, 1], eps[k, 0], 0],
        ]) + np.outer(wk, wk) - np.dot(wk, wk) * np.eye(3)
    pred = np.einsum('kij,j->ki', M, d_ij)
    res = (aj_i - ai) - pred
    return {
        'residual': res,
        'rms': float(np.sqrt(np.mean(res ** 2))),
        'normalized_rms': float(np.sqrt(np.mean(res ** 2)) / max(np.sqrt(np.mean((aj_i - ai) ** 2)), 1e-12)),
        'max_abs': float(np.max(np.abs(res))),
    }


def gyro_inconsistency(t: np.ndarray, omega_i: np.ndarray, omega_j: np.ndarray,
                       R_ji: np.ndarray, *, window: int = 31) -> dict:
    """Рассогласование гироскопов после приведения к одной системе координат."""
    pred = omega_i @ R_ji.T
    diff = omega_j - pred
    return {
        'delta_omega': diff,
        'rms': float(np.sqrt(np.mean(diff ** 2))),
        'normalized_rms': float(np.sqrt(np.mean(diff ** 2)) /
                               max(np.sqrt(np.mean(omega_j ** 2)), 1e-12)),
        'max_abs': float(np.max(np.abs(diff))),
    }


def self_calibrate_pair(t: np.ndarray, omega_i: np.ndarray, omega_j: np.ndarray,
                        acc_i: np.ndarray, acc_j: np.ndarray, *,
                        R_ji: np.ndarray | None = None, window: int = 31) -> dict:
    """Оценивает R_ji, d_ij и невязки для пары датчиков.

    Работает на произвольном движении (не обязательно свободный полёт)
    для R_ji; для d_ij желательно движение с возбуждением по разным осям.
    Если R_ji не задана, вычисляется из данных.
    """
    from .calibration import estimate_relative_rotation
    if R_ji is None:
        cal = estimate_relative_rotation(omega_i, omega_j)
        R_ji = cal['R']
    # R_ba: A(i) -> B(j); функция переводит ускорение j в оси i и даёт d_ij.
    dres = relative_positions_from_accels(t, omega_i, acc_i, acc_j, R_ba=R_ji, window=window)
    rr = rigid_residual(t, omega_i, acc_i, acc_j, R_ji, dres['d_ab'], window=window)
    gi = gyro_inconsistency(t, omega_i, omega_j, R_ji)
    return {'R_ji': R_ji, 'd_ij': dres['d_ab'], 'acc_residual': rr, 'gyro_residual': gi}
