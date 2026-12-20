"""Абсолютная привязка масштаба тензора инерции: маятник/крутильные колебания."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def fit_damped_oscillation(t: np.ndarray, signal: np.ndarray, *,
                           subtract_trend: bool = True) -> dict:
    """Аппроксимация затухающей синусоиды:
        y(t) = exp(-gamma t) * (A cos(wd t) + B sin(wd t)) + c0 + c1 t.
    Подходит для omega(t) угловой скорости маятника (или угла после интегрирования).
    Возвращает wd, gamma, w0 = sqrt(wd^2 + gamma^2), период, добротность, ошибки.
    """
    t = np.asarray(t, float)
    y = np.asarray(signal, float)
    t0 = t[0]
    tt = t - t0
    # начальные оценки
    if subtract_trend:
        # грубое вычитание линейного тренда
        p = np.polyfit(tt, y, 1)
        y_work = y - np.polyval(p, tt)
    else:
        y_work = y - np.mean(y)
        p = np.array([0.0, np.mean(y)])
    # частота по нулям/спектру
    nfft = max(4096, 1 << int(np.ceil(np.log2(len(tt) * 8))))
    Y = np.abs(np.fft.rfft(y_work * np.hanning(len(tt)), n=nfft))
    fr = np.fft.rfftfreq(nfft, float(np.median(np.diff(t))))
    f0 = fr[np.argmax(Y[1:]) + 1]
    wd0 = 2 * np.pi * f0
    # начальные амплитуды через линейный МНК при фиксированных wd, gamma
    gamma0 = 0.02 * wd0
    X = np.column_stack([np.exp(-gamma0 * tt) * np.cos(wd0 * tt),
                         np.exp(-gamma0 * tt) * np.sin(wd0 * tt)])
    AB0, *_ = np.linalg.lstsq(X, y_work, rcond=None)

    def model(params, tt):
        A, B, wd, gamma, c0, c1 = params
        return np.exp(-gamma * tt) * (A * np.cos(wd * tt) + B * np.sin(wd * tt)) + c0 + c1 * tt

    def resid(params):
        return model(params, tt) - y

    p0 = [AB0[0], AB0[1], wd0, gamma0, p[1], p[0]]
    lb = [-np.inf, -np.inf, 1e-4, 0.0, -np.inf, -np.inf]
    ub = [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf]
    opt = least_squares(resid, p0, bounds=(lb, ub), max_nfev=20000)
    A, B, wd, gamma, c0, c1 = opt.x
    w0 = float(np.sqrt(wd ** 2 + gamma ** 2))
    T = 2 * np.pi / wd
    amp = float(np.hypot(A, B))
    rms = float(np.sqrt(np.mean(resid(opt.x) ** 2)))
    # ковариация параметров
    J = opt.jac
    try:
        cov = np.linalg.inv(J.T @ J) * rms ** 2
        perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
        perr = np.full(6, np.nan)
    return {
        'A': float(A), 'B': float(B), 'amplitude': amp,
        'omega_d': float(wd), 'gamma': float(gamma), 'omega0': w0,
        'period_s': float(T), 'damping_ratio': float(gamma / w0),
        'Q': float(w0 / (2 * gamma)) if gamma > 0 else float('inf'),
        'offset': float(c0), 'slope': float(c1),
        'rms': rms,
        'params_err': perr,
        'omega0_err': float(np.sqrt((wd * perr[2]) ** 2 + (gamma * perr[3]) ** 2) / max(w0, 1e-12)),
        'success': bool(opt.success),
    }


def inertia_from_physical_pendulum(period_s: float, mass_kg: float, d_m: float,
                                   g: float = 9.80665, *,
                                   period_err_s: float = 0.0,
                                   mass_err_kg: float = 0.0,
                                   d_err_m: float = 0.0) -> dict:
    """Физический маятник (малые колебания): T = 2*pi*sqrt(I_O/(m g d)).

    I_O — момент инерции относительно оси подвеса; I_CM = I_O - m d^2
    (ось через ЦМ, параллельная оси подвеса).
    d — расстояние от оси подвеса до ЦМ (перпендикулярно оси).
    """
    w0 = 2 * np.pi / period_s
    I_O = mass_kg * g * d_m / w0 ** 2
    I_CM = I_O - mass_kg * d_m ** 2
    # относительные ошибки (первого порядка)
    rel2 = (2 * period_err_s / period_s) ** 2 + (mass_err_kg / mass_kg) ** 2 + (d_err_m / d_m) ** 2
    I_O_err = I_O * np.sqrt(rel2)
    # для I_CM ошибки d входят сложнее: I_CM = m d (g T^2/(4pi^2) - d)
    # численная оценка по частным производным
    def f(T, m, d):
        return m * d * (g * T * T / (4 * np.pi ** 2) - d)
    eps = 1e-6
    dT = (f(period_s + eps, mass_kg, d_m) - f(period_s - eps, mass_kg, d_m)) / (2 * eps)
    dm = (f(period_s, mass_kg + eps, d_m) - f(period_s, mass_kg - eps, d_m)) / (2 * eps)
    dd = (f(period_s, mass_kg, d_m + eps) - f(period_s, mass_kg, d_m - eps)) / (2 * eps)
    I_CM_err = float(np.sqrt((dT * period_err_s) ** 2 + (dm * mass_err_kg) ** 2 +
                             (dd * d_err_m) ** 2))
    return {
        'I_pivot': float(I_O),
        'I_pivot_err': float(I_O_err),
        'I_cm_axis': float(I_CM),
        'I_cm_axis_err': I_CM_err,
        'period_s': period_s, 'omega0': float(w0),
    }


def inertia_from_trifilar(period_s: float, mass_total_kg: float, R_m: float, L_m: float,
                          g: float = 9.80665) -> dict:
    """Трифилярный подвес: I = m g R^2 T^2 / (4 pi^2 L).

    Формула для малых углов; платформа + тело; вычитайте I пустой платформы
    или калибруйте установку по эталону с известным I.
    """
    I = mass_total_kg * g * R_m ** 2 * period_s ** 2 / (4 * np.pi ** 2 * L_m)
    return {'I': float(I), 'period_s': period_s, 'omega0': float(2 * np.pi / period_s)}


def absolute_inertia_scale(I_reg_norm: np.ndarray, axis_unit: np.ndarray,
                           I_axis_measured: float, *, I_axis_err: float = 0.0,
                           reg_norm_err: float = 0.0) -> dict:
    """Привязка масштаба к нормированному тензору.

    I_reg_norm — тензор из свободного полёта с произвольной нормировкой (например tr=1).
    axis_unit — единичный вектор оси (в той же системе координат), вдоль которой
    измерен абсолютный момент I_axis_measured = n^T I_true n.
    Если I_reg_norm = I_true / lambda, то lambda = I_axis_measured / (n^T I_reg_norm n).
    """
    n = np.asarray(axis_unit, float)
    n = n / np.linalg.norm(n)
    proj = float(n @ I_reg_norm @ n)
    lam = I_axis_measured / proj
    I_abs = lam * I_reg_norm
    rel_err = np.sqrt((I_axis_err / max(I_axis_measured, 1e-30)) ** 2 + reg_norm_err ** 2)
    return {
        'scale_lambda': float(lam),
        'I_abs': I_abs,
        'I_abs_err': abs(lam) * rel_err * np.abs(I_reg_norm),
        'projection': proj,
        'relative_scale_err': float(rel_err),
    }
