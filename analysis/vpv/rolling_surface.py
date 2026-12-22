"""Контакт с поверхностью: качение/скольжение/удар, оценка трения."""
from __future__ import annotations

import numpy as np


def incline_roll_prediction(alpha_rad: float, I_axis: float, mass: float, R: float,
                            g: float = 9.80665) -> dict:
    """Предсказание для цилиндра/тела качения по наклонной плоскости.

    I_axis — момент инерции относительно оси качения (через ЦМ).
    Качение без проскальзывания: a = g sin(alpha) / (1 + I/(m R^2)).
    Требуемая сила трения f = I a / R^2; коэффициент трения не меньше mu_min.
    """
    k = I_axis / (mass * R * R)
    a_roll = g * np.sin(alpha_rad) / (1.0 + k)
    f_roll = mass * g * np.sin(alpha_rad) * k / (1.0 + k)
    N = mass * g * np.cos(alpha_rad)
    mu_min = f_roll / N if N > 0 else float('inf')
    return {
        'k_gyration_ratio': float(k),
        'a_roll': float(a_roll),
        'alpha_ang_roll': float(a_roll / R),
        'friction_force': float(f_roll),
        'mu_min_no_slip': float(mu_min),
        'note': 'Если доступный mu < mu_min — начинается проскальзывание, '
                'a > alpha_ang * R, связь v = omega R нарушается.',
    }


def slip_prediction(alpha_rad: float, mu: float, I_axis: float, mass: float, R: float,
                    g: float = 9.80665) -> dict:
    """Оценка движения при известном коэффициенте трения (модель Кулона)."""
    a = g * (np.sin(alpha_rad) - mu * np.cos(alpha_rad))
    f = mu * mass * g * np.cos(alpha_rad)
    alpha_ang = f * R / I_axis
    slip_accel = a - alpha_ang * R  # ускорение точки контакта относительно поверхности
    return {
        'a_cm': float(a),
        'alpha_ang': float(alpha_ang),
        'contact_slip_accel': float(slip_accel),
        'rolling': bool(abs(slip_accel) < 1e-6),
    }


def classify_contact_mode(omega_axis: np.ndarray, v_cm: np.ndarray, R: float,
                          tol: float = 0.1) -> dict:
    """Классификация по связи v ≈ omega R (для качения) в окне измерения.

    omega_axis — проекция угловой скорости на ось качения (рад/с),
    v_cm — скорость ЦМ вдоль поверхности (м/с).
    """
    w = np.asarray(omega_axis, float)
    v = np.asarray(v_cm, float)
    # знак зависит от выбранного направления; сравниваем по модулю и корреляции
    pred = np.abs(w) * R
    ratio = np.median(np.abs(v) / np.maximum(pred, 1e-9))
    corr = float(np.corrcoef(np.abs(v), pred)[0, 1]) if len(v) > 2 else float('nan')
    return {
        'ratio_v_over_omegaR': float(ratio),
        'corr_v_omega': corr,
        'rolling_without_slip': bool(abs(ratio - 1.0) < tol and (corr > 0.9 or np.isnan(corr))),
        'sliding': bool(abs(ratio - 1.0) >= tol or (corr < 0.9 and not np.isnan(corr))),
    }


def friction_decay_fit(t: np.ndarray, omega_axis: np.ndarray, *,
                       mode: str = 'viscous') -> dict:
    """Затухание вращения на поверхности/в воздухе.

    mode='viscous': dω/dt = -γ ω → экспоненциальный спад.
    mode='coulomb': dω/dt = -sign(ω) α (постоянное угловое ускорение).
    Возвращает оценку параметров; выбирать модель по графику/остаткам.
    """
    t = np.asarray(t, float)
    w = np.asarray(omega_axis, float)
    if len(t) < 5:
        return {'error': 'too few samples'}
    # численная производная
    dw = np.gradient(w, t)
    if mode == 'viscous':
        mask = np.abs(w) > 0.05 * np.max(np.abs(w))
        gamma = float(-np.sum(w[mask] * dw[mask]) / max(np.sum(w[mask] ** 2), 1e-12))
        pred = -gamma * w
        return {'mode': mode, 'gamma_s-1': gamma, 'tau_s': 1.0 / gamma if gamma > 0 else float('inf'),
                'rms': float(np.sqrt(np.mean((dw - pred) ** 2)))}
    elif mode == 'coulomb':
        mask = np.abs(w) > 0.05 * np.max(np.abs(w))
        alpha = float(-np.median(dw[mask] * np.sign(w[mask])))
        pred = -alpha * np.sign(w)
        return {'mode': mode, 'alpha_rad_s2': alpha,
                'rms': float(np.sqrt(np.mean((dw - pred) ** 2)))}
    else:
        raise ValueError('mode must be viscous or coulomb')
