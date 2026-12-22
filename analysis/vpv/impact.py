"""Модель удара/контакта: импульс, скачок угловой скорости, точка контакта, COR."""
from __future__ import annotations

import numpy as np


def angular_momentum_jump(I_body: np.ndarray, omega_before: np.ndarray,
                          omega_after: np.ndarray, *,
                          R_before: np.ndarray | None = None,
                          R_after: np.ndarray | None = None) -> dict:
    """Изменение момента импульса за удар.

    Если известны ориентации R (body->world) до/после, считаем в мировой системе:
    dL_w = R_after I w_after - R_before I w_before.
    Иначе — в системе тела (приближение короткого удара):
    dL_b = I (w_after - w_before).
    """
    dL_body = I_body @ (omega_after - omega_before)
    if R_before is not None and R_after is not None:
        L_before_w = R_before @ (I_body @ omega_before)
        L_after_w = R_after @ (I_body @ omega_after)
        dL_w = L_after_w - L_before_w
        # приводим к системе тела (средняя ориентация) для сравнения с r_c x J
        Rm = R_after
        dL_body = Rm.T @ dL_w
    return {'dL_body': dL_body, 'dL_norm': float(np.linalg.norm(dL_body))}


def contact_line_from_impulse(tau_vec: np.ndarray, J_vec: np.ndarray) -> dict:
    """Оценка ближайшей к ЦМ точки на линии действия импульса J.

    tau = r_c x J. Компонента r вдоль J не определена (та же линия действия).
    Ближайшая точка: r_perp = (J x tau) / |J|^2.
    Возвращает также невязку tau - r_perp x J.
    """
    J = np.asarray(J_vec, float)
    tau = np.asarray(tau_vec, float)
    n2 = float(J @ J)
    if n2 < 1e-20:
        return {'r_perp': np.zeros(3), 'residual': tau, 'note': 'J~0'}
    r_perp = np.cross(J, tau) / n2
    res = tau - np.cross(r_perp, J)
    return {
        'r_perp': r_perp,
        'distance_from_cm': float(np.linalg.norm(r_perp)),
        'residual': res,
        'residual_norm': float(np.linalg.norm(res)),
        'note': 'Точка определена с точностью до сдвига вдоль J (линия действия).',
    }


def impulse_from_cm_accel(t: np.ndarray, acc_cm_world: np.ndarray,
                          g_world: np.ndarray | None = None) -> dict:
    """Интегрирование ускорения ЦМ в окне контакта.

    acc_cm_world — ускорение ЦМ (не «собственное»), м/с^2, в мировой системе.
    Если на вход дано собственное ускорение n = a - g, передайте g_world,
    чтобы получить a = n + g.
    Возвращает интеграл a dt ≈ Δv и интеграл (a-g) dt.
    """
    a = np.asarray(acc_cm_world, float)
    if g_world is not None:
        a = a + np.asarray(g_world, float)  # если вход был собственным ускорением
    dt = np.diff(t)
    # трапеции
    dv = np.sum(0.5 * (a[1:] + a[:-1]) * dt[:, None], axis=0)
    return {'delta_v': dv, 'delta_v_norm': float(np.linalg.norm(dv)),
            'duration_s': float(t[-1] - t[0])}


def energy_rotational(I: np.ndarray, omega: np.ndarray) -> float:
    return float(0.5 * omega @ I @ omega)


def energy_translational(mass: float, v: np.ndarray) -> float:
    v = np.asarray(v, float)
    return float(0.5 * mass * v @ v)


def restitution_from_energies(E_before: float, E_after: float) -> float:
    """Эффективный коэффициент восстановления по энергии (не классический e!)."""
    if E_before <= 0:
        return float('nan')
    return float(np.sqrt(max(E_after, 0.0) / E_before))


def detect_impact_windows(t: np.ndarray, acc_mag: np.ndarray,
                          threshold_g: float = 5.0,
                          min_gap_s: float = 0.03) -> list[dict]:
    """Выделяет окна ударов по превышению |a| порога (в g)."""
    g = 9.80665
    mask = np.asarray(acc_mag) > threshold_g * g
    events = []
    n = len(t)
    k = 0
    while k < n:
        if mask[k]:
            j = k
            while j < n and mask[j]:
                j += 1
            events.append({'t_start': float(t[k]), 't_end': float(t[j - 1]),
                           'i_start': int(k), 'i_end': int(j - 1),
                           'peak_g': float(np.max(acc_mag[k:j]) / g)})
            k = j
        else:
            k += 1
    # склеиваем близкие события
    merged = []
    for ev in events:
        if merged and ev['t_start'] - merged[-1]['t_end'] < min_gap_s:
            merged[-1]['t_end'] = ev['t_end']
            merged[-1]['i_end'] = ev['i_end']
            merged[-1]['peak_g'] = max(merged[-1]['peak_g'], ev['peak_g'])
        else:
            merged.append(ev)
    return merged
