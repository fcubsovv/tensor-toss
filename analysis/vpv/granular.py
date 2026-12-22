"""Сыпучее/подвижное наполнение: окно-зависимая эффективная инерция и диссипация.

Модель не является твёрдым телом: уравнения Эйлера не выполняются, потому что
оболочка обменивается моментом с подвижной начинкой. Практическая стратегия:
1) Считать «эффективный» тензор I в скользящих окнах — он меняется со временем,
   а остаток (невязка Эйлера) растёт по сравнению с жёстким эталоном.
2) Сравнить с пустой оболочкой: выделить внутреннюю диссипацию.
3) Описать диссипацию эффективным моментом (вязким/кулоновским) и временем
   затухания энергии; отдельно измерить высокочастотную «дрожь» акселерометров.
"""
from __future__ import annotations

import numpy as np

from .inertia_id import identify_inertia_momentum, inertia_matrix


def windowed_effective_inertia(t: np.ndarray, omega: np.ndarray, *,
                               window_s: float = 0.15, step_s: float = 0.05,
                               min_samples: int = 30) -> list[dict]:
    """Скользящие окна: оценка формы I_eff и невязки Эйлера в каждом окне."""
    t = np.asarray(t, float)
    out = []
    dur = t[-1] - t[0]
    if dur < window_s:
        window_s = dur
    starts = np.arange(t[0], t[-1] - window_s + 1e-9, step_s)
    if len(starts) == 0:
        starts = np.array([t[0]])
    for t0 in starts:
        m = (t >= t0) & (t <= t0 + window_s)
        if np.count_nonzero(m) < min_samples:
            continue
        tw = t[m]
        w = omega[m]
        try:
            res = identify_inertia_momentum(tw, w, exclude_edges_s=0.0)
            n = int(m.sum())
            # энергия по нормированному тензору (форма)
            I_n = res['I_norm']
            E = float(np.mean([0.5 * w[k] @ I_n @ w[k] for k in range(n)]))
            out.append({
                't0': float(t0), 't1': float(t0 + window_s),
                'eigenvalues': res['eigenvalues'],
                'ratios': res['ratios'],
                'residual': res['relative_residual'],
                'condition_number': res['condition_number'],
                'omega_rms': float(np.sqrt(np.mean(w ** 2))),
                'energy_shape': E,
            })
        except np.linalg.LinAlgError:
            continue
    return out


def granular_summary(t: np.ndarray, omega: np.ndarray, acc_residual_norm: np.ndarray | None = None,
                     *, window_s: float = 0.15) -> dict:
    """Сводка по «сыпучему» телу: дрейф эффективного I, невязка, диссипация."""
    wins = windowed_effective_inertia(t, omega, window_s=window_s)
    if not wins:
        return {'error': 'too short'}
    ratios = np.array([w['ratios'] for w in wins])
    residuals = np.array([w['residual'] for w in wins])
    # наклон/дрейф отношений (нормируем на первое окно)
    drift = float(np.max(np.std(ratios / np.maximum(ratios[0], 1e-12), axis=0)))
    # оценка затухания вращения: |omega| ~ exp(-t/tau)
    tn = np.asarray(t, float)
    wm = np.linalg.norm(omega, axis=1)
    if len(tn) > 5:
        # линейная регрессия ln|w| только на положительных значениях
        mask = wm > 0.05 * np.max(wm)
        if np.count_nonzero(mask) > 5:
            p = np.polyfit(tn[mask], np.log(wm[mask]), 1)
            tau = float(-1.0 / p[0]) if p[0] < 0 else float('inf')
        else:
            tau = float('nan')
    else:
        tau = float('nan')
    return {
        'windows': wins,
        'ratio_drift_metric': drift,
        'mean_relative_euler_residual': float(np.mean(residuals)),
        'max_relative_euler_residual': float(np.max(residuals)),
        'rotation_decay_tau_s': tau,
        'hf_acc_residual_rms': float(np.sqrt(np.mean(acc_residual_norm ** 2)))
        if acc_residual_norm is not None else None,
        'interpretation': 'Жёсткий эталон: residual ~ шум, drift ~ 0. '
                          'Сыпучее тело: drift/остаток растут, диссипация быстрее, '
                          'появляется высокочастотная дрожь; при замерзании заполнителя '
                          'в окне поведение снова похоже на жёсткое с другой I_eff.',
    }
