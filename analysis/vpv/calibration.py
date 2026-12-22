"""Калибровка IMU: статические смещения, шум, взаимная ориентация и временной сдвиг."""
from __future__ import annotations

import numpy as np

from .mathutils import rotation_between_vector_sets


def estimate_static_bias(acc: np.ndarray, gyro: np.ndarray, t: np.ndarray | None = None,
                         trim_edges: float = 0.1) -> dict:
    """Оценка смещений в покое.

    acc: (N,3) м/с^2 (покой: норма ~ g), gyro: (N,3) рад/с (покой: ~0).
    Возвращает средние, СКО и размах (для контроля дрейфа/температуры).
    """
    acc = np.asarray(acc, float)
    gyro = np.asarray(gyro, float)
    n = len(acc)
    k = int(max(1, round(trim_edges * n)))
    sl = slice(k, n - k) if n > 4 * k + 2 else slice(0, n)
    a = acc[sl]
    g = gyro[sl]
    res = {
        'acc_mean': a.mean(axis=0),
        'acc_std': a.std(axis=0, ddof=1),
        'acc_norm_mean': float(np.mean(np.linalg.norm(a, axis=1))),
        'acc_norm_std': float(np.std(np.linalg.norm(a, axis=1), ddof=1)),
        'gyro_mean': g.mean(axis=0),
        'gyro_std': g.std(axis=0, ddof=1),
        'gyro_peak_to_peak': np.ptp(g, axis=0),
        'n_samples': int(len(a)),
        'duration_s': float(len(a) * np.median(np.diff(t))) if t is not None and len(t) > 1 else None,
    }
    return res


def calibrate_accel_six_position(measurements: dict[str, np.ndarray], g: float = 9.80665) -> dict:
    """Калибровка акселерометра по 6 положениям (каждая грань вверх).

    measurements: dict имя_положения -> (N,3) средние/сырые отсчёты в м/с^2.
    Ожидаемые истинные векторы (в осях датчика в покое акселерометр измеряет
    +g по оси, направленной вверх). Положения: '+x','-x','+y','-y','+z','-z'.
    Оцениваем bias b и диагональную матрицу масштабов/знаков S (упрощённо;
    полная калибровка включает недиагональные ошибки, но для старта достаточно).
    """
    axes = {
        '+x': np.array([g, 0, 0]), '-x': np.array([-g, 0, 0]),
        '+y': np.array([0, g, 0]), '-y': np.array([0, -g, 0]),
        '+z': np.array([0, 0, g]), '-z': np.array([0, 0, -g]),
    }
    rows_A, rows_b = [], []
    for name, meas in measurements.items():
        m = np.asarray(meas, float).reshape(-1, 3).mean(axis=0)
        target = axes[name]
        # модель: m = diag(s) * target + b
        for j in range(3):
            row = np.zeros(4)
            row[j] = target[j]
            row[3] = 1.0
            rows_A.append(row)
            rows_b.append(m[j])
    A = np.array(rows_A)
    sol, *_ = np.linalg.lstsq(A, np.array(rows_b), rcond=None)
    scale = sol[:3]
    bias = sol[3]
    residual = A @ sol - np.array(rows_b)
    return {
        'scale': scale,
        'bias': bias,
        'residual_rms': float(np.sqrt(np.mean(residual ** 2))),
    }


def estimate_relative_rotation(omega_ref: np.ndarray, omega_other: np.ndarray) -> dict:
    """Оценка R такой, что omega_other ≈ R @ omega_ref (по многим отсчётам).

    Требуется возбуждение вращением по разным осям (не одна ось!).
    """
    w_ref = np.asarray(omega_ref, float)
    w_oth = np.asarray(omega_other, float)
    R = rotation_between_vector_sets(w_ref, w_oth)
    pred = w_ref @ R.T
    res = w_oth - pred
    return {
        'R': R,
        'residual_rms': float(np.sqrt(np.mean(res ** 2))),
        'relative_residual': float(np.linalg.norm(res) / max(np.linalg.norm(w_oth), 1e-15)),
        'singular_values_omega': np.linalg.svd(w_ref, compute_uv=False),
    }


def estimate_time_offset(t: np.ndarray, sig_ref: np.ndarray, sig_other: np.ndarray,
                         max_lag_s: float = 0.01, fs: float = 800.0) -> dict:
    """Грубая оценка взаимного временного сдвига по корреляции скалярных сигналов.

    sig_ref, sig_other: (N,) или (N,3) — лучше использовать |omega| или компоненту,
    которая меняется во времени. Положительный lag означает, что other отстаёт?
    Определяется по максимуму кросс-корреляции: sig_other(t) ≈ sig_ref(t - lag).
    """
    from scipy.signal import correlate
    a = np.asarray(sig_ref, float)
    b = np.asarray(sig_other, float)
    if a.ndim > 1:
        a = a[:, 0]
    if b.ndim > 1:
        b = b[:, 0]
    a = a - a.mean()
    b = b - b.mean()
    corr = correlate(b, a, mode='full')
    lags = np.arange(-len(a) + 1, len(b))
    max_lag = int(round(max_lag_s * fs))
    mask = np.abs(lags) <= max_lag
    if not np.any(mask):
        return {'lag_s': 0.0, 'peak_corr': 0.0}
    idx = np.argmax(corr[mask])
    lag_samples = lags[mask][idx]
    peak = corr[mask][idx] / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-15)
    return {'lag_s': float(lag_samples / fs), 'lag_samples': int(lag_samples),
            'peak_corr': float(peak)}


def noise_spectrum(t: np.ndarray, x: np.ndarray, fs: float | None = None) -> dict:
    """Оценка спектральной плотности шума (для отчёта по погрешностям)."""
    x = np.asarray(x, float)
    if fs is None:
        fs = 1.0 / np.median(np.diff(t))
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x - x.mean()
    n = len(x)
    w = np.hanning(n)
    X = np.fft.rfft(x * w)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    psd = (np.abs(X) ** 2) / (fs * np.sum(w ** 2))
    # ASD в высокочастотной полосе (выше 0.4 Найквиста)
    hf = f > 0.4 * fs / 2
    asd = float(np.sqrt(np.median(psd[hf]))) if np.any(hf) else float('nan')
    return {'f': f, 'psd': psd, 'asd_hf': asd}
