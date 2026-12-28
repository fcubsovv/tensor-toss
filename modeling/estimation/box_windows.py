"""Оценка a, b, c по временным окнам внутри полёта."""

import numpy as np

from ..ingest.multi_throw_splitter import split_throws_from_grid

WINDOW_S = 0.40      # окна короче ~0.4 с на throw_101 дают отрицательные c^2
STEP_S = 0.04
SPAN_S = 0.04        # интервал интегрирования уравнения Эйлера
MIN_FLIGHT_S = 0.35  # более короткие «полёты» (отскоки) не используются
MIN_C_TO_A = 0.25    # окно с более плоским телом считается ненадёжным


def action(w):
    x, y, z = w
    return np.array([[x, 0, 0, y, z, 0], [0, y, 0, x, 0, z], [0, 0, z, 0, x, y]])


def skew(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def fused_gyro(grid):
    """Среднее двух гироскопов в осях датчика 0, слегка сглаженное."""
    w0, w1 = grid.gyro_0, grid.gyro_1
    u, _, vt = np.linalg.svd(w1.T @ w0)
    c1 = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    w = 0.5 * (w0 + w1 @ c1)
    k = max(1, int(round(0.016 / grid.dt_s))) | 1
    pad = np.pad(w, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, i], np.ones(k) / k, "valid") for i in range(3)], 1)


def fit_box(w, dt):
    """I(w_end - w_start) + integral(w x I w) = 0, trace(I) = 1.

    Возвращает (abc, оси, ok). Отрицательное значение в abc означает, что
    соответствующий квадрат размера < 0, то есть такого тела не существует.
    """
    span = max(1, int(round(SPAN_S / dt)))
    L = np.array([action(v) for v in w])
    K = np.array([skew(v) @ action(v) for v in w])
    cum = np.zeros_like(K)
    cum[1:] = np.cumsum(0.5 * dt * (K[1:] + K[:-1]), axis=0)
    A = (L[span:] - L[:-span] + cum[span:] - cum[:-span]).reshape(-1, 6)
    th = np.linalg.svd(A, full_matrices=False)[2][-1]
    th = th / th[:3].sum()
    I = np.array([[th[0], th[3], th[4]], [th[3], th[1], th[5]], [th[4], th[5], th[2]]])
    moments, axes = np.linalg.eigh(I)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    q = 6 * (moments.sum() - 2 * moments)  # относительные единицы (масса = 1)
    abc = np.sign(q) * np.sqrt(np.abs(q))
    ok = bool(np.all(moments > 0) and abc[2] >= MIN_C_TO_A * abc[0])
    return abc, axes, ok


def estimate_box_windows(grid):
    """Вернуть (dims (N,3), главные оси (3,3), measured (N,))."""
    dt, t = grid.dt_s, grid.t_s
    w = fused_gyro(grid)
    throws = split_throws_from_grid(grid, min_flight_duration_s=0.12, keep_short_degraded=True)

    centers, values, axes = [], [], None
    measured = np.zeros(len(t), dtype=bool)
    for thr in throws:
        lo, hi = thr.flight_slice.start, thr.flight_slice.stop
        dur = (hi - lo) * dt
        if dur < MIN_FLIGHT_S:
            print(f"{thr.throw_id}: {dur:.2f} с, слишком коротко, пропуск")
            continue
        abc, ax, ok = fit_box(w[lo:hi], dt)
        print(f"{thr.throw_id}: весь полёт {t[lo]:.2f}-{t[hi - 1]:.2f} с  abc={abc.round(2)} ok={ok}")
        if not ok:
            continue
        axes = ax if axes is None else axes
        measured[lo:hi] = True
        n = min(int(round(WINDOW_S / dt)), hi - lo)
        good = 0
        for s in range(lo, hi - n + 1, max(1, int(round(STEP_S / dt)))):
            d, _, ok_w = fit_box(w[s:s + n], dt)
            mid = t[s + n // 2]
            print(f"   окно {t[s]:.2f}-{t[s + n - 1]:.2f}  abc={d.round(2)}  {'ok' if ok_w else 'отброшено'}")
            if ok_w:
                centers.append(mid)
                values.append(d)
                good += 1
        if not good:  # запасной вариант: одна форма на весь полёт
            centers.append(t[(lo + hi) // 2])
            values.append(abc)

    if not values:
        raise ValueError("Нет ни одного надёжного участка полёта.")

    values = np.array(values)
    dims = np.stack([np.interp(t, centers, values[:, i]) for i in range(3)], 1)
    return dims, axes, measured
