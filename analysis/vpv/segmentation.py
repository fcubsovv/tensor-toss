"""Сегментация записи на фазы: покой/бросок/свободный полёт/удар/покой."""
from __future__ import annotations

import numpy as np


def detect_phases(
    t: np.ndarray,
    acc_mag: np.ndarray,
    omega_mag: np.ndarray,
    *,
    acc_high_g: float = 25.0,
    acc_low_g: float = 2.0,
    omega_jump: float = 5.0,
    min_flight_s: float = 0.15,
) -> dict:
    """Простая эвристическая разметка фаз по одному/усреднённому датчику.

    acc_mag: |a| в м/с^2 (собственное ускорение; в покое ~9.81, в свободном
    полёте у ЦМ ~0, но у смещённых датчиков осциллирует из-за вращения).
    omega_mag: |omega| рад/с.

    Возвращает маски фаз (bool-массивы) и список интервалов свободного полёта.
    Порог требует подстройки под конкретную установку; для анализа всегда
    полезно смотреть график и иметь ручную разметку (кнопка/видео).
    """
    t = np.asarray(t, float)
    a = np.asarray(acc_mag, float)
    w = np.asarray(omega_mag, float)
    n = len(t)
    # контакт/бросок: большие |a| или резкие скачки |omega|
    dw = np.abs(np.gradient(w, t))
    contact = (a > acc_high_g) | (dw > omega_jump * 5.0)
    # сглаживаем маску контакта окном ~15 мс
    dt = np.median(np.diff(t))
    win = max(1, int(round(0.015 / dt)))
    kernel = np.ones(win)
    contact_s = np.convolve(contact.astype(float), kernel, mode='same') > 0
    # свободный полёт: не контакт и достаточно длинный интервал
    flight = ~contact_s
    intervals = []
    k = 0
    while k < n:
        if flight[k]:
            j = k
            while j < n and flight[j]:
                j += 1
            if t[j - 1] - t[k] >= min_flight_s:
                intervals.append((float(t[k]), float(t[j - 1])))
            k = j
        else:
            k += 1
    flight_mask = np.zeros(n, bool)
    for t0, t1 in intervals:
        flight_mask |= (t >= t0) & (t <= t1)
    # покой: |a| около g и |omega| маленькая
    rest = (np.abs(a - 9.80665) < 1.0) & (w < 0.3) & (~contact_s)
    return {
        'flight_mask': flight_mask,
        'contact_mask': contact_s,
        'rest_mask': rest,
        'flight_intervals': intervals,
        'contact_events': _events(contact_s, t),
    }


def _events(mask: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    out = []
    n = len(mask)
    k = 0
    while k < n:
        if mask[k]:
            j = k
            while j < n and mask[j]:
                j += 1
            out.append((float(t[k]), float(t[j - 1])))
            k = j
        else:
            k += 1
    return out


def slice_intervals(t: np.ndarray, signals: np.ndarray, intervals: list[tuple[float, float]],
                    margin_s: float = 0.0) -> list[dict]:
    """Вырезает окна из массива signals (N,...) по интервалам времени."""
    out = []
    for t0, t1 in intervals:
        t0m, t1m = t0 + margin_s, t1 - margin_s
        if t1m <= t0m:
            continue
        m = (t >= t0m) & (t <= t1m)
        if np.count_nonzero(m) < 3:
            continue
        out.append({'t0': t0m, 't1': t1m, 't': t[m], 'signals': signals[m]})
    return out
