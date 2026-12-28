"""Скользящая оценка формы тензора инерции и пропорций бокса.

В каждом окне шириной ~0.2 с (параметр `window_s`) решается
регуляризованная система R(t) I omega(t) = L0 (центрирование по времени
исключает L0). Слабая регуляризация к общему тензору формы нужна, потому
что одно короткое окно обычно не возбуждает все три главные оси.

Бокс строится в фиксированных осях B (осях первого датчика), а не по
собственным векторам тензора: из диагональных компонент I_xx, I_yy, I_zz
в B получаются стороны однородного параллелепипеда единичного объёма:
    a_i^2 ∝ I_j + I_k - I_i  (i != j != k).
Поэтому бокс вращается вместе с датчиками, а не «подстраивает» поворот
под мгновенные собственные оси оценки I(t).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.flight import Flight
from ..core.kinematics import orientations
from ..core.tensor import (
    INERTIA_BASIS,
    from_components,
    to_components,
)
from .motion import body_kinematics

DEFAULT_WINDOW_S = 0.2
DEFAULT_PRIOR_WEIGHT = 0.05
MIN_WINDOW_SAMPLES = 8


@dataclass(frozen=True)
class ShapeScan:
    """Результаты скользящего сканирования формы без регуляризации."""

    times: np.ndarray
    starts: np.ndarray
    ends: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    gyro_rms: np.ndarray


@dataclass(frozen=True)
class InertiaTrack:
    """Покадровая форма I/tr(I), оси бокса в B и пропорциональный бокс.

    `axes` — фиксированный базис бокса в B (единичная матрица: оси B/S0);
    `ratios` — отношения диагональных моментов в B к максимальному;
    `box_sides` — стороны бокса вдоль осей B (произведение сторон = 1).
    `inertia` — сырая регуляризованная скользящая оценка I/tr(I) в B до
    проекции диагонали (симметричная, сохраняет внедиагональные компоненты);
    `ratios` и `box_sides` построены по спроецированной диагонали I_B.
    """

    t: np.ndarray
    ratios: np.ndarray
    axes: np.ndarray
    box_sides: np.ndarray
    valid: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    inertia: np.ndarray | None = None


def _cumulative_columns(
    t: np.ndarray,
    omega: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Накопленные X_i,a = R_ij (E_a omega)_j по времени."""
    rotations = orientations(t - t[0], omega)
    basis_momentum = np.einsum("aij,nj->nai", INERTIA_BASIS, omega)
    cols = np.einsum("nij,naj->nia", rotations, basis_momentum)
    outer = np.einsum("nia,nib->nab", cols, cols)
    cum_outer = np.concatenate(
        [np.zeros((1, 6, 6)), np.cumsum(outer, axis=0)], axis=0,
    )
    cum_cols = np.concatenate(
        [np.zeros((1, 3, 6)), np.cumsum(cols, axis=0)], axis=0,
    )
    return cum_outer, cum_cols


def _window_covariance(
    cum_outer: np.ndarray,
    cum_cols: np.ndarray,
    lo: int,
    hi: int,
) -> np.ndarray:
    """Центрированная по времени ковариационная матрица 6x6 окна [lo, hi)."""
    count = hi - lo
    total = cum_outer[hi] - cum_outer[lo]
    mean = cum_cols[hi] - cum_cols[lo]
    return total - np.einsum("ia,ib->ab", mean, mean) / count


def _shifted_window(
    index: int,
    width: int,
    n: int,
) -> tuple[int, int]:
    if n <= width:
        return 0, n
    lo = index - width // 2
    lo = max(0, min(lo, n - width))
    return lo, lo + width


def scan_shape_quality(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    window_s: float = 0.18,
    stride_s: float = 0.01,
) -> ShapeScan:
    """Быстрое скользящее сканирование невязки/обусловленности формы."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    if t.ndim != 1 or omega.shape != (len(t), 3):
        raise ValueError("t and omega shapes are invalid")
    if len(t) < 5:
        raise ValueError("at least 5 samples are required")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("time step must be positive")
    n = len(t)
    width = min(n, max(MIN_WINDOW_SAMPLES, int(round(window_s / dt))))
    stride = max(1, int(round(stride_s / dt)))
    ends = np.arange(width, n + 1, stride)
    if len(ends) == 0 or ends[-1] != n:
        ends = np.unique(np.r_[ends, n])
    starts = ends - width
    times = t[ends - 1]

    cum_outer, cum_cols = _cumulative_columns(t, omega)
    speed_sq = np.sum(omega * omega, axis=1)
    cum_speed = np.concatenate([[0.0], np.cumsum(speed_sq)])
    residual = np.ones(len(ends))
    condition = np.zeros(len(ends))
    gyro_rms = np.sqrt((cum_speed[ends] - cum_speed[starts]) / width)
    for k, (lo, hi) in enumerate(zip(starts, ends)):
        cov = _window_covariance(cum_outer, cum_cols, int(lo), int(hi))
        values = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        trace = float(values.sum())
        residual[k] = np.sqrt(values[0] / trace) if trace > 0 else 1.0
        condition[k] = np.sqrt(
            values[-1] / max(float(values[1]), 1e-30),
        ) if trace > 0 else 0.0
    return ShapeScan(
        times=times,
        starts=starts.astype(int),
        ends=ends.astype(int),
        residual=residual,
        condition=condition,
        gyro_rms=gyro_rms,
    )


BOX_TRIANGLE_MARGIN = 0.92


def _box_margin(fallback: np.ndarray | None) -> float:
    if fallback is None:
        return BOX_TRIANGLE_MARGIN
    ref = np.sort(np.asarray(fallback, float))
    denom = float(ref[0] + ref[1])
    if not np.all(np.isfinite(ref)) or denom <= 0.0:
        return BOX_TRIANGLE_MARGIN
    ratio = float(ref[2] / denom)
    return min(0.995, max(BOX_TRIANGLE_MARGIN, ratio + 0.01))


def _box_feasible(moments: np.ndarray, margin: float = BOX_TRIANGLE_MARGIN) -> bool:
    m = np.sort(np.asarray(moments, float))
    return bool(
        np.all(np.isfinite(m))
        and m[0] > 0.0
        and m[1] > 0.0
        and m[2] <= margin * (m[0] + m[1])
    )


def _clamp_moments(moments: np.ndarray, margin: float) -> np.ndarray:
    m = np.sort(np.asarray(moments, float))
    if not np.all(np.isfinite(m)) or m[0] <= 0.0 or m[1] <= 0.0:
        # Вырожденная/знакопеременная оценка: нейтральный изотропный тензор.
        return np.array([1.0, 1.0, 1.0])
    m = np.maximum(m, 1e-12)
    m[2] = min(m[2], margin * (m[0] + m[1]))
    return np.sort(m)


def _project_moments(
    moments: np.ndarray,
    fallback: np.ndarray | None,
) -> np.ndarray:
    """Привести моменты к устойчивой области пропорций прямоугольного бокса."""
    local = np.sort(np.asarray(moments, float))
    margin = _box_margin(fallback if fallback is not None else None)
    if _box_feasible(local, margin):
        return local
    if fallback is None:
        return _clamp_moments(local, margin)
    ref = np.sort(np.asarray(fallback, float))
    if not _box_feasible(ref, margin):
        ref = _clamp_moments(ref, margin)
    if not np.all(np.isfinite(local)):
        return ref

    def mixed(alpha: float) -> np.ndarray:
        return (1.0 - alpha) * local + alpha * ref

    if not _box_feasible(mixed(1.0), margin):
        return ref
    if _box_feasible(mixed(0.0), margin):
        return local
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _box_feasible(mixed(mid), margin):
            hi = mid
        else:
            lo = mid
    return np.sort(mixed(hi))


def _sides_from_projected(projected: np.ndarray) -> np.ndarray:
    squared = 6.0 * np.array([
        projected[1] + projected[2] - projected[0],
        projected[0] + projected[2] - projected[1],
        projected[0] + projected[1] - projected[2],
    ])
    sides = np.sqrt(np.maximum(squared, 1e-30))
    volume = float(np.cbrt(np.prod(sides)))
    return sides / max(volume, 1e-30)


def box_sides_from_ratios(
    ratios: np.ndarray,
    fallback_ratios: np.ndarray | None = None,
) -> np.ndarray:
    """Стороны пропорционального бокса (произведение сторон = 1).

    ratios — главные моменты в любом масштабе; возвращаются стороны вдоль
    соответствующих главных осей (первая — вдоль минимального момента).
    Для бокса в фиксированных осях B см. `box_sides_from_axis_moments`.
    """
    fallback = None if fallback_ratios is None else np.asarray(fallback_ratios, float)
    projected = _project_moments(ratios, fallback)
    return _sides_from_projected(projected)


def _axis_margin(fallback: np.ndarray | None) -> float:
    if fallback is None:
        return BOX_TRIANGLE_MARGIN
    ref = np.asarray(fallback, float)
    if (ref.shape != (3,) or not np.all(np.isfinite(ref))
            or np.any(ref <= 0.0)):
        return BOX_TRIANGLE_MARGIN
    total = float(ref.sum())
    if total <= 0.0:
        return BOX_TRIANGLE_MARGIN
    ratio = max(
        float(ref[i] / max(total - float(ref[i]), 1e-30))
        for i in range(3)
    )
    return min(0.995, max(BOX_TRIANGLE_MARGIN, ratio + 0.01))


def _axis_feasible(
    moments: np.ndarray,
    margin: float = BOX_TRIANGLE_MARGIN,
) -> bool:
    m = np.asarray(moments, float)
    if (m.shape != (3,) or not np.all(np.isfinite(m))
            or np.any(m <= 0.0)):
        return False
    total = float(m.sum())
    return all(float(m[i]) <= margin * (total - float(m[i])) for i in range(3))


def _axis_reference(
    fallback: np.ndarray | None,
    margin: float,
) -> np.ndarray:
    if fallback is None:
        arr = np.ones(3)
    else:
        arr = np.asarray(fallback, float)
        if (arr.shape != (3,) or not np.all(np.isfinite(arr))
                or np.any(arr <= 0.0)):
            arr = np.ones(3)
        else:
            arr = np.maximum(arr, 1e-12).copy()
    for _ in range(64):
        changed = False
        total = float(arr.sum())
        for i in range(3):
            limit = margin * (total - float(arr[i]))
            if arr[i] > limit:
                arr[i] = limit
                total = float(arr.sum())
                changed = True
        if not changed:
            break
    return arr


def _project_axis_moments(
    moments: np.ndarray,
    fallback: np.ndarray | None,
) -> np.ndarray:
    """Привести диагональные моменты в B к области пропорций бокса.

    Порядок осей B сохраняется (в отличие от `_project_moments`, который
    сортирует главные моменты).
    """
    local = np.asarray(moments, float)
    ref_in = None if fallback is None else np.asarray(fallback, float)
    margin = _axis_margin(ref_in)
    ref = _axis_reference(ref_in, margin)
    if (local.shape != (3,) or not np.all(np.isfinite(local))
            or np.any(local <= 0.0)):
        return ref
    if _axis_feasible(local, margin):
        return local.copy()

    def mixed(alpha: float) -> np.ndarray:
        return (1.0 - alpha) * local + alpha * ref

    if not _axis_feasible(ref, margin):
        return np.ones(3)
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if _axis_feasible(mixed(mid), margin):
            hi = mid
        else:
            lo = mid
    return mixed(hi)


def box_sides_from_axis_moments(
    moments: np.ndarray,
    fallback_moments: np.ndarray | None = None,
) -> np.ndarray:
    """Стороны бокса в фиксированных осях B (порядок осей сохраняется).

    moments — диагональные моменты I_xx, I_yy, I_zz в любом масштабе;
    стороны нормированы на единичный объём и ориентированы вдоль B.
    """
    fallback = (
        None if fallback_moments is None
        else np.asarray(fallback_moments, float)
    )
    projected = _project_axis_moments(moments, fallback)
    return _sides_from_projected(projected)


def track_inertia_shape(
    t: np.ndarray,
    omega: np.ndarray,
    reference_inertia: np.ndarray,
    *,
    window_s: float = DEFAULT_WINDOW_S,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> InertiaTrack:
    """Скользящая форма I(t) в осях B с мягким тяготением к reference_inertia."""
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    if t.ndim != 1 or omega.shape != (len(t), 3):
        raise ValueError("t and omega shapes are invalid")
    if len(t) < MIN_WINDOW_SAMPLES:
        raise ValueError("at least 8 samples are required for inertia tracking")
    if not np.isfinite(window_s) or window_s <= 0.0:
        raise ValueError("window_s must be positive and finite")
    if not np.isfinite(prior_weight) or prior_weight < 0:
        raise ValueError("prior_weight must be finite and non-negative")
    reference = np.asarray(reference_inertia, float)
    if reference.shape != (3, 3):
        raise ValueError("reference_inertia must be (3, 3)")
    reference = 0.5 * (reference + reference.T)
    ref_trace = float(np.trace(reference))
    if ref_trace < 0:
        reference = -reference
        ref_trace = -ref_trace
    if ref_trace <= 0:
        raise ValueError("reference inertia must have positive trace")
    reference = reference / ref_trace

    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("time step must be positive")
    n = len(t)
    width = min(n, max(MIN_WINDOW_SAMPLES, int(round(window_s / dt))))
    cum_outer, cum_cols = _cumulative_columns(t, omega)
    # Бокс живёт в фиксированных осях B (S0): используем диагональ
    # тензора в B, а не его собственные векторы.
    ref_axis = np.diag(reference).copy()
    ref_projected = _project_axis_moments(ref_axis, ref_axis)
    ref_sides = _sides_from_projected(ref_projected)
    ref_ratios = ref_projected / max(float(ref_projected.max()), 1e-30)

    c_ref = to_components(reference)
    ratios = np.tile(ref_ratios, (n, 1))
    sides = np.tile(ref_sides, (n, 1))
    axes = np.tile(np.eye(3), (n, 1, 1))
    inertias = np.tile(reference, (n, 1, 1))
    valid = np.zeros(n, dtype=bool)
    residual = np.ones(n)
    condition = np.zeros(n)
    identity = np.eye(6)

    for k in range(n):
        lo, hi = _shifted_window(k, width, n)
        count = hi - lo
        cov = _window_covariance(cum_outer, cum_cols, lo, hi)
        trace_cov = float(np.trace(cov))
        if trace_cov <= 0.0:
            continue
        lam = prior_weight * trace_cov / 6.0
        if lam > 0.0:
            try:
                components = np.linalg.solve(cov + lam * identity, lam * c_ref)
            except np.linalg.LinAlgError:
                continue
        else:
            _, vectors = np.linalg.eigh(cov)
            components = vectors[:, 0]
        inertia = from_components(components)
        inertia_trace = float(np.trace(inertia))
        if inertia_trace < 0.0:
            inertia = -inertia
            components = -components
            inertia_trace = -inertia_trace
        if inertia_trace <= 0.0:
            continue
        inertia /= inertia_trace
        components /= inertia_trace
        inertias[k] = inertia
        axis_moments = np.diag(inertia)
        projected = _project_axis_moments(axis_moments, ref_axis)
        if not np.all(np.isfinite(projected)) or np.any(projected <= 0.0):
            continue
        ratios[k] = projected / max(float(projected.max()), 1e-30)
        sides[k] = _sides_from_projected(projected)
        axes[k] = np.eye(3)
        valid[k] = True
        residual[k] = np.sqrt(
            max(float(components @ cov @ components), 0.0) / trace_cov,
        )
        values = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        condition[k] = np.sqrt(
            values[-1] / max(float(values[1]), 1e-30),
        )

    if valid.any():
        valid_indices = np.flatnonzero(valid)
        for k in range(n):
            if valid[k]:
                continue
            nearest = valid_indices[np.argmin(np.abs(valid_indices - k))]
            ratios[k] = ratios[nearest]
            sides[k] = sides[nearest]
            axes[k] = axes[nearest]
            inertias[k] = inertias[nearest]
            residual[k] = residual[nearest]
            condition[k] = condition[nearest]
    return InertiaTrack(
        t=t.copy(),
        ratios=ratios,
        axes=axes,
        box_sides=sides,
        valid=valid,
        residual=residual,
        condition=condition,
        inertia=inertias,
    )


def track_flight_inertia(
    flight: Flight,
    body,
    gyro_bias: np.ndarray | None = None,
    *,
    window_s: float = DEFAULT_WINDOW_S,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> InertiaTrack:
    """Удобная обёртка: Flight окна -> omega_B -> скользящая форма."""
    omega, _ = body_kinematics(flight, body, gyro_bias)
    return track_inertia_shape(
        flight.t, omega, body.inertia,
        window_s=window_s, prior_weight=prior_weight,
    )
