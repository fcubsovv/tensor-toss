"""Скользящая оценка формы тензора инерции и пропорций бокса.

В каждом окне шириной ~0.4 с решается регуляризованная система
R(t) I omega(t) = L0 (центрирование по времени исключает L0). Слабая
регуляризация к общему тензору формы нужна, потому что одно короткое окно
обычно не возбуждает все три главные оси. Из отношений главных моментов
строятся стороны однородного параллелепипеда с единичным объёмом:
    a_i^2 ∝ I_j + I_k - I_i  (i != j != k).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.flight import Flight
from ..core.kinematics import orientations
from ..core.tensor import (
    INERTIA_BASIS,
    from_components,
    principal,
    to_components,
)
from .motion import body_kinematics

DEFAULT_WINDOW_S = 0.4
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
    """Покадровая форма I/tr(I), главные оси и пропорциональный бокс."""

    t: np.ndarray
    ratios: np.ndarray
    axes: np.ndarray
    box_sides: np.ndarray
    valid: np.ndarray
    residual: np.ndarray
    condition: np.ndarray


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
    """
    fallback = None if fallback_ratios is None else np.asarray(fallback_ratios, float)
    projected = _project_moments(ratios, fallback)
    return _sides_from_projected(projected)


def _align_axes(axes: np.ndarray, previous: np.ndarray | None) -> np.ndarray:
    if previous is None:
        return axes
    aligned = axes.copy()
    for j in range(3):
        if float(np.dot(aligned[:, j], previous[:, j])) < 0.0:
            aligned[:, j] *= -1.0
    return aligned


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
    if prior_weight < 0:
        raise ValueError("prior_weight must be non-negative")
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
    reference_principal = principal(reference)
    ref_moments = reference_principal.moments
    if not _box_feasible(ref_moments):
        # Некорректная ссылка (например, один короткий ранг-дефицитный полёт):
        # регуляризуем к ближайшему допустимому положительному тензору.
        ref_moments = _project_moments(ref_moments, None)
        reference = (
            reference_principal.axes * ref_moments
        ) @ reference_principal.axes.T
        reference /= max(float(np.trace(reference)), 1e-30)
    ref_sides = box_sides_from_ratios(ref_moments)
    ref_ratios = ref_moments / max(float(ref_moments[-1]), 1e-30)

    c_ref = to_components(reference)
    ratios = np.tile(ref_ratios, (n, 1))
    sides = np.tile(ref_sides, (n, 1))
    axes = np.tile(reference_principal.axes, (n, 1, 1))
    valid = np.zeros(n, dtype=bool)
    residual = np.ones(n)
    condition = np.zeros(n)
    previous_axes = None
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
        decomposed = principal(inertia)
        local_moments = decomposed.moments
        projected = _project_moments(local_moments, ref_moments)
        if float(projected[-1]) <= 0.0:
            continue
        ratios[k] = projected / projected[-1]
        sides[k] = _sides_from_projected(projected)
        axes[k] = _align_axes(decomposed.axes, previous_axes)
        previous_axes = axes[k]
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
