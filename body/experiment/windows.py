"""Автоматический поиск свободных полётов в полной записи CSV.

Сканирование скользящей формы находит участки с вращательным возбуждением,
по одному датчику оценивается геометрия a_0 = M rho_0, а низкое остаточное
ускорение |a_0 - M rho_0| < 0.55 g выделяет свободный полёт. Затем общий
фит уточняет окна и исключает низкоинформативные/несовместимые по форме.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.constants import STANDARD_GRAVITY
from ..core.flight import Flight
from ..core.tensor import to_components
from ..identification.fit import FlightFit, fit_flights
from ..identification.geometry import rivals_matrices
from ..identification.inertia import shape_system
from ..identification.motion import body_kinematics
from ..identification.tracking import scan_shape_quality


@dataclass(frozen=True)
class DetectConfig:
    """Пороги автоматического выделения окон свободного полёта."""

    scan_window_s: float = 0.18
    scan_stride_s: float = 0.01
    scan_shape_residual: float = 0.06
    scan_condition_min: float = 2.5
    scan_gyro_rms_min: float = 0.8
    external_acc_max_g: float = 0.55
    min_flight_s: float = 0.10
    edge_trim_s: float = 0.01
    min_gyro_rad_s: float = 0.5
    window_gap_s: float = 0.025
    cluster_gap_s: float = 0.35
    max_shape_residual: float = 0.04
    rest_gyro_max_rad_s: float = 0.25
    rest_acc_tol_g: float = 0.08
    rest_min_s: float = 0.03
    rho_trim_quantile: float = 0.45
    rho_trim_iterations: int = 8
    rho_min_segment_s: float = 0.04
    seed_limit: int = 4


@dataclass(frozen=True)
class DetectedWindow:
    """Найденное окно полёта и его качество относительно общего фита."""

    start_s: float
    end_s: float
    included: bool
    shape_residual: float
    mean_omega_rad_s: float
    max_omega_rad_s: float
    samples: int
    quality: str = "ok"

    @property
    def duration_s(self) -> float:
        return float(self.end_s - self.start_s)


@dataclass(frozen=True)
class DetectedFlights:
    """Результат авторазбора: окна, общий фит и оценка смещений gyro."""

    windows: tuple[DetectedWindow, ...]
    fit: FlightFit
    gyro_bias: np.ndarray
    rest_windows_s: tuple[tuple[float, float], ...]
    diagnostics: dict


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, bool)
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def _merge_runs(
    runs: list[tuple[int, int]],
    gap_samples: int,
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= gap_samples:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _rest_estimate(
    flight: Flight,
    cfg: DetectConfig,
) -> tuple[np.ndarray, tuple[tuple[float, float], ...], str]:
    t = flight.t
    n = len(t)
    m = flight.n_sensors
    gyro_norm = np.linalg.norm(flight.gyro, axis=2)
    gyro_max = np.max(gyro_norm, axis=0)
    acc_mag = np.median(np.linalg.norm(flight.acc, axis=2), axis=0)
    mask = (
        (gyro_max < cfg.rest_gyro_max_rad_s)
        & (np.abs(acc_mag - STANDARD_GRAVITY)
           < cfg.rest_acc_tol_g * STANDARD_GRAVITY)
    )
    dt = float(np.median(np.diff(t)))
    runs = [
        (a, b) for a, b in _runs(mask)
        if (b - a) * dt >= cfg.rest_min_s
    ]
    rest_spans = tuple(
        (float(t[a]), float(t[b - 1])) for a, b in runs
    )
    if int(mask.sum()) >= max(8, int(0.01 * n)):
        bias = np.median(flight.gyro[:, mask, :], axis=1)
        method = "rest_median"
    else:
        k = max(5, n // 50)
        idx = np.argpartition(gyro_max, min(k, n) - 1)[:min(k, n)]
        if len(idx) > 0 and float(np.median(gyro_max[idx])) < 0.5:
            bias = np.median(flight.gyro[:, idx, :], axis=1)
            method = "lowest_gyro_median"
        else:
            bias = np.zeros((m, 3))
            method = "zero"
    return np.asarray(bias, float), rest_spans, method


def _savgol_window(t: np.ndarray, time_s: float = 0.04) -> int:
    dt = float(np.median(np.diff(t)))
    window = max(5, int(round(time_s / dt)))
    if window % 2 == 0:
        window -= 1
    return max(window, 5)


def _candidate_segments(
    flight: Flight,
    omega_ref: np.ndarray,
    cfg: DetectConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Участки для черновой оценки rho_0 и матрица M(t)."""
    t = flight.t
    n = len(t)
    dt = float(np.median(np.diff(t)))
    scan = scan_shape_quality(
        t, omega_ref,
        window_s=cfg.scan_window_s,
        stride_s=cfg.scan_stride_s,
    )
    good = (
        (scan.residual < cfg.scan_shape_residual)
        & (scan.condition > cfg.scan_condition_min)
        & (scan.gyro_rms > cfg.scan_gyro_rms_min)
    )
    mask = np.zeros(n, dtype=bool)
    for lo, hi in zip(scan.starts[good], scan.ends[good]):
        mask[int(lo):int(hi)] = True
    gap = max(1, int(round(0.06 / dt)))
    min_len = max(5, int(round(cfg.rho_min_segment_s / dt)))
    segments = [
        (a, b) for a, b in _merge_runs(_runs(mask), gap)
        if b - a >= min_len
    ]
    sav = _savgol_window(t)
    matrices = rivals_matrices(t, omega_ref, sav)
    return matrices, np.asarray(segments, dtype=int).reshape(-1, 2)


def _robust_rho(
    matrices: np.ndarray,
    accelerations: np.ndarray,
    quantile: float,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(matrices)
    if n == 0:
        raise ValueError("empty segment")
    k = max(10, int(round(quantile * n)))
    k = min(k, n)
    keep = np.ones(n, dtype=bool)
    rho = np.zeros(3)
    for _ in range(iterations):
        a_mat = matrices[keep].reshape(-1, 3)
        b_vec = accelerations[keep].reshape(-1)
        rho = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]
        residual = np.linalg.norm(
            accelerations - np.einsum("nij,j->ni", matrices, rho),
            axis=1,
        )
        idx = np.argpartition(residual, k - 1)[:k]
        new_keep = np.zeros(n, dtype=bool)
        new_keep[idx] = True
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    residual = np.linalg.norm(
        accelerations - np.einsum("nij,j->ni", matrices, rho),
        axis=1,
    )
    return rho, residual, keep


def _find_free_runs(
    flight: Flight,
    rho0: np.ndarray,
    matrices: np.ndarray,
    omega_ref: np.ndarray,
    cfg: DetectConfig,
) -> list[tuple[int, int]]:
    t = flight.t
    dt = float(np.median(np.diff(t)))
    n = len(t)
    a0 = flight.acc[0]
    external = np.linalg.norm(
        a0 - np.einsum("nij,j->ni", matrices, rho0), axis=1,
    )
    low = external < cfg.external_acc_max_g * STANDARD_GRAVITY
    gap = max(1, int(round(cfg.window_gap_s / dt)))
    runs = _merge_runs(_runs(low), gap)
    edge = max(1, int(round(cfg.edge_trim_s / dt)))
    min_samples = max(5, int(round(cfg.min_flight_s / dt)))
    raw: list[tuple[int, int]] = []
    for a, b in runs:
        if b - a < max(5, int(round(0.7 * min_samples))):
            continue
        a2 = min(a + edge, b - 1)
        b2 = max(a2 + 1, b - edge)
        if b2 - a2 < min_samples:
            continue
        if float(t[b2 - 1] - t[a2]) < cfg.min_flight_s - 1e-12:
            continue
        if float(np.median(np.linalg.norm(omega_ref[a2:b2], axis=1))) < (
            cfg.min_gyro_rad_s
        ):
            continue
        raw.append((a2, b2))
    clustered: list[tuple[int, int]] = []
    for a, b in raw:
        if clustered and t[a] - t[clustered[-1][1] - 1] < cfg.cluster_gap_s:
            pa, pb = clustered[-1]
            if (b - a) > (pb - pa):
                clustered[-1] = (a, b)
        else:
            clustered.append((a, b))
    return clustered


def window_shape_residual(
    flight: Flight,
    body,
    gyro_bias: np.ndarray,
    start_s: float,
    end_s: float,
) -> tuple[float, np.ndarray]:
    """Невязка формы окна против общего I и omega_B окна."""
    window = flight.between(float(start_s), float(end_s))
    omega, _ = body_kinematics(window, body, gyro_bias)
    system = shape_system(window.t - window.t[0], omega)
    norm = float(np.linalg.norm(system))
    components = to_components(body.inertia)
    residual = (
        float(np.linalg.norm(system @ components) / norm)
        if norm > 0.0 else 1.0
    )
    return residual, omega


def _fit_windows(
    flight: Flight,
    windows: list[tuple[int, int]],
    gyro_bias: np.ndarray,
    rotations: np.ndarray | None = None,
) -> FlightFit:
    t = flight.t
    slices = [
        flight.between(float(t[a]), float(t[b - 1]))
        for a, b in windows
    ]
    return fit_flights(slices, gyro_bias=gyro_bias, rotations=rotations)


def detect_flights(
    flight: Flight,
    config: DetectConfig | None = None,
    *,
    rotations: np.ndarray | None = None,
) -> DetectedFlights:
    """Автоматически найти окна свободного полёта и собрать общий фит."""
    cfg = config or DetectConfig()
    t = np.asarray(flight.t, float)
    n = len(t)
    if n < 8:
        raise ValueError("record has too few samples")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        raise ValueError("record time step must be positive")

    gyro_bias, rest_spans, bias_method = _rest_estimate(flight, cfg)
    omega_ref = flight.gyro[0] - gyro_bias[0]
    matrices, segments = _candidate_segments(flight, omega_ref, cfg)
    if len(segments) == 0:
        raise ValueError("no free-flight candidates found")

    a0 = flight.acc[0]
    best = None
    for a, b in segments:
        segment_matrices = matrices[a:b]
        segment_acc = a0[a:b]
        if len(segment_matrices) < 15:
            continue
        rho, _, _ = _robust_rho(
            segment_matrices, segment_acc,
            cfg.rho_trim_quantile, cfg.rho_trim_iterations,
        )
        external = np.linalg.norm(
            a0 - np.einsum("nij,j->ni", matrices, rho), axis=1,
        )
        score = int(np.count_nonzero(
            external < cfg.external_acc_max_g * STANDARD_GRAVITY,
        ))
        if best is None or score > best[0]:
            best = (score, rho)
    if best is None:
        raise ValueError("no free-flight candidates found")
    rho0 = best[1]

    raw_windows = _find_free_runs(flight, rho0, matrices, omega_ref, cfg)
    if not raw_windows:
        raise ValueError("no free-flight windows found")

    excitation = [
        float(t[b - 1] - t[a])
        * float(np.median(np.linalg.norm(omega_ref[a:b], axis=1)))
        for a, b in raw_windows
    ]
    order = np.argsort(excitation)[::-1][:max(1, cfg.seed_limit)]
    best_seed = None
    for seed_idx in order:
        try:
            seed_fit = _fit_windows(
                flight, [raw_windows[int(seed_idx)]], gyro_bias, rotations,
            )
        except ValueError:
            continue
        residuals = [
            window_shape_residual(
                flight, seed_fit.body, gyro_bias,
                float(t[a]), float(t[b - 1]),
            )[0]
            for a, b in raw_windows
        ]
        inliers = {
            i for i, r in enumerate(residuals)
            if r <= cfg.max_shape_residual
        }
        inliers.add(int(seed_idx))
        mass = float(sum(excitation[i] for i in inliers))
        score = (len(inliers), mass)
        if best_seed is None or score > best_seed[0]:
            best_seed = (score, inliers)
    if best_seed is None:
        raise ValueError("could not fit a free-flight window")

    included = set(best_seed[1])
    fit = None
    residuals = []
    for _ in range(4):
        try:
            fit = _fit_windows(
                flight, [raw_windows[i] for i in sorted(included)], gyro_bias,
                rotations,
            )
        except ValueError:
            included = {min(included)}
            fit = _fit_windows(
                flight, [raw_windows[i] for i in sorted(included)], gyro_bias,
                rotations,
            )
        residuals = [
            window_shape_residual(
                flight, fit.body, gyro_bias,
                float(t[a]), float(t[b - 1]),
            )[0]
            for a, b in raw_windows
        ]
        new_included = {
            i for i, r in enumerate(residuals)
            if r <= cfg.max_shape_residual
        }
        if not new_included:
            new_included = {int(np.argmin(residuals))}
        if new_included == included:
            break
        included = new_included

    shape_moments = np.asarray(fit.body.principal().moments, float)
    shape_valid = bool(
        np.all(np.isfinite(shape_moments))
        and shape_moments[0] > 0.0
        and shape_moments[0] + shape_moments[1] > shape_moments[2]
    )
    windows = []
    for i, (a, b) in enumerate(raw_windows):
        residual, omega = window_shape_residual(
            flight, fit.body, gyro_bias, float(t[a]), float(t[b - 1]),
        )
        speeds = np.linalg.norm(omega, axis=1)
        included_flag = i in included
        if not included_flag:
            quality = "low_shape_consistency"
        elif shape_valid:
            quality = "ok"
        else:
            quality = "invalid_shape"
        windows.append(DetectedWindow(
            start_s=float(t[a]),
            end_s=float(t[b - 1]),
            included=included_flag,
            shape_residual=residual,
            mean_omega_rad_s=float(np.mean(speeds)),
            max_omega_rad_s=float(np.max(speeds)),
            samples=int(b - a),
            quality=quality,
        ))

    diagnostics = {
        "detector": {
            "scan_window_s": cfg.scan_window_s,
            "scan_stride_s": cfg.scan_stride_s,
            "external_acc_max_g": cfg.external_acc_max_g,
            "min_flight_s": cfg.min_flight_s,
            "max_shape_residual": cfg.max_shape_residual,
        },
        "gyro_bias_method": bias_method,
        "rho0_m": rho0,
        "candidates": int(len(raw_windows)),
        "included": int(len(included)),
        "seed_count": int(len(order)),
    }
    return DetectedFlights(
        windows=tuple(windows),
        fit=fit,
        gyro_bias=gyro_bias,
        rest_windows_s=rest_spans,
        diagnostics=diagnostics,
    )
