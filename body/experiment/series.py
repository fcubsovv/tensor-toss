"""Метрики серий бросков: обнаружение файлов, форма, I(t) и кривые.

Здесь только численная логика над уже построенными объектами ядра
(`Flight`, `DetectedFlights`, `Trajectory`, `InertiaTrack`,
`SmoothInertiaTrack`): без чтения `.bin`, без host- и GUI-кода.  Загрузка
файлов и сборка отчёта живут в `analysis/throw_series.py`.

Номинальные массы серий взяты из постановки/старого отчёта
`reports/A/throw_series_report.md` (серия 1 — пустой контейнер 93 г, далее
+30, +120, +210, +353 г).  В самих записях масса не измеряется, поэтому
это **номинальные**, а не измеренные значения.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from ..core.flight import Flight
from ..core.kinematics import orientations
from ..core.tensor import to_components

# Номинальные массы постановки (кг); см. reports/A/throw_series_report.md.
NOMINAL_MASSES_KG: dict[int, float] = {
    1: 0.093,
    2: 0.123,
    3: 0.213,
    4: 0.303,
    5: 0.446,
}
NOMINAL_MASS_NOTES: dict[int, str] = {
    1: "пустой контейнер 93 г",
    2: "+30 г бобов (123 г)",
    3: "+120 г (213 г)",
    4: "+210 г (303 г)",
    5: "+353 г, в т.ч. часть риса (446 г)",
}

# Пороги насыщения из постановки/старого отчёта.  Полные шкалы BMI160:
# ±2000 °/с = 34.91 рад/с и ±16 g = 156.9 м/с²; 34.5 и 150 — чуть более
# строгие пороги, чтобы не путать клиппинг с предклиппингом.
GYRO_SAT_RAD_S = 34.5
ACC_SAT_M_S2 = 150.0

FILENAME_RE = re.compile(r"^throw_(\d+)")


def parse_series_number(name: str | Path) -> int | None:
    """Номер серии по первой цифре числового суффикса имени файла."""
    match = FILENAME_RE.match(Path(name).name)
    if match is None:
        return None
    digits = match.group(1)
    return int(digits[0]) if digits else None


def nominal_mass_kg(series: int | None) -> float | None:
    """Номинальная масса серии, кг (не измерение)."""
    if series is None:
        return None
    return NOMINAL_MASSES_KG.get(int(series))


def discover_recordings(root: str | Path, pattern: str = "throw_*.bin") -> list[Path]:
    """Найти записи `throw_*.bin` в каталоге и упорядочить по серии/номеру."""
    base = Path(root)
    paths = [p for p in base.glob(pattern) if p.is_file()]

    def key(path: Path) -> tuple[int, int, str]:
        series = parse_series_number(path)
        match = FILENAME_RE.match(path.name)
        number = int(match.group(1)) if match else 10 ** 9
        return (
            series if series is not None else 99,
            number,
            path.name,
        )

    return sorted(paths, key=key)


def shape_moments_valid(moments: np.ndarray) -> bool:
    """Допустима ли форма: моменты конечны, PD и выполнено треугольное неравенство."""
    m = np.asarray(moments, float)
    if m.shape != (3,) or not np.all(np.isfinite(m)):
        return False
    return bool(
        m[0] > 0.0
        and m[1] > 0.0
        and m[2] > 0.0
        and m[0] + m[1] > m[2]
    )


def saturation_metrics(flight: Flight) -> dict:
    """Счётчики насыщения gyro/acc: компоненты и отсчёты с превышением порога."""
    gyro = np.asarray(flight.gyro, float)
    acc = np.asarray(flight.acc, float)
    gyro_mask = np.abs(gyro) >= GYRO_SAT_RAD_S
    acc_mask = np.abs(acc) >= ACC_SAT_M_S2
    n = int(len(flight.t))
    gyro_components = int(np.count_nonzero(gyro_mask))
    acc_components = int(np.count_nonzero(acc_mask))
    gyro_samples = int(np.count_nonzero(gyro_mask.any(axis=2).any(axis=0)))
    acc_samples = int(np.count_nonzero(acc_mask.any(axis=2).any(axis=0)))
    return {
        "samples": n,
        "thresholds": {
            "gyro_rad_s": GYRO_SAT_RAD_S,
            "acc_m_s2": ACC_SAT_M_S2,
        },
        "gyro_components": gyro_components,
        "acc_components": acc_components,
        "gyro_samples": gyro_samples,
        "acc_samples": acc_samples,
        "gyro_fraction": gyro_components / (3 * flight.n_sensors * n)
        if n and flight.n_sensors else float("nan"),
        "acc_fraction": acc_components / (3 * flight.n_sensors * n)
        if n and flight.n_sensors else float("nan"),
    }


def _inertia_components_arrays(inertia: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "Ixx": inertia[:, 0, 0],
        "Iyy": inertia[:, 1, 1],
        "Izz": inertia[:, 2, 2],
        "Ixy": inertia[:, 0, 1],
        "Ixz": inertia[:, 0, 2],
        "Iyz": inertia[:, 1, 2],
    }


def _rms(values: np.ndarray) -> float:
    arr = np.asarray(values, float)
    if arr.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(arr * arr)))


def _principal_axis_change(
    eigenvectors: np.ndarray,
    keep: np.ndarray | None = None,
) -> dict:
    """Изменение главных осей по валидным кадрам (углы, градусы).

    Собственные векторы определены с точностью до знака, поэтому угол между
    осями кадров k и l считается как arccos(|dot|) в [0°, 90°].  Порядок
    собственных значений фиксирован (по возрастанию), но при близких
    (вырожденных) моментах оси неустойчивы — это ограничение метода, а не
    физический поворот.
    """
    axes = np.asarray(eigenvectors, float)
    if keep is not None:
        axes = axes[keep]
    n = len(axes)
    nan = float("nan")
    result = {
        "axes_max_step_deg": nan,
        "axes_mean_step_deg": nan,
        "axes_p95_step_deg": nan,
        "axes_pairwise_max_deg": nan,
        "axes_pairwise_mean_deg": nan,
    }
    if n < 2:
        return result
    steps = []
    for k in range(n - 1):
        dots = np.clip(
            np.abs(np.sum(axes[k] * axes[k + 1], axis=0)), 0.0, 1.0,
        )
        angles = np.degrees(np.arccos(dots))
        steps.append(float(np.max(angles)))
    steps_arr = np.asarray(steps, float)
    result["axes_max_step_deg"] = float(np.max(steps_arr))
    result["axes_mean_step_deg"] = float(np.mean(steps_arr))
    result["axes_p95_step_deg"] = float(np.percentile(steps_arr, 95))

    count = min(n, 40)
    sample = np.unique(np.linspace(0, n - 1, count).round().astype(int))
    if len(sample) >= 2:
        sub = axes[sample]
        maxima = []
        means = []
        for i in range(len(sub)):
            for j in range(i + 1, len(sub)):
                dots = np.clip(
                    np.abs(np.sum(sub[i] * sub[j], axis=0)), 0.0, 1.0,
                )
                angles = np.degrees(np.arccos(dots))
                maxima.append(float(np.max(angles)))
                means.append(float(np.mean(angles)))
        result["axes_pairwise_max_deg"] = float(np.max(maxima))
        result["axes_pairwise_mean_deg"] = float(np.mean(means))
    return result


def _empty_extreme() -> dict:
    nan = float("nan")
    return {
        "min": nan, "t_min_s": nan, "t_min_norm": nan,
        "max": nan, "t_max_s": nan, "t_max_norm": nan,
    }


def _empty_peaks() -> dict:
    nan = float("nan")
    return {
        "omega": {"max": nan, "t_s": nan, "t_norm": nan},
        "principal": [_empty_extreme() for _ in range(3)],
        "diag": [_empty_extreme() for _ in range(6)],
        "box": [_empty_extreme() for _ in range(3)],
        "tensor_deviation": {
            "max": nan, "max_rel": nan, "t_s": nan, "t_norm": nan,
        },
        "rate": {
            "max": nan, "max_rel_per_s": nan, "t_s": nan, "t_norm": nan,
        },
    }


def _time_for_peak(time_value: float, t0: float, duration: float) -> tuple[float, float]:
    t_s = float(time_value - t0)
    t_norm = t_s / duration if duration > 0.0 else 0.0
    return t_s, float(t_norm)


def _scalar_peak(
    values: np.ndarray,
    times: np.ndarray,
    t0: float,
    duration: float,
) -> dict:
    vals = np.asarray(values, float)
    ts = np.asarray(times, float)
    mask = np.isfinite(vals) & np.isfinite(ts)
    nan = float("nan")
    if not np.any(mask):
        return {"max": nan, "t_s": nan, "t_norm": nan}
    idx = int(np.flatnonzero(mask)[int(np.argmax(vals[mask]))])
    t_s, t_norm = _time_for_peak(ts[idx], t0, duration)
    return {"max": float(vals[idx]), "t_s": t_s, "t_norm": t_norm}


def _extreme_peak(
    values: np.ndarray,
    times: np.ndarray,
    t0: float,
    duration: float,
) -> dict:
    vals = np.asarray(values, float)
    ts = np.asarray(times, float)
    mask = np.isfinite(vals) & np.isfinite(ts)
    nan = float("nan")
    if not np.any(mask):
        return _empty_extreme()
    idx_all = np.flatnonzero(mask)
    i_min = int(idx_all[int(np.argmin(vals[mask]))])
    i_max = int(idx_all[int(np.argmax(vals[mask]))])
    t_min_s, t_min_norm = _time_for_peak(ts[i_min], t0, duration)
    t_max_s, t_max_norm = _time_for_peak(ts[i_max], t0, duration)
    return {
        "min": float(vals[i_min]),
        "t_min_s": t_min_s,
        "t_min_norm": t_min_norm,
        "max": float(vals[i_max]),
        "t_max_s": t_max_s,
        "t_max_norm": t_max_norm,
    }


def track_metrics(
    track,
    omega: np.ndarray | None = None,
) -> dict:
    """Сводные метрики временной кривой I(t) по валидным кадрам трека.

    Работает и для `InertiaTrack` (sliding), и для `SmoothInertiaTrack`.
    Если валидных кадров нет, числовые метрики возвращаются как NaN (при
    записи в JSON превращаются в None); `n_valid`, `valid_fraction`,
    `n_samples`, `duration_s` остаются определены.

    Формулы (по валидным кадрам, I = I/tr(I)):
      tensor_rms_rel = RMS(I - mean I) / RMS(I) по элементам матриц;
      component_range_rel_max = max_c(max_t c - min_t c) / RMS(I);
      principal_moment_rel = max_j(range(lambda_j)) / mean(lambda_{j,t});
      shape_rate_rel_per_s = RMS(||dI/dt||_F) / RMS(||I||_F), 1/с;
      world_momentum_rel_std = std(||R I omega||) / mean(||R I omega||);
      axes_* — углы между собственными векторами (градусы).
    """
    t = np.asarray(track.t, float)
    n = int(len(t))
    valid = np.asarray(track.valid, bool).copy()
    inertia = getattr(track, "inertia", None)
    if inertia is None:
        inertia = np.full((n, 3, 3), np.nan)
    inertia = np.asarray(inertia, float)
    finite = np.all(np.isfinite(inertia), axis=(1, 2))
    valid &= finite & np.all(np.isfinite(t))
    n_valid = int(np.count_nonzero(valid))
    duration = float(t[-1] - t[0]) if n >= 2 else 0.0
    nan = float("nan")
    residual = np.asarray(track.residual, float)
    condition = np.asarray(track.condition, float)

    out: dict = {
        "n_samples": n,
        "n_valid": n_valid,
        "valid_fraction": n_valid / n if n else nan,
        "duration_s": duration,
        "tensor_rms_rel": nan,
        "component_range_rel_max": nan,
        "component_ranges": [nan] * 6,
        "principal_moment_rel": nan,
        "principal_slope_rel": [nan, nan, nan],
        "principal_slope_rel_max_per_s": nan,
        "axes_max_step_deg": nan,
        "axes_mean_step_deg": nan,
        "axes_p95_step_deg": nan,
        "axes_pairwise_max_deg": nan,
        "axes_pairwise_mean_deg": nan,
        "shape_rate_rel_per_s": nan,
        "shape_rate_max_rel_per_s": nan,
        "world_momentum_rel_std": nan,
        "world_momentum_mean": nan,
        "residual_rms": nan,
        "residual_mean": nan,
        "residual_max": nan,
        "condition_mean": nan,
        "condition_max": nan,
        "box_sides_mean": [nan, nan, nan],
        "box_sides_range": [nan, nan, nan],
        "box_side_rel_range_max": nan,
        "peaks": _empty_peaks(),
    }
    if n_valid == 0:
        return out

    t_valid = t[valid]
    t0 = float(t[0])
    I_valid = inertia[valid]
    rms_i = float(
        np.sqrt(np.mean(np.sum(I_valid * I_valid, axis=(1, 2)))),
    )
    mean_i = I_valid.mean(axis=0)
    rms_delta = float(
        np.sqrt(np.mean(np.sum((I_valid - mean_i) ** 2, axis=(1, 2)))),
    )
    out["tensor_rms_rel"] = rms_delta / max(rms_i, 1e-30)

    components = np.asarray([to_components(matrix) for matrix in I_valid])
    ranges = components.max(axis=0) - components.min(axis=0)
    out["component_ranges"] = [float(x) for x in ranges]
    out["component_range_rel_max"] = float(np.max(ranges)) / max(rms_i, 1e-30)
    peaks = out["peaks"]
    for j in range(6):
        peaks["diag"][j] = _extreme_peak(
            components[:, j], t_valid, t0, duration,
        )

    eigenvalues, eigenvectors = np.linalg.eigh(I_valid)
    ranges_m = eigenvalues.max(axis=0) - eigenvalues.min(axis=0)
    mean_moment = float(np.mean(eigenvalues))
    out["principal_moment_rel"] = float(np.max(ranges_m)) / max(mean_moment, 1e-30)
    for j in range(3):
        peaks["principal"][j] = _extreme_peak(
            eigenvalues[:, j], t_valid, t0, duration,
        )
    deviation = np.sqrt(np.sum((I_valid - mean_i) ** 2, axis=(1, 2)))
    dev_peak = _scalar_peak(deviation, t_valid, t0, duration)
    dev_peak["max_rel"] = dev_peak["max"] / max(rms_i, 1e-30)
    peaks["tensor_deviation"] = dev_peak

    if n_valid >= 2:
        tau = t_valid - t_valid[0]
        centered = tau - tau.mean()
        denom = float(np.sum(centered * centered))
        if denom > 0.0:
            slopes = np.einsum("n,nj->j", centered, eigenvalues) / denom
            slope_rel = np.abs(slopes) / max(mean_moment, 1e-30)
            out["principal_slope_rel"] = [float(x) for x in slope_rel]
            out["principal_slope_rel_max_per_s"] = float(np.max(slope_rel))
        dt = np.diff(t_valid)
        good = dt > 0.0
        if np.any(good):
            dI = np.diff(I_valid, axis=0)[good] / dt[good, None, None]
            norms = np.sqrt(np.sum(dI * dI, axis=(1, 2)))
            out["shape_rate_rel_per_s"] = (
                float(np.sqrt(np.mean(norms * norms))) / max(rms_i, 1e-30)
            )
            out["shape_rate_max_rel_per_s"] = (
                float(np.max(norms)) / max(rms_i, 1e-30)
            )
            mid_times = 0.5 * (t_valid[:-1] + t_valid[1:])[good]
            rate_peak = _scalar_peak(norms, mid_times, t0, duration)
            rate_peak["max_rel_per_s"] = rate_peak["max"] / max(rms_i, 1e-30)
            peaks["rate"] = rate_peak
        out.update(_principal_axis_change(eigenvectors))

    if omega is not None:
        omega_arr = np.asarray(omega, float)
        if omega_arr.shape == (n, 3):
            omega_norm = np.linalg.norm(omega_arr, axis=1)
            omega_norm = np.where(valid & np.isfinite(omega_norm), omega_norm, np.nan)
            peaks["omega"] = _scalar_peak(omega_norm, t, t0, duration)
        if omega_arr.shape == (n, 3) and np.all(np.isfinite(omega_arr[valid])):
            rotations = orientations(t - t[0], omega_arr)
            body_momentum = np.einsum("nij,nj->ni", I_valid, omega_arr[valid])
            world_momentum = np.einsum(
                "nij,nj->ni", rotations[valid], body_momentum,
            )
            norms = np.linalg.norm(world_momentum, axis=1)
            mean_norm = float(np.mean(norms))
            out["world_momentum_mean"] = mean_norm
            if n_valid >= 2 and mean_norm > 0.0:
                out["world_momentum_rel_std"] = (
                    float(np.std(norms, ddof=1)) / mean_norm
                )

    residual_valid = residual[valid]
    finite_res = residual_valid[np.isfinite(residual_valid)]
    if finite_res.size:
        out["residual_rms"] = float(np.sqrt(np.mean(finite_res ** 2)))
        out["residual_mean"] = float(np.mean(finite_res))
        out["residual_max"] = float(np.max(finite_res))
    condition_valid = condition[valid]
    finite_cond = condition_valid[np.isfinite(condition_valid) & (condition_valid > 0.0)]
    if finite_cond.size:
        out["condition_mean"] = float(np.mean(finite_cond))
        out["condition_max"] = float(np.max(finite_cond))

    sides = np.asarray(track.box_sides, float)[valid]
    if sides.ndim == 2 and sides.shape[1] == 3:
        for j in range(3):
            peaks["box"][j] = _extreme_peak(
                sides[:, j], t_valid, t0, duration,
            )
    if sides.ndim == 2 and sides.shape[1] == 3 and np.all(np.isfinite(sides)):
        mean_side = sides.mean(axis=0)
        range_side = sides.max(axis=0) - sides.min(axis=0)
        out["box_sides_mean"] = [float(x) for x in mean_side]
        out["box_sides_range"] = [float(x) for x in range_side]
        out["box_side_rel_range_max"] = float(
            np.max(range_side / np.maximum(np.abs(mean_side), 1e-30)),
        )
    return out


def curve_channels(track, omega: np.ndarray | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Покадровые каналы кривой трека для нормировки по времени окна."""
    t = np.asarray(track.t, float)
    n = len(t)
    inertia = getattr(track, "inertia", None)
    if inertia is None:
        inertia = np.full((n, 3, 3), np.nan)
    inertia = np.asarray(inertia, float)
    if inertia.shape != (n, 3, 3):
        inertia = np.full((n, 3, 3), np.nan)
    finite = np.all(np.isfinite(inertia), axis=(1, 2))
    moments = np.full((n, 3), np.nan)
    if np.any(finite):
        moments[finite] = np.linalg.eigvalsh(inertia[finite])
    inertia_channels = _inertia_components_arrays(inertia)
    sides = np.asarray(track.box_sides, float)
    if sides.shape != (n, 3):
        sides = np.full((n, 3), np.nan)
    if omega is None:
        omega_norm = np.full(n, np.nan)
    else:
        omega_arr = np.asarray(omega, float)
        omega_norm = (
            np.linalg.norm(omega_arr, axis=1)
            if omega_arr.shape == (n, 3) else np.full(n, np.nan)
        )
    return {
        "inertia": inertia_channels,
        "principal_moment": {
            "lambda1": moments[:, 0],
            "lambda2": moments[:, 1],
            "lambda3": moments[:, 2],
        },
        "box_side": {"a": sides[:, 0], "b": sides[:, 1], "c": sides[:, 2]},
        "omega_norm": {"": omega_norm},
        "residual": {"": np.asarray(track.residual, float)},
        "valid": {"": np.asarray(track.valid, float)},
    }


def track_trace(track, omega: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Покадровые массивы трека для сохранения в NPZ (t_s — от начала окна).

    t_abs_s — время в шкале записи (как в `track.t`); t_s = t_abs_s - t[0].
    `inertia_valid` — кадр валиден по треку и тензор конечен (тот же отбор,
    что в `track_metrics`). Недостающие массивы заполняются
    NaN той же длины, чтобы NPZ всегда имел одинаковый набор ключей.
    """
    t = np.asarray(track.t, float)
    n = int(len(t))
    nan = float("nan")
    inertia = getattr(track, "inertia", None)
    if inertia is None:
        inertia = np.full((n, 3, 3), nan)
    inertia = np.asarray(inertia, float)
    if inertia.shape != (n, 3, 3):
        inertia = np.full((n, 3, 3), nan)
    finite_i = np.all(np.isfinite(inertia), axis=(1, 2))
    valid = np.asarray(track.valid, bool).copy()
    inertia_valid = valid & finite_i & np.isfinite(t)

    moments = np.full((n, 3), nan)
    if np.any(finite_i & np.isfinite(t)):
        moments[finite_i & np.isfinite(t)] = np.linalg.eigvalsh(
            inertia[finite_i & np.isfinite(t)],
        )
    sides = np.asarray(track.box_sides, float)
    if sides.shape != (n, 3):
        sides = np.full((n, 3), nan)
    ratios = getattr(track, "ratios", None)
    if ratios is None:
        ratios = np.full((n, 3), nan)
    ratios = np.asarray(ratios, float)
    if ratios.shape != (n, 3):
        ratios = np.full((n, 3), nan)
    if omega is None:
        omega_body = np.full((n, 3), nan)
        omega_norm = np.full(n, nan)
    else:
        omega_arr = np.asarray(omega, float)
        if omega_arr.shape == (n, 3):
            omega_body = np.where(np.isfinite(omega_arr), omega_arr, nan)
            omega_norm = np.linalg.norm(omega_arr, axis=1)
            omega_norm = np.where(np.isfinite(omega_norm), omega_norm, nan)
        else:
            omega_body = np.full((n, 3), nan)
            omega_norm = np.full(n, nan)
    residual = np.asarray(track.residual, float)
    if residual.shape != (n,):
        residual = np.full(n, nan)
    condition = np.asarray(getattr(track, "condition", None), float)
    if condition.shape != (n,):
        condition = np.full(n, nan)
    t_rel = t - t[0] if n else t.copy()
    return {
        "t_s": t_rel,
        "t_abs_s": t.copy(),
        "inertia": inertia,
        "inertia_valid": inertia_valid,
        "principal_moments": moments,
        "box_sides": sides,
        "ratios": ratios,
        "omega_body": omega_body,
        "omega_norm": omega_norm,
        "residual": residual,
        "condition": condition,
        "valid": valid,
    }


def resample_normalized(
    t: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Интерполировать кривую(ые) на общую сетку нормированного времени 0..1."""
    t_arr = np.asarray(t, float)
    values_arr = np.asarray(values, float)
    grid_arr = np.asarray(grid, float)
    if t_arr.ndim != 1 or values_arr.shape[0] != len(t_arr):
        raise ValueError("t and values must have the same length")
    if len(t_arr) == 0:
        raise ValueError("empty curve")
    duration = float(t_arr[-1] - t_arr[0])
    if duration <= 0.0:
        if values_arr.ndim == 1:
            return np.full(len(grid_arr), values_arr[0], dtype=float)
        if values_arr.ndim == 2:
            return np.tile(values_arr[0], (len(grid_arr), 1))
        raise ValueError("values must be 1D or 2D")
    unit = (t_arr - t_arr[0]) / duration
    if values_arr.ndim == 1:
        return np.interp(grid_arr, unit, values_arr)
    if values_arr.ndim == 2:
        columns = [
            np.interp(grid_arr, unit, values_arr[:, j])
            for j in range(values_arr.shape[1])
        ]
        return np.stack(columns, axis=1)
    raise ValueError("values must be 1D or 2D")


def describe(values) -> dict:
    """Описательная статистика конечных значений: mean/std(ddof=1)/min/max/median."""
    arr = np.asarray(
        [float(v) for v in values if v is not None and math.isfinite(float(v))],
        float,
    )
    n = int(arr.size)
    nan = float("nan")
    if n == 0:
        return {
            "n": 0, "mean": nan, "std": nan, "min": nan,
            "max": nan, "median": nan,
        }
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else nan,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
    }
