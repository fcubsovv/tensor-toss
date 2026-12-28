"""Анализ серий `throw_*.bin`: метрики, кривые, сравнения и отчёт.

Запуск из корня репозитория без PYTHONPATH:

    .venv/bin/python analysis/throw_series.py scan
    .venv/bin/python analysis/throw_series.py report
    .venv/bin/python analysis/throw_series.py compare --series 1,2

Физика и метрики — в `body.experiment.series`; загрузка `.bin` — через
host-декодер `replay_report._load_source_flight`; графики и markdown — в
`analysis.series_plots` / `analysis.series_markdown`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from body import (  # noqa: E402
    Flight,
    detect_flights,
    fit_flights,
    jsonable,
    prepare_motion,
    track_flight_inertia,
    track_flight_inertia_smooth,
    trajectory_window,
)
from body.experiment.series import (  # noqa: E402
    NOMINAL_MASS_NOTES,
    NOMINAL_MASSES_KG,
    curve_channels,
    describe,
    discover_recordings,
    nominal_mass_kg,
    parse_series_number,
    resample_normalized,
    saturation_metrics,
    shape_moments_valid,
    track_metrics,
    track_trace,
)
from body.identification.motion import body_kinematics  # noqa: E402
from body.identification.tracking import (  # noqa: E402
    DEFAULT_PRIOR_WEIGHT,
    DEFAULT_WINDOW_S,
    box_sides_from_axis_moments,
)
from body.identification.tracking_smooth import (  # noqa: E402
    DEFAULT_DEVIATION_WEIGHT,
    DEFAULT_KNOT_SPACING_S,
)
from body.core.tensor import to_components  # noqa: E402

SCHEMA = "vpv.throw_series_analysis.v1"
DEFAULT_OUT_DIR = _REPO_ROOT / "reports" / "A" / "series_analysis"
CURVE_GRID_POINTS = 101
METHODS = ("sliding", "smooth")

# Уровни постановки/старого отчёта (reports/A/throw_series_report.md).
OLD_ACCEPTED_FILES = tuple(
    [f"throw_{n}" for n in (101, 106, 109, 110, 113, 114, 115)]
    + [f"throw_{n}" for n in range(201, 206)]
    + [f"throw_{n}" for n in range(301, 306)]
    + [f"throw_{n}" for n in range(401, 406)]
    + [f"throw_{n}" for n in range(501, 508)]
)
OLD_REPORT_POOLED = {
    1: {"moments": [0.210975, 0.343875, 0.445150], "residual": 0.0255},
    2: {"moments": [0.189409, 0.348742, 0.461849], "residual": 0.0376},
    3: {"moments": [0.183665, 0.345218, 0.471117], "residual": 0.0363},
    4: {"moments": [0.190760, 0.340336, 0.468904], "residual": 0.0222},
    5: {"moments": [0.196939, 0.337481, 0.465580], "residual": 0.0070},
}

# Основные метрики для компактных таблиц сравнения в отчёте.
MAIN_METRICS = (
    "shape_lambda1",
    "shape_lambda2",
    "shape_lambda3",
    "shape_l1_l3",
    "shape_l2_l3",
    "fit_residual",
    "fit_condition",
    "window_duration_s",
    "mean_omega_rad_s",
    "release_speed_m_s",
    "smooth_tensor_rms_rel",
    "sliding_tensor_rms_rel",
    "smooth_principal_moment_rel",
    "sliding_principal_moment_rel",
    "smooth_max_box_side_rel",
    "smooth_box_side_rel_range_max",
    "smooth_residual_rms",
    "smooth_valid_fraction",
    "smooth_shape_rate_rel_per_s",
    "smooth_world_momentum_rel_std",
    "smooth_axes_max_step_deg",
    "smooth_principal_slope_rel_max_per_s",
)


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------


def _load_raw_flight(path: Path):
    from host.tensor_toss.experiment.replay_report import _load_source_flight

    return _load_source_flight(path)


def _safe_float(value) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def fit_summary(fit) -> dict:
    """Компактная сводка общего фита: форма, оси, геометрия, диагностика."""
    body = fit.body
    principal = body.principal()
    moments = np.asarray(principal.moments, float)
    components = to_components(body.inertia)
    max_moment = float(moments[2])
    ratios = (
        moments / max_moment
        if abs(max_moment) > 1e-12
        else np.full(3, np.nan)
    )
    sensors = body.sensors
    try:
        box_sides = box_sides_from_axis_moments(np.diag(body.inertia))
    except Exception:  # noqa: BLE001
        box_sides = np.full(3, np.nan)
    return {
        "inertia_trace1": body.inertia,
        "inertia_components": components,
        "box_sides_unit_volume": box_sides,
        "principal_moments": moments,
        "principal_axes": principal.axes,
        "principal_ratios": ratios,
        "lambda1_over_lambda3": (
            float(moments[0] / moments[2]) if abs(moments[2]) > 1e-12 else float("nan")
        ),
        "lambda2_over_lambda3": (
            float(moments[1] / moments[2]) if abs(moments[2]) > 1e-12 else float("nan")
        ),
        "shape_valid": shape_moments_valid(moments),
        "shape_condition": fit.diagnostics.get("shape_condition"),
        "shape_residual": fit.diagnostics.get("shape_residual"),
        "shape_rank": fit.diagnostics.get("shape_rank"),
        "cm_m": body.cm,
        "sensor_positions_m": (
            sensors.positions if sensors is not None else None
        ),
        "sensor_rotations": (
            sensors.rotations if sensors is not None else None
        ),
        "rotation_residual": fit.diagnostics.get("rotation_residual"),
        "diagnostics": dict(fit.diagnostics),
    }


def _source_summary(
    path: Path,
    flight: Flight,
    source_kind: str,
    series: int | None,
) -> dict:
    t = np.asarray(flight.t, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else float("nan")
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    sensor_ids = (
        list(flight.sensor_ids)
        if flight.sensor_ids is not None
        else list(range(flight.n_sensors))
    )
    return {
        "file": path.name,
        "series": series,
        "nominal_mass_kg": nominal_mass_kg(series),
        "nominal_mass_note": NOMINAL_MASS_NOTES.get(series) if series else None,
        "source_kind": source_kind,
        "samples": int(len(t)),
        "t_start_s": float(t[0]) if len(t) else float("nan"),
        "t_end_s": float(t[-1]) if len(t) else float("nan"),
        "duration_s": duration,
        "dt_s": dt,
        "sample_rate_hz": 1.0 / dt if dt and dt > 0.0 else float("nan"),
        "sensor_ids": [int(x) for x in sensor_ids],
        "saturation": saturation_metrics(flight),
    }


def _window_trajectory(traj) -> dict:
    return {
        "anchor_kind": traj.anchor_kind,
        "anchor_span_s": (
            [float(x) for x in traj.anchor_span_s]
            if traj.anchor_span_s is not None else None
        ),
        "release_velocity": traj.release_velocity,
        "release_speed_m_s": float(np.linalg.norm(traj.release_velocity)),
        "velocity_end": traj.velocity[-1] if len(traj.velocity) else None,
        "velocity_end_speed_m_s": (
            float(np.linalg.norm(traj.velocity[-1]))
            if len(traj.velocity) else float("nan")
        ),
        "path_extent_m": (
            float(np.linalg.norm(traj.position, axis=1).max())
            if len(traj.position) else float("nan")
        ),
        "diagnostics": dict(traj.diagnostics),
    }


def _flatten_metrics(prefix: str, metrics: dict) -> dict:
    """Рекурсивно развернуть вложенные метрики (включая peaks) в плоские ключи."""
    flat: dict = {}

    def walk(name: str, value) -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(f"{name}_{child_key}", child)
        elif isinstance(value, (list, tuple)):
            for i, child in enumerate(value):
                walk(f"{name}_{i}", child)
        elif isinstance(value, (bool, int, float, np.floating, np.integer)):
            flat[name] = float(value)

    for key, value in metrics.items():
        if key == "builtin_diagnostics":
            continue
        walk(f"{prefix}{key}", value)
    return flat


def _file_flat_metrics(record: dict) -> dict:
    """Плоский словарь скалярных метрик файла для статистики/корреляций."""
    fit = record.get("fit")
    flat: dict = {}
    if fit:
        flat["shape_lambda1"] = float(fit["principal_moments"][0])
        flat["shape_lambda2"] = float(fit["principal_moments"][1])
        flat["shape_lambda3"] = float(fit["principal_moments"][2])
        flat["shape_l1_l3"] = float(fit["lambda1_over_lambda3"])
        flat["shape_l2_l3"] = float(fit["lambda2_over_lambda3"])
        flat["fit_residual"] = _safe_float(fit.get("shape_residual"))
        flat["fit_condition"] = _safe_float(fit.get("shape_condition"))
        flat["fit_shape_rank"] = _safe_float(fit.get("shape_rank"))
        flat["rotation_residual"] = _safe_float(fit.get("rotation_residual"))
    index = record.get("primary_index")
    if index is None:
        return flat
    window = record["windows"][index]
    flat["window_duration_s"] = float(window["duration_s"])
    flat["window_samples"] = float(window["samples"])
    flat["window_shape_residual"] = float(window["shape_residual"])
    flat["mean_omega_rad_s"] = float(window["mean_omega_rad_s"])
    flat["max_omega_rad_s"] = float(window["max_omega_rad_s"])
    traj = window.get("trajectory") or {}
    if not traj.get("error"):
        flat["release_speed_m_s"] = _safe_float(traj.get("release_speed_m_s"))
        flat["velocity_end_speed_m_s"] = _safe_float(
            traj.get("velocity_end_speed_m_s"),
        )
        flat["path_extent_m"] = _safe_float(traj.get("path_extent_m"))
    sat = window.get("saturation") or {}
    flat["primary_gyro_sat_components"] = float(
        sat.get("gyro_components", float("nan")),
    )
    flat["primary_acc_sat_components"] = float(
        sat.get("acc_components", float("nan")),
    )
    flat["primary_gyro_sat_samples"] = float(
        sat.get("gyro_samples", float("nan")),
    )
    flat["primary_acc_sat_samples"] = float(
        sat.get("acc_samples", float("nan")),
    )
    for method in METHODS:
        entry = (window.get("methods") or {}).get(method) or {}
        if entry.get("error") or not entry.get("metrics"):
            continue
        flat.update(_flatten_metrics(f"{method}_", entry["metrics"]))
    return flat


def analyze_file(
    path: Path,
    *,
    sliding_window_s: float = DEFAULT_WINDOW_S,
    sliding_prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    smooth_knot_s: float = DEFAULT_KNOT_SPACING_S,
    smooth_deviation_weight: float = DEFAULT_DEVIATION_WEIGHT,
) -> tuple[dict, dict]:
    """Проанализировать один файл; вернуть (JSON-запись, временные данные)."""
    path = Path(path)
    started = time.perf_counter()
    series = parse_series_number(path)
    record: dict = {
        "file": path.name,
        "series": series,
        "nominal_mass_kg": nominal_mass_kg(series),
        "nominal_mass_note": NOMINAL_MASS_NOTES.get(series) if series else None,
        "old_accepted": path.stem in OLD_ACCEPTED_FILES,
        "status": "ok",
        "error": None,
        "source": None,
        "fit": None,
        "primary_index": None,
        "accepted": False,
        "valid_shape": False,
        "windows": [],
        "metrics": {},
        "trace_files": {},
        "runtime_s": 0.0,
    }
    ephemeral: dict = {
        "curves": None,
        "traces": {},
        "pooled_flight": None,
        "file": path.name,
        "series": series,
    }
    try:
        raw_flight, source_kind = _load_raw_flight(path)
    except Exception as exc:  # noqa: BLE001
        record["status"] = "load_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["runtime_s"] = time.perf_counter() - started
        return record, ephemeral

    record["source"] = _source_summary(path, raw_flight, source_kind, series)
    try:
        detected = detect_flights(raw_flight)
    except Exception as exc:  # noqa: BLE001
        record["status"] = "detect_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["runtime_s"] = time.perf_counter() - started
        return record, ephemeral

    fit = fit_summary(detected.fit)
    body = detected.fit.body
    gyro_bias = np.asarray(detected.gyro_bias, float)
    shape_valid = bool(fit["shape_valid"])
    record["fit"] = fit
    record["valid_shape"] = shape_valid
    record["detection"] = {
        "diagnostics": dict(detected.diagnostics),
        "gyro_bias": gyro_bias,
        "gyro_bias_method": detected.diagnostics.get("gyro_bias_method"),
        "rest_windows_s": [
            [float(a), float(b)] for a, b in detected.rest_windows_s
        ],
        "rest_window_count": len(detected.rest_windows_s),
        "windows_total": len(detected.windows),
    }

    motion = None
    motion_error = None
    try:
        motion = prepare_motion(raw_flight, body, gyro_bias)
    except Exception as exc:  # noqa: BLE001
        motion_error = f"{type(exc).__name__}: {exc}"
    record["motion_error"] = motion_error

    raw_windows = list(detected.windows)
    primary_index = None
    for index, window in enumerate(raw_windows):
        if window.included and window.quality == "ok" and shape_valid:
            primary_index = index
            break
    record["primary_index"] = primary_index
    record["accepted"] = primary_index is not None

    previous_end: float | None = None
    windows: list[dict] = []
    primary_flight: Flight | None = None
    primary_curves: dict | None = None
    primary_traces: dict = {}

    for index, window in enumerate(raw_windows):
        valid_shape = bool(window.quality == "ok" and shape_valid)
        entry: dict = {
            "index": index,
            "label": f"Бросок {index + 1}",
            "start_s": float(window.start_s),
            "end_s": float(window.end_s),
            "duration_s": float(window.duration_s),
            "samples": int(window.samples),
            "included": bool(window.included),
            "quality": str(window.quality),
            "shape_residual": float(window.shape_residual),
            "mean_omega_rad_s": float(window.mean_omega_rad_s),
            "max_omega_rad_s": float(window.max_omega_rad_s),
            "valid_shape": valid_shape,
            "valid_primary": bool(
                window.included and window.quality == "ok" and shape_valid
            ),
            "is_primary": index == primary_index,
            "saturation": None,
            "trajectory": None,
            "methods": {},
        }
        try:
            window_flight = raw_flight.between(window.start_s, window.end_s)
        except Exception as exc:  # noqa: BLE001
            entry["error"] = f"window slice: {type(exc).__name__}: {exc}"
            entry["trajectory"] = {"error": entry["error"]}
            for method in METHODS:
                entry["methods"][method] = {
                    "metrics": None,
                    "error": entry["error"],
                    "track_diagnostics": None,
                }
            windows.append(entry)
            previous_end = window.end_s
            continue

        entry["saturation"] = saturation_metrics(window_flight)

        if motion is not None:
            try:
                trajectory = trajectory_window(
                    motion,
                    start_s=float(window.start_s),
                    end_s=float(window.end_s),
                    rest_windows_s=detected.rest_windows_s,
                    previous_window_end_s=previous_end,
                )
                entry["trajectory"] = _window_trajectory(trajectory)
                entry["trajectory"]["error"] = None
            except Exception as exc:  # noqa: BLE001
                entry["trajectory"] = {
                    "error": f"{type(exc).__name__}: {exc}",
                }
        else:
            entry["trajectory"] = {"error": motion_error}

        try:
            omega, _ = body_kinematics(window_flight, body, gyro_bias)
        except Exception:  # noqa: BLE001
            omega = None

        for method in METHODS:
            try:
                if method == "sliding":
                    track = track_flight_inertia(
                        window_flight,
                        body,
                        gyro_bias,
                        window_s=sliding_window_s,
                        prior_weight=sliding_prior_weight,
                    )
                else:
                    track = track_flight_inertia_smooth(
                        window_flight,
                        body,
                        gyro_bias,
                        knot_spacing_s=smooth_knot_s,
                        deviation_weight=smooth_deviation_weight,
                    )
                metrics = track_metrics(track, omega)
                track_diag = (
                    dict(track.diagnostics)
                    if hasattr(track, "diagnostics") else None
                )
                entry["methods"][method] = {
                    "metrics": metrics,
                    "error": None,
                    "track_diagnostics": track_diag,
                }
                if index == primary_index and valid_shape:
                    channels = curve_channels(track, omega)
                    if primary_curves is None:
                        primary_curves = {}
                    primary_curves[method] = {
                        "t_rel_s": np.asarray(track.t, float) - float(track.t[0]),
                        "channels": channels,
                    }
                    primary_traces[method] = track_trace(track, omega)
            except Exception as exc:  # noqa: BLE001
                entry["methods"][method] = {
                    "metrics": None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "track_diagnostics": None,
                }

        if index == primary_index and valid_shape:
            primary_flight = window_flight
        windows.append(entry)
        previous_end = float(window.end_s)

    record["windows"] = windows
    record["metrics"] = _file_flat_metrics(record)
    if primary_index is not None and primary_flight is not None:
        # Копия окна с вычтенным bias gyro — для объединённого фита серии.
        ephemeral["pooled_flight"] = Flight(
            primary_flight.t,
            primary_flight.gyro - gyro_bias[:, None, :],
            primary_flight.acc,
            primary_flight.sensor_ids,
        )
        ephemeral["curves"] = primary_curves
        ephemeral["traces"] = primary_traces
    record["runtime_s"] = time.perf_counter() - started
    return record, ephemeral


# ---------------------------------------------------------------------------
# Серии, кривые, сравнения
# ---------------------------------------------------------------------------


def _pooled_fit(files: list[str], ephemerals: dict) -> dict | None:
    flights = []
    used = []
    for name in files:
        flight = ephemerals.get(name, {}).get("pooled_flight")
        if flight is not None:
            flights.append(flight)
            used.append(name)
    if not flights:
        return None
    try:
        fit = fit_flights(flights)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "files": used}
    summary = fit_summary(fit)
    summary["files"] = used
    summary["n_windows"] = len(used)
    summary["n_files"] = len(used)
    return summary


def aggregate_series(
    records: list[dict],
    ephemerals: dict,
) -> dict[str, dict]:
    """Посчитать сводки по сериям: пул, статистика файлов, кривые."""
    by_series: dict[int, list[dict]] = {}
    for record in records:
        series = record.get("series")
        if series is None:
            continue
        by_series.setdefault(int(series), []).append(record)

    out: dict[str, dict] = {}
    for series, members in sorted(by_series.items()):
        valid = [r for r in members if r.get("accepted")]
        invalid = [r["file"] for r in members if not r.get("accepted")]
        errors = [
            r["file"] for r in members
            if r.get("status") not in ("ok",)
        ]
        included_windows = sum(
            1 for r in members for w in r.get("windows", []) if w["included"]
        )
        excluded_windows = sum(
            1 for r in members for w in r.get("windows", []) if not w["included"]
        )
        invalid_shape_windows = sum(
            1 for r in members for w in r.get("windows", [])
            if w.get("included") and not w.get("valid_shape")
        )
        all_window_count = sum(len(r.get("windows", [])) for r in members)
        pooled = _pooled_fit([r["file"] for r in valid], ephemerals)
        metric_keys = sorted({
            key
            for r in valid
            for key, value in r.get("metrics", {}).items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        })
        metrics_stats = {
            key: describe([r.get("metrics", {}).get(key) for r in valid])
            for key in metric_keys
        }
        shape_stats = {
            key: metrics_stats.get(key, describe([]))
            for key in (
                "shape_lambda1", "shape_lambda2", "shape_lambda3",
                "shape_l1_l3", "shape_l2_l3", "fit_residual",
                "fit_condition", "rotation_residual",
            )
        }
        out[str(series)] = {
            "series": series,
            "nominal_mass_kg": nominal_mass_kg(series),
            "nominal_mass_note": NOMINAL_MASS_NOTES.get(series),
            "files_total": len(members),
            "files_valid": len(valid),
            "files_invalid": invalid,
            "files_error": errors,
            "valid_files": [r["file"] for r in valid],
            "windows_total": all_window_count,
            "windows_included": included_windows,
            "windows_excluded": excluded_windows,
            "windows_invalid_shape": invalid_shape_windows,
            "pooled": pooled,
            "shape_per_file": shape_stats,
            "metrics": metrics_stats,
        }
    return out


def _series_curves(
    valid_records: list[dict],
    curves_by_file: dict,
    method: str,
    grid: np.ndarray,
) -> dict:
    """Среднее±std каналов по файлам серии на общей сетке 0..1."""
    buckets: dict[tuple[str, str], list[np.ndarray]] = {}
    for record in valid_records:
        payload = curves_by_file.get(record["file"], {}).get(method)
        if payload is None:
            continue
        t_rel = payload["t_rel_s"]
        channels = payload["channels"]
        for metric, components in channels.items():
            for comp, values in components.items():
                resampled = resample_normalized(t_rel, values, grid)
                buckets.setdefault((metric, comp), []).append(resampled)
    summary: dict = {}
    for (metric, comp), arrays in sorted(buckets.items()):
        stack = np.vstack(arrays)
        n = int(stack.shape[0])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0, ddof=1) if n > 1 else np.zeros_like(mean)
        summary.setdefault(metric, {})[comp] = {
            "normalized_t": grid,
            "mean": mean,
            "std": std,
            "n": n,
            "runs": stack,
        }
    return summary


def build_curves(
    records: list[dict],
    curves_by_file: dict,
    grid_points: int = CURVE_GRID_POINTS,
) -> tuple[dict, list[dict]]:
    """Собрать кривые по сериям и плоский список строк для CSV."""
    grid = np.linspace(0.0, 1.0, int(grid_points))
    valid_by_series: dict[int, list[dict]] = {}
    for record in records:
        if record.get("accepted") and record.get("series") is not None:
            valid_by_series.setdefault(int(record["series"]), []).append(record)
    curves: dict[str, dict] = {}
    rows: list[dict] = []
    for method in METHODS:
        curves[method] = {}
        for series, members in sorted(valid_by_series.items()):
            summary = _series_curves(
                members, curves_by_file, method, grid,
            )
            curves[method][str(series)] = summary
            for metric, components in sorted(summary.items()):
                for comp, entry in sorted(components.items()):
                    for t_val, mean_val, std_val in zip(
                        grid, entry["mean"], entry["std"],
                    ):
                        rows.append({
                            "method": method,
                            "series": series,
                            "metric": metric,
                            "comp": comp,
                            "normalized_t": float(t_val),
                            "mean": float(mean_val),
                            "std": float(std_val),
                            "n": int(entry["n"]),
                        })
    return curves, rows


def _series_samples(
    records: list[dict],
    metric: str,
) -> dict[str, list[float]]:
    samples: dict[str, list[float]] = {}
    for record in records:
        if not record.get("accepted") or record.get("series") is None:
            continue
        value = record.get("metrics", {}).get(metric)
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value):
            continue
        samples.setdefault(str(int(record["series"])), []).append(value)
    return samples


def _metric_keys(records: list[dict]) -> list[str]:
    keys = set()
    for record in records:
        if not record.get("accepted"):
            continue
        for key, value in record.get("metrics", {}).items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                keys.add(key)
    return sorted(keys)


def _safe_call(func, *args, **kwargs):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return func(*args, **kwargs)
    except Exception:  # noqa: BLE001
        return None


def compute_comparisons(
    records: list[dict],
    series_summary: dict[str, dict],
    ephemerals: dict,
) -> dict:
    """Дельта к серии 1, тренды/корреляции с массой, статтесты, границы."""
    series_keys = sorted(series_summary, key=int)
    metrics = _metric_keys(records)
    masses = {
        str(k): nominal_mass_kg(int(k)) for k in series_keys
    }

    # Дельта средних к серии 1.
    deltas = {}
    for metric in MAIN_METRICS:
        base = series_summary.get("1", {}).get("metrics", {}).get(metric)
        if not base or base.get("n", 0) == 0:
            continue
        base_mean = _safe_float(base.get("mean"))
        if not math.isfinite(base_mean):
            continue
        deltas[metric] = {}
        for key in series_keys:
            if key == "1":
                continue
            stat = series_summary[key]["metrics"].get(metric)
            if not stat or not stat.get("n"):
                continue
            mean = _safe_float(stat.get("mean"))
            if not math.isfinite(mean):
                continue
            delta = mean - base_mean
            deltas[metric][key] = {
                "mean_series1": base_mean,
                "mean_series": mean,
                "delta": delta,
                "relative": delta / base_mean if base_mean != 0.0 else float("nan"),
            }

    # Корреляции с номинальной массой (по файлам, валидные серии).
    from scipy import stats as scipy_stats

    correlations = {}
    for metric in metrics:
        samples = _series_samples(records, metric)
        xs = []
        ys = []
        for key, values in samples.items():
            mass = masses.get(key)
            if mass is None:
                continue
            for value in values:
                xs.append(float(mass))
                ys.append(float(value))
        if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
            continue
        x_arr = np.asarray(xs, float)
        y_arr = np.asarray(ys, float)
        pearson = _safe_call(scipy_stats.pearsonr, x_arr, y_arr)
        spearman = _safe_call(scipy_stats.spearmanr, x_arr, y_arr)
        correlations[metric] = {
            "n": len(xs),
            "pearson_r": float(pearson[0]) if pearson is not None else float("nan"),
            "pearson_p": float(pearson[1]) if pearson is not None else float("nan"),
            "spearman_rho": float(spearman[0]) if spearman is not None else float("nan"),
            "spearman_p": float(spearman[1]) if spearman is not None else float("nan"),
        }

    # Тесты между сериями и попарные сравнения.
    tests = {}
    for metric in metrics:
        samples = _series_samples(records, metric)
        groups = [
            np.asarray(samples[k], float)
            for k in series_keys if len(samples.get(k, [])) > 0
        ]
        groups_nontrivial = [
            g for g in groups if len(g) >= 1
        ]
        kruskal = None
        if len(groups_nontrivial) >= 2 and sum(len(g) for g in groups_nontrivial) >= 3:
            kruskal = _safe_call(
                scipy_stats.kruskal, *groups_nontrivial,
            )
        anova = None
        anova_groups = [g for g in groups if len(g) >= 2]
        if len(anova_groups) >= 2:
            anova = _safe_call(scipy_stats.f_oneway, *anova_groups)
        pairwise = []
        for i, left in enumerate(series_keys):
            for right in series_keys[i + 1:]:
                a = np.asarray(samples.get(left, []), float)
                b = np.asarray(samples.get(right, []), float)
                if len(a) < 2 or len(b) < 2:
                    continue
                mw = _safe_call(scipy_stats.mannwhitneyu, a, b, alternative="two-sided")
                tt = _safe_call(scipy_stats.ttest_ind, a, b, equal_var=False)
                pairwise.append({
                    "a": left,
                    "b": right,
                    "n_a": len(a),
                    "n_b": len(b),
                    "mannwhitney_u": float(mw[0]) if mw is not None else float("nan"),
                    "mannwhitney_p": float(mw[1]) if mw is not None else float("nan"),
                    "welch_t": float(tt[0]) if tt is not None else float("nan"),
                    "welch_p": float(tt[1]) if tt is not None else float("nan"),
                })
        tests[metric] = {
            "kruskal_wallis_h": float(kruskal[0]) if kruskal is not None else float("nan"),
            "kruskal_wallis_p": float(kruskal[1]) if kruskal is not None else float("nan"),
            "anova_f": float(anova[0]) if anova is not None else float("nan"),
            "anova_p": float(anova[1]) if anova is not None else float("nan"),
            "pairwise": pairwise,
        }

    # Монотонность средних по сериям.
    trends = {}
    for metric in metrics:
        means = []
        for key in series_keys:
            stat = series_summary[key]["metrics"].get(metric)
            if stat and stat.get("n"):
                means.append(_safe_float(stat.get("mean")))
        means = [m for m in means if math.isfinite(m)]
        monotone = None
        direction = None
        if len(means) >= 2:
            diffs = np.diff(means)
            tol = 1e-12 * max(1.0, float(np.max(np.abs(means))))
            if np.all(diffs >= -tol):
                monotone = True
                direction = "nondecreasing"
            elif np.all(diffs <= tol):
                monotone = True
                direction = "nonincreasing"
            else:
                monotone = False
        correlations_entry = correlations.get(metric, {})
        trends[metric] = {
            "series_means": {key: series_summary[key]["metrics"].get(metric, {}).get("mean")
                             for key in series_keys},
            "monotone": monotone,
            "direction": direction,
            "spearman_rho": correlations_entry.get("spearman_rho"),
            "spearman_p": correlations_entry.get("spearman_p"),
            "pearson_r": correlations_entry.get("pearson_r"),
            "pearson_p": correlations_entry.get("pearson_p"),
        }

    # Сверка с принятыми файлами старого отчёта.
    old_rows = []
    for record in records:
        old_rows.append({
            "file": record["file"],
            "series": record.get("series"),
            "old_accepted": bool(record.get("old_accepted")),
            "ours_accepted": bool(record.get("accepted")),
            "ours_valid_shape": bool(record.get("valid_shape")),
            "quality": [
                w.get("quality") for w in record.get("windows", [])
            ],
            "windows": len(record.get("windows", [])),
            "match": bool(record.get("old_accepted")) == bool(record.get("accepted")),
        })
    only_old = [r["file"] for r in old_rows if r["old_accepted"] and not r["ours_accepted"]]
    only_ours = [r["file"] for r in old_rows if r["ours_accepted"] and not r["old_accepted"]]

    # Граница 205/301 и варианты разбиения 2/3.
    boundary = _boundary_analysis(records, series_summary, ephemerals)
    return {
        "metric_keys": metrics,
        "delta_vs_series1": deltas,
        "correlations_vs_nominal_mass": correlations,
        "tests": tests,
        "trends": trends,
        "old_report_files": {
            "rows": old_rows,
            "only_old": only_old,
            "only_ours": only_ours,
            "n_match": sum(1 for r in old_rows if r["match"]),
            "n_total": len(old_rows),
        },
        "boundary": boundary,
    }


def _boundary_analysis(
    records: list[dict],
    series_summary: dict[str, dict],
    ephemerals: dict,
) -> dict:
    by_file = {r["file"]: r for r in records}
    out: dict = {"files": {}, "variants": {}}
    valid_records = [r for r in records if r.get("accepted")]
    for name in ("throw_205.bin", "throw_301.bin"):
        record = by_file.get(name)
        if record is None:
            continue
        moments = record.get("fit", {}).get("principal_moments")
        if moments is None:
            continue
        entry = {
            "series": record.get("series"),
            "moments": moments,
            "l1_l3": record["fit"]["lambda1_over_lambda3"],
            "l2_l3": record["fit"]["lambda2_over_lambda3"],
            "distances": {},
        }
        for key, summary in series_summary.items():
            l1 = (summary.get("metrics", {}).get("shape_l1_l3") or {}).get("mean")
            l2 = (summary.get("metrics", {}).get("shape_l2_l3") or {}).get("mean")
            if l1 is None or l2 is None:
                continue
            entry["distances"][key] = float(
                math.hypot(
                    entry["l1_l3"] - float(l1),
                    entry["l2_l3"] - float(l2),
                ),
            )
        if entry["distances"]:
            entry["nearest_series"] = min(
                entry["distances"], key=entry["distances"].get,
            )
        out["files"][name] = entry

    # Варианты объединённого фита для серий 2/3.
    s2 = [r["file"] for r in valid_records if r.get("series") == 2]
    s3 = [r["file"] for r in valid_records if r.get("series") == 3]
    if s2 and s3:
        variants = {
            "nominal": (s2, s3),
            "205_to_3": (
                [f for f in s2 if f != "throw_205.bin"],
                s3 + (["throw_205.bin"] if "throw_205.bin" in s2 else []),
            ),
            "301_to_2": (
                s2 + (["throw_301.bin"] if "throw_301.bin" in s3 else []),
                [f for f in s3 if f != "throw_301.bin"],
            ),
            "swap_205_301": (
                [f for f in s2 if f != "throw_205.bin"]
                + (["throw_301.bin"] if "throw_301.bin" in s3 else []),
                [f for f in s3 if f != "throw_301.bin"]
                + (["throw_205.bin"] if "throw_205.bin" in s2 else []),
            ),
        }
        for key, (left, right) in variants.items():
            fit_left = _pooled_fit(left, ephemerals)
            fit_right = _pooled_fit(right, ephemerals)
            out["variants"][key] = {
                "series2": {
                    "ratio_l1_l3": (
                        fit_left.get("lambda1_over_lambda3")
                        if fit_left and "error" not in fit_left else None
                    ),
                    "ratio_l2_l3": (
                        fit_left.get("lambda2_over_lambda3")
                        if fit_left and "error" not in fit_left else None
                    ),
                },
                "series3": {
                    "ratio_l1_l3": (
                        fit_right.get("lambda1_over_lambda3")
                        if fit_right and "error" not in fit_right else None
                    ),
                    "ratio_l2_l3": (
                        fit_right.get("lambda2_over_lambda3")
                        if fit_right and "error" not in fit_right else None
                    ),
                },
            }
    return out


def quality_summary(records: list[dict]) -> dict:
    """Сводка качества данных: насыщение, длительности, окна, опоры."""
    anchor_counts: dict[str, int] = {}
    quality_counts: dict[str, int] = {}
    for record in records:
        for window in record.get("windows", []):
            quality = str(window.get("quality"))
            quality_counts[quality] = quality_counts.get(quality, 0) + 1
            trajectory = window.get("trajectory") or {}
            anchor = trajectory.get("anchor_kind") or (
                "error" if trajectory.get("error") else "unknown"
            )
            anchor_counts[str(anchor)] = anchor_counts.get(str(anchor), 0) + 1
    return {
        "saturation_thresholds": {
            "gyro_rad_s": 34.5,
            "acc_m_s2": 150.0,
        },
        "anchor_counts": anchor_counts,
        "quality_counts": quality_counts,
        "files_with_errors": [
            {"file": r["file"], "status": r["status"], "error": r["error"]}
            for r in records if r.get("status") != "ok"
        ],
        "files_with_saturation": [
            {
                "file": r["file"],
                "gyro_components": r["source"]["saturation"]["gyro_components"],
                "acc_components": r["source"]["saturation"]["acc_components"],
            }
            for r in records
            if r.get("source")
            and (
                r["source"]["saturation"]["gyro_components"] > 0
                or r["source"]["saturation"]["acc_components"] > 0
            )
        ],
    }


# ---------------------------------------------------------------------------
# Запись результатов
# ---------------------------------------------------------------------------


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _fmt_cell(value) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.8g}"
    if isinstance(value, (list, tuple)):
        return ";".join(str(_fmt_cell(v)) for v in value)
    return value


def files_summary_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        source = record.get("source") or {}
        fit = record.get("fit") or {}
        metrics = record.get("metrics") or {}
        moments = fit.get("principal_moments")
        if moments is None:
            moments = [None, None, None]
        sat = source.get("saturation") or {}
        primary = (
            record["windows"][record["primary_index"]]
            if record.get("primary_index") is not None
            else None
        )
        primary_sat = (primary or {}).get("saturation") or {}
        rows.append({
            "file": record["file"],
            "series": record.get("series"),
            "nominal_mass_kg": record.get("nominal_mass_kg"),
            "old_accepted": record.get("old_accepted"),
            "accepted": record.get("accepted"),
            "valid_shape": record.get("valid_shape"),
            "status": record.get("status"),
            "windows_total": len(record.get("windows", [])),
            "primary_index": record.get("primary_index"),
            "samples": source.get("samples"),
            "duration_s": source.get("duration_s"),
            "sample_rate_hz": source.get("sample_rate_hz"),
            "sensor_ids": source.get("sensor_ids"),
            "gyro_sat_components": sat.get("gyro_components"),
            "acc_sat_components": sat.get("acc_components"),
            "gyro_sat_samples": sat.get("gyro_samples"),
            "acc_sat_samples": sat.get("acc_samples"),
            "primary_gyro_sat_components": primary_sat.get("gyro_components"),
            "primary_acc_sat_components": primary_sat.get("acc_components"),
            "lambda1": moments[0],
            "lambda2": moments[1],
            "lambda3": moments[2],
            "l1_over_l3": fit.get("lambda1_over_lambda3"),
            "l2_over_l3": fit.get("lambda2_over_lambda3"),
            "shape_condition": fit.get("shape_condition"),
            "shape_residual": fit.get("shape_residual"),
            "shape_rank": fit.get("shape_rank"),
            "rotation_residual": fit.get("rotation_residual"),
            "primary_duration_s": (primary or {}).get("duration_s"),
            "primary_mean_omega": (primary or {}).get("mean_omega_rad_s"),
            "primary_release_speed": metrics.get("release_speed_m_s"),
            "smooth_tensor_rms_rel": metrics.get("smooth_tensor_rms_rel"),
            "sliding_tensor_rms_rel": metrics.get("sliding_tensor_rms_rel"),
            "smooth_principal_moment_rel": metrics.get("smooth_principal_moment_rel"),
            "sliding_principal_moment_rel": metrics.get("sliding_principal_moment_rel"),
            "smooth_max_box_side_rel": metrics.get("smooth_max_box_side_rel"),
            "smooth_residual_rms": metrics.get("smooth_residual_rms"),
            "sliding_residual_rms": metrics.get("sliding_residual_rms"),
            "smooth_valid_fraction": metrics.get("smooth_valid_fraction"),
            "sliding_valid_fraction": metrics.get("sliding_valid_fraction"),
            "smooth_shape_rate_rel_per_s": metrics.get("smooth_shape_rate_rel_per_s"),
            "sliding_shape_rate_rel_per_s": metrics.get("sliding_shape_rate_rel_per_s"),
            "smooth_omega_peak_rad_s": metrics.get("smooth_peaks_omega_max"),
            "smooth_omega_peak_t_norm": metrics.get("smooth_peaks_omega_t_norm"),
            "smooth_shape_peak_rel": metrics.get("smooth_peaks_tensor_deviation_max_rel"),
            "smooth_shape_peak_t_norm": metrics.get("smooth_peaks_tensor_deviation_t_norm"),
            "smooth_rate_peak_rel_per_s": metrics.get("smooth_peaks_rate_max_rel_per_s"),
            "smooth_rate_peak_t_norm": metrics.get("smooth_peaks_rate_t_norm"),
            "smooth_lambda1_min_t_norm": metrics.get("smooth_peaks_principal_0_t_min_norm"),
            "smooth_lambda1_max_t_norm": metrics.get("smooth_peaks_principal_0_t_max_norm"),
            "smooth_lambda2_min_t_norm": metrics.get("smooth_peaks_principal_1_t_min_norm"),
            "smooth_lambda2_max_t_norm": metrics.get("smooth_peaks_principal_1_t_max_norm"),
            "smooth_lambda3_min_t_norm": metrics.get("smooth_peaks_principal_2_t_min_norm"),
            "smooth_lambda3_max_t_norm": metrics.get("smooth_peaks_principal_2_t_max_norm"),
            "smooth_box_a_min_t_norm": metrics.get("smooth_peaks_box_0_t_min_norm"),
            "smooth_box_a_max_t_norm": metrics.get("smooth_peaks_box_0_t_max_norm"),
            "smooth_box_b_min_t_norm": metrics.get("smooth_peaks_box_1_t_min_norm"),
            "smooth_box_b_max_t_norm": metrics.get("smooth_peaks_box_1_t_max_norm"),
            "smooth_box_c_min_t_norm": metrics.get("smooth_peaks_box_2_t_min_norm"),
            "smooth_box_c_max_t_norm": metrics.get("smooth_peaks_box_2_t_max_norm"),
            "error": record.get("error"),
        })
    return rows


def windows_summary_rows(records: list[dict]) -> list[dict]:
    rows = []
    for record in records:
        for window in record.get("windows", []):
            sat = window.get("saturation") or {}
            traj = window.get("trajectory") or {}
            base = {
                "file": record["file"],
                "series": record.get("series"),
                "window_index": window["index"],
                "start_s": window["start_s"],
                "end_s": window["end_s"],
                "duration_s": window["duration_s"],
                "samples": window["samples"],
                "included": window["included"],
                "quality": window["quality"],
                "valid_shape": window["valid_shape"],
                "valid_primary": window["valid_primary"],
                "is_primary": window["is_primary"],
                "shape_residual": window["shape_residual"],
                "mean_omega_rad_s": window["mean_omega_rad_s"],
                "max_omega_rad_s": window["max_omega_rad_s"],
                "gyro_sat_components": sat.get("gyro_components"),
                "acc_sat_components": sat.get("acc_components"),
                "anchor_kind": traj.get("anchor_kind"),
                "anchor_span_s": traj.get("anchor_span_s"),
                "release_speed_m_s": traj.get("release_speed_m_s"),
                "path_extent_m": traj.get("path_extent_m"),
                "trajectory_error": traj.get("error"),
            }
            for method in METHODS:
                entry = (window.get("methods") or {}).get(method) or {}
                metrics = entry.get("metrics") or {}
                for key in (
                    "valid_fraction", "n_valid", "n_samples",
                    "tensor_rms_rel", "principal_moment_rel",
                    "box_side_rel_range_max",
                    "shape_rate_rel_per_s",
                    "principal_slope_rel_max_per_s",
                    "world_momentum_rel_std",
                    "axes_max_step_deg", "axes_pairwise_max_deg",
                    "residual_rms", "residual_mean",
                    "condition_mean",
                    "peaks_omega_max", "peaks_omega_t_norm",
                    "peaks_tensor_deviation_max_rel",
                    "peaks_tensor_deviation_t_norm",
                    "peaks_rate_max_rel_per_s", "peaks_rate_t_norm",
                    "peaks_principal_0_t_min_norm",
                    "peaks_principal_0_t_max_norm",
                    "peaks_principal_1_t_min_norm",
                    "peaks_principal_1_t_max_norm",
                    "peaks_principal_2_t_min_norm",
                    "peaks_principal_2_t_max_norm",
                    "peaks_box_0_t_min_norm", "peaks_box_0_t_max_norm",
                    "peaks_box_1_t_min_norm", "peaks_box_1_t_max_norm",
                    "peaks_box_2_t_min_norm", "peaks_box_2_t_max_norm",
                ):
                    base[f"{method}_{key}"] = metrics.get(key)
                base[f"{method}_error"] = entry.get("error")
            rows.append(base)
    return rows


def curves_rows(curves_rows: list[dict]) -> dict[str, list[dict]]:
    grouped = {"sliding": [], "smooth": []}
    for row in curves_rows:
        grouped[row["method"]].append(row)
    return grouped


def scan(
    root: str | Path = _REPO_ROOT,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    series_filter: list[int] | None = None,
    files_filter: list[str] | None = None,
    write_figures: bool = True,
) -> dict:
    """Выполнить полный анализ, записать JSON/CSV/PNG/report.md."""
    started = time.perf_counter()
    root_path = Path(root)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    paths = discover_recordings(root_path)
    if series_filter:
        allowed = {int(x) for x in series_filter}
        paths = [p for p in paths if parse_series_number(p) in allowed]
    if files_filter:
        wanted = {Path(x).name for x in files_filter}
        available = {p.name for p in paths}
        unknown = sorted(wanted - available)
        paths = [p for p in paths if p.name in wanted]
        if unknown and not paths:
            raise ValueError(f"no matching files: {', '.join(unknown)}")

    records: list[dict] = []
    ephemerals: dict = {}
    curves_by_file: dict = {}
    traces_dir = out_path / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    traces_written = 0
    for index, path in enumerate(paths, start=1):
        print(f"[{index}/{len(paths)}] {path.name} ...", flush=True)
        record, ephemeral = analyze_file(path)
        records.append(record)
        ephemerals[path.name] = ephemeral
        if ephemeral.get("curves"):
            curves_by_file[path.name] = {
                method: payload for method, payload in ephemeral["curves"].items()
                if payload is not None
            }
        for method, arrays in sorted((ephemeral.get("traces") or {}).items()):
            trace_name = f"{path.stem}_{method}.npz"
            np.savez_compressed(traces_dir / trace_name, **arrays)
            record.setdefault("trace_files", {})[method] = (
                f"traces/{trace_name}"
            )
            traces_written += 1
        status = (
            f"ok ({len(record['windows'])} окон, accepted={record['accepted']})"
            if record["status"] == "ok"
            else f"{record['status']}: {record['error']}"
        )
        print(f"    {status} [{record['runtime_s']:.2f} с]", flush=True)

    series_summary = aggregate_series(records, ephemerals)
    curves, flat_curve_rows = build_curves(records, curves_by_file)
    comparisons = compute_comparisons(records, series_summary, ephemerals)
    quality = quality_summary(records)
    elapsed = time.perf_counter() - started

    results: dict = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "root": str(root_path),
        "config": {
            "nominal_masses_kg": {str(k): v for k, v in NOMINAL_MASSES_KG.items()},
            "nominal_mass_notes": {str(k): v for k, v in NOMINAL_MASS_NOTES.items()},
            "curve_grid_points": CURVE_GRID_POINTS,
            "methods": {
                "sliding": {
                    "window_s": DEFAULT_WINDOW_S,
                    "prior_weight": DEFAULT_PRIOR_WEIGHT,
                },
                "smooth": {
                    "knot_spacing_s": DEFAULT_KNOT_SPACING_S,
                    "deviation_weight": DEFAULT_DEVIATION_WEIGHT,
                },
            },
            "saturation_thresholds": quality["saturation_thresholds"],
            "primary_window_rule": (
                "первое окно с included=True, quality='ok' и допустимой формой; "
                "кривые, pooled-фит и корреляции используют только его"
            ),
            "valid_shape_rule": (
                "quality=='ok' и главные моменты конечны, положительны и "
                "удовлетворяют треугольному неравенству lambda1+lambda2>lambda3"
            ),
            "acc_calibration": (
                "без паспорта: сырой acc; gyro bias оценивается автоматически "
                "detect_flights; повороты C_i оцениваются fit_flights"
            ),
            "filters": {
                "series": series_filter,
                "files": files_filter,
            },
        },
        "runtime_s": elapsed,
        "files": records,
        "series": series_summary,
        "comparisons": comparisons,
        "old_report": {
            "source": "reports/A/throw_series_report.md",
            "accepted_files": list(OLD_ACCEPTED_FILES),
            "pooled": {
                str(k): {
                    "moments": v["moments"],
                    "residual": v["residual"],
                    "ratios_to_max": [
                        v["moments"][0] / v["moments"][2],
                        v["moments"][1] / v["moments"][2],
                        v["moments"][2] / v["moments"][2],
                    ],
                }
                for k, v in OLD_REPORT_POOLED.items()
            },
        },
        "quality": quality,
        "outputs": {},
        "figures": {},
    }

    files_rows = files_summary_rows(records)
    windows_rows = windows_summary_rows(records)
    grouped_rows = curves_rows(flat_curve_rows)

    results["outputs"] = {
        "results_json": str(out_path / "results.json"),
        "files_summary_csv": str(out_path / "files_summary.csv"),
        "windows_summary_csv": str(out_path / "windows_summary.csv"),
        "curves_sliding_csv": str(out_path / "curves_sliding.csv"),
        "curves_smooth_csv": str(out_path / "curves_smooth.csv"),
        "traces_dir": str(traces_dir),
        "report_md": str(out_path / "report.md"),
    }
    results["traces_written"] = traces_written

    results_json = jsonable(results)
    (out_path / "results.json").write_text(
        json.dumps(results_json, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    if files_rows:
        _write_csv(
            out_path / "files_summary.csv",
            list(files_rows[0].keys()),
            [{k: _fmt_cell(v) for k, v in row.items()} for row in files_rows],
        )
    if windows_rows:
        _write_csv(
            out_path / "windows_summary.csv",
            list(windows_rows[0].keys()),
            [{k: _fmt_cell(v) for k, v in row.items()} for row in windows_rows],
        )
    for method in METHODS:
        rows = grouped_rows[method]
        if rows:
            _write_csv(
                out_path / f"curves_{method}.csv",
                ["series", "metric", "comp", "normalized_t", "mean", "std", "n"],
                [
                    {
                        "series": row["series"],
                        "metric": row["metric"],
                        "comp": row["comp"],
                        "normalized_t": f"{row['normalized_t']:.8g}",
                        "mean": f"{row['mean']:.8g}",
                        "std": f"{row['std']:.8g}",
                        "n": row["n"],
                    }
                    for row in rows
                ],
            )

    if write_figures:
        try:
            from analysis import series_plots
            figures = series_plots.make_all_figures(
                results_json, curves, records, curves_by_file, out_path,
            )
            results_json["figures"] = figures
            (out_path / "results.json").write_text(
                json.dumps(results_json, ensure_ascii=False, indent=2,
                           allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            print(f"warning: figures failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            results_json["figures"]["error"] = f"{type(exc).__name__}: {exc}"

    elapsed_total = time.perf_counter() - started
    results_json["runtime_s"] = elapsed_total
    (out_path / "results.json").write_text(
        json.dumps(results_json, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    from analysis import series_markdown

    markdown = series_markdown.build_markdown(results_json)
    (out_path / "report.md").write_text(markdown, encoding="utf-8")
    print(
        f"done: {len(records)} файлов за {elapsed_total:.1f} с; "
        f"отчёт: {out_path / 'report.md'}",
    )
    return results_json


def regenerate_report(out_dir: str | Path = DEFAULT_OUT_DIR) -> Path:
    """Пересобрать `report.md` из существующего `results.json`."""
    out_path = Path(out_dir)
    source = out_path / "results.json"
    if not source.is_file():
        raise FileNotFoundError(f"results.json not found in {out_path}")
    results = json.loads(source.read_text(encoding="utf-8"))
    from analysis import series_markdown

    markdown = series_markdown.build_markdown(results)
    target = out_path / "report.md"
    target.write_text(markdown, encoding="utf-8")
    return target


def compare(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    series_filter: list[int] | None = None,
    files_filter: list[str] | None = None,
) -> str:
    """Краткая сводка сравнения из `results.json` (для stdout)."""
    out_path = Path(out_dir)
    source = out_path / "results.json"
    if not source.is_file():
        raise FileNotFoundError(f"results.json not found in {out_path}")
    results = json.loads(source.read_text(encoding="utf-8"))
    lines = ["Серия | Масса, г | Файлов | λ1, λ2, λ3 | λ1/λ3 | λ2/λ3"]
    for key in sorted(results.get("series", {}), key=int):
        if series_filter and int(key) not in {int(x) for x in series_filter}:
            continue
        summary = results["series"][key]
        pooled = summary.get("pooled") or {}
        moments = pooled.get("principal_moments")
        if moments is None:
            lines.append(
                f"{key} | {summary.get('nominal_mass_kg', 0) * 1000:.0f} | "
                f"{summary.get('files_valid')}/{summary.get('files_total')} | "
                "нет pooled-фита",
            )
            continue
        lines.append(
            f"{key} | {summary.get('nominal_mass_kg', 0) * 1000:.0f} | "
            f"{summary.get('files_valid')}/{summary.get('files_total')} | "
            f"{moments[0]:.5f}, {moments[1]:.5f}, {moments[2]:.5f} | "
            f"{pooled.get('lambda1_over_lambda3', float('nan')):.4f} | "
            f"{pooled.get('lambda2_over_lambda3', float('nan')):.4f}",
        )
    if files_filter:
        wanted = {Path(x).name for x in files_filter}
        lines.append("")
        lines.append("Файл | Серия | accepted | λ1/λ3 | λ2/λ3 | smooth tensor_rms_rel")
        for record in results.get("files", []):
            if record["file"] not in wanted:
                continue
            fit = record.get("fit") or {}
            metrics = record.get("metrics") or {}
            l1 = fit.get("lambda1_over_lambda3")
            l2 = fit.get("lambda2_over_lambda3")
            tr = metrics.get("smooth_tensor_rms_rel")
            def _f(x):
                return "—" if x is None else f"{float(x):.4f}"
            lines.append(
                f"{record['file']} | {record.get('series')} | "
                f"{'да' if record.get('accepted') else 'нет'} | "
                f"{_f(l1)} | {_f(l2)} | {_f(tr)}",
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_int_list(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(part) for part in text.split(",") if part.strip()]


def _parse_file_list(text: str | None) -> list[str] | None:
    if not text:
        return None
    return [part.strip() for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Анализ серий throw_*.bin: метрики, графики и отчёт.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser(
        "scan", help="полный анализ, JSON/CSV/PNG и report.md",
    )
    scan_parser.add_argument("--root", default=str(_REPO_ROOT))
    scan_parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    scan_parser.add_argument(
        "--series", default=None,
        help="фильтр серий через запятую, например 1,2",
    )
    scan_parser.add_argument(
        "--files", default=None,
        help="фильтр имён файлов через запятую, например throw_101.bin,throw_205.bin",
    )
    scan_parser.add_argument(
        "--no-figures", action="store_true",
        help="не строить PNG (быстрее)",
    )

    report_parser = subparsers.add_parser(
        "report", help="пересобрать report.md из results.json",
    )
    report_parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    compare_parser = subparsers.add_parser(
        "compare", help="краткое сравнение из results.json",
    )
    compare_parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    compare_parser.add_argument("--series", default=None)
    compare_parser.add_argument("--files", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "scan":
            scan(
                root=args.root,
                out_dir=args.out_dir,
                series_filter=_parse_int_list(args.series),
                files_filter=_parse_file_list(args.files),
                write_figures=not args.no_figures,
            )
            return 0
        if args.command == "report":
            target = regenerate_report(args.out_dir)
            print(f"wrote: {target}")
            return 0
        if args.command == "compare":
            text = compare(
                args.out_dir,
                series_filter=_parse_int_list(args.series),
                files_filter=_parse_file_list(args.files),
            )
            print(text, end="")
            return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
