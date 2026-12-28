"""Отчёты для демонстрационного меню: 2D-реплеи маятников.

JSON-артефакт `vpv.pendulum_demo.v1` содержит график измеренной и
модельной угловой скорости вдоль оси маятника, канонические результаты
паспорта и встроенный блок паспорта тела.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

from body import load_host_csv
from body.core.constants import STANDARD_GRAVITY

from .reporting import passport_summary_payload, source_payload

PENDULUM_SCHEMA = "vpv.pendulum_demo.v1"
PLOT_FILTER_CUTOFF_HZ = 3.2
PLOT_FILTER_ORDER = 8
PLOT_MAX_POINTS = 600


def _read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return data


def _find_record(items: list, label: str, what: str) -> dict:
    for item in items:
        if not isinstance(item, dict):
            continue
        spec = item.get("spec") if isinstance(item.get("spec"), dict) else {}
        if item.get("label") == label or spec.get("label") == label:
            return item
    raise ValueError(f"{what} has no record for {label}")


def _sensor_gyro_in_A(flight, passport: dict, bias_sensor: np.ndarray) -> np.ndarray:
    """Перевести дебейзенный gyro всех датчиков в A и усреднить."""
    mounting = passport.get("sensor_mounting") or {}
    rotations = mounting.get("rotations_A_to_sensor")
    rows = []
    for row in range(flight.n_sensors):
        gyro = np.asarray(flight.gyro[row], float) - bias_sensor[row]
        if rotations is not None:
            rotation = np.asarray(rotations[row], float)
            if rotation.shape != (3, 3):
                raise ValueError("passport rotation matrix must be 3x3")
            gyro = gyro @ rotation
        rows.append(gyro)
    return np.mean(rows, axis=0)


def _decimate(t: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    n = len(t)
    if n <= PLOT_MAX_POINTS:
        return (t, *arrays)
    keep = np.unique(
        np.linspace(0, n - 1, PLOT_MAX_POINTS).round().astype(int)
    )
    return (t[keep], *(array[keep] for array in arrays))


def build_pendulum_report(
    csv_path: str | Path,
    passport_path: str | Path,
    details_path: str | Path,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """Собрать данные 2D-просмотра маятника по CSV и паспорту."""
    csv_path = Path(csv_path)
    passport_path = Path(passport_path)
    details_path = Path(details_path)
    label = label or csv_path.stem
    passport = _read_json(passport_path)
    details = _read_json(details_path)
    rec = _find_record(
        details.get("pendulum_details") or [], label, "details.pendulum_details",
    )
    pend = _find_record(details.get("pends") or [], label, "details.pends")
    scale_measurements = passport.get("scale_measurements") or []
    scale = next((
        item for item in scale_measurements
        if isinstance(item, dict) and item.get("label") == label
    ), None)
    if scale is None:
        raise ValueError(f"passport has no scale measurement for {label}")

    flight = load_host_csv(str(csv_path))
    sensor_ids = flight.sensor_ids or tuple(range(flight.n_sensors))
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    calibration = passport.get("calibration") or {}
    biases = (calibration.get("gyro_bias_rad_s") or {}).get(label)
    if biases is None:
        raise ValueError(f"passport has no gyro bias for {label}")
    bias_sensor = np.asarray(biases, float)
    if bias_sensor.shape != (flight.n_sensors, 3):
        raise ValueError("gyro bias shape does not match recording sensors")
    omega_a = _sensor_gyro_in_A(flight, passport, bias_sensor)

    varpro = rec.get("varpro_avg") or {}
    axis = np.asarray(varpro.get("axis_A"), float)
    if axis.shape != (3,):
        raise ValueError("pendulum fit has no axis_A")
    axis = axis / max(float(np.linalg.norm(axis)), 1e-30)
    omega0 = float(varpro["omega0_rad_s"])
    gamma = float(varpro["gamma_1_s"])
    theta0 = float(varpro["theta0_rad"])
    omega_d = math.sqrt(max(omega0 * omega0 - gamma * gamma, 1e-12))

    rest = rec.get("rest_window_s")
    osc = rec.get("osc_window_s")
    if not (isinstance(rest, list) and len(rest) == 2
            and isinstance(osc, list) and len(osc) == 2):
        raise ValueError("pendulum windows are missing")
    t_raw = np.asarray(flight.t, float)
    signal = omega_a @ axis
    dt = float(np.median(np.diff(t_raw)))
    fs = 1.0 / dt
    cutoff = min(PLOT_FILTER_CUTOFF_HZ, 0.45 * fs)
    sos = butter(PLOT_FILTER_ORDER, cutoff / (0.5 * fs), output="sos")
    filtered = sosfiltfilt(sos, signal)
    mask = (t_raw >= float(osc[0])) & (t_raw <= float(osc[1]))
    if int(mask.sum()) < 8:
        raise ValueError("oscillation window has too few samples")
    t_osc = t_raw[mask] - float(osc[0])
    measured = filtered[mask]

    # Фаза и амплитуда при фиксированных канонических ω0, γ.
    decay = np.exp(-gamma * t_osc)
    basis = np.column_stack([
        decay * np.cos(omega_d * t_osc),
        decay * np.sin(omega_d * t_osc),
        np.ones_like(t_osc),
    ])
    coef, *_ = np.linalg.lstsq(basis, measured, rcond=None)
    a_cos, a_sin, offset = (float(x) for x in coef)
    amp = float(math.hypot(a_cos, a_sin))
    model = (
        decay * (a_cos * np.cos(omega_d * t_osc)
                 + a_sin * np.sin(omega_d * t_osc))
        + offset
    )
    envelope = amp * decay
    plot_t, plot_meas, plot_model, env_hi, env_lo = _decimate(
        t_osc, measured, model, offset + envelope, offset - envelope,
    )
    plot_rms = float(np.sqrt(np.mean((model - measured) ** 2)))

    arm = rec.get("dynamic_arm") or {}
    moment = rec.get("moment") or {}
    moment_obj = {
        "I_C_kg_m2": moment.get("I_C_kg_m2"),
        "sigma_kg_m2": scale.get("sigma_kg_m2"),
        "projection_axis_shape": moment.get("projection_axis_shape"),
        "lambda_kg_m2": moment.get("lambda_kg_m2"),
        "I_C_without_nonlinear_kg_m2": moment.get(
            "I_C_without_nonlinear_kg_m2",
        ),
        "lambda_without_nonlinear_kg_m2": (
            float(moment["I_C_without_nonlinear_kg_m2"])
            / float(moment["projection_axis_shape"])
            if moment.get("I_C_without_nonlinear_kg_m2") is not None
            and moment.get("projection_axis_shape") else None
        ),
    }
    report: dict[str, Any] = {
        "schema": PENDULUM_SCHEMA,
        "title": f"Маятник · {label}",
        "label": label,
        "source": source_payload(csv_path, flight, sensor_ids, digest),
        "nominal_length_mm_from_filename": rec.get(
            "nominal_length_mm_from_filename",
        ),
        "windows_s": {
            "rest": [float(rest[0]), float(rest[1])],
            "osc": [float(osc[0]), float(osc[1])],
        },
        "mass_kg": passport.get("mass_kg"),
        "gravity_m_s2": STANDARD_GRAVITY,
        "fit": {
            "omega0_rad_s": omega0,
            "gamma_1_s": gamma,
            "theta0_rad": theta0,
            "period_s": 2.0 * math.pi / omega0,
            "omega_damped_rad_s": omega_d,
            "omega_small_amplitude_rad_s": pend.get("wlin"),
            "nuisance_freq_hz": varpro.get("nuisance_freq_hz"),
            "nuisance_gamma_1_s": varpro.get("nuisance_gamma_1_s"),
            "rms_rad_s": varpro.get("rms_rad_s"),
            "amplitude_rad_s": (
                (pend.get("rv") or {}).get("avg") or {}
            ).get("amp"),
            "axis_in_A": axis.tolist(),
            "plot_amplitude_rad_s": amp,
            "plot_phase_rad": math.atan2(a_sin, a_cos),
            "plot_offset_rad_s": offset,
            "plot_rms_rad_s": plot_rms,
            "plot_filter_cutoff_hz": cutoff,
            "plot_filter_order": PLOT_FILTER_ORDER,
        },
        "dynamic_arm": {
            "d_perp_m": arm.get("d_perp_m"),
            "sigma_m": arm.get("d_perp_fit_sigma_m"),
            "d_s0_m": arm.get("d_per_sensor_S0_m"),
            "d_s1_m": arm.get("d_per_sensor_S1_m"),
            "rms_dynamic_m_s2": arm.get("rms_free_m_s2"),
        },
        "moment": moment_obj,
        "plot": {
            "t_s": [round(float(x), 5) for x in plot_t],
            "measured_rad_s": [round(float(x), 5) for x in plot_meas],
            "model_rad_s": [round(float(x), 5) for x in plot_model],
            "envelope_hi_rad_s": [round(float(x), 5) for x in env_hi],
            "envelope_lo_rad_s": [round(float(x), 5) for x in env_lo],
        },
        "passport": passport_summary_payload(
            passport, source=passport_path.name,
        ),
        "note": (
            "Измеренная кривая — проекция усреднённого gyro S0/S1 (в осях A) "
            "на ось n после Butterworth ФНЧ 8-го порядка 3.2 Гц. "
            "Плечо d найдено динамически по акселерометрам; длины 161/160 мм "
            "в именах файлов не являются d."
        ),
    }
    if scale.get("note"):
        report["scale_note"] = scale["note"]
    return report
