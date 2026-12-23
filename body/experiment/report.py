"""Сборка машинного и человекочитаемого отчёта по кампании измерений."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.tensor import equivalent_box, equivalent_ellipsoid
from ..identification.fit import FlightFit
from ..scaling.inertia import ScaleResult

SCHEMA = "vpv.experiment_report.v1"


def jsonable(value: Any) -> Any:
    """Привести numpy/NaN к строгому JSON-представлению."""
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def build_report(
    *,
    updated_at: str,
    mass_kg: float | None,
    calibration: dict | None,
    sensor_ids: tuple[int, ...] | None,
    shape_fit: FlightFit | None,
    shape_error: str | None,
    scale_result: ScaleResult | None,
    scale_error: str | None,
    throws: list[dict],
    pendulums: list[dict],
) -> dict:
    """Собрать сводный отчёт в формате, близком к passport_schema.json."""
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "updated_at": updated_at,
        "mass_kg": mass_kg,
        "calibration": calibration,
        "sensor_ids": sensor_ids,
        "throws": throws,
        "pendulums": pendulums,
        "shape": None,
        "shape_error": shape_error,
        "absolute": None,
        "absolute_error": scale_error,
    }
    if shape_fit is not None:
        body = shape_fit.body
        principal = body.principal()
        report["shape"] = {
            "inertia_trace1": body.inertia,
            "principal_moments": principal.moments,
            "principal_axes": principal.axes,
            "cm_m": body.cm,
            "sensor_positions_m": (
                None if body.sensors is None else body.sensors.positions
            ),
            "sensor_rotations": (
                None if body.sensors is None else body.sensors.rotations
            ),
            "diagnostics": shape_fit.diagnostics,
        }
    if scale_result is not None:
        body = scale_result.body
        principal = body.principal()
        absolute = {
            "inertia_kg_m2": body.inertia,
            "principal_moments": principal.moments,
            "principal_axes": principal.axes,
            "factor": scale_result.factor,
            "relative_error": scale_result.relative_error,
            "consistency": scale_result.consistency,
            "cm_m": body.cm,
        }
        if mass_kg is not None and mass_kg > 0:
            try:
                absolute["equivalent_box_m"] = equivalent_box(
                    mass_kg, principal.moments,
                )
                absolute["equivalent_ellipsoid_semi_axes_m"] = (
                    equivalent_ellipsoid(mass_kg, principal.moments)
                )
            except ValueError as exc:
                absolute["equivalent_geometry_error"] = str(exc)
        report["absolute"] = absolute
    return jsonable(report)


def format_markdown(report: dict) -> str:
    """Краткий человекочитаемый отчёт для файла summary.md."""
    lines = ["# Отчёт эксперимента", ""]
    lines.append(f"- обновлён: {report.get('updated_at')}")
    lines.append(f"- масса: {report.get('mass_kg')} кг")
    lines.append(f"- датчики: {report.get('sensor_ids')}")
    lines.append(f"- бросков: {len(report.get('throws') or [])}")
    lines.append(f"- маятников: {len(report.get('pendulums') or [])}")

    shape = report.get("shape")
    if shape:
        lines += [
            "",
            "## Форма тензора инерции (tr = 1)",
            f"- главные моменты: {shape.get('principal_moments')}",
            f"- ЦМ в B, м: {shape.get('cm_m')}",
            f"- положения датчиков в B, м: {shape.get('sensor_positions_m')}",
            f"- диагностика: {shape.get('diagnostics')}",
        ]
    elif report.get("shape_error"):
        lines += ["", "## Форма", f"- ошибка: {report['shape_error']}"]

    absolute = report.get("absolute")
    if absolute:
        lines += [
            "",
            "## Абсолютный тензор",
            f"- главные моменты, кг·м²: {absolute.get('principal_moments')}",
            f"- главные оси: {absolute.get('principal_axes')}",
            f"- множитель λ: {absolute.get('factor')}",
            f"- относительная ошибка: {absolute.get('relative_error')}",
            f"- согласованность осей: {absolute.get('consistency')}",
            f"- эквивалентный бокс, м: {absolute.get('equivalent_box_m')}",
        ]
    elif report.get("absolute_error"):
        lines += ["", "## Абсолютный масштаб", f"- ошибка: {report['absolute_error']}"]

    calibration = report.get("calibration")
    if calibration:
        lines += ["", "## Калибровка", f"- окно: {calibration.get('window_s')} с"]
        lines.append(f"- смещения гироскопов: {calibration.get('gyro_bias_rad_s')}")
        lines.append(f"- смещения акселерометров: {calibration.get('acc_bias_m_s2')}")

    throws = report.get("throws") or []
    if throws:
        lines += ["", "## Броски"]
        for item in throws:
            diag = item.get("diagnostics") or {}
            lines.append(
                f"- {item.get('label')}: длительность "
                f"{diag.get('flight_duration_s')} с, файлы {item.get('files')}"
            )
    pendulums = report.get("pendulums") or []
    if pendulums:
        lines += ["", "## Маятник"]
        for item in pendulums:
            lines.append(
                f"- {item.get('label')}: I = {item.get('moment_kg_m2')} "
                f"± {item.get('sigma_kg_m2')} кг·м², "
                f"T = {item.get('period_s')} с, ось {item.get('axis_in_B')}"
            )
    return "\n".join(lines) + "\n"
