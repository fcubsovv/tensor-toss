"""Общие элементы офлайн-отчётов host: геометрия тела, форматирование, запись."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from body import jsonable

MAX_REPLAY_FRAMES = 600


def source_payload(
    csv_path: Path,
    flight,
    sensor_ids: tuple[int, ...],
    digest: str,
) -> dict[str, Any]:
    """Общий JSON-блок источника для офлайн-отчётов."""
    t = np.asarray(flight.t, float)
    t_min, t_max = float(t[0]), float(t[-1])
    dt = float(np.median(np.diff(t)))
    return {
        "csv": csv_path.name,
        "sha256": digest,
        "sensor_ids": [int(sid) for sid in sensor_ids],
        "sample_rate_hz": 1.0 / dt if dt > 0 else None,
        "duration_s": t_max - t_min,
        "t_start_s": t_min,
        "t_end_s": t_max,
        "samples": int(len(t)),
    }


def round_values(values, digits: int) -> list[float]:
    return [round(float(x), digits) for x in np.asarray(values, float)]


def round_rows(values, digits: int) -> list[list[float]]:
    return [
        [round(float(x), digits) for x in row]
        for row in np.asarray(values, float)
    ]


def round_matrices(values, digits: int) -> list[list[list[float]]]:
    return [
        [
            [round(float(x), digits) for x in row]
            for row in matrix
        ]
        for matrix in np.asarray(values, float)
    ]


def _relative_mounts(
    sensor_ids: tuple[int, ...],
    positions: np.ndarray,
    rotations: np.ndarray,
) -> list[dict]:
    """Описание крепления датчиков относительно B (S0): p_i и поворот C_i."""
    mounts = []
    for row in range(1, len(sensor_ids)):
        rotvec = Rotation.from_matrix(rotations[row].T).as_rotvec()
        angle = float(np.linalg.norm(rotvec))
        axis = rotvec / angle if angle > 1e-12 else np.zeros(3)
        mounts.append({
            "sensor_id": int(sensor_ids[row]),
            "position_m": positions[row],
            "distance_m": float(np.linalg.norm(positions[row])),
            "rotation_from_B_deg": float(np.degrees(angle)),
            "rotation_axis_in_B": axis,
            "rotation_matrix_C": rotations[row],
        })
    return mounts


def body_report_payload(
    body,
    sensor_ids: tuple[int, ...],
) -> dict[str, Any]:
    """Общий JSON-блок восстановленного тела для отчётов и плеера."""
    principal = body.principal()
    rotations = body.sensors.rotations
    positions = body.sensors.positions
    cm = np.asarray(body.cm, float)
    cm_from_sensors = [
        rotations[row] @ (cm - positions[row])
        for row in range(len(sensor_ids))
    ]
    return jsonable({
        "inertia_trace1": body.inertia,
        "principal_moments_trace1": principal.moments,
        "principal_moments_ratio_to_max": (
            principal.moments / max(float(principal.moments[-1]), 1e-30)
        ),
        "principal_axes_in_B": principal.axes,
        "cm_m": cm,
        "cm_distance_m": float(np.linalg.norm(cm)),
        "sensor_ids": [int(sid) for sid in sensor_ids],
        "sensor_positions_m": positions,
        "sensor_rotations_C": rotations,
        "cm_from_sensors_local_m": cm_from_sensors,
        "relative_mounts": _relative_mounts(
            sensor_ids, positions, rotations,
        ),
    })


def passport_summary_payload(
    passport: dict,
    *,
    source: str | Path | None = None,
) -> dict[str, Any]:
    """Самодостаточный блок паспорта для отчётов/плеера.

    Копирует исходные поля `vpv.body_passport.v1` и добавляет вычисленные
    главные моменты/масштаб, если их нет в явном виде.
    """
    if not isinstance(passport, dict):
        raise ValueError("passport must be a JSON object")
    summary: dict[str, Any] = dict(passport)
    if source is not None:
        summary["source_file"] = Path(source).name

    shape = passport.get("inertia_shape_trace1")
    if shape is not None:
        try:
            matrix = np.asarray(shape, float)
            if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)):
                values, axes = np.linalg.eigh(0.5 * (matrix + matrix.T))
                if "principal_moments_trace1" not in summary:
                    summary["principal_moments_trace1"] = values.tolist()
                if "principal_axes_in_A" not in summary:
                    summary["principal_axes_in_A"] = axes.tolist()
        except (TypeError, ValueError):
            pass

    absolute = passport.get("absolute_inertia_kg_m2")
    if absolute is not None:
        try:
            matrix = np.asarray(absolute, float)
            if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)):
                symmetric = 0.5 * (matrix + matrix.T)
                values, axes = np.linalg.eigh(symmetric)
                if "absolute_scale_factor_kg_m2" not in summary:
                    summary["absolute_scale_factor_kg_m2"] = float(
                        np.trace(symmetric)
                    )
                if "absolute_principal_moments_kg_m2" not in summary:
                    summary["absolute_principal_moments_kg_m2"] = (
                        values.tolist()
                    )
                if "absolute_principal_axes_in_A" not in summary:
                    summary["absolute_principal_axes_in_A"] = (
                        axes.tolist()
                    )
        except (TypeError, ValueError):
            pass
    return jsonable(summary)


def fmt_vec(values, digits: int = 4) -> str:
    return "(" + ", ".join(f"{float(x):.{digits}f}" for x in values) + ")"


def fmt_matrix_lines(matrix, digits: int = 5) -> list[str]:
    return [
        "[" + ", ".join(f"{float(x):+.{digits}f}" for x in row) + "]"
        for row in matrix
    ]


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path: Path, payload: Any) -> None:
    write_text_atomic(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
    )
