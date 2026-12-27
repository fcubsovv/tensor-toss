"""Offline passport and 3D replay for manually marked free-flight windows.

Physics and fitting stay in `body`; this module only parses the analysis
configuration, orchestrates the fit, and writes the local report artifacts:
`passport.json`, `report.md` and a self-contained `viewer.html`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from body import (
    fit_flights,
    jsonable,
    load_host_csv,
    orientations,
    shape_system,
    to_components,
)

from ..ui.throw_viewer import render_html

SCHEMA = "vpv.window_analysis.v1"
# Ограничение размера HTML: при необходимости кадры прореживаются равномерно.
MAX_REPLAY_FRAMES = 600
REPLAY_TIME_DECIMALS = 5
REPLAY_QUAT_DECIMALS = 6
REPLAY_OMEGA_DECIMALS = 4


@dataclass(frozen=True)
class WindowSpec:
    label: str
    start_s: float
    end_s: float
    include: bool = True
    note: str = ""


@dataclass(frozen=True)
class WindowConfig:
    title: str
    rest_windows_s: tuple[tuple[float, float], ...]
    windows: tuple[WindowSpec, ...]


def _finite_float(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be a number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite")
    return number


def _parse_span(value: Any, what: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{what} must be [start_s, end_s]")
    start = _finite_float(value[0], f"{what}[0]")
    end = _finite_float(value[1], f"{what}[1]")
    if end <= start:
        raise ValueError(f"{what}: end_s must be greater than start_s")
    return start, end


def load_window_config(path: str | Path) -> WindowConfig:
    """Прочитать JSON с окнами бросков и окнами покоя для оценки смещений."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("window config must be a JSON object")
    raw_windows = data.get("windows")
    if not isinstance(raw_windows, list) or not raw_windows:
        raise ValueError("window config needs a non-empty 'windows' list")
    windows = []
    for index, item in enumerate(raw_windows):
        if not isinstance(item, dict):
            raise ValueError(f"windows[{index}] must be an object")
        label = str(item.get("label", "")).strip()
        if not label:
            raise ValueError(f"windows[{index}] needs a non-empty label")
        start, end = _parse_span(
            [item.get("start_s"), item.get("end_s")],
            f"windows[{index}] ({label})",
        )
        include = item.get("include", True)
        if not isinstance(include, bool):
            raise ValueError(f"windows[{index}].include must be boolean")
        windows.append(WindowSpec(
            label=label,
            start_s=start,
            end_s=end,
            include=include,
            note=str(item.get("note", "")).strip(),
        ))
    if not any(window.include for window in windows):
        raise ValueError("at least one window must have include=true")
    raw_rest = data.get("rest_windows_s", [])
    if not isinstance(raw_rest, list):
        raise ValueError("rest_windows_s must be a list of [start_s, end_s]")
    rest = tuple(
        _parse_span(item, f"rest_windows_s[{index}]")
        for index, item in enumerate(raw_rest)
    )
    title = str(data.get("title") or source.stem)
    return WindowConfig(title=title, rest_windows_s=rest, windows=tuple(windows))


def estimate_gyro_bias(
    flight,
    rest_windows_s: tuple[tuple[float, float], ...] | list[tuple[float, float]],
) -> np.ndarray:
    """Медиана гироскопа в окнах покоя: смещение (M, 3) в осях датчиков."""
    m = flight.n_sensors
    if not rest_windows_s:
        return np.zeros((m, 3))
    t = np.asarray(flight.t, float)
    mask = np.zeros(len(t), dtype=bool)
    for start, end in rest_windows_s:
        mask |= (t >= float(start)) & (t <= float(end))
    if not np.any(mask):
        raise ValueError("rest windows contain no samples")
    return np.array([
        np.median(flight.gyro[row][mask], axis=0)
        for row in range(m)
    ])


def _check_span_inside(
    span: tuple[float, float],
    t_min: float,
    t_max: float,
    what: str,
) -> None:
    if span[0] < t_min - 1e-9 or span[1] > t_max + 1e-9:
        raise ValueError(
            f"{what} [{span[0]:.4f}, {span[1]:.4f}] s is outside "
            f"record [{t_min:.4f}, {t_max:.4f}] s"
        )


def _replay_window(flight, gyro_bias: np.ndarray) -> dict:
    """Кадры для 3D-просмотра: относительное время, q (w,x,y,z) и omega_B."""
    t = np.asarray(flight.t, float)
    t_rel = t - t[0]
    omega_b = flight.gyro[0] - gyro_bias[0]
    rotations = orientations(t_rel, omega_b)
    quat = Rotation.from_matrix(rotations).as_quat()[:, [3, 0, 1, 2]]
    # Keep one quaternion hemisphere so nearby frames interpolate consistently.
    for k in range(1, len(quat)):
        if float(np.dot(quat[k], quat[k - 1])) < 0.0:
            quat[k] = -quat[k]
    if len(t_rel) > MAX_REPLAY_FRAMES:
        keep = np.unique(np.linspace(
            0, len(t_rel) - 1, MAX_REPLAY_FRAMES,
        ).round().astype(int))
        t_rel, quat, omega_b = t_rel[keep], quat[keep], omega_b[keep]
    return {
        "t": [round(float(x), REPLAY_TIME_DECIMALS) for x in t_rel],
        "q": [
            [round(float(x), REPLAY_QUAT_DECIMALS) for x in row]
            for row in quat
        ],
        "omega": [
            [round(float(x), REPLAY_OMEGA_DECIMALS) for x in row]
            for row in omega_b
        ],
    }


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
    """Общий JSON-блок восстановленного тела для отчётов/просмотрщика."""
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


def build_window_report(
    csv_path: str | Path,
    config_path: str | Path,
) -> tuple[dict, dict]:
    """Посчитать паспорт по включённым окнам и подготовить данные 3D-просмотра."""
    csv_path = Path(csv_path)
    config = load_window_config(config_path)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    flight = load_host_csv(str(csv_path))
    sensor_ids = flight.sensor_ids or tuple(range(flight.n_sensors))
    t_min, t_max = float(flight.t[0]), float(flight.t[-1])

    for index, spec in enumerate(config.windows):
        _check_span_inside(
            (spec.start_s, spec.end_s), t_min, t_max,
            f"windows[{index}] ({spec.label})",
        )
    for index, span in enumerate(config.rest_windows_s):
        _check_span_inside(span, t_min, t_max, f"rest_windows_s[{index}]")

    gyro_bias = estimate_gyro_bias(flight, config.rest_windows_s)
    acc_bias = np.zeros_like(gyro_bias)
    window_flights = [
        flight.between(spec.start_s, spec.end_s) for spec in config.windows
    ]
    included = [
        index for index, spec in enumerate(config.windows) if spec.include
    ]
    fit = fit_flights(
        [window_flights[index] for index in included],
        gyro_bias=gyro_bias,
        acc_bias=acc_bias,
    )
    body = fit.body
    components = to_components(body.inertia)

    windows = []
    replay_windows = []
    for index, (spec, window_flight) in enumerate(
        zip(config.windows, window_flights),
    ):
        t_rel = window_flight.t - window_flight.t[0]
        omega_b = window_flight.gyro[0] - gyro_bias[0]
        system = shape_system(t_rel, omega_b)
        norm_system = float(np.linalg.norm(system))
        residual = (
            float(np.linalg.norm(system @ components) / norm_system)
            if norm_system > 0.0 else None
        )
        speeds = np.linalg.norm(omega_b, axis=1)
        windows.append({
            "index": index,
            "label": spec.label,
            "start_s": float(spec.start_s),
            "end_s": float(spec.end_s),
            "duration_s": float(window_flight.t[-1] - window_flight.t[0]),
            "samples": int(len(window_flight.t)),
            "mean_omega_rad_s": float(np.mean(speeds)),
            "max_omega_rad_s": float(np.max(speeds)),
            "shape_residual": residual,
            "included": bool(spec.include),
            "note": spec.note,
        })
        replay_windows.append(_replay_window(window_flight, gyro_bias))

    dt = float(np.median(np.diff(flight.t)))
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": config.title,
        "source": {
            "csv": csv_path.name,
            "sha256": digest,
            "sensor_ids": [int(sid) for sid in sensor_ids],
            "sample_rate_hz": 1.0 / dt if dt > 0 else None,
            "duration_s": t_max - t_min,
            "t_start_s": t_min,
            "t_end_s": t_max,
            "samples": int(len(flight.t)),
        },
        "processing": {
            "body_frame": "оси и начало первого активного датчика (S0)",
            "rest_windows_s": [
                [float(a), float(b)] for a, b in config.rest_windows_s
            ],
            "gyro_bias_rad_s": {
                str(sid): gyro_bias[row]
                for row, sid in enumerate(sensor_ids)
            },
            "gyro_bias_method": "медиана по объединённым окнам покоя",
            "acc_bias_m_s2": {
                str(sid): acc_bias[row]
                for row, sid in enumerate(sensor_ids)
            },
            "acc_bias_note": (
                "не оценивалось (принято нулевым): одной позы недостаточно "
                "для 6-позиционной калибровки акселерометров"
            ),
        },
        "fit": {
            "included_labels": [
                config.windows[index].label for index in included
            ],
            "body": body_report_payload(body, sensor_ids),
            "diagnostics": fit.diagnostics,
        },
        "windows": windows,
        "limitations": [
            "Свободный полёт даёт только форму I/tr(I): абсолютный масштаб "
            "в кг·м² требует массы и маятника/трифиляра/крутильного эталона.",
            "Инерциальная ориентация каждого окна получена интегрированием "
            "ω_B от начала окна; начальный кадр совпадает с B, yaw не привязан "
            "к внешней системе и магнитометру.",
            "Акселерометры не откалиброваны по 6 положениям; смещения acc "
            "приняты нулевыми, геометрия зависит от сырых шкал/осей.",
            "Эллипсоид инерции в просмотрщике показан с условным масштабом: "
            "его форма следует из I/tr(I), но не является размером тела.",
            "Окна с включённым флагом include=false не участвуют в фите; "
            "их невязка показана для контроля качества.",
        ],
    }
    report = jsonable(report)
    payload = {
        "report": report,
        "replay": {
            "max_frames": MAX_REPLAY_FRAMES,
            "windows": replay_windows,
        },
    }
    return report, payload


def _fmt_vec(values, digits: int = 4) -> str:
    return "(" + ", ".join(f"{float(x):.{digits}f}" for x in values) + ")"


def _fmt_matrix(matrix, digits: int = 5) -> list[str]:
    return [
        "[" + ", ".join(f"{float(x):+.{digits}f}" for x in row) + "]"
        for row in matrix
    ]


def format_window_report_markdown(report: dict) -> str:
    """Краткий человекочитаемый отчёт рядом с `passport.json` и `viewer.html`."""
    source = report["source"]
    processing = report["processing"]
    fit = report["fit"]
    body = fit["body"]
    diag = fit["diagnostics"]
    sensor_ids = source["sensor_ids"]
    lines = [
        f"# {report['title']}",
        "",
        f"- источник: `{source['csv']}` (SHA-256 `{source['sha256'][:16]}…`)",
        f"- датчики: {', '.join(f'S{sid}' for sid in sensor_ids)}",
        f"- длительность: {source['duration_s']:.3f} с, "
        f"частота: {source['sample_rate_hz']:.1f} Гц, "
        f"отсчётов на общей сетке: {source['samples']}",
        f"- система B: {processing['body_frame']}",
        "- калибровка gyro: "
        + processing["gyro_bias_method"]
        + "; "
        + "; ".join(
            f"S{sid} {_fmt_vec(processing['gyro_bias_rad_s'][str(sid)], 5)}"
            for sid in sensor_ids
        )
        + " рад/с",
        f"- acc bias: {processing['acc_bias_note']}",
        "- артефакты: `passport.json` (числа), `viewer.html` (3D-просмотр), "
        "`report.md`, `config.json` (копия разметки окон)",
        "",
        "## Окна бросков",
        "",
        "| # | Окно | t, с | Длит., с | Отсчётов | ⟨|ω|⟩, рад/с | "
        "max |ω| | Невязка формы | В фите | Примечание |",
        "|---:|---|---|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for window in report["windows"]:
        residual = window["shape_residual"]
        residual_text = "—" if residual is None else f"{100 * residual:.2f}%"
        lines.append(
            f"| {window['index'] + 1} | {window['label']} | "
            f"{window['start_s']:.2f}–{window['end_s']:.2f} | "
            f"{window['duration_s']:.3f} | {window['samples']} | "
            f"{window['mean_omega_rad_s']:.2f} | "
            f"{window['max_omega_rad_s']:.2f} | {residual_text} | "
            f"{'да' if window['included'] else 'нет'} | "
            f"{window['note'] or '—'} |"
        )
    lines += [
        "",
        "## Паспорт формы (tr I = 1, оси B = оси S0)",
        "",
        "### Тензор инерции",
        "",
        "```text",
        *_fmt_matrix(body["inertia_trace1"]),
        "```",
        "",
        f"- главные моменты: {_fmt_vec(body['principal_moments_trace1'])}",
        "- отношения к максимальному: "
        + _fmt_vec(body["principal_moments_ratio_to_max"]),
        "- главные оси (столбцы, в B):",
        "```text",
        *_fmt_matrix(body["principal_axes_in_B"]),
        "```",
        "",
        "### Геометрия",
        "",
        f"- ЦМ в B: {_fmt_vec(body['cm_m'])} м, "
        f"|c| = {body['cm_distance_m']:.4f} м",
        f"- положения датчиков p_i в B: {_fmt_vec(body['sensor_positions_m'][0])}"
        + "".join(
            f"; S{sid} {_fmt_vec(pos)} м"
            for sid, pos in zip(
                sensor_ids[1:], body["sensor_positions_m"][1:],
            )
        ),
        "- расстояние от каждого датчика до ЦМ (в его осях): "
        + "; ".join(
            f"S{sid} {_fmt_vec(vec)} м"
            for sid, vec in zip(
                sensor_ids, body["cm_from_sensors_local_m"],
            )
        ),
    ]
    for mount in body["relative_mounts"]:
        lines += [
            "",
            f"### Крепление S{mount['sensor_id']} относительно S0",
            "",
            f"- |p| = {mount['distance_m']:.4f} м, "
            f"поворот B→S{mount['sensor_id']}: "
            f"{mount['rotation_from_B_deg']:.2f}° вокруг оси в B "
            f"{_fmt_vec(mount['rotation_axis_in_B'])}",
            f"- матрица C (B→S{mount['sensor_id']}):",
            "```text",
            *_fmt_matrix(mount["rotation_matrix_C"]),
            "```",
        ]
    lines += [
        "",
        "### Диагностика фита",
        "",
        f"- включено окон: {len(fit['included_labels'])} "
        f"({', '.join(fit['included_labels'])})",
        f"- `shape_residual` = {100 * diag['shape_residual']:.2f}%, "
        f"`shape_condition` = {diag['shape_condition']:.2f}, "
        f"`shape_rank` = {diag['shape_rank']}",
        f"- `geometry_condition` = {diag['geometry_condition']:.2f}, "
        f"`position_residual` = {diag['position_residual']:.3f} м/с², "
        f"`cm_residual` = {diag['cm_residual']:.3f} м/с², "
        f"`rotation_residual` = {diag['rotation_residual']:.4f} рад/с",
        "",
        "## Ограничения",
        "",
        *[f"- {item}" for item in report["limitations"]],
        "",
        "## 3D-просмотр",
        "",
        "Откройте `viewer.html` в браузере: окна выбираются на шкале времени "
        "или в списке справа; сцена показывает восстановленное тело (корпуса "
        "S0/S1, ЦМ, главные оси, эллипсоид инерции) и его вращение по "
        "интегрированной угловой скорости выбранного окна.",
        "",
    ]
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_window_report(
    csv_path: str | Path,
    config_path: str | Path,
    out_dir: str | Path,
) -> tuple[dict, dict[str, Path]]:
    """Посчитать отчёт и сохранить `passport.json`, `report.md`, `viewer.html`."""
    report, payload = build_window_report(csv_path, config_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "config": out / "config.json",
        "passport": out / "passport.json",
        "markdown": out / "report.md",
        "viewer": out / "viewer.html",
    }
    _write_text(paths["config"], Path(config_path).read_text(encoding="utf-8"))
    _write_text(
        paths["passport"],
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text(paths["markdown"], format_window_report_markdown(report))
    _write_text(paths["viewer"], render_html(payload))
    return report, paths
