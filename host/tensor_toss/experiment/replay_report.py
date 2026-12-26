"""Автоматический 3D-реплей бросков из CSV: окна, траектория, бокс.

Оркестрация остаётся в host: CSV/паспорт, вызовы `body`, отчёт и HTML.
Физика (автопоиск окон, скользящая форма, траектория) — в `body`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from body import (
    Body,
    DetectConfig,
    SensorArray,
    apply_acc_calibration,
    detect_flights,
    jsonable,
    load_host_csv,
    prepare_motion,
    track_flight_inertia,
    trajectory_window,
)
from body.identification.tracking import (
    DEFAULT_PRIOR_WEIGHT,
    DEFAULT_WINDOW_S,
)

from ..ui.throw_viewer import render_html
from .window_report import MAX_REPLAY_FRAMES, body_report_payload

SCHEMA = "vpv.replay.v1"
DEFAULT_BOX_MEAN_M = 0.12
REPLAY_TIME_DECIMALS = 5
REPLAY_POSITION_DECIMALS = 5
REPLAY_QUAT_DECIMALS = 6
REPLAY_OMEGA_DECIMALS = 4
REPLAY_SIDE_DECIMALS = 4
REPLAY_RATIO_DECIMALS = 4


def _load_passport(path: str | Path | None) -> dict[str, Any] | None:
    """Прочитать паспорт тела: калибровку acc и (если есть) геометрию."""
    if path is None:
        return None
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("passport must be a JSON object")
    schema = data.get("schema")
    if schema not in (None, "vpv.body_passport.v1"):
        raise ValueError(f"unsupported passport schema: {schema}")

    calibration = data.get("calibration") or {}
    acc_cal = calibration.get("accel_scale_bias") or {}
    scale = None
    bias = None
    acc_applied = bool(acc_cal.get("applied", False))
    if acc_applied:
        if acc_cal.get("scale_s") is not None:
            scale = np.asarray(acc_cal["scale_s"], float)
            if scale.ndim != 1 or scale.size == 0 or not np.all(np.isfinite(scale)):
                raise ValueError("passport scale_s must be a finite non-empty list")
            if np.any(scale == 0.0):
                raise ValueError("passport scale_s must be non-zero")
        if acc_cal.get("bias_sensor_m_s2") is not None:
            bias = np.asarray(acc_cal["bias_sensor_m_s2"], float)
            if (bias.ndim != 2 or bias.shape[1] != 3
                    or not np.all(np.isfinite(bias))):
                raise ValueError("passport bias_sensor_m_s2 must be (M, 3)")
        if scale is None or bias is None:
            acc_applied = False
    if scale is not None and bias is not None:
        if scale.size != bias.shape[0]:
            raise ValueError("passport acc scale/bias sensor counts differ")

    mounting = data.get("sensor_mounting") or {}
    rotations = positions = cm = None
    if (
        mounting.get("rotations_A_to_sensor") is not None
        and mounting.get("positions_m_in_A") is not None
        and data.get("cm_in_A_m") is not None
    ):
        rotations = np.asarray(mounting["rotations_A_to_sensor"], float)
        positions = np.asarray(mounting["positions_m_in_A"], float)
        cm = np.asarray(data["cm_in_A_m"], float)
        if (rotations.ndim != 3 or rotations.shape[1:] != (3, 3)
                or positions.shape != (rotations.shape[0], 3)
                or cm.shape != (3,)):
            raise ValueError("passport sensor geometry has invalid shapes")
        if not (np.all(np.isfinite(rotations)) and np.all(np.isfinite(positions))
                and np.all(np.isfinite(cm))):
            raise ValueError("passport sensor geometry must be finite")
        if positions.shape[0] < 1:
            raise ValueError("passport has no sensors")

    mass = data.get("mass_kg")
    box = data.get("equivalent_box_m") or {}
    box_scale = DEFAULT_BOX_MEAN_M
    try:
        dims = [float(box[k]) for k in ("a", "b", "c")]
        if all(math.isfinite(x) and x > 0.0 for x in dims):
            box_scale = float(np.cbrt(np.prod(dims)))
    except (KeyError, TypeError, ValueError):
        pass

    return {
        "source": source,
        "body_id": data.get("body_id"),
        "name": data.get("name"),
        "mass_kg": float(mass) if mass is not None else None,
        "acc_applied": acc_applied,
        "acc_scale": scale if acc_applied else None,
        "acc_bias_sensor": bias if acc_applied else None,
        "acc_note": acc_cal.get("limitation"),
        "rotations": rotations,
        "positions": positions,
        "cm": cm,
        "box_scale_m": box_scale,
    }


def _apply_passport(
    flight,
    profile: dict[str, Any] | None,
):
    """Применить калибровку acc из паспорта; вернуть Flight и повороты C_i."""
    if profile is None:
        return flight, None
    m = flight.n_sensors
    scale = profile["acc_scale"]
    bias = profile["acc_bias_sensor"]
    if scale is not None and bias is not None:
        if bias.shape[0] != m:
            raise ValueError("passport acc calibration sensor count differs from CSV")
        flight = apply_acc_calibration(flight, scale=scale, bias_sensor=bias)
    rotations = profile["rotations"]
    if rotations is not None and rotations.shape[0] != m:
        raise ValueError("passport sensor geometry count differs from CSV")
    return flight, rotations


def _profile_body(fitted, profile: dict[str, Any] | None):
    """Подставить известную геометрию паспорта, сохранив форму из CSV."""
    if (
        profile is None
        or profile["positions"] is None
        or profile["cm"] is None
        or profile["rotations"] is None
    ):
        return fitted, "fit_from_windows"
    body = Body(
        fitted.inertia,
        mass=profile["mass_kg"],
        cm=profile["cm"],
        sensors=SensorArray(profile["rotations"], profile["positions"]),
    )
    return body, "passport"


def _frame_indices(n: int) -> np.ndarray:
    if n <= MAX_REPLAY_FRAMES:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, MAX_REPLAY_FRAMES).round().astype(int))


def _quat_hemisphere(quat: np.ndarray) -> np.ndarray:
    for k in range(1, len(quat)):
        if float(np.dot(quat[k], quat[k - 1])) < 0.0:
            quat[k] = -quat[k]
    return quat


def _round_list(values: np.ndarray, digits: int) -> list:
    return [
        [round(float(x), digits) for x in row]
        for row in np.asarray(values, float)
    ]


def _replay_frames(calibrated_flight, motion, body, gyro_bias, traj, track) -> dict:
    """Кадры для Canvas: q/ω, положение ЦМ, ориентация и стороны бокса."""
    t_abs = calibrated_flight.t[traj.diagnostics["release_index"]] + traj.t
    if (
        len(track.t) != len(traj.t)
        or len(traj.orientation) != len(traj.t)
        or len(motion.omega) < traj.diagnostics["end_index"] + 1
    ):
        raise ValueError("trajectory and inertia track are not aligned")
    # Обе выборки построены по одним границам окна; страхуемся от допусков.
    if not np.allclose(track.t - track.t[0], traj.t, atol=5e-4):
        order = np.searchsorted(track.t, t_abs)
        order = np.clip(order, 0, len(track.t) - 1)
        axes = track.axes[order]
        sides = track.box_sides[order]
        ratios = track.ratios[order]
        residuals = track.residual[order]
    else:
        axes = track.axes
        sides = track.box_sides
        ratios = track.ratios
        residuals = track.residual

    orientation = traj.orientation
    body_quat = Rotation.from_matrix(orientation).as_quat()[:, [3, 0, 1, 2]]
    body_quat = _quat_hemisphere(body_quat)

    box_matrices = np.einsum("nij,njk->nik", orientation, axes)
    flips = np.linalg.det(box_matrices) < 0.0
    box_matrices[flips, :, 2] *= -1.0
    box_quat = Rotation.from_matrix(box_matrices).as_quat()[:, [3, 0, 1, 2]]
    box_quat = _quat_hemisphere(box_quat)

    omega = motion.omega[
        traj.diagnostics["release_index"]:traj.diagnostics["end_index"] + 1
    ]
    keep = _frame_indices(len(traj.t))
    return {
        "t": [round(float(x), REPLAY_TIME_DECIMALS) for x in traj.t[keep]],
        "q": [
            [round(float(x), REPLAY_QUAT_DECIMALS) for x in row]
            for row in body_quat[keep]
        ],
        "omega": _round_list(omega[keep], REPLAY_OMEGA_DECIMALS),
        "position": _round_list(traj.position[keep], REPLAY_POSITION_DECIMALS),
        "box_q": [
            [round(float(x), REPLAY_QUAT_DECIMALS) for x in row]
            for row in box_quat[keep]
        ],
        "box_sides": _round_list(sides[keep], REPLAY_SIDE_DECIMALS),
        "ratios": _round_list(ratios[keep], REPLAY_RATIO_DECIMALS),
        "residual": [round(float(x), REPLAY_RATIO_DECIMALS)
                     for x in residuals[keep]],
    }


def _anchor_note(anchor_kind: str) -> str:
    if anchor_kind == "none":
        return (
            "траектория условна: до окна нет покоя/квазипокоя, "
            "начальная скорость принята нулевой на границе окна"
        )
    return ""


def build_replay_report(
    csv_path: str | Path,
    *,
    passport_path: str | Path | None = None,
    detect_config: DetectConfig | None = None,
    track_window_s: float = DEFAULT_WINDOW_S,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> tuple[dict, dict]:
    """Авторазбор CSV и подготовка отчёта + кадров 3D-реплея."""
    csv_path = Path(csv_path)
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    profile = _load_passport(passport_path)
    raw_flight = load_host_csv(str(csv_path))
    sensor_ids = raw_flight.sensor_ids or tuple(range(raw_flight.n_sensors))
    calibrated_flight, rotations = _apply_passport(raw_flight, profile)

    detected = detect_flights(
        calibrated_flight,
        detect_config or DetectConfig(),
        rotations=rotations,
    )
    fit = detected.fit
    body, geometry_source = _profile_body(fit.body, profile)
    motion = prepare_motion(calibrated_flight, body, detected.gyro_bias)

    t_min, t_max = float(raw_flight.t[0]), float(raw_flight.t[-1])
    dt = float(np.median(np.diff(raw_flight.t)))
    gyro_bias = detected.gyro_bias
    shape_moments = body.principal().moments
    shape_valid = bool(
        np.all(np.isfinite(shape_moments))
        and shape_moments[0] > 0.0
        and shape_moments[0] + shape_moments[1] > shape_moments[2]
    )
    windows: list[dict[str, Any]] = []
    replay_windows: list[dict[str, Any]] = []
    previous_end: float | None = None

    for index, detected_window in enumerate(detected.windows):
        label = f"Бросок {index + 1}"
        window_flight = calibrated_flight.between(
            detected_window.start_s, detected_window.end_s,
        )
        track = track_flight_inertia(
            window_flight,
            body,
            gyro_bias,
            window_s=track_window_s,
            prior_weight=prior_weight,
        )
        traj = trajectory_window(
            motion,
            start_s=detected_window.start_s,
            end_s=detected_window.end_s,
            rest_windows_s=detected.rest_windows_s,
            previous_window_end_s=previous_end,
        )
        frames = _replay_frames(
            calibrated_flight, motion, body, gyro_bias, traj, track,
        )
        notes = []
        if not detected_window.included:
            notes.append("вне общего фита: невязка формы выше порога")
        if not shape_valid:
            notes.append(
                "общая форма вне допустимой области "
                "(моменты/треугольное неравенство): бокс условный"
            )
        anchor_note = _anchor_note(traj.anchor_kind)
        if anchor_note:
            notes.append(anchor_note)
        median_sides = np.median(track.box_sides, axis=0)
        median_ratios = np.median(track.ratios, axis=0)
        windows.append({
            "index": index,
            "label": label,
            "start_s": float(detected_window.start_s),
            "end_s": float(detected_window.end_s),
            "duration_s": float(detected_window.duration_s),
            "samples": int(detected_window.samples),
            "mean_omega_rad_s": float(detected_window.mean_omega_rad_s),
            "max_omega_rad_s": float(detected_window.max_omega_rad_s),
            "shape_residual": float(detected_window.shape_residual),
            "included": bool(detected_window.included),
            "quality": detected_window.quality,
            "note": "; ".join(notes),
            "anchor_kind": traj.anchor_kind,
            "anchor_span_s": (
                [float(x) for x in traj.anchor_span_s]
                if traj.anchor_span_s is not None else None
            ),
            "release_velocity_m_s": [
                float(x) for x in traj.release_velocity
            ],
            "path_extent_m": float(
                np.linalg.norm(traj.position, axis=1).max()
            ),
            "box_sides_median": [float(x) for x in median_sides],
            "moment_ratios_median": [float(x) for x in median_ratios],
        })
        replay_windows.append(frames)
        previous_end = detected_window.end_s

    if profile is not None and profile["acc_applied"]:
        acc_calibration = {
            "applied": True,
            "source": profile["source"].name,
            "scale_s": [
                float(x) for x in np.asarray(profile["acc_scale"], float)
            ],
            "bias_sensor_m_s2": (
                np.asarray(profile["acc_bias_sensor"], float).tolist()
            ),
            "note": profile["acc_note"] or (
                "калибровка acc из паспорта тела"
            ),
        }
    else:
        acc_calibration = {
            "applied": False,
            "source": None,
            "scale_s": None,
            "bias_sensor_m_s2": None,
            "note": (
                "паспорт не передан (--passport) или в нём нет acc-калибровки: "
                "используется сырой acc"
            ),
        }

    limitations = [
        "Свободный полёт даёт только форму I/tr(I): пропорциональный бокс "
        "нормирован на единичный объём и не является абсолютными габаритами.",
        "Траектория — интеграл собственного ускорения от последнего покоя "
        "или квазипокоя с v=0; при anchor_kind='none' начальная скорость "
        "неизвестна и траектория условна.",
        "Ориентация привязана к гравитации в точке старта; yaw не привязан "
        "к внешним осям/магнитометру.",
        "Скользящая форма окна регуляризована к общему тензору; окна вне "
        "фита показаны, но не влияют на общий фит.",
        str(acc_calibration["note"]),
    ]
    if profile is not None and profile.get("name"):
        title = f"{profile['name']} · 3D-реплей бросков"
    else:
        title = f"3D-реплей бросков · {csv_path.name}"

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title,
        "source": {
            "csv": csv_path.name,
            "sha256": digest,
            "sensor_ids": [int(sid) for sid in sensor_ids],
            "sample_rate_hz": 1.0 / dt if dt > 0.0 else None,
            "duration_s": t_max - t_min,
            "t_start_s": t_min,
            "t_end_s": t_max,
            "samples": int(len(raw_flight.t)),
        },
        "processing": {
            "body_frame": "оси и начало первого активного датчика (S0 = B)",
            "rest_windows_s": [
                [float(a), float(b)] for a, b in detected.rest_windows_s
            ],
            "gyro_bias_rad_s": {
                str(sid): gyro_bias[row]
                for row, sid in enumerate(sensor_ids)
            },
            "gyro_bias_method": (
                "авто: медиана по найденным окнам покоя "
                f"({detected.diagnostics.get('gyro_bias_method', 'rest_median')})"
            ),
            "acc_calibration": acc_calibration,
            "geometry_source": geometry_source,
            "detection": detected.diagnostics,
            "inertia_tracking": {
                "window_s": float(track_window_s),
                "prior_weight": float(prior_weight),
            },
        },
        "fit": {
            "included_labels": [
                f"Бросок {index + 1}"
                for index, window in enumerate(detected.windows)
                if window.included
            ],
            "shape_valid": shape_valid,
            "body": body_report_payload(body, sensor_ids),
            "diagnostics": fit.diagnostics,
        },
        "windows": windows,
        "limitations": limitations,
    }
    report = jsonable(report)
    payload = jsonable({
        "report": report,
        "replay": {
            "mode": "auto",
            "max_frames": MAX_REPLAY_FRAMES,
            "box_scale_m": (
                profile["box_scale_m"] if profile is not None
                else DEFAULT_BOX_MEAN_M
            ),
            "windows": replay_windows,
        },
    })
    return report, payload


def _fmt_vec(values, digits: int = 3) -> str:
    return "(" + ", ".join(f"{float(x):.{digits}f}" for x in values) + ")"


def format_replay_report_markdown(report: dict) -> str:
    """Краткий отчёт рядом с `viewer.html`."""
    source = report["source"]
    processing = report["processing"]
    fit = report["fit"]
    body = fit["body"]
    diag = fit["diagnostics"]
    cal = processing["acc_calibration"]
    lines = [
        f"# {report['title']}",
        "",
        f"- источник: `{source['csv']}` (SHA-256 `{source['sha256'][:16]}…`)",
        f"- датчики: {', '.join(f'S{sid}' for sid in source['sensor_ids'])}; "
        f"длительность {source['duration_s']:.2f} с, "
        f"{source['sample_rate_hz']:.0f} Гц, {source['samples']} отсчётов",
        f"- калибровка acc: "
        + (
            f"применена из `{cal['source']}`; {cal['note']}"
            if cal["applied"] else str(cal["note"])
        ),
        f"- геометрия датчиков: {processing['geometry_source']}",
        f"- автопоиск: найдено окон {len(report['windows'])}, "
        f"в фите {len(fit['included_labels'])}; "
        f"detector={processing['detection'].get('detector')}",
        "",
        "## Окна",
        "",
        "| # | t, с | Длит., с | ⟨|ω|⟩, рад/с | Невязка | В фите | "
        "Опора | v₀, м/с | Бокс (медиана, V=1) | Примечание |",
        "|---:|---|---:|---:|---:|:---:|---|---:|---|---|",
    ]
    for w in report["windows"]:
        anchor = {
            "rest": "покой",
            "quasi": "квазипокой",
            "none": "нет",
        }.get(w["anchor_kind"], w["anchor_kind"])
        span = w["anchor_span_s"]
        if span is not None:
            anchor += f" {span[0]:.2f}–{span[1]:.2f}"
        lines.append(
            f"| {w['index'] + 1} | {w['start_s']:.2f}–{w['end_s']:.2f} | "
            f"{w['duration_s']:.3f} | {w['mean_omega_rad_s']:.2f} | "
            f"{100 * w['shape_residual']:.2f}% | "
            f"{'да' if w['included'] else 'нет'} | {anchor} | "
            f"{_fmt_vec(w['release_velocity_m_s'], 2)} | "
            f"{_fmt_vec(w['box_sides_median'], 2)} | "
            f"{w['note'] or '—'} |"
        )
    lines += [
        "",
        "## Общий фит формы (tr I = 1)",
        "",
        f"- главные моменты: {_fmt_vec(body['principal_moments_trace1'], 5)}",
        "- отношения к максимальному: "
        + _fmt_vec(body["principal_moments_ratio_to_max"], 4),
        f"- `shape_residual` = {100 * diag['shape_residual']:.2f}%, "
        f"`shape_condition` = {diag['shape_condition']:.2f}, "
        f"`shape_rank` = {diag['shape_rank']}, "
        f"`shape_valid` = {fit['shape_valid']}",
        f"- ЦМ в B: {_fmt_vec(body['cm_m'], 4)} м; "
        f"S1: {_fmt_vec(body['sensor_positions_m'][-1], 4)} м",
        "",
        "## 3D-просмотр",
        "",
        "Откройте `viewer.html`: окно выбирается на шкале или в списке; "
        "камера автоматически охватывает траекторию, бокс меняет пропорции "
        "по скользящей форме I(t), датчики и векторы вращаются вместе с телом.",
        "",
        "## Ограничения",
        "",
        *[f"- {item}" for item in report["limitations"]],
        "",
    ]
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_replay_report(
    csv_path: str | Path,
    out_dir: str | Path,
    *,
    passport_path: str | Path | None = None,
) -> tuple[dict, dict[str, Path]]:
    """Построить автореплей и сохранить `replay.json`, `report.md`, `viewer.html`."""
    report, payload = build_replay_report(
        csv_path, passport_path=passport_path,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "report": out / "replay.json",
        "markdown": out / "report.md",
        "viewer": out / "viewer.html",
    }
    _write_text(
        paths["report"],
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text(paths["markdown"], format_replay_report_markdown(report))
    _write_text(paths["viewer"], render_html(payload))
    return report, paths
