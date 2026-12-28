"""Автоматический 3D-реплей бросков из CSV: отчёт и данные плеера.

Оркестрация и формат отчёта — в host; физика (автопоиск окон, траектория,
скользящая форма и временная дорожка) — в `body`. Артефакты: `replay.json`
(включает данные воспроизведения) и `report.md`.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from body import (
    Body,
    DetectConfig,
    SensorArray,
    apply_acc_calibration,
    detect_flights,
    jsonable,
    load_host_csv,
    prepare_motion,
    replay_frames,
    replay_timeline,
    track_flight_inertia,
    trajectory_window,
)
from body.identification.tracking import (
    DEFAULT_PRIOR_WEIGHT,
    DEFAULT_WINDOW_S,
)

from .reporting import (
    MAX_REPLAY_FRAMES,
    body_report_payload,
    fmt_vec,
    passport_summary_payload,
    round_matrices,
    round_rows,
    round_values,
    source_payload,
    write_json_atomic,
    write_text_atomic,
)

SCHEMA = "vpv.replay.v1"
DEFAULT_BOX_MEAN_M = 0.12
REPLAY_TIME_DECIMALS = 5
REPLAY_POSITION_DECIMALS = 5
REPLAY_QUAT_DECIMALS = 6
REPLAY_OMEGA_DECIMALS = 4
REPLAY_SIDE_DECIMALS = 4
REPLAY_RATIO_DECIMALS = 4
REPLAY_INERTIA_DECIMALS = 6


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
        "raw": data,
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


def _serialize_frames(frames) -> dict:
    return {
        "t": round_values(frames.t, REPLAY_TIME_DECIMALS),
        "q": round_rows(frames.q, REPLAY_QUAT_DECIMALS),
        "omega": round_rows(frames.omega, REPLAY_OMEGA_DECIMALS),
        "position": round_rows(frames.position, REPLAY_POSITION_DECIMALS),
        "box_q": round_rows(frames.box_q, REPLAY_QUAT_DECIMALS),
        "box_sides": round_rows(frames.box_sides, REPLAY_SIDE_DECIMALS),
        "ratios": round_rows(frames.ratios, REPLAY_RATIO_DECIMALS),
        "inertia": round_matrices(frames.inertia, REPLAY_INERTIA_DECIMALS),
        "residual": round_values(frames.residual, REPLAY_RATIO_DECIMALS),
    }


def _serialize_timeline(timeline) -> dict:
    return {
        "t_start_s": float(timeline.t_start_s),
        "t_end_s": float(timeline.t_end_s),
        "fps": float(timeline.fps),
        "max_frames": int(timeline.max_frames),
        "t": round_values(timeline.t, REPLAY_TIME_DECIMALS),
        "q": round_rows(timeline.q, REPLAY_QUAT_DECIMALS),
        "omega": round_rows(timeline.omega, REPLAY_OMEGA_DECIMALS),
        "position": round_rows(timeline.position, REPLAY_POSITION_DECIMALS),
        "box_q": round_rows(timeline.box_q, REPLAY_QUAT_DECIMALS),
        "box_sides": round_rows(timeline.box_sides, REPLAY_SIDE_DECIMALS),
        "ratios": round_rows(timeline.ratios, REPLAY_RATIO_DECIMALS),
        "inertia": round_matrices(timeline.inertia, REPLAY_INERTIA_DECIMALS),
        "residual": round_values(timeline.residual, REPLAY_RATIO_DECIMALS),
        "window_index": [int(x) for x in timeline.window_index],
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
    """Авторазбор CSV и подготовка отчёта + данных 3D-реплея."""
    if not math.isfinite(track_window_s) or track_window_s <= 0.0:
        raise ValueError("track_window_s must be positive and finite")
    if not math.isfinite(prior_weight) or prior_weight < 0.0:
        raise ValueError("prior_weight must be finite and non-negative")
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
    gyro_bias = detected.gyro_bias
    shape_moments = body.principal().moments
    shape_valid = bool(
        np.all(np.isfinite(shape_moments))
        and shape_moments[0] > 0.0
        and shape_moments[0] + shape_moments[1] > shape_moments[2]
    )
    windows: list[dict[str, Any]] = []
    replay_windows: list[dict[str, Any]] = []
    window_frames = []
    window_velocities = []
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
        release_index = int(traj.diagnostics["release_index"])
        frames = replay_frames(
            track,
            traj,
            motion,
            start_time=float(calibrated_flight.t[release_index]),
            max_frames=MAX_REPLAY_FRAMES,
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
        replay_windows.append(_serialize_frames(frames))
        window_frames.append(frames)
        window_velocities.append((
            np.asarray(traj.velocity[0], float).copy(),
            np.asarray(traj.velocity[-1], float).copy(),
        ))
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
        "Свободный полёт даёт только форму I/tr(I). Скользящий эллипсоид "
        "инерции (индикатриса x^T I x=const) строится в плеере по полному "
        "I(t) (с внедиагональными компонентами): его оси — главные оси I(t), "
        "полуоси ∝ 1/√I_i; при наличии массы и absolute_inertia_kg_m2 в "
        "паспорте общий масштаб k_g², k_g=(det(I/m))^(1/6), даёт метры; без "
        "паспорта масштаб условный. Пропорциональный бокс по-прежнему "
        "строится по диагонали I_B(t), внедиагональные компоненты в него не "
        "входят, объём единичный.",
        "Траектория — интеграл собственного ускорения от последнего покоя "
        "или квазипокоя с v=0; при anchor_kind='none' начальная скорость "
        "неизвестна и траектория условна.",
        "Ориентация привязана к гравитации в точке старта; yaw не привязан "
        "к внешним осям/магнитометру.",
        "Скользящая форма окна регуляризована к общему тензору; окна вне "
        "фита показаны, но не влияют на общий фит.",
        "Вне найденных окон полёта анимация показывает приближённую позу "
        "тела и бокса (гироскоп + интегрирование акселерометра с привязкой "
        "к границам окон и удержанием в покое); траектории бросков в окнах "
        "от этого не меняются.",
        str(acc_calibration["note"]),
    ]
    if profile is not None and profile.get("name"):
        title = f"{profile['name']} · 3D-реплей бросков"
    else:
        title = f"3D-реплей бросков · {csv_path.name}"

    timeline = replay_timeline(
        motion,
        body,
        t_start=t_min,
        t_end=t_max,
        windows=[
            (window.start_s, window.end_s) for window in detected.windows
        ],
        frames=window_frames,
        velocities=window_velocities,
        rest_windows_s=detected.rest_windows_s,
        track_window_s=track_window_s,
        prior_weight=prior_weight,
    )
    replay = {
        "mode": "auto",
        "max_frames": MAX_REPLAY_FRAMES,
        "box_scale_m": (
            profile["box_scale_m"] if profile is not None
            else DEFAULT_BOX_MEAN_M
        ),
        "windows": replay_windows,
        "timeline": _serialize_timeline(timeline),
    }
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title,
        "source": source_payload(
            csv_path, raw_flight, sensor_ids, digest,
        ),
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
    report["replay"] = replay
    if profile is not None:
        report["passport"] = passport_summary_payload(
            profile["raw"], source=profile["source"],
        )
    payload = {"report": report, "replay": replay}
    return report, payload


def format_replay_report_markdown(report: dict) -> str:
    """Краткий человекочитаемый отчёт рядом с `replay.json`."""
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
        f"- окно скользящей формы I(t): "
        f"{processing['inertia_tracking']['window_s']:.3f} с "
        f"(регуляризация {processing['inertia_tracking']['prior_weight']:g})",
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
            f"{fmt_vec(w['release_velocity_m_s'], 2)} | "
            f"{fmt_vec(w['box_sides_median'], 2)} | "
            f"{w['note'] or '—'} |"
        )
    lines += [
        "",
        "## Общий фит формы (tr I = 1)",
        "",
        f"- главные моменты: {fmt_vec(body['principal_moments_trace1'], 5)}",
        "- отношения к максимальному: "
        + fmt_vec(body["principal_moments_ratio_to_max"], 4),
        f"- `shape_residual` = {100 * diag['shape_residual']:.2f}%, "
        f"`shape_condition` = {diag['shape_condition']:.2f}, "
        f"`shape_rank` = {diag['shape_rank']}, "
        f"`shape_valid` = {fit['shape_valid']}",
        f"- ЦМ в B: {fmt_vec(body['cm_m'], 4)} м; "
        f"S1: {fmt_vec(body['sensor_positions_m'][-1], 4)} м",
        "",
        "## 3D-просмотр",
        "",
        "Откройте `replay.json` Python-плеером: "
        "`PYTHONPATH=host:. python3 -m tensor_toss --view replay.json`. "
        "Плеер анимирует всю запись по шкале времени; найденные окна бросков "
        "выделены на шкале и в списке, внутри окон используются точные "
        "траектория и скользящая форма I(t), а вне окон тело и форма "
        "дорисовываются приближённо. По умолчанию вместо бокса показан "
        "скользящий эллипсоид инерции (индикатриса x^T I x=const): по полному "
        "тензору I/tr(I) в B на каждом кадре берутся главные оси I(t), "
        "полуоси ∝ 1/√I_i; общий масштаб k_g², k_g=(det(I/m))^(1/6), "
        "получает физические метры из массы и absolute_inertia_kg_m2 "
        "паспорта (без паспорта масштаб условный). Он вращается вместе с "
        "корпусами датчиков, а пропорциональный бокс включается "
        "переключателем. "
        "Камера автоматически охватывает все траектории; ЛКМ вращает её, "
        "ПКМ / Shift+ЛКМ / средняя кнопка двигает параллельно экрану, "
        "колесо меняет масштаб, `R` или двойной клик сбрасывает вид.",
    ]
    passport = report.get("passport")
    if isinstance(passport, dict):
        lines += [
            "",
            "## Паспорт тела",
            "",
            f"- `{passport.get('body_id', '—')}` · "
            f"{passport.get('name', '—')}; масса "
            + (
                f"{passport['mass_kg']:g} кг"
                if passport.get("mass_kg") is not None else "—"
            ),
            f"- абсолютный масштаб: "
            + (
                f"{passport['absolute_scale_factor_kg_m2']:.6e} кг·м²"
                if passport.get("absolute_scale_factor_kg_m2") is not None
                else "—"
            )
            + (
                f", погрешность {100 * passport['absolute_scale_rel_err']:.2f}%"
                if passport.get("absolute_scale_rel_err") is not None
                else ""
            ),
            "- абсолютные главные моменты, кг·м²: "
            + (
                fmt_vec(passport["absolute_principal_moments_kg_m2"], 6)
                if passport.get("absolute_principal_moments_kg_m2") is not None
                else "—"
            ),
            "- эквивалентный бокс, м: "
            + (
                ", ".join(
                    f"{k}={float(v):.4f}"
                    for k, v in passport["equivalent_box_m"].items()
                )
                if isinstance(passport.get("equivalent_box_m"), dict) else "—"
            ),
            "- эквивалентный эллипсоид (полуоси), м: "
            + (
                ", ".join(
                    f"{k}={float(v):.4f}"
                    for k, v in passport[
                        "equivalent_ellipsoid_semi_axes_m"
                    ].items()
                )
                if isinstance(
                    passport.get("equivalent_ellipsoid_semi_axes_m"), dict
                ) else "—"
            ),
        ]
        if isinstance(passport.get("absolute_inertia_kg_m2"), list):
            lines += ["- абсолютный тензор I_C, кг·м²:"] + [
                "  " + "  ".join(f"{float(x):+.6e}" for x in row)
                for row in passport["absolute_inertia_kg_m2"]
            ]
    lines += [
        "",
        "## Ограничения",
        "",
        *[f"- {item}" for item in report["limitations"]],
        "",
    ]
    return "\n".join(lines)


def write_replay_report(
    csv_path: str | Path,
    out_dir: str | Path,
    *,
    passport_path: str | Path | None = None,
    track_window_s: float = DEFAULT_WINDOW_S,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
) -> tuple[dict, dict[str, Path]]:
    """Построить автореплей и сохранить `replay.json`, `report.md`."""
    report, _ = build_replay_report(
        csv_path,
        passport_path=passport_path,
        track_window_s=track_window_s,
        prior_weight=prior_weight,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "report": out / "replay.json",
        "markdown": out / "report.md",
    }
    write_json_atomic(paths["report"], report)
    write_text_atomic(paths["markdown"], format_replay_report_markdown(report))
    return report, paths
