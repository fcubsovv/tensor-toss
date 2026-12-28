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
    integrate_motion,
    jsonable,
    load_host_csv,
    prepare_motion,
    track_flight_inertia,
    track_flight_inertia_smooth,
    track_inertia_shape,
    trajectory_window,
)
from body.core.constants import STANDARD_GRAVITY
from body.identification.tracking import (
    DEFAULT_PRIOR_WEIGHT,
    DEFAULT_WINDOW_S,
)
from body.identification.tracking_smooth import DEFAULT_DEVIATION_WEIGHT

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
REPLAY_INERTIA_DECIMALS = 6
# Фоновая дорожка всей записи: ~40 Гц достаточно для плавной анимации
# промежутков между точными окнами и не раздувает самодостаточный HTML.
TIMELINE_FPS = 40.0
MAX_TIMELINE_FRAMES = 1200
TIMELINE_TRACK_RATE_HZ = 100.0
INERTIA_METHODS = ("sliding", "smooth")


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
    box_scale_applied = False
    try:
        dims = [float(box[k]) for k in ("a", "b", "c")]
        if all(math.isfinite(x) and x > 0.0 for x in dims):
            box_scale = float(np.cbrt(np.prod(dims)))
            box_scale_applied = True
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
        "box_scale_applied": box_scale_applied,
    }


def _load_source_flight(path: Path):
    """Загрузить Flight из CSV или напрямую декодировать .bin (как live)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return load_host_csv(str(path)), "csv"
    if suffix == ".bin":
        from ..device.offline import iter_recording
        from .controller import CaptureBuffer

        capture = CaptureBuffer()
        for event in iter_recording(path):
            if event[0] != "batch":
                continue
            _, sid, samples = event
            for t_us, sample in samples:
                capture.add(sid, t_us, sample.acc, sample.gyro)
        return capture.flight(), "bin"
    raise ValueError(
        f"unsupported replay source {path.name!r}: expected .csv or .bin"
    )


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
    track_inertia = track.inertia
    if track_inertia is None:
        track_inertia = np.tile(np.eye(3) / 3.0, (len(track.t), 1, 1))
        track_valid = np.zeros(len(track.t), dtype=bool)
    else:
        track_valid = track.valid
    if not np.allclose(track.t - track.t[0], traj.t, atol=5e-4):
        order = np.searchsorted(track.t, t_abs)
        order = np.clip(order, 0, len(track.t) - 1)
        axes = track.axes[order]
        sides = track.box_sides[order]
        ratios = track.ratios[order]
        residuals = track.residual[order]
        inertias = track_inertia[order]
        inertia_valid = track_valid[order]
    else:
        axes = track.axes
        sides = track.box_sides
        ratios = track.ratios
        residuals = track.residual
        inertias = track_inertia
        inertia_valid = track_valid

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
        "inertia": [
            [
                [round(float(x), REPLAY_INERTIA_DECIMALS) for x in row]
                for row in matrix
            ]
            for matrix in inertias[keep]
        ],
        "inertia_valid": [bool(x) for x in inertia_valid[keep]],
        "residual": [round(float(x), REPLAY_RATIO_DECIMALS)
                     for x in residuals[keep]],
    }


def _quat_from_matrix(matrix: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(matrix).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], float)


def _matrix_from_quat(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _slerp_quaternion(a, b, u: float) -> np.ndarray:
    qa = np.asarray(a, float)
    qb = np.asarray(b, float)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        q = qa + u * (qb - qa)
        return q / max(float(np.linalg.norm(q)), 1e-30)
    theta = math.acos(dot)
    s = math.sin(theta)
    wa = math.sin((1.0 - u) * theta) / s
    wb = math.sin(u * theta) / s
    return wa * qa + wb * qb


def _proper_rotation(matrix: np.ndarray) -> np.ndarray:
    """Ортогональная матрица с det=+1; при отражении меняет знак 3-й оси."""
    m = np.asarray(matrix, float).copy()
    if np.linalg.det(m) < 0.0:
        m[:, 2] *= -1.0
    return m


def _nearest_indices(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, float)
    values = np.asarray(values, float)
    if len(grid) == 1:
        return np.zeros(len(values), dtype=int)
    pos = np.searchsorted(grid, values)
    lo = np.clip(pos - 1, 0, len(grid) - 1)
    hi = np.clip(pos, 0, len(grid) - 1)
    choose_lo = np.abs(values - grid[lo]) <= np.abs(values - grid[hi])
    return np.where(choose_lo, lo, hi).astype(int)


def _interp_window_frame(frames: dict, t_rel: float) -> dict:
    """Интерполировать сохранённые точные кадры окна в момент t_rel."""
    ts = frames["t"]
    if t_rel <= ts[0] or len(ts) == 1:
        return {key: frames[key][0] for key in (
            "q", "omega", "position", "box_q",
            "box_sides", "ratios", "residual",
        )}
    if t_rel >= ts[-1]:
        return {key: frames[key][-1] for key in (
            "q", "omega", "position", "box_q",
            "box_sides", "ratios", "residual",
        )}
    hi = int(np.searchsorted(ts, t_rel, "left"))
    if hi <= 0:
        hi = 1
    if hi >= len(ts):
        hi = len(ts) - 1
    lo = hi - 1
    u = float((t_rel - ts[lo]) / max(ts[hi] - ts[lo], 1e-12))
    return {
        "q": _slerp_quaternion(frames["q"][lo], frames["q"][hi], u),
        "omega": (np.asarray(frames["omega"][lo], float) * (1.0 - u)
                  + np.asarray(frames["omega"][hi], float) * u),
        "position": (np.asarray(frames["position"][lo], float) * (1.0 - u)
                     + np.asarray(frames["position"][hi], float) * u),
        "box_q": _slerp_quaternion(
            frames["box_q"][lo], frames["box_q"][hi], u,
        ),
        "box_sides": (np.asarray(frames["box_sides"][lo], float) * (1.0 - u)
                      + np.asarray(frames["box_sides"][hi], float) * u),
        "ratios": (np.asarray(frames["ratios"][lo], float) * (1.0 - u)
                   + np.asarray(frames["ratios"][hi], float) * u),
        "residual": float(frames["residual"][lo]) * (1.0 - u)
                    + float(frames["residual"][hi]) * u,
    }


def _timeline_times(
    t_min: float,
    t_max: float,
    windows: list[dict[str, Any]],
) -> np.ndarray:
    boundaries = {float(t_min), float(t_max)}
    for w in windows:
        boundaries.add(float(w["start_s"]))
        boundaries.add(float(w["end_s"]))
    boundaries_arr = np.asarray(sorted(boundaries), float)
    duration = float(t_max - t_min)
    if duration <= 0.0:
        return boundaries_arr
    base_count = max(2, int(math.ceil(duration * TIMELINE_FPS)) + 1)
    capacity = max(2, MAX_TIMELINE_FRAMES - len(boundaries_arr))
    base_count = min(base_count, capacity)
    grid = np.linspace(t_min, t_max, base_count)
    return np.unique(np.r_[grid, boundaries_arr])


def _background_inertia_track(motion, body,
                              track_window_s: float,
                              prior_weight: float) -> dict:
    """Грубая скользящая форма по всей записи (~100 Гц) для промежутков."""
    t = np.asarray(motion.t, float)
    n = len(t)
    duration = float(t[-1] - t[0]) if n > 1 else 0.0
    target = max(16, int(round(duration * TIMELINE_TRACK_RATE_HZ)) + 1)
    if n > target:
        keep = np.unique(
            np.linspace(0, n - 1, target).round().astype(int),
        )
    else:
        keep = np.arange(n)
    track = track_inertia_shape(
        t[keep],
        motion.omega[keep],
        body.inertia,
        window_s=track_window_s,
        prior_weight=prior_weight,
    )
    return {
        "t": t[keep],
        "axes": track.axes,
        "box_sides": track.box_sides,
        "ratios": track.ratios,
        "residual": track.residual,
    }


def _build_timeline(
    motion,
    body,
    report: dict,
    replay_windows: list[dict],
    *,
    window_velocities: list[dict[str, list[float]]] | None = None,
    track_window_s: float,
    prior_weight: float,
) -> dict:
    """Полная дорожка записи: точные окна + приближённые промежутки.

    Внутри найденных окон используются те же кадры/траектории, что и в
    `replay.windows`; вне окон ориентация берётся из гироскопа с привязкой
    к границам окон, положение — интегрирование акселерометра с граничными
    условиями и удержанием на участках покоя. Траектории бросков в окнах от
    этого не меняются.
    """
    t_min = float(report["source"]["t_start_s"])
    t_max = float(report["source"]["t_end_s"])
    windows = report["windows"]
    frames = replay_windows
    velocities = window_velocities or [{} for _ in windows]
    rest_spans = [
        (float(a), float(b))
        for a, b in report["processing"].get("rest_windows_s", [])
    ]
    times = _timeline_times(t_min, t_max, windows)
    bg = _background_inertia_track(
        motion, body, track_window_s, prior_weight,
    )
    motion_t = np.asarray(motion.t, float)
    bg_t = np.asarray(bg["t"], float)
    idx_m_all = _nearest_indices(motion_t, times)
    idx_b_all = _nearest_indices(bg_t, times)

    def _motion_index(t: float) -> int:
        return int(_nearest_indices(motion_t, np.array([t]))[0])

    def _bg_index(t: float) -> int:
        return int(_nearest_indices(bg_t, np.array([t]))[0])

    def _base_box_matrix(orientation: np.ndarray, idx_b: int) -> np.ndarray:
        return _proper_rotation(orientation @ bg["axes"][idx_b])

    gap_cache: dict[tuple[int | None, int | None], dict] = {}

    def _gap_context(
        prev_idx: int | None,
        next_idx: int | None,
    ) -> dict:
        key = (prev_idx, next_idx)
        if key in gap_cache:
            return gap_cache[key]
        a = (float(windows[prev_idx]["end_s"])
             if prev_idx is not None else t_min)
        b = (float(windows[next_idx]["start_s"])
             if next_idx is not None else t_max)

        def _boundary(wi: int, at_end: bool):
            fr = frames[wi]
            k = -1 if at_end else 0
            t_b = float(windows[wi]["end_s" if at_end else "start_s"])
            im = _motion_index(t_b)
            ib = _bg_index(t_b)
            base_o = np.asarray(motion.orientation[im], float)
            exact_o = _matrix_from_quat(fr["q"][k])
            g_o = exact_o @ base_o.T
            base_box = _base_box_matrix(base_o, ib)
            exact_box = _matrix_from_quat(fr["box_q"][k])
            g_box = exact_box @ base_box.T
            pos = np.asarray(fr["position"][k], float)
            return g_o, g_box, pos

        start = _boundary(prev_idx, True) if prev_idx is not None else None
        end = _boundary(next_idx, False) if next_idx is not None else None
        if start is not None and end is not None:
            g_o0, g_b0, pos_a = start
            g_o1, g_b1, pos_b = end
            rv_o = Rotation.from_matrix(g_o1 @ g_o0.T).as_rotvec()
            rv_b = Rotation.from_matrix(g_b1 @ g_b0.T).as_rotvec()
        elif start is not None:
            g_o0, g_b0, pos_a = start
            pos_b = pos_a
            rv_o = None
            rv_b = None
        elif end is not None:
            g_o0, g_b0, pos_b = end
            pos_a = pos_b
            rv_o = None
            rv_b = None
        else:
            g_o0 = np.eye(3)
            g_b0 = np.eye(3)
            rv_o = None
            rv_b = None
            pos_a = np.zeros(3)
            pos_b = np.zeros(3)
        ctx = {
            "a": a, "b": b,
            "pos_a": pos_a, "pos_b": pos_b,
            "g_o0": g_o0, "g_b0": g_b0,
            "rv_o": rv_o, "rv_b": rv_b,
        }
        gap_cache[key] = ctx
        return ctx

    def _correction(g0: np.ndarray, rotvec, s: float) -> np.ndarray:
        if rotvec is None or s <= 0.0:
            return g0
        if s >= 1.0:
            return Rotation.from_rotvec(rotvec).as_matrix() @ g0
        return Rotation.from_rotvec(s * rotvec).as_matrix() @ g0

    def _window_at(t: float) -> int:
        for wi in range(len(windows)):
            if (float(windows[wi]["start_s"]) - 1e-9 <= t
                    <= float(windows[wi]["end_s"]) + 1e-9):
                return wi
        return -1

    def _gap_neighbors(t: float) -> tuple[int | None, int | None]:
        prev_idx = None
        next_idx = None
        for wi in range(len(windows)):
            end_s = float(windows[wi]["end_s"])
            start_s = float(windows[wi]["start_s"])
            if end_s < t - 1e-9:
                if prev_idx is None or end_s > float(
                    windows[prev_idx]["end_s"]
                ):
                    prev_idx = wi
            if start_s > t + 1e-9:
                if next_idx is None or start_s < float(
                    windows[next_idx]["start_s"]
                ):
                    next_idx = wi
        return prev_idx, next_idx

    def _gap_orientation_matrices(
        ctx: dict,
        t_values: np.ndarray,
        idx_values: np.ndarray,
    ) -> np.ndarray:
        base = np.asarray(motion.orientation[idx_values], float)
        t_arr = np.atleast_1d(np.asarray(t_values, float))
        span = ctx["b"] - ctx["a"]
        if span <= 0.0:
            s_arr = np.zeros(len(t_arr))
        else:
            s_arr = np.clip((t_arr - ctx["a"]) / span, 0.0, 1.0)
        if ctx["rv_o"] is None:
            return np.einsum("ij,njk->nik", ctx["g_o0"], base)
        rots = Rotation.from_rotvec(
            s_arr[:, None] * np.asarray(ctx["rv_o"], float)[None, :],
        ).as_matrix()
        correction = np.einsum(
            "nij,jk->nik", rots, np.asarray(ctx["g_o0"], float),
        )
        return np.einsum("nij,njk->nik", correction, base)

    def _gap_world_acc(
        ctx: dict,
        t_values: np.ndarray,
        idx_values: np.ndarray,
    ) -> np.ndarray:
        orientation = _gap_orientation_matrices(ctx, t_values, idx_values)
        a_ext = np.asarray(motion.a_ext[idx_values], float)
        world_acc = np.einsum("nij,nj->ni", orientation, a_ext)
        world_acc[:, 2] -= STANDARD_GRAVITY
        return world_acc

    gap_traj_cache: dict[tuple[int | None, int | None], dict] = {}

    def _gap_trajectory(
        prev_idx: int | None,
        next_idx: int | None,
    ) -> dict:
        key = (prev_idx, next_idx)
        if key in gap_traj_cache:
            return gap_traj_cache[key]
        ctx = _gap_context(prev_idx, next_idx)
        a, b = ctx["a"], ctx["b"]
        i0 = int(np.searchsorted(motion_t, a - 1e-9, "left"))
        i1 = int(np.searchsorted(motion_t, b + 1e-9, "right")) - 1
        if i1 <= i0:
            p0 = np.asarray(ctx.get("pos_a", np.zeros(3)), float)
            p1 = np.asarray(ctx.get("pos_b", p0), float)
            data = {
                "t": np.array([a, b], float),
                "position": np.vstack([p0, p1]),
            }
            gap_traj_cache[key] = data
            return data
        idx = np.arange(i0, i1 + 1)
        tt = motion_t[idx].copy()
        position = np.zeros((len(tt), 3))

        if prev_idx is not None and next_idx is not None:
            acc = _gap_world_acc(ctx, tt, idx)
            position, _ = integrate_motion(
                tt,
                acc,
                start_position=np.asarray(ctx["pos_a"], float),
                start_velocity=np.asarray(
                    velocities[prev_idx]["end"], float,
                ),
                end_position=np.asarray(ctx["pos_b"], float),
                end_velocity=np.asarray(
                    velocities[next_idx]["start"], float,
                ),
            )
        elif next_idx is not None:
            # До первого броска: интегрируем назад от старта окна, а
            # последний найденный покой перед броском считаем неподвижным.
            inside = [
                span for span in rest_spans
                if span[0] >= a - 1e-5 and span[1] <= b + 1e-5
            ]
            active_start = inside[-1][1] if inside else a
            active_start = min(max(active_start, a), b)
            active = tt >= active_start - 1e-9
            if active.any():
                tt_act = tt[active]
                if len(tt_act) < 2:
                    pos_act = np.tile(
                        np.asarray(ctx["pos_b"], float), (len(tt_act), 1),
                    )
                else:
                    acc = _gap_world_acc(ctx, tt_act, idx[active])
                    t_rev = tt_act[-1] - tt_act[::-1]
                    acc_rev = acc[::-1]
                    pos_rev, _ = integrate_motion(
                        t_rev,
                        acc_rev,
                        start_position=np.asarray(ctx["pos_b"], float),
                        start_velocity=-np.asarray(
                            velocities[next_idx]["start"], float,
                        ),
                        end_velocity=np.zeros(3),
                    )
                    pos_act = pos_rev[::-1]
                position[active] = pos_act
                if (~active).any():
                    position[~active] = pos_act[0]
            else:
                position[:] = np.asarray(ctx["pos_b"], float)
        elif prev_idx is not None:
            # После последнего броска: интегрируем вперёд до первого
            # найденного покоя и дальше удерживаем положение.
            inside = [
                span for span in rest_spans
                if span[0] >= a - 1e-5 and span[1] <= b + 1e-5
            ]
            rest_start = inside[0][0] if inside else b
            rest_start = min(max(rest_start, a), b)
            active = tt <= rest_start + 1e-9
            if active.any():
                tt_act = tt[active]
                if len(tt_act) < 2:
                    pos_act = np.tile(
                        np.asarray(ctx["pos_a"], float), (len(tt_act), 1),
                    )
                else:
                    acc = _gap_world_acc(ctx, tt_act, idx[active])
                    pos_act, _ = integrate_motion(
                        tt_act,
                        acc,
                        start_position=np.asarray(ctx["pos_a"], float),
                        start_velocity=np.asarray(
                            velocities[prev_idx]["end"], float,
                        ),
                        end_velocity=np.zeros(3),
                    )
                position[active] = pos_act
                if (~active).any():
                    position[~active] = pos_act[-1]
            else:
                position[:] = np.asarray(ctx["pos_a"], float)
        data = {"t": tt, "position": position}
        gap_traj_cache[key] = data
        return data

    def _gap_position_at(
        prev_idx: int | None,
        next_idx: int | None,
        t: float,
    ) -> np.ndarray:
        data = _gap_trajectory(prev_idx, next_idx)
        tt = data["t"]
        pos = data["position"]
        if len(tt) == 1 or t <= tt[0]:
            return np.asarray(pos[0], float).copy()
        if t >= tt[-1]:
            return np.asarray(pos[-1], float).copy()
        return np.array(
            [float(np.interp(t, tt, pos[:, j])) for j in range(3)],
            float,
        )

    out = {
        "q": [], "omega": [], "position": [], "box_q": [],
        "box_sides": [], "ratios": [], "residual": [],
        "window_index": [],
    }
    for k, t in enumerate(times):
        wi = _window_at(float(t))
        if wi >= 0:
            fr = _interp_window_frame(
                frames[wi], float(t) - float(windows[wi]["start_s"]),
            )
            out["q"].append(np.asarray(fr["q"], float))
            out["omega"].append(np.asarray(fr["omega"], float))
            out["position"].append(np.asarray(fr["position"], float))
            out["box_q"].append(np.asarray(fr["box_q"], float))
            out["box_sides"].append(np.asarray(fr["box_sides"], float))
            out["ratios"].append(np.asarray(fr["ratios"], float))
            out["residual"].append(float(fr["residual"]))
            out["window_index"].append(int(wi))
            continue

        prev_idx, next_idx = _gap_neighbors(float(t))
        ctx = _gap_context(prev_idx, next_idx)
        span = ctx["b"] - ctx["a"]
        s = 0.0 if span <= 0.0 else float(
            np.clip((float(t) - ctx["a"]) / span, 0.0, 1.0)
        )
        base_o = np.asarray(motion.orientation[idx_m_all[k]], float)
        g_o = _correction(ctx["g_o0"], ctx["rv_o"], s)
        rotation = g_o @ base_o
        out["q"].append(_quat_from_matrix(rotation))
        out["omega"].append(np.asarray(motion.omega[idx_m_all[k]], float))

        pos = _gap_position_at(prev_idx, next_idx, float(t))
        out["position"].append(pos)

        base_box = _base_box_matrix(
            base_o, int(idx_b_all[k]),
        )
        g_b = _correction(ctx["g_b0"], ctx["rv_b"], s)
        out["box_q"].append(_quat_from_matrix(g_b @ base_box))
        out["box_sides"].append(
            np.asarray(bg["box_sides"][idx_b_all[k]], float),
        )
        out["ratios"].append(
            np.asarray(bg["ratios"][idx_b_all[k]], float),
        )
        out["residual"].append(float(bg["residual"][idx_b_all[k]]))
        out["window_index"].append(-1)

    q_arr = _quat_hemisphere(np.asarray(out["q"], float))
    box_q_arr = _quat_hemisphere(np.asarray(out["box_q"], float))
    return {
        "t_start_s": t_min,
        "t_end_s": t_max,
        "fps": float(TIMELINE_FPS),
        "max_frames": int(MAX_TIMELINE_FRAMES),
        "t": [round(float(x), REPLAY_TIME_DECIMALS) for x in times],
        "q": [
            [round(float(x), REPLAY_QUAT_DECIMALS) for x in row]
            for row in q_arr
        ],
        "omega": _round_list(np.asarray(out["omega"]), REPLAY_OMEGA_DECIMALS),
        "position": _round_list(
            np.asarray(out["position"]), REPLAY_POSITION_DECIMALS,
        ),
        "box_q": [
            [round(float(x), REPLAY_QUAT_DECIMALS) for x in row]
            for row in box_q_arr
        ],
        "box_sides": _round_list(
            np.asarray(out["box_sides"]), REPLAY_SIDE_DECIMALS,
        ),
        "ratios": _round_list(
            np.asarray(out["ratios"]), REPLAY_RATIO_DECIMALS,
        ),
        "residual": [
            round(float(x), REPLAY_RATIO_DECIMALS)
            for x in out["residual"]
        ],
        "window_index": [int(x) for x in out["window_index"]],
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
    inertia_method: str = "sliding",
    smooth_knot_s: float = 0.10,
    smooth_prior_weight: float = DEFAULT_DEVIATION_WEIGHT,
) -> tuple[dict, dict]:
    """Авторазбор CSV/.bin и подготовка отчёта + кадров 3D-реплея."""
    if inertia_method not in INERTIA_METHODS:
        raise ValueError("inertia_method must be 'sliding' or 'smooth'")
    if not math.isfinite(track_window_s) or track_window_s <= 0.0:
        raise ValueError("track_window_s must be positive and finite")
    if not math.isfinite(prior_weight) or prior_weight < 0.0:
        raise ValueError("prior_weight must be finite and non-negative")
    if not math.isfinite(smooth_knot_s) or smooth_knot_s <= 0.0:
        raise ValueError("smooth_knot_s must be positive and finite")
    if not math.isfinite(smooth_prior_weight) or smooth_prior_weight < 0.0:
        raise ValueError(
            "smooth_prior_weight must be finite and non-negative",
        )
    source_path = Path(csv_path)
    raw_flight, source_kind = _load_source_flight(source_path)
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    profile = _load_passport(passport_path)
    box_scale_source = (
        "passport"
        if profile is not None and profile["box_scale_applied"]
        else "default"
    )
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
    window_velocities: list[dict[str, list[float]]] = []
    previous_end: float | None = None

    for index, detected_window in enumerate(detected.windows):
        label = f"Бросок {index + 1}"
        window_flight = calibrated_flight.between(
            detected_window.start_s, detected_window.end_s,
        )
        if inertia_method == "smooth":
            track = track_flight_inertia_smooth(
                window_flight,
                body,
                gyro_bias,
                knot_spacing_s=smooth_knot_s,
                deviation_weight=smooth_prior_weight,
            )
        else:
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
        window_entry = {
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
        }
        if inertia_method == "smooth":
            window_entry["shape_change"] = dict(track.diagnostics)
        windows.append(window_entry)
        replay_windows.append(frames)
        window_velocities.append({
            "start": [float(x) for x in traj.velocity[0]],
            "end": [float(x) for x in traj.velocity[-1]],
        })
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

    if inertia_method == "smooth":
        inertia_limitation = (
            "Форма I(t) в окне оценена совместно по всему окну кубическим "
            "B-сплайном отклонений от опорного тензора (метод smooth) при "
            "постоянном мировом моменте L0 и приоре амплитуды отклонения "
            f"{smooth_prior_weight:g}; это стабилизатор, а не жёсткая "
            "постоянная форма; вне окон фон остаётся скользящим."
        )
    else:
        inertia_limitation = (
            "Скользящая форма окна регуляризована к общему тензору; окна "
            "вне фита показаны, но не влияют на общий фит."
        )
    limitations = [
        "Свободный полёт даёт только форму I/tr(I): пропорциональный бокс "
        "ориентирован по фиксированным осям B (S0), строится по диагонали "
        "I_xx, I_yy, I_zz в B (внедиагональные компоненты не отображаются), "
        "нормирован на единичный объём и не является абсолютными габаритами.",
        "Траектория — интеграл собственного ускорения от последнего покоя "
        "или квазипокоя с v=0; при anchor_kind='none' начальная скорость "
        "неизвестна и траектория условна.",
        "Ориентация привязана к гравитации в точке старта; yaw не привязан "
        "к внешним осям/магнитометру.",
        inertia_limitation,
        "Вне найденных окон полёта анимация показывает приближённую позу "
        "тела и бокса (гироскоп + интегрирование акселерометра с привязкой "
        "к границам окон и удержанием в покое); траектории бросков в окнах "
        "от этого не меняются.",
        str(acc_calibration["note"]),
    ]
    if profile is not None and profile.get("name"):
        title = f"{profile['name']} · 3D-реплей бросков"
    else:
        title = f"3D-реплей бросков · {source_path.name}"

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "title": title,
        "source": {
            "csv": source_path.name,
            "name": source_path.name,
            "kind": source_kind,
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
            "box_scale_source": box_scale_source,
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
                "method": inertia_method,
                "window_s": float(track_window_s),
                "prior_weight": float(prior_weight),
                **(
                    {
                        "knot_spacing_s": float(smooth_knot_s),
                        "deviation_weight": float(smooth_prior_weight),
                    }
                    if inertia_method == "smooth" else {}
                ),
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
    timeline = _build_timeline(
        motion,
        body,
        report,
        replay_windows,
        window_velocities=window_velocities,
        track_window_s=track_window_s,
        prior_weight=prior_weight,
    )
    payload = jsonable({
        "report": report,
        "replay": {
            "mode": "auto",
            "inertia_method": inertia_method,
            **(
                {
                    "smooth_knot_s": float(smooth_knot_s),
                    "smooth_prior_weight": float(smooth_prior_weight),
                }
                if inertia_method == "smooth" else {}
            ),
            "max_frames": MAX_REPLAY_FRAMES,
            "box_scale_m": (
                profile["box_scale_m"] if profile is not None
                else DEFAULT_BOX_MEAN_M
            ),
            "box_scale_source": box_scale_source,
            "windows": replay_windows,
            "timeline": timeline,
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
    tracking = processing["inertia_tracking"]
    method = tracking.get("method", "sliding")
    if method == "smooth":
        tracking_line = (
            f"- форма I(t): метод smooth, шаг узлов сплайна "
            f"{tracking.get('knot_spacing_s', 0.10):.3f} с, приор отклонения "
            f"от опоры "
            f"{tracking.get('deviation_weight', DEFAULT_DEVIATION_WEIGHT):g}"
        )
    else:
        tracking_line = (
            f"- окно скользящей формы I(t): {tracking['window_s']:.3f} с "
            f"(регуляризация {tracking['prior_weight']:g}; метод sliding)"
        )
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
        tracking_line,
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
        "Откройте `viewer.html`: анимация проигрывает всю запись по шкале "
        "времени; найденные окна бросков выделены на шкале и в списке, внутри "
        "окон используются точные траектория и скользящая форма I(t), а вне "
        "окон тело и бокс дорисовываются приближённо. Бокс ориентирован по "
        "фиксированным осям B (датчика S0) и вращается вместе с корпусами "
        "датчиков. Камера автоматически охватывает все траектории, датчики и "
        "векторы вращаются вместе с телом.",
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
    track_window_s: float = DEFAULT_WINDOW_S,
    prior_weight: float = DEFAULT_PRIOR_WEIGHT,
    inertia_method: str = "sliding",
    smooth_knot_s: float = 0.10,
    smooth_prior_weight: float = DEFAULT_DEVIATION_WEIGHT,
) -> tuple[dict, dict[str, Path]]:
    """Построить автореплей и сохранить `replay.json`, `report.md`, `viewer.html`."""
    if inertia_method not in INERTIA_METHODS:
        raise ValueError("inertia_method must be 'sliding' or 'smooth'")
    if not math.isfinite(track_window_s) or track_window_s <= 0.0:
        raise ValueError("track_window_s must be positive and finite")
    if not math.isfinite(prior_weight) or prior_weight < 0.0:
        raise ValueError("prior_weight must be finite and non-negative")
    if not math.isfinite(smooth_knot_s) or smooth_knot_s <= 0.0:
        raise ValueError("smooth_knot_s must be positive and finite")
    if not math.isfinite(smooth_prior_weight) or smooth_prior_weight < 0.0:
        raise ValueError(
            "smooth_prior_weight must be finite and non-negative",
        )
    report, payload = build_replay_report(
        csv_path,
        passport_path=passport_path,
        track_window_s=track_window_s,
        prior_weight=prior_weight,
        inertia_method=inertia_method,
        smooth_knot_s=smooth_knot_s,
        smooth_prior_weight=smooth_prior_weight,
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
