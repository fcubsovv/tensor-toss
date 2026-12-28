"""Интерактивный Python-плеер офлайн-отчётов на общем `Canvas3D`."""
from __future__ import annotations

import json
import math
import time
import tkinter as tk
from pathlib import Path
from typing import NamedTuple

import numpy as np

from body import analytic_throw, metric_inertia_ellipsoid_semiaxes

from ..model.math3d import Quat, Vec3
from .passport_view import passport_summary_lines
from .viewer3d import (
    CUBE_FACES,
    SENSOR_VERTS,
    Canvas3D,
)

_BG = "#0b1117"
_PANEL = "#10171e"
_PANEL2 = "#141e27"
_FG = "#dbe4ec"
_MUTED = "#8ea2b4"
_DIM = "#607486"
_TEAL = "#2a9d8f"
_GOOD = "#62c98a"
_BAD = "#e66b5b"

_SENSOR_COLORS = (
    (42, 157, 143), (238, 138, 78), (143, 108, 214), (214, 190, 92),
)
_AXIS_COLORS = ("#ff6b6b", "#75df91", "#66a9ff")
_PRINCIPAL_COLORS = ("#ff7373", "#ffd166", "#66d98a")
_WORLD_COLORS = ("#c97878", "#71bd8e", "#7197d8")
_SUBSCRIPTS = ("₁", "₂", "₃")
_LIGHT = Vec3(0.45, 0.25, 0.86).normalized()
_UNIT_CUBE = (
    Vec3(-1.0, -1.0, -1.0), Vec3(1.0, -1.0, -1.0),
    Vec3(1.0, 1.0, -1.0), Vec3(-1.0, 1.0, -1.0),
    Vec3(-1.0, -1.0, 1.0), Vec3(1.0, -1.0, 1.0),
    Vec3(1.0, 1.0, 1.0), Vec3(-1.0, 1.0, 1.0),
)
_ZERO = Vec3(0.0, 0.0, 0.0)
_SCENE_RADIUS = 0.162
_FLOOR_Z = -0.145
_GRID_EXTENT = 0.142
_PRINCIPAL_LEN = 0.115
_ELLIPSOID_RADIUS = 0.082
_OMEGA_SCALE = 0.007
_MOMENTUM_LEN = 0.100
_DEFAULT_BOX_SCALE_M = 0.12
_FRAME_INTERVAL_S = 1.0 / 60.0
_ANALYTIC_COLOR = "#c7a6ff"
_ANALYTIC_ALPHA = 0.5


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _hex(rgb) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(c))) for c in rgb)


def _fade(color: str, alpha: float, background: str = _BG) -> str:
    """Смешать цвет с фоном — имитация полупрозрачности на Canvas Tk."""
    a = _clamp(float(alpha), 0.0, 1.0)
    fg = _rgb(color)
    bg = _rgb(background)
    return _hex(tuple(bg[i] + a * (fg[i] - bg[i]) for i in range(3)))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _vec3(values) -> Vec3:
    return Vec3(float(values[0]), float(values[1]), float(values[2]))


def _quat(values) -> Quat:
    return Quat(float(values[0]), float(values[1]),
                float(values[2]), float(values[3]))


def _lerp(a: Vec3, b: Vec3, u: float) -> Vec3:
    return Vec3(
        a.x + u * (b.x - a.x),
        a.y + u * (b.y - a.y),
        a.z + u * (b.z - a.z),
    )


def _fmt(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _pct(value) -> str:
    return "—" if value is None else f"{100.0 * float(value):.2f}%"


def _fmt_vec(values, digits: int = 4) -> str:
    return "(" + ", ".join(_fmt(x, digits) for x in values) + ")"


def ellipsoid_semi_axes(
    moments,
    mass: float | None = None,
    *,
    radius: float = _ELLIPSOID_RADIUS,
) -> np.ndarray:
    """Полуоси эллипсоида инерции (индикатрисы x^T I x = const).

    Полуоси пропорциональны I_i^{-1/2}. При заданной массе и абсолютных I_i
    (кг·м²) общий масштаб выбирается по k_g^2, k_g=(det(I/m))^{1/6}, и
    полуоси получаются в метрах (совпадает с объёмом эллипсоида радиусов
    инерции). Без массы масштаб условный: 1/sqrt(I_i) нормируется на
    максимум `radius`.
    """
    values = np.asarray(moments, float)
    if (
        values.shape != (3,)
        or not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
    ):
        raise ValueError("principal moments must be positive and finite")
    if mass is not None:
        return metric_inertia_ellipsoid_semiaxes(values, mass)
    semi = 1.0 / np.sqrt(values)
    return semi / max(float(np.max(semi)), 1e-30) * float(radius)


def trajectory_window_indices(
    windows: list[dict],
    t: float,
) -> list[tuple[int, str]]:
    """Окна траекторий для отрисовки: предыдущее, текущее и следующее.

    Возвращает пары ``(индекс, роль)``, где роль — ``"prev"``,
    ``"current"`` или ``"next"``. Вне окна текущего нет, показываются
    ближайшие предыдущее и следующее.
    """
    active = -1
    for i, w in enumerate(windows):
        if (float(w["start_s"]) - 1e-9 <= float(t)
                <= float(w["end_s"]) + 1e-9):
            active = i
            break
    if active >= 0:
        result: list[tuple[int, str]] = []
        if active > 0:
            result.append((active - 1, "prev"))
        result.append((active, "current"))
        if active + 1 < len(windows):
            result.append((active + 1, "next"))
        return result
    prev = next_ = None
    for i, w in enumerate(windows):
        if float(w["end_s"]) <= float(t) + 1e-9:
            if prev is None or (float(w["end_s"])
                                > float(windows[prev]["end_s"])):
                prev = i
        if float(w["start_s"]) >= float(t) - 1e-9:
            if next_ is None or (float(w["start_s"])
                                 < float(windows[next_]["start_s"])):
                next_ = i
    result = []
    if prev is not None:
        result.append((prev, "prev"))
    if next_ is not None:
        result.append((next_, "next"))
    return result


def analytic_offset(
    velocity,
    positions,
    box_scale_m: float = _DEFAULT_BOX_SCALE_M,
) -> np.ndarray:
    """Небольшое боковое смещение старта аналитики относительно опыта.

    Направление горизонтально и перпендикулярно начальной горизонтальной
    скорости броска, поэтому парабола-призрак не накладывается на
    экспериментальную траекторию. Величина растёт с размахом броска.
    """
    v = np.asarray(velocity, float).reshape(3)
    pos = np.asarray(positions, float)
    extent = 0.0
    if pos.ndim == 2 and pos.shape[1] == 3 and len(pos):
        extent = float(np.max(np.linalg.norm(pos - pos[0], axis=1)))
    horizontal = float(math.hypot(v[0], v[1]))
    if horizontal > 1e-6:
        lateral = np.array([-v[1] / horizontal, v[0] / horizontal, 0.0])
    else:
        lateral = np.array([0.0, 1.0, 0.0])
    if lateral[0] > 1e-12 or (
        abs(lateral[0]) <= 1e-12 and lateral[1] > 0.0
    ):
        lateral = -lateral
    low = max(0.15, 1.2 * float(box_scale_m))
    high = max(0.45, low)
    length = min(high, max(low, 0.30 * extent))
    return lateral * length


class Frame(NamedTuple):
    q: Quat
    omega: Vec3
    position: Vec3
    box_sides: Vec3
    ratios: Vec3
    residual: float


class _Track:
    """Числовые массивы кадров с линейной/сферической интерполяцией."""

    def __init__(self, data: dict):
        self.t = np.asarray(data["t"], dtype=float)
        n = self.t.size
        if n < 1 or np.any(np.diff(self.t) <= 0.0):
            raise ValueError("playback track needs increasing time samples")
        self.q = np.asarray(data["q"], dtype=float).reshape(n, 4)
        self.omega = np.asarray(data["omega"], dtype=float).reshape(n, 3)
        pos = data.get("position")
        self.position = (
            np.asarray(pos, dtype=float).reshape(n, 3)
            if pos is not None else np.zeros((n, 3))
        )
        sides = data.get("box_sides")
        self.box_sides = (
            np.asarray(sides, dtype=float).reshape(n, 3)
            if sides is not None else np.ones((n, 3))
        )
        ratios = data.get("ratios")
        self.ratios = (
            np.asarray(ratios, dtype=float).reshape(n, 3)
            if ratios is not None else np.ones((n, 3))
        )
        residual = data.get("residual")
        self.residual = (
            np.asarray(residual, dtype=float).reshape(n)
            if residual is not None else np.zeros(n)
        )
        raw_inertia = data.get("inertia")
        if raw_inertia is None:
            self.inertia: np.ndarray | None = None
        else:
            arrays = np.asarray(raw_inertia, dtype=float)
            if arrays.shape != (n, 3, 3):
                raise ValueError("playback track inertia has invalid shape")
            if not np.all(np.isfinite(arrays)):
                raise ValueError("playback track inertia must be finite")
            self.inertia = 0.5 * (arrays + np.swapaxes(arrays, 1, 2))

    def shape_at(self, t: float) -> np.ndarray | None:
        """Интерполированный тензор формы I/tr(I) в B или None."""
        if self.inertia is None:
            return None
        if len(self.t) == 1 or t <= self.t[0]:
            return self.inertia[0].copy()
        if t >= self.t[-1]:
            return self.inertia[-1].copy()
        hi = int(np.searchsorted(self.t, t, "left"))
        lo = hi - 1
        dt = float(self.t[hi] - self.t[lo])
        u = _clamp(float(t - self.t[lo]) / max(dt, 1e-12), 0.0, 1.0)
        matrix = self.inertia[lo] * (1.0 - u) + self.inertia[hi] * u
        return 0.5 * (matrix + matrix.T)

    def _frame(self, k: int) -> Frame:
        return Frame(
            _quat(self.q[k]), _vec3(self.omega[k]), _vec3(self.position[k]),
            _vec3(self.box_sides[k]), _vec3(self.ratios[k]),
            float(self.residual[k]),
        )

    def at(self, t: float) -> Frame:
        if len(self.t) == 1 or t <= self.t[0]:
            return self._frame(0)
        if t >= self.t[-1]:
            return self._frame(len(self.t) - 1)
        hi = int(np.searchsorted(self.t, t, "left"))
        lo = hi - 1
        dt = float(self.t[hi] - self.t[lo])
        u = _clamp(float(t - self.t[lo]) / max(dt, 1e-12), 0.0, 1.0)
        return Frame(
            _quat(self.q[lo]).slerp(_quat(self.q[hi]), u),
            _lerp(_vec3(self.omega[lo]), _vec3(self.omega[hi]), u),
            _lerp(_vec3(self.position[lo]), _vec3(self.position[hi]), u),
            _lerp(_vec3(self.box_sides[lo]), _vec3(self.box_sides[hi]), u),
            _lerp(_vec3(self.ratios[lo]), _vec3(self.ratios[hi]), u),
            float(self.residual[lo] + u * (self.residual[hi] - self.residual[lo])),
        )


class BodyModel:
    """Геометрия тела из отчёта: тензор, ЦМ, корпуса и оси датчиков в B."""

    def __init__(self, body: dict):
        self.raw = body
        self.inertia = np.asarray(body["inertia_trace1"], dtype=float)
        self.moments = np.asarray(body["principal_moments_trace1"], dtype=float)
        self.principal_axes = np.asarray(body["principal_axes_in_B"], dtype=float)
        self.cm = np.asarray(body["cm_m"], dtype=float)
        positions = np.asarray(body["sensor_positions_m"], dtype=float)
        rotations = np.asarray(body["sensor_rotations_C"], dtype=float)
        self.sensor_ids = tuple(
            int(x) for x in body.get("sensor_ids", range(len(positions)))
        )
        self.mounts = tuple(body.get("relative_mounts", ()))
        self._sensor_boxes = []
        for i, rotation in enumerate(rotations):
            to_body = rotation.T
            offset = positions[i] - self.cm
            verts = tuple(
                Vec3(*(to_body @ np.array(v) + offset)) for v in SENSOR_VERTS
            )
            normals = tuple(
                Vec3(*(to_body @ np.array(norm))) for _, norm, _ in CUBE_FACES
            )
            axes = tuple(Vec3(*(rotation[j, :])) for j in range(3))
            self._sensor_boxes.append(
                (verts, normals, axes, Vec3(*offset))
            )


class PlaybackData:
    """Разбор сохранённого отчёта (passport.json / replay.json) для плеера."""

    def __init__(self, report: dict):
        if not isinstance(report, dict):
            raise ValueError("report must be a JSON object")
        schema = report.get("schema")
        if schema not in ("vpv.window_analysis.v1", "vpv.replay.v1"):
            raise ValueError(f"unsupported report schema: {schema}")
        replay = report.get("replay")
        if not isinstance(replay, dict):
            raise ValueError("report has no replay data")
        self.report = report
        self.source = report["source"]
        self.windows = list(report["windows"])
        self.body = BodyModel(report["fit"]["body"])
        self.diagnostics = report["fit"].get("diagnostics", {})
        self.t_start = float(self.source["t_start_s"])
        self.t_end = float(self.source["t_end_s"])
        self.auto = replay.get("mode") == "auto" or "timeline" in replay
        self.box_scale_m = float(replay.get("box_scale_m", _DEFAULT_BOX_SCALE_M))
        self.mass_kg: float | None = None
        self.absolute_inertia_trace: float | None = None
        self.ellipsoid_metric = False
        self.ellipsoid_scale_source = "условный"
        self.ellipsoid_fallback_radius = max(0.04, 0.68 * self.box_scale_m)
        self._init_ellipsoid_scale(report)
        self.timeline: _Track | None = None
        self.timeline_window_index: np.ndarray | None = None
        self.window_paths: list[tuple[np.ndarray, np.ndarray]] = []
        self.frames: list[_Track] = []
        self.analytic_tracks: list[_Track | None] = [
            None for _ in range(len(self.windows))
        ]
        self.analytic_offsets: list[np.ndarray] = [
            np.zeros(3, float) for _ in range(len(self.windows))
        ]
        self.analytic_inertia: np.ndarray | None = None
        self.analytic_principal_axes: np.ndarray | None = None
        self.analytic_principal_moments: np.ndarray | None = None
        self.analytic_inertia_source: str | None = None
        self.has_analytic = False
        if self.auto:
            timeline = replay.get("timeline")
            if not isinstance(timeline, dict):
                raise ValueError("auto report needs replay.timeline")
            self.timeline = _Track(timeline)
            self.timeline_window_index = np.asarray(
                timeline["window_index"], dtype=int,
            )
            if self.timeline_window_index.size != self.timeline.t.size:
                raise ValueError("timeline window_index length mismatch")
            for wi in range(len(self.windows)):
                mask = self.timeline_window_index == wi
                self.window_paths.append((
                    self.timeline.t[mask], self.timeline.position[mask],
                ))
            self._build_analytic(report)
        else:
            raw_frames = replay.get("windows")
            if not isinstance(raw_frames, list) or len(raw_frames) != len(self.windows):
                raise ValueError("replay.windows must match report.windows")
            self.frames = [_Track(item) for item in raw_frames]

    def _init_ellipsoid_scale(self, report: dict) -> None:
        """Физический масштаб метрического эллипсоида из паспорта."""
        passport = report.get("passport")
        if not isinstance(passport, dict):
            return
        try:
            mass = float(passport.get("mass_kg"))
        except (TypeError, ValueError):
            mass = float("nan")
        if math.isfinite(mass) and mass > 0.0:
            self.mass_kg = mass
        trace = None
        raw = passport.get("absolute_inertia_kg_m2")
        if raw is not None:
            try:
                matrix = np.asarray(raw, float)
                if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)):
                    symmetric = 0.5 * (matrix + matrix.T)
                    if np.all(np.linalg.eigvalsh(symmetric) > 0.0):
                        trace = float(np.trace(symmetric))
            except (TypeError, ValueError):
                trace = None
        if trace is None:
            try:
                value = float(passport.get("absolute_scale_factor_kg_m2"))
                if math.isfinite(value) and value > 0.0:
                    trace = value
            except (TypeError, ValueError):
                trace = None
        if trace is not None and math.isfinite(trace) and trace > 0.0:
            self.absolute_inertia_trace = trace
        if self.mass_kg is not None and self.absolute_inertia_trace is not None:
            self.ellipsoid_metric = True
            self.ellipsoid_scale_source = "паспорт"

    def _ellipsoid_from_shape(
        self,
        shape: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """(полуоси, главные оси в B) по тензору формы I/tr(I)."""
        matrix = np.asarray(shape, float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            return None
        matrix = 0.5 * (matrix + matrix.T)
        trace = float(np.trace(matrix))
        if not math.isfinite(trace) or trace <= 0.0:
            return None
        values, axes = np.linalg.eigh(matrix / trace)
        if not np.all(np.isfinite(values)) or values[0] <= 0.0:
            return None
        for j in range(3):
            k = int(np.argmax(np.abs(axes[:, j])))
            if axes[k, j] < 0.0:
                axes[:, j] *= -1.0
        if self.ellipsoid_metric:
            abs_values = values * self.absolute_inertia_trace
            try:
                semi = metric_inertia_ellipsoid_semiaxes(
                    abs_values, self.mass_kg,
                )
            except ValueError:
                return None
        else:
            relative = 1.0 / np.sqrt(values)
            semi = (
                relative / max(float(np.max(relative)), 1e-30)
                * self.ellipsoid_fallback_radius
            )
        return semi, axes

    def _diagonal_shape(self, ratios) -> np.ndarray:
        values = np.maximum(np.asarray(ratios, float).reshape(3), 1e-12)
        total = float(values.sum())
        if not math.isfinite(total) or total <= 0.0:
            return np.eye(3) / 3.0
        return np.diag(values / total)

    def ellipsoid_at(
        self,
        t_abs: float,
        window_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Метрический эллипсоид инерции: (полуоси, главные оси B)."""
        if self.auto:
            assert self.timeline is not None
            shape = self.timeline.shape_at(t_abs)
            state = self._ellipsoid_from_shape(shape) if shape is not None else None
            if state is not None:
                return state
            frame = self.timeline.at(t_abs)
            return self._ellipsoid_from_shape(self._diagonal_shape(
                [frame.ratios.x, frame.ratios.y, frame.ratios.z],
            ))
        wi = 0 if window_index is None else int(window_index)
        if 0 <= wi < len(self.frames):
            track = self.frames[wi]
            start = float(self.windows[wi]["start_s"])
            shape = track.shape_at(t_abs - start)
            if shape is not None:
                state = self._ellipsoid_from_shape(shape)
                if state is not None:
                    return state
        return self._ellipsoid_from_shape(self.body.inertia)

    def analytic_ellipsoid(self) -> tuple[np.ndarray, np.ndarray] | None:
        if (
            self.analytic_principal_moments is None
            or self.analytic_principal_axes is None
        ):
            return None
        moments = np.asarray(self.analytic_principal_moments, float)
        axes = np.asarray(self.analytic_principal_axes, float)
        if (
            self.analytic_inertia_source == "паспорт"
            and self.mass_kg is not None
        ):
            try:
                return (
                    metric_inertia_ellipsoid_semiaxes(moments, self.mass_kg),
                    axes,
                )
            except ValueError:
                return None
        trace = float(np.sum(moments))
        if not math.isfinite(trace) or trace <= 0.0 or np.any(moments <= 0.0):
            return None
        relative = 1.0 / np.sqrt(moments / trace)
        semi = (
            relative / max(float(np.max(relative)), 1e-30)
            * self.ellipsoid_fallback_radius
        )
        return semi, axes

    def _analytic_inertia(
        self,
        report: dict,
    ) -> tuple[np.ndarray, str] | None:
        """Тензор I для аналитики: паспорт (кг·м²) или форма фита."""
        passport = report.get("passport")
        if isinstance(passport, dict):
            raw = passport.get("absolute_inertia_kg_m2")
            try:
                matrix = np.asarray(raw, float)
                if matrix.shape == (3, 3) and np.all(np.isfinite(matrix)):
                    matrix = 0.5 * (matrix + matrix.T)
                    if np.all(np.linalg.eigvalsh(matrix) > 0.0):
                        return matrix, "паспорт"
            except (TypeError, ValueError):
                pass
        matrix = np.asarray(self.body.inertia, float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            return None
        matrix = 0.5 * (matrix + matrix.T)
        if not np.all(np.linalg.eigvalsh(matrix) > 0.0):
            return None
        if isinstance(passport, dict):
            return matrix, "форма из фита (в паспорте нет absolute_inertia_kg_m2)"
        return matrix, "форма из фита (без паспорта)"

    def _build_analytic(self, report: dict) -> None:
        inertia = self._analytic_inertia(report)
        if inertia is None or self.timeline is None:
            return
        matrix, source = inertia
        self.analytic_inertia = matrix
        self.analytic_inertia_source = source
        moments, axes = np.linalg.eigh(matrix)
        self.analytic_principal_moments = moments
        self.analytic_principal_axes = axes
        for wi, window in enumerate(self.windows):
            raw_v = window.get("release_velocity_m_s")
            if raw_v is None:
                self.analytic_tracks[wi] = None
                continue
            try:
                v0 = np.asarray(raw_v, float).reshape(3)
            except (TypeError, ValueError):
                self.analytic_tracks[wi] = None
                continue
            if not np.all(np.isfinite(v0)):
                self.analytic_tracks[wi] = None
                continue
            duration = self.window_duration(wi)
            start = float(window["start_s"])
            path = (
                self.window_paths[wi][1]
                if wi < len(self.window_paths) else None
            )
            if (
                wi < len(self.window_paths)
                and len(self.window_paths[wi][0])
            ):
                start = float(self.window_paths[wi][0][0])
            start_frame = self.timeline.at(start)
            offset = analytic_offset(v0, path, self.box_scale_m)
            try:
                prediction = analytic_throw(
                    duration,
                    q0=np.asarray(start_frame.q, float),
                    omega0=np.asarray(start_frame.omega, float),
                    velocity0=v0,
                    inertia=matrix,
                    position0=(
                        np.asarray(start_frame.position, float) + offset
                    ),
                )
            except ValueError:
                self.analytic_tracks[wi] = None
                continue
            self.analytic_offsets[wi] = offset
            self.analytic_tracks[wi] = _Track({
                "t": prediction.t,
                "q": prediction.q,
                "omega": prediction.omega,
                "position": prediction.position,
            })
        self.has_analytic = any(
            track is not None for track in self.analytic_tracks
        )

    def analytic_frame_at(self, t_abs: float) -> Frame | None:
        """Кадр аналитической модели в момент t (уже со смещением старта)."""
        if not self.auto:
            return None
        wi = self.window_at(t_abs)
        if wi < 0 or wi >= len(self.analytic_tracks):
            return None
        track = self.analytic_tracks[wi]
        if track is None:
            return None
        start = float(self.windows[wi]["start_s"])
        end = float(self.windows[wi]["end_s"])
        if t_abs < start - 1e-9 or t_abs > end + 1e-9:
            return None
        rel = _clamp(float(t_abs) - start, 0.0, float(track.t[-1]))
        return track.at(rel)

    def window_at(self, t_abs: float) -> int:
        for wi, window in enumerate(self.windows):
            if float(window["start_s"]) - 1e-9 <= t_abs <= float(window["end_s"]) + 1e-9:
                return wi
        return -1

    def window_duration(self, wi: int) -> float:
        window = self.windows[wi]
        duration = window.get("duration_s")
        if duration is not None and float(duration) > 0.0:
            return float(duration)
        if self.frames:
            return float(self.frames[wi].t[-1] - self.frames[wi].t[0])
        return max(float(window["end_s"]) - float(window["start_s"]), 1e-6)

    def frame_at(self, t_abs: float, window_index: int | None = None) -> Frame:
        if self.auto:
            assert self.timeline is not None
            return self.timeline.at(t_abs)
        wi = 0 if window_index is None else int(window_index)
        base = float(self.windows[wi]["start_s"])
        return self.frames[wi].at(t_abs - base)


def _fmt_matrix(matrix, digits: int = 4) -> str:
    rows = []
    for row in np.asarray(matrix, float):
        rows.append(
            "[ " + "  ".join(
                (f"{x:+.{digits}f}" if x >= 0 else f"{x:.{digits}f}")
                for x in row
            ) + " ]"
        )
    return "\n".join(rows)


def _anchor_label(kind: str) -> str:
    return {"rest": "покой", "quasi": "квазипокой"}.get(kind, "нет опоры")


class PlaybackViewer(tk.Frame):
    """Tkinter-плеер: 3D-сцена, шкала времени, окна, сводка и управление."""

    def __init__(self, master, report: dict):
        super().__init__(master, bg=_BG)
        self.data = PlaybackData(report)
        self.report = report
        self.auto = self.data.auto
        self.wi = max(
            0,
            next((i for i, w in enumerate(self.data.windows) if w.get("included")),
                 0),
        )
        self.t = self._range()[0]
        self.playing = True
        self.speed = 0.5
        self.loop = True
        self._syncing = False
        self._last_tick: float | None = None
        self._context_key: object = object()
        self._after_id: str | None = None
        self._timeline_key: tuple[int, int] | None = None
        self._timeline_playhead: int | None = None
        self._timeline_window_items: list[int] = []
        self._timeline_base_styles: list[tuple[str, str, int]] = []
        self._timeline_active = -2
        self.follow = False
        self.view = self._compute_view()
        self.show = {
            "path": True, "box": True, "sensors": True, "vectors": True,
            "world": True, "labels": True, "ellipsoid": True,
            "principal": True, "sensor_axes": True, "analytic": False,
        }
        if self.auto:
            # В автореплее по умолчанию показываем скользящий эллипсоид I(t),
            # а пропорциональный бокс остаётся доступным переключателем.
            self.show["box"] = False
        self._build_ui()
        self._bind_keys()
        self.bind("<Destroy>", self._on_destroy)
        self._after_id = self.after(0, self._tick)

    # ---- UI ---------------------------------------------------------------
    def _build_ui(self) -> None:
        report = self.report
        source = report["source"]
        body = self.data.body
        included = len(report["fit"].get("included_labels", []))
        chips = [
            f"источник {source['csv']}",
            "датчики " + " + ".join(f"S{sid}" for sid in body.sensor_ids),
            f"{_fmt(source['duration_s'], 2)} с · {_fmt(source.get('sample_rate_hz') or 0, 0)} Гц",
            f"в фите {included} / {len(self.data.windows)} окон",
        ]
        if self.auto:
            cal = report.get("processing", {}).get("acc_calibration", {})
            chips.append("acc " + ("паспорт" if cal.get("applied") else "сырой"))
            tracking = report.get("processing", {}).get("inertia_tracking", {})
            if tracking.get("window_s") is not None:
                chips.append(f"окно I(t) {_fmt(tracking['window_s'], 2)} с")
        top = tk.Frame(self, bg=_BG, padx=10, pady=6)
        top.pack(side=tk.TOP, fill=tk.X)
        tk.Label(top, text=report["title"], bg=_BG, fg=_FG,
                 font=("Helvetica", 12, "bold")).pack(side=tk.LEFT)
        tk.Label(top, text="   " + "   ·   ".join(chips), bg=_BG, fg=_MUTED,
                 font=("Helvetica", 9)).pack(side=tk.LEFT, fill=tk.X)

        main = tk.Frame(self, bg=_PANEL)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        stage = tk.Frame(main, bg=_PANEL)
        stage.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = Canvas3D(
            stage, azimuth=2.2, elevation=0.42, zoom=1.12, background="#0b1117",
        )
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.set_redraw(self._draw_scene)
        self.canvas.bind("<Configure>", lambda _e: self._draw_scene(), add="+")
        self.canvas.configure(takefocus=1)

        self.timeline = tk.Canvas(
            stage, height=52, bg="#0a1016", highlightthickness=0,
            bd=0, cursor="hand2",
        )
        self.timeline.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(6, 0))
        self.timeline.bind("<Button-1>", self._on_timeline_click)
        self.timeline.bind("<Configure>", lambda _e: self._draw_timeline(), add="+")

        controls = tk.Frame(stage, bg=_PANEL, padx=10, pady=6)
        controls.pack(side=tk.TOP, fill=tk.X)
        button_kw = dict(
            bg="#2a3a48", fg="#ffffff", activebackground="#3a5062",
            activeforeground="#ffffff", relief=tk.FLAT, padx=8, pady=4,
        )
        tk.Button(controls, text="◀", command=lambda: self._step_window(-1),
                  **button_kw).pack(side=tk.LEFT)
        self.play_button = tk.Button(controls, text="⏸ Пауза",
                                     command=self._toggle_play, **button_kw)
        self.play_button.pack(side=tk.LEFT, padx=4)
        tk.Button(controls, text="▶", command=lambda: self._step_window(1),
                  **button_kw).pack(side=tk.LEFT)

        self.scrub_var = tk.DoubleVar(value=0.0)
        self.scrub = tk.Scale(
            controls, from_=0.0, to=1.0, resolution=0.001, orient=tk.HORIZONTAL,
            variable=self.scrub_var, showvalue=False, command=self._on_scrub,
            bg=_BG, fg=_FG, troughcolor="#0a1016", highlightthickness=0,
            bd=0, sliderrelief=tk.FLAT, activebackground=_TEAL, length=280,
        )
        self.scrub.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        self.time_var = tk.StringVar()
        tk.Label(controls, textvariable=self.time_var, bg=_PANEL, fg=_FG,
                 font=("TkFixedFont", 9), width=18).pack(side=tk.LEFT)

        speed_var = tk.StringVar(value="0.5×")
        speeds = ("0.1×", "0.25×", "0.5×", "1×", "2×")
        menu = tk.OptionMenu(controls, speed_var, *speeds,
                             command=self._on_speed)
        menu.configure(bg="#1a2834", fg=_FG, activebackground="#243747",
                       activeforeground=_FG, highlightthickness=0, bd=0,
                       relief=tk.FLAT, padx=6)
        menu["menu"].configure(bg="#1a2834", fg=_FG,
                               activebackground=_TEAL, activeforeground="#fff")
        menu.pack(side=tk.LEFT, padx=(0, 4))

        self.loop_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            controls, text="цикл", variable=self.loop_var,
            command=self._on_loop, bg=_PANEL, fg=_MUTED,
            selectcolor=_BG, activebackground=_PANEL, activeforeground=_FG,
        ).pack(side=tk.LEFT, padx=4)
        if self.auto:
            self.follow_var = tk.BooleanVar(value=False)
            tk.Checkbutton(
                controls, text="за телом", variable=self.follow_var,
                command=self._on_follow, bg=_PANEL, fg=_MUTED,
                selectcolor=_BG, activebackground=_PANEL,
                activeforeground=_FG,
            ).pack(side=tk.LEFT, padx=4)
        else:
            self.follow_var = None
        tk.Button(controls, text="Сброс вида",
                  command=self.canvas.reset_view, **button_kw).pack(side=tk.LEFT)

        toggles = tk.Frame(stage, bg=_BG, padx=10, pady=2)
        toggles.pack(side=tk.TOP, fill=tk.X)
        if self.auto:
            items = [("path", "Траектория")]
            if self.data.has_analytic:
                items.append(("analytic", "Аналитика"))
            items += [
                ("ellipsoid", "Эллипсоид I(t)"),
                ("box", "Бокс I(t)"), ("sensors", "Датчики"),
                ("vectors", "Векторы ω/L"), ("world", "Сетка и оси"),
                ("labels", "Подписи"),
            ]
        else:
            items = [
                ("ellipsoid", "Эллипсоид"), ("principal", "Главные оси"),
                ("sensors", "Датчики"), ("sensor_axes", "Оси датчиков"),
                ("vectors", "Векторы ω/L"), ("world", "Сетка и оси"),
                ("labels", "Подписи"),
            ]
        toggle_rows = [
            tk.Frame(toggles, bg=_BG) for _ in range(2)
        ]
        for row in toggle_rows:
            row.pack(side=tk.TOP, anchor="w")
        self.toggle_vars: dict[str, tk.BooleanVar] = {}
        for index, (key, label) in enumerate(items):
            var = tk.BooleanVar(value=bool(self.show.get(key, True)))
            self.toggle_vars[key] = var
            row = toggle_rows[0 if index < 4 else 1]
            tk.Checkbutton(
                row, text=label, variable=var,
                command=lambda k=key, v=var: self._on_toggle(k, v),
                bg=_BG, fg=_MUTED, selectcolor=_BG,
                activebackground=_BG, activeforeground=_FG,
                font=("Helvetica", 9),
            ).pack(side=tk.LEFT, padx=(0, 10))

        side = tk.Frame(main, bg=_PANEL, width=440, padx=10, pady=8)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        side.pack_propagate(False)
        tk.Label(side, text="Окна бросков", bg=_PANEL, fg=_MUTED,
                 font=("Helvetica", 9, "bold"), anchor="w").pack(fill=tk.X)
        self.window_list = tk.Listbox(
            side, height=min(7, max(3, len(self.data.windows))),
            bg="#0b1218", fg=_FG, selectbackground="#1f6f67",
            selectforeground="#ffffff", highlightthickness=0, bd=0,
            activestyle="none", exportselection=False,
        )
        self.window_list.pack(fill=tk.X, pady=(3, 8))
        for i, w in enumerate(self.data.windows):
            mark = "✓" if w.get("included") else "×"
            self.window_list.insert(
                tk.END, f"{mark} {w['label']}  ·  {_pct(w.get('shape_residual'))}",
            )
            self.window_list.itemconfig(
                i, foreground=_GOOD if w.get("included") else _BAD,
            )
        self.window_list.bind("<<ListboxSelect>>", self._on_list_select)

        self.selected_text = tk.Text(
            side, height=9, wrap=tk.WORD, bg=_PANEL2, fg=_FG,
            relief=tk.FLAT, padx=8, pady=6, font=("Helvetica", 9),
        )
        self.selected_text.pack(fill=tk.X, pady=(0, 8))
        self.selected_text.configure(state=tk.DISABLED)

        summary_head = tk.Frame(side, bg=_PANEL)
        summary_head.pack(fill=tk.X)
        tk.Label(summary_head, text="Восстановленная модель · tr I = 1",
                 bg=_PANEL, fg=_MUTED, font=("Helvetica", 9, "bold"),
                 anchor="w").pack(side=tk.LEFT)
        self.hud_var = tk.StringVar()
        tk.Label(summary_head, textvariable=self.hud_var, bg=_PANEL,
                 fg=_MUTED, font=("Helvetica", 9)).pack(side=tk.RIGHT)
        summary_body = tk.Frame(side, bg=_PANEL)
        summary_body.pack(fill=tk.BOTH, expand=True, pady=(3, 0))
        self.summary_text = tk.Text(
            summary_body, wrap=tk.WORD, bg=_PANEL2, fg=_FG, relief=tk.FLAT,
            padx=8, pady=6, font=("TkFixedFont", 8),
        )
        summary_scroll = tk.Scrollbar(
            summary_body, command=self.summary_text.yview,
            bg="#1a2834", troughcolor=_BG, activebackground=_TEAL,
            highlightthickness=0, bd=0,
        )
        self.summary_text.configure(yscrollcommand=summary_scroll.set)
        summary_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.summary_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.summary_text.insert(tk.END, self._summary_text())
        self.summary_text.configure(state=tk.DISABLED)

    def _bind_keys(self) -> None:
        top = self.winfo_toplevel()
        top.bind("<space>", lambda _e: (self._toggle_play(), "break")[1])
        top.bind("<Left>", lambda _e: (self._step_window(-1), "break")[1])
        top.bind("<Right>", lambda _e: (self._step_window(1), "break")[1])
        top.bind("<KeyPress-r>", lambda _e: self.canvas.reset_view())
        top.bind("<KeyPress-R>", lambda _e: self.canvas.reset_view())
        if self.auto:
            top.bind("<KeyPress-f>", lambda _e: (self._toggle_follow(), "break")[1])
            top.bind("<KeyPress-F>", lambda _e: (self._toggle_follow(), "break")[1])
            if self.data.has_analytic:
                top.bind("<KeyPress-a>", lambda _e: (self._toggle_analytic(), "break")[1])
                top.bind("<KeyPress-A>", lambda _e: (self._toggle_analytic(), "break")[1])

    # ---- данные и текст ----------------------------------------------------
    def _range(self) -> tuple[float, float]:
        if self.auto:
            return self.data.t_start, self.data.t_end
        window = self.data.windows[self.wi]
        start = float(window["start_s"])
        return start, start + self.data.window_duration(self.wi)

    def _current_window(self) -> int:
        return self.data.window_at(self.t) if self.auto else self.wi

    def _compute_view(self) -> dict:
        if self.auto:
            positions = [self.data.timeline.position] if self.data.timeline else []
            positions.extend(path for _, path in self.data.window_paths if len(path))
            positions.extend(
                track.position
                for track in self.data.analytic_tracks
                if track is not None and len(track.position)
            )
            all_pos = np.vstack(positions) if positions else np.zeros((1, 3))
            mn, mx = all_pos.min(axis=0), all_pos.max(axis=0)
            center = Vec3(*((mn + mx) * 0.5))
            diagonal = float(np.linalg.norm(mx - mn))
            radius = max(0.20, 0.58 * diagonal + 0.65 * self.data.box_scale_m)
            floor_z = float(mn[2] - max(0.04, 0.24 * radius))
            grid_extent = max(0.25, 1.05 * radius)
            axis_origin = Vec3(center.x, center.y, floor_z)
            return {
                "center": center, "radius": radius, "floor_z": floor_z,
                "grid_extent": grid_extent, "axis_origin": axis_origin,
            }
        return {
            "center": _ZERO, "radius": _SCENE_RADIUS, "floor_z": _FLOOR_Z,
            "grid_extent": _GRID_EXTENT, "axis_origin": _ZERO,
        }

    def _summary_text(self) -> str:
        body = self.data.body
        raw = body.raw
        lines = [
            "Главные моменты: " + _fmt_vec(body.moments, 4),
            "к max: " + _fmt_vec(raw["principal_moments_ratio_to_max"], 3),
            f"ЦМ в B: {_fmt_vec(body.cm, 4)} м",
            f"|c| = {_fmt(raw['cm_distance_m'], 4)} м",
            "",
            "I / tr I =",
            _fmt_matrix(body.inertia, 5),
        ]
        for mount in body.mounts:
            lines += [
                "",
                f"S{mount['sensor_id']} от S0: {_fmt_vec(mount['position_m'], 4)} м"
                f" · |p| {_fmt(mount['distance_m'], 4)} м",
                f"поворот B→S{mount['sensor_id']}: "
                f"{_fmt(mount['rotation_from_B_deg'], 1)}°",
                f"ось в B: {_fmt_vec(mount['rotation_axis_in_B'], 3)}",
                _fmt_matrix(mount["rotation_matrix_C"], 4),
            ]
        diag = self.data.diagnostics
        lines += [
            "",
            f"невязка формы: {_pct(diag.get('shape_residual'))}",
            f"condition: shape {_fmt(diag.get('shape_condition', 0), 2)} · "
            f"geometry {_fmt(diag.get('geometry_condition', 0), 2)}",
            f"остатки: position {_fmt(diag.get('position_residual', 0), 3)} · "
            f"cm {_fmt(diag.get('cm_residual', 0), 3)} · "
            f"rotation {_fmt(diag.get('rotation_residual', 0), 3)}",
        ]
        if self.data.ellipsoid_metric:
            scale_line = (
                "Эллипсоид инерции — индикатриса xᵀ I x=const по полному "
                "I(t): оси — главные оси I(t), полуоси ∝ 1/√I_i; общий "
                "масштаб из паспорта (m="
                f"{_fmt(self.data.mass_kg, 3)} кг, "
                f"tr I={self.data.absolute_inertia_trace:.6g} кг·м²) "
                "выбран по k_g²=(det(I/m))^{1/3} (объём как у эллипсоида "
                "радиусов инерции), м."
            )
        else:
            scale_line = (
                "Эллипсоид инерции — индикатриса xᵀ I x=const по полному "
                "I(t)/tr I: полуоси ∝ 1/√(I_i/tr I) в условном масштабе "
                f"(max {_fmt(self.data.ellipsoid_fallback_radius, 3)} м), "
                "т.к. в паспорте нет массы и absolute_inertia_kg_m2."
            )
        if self.auto:
            full = (
                self.data.timeline is not None
                and self.data.timeline.inertia is not None
            )
            lead = (
                "Скользящий эллипсоид I(t) обновляется по кадрам; "
                if full else
                "В отчёте нет полного inertia — используется диагональ I_B(t); "
            )
            lines += [
                "",
                lead + scale_line + " Бокс единичного объёма доступен "
                "переключателем.",
            ]
        else:
            lines += ["", scale_line]
        passport = self.report.get("passport")
        if isinstance(passport, dict):
            lines += ["", passport_summary_lines(passport)]
        return "\n".join(lines)

    def _selected_text(self, active_wi: int) -> str:
        if active_wi < 0:
            prev = next_ = None
            for w in self.data.windows:
                if float(w["end_s"]) <= self.t + 1e-9:
                    if prev is None or w["end_s"] > prev["end_s"]:
                        prev = w
                if float(w["start_s"]) >= self.t - 1e-9:
                    if next_ is None or w["start_s"] < next_["start_s"]:
                        next_ = w
            lines = [
                "Вне броска · приближённая отрисовка",
                f"t = {_fmt(self.t, 3)} с",
                "Ориентация по гироскопу; положение ЦМ — интегрирование "
                "акселерометра с привязкой к границам окон и удержанием в покое. "
                "Траектории в окнах не изменяются.",
            ]
            if prev:
                lines.append(f"предыдущее окно: {prev['label']} · {_fmt(prev['end_s'], 2)} с")
            if next_:
                lines.append(f"следующее окно: {next_['label']} · {_fmt(next_['start_s'], 2)} с")
            return "\n".join(lines)

        w = self.data.windows[active_wi]
        status = "в фите" if w.get("included") else "вне фита"
        lines = [
            f"{w['label']}  [{status}]",
            f"{_fmt(w['start_s'], 2)}–{_fmt(w['end_s'], 2)} с · "
            f"окно {active_wi + 1} из {len(self.data.windows)}",
            f"невязка формы: {_pct(w.get('shape_residual'))}",
            f"длительность {_fmt(w.get('duration_s', 0), 3)} с · "
            f"⟨|ω|⟩ {_fmt(w.get('mean_omega_rad_s', 0), 2)} · "
            f"max {_fmt(w.get('max_omega_rad_s', 0), 2)} рад/с",
        ]
        if self.auto:
            anchor = _anchor_label(str(w.get("anchor_kind", "none")))
            span = w.get("anchor_span_s")
            if span:
                anchor += f" · {_fmt(span[0], 2)}–{_fmt(span[1], 2)} с"
            v0 = np.linalg.norm(np.asarray(w.get("release_velocity_m_s", [0, 0, 0])))
            box = "×".join(_fmt(x, 2) for x in w.get("box_sides_median", [1, 1, 1]))
            lines += [
                f"опора перед окном: {anchor}",
                f"|v₀| {_fmt(v0, 2)} м/с · v₀ = "
                f"{_fmt_vec(w.get('release_velocity_m_s', [0, 0, 0]), 2)} м/с",
                f"размах пути {_fmt(w.get('path_extent_m', 0), 2)} м · "
                f"бокс {box}",
            ]
        if (
            self.data.has_analytic
            and 0 <= active_wi < len(self.data.analytic_tracks)
            and self.data.analytic_tracks[active_wi] is not None
        ):
            offset = self.data.analytic_offsets[active_wi]
            state = "вкл." if self.show.get("analytic") else "выкл."
            lines += [
                "",
                f"Аналитика ({state}, клавиша A): парабола ЦМ + свободное "
                f"вращение; I: {self.data.analytic_inertia_source}; "
                f"смещение старта {_fmt(float(np.linalg.norm(offset)), 2)} м.",
            ]
        if w.get("note"):
            lines += ["", str(w["note"])]
        return "\n".join(lines)

    def _set_selected_text(self, text: str) -> None:
        self.selected_text.configure(state=tk.NORMAL)
        self.selected_text.delete("1.0", tk.END)
        self.selected_text.insert("1.0", text)
        self.selected_text.configure(state=tk.DISABLED)

    # ---- обработчики UI ----------------------------------------------------
    def _on_timeline_click(self, event) -> None:
        width = max(self.timeline.winfo_width(), 1)
        frac = _clamp(event.x / width, 0.0, 1.0)
        t = self.data.t_start + frac * (self.data.t_end - self.data.t_start)
        if not self.auto:
            wi = self.data.window_at(t)
            if wi < 0:
                return
            self.wi = wi
            start, end = self._range()
            self.t = _clamp(t, start, end)
        else:
            self.t = t
        self.playing = False
        self._refresh_ui()

    def _on_list_select(self, _event) -> None:
        if self._syncing:
            return
        selection = self.window_list.curselection()
        if selection:
            self._select_window(int(selection[0]), autoplay=True)

    def _select_window(self, wi: int, *, autoplay: bool) -> None:
        self.wi = int(_clamp(wi, 0, len(self.data.windows) - 1))
        self.t = float(self.data.windows[self.wi]["start_s"])
        self.playing = bool(autoplay)
        self._last_tick = None
        self._refresh_ui()

    def _step_window(self, direction: int) -> None:
        if not self.data.windows:
            return
        if self.auto:
            active = self.data.window_at(self.t)
            if active >= 0:
                target = (active + direction) % len(self.data.windows)
            elif direction < 0:
                before = [i for i, w in enumerate(self.data.windows)
                          if float(w["start_s"]) < self.t]
                target = before[-1] if before else 0
            else:
                after = [i for i, w in enumerate(self.data.windows)
                         if float(w["start_s"]) > self.t]
                target = after[0] if after else 0
        else:
            target = (self.wi + direction) % len(self.data.windows)
        self._select_window(target, autoplay=True)

    def _toggle_play(self) -> None:
        start, end = self._range()
        if not self.playing and self.t >= end - 1e-9:
            self.t = start
        self.playing = not self.playing
        self._last_tick = None
        self._refresh_ui()

    def _on_scrub(self, value) -> None:
        if self._syncing:
            return
        start, end = self._range()
        self.t = start + float(value) * (end - start)
        self.playing = False
        self._last_tick = None
        self._refresh_ui()

    def _on_speed(self, value: str) -> None:
        try:
            self.speed = float(value.rstrip("×"))
        except ValueError:
            pass

    def _on_loop(self) -> None:
        self.loop = bool(self.loop_var.get())

    def _on_toggle(self, key: str, var: tk.BooleanVar) -> None:
        self.show[key] = bool(var.get())
        if key == "analytic":
            self._set_selected_text(self._selected_text(self._current_window()))
        self._draw_scene()

    def _on_follow(self) -> None:
        self.follow = (
            bool(self.follow_var.get())
            if self.follow_var is not None else False
        )
        if self.follow and hasattr(self, "canvas"):
            self.canvas.camera.pan = _ZERO
        self._draw_scene()

    def _toggle_follow(self) -> None:
        if self.follow_var is None:
            return
        self.follow_var.set(not self.follow_var.get())
        self._on_follow()

    def _toggle_analytic(self) -> None:
        var = self.toggle_vars.get("analytic")
        if var is None:
            return
        var.set(not var.get())
        self._on_toggle("analytic", var)

    def _on_destroy(self, event) -> None:
        if event.widget is not self:
            return
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        if hasattr(self, "canvas"):
            try:
                if self.canvas.winfo_exists():
                    self.canvas.set_redraw(None)
            except tk.TclError:
                pass

    # ---- цикл воспроизведения ---------------------------------------------
    def _tick(self) -> None:
        self._after_id = None
        if not self.winfo_exists():
            return
        frame_start = time.monotonic()
        if self._last_tick is None:
            self._last_tick = frame_start
        dt = min(0.06, max(0.0, frame_start - self._last_tick))
        self._last_tick = frame_start
        if self.playing and dt > 0.0:
            start, end = self._range()
            duration = max(end - start, 1e-9)
            self.t += dt * self.speed
            if self.t >= end:
                if self.loop:
                    self.t = start + (self.t - end) % duration
                else:
                    self.t = end
                    self.playing = False
            self._refresh_ui()
        # Компенсируем время отрисовки, чтобы держать ~60 кадров/с,
        # а не складывать интервал after с временем кадра.
        elapsed = time.monotonic() - frame_start
        delay_ms = max(
            0, int(round((_FRAME_INTERVAL_S - elapsed) * 1000.0)),
        )
        self._after_id = self.after(delay_ms, self._tick)

    def _refresh_ui(self) -> None:
        frame = self.data.frame_at(self.t, self.wi)
        start, end = self._range()
        self.time_var.set(
            f"{_fmt(self.t - start, 3)} / {_fmt(end - start, 3)} с"
            if not self.auto else f"{_fmt(self.t, 3)} / {_fmt(end, 3)} с"
        )
        self._syncing = True
        self.scrub_var.set(_clamp((self.t - start) / max(end - start, 1e-9), 0.0, 1.0))
        self._syncing = False
        self.play_button.configure(text="⏸ Пауза" if self.playing else "▶ Пуск")

        active = self._current_window()
        if self.auto:
            self.hud_var.set(
                f"t={_fmt(self.t, 2)} с · |ω|={_fmt(abs(frame.omega), 2)}",
            )
        else:
            self.hud_var.set(
                f"{_fmt(self.t - start, 2)}/{_fmt(end - start, 2)} с · "
                f"|ω|={_fmt(abs(frame.omega), 2)}",
            )
        context = active if active >= 0 else -1
        if context != self._context_key:
            self._context_key = context
            self._set_selected_text(self._selected_text(active))
            self._syncing = True
            self.window_list.selection_clear(0, tk.END)
            if active >= 0:
                self.window_list.selection_set(active)
                self.window_list.see(active)
            self._syncing = False
        self._draw_scene()
        self._draw_timeline()

    # ---- отрисовка сцены ---------------------------------------------------
    def _draw_scene(self) -> None:
        if not hasattr(self, "canvas"):
            return
        frame = self.data.frame_at(self.t, self.wi)
        center = self.view["center"]
        if self.auto and self.follow:
            center = frame.position
        self.canvas.set_view(center, self.view["radius"])
        project, width, height = self.canvas.begin_scene()
        if self.show["world"]:
            self._draw_world(project)
        if self.auto:
            if self.show.get("analytic") and self.data.has_analytic:
                self._draw_analytic(project)
            if self.show["path"]:
                self._draw_trajectory(project, frame)
            if self.show["box"]:
                self._draw_auto_box(project, frame)
            if self.show["ellipsoid"]:
                self._draw_auto_ellipsoid(project, frame)
            if self.show["sensors"]:
                self._draw_sensors(project, frame, axes=False)
            if self.show["vectors"]:
                self._draw_vectors(project, frame)
            self._draw_com(project, frame, frame.position)
        else:
            if self.show["ellipsoid"]:
                self._draw_ellipsoid(project, frame.q)
            if self.show["sensors"]:
                self._draw_sensors(project, frame, axes=self.show["sensor_axes"])
            if self.show["principal"]:
                self._draw_principal(project, frame.q)
            if self.show["vectors"]:
                self._draw_vectors(project, frame)
            self._draw_com(project, frame, _ZERO)
        detail = self._scene_detail()
        self.canvas.create_text(
            width - 14, height - 14, text=detail, anchor=tk.SE,
            fill="#7c8fa2", font=("Helvetica", 9),
        )

    def _scene_detail(self) -> str:
        if not self.auto:
            return "начальный кадр окна: B = мировые оси"
        wi = self.data.window_at(self.t)
        if wi < 0:
            return "вне окна броска · приближённо (гироскоп/акселерометр)"
        w = self.data.windows[wi]
        kind = {"rest": "от покоя", "quasi": "от квазипокоя"}.get(
            w.get("anchor_kind"), "без опоры: v₀ принята нулевой",
        )
        detail = f"{w['label']} · старт траектории: {kind}"
        if self.show.get("analytic") and self.data.analytic_frame_at(self.t):
            detail += " · аналитика вкл."
        return detail

    def _draw_world(self, project) -> None:
        view = self.view
        if self.auto:
            count, extent = 6, view["grid_extent"]
            cx, cy, z = view["center"].x, view["center"].y, view["floor_z"]
            origin = view["axis_origin"]
        else:
            count, extent = 4, _GRID_EXTENT
            cx = cy = 0.0
            z = _FLOOR_Z
            origin = _ZERO
        for i in range(-count, count + 1):
            t = extent * i / count
            edge = abs(i) == count
            color = "#30465a" if edge else "#223340"
            width = 2 if edge else 1
            self.canvas.line3(Vec3(cx + t, cy - extent, z),
                              Vec3(cx + t, cy + extent, z), color, width)
            self.canvas.line3(Vec3(cx - extent, cy + t, z),
                              Vec3(cx + extent, cy + t, z), color, width)
        axis_len = view["radius"] * 0.15 if self.auto else 0.083
        for j, (color, name) in enumerate(zip(_WORLD_COLORS, "XYZ")):
            tip = origin + Vec3(
                axis_len if j == 0 else 0.0,
                axis_len if j == 1 else 0.0,
                axis_len if j == 2 else 0.0,
            )
            self.canvas.arrow3(origin, tip, color, 1.3)
            if self.show["labels"]:
                self.canvas.label3(
                    tip, name, color, dx=5, dy=-3,
                    font=("Helvetica", 8, "bold"),
                )

    def _draw_trajectory(self, project, frame: Frame) -> None:
        # В длинных записях окон много: рисуем только предыдущее, текущее
        # и следующее, чтобы сцена не превращалась в клубок линий.
        for wi, role in trajectory_window_indices(self.data.windows, self.t):
            if wi < 0 or wi >= len(self.data.window_paths):
                continue
            times, path = self.data.window_paths[wi]
            if len(path) < 2:
                continue
            color = (
                "#ff9f1c"
                if self.data.windows[wi].get("included") else "#e66b5b"
            )
            points = [Vec3(*p) for p in path]
            self.canvas.polyline3(points, color, 1.1, dash=(4, 4))
            if role != "current":
                continue
            mask = times <= self.t + 1e-9
            pts = [Vec3(*p) for p in path[mask]]
            if not pts or (
                times[mask][-1] < self.t - 1e-9 if mask.any() else True
            ):
                pts.append(frame.position)
            if len(pts) >= 2:
                self.canvas.polyline3(pts, color, 2.4)
            start = Vec3(*path[0])
            self.canvas.point3(start, 3.2, color, "#081017")
            if self.show["labels"]:
                self.canvas.label3(
                    start, "старт", color, dx=7, dy=15,
                    font=("Helvetica", 8, "bold"),
                )

    def _draw_auto_box(self, project, frame: Frame) -> None:
        sides = frame.box_sides
        half = (
            sides.x * 0.5 * self.data.box_scale_m,
            sides.y * 0.5 * self.data.box_scale_m,
            sides.z * 0.5 * self.data.box_scale_m,
        )
        verts_world = [
            frame.position + frame.q.rotate(Vec3(v.x * half[0], v.y * half[1], v.z * half[2]))
            for v in _UNIT_CUBE
        ]
        faces = []
        base = (42, 157, 143)
        for indices, normal, _ in CUBE_FACES:
            n_world = frame.q.rotate(normal)
            light = 0.45 + 0.55 * max(0.0, n_world.dot(_LIGHT))
            fill = _hex(tuple(c * light for c in base))
            pts = [verts_world[i] for i in indices]
            depth = sum(project(p)[2] for p in pts) / len(pts)
            faces.append((depth, pts, fill))
        faces.sort(key=lambda item: item[0], reverse=True)
        for _, pts, fill in faces:
            self.canvas.polygon3(pts, fill, outline="#8fe3da", width=1)

    def _draw_sensors(
        self,
        project,
        frame: Frame,
        *,
        axes: bool,
        alpha: float | None = None,
        labels: bool | None = None,
    ) -> None:
        origin = frame.position if self.auto else _ZERO
        show_labels = self.show["labels"] if labels is None else labels
        boxes = []
        for i, (verts_b, normals_b, axes_b, center_b) in enumerate(
            self.data.body._sensor_boxes
        ):
            verts_w = [origin + frame.q.rotate(v) for v in verts_b]
            center_w = origin + frame.q.rotate(center_b)
            base = _SENSOR_COLORS[i % len(_SENSOR_COLORS)]
            faces = []
            for (indices, _, _), normal_b in zip(CUBE_FACES, normals_b):
                n_world = frame.q.rotate(normal_b)
                light = 0.48 + 0.52 * max(0.0, n_world.dot(_LIGHT))
                fill = _hex(tuple(c * light for c in base))
                if alpha is not None:
                    fill = _fade(fill, alpha)
                pts = [verts_w[i] for i in indices]
                depth = sum(project(p)[2] for p in pts) / len(pts)
                faces.append((depth, pts, fill))
            faces.sort(key=lambda item: item[0], reverse=True)
            boxes.append((project(center_w)[2], center_w, faces, axes_b, i))
        boxes.sort(key=lambda item: item[0], reverse=True)
        for _, center_w, faces, axes_b, i in boxes:
            base = _SENSOR_COLORS[i % len(_SENSOR_COLORS)]
            outline = (
                "#091116" if alpha is None
                else _fade(_hex(base), min(1.0, alpha + 0.25))
            )
            for _, pts, fill in faces:
                self.canvas.polygon3(pts, fill, outline=outline, width=1)
            if axes:
                for j, axis_b in enumerate(axes_b):
                    tip = center_w + frame.q.rotate(axis_b) * 0.034
                    color = _AXIS_COLORS[j]
                    if alpha is not None:
                        color = _fade(color, alpha)
                    self.canvas.arrow3(center_w, tip, color, 1.5)
            if show_labels:
                label_color = (
                    "#f1f5f8" if alpha is None
                    else _fade("#f1f5f8", min(1.0, alpha + 0.2))
                )
                self.canvas.label3(
                    center_w, f"S{self.data.body.sensor_ids[i]}",
                    label_color, dx=8, dy=-7,
                    font=("Helvetica", 10, "bold"),
                )

    def _draw_auto_ellipsoid(self, project, frame: Frame) -> None:
        # Метрический эллипсоид инерции по полному I(t): главные оси и
        # полуоси ∝ 1/sqrt(I_i) с физическим масштабом k_g^2 из паспорта.
        state = self.data.ellipsoid_at(self.t)
        if state is None:
            return
        semi, axes = state
        self._draw_ellipsoid_mesh(
            project, frame.q, axes, semi, frame.position,
        )

    def _draw_ellipsoid(self, project, q: Quat) -> None:
        state = self.data.ellipsoid_at(self.t, self.wi)
        if state is None:
            return
        semi, axes = state
        self._draw_ellipsoid_mesh(
            project, q, axes, semi, _ZERO,
        )

    def _draw_ellipsoid_mesh(
        self,
        project,
        q: Quat,
        axes: np.ndarray,
        semi: np.ndarray,
        origin: Vec3,
        color: str = "#7c94ff",
        width: float = 1.0,
    ) -> None:
        def to_world(lat: float, lon: float) -> Vec3:
            local = axes @ np.array([
                semi[0] * math.cos(lat) * math.cos(lon),
                semi[1] * math.cos(lat) * math.sin(lon),
                semi[2] * math.sin(lat),
            ])
            return origin + q.rotate(Vec3(*local))

        for ilat in range(1, 4):
            lat = -math.pi / 2 + ilat * math.pi / 4
            pts = [to_world(lat, 2 * math.pi * k / 24) for k in range(25)]
            self.canvas.polyline3(pts, color, width)
        for ilon in range(8):
            lon = ilon * math.pi / 4
            pts = [to_world(-math.pi / 2 + math.pi * k / 12, lon)
                   for k in range(13)]
            self.canvas.polyline3(pts, color, width)

    def _draw_analytic(self, project) -> None:
        """Полупрозрачная аналитическая модель текущего броска."""
        ghost = self.data.analytic_frame_at(self.t)
        if ghost is None:
            return
        wi = self.data.window_at(self.t)
        if wi < 0:
            return
        track = self.data.analytic_tracks[wi]
        if track is None:
            return
        start = float(self.data.windows[wi]["start_s"])
        t_rel = _clamp(self.t - start, 0.0, float(track.t[-1]))
        if self.show["path"]:
            full = [Vec3(*p) for p in track.position]
            self.canvas.polyline3(
                full, _fade(_ANALYTIC_COLOR, _ANALYTIC_ALPHA * 0.8),
                1.2, dash=(6, 4),
            )
            mask = track.t <= t_rel + 1e-9
            pts = [Vec3(*p) for p in track.position[mask]]
            if not pts or (
                track.t[mask][-1] < t_rel - 1e-9 if mask.any() else True
            ):
                pts.append(ghost.position)
            if len(pts) >= 2:
                self.canvas.polyline3(
                    pts, _fade(_ANALYTIC_COLOR, _ANALYTIC_ALPHA + 0.15),
                    2.0,
                )
            start_pt = Vec3(*track.position[0])
            self.canvas.point3(
                start_pt, 2.8,
                _fade(_ANALYTIC_COLOR, 0.75),
                _fade("#081017", 0.5),
            )
            if self.show["labels"]:
                self.canvas.label3(
                    start_pt, "аналитика",
                    _fade(_ANALYTIC_COLOR, 0.85),
                    dx=7, dy=15, font=("Helvetica", 8, "bold"),
                )
        if self.show["ellipsoid"]:
            state = self.data.analytic_ellipsoid()
            if state is not None:
                semi, axes = state
                self._draw_ellipsoid_mesh(
                    project, ghost.q, axes,
                    semi, ghost.position,
                    color=_fade(_ANALYTIC_COLOR, _ANALYTIC_ALPHA),
                )
        if self.show["sensors"]:
            self._draw_sensors(
                project, ghost, axes=False,
                alpha=_ANALYTIC_ALPHA, labels=False,
            )
        self.canvas.point3(
            ghost.position, 3.0,
            _fade("#f4f1de", 0.55), _fade("#071015", 0.5),
        )

    def _draw_principal(self, project, q: Quat) -> None:
        body = self.data.body
        for j in range(3):
            direction = q.rotate(Vec3(*body.principal_axes[:, j]))
            tip = direction * _PRINCIPAL_LEN
            color = _PRINCIPAL_COLORS[j]
            self.canvas.arrow3(_ZERO, tip, color, 2.4)
            if self.show["labels"]:
                self.canvas.label3(
                    tip, f"I{_SUBSCRIPTS[j]} · {_fmt(body.moments[j], 3)}",
                    color, dx=8, dy=-5, font=("Helvetica", 9, "bold"),
                )

    def _draw_vectors(self, project, frame: Frame) -> None:
        origin = frame.position if self.auto else _ZERO
        omega_world = frame.q.rotate(frame.omega)
        if abs(omega_world) > 1e-6:
            tip = origin + omega_world * _OMEGA_SCALE
            self.canvas.arrow3(origin, tip, "#ff9f1c", 2.6)
            if self.show["labels"]:
                self.canvas.label3(tip, "ω", "#ffb347", dx=7, dy=-5,
                                   font=("Helvetica", 11, "bold"))
        omega = np.array([frame.omega.x, frame.omega.y, frame.omega.z])
        momentum = self.data.body.inertia @ omega
        norm = float(np.linalg.norm(momentum))
        if norm > 1e-9:
            momentum_world = frame.q.rotate(Vec3(*momentum))
            tip = origin + momentum_world * (_MOMENTUM_LEN / norm)
            self.canvas.arrow3(origin, tip, "#4cc9f0", 2.6)
            if self.show["labels"]:
                self.canvas.label3(tip, "L", "#62d2f4", dx=7, dy=-5,
                                   font=("Helvetica", 11, "bold"))

    def _draw_com(self, project, frame: Frame, origin: Vec3) -> None:
        self.canvas.point3(origin, 4.0, "#f4f1de", "#071015")
        if self.show["labels"]:
            self.canvas.label3(origin, "ЦМ", "#f4f1de", dx=8, dy=15,
                               font=("Helvetica", 9, "bold"))

    def _draw_timeline(self) -> None:
        if not hasattr(self, "timeline"):
            return
        canvas = self.timeline
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 52)
        span = max(self.data.t_end - self.data.t_start, 1e-9)

        def xpos(t: float) -> float:
            return width * _clamp(
                (float(t) - self.data.t_start) / span, 0.0, 1.0,
            )

        key = (width, height)
        if key != self._timeline_key:
            self._timeline_key = key
            canvas.delete("all")
            step = 2.0 if span > 12 else (1.0 if span > 5 else 0.5)
            t = math.floor(self.data.t_start / step) * step
            end = self.data.t_end + 1e-9
            while t <= end:
                x = xpos(t)
                canvas.create_line(x, 0, x, height - 12, fill="#17242f")
                if x < width - 24:
                    canvas.create_text(
                        x + 2, height - 3, text=f"{t:.0f} с",
                        anchor="sw", fill=_DIM, font=("Helvetica", 8),
                    )
                t += step
            rest = self.report.get("processing", {}).get("rest_windows_s", [])
            for a, b in rest:
                canvas.create_rectangle(
                    xpos(a), height - 16,
                    max(xpos(a) + 2, xpos(b)), height - 12,
                    fill="#4a6178", outline="",
                )
            self._timeline_window_items = []
            self._timeline_base_styles = []
            for w in self.data.windows:
                x0, x1 = xpos(w["start_s"]), xpos(w["end_s"])
                included = bool(w.get("included"))
                fill = "#1f6f67" if included else "#5a2d2a"
                outline = "#4fc3b5" if included else _BAD
                self._timeline_window_items.append(canvas.create_rectangle(
                    x0, 8, max(x0 + 3, x1), 30,
                    fill=fill, outline=outline, width=1,
                ))
                self._timeline_base_styles.append((outline, fill, 1))
            self._timeline_playhead = canvas.create_line(
                0, 4, 0, height - 4, fill="#ffffff", width=2,
            )
            self._timeline_active = -2

        active = self._current_window()
        if active != self._timeline_active:
            if 0 <= self._timeline_active < len(
                self._timeline_window_items
            ):
                outline, fill, width_px = self._timeline_base_styles[
                    self._timeline_active
                ]
                canvas.itemconfigure(
                    self._timeline_window_items[self._timeline_active],
                    outline=outline, fill=fill, width=width_px,
                )
            if 0 <= active < len(self._timeline_window_items):
                canvas.itemconfigure(
                    self._timeline_window_items[active],
                    outline="#f4f7fa", width=2,
                )
            self._timeline_active = active

        if self._timeline_playhead is not None:
            playhead = xpos(self.t)
            canvas.coords(
                self._timeline_playhead, playhead, 4, playhead, height - 4,
            )


def load_playback_report(path: str | Path) -> dict:
    """Прочитать и проверить сохранённый отчёт перед открытием плеера."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    PlaybackData(report)
    return report


def run_playback(report: dict) -> None:
    """Открыть интерактивный Python-плеер для отчёта."""
    PlaybackData(report)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"cannot open playback viewer: {exc}") from exc
    root.title(f"{report.get('title', 'VPV')} · VPV 3D")
    root.geometry("1180x760")
    root.configure(bg=_BG)
    PlaybackViewer(root, report).pack(fill=tk.BOTH, expand=True)
    root.mainloop()
