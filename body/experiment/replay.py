"""Кадры и полная временная дорожка 3D-реплея бросков.

Подготовка движения и скользящая форма уже сделаны в `motion` и `tracking`;
здесь только выборка позы/скорости/формы для анимации и приближённое
заполнение промежутков между найденными окнами. Бокс ориентирован по осям B
(S0), поэтому его кватернион совпадает с кватернионом тела.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ..core.constants import STANDARD_GRAVITY
from ..core.kinematics import orientations
from ..identification.motion import MotionModel, Trajectory, integrate_motion
from ..identification.tracking import InertiaTrack, track_inertia_shape

TIMELINE_FPS = 40.0
MAX_TIMELINE_FRAMES = 1200
TIMELINE_TRACK_RATE_HZ = 100.0
ANALYTIC_FPS = 100.0
MAX_ANALYTIC_FRAMES = 600
_ANALYTIC_MAX_STEP_S = 1.0 / 240.0


@dataclass(frozen=True)
class ReplayFrames:
    """Выборка позы, скорости и формы для анимации одного окна."""

    t: np.ndarray
    q: np.ndarray              # (N, 4) w,x,y,z
    omega: np.ndarray          # (N, 3) в осях B
    position: np.ndarray       # (N, 3) ЦМ в мире
    box_sides: np.ndarray      # (N, 3) стороны бокса единичного объёма
    ratios: np.ndarray         # (N, 3)
    inertia: np.ndarray        # (N, 3, 3) полный I/tr(I) в осях B
    residual: np.ndarray       # (N,)

    @property
    def box_q(self) -> np.ndarray:
        """Кватернион бокса совпадает с кватернионом тела (оси B)."""
        return self.q


@dataclass(frozen=True)
class ReplayTimeline(ReplayFrames):
    """Полная дорожка: точные окна и приближённые промежутки."""

    t_start_s: float
    t_end_s: float
    fps: float
    max_frames: int
    window_index: np.ndarray   # (N,) индекс окна или -1


@dataclass(frozen=True)
class ReplayOrientation:
    """Кадры ручного окна: относительное время, q и omega в осях B."""

    t: np.ndarray
    q: np.ndarray
    omega: np.ndarray


@dataclass(frozen=True)
class AnalyticThrow:
    """Аналитическая модель свободного полёта броска.

    `q` — кватернион (w, x, y, z) из осей тела B в мировые оси, `omega` —
    угловая скорость в осях B, `position`/`velocity` — ЦМ в мировых осях.
    Время `t` относительное, от старта броска.
    """

    t: np.ndarray
    q: np.ndarray
    omega: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def _hemisphere(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, float).copy()
    for k in range(1, len(quat)):
        if float(np.dot(quat[k], quat[k - 1])) < 0.0:
            quat[k] = -quat[k]
    return quat


def _quat_from_matrix(matrix: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(matrix).as_quat()
    return np.array([q[3], q[0], q[1], q[2]], float)


def _quats_from_matrices(matrices: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(np.asarray(matrices, float)).as_quat()
    return _hemisphere(q[:, [3, 0, 1, 2]])


def _matrix_from_quat(quat) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat)
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _slerp(a, b, u: float) -> np.ndarray:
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
    theta = float(np.arccos(dot))
    s = float(np.sin(theta))
    return (
        np.sin((1.0 - u) * theta) * qa
        + np.sin(u * theta) * qb
    ) / s


def _nearest_indices(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, float)
    values = np.asarray(values, float)
    if len(grid) == 1:
        return np.zeros(len(values), dtype=int)
    pos = np.searchsorted(grid, values)
    lo = np.clip(pos - 1, 0, len(grid) - 1)
    hi = np.clip(pos, 0, len(grid) - 1)
    return np.where(
        np.abs(values - grid[lo]) <= np.abs(values - grid[hi]), lo, hi,
    ).astype(int)


def _frame_indices(n: int, limit: int | None) -> np.ndarray:
    if limit is None or n <= limit:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, limit).round().astype(int))


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Произведение кватернионов (w, x, y, z)."""
    aw, ax, ay, az = (float(x) for x in a)
    bw, bx, by, bz = (float(x) for x in b)
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], float)


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("quaternion must be finite and non-zero")
    return q / norm


def analytic_throw(
    duration_s: float,
    *,
    q0,
    omega0,
    velocity0,
    inertia,
    position0=None,
    fps: float = ANALYTIC_FPS,
    max_frames: int = MAX_ANALYTIC_FRAMES,
    gravity: float = STANDARD_GRAVITY,
) -> AnalyticThrow:
    """Предсказать свободный полёт по начальному состоянию и тензору I.

    Поступательное движение ЦМ — точная парабола под действием силы тяжести
    ``(0, 0, -gravity)``. Вращение — свободное движение твёрдого тела по
    уравнениям Эйлера ``I ω' = (I ω) × ω`` в осях B; интегрирование RK4 с
    шагом не больше 1/240 с и точным обновлением кватерниона по средней ω.
    Масштаб тензора не влияет на вращение, существенны его пропорции.
    """
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be positive and finite")
    rate = float(fps)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("fps must be positive and finite")
    limit = int(max_frames)
    if limit < 2:
        raise ValueError("max_frames must be at least 2")

    q = np.asarray(q0, float)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("q0 must be a finite quaternion (w, x, y, z)")
    q = _normalize_quat(q)
    omega = np.asarray(omega0, float)
    velocity = np.asarray(velocity0, float)
    position = (
        np.zeros(3, float) if position0 is None
        else np.asarray(position0, float)
    )
    if omega.shape != (3,) or not np.all(np.isfinite(omega)):
        raise ValueError("omega0 must be a finite 3-vector")
    if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
        raise ValueError("velocity0 must be a finite 3-vector")
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("position0 must be a finite 3-vector")
    g = float(gravity)
    if not math.isfinite(g):
        raise ValueError("gravity must be finite")
    tensor = np.asarray(inertia, float)
    if tensor.shape != (3, 3) or not np.all(np.isfinite(tensor)):
        raise ValueError("inertia must be a finite 3x3 matrix")
    tensor = 0.5 * (tensor + tensor.T)
    eigenvalues = np.linalg.eigvalsh(tensor)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("inertia must be positive definite")
    # Уравнения Эйлера инвариантны к общему масштабу I; нормировка
    # улучшает обусловленность без изменения угловой скорости.
    tensor = tensor / max(float(np.trace(tensor)) / 3.0, 1e-30)
    tensor_inv = np.linalg.inv(tensor)

    def q_dot(quat: np.ndarray, w: np.ndarray) -> np.ndarray:
        return 0.5 * _quat_mul(quat, np.r_[0.0, w])

    def omega_dot(w: np.ndarray) -> np.ndarray:
        return tensor_inv @ np.cross(tensor @ w, w)

    count = max(2, min(limit, int(math.ceil(duration * rate)) + 1))
    t = np.linspace(0.0, duration, count)
    q_out = np.empty((count, 4), float)
    omega_out = np.empty((count, 3), float)
    q_out[0] = q
    omega_out[0] = omega
    current = omega.copy()
    for k in range(1, count):
        interval = float(t[k] - t[k - 1])
        steps = max(1, int(math.ceil(interval / _ANALYTIC_MAX_STEP_S)))
        h = interval / steps
        for _ in range(steps):
            dq1, dw1 = q_dot(q, current), omega_dot(current)
            q2 = q + 0.5 * h * dq1
            w2 = current + 0.5 * h * dw1
            dq2, dw2 = q_dot(q2, w2), omega_dot(w2)
            q3 = q + 0.5 * h * dq2
            w3 = current + 0.5 * h * dw2
            dq3, dw3 = q_dot(q3, w3), omega_dot(w3)
            q4 = q + h * dq3
            w4 = current + h * dw3
            dq4, dw4 = q_dot(q4, w4), omega_dot(w4)
            q = _normalize_quat(
                q + (h / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4),
            )
            current = current + (h / 6.0) * (
                dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4
            )
        q_out[k] = q
        omega_out[k] = current

    acceleration = np.array([0.0, 0.0, -g], float)
    tau = t[:, None]
    position_out = (
        position + velocity * tau + 0.5 * acceleration * (t ** 2)[:, None]
    )
    velocity_out = velocity + acceleration * tau
    return AnalyticThrow(
        t=t,
        q=q_out,
        omega=omega_out,
        position=position_out,
        velocity=velocity_out,
    )


def window_orientation(
    t: np.ndarray,
    omega: np.ndarray,
    *,
    max_frames: int | None = None,
) -> ReplayOrientation:
    """Интегрировать ориентацию ручного окна по omega_B."""
    t = np.asarray(t, float)
    t_rel = t - t[0]
    omega = np.asarray(omega, float)
    rotations = orientations(t_rel, omega)
    q = _quats_from_matrices(rotations)
    keep = _frame_indices(len(t_rel), max_frames)
    return ReplayOrientation(
        t=t_rel[keep].copy(),
        q=q[keep].copy(),
        omega=omega[keep].copy(),
    )


def replay_frames(
    track: InertiaTrack,
    traj: Trajectory,
    motion: MotionModel,
    *,
    start_time: float,
    max_frames: int | None = None,
) -> ReplayFrames:
    """Кадры одного окна: траектория/Ω из motion, форма из трека."""
    t_rel = np.asarray(traj.t, float)
    release = int(traj.diagnostics["release_index"])
    end = int(traj.diagnostics["end_index"])
    n = len(t_rel)
    if (
        n == 0
        or len(track.t) != n
        or len(traj.orientation) != n
        or len(traj.position) != n
        or end + 1 - release != n
        or len(motion.omega) <= end
    ):
        raise ValueError("trajectory and inertia track are not aligned")
    if not np.allclose(track.t - track.t[0], t_rel, atol=5e-4):
        order = np.clip(
            np.searchsorted(track.t, start_time + t_rel),
            0, len(track.t) - 1,
        )
    else:
        order = np.arange(n)
    q = _quats_from_matrices(traj.orientation)
    omega = np.asarray(motion.omega[release:end + 1], float)
    if len(omega) != n:
        raise ValueError("trajectory omega is not aligned")
    keep = _frame_indices(n, max_frames)
    return ReplayFrames(
        t=t_rel[keep].copy(),
        q=q[keep].copy(),
        omega=omega[keep].copy(),
        position=np.asarray(traj.position, float)[keep].copy(),
        box_sides=np.asarray(track.box_sides, float)[order][keep].copy(),
        ratios=np.asarray(track.ratios, float)[order][keep].copy(),
        inertia=np.asarray(track.inertia, float)[order][keep].copy(),
        residual=np.asarray(track.residual, float)[order][keep].copy(),
    )


def _interp_window(
    frames: ReplayFrames,
    t_rel: float,
) -> dict[str, np.ndarray | float]:
    ts = frames.t
    if len(ts) == 1 or t_rel <= ts[0]:
        lo = hi = 0
        u = 0.0
    elif t_rel >= ts[-1]:
        lo = hi = len(ts) - 1
        u = 0.0
    else:
        hi = int(np.searchsorted(ts, t_rel, "left"))
        lo = hi - 1
        u = float((t_rel - ts[lo]) / max(float(ts[hi] - ts[lo]), 1e-12))
    if lo == hi:
        return {
            "q": frames.q[lo], "omega": frames.omega[lo],
            "position": frames.position[lo],
            "box_sides": frames.box_sides[lo], "ratios": frames.ratios[lo],
            "inertia": frames.inertia[lo],
            "residual": float(frames.residual[lo]),
        }
    return {
        "q": _slerp(frames.q[lo], frames.q[hi], u),
        "omega": frames.omega[lo] * (1.0 - u) + frames.omega[hi] * u,
        "position": frames.position[lo] * (1.0 - u) + frames.position[hi] * u,
        "box_sides": frames.box_sides[lo] * (1.0 - u) + frames.box_sides[hi] * u,
        "ratios": frames.ratios[lo] * (1.0 - u) + frames.ratios[hi] * u,
        "inertia": (
            frames.inertia[lo] * (1.0 - u) + frames.inertia[hi] * u
        ),
        "residual": float(
            frames.residual[lo] * (1.0 - u) + frames.residual[hi] * u
        ),
    }


def _timeline_times(
    t_min: float,
    t_max: float,
    windows: Sequence[tuple[float, float]],
) -> np.ndarray:
    boundaries = {float(t_min), float(t_max)}
    for start, end in windows:
        boundaries.add(float(start))
        boundaries.add(float(end))
    edges = np.asarray(sorted(boundaries), float)
    duration = float(t_max - t_min)
    if duration <= 0.0:
        return edges
    count = max(2, int(np.ceil(duration * TIMELINE_FPS)) + 1)
    count = min(count, max(2, MAX_TIMELINE_FRAMES - len(edges)))
    grid = np.linspace(t_min, t_max, count)
    return np.unique(np.r_[grid, edges])


def _background_track(
    motion: MotionModel,
    body,
    track_window_s: float,
    prior_weight: float,
) -> tuple[np.ndarray, InertiaTrack]:
    t = np.asarray(motion.t, float)
    n = len(t)
    duration = float(t[-1] - t[0]) if n > 1 else 0.0
    target = max(16, int(round(duration * TIMELINE_TRACK_RATE_HZ)) + 1)
    keep = _frame_indices(n, target)
    track = track_inertia_shape(
        t[keep],
        motion.omega[keep],
        body.inertia,
        window_s=track_window_s,
        prior_weight=prior_weight,
    )
    return t[keep], track


def _window_at(t: float, windows: Sequence[tuple[float, float]]) -> int:
    for wi, (start, end) in enumerate(windows):
        if start - 1e-9 <= t <= end + 1e-9:
            return wi
    return -1


def _gap_neighbors(
    t: float,
    windows: Sequence[tuple[float, float]],
) -> tuple[int | None, int | None]:
    prev = next_ = None
    for wi, (start, end) in enumerate(windows):
        if end < t - 1e-9 and (prev is None or end > windows[prev][1]):
            prev = wi
        if start > t + 1e-9 and (next_ is None or start < windows[next_][0]):
            next_ = wi
    return prev, next_


def replay_timeline(
    motion: MotionModel,
    body,
    *,
    t_start: float,
    t_end: float,
    windows: Sequence[tuple[float, float]],
    frames: Sequence[ReplayFrames],
    velocities: Sequence[tuple[Sequence[float], Sequence[float]]],
    rest_windows_s: Sequence[tuple[float, float]] = (),
    track_window_s: float,
    prior_weight: float,
) -> ReplayTimeline:
    """Полная дорожка записи: точные окна и приближённые промежутки.

    В окнах используются переданные кадры траектории и трека формы. Вне окон
    ориентация берётся из гироскопа с привязкой к границам соседних окон,
    положение ЦМ — интегрирование собственного ускорения с граничными
    условиями и удержанием на участках покоя.
    """
    if len(frames) != len(windows) or len(velocities) != len(windows):
        raise ValueError("windows, frames and velocities must have equal length")
    windows = tuple((float(a), float(b)) for a, b in windows)
    frames = tuple(frames)
    velocities = tuple(
        (np.asarray(start, float), np.asarray(end, float))
        for start, end in velocities
    )
    rest = [(float(a), float(b)) for a, b in rest_windows_s]
    times = _timeline_times(t_start, t_end, windows)

    motion_t = np.asarray(motion.t, float)
    bg_t, bg = _background_track(motion, body, track_window_s, prior_weight)
    idx_m_all = _nearest_indices(motion_t, times)
    idx_b_all = _nearest_indices(bg_t, times)

    def _motion_index(t: float) -> int:
        return int(_nearest_indices(motion_t, np.array([t]))[0])

    gap_cache: dict[tuple[int | None, int | None], dict] = {}

    def _boundary(wi: int, at_end: bool) -> tuple[np.ndarray, np.ndarray]:
        fr = frames[wi]
        t_b = windows[wi][1 if at_end else 0]
        base = np.asarray(motion.orientation[_motion_index(t_b)], float)
        exact = _matrix_from_quat(fr.q[-1 if at_end else 0])
        pos = np.asarray(fr.position[-1 if at_end else 0], float)
        return exact @ base.T, pos

    def _gap_context(prev: int | None, next_: int | None) -> dict:
        key = (prev, next_)
        if key in gap_cache:
            return gap_cache[key]
        a = windows[prev][1] if prev is not None else float(t_start)
        b = windows[next_][0] if next_ is not None else float(t_end)
        start = _boundary(prev, True) if prev is not None else None
        end = _boundary(next_, False) if next_ is not None else None
        if start is not None and end is not None:
            g0, pos_a = start
            g1, pos_b = end
            rv = Rotation.from_matrix(g1 @ g0.T).as_rotvec()
        elif start is not None:
            g0, pos_a = start
            pos_b, rv = pos_a, None
        elif end is not None:
            g0, pos_b = end
            pos_a, rv = pos_b, None
        else:
            g0, pos_a, pos_b, rv = np.eye(3), np.zeros(3), np.zeros(3), None
        ctx = {
            "a": a, "b": b, "pos_a": np.asarray(pos_a, float),
            "pos_b": np.asarray(pos_b, float), "g0": g0, "rv": rv,
        }
        gap_cache[key] = ctx
        return ctx

    def _correction(ctx: dict, s: float) -> np.ndarray:
        rv = ctx["rv"]
        if rv is None or s <= 0.0:
            return ctx["g0"]
        if s >= 1.0:
            return Rotation.from_rotvec(rv).as_matrix() @ ctx["g0"]
        return Rotation.from_rotvec(s * rv).as_matrix() @ ctx["g0"]

    gap_traj_cache: dict[tuple[int | None, int | None], tuple[np.ndarray, np.ndarray]] = {}

    def _gap_trajectory(
        prev: int | None,
        next_: int | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (prev, next_)
        if key in gap_traj_cache:
            return gap_traj_cache[key]
        ctx = _gap_context(prev, next_)
        a, b = ctx["a"], ctx["b"]
        i0 = int(np.searchsorted(motion_t, a - 1e-9, "left"))
        i1 = int(np.searchsorted(motion_t, b + 1e-9, "right")) - 1
        if i1 <= i0:
            result = (
                np.array([a, b], float),
                np.vstack([ctx["pos_a"], ctx["pos_b"]]),
            )
            gap_traj_cache[key] = result
            return result
        idx = np.arange(i0, i1 + 1)
        tt = motion_t[idx].copy()
        position = np.zeros((len(tt), 3))

        def _world_acc(select: np.ndarray, indices: np.ndarray) -> np.ndarray:
            t_sel = tt[select]
            span = b - a
            s = (
                np.zeros(len(t_sel))
                if span <= 0.0
                else np.clip((t_sel - a) / span, 0.0, 1.0)
            )
            base = np.asarray(motion.orientation[indices], float)
            if ctx["rv"] is None:
                corr = np.broadcast_to(ctx["g0"], base.shape)
            else:
                rots = Rotation.from_rotvec(
                    s[:, None] * np.asarray(ctx["rv"], float)[None, :],
                ).as_matrix()
                corr = np.einsum("nij,jk->nik", rots, ctx["g0"])
            orientation = np.einsum("nij,njk->nik", corr, base)
            acc = np.einsum("nij,nj->ni", orientation, motion.a_ext[indices])
            acc[:, 2] -= STANDARD_GRAVITY
            return acc

        if prev is not None and next_ is not None:
            all_idx = np.arange(len(tt))
            acc = _world_acc(all_idx, idx)
            position, _ = integrate_motion(
                tt, acc,
                start_position=ctx["pos_a"],
                start_velocity=velocities[prev][1],
                end_position=ctx["pos_b"],
                end_velocity=velocities[next_][0],
            )
        elif next_ is not None:
            inside = [span for span in rest if span[0] >= a - 1e-5 and span[1] <= b + 1e-5]
            active_start = min(max(inside[-1][1] if inside else a, a), b)
            active = tt >= active_start - 1e-9
            if active.any():
                tt_act = tt[active]
                if len(tt_act) < 2:
                    pos_act = np.tile(ctx["pos_b"], (len(tt_act), 1))
                else:
                    acc = _world_acc(np.flatnonzero(active), idx[active])
                    pos_rev, _ = integrate_motion(
                        tt_act[-1] - tt_act[::-1], acc[::-1],
                        start_position=ctx["pos_b"],
                        start_velocity=-velocities[next_][0],
                        end_velocity=np.zeros(3),
                    )
                    pos_act = pos_rev[::-1]
                position[active] = pos_act
                if (~active).any():
                    position[~active] = pos_act[0]
            else:
                position[:] = ctx["pos_b"]
        elif prev is not None:
            inside = [span for span in rest if span[0] >= a - 1e-5 and span[1] <= b + 1e-5]
            rest_start = min(max(inside[0][0] if inside else b, a), b)
            active = tt <= rest_start + 1e-9
            if active.any():
                tt_act = tt[active]
                if len(tt_act) < 2:
                    pos_act = np.tile(ctx["pos_a"], (len(tt_act), 1))
                else:
                    acc = _world_acc(np.flatnonzero(active), idx[active])
                    pos_act, _ = integrate_motion(
                        tt_act, acc,
                        start_position=ctx["pos_a"],
                        start_velocity=velocities[prev][1],
                        end_velocity=np.zeros(3),
                    )
                position[active] = pos_act
                if (~active).any():
                    position[~active] = pos_act[-1]
            else:
                position[:] = ctx["pos_a"]
        result = (tt, position)
        gap_traj_cache[key] = result
        return result

    def _gap_position(prev: int | None, next_: int | None, t: float) -> np.ndarray:
        tt, pos = _gap_trajectory(prev, next_)
        if len(tt) == 1 or t <= tt[0]:
            return np.asarray(pos[0], float).copy()
        if t >= tt[-1]:
            return np.asarray(pos[-1], float).copy()
        return np.array([
            float(np.interp(t, tt, pos[:, j])) for j in range(3)
        ], float)

    omega_out, position_out = [], []
    box_sides_out, ratios_out, inertia_out, residual_out = [], [], [], []
    win_out = []
    q_out = np.empty((len(times), 4))
    for k, t in enumerate(times):
        wi = _window_at(float(t), windows)
        if wi >= 0:
            fr = _interp_window(frames[wi], float(t) - windows[wi][0])
            q_out[k] = fr["q"]
            omega_out.append(fr["omega"])
            position_out.append(fr["position"])
            box_sides_out.append(fr["box_sides"])
            ratios_out.append(fr["ratios"])
            inertia_out.append(fr["inertia"])
            residual_out.append(fr["residual"])
            win_out.append(wi)
            continue
        prev, next_ = _gap_neighbors(float(t), windows)
        ctx = _gap_context(prev, next_)
        span = ctx["b"] - ctx["a"]
        s = 0.0 if span <= 0.0 else float(np.clip((float(t) - ctx["a"]) / span, 0.0, 1.0))
        base = np.asarray(motion.orientation[idx_m_all[k]], float)
        q_out[k] = _quat_from_matrix(_correction(ctx, s) @ base)
        omega_out.append(np.asarray(motion.omega[idx_m_all[k]], float))
        position_out.append(_gap_position(prev, next_, float(t)))
        ib = int(idx_b_all[k])
        box_sides_out.append(np.asarray(bg.box_sides[ib], float))
        ratios_out.append(np.asarray(bg.ratios[ib], float))
        inertia_out.append(np.asarray(bg.inertia[ib], float))
        residual_out.append(float(bg.residual[ib]))
        win_out.append(-1)

    q_out = _hemisphere(q_out)
    return ReplayTimeline(
        t=times,
        q=q_out,
        omega=np.asarray(omega_out, float),
        position=np.asarray(position_out, float),
        box_sides=np.asarray(box_sides_out, float),
        ratios=np.asarray(ratios_out, float),
        inertia=np.asarray(inertia_out, float),
        residual=np.asarray(residual_out, float),
        t_start_s=float(t_start),
        t_end_s=float(t_end),
        fps=float(TIMELINE_FPS),
        max_frames=int(MAX_TIMELINE_FRAMES),
        window_index=np.asarray(win_out, dtype=int),
    )
