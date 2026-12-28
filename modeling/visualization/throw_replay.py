"""Pure visualization of host ``replay_report`` payloads (window 3D replay).

Consumes the report/payload dict contract produced by
``host.tensor_toss.experiment.replay_report.build_replay_report``.  No
physics, tracking, or host imports live here: only scene assembly/validation
and optional matplotlib rendering.  Old payloads lacking ``inertia`` /
``inertia_valid`` are tolerated with an explicit fallback note.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..geometry.mesh_builder import (
    BOX_FACES,
    _UNIT_CORNERS,
    build_morphing_box_frames,
    quat_to_rotmat,
)

# Visual display scale when an old payload has no ``box_scale_m`` (matches
# host's DEFAULT_BOX_MEAN_M display default; not a physical measurement).
DEFAULT_BOX_SCALE_M = 0.12
# Host viewer board dimensions: half-extents of the display sensor box, meters.
SENSOR_HALF_DIMS_M = (0.035, 0.022, 0.005)


@dataclass(frozen=True)
class SensorPose:
    """Sensor mounting relative to the body frame anchored at the CM."""

    sensor_id: int
    offset_body_m: np.ndarray
    rotation_sensor_to_body: np.ndarray


@dataclass(frozen=True)
class ReplayWindowScene:
    """Validated arrays for one replay window, ready for rendering."""

    window_index: int
    label: str
    t_s: np.ndarray
    position_cm_world_m: np.ndarray
    rotation_body_world: np.ndarray
    rotation_box_world: np.ndarray
    box_sides: np.ndarray
    box_sides_scaled: np.ndarray
    box_vertices_world_m: np.ndarray
    box_faces: np.ndarray
    inertia_body: np.ndarray | None
    inertia_valid: np.ndarray
    principal_moments: np.ndarray | None
    omega_body: np.ndarray
    residual: np.ndarray
    velocity0_world_m_s: np.ndarray
    anchor_kind: str
    anchor_span_s: tuple[float, float] | None
    box_scale_m: float
    box_scale_source: str
    sensor_poses: tuple[SensorPose, ...]
    sensor_positions_world_m: np.ndarray
    sensor_rotations_world: np.ndarray
    included: bool
    quality: str | None
    note: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return int(self.t_s.shape[0])


def _as_finite_array(value: Any, shape: tuple[int, ...] | None, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if shape is not None and arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _frame_series(frames: dict[str, Any], key: str, n: int,
                  tail_shape: tuple[int, ...]) -> np.ndarray:
    if key not in frames:
        raise ValueError(f"replay window frame is missing {key!r}")
    return _as_finite_array(frames[key], (n,) + tail_shape, key)


def list_replay_windows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Return lightweight descriptors for all replay windows in ``payload``."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    replay = payload.get("replay")
    if not isinstance(replay, dict):
        raise ValueError("payload is missing the 'replay' block")
    replay_windows = replay.get("windows")
    if not isinstance(replay_windows, list):
        raise ValueError("payload replay.windows must be a list")
    report = payload.get("report") if isinstance(payload.get("report"), dict) else {}
    report_windows = report.get("windows") if isinstance(report.get("windows"), list) else []

    entries = []
    for index, frames in enumerate(replay_windows):
        meta: dict[str, Any] = {}
        if index < len(report_windows) and isinstance(report_windows[index], dict):
            meta = report_windows[index]
        t = frames.get("t") if isinstance(frames, dict) else None
        entries.append({
            "index": index,
            "label": str(meta.get("label") or f"Window {index + 1}"),
            "included": bool(meta.get("included", True)),
            "start_s": meta.get("start_s"),
            "end_s": meta.get("end_s"),
            "duration_s": meta.get("duration_s"),
            "quality": meta.get("quality"),
            "anchor_kind": meta.get("anchor_kind"),
            "anchor_span_s": meta.get("anchor_span_s"),
            "release_velocity_m_s": meta.get("release_velocity_m_s"),
            "n_frames": len(t) if isinstance(t, list) else 0,
        })
    return entries


def default_window_index(payload: dict[str, Any]) -> int:
    """First included window index, else 0; error when there are no windows."""
    entries = list_replay_windows(payload)
    if not entries:
        raise ValueError("payload contains no replay windows")
    for entry in entries:
        if entry["included"]:
            return int(entry["index"])
    return 0


def _sensor_poses_from_report(report: dict[str, Any]) -> tuple[SensorPose, ...]:
    fit = report.get("fit") if isinstance(report.get("fit"), dict) else {}
    body = fit.get("body") if isinstance(fit.get("body"), dict) else {}
    positions_raw = body.get("sensor_positions_m")
    if positions_raw is None:
        return ()
    positions = _as_finite_array(positions_raw, None, "fit.body.sensor_positions_m")
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 1:
        raise ValueError("fit.body.sensor_positions_m must have shape (S, 3)")
    count = positions.shape[0]

    rotations_raw = body.get("sensor_rotations_C")
    if rotations_raw is None:
        rotations = np.tile(np.eye(3), (count, 1, 1))
    else:
        rotations = _as_finite_array(
            rotations_raw, (count, 3, 3), "fit.body.sensor_rotations_C",
        )

    cm_raw = body.get("cm_m")
    cm = (np.zeros(3) if cm_raw is None
          else _as_finite_array(cm_raw, (3,), "fit.body.cm_m"))

    ids_raw = body.get("sensor_ids")
    if ids_raw is None:
        sensor_ids = list(range(count))
    else:
        if not isinstance(ids_raw, (list, tuple)) or len(ids_raw) != count:
            raise ValueError("fit.body.sensor_ids count differs from sensor_positions_m")
        sensor_ids = [int(sid) for sid in ids_raw]

    poses = []
    for row in range(count):
        poses.append(SensorPose(
            sensor_id=sensor_ids[row],
            offset_body_m=np.asarray(positions[row] - cm, dtype=np.float64),
            # C_i maps body -> sensor, so sensor -> body is C_i.T.
            rotation_sensor_to_body=np.asarray(rotations[row].T, dtype=np.float64),
        ))
    return tuple(poses)


def _validate_window_index(count: int, window_index: int | None,
                          payload: dict[str, Any]) -> int:
    if window_index is None:
        return default_window_index(payload)
    if isinstance(window_index, bool) or not isinstance(window_index, (int, np.integer)):
        raise ValueError(f"window_index must be an integer, got {window_index!r}")
    index = int(window_index)
    if index < 0 or index >= count:
        raise ValueError(
            f"window_index {index} out of range for {count} replay window(s)",
        )
    return index


def _quaternion_matrices(quats: np.ndarray, name: str) -> np.ndarray:
    norms = np.linalg.norm(quats, axis=1)
    if np.any(norms < 1e-12):
        raise ValueError(f"{name} contains a zero-norm quaternion")
    return np.stack([quat_to_rotmat(row) for row in quats], axis=0)


def build_replay_scene(
    payload: dict[str, Any],
    window_index: int | None = None,
    box_scale_m: float | None = None,
) -> ReplayWindowScene:
    """Validate one replay window and assemble a renderable ``ReplayWindowScene``."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict")
    replay = payload.get("replay")
    report = payload.get("report")
    if not isinstance(replay, dict):
        raise ValueError("payload is missing the 'replay' block")
    if not isinstance(report, dict):
        raise ValueError("payload is missing the 'report' block")
    replay_windows = replay.get("windows")
    if not isinstance(replay_windows, list) or not replay_windows:
        raise ValueError("payload contains no replay windows")

    index = _validate_window_index(len(replay_windows), window_index, payload)
    frames = replay_windows[index]
    if not isinstance(frames, dict):
        raise ValueError(f"replay windows[{index}] must be a dict")

    if "t" not in frames:
        raise ValueError("replay window frame is missing 't'")
    t_s = _as_finite_array(frames["t"], None, "t")
    if t_s.ndim != 1 or t_s.shape[0] < 1:
        raise ValueError("t must be a non-empty 1D array")
    n = int(t_s.shape[0])

    q = _frame_series(frames, "q", n, (4,))
    box_q = _frame_series(frames, "box_q", n, (4,))
    position = _frame_series(frames, "position", n, (3,))
    box_sides = _frame_series(frames, "box_sides", n, (3,))
    if np.any(box_sides <= 0.0):
        raise ValueError("box_sides must be positive")
    omega = _frame_series(frames, "omega", n, (3,))
    residual = _frame_series(frames, "residual", n, ())
    omega_body = omega
    residual_arr = residual

    if box_scale_m is None:
        raw_scale = replay.get("box_scale_m")
        scale_source = str(replay.get("box_scale_source") or "default")
        scale = (DEFAULT_BOX_SCALE_M if raw_scale is None
                 else float(raw_scale))
    else:
        scale = float(box_scale_m)
        scale_source = "override"
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("box_scale_m must be positive and finite")

    rotation_body_world = _quaternion_matrices(q, "q")
    rotation_box_world = _quaternion_matrices(box_q, "box_q")
    box_sides_scaled = box_sides * scale
    vertices, faces, _edges, _axes, _s0, _s1 = build_morphing_box_frames(
        box_sides_scaled, box_q, positions_world=position,
    )

    inertia_body = None
    principal_moments = None
    raw_inertia = frames.get("inertia")
    raw_valid = frames.get("inertia_valid")
    if raw_inertia is None:
        inertia_valid = np.zeros(n, dtype=bool)
    else:
        inertia_body = _as_finite_array(
            raw_inertia, (n, 3, 3), "inertia",
        )
        principal_moments = np.linalg.eigvalsh(inertia_body)
        if raw_valid is None:
            inertia_valid = np.ones(n, dtype=bool)
        else:
            mask = np.asarray(raw_valid, dtype=bool)
            if mask.shape != (n,):
                raise ValueError(
                    f"inertia_valid must have shape ({n},), got {mask.shape}",
                )
            inertia_valid = mask.copy()

    report_windows = report.get("windows")
    meta: dict[str, Any] = {}
    if isinstance(report_windows, list) and index < len(report_windows):
        if isinstance(report_windows[index], dict):
            meta = report_windows[index]
    label = str(meta.get("label") or f"Window {index + 1}")
    velocity0 = _as_finite_array(
        meta.get("release_velocity_m_s", [0.0, 0.0, 0.0]),
        (3,), "release_velocity_m_s",
    )
    anchor_kind = str(meta.get("anchor_kind") or "unknown")
    raw_span = meta.get("anchor_span_s")
    if raw_span is None:
        anchor_span = None
    else:
        span = _as_finite_array(raw_span, (2,), "anchor_span_s")
        anchor_span = (float(span[0]), float(span[1]))
    included = bool(meta.get("included", True))
    quality = (None if meta.get("quality") is None
               else str(meta.get("quality")))
    note = str(meta.get("note") or "")

    sensor_poses = _sensor_poses_from_report(report)
    if sensor_poses:
        offsets = np.stack([pose.offset_body_m for pose in sensor_poses])
        sensor_to_body = np.stack(
            [pose.rotation_sensor_to_body for pose in sensor_poses],
        )
        sensor_positions = (
            position[:, None, :]
            + np.einsum("nij,sj->nsi", rotation_body_world, offsets)
        )
        sensor_rotations = np.einsum(
            "nij,sjk->nsik", rotation_body_world, sensor_to_body,
        )
    else:
        sensor_positions = np.zeros((n, 0, 3), dtype=np.float64)
        sensor_rotations = np.zeros((n, 0, 3, 3), dtype=np.float64)

    scene_meta: dict[str, Any] = {
        "report_title": report.get("title"),
        "source": report.get("source"),
        "window_index": index,
        "included": included,
        "quality": quality,
        "note": note,
        "sensor_ids": [pose.sensor_id for pose in sensor_poses],
    }
    return ReplayWindowScene(
        window_index=index,
        label=label,
        t_s=t_s.copy(),
        position_cm_world_m=position.copy(),
        rotation_body_world=rotation_body_world,
        rotation_box_world=rotation_box_world,
        box_sides=box_sides.copy(),
        box_sides_scaled=box_sides_scaled,
        box_vertices_world_m=vertices,
        box_faces=faces,
        inertia_body=inertia_body,
        inertia_valid=inertia_valid,
        principal_moments=principal_moments,
        omega_body=omega_body,
        residual=residual_arr,
        velocity0_world_m_s=velocity0,
        anchor_kind=anchor_kind,
        anchor_span_s=anchor_span,
        box_scale_m=float(scale),
        box_scale_source=scale_source,
        sensor_poses=sensor_poses,
        sensor_positions_world_m=sensor_positions,
        sensor_rotations_world=sensor_rotations,
        included=included,
        quality=quality,
        note=note,
        metadata=scene_meta,
    )


def _coerce_scene(
    scene_or_payload: ReplayWindowScene | dict[str, Any],
    window_index: int | None,
) -> ReplayWindowScene:
    if isinstance(scene_or_payload, ReplayWindowScene):
        return scene_or_payload
    if isinstance(scene_or_payload, dict):
        return build_replay_scene(scene_or_payload, window_index=window_index)
    raise TypeError(
        "expected ReplayWindowScene or payload dict, "
        f"got {type(scene_or_payload).__name__}",
    )


def _import_matplotlib():
    try:
        import matplotlib.pyplot as plt
        from matplotlib import animation
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise ImportError(
            "throw replay rendering requires optional dependency 'matplotlib'. "
            "Install it with `pip install matplotlib` (plus pillow for GIF)."
        ) from exc
    return plt, animation, Poly3DCollection


def _default_title(scene: ReplayWindowScene) -> str:
    report_title = scene.metadata.get("report_title")
    if report_title:
        return f"{report_title} · {scene.label}"
    return f"{scene.label} (#{scene.window_index})"


def _limits_from_scene(scene: ReplayWindowScene, show_v0: bool) -> dict[str, Any]:
    points = [
        scene.position_cm_world_m.reshape(-1, 3),
        scene.box_vertices_world_m.reshape(-1, 3),
    ]
    if scene.sensor_positions_world_m.size:
        points.append(scene.sensor_positions_world_m.reshape(-1, 3))
    core = np.vstack(points)
    core_min = core.min(axis=0)
    core_max = core.max(axis=0)
    core_span = float(np.max(core_max - core_min))
    if not math.isfinite(core_span) or core_span < 1e-6:
        core_span = 0.2

    v0 = scene.velocity0_world_m_s
    v0_norm = float(np.linalg.norm(v0))
    arrow_len = (0.32 * core_span) if (show_v0 and v0_norm > 1e-9) else 0.0
    arrow_tip = None
    if arrow_len > 0.0:
        arrow_tip = scene.position_cm_world_m[0] + (v0 / v0_norm) * arrow_len
        points.append(arrow_tip[None, :])

    all_pts = np.vstack(points)
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    span = hi - lo
    base = max(float(np.max(span)), 0.2)
    margin = 0.12 * base
    lo = lo - margin
    hi = hi + margin
    center = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo), 0.25 * base)
    lo = center - half
    hi = center + half
    return {
        "lo": lo,
        "hi": hi,
        "span": hi - lo,
        "base": base,
        "v0_norm": v0_norm,
        "v0_arrow_len": arrow_len,
        "v0_arrow_tip": arrow_tip,
    }


def _build_replay_figure(
    scene: ReplayWindowScene,
    title: str | None,
    show_v0: bool,
    *,
    plt,
    Poly3DCollection,
):
    t = scene.t_s
    n = scene.n_frames
    geo = _limits_from_scene(scene, show_v0)
    lo, hi, base = geo["lo"], geo["hi"], geo["base"]

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(
        4, 2, width_ratios=[1.5, 1.0], hspace=0.55, wspace=0.22,
    )
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_w = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, 1])
    ax_p = fig.add_subplot(gs[2, 1])
    ax_r = fig.add_subplot(gs[3, 1])
    side_axes = (ax_w, ax_b, ax_p, ax_r)

    # --- 3D scene: trajectory, floor, axes, gravity, v0 ---
    pos = scene.position_cm_world_m
    ax3d.plot(
        pos[:, 0], pos[:, 1], pos[:, 2],
        color="#94a3b8", lw=1.2, alpha=0.75, label="CM arc",
    )
    (trail,) = ax3d.plot([], [], [], color="#0f766e", lw=2.2, label="trail")

    floor_z = float(lo[2])
    for frac in np.linspace(0.0, 1.0, 5):
        x = float(lo[0] + frac * (hi[0] - lo[0]))
        y = float(lo[1] + frac * (hi[1] - lo[1]))
        ax3d.plot(
            [x, x], [lo[1], hi[1]], [floor_z, floor_z],
            color="#cbd5e1", lw=0.6, alpha=0.8,
        )
        ax3d.plot(
            [lo[0], hi[0]], [y, y], [floor_z, floor_z],
            color="#cbd5e1", lw=0.6, alpha=0.8,
        )

    axis_len = 0.24 * base
    for ax_i, color, name in zip(
        range(3), ("#ef4444", "#22c55e", "#3b82f6"), ("X", "Y", "Z"),
    ):
        tip = np.zeros(3)
        tip[ax_i] = axis_len
        ax3d.plot(
            [0.0, tip[0]], [0.0, tip[1]], [0.0, tip[2]],
            color=color, lw=1.6,
        )
        ax3d.text(tip[0], tip[1], tip[2], name, color=color, fontsize=8)

    # Gravity arrow (down -Z) in a corner of the box.
    gx = float(lo[0] + 0.12 * (hi[0] - lo[0]))
    gy = float(lo[1] + 0.12 * (hi[1] - lo[1]))
    gz = float(hi[2] - 0.08 * (hi[2] - lo[2]))
    glen = 0.25 * float(hi[2] - lo[2])
    ax3d.quiver(
        gx, gy, gz, 0.0, 0.0, -glen,
        color="#64748b", linewidth=1.2, arrow_length_ratio=0.25,
    )
    ax3d.text(gx, gy, gz - glen, "g", color="#64748b", fontsize=8)

    if show_v0 and geo["v0_arrow_len"] > 0.0:
        p0 = pos[0]
        unit = scene.velocity0_world_m_s / geo["v0_norm"]
        tip = p0 + unit * geo["v0_arrow_len"]
        ax3d.plot(
            [p0[0], tip[0]], [p0[1], tip[1]], [p0[2], tip[2]],
            color="#dc2626", lw=2.2,
        )
        ax3d.text(
            tip[0], tip[1], tip[2],
            "v0" if scene.anchor_kind != "none" else "v0 (cond.)",
            color="#dc2626", fontsize=9,
        )

    def _box_polys(k: int) -> list[np.ndarray]:
        v = scene.box_vertices_world_m[k]
        return [v[tri] for tri in scene.box_faces]

    poly = Poly3DCollection(
        _box_polys(0), alpha=0.36, facecolor="#0284c7",
        edgecolor="#0f172a", linewidths=0.7,
    )
    ax3d.add_collection3d(poly)

    # Sensor display boxes with actual offsets/orientations.
    sensor_half = np.asarray(SENSOR_HALF_DIMS_M, dtype=np.float64)
    sensor_corners = _UNIT_CORNERS * (2.0 * sensor_half)[None, :]
    sensor_colors = (
        (42 / 255.0, 157 / 255.0, 143 / 255.0),
        (238 / 255.0, 138 / 255.0, 78 / 255.0),
        (143 / 255.0, 108 / 255.0, 214 / 255.0),
        (214 / 255.0, 190 / 255.0, 92 / 255.0),
    )

    def _sensor_vertices(k: int, s: int) -> np.ndarray:
        rot = scene.sensor_rotations_world[k, s]
        center = scene.sensor_positions_world_m[k, s]
        return sensor_corners @ rot.T + center[None, :]

    sensor_polys = []
    sensor_labels = []
    for s, pose in enumerate(scene.sensor_poses):
        color = sensor_colors[s % len(sensor_colors)]
        verts0 = _sensor_vertices(0, s)
        spoly = Poly3DCollection(
            [verts0[tri] for tri in BOX_FACES],
            alpha=0.9, facecolor=color, edgecolor="#0b1014",
            linewidths=0.4,
        )
        ax3d.add_collection3d(spoly)
        sensor_polys.append(spoly)
        center0 = scene.sensor_positions_world_m[0, s]
        label = ax3d.text(
            center0[0], center0[1], center0[2], f"S{pose.sensor_id}",
            color="#111827", fontsize=8, fontweight="bold",
        )
        sensor_labels.append(label)

    ax3d.set_xlim(float(lo[0]), float(hi[0]))
    ax3d.set_ylim(float(lo[1]), float(hi[1]))
    ax3d.set_zlim(float(lo[2]), float(hi[2]))
    ax3d.set_box_aspect(tuple(float(x) for x in geo["span"]))
    ax3d.set_xlabel("X", fontsize=8)
    ax3d.set_ylabel("Y", fontsize=8)
    ax3d.set_zlabel("Z", fontsize=8)
    ax3d.view_init(elev=22, azim=-58)
    ax3d.set_title(title or _default_title(scene), fontsize=11)
    ax3d.legend(loc="upper right", fontsize=7)

    # --- Side plots ---
    omega_norm = np.linalg.norm(scene.omega_body, axis=1)
    ax_w.plot(t, omega_norm, color="#0284c7", lw=1.4)
    ax_w.set_ylabel("|ω|\nrad/s", fontsize=8)
    ax_w.grid(alpha=0.25)

    sides = scene.box_sides
    for j, color, name in zip(
        range(3), ("#dc2626", "#16a34a", "#2563eb"), ("a", "b", "c"),
    ):
        ax_b.plot(t, sides[:, j], color=color, lw=1.2, label=name)
    ax_b.set_ylabel("sides\n(V=1)", fontsize=8)
    ax_b.legend(loc="upper right", fontsize=7, ncol=3)
    ax_b.grid(alpha=0.25)

    if scene.principal_moments is None:
        ax_p.text(
            0.5, 0.5,
            "inertia missing in payload\n(no principal moments / valid mask)",
            transform=ax_p.transAxes, ha="center", va="center",
            fontsize=8, color="#b45309",
        )
        ax_p.set_ylabel("I/tr(I)", fontsize=8)
    else:
        moments = scene.principal_moments
        trace = np.trace(scene.inertia_body, axis1=1, axis2=2)
        normalized = np.divide(
            moments, trace[:, None],
            out=np.full_like(moments, np.nan),
            where=np.abs(trace)[:, None] > 1e-15,
        )
        for j, color, name in zip(
            range(3), ("#d97706", "#7c3aed", "#0891b2"),
            ("I1", "I2", "I3"),
        ):
            ax_p.plot(t, normalized[:, j], color=color, lw=1.2, label=name)
        invalid = ~scene.inertia_valid
        if invalid.any():
            for j in range(3):
                ax_p.scatter(
                    t[invalid], normalized[invalid, j],
                    color="#ef4444", marker="x", s=18, zorder=5,
                    label="invalid" if j == 0 else None,
                )
            if n > 1:
                half_dt = 0.5 * float(np.median(np.diff(t)))
            else:
                half_dt = 0.05
            for k in np.flatnonzero(invalid):
                ax_p.axvspan(
                    float(t[k] - half_dt), float(t[k] + half_dt),
                    color="#ef4444", alpha=0.10, linewidth=0.0,
                )
        ax_p.set_ylabel("I/tr(I)", fontsize=8)
        ax_p.legend(loc="upper right", fontsize=7, ncol=4)
    ax_p.grid(alpha=0.25)

    ax_r.plot(t, scene.residual, color="#7c3aed", lw=1.3)
    ax_r.set_ylabel("residual", fontsize=8)
    ax_r.set_xlabel("t (s)", fontsize=8)
    ax_r.grid(alpha=0.25)

    if n > 1:
        t_lo, t_hi = float(t[0]), float(t[-1])
        pad = 0.02 * max(t_hi - t_lo, 1e-6)
    else:
        t_lo, t_hi = float(t[0]), float(t[0] + 0.1)
        pad = 0.05
    for axis in side_axes:
        axis.set_xlim(t_lo - pad, t_hi + pad)

    cursors = [
        axis.axvline(t[0], color="#111827", lw=1.0, alpha=0.7)
        for axis in side_axes
    ]

    hud = ax3d.text2D(
        0.01, 0.98, "", transform=ax3d.transAxes,
        va="top", ha="left", fontsize=8, family="monospace",
        bbox={"boxstyle": "round", "facecolor": "white",
              "alpha": 0.78, "edgecolor": "none"},
    )

    n_invalid = int(np.sum(~scene.inertia_valid))
    v0_norm = geo["v0_norm"]
    anchor_txt = scene.anchor_kind
    if scene.anchor_kind == "none":
        anchor_txt += " (CONDITIONAL)"
    if scene.anchor_span_s is not None:
        anchor_txt += (
            f" span={scene.anchor_span_s[0]:.2f}–{scene.anchor_span_s[1]:.2f}s"
        )
    if scene.inertia_body is None:
        inertia_line = "inertia: missing in payload — fallback (no I(t))"
    else:
        inertia_line = f"invalid inertia frames: {n_invalid}/{n}"

    def _update(k: int) -> None:
        k = int(k)
        poly.set_verts(_box_polys(k))
        trail.set_data(pos[:k + 1, 0], pos[:k + 1, 1])
        trail.set_3d_properties(pos[:k + 1, 2])

        for s, spoly in enumerate(sensor_polys):
            verts = _sensor_vertices(k, s)
            spoly.set_verts([verts[tri] for tri in BOX_FACES])
            center = scene.sensor_positions_world_m[k, s]
            label = sensor_labels[s]
            if hasattr(label, "set_position_3d"):
                label.set_position_3d(
                    (float(center[0]), float(center[1]), float(center[2])),
                )
            else:  # pragma: no cover - older matplotlib fallback
                label.set_position((float(center[0]), float(center[1])))
                label.set_3d_properties(float(center[2]))

        tk = float(t[k])
        for cursor in cursors:
            cursor.set_xdata([tk, tk])

        if scene.box_scale_source == "passport":
            dims = scene.box_sides_scaled[k]
            box_line = (
                f"box = {dims[0]:.3f} × {dims[1]:.3f} × {dims[2]:.3f} m "
                f"[scale={scene.box_scale_m:.3f} m, {scene.box_scale_source}]"
            )
        else:
            dims = scene.box_sides[k]
            box_line = (
                f"box = {dims[0]:.3f} × {dims[1]:.3f} × {dims[2]:.3f} rel (V=1) "
                f"[box_scale={scene.box_scale_m:.3f} m, "
                f"source={scene.box_scale_source}; conditional]"
            )
        hud.set_text(
            "\n".join([
                f"t = {tk:.3f} s   |ω| = {float(omega_norm[k]):.2f} rad/s",
                f"v0 = {v0_norm:.3f} m/s   anchor={anchor_txt}",
                box_line,
                f"{scene.label} | quality={scene.quality or 'n/a'} | "
                f"included={scene.included}",
                inertia_line,
            ]),
        )

    _update(0)
    return fig, _update


def _validate_animation_output(output_path: str | Path) -> str:
    suffix = Path(output_path).suffix.lower()
    if suffix not in (".gif", ".mp4"):
        raise ValueError(
            f"Unsupported animation format {suffix!r}; use '.gif' or '.mp4'",
        )
    return suffix


def _save_animation(anim, output_path: str | Path, fps: int) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".gif":
        try:
            anim.save(str(out), writer="pillow", fps=fps)
        except ImportError as exc:
            raise RuntimeError(
                "GIF export requires pillow; install it with `pip install pillow`",
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"failed to save GIF {out}: {exc}") from exc
    elif suffix == ".mp4":
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "MP4 export requires ffmpeg on PATH; install ffmpeg or use .gif",
            )
        try:
            anim.save(str(out), writer="ffmpeg", fps=fps)
        except Exception as exc:
            raise RuntimeError(f"ffmpeg failed saving MP4 {out}: {exc}") from exc
    else:  # pragma: no cover - validated earlier
        raise ValueError(f"Unsupported animation format {suffix!r}")


def render_throw_replay(
    scene_or_payload: ReplayWindowScene | dict[str, Any],
    window_index: int | None = None,
    output_path: str | Path | None = None,
    fps: int = 30,
    stride: int = 1,
    show: bool = False,
    title: str | None = None,
    show_v0: bool = True,
):
    """Render a synchronized 3D replay animation; return matplotlib ``FuncAnimation``.

    When ``output_path`` is given and ``show=False`` the figure is closed after
    saving to avoid leaking matplotlib figures; the returned animation object
    is still returned for callers that only inspect/keep it (it is no longer
    attached to an open window).
    """
    if not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError("fps must be positive and finite")
    stride = int(stride)
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if output_path is not None:
        _validate_animation_output(output_path)
    scene = _coerce_scene(scene_or_payload, window_index)
    plt, animation, Poly3DCollection = _import_matplotlib()
    fig, update = _build_replay_figure(
        scene, title, show_v0, plt=plt, Poly3DCollection=Poly3DCollection,
    )
    indices = np.arange(0, scene.n_frames, stride, dtype=int)
    if indices.size == 0:
        indices = np.array([0], dtype=int)

    def _frame(anim_index: int) -> tuple:
        update(int(indices[anim_index]))
        return ()

    anim = animation.FuncAnimation(
        fig, _frame, frames=int(indices.size),
        interval=1000.0 / float(fps), blit=False, repeat=True,
    )
    if output_path is not None:
        _save_animation(anim, output_path, int(fps))
    if show:
        plt.show()
    elif output_path is not None:
        plt.close(fig)
    return anim


def save_throw_still(
    scene_or_payload: ReplayWindowScene | dict[str, Any],
    frame_index: int,
    output_path: str | Path,
    *,
    window_index: int | None = None,
    title: str | None = None,
    show_v0: bool = True,
    dpi: int = 130,
) -> Path:
    """Save one replay frame as a PNG (or other matplotlib image) without a display."""
    scene = _coerce_scene(scene_or_payload, window_index)
    if isinstance(frame_index, bool) or not isinstance(frame_index, (int, np.integer)):
        raise ValueError("frame_index must be an integer")
    k = int(frame_index)
    if k < 0 or k >= scene.n_frames:
        raise ValueError(
            f"frame_index {k} out of range for {scene.n_frames} frame(s)",
        )
    plt, _animation, Poly3DCollection = _import_matplotlib()
    fig, update = _build_replay_figure(
        scene, title, show_v0, plt=plt, Poly3DCollection=Poly3DCollection,
    )
    update(k)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(str(out), dpi=int(dpi), bbox_inches="tight")
    finally:
        plt.close(fig)
    return out
