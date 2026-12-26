"""Optional matplotlib 3D morphing playback, v0 arrow, and multi-throw arc overlay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..schemas import CampaignScene, FlightScene


def render_morph_animation(
    scene: FlightScene,
    *,
    output_path: str | Path | None = None,
    fps: int = 30,
    stride: int = 1,
    title: str = "Flight Inertia Morphing Playback",
    show_v0_arrow: bool = True,
    show: bool = False,
) -> Any:
    """Render synchronized 3D morphing box + omega / accel / residual / box-size animation.

    Requires optional dependency ``matplotlib``. Supports MP4 (via ffmpeg) and GIF
    (via pillow) export when ``output_path`` is supplied. Draws the launch ``v0`` vector
    arrow automatically when present in ``scene.metadata``.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib import animation
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise ImportError(
            "render_morph_animation requires optional dependency 'matplotlib'. "
            "Install it with `pip install matplotlib` (and pillow/ffmpeg for export)."
        ) from exc

    frame_indices = np.arange(0, scene.t_s.size, max(1, int(stride)), dtype=int)
    t = scene.t_s

    centers = np.mean(scene.vertices, axis=1)
    min_pt = np.min(scene.vertices, axis=(0, 1))
    max_pt = np.max(scene.vertices, axis=(0, 1))
    mid = 0.5 * (min_pt + max_pt)
    half_span = max(float(np.max(max_pt - min_pt)) * 0.65, 0.5)

    fig = plt.figure(figsize=(13.0, 7.5))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.35, 1.0], hspace=0.45, wspace=0.25)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_w = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1])
    ax_r = fig.add_subplot(gs[2, 1])
    ax_b = fig.add_subplot(gs[3, 1])

    ax_w.plot(t, scene.omega_body[:, 0], label="wx", lw=1.2)
    ax_w.plot(t, scene.omega_body[:, 1], label="wy", lw=1.2)
    ax_w.plot(t, scene.omega_body[:, 2], label="wz", lw=1.2)
    ax_w.set_ylabel("omega\n(rad/s)", fontsize=8)
    ax_w.legend(loc="upper right", fontsize=7, ncol=3)
    ax_w.grid(alpha=0.25)

    ax_a.plot(t, np.linalg.norm(scene.accel_0, axis=1), color="#d97706", lw=1.3, label="||a0||")
    ax_a.set_ylabel("accel\n(m/s^2)", fontsize=8)
    ax_a.legend(loc="upper right", fontsize=7)
    ax_a.grid(alpha=0.25)

    ax_r.plot(t, scene.const_residuals, "--", color="#ef4444", lw=1.2, label="const_I")
    ax_r.plot(t, scene.tv_residuals, color="#10b981", lw=1.3, label="var_I(t)")
    ax_r.set_ylabel("residual", fontsize=8)
    ax_r.legend(loc="upper right", fontsize=7, ncol=2)
    ax_r.grid(alpha=0.25)

    dim_unit = "m" if scene.scale_mode == "mass_kg" else "rel"
    ax_b.plot(t, scene.box_dims[:, 0], label="a", lw=1.3)
    ax_b.plot(t, scene.box_dims[:, 1], label="b", lw=1.3)
    ax_b.plot(t, scene.box_dims[:, 2], label="c", lw=1.3)
    ax_b.set_ylabel(f"box\n({dim_unit})", fontsize=8)
    ax_b.set_xlabel("time (s)", fontsize=8)
    ax_b.legend(loc="upper right", fontsize=7, ncol=3)
    ax_b.grid(alpha=0.25)

    cursors = [ax.axvline(t[0], color="#111827", lw=1.0, alpha=0.7) for ax in (ax_w, ax_a, ax_r, ax_b)]

    ax3d.set_xlim(mid[0] - half_span, mid[0] + half_span)
    ax3d.set_ylim(mid[1] - half_span, mid[1] + half_span)
    ax3d.set_zlim(mid[2] - half_span, mid[2] + half_span)
    ax3d.set_box_aspect((1, 1, 1))
    throw_label = scene.metadata.get("throw_id")
    ax3d.set_title(f"{title} ({throw_label})" if throw_label else title, fontsize=11)

    # Optional COM trajectory arc + v0 arrow
    if float(np.max(np.linalg.norm(centers - centers[0], axis=1))) > 1e-4:
        ax3d.plot(centers[:, 0], centers[:, 1], centers[:, 2], color="#64748b", lw=1.2, alpha=0.75, label="arc")
    if show_v0_arrow and "v0_world" in scene.metadata:
        r0 = np.asarray(scene.metadata.get("r0_world", centers[0]), dtype=np.float64)
        v0 = np.asarray(scene.metadata["v0_world"], dtype=np.float64)
        v_norm = float(np.linalg.norm(v0))
        if v_norm > 1e-6:
            arrow_scale = (0.45 * half_span) / v_norm
            ax3d.quiver(
                r0[0], r0[1], r0[2],
                v0[0] * arrow_scale, v0[1] * arrow_scale, v0[2] * arrow_scale,
                color="#dc2626", lw=2.0, label="v0",
            )

    def _face_polys(k: int) -> list[np.ndarray]:
        v = scene.vertices[k]
        return [v[tri] for tri in scene.faces]

    poly = Poly3DCollection(_face_polys(0), alpha=0.38, facecolor="#0284c7", edgecolor="#0f172a", linewidths=0.7)
    ax3d.add_collection3d(poly)

    axis_colors = ("#ef4444", "#22c55e", "#3b82f6")
    axis_lines = []
    for c in axis_colors:
        (ln,) = ax3d.plot([0, 0], [0, 0], [0, 0], color=c, lw=2.2)
        axis_lines.append(ln)

    (s0_pt,) = ax3d.plot([], [], [], "o", color="#f59e0b", markersize=7, label="sensor 0")
    (s1_pt,) = ax3d.plot([], [], [], "s", color="#ec4899", markersize=7, label="sensor 1")
    ax3d.legend(loc="upper left", fontsize=8)

    status_txt = ax3d.text2D(0.02, 0.02, "", transform=ax3d.transAxes, fontsize=8)
    axis_len = min(half_span * 0.55, max(float(np.max(scene.box_dims)) * 0.9, 0.25))

    def _update(anim_idx: int) -> list[Any]:
        k = int(frame_indices[anim_idx])
        poly.set_verts(_face_polys(k))
        center = centers[k]
        for i, ln in enumerate(axis_lines):
            tip = center + scene.principal_axes_world[k, :, i] * axis_len
            ln.set_data([center[0], tip[0]], [center[1], tip[1]])
            ln.set_3d_properties([center[2], tip[2]])

        s0 = scene.sensor_0_pos_world[k]
        s1 = scene.sensor_1_pos_world[k]
        s0_pt.set_data([s0[0]], [s0[1]])
        s0_pt.set_3d_properties([s0[2]])
        s1_pt.set_data([s1[0]], [s1[1]])
        s1_pt.set_3d_properties([s1[2]])

        tk = float(t[k])
        for cur in cursors:
            cur.set_xdata([tk, tk])

        feas = "ok" if bool(scene.is_feasible[k]) else "projected"
        status_txt.set_text(
            f"t={tk:.3f}s | (a,b,c)=({scene.box_dims[k,0]:.3f}, {scene.box_dims[k,1]:.3f}, "
            f"{scene.box_dims[k,2]:.3f}) {dim_unit} | box:{feas}"
        )
        return [poly, s0_pt, s1_pt, status_txt, *axis_lines, *cursors]

    anim = animation.FuncAnimation(
        fig,
        _update,
        frames=len(frame_indices),
        interval=1000.0 / max(1, fps),
        blit=False,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        if suffix == ".gif":
            anim.save(str(out), writer="pillow", fps=fps)
        elif suffix == ".mp4":
            anim.save(str(out), writer="ffmpeg", fps=fps)
        else:
            raise ValueError(f"Unsupported animation format '{suffix}'. Use '.mp4' or '.gif'.")

    if show:
        plt.show()
    return anim


def render_campaign_overlay(
    campaign_scene: CampaignScene,
    *,
    throw_index: int | None = None,
    output_path: str | Path | None = None,
    title: str = "Multi-Throw Campaign Trajectory Overlay",
    show: bool = False,
) -> Any:
    """Plot all throws' 3D arcs, launch ``v0`` arrows, and impact markers in one frame."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "render_campaign_overlay requires optional dependency 'matplotlib'."
        ) from exc

    fig = plt.figure(figsize=(9.5, 7.2))
    ax = fig.add_subplot(111, projection="3d")

    palette = ("#0284c7", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2")
    all_pts = [arr for arr in campaign_scene.arcs_world if arr.size > 0]
    if all_pts:
        cat = np.vstack(all_pts)
        mid = 0.5 * (np.min(cat, axis=0) + np.max(cat, axis=0))
        span = max(float(np.max(np.ptp(cat, axis=0))), 0.5)
    else:
        mid = np.zeros(3, dtype=np.float64)
        span = 1.0

    for idx, arc in enumerate(campaign_scene.arcs_world):
        if arc.size == 0:
            continue
        is_hi = throw_index is None or int(throw_index) == idx
        color = palette[idx % len(palette)]
        lbl = f"{campaign_scene.throw_ids[idx]} ({campaign_scene.statuses[idx]})"
        ax.plot(
            arc[:, 0],
            arc[:, 1],
            arc[:, 2],
            color=color,
            lw=2.4 if is_hi else 1.1,
            alpha=0.95 if is_hi else 0.30,
            label=lbl,
        )
        r0 = campaign_scene.r0_markers[idx]
        v0 = campaign_scene.v0_vectors[idx]
        imp = campaign_scene.impact_markers[idx]
        ax.scatter([r0[0]], [r0[1]], [r0[2]], color=color, marker="o", s=38 if is_hi else 20)
        ax.scatter([imp[0]], [imp[1]], [imp[2]], color=color, marker="x", s=55 if is_hi else 24)
        vn = float(np.linalg.norm(v0))
        if vn > 1e-6 and is_hi:
            s = (0.14 * span) / vn
            ax.quiver(
                r0[0],
                r0[1],
                r0[2],
                v0[0] * s,
                v0[1] * s,
                v0[2] * s,
                color=color,
                lw=1.6,
                arrow_length_ratio=0.18,
            )

    half = 0.55 * span
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"{title} [{campaign_scene.origin_mode}]")
    if all_pts:
        ax.legend(loc="upper left", fontsize=7, ncol=2 if len(campaign_scene.arcs_world) > 10 else 1)
    else:
        ax.text2D(0.5, 0.5, "No free-fall throws detected in CSV", transform=ax.transAxes, ha="center", va="center")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out), dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    return fig


def render_campaign_adventure_animation(
    campaign_scene: CampaignScene,
    *,
    output_path: str | Path | None = None,
    fps: int = 24,
    stride: int = 2,
    assumed_vx_m_s: float | None = None,
    assumed_vy_m_s: float = 0.0,
    z0_m: float = 0.0,
    gravity_m_s2: float = 9.80665,
    box_visual_scale: float = 0.35,
    min_visual_thickness: float = 0.0,
    title: str = "Full Multi-Throw Adventure",
    show: bool = False,
) -> Any:
    """Animate ALL throws sequentially in one video/GIF with rotating/morphing 3D box.

    When real horizontal launch coordinates are unknown, pass ``assumed_vx_m_s``
    (e.g. ``1.8``) to visualize each throw along a symmetric parabolic arc starting
    at height ``z0_m`` with exact measured flight duration ``T`` and real gyro rotation.
    The HUD explicitly labels the horizontal drift as assumed.

    Setting ``min_visual_thickness`` (e.g. ``0.08``) keeps projected thin-lamina
    boxes (where true ``c == 0``) visibly 3D without altering the numeric readout.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib import animation
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise ImportError(
            "render_campaign_adventure_animation requires optional dependency 'matplotlib'. "
            "Install it with `pip install matplotlib` (and pillow/ffmpeg for export)."
        ) from exc

    from ..geometry.mesh_builder import _UNIT_CORNERS

    if not campaign_scene.throw_scenes:
        raise ValueError(
            "CampaignScene contains no throws to animate. "
            "Check that your CSV overlaps across both sensors and contains free-fall samples "
            "(||a|| dropping below flight_accel_threshold_m_s2)."
        )

    palette = ("#0284c7", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2")
    entries: list[dict[str, Any]] = []
    frame_map: list[tuple[int, int]] = []
    all_positions: list[np.ndarray] = []

    for t_idx, sc in enumerate(campaign_scene.throw_scenes):
        n = sc.t_s.size
        if n < 2:
            continue
        t_local = sc.t_s - float(sc.t_s[0])
        T = max(float(t_local[-1]), 1e-3)

        if assumed_vx_m_s is not None:
            vx = float(assumed_vx_m_s)
            vy = float(assumed_vy_m_s)
            vz0 = 0.5 * float(gravity_m_s2) * T
            pos = np.column_stack(
                [
                    vx * t_local,
                    vy * t_local,
                    float(z0_m) + vz0 * t_local - 0.5 * float(gravity_m_s2) * (t_local ** 2),
                ]
            )
            pos_label = f"assumed vx={vx:.1f} m/s"
        else:
            pos = np.mean(sc.vertices, axis=1)
            pos_label = "scene coordinates"

        # Normalize visual box size so it stays legible along multi-meter arcs
        true_dims = sc.box_dims.copy()
        max_d = max(float(np.max(true_dims)), 1e-6)
        vis_dims = true_dims * (float(box_visual_scale) / max_d)
        if min_visual_thickness > 0.0:
            vis_dims = np.maximum(vis_dims, float(min_visual_thickness) * float(box_visual_scale))

        verts = np.empty((n, 8, 3), dtype=np.float64)
        for k in range(n):
            R_wp = sc.principal_axes_world[k]
            verts[k] = (_UNIT_CORNERS * vis_dims[k][None, :]) @ R_wp.T + pos[k][None, :]

        entries.append(
            {
                "throw_id": campaign_scene.throw_ids[t_idx],
                "status": campaign_scene.statuses[t_idx],
                "color": palette[t_idx % len(palette)],
                "t_local": t_local,
                "T": T,
                "pos": pos,
                "verts": verts,
                "faces": sc.faces,
                "axes": sc.principal_axes_world,
                "true_dims": true_dims,
                "omega_norm": np.linalg.norm(sc.omega_body, axis=1),
                "is_feasible": sc.is_feasible,
                "pos_label": pos_label,
                "v0_world": np.asarray(sc.metadata.get("v0_world", [0.0, 0.0, 0.0]), dtype=np.float64),
                "anchor_mode": str(sc.metadata.get("anchor_mode", "scene")),
            }
        )
        all_positions.append(pos)
        step = max(1, int(stride))
        for k in range(0, n, step):
            frame_map.append((len(entries) - 1, k))

    if not frame_map:
        raise ValueError("No valid throw frames available to animate.")

    cat = np.vstack(all_positions)
    min_p = np.min(cat, axis=0) - float(box_visual_scale) * 0.8
    max_p = np.max(cat, axis=0) + float(box_visual_scale) * 0.8
    mid = 0.5 * (min_p + max_p)
    half = max(float(np.max(max_p - min_p)) * 0.55, 0.6)

    fig = plt.figure(figsize=(11.5, 6.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], hspace=0.38, wspace=0.22)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_w = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[1, 1])

    ax3d.set_xlim(mid[0] - half, mid[0] + half)
    ax3d.set_ylim(mid[1] - half, mid[1] + half)
    ax3d.set_zlim(mid[2] - half, mid[2] + half)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    hdr = title if assumed_vx_m_s is None else f"{title} ({entries[0]['pos_label']})"
    ax3d.set_title(hdr, fontsize=10.5)

    e0 = entries[0]
    (full_arc,) = ax3d.plot(
        e0["pos"][:, 0], e0["pos"][:, 1], e0["pos"][:, 2], color=e0["color"], lw=1.2, alpha=0.35
    )
    (trail_line,) = ax3d.plot([], [], [], color=e0["color"], lw=2.3, alpha=0.95)
    poly = Poly3DCollection(
        [e0["verts"][0][tri] for tri in e0["faces"]],
        alpha=0.52,
        facecolor=e0["color"],
        edgecolor="#0f172a",
        linewidths=0.75,
    )
    ax3d.add_collection3d(poly)

    axis_colors = ("#ef4444", "#22c55e", "#3b82f6")
    axis_lines = [ax3d.plot([0, 0], [0, 0], [0, 0], color=c, lw=2.0)[0] for c in axis_colors]
    axis_len = float(box_visual_scale) * 0.85
    hud = ax3d.text2D(0.02, 0.02, "", transform=ax3d.transAxes, fontsize=8.5)

    (w_line,) = ax_w.plot(e0["t_local"], e0["omega_norm"], color="#0f172a", lw=1.4)
    w_cur = ax_w.axvline(0.0, color="#ef4444", lw=1.1)
    ax_w.set_ylabel("||omega||\n(rad/s)", fontsize=8)
    ax_w.grid(alpha=0.25)

    (ba_line,) = ax_b.plot(e0["t_local"], e0["true_dims"][:, 0], label="a", lw=1.3)
    (bb_line,) = ax_b.plot(e0["t_local"], e0["true_dims"][:, 1], label="b", lw=1.3)
    (bc_line,) = ax_b.plot(e0["t_local"], e0["true_dims"][:, 2], label="c", lw=1.3)
    b_cur = ax_b.axvline(0.0, color="#ef4444", lw=1.1)
    ax_b.set_ylabel("box (rel)", fontsize=8)
    ax_b.set_xlabel("throw time (s)", fontsize=8)
    ax_b.legend(loc="upper right", fontsize=7, ncol=3)
    ax_b.grid(alpha=0.25)

    active_throw = [-1]

    def _update(anim_i: int) -> list[Any]:
        e_idx, k = frame_map[anim_i]
        e = entries[e_idx]
        if active_throw[0] != e_idx:
            active_throw[0] = e_idx
            full_arc.set_data(e["pos"][:, 0], e["pos"][:, 1])
            full_arc.set_3d_properties(e["pos"][:, 2])
            full_arc.set_color(e["color"])
            trail_line.set_color(e["color"])
            poly.set_facecolor(e["color"])

            w_line.set_data(e["t_local"], e["omega_norm"])
            ax_w.set_xlim(0.0, e["T"])
            ax_w.set_ylim(0.0, max(float(np.max(e["omega_norm"])) * 1.15, 0.5))

            ba_line.set_data(e["t_local"], e["true_dims"][:, 0])
            bb_line.set_data(e["t_local"], e["true_dims"][:, 1])
            bc_line.set_data(e["t_local"], e["true_dims"][:, 2])
            ax_b.set_xlim(0.0, e["T"])
            ax_b.set_ylim(0.0, max(float(np.max(e["true_dims"])) * 1.15, 0.2))

        p_k = e["pos"][k]
        trail_line.set_data(e["pos"][: k + 1, 0], e["pos"][: k + 1, 1])
        trail_line.set_3d_properties(e["pos"][: k + 1, 2])
        poly.set_verts([e["verts"][k][tri] for tri in e["faces"]])

        for i, ln in enumerate(axis_lines):
            tip = p_k + e["axes"][k, :, i] * axis_len
            ln.set_data([p_k[0], tip[0]], [p_k[1], tip[1]])
            ln.set_3d_properties([p_k[2], tip[2]])

        tk = float(e["t_local"][k])
        w_cur.set_xdata([tk, tk])
        b_cur.set_xdata([tk, tk])
        d = e["true_dims"][k]
        feas = "ok" if bool(e["is_feasible"][k]) else "projected-flat"
        v0 = e["v0_world"]
        hud.set_text(
            f"{e['throw_id']} ({e_idx + 1}/{len(entries)}, {e['status']}) | "
            f"t={tk:.2f}/{e['T']:.2f}s | v0=({v0[0]:.2f},{v0[1]:.2f},{v0[2]:.2f}) m/s [{e['anchor_mode']}]\n"
            f"(a,b,c)=({d[0]:.3f},{d[1]:.3f},{d[2]:.3f}) [{feas}]"
        )
        return [full_arc, trail_line, poly, w_cur, b_cur, hud, *axis_lines]

    anim = animation.FuncAnimation(
        fig,
        _update,
        frames=len(frame_map),
        interval=1000.0 / max(1, fps),
        blit=False,
    )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        if suffix == ".gif":
            anim.save(str(out), writer="pillow", fps=fps)
        elif suffix == ".mp4":
            anim.save(str(out), writer="ffmpeg", fps=fps)
        else:
            raise ValueError(f"Unsupported animation format '{suffix}'. Use '.mp4' or '.gif'.")

    if show:
        plt.show()
    return anim

