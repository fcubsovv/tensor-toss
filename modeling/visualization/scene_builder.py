"""Assemble unified 3D flight scenes for single throws and multi-throw campaigns."""

from __future__ import annotations

import numpy as np

from ..geometry.mesh_builder import build_morphing_box_frames
from ..schemas import (
    CampaignScene,
    FloatArray,
    FlightScene,
    MultiThrowCampaign,
    StaticInertiaEstimate,
    ThrowReconstruction,
    TimeVaryingInertiaEstimate,
    UniformGridFrame,
)
from ..simulation.rigid_throw import integrate_attitude_from_gyro


def _build_scene_from_reconstruction(
    grid: UniformGridFrame,
    throw: ThrowReconstruction,
    *,
    use_translation: bool = True,
) -> FlightScene:
    """Build a ``FlightScene`` for a single ``ThrowReconstruction`` with ``v0`` metadata."""
    n = throw.t_s.size
    pos = throw.r_world if use_translation else np.zeros((n, 3), dtype=np.float64)

    if throw.tv_inertia is not None and throw.tv_inertia.box_dims.shape[0] == n:
        box_dims = throw.tv_inertia.box_dims
        axes_body = throw.tv_inertia.decomposition.principal_axes
        c_res = np.full(n, throw.tv_inertia.const_residual_rmse, dtype=np.float64)
        tv_res = throw.tv_inertia.residuals
        feas = throw.tv_inertia.feasibility_mask
        axis_rot = throw.tv_inertia.decomposition.axis_rotation_angles_rad
        morph_val = throw.tv_inertia.morph_score.morph_score
        morph_verdict = throw.tv_inertia.morph_score.verdict
        dim_var = throw.tv_inertia.decomposition.dimension_variation_norm
        axis_tot = throw.tv_inertia.decomposition.axis_rotation_total_rad
    elif throw.static_inertia is not None:
        b = throw.static_inertia.box
        box_dims = np.tile(np.array([b.a, b.b, b.c], dtype=np.float64), (n, 1))
        axes_body = np.repeat(b.principal_axes[None, :, :], n, axis=0)
        c_res = np.full(n, throw.static_inertia.residual_rmse, dtype=np.float64)
        tv_res = c_res.copy()
        feas = np.full(n, b.is_feasible, dtype=bool)
        axis_rot = np.zeros(n, dtype=np.float64)
        morph_val = 0.0
        morph_verdict = "rigid_consistent"
        dim_var = 0.0
        axis_tot = 0.0
    else:
        box_dims = np.tile(np.array([0.4, 0.25, 0.15], dtype=np.float64), (n, 1))
        axes_body = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n, axis=0)
        c_res = np.zeros(n, dtype=np.float64)
        tv_res = np.zeros(n, dtype=np.float64)
        feas = np.ones(n, dtype=bool)
        axis_rot = np.zeros(n, dtype=np.float64)
        morph_val = 0.0
        morph_verdict = "rigid_consistent"
        dim_var = 0.0
        axis_tot = 0.0

    r_01 = None
    scale_mode = "relative_unit_trace"
    scale_caveat = (
        "Relative box proportions only (unit-trace tensor); mass/scale unobservable from IMU kinematics."
    )
    if throw.static_inertia is not None:
        scale_mode = throw.static_inertia.scale_mode
        scale_caveat = throw.static_inertia.box.scale_caveat
        if (
            throw.static_inertia.relative_pose is not None
            and throw.static_inertia.relative_pose.lever_arm_identifiable
        ):
            r_01 = throw.static_inertia.relative_pose.r_01_m

    verts, faces, edges, axes_world, s0_world, s1_world = build_morphing_box_frames(
        box_dims,
        throw.q_wb,
        principal_axes_body=axes_body,
        positions_world=pos,
        sensor_0_offset_body=np.zeros(3, dtype=np.float64),
        sensor_1_offset_body=r_01,
    )

    f_lo = int(throw.segment.flight_slice.start)
    accel_seg = (
        grid.accel_0[f_lo : f_lo + n].copy()
        if f_lo + n <= grid.accel_0.shape[0]
        else np.zeros((n, 3), dtype=np.float64)
    )

    return FlightScene(
        t_s=throw.t_s.copy(),
        vertices=verts,
        faces=faces,
        edges=edges,
        principal_axes_world=axes_world,
        sensor_0_pos_world=s0_world,
        sensor_1_pos_world=s1_world,
        box_dims=box_dims.copy(),
        omega_body=throw.omega_body.copy(),
        accel_0=accel_seg,
        const_residuals=c_res,
        tv_residuals=tv_res,
        is_feasible=feas.copy(),
        axis_rotation_angles_rad=axis_rot.copy(),
        scale_mode=scale_mode,  # type: ignore[arg-type]
        scale_caveat=scale_caveat,
        metadata={
            "throw_id": throw.segment.throw_id,
            "throw_index": throw.segment.throw_index,
            "status": throw.status,
            "anchor_sensor_id": grid.anchor_sensor_id,
            "secondary_sensor_id": grid.secondary_sensor_id,
            "morph_score": morph_val,
            "morph_verdict": morph_verdict,
            "dimension_variation_norm": dim_var,
            "axis_rotation_total_rad": axis_tot,
            "r0_world": throw.launch.r0.tolist(),
            "v0_world": throw.launch.v0.tolist(),
            "anchor_mode": throw.launch.anchor_mode,
            "r_impact_world": throw.impact.r_impact.tolist(),
            "t_impact_s": throw.impact.t_impact_s,
            "translation_observable": throw.launch.translation_observable,
        },
    )


def assemble_flight_scene(
    grid: UniformGridFrame,
    static_est: StaticInertiaEstimate | None = None,
    tv_est: TimeVaryingInertiaEstimate | None = None,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    use_translation: bool = False,
    positions_world: FloatArray | None = None,
    quaternions_world: FloatArray | None = None,
    const_residuals_series: FloatArray | None = None,
    campaign: MultiThrowCampaign | None = None,
    throw_index: int | None = None,
    v0_vector: FloatArray | None = None,
) -> FlightScene:
    """Combine rotation, morphing box geometry, sensor markers, and diagnostic signals.

    Backward-compatible with the single-throw signature
    ``assemble_flight_scene(grid, static_est, tv_est, ...)``. When ``campaign`` and
    ``throw_index`` are supplied, builds the scene for the selected throw with full
    3D translation and launch ``v0`` arrow metadata.
    """
    if campaign is not None and throw_index is not None:
        if not (0 <= int(throw_index) < len(campaign.throws)):
            raise IndexError(
                f"throw_index={throw_index} out of bounds for campaign with {len(campaign.throws)} throws."
            )
        selected = campaign.throws[int(throw_index)]
        return _build_scene_from_reconstruction(
            grid,
            selected,
            use_translation=True if positions_world is None else use_translation,
        )

    if static_est is None or tv_est is None:
        raise ValueError(
            "Provide either (static_est, tv_est) or (campaign, throw_index) to assemble_flight_scene."
        )

    lo = int(start_idx)
    _hi = grid.t_s.size if end_idx is None else int(end_idx)
    n = tv_est.t_s.size

    if quaternions_world is None:
        quats = integrate_attitude_from_gyro(tv_est.omega_body, grid.dt_s)
    else:
        quats = np.asarray(quaternions_world, dtype=np.float64)

    pos = np.zeros((n, 3), dtype=np.float64)
    if use_translation and positions_world is not None:
        pos = np.asarray(positions_world, dtype=np.float64)

    r_01 = None
    if static_est.relative_pose is not None and static_est.relative_pose.lever_arm_identifiable:
        r_01 = static_est.relative_pose.r_01_m

    verts, faces, edges, axes_world, s0_world, s1_world = build_morphing_box_frames(
        tv_est.box_dims,
        quats,
        principal_axes_body=tv_est.decomposition.principal_axes,
        positions_world=pos,
        sensor_0_offset_body=np.zeros(3, dtype=np.float64),
        sensor_1_offset_body=r_01,
    )

    if const_residuals_series is not None and const_residuals_series.size == n:
        c_res = np.asarray(const_residuals_series, dtype=np.float64)
    else:
        c_res = np.full(n, tv_est.const_residual_rmse, dtype=np.float64)

    accel_seg = grid.accel_0[lo : lo + n] if lo + n <= grid.accel_0.shape[0] else np.zeros((n, 3))
    meta: dict[str, object] = {
        "anchor_sensor_id": grid.anchor_sensor_id,
        "secondary_sensor_id": grid.secondary_sensor_id,
        "morph_score": tv_est.morph_score.morph_score,
        "morph_verdict": tv_est.morph_score.verdict,
        "dimension_variation_norm": tv_est.decomposition.dimension_variation_norm,
        "axis_rotation_total_rad": tv_est.decomposition.axis_rotation_total_rad,
    }
    if v0_vector is not None:
        meta["v0_world"] = np.asarray(v0_vector, dtype=np.float64).tolist()
        meta["r0_world"] = pos[0].tolist()

    return FlightScene(
        t_s=tv_est.t_s.copy(),
        vertices=verts,
        faces=faces,
        edges=edges,
        principal_axes_world=axes_world,
        sensor_0_pos_world=s0_world,
        sensor_1_pos_world=s1_world,
        box_dims=tv_est.box_dims.copy(),
        omega_body=tv_est.omega_body.copy(),
        accel_0=accel_seg.copy(),
        const_residuals=c_res,
        tv_residuals=tv_est.residuals.copy(),
        is_feasible=tv_est.feasibility_mask.copy(),
        axis_rotation_angles_rad=tv_est.decomposition.axis_rotation_angles_rad.copy(),
        scale_mode=static_est.scale_mode,
        scale_caveat=static_est.box.scale_caveat,
        metadata=meta,
    )


def assemble_campaign_scene(
    grid: UniformGridFrame,
    campaign: MultiThrowCampaign,
    *,
    use_translation: bool = True,
) -> CampaignScene:
    """Assemble a multi-arc overlay scene containing all throws, launch vectors, and impacts."""
    throw_scenes = [
        _build_scene_from_reconstruction(grid, th, use_translation=use_translation)
        for th in campaign.throws
    ]
    arcs = [th.r_world.copy() for th in campaign.throws]
    if campaign.throws:
        r0_m = np.stack([th.launch.r0 for th in campaign.throws], axis=0)
        v0_m = np.stack([th.launch.v0 for th in campaign.throws], axis=0)
        imp_m = np.stack([th.impact.r_impact for th in campaign.throws], axis=0)
    else:
        r0_m = np.zeros((0, 3), dtype=np.float64)
        v0_m = np.zeros((0, 3), dtype=np.float64)
        imp_m = np.zeros((0, 3), dtype=np.float64)

    return CampaignScene(
        throw_ids=tuple(th.segment.throw_id for th in campaign.throws),
        throw_scenes=throw_scenes,
        arcs_world=arcs,
        r0_markers=r0_m,
        v0_vectors=v0_m,
        impact_markers=imp_m,
        statuses=tuple(th.status for th in campaign.throws),
        origin_mode=campaign.origin_mode,
        metadata={
            "throw_count": campaign.throw_count,
            "ok_count": campaign.ok_count,
            "degraded_count": campaign.degraded_count,
            "speed0_mean_m_s": campaign.speed0_mean_m_s,
            "t_impact_mean_s": campaign.t_impact_mean_s,
        },
    )
