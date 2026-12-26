"""Multi-throw campaign reconstruction and origin normalization."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from ..estimation.state_space_tv import fit_time_varying_inertia
from ..estimation.static_tensor import solve_static_shape
from ..ingest.multi_throw_splitter import split_throws_from_grid
from ..schemas import (
    FloatArray,
    ImpactEvent,
    LaunchConditions,
    MultiThrowCampaign,
    SimulationTrajectory,
    ThrowReconstruction,
    ThrowStatus,
    TrajectoryState,
    UniformGridFrame,
)
from .morphing_throw import simulate_morphing_flight
from .rigid_throw import simulate_rigid_flight
from .trajectory_impact import reconstruct_single_throw


def _build_tv_inertia_interpolator(t_arr: FloatArray, tensors: FloatArray):
    """Build a callable returning symmetrized ``(I(t), dI/dt(t))`` via linear interpolation."""
    t_local = t_arr - float(t_arr[0])
    dI_arr = np.gradient(tensors, t_local, axis=0) if t_local.size >= 2 else np.zeros_like(tensors)

    def _fn(t: float) -> tuple[FloatArray, FloatArray]:
        idx = int(np.clip(np.searchsorted(t_local, t, side="right") - 1, 0, t_local.size - 1))
        if idx >= t_local.size - 1:
            return tensors[-1], dI_arr[-1]
        t0, t1 = float(t_local[idx]), float(t_local[idx + 1])
        alpha = 0.0 if t1 <= t0 else float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
        I_t = (1.0 - alpha) * tensors[idx] + alpha * tensors[idx + 1]
        dI_t = (1.0 - alpha) * dI_arr[idx] + alpha * dI_arr[idx + 1]
        return I_t, dI_t

    return _fn


def _pick_anchor(
    item: FloatArray | Sequence[FloatArray | None] | None,
    idx: int,
) -> FloatArray | None:
    """Resolve either a shared anchor vector or a per-throw sequence of vectors."""
    if item is None:
        return None
    if isinstance(item, np.ndarray) and item.ndim == 1:
        return item
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        if len(item) == 0:
            return None
        elem = item[idx] if idx < len(item) else None
        return None if elem is None else np.asarray(elem, dtype=np.float64)
    return np.asarray(item, dtype=np.float64)


def _pick_scalar(
    item: float | Sequence[float | None] | None,
    idx: int,
) -> float | None:
    if item is None:
        return None
    if isinstance(item, (int, float, np.floating, np.integer)):
        return float(item)
    if idx < len(item) and item[idx] is not None:
        return float(item[idx])  # type: ignore[arg-type]
    return None


def reconstruct_all_throws(
    grid: UniformGridFrame,
    *,
    fit_inertia: bool = True,
    simulate_models: bool = True,
    r0: FloatArray | Sequence[FloatArray | None] | None = None,
    r_impact: FloatArray | Sequence[FloatArray | None] | None = None,
    height_drop_m: float | Sequence[float | None] | None = None,
    explicit_v0: FloatArray | Sequence[FloatArray | None] | None = None,
    drag_coeff: float = 0.0,
    use_impulse_fallback: bool = True,
    keep_short_degraded: bool = True,
    flight_accel_threshold_m_s2: float = 3.2,
    min_flight_duration_s: float = 0.12,
    lambda_smooth: float = 0.12,
    lambda_tv: float = 0.06,
    mass_kg: float | None = None,
    inertia_window: Literal["flight", "full_throw"] = "flight",
    inertia_smooth_omega: bool = False,
) -> MultiThrowCampaign:
    """Split a multi-throw stream, reconstruct every throw's 6-DoF trajectory, and fit inertia.

    Delegates single-throw forward checks directly to ``simulate_rigid_flight`` and
    ``simulate_morphing_flight``. Short, clipped, or degenerate throws are flagged as
    ``status="degraded"`` with explanatory notes instead of aborting the campaign.
    """
    segments = split_throws_from_grid(
        grid,
        flight_accel_threshold_m_s2=flight_accel_threshold_m_s2,
        min_flight_duration_s=min_flight_duration_s,
        keep_short_degraded=keep_short_degraded,
    )

    if not segments:
        return MultiThrowCampaign(
            throws=[],
            throw_count=0,
            ok_count=0,
            degraded_count=0,
            v0_mean_m_s=np.zeros(3, dtype=np.float64),
            v0_std_m_s=np.zeros(3, dtype=np.float64),
            speed0_min_m_s=0.0,
            speed0_mean_m_s=0.0,
            speed0_max_m_s=0.0,
            t_impact_mean_s=0.0,
            t_impact_std_s=0.0,
            const_rmse_mean=float("nan"),
            var_rmse_mean=float("nan"),
            rmse_reduction_mean_pct=float("nan"),
            origin_mode="world",
            notes=("No free-fall throw segments detected in the provided grid.",),
        )

    reconstructions: list[ThrowReconstruction] = []
    for i, seg in enumerate(segments):
        base = reconstruct_single_throw(
            grid,
            seg,
            r0=_pick_anchor(r0, i),
            r_impact=_pick_anchor(r_impact, i),
            height_drop_m=_pick_scalar(height_drop_m, i),
            drag_coeff=drag_coeff,
            explicit_v0=_pick_anchor(explicit_v0, i),
            use_impulse_fallback=use_impulse_fallback,
        )

        static_est = None
        tv_est = None
        const_sim: SimulationTrajectory | None = None
        var_sim: SimulationTrajectory | None = None
        residuals = dict(base.residuals)
        notes = list(base.notes)
        status: ThrowStatus = base.status

        if fit_inertia:
            if inertia_window == "full_throw":
                lo = int(seg.start_idx)
                hi = int(seg.end_idx)
            else:
                lo = int(seg.flight_slice.start)
                hi = int(seg.flight_slice.stop)
            if hi - lo >= 8:
                try:
                    static_est = solve_static_shape(
                        grid,
                        start_idx=lo,
                        end_idx=hi,
                        mass_kg=mass_kg,
                        smooth_omega=inertia_smooth_omega,
                        prefer_body_module=False,
                    )
                    tv_est = fit_time_varying_inertia(
                        grid,
                        start_idx=lo,
                        end_idx=hi,
                        static_estimate=static_est,
                        lambda_smooth=lambda_smooth,
                        lambda_tv=lambda_tv,
                    )
                    if inertia_window == "full_throw":
                        notes.append(
                            "Inertia I(t) fitted across full throw window (launch+flight+impact); "
                            "outside free fall external torque violates torque-free Euler balance."
                        )
                    residuals["rmse_const_I"] = float(tv_est.const_residual_rmse)
                    residuals["rmse_var_I"] = float(tv_est.residual_rmse)
                    residuals["rmse_reduction_pct"] = float(
                        100.0
                        * (tv_est.const_residual_rmse - tv_est.residual_rmse)
                        / max(tv_est.const_residual_rmse, 1e-12)
                    )
                    if not static_est.identifiability.is_identifiable:
                        notes.append("Static inertia poorly identifiable on this throw.")
                        if status == "ok":
                            status = "degraded"

                    if simulate_models and base.t_s.size >= 4:
                        dur = max(float(base.t_s[-1] - base.t_s[0]), float(grid.dt_s) * 2.0)
                        C1 = static_est.relative_pose.C_1 if static_est.relative_pose is not None else None
                        r01 = (
                            static_est.relative_pose.r_01_m
                            if static_est.relative_pose is not None
                            and static_est.relative_pose.lever_arm_identifiable
                            else None
                        )
                        const_sim = simulate_rigid_flight(
                            static_est.inertia,
                            base.launch.omega0,
                            duration_s=dur,
                            dt_s=grid.dt_s,
                            q0=base.launch.q0,
                            position0_world=base.launch.r0,
                            velocity0_world=base.launch.v0,
                            C_1=C1,
                            r_01_m=r01,
                        )
                        tv_fn = _build_tv_inertia_interpolator(tv_est.t_s, tv_est.tensors)
                        var_sim = simulate_morphing_flight(
                            tv_fn,
                            base.launch.omega0,
                            duration_s=dur,
                            dt_s=grid.dt_s,
                            q0=base.launch.q0,
                            position0_world=base.launch.r0,
                            velocity0_world=base.launch.v0,
                            C_1=C1,
                            r_01_m=r01,
                            include_dI_dt_term=True,
                        )
                except Exception as exc:
                    status = "degraded"
                    notes.append(f"Inertia fit skipped due to degenerate throw data: {exc}")
            else:
                status = "degraded"
                notes.append(f"Flight window too short for inertia estimation ({hi - lo} samples < 8).")

        reconstructions.append(
            ThrowReconstruction(
                segment=base.segment,
                launch=base.launch,
                t_s=base.t_s,
                r_world=base.r_world,
                v_world=base.v_world,
                q_wb=base.q_wb,
                R_wb=base.R_wb,
                omega_body=base.omega_body,
                states=base.states,
                impact=base.impact,
                static_inertia=static_est,
                tv_inertia=tv_est,
                const_sim=const_sim,
                var_sim=var_sim,
                residuals=residuals,
                status=status,
                notes=tuple(dict.fromkeys(notes)),
            )
        )

    return _aggregate_campaign(reconstructions, origin_mode="world")


def _aggregate_campaign(
    throws: list[ThrowReconstruction],
    *,
    origin_mode: Literal["world", "common_origin"],
    extra_notes: Sequence[str] = (),
) -> MultiThrowCampaign:
    n = len(throws)
    ok_count = sum(1 for th in throws if th.status == "ok")
    deg_count = sum(1 for th in throws if th.status != "ok")

    v0_mat = np.stack([th.launch.v0 for th in throws], axis=0)
    speeds = np.array([th.launch.speed0_m_s for th in throws], dtype=np.float64)
    t_imps = np.array([th.impact.t_impact_s for th in throws], dtype=np.float64)

    c_rmses = [th.residuals["rmse_const_I"] for th in throws if "rmse_const_I" in th.residuals]
    v_rmses = [th.residuals["rmse_var_I"] for th in throws if "rmse_var_I" in th.residuals]
    reds = [th.residuals["rmse_reduction_pct"] for th in throws if "rmse_reduction_pct" in th.residuals]

    notes = list(extra_notes)
    if any(not th.launch.translation_observable for th in throws):
        notes.append("One or more throws lack a full 3D spatial anchor; horizontal v0 may be unobservable.")
    if deg_count > 0:
        notes.append(f"{deg_count}/{n} throw(s) flagged as degraded.")

    return MultiThrowCampaign(
        throws=throws,
        throw_count=n,
        ok_count=ok_count,
        degraded_count=deg_count,
        v0_mean_m_s=np.mean(v0_mat, axis=0),
        v0_std_m_s=np.std(v0_mat, axis=0),
        speed0_min_m_s=float(np.min(speeds)),
        speed0_mean_m_s=float(np.mean(speeds)),
        speed0_max_m_s=float(np.max(speeds)),
        t_impact_mean_s=float(np.mean(t_imps)),
        t_impact_std_s=float(np.std(t_imps)),
        const_rmse_mean=float(np.mean(c_rmses)) if c_rmses else float("nan"),
        var_rmse_mean=float(np.mean(v_rmses)) if v_rmses else float("nan"),
        rmse_reduction_mean_pct=float(np.mean(reds)) if reds else float("nan"),
        origin_mode=origin_mode,
        notes=tuple(dict.fromkeys(notes)),
    )


def align_throws_to_common_origin(
    campaign: MultiThrowCampaign,
    *,
    mode: Literal["common_origin", "world"] = "common_origin",
    origin: FloatArray | None = None,
) -> MultiThrowCampaign:
    """Shift each throw's ``r0`` to a common origin (or preserve shared world coordinates).

    Returns a new ``MultiThrowCampaign`` without mutating the input campaign arrays.
    """
    if not campaign.throws:
        return campaign
    if mode == "world":
        return _aggregate_campaign(list(campaign.throws), origin_mode="world", extra_notes=campaign.notes)

    target = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(origin, dtype=np.float64)
    shifted_throws: list[ThrowReconstruction] = []

    for th in campaign.throws:
        offset = target - th.launch.r0
        r_shifted = th.r_world + offset[None, :]
        states_shifted = [
            TrajectoryState(
                t_s=st.t_s,
                r_world=st.r_world + offset,
                v_world=st.v_world.copy(),
                q_wb=st.q_wb.copy(),
                R_wb=st.R_wb.copy(),
                omega_body=st.omega_body.copy(),
            )
            for st in th.states
        ]
        launch_shifted = LaunchConditions(
            v0=th.launch.v0.copy(),
            r0=target.copy(),
            omega0=th.launch.omega0.copy(),
            q0=th.launch.q0.copy(),
            t_launch_s=th.launch.t_launch_s,
            t_impact_s=th.launch.t_impact_s,
            flight_duration_s=th.launch.flight_duration_s,
            speed0_m_s=th.launch.speed0_m_s,
            anchor_mode=th.launch.anchor_mode,
            translation_observable=th.launch.translation_observable,
            uncertainty_v0_m_s=th.launch.uncertainty_v0_m_s.copy(),
            drag_coeff=th.launch.drag_coeff,
            notes=th.launch.notes,
        )
        impact_shifted = ImpactEvent(
            detected=th.impact.detected,
            t_impact_s=th.impact.t_impact_s,
            sample_idx=th.impact.sample_idx,
            r_impact=th.impact.r_impact + offset,
            v_impact=th.impact.v_impact.copy(),
            impact_dv_m_s=th.impact.impact_dv_m_s,
            peak_accel_m_s2=th.impact.peak_accel_m_s2,
            clipped=th.impact.clipped,
            duration_s=th.impact.duration_s,
            notes=th.impact.notes,
        )
        shifted_throws.append(
            ThrowReconstruction(
                segment=th.segment,
                launch=launch_shifted,
                t_s=th.t_s.copy(),
                r_world=r_shifted,
                v_world=th.v_world.copy(),
                q_wb=th.q_wb.copy(),
                R_wb=th.R_wb.copy(),
                omega_body=th.omega_body.copy(),
                states=states_shifted,
                impact=impact_shifted,
                static_inertia=th.static_inertia,
                tv_inertia=th.tv_inertia,
                const_sim=th.const_sim,
                var_sim=th.var_sim,
                residuals=dict(th.residuals),
                status=th.status,
                notes=th.notes,
            )
        )

    return _aggregate_campaign(
        shifted_throws,
        origin_mode="common_origin",
        extra_notes=tuple(campaign.notes) + ("Aligned all throws to common launch origin for shape comparison.",),
    )
