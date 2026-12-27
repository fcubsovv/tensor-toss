"""Build structured const_I vs var_I(t) and multi-throw campaign summary reports."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..schemas import (
    ComparisonReport,
    MultiThrowCampaign,
    StaticInertiaEstimate,
    TimeVaryingInertiaEstimate,
    UniformGridFrame,
)


def build_comparison_report(
    grid: UniformGridFrame,
    static_est: StaticInertiaEstimate,
    tv_est: TimeVaryingInertiaEstimate,
) -> ComparisonReport:
    """Summarize ``const_I`` vs ``var_I(t)`` residuals, box statistics, and diagnostics."""
    c_mse = float(tv_est.const_residual_mse)
    c_rmse = float(tv_est.const_residual_rmse)
    v_mse = float(tv_est.residual_mse)
    v_rmse = float(tv_est.residual_rmse)

    mse_red = 100.0 * (c_mse - v_mse) / max(c_mse, 1e-12)
    rmse_red = 100.0 * (c_rmse - v_rmse) / max(c_rmse, 1e-12)

    dims = tv_est.box_dims
    b_min = tuple(float(x) for x in np.min(dims, axis=0))
    b_mean = tuple(float(x) for x in np.mean(dims, axis=0))
    b_max = tuple(float(x) for x in np.max(dims, axis=0))

    pose = static_est.relative_pose
    g_res = pose.gyro_residual_rmse_rad_s if pose is not None else float("nan")
    a_res = pose.accel_residual_rmse_m_s2 if pose is not None else float("nan")

    duration = float(tv_est.t_s[-1] - tv_est.t_s[0]) if tv_est.t_s.size > 1 else 0.0
    notes = list(static_est.notes) + list(tv_est.notes)
    unique_notes = tuple(dict.fromkeys(notes))

    return ComparisonReport(
        const_mse=c_mse,
        const_rmse=c_rmse,
        var_mse=v_mse,
        var_rmse=v_rmse,
        mse_reduction_pct=float(mse_red),
        rmse_reduction_pct=float(rmse_red),
        box_min=(b_min[0], b_min[1], b_min[2]),
        box_mean=(b_mean[0], b_mean[1], b_mean[2]),
        box_max=(b_max[0], b_max[1], b_max[2]),
        scale_mode=static_est.scale_mode,
        scale_caveat=static_est.box.scale_caveat,
        mass_kg=static_est.mass_kg,
        anchor_sensor_id=grid.anchor_sensor_id,
        secondary_sensor_id=grid.secondary_sensor_id,
        relative_pose_residual_gyro=float(g_res),
        relative_pose_residual_accel=float(a_res),
        morph_score=tv_est.morph_score,
        identifiability=tv_est.identifiability,
        axis_rotation_total_rad=float(tv_est.decomposition.axis_rotation_total_rad),
        dimension_variation_norm=float(tv_est.decomposition.dimension_variation_norm),
        degenerate_frame_count=int(np.sum(tv_est.decomposition.degeneracy_mask)),
        infeasible_box_frame_count=int(np.sum(~tv_est.feasibility_mask)),
        flight_duration_s=duration,
        sample_count=int(tv_est.t_s.size),
        notes=unique_notes,
    )


def build_campaign_summary_rows(campaign: MultiThrowCampaign) -> list[dict[str, Any]]:
    """Build per-throw summary table rows for CSV/JSON/Markdown campaign reporting."""
    rows: list[dict[str, Any]] = []
    for th in campaign.throws:
        rows.append(
            {
                "throw_id": th.segment.throw_id,
                "status": th.status,
                "anchor_mode": th.launch.anchor_mode,
                "translation_observable": bool(th.launch.translation_observable),
                "duration_s": float(th.launch.flight_duration_s),
                "v0_vec": [float(x) for x in th.launch.v0],
                "speed0_m_s": float(th.launch.speed0_m_s),
                "t_impact_s": float(th.impact.t_impact_s),
                "r_impact": [float(x) for x in th.impact.r_impact],
                "v_impact": [float(x) for x in th.impact.v_impact],
                "impact_dv": float(th.impact.impact_dv_m_s),
                "rmse_const_I": float(th.residuals.get("rmse_const_I", float("nan"))),
                "rmse_var_I": float(th.residuals.get("rmse_var_I", float("nan"))),
                "quality_flags": list(th.segment.quality_flags),
                "notes": list(th.notes),
            }
        )
    return rows


def summarize_campaign(campaign: MultiThrowCampaign) -> dict[str, Any]:
    """Return a JSON-ready summary dictionary for a ``MultiThrowCampaign``."""
    return {
        "throw_count": campaign.throw_count,
        "ok_count": campaign.ok_count,
        "degraded_count": campaign.degraded_count,
        "origin_mode": campaign.origin_mode,
        "v0_mean_m_s": campaign.v0_mean_m_s.tolist(),
        "v0_std_m_s": campaign.v0_std_m_s.tolist(),
        "speed0_min_m_s": campaign.speed0_min_m_s,
        "speed0_mean_m_s": campaign.speed0_mean_m_s,
        "speed0_max_m_s": campaign.speed0_max_m_s,
        "t_impact_mean_s": campaign.t_impact_mean_s,
        "t_impact_std_s": campaign.t_impact_std_s,
        "const_rmse_mean": campaign.const_rmse_mean,
        "var_rmse_mean": campaign.var_rmse_mean,
        "rmse_reduction_mean_pct": campaign.rmse_reduction_mean_pct,
        "notes": list(campaign.notes),
        "throws": build_campaign_summary_rows(campaign),
    }
