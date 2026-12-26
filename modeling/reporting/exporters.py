"""JSON, Markdown, and CSV exporters for single-throw reports and multi-throw campaigns."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..schemas import (
    ComparisonReport,
    FlightScene,
    MultiThrowCampaign,
    TimeVaryingInertiaEstimate,
)
from .summary_builder import build_campaign_summary_rows, summarize_campaign


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy arrays and scalars into JSON-serializable values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, slice):
        return {"start": obj.start, "stop": obj.stop, "step": obj.step}
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def export_report_json(report: ComparisonReport, output_path: str | Path) -> Path:
    """Write a ``ComparisonReport`` to a UTF-8 JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _to_jsonable(asdict(report))
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_report_markdown(report: ComparisonReport, output_path: str | Path) -> Path:
    """Write a concise human-readable Markdown comparison report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unit = "m" if report.scale_mode == "mass_kg" else "rel"

    lines = [
        "# Inertia Modeling Comparison Report",
        "",
        f"- **Active sensors**: anchor=`{report.anchor_sensor_id}`, secondary=`{report.secondary_sensor_id}`",
        f"- **Flight segment**: `{report.sample_count}` samples (`{report.flight_duration_s:.3f} s`)",
        f"- **Relative pose residuals**: gyro=`{report.relative_pose_residual_gyro:.4f} rad/s`, "
        f"accel=`{report.relative_pose_residual_accel:.4f} m/s^2`",
        f"- **Scale mode**: `{report.scale_mode}` — {report.scale_caveat}",
        "",
        "## Reconstruction Residuals (`const_I` vs `var_I(t)`)",
        "",
        "| Model | MSE | RMSE | Reduction |",
        "| --- | ---: | ---: | ---: |",
        f"| `const_I` | {report.const_mse:.6e} | {report.const_rmse:.6e} | — |",
        f"| `var_I(t)` | {report.var_mse:.6e} | {report.var_rmse:.6e} | "
        f"{report.rmse_reduction_pct:.2f}% RMSE ({report.mse_reduction_pct:.2f}% MSE) |",
        "",
        f"## Equivalent Box Dimensions `({unit})`",
        "",
        "| Statistic | `a` | `b` | `c` |",
        "| --- | ---: | ---: | ---: |",
        f"| min | {report.box_min[0]:.4f} | {report.box_min[1]:.4f} | {report.box_min[2]:.4f} |",
        f"| mean | {report.box_mean[0]:.4f} | {report.box_mean[1]:.4f} | {report.box_mean[2]:.4f} |",
        f"| max | {report.box_max[0]:.4f} | {report.box_max[1]:.4f} | {report.box_max[2]:.4f} |",
        "",
        "## Morphing vs Principal-Axis Rotation Diagnostics",
        "",
        f"- **Morph score**: `{report.morph_score.morph_score:.3f}` (`{report.morph_score.verdict}`)",
        f"- **Dimension variation norm (rotation-invariant)**: `{report.dimension_variation_norm:.4f}`",
        f"- **Total principal-axis rotation**: `{np.degrees(report.axis_rotation_total_rad):.2f} deg`",
        f"- **Identifiability**: rank=`{report.identifiability.design_rank}/{report.identifiability.max_rank}`, "
        f"cond=`{report.identifiability.condition_number:.2e}`, pure_spin=`{report.identifiability.is_pure_spin}`",
        f"- **Degenerate / infeasible box frames**: `{report.degenerate_frame_count}` / `{report.infeasible_box_frame_count}`",
    ]

    if report.notes:
        lines.extend(["", "## Diagnostic Notes", ""])
        for note in report.notes:
            lines.append(f"- {note}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_trajectory_csv(
    tv_est: TimeVaryingInertiaEstimate,
    output_path: str | Path,
    *,
    scene: FlightScene | None = None,
) -> Path:
    """Export per-frame symmetric tensor entries, box sizes, rotation angles, and residuals."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "t_s",
        "Ixx",
        "Iyy",
        "Izz",
        "Ixy",
        "Ixz",
        "Iyz",
        "box_a",
        "box_b",
        "box_c",
        "box_feasible",
        "axis_rot_rad",
        "tv_residual",
        "const_residual",
        "wx_rad_s",
        "wy_rad_s",
        "wz_rad_s",
    ]
    const_col = (
        scene.const_residuals
        if scene is not None and scene.const_residuals.size == tv_est.t_s.size
        else np.full(tv_est.t_s.size, tv_est.const_residual_rmse, dtype=np.float64)
    )

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for k in range(tv_est.t_s.size):
            th = tv_est.thetas[k]
            bd = tv_est.box_dims[k]
            w = tv_est.omega_body[k]
            writer.writerow(
                [
                    f"{tv_est.t_s[k]:.6f}",
                    f"{th[0]:.8f}",
                    f"{th[1]:.8f}",
                    f"{th[2]:.8f}",
                    f"{th[3]:.8f}",
                    f"{th[4]:.8f}",
                    f"{th[5]:.8f}",
                    f"{bd[0]:.6f}",
                    f"{bd[1]:.6f}",
                    f"{bd[2]:.6f}",
                    int(bool(tv_est.feasibility_mask[k])),
                    f"{tv_est.decomposition.axis_rotation_angles_rad[k]:.6f}",
                    f"{tv_est.residuals[k]:.8f}",
                    f"{const_col[k]:.8f}",
                    f"{w[0]:.6f}",
                    f"{w[1]:.6f}",
                    f"{w[2]:.6f}",
                ]
            )
    return path


def _fmt_vec(vec: list[float]) -> str:
    return f"[{vec[0]:.3f}, {vec[1]:.3f}, {vec[2]:.3f}]"


def _fmt_opt_float(val: float) -> str:
    return "n/a" if not np.isfinite(val) else f"{val:.5e}"


def export_campaign_json(campaign: MultiThrowCampaign, output_path: str | Path) -> Path:
    """Export a ``MultiThrowCampaign`` summary and per-throw table as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _to_jsonable(summarize_campaign(campaign))
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def export_campaign_csv(campaign: MultiThrowCampaign, output_path: str | Path) -> Path:
    """Export per-throw campaign summary metrics to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_campaign_summary_rows(campaign)
    header = [
        "throw_id",
        "status",
        "anchor_mode",
        "translation_observable",
        "duration_s",
        "v0_x",
        "v0_y",
        "v0_z",
        "speed0_m_s",
        "t_impact_s",
        "r_impact_x",
        "r_impact_y",
        "r_impact_z",
        "v_impact_x",
        "v_impact_y",
        "v_impact_z",
        "impact_dv",
        "rmse_const_I",
        "rmse_var_I",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in rows:
            writer.writerow(
                [
                    r["throw_id"],
                    r["status"],
                    r["anchor_mode"],
                    int(bool(r["translation_observable"])),
                    f"{r['duration_s']:.6f}",
                    f"{r['v0_vec'][0]:.6f}",
                    f"{r['v0_vec'][1]:.6f}",
                    f"{r['v0_vec'][2]:.6f}",
                    f"{r['speed0_m_s']:.6f}",
                    f"{r['t_impact_s']:.6f}",
                    f"{r['r_impact'][0]:.6f}",
                    f"{r['r_impact'][1]:.6f}",
                    f"{r['r_impact'][2]:.6f}",
                    f"{r['v_impact'][0]:.6f}",
                    f"{r['v_impact'][1]:.6f}",
                    f"{r['v_impact'][2]:.6f}",
                    f"{r['impact_dv']:.6f}",
                    "" if not np.isfinite(r["rmse_const_I"]) else f"{r['rmse_const_I']:.8f}",
                    "" if not np.isfinite(r["rmse_var_I"]) else f"{r['rmse_var_I']:.8f}",
                ]
            )
    return path


def export_campaign_markdown(campaign: MultiThrowCampaign, output_path: str | Path) -> Path:
    """Export a readable Markdown summary table for a ``MultiThrowCampaign``."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_campaign_summary_rows(campaign)

    lines = [
        "# Multi-Throw Campaign Report",
        "",
        f"- **Throws**: `{campaign.throw_count}` total (`{campaign.ok_count}` ok, `{campaign.degraded_count}` degraded)",
        f"- **Origin mode**: `{campaign.origin_mode}`",
        f"- **Launch speed `||v0||`**: min=`{campaign.speed0_min_m_s:.3f}`, "
        f"mean=`{campaign.speed0_mean_m_s:.3f}`, max=`{campaign.speed0_max_m_s:.3f}` m/s",
        f"- **`v0` spread (std)**: `{_fmt_vec(campaign.v0_std_m_s.tolist())}` m/s",
        f"- **`t_impact` mean ± std**: `{campaign.t_impact_mean_s:.3f} ± {campaign.t_impact_std_s:.3f}` s",
        f"- **Mean `const_I` vs `var_I(t)` RMSE**: `{_fmt_opt_float(campaign.const_rmse_mean)}` vs "
        f"`{_fmt_opt_float(campaign.var_rmse_mean)}`",
        "",
        "## Per-Throw Summary",
        "",
        "| throw_id | status | duration_s | v0_vec (m/s) | speed0 | t_impact_s | r_impact (m) | v_impact (m/s) | impact_dv | rmse_const_I | rmse_var_I |",
        "| --- | --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['throw_id']}` | `{r['status']}` | {r['duration_s']:.3f} | "
            f"`{_fmt_vec(r['v0_vec'])}` | {r['speed0_m_s']:.3f} | {r['t_impact_s']:.3f} | "
            f"`{_fmt_vec(r['r_impact'])}` | `{_fmt_vec(r['v_impact'])}` | {r['impact_dv']:.3f} | "
            f"{_fmt_opt_float(r['rmse_const_I'])} | {_fmt_opt_float(r['rmse_var_I'])} |"
        )

    if campaign.notes:
        lines.extend(["", "## Campaign Notes", ""])
        for note in campaign.notes:
            lines.append(f"- {note}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_campaign_bundle(
    campaign: MultiThrowCampaign,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Export JSON, CSV, and Markdown campaign report files into ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {
        "json": export_campaign_json(campaign, out / "campaign_report.json"),
        "csv": export_campaign_csv(campaign, out / "campaign_summary.csv"),
        "markdown": export_campaign_markdown(campaign, out / "campaign_report.md"),
    }
