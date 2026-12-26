"""End-to-end two-sensor pipeline example targeting ``throw_2.csv``."""

from __future__ import annotations

import argparse
from pathlib import Path

from modeling.estimation import (
    estimate_relative_pose,
    fit_time_varying_inertia,
    solve_static_shape,
)
from modeling.ingest import (
    build_uniform_grid,
    detect_flight_regime,
    flag_artifacts,
    get_primary_flight_segment,
    load_two_sensor_csv,
)
from modeling.reporting import (
    build_comparison_report,
    export_report_json,
    export_report_markdown,
    export_trajectory_csv,
)
from modeling.visualization import assemble_flight_scene, render_morph_animation


def run_pipeline(
    csv_path: str | Path,
    *,
    output_dir: str | Path = "outputs/throw_2",
    mass_kg: float | None = None,
    lambda_smooth: float = 0.12,
    lambda_tv: float = 0.06,
    render_gif: bool = False,
) -> None:
    """Load a 2-sensor CSV, estimate static & TV inertia, and export reports + scene."""
    raw = load_two_sensor_csv(csv_path)
    grid = build_uniform_grid(raw)
    segments = detect_flight_regime(grid)
    artifacts = flag_artifacts(grid)
    lo, hi = get_primary_flight_segment(segments, grid.t_s.size)

    pose = estimate_relative_pose(grid, start_idx=lo, end_idx=hi)
    static_est = solve_static_shape(
        grid,
        start_idx=lo,
        end_idx=hi,
        relative_pose=pose,
        mass_kg=mass_kg,
    )
    tv_est = fit_time_varying_inertia(
        grid,
        start_idx=lo,
        end_idx=hi,
        static_estimate=static_est,
        lambda_smooth=lambda_smooth,
        lambda_tv=lambda_tv,
    )
    scene = assemble_flight_scene(grid, static_est, tv_est, start_idx=lo, end_idx=hi)
    report = build_comparison_report(grid, static_est, tv_est)

    out = Path(output_dir)
    export_report_json(report, out / "comparison_report.json")
    export_report_markdown(report, out / "comparison_report.md")
    export_trajectory_csv(tv_est, out / "trajectory.csv", scene=scene)

    if render_gif:
        render_morph_animation(scene, output_path=out / "morph_playback.gif", fps=24)

    print(f"Sensors: anchor={grid.anchor_sensor_id}, secondary={grid.secondary_sensor_id}")
    print(f"Flight window: [{lo}, {hi}) ({tv_est.t_s[-1] - tv_est.t_s[0]:.3f} s), artifacts={artifacts.clip_count} clips / {artifacts.spike_count} spikes")
    print(f"const_I RMSE={report.const_rmse:.5e} | var_I(t) RMSE={report.var_rmse:.5e} | reduction={report.rmse_reduction_pct:.1f}%")
    print(f"Box mean (a,b,c)={tuple(round(v, 4) for v in report.box_mean)} ({report.scale_mode})")
    print(f"Morph verdict={report.morph_score.verdict} (score={report.morph_score.morph_score:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run modeling pipeline on a 2-sensor throw CSV.")
    parser.add_argument("csv_path", nargs="?", default="throw_2.csv", help="Path to long-format IMU CSV.")
    parser.add_argument("--out", default="outputs/throw_2", help="Output directory for reports.")
    parser.add_argument("--mass-kg", type=float, default=None, help="Optional body mass in kg for metric box size.")
    parser.add_argument("--gif", action="store_true", help="Render animated GIF (requires matplotlib + pillow).")
    args = parser.parse_args()
    run_pipeline(args.csv_path, output_dir=args.out, mass_kg=args.mass_kg, render_gif=args.gif)


if __name__ == "__main__":
    main()
