from modeling.ingest import load_two_sensor_csv, build_uniform_grid
from modeling.simulation import reconstruct_all_throws, align_throws_to_common_origin
from modeling.visualization import (
    assemble_campaign_scene,
    render_campaign_overlay,
    render_campaign_adventure_animation,
)

grid = build_uniform_grid(load_two_sensor_csv("modeling/experiments/csv/throw_101.csv"))
campaign = reconstruct_all_throws(
    grid,
    # Leave height_drop_m=None so v0 comes from pre-launch IMU integration
    use_impulse_fallback=True,
    fit_inertia=True,
    simulate_models=True,
    min_flight_duration_s=0.12,
    keep_short_degraded=True,
)

for th in campaign.throws:
    print(th.segment.throw_id, th.launch.anchor_mode, th.launch.v0)

aligned = align_throws_to_common_origin(campaign, mode="common_origin")
camp_scene = assemble_campaign_scene(grid, aligned)

render_campaign_overlay(camp_scene, output_path="outputs/campaign/overlay.png", show=False)
render_campaign_adventure_animation(
    camp_scene,
    # Leave assumed_vx_m_s=None to animate the real sensor-derived trajectory
    min_visual_thickness=0.08,
    output_path="outputs/all_throws_adventure.gif",
    fps=24,
    stride=2,
    show=True,
)