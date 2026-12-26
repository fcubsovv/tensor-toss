

from modeling.ingest import load_two_sensor_csv, build_uniform_grid
from modeling.simulation import reconstruct_all_throws
from modeling.visualization import render_full_stream_animation

CSV_PATH = "modeling/experiments/csv/throw_114.csv"
SPEEDUP = 0.75
FPS = 30
TRAJECTORY_MODE = "integrate_accel"  # или "in_place", чтобы тело оставалось в центре
SHAPE_SCOPE = "campaign"          # "full_stream" = считать I(t) на ВСЁМ CSV от 0 до конца
                                     # "campaign"    = брать I(t) из каждого полного броска (inertia_window="full_throw")
grid = build_uniform_grid(load_two_sensor_csv(CSV_PATH))
campaign = None
if SHAPE_SCOPE == "campaign":
    campaign = reconstruct_all_throws(
        grid,
        use_impulse_fallback=True,
        fit_inertia=True,
        simulate_models=False,
        inertia_window="flight",   # весь бросок: толчок + полёт + удар/остановка
        inertia_smooth_omega=True,
        flight_accel_threshold_m_s2=3.2,
        min_flight_duration_s=0.12,
        keep_short_degraded=True,
        lambda_smooth=0.08,
        lambda_tv=0.04,
    )

stride = max(1, int(round(SPEEDUP / max(FPS * grid.dt_s, 1e-9))))
render_full_stream_animation(
    grid,
    campaign=campaign,
    shape_scope=SHAPE_SCOPE,
    trajectory_mode=TRAJECTORY_MODE,
    zupt_on_rest=True,
    lambda_smooth=0.08,
    lambda_tv=0.04,
    min_visual_thickness=0.08,
    fps=FPS,
    stride=stride,
    output_path=None,
    show=True,
)