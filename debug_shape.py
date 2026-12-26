import numpy as np
from modeling.ingest import load_two_sensor_csv, build_uniform_grid, split_throws_from_grid
from modeling.estimation.static_tensor import (
    estimate_relative_pose,
    build_integral_euler_matrix,
    solve_static_shape,
)
from modeling.schemas import unpack_symmetric_tensor
CSV_PATH = "modeling/experiments/csv/throw_118.csv"
grid = build_uniform_grid(load_two_sensor_csv(CSV_PATH))
segs = split_throws_from_grid(grid, min_flight_duration_s=0.15, keep_short_degraded=False)

print(f"dt={grid.dt_s:.5f}s ({1/grid.dt_s:.1f} Hz), valid flights={len(segs)}")
for seg in segs[:8]:
    lo, hi = seg.flight_slice.start, seg.flight_slice.stop
    w0 = grid.gyro_0[lo:hi]
    w_rms = np.sqrt(np.mean(w0**2, axis=0))
    span = max(3, min((hi - lo) // 6, int(round(0.05 / grid.dt_s))))
    A = build_integral_euler_matrix(w0, grid.dt_s, span_steps=span)
    _, sv, Vt = np.linalg.svd(A, full_matrices=True)
    th = Vt[-1]
    I_raw = unpack_symmetric_tensor(th)
    if np.trace(I_raw) < 0:
        I_raw = -I_raw
    evals_raw = np.sort(np.linalg.eigvalsh(I_raw))
    evals_raw = evals_raw / max(abs(np.sum(evals_raw)), 1e-12)

    st = solve_static_shape(grid, start_idx=lo, end_idx=hi, span_duration_s=0.05, smooth_omega=True, prefer_body_module=False)
    g_rmse = st.relative_pose.gyro_residual_rmse_rad_s if st.relative_pose else float("nan")

    print(f"\n{seg.throw_id}: n={hi-lo}, T={seg.t_impact-seg.t_launch:.2f}s | w_rms(x,y,z)={np.round(w_rms,2)}")
    print(f"  sv={np.round(sv, 3)}")
    print(f"  RAW eig (I1,I2,I3) = {np.round(evals_raw, 3)} | I1+I2-I3={evals_raw[0]+evals_raw[1]-evals_raw[2]:.3f}")
    print(f"  box=(a,b,c) = ({st.box.a:.3f}, {st.box.b:.3f}, {st.box.c:.3f}) | feas={st.box.is_feasible}")
    print(f"  spin={st.identifiability.spin_degeneracy_ratio:.3f} | cond={st.identifiability.condition_number:.1f} | rel_res={st.relative_residual:.3f} | pair_gyro_rmse={g_rmse:.3f}")