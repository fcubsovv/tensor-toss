from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from modeling.geometry.box_equivalent import inertia_to_box_dims, validate_box_feasibility
from modeling.ingest import build_uniform_grid, load_two_sensor_csv
from modeling.ingest.preprocessing import detect_flight_regime, flag_artifacts
from modeling.estimation.state_space_tv import decompose_inertia_modes, fit_time_varying_inertia
from modeling.estimation.static_tensor import estimate_relative_pose, solve_static_shape
from modeling.simulation import reconstruct_all_throws


def _summarize_dims(name: str, dims: np.ndarray, feas: np.ndarray | None = None) -> None:
    dims = np.asarray(dims, dtype=np.float64)
    if dims.size == 0:
        print(f"[{name}] EMPTY")
        return
    c_vals = dims[:, 2]
    near_zero_c = float(np.mean(c_vals <= 1e-6))
    min_edge_ratio = np.min(dims, axis=1) / np.maximum(np.max(dims, axis=1), 1e-12)
    print(f"[{name}] frames={dims.shape[0]}")
    print(
        "  a: min={:.4g} med={:.4g} max={:.4g} | "
        "b: min={:.4g} med={:.4g} max={:.4g} | "
        "c: min={:.4g} med={:.4g} max={:.4g}".format(
            dims[:, 0].min(), np.median(dims[:, 0]), dims[:, 0].max(),
            dims[:, 1].min(), np.median(dims[:, 1]), dims[:, 1].max(),
            dims[:, 2].min(), np.median(dims[:, 2]), dims[:, 2].max(),
        )
    )
    print(
        f"  c<=1e-6 share={near_zero_c*100:.1f}% | "
        f"min(min/max edge)={min_edge_ratio.min():.4g}"
        + (f" | feasible={np.mean(feas)*100:.1f}%" if feas is not None else "")
    )


def _audit_tensors(label: str, t_s: np.ndarray, tensors: np.ndarray) -> None:
    n = tensors.shape[0]
    evals_all = np.empty((n, 3), dtype=np.float64)
    tri_viol = 0
    neg_eig = 0
    proj_res = []
    c_raw = []
    c_proj = []

    for k in range(n):
        I = 0.5 * (tensors[k] + tensors[k].T)
        ev = np.sort(np.linalg.eigvalsh(I))
        evals_all[k] = ev
        if ev[0] < 0.0:
            neg_eig += 1
        feas, _, viol, proj, res = validate_box_feasibility(ev)
        if not feas:
            tri_viol += 1
        proj_res.append(res)
        # Сырые "квази-размеры" без проекции и после проекции (в относительных единицах)
        tr = max(float(np.sum(np.maximum(ev, 0.0))), 1e-12)
        en = np.maximum(ev, 0.0) / tr
        c_raw.append(np.sqrt(max(0.0, 6.0 * (en[0] + en[1] - en[2]))))
        box = inertia_to_box_dims(I)
        c_proj.append(box.c)

    print(f"--- Tensor audit: {label} ---")
    print(f"  neg_eig_frames={neg_eig}/{n}, tri_ineq_violations={tri_viol}/{n}")
    print(
        f"  eigvals med=({np.median(evals_all[:,0]):.4g}, "
        f"{np.median(evals_all[:,1]):.4g}, {np.median(evals_all[:,2]):.4g}), "
        f"min_ev={evals_all.min():.4g}"
    )
    print(
        f"  c_raw_med={np.median(c_raw):.4g}, c_proj_med={np.median(c_proj):.4g}, "
        f"max_proj_res={np.max(proj_res):.4g}"
    )
    # Где именно c_proj проваливается относительно c_raw
    idx_bad = np.where((np.array(c_raw) > 1e-3) & (np.array(c_proj) <= 1e-6))[0]
    if idx_bad.size:
        sample_idx = idx_bad[:5]
        print(
            f"  dropped_to_zero_by_projection={idx_bad.size}/{n} "
            f"(t_s examples: {[round(float(t_s[i]), 4) for i in sample_idx]})"
        )


def check_csv_and_grid(csv_path: Path):
    print(f"=== 1. CSV & Grid Check: {csv_path} ===")
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    size_bytes = csv_path.stat().st_size
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"  bytes={size_bytes}, lines={len(lines)}, header={lines[0] if lines else '<EMPTY>'}")
    if len(lines) <= 1:
        raise RuntimeError("CSV has no data rows (only header or empty).")

    raw = load_two_sensor_csv(csv_path)
    print(
        f"  sensors={raw.sensor_ids} (anchor={raw.anchor_sensor_id}, sec={raw.secondary_sensor_id}), "
        f"rows={raw.t_us.size}, span_s={raw.t_s[-1] - raw.t_s[0]:.4f}"
    )

    grid = build_uniform_grid(raw)
    art = flag_artifacts(grid)
    print(
        f"  grid: N={grid.t_s.size}, dt={grid.dt_s:.6g}s ({1.0/max(grid.dt_s,1e-9):.1f} Hz), "
        f"dup={grid.dropped_duplicates}, interp_frac=({grid.interpolated_fraction_0:.3f}, {grid.interpolated_fraction_1:.3f})"
    )
    print(
        f"  artifacts: clips={art.clip_count}, gaps={art.gap_count}, spikes={art.spike_count}, "
        f"grid_notes={grid.metadata.get('notes', ())}"
    )

    pose = estimate_relative_pose(grid)
    print(
        f"  relative_pose: gyro_rmse={pose.gyro_residual_rmse_rad_s:.4f} rad/s, "
        f"accel_rmse={pose.accel_residual_rmse_m_s2:.4f} m/s^2, "
        f"lever_cond={pose.lever_arm_condition_number:.3e}, identifiable={pose.lever_arm_identifiable}"
    )

    regimes = detect_flight_regime(grid)
    counts = {}
    for seg in regimes:
        counts[seg.regime] = counts.get(seg.regime, 0) + seg.duration_s
    print("  regime_durations_s:", {k: round(v, 3) for k, v in counts.items()})
    return grid


def check_full_stream(grid, lambda_smooth: float, lambda_tv: float) -> None:
    print("\n=== 2. Full-Stream Check (SHAPE_SCOPE='full_stream') ===")
    static_est = solve_static_shape(grid, fuse_sensors=True, prefer_body_module=False)
    print(
        f"  static: rmse={static_est.residual_rmse:.4g}, rel_res={static_est.relative_residual:.4g}, "
        f"box=({static_est.box.a:.4g}, {static_est.box.b:.4g}, {static_est.box.c:.4g}), "
        f"feas={static_est.box.is_feasible}, viol={static_est.box.violated_inequalities}"
    )
    if static_est.notes:
        print("  static_notes:", static_est.notes)

    tv_est = fit_time_varying_inertia(
        grid,
        static_estimate=static_est,
        lambda_smooth=lambda_smooth,
        lambda_tv=lambda_tv,
    )
    print(
        f"  tv: rmse={tv_est.residual_rmse:.4g} (const={tv_est.const_residual_rmse:.4g}), "
        f"psd_clamped={tv_est.psd_clamped_frames}/{grid.t_s.size}"
    )
    if tv_est.notes:
        print("  tv_notes:", tv_est.notes)

    _summarize_dims("full_stream.tv.box_dims", tv_est.box_dims, tv_est.feasibility_mask)
    _audit_tensors("full_stream.tv.tensors", tv_est.t_s, tv_est.tensors)

    decomp = decompose_inertia_modes(tv_est.t_s, tv_est.tensors)
    print(
        f"  decomp: degen_frames={int(np.sum(decomp.degeneracy_mask))}/{grid.t_s.size}, "
        f"dim_var_norm={decomp.dimension_variation_norm:.4g}, "
        f"axis_rot_total_rad={decomp.axis_rotation_total_rad:.4g}"
    )


def check_campaign(grid, lambda_smooth: float, lambda_tv: float) -> None:
    print("\n=== 3. Campaign / Flight-Only Check (SHAPE_SCOPE='campaign') ===")
    campaign = reconstruct_all_throws(
        grid,
        use_impulse_fallback=True,
        fit_inertia=True,
        simulate_models=False,
        inertia_window="flight",
        inertia_smooth_omega=True,
        flight_accel_threshold_m_s2=3.2,
        min_flight_duration_s=0.12,
        keep_short_degraded=True,
        lambda_smooth=lambda_smooth,
        lambda_tv=lambda_tv,
    )
    throws = getattr(campaign, "throws", campaign)
    print(f"  throws_detected={len(throws)}")
    for i, th in enumerate(throws):
        seg = getattr(th, "segment", None)
        tv = getattr(th, "tv_inertia", None) or getattr(th, "inertia_tv", None)
        status = getattr(seg, "status", "?")
        flags = getattr(seg, "quality_flags", ())
        print(f"  throw[{i}] status={status} flags={flags}")
        if tv is not None and hasattr(tv, "box_dims"):
            _summarize_dims(f"throw[{i}].box_dims", tv.box_dims, getattr(tv, "feasibility_mask", None))
            _audit_tensors(f"throw[{i}].tensors", tv.t_s, tv.tensors)
            if getattr(tv, "notes", None):
                print(f"    notes={tv.notes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose c=0 cuboid collapse in IMU inertia pipeline.")
    parser.add_argument("--csv", type=Path, default=Path("modeling/experiments/csv/throw_101.csv"))
    parser.add_argument("--lambda-smooth", type=float, default=0.08)
    parser.add_argument("--lambda-tv", type=float, default=0.04)
    args = parser.parse_args()

    grid = check_csv_and_grid(args.csv)
    check_full_stream(grid, args.lambda_smooth, args.lambda_tv)
    check_campaign(grid, args.lambda_smooth, args.lambda_tv)


if __name__ == "__main__":
    main()