"""Synthetic verification suite for the two-sensor inertia modeling pipeline.

Covers:
(a) Exact 2-sensor ``throw_2.csv`` long-format loading (plus arbitrary non-{0,1} subset).
(b) Constant-I recovery from synthetic torque-free rigid flight with rotated sensor 1.
(c) Smooth and step I(t) morphing recovery with regularization ablation.
(d) Equivalent-box triangle-inequality validation and feasible cone projection fallback.

Run with:
    python3 -m unittest modeling.tests.test_modeling -v
"""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modeling.estimation import (
    compute_sliding_inertia,
    estimate_relative_pose,
    fit_time_varying_inertia,
    merge_window_estimates,
    solve_static_shape,
)
from modeling.geometry import (
    inertia_to_box_dims,
    reconstruct_tensor_from_box,
    validate_box_feasibility,
)
from modeling.ingest import (
    build_uniform_grid,
    detect_flight_regime,
    flag_artifacts,
    load_two_sensor_csv,
)
from modeling.reporting import build_comparison_report
from modeling.schemas import SensorModelConfig
from modeling.simulation import (
    apply_sensor_model,
    build_hybrid_scenario,
    simulate_rigid_flight,
)


def _rotation_matrix_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Rz @ Ry @ Rx


def _write_long_csv(
    path: Path,
    grid,
    *,
    sensor_a: int = 0,
    sensor_b: int = 1,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["t_us", "sensor", "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s"]
        )
        for k in range(grid.t_s.size):
            t_us_a = int(round(grid.t_s[k] * 1e6))
            # Slightly offset sensor b timestamps to exercise interpolation onto common grid.
            t_us_b = t_us_a + 500
            a0, g0 = grid.accel_0[k], grid.gyro_0[k]
            a1, g1 = grid.accel_1[k], grid.gyro_1[k]
            writer.writerow([t_us_a, sensor_a, a0[0], a0[1], a0[2], g0[0], g0[1], g0[2]])
            writer.writerow([t_us_b, sensor_b, a1[0], a1[1], a1[2], g1[0], g1[1], g1[2]])


class TestModelingPipeline(unittest.TestCase):
    def test_a_two_sensor_throw2_csv_loading(self) -> None:
        """(a) Load long-format throw_2.csv with 2 sensors and arbitrary subset IDs."""
        I_true = reconstruct_tensor_from_box(0.30, 0.18, 0.10, mass_kg=0.8)
        traj = simulate_rigid_flight(I_true, np.array([3.5, 2.2, 4.1]), duration_s=0.6, dt_s=0.005)
        grid_src = apply_sensor_model(traj, SensorModelConfig(seed=42))

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "throw_2.csv"
            _write_long_csv(csv_path, grid_src, sensor_a=0, sensor_b=1)

            raw = load_two_sensor_csv(csv_path)
            self.assertEqual(raw.sensor_ids, (0, 1))
            self.assertEqual(raw.anchor_sensor_id, 0)
            self.assertEqual(raw.secondary_sensor_id, 1)

            grid = build_uniform_grid(raw, dt_s=0.005)
            self.assertGreater(grid.t_s.size, 80)
            self.assertTrue(np.allclose(np.diff(grid.t_s), 0.005, atol=1e-9))
            # overlap_start = max(t0[0], t1[0]) = t1[0], so the grid aligns to sensor 1
            # and linearly interpolates sensor 0.
            self.assertGreater(grid.interpolated_fraction_0, 0.5)
            self.assertAlmostEqual(grid.interpolated_fraction_1, 0.0, places=6)

            segs = detect_flight_regime(grid)
            self.assertTrue(any(s.regime == "flight" for s in segs))
            arts = flag_artifacts(grid)
            self.assertEqual(arts.clip_count, 0)

            # Arbitrary non-{0, 1} sensor pair (never hardcode sensor == 2)
            csv_pair = Path(tmp) / "pair_1_3.csv"
            _write_long_csv(csv_pair, grid_src, sensor_a=1, sensor_b=3)
            raw_pair = load_two_sensor_csv(csv_pair)
            self.assertEqual(raw_pair.sensor_ids, (1, 3))
            self.assertEqual(raw_pair.anchor_sensor_id, 1)

    def test_b_constant_inertia_recovery_and_pose(self) -> None:
        """(b) Recover constant symmetric I and relative pose C_1 from dual-IMU rigid flight."""
        I_true = reconstruct_tensor_from_box(0.42, 0.24, 0.11, mass_kg=1.0)
        I_true_unit = I_true / np.trace(I_true)
        C1_true = _rotation_matrix_zyx(0.45, -0.25, 0.80)
        r01_true = np.array([0.09, -0.05, 0.04], dtype=np.float64)

        traj = simulate_rigid_flight(
            I_true,
            np.array([4.2, 2.9, 5.1]),
            duration_s=1.2,
            dt_s=0.004,
            C_1=C1_true,
            r_01_m=r01_true,
        )
        grid = apply_sensor_model(
            traj,
            SensorModelConfig(accel_noise_std=0.02, gyro_noise_std=0.008, seed=7),
        )

        pose = estimate_relative_pose(grid)
        rot_err = np.arccos(np.clip(0.5 * (np.trace(pose.C_1.T @ C1_true) - 1.0), -1.0, 1.0))
        self.assertLess(rot_err, 0.02)
        self.assertLess(np.linalg.norm(pose.r_01_m - r01_true), 0.03)

        est = solve_static_shape(grid, relative_pose=pose)
        self.assertTrue(est.identifiability.is_identifiable)
        # Check symmetry invariant and accurate normalized tensor recovery
        self.assertTrue(np.allclose(est.inertia, est.inertia.T, atol=1e-12))
        rel_err = np.linalg.norm(est.inertia - I_true_unit, ord="fro") / np.linalg.norm(
            I_true_unit, ord="fro"
        )
        self.assertLess(rel_err, 0.05)

        # Sliding windows should remain consistent with static I
        windows = compute_sliding_inertia(grid, window_samples=50, step_samples=20)
        merged_I, _, _ = merge_window_estimates(windows, grid.t_s)
        self.assertEqual(merged_I.shape, (grid.t_s.size, 3, 3))

        # TV fit on rigid flight with noise must NOT falsely claim morphing
        tv_rigid = fit_time_varying_inertia(
            grid,
            static_estimate=est,
            lambda_smooth=0.2,
            lambda_tv=0.1,
            gyro_noise_floor=0.015,
        )
        self.assertFalse(tv_rigid.morph_score.is_morphing_likely)

    def test_c_morphing_recovery_and_regularization_ablation(self) -> None:
        """(c) Recover smooth & step I(t) morphing and verify regularization ablation."""
        I_start = reconstruct_tensor_from_box(0.45, 0.16, 0.12, mass_kg=1.0)
        I_end = reconstruct_tensor_from_box(0.16, 0.44, 0.18, mass_kg=1.0)

        for mode in ("smooth", "step"):
            traj = build_hybrid_scenario(
                I_start,
                I_end,
                np.array([4.0, 2.8, 3.6]),
                duration_s=1.4,
                dt_s=0.005,
                transition_mode=mode,
            )
            # Check angular momentum conservation from dI/dt * omega term
            self.assertLess(traj.metadata["relative_angular_momentum_drift"], 1e-4)

            grid = apply_sensor_model(
                traj,
                SensorModelConfig(accel_noise_std=0.01, gyro_noise_std=0.006, seed=11),
            )
            static_est = solve_static_shape(grid)

            # Regularization ablation: weak vs tuned vs overly strong regularization
            tv_weak = fit_time_varying_inertia(
                grid, static_estimate=static_est, lambda_smooth=1e-4, lambda_tv=1e-4
            )
            tv_tuned = fit_time_varying_inertia(
                grid, static_estimate=static_est, lambda_smooth=0.08, lambda_tv=0.06
            )
            tv_strong = fit_time_varying_inertia(
                grid, static_estimate=static_est, lambda_smooth=20.0, lambda_tv=20.0
            )

            # TV fit should drastically beat const_I residuals on morphing data
            self.assertLess(tv_tuned.residual_rmse, 0.55 * tv_tuned.const_residual_rmse)
            # Strong regularization collapses toward constant I (smaller box variation than tuned)
            self.assertLess(
                tv_strong.decomposition.dimension_variation_norm,
                tv_tuned.decomposition.dimension_variation_norm,
            )
            # Tuned regularization should have smoother frame-to-frame jitter than near-zero reg
            jitter_weak = float(np.mean(np.linalg.norm(np.diff(tv_weak.thetas, axis=0), axis=1)))
            jitter_tuned = float(np.mean(np.linalg.norm(np.diff(tv_tuned.thetas, axis=0), axis=1)))
            self.assertLessEqual(jitter_tuned, jitter_weak)

            report = build_comparison_report(grid, static_est, tv_tuned)
            self.assertGreater(report.rmse_reduction_pct, 30.0)

    def test_d_box_triangle_inequality_fallback(self) -> None:
        """(d) Detect triangle-inequality violation and project onto nearest solid box."""
        # Impossible solid moments: I1 + I2 = 0.25 < I3 = 0.75
        bad_moments = np.array([0.10, 0.15, 0.75], dtype=np.float64)
        is_feas, is_degen, violations, projected, proj_res = validate_box_feasibility(bad_moments)
        self.assertFalse(is_feas)
        self.assertTrue(is_degen)
        self.assertIn("I1 + I2 < I3", violations)
        self.assertGreater(proj_res, 0.0)
        # Projected point must satisfy the triangle inequality tightly
        self.assertGreaterEqual(projected[0] + projected[1] + 1e-8, projected[2])

        # Verify inertia_to_box_dims propagates fallback flags and scaling caveat
        I_bad = np.diag(bad_moments)
        box = inertia_to_box_dims(I_bad)
        self.assertFalse(box.is_feasible)
        self.assertTrue(box.is_degenerate)
        self.assertIn("Relative box proportions", box.scale_caveat)
        self.assertGreaterEqual(box.a, 0.0)
        self.assertGreaterEqual(box.b, 0.0)
        self.assertGreaterEqual(box.c, 0.0)


if __name__ == "__main__":
    unittest.main()
