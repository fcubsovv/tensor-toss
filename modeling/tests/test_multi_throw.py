"""Unit and integration tests for multi-throw splitting, trajectory reconstruction, and campaigns.

Covers:
(a) Synthetic multi-throw 2-sensor CSV recovery of per-throw ``v0`` and ``t_impact``.
(b) Degenerate/short/clipped throws and unanchored translation observability warnings.
(c) ``MultiThrowCampaign`` origin alignment, bundle export, and scene/throw_index assembly.

Run with:
    python3 -m unittest modeling.tests.test_multi_throw -v
"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from modeling.geometry import reconstruct_tensor_from_box
from modeling.ingest import (
    build_uniform_grid,
    extract_throw_windows,
    load_two_sensor_csv,
    split_throws_from_grid,
)
from modeling.reporting import export_campaign_bundle
from modeling.schemas import UniformGridFrame
from modeling.simulation import (
    align_throws_to_common_origin,
    estimate_launch_velocity,
    reconstruct_all_throws,
    reconstruct_single_throw,
    simulate_rigid_flight,
)
from modeling.visualization import assemble_campaign_scene, assemble_flight_scene


def _make_multi_throw_grid(
    *,
    dt_s: float = 0.005,
    flight_durations: tuple[float, ...] = (0.55, 0.72, 0.48),
    clip_throw_idx: int | None = None,
    include_short_false_trigger: bool = False,
) -> tuple[UniformGridFrame, list[tuple[float, float]]]:
    """Synthesize a continuous 2-sensor stream with rest -> launch -> flight -> impact -> settle."""
    g_rest = np.array([0.0, 0.0, 9.80665], dtype=np.float64)
    a0_parts: list[np.ndarray] = []
    g0_parts: list[np.ndarray] = []
    a1_parts: list[np.ndarray] = []
    g1_parts: list[np.ndarray] = []
    expected_windows: list[tuple[float, float]] = []

    I_box = reconstruct_tensor_from_box(0.36, 0.22, 0.12, mass_kg=0.9)
    t_cursor = 0

    def _append_block(a0: np.ndarray, g0: np.ndarray, a1: np.ndarray | None = None, g1: np.ndarray | None = None) -> None:
        nonlocal t_cursor
        a0_parts.append(a0)
        g0_parts.append(g0)
        a1_parts.append(a0.copy() if a1 is None else a1)
        g1_parts.append(g0.copy() if g1 is None else g1)
        t_cursor += a0.shape[0]

    # Initial rest
    n_rest = int(round(0.25 / dt_s))
    _append_block(np.tile(g_rest, (n_rest, 1)), np.zeros((n_rest, 3)))

    for idx, dur in enumerate(flight_durations):
        # Launch impulse
        n_launch = int(round(0.06 / dt_s))
        launch_a = np.tile(np.array([2.5, -1.0, 32.0]), (n_launch, 1))
        if clip_throw_idx == idx:
            launch_a[:] = np.array([0.0, 0.0, 160.0])  # clipped saturation
        _append_block(launch_a, np.tile(np.array([1.2, 0.8, 0.6]), (n_launch, 1)))

        t_launch_expected = t_cursor * dt_s
        # Free-fall rigid flight with distinct multi-axis spin
        w0 = np.array([3.6 + 0.5 * idx, 2.4, 4.1 - 0.3 * idx])
        traj = simulate_rigid_flight(I_box, w0, duration_s=dur, dt_s=dt_s)
        _append_block(traj.accel_0, traj.gyro_0, traj.accel_1, traj.gyro_1)
        t_impact_expected = t_cursor * dt_s
        expected_windows.append((t_launch_expected, t_impact_expected))

        # Impact spike
        n_imp = int(round(0.05 / dt_s))
        imp_a = np.tile(np.array([-4.0, 3.0, 48.0]), (n_imp, 1))
        if clip_throw_idx == idx:
            imp_a[:] = np.array([0.0, 0.0, 162.0])
        _append_block(imp_a, np.tile(np.array([-0.5, 0.4, 0.2]), (n_imp, 1)))

        # Settle / rest gap before next throw
        n_settle = int(round(0.32 / dt_s))
        _append_block(np.tile(g_rest, (n_settle, 1)), np.zeros((n_settle, 3)))

    if include_short_false_trigger:
        n_short = int(round(0.05 / dt_s))  # shorter than min_flight_duration_s
        _append_block(np.tile(np.array([0.2, 0.1, 0.5]), (n_short, 1)), np.zeros((n_short, 3)))
        _append_block(np.tile(g_rest, (n_rest, 1)), np.zeros((n_rest, 3)))

    a0_all = np.vstack(a0_parts)
    g0_all = np.vstack(g0_parts)
    a1_all = np.vstack(a1_parts)
    g1_all = np.vstack(g1_parts)
    t_s = np.arange(a0_all.shape[0], dtype=np.float64) * dt_s

    grid = UniformGridFrame(
        t_s=t_s,
        dt_s=dt_s,
        accel_0=a0_all,
        gyro_0=g0_all,
        accel_1=a1_all,
        gyro_1=g1_all,
        anchor_sensor_id=0,
        secondary_sensor_id=1,
        t0_us=0,
        overlap_start_s=0.0,
        overlap_end_s=float(t_s[-1]),
    )
    return grid, expected_windows


def _write_csv(path: Path, grid: UniformGridFrame) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["t_us", "sensor", "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s"]
        )
        for k in range(grid.t_s.size):
            t_us = int(round(grid.t_s[k] * 1e6))
            a0, g0 = grid.accel_0[k], grid.gyro_0[k]
            a1, g1 = grid.accel_1[k], grid.gyro_1[k]
            writer.writerow([t_us, 0, a0[0], a0[1], a0[2], g0[0], g0[1], g0[2]])
            writer.writerow([t_us, 1, a1[0], a1[1], a1[2], g1[0], g1[1], g1[2]])


class TestMultiThrowCampaign(unittest.TestCase):
    def test_a_synthetic_multi_throw_csv_v0_and_impact_recovery(self) -> None:
        """(a) Recover 3 throws from long-format CSV and verify per-throw v0 and t_impact."""
        durations = (0.55, 0.72, 0.48)
        grid_src, expected = _make_multi_throw_grid(flight_durations=durations)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "campaign_2sensor.csv"
            _write_csv(csv_path, grid_src)
            raw = load_two_sensor_csv(csv_path)
            grid = build_uniform_grid(raw, dt_s=0.005)

        segments = split_throws_from_grid(grid, min_flight_duration_s=0.20)
        self.assertEqual(len(segments), 3)

        # Verify non-mutating window extraction
        a0_before = grid.accel_0.copy()
        bundle = extract_throw_windows(grid, segments[0])
        bundle.flight.accel_0[:] = 999.0
        self.assertTrue(np.allclose(grid.accel_0, a0_before))

        r0_list = [np.array([0.0, 0.0, 1.0]), np.array([1.5, 0.0, 1.0]), np.array([3.0, 0.5, 1.0])]
        r_imp_list = [np.array([1.2, 0.4, 0.0]), np.array([3.1, -0.3, 0.0]), np.array([4.1, 1.1, 0.0])]
        g = np.array([0.0, 0.0, -9.80665])

        campaign = reconstruct_all_throws(
            grid,
            r0=r0_list,
            r_impact=r_imp_list,
            fit_inertia=True,
            simulate_models=True,
            min_flight_duration_s=0.20,
        )
        self.assertEqual(campaign.throw_count, 3)
        self.assertEqual(campaign.ok_count, 3)

        for idx, th in enumerate(campaign.throws):
            _, exp_imp = expected[idx]
            self.assertLess(abs(th.impact.t_impact_s - exp_imp), 0.12)
            T = th.launch.flight_duration_s
            v0_true = (r_imp_list[idx] - r0_list[idx] - 0.5 * g * (T * T)) / T
            self.assertTrue(th.launch.translation_observable)
            self.assertLess(np.linalg.norm(th.launch.v0 - v0_true), 0.08)
            self.assertTrue(th.impact.detected)
            self.assertIsNotNone(th.const_sim)
            self.assertIsNotNone(th.var_sim)

    def test_b_degenerate_clipped_and_unanchored_warnings(self) -> None:
        """(b) Unanchored translation, clipped impacts, and short throws emit degraded warnings without crashing."""
        grid, _ = _make_multi_throw_grid(
            flight_durations=(0.50, 0.55),
            clip_throw_idx=1,
            include_short_false_trigger=True,
        )

        # Unanchored launch velocity explicitly marks unobservability
        _, mode, observable, _, notes = estimate_launch_velocity(0.6)
        self.assertEqual(mode, "unanchored")
        self.assertFalse(observable)
        self.assertTrue(any("unobservable" in n.lower() for n in notes))

        # Height-drop-only keeps horizontal components unobservable
        _, h_mode, h_obs, h_unc, _ = estimate_launch_velocity(0.6, height_drop_m=-1.0)
        self.assertEqual(h_mode, "height_drop_only")
        self.assertFalse(h_obs)
        self.assertGreater(h_unc[0], 1.0)

        # Clipped + short throws degrade cleanly instead of crashing
        segments = split_throws_from_grid(
            grid,
            min_flight_duration_s=0.15,
            keep_short_degraded=True,
        )
        self.assertGreaterEqual(len(segments), 3)
        self.assertEqual(segments[1].status, "degraded")
        self.assertTrue(segments[1].clipped)
        self.assertEqual(segments[-1].status, "degraded")
        self.assertIn("short_flight", segments[-1].quality_flags)

        rec_clipped = reconstruct_single_throw(grid, segments[1])
        self.assertFalse(rec_clipped.launch.translation_observable)
        self.assertTrue(rec_clipped.impact.clipped)
        self.assertEqual(rec_clipped.status, "degraded")

    def test_c_campaign_alignment_export_and_scene(self) -> None:
        """(c) Test common-origin alignment, JSON/CSV/MD bundle export, and campaign/throw_index scenes."""
        grid, _ = _make_multi_throw_grid(flight_durations=(0.52, 0.60))
        r0_list = [np.array([0.2, 0.1, 1.0]), np.array([2.0, -0.5, 1.2])]
        r_imp_list = [np.array([1.1, 0.4, 0.0]), np.array([3.2, -0.1, 0.0])]

        campaign = reconstruct_all_throws(
            grid,
            r0=r0_list,
            r_impact=r_imp_list,
            fit_inertia=True,
            simulate_models=False,
        )
        self.assertEqual(campaign.throw_count, 2)

        aligned = align_throws_to_common_origin(campaign, mode="common_origin")
        self.assertEqual(aligned.origin_mode, "common_origin")
        for th in aligned.throws:
            self.assertTrue(np.allclose(th.r_world[0], np.zeros(3), atol=1e-12))

        camp_scene = assemble_campaign_scene(grid, aligned)
        self.assertEqual(len(camp_scene.throw_scenes), 2)
        self.assertEqual(camp_scene.r0_markers.shape, (2, 3))
        self.assertEqual(camp_scene.v0_vectors.shape, (2, 3))
        self.assertEqual(camp_scene.impact_markers.shape, (2, 3))

        single_scene = assemble_flight_scene(grid, campaign=aligned, throw_index=1)
        self.assertEqual(single_scene.metadata["throw_id"], "throw_1")
        self.assertIn("v0_world", single_scene.metadata)

        with tempfile.TemporaryDirectory() as tmp:
            paths = export_campaign_bundle(aligned, tmp)
            self.assertTrue(paths["json"].exists())
            self.assertTrue(paths["csv"].exists())
            self.assertTrue(paths["markdown"].exists())

            data = json.loads(paths["json"].read_text(encoding="utf-8"))
            self.assertEqual(data["throw_count"], 2)
            self.assertEqual(len(data["throws"]), 2)
            self.assertIn("rmse_const_I", data["throws"][0])

            md_text = paths["markdown"].read_text(encoding="utf-8")
            self.assertIn("throw_0", md_text)
            self.assertIn("v0_vec", md_text)


if __name__ == "__main__":
    unittest.main()
