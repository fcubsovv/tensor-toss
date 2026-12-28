"""Synthetic tests for pure replay-window visualization (report/payload contract).

No host/body imports: payloads are built directly from the documented dict
contract.  Rendering tests force the Agg backend and verify files are saved
without requiring a display.
"""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import matplotlib
matplotlib.use("Agg", force=True)

from modeling.geometry.mesh_builder import _UNIT_CORNERS
from modeling.visualization.throw_replay import (
    ReplayWindowScene,
    SensorPose,
    build_replay_scene,
    default_window_index,
    list_replay_windows,
    render_throw_replay,
    save_throw_still,
)


def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _quat_z(angle: float) -> list[float]:
    return [math.cos(0.5 * angle), 0.0, 0.0, math.sin(0.5 * angle)]


def _quat_x(angle: float) -> list[float]:
    return [math.cos(0.5 * angle), math.sin(0.5 * angle), 0.0, 0.0]


def _make_payload(n: int = 4):
    sides = np.array([
        [0.5, 1.0, 2.0],
        [0.6, 1.0, 1.0 / 0.6],
        [0.7, 0.9, 1.0 / 0.63],
        [0.8, 0.8, 1.0 / 0.64],
    ], dtype=float)
    if n != 4:
        sides = np.tile(sides[0], (n, 1))
    t = np.arange(n, dtype=float) * 0.1
    position = np.zeros((n, 3), dtype=float)
    if n > 1:
        position[:, 0] = np.linspace(0.0, 0.15, n)
        position[:, 2] = np.sin(np.linspace(0.0, 1.5, n)) * 0.06
    inertia = np.tile(np.diag([0.2, 0.3, 0.5]), (n, 1, 1))
    if n > 2:
        inertia[2] = np.array([
            [0.25, 0.05, 0.0],
            [0.05, 0.25, 0.0],
            [0.0, 0.0, 0.5],
        ])
    frames0 = {
        "t": t.tolist(),
        "q": [[1.0, 0.0, 0.0, 0.0]] * n,
        "box_q": [[1.0, 0.0, 0.0, 0.0]] * n,
        "position": position.tolist(),
        "box_sides": sides.tolist(),
        "omega": [[float(k), 0.5 * k, 0.0] for k in range(n)],
        "residual": [0.01 * (k + 1) for k in range(n)],
        "inertia": inertia.tolist(),
        "inertia_valid": [bool(k != 1) for k in range(n)],
    }
    frames1 = copy.deepcopy(frames0)
    frame_dicts = (frames0, frames1)

    cm = [0.01, -0.02, 0.03]
    positions = [[0.0, 0.0, 0.0], [0.05, 0.02, -0.03]]
    rotations = [np.eye(3).tolist(), _rz(0.5 * math.pi).tolist()]
    report = {
        "title": "Synthetic · replay",
        "source": {"name": "synthetic.csv", "kind": "csv"},
        "fit": {
            "body": {
                "cm_m": cm,
                "sensor_positions_m": positions,
                "sensor_rotations_C": rotations,
                "sensor_ids": [0, 1],
            },
        },
        "windows": [
            {
                "index": 0,
                "label": "Throw 1",
                "included": True,
                "quality": "ok",
                "anchor_kind": "rest",
                "anchor_span_s": [0.0, 0.35],
                "release_velocity_m_s": [1.0, -0.5, 2.0],
                "note": "",
            },
            {
                "index": 1,
                "label": "Throw 2",
                "included": False,
                "quality": "warn",
                "anchor_kind": "none",
                "anchor_span_s": None,
                "release_velocity_m_s": [0.5, 0.0, 1.0],
                "note": "excluded from fit",
            },
        ],
    }
    payload = {
        "report": report,
        "replay": {
            "mode": "auto",
            "box_scale_m": 0.12,
            "box_scale_source": "passport",
            "windows": [copy.deepcopy(frame_dicts[0]),
                        copy.deepcopy(frame_dicts[1])],
        },
    }
    return payload


class TestReplaySceneBuilder(unittest.TestCase):
    def test_quaternion_conversion_and_box_vertices(self) -> None:
        payload = _make_payload()
        frame = payload["replay"]["windows"][0]
        q_z = _quat_z(0.5 * math.pi)
        q_x = _quat_x(0.5 * math.pi)
        frame["q"] = [q_z] * 4
        frame["box_q"] = [q_x] * 4
        frame["box_sides"] = [[1.0, 1.0, 1.0]] * 4
        frame["position"] = [[0.0, 0.0, 0.0]] * 4
        payload["replay"]["box_scale_m"] = 0.5
        payload["replay"]["box_scale_source"] = "default"

        scene = build_replay_scene(payload)
        self.assertIsInstance(scene, ReplayWindowScene)
        self.assertTrue(np.allclose(
            scene.rotation_body_world[0], _rz(0.5 * math.pi), atol=1e-12,
        ))
        self.assertTrue(np.allclose(
            scene.rotation_box_world[0], _rx(0.5 * math.pi), atol=1e-12,
        ))
        self.assertTrue(np.allclose(scene.box_sides_scaled, 0.5))
        expected_v0 = _rx(0.5 * math.pi) @ (_UNIT_CORNERS[0] * 0.5)
        self.assertTrue(np.allclose(scene.box_vertices_world_m[0, 0], expected_v0))
        self.assertEqual(scene.box_vertices_world_m.shape, (4, 8, 3))
        self.assertEqual(scene.box_faces.shape, (12, 3))

    def test_box_scaling_and_sensor_world_placement_C_transpose(self) -> None:
        payload = _make_payload()
        angle = math.pi / 4.0
        q_body = _quat_z(angle)
        for frame in payload["replay"]["windows"]:
            frame["q"] = [q_body] * 4
            frame["box_q"] = [q_body] * 4

        scene = build_replay_scene(payload)
        sides = np.asarray(payload["replay"]["windows"][0]["box_sides"], float)
        self.assertTrue(np.allclose(
            scene.box_sides, sides,
        ))
        self.assertTrue(np.allclose(
            scene.box_sides_scaled, sides * 0.12, atol=1e-12,
        ))
        # Identity box rotation? No, box_q is Rz(45); verify vertex formula.
        R_box = _rz(angle)
        pos0 = np.asarray(payload["replay"]["windows"][0]["position"][0], float)
        expected_v = pos0 + R_box @ (_UNIT_CORNERS[0] * sides[0] * 0.12)
        self.assertTrue(np.allclose(
            scene.box_vertices_world_m[0, 0], expected_v, atol=1e-12,
        ))

        # Sensor poses: offset = p_i - c, rotation_sensor_to_body = C_i.T.
        cm = np.array([0.01, -0.02, 0.03])
        p = np.array([[0.0, 0.0, 0.0], [0.05, 0.02, -0.03]])
        C1 = _rz(0.5 * math.pi)
        self.assertEqual(len(scene.sensor_poses), 2)
        self.assertIsInstance(scene.sensor_poses[0], SensorPose)
        for row, pose in enumerate(scene.sensor_poses):
            self.assertEqual(pose.sensor_id, row)
            self.assertTrue(np.allclose(pose.offset_body_m, p[row] - cm))
        self.assertTrue(np.allclose(
            scene.sensor_poses[1].rotation_sensor_to_body, C1.T,
        ))

        R_body = _rz(angle)
        pos = np.asarray(payload["replay"]["windows"][0]["position"], float)
        for k in (0, 2):
            expected_pos = pos[k] + R_body @ (p[1] - cm)
            self.assertTrue(np.allclose(
                scene.sensor_positions_world_m[k, 1], expected_pos,
            ))
            expected_rot = R_body @ C1.T
            self.assertTrue(np.allclose(
                scene.sensor_rotations_world[k, 1], expected_rot,
            ))
        # Explicit convention check: sensor-local x -> body R_body @ C.T @ x.
        local_x = np.array([1.0, 0.0, 0.0])
        got_dir = scene.sensor_rotations_world[0, 1] @ local_x
        self.assertTrue(np.allclose(got_dir, R_body @ C1.T @ local_x))
        self.assertTrue(np.allclose(got_dir, R_body @ np.array([0.0, -1.0, 0.0])))
        self.assertFalse(np.allclose(got_dir, R_body @ C1 @ local_x))

    def test_v0_anchor_propagation_and_window_selection(self) -> None:
        payload = _make_payload()
        entries = list_replay_windows(payload)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["label"], "Throw 1")
        self.assertTrue(entries[0]["included"])
        self.assertFalse(entries[1]["included"])
        self.assertEqual(entries[0]["n_frames"], 4)

        scene0 = build_replay_scene(payload)
        self.assertEqual(scene0.window_index, 0)
        self.assertTrue(np.allclose(
            scene0.velocity0_world_m_s, [1.0, -0.5, 2.0],
        ))
        self.assertEqual(scene0.anchor_kind, "rest")
        self.assertEqual(scene0.anchor_span_s, (0.0, 0.35))
        self.assertEqual(scene0.box_scale_m, 0.12)
        self.assertEqual(scene0.box_scale_source, "passport")
        self.assertEqual(scene0.label, "Throw 1")
        self.assertTrue(scene0.included)

        scene1 = build_replay_scene(payload, window_index=1)
        self.assertEqual(scene1.window_index, 1)
        self.assertTrue(np.allclose(
            scene1.velocity0_world_m_s, [0.5, 0.0, 1.0],
        ))
        self.assertEqual(scene1.anchor_kind, "none")
        self.assertIsNone(scene1.anchor_span_s)
        self.assertFalse(scene1.included)
        self.assertEqual(scene1.quality, "warn")

        override = build_replay_scene(payload, window_index=0, box_scale_m=0.3)
        self.assertEqual(override.box_scale_m, 0.3)
        self.assertEqual(override.box_scale_source, "override")
        self.assertTrue(np.allclose(
            override.box_sides_scaled, override.box_sides * 0.3,
        ))

        self.assertEqual(default_window_index(payload), 0)
        payload["report"]["windows"][0]["included"] = False
        payload["report"]["windows"][1]["included"] = True
        self.assertEqual(default_window_index(payload), 1)
        payload["report"]["windows"][1]["included"] = False
        self.assertEqual(default_window_index(payload), 0)

        empty = copy.deepcopy(payload)
        empty["replay"]["windows"] = []
        with self.assertRaises(ValueError):
            default_window_index(empty)
        with self.assertRaises(ValueError):
            build_replay_scene(empty)
        with self.assertRaises(ValueError):
            build_replay_scene(_make_payload(), window_index=99)
        with self.assertRaises(ValueError):
            build_replay_scene(_make_payload(), window_index=-1)

    def test_inertia_invalid_mask_and_missing_fallback(self) -> None:
        payload = _make_payload()
        scene = build_replay_scene(payload)
        frame = payload["replay"]["windows"][0]
        inertia = np.asarray(frame["inertia"], float)
        self.assertEqual(scene.inertia_body.shape, (4, 3, 3))
        self.assertTrue(np.allclose(scene.inertia_body, inertia))
        self.assertEqual(
            scene.inertia_valid.tolist(), [True, False, True, True],
        )
        self.assertEqual(scene.principal_moments.shape, (4, 3))
        self.assertTrue(np.allclose(
            scene.principal_moments, np.linalg.eigvalsh(inertia),
        ))
        self.assertTrue(np.all(np.diff(scene.principal_moments, axis=1) >= -1e-12))

        # Old payload: no inertia and no inertia_valid.
        old = _make_payload()
        old_frame = old["replay"]["windows"][0]
        del old_frame["inertia"]
        del old_frame["inertia_valid"]
        old_scene = build_replay_scene(old)
        self.assertIsNone(old_scene.inertia_body)
        self.assertIsNone(old_scene.principal_moments)
        self.assertEqual(old_scene.inertia_valid.shape, (4,))
        self.assertFalse(old_scene.inertia_valid.any())
        self.assertEqual(old_scene.box_vertices_world_m.shape, (4, 8, 3))

        # Inertia present but mask omitted: assume all frames valid.
        old2 = _make_payload()
        del old2["replay"]["windows"][0]["inertia_valid"]
        scene2 = build_replay_scene(old2)
        self.assertTrue(scene2.inertia_valid.all())

        # Old payload with box_scale_m but no box_scale_source:
        # source defaults to "default" and the scene still builds.
        old3 = _make_payload()
        del old3["replay"]["box_scale_source"]
        old3["replay"]["box_scale_m"] = 0.25
        scene3 = build_replay_scene(old3)
        self.assertEqual(scene3.box_scale_source, "default")
        self.assertEqual(scene3.box_scale_m, 0.25)
        self.assertTrue(np.allclose(
            scene3.box_sides_scaled, scene3.box_sides * 0.25,
        ))

        # Malformed quaternion length / mask shape fail cleanly.
        bad = _make_payload()
        bad["replay"]["windows"][0]["q"] = [[1.0, 0.0, 0.0]] * 4
        with self.assertRaises(ValueError):
            build_replay_scene(bad)
        bad_mask = _make_payload()
        bad_mask["replay"]["windows"][0]["inertia_valid"] = [True, False]
        with self.assertRaises(ValueError):
            build_replay_scene(bad_mask)


class TestReplayRenderer(unittest.TestCase):
    def test_still_png_and_missing_inertia_fallback(self) -> None:
        payload = _make_payload()
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "still.png"
            out = save_throw_still(payload, 2, png, window_index=0)
            self.assertEqual(out, png)
            self.assertTrue(png.is_file())
            self.assertGreater(png.stat().st_size, 0)

            old = _make_payload()
            del old["replay"]["windows"][0]["inertia"]
            del old["replay"]["windows"][0]["inertia_valid"]
            png_old = Path(tmp) / "old.png"
            save_throw_still(old, 0, png_old)
            self.assertTrue(png_old.is_file())
            self.assertGreater(png_old.stat().st_size, 0)

            with self.assertRaises(ValueError):
                save_throw_still(payload, 99, Path(tmp) / "bad.png")
            with self.assertRaises(ValueError):
                save_throw_still(payload, -1, Path(tmp) / "bad.png")

    def test_short_gif_without_display_or_show(self) -> None:
        payload = _make_payload(n=4)
        with tempfile.TemporaryDirectory() as tmp:
            gif = Path(tmp) / "anim.gif"
            with mock.patch("matplotlib.pyplot.show",
                            side_effect=AssertionError("show must not be called")):
                anim = render_throw_replay(
                    payload,
                    window_index=0,
                    output_path=gif,
                    fps=4,
                    stride=1,
                    show=False,
                )
            self.assertIsNotNone(anim)
            self.assertTrue(gif.is_file())
            self.assertGreater(gif.stat().st_size, 0)

            with self.assertRaises(ValueError):
                render_throw_replay(payload, output_path=Path(tmp) / "x.txt")


if __name__ == "__main__":
    unittest.main()
