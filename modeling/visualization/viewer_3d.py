"""Interactive 3D viewer updating morphing box vertices in-place with throw switching."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..schemas import CampaignScene, FlightScene


class InteractiveBoxViewer:
    """In-place vertex-updating 3D viewer supporting single-throw and campaign playback.

    Keeps a single ``Poly3DCollection``, principal-axis line artists, sensor markers,
    and optional ``v0`` vector arrow alive, mutating only coordinates per frame.
    """

    def __init__(
        self,
        scene: FlightScene | None = None,
        *,
        campaign_scene: CampaignScene | None = None,
        throw_index: int = 0,
        title: str = "Interactive Morphing Box Viewer",
    ) -> None:
        if scene is None and campaign_scene is None:
            raise ValueError("Provide either `scene` or `campaign_scene`.")
        self.campaign_scene = campaign_scene
        self._throw_index = int(throw_index)
        if campaign_scene is not None and campaign_scene.throw_scenes:
            k = int(np.clip(throw_index, 0, len(campaign_scene.throw_scenes) - 1))
            self._throw_index = k
            self.scene = campaign_scene.throw_scenes[k]
        else:
            assert scene is not None
            self.scene = scene

        self.title = title
        self._frame_idx = 0
        self._fig: Any = None
        self._ax: Any = None
        self._poly: Any = None
        self._axis_lines: list[Any] = []
        self._s0_pt: Any = None
        self._s1_pt: Any = None
        self._arc_line: Any = None
        self._v0_line: Any = None
        self._hud: Any = None
        self._slider: Any = None
        self._throw_slider: Any = None
        self._axis_len = max(float(np.max(self.scene.box_dims)) * 0.9, 0.35)

    def select_throw(self, throw_index: int) -> None:
        """Switch the active throw when viewing a ``CampaignScene``."""
        if self.campaign_scene is None or not self.campaign_scene.throw_scenes:
            return
        k = int(np.clip(throw_index, 0, len(self.campaign_scene.throw_scenes) - 1))
        self._throw_index = k
        self.scene = self.campaign_scene.throw_scenes[k]
        self._axis_len = max(float(np.max(self.scene.box_dims)) * 0.9, 0.35)
        if self._arc_line is not None:
            centers = np.mean(self.scene.vertices, axis=1)
            self._arc_line.set_data(centers[:, 0], centers[:, 1])
            self._arc_line.set_3d_properties(centers[:, 2])
        self._update_v0_arrow()
        if self._slider is not None:
            self._slider.valmax = max(0, self.scene.t_s.size - 1)
            self._slider.ax.set_xlim(0, max(1, self.scene.t_s.size - 1))
        self.set_frame(0)

    def _update_v0_arrow(self) -> None:
        if self._v0_line is None:
            return
        if "v0_world" not in self.scene.metadata:
            self._v0_line.set_data([], [])
            self._v0_line.set_3d_properties([])
            return
        r0 = np.asarray(
            self.scene.metadata.get("r0_world", np.mean(self.scene.vertices[0], axis=0)),
            dtype=np.float64,
        )
        v0 = np.asarray(self.scene.metadata["v0_world"], dtype=np.float64)
        vn = float(np.linalg.norm(v0))
        if vn < 1e-6:
            return
        tip = r0 + (v0 / vn) * (self._axis_len * 1.4)
        self._v0_line.set_data([r0[0], tip[0]], [r0[1], tip[1]])
        self._v0_line.set_3d_properties([r0[2], tip[2]])

    def _build_scene_artists(self) -> None:
        try:
            import matplotlib.pyplot as plt
            from matplotlib.widgets import Slider
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        except ImportError as exc:
            raise ImportError(
                "InteractiveBoxViewer requires optional dependency 'matplotlib'. "
                "Install it with `pip install matplotlib`."
            ) from exc

        min_pt = np.min(self.scene.vertices, axis=(0, 1))
        max_pt = np.max(self.scene.vertices, axis=(0, 1))
        mid = 0.5 * (min_pt + max_pt)
        half_ext = max(float(np.max(max_pt - min_pt)) * 0.7, 0.5)

        self._fig = plt.figure(figsize=(8.4, 7.6))
        self._ax = self._fig.add_axes([0.05, 0.16, 0.90, 0.76], projection="3d")
        self._ax.set_xlim(mid[0] - half_ext, mid[0] + half_ext)
        self._ax.set_ylim(mid[1] - half_ext, mid[1] + half_ext)
        self._ax.set_zlim(mid[2] - half_ext, mid[2] + half_ext)
        self._ax.set_box_aspect((1, 1, 1))
        self._ax.set_title(self.title)

        centers = np.mean(self.scene.vertices, axis=1)
        (self._arc_line,) = self._ax.plot(
            centers[:, 0], centers[:, 1], centers[:, 2], color="#64748b", lw=1.2, alpha=0.65, label="arc"
        )
        (self._v0_line,) = self._ax.plot([], [], [], color="#dc2626", lw=2.2, label="v0")
        self._update_v0_arrow()

        verts0 = [self.scene.vertices[0][tri] for tri in self.scene.faces]
        self._poly = Poly3DCollection(
            verts0,
            alpha=0.42,
            facecolor="#0ea5e9",
            edgecolor="#0f172a",
            linewidths=0.8,
        )
        self._ax.add_collection3d(self._poly)

        self._axis_lines = []
        for color in ("#ef4444", "#22c55e", "#3b82f6"):
            (ln,) = self._ax.plot([0, 0], [0, 0], [0, 0], color=color, lw=2.4)
            self._axis_lines.append(ln)

        (self._s0_pt,) = self._ax.plot([], [], [], "o", color="#f59e0b", markersize=8, label="sensor 0")
        (self._s1_pt,) = self._ax.plot([], [], [], "s", color="#ec4899", markersize=8, label="sensor 1")
        self._ax.legend(loc="upper left", fontsize=8)
        self._hud = self._ax.text2D(0.02, 0.02, "", transform=self._ax.transAxes, fontsize=9)

        slider_ax = self._fig.add_axes([0.16, 0.07, 0.68, 0.03])
        self._slider = Slider(
            slider_ax,
            "Frame",
            0,
            max(0, self.scene.t_s.size - 1),
            valinit=0,
            valstep=1,
        )
        self._slider.on_changed(lambda val: self.set_frame(int(val)))

        if self.campaign_scene is not None and len(self.campaign_scene.throw_scenes) > 1:
            throw_ax = self._fig.add_axes([0.16, 0.025, 0.68, 0.03])
            self._throw_slider = Slider(
                throw_ax,
                "Throw",
                0,
                len(self.campaign_scene.throw_scenes) - 1,
                valinit=self._throw_index,
                valstep=1,
            )
            self._throw_slider.on_changed(lambda val: self.select_throw(int(val)))

        self.set_frame(0)

    def set_frame(self, frame_idx: int) -> None:
        """Update existing mesh vertices, axes, and sensor markers in-place for frame ``frame_idx``."""
        k = int(np.clip(frame_idx, 0, self.scene.t_s.size - 1))
        self._frame_idx = k
        if self._poly is None:
            return

        verts_k = self.scene.vertices[k]
        self._poly.set_verts([verts_k[tri] for tri in self.scene.faces])

        center = np.mean(verts_k, axis=0)
        for i, ln in enumerate(self._axis_lines):
            tip = center + self.scene.principal_axes_world[k, :, i] * self._axis_len
            ln.set_data([center[0], tip[0]], [center[1], tip[1]])
            ln.set_3d_properties([center[2], tip[2]])

        s0 = self.scene.sensor_0_pos_world[k]
        s1 = self.scene.sensor_1_pos_world[k]
        self._s0_pt.set_data([s0[0]], [s0[1]])
        self._s0_pt.set_3d_properties([s0[2]])
        self._s1_pt.set_data([s1[0]], [s1[1]])
        self._s1_pt.set_3d_properties([s1[2]])

        dims = self.scene.box_dims[k]
        t_lbl = self.scene.metadata.get("throw_id", "single")
        self._hud.set_text(
            f"{t_lbl} | t={self.scene.t_s[k]:.3f}s | "
            f"(a,b,c)=({dims[0]:.3f}, {dims[1]:.3f}, {dims[2]:.3f}) | "
            f"axis_rot={np.degrees(self.scene.axis_rotation_angles_rad[k]):.2f} deg"
        )
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def show(self) -> None:
        """Open the interactive viewer window."""
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._build_scene_artists()
        plt.show()
