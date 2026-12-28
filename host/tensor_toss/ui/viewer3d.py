"""Общий Tkinter Canvas 3D-вид: камера, проекция и примитивы сцены.

`Canvas3D` — только отрисовка (орбита/панорама/масштаб и примитивы).
`Viewer3D` показывает ориентацию платы и линейное ускорение live-потока;
офлайн-реплей использует тот же Canvas3D в `ui/playback.py`.
"""
from __future__ import annotations

import math
import tkinter as tk

from ..model.math3d import Quat, Vec3

# Единый параллелепипед датчика (полуразмеры) и грани с нормалями.
SENSOR_HALF_EXTENTS = (0.035, 0.022, 0.005)
_HX, _HY, _HZ = SENSOR_HALF_EXTENTS
SENSOR_VERTS = (
    Vec3(-_HX, -_HY, -_HZ), Vec3(_HX, -_HY, -_HZ),
    Vec3(_HX, _HY, -_HZ), Vec3(-_HX, _HY, -_HZ),
    Vec3(-_HX, -_HY, _HZ), Vec3(_HX, -_HY, _HZ),
    Vec3(_HX, _HY, _HZ), Vec3(-_HX, _HY, _HZ),
)
# (индексы вершин, нормаль, цвет)
CUBE_FACES = (
    ((4, 5, 6, 7), Vec3(0.0, 0.0, 1.0), "#2a9d8f"),
    ((0, 3, 2, 1), Vec3(0.0, 0.0, -1.0), "#174f4a"),
    ((0, 1, 5, 4), Vec3(0.0, -1.0, 0.0), "#3bb3a4"),
    ((3, 7, 6, 2), Vec3(0.0, 1.0, 0.0), "#1f6f67"),
    ((0, 4, 7, 3), Vec3(-1.0, 0.0, 0.0), "#2a7f77"),
    ((1, 2, 6, 5), Vec3(1.0, 0.0, 0.0), "#45c4b0"),
)
_WORLD_Z = Vec3(0.0, 0.0, 1.0)
_BG = "#0b1117"


class Camera:
    """Ортографическая камера: азимут/угол места, панорама в мире и zoom."""

    def __init__(self, azimuth: float, elevation: float, zoom: float = 1.0):
        self.azimuth = float(azimuth)
        self.elevation = float(elevation)
        self.zoom = float(zoom)
        self.pan = Vec3(0.0, 0.0, 0.0)

    def basis(self) -> tuple[Vec3, Vec3, Vec3]:
        az, el = self.azimuth, self.elevation
        toward_camera = Vec3(
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        )
        forward = -toward_camera
        right = forward.cross(_WORLD_Z).normalized()
        up = right.cross(forward)
        return right, up, forward

    def orbit(self, dx: float, dy: float) -> None:
        self.azimuth -= dx * 0.01
        self.elevation = max(-1.45, min(1.45, self.elevation + dy * 0.01))

    def pan_pixels(
        self,
        dx: float,
        dy: float,
        *,
        radius: float,
        width: int,
        height: int,
    ) -> None:
        right, up, _ = self.basis()
        per_pixel = radius / max(1e-9, min(width, height) * 0.43 * self.zoom)
        candidate = (
            self.pan + right * (-dx * per_pixel) + up * (dy * per_pixel)
        )
        limit = max(0.5, 4.0 * float(radius))
        length = abs(candidate)
        self.pan = (
            candidate * (limit / length) if length > limit else candidate
        )

    def zoom_by(self, factor: float) -> None:
        self.zoom = max(0.55, min(12.0, self.zoom * factor))


class Canvas3D(tk.Canvas):
    """Canvas с ортографической камерой и базовыми 3D-примитивами."""

    def __init__(
        self,
        master,
        *,
        azimuth: float = math.radians(35.0),
        elevation: float = math.radians(25.0),
        zoom: float = 1.0,
        background: str = _BG,
        **kwargs,
    ):
        kwargs.setdefault("bg", background)
        kwargs.setdefault("highlightthickness", 0)
        super().__init__(master, **kwargs)
        self._home = (azimuth, elevation, zoom)
        self.camera = Camera(azimuth, elevation, zoom)
        self.view_center = Vec3(0.0, 0.0, 0.0)
        self.view_radius = 0.18
        self._drag: tuple[float, float, str] | None = None
        self._project = None
        self._width = 800
        self._height = 600
        self.redraw_callback = None

        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<ButtonPress-2>", self._on_press)
        self.bind("<B2-Motion>", self._on_drag)
        self.bind("<ButtonRelease-2>", self._on_release)
        self.bind("<ButtonPress-3>", self._on_press)
        self.bind("<B3-Motion>", self._on_drag)
        self.bind("<ButtonRelease-3>", self._on_release)
        self.bind("<Double-Button-1>", lambda _event: self.reset_view())
        self.bind("<MouseWheel>", self._on_wheel)
        self.bind("<Button-4>", self._on_wheel)
        self.bind("<Button-5>", self._on_wheel)

    def set_redraw(self, callback) -> None:
        self.redraw_callback = callback

    def request_redraw(self) -> None:
        if self.redraw_callback is not None:
            self.redraw_callback()

    def reset_view(self) -> None:
        az, el, zoom = self._home
        self.camera = Camera(az, el, zoom)
        self.request_redraw()

    def set_view(self, center: Vec3, radius: float) -> None:
        self.view_center = center
        self.view_radius = max(float(radius), 1e-6)

    def _on_press(self, event):
        shift = bool(event.state & 0x0001)
        pan = event.num in (2, 3) or shift
        self._drag = (float(event.x), float(event.y), "pan" if pan else "orbit")

    def _on_drag(self, event):
        if self._drag is None:
            return
        x0, y0, mode = self._drag
        dx, dy = float(event.x) - x0, float(event.y) - y0
        if mode == "pan":
            self.camera.pan_pixels(
                dx, dy,
                radius=self.view_radius,
                width=self._width,
                height=self._height,
            )
        else:
            self.camera.orbit(dx, dy)
        self._drag = (float(event.x), float(event.y), mode)
        self.request_redraw()

    def _on_release(self, _event):
        self._drag = None

    def _on_wheel(self, event):
        if getattr(event, "num", None) == 4:
            steps = 1.0
        elif getattr(event, "num", None) == 5:
            steps = -1.0
        else:
            steps = float(event.delta) / 120.0
        self.camera.zoom_by(math.exp(-steps * 0.16))
        self.request_redraw()
        return "break"

    # ---- сцена и примитивы ------------------------------------------------
    def begin_scene(self):
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1:
            width = 800
        if height <= 1:
            height = 600
        self._width, self._height = width, height
        self.delete("all")
        right, up, forward = self.camera.basis()
        scale = min(width, height) * 0.43 / self.view_radius * self.camera.zoom
        center = self.view_center + self.camera.pan
        cx, cy = width * 0.5, height * 0.53

        def project(point: Vec3 | tuple[float, float, float]):
            if not isinstance(point, Vec3):
                point = Vec3(float(point[0]), float(point[1]), float(point[2]))
            r = point - center
            return (
                cx + scale * r.dot(right),
                cy - scale * r.dot(up),
                r.dot(forward),
            )

        self._project = project
        return project, width, height

    def line3(self, a, b, color: str, width: float = 1.2, dash=None) -> None:
        pa, pb = self._project(a), self._project(b)
        self.create_line(
            pa[0], pa[1], pb[0], pb[1],
            fill=color, width=width, dash=dash,
        )

    def arrow3(self, a, b, color: str, width: float = 2.0, dash=None) -> None:
        pa, pb = self._project(a), self._project(b)
        if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) < 1.5:
            return
        self.create_line(
            pa[0], pa[1], pb[0], pb[1],
            fill=color, width=width, dash=dash,
            arrow=tk.LAST, arrowshape=(11, 13, 5),
        )

    def polyline3(self, points, color: str, width: float = 1.2, dash=None) -> None:
        if len(points) < 2:
            return
        coords = []
        for point in points:
            p = self._project(point)
            coords.extend((p[0], p[1]))
        self.create_line(*coords, fill=color, width=width, dash=dash)

    def polygon3(self, points, fill: str, outline: str = "", width: float = 1.0) -> None:
        coords = []
        for point in points:
            p = self._project(point)
            coords.extend((p[0], p[1]))
        self.create_polygon(
            *coords, fill=fill, outline=outline, width=width,
        )

    def point3(self, point, radius: float, fill: str, outline: str = "") -> None:
        p = self._project(point)
        self.create_oval(
            p[0] - radius, p[1] - radius, p[0] + radius, p[1] + radius,
            fill=fill, outline=outline, width=1.5,
        )

    def label3(
        self,
        point,
        text: str,
        color: str,
        *,
        dx: float = 7.0,
        dy: float = -5.0,
        font=("Helvetica", 10, "bold"),
    ) -> None:
        p = self._project(point)
        self.create_text(
            p[0] + dx, p[1] + dy, text=text, fill=color,
            font=font, anchor=tk.W,
        )


# ---- Live-вид платы -------------------------------------------------------
_ACCEL_SCALE = 0.01
_BASE_RADIUS = 0.18
_FLOOR_Z = -0.06


class Viewer3D(Canvas3D):
    """Живой вид платы: ориентация, оси, гравитация и вектор ускорения."""

    def render(self, q: Quat, linear_acc: Vec3) -> None:
        acc_len = abs(linear_acc) * _ACCEL_SCALE
        self.view_radius = max(_BASE_RADIUS, acc_len * 1.25 + 0.03)
        project, width, height = self.begin_scene()
        radius = self.view_radius

        # Сетка пола под платой.
        extent = radius * 0.85
        for i in range(-2, 3):
            t = extent * i / 2.0
            for a, b in (
                (Vec3(t, -extent, _FLOOR_Z), Vec3(t, extent, _FLOOR_Z)),
                (Vec3(-extent, t, _FLOOR_Z), Vec3(extent, t, _FLOOR_Z)),
            ):
                self.line3(a, b, "#1c2a33", 1)

        origin = project(Vec3(0.0, 0.0, 0.0))

        # Неподвижные мировые оси.
        axis_len = radius * 0.35
        for vec, color, label in (
            (Vec3(axis_len, 0.0, 0.0), "#6b4a4a", "X"),
            (Vec3(0.0, axis_len, 0.0), "#4a6b52", "Y"),
            (Vec3(0.0, 0.0, axis_len), "#4a5470", "Z"),
        ):
            p = project(vec)
            self.create_line(origin[0], origin[1], p[0], p[1], fill=color, width=1)
            self.create_text(p[0], p[1], text=label, fill=color,
                             font=("Helvetica", 8))

        # Гравитация направлена вниз (-Z).
        g_tip = project(Vec3(0.0, 0.0, -radius * 0.45))
        self.arrow3(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -radius * 0.45),
                    "#8b98a5", 1, dash=(4, 4))
        self.create_text(g_tip[0], g_tip[1] + 8, text="g", fill="#8b98a5",
                         font=("Helvetica", 9))

        # Грани платы, painter-сортировка от дальних к ближним.
        world_verts = [q.rotate(v) for v in SENSOR_VERTS]
        projected = [project(v) for v in world_verts]
        faces = sorted(
            (
                (sum(projected[i][2] for i in idx) / len(idx), idx, color)
                for idx, _normal, color in CUBE_FACES
            ),
            reverse=True,
        )
        for _, idx, color in faces:
            coords = []
            for i in idx:
                coords.extend((projected[i][0], projected[i][1]))
            self.create_polygon(*coords, fill=color, outline="#0b1014")

        # Оси тела платы.
        for vec, color, label in (
            (Vec3(0.075, 0.0, 0.0), "#ff4d4d", "x"),
            (Vec3(0.0, 0.075, 0.0), "#4dff88", "y"),
            (Vec3(0.0, 0.0, 0.055), "#4da6ff", "z"),
        ):
            tip = project(q.rotate(vec))
            self.create_line(origin[0], origin[1], tip[0], tip[1],
                             fill=color, width=2)
            self.create_text(tip[0], tip[1], text=label, fill=color,
                             font=("Helvetica", 8, "bold"))

        # Вектор линейного ускорения в мировой системе.
        if acc_len > 1e-9:
            a_vec = linear_acc * _ACCEL_SCALE
            self.arrow3(Vec3(0.0, 0.0, 0.0), a_vec, "#ffb347", 3)
            tip = project(a_vec)
            self.create_text(tip[0], tip[1], text="a", fill="#ffb347",
                             font=("Helvetica", 9, "bold"))
