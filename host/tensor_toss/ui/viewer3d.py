"""Виджет 3D-визуализации (Tkinter canvas).

Только отрисовка: ориентация платы, оси, направление гравитации и вектор
линейного ускорения. Логики serial или фильтрации здесь нет.
"""

import math
import tkinter as tk

from ..model.math3d import Quat, Vec3

_HX, _HY, _HZ = 0.035, 0.022, 0.005
_VERTS = (
    Vec3(-_HX, -_HY, -_HZ), Vec3(_HX, -_HY, -_HZ),
    Vec3(_HX, _HY, -_HZ), Vec3(-_HX, _HY, -_HZ),
    Vec3(-_HX, -_HY, _HZ), Vec3(_HX, -_HY, _HZ),
    Vec3(_HX, _HY, _HZ), Vec3(-_HX, _HY, _HZ),
)
_FACES = (
    ((4, 5, 6, 7), "#2a9d8f"),  # +z
    ((0, 3, 2, 1), "#174f4a"),  # -z
    ((0, 1, 5, 4), "#3bb3a4"),  # -y
    ((3, 7, 6, 2), "#1f6f67"),  # +y
    ((0, 4, 7, 3), "#2a7f77"),  # -x
    ((1, 2, 6, 5), "#45c4b0"),  # +x
)

# Константы сцены только для визуализации (метры / метры на м/с^2).
_ACCEL_SCALE = 0.01
_BASE_RADIUS = 0.18
_FLOOR_Z = -0.06
_WORLD_Z = Vec3(0.0, 0.0, 1.0)


class Viewer3D(tk.Canvas):
    def __init__(self, master, **kwargs):
        kwargs.setdefault("bg", "#10161c")
        kwargs.setdefault("highlightthickness", 0)
        super().__init__(master, **kwargs)
        self.azimuth = math.radians(35.0)
        self.elevation = math.radians(25.0)
        self._drag_start = None
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, event):
        self._drag_start = (event.x, event.y, self.azimuth, self.elevation)

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        x0, y0, az, el = self._drag_start
        self.azimuth = az - (event.x - x0) * 0.01
        self.elevation = max(-1.45, min(1.45, el + (event.y - y0) * 0.01))

    def _on_release(self, event):
        self._drag_start = None

    def _camera_basis(self):
        az, el = self.azimuth, self.elevation
        cam = Vec3(
            math.cos(el) * math.cos(az),
            math.cos(el) * math.sin(az),
            math.sin(el),
        )
        forward = -cam
        right = forward.cross(_WORLD_Z).normalized()
        up = right.cross(forward)
        return right, up, forward

    def render(self, q: Quat, linear_acc: Vec3):
        width = self.winfo_width()
        height = self.winfo_height()
        if width <= 1:
            width = 800
        if height <= 1:
            height = 600

        self.delete("all")
        acc_len = abs(linear_acc) * _ACCEL_SCALE
        radius = max(_BASE_RADIUS, acc_len * 1.25 + 0.03)
        scale = min(width, height) * 0.42 / radius
        cx = width * 0.5
        cy = height * 0.52
        right, up, forward = self._camera_basis()

        def project(p: Vec3):
            return (
                cx + scale * p.dot(right),
                cy - scale * p.dot(up),
                p.dot(forward),
            )

        def arrow(p0, p1, color, width=2, dash=None):
            self.create_line(
                p0[0], p0[1], p1[0], p1[1], fill=color, width=width,
                arrow=tk.LAST, arrowshape=(8, 10, 4), dash=dash,
            )

        # Сетка пола под платой.
        extent = radius * 0.85
        for i in range(-2, 3):
            t = extent * i / 2.0
            for a, b in (
                (Vec3(t, -extent, _FLOOR_Z), Vec3(t, extent, _FLOOR_Z)),
                (Vec3(-extent, t, _FLOOR_Z), Vec3(extent, t, _FLOOR_Z)),
            ):
                pa, pb = project(a), project(b)
                self.create_line(pa[0], pa[1], pb[0], pb[1],
                                 fill="#1c2a33", width=1)

        origin = project(Vec3(0.0, 0.0, 0.0))

        # Неподвижные мировые оси.
        axis_len = radius * 0.35
        for vec, color, label in (
            (Vec3(axis_len, 0.0, 0.0), "#6b4a4a", "X"),
            (Vec3(0.0, axis_len, 0.0), "#4a6b4f", "Y"),
            (Vec3(0.0, 0.0, axis_len), "#4a5470", "Z"),
        ):
            p = project(vec)
            self.create_line(origin[0], origin[1], p[0], p[1],
                             fill=color, width=1)
            self.create_text(p[0], p[1], text=label, fill=color,
                             font=("Helvetica", 8))

        # Гравитация направлена вниз (-Z).
        g_len = radius * 0.45
        g_tip = project(Vec3(0.0, 0.0, -g_len))
        arrow(origin, g_tip, "#8b98a5", width=1, dash=(4, 4))
        self.create_text(g_tip[0], g_tip[1] + 8, text="g", fill="#8b98a5",
                         font=("Helvetica", 9))

        # Грани платы, painter-сортировка от дальних к ближним.
        world_verts = [q.rotate(v) for v in _VERTS]
        projected = [project(v) for v in world_verts]
        faces = sorted(
            (
                (sum(projected[i][2] for i in idx) / len(idx), idx, color)
                for idx, color in _FACES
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
            p = project(q.rotate(vec))
            self.create_line(origin[0], origin[1], p[0], p[1],
                             fill=color, width=2)
            self.create_text(p[0], p[1], text=label, fill=color,
                             font=("Helvetica", 8, "bold"))

        # Вектор линейного ускорения в мировой системе.
        if acc_len > 1e-9:
            a_vec = linear_acc * _ACCEL_SCALE
            a_tip = project(a_vec)
            arrow(origin, a_tip, "#ffb347", width=3)
            self.create_text(a_tip[0], a_tip[1], text="a", fill="#ffb347",
                             font=("Helvetica", 9, "bold"))
