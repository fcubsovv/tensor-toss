"""Минимальная алгебра 3D-векторов и кватернионов с перегрузкой операторов."""

import math
from typing import NamedTuple


class Vec3(NamedTuple):
    """Неизменяемый 3D-вектор с распаковкой и индексацией как у кортежа."""

    x: float
    y: float
    z: float

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def __neg__(self) -> "Vec3":
        return Vec3(-self.x, -self.y, -self.z)

    def __mul__(self, scalar: float) -> "Vec3":
        return Vec3(self.x * scalar, self.y * scalar, self.z * scalar)

    def __rmul__(self, scalar: float) -> "Vec3":
        return self * scalar

    def __truediv__(self, scalar: float) -> "Vec3":
        return Vec3(self.x / scalar, self.y / scalar, self.z / scalar)

    def __abs__(self) -> float:
        return math.sqrt(self.dot(self))

    def dot(self, other: "Vec3") -> float:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: "Vec3") -> "Vec3":
        return Vec3(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def normalized(self) -> "Vec3":
        n = abs(self)
        if n < 1e-12:
            return Vec3(0.0, 0.0, 0.0)
        return self / n


class Quat(NamedTuple):
    """Неизменяемый кватернион (w, x, y, z) с произведением Гамильтона."""

    w: float
    x: float
    y: float
    z: float

    @classmethod
    def identity(cls) -> "Quat":
        return cls(1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_axis_angle(cls, axis: Vec3, angle: float) -> "Quat":
        s = math.sin(angle * 0.5)
        return cls(
            math.cos(angle * 0.5),
            axis.x * s,
            axis.y * s,
            axis.z * s,
        )

    @classmethod
    def from_two_vectors(cls, a: Vec3, b: Vec3) -> "Quat":
        """Кратчайший поворот, переводящий единичный вектор a в единичный b."""
        a = a.normalized()
        b = b.normalized()
        d = max(-1.0, min(1.0, a.dot(b)))
        if d > 1.0 - 1e-9:
            return cls.identity()
        if d < -1.0 + 1e-9:
            ref = (
                Vec3(1.0, 0.0, 0.0)
                if abs(a.x) < 0.9
                else Vec3(0.0, 1.0, 0.0)
            )
            axis = a.cross(ref).normalized()
            return cls(0.0, axis.x, axis.y, axis.z)
        c = a.cross(b)
        return cls(1.0 + d, c.x, c.y, c.z).normalized()

    def __mul__(self, other: "Quat") -> "Quat":
        aw, ax, ay, az = self
        bw, bx, by, bz = other
        return Quat(
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    def conjugate(self) -> "Quat":
        return Quat(self.w, -self.x, -self.y, -self.z)

    def normalized(self) -> "Quat":
        n = math.sqrt(
            self.w * self.w
            + self.x * self.x
            + self.y * self.y
            + self.z * self.z
        )
        if n < 1e-12:
            return Quat.identity()
        return Quat(self.w / n, self.x / n, self.y / n, self.z / n)

    def rotate(self, v: Vec3) -> Vec3:
        """Повернуть вектор v кватернионом q (тело -> мир для ориентации)."""
        w, x, y, z = self
        vx, vy, vz = v
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
        return Vec3(
            vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx),
        )

    def integrate(self, omega: Vec3, dt: float) -> "Quat":
        """Продвинуть ориентацию при постоянной угловой скорости omega в теле.

        Кинематика: q_dot = 1/2 * q ⊗ [0, omega], поэтому за шаг dt:
            q(t + dt) = q ⊗ [cos(|omega| dt / 2),
                             sin(|omega| dt / 2) * omega / |omega|].
        Это точное обновление при постоянной скорости на SO(3); нормализация
        убирает накопленную ошибку округления.
        """
        wn = abs(omega)
        if wn < 1e-12 or dt == 0.0:
            return self
        dq = Quat.from_axis_angle(omega / wn, wn * dt)
        return (self * dq).normalized()

    def slerp(self, other: "Quat", u: float) -> "Quat":
        """Сферическая линейная интерполяция между двумя ориентациями."""
        a, b = self, other
        dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z
        if dot < 0.0:
            b = Quat(-b.w, -b.x, -b.y, -b.z)
            dot = -dot
        dot = max(-1.0, min(1.0, dot))
        if dot > 0.9995:
            return Quat(
                a.w + u * (b.w - a.w),
                a.x + u * (b.x - a.x),
                a.y + u * (b.y - a.y),
                a.z + u * (b.z - a.z),
            ).normalized()
        theta = math.acos(dot)
        s = math.sin(theta)
        wa = math.sin((1.0 - u) * theta) / s
        wb = math.sin(u * theta) / s
        return Quat(
            wa * a.w + wb * b.w,
            wa * a.x + wb * b.x,
            wa * a.y + wb * b.y,
            wa * a.z + wb * b.z,
        )

    def to_euler_deg(self) -> Vec3:
        """Углы Эйлера ZYX (roll, pitch, yaw) в градусах."""
        w, x, y, z = self
        sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - x * z)))
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(sin_pitch)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return Vec3(math.degrees(roll), math.degrees(pitch), math.degrees(yaw))
