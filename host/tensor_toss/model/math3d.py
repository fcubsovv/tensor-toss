"""Minimal 3D vector and quaternion algebra."""

import math

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]


def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(a: Vec3) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Vec3) -> Vec3:
    n = norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return scale(a, 1.0 / n)


def quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def quat_normalize(q: Quat) -> Quat:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def quat_rotate(q: Quat, v: Vec3) -> Vec3:
    """Rotate vector v by quaternion q (body -> world for q = orientation)."""
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def quat_from_axis_angle(axis: Vec3, angle: float) -> Quat:
    s = math.sin(angle * 0.5)
    return (math.cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s)


def quat_integrate(q: Quat, omega: Vec3, dt: float) -> Quat:
    """Advance orientation q by constant body-frame angular velocity omega.

    Kinematics: q_dot = 1/2 * q ⊗ [0, omega], so over a step dt:
        q(t + dt) = q ⊗ [cos(|omega| dt / 2),
                         sin(|omega| dt / 2) * omega / |omega|].
    This is the exact constant-rate update on SO(3); normalization removes
    accumulated round-off.
    """
    wn = norm(omega)
    if wn < 1e-12 or dt == 0.0:
        return q
    dq = quat_from_axis_angle(scale(omega, 1.0 / wn), wn * dt)
    return quat_normalize(quat_mul(q, dq))


def quat_from_two_vectors(a: Vec3, b: Vec3) -> Quat:
    """Shortest-arc rotation mapping unit vector a to unit vector b."""
    a = normalize(a)
    b = normalize(b)
    d = max(-1.0, min(1.0, dot(a, b)))
    if d > 1.0 - 1e-9:
        return (1.0, 0.0, 0.0, 0.0)
    if d < -1.0 + 1e-9:
        ref = (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)
        axis = normalize(cross(a, ref))
        return (0.0, axis[0], axis[1], axis[2])
    c = cross(a, b)
    return quat_normalize((1.0 + d, c[0], c[1], c[2]))


def quat_to_euler_deg(q: Quat) -> Vec3:
    """ZYX Euler angles (roll, pitch, yaw) in degrees."""
    w, x, y, z = q
    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - x * z)))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)
