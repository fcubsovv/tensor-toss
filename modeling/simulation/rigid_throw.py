"""Rigid-body free-fall simulator with RK4 quaternion integration and dual IMU output."""

from __future__ import annotations

import numpy as np

from ..geometry.mesh_builder import quat_to_rotmat
from ..schemas import (
    FloatArray,
    ModelingError,
    SimulationTrajectory,
    ensure_symmetric_tensor,
    normalize_quaternion,
)

GRAVITY_WORLD = np.array([0.0, 0.0, -9.80665], dtype=np.float64)


def quat_mul(q1: FloatArray, q2: FloatArray) -> FloatArray:
    """Hamilton product of two scalar-first quaternions ``[w, x, y, z]``."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_derivative(q: FloatArray, omega_body: FloatArray) -> FloatArray:
    """Body-rate quaternion kinematics ``q_dot = 0.5 * q (*) [0, omega_body]``."""
    omega_q = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=np.float64)
    return 0.5 * quat_mul(q, omega_q)


def integrate_attitude_from_gyro(
    omega_body: FloatArray,
    dt_s: float,
    *,
    q0: FloatArray | None = None,
) -> FloatArray:
    """Integrate body-frame angular velocity into a unit quaternion trajectory via RK4."""
    n = omega_body.shape[0]
    quats = np.empty((n, 4), dtype=np.float64)
    q = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if q0 is None
        else normalize_quaternion(np.asarray(q0, dtype=np.float64))
    )
    quats[0] = q
    for k in range(n - 1):
        w0 = omega_body[k]
        w1 = omega_body[k + 1]
        wm = 0.5 * (w0 + w1)
        k1 = quat_derivative(q, w0)
        k2 = quat_derivative(normalize_quaternion(q + 0.5 * dt_s * k1), wm)
        k3 = quat_derivative(normalize_quaternion(q + 0.5 * dt_s * k2), wm)
        k4 = quat_derivative(normalize_quaternion(q + dt_s * k3), w1)
        q = normalize_quaternion(q + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        if float(np.dot(q, quats[k])) < 0.0:
            q = -q
        quats[k + 1] = q
    return quats


def _sensor_specific_force(
    alpha_body: FloatArray,
    omega_body: FloatArray,
    r_body: FloatArray,
) -> FloatArray:
    """Ideal free-fall specific force at a body-fixed point ``r_body`` from COM.

    In free fall, ``a_com_world = g``, so ``a_com_world - g = 0``. Only tangential and
    centripetal lever-arm accelerations remain: ``alpha x r + omega x (omega x r)``.
    """
    return np.cross(alpha_body, r_body) + np.cross(omega_body, np.cross(omega_body, r_body))


def simulate_rigid_flight(
    inertia_body: FloatArray,
    omega0_body: FloatArray,
    *,
    duration_s: float = 1.2,
    dt_s: float = 0.005,
    q0: FloatArray | None = None,
    position0_world: FloatArray | None = None,
    velocity0_world: FloatArray | None = None,
    C_1: FloatArray | None = None,
    r_0_body: FloatArray | None = None,
    r_01_m: FloatArray | None = None,
    external_torque_body: FloatArray | None = None,
) -> SimulationTrajectory:
    """Simulate torque-free (or externally torqued) rigid-body free-fall flight using RK4."""
    I_sym = ensure_symmetric_tensor(inertia_body)
    evals = np.linalg.eigvalsh(I_sym)
    if float(np.min(evals)) <= 1e-12:
        raise ModelingError(f"Inertia tensor must be positive definite; min eig={np.min(evals):.3e}.")
    I_inv = np.linalg.inv(I_sym)

    dt = float(dt_s)
    if dt <= 0.0 or duration_s <= dt:
        raise ModelingError("Require duration_s > dt_s > 0.")
    n = int(round(duration_s / dt)) + 1
    t = np.arange(n, dtype=np.float64) * dt

    q = (
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if q0 is None
        else normalize_quaternion(np.asarray(q0, dtype=np.float64))
    )
    w = np.asarray(omega0_body, dtype=np.float64).copy()
    p0 = np.zeros(3, dtype=np.float64) if position0_world is None else np.asarray(position0_world, dtype=np.float64)
    v0 = (
        np.array([0.0, 0.0, 4.5], dtype=np.float64)
        if velocity0_world is None
        else np.asarray(velocity0_world, dtype=np.float64)
    )
    C1 = np.eye(3, dtype=np.float64) if C_1 is None else np.asarray(C_1, dtype=np.float64)
    r0 = np.zeros(3, dtype=np.float64) if r_0_body is None else np.asarray(r_0_body, dtype=np.float64)
    r01 = (
        np.array([0.08, -0.04, 0.03], dtype=np.float64)
        if r_01_m is None
        else np.asarray(r_01_m, dtype=np.float64)
    )
    r1 = r0 + r01

    if external_torque_body is None:
        tau = np.zeros((n, 3), dtype=np.float64)
    else:
        tau_arr = np.asarray(external_torque_body, dtype=np.float64)
        tau = np.tile(tau_arr, (n, 1)) if tau_arr.shape == (3,) else tau_arr

    quats = np.empty((n, 4), dtype=np.float64)
    omegas = np.empty((n, 3), dtype=np.float64)
    alphas = np.empty((n, 3), dtype=np.float64)
    L_world = np.empty((n, 3), dtype=np.float64)
    a0 = np.empty((n, 3), dtype=np.float64)
    g0 = np.empty((n, 3), dtype=np.float64)
    a1 = np.empty((n, 3), dtype=np.float64)
    g1 = np.empty((n, 3), dtype=np.float64)

    def _rhs(state_q: FloatArray, state_w: FloatArray, torque: FloatArray) -> tuple[FloatArray, FloatArray]:
        dw = I_inv @ (torque - np.cross(state_w, I_sym @ state_w))
        dq = quat_derivative(state_q, state_w)
        return dq, dw

    for k in range(n):
        tau_k = tau[k]
        alpha_k = I_inv @ (tau_k - np.cross(w, I_sym @ w))
        quats[k] = q
        omegas[k] = w
        alphas[k] = alpha_k
        R_wb = quat_to_rotmat(q)
        L_world[k] = R_wb @ (I_sym @ w)

        g0[k] = w
        a0[k] = _sensor_specific_force(alpha_k, w, r0)
        g1[k] = C1 @ w
        a1[k] = C1 @ _sensor_specific_force(alpha_k, w, r1)

        if k < n - 1:
            tau_mid = 0.5 * (tau[k] + tau[k + 1])
            tau_next = tau[k + 1]
            k1q, k1w = _rhs(q, w, tau_k)
            k2q, k2w = _rhs(normalize_quaternion(q + 0.5 * dt * k1q), w + 0.5 * dt * k1w, tau_mid)
            k3q, k3w = _rhs(normalize_quaternion(q + 0.5 * dt * k2q), w + 0.5 * dt * k2w, tau_mid)
            k4q, k4w = _rhs(normalize_quaternion(q + dt * k3q), w + dt * k3w, tau_next)
            q = normalize_quaternion(q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q))
            if float(np.dot(q, quats[k])) < 0.0:
                q = -q
            w = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

    pos = p0[None, :] + v0[None, :] * t[:, None] + 0.5 * GRAVITY_WORLD[None, :] * (t[:, None] ** 2)
    vel = v0[None, :] + GRAVITY_WORLD[None, :] * t[:, None]

    return SimulationTrajectory(
        t_s=t,
        quaternions=quats,
        omega_body=omegas,
        alpha_body=alphas,
        position_world=pos,
        velocity_world=vel,
        inertia_body=np.repeat(I_sym[None, :, :], n, axis=0),
        inertia_dot_body=np.zeros((n, 3, 3), dtype=np.float64),
        angular_momentum_world=L_world,
        accel_0=a0,
        gyro_0=g0,
        accel_1=a1,
        gyro_1=g1,
        C_1=C1,
        r_01_m=r01,
        mode="rigid",
        metadata={"dt_s": dt, "duration_s": float(t[-1])},
    )
