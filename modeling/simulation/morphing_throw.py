"""Morphing-body free-fall simulation explicitly modeling ``dI/dt * omega``."""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..geometry.mesh_builder import quat_to_rotmat
from ..schemas import (
    FloatArray,
    ModelingError,
    SimulationTrajectory,
    ensure_symmetric_tensor,
    normalize_quaternion,
)
from .rigid_throw import GRAVITY_WORLD, _sensor_specific_force, quat_derivative

InertiaFn = Callable[[float], tuple[FloatArray, FloatArray]]


def _sample_inertia_schedule(
    t: float,
    inertia_fn: InertiaFn,
) -> tuple[FloatArray, FloatArray]:
    """Return symmetrized ``(I(t), dI/dt(t))`` and enforce positive-definiteness."""
    I_raw, dI_raw = inertia_fn(float(t))
    I_sym = ensure_symmetric_tensor(I_raw)
    dI_sym = ensure_symmetric_tensor(dI_raw)
    evals = np.linalg.eigvalsh(I_sym)
    if float(np.min(evals)) <= 1e-12:
        raise ModelingError(f"I(t={t:.4f}) is not positive definite (min eig={np.min(evals):.3e}).")
    return I_sym, dI_sym


def simulate_morphing_flight(
    inertia_fn: InertiaFn,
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
    include_dI_dt_term: bool = True,
) -> SimulationTrajectory:
    """Simulate a free-fall body with time-varying inertia ``I(t)`` due to mass redistribution.

    Explicitly integrates Euler's generalized equation:
        ``I(t) * omega_dot + (dI/dt) * omega + omega x (I(t) * omega) = tau_ext``

    When ``tau_ext = 0`` and ``include_dI_dt_term=True``, world-frame angular momentum
    ``L_world(t) = R(t) @ I(t) @ omega(t)`` is conserved up to RK4 truncation error.
    """
    dt = float(dt_s)
    if dt <= 0.0 or duration_s <= dt:
        raise ModelingError("Require duration_s > dt_s > 0.")
    n = int(round(duration_s / dt)) + 1
    t_arr = np.arange(n, dtype=np.float64) * dt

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
        tau_in = np.asarray(external_torque_body, dtype=np.float64)
        tau = np.tile(tau_in, (n, 1)) if tau_in.shape == (3,) else tau_in

    quats = np.empty((n, 4), dtype=np.float64)
    omegas = np.empty((n, 3), dtype=np.float64)
    alphas = np.empty((n, 3), dtype=np.float64)
    I_hist = np.empty((n, 3, 3), dtype=np.float64)
    dI_hist = np.empty((n, 3, 3), dtype=np.float64)
    L_world = np.empty((n, 3), dtype=np.float64)
    a0 = np.empty((n, 3), dtype=np.float64)
    g0 = np.empty((n, 3), dtype=np.float64)
    a1 = np.empty((n, 3), dtype=np.float64)
    g1 = np.empty((n, 3), dtype=np.float64)

    def _rhs(t_now: float, state_q: FloatArray, state_w: FloatArray, torque: FloatArray) -> tuple[FloatArray, FloatArray]:
        I_t, dI_t = _sample_inertia_schedule(t_now, inertia_fn)
        redistribution = (dI_t @ state_w) if include_dI_dt_term else np.zeros(3, dtype=np.float64)
        dw = np.linalg.solve(I_t, torque - redistribution - np.cross(state_w, I_t @ state_w))
        dq = quat_derivative(state_q, state_w)
        return dq, dw

    for k in range(n):
        tk = float(t_arr[k])
        I_k, dI_k = _sample_inertia_schedule(tk, inertia_fn)
        redistribution_k = (dI_k @ w) if include_dI_dt_term else np.zeros(3, dtype=np.float64)
        alpha_k = np.linalg.solve(I_k, tau[k] - redistribution_k - np.cross(w, I_k @ w))

        quats[k] = q
        omegas[k] = w
        alphas[k] = alpha_k
        I_hist[k] = I_k
        dI_hist[k] = dI_k
        R_wb = quat_to_rotmat(q)
        L_world[k] = R_wb @ (I_k @ w)

        g0[k] = w
        a0[k] = _sensor_specific_force(alpha_k, w, r0)
        g1[k] = C1 @ w
        a1[k] = C1 @ _sensor_specific_force(alpha_k, w, r1)

        if k < n - 1:
            tau_mid = 0.5 * (tau[k] + tau[k + 1])
            tau_next = tau[k + 1]
            k1q, k1w = _rhs(tk, q, w, tau[k])
            k2q, k2w = _rhs(tk + 0.5 * dt, normalize_quaternion(q + 0.5 * dt * k1q), w + 0.5 * dt * k1w, tau_mid)
            k3q, k3w = _rhs(tk + 0.5 * dt, normalize_quaternion(q + 0.5 * dt * k2q), w + 0.5 * dt * k2w, tau_mid)
            k4q, k4w = _rhs(tk + dt, normalize_quaternion(q + dt * k3q), w + dt * k3w, tau_next)
            q = normalize_quaternion(q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q))
            if float(np.dot(q, quats[k])) < 0.0:
                q = -q
            w = w + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

    pos = p0[None, :] + v0[None, :] * t_arr[:, None] + 0.5 * GRAVITY_WORLD[None, :] * (t_arr[:, None] ** 2)
    vel = v0[None, :] + GRAVITY_WORLD[None, :] * t_arr[:, None]

    # Angular momentum conservation drift (diagnostic for internal redistribution)
    L_norms = np.linalg.norm(L_world, axis=1)
    L_drift = float(np.max(np.linalg.norm(L_world - L_world[0][None, :], axis=1)) / max(L_norms[0], 1e-12))

    return SimulationTrajectory(
        t_s=t_arr,
        quaternions=quats,
        omega_body=omegas,
        alpha_body=alphas,
        position_world=pos,
        velocity_world=vel,
        inertia_body=I_hist,
        inertia_dot_body=dI_hist,
        angular_momentum_world=L_world,
        accel_0=a0,
        gyro_0=g0,
        accel_1=a1,
        gyro_1=g1,
        C_1=C1,
        r_01_m=r01,
        mode="morphing",
        metadata={
            "dt_s": dt,
            "duration_s": float(t_arr[-1]),
            "include_dI_dt_term": include_dI_dt_term,
            "relative_angular_momentum_drift": L_drift,
        },
    )


def build_hybrid_scenario(
    I_start: FloatArray,
    I_end: FloatArray,
    omega0_body: FloatArray,
    *,
    duration_s: float = 1.6,
    dt_s: float = 0.005,
    transition_mode: str = "smooth",
    transition_center_s: float | None = None,
    transition_width_s: float = 0.16,
    C_1: FloatArray | None = None,
    r_01_m: FloatArray | None = None,
) -> SimulationTrajectory:
    """Build a synthetic hybrid flight transitioning from ``I_start`` to ``I_end``.

    Supports ``"smooth"`` (logistic sigmoid transition with exact analytic ``dI/dt``)
    and ``"step"`` (steep regularized sigmoid approximating a sudden latch/deploy event).
    """
    I0 = ensure_symmetric_tensor(I_start)
    I1 = ensure_symmetric_tensor(I_end)
    t_c = 0.5 * duration_s if transition_center_s is None else float(transition_center_s)

    if transition_mode == "step":
        scale_w = max(float(dt_s) * 1.5, 0.008)
    elif transition_mode == "smooth":
        scale_w = max(float(transition_width_s), float(dt_s) * 2.0)
    else:
        raise ModelingError(f"Unknown transition_mode='{transition_mode}'. Use 'smooth' or 'step'.")

    def _inertia_fn(t: float) -> tuple[FloatArray, FloatArray]:
        z = float(np.clip((t - t_c) / scale_w, -40.0, 40.0))
        s = 1.0 / (1.0 + np.exp(-z))
        ds = (s * (1.0 - s)) / scale_w
        I_t = (1.0 - s) * I0 + s * I1
        dI_t = ds * (I1 - I0)
        return I_t, dI_t

    traj = simulate_morphing_flight(
        _inertia_fn,
        omega0_body,
        duration_s=duration_s,
        dt_s=dt_s,
        C_1=C_1,
        r_01_m=r_01_m,
        include_dI_dt_term=True,
    )
    meta = dict(traj.metadata)
    meta.update(
        {
            "transition_mode": transition_mode,
            "transition_center_s": t_c,
            "transition_width_s": scale_w,
        }
    )
    return SimulationTrajectory(
        t_s=traj.t_s,
        quaternions=traj.quaternions,
        omega_body=traj.omega_body,
        alpha_body=traj.alpha_body,
        position_world=traj.position_world,
        velocity_world=traj.velocity_world,
        inertia_body=traj.inertia_body,
        inertia_dot_body=traj.inertia_dot_body,
        angular_momentum_world=traj.angular_momentum_world,
        accel_0=traj.accel_0,
        gyro_0=traj.gyro_0,
        accel_1=traj.accel_1,
        gyro_1=traj.gyro_1,
        C_1=traj.C_1,
        r_01_m=traj.r_01_m,
        mode="hybrid",
        metadata=meta,
    )
