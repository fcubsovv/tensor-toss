"""Per-throw launch velocity estimation, trajectory integration, and impact characterization."""

from __future__ import annotations

import numpy as np

from ..geometry.mesh_builder import quat_to_rotmat
from ..ingest.multi_throw_splitter import extract_throw_windows
from ..ingest.preprocessing import GRAVITY_M_S2
from ..schemas import (
    FloatArray,
    ImpactEvent,
    LaunchAnchorMode,
    LaunchConditions,
    ThrowReconstruction,
    ThrowSegment,
    ThrowStatus,
    TrajectoryState,
    UniformGridFrame,
    normalize_quaternion,
)
from .rigid_throw import GRAVITY_WORLD, integrate_attitude_from_gyro


def _solve_v0_with_drag(
    r0: FloatArray,
    r_target: FloatArray,
    duration_s: float,
    drag_coeff: float,
    gravity: FloatArray,
    *,
    max_iters: int = 12,
) -> FloatArray:
    """Solve shooting problem for ``v0`` given ``r0``, ``r_target``, ``duration_s``, and quadratic drag."""
    T = max(float(duration_s), 1e-4)
    v = (r_target - r0 - 0.5 * gravity * (T * T)) / T
    if abs(drag_coeff) < 1e-12:
        return v

    steps = max(24, min(200, int(round(T / 0.005))))
    dt = T / float(steps)

    def _endpoint(v0_try: FloatArray) -> FloatArray:
        r = r0.copy()
        vel = v0_try.copy()
        for _ in range(steps):
            def _acc(vk: FloatArray) -> FloatArray:
                return gravity - drag_coeff * float(np.linalg.norm(vk)) * vk

            k1r, k1v = vel, _acc(vel)
            k2r, k2v = vel + 0.5 * dt * k1v, _acc(vel + 0.5 * dt * k1v)
            k3r, k3v = vel + 0.5 * dt * k2v, _acc(vel + 0.5 * dt * k2v)
            k4r, k4v = vel + dt * k3v, _acc(vel + dt * k3v)
            r = r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            vel = vel + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        return r

    eps = 1e-3
    for _ in range(max_iters):
        err = _endpoint(v) - r_target
        if float(np.linalg.norm(err)) < 1e-5:
            break
        J = np.empty((3, 3), dtype=np.float64)
        for j in range(3):
            dv = np.zeros(3, dtype=np.float64)
            dv[j] = eps
            J[:, j] = (_endpoint(v + dv) - _endpoint(v - dv)) / (2.0 * eps)
        try:
            delta = np.linalg.solve(J, err)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(J, err, rcond=None)
        v = v - delta
    return v


def _align_quat_to_world_up(accel_rest_body: FloatArray) -> FloatArray:
    """Return minimal-angle quaternion ``[w, x, y, z]`` aligning resting accel to world ``+Z``.

    At rest, the accelerometer measures specific force ``f = -g_world = +[0, 0, g]``.
    Yaw around world ``Z`` is unobservable and fixed to 0.
    """
    a = np.asarray(accel_rest_body, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if n < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = a / n
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.clip(np.dot(u, target), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-9:
        # 180 deg rotation around X axis
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    axis = np.cross(u, target)
    w = 1.0 + dot
    return normalize_quaternion(np.array([w, axis[0], axis[1], axis[2]], dtype=np.float64))


def _integrate_prelaunch_velocity_and_attitude(
    pre_launch: UniformGridFrame,
    *,
    gravity_world: FloatArray = GRAVITY_WORLD,
) -> tuple[FloatArray, FloatArray, bool, float, tuple[str, ...]] | None:
    """Integrate pre-launch specific force rotated by gyro to estimate ``(v0, q_launch)``.

    Uses any quiet resting prefix in ``pre_launch`` to:
    1) Gravity-align the initial attitude ``q_init`` (zero yaw).
    2) Estimate local gravity magnitude and gyro bias.
    3) Integrate linear acceleration via the trapezoidal rule over the toss push
       (including horizontal components and sub-1g release dips).

    Returns ``None`` if ``pre_launch`` has too few samples or no detectable launch motion.
    """
    n = pre_launch.t_s.size
    if n < 3:
        return None

    a_body = pre_launch.accel_0
    w_body = pre_launch.gyro_0
    a_norm = np.linalg.norm(a_body, axis=1)
    w_norm = np.linalg.norm(w_body, axis=1)
    g_ref = float(np.linalg.norm(gravity_world))
    if g_ref < 1e-6:
        g_ref = GRAVITY_M_S2

    # Quiet resting samples before the hand starts accelerating/spinning the object
    is_quiet = (np.abs(a_norm - g_ref) < 2.0) & (w_norm < 1.2)
    rest_end = 0
    while rest_end < n and bool(is_quiet[rest_end]):
        rest_end += 1

    notes: list[str] = []
    if rest_end >= 2:
        has_rest = True
        a_rest = np.mean(a_body[:rest_end], axis=0)
        g_local = float(np.clip(np.linalg.norm(a_rest), 9.0, 10.6))
        q_init = _align_quat_to_world_up(a_rest)
        w_rest_mean = np.mean(w_body[:rest_end], axis=0)
        w_bias = w_rest_mean if float(np.linalg.norm(w_rest_mean)) < 0.5 else np.zeros(3, dtype=np.float64)
        # Keep a 2-sample safety lead-in before motion onset so the push start isn't clipped
        integ_start = max(0, rest_end - 2)
    else:
        has_rest = False
        g_local = g_ref
        q_init = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        w_bias = np.zeros(3, dtype=np.float64)
        integ_start = 0
        notes.append(
            "No quiet pre-launch rest baseline found; tilt alignment falls back to sensor frame."
        )

    # Verify there is actual toss motion in the integration window
    a_win = a_body[integ_start:]
    w_win = w_body[integ_start:] - w_bias[None, :]
    t_win = pre_launch.t_s[integ_start:]
    if t_win.size < 2:
        return None

    active_accel = np.abs(np.linalg.norm(a_win, axis=1) - g_local) > 1.0
    active_gyro = np.linalg.norm(w_win, axis=1) > 0.6
    if not (bool(np.any(active_accel)) or bool(np.any(active_gyro))):
        return None

    dt_steps = np.diff(t_win)
    dt_med = float(np.median(dt_steps[dt_steps > 0.0])) if np.any(dt_steps > 0.0) else float(pre_launch.dt_s)
    quats = integrate_attitude_from_gyro(w_win, max(dt_med, 1e-6), q0=q_init)

    g_vec = np.array([0.0, 0.0, -g_local], dtype=np.float64)
    a_world = np.empty_like(a_win)
    for k in range(t_win.size):
        R_wb = quat_to_rotmat(quats[k])
        a_world[k] = R_wb @ a_win[k] + g_vec

    # Trapezoidal integration across the toss window (preserves vx, vy, vz & sub-1g release phase)
    v_int = np.zeros(3, dtype=np.float64)
    for k in range(t_win.size - 1):
        dt_k = float(dt_steps[k]) if dt_steps[k] > 0.0 else max(dt_med, 1e-6)
        v_int += 0.5 * (a_world[k] + a_world[k + 1]) * dt_k

    q_launch = quats[-1].copy()
    notes.append(
        f"Computed launch v0=({v_int[0]:.2f}, {v_int[1]:.2f}, {v_int[2]:.2f}) m/s "
        f"from pre-launch IMU sensors ({t_win.size} samples, rest_aligned={has_rest}); "
        "horizontal yaw is fixed to initial sensor frame."
    )
    return v_int, q_launch, has_rest, g_local, tuple(notes)


def estimate_launch_velocity(
    duration_s: float,
    *,
    r0: FloatArray | None = None,
    r_impact: FloatArray | None = None,
    height_drop_m: float | None = None,
    drag_coeff: float = 0.0,
    explicit_v0: FloatArray | None = None,
    pre_launch: UniformGridFrame | None = None,
    gravity_world: FloatArray = GRAVITY_WORLD,
) -> tuple[FloatArray, LaunchAnchorMode, bool, FloatArray, tuple[str, ...]]:
    """Estimate initial launch velocity ``v0`` using spatial anchors or pre-launch IMU integration.

    When no spatial anchor is supplied and ``pre_launch`` is provided, integrates
    gravity-aligned pre-launch specific force rotated by the gyroscope to compute
    the real ``(vx, vy, vz)`` launch velocity vector. If ``vx`` is near zero, the
    reconstructed trajectory naturally travels in the ``vy-vz`` plane.

    Returns:
        Tuple ``(v0, anchor_mode, translation_observable, uncertainty_v0_m_s, notes)``.
    """
    T = max(float(duration_s), 1e-4)
    g = np.asarray(gravity_world, dtype=np.float64)
    notes: list[str] = []

    if explicit_v0 is not None:
        v0 = np.asarray(explicit_v0, dtype=np.float64).copy()
        if v0.shape != (3,):
            raise ValueError(f"explicit_v0 must have shape (3,), got {v0.shape}.")
        return v0, "explicit_v0", True, np.full(3, 0.02, dtype=np.float64), ("Using explicit v0 override.",)

    if r0 is not None and r_impact is not None:
        p0 = np.asarray(r0, dtype=np.float64)
        pi = np.asarray(r_impact, dtype=np.float64)
        v0 = _solve_v0_with_drag(p0, pi, T, float(drag_coeff), g)
        # Uncertainty reflects ~1-2 sample timing jitter plus optional drag model error
        unc_base = max(0.05, 0.04 * float(np.linalg.norm(v0)) + 0.1 * abs(drag_coeff))
        notes.append("Anchored launch velocity via r0, r_impact, and flight duration.")
        if abs(drag_coeff) > 0.0:
            notes.append(f"Quadratic drag shooting solved with drag_coeff={drag_coeff:.4f} 1/m.")
        return v0, "markers_and_duration", True, np.full(3, unc_base, dtype=np.float64), tuple(notes)

    if height_drop_m is not None:
        dz = float(height_drop_m)
        p0 = np.zeros(3, dtype=np.float64) if r0 is None else np.asarray(r0, dtype=np.float64)
        pi = p0 + np.array([0.0, 0.0, dz], dtype=np.float64)
        v0 = _solve_v0_with_drag(p0, pi, T, float(drag_coeff), g)
        notes.append(
            "Vertical v0_z anchored from height_drop_m and duration; horizontal (v0_x, v0_y) "
            "are unobservable from pure IMU data and set to 0."
        )
        unc = np.array([2.5, 2.5, max(0.08, 0.05 * abs(v0[2]))], dtype=np.float64)
        return v0, "height_drop_only", False, unc, tuple(notes)

    if pre_launch is not None and pre_launch.t_s.size >= 3:
        res = _integrate_prelaunch_velocity_and_attitude(pre_launch, gravity_world=g)
        if res is not None:
            v_int, _q_launch, has_rest, _g_local, imp_notes = res
            vz_ballistic = float(-0.5 * g[2] * T)
            notes.extend(imp_notes)
            notes.append(
                f"Ballistic duration check: symmetric vz={vz_ballistic:.2f} m/s vs sensor vz={v_int[2]:.2f} m/s."
            )
            if not has_rest:
                notes.append("Pre-launch impulse lacks rest baseline; tilt/gyro drift may bias horizontal v0.")
            unc_base = 0.25 if has_rest else 0.6
            unc = np.maximum(unc_base, 0.30 * np.abs(v_int))
            return v_int, "impulse_integral", False, unc, tuple(notes)

    # Unanchored fallback: symmetric ballistic apex heuristic (translation strictly unobservable)
    vz_nom = float(-0.5 * g[2] * T)
    v0 = np.array([0.0, 0.0, vz_nom], dtype=np.float64)
    notes.append(
        "No spatial anchor supplied: IMU free-fall translation is unobservable. "
        "Using symmetric vertical apex heuristic (v0_z = -0.5*g_z*T, horizontal=0)."
    )
    return v0, "unanchored", False, np.array([3.0, 3.0, max(0.5, 0.25 * abs(vz_nom))], dtype=np.float64), tuple(notes)


def estimate_throw_initial_conditions(
    segment: ThrowSegment,
    grid: UniformGridFrame,
    *,
    r0: FloatArray | None = None,
    r_impact: FloatArray | None = None,
    height_drop_m: float | None = None,
    drag_coeff: float = 0.0,
    explicit_v0: FloatArray | None = None,
    q0: FloatArray | None = None,
    pre_launch: UniformGridFrame | None = None,
    use_impulse_fallback: bool = False,
) -> LaunchConditions:
    """Estimate launch conditions ``(v0, r0, omega0, q0)`` and observability metadata for one throw."""
    duration_s = max(float(segment.t_impact - segment.t_launch), float(grid.dt_s))
    p0 = np.zeros(3, dtype=np.float64) if r0 is None else np.asarray(r0, dtype=np.float64).copy()

    f_start = max(0, min(int(segment.flight_slice.start), grid.gyro_0.shape[0] - 1))
    omega0 = grid.gyro_0[f_start].copy()

    pre_win = pre_launch if use_impulse_fallback else None
    v0, anchor_mode, observable, unc, notes = estimate_launch_velocity(
        duration_s,
        r0=p0 if (r_impact is not None or height_drop_m is not None or explicit_v0 is not None) else None,
        r_impact=r_impact,
        height_drop_m=height_drop_m,
        drag_coeff=drag_coeff,
        explicit_v0=explicit_v0,
        pre_launch=pre_win,
    )

    if q0 is not None:
        init_q = normalize_quaternion(np.asarray(q0, dtype=np.float64))
    elif pre_win is not None and anchor_mode == "impulse_integral":
        res = _integrate_prelaunch_velocity_and_attitude(pre_win)
        init_q = res[1] if res is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    else:
        init_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    all_notes = list(notes)
    if segment.clipped:
        all_notes.append("Throw window contains clipped IMU samples; impact/impulse estimates degraded.")

    return LaunchConditions(
        v0=v0,
        r0=p0,
        omega0=omega0,
        q0=init_q,
        t_launch_s=float(segment.t_launch),
        t_impact_s=float(segment.t_impact),
        flight_duration_s=duration_s,
        speed0_m_s=float(np.linalg.norm(v0)),
        anchor_mode=anchor_mode,
        translation_observable=observable,
        uncertainty_v0_m_s=unc,
        drag_coeff=float(drag_coeff),
        notes=tuple(all_notes),
    )


def integrate_throw_trajectory(
    t_s: FloatArray,
    launch: LaunchConditions,
    omega_body: FloatArray,
    *,
    drag_coeff: float | None = None,
    gravity_world: FloatArray = GRAVITY_WORLD,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Integrate full 3D translational + rotational trajectory over ``t_s``.

    Returns:
        Tuple ``(r_world, v_world, q_wb, R_wb)`` of shapes ``(N,3)``, ``(N,3)``,
        ``(N,4)``, and ``(N,3,3)``.
    """
    t = np.asarray(t_s, dtype=np.float64)
    n = t.size
    if n == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0, 3, 3), dtype=np.float64),
        )

    cd = float(launch.drag_coeff if drag_coeff is None else drag_coeff)
    g = np.asarray(gravity_world, dtype=np.float64)

    r_out = np.empty((n, 3), dtype=np.float64)
    v_out = np.empty((n, 3), dtype=np.float64)
    r = launch.r0.copy()
    v = launch.v0.copy()
    r_out[0] = r
    v_out[0] = v

    for k in range(n - 1):
        dt = max(float(t[k + 1] - t[k]), 0.0)
        if dt == 0.0:
            r_out[k + 1] = r
            v_out[k + 1] = v
            continue

        def _acc(vel: FloatArray) -> FloatArray:
            return g - cd * float(np.linalg.norm(vel)) * vel

        k1r, k1v = v, _acc(v)
        k2r, k2v = v + 0.5 * dt * k1v, _acc(v + 0.5 * dt * k1v)
        k3r, k3v = v + 0.5 * dt * k2v, _acc(v + 0.5 * dt * k2v)
        k4r, k4v = v + dt * k3v, _acc(v + dt * k3v)
        r = r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        v = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        r_out[k + 1] = r
        v_out[k + 1] = v

    dt_med = float(np.median(np.diff(t))) if n > 1 else 0.005
    q_wb = integrate_attitude_from_gyro(omega_body, max(dt_med, 1e-6), q0=launch.q0)
    R_wb = np.stack([quat_to_rotmat(q_wb[k]) for k in range(n)], axis=0)
    return r_out, v_out, q_wb, R_wb


def detect_and_characterize_impact(
    segment: ThrowSegment,
    post_impact: UniformGridFrame | None,
    r_end: FloatArray,
    v_end: FloatArray,
    *,
    accel_clip_limit_m_s2: float = 155.0,
    impulse_threshold_m_s2: float = 14.5,
) -> ImpactEvent:
    """Characterize landing impact peak, impulse delta-v, duration, and clipping."""
    notes: list[str] = []
    if post_impact is None or post_impact.t_s.size == 0:
        notes.append("No post-flight impact window available (recording may be truncated).")
        return ImpactEvent(
            detected=False,
            t_impact_s=float(segment.t_impact),
            sample_idx=int(segment.impact_idx),
            r_impact=r_end.copy(),
            v_impact=v_end.copy(),
            impact_dv_m_s=float(np.linalg.norm(v_end)),
            peak_accel_m_s2=0.0,
            clipped=segment.clipped,
            duration_s=0.0,
            notes=tuple(notes),
        )

    a_norm = np.linalg.norm(post_impact.accel_0, axis=1)
    peak_idx = int(np.argmax(a_norm))
    peak_a = float(a_norm[peak_idx])
    clipped = bool(np.any(np.abs(post_impact.accel_0) >= accel_clip_limit_m_s2))
    hits = np.where(a_norm > min(impulse_threshold_m_s2, GRAVITY_M_S2 + 3.0))[0]
    detected = bool(hits.size > 0)

    if detected:
        t_first = float(post_impact.t_s[int(hits[0])])
        t_last = float(post_impact.t_s[int(hits[-1])])
        imp_dur = max(float(post_impact.dt_s), t_last - t_first)
        excess = np.maximum(0.0, a_norm[hits] - GRAVITY_M_S2)
        imp_dv = float(np.sum(excess) * post_impact.dt_s)
        t_imp = float(post_impact.t_s[peak_idx])
    else:
        imp_dur = 0.0
        imp_dv = float(np.linalg.norm(v_end))
        t_imp = float(segment.t_impact)
        notes.append("No sharp impact acceleration spike detected; fell back to end-of-flight velocity norm.")

    if clipped:
        notes.append("Accelerometer clipping during impact; peak acceleration and delta-v are lower bounds.")

    return ImpactEvent(
        detected=detected,
        t_impact_s=t_imp,
        sample_idx=int(segment.impact_idx),
        r_impact=r_end.copy(),
        v_impact=v_end.copy(),
        impact_dv_m_s=imp_dv,
        peak_accel_m_s2=peak_a,
        clipped=clipped,
        duration_s=imp_dur,
        notes=tuple(notes),
    )


def reconstruct_single_throw(
    grid: UniformGridFrame,
    segment: ThrowSegment,
    *,
    r0: FloatArray | None = None,
    r_impact: FloatArray | None = None,
    height_drop_m: float | None = None,
    drag_coeff: float = 0.0,
    explicit_v0: FloatArray | None = None,
    q0: FloatArray | None = None,
    use_impulse_fallback: bool = False,
    min_flight_samples: int = 8,
) -> ThrowReconstruction:
    """Reconstruct complete 6-DoF trajectory and impact characterization for one throw."""
    windows = extract_throw_windows(grid, segment)
    launch = estimate_throw_initial_conditions(
        segment,
        grid,
        r0=r0,
        r_impact=r_impact,
        height_drop_m=height_drop_m,
        drag_coeff=drag_coeff,
        explicit_v0=explicit_v0,
        q0=q0,
        pre_launch=windows.pre_launch,
        use_impulse_fallback=use_impulse_fallback,
    )

    t_flight = windows.flight.t_s
    omega_flight = windows.flight.gyro_0
    r_world, v_world, q_wb, R_wb = integrate_throw_trajectory(
        t_flight,
        launch,
        omega_flight,
        drag_coeff=drag_coeff,
    )
    impact = detect_and_characterize_impact(
        segment,
        windows.post_impact,
        r_world[-1] if r_world.size else launch.r0,
        v_world[-1] if v_world.size else launch.v0,
    )

    states = [
        TrajectoryState(
            t_s=float(t_flight[k]),
            r_world=r_world[k].copy(),
            v_world=v_world[k].copy(),
            q_wb=q_wb[k].copy(),
            R_wb=R_wb[k].copy(),
            omega_body=omega_flight[k].copy(),
        )
        for k in range(t_flight.size)
    ]

    status: ThrowStatus = segment.status
    notes = list(segment.notes) + list(launch.notes) + list(impact.notes)
    if t_flight.size < min_flight_samples:
        status = "degraded"
        notes.append(f"Short flight arc ({t_flight.size} samples < {min_flight_samples}).")
    if not launch.translation_observable:
        notes.append("Translation anchor incomplete; verify v0 before absolute spatial overlay.")

    residuals: dict[str, float] = {
        "speed0_m_s": launch.speed0_m_s,
        "impact_dv_m_s": impact.impact_dv_m_s,
        "peak_impact_accel_m_s2": impact.peak_accel_m_s2,
    }

    return ThrowReconstruction(
        segment=segment,
        launch=launch,
        t_s=t_flight.copy(),
        r_world=r_world,
        v_world=v_world,
        q_wb=q_wb,
        R_wb=R_wb,
        omega_body=omega_flight.copy(),
        states=states,
        impact=impact,
        static_inertia=None,
        tv_inertia=None,
        const_sim=None,
        var_sim=None,
        residuals=residuals,
        status=status,
        notes=tuple(dict.fromkeys(notes)),
    )
