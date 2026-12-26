"""Static relative sensor pose (C_1, lever arm) and inertia tensor estimation.

Integrates cleanly with an external ``body/`` module if present on ``PYTHONPATH``
(preserving body-frame-at-sensor-0, symmetric tensor, and explicit diagnostic
conventions) while remaining fully self-contained with pure NumPy/SciPy.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from ..geometry.box_equivalent import inertia_to_box_dims
from ..schemas import (
    DegenerateDataError,
    FloatArray,
    ModelingError,
    RelativePoseEstimate,
    ScaleMode,
    StaticInertiaEstimate,
    UniformGridFrame,
    ensure_symmetric_tensor,
    normalize_quaternion,
    unpack_symmetric_tensor,
)
from .diagnostics import score_identifiability


def _rotmat_to_quat(R: FloatArray) -> FloatArray:
    """Convert proper orthogonal 3x3 matrix to scalar-first unit quaternion ``[w, x, y, z]``."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array(
            [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s],
            dtype=np.float64,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array(
            [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s],
            dtype=np.float64,
        )
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array(
            [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s],
            dtype=np.float64,
        )
    else:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array(
            [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s],
            dtype=np.float64,
        )
    return normalize_quaternion(q, positive_scalar=True)


def _skew(v: FloatArray) -> FloatArray:
    """Return 3x3 skew-symmetric cross-product matrix ``[v]_x``."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _smooth_and_differentiate(
    sig: FloatArray,
    dt_s: float,
    smooth_window: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Optionally Savitzky-Golay smooth signal and compute time derivative."""
    n = sig.shape[0]
    if n < 5:
        grad = np.gradient(sig, dt_s, axis=0) if n >= 2 else np.zeros_like(sig)
        return sig.copy(), grad

    if smooth_window is None:
        win = min(11, n if n % 2 == 1 else n - 1)
    else:
        win = min(int(smooth_window), n if n % 2 == 1 else n - 1)
    if win < 5:
        return sig.copy(), np.gradient(sig, dt_s, axis=0)
    poly = min(3, win - 1)
    smoothed = savgol_filter(sig, window_length=win, polyorder=poly, axis=0)
    deriv = savgol_filter(sig, window_length=win, polyorder=poly, deriv=1, delta=dt_s, axis=0)
    return smoothed.astype(np.float64), deriv.astype(np.float64)


def estimate_relative_pose(
    grid: UniformGridFrame,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    min_gyro_norm_rad_s: float = 0.15,
    lever_arm_cond_limit: float = 1e3,
    smooth_window: int | None = None,
) -> RelativePoseEstimate:
    """Estimate relative orientation ``C_1`` and lever-arm offset ``r_01`` between two IMUs.

    Uses weighted Wahba/Kabsch SVD on gyroscope vectors to solve ``omega_1 = C_1 @ omega_0``
    with ``det(C_1) = +1``, then solves the linear specific-force lever-arm system:
        ``R_10 @ a_1 - a_0 = (alpha_0 x r_01) + omega_0 x (omega_0 x r_01)``.
    """
    hi = grid.t_s.size if end_idx is None else int(end_idx)
    lo = int(start_idx)
    if hi - lo < 3:
        raise DegenerateDataError(
            f"Need at least 3 samples to estimate relative sensor pose, got {hi - lo}."
        )

    w0 = grid.gyro_0[lo:hi]
    w1 = grid.gyro_1[lo:hi]
    a0 = grid.accel_0[lo:hi]
    a1 = grid.accel_1[lo:hi]

    notes: list[str] = []
    norms = 0.5 * (np.linalg.norm(w0, axis=1) + np.linalg.norm(w1, axis=1))
    active = norms >= min_gyro_norm_rad_s
    if int(np.sum(active)) < 3:
        active = np.ones(w0.shape[0], dtype=bool)
        notes.append(
            "Low angular rate throughout window; used all samples with weak Wahba weighting."
        )

    weights = norms[active] + 1e-6
    weights = weights / np.sum(weights)

    # Wahba/Kabsch cross-covariance: H = sum w_k * w1_k * w0_k^T so C_1 = argmin sum w_k ||w1_k - C_1 w0_k||^2
    H = (w1[active] * weights[:, None]).T @ w0[active]
    U, _, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(U @ Vt))
    diag = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    C_1 = U @ diag @ Vt
    R_10 = C_1.T
    q_1 = _rotmat_to_quat(C_1)

    w1_pred = w0 @ C_1.T
    gyro_rmse = float(np.sqrt(np.mean(np.sum((w1 - w1_pred) ** 2, axis=1))))

    # Estimate lever-arm offset r_01 in body frame 0 from relative acceleration
    w0_s, alpha0 = _smooth_and_differentiate(w0, grid.dt_s, smooth_window=smooth_window)
    a1_in_0 = a1 @ R_10.T
    delta_a = a1_in_0 - a0

    blocks = []
    for k in range(w0_s.shape[0]):
        wk = _skew(w0_s[k])
        ak = _skew(alpha0[k])
        blocks.append(ak + wk @ wk)
    M = np.vstack(blocks)
    rhs = delta_a.reshape(-1)

    sv = np.linalg.svd(M, compute_uv=False)
    if sv.size < 3 or sv[0] < 1e-9:
        cond = float("inf")
        r_01 = np.zeros(3, dtype=np.float64)
        identifiable = False
        notes.append("Lever arm unobservable: angular acceleration and spin excitation too small.")
    else:
        cond = float(sv[0] / max(sv[-1], 1e-15))
        identifiable = cond < lever_arm_cond_limit
        if identifiable:
            r_01, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        else:
            # Mild Tikhonov damping keeps lever arm bounded when poorly conditioned.
            reg = (1e-2 * sv[0]) ** 2
            r_01 = np.linalg.solve(M.T @ M + reg * np.eye(3), M.T @ rhs)
            notes.append(
                f"Lever arm ill-conditioned (cond={cond:.2e}); applied damped least-squares fallback."
            )

    accel_res = (M @ r_01 - rhs).reshape(-1, 3)
    accel_rmse = float(np.sqrt(np.mean(np.sum(accel_res ** 2, axis=1))))

    return RelativePoseEstimate(
        C_1=C_1,
        R_10=R_10,
        q_1=q_1,
        r_01_m=r_01.astype(np.float64),
        gyro_residual_rmse_rad_s=gyro_rmse,
        accel_residual_rmse_m_s2=accel_rmse,
        lever_arm_condition_number=cond,
        lever_arm_identifiable=identifiable,
        num_samples=int(hi - lo),
        notes=tuple(notes),
    )


def build_differential_euler_matrix(
    omega_body: FloatArray,
    alpha_body: FloatArray,
) -> FloatArray:
    """Build ``(3N, 6)`` linear matrix ``A`` for ``I @ alpha + omega x (I @ omega) = 0``.

    Parameter vector order: ``theta = [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]``.
    """
    w = np.asarray(omega_body, dtype=np.float64)
    a = np.asarray(alpha_body, dtype=np.float64)
    if w.shape != a.shape or w.ndim != 2 or w.shape[1] != 3:
        raise ModelingError(f"Expected omega and alpha shapes (N, 3), got {w.shape} and {a.shape}.")
    n = w.shape[0]
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    ax, ay, az = a[:, 0], a[:, 1], a[:, 2]

    A = np.zeros((3 * n, 6), dtype=np.float64)
    # Row 0 (x)
    A[0::3, 0] = ax
    A[0::3, 1] = -wy * wz
    A[0::3, 2] = wy * wz
    A[0::3, 3] = ay - wx * wz
    A[0::3, 4] = az + wx * wy
    A[0::3, 5] = wy * wy - wz * wz
    # Row 1 (y)
    A[1::3, 0] = wx * wz
    A[1::3, 1] = ay
    A[1::3, 2] = -wx * wz
    A[1::3, 3] = ax + wy * wz
    A[1::3, 4] = wz * wz - wx * wx
    A[1::3, 5] = az - wx * wy
    # Row 2 (z)
    A[2::3, 0] = -wx * wy
    A[2::3, 1] = wx * wy
    A[2::3, 2] = az
    A[2::3, 3] = wx * wx - wy * wy
    A[2::3, 4] = ax - wy * wz
    A[2::3, 5] = ay + wx * wz
    return A


def _gyro_cross_matrix(w: FloatArray) -> FloatArray:
    """Return ``(3, 6)`` matrix ``K(w)`` such that ``w x (I @ w) = K(w) @ theta``."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [
            [0.0, -wy * wz, wy * wz, -wx * wz, wx * wy, wy * wy - wz * wz],
            [wx * wz, 0.0, -wx * wz, wy * wz, wz * wz - wx * wx, -wx * wy],
            [-wx * wy, wx * wy, 0.0, wx * wx - wy * wy, -wy * wz, wx * wz],
        ],
        dtype=np.float64,
    )


def _omega_action_matrix(w: FloatArray) -> FloatArray:
    """Return ``(3, 6)`` matrix ``L(w)`` such that ``I @ w = L(w) @ theta``."""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [
            [wx, 0.0, 0.0, wy, wz, 0.0],
            [0.0, wy, 0.0, wx, 0.0, wz],
            [0.0, 0.0, wz, 0.0, wx, wy],
        ],
        dtype=np.float64,
    )


def build_integral_euler_matrix(
    omega_body: FloatArray,
    dt_s: float,
    *,
    span_steps: int = 3,
) -> FloatArray:
    """Build weak-form (integral) Euler matrix avoiding differentiation of gyro noise.

    For each sub-interval ``[k, k + span_steps]``, enforces:
        ``I @ (omega_{k+s} - omega_k) + integral_{t_k}^{t_{k+s}} omega x (I @ omega) dt = 0``
    evaluated with composite trapezoidal quadrature.
    """
    w = np.asarray(omega_body, dtype=np.float64)
    n = w.shape[0]
    s = max(1, min(int(span_steps), n - 1))
    L_all = np.stack([_omega_action_matrix(w[k]) for k in range(n)], axis=0)
    K_all = np.stack([_gyro_cross_matrix(w[k]) for k in range(n)], axis=0)

    # Cumulative trapezoidal integral of K(omega)
    cum_K = np.zeros_like(K_all)
    if n > 1:
        trap = 0.5 * dt_s * (K_all[:-1] + K_all[1:])
        cum_K[1:] = np.cumsum(trap, axis=0)

    rows = []
    for k in range(n - s):
        block = (L_all[k + s] - L_all[k]) + (cum_K[k + s] - cum_K[k])
        rows.append(block)
    return np.vstack(rows)


def _try_body_module_solver(
    omega_body: FloatArray,
    dt_s: float,
) -> tuple[FloatArray, str] | None:
    """Delegate to existing ``body/`` module if available and compatible."""
    try:
        body_mod = importlib.import_module("body")
    except ModuleNotFoundError:
        return None

    for fn_name in ("solve_static_inertia", "estimate_inertia_tensor", "fit_inertia"):
        fn: Any = getattr(body_mod, fn_name, None)
        if callable(fn):
            try:
                res = fn(omega_body, dt_s)
                mat = np.asarray(res, dtype=np.float64)
                if mat.shape == (3, 3):
                    return ensure_symmetric_tensor(mat), f"body.{fn_name}"
            except Exception:
                continue
    return None


def _enforce_positive_trace_and_psd(
    theta: FloatArray,
    *,
    min_eig_eps: float = 1e-6,
) -> tuple[FloatArray, FloatArray, bool]:
    """Ensure ``I`` is symmetric, positive-definite, and unit-trace.

    Also handles the sign ambiguity of the homogeneous null vector ``theta <-> -theta``.
    """
    I_raw = unpack_symmetric_tensor(theta)
    if float(np.trace(I_raw)) < 0.0:
        I_raw = -I_raw
        theta = -theta
    evals, evecs = np.linalg.eigh(I_raw)
    clamped = False
    if float(np.min(evals)) < min_eig_eps:
        evals = np.maximum(evals, min_eig_eps)
        I_raw = evecs @ np.diag(evals) @ evecs.T
        clamped = True
    I_sym = ensure_symmetric_tensor(I_raw)
    tr = float(np.trace(I_sym))
    if tr > 1e-12:
        I_sym = I_sym / tr
    else:
        I_sym = np.eye(3, dtype=np.float64) / 3.0
        clamped = True
    out_theta = np.array(
        [I_sym[0, 0], I_sym[1, 1], I_sym[2, 2], I_sym[0, 1], I_sym[0, 2], I_sym[1, 2]],
        dtype=np.float64,
    )
    return I_sym, out_theta, clamped


def _fuse_gyro_streams(
    grid: UniformGridFrame,
    pose: RelativePoseEstimate | None,
    lo: int,
    hi: int,
) -> FloatArray:
    """Average anchor gyro and aligned secondary gyro in body frame 0."""
    w0 = grid.gyro_0[lo:hi]
    if pose is None:
        return w0.copy()
    w1_in_0 = grid.gyro_1[lo:hi] @ pose.R_10.T
    return 0.5 * (w0 + w1_in_0)


def solve_static_shape(
    grid: UniformGridFrame,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    relative_pose: RelativePoseEstimate | None = None,
    use_integral_form: bool = True,
    span_steps: int | None = None,
    span_duration_s: float = 0.035,
    smooth_omega: bool = False,
    fuse_sensors: bool = True,
    mass_kg: float | None = None,
    scale_factor: float | None = None,
    smooth_window: int | None = None,
    prefer_body_module: bool = True,
) -> StaticInertiaEstimate:
    """Estimate static symmetric inertia tensor ``I`` and equivalent box proportions.

    Reuses ``body/`` when installed on ``PYTHONPATH``; otherwise solves the homogeneous
    Euler torque-free system via SVD on the integral (weak-form) design matrix.
    """
    hi = grid.t_s.size if end_idx is None else int(end_idx)
    lo = int(start_idx)
    if hi - lo < 6:
        raise DegenerateDataError(
            f"Need at least 6 samples for static inertia estimation, got {hi - lo}."
        )

    notes: list[str] = []
    pose = relative_pose
    if pose is None and fuse_sensors:
        pose = estimate_relative_pose(grid, start_idx=lo, end_idx=hi, smooth_window=smooth_window)

    omega = _fuse_gyro_streams(grid, pose if fuse_sensors else None, lo, hi)
    # Guard against fusing a corrupted/unsynchronized secondary IMU
    if pose is not None and fuse_sensors and pose.gyro_residual_rmse_rad_s > 0.8:
        notes.append(
            f"Secondary gyro disagrees with anchor (rmse={pose.gyro_residual_rmse_rad_s:.2f} rad/s); "
            "falling back to anchor sensor 0 gyro only."
        )
        omega = grid.gyro_0[lo:hi].copy()

    omega_s, alpha_s = _smooth_and_differentiate(omega, grid.dt_s, smooth_window=smooth_window)
    omega_for_int = omega_s if smooth_omega else omega
    n_seg = omega.shape[0]
    if span_steps is None:
        # Physical integration horizon (~35 ms) avoids SNR collapse on 400-800 Hz IMUs
        eff_span = max(3, min(max(3, n_seg // 6), int(round(float(span_duration_s) / max(grid.dt_s, 1e-6)))))
    else:
        eff_span = max(1, min(int(span_steps), max(1, n_seg - 1)))

    if use_integral_form:
        # Weak-form integral matrix avoids numerical differentiation of gyro noise;
        # still keep differential matrix residual for apples-to-apples reporting.
        A = build_integral_euler_matrix(omega_for_int, grid.dt_s, span_steps=eff_span)
    else:
        A = build_differential_euler_matrix(omega_s, alpha_s)

    backend = "modeling.native_weak_form" if use_integral_form else "modeling.native_differential"
    body_res = _try_body_module_solver(omega, grid.dt_s) if prefer_body_module else None
    clamped = False

    if body_res is not None:
        I_unit, backend = body_res
        theta_unit = np.array(
            [I_unit[0, 0], I_unit[1, 1], I_unit[2, 2], I_unit[0, 1], I_unit[0, 2], I_unit[1, 2]],
            dtype=np.float64,
        )
        I_unit, theta_unit, clamped = _enforce_positive_trace_and_psd(theta_unit)
    else:
        # Solve min ||A theta||^2 subject to trace(I) = theta[0]+theta[1]+theta[2] = 1
        # via KKT/constrained least squares, falling back to smallest right singular vector.
        _, _, Vt = np.linalg.svd(A, full_matrices=True)
        theta_svd = Vt[-1, :].copy()
        tr_svd = float(theta_svd[0] + theta_svd[1] + theta_svd[2])
        if abs(tr_svd) > 1e-6:
            theta_unit = theta_svd / tr_svd
        else:
            # Constrained fallback: minimize ||A theta||^2 s.t. c^T theta = 1
            c = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            H = A.T @ A + 1e-9 * np.eye(6)
            KKT = np.block([[H, c[:, None]], [c[None, :], np.zeros((1, 1))]])
            rhs = np.zeros(7, dtype=np.float64)
            rhs[6] = 1.0
            sol = np.linalg.solve(KKT, rhs)
            theta_unit = sol[:6]
        I_unit, theta_unit, clamped = _enforce_positive_trace_and_psd(theta_unit)

    if clamped:
        notes.append("Negative or near-zero eigenvalues were clamped to maintain PSD inertia.")

    # Apply requested scaling while keeping residual metrics normalized consistently.
    if scale_factor is not None:
        eff_scale = float(scale_factor)
        if not np.isfinite(eff_scale) or eff_scale <= 0.0:
            raise ModelingError(f"scale_factor must be positive and finite, got {scale_factor}.")
        scale_mode: ScaleMode = "explicit_scale"
    elif mass_kg is not None:
        eff_scale = float(mass_kg)
        if not np.isfinite(eff_scale) or eff_scale <= 0.0:
            raise ModelingError(f"mass_kg must be positive and finite, got {mass_kg}.")
        scale_mode = "mass_kg"
    else:
        eff_scale = 1.0
        scale_mode = "relative_unit_trace"

    I_out = ensure_symmetric_tensor(I_unit * eff_scale)
    theta_out = theta_unit * eff_scale

    # Compute differential residual norms on unit-trace tensor for comparability.
    A_res = build_integral_euler_matrix(omega, grid.dt_s, span_steps=1) if use_integral_form else A
    res_vec = (A_res @ theta_unit).reshape(-1, 3)
    res_norms = np.linalg.norm(res_vec, axis=1)
    rmse = float(np.sqrt(np.mean(res_norms ** 2))) if res_norms.size else 0.0
    rmax = float(np.max(res_norms)) if res_norms.size else 0.0
    # Normalize against typical momentum change scale
    scale_denom = max(float(np.sqrt(np.mean(np.sum(omega ** 2, axis=1)))) * grid.dt_s, 1e-6)
    rel_res = rmse / scale_denom

    box = inertia_to_box_dims(I_out, mass_kg=mass_kg, scale_factor=1.0 if mass_kg is not None else None)
    # Note: when mass_kg is None and scale_factor is provided, keep explicit_scale semantics.
    if mass_kg is None and scale_factor is not None:
        box = inertia_to_box_dims(I_unit, scale_factor=eff_scale)

    ident = score_identifiability(
        A,
        omega_body=omega,
        principal_moments=box.principal_moments,
    )
    if not ident.is_identifiable:
        notes.extend(ident.notes)
    if not box.is_feasible:
        notes.append(
            f"Equivalent box moments violated triangle inequalities {box.violated_inequalities}; "
            "projected onto nearest solid cuboid."
        )

    return StaticInertiaEstimate(
        inertia=I_out,
        theta=theta_out,
        principal_moments=box.principal_moments,
        principal_axes=box.principal_axes,
        residual_rmse=rmse,
        residual_max=rmax,
        relative_residual=rel_res,
        scale_mode=scale_mode,
        mass_kg=mass_kg,
        scale_factor=eff_scale,
        relative_pose=pose,
        identifiability=ident,
        box=box,
        backend=backend,
        notes=tuple(notes),
    )
