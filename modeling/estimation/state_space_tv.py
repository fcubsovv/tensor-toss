"""Regularized state-space / Total-Variation estimator for time-varying I(t).

Solves the weak-form (integral) angular momentum balance:
    I(t_{k+1}) omega_{k+1} - I(t_k) omega_k
    + 0.5 * dt * (omega_k x (I(t_k) omega_k) + omega_{k+1} x (I(t_{k+1}) omega_{k+1})) = 0

This formulation naturally captures the ``dI/dt * omega`` term during mass redistribution
without requiring noisy numerical derivatives of ``omega(t)`` or ``I(t)``.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..geometry.box_equivalent import inertia_to_box_dims
from ..schemas import (
    DegenerateDataError,
    FloatArray,
    InertiaDecomposition,
    StaticInertiaEstimate,
    TimeVaryingInertiaEstimate,
    UniformGridFrame,
    ensure_symmetric_tensor,
    pack_symmetric_tensor,
    unpack_symmetric_tensor,
)
from .diagnostics import compute_morph_score
from .static_tensor import (
    _fuse_gyro_streams,
    _gyro_cross_matrix,
    _omega_action_matrix,
    solve_static_shape,
)


def _rotation_angle_so3(R_prev: FloatArray, R_curr: FloatArray) -> float:
    """Geodesic rotation angle (radians) between two proper orthogonal matrices."""
    dR = R_prev.T @ R_curr
    cos_val = float(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))
    return float(np.arccos(cos_val))


def decompose_inertia_modes(
    t_s: FloatArray,
    tensors: FloatArray,
    *,
    degeneracy_ratio_threshold: float = 0.03,
) -> InertiaDecomposition:
    """Separate principal-axis rotation from equivalent-box dimension morphing.

    Trace-normalizes each tensor before eigendecomposition so overall scale drift is
    excluded from the morphing metric, aligns eigenvector signs continuously, and
    flags near-degenerate frames where principal axes are ill-conditioned.
    """
    n = tensors.shape[0]
    if n == 0:
        raise DegenerateDataError("Cannot decompose empty inertia tensor sequence.")

    principal_moments = np.empty((n, 3), dtype=np.float64)
    principal_axes = np.empty((n, 3, 3), dtype=np.float64)
    box_dims = np.empty((n, 3), dtype=np.float64)
    step_angles = np.zeros(n, dtype=np.float64)
    degen_mask = np.zeros(n, dtype=bool)

    prev_axes: FloatArray | None = None
    for k in range(n):
        I_k = ensure_symmetric_tensor(tensors[k])
        tr = float(np.trace(I_k))
        I_unit = I_k / tr if tr > 1e-12 else (np.eye(3, dtype=np.float64) / 3.0)
        box = inertia_to_box_dims(I_unit)
        evals = box.principal_moments
        axes = box.principal_axes.copy()

        # Check eigenvalue proximity (spherical or axisymmetric degeneracy)
        spread = float(evals[2] - evals[0]) / max(float(evals[2]), 1e-12)
        gap_12 = float(evals[1] - evals[0]) / max(float(evals[2]), 1e-12)
        gap_23 = float(evals[2] - evals[1]) / max(float(evals[2]), 1e-12)
        is_degen = (spread < degeneracy_ratio_threshold) or (
            min(gap_12, gap_23) < 0.5 * degeneracy_ratio_threshold
        )
        degen_mask[k] = is_degen

        if prev_axes is not None:
            for col in range(3):
                if float(np.dot(axes[:, col], prev_axes[:, col])) < 0.0:
                    axes[:, col] = -axes[:, col]
            if float(np.linalg.det(axes)) < 0.0:
                axes[:, 2] = -axes[:, 2]
            if not is_degen:
                step_angles[k] = _rotation_angle_so3(prev_axes, axes)
        prev_axes = axes

        principal_moments[k] = evals
        principal_axes[k] = axes
        box_dims[k] = np.array([box.a, box.b, box.c], dtype=np.float64)

    cum_angles = np.cumsum(step_angles)
    # Dimension variation norm: RMS relative swing of box dimensions (rotation-invariant!)
    mean_dims = np.maximum(np.mean(box_dims, axis=0), 1e-9)
    rel_dims = (box_dims - mean_dims) / mean_dims
    dim_var_norm = float(np.sqrt(np.mean(np.sum(rel_dims ** 2, axis=1))))

    return InertiaDecomposition(
        t_s=t_s.copy(),
        principal_moments=principal_moments,
        principal_axes=principal_axes,
        box_dims=box_dims,
        axis_rotation_angles_rad=step_angles,
        cumulative_axis_rotation_rad=cum_angles,
        dimension_variation_norm=dim_var_norm,
        axis_rotation_total_rad=float(np.sum(step_angles)),
        degeneracy_mask=degen_mask,
    )


def _build_dynamics_sparse(omega: FloatArray, dt_s: float) -> sparse.csr_matrix:
    """Build sparse ``(3(N-1), 6N)`` weak-form momentum balance matrix ``D``."""
    n = omega.shape[0]
    m = n - 1
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    L_all = [_omega_action_matrix(omega[k]) for k in range(n)]
    K_all = [_gyro_cross_matrix(omega[k]) for k in range(n)]

    for k in range(m):
        A_k = -L_all[k] + 0.5 * dt_s * K_all[k]
        A_k1 = L_all[k + 1] + 0.5 * dt_s * K_all[k + 1]
        r_base = 3 * k
        c_k = 6 * k
        c_k1 = 6 * (k + 1)
        for r in range(3):
            for c in range(6):
                v0 = float(A_k[r, c])
                if v0 != 0.0:
                    rows.append(r_base + r)
                    cols.append(c_k + c)
                    vals.append(v0)
                v1 = float(A_k1[r, c])
                if v1 != 0.0:
                    rows.append(r_base + r)
                    cols.append(c_k1 + c)
                    vals.append(v1)

    return sparse.coo_matrix((vals, (rows, cols)), shape=(3 * m, 6 * n)).tocsr()


def _build_diff1_sparse(n: int, weights: FloatArray | None = None) -> sparse.csr_matrix:
    """Build block first-difference matrix ``D1`` of shape ``(6(N-1), 6N)``."""
    if n < 2:
        return sparse.csr_matrix((0, 6 * n))
    eye6 = sparse.eye(6, format="csr")
    w = np.ones(n - 1, dtype=np.float64) if weights is None else np.sqrt(np.maximum(weights, 1e-12))
    diag_main = sparse.diags([-w, w], offsets=[0, 1], shape=(n - 1, n), format="csr")
    return sparse.kron(diag_main, eye6, format="csr")


def _build_diff2_sparse(n: int) -> sparse.csr_matrix:
    """Build block second-difference matrix ``D2`` of shape ``(6(N-2), 6N)``."""
    if n < 3:
        return sparse.csr_matrix((0, 6 * n))
    eye6 = sparse.eye(6, format="csr")
    tri = sparse.diags([1.0, -2.0, 1.0], offsets=[0, 1, 2], shape=(n - 2, n), format="csr")
    return sparse.kron(tri, eye6, format="csr")


def fit_time_varying_inertia(
    grid: UniformGridFrame,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    static_estimate: StaticInertiaEstimate | None = None,
    lambda_smooth: float = 1e-1,
    lambda_tv: float = 5e-2,
    lambda_prior: float = 1e-3,
    lambda_trace: float = 10.0,
    tv_irls_iters: int = 8,
    tv_epsilon: float = 1e-2,
    fuse_sensors: bool = True,
    gyro_noise_floor: float = 0.02,
    conserve_trace: bool = True,
    target_dt_s: float | None = 0.005,
) -> TimeVaryingInertiaEstimate:
    """Fit a smooth + Total-Variation regularized inertia trajectory ``I(t)``.

    Uses iteratively reweighted least squares (IRLS) for the isotropic group-TV penalty
    ``sum_k sqrt(||theta_{k+1} - theta_k||^2 + eps^2)``, allowing sharp step morphs
    while rejecting high-frequency gyro noise.

    For high-rate IMU streams (``dt_s < 0.003 s``, e.g. 400-8000 Hz), automatically
    bin-averages ``omega`` onto ``target_dt_s`` (default 5 ms / 200 Hz) inside the
    weak-form solver so noise does not swamp the Euler ``d(I*omega)/dt`` signal, then
    interpolates the recovered ``I(t)`` smoothly back to every original timestamp.
    """
    hi = grid.t_s.size if end_idx is None else int(end_idx)
    lo = int(start_idx)
    n = hi - lo
    if n < 8:
        raise DegenerateDataError(
            f"Need at least 8 samples for time-varying inertia estimation, got {n}."
        )

    static_est = static_estimate
    if static_est is None:
        static_est = solve_static_shape(
            grid,
            start_idx=lo,
            end_idx=hi,
            fuse_sensors=fuse_sensors,
            prefer_body_module=False,
        )

    t_seg = grid.t_s[lo:hi].copy()
    omega_full = _fuse_gyro_streams(grid, static_est.relative_pose if fuse_sensors else None, lo, hi)
    if (
        static_est.relative_pose is not None
        and fuse_sensors
        and static_est.relative_pose.gyro_residual_rmse_rad_s > 0.8
    ):
        omega_full = grid.gyro_0[lo:hi].copy()

    dt_full = float(grid.dt_s)

    # Anti-alias bin-average onto ~target_dt_s for very high-rate IMUs so SNR stays healthy
    bin_size = 1
    if target_dt_s is not None and dt_full < 0.003 and float(target_dt_s) > dt_full * 1.5:
        cand_bin = max(1, int(round(float(target_dt_s) / max(dt_full, 1e-9))))
        if n // cand_bin >= 16:
            bin_size = cand_bin

    if bin_size > 1:
        m_bins = n // bin_size
        used = m_bins * bin_size
        t_solve = np.mean(t_seg[:used].reshape(m_bins, bin_size), axis=1)
        omega_solve = np.mean(omega_full[:used].reshape(m_bins, bin_size, 3), axis=1)
        dt_solve = float(np.median(np.diff(t_solve))) if m_bins > 1 else dt_full * float(bin_size)
        n_solve = m_bins
    else:
        t_solve = t_seg
        omega_solve = omega_full
        dt_solve = dt_full
        n_solve = n

    # Normalize static prior to unit trace so regularization weights are scale-consistent.
    I_static = ensure_symmetric_tensor(static_est.inertia)
    tr_s = float(np.trace(I_static))
    I_static_unit = I_static / tr_s if tr_s > 1e-12 else np.eye(3, dtype=np.float64) / 3.0
    theta_static = pack_symmetric_tensor(I_static_unit)

    D_dyn = _build_dynamics_sparse(omega_solve, dt_solve)
    D_dyn_T_D_dyn = (D_dyn.T @ D_dyn).tocsr()

    # Scale D1/D2/trace regularization relative to high-frequency dynamics energy,
    # and scale the weak static prior relative to the much smaller slow-mode
    # (constant-tensor) curvature so it does not pin genuine I(t) morphing to theta_static.
    dyn_energy = float(D_dyn_T_D_dyn.diagonal().mean())
    scale_reg = max(dyn_energy, 1e-6)
    slow_blocks = np.stack(
        [
            (_omega_action_matrix(omega_solve[k + 1]) - _omega_action_matrix(omega_solve[k]))
            + 0.5 * dt_solve * (_gyro_cross_matrix(omega_solve[k]) + _gyro_cross_matrix(omega_solve[k + 1]))
            for k in range(n_solve - 1)
        ],
        axis=0,
    )
    slow_energy = float(np.mean(np.sum(slow_blocks ** 2, axis=(0, 1))) / max(n_solve - 1, 1))
    scale_prior = max(slow_energy, 1e-6)

    w_smooth = max(0.0, float(lambda_smooth)) * scale_reg
    w_tv = max(0.0, float(lambda_tv)) * scale_reg
    w_prior = max(1e-6, float(lambda_prior)) * scale_prior
    w_trace = max(1e-3, float(lambda_trace)) * scale_reg

    # Build trace gauge matrix C_tr theta = 1
    if conserve_trace:
        tr_rows = np.repeat(np.arange(n_solve), 3)
        tr_cols = np.concatenate([np.array([6 * k, 6 * k + 1, 6 * k + 2]) for k in range(n_solve)])
        tr_vals = np.ones(3 * n_solve, dtype=np.float64)
        C_tr = sparse.coo_matrix((tr_vals, (tr_rows, tr_cols)), shape=(n_solve, 6 * n_solve)).tocsr()
        b_tr = np.ones(n_solve, dtype=np.float64)
    else:
        tr_rows = np.zeros(3, dtype=int)
        tr_cols = np.array([0, 1, 2], dtype=int)
        tr_vals = np.ones(3, dtype=np.float64)
        C_tr = sparse.coo_matrix((tr_vals, (tr_rows, tr_cols)), shape=(1, 6 * n_solve)).tocsr()
        b_tr = np.ones(1, dtype=np.float64)

    prior_vec = np.tile(theta_static, n_solve)
    H_base = (
        D_dyn_T_D_dyn
        + w_prior * sparse.eye(6 * n_solve, format="csr")
        + w_trace * (C_tr.T @ C_tr)
    )
    if w_smooth > 0.0 and n_solve >= 3:
        D2 = _build_diff2_sparse(n_solve)
        H_base = H_base + w_smooth * (D2.T @ D2)

    rhs_base = w_prior * prior_vec + w_trace * (C_tr.T @ b_tr)

    # IRLS loop for isotropic Total Variation penalty
    tv_weights = np.ones(max(0, n_solve - 1), dtype=np.float64)
    x = prior_vec.copy()
    n_iters = max(1, int(tv_irls_iters)) if w_tv > 0.0 else 1

    for _ in range(n_iters):
        H = H_base
        if w_tv > 0.0 and n_solve >= 2:
            D1_w = _build_diff1_sparse(n_solve, weights=tv_weights)
            H = H + w_tv * (D1_w.T @ D1_w)
        x_new = spsolve(H.tocsc(), rhs_base)
        if not np.all(np.isfinite(x_new)):
            break
        diff_norm = float(np.linalg.norm(x_new - x)) / max(float(np.linalg.norm(x)), 1e-9)
        x = x_new
        if w_tv > 0.0 and n_solve >= 2:
            thetas_iter = x.reshape(n_solve, 6)
            step_norms = np.linalg.norm(np.diff(thetas_iter, axis=0), axis=1)
            tv_weights = tv_epsilon / np.sqrt(step_norms ** 2 + tv_epsilon ** 2)
        if diff_norm < 1e-4:
            break

    thetas_solve = x.reshape(n_solve, 6)
    if bin_size > 1:
        thetas_raw = np.empty((n, 6), dtype=np.float64)
        for col in range(6):
            thetas_raw[:, col] = np.interp(t_seg, t_solve, thetas_solve[:, col])
    else:
        thetas_raw = thetas_solve

    tensors = np.empty((n, 3, 3), dtype=np.float64)
    thetas = np.empty((n, 6), dtype=np.float64)
    box_dims = np.empty((n, 3), dtype=np.float64)
    feas_mask = np.zeros(n, dtype=bool)
    psd_clamped = 0

    for k in range(n):
        I_k = ensure_symmetric_tensor(unpack_symmetric_tensor(thetas_raw[k]))
        if float(np.trace(I_k)) < 0.0:
            I_k = -I_k
        evals, evecs = np.linalg.eigh(I_k)
        if float(np.min(evals)) < 1e-5:
            evals = np.maximum(evals, 1e-5)
            I_k = ensure_symmetric_tensor(evecs @ np.diag(evals) @ evecs.T)
            psd_clamped += 1
        if conserve_trace:
            tr_k = float(np.trace(I_k))
            if tr_k > 1e-12:
                I_k = I_k / tr_k
        tensors[k] = I_k
        thetas[k] = pack_symmetric_tensor(I_k)
        b_k = inertia_to_box_dims(I_k)
        box_dims[k] = np.array([b_k.a, b_k.b, b_k.c], dtype=np.float64)
        feas_mask[k] = b_k.is_feasible

    # Compute apples-to-apples weak-form momentum residuals on the solver grid
    if bin_size > 1:
        thetas_eval = np.empty((n_solve, 6), dtype=np.float64)
        for col in range(6):
            thetas_eval[:, col] = np.interp(t_solve, t_seg, thetas[:, col])
    else:
        thetas_eval = thetas

    const_vec = np.tile(theta_static, n_solve)
    const_res_vec = (D_dyn @ const_vec).reshape(n_solve - 1, 3)
    tv_res_vec = (D_dyn @ thetas_eval.reshape(-1)).reshape(n_solve - 1, 3)

    const_res_step = np.linalg.norm(const_res_vec, axis=1)
    tv_res_step = np.linalg.norm(tv_res_vec, axis=1)

    const_mse = float(np.mean(const_res_step ** 2))
    const_rmse = float(np.sqrt(const_mse))
    tv_mse = float(np.mean(tv_res_step ** 2))
    tv_rmse = float(np.sqrt(tv_mse))

    # Align residual array to full length N for plotting/scenes
    if bin_size > 1:
        t_step = 0.5 * (t_solve[:-1] + t_solve[1:])
        residuals_n = np.interp(t_seg, t_step, tv_res_step)
    else:
        residuals_n = np.empty(n, dtype=np.float64)
        residuals_n[:-1] = tv_res_step
        residuals_n[-1] = tv_res_step[-1]

    decomp = decompose_inertia_modes(t_seg, tensors)
    morph = compute_morph_score(
        const_residual_rmse=const_rmse,
        tv_residual_rmse=tv_rmse,
        decomposition=decomp,
        identifiability=static_est.identifiability,
        gyro_noise_floor=gyro_noise_floor * max(dt_solve, 1e-3) * 2.0,
    )

    notes: list[str] = list(morph.notes)
    if bin_size > 1:
        notes.append(
            f"Anti-alias bin-averaged high-rate gyro ({1.0/dt_full:.0f} Hz -> {1.0/dt_solve:.0f} Hz, "
            f"bin={bin_size}) inside TV inertia solver and interpolated back to {n} frames."
        )
    if psd_clamped > 0:
        notes.append(f"Clamped eigenvalues to remain PSD in {psd_clamped}/{n} frames.")
    if not np.all(feas_mask):
        infeas = int(np.sum(~feas_mask))
        notes.append(
            f"Projected triangle-inequality-violating box moments in {infeas}/{n} frames."
        )

    return TimeVaryingInertiaEstimate(
        t_s=t_seg,
        tensors=tensors,
        thetas=thetas,
        omega_body=omega_full,
        residuals=residuals_n,
        residual_mse=tv_mse,
        residual_rmse=tv_rmse,
        const_residual_mse=const_mse,
        const_residual_rmse=const_rmse,
        regularization_smooth=float(lambda_smooth),
        regularization_tv=float(lambda_tv),
        regularization_prior=float(lambda_prior),
        psd_clamped_frames=psd_clamped,
        decomposition=decomp,
        morph_score=morph,
        identifiability=static_est.identifiability,
        box_dims=box_dims,
        feasibility_mask=feas_mask,
        notes=tuple(notes),
    )
