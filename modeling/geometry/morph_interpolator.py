"""Smooth interpolation of equivalent-box trajectories and tensor reconstruction."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..schemas import (
    BoxTrajectory,
    DegenerateDataError,
    FloatArray,
    ModelingError,
    ScaleMode,
    ensure_symmetric_tensor,
)


def _align_axes_sequence(axes_seq: FloatArray) -> FloatArray:
    """Ensure sign continuity and det=+1 across a sequence of principal frames."""
    out = axes_seq.copy()
    for k in range(out.shape[0]):
        Q = out[k]
        if float(np.linalg.det(Q)) < 0.0:
            Q[:, 2] = -Q[:, 2]
        if k > 0:
            for col in range(3):
                if float(np.dot(Q[:, col], out[k - 1, :, col])) < 0.0:
                    Q[:, col] = -Q[:, col]
            if float(np.linalg.det(Q)) < 0.0:
                Q[:, 2] = -Q[:, 2]
        out[k] = Q
    return out


def _orthonormalize(M: FloatArray) -> FloatArray:
    """Project a near-orthogonal 3x3 matrix onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, 2] = -U[:, 2]
        R = U @ Vt
    return R


def reconstruct_tensor_from_box(
    a: float,
    b: float,
    c: float,
    *,
    mass_kg: float | None = None,
    principal_axes: FloatArray | None = None,
    normalize_trace: bool = False,
) -> FloatArray:
    """Reconstruct a symmetric 3x3 inertia tensor from equivalent box dimensions ``(a, b, c)``.

    Uses:
        ``I_1 = (m/12)(b^2 + c^2)``, ``I_2 = (m/12)(a^2 + c^2)``, ``I_3 = (m/12)(a^2 + b^2)``.
    """
    aa, bb, cc = max(float(a), 0.0), max(float(b), 0.0), max(float(c), 0.0)
    m = 1.0 if mass_kg is None else float(mass_kg)
    if not np.isfinite(m) or m <= 0.0:
        raise ModelingError(f"mass_kg must be positive and finite, got {mass_kg}.")
    coeff = m / 12.0
    I_diag = np.diag(
        [
            coeff * (bb * bb + cc * cc),
            coeff * (aa * aa + cc * cc),
            coeff * (aa * aa + bb * bb),
        ]
    ).astype(np.float64)

    if principal_axes is not None:
        Q = _orthonormalize(np.asarray(principal_axes, dtype=np.float64))
        I_mat = Q @ I_diag @ Q.T
    else:
        I_mat = I_diag

    I_mat = ensure_symmetric_tensor(I_mat)
    if normalize_trace:
        tr = float(np.trace(I_mat))
        if tr > 1e-12:
            I_mat = I_mat / tr
    return I_mat


def interpolate_box_trajectory(
    t_src: FloatArray,
    dims_src: FloatArray,
    t_target: FloatArray,
    *,
    principal_axes_src: FloatArray | None = None,
    mass_kg: float | None = None,
    scale_mode: ScaleMode = "relative_unit_trace",
    min_dim_eps: float = 1e-4,
) -> BoxTrajectory:
    """Smoothly interpolate box dimensions ``(a, b, c)`` and axes onto ``t_target``.

    Uses shape-preserving PCHIP interpolation to avoid spline overshoot into negative
    edge lengths, and reconstructs strictly symmetric inertia tensors at every frame.
    """
    ts = np.asarray(t_src, dtype=np.float64)
    ds = np.asarray(dims_src, dtype=np.float64)
    tt = np.asarray(t_target, dtype=np.float64)

    if ts.ndim != 1 or ds.shape != (ts.size, 3):
        raise ModelingError("Expected t_src shape (N,) and dims_src shape (N, 3).")
    if ts.size == 0 or tt.size == 0:
        raise DegenerateDataError("Cannot interpolate empty box trajectory.")

    order = np.argsort(ts)
    ts = ts[order]
    ds = ds[order]
    if principal_axes_src is not None:
        axes_in = _align_axes_sequence(np.asarray(principal_axes_src, dtype=np.float64)[order])
    else:
        axes_in = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], ts.size, axis=0)

    # Deduplicate timestamps for PCHIP monotonicity
    uniq_t, uniq_idx = np.unique(ts, return_index=True)
    ds = ds[uniq_idx]
    axes_in = axes_in[uniq_idx]

    m = tt.size
    dims_out = np.empty((m, 3), dtype=np.float64)
    axes_out = np.empty((m, 3, 3), dtype=np.float64)

    if uniq_t.size == 1:
        dims_out[:] = np.maximum(ds[0], min_dim_eps)
        axes_out[:] = axes_in[0]
    else:
        t_clamped = np.clip(tt, float(uniq_t[0]), float(uniq_t[-1]))
        for col in range(3):
            interp = PchipInterpolator(uniq_t, ds[:, col], extrapolate=True)
            dims_out[:, col] = np.maximum(interp(t_clamped), min_dim_eps)
        for r in range(3):
            for c in range(3):
                axes_out[:, r, c] = np.interp(t_clamped, uniq_t, axes_in[:, r, c])
        for k in range(m):
            axes_out[k] = _orthonormalize(axes_out[k])
        axes_out = _align_axes_sequence(axes_out)

    tensors = np.empty((m, 3, 3), dtype=np.float64)
    feas = np.ones(m, dtype=bool)
    normalize_tr = scale_mode == "relative_unit_trace" and mass_kg is None
    for k in range(m):
        tensors[k] = reconstruct_tensor_from_box(
            float(dims_out[k, 0]),
            float(dims_out[k, 1]),
            float(dims_out[k, 2]),
            mass_kg=mass_kg,
            principal_axes=axes_out[k],
            normalize_trace=normalize_tr,
        )
        feas[k] = bool(np.all(dims_out[k] > min_dim_eps))

    if mass_kg is not None:
        caveat = f"Absolute meters assuming uniform solid cuboid density and mass={mass_kg:.4f} kg."
    else:
        caveat = (
            "Relative box proportions only (mass/torque scale unobservable from torque-free IMU "
            "kinematics; reconstructed tensors are trace-normalized)."
        )

    return BoxTrajectory(
        t_s=tt.copy(),
        dims=dims_out,
        principal_axes=axes_out,
        tensors=tensors,
        feasible_mask=feas,
        scale_mode="mass_kg" if mass_kg is not None else scale_mode,
        mass_kg=mass_kg,
        scale_caveat=caveat,
    )
