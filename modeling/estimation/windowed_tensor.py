"""Sliding-window inertia estimation with sign/trace alignment across overlaps."""

from __future__ import annotations

import numpy as np

from ..schemas import (
    DegenerateDataError,
    FloatArray,
    UniformGridFrame,
    WindowInertiaEstimate,
    ensure_symmetric_tensor,
)
from .static_tensor import solve_static_shape


def _align_axes_to_reference(axes: FloatArray, ref_axes: FloatArray) -> FloatArray:
    """Flip eigenvector signs so columns align with ``ref_axes`` while preserving det=+1."""
    aligned = axes.copy()
    for col in range(3):
        if float(np.dot(aligned[:, col], ref_axes[:, col])) < 0.0:
            aligned[:, col] = -aligned[:, col]
    if float(np.linalg.det(aligned)) < 0.0:
        aligned[:, 2] = -aligned[:, 2]
    return aligned


def compute_sliding_inertia(
    grid: UniformGridFrame,
    *,
    start_idx: int = 0,
    end_idx: int | None = None,
    window_samples: int = 40,
    step_samples: int = 10,
    use_integral_form: bool = True,
    span_steps: int = 2,
    fuse_sensors: bool = True,
) -> list[WindowInertiaEstimate]:
    """Estimate trace-normalized inertia tensors over overlapping sliding windows."""
    hi = grid.t_s.size if end_idx is None else int(end_idx)
    lo = int(start_idx)
    span = hi - lo
    if span < 8:
        raise DegenerateDataError(
            f"Segment too short for sliding-window estimation ({span} samples, need >= 8)."
        )

    win = max(8, min(int(window_samples), span))
    step = max(1, int(step_samples))

    starts = list(range(lo, hi - win + 1, step))
    if not starts or starts[-1] + win < hi:
        starts.append(hi - win)

    estimates: list[WindowInertiaEstimate] = []
    ref_axes: FloatArray | None = None

    for idx, w_start in enumerate(starts):
        w_end = w_start + win
        t_start = float(grid.t_s[w_start])
        t_end = float(grid.t_s[w_end - 1])
        t_center = 0.5 * (t_start + t_end)
        notes: list[str] = []
        try:
            est = solve_static_shape(
                grid,
                start_idx=w_start,
                end_idx=w_end,
                use_integral_form=use_integral_form,
                span_steps=span_steps,
                fuse_sensors=fuse_sensors,
                prefer_body_module=False,
            )
            axes = est.principal_axes.copy()
            if ref_axes is not None:
                axes = _align_axes_to_reference(axes, ref_axes)
            ref_axes = axes
            valid = est.identifiability.design_rank >= 5 and np.all(np.isfinite(est.inertia))
            if not valid:
                notes.append("Window is poorly identifiable (rank < 5 or pure spin).")
            notes.extend(est.notes)
            estimates.append(
                WindowInertiaEstimate(
                    window_index=idx,
                    t_center_s=t_center,
                    t_start_s=t_start,
                    t_end_s=t_end,
                    start_idx=w_start,
                    end_idx=w_end,
                    inertia=ensure_symmetric_tensor(est.inertia),
                    theta=est.theta.copy(),
                    principal_moments=est.principal_moments.copy(),
                    principal_axes=axes,
                    residual_rmse=est.residual_rmse,
                    identifiability=est.identifiability,
                    valid=valid,
                    notes=tuple(notes),
                )
            )
        except Exception as exc:
            fallback_I = np.eye(3, dtype=np.float64) / 3.0
            fallback_axes = np.eye(3, dtype=np.float64) if ref_axes is None else ref_axes.copy()
            estimates.append(
                WindowInertiaEstimate(
                    window_index=idx,
                    t_center_s=t_center,
                    t_start_s=t_start,
                    t_end_s=t_end,
                    start_idx=w_start,
                    end_idx=w_end,
                    inertia=fallback_I,
                    theta=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0]),
                    principal_moments=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
                    principal_axes=fallback_axes,
                    residual_rmse=float("inf"),
                    identifiability=solve_static_shape(
                        grid, start_idx=lo, end_idx=hi, prefer_body_module=False
                    ).identifiability,
                    valid=False,
                    notes=(f"Window fit failed: {exc}",),
                )
            )
    return estimates


def merge_window_estimates(
    windows: list[WindowInertiaEstimate],
    t_grid: FloatArray,
    *,
    kernel_sigma_s: float | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Align signs/traces across overlapping windows and blend onto ``t_grid``.

    Returns:
        Tuple ``(tensors, principal_moments, principal_axes)`` of shapes
        ``(N, 3, 3)``, ``(N, 3)``, and ``(N, 3, 3)``.
    """
    if not windows:
        raise DegenerateDataError("No window estimates provided to merge_window_estimates.")

    valid_windows = [w for w in windows if w.valid] or windows
    centers = np.array([w.t_center_s for w in valid_windows], dtype=np.float64)
    if kernel_sigma_s is None:
        if centers.size > 1:
            sigma = max(float(np.median(np.diff(np.sort(centers)))) * 1.2, 1e-3)
        else:
            sigma = 0.05
    else:
        sigma = max(float(kernel_sigma_s), 1e-6)

    # Ensure every window tensor is strictly symmetric, positive trace, and unit-trace.
    norm_tensors = []
    weights_base = []
    for w in valid_windows:
        I_w = ensure_symmetric_tensor(w.inertia)
        tr = float(np.trace(I_w))
        if tr < 0.0:
            I_w = -I_w
            tr = -tr
        if tr > 1e-12:
            I_w = I_w / tr
        norm_tensors.append(I_w)
        # Weight down poorly conditioned windows.
        cond = w.identifiability.condition_number
        cond_w = 1.0 / (1.0 + max(0.0, np.log10(max(cond, 1.0))) * 0.25) if np.isfinite(cond) else 0.1
        weights_base.append(cond_w if w.valid else 0.05)

    stack_I = np.stack(norm_tensors, axis=0)
    w_base = np.asarray(weights_base, dtype=np.float64)

    n = t_grid.size
    out_I = np.empty((n, 3, 3), dtype=np.float64)
    out_evals = np.empty((n, 3), dtype=np.float64)
    out_axes = np.empty((n, 3, 3), dtype=np.float64)

    prev_axes: FloatArray | None = None
    for i, t in enumerate(t_grid):
        dt = centers - float(t)
        kern = np.exp(-0.5 * (dt / sigma) ** 2) * w_base
        k_sum = float(np.sum(kern))
        if k_sum < 1e-12:
            kern = np.ones_like(w_base) / float(w_base.size)
        else:
            kern /= k_sum
        I_blend = ensure_symmetric_tensor(np.tensordot(kern, stack_I, axes=(0, 0)))
        tr = float(np.trace(I_blend))
        if tr > 1e-12:
            I_blend /= tr
        evals, evecs = np.linalg.eigh(I_blend)
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]
        if float(np.linalg.det(evecs)) < 0.0:
            evecs[:, 2] = -evecs[:, 2]
        if prev_axes is not None:
            evecs = _align_axes_to_reference(evecs, prev_axes)
        prev_axes = evecs
        out_I[i] = I_blend
        out_evals[i] = evals
        out_axes[i] = evecs

    return out_I, out_evals, out_axes
