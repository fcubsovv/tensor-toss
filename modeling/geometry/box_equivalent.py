"""Equivalent solid rectangular box dimensions and triangle-inequality validation."""

from __future__ import annotations

import numpy as np

from ..schemas import (
    BoxDimensions,
    FloatArray,
    ModelingError,
    ScaleMode,
    ensure_symmetric_tensor,
)


def _proper_eigh(inertia: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return ascending principal moments and proper orthogonal axes (det=+1)."""
    sym = ensure_symmetric_tensor(inertia)
    evals, evecs = np.linalg.eigh(sym)
    order = np.argsort(evals)
    evals = evals[order]
    evecs = evecs[:, order]
    if float(np.linalg.det(evecs)) < 0.0:
        evecs[:, 2] = -evecs[:, 2]
    return evals.astype(np.float64), evecs.astype(np.float64)


def _project_moments_to_box_cone(
    moments: FloatArray,
    *,
    min_moment_eps: float = 1e-9,
) -> tuple[FloatArray, list[str]]:
    """Compute Euclidean projection of sorted principal moments onto the feasible box cone.

    Cone constraints:
        I1 >= 0, I2 >= 0, I3 >= 0
        I2 + I3 >= I1
        I1 + I3 >= I2
        I1 + I2 >= I3

    For ascending ``I1 <= I2 <= I3``, the only triangle inequality that can be
    violated is ``I1 + I2 >= I3``.
    """
    m = np.asarray(moments, dtype=np.float64).copy()
    if m.shape != (3,):
        raise ModelingError(f"Expected 3 principal moments, got shape {m.shape}.")

    violations: list[str] = []
    if m[0] < -min_moment_eps:
        violations.append("I1 < 0")
    if m[1] < -min_moment_eps:
        violations.append("I2 < 0")
    if m[2] < -min_moment_eps:
        violations.append("I3 < 0")
    if m[1] + m[2] < m[0] - min_moment_eps:
        violations.append("I2 + I3 < I1")
    if m[0] + m[2] < m[1] - min_moment_eps:
        violations.append("I1 + I3 < I2")
    if m[0] + m[1] < m[2] - min_moment_eps:
        violations.append("I1 + I2 < I3")

    if not violations:
        return np.maximum(m, 0.0), []

    # Step 1: project onto non-negative orthant and sort ascending.
    p = np.maximum(m, 0.0)
    order = np.argsort(p)
    ps = p[order].copy()

    # Step 2: if ps[0] + ps[1] < ps[2], project orthogonally onto ps[0] + ps[1] - ps[2] = 0.
    # Normal vector n = [1, 1, -1], ||n||^2 = 3.
    deficit = ps[2] - (ps[0] + ps[1])
    if deficit > 0.0:
        shift = deficit / 3.0
        ps[0] += shift
        ps[1] += shift
        ps[2] -= shift
        # Re-check non-negativity in extreme negative input cases.
        if ps[2] < 0.0:
            ps[2] = 0.0
        if ps[0] < 0.0:
            ps[0] = 0.0
            avg = 0.5 * (ps[1] + ps[2])
            ps[1] = max(avg, 0.0)
            ps[2] = max(avg, 0.0)
        if ps[1] < 0.0:
            ps[1] = 0.0
            avg = 0.5 * (ps[0] + ps[2])
            ps[0] = max(avg, 0.0)
            ps[2] = max(avg, 0.0)

    out = np.empty(3, dtype=np.float64)
    out[order] = ps
    out = np.maximum(out, min_moment_eps)
    return out, violations


def validate_box_feasibility(
    principal_moments: FloatArray,
    *,
    tolerance: float = 1e-9,
    lamina_ratio_threshold: float = 1e-3,
    sphere_spread_threshold: float = 1e-2,
) -> tuple[bool, bool, tuple[str, ...], FloatArray, float]:
    """Validate triangle inequalities and project infeasible moments to the nearest solid box.

    Returns:
        Tuple ``(is_feasible, is_degenerate, violated_inequalities, projected_moments, projection_residual)``.
    """
    raw = np.sort(np.asarray(principal_moments, dtype=np.float64))
    if raw.shape != (3,):
        raise ModelingError(f"Expected 3 principal moments, got shape {raw.shape}.")

    projected, violations = _project_moments_to_box_cone(raw, min_moment_eps=tolerance)
    proj_residual = float(np.linalg.norm(projected - raw))
    is_feasible = len(violations) == 0

    # Check physical degeneracy: lamina / thin rod (near-zero edge) or near-spherical symmetry.
    s = np.sort(projected)
    a2 = max(0.0, float(s[1] + s[2] - s[0]))
    b2 = max(0.0, float(s[0] + s[2] - s[1]))
    c2 = max(0.0, float(s[0] + s[1] - s[2]))
    dims = np.sqrt(np.array([a2, b2, c2], dtype=np.float64))
    max_dim = float(np.max(dims))
    min_dim = float(np.min(dims))
    is_lamina_or_zero = (max_dim <= tolerance) or ((min_dim / max(max_dim, tolerance)) < lamina_ratio_threshold)
    spread = (float(s[2] - s[0]) / max(float(s[2]), tolerance))
    is_sphere_like = spread < sphere_spread_threshold
    is_degenerate = (not is_feasible) or is_lamina_or_zero or is_sphere_like

    return is_feasible, is_degenerate, tuple(violations), projected, proj_residual


def inertia_to_box_dims(
    inertia: FloatArray,
    *,
    mass_kg: float | None = None,
    scale_factor: float | None = None,
    tolerance: float = 1e-9,
) -> BoxDimensions:
    """Convert a symmetric 3x3 inertia tensor to equivalent solid rectangular box dimensions.

    Uses the uniform solid cuboid relations:
        ``I_1 = (m / 12) (b^2 + c^2)``
        ``I_2 = (m / 12) (a^2 + c^2)``
        ``I_3 = (m / 12) (a^2 + b^2)``
    giving:
        ``a = sqrt(6/m * (I_2 + I_3 - I_1))`` (and cyclic permutations).

    When ``mass_kg`` is omitted, dimensions represent **relative proportions** computed
    with an effective unit mass on the trace-normalized (or explicitly scaled) tensor.
    """
    raw_moments, axes = _proper_eigh(inertia)

    if mass_kg is not None:
        m = float(mass_kg)
        if not np.isfinite(m) or m <= 0.0:
            raise ModelingError(f"mass_kg must be positive and finite, got {mass_kg}.")
        scale_mode: ScaleMode = "mass_kg"
        eff_scale = 1.0 if scale_factor is None else float(scale_factor)
        working_moments = raw_moments * eff_scale
        coeff = 6.0 / m
        caveat = (
            f"Absolute meters assuming uniform solid rectangular density and mass={m:.4f} kg."
        )
    elif scale_factor is not None:
        eff_scale = float(scale_factor)
        if not np.isfinite(eff_scale) or eff_scale <= 0.0:
            raise ModelingError(f"scale_factor must be positive and finite, got {scale_factor}.")
        scale_mode = "explicit_scale"
        working_moments = raw_moments * eff_scale
        coeff = 6.0
        caveat = (
            f"Scaled dimensions using explicit scale_factor={eff_scale:.6g}; absolute meters "
            "require known mass and uniform density."
        )
    else:
        scale_mode = "relative_unit_trace"
        trace = float(np.sum(np.maximum(raw_moments, 0.0)))
        eff_scale = 1.0 / trace if trace > tolerance else 1.0
        working_moments = raw_moments * eff_scale
        coeff = 6.0
        caveat = (
            "Relative box proportions only (mass/torque scale unobservable from torque-free IMU "
            "kinematics; tensor trace normalized to 1.0)."
        )

    is_feasible, is_degenerate, violations, projected, proj_res = validate_box_feasibility(
        working_moments,
        tolerance=tolerance,
    )

    p1, p2, p3 = float(projected[0]), float(projected[1]), float(projected[2])
    a = float(np.sqrt(max(0.0, coeff * (p2 + p3 - p1))))
    b = float(np.sqrt(max(0.0, coeff * (p1 + p3 - p2))))
    c = float(np.sqrt(max(0.0, coeff * (p1 + p2 - p3))))

    return BoxDimensions(
        a=a,
        b=b,
        c=c,
        principal_moments=working_moments,
        principal_axes=axes,
        is_feasible=is_feasible,
        is_degenerate=is_degenerate,
        violated_inequalities=violations,
        projected_moments=projected,
        projection_residual=proj_res,
        scale_mode=scale_mode,
        scale_factor=eff_scale,
        mass_kg=mass_kg,
        scale_caveat=caveat,
    )
