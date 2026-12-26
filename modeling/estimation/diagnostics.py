"""Observability, spin-degeneracy, and morphing diagnostic scoring."""

from __future__ import annotations

import numpy as np

from ..schemas import (
    FloatArray,
    IdentifiabilityScore,
    InertiaDecomposition,
    MorphScore,
)


def score_identifiability(
    design_matrix: FloatArray,
    *,
    omega_body: FloatArray | None = None,
    principal_moments: FloatArray | None = None,
    rank_tol_ratio: float = 1e-6,
    cond_threshold: float = 1e3,
    spin_threshold: float = 0.08,
) -> IdentifiabilityScore:
    """Assess linear identifiability of the 6-parameter Euler inertia regression.

    Because torque-free Euler dynamics are homogeneous (``A @ theta = 0``), full
    estimation of shape ratios requires rank >= 5 (one null direction corresponds to
    the unobservable overall scale). Pure single-axis spin drops the rank further and
    yields high ``spin_degeneracy_ratio``.
    """
    A = np.asarray(design_matrix, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] != 6:
        raise ValueError(f"Expected design matrix of shape (M, 6), got {A.shape}.")

    notes: list[str] = []
    max_rank = 6

    if A.shape[0] < 3 or not np.all(np.isfinite(A)):
        return IdentifiabilityScore(
            design_rank=0,
            max_rank=max_rank,
            condition_number=float("inf"),
            singular_values=np.zeros(6, dtype=np.float64),
            spin_degeneracy_ratio=0.0,
            is_identifiable=False,
            is_pure_spin=True,
            eigenvalue_spread_ratio=0.0,
            notes=("Insufficient or non-finite rows in Euler design matrix.",),
        )

    sv = np.linalg.svd(A, compute_uv=False)
    if sv.size < 6:
        sv = np.pad(sv, (0, 6 - sv.size), constant_values=0.0)
    s_max = float(sv[0])
    if s_max < 1e-12:
        return IdentifiabilityScore(
            design_rank=0,
            max_rank=max_rank,
            condition_number=float("inf"),
            singular_values=sv,
            spin_degeneracy_ratio=0.0,
            is_identifiable=False,
            is_pure_spin=True,
            eigenvalue_spread_ratio=0.0,
            notes=("Zero excitation: angular velocity and acceleration are negligible.",),
        )

    rank = int(np.sum(sv > s_max * rank_tol_ratio))
    # Homogeneous system: ratio of largest to 5th singular value measures conditioning of shape subspace.
    s_eff = float(sv[4]) if sv[4] > 1e-15 else 0.0
    cond = float(s_max / s_eff) if s_eff > 0.0 else float("inf")

    spin_ratio = 1.0
    is_pure_spin = False
    if omega_body is not None and omega_body.shape[0] >= 3:
        centered = omega_body - np.mean(omega_body, axis=0, keepdims=True)
        w_sv = np.linalg.svd(centered, compute_uv=False)
        if w_sv[0] > 1e-9:
            # Ratio of secondary excitation to primary axis variance
            spin_ratio = float(w_sv[1] / w_sv[0]) if w_sv.size > 1 else 0.0
            is_pure_spin = spin_ratio < spin_threshold
        else:
            spin_ratio = 0.0
            is_pure_spin = True

    spread_ratio = 1.0
    if principal_moments is not None and np.asarray(principal_moments).size == 3:
        pm = np.sort(np.maximum(np.asarray(principal_moments, dtype=np.float64), 0.0))
        spread_ratio = float((pm[2] - pm[0]) / max(pm[2], 1e-12))

    is_identifiable = (rank >= 5) and (cond < cond_threshold) and (not is_pure_spin)
    if rank < 5:
        notes.append(f"Rank deficient Euler design (rank={rank}/5 required for shape ratios).")
    if cond >= cond_threshold:
        notes.append(f"Ill-conditioned Euler regression (cond={cond:.2e} >= {cond_threshold:.1e}).")
    if is_pure_spin:
        notes.append(
            f"Near pure-axis spin detected (spin_degeneracy_ratio={spin_ratio:.3f} < {spin_threshold})."
        )
    if spread_ratio < 0.03:
        notes.append("Principal moments are nearly spherical; principal axes are ill-determined.")

    return IdentifiabilityScore(
        design_rank=rank,
        max_rank=max_rank,
        condition_number=cond,
        singular_values=sv,
        spin_degeneracy_ratio=spin_ratio,
        is_identifiable=is_identifiable,
        is_pure_spin=is_pure_spin,
        eigenvalue_spread_ratio=spread_ratio,
        notes=tuple(notes),
    )


def compute_morph_score(
    *,
    const_residual_rmse: float,
    tv_residual_rmse: float,
    decomposition: InertiaDecomposition,
    identifiability: IdentifiabilityScore,
    gyro_noise_floor: float = 0.02,
    residual_improvement_threshold: float = 0.20,
    dimension_change_threshold: float = 0.05,
) -> MorphScore:
    """Distinguish genuine ``I(t)`` dimension morphing from noise, bias, or pure axis rotation.

    Combines four orthogonal indicators:
    1. Residual reduction ``(const_rmse - tv_rmse) / const_rmse`` (penalized when
       ``const_rmse`` sits near the gyro noise floor).
    2. Trace-normalized eigenvalue / box-dimension variation (invariant to rigid
       principal-axis rotation!).
    3. Axis-rotation fraction (warns when apparent tensor change is dominated by
       eigenframe reorientation or near-spherical degeneracy rather than box morphing).
    4. Identifiability penalty from Euler design conditioning and pure-spin checks.
    """
    c_rmse = max(float(const_residual_rmse), 0.0)
    t_rmse = max(float(tv_residual_rmse), 0.0)
    denom = max(c_rmse, 1e-12)
    imp_ratio = float(np.clip((c_rmse - t_rmse) / denom, 0.0, 1.0))

    noise_ratio = float(c_rmse / max(gyro_noise_floor, 1e-6))
    noise_gate = float(np.clip((noise_ratio - 1.0) / 3.0, 0.0, 1.0))

    dim_var = float(decomposition.dimension_variation_norm)
    dim_score = float(np.clip(dim_var / max(dimension_change_threshold * 3.0, 1e-6), 0.0, 1.0))

    # Compare normalized principal-axis rotation against dimension morph magnitude.
    axis_norm = float(decomposition.axis_rotation_total_rad / np.pi)
    total_change = dim_var + axis_norm + 1e-12
    dim_frac = float(dim_var / total_change)
    axis_frac = float(axis_norm / total_change)

    if identifiability.is_identifiable:
        id_penalty = 1.0
    elif identifiability.design_rank >= 5:
        id_penalty = 0.6
    else:
        id_penalty = 0.25

    degen_frac = float(np.mean(decomposition.degeneracy_mask)) if decomposition.degeneracy_mask.size else 0.0
    if degen_frac > 0.5:
        id_penalty *= 0.8

    raw_score = (0.50 * imp_ratio + 0.50 * dim_score) * noise_gate * id_penalty
    # Suppress score if variation is overwhelmingly pure axis rotation with tiny dimension change.
    if dim_var < dimension_change_threshold and axis_frac > 0.75:
        raw_score *= 0.35

    score = float(np.clip(raw_score, 0.0, 1.0))

    notes: list[str] = []
    if noise_ratio < 1.5:
        notes.append("const_I residual is near the expected gyro noise floor; morphing is not justified.")
    if axis_frac > 0.75 and dim_var < dimension_change_threshold:
        notes.append(
            "Observed tensor drift is dominated by principal-axis rotation rather than box-dimension morphing."
        )
    if degen_frac > 0.35:
        notes.append(
            f"{degen_frac * 100:.0f}% of frames are near eigenvalue degeneracy; axis tracking is ill-conditioned."
        )
    if not identifiability.is_identifiable:
        notes.append("Identifiability penalty applied due to conditioning or single-axis spin.")

    if score >= 0.55 and imp_ratio >= residual_improvement_threshold and dim_var >= dimension_change_threshold:
        verdict = "morphing_supported"
        likely = True
    elif score >= 0.28:
        verdict = "ambiguous"
        likely = False
    else:
        verdict = "rigid_consistent"
        likely = False

    return MorphScore(
        morph_score=score,
        is_morphing_likely=likely,
        residual_improvement_ratio=imp_ratio,
        dimension_change_fraction=dim_frac,
        axis_rotation_fraction=axis_frac,
        noise_floor_ratio=noise_ratio,
        identifiability_penalty=id_penalty,
        verdict=verdict,
        notes=tuple(notes),
    )
