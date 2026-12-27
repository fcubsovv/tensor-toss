"""Estimation subpackage for static, windowed, and time-varying inertia recovery."""

from .diagnostics import compute_morph_score, score_identifiability
from .state_space_tv import decompose_inertia_modes, fit_time_varying_inertia
from .static_tensor import (
    build_differential_euler_matrix,
    build_integral_euler_matrix,
    estimate_relative_pose,
    solve_static_shape,
)
from .windowed_tensor import compute_sliding_inertia, merge_window_estimates

__all__ = [
    "build_differential_euler_matrix",
    "build_integral_euler_matrix",
    "compute_morph_score",
    "compute_sliding_inertia",
    "decompose_inertia_modes",
    "estimate_relative_pose",
    "fit_time_varying_inertia",
    "merge_window_estimates",
    "score_identifiability",
    "solve_static_shape",
]
