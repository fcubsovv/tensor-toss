"""Rigid, morphing, hybrid, and multi-throw campaign simulation."""

from .campaign_trajectories import align_throws_to_common_origin, reconstruct_all_throws
from .contact_and_noise import apply_sensor_model, score_against_raw_grid
from .morphing_throw import build_hybrid_scenario, simulate_morphing_flight
from .rigid_throw import simulate_rigid_flight
from .trajectory_impact import (
    detect_and_characterize_impact,
    estimate_launch_velocity,
    estimate_throw_initial_conditions,
    integrate_throw_trajectory,
    reconstruct_single_throw,
)

__all__ = [
    "align_throws_to_common_origin",
    "apply_sensor_model",
    "build_hybrid_scenario",
    "detect_and_characterize_impact",
    "estimate_launch_velocity",
    "estimate_throw_initial_conditions",
    "integrate_throw_trajectory",
    "reconstruct_all_throws",
    "reconstruct_single_throw",
    "score_against_raw_grid",
    "simulate_morphing_flight",
    "simulate_rigid_flight",
]
