"""Идентификация формы тензора, ЦМ и геометрии датчиков по полёту."""

from .fit import FlightFit, fit_flights
from .motion import (
    MotionModel,
    Trajectory,
    apply_acc_calibration,
    body_kinematics,
    integrate_motion,
    prepare_motion,
    trajectory_window,
)
from .tracking import (
    InertiaTrack,
    ShapeScan,
    box_sides_from_axis_moments,
    box_sides_from_ratios,
    scan_shape_quality,
    track_flight_inertia,
    track_inertia_shape,
)

__all__ = [
    "FlightFit",
    "InertiaTrack",
    "MotionModel",
    "ShapeScan",
    "Trajectory",
    "apply_acc_calibration",
    "body_kinematics",
    "box_sides_from_axis_moments",
    "box_sides_from_ratios",
    "fit_flights",
    "integrate_motion",
    "prepare_motion",
    "scan_shape_quality",
    "track_flight_inertia",
    "track_inertia_shape",
    "trajectory_window",
]
