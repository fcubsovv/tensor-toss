"""Публичный фасад офлайн-ядра модели тела.

Слои: core (данные и математика) <- identification/scaling (оценки) <-
experiment (сегментация, кампания, отчёт); io и simulation независимы.
"""

from .core.flight import Flight
from .core.kinematics import orientations
from .core.model import Body, SensorArray
from .core.tensor import (
    INERTIA_BASIS,
    Principal,
    equivalent_box,
    equivalent_ellipsoid,
    from_components,
    inertia_ellipsoid_semiaxes,
    metric_inertia_ellipsoid_semiaxes,
    principal,
    radii_of_gyration,
    rotate,
    shift,
    to_components,
)
from .experiment.campaign import Campaign, PendulumRecord
from .experiment.replay import (
    AnalyticThrow,
    ReplayFrames,
    ReplayOrientation,
    ReplayTimeline,
    analytic_throw,
    replay_frames,
    replay_timeline,
    window_orientation,
)
from .experiment.report import build_report, format_markdown, jsonable
from .experiment.windows import (
    DetectConfig,
    DetectedFlights,
    DetectedWindow,
    detect_flights,
)
from .experiment.segment import (
    FlightSegmentConfig,
    OscillationSegmentConfig,
    Segment,
    SegmentSearch,
    search_flight,
    search_oscillation,
)
from .identification.fit import FlightFit, fit_flights
from .identification.inertia import shape_residual, shape_system
from .identification.motion import (
    MotionModel,
    Trajectory,
    apply_acc_calibration,
    body_kinematics,
    integrate_motion,
    prepare_motion,
    trajectory_window,
)
from .identification.tracking import (
    InertiaTrack,
    ShapeScan,
    box_sides_from_axis_moments,
    box_sides_from_ratios,
    scan_shape_quality,
    track_flight_inertia,
    track_inertia_shape,
)
from .io.csv import flight_from_channels, load_host_csv, write_host_csv
from .scaling.inertia import (
    ScaleResult,
    scale_inertia,
    torsion_constant,
    torsion_moment,
    trifilar_moment,
)
from .scaling.oscillation import (
    AxisMoment,
    Oscillation,
    axis_from_gyro,
    fit_oscillation,
    physical_pendulum,
)
from .scaling.pendulum import PendulumAxis, pendulum_scale
from .simulation.flight import simulate_flight

__all__ = [
    "AnalyticThrow",
    "AxisMoment",
    "Body",
    "Campaign",
    "DetectConfig",
    "DetectedFlights",
    "DetectedWindow",
    "Flight",
    "FlightFit",
    "FlightSegmentConfig",
    "INERTIA_BASIS",
    "InertiaTrack",
    "MotionModel",
    "Oscillation",
    "OscillationSegmentConfig",
    "PendulumAxis",
    "PendulumRecord",
    "Principal",
    "ReplayFrames",
    "ReplayOrientation",
    "ReplayTimeline",
    "ScaleResult",
    "Segment",
    "SegmentSearch",
    "SensorArray",
    "ShapeScan",
    "Trajectory",
    "analytic_throw",
    "apply_acc_calibration",
    "axis_from_gyro",
    "body_kinematics",
    "box_sides_from_axis_moments",
    "box_sides_from_ratios",
    "build_report",
    "detect_flights",
    "equivalent_box",
    "equivalent_ellipsoid",
    "fit_flights",
    "fit_oscillation",
    "flight_from_channels",
    "format_markdown",
    "from_components",
    "inertia_ellipsoid_semiaxes",
    "metric_inertia_ellipsoid_semiaxes",
    "integrate_motion",
    "jsonable",
    "load_host_csv",
    "orientations",
    "pendulum_scale",
    "physical_pendulum",
    "prepare_motion",
    "principal",
    "radii_of_gyration",
    "replay_frames",
    "replay_timeline",
    "rotate",
    "scale_inertia",
    "scan_shape_quality",
    "search_flight",
    "search_oscillation",
    "shape_residual",
    "shape_system",
    "shift",
    "simulate_flight",
    "to_components",
    "track_flight_inertia",
    "track_inertia_shape",
    "trajectory_window",
    "window_orientation",
    "write_host_csv",
    "torsion_constant",
    "torsion_moment",
    "trifilar_moment",
]
