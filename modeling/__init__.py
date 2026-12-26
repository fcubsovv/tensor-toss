"""Pure Python scientific modeling pipeline for two-sensor rigid and morphing bodies.

Architecture boundaries:
- Zero hardware transport, serial/WiFi, or GUI toolkit dependencies.
- Body frame is anchored to the designated anchor sensor (sensor 0 by default).
- All 3x3 inertia tensors are explicitly symmetrized and validated.
"""

from .schemas import (
    ArtifactFlags,
    BoxDimensions,
    BoxTrajectory,
    CampaignScene,
    ComparisonReport,
    DiagnosticReport,
    FlightScene,
    FlightSegment,
    IdentifiabilityScore,
    ImpactEvent,
    InertiaDecomposition,
    LaunchConditions,
    MorphScore,
    MultiThrowCampaign,
    RawSensorFrame,
    RelativePoseEstimate,
    SensorModelConfig,
    SimulationTrajectory,
    StaticInertiaEstimate,
    ThrowReconstruction,
    ThrowSegment,
    ThrowWindowBundle,
    TimeVaryingInertiaEstimate,
    TrajectoryState,
    UniformGridFrame,
    WindowInertiaEstimate,
)

__all__ = [
    "ArtifactFlags",
    "BoxDimensions",
    "BoxTrajectory",
    "CampaignScene",
    "ComparisonReport",
    "DiagnosticReport",
    "FlightScene",
    "FlightSegment",
    "IdentifiabilityScore",
    "ImpactEvent",
    "InertiaDecomposition",
    "LaunchConditions",
    "MorphScore",
    "MultiThrowCampaign",
    "RawSensorFrame",
    "RelativePoseEstimate",
    "SensorModelConfig",
    "SimulationTrajectory",
    "StaticInertiaEstimate",
    "ThrowReconstruction",
    "ThrowSegment",
    "ThrowWindowBundle",
    "TimeVaryingInertiaEstimate",
    "TrajectoryState",
    "UniformGridFrame",
    "WindowInertiaEstimate",
]
