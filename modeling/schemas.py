"""Typed dataclass schemas for the two-sensor inertia modeling pipeline.

Conventions:
- SI units throughout: seconds (s), meters (m), kilograms (kg), m/s^2, rad/s.
- Quaternions are scalar-first ``[w, x, y, z]`` with unit norm.
- Body frame is anchored to the primary sensor (sensor 0 by default).
- All inertia tensors are symmetric 3x3 matrices in the body frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

RegimeName = Literal["rest", "launch", "flight", "impact", "settle"]
ScaleMode = Literal["relative_unit_trace", "mass_kg", "explicit_scale"]
ThrowStatus = Literal["ok", "degraded", "failed"]
LaunchAnchorMode = Literal[
    "explicit_v0",
    "markers_and_duration",
    "height_drop_only",
    "impulse_integral",
    "unanchored",
]


class ModelingError(ValueError):
    """Raised when modeling inputs or numerical invariants are invalid."""


class DegenerateDataError(ModelingError):
    """Raised when a flight segment is too short, static, or rank-deficient."""


def ensure_symmetric_tensor(inertia: NDArray[np.floating[Any]]) -> FloatArray:
    """Return a strictly symmetric float64 3x3 inertia matrix.

    Args:
        inertia: Input 3x3 array-like inertia tensor.

    Returns:
        Symmetrized ``0.5 * (I + I.T)`` float64 matrix.
    """
    mat = np.asarray(inertia, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ModelingError(f"Expected 3x3 inertia tensor, got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ModelingError("Inertia tensor contains NaN or infinite entries.")
    return 0.5 * (mat + mat.T)


def normalize_quaternion(
    q: NDArray[np.floating[Any]],
    *,
    positive_scalar: bool = False,
) -> FloatArray:
    """Normalize a scalar-first ``[w, x, y, z]`` quaternion (or array of quaternions).

    Guards against zero-norm vectors by falling back to identity ``[1, 0, 0, 0]``.
    """
    arr = np.asarray(q, dtype=np.float64).copy()
    if arr.ndim == 1:
        if arr.shape != (4,):
            raise ModelingError(f"Expected quaternion of shape (4,), got {arr.shape}.")
        norm = float(np.linalg.norm(arr))
        if not np.isfinite(norm) or norm < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        arr /= norm
        if positive_scalar and arr[0] < 0.0:
            arr = -arr
        return arr

    if arr.ndim == 2 and arr.shape[1] == 4:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        bad = (~np.isfinite(norms[:, 0])) | (norms[:, 0] < 1e-12)
        norms[bad] = 1.0
        arr[bad] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        arr /= norms
        if positive_scalar:
            neg = arr[:, 0] < 0.0
            arr[neg] = -arr[neg]
        return arr

    raise ModelingError(f"Expected quaternion shape (4,) or (N, 4), got {arr.shape}.")


def pack_symmetric_tensor(inertia: NDArray[np.floating[Any]]) -> FloatArray:
    """Pack a symmetric 3x3 tensor into ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]``."""
    sym = ensure_symmetric_tensor(inertia)
    return np.array(
        [sym[0, 0], sym[1, 1], sym[2, 2], sym[0, 1], sym[0, 2], sym[1, 2]],
        dtype=np.float64,
    )


def unpack_symmetric_tensor(theta: NDArray[np.floating[Any]]) -> FloatArray:
    """Unpack ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` into a symmetric 3x3 tensor."""
    v = np.asarray(theta, dtype=np.float64)
    if v.shape != (6,):
        raise ModelingError(f"Expected 6-element tensor vector, got shape {v.shape}.")
    return np.array(
        [
            [v[0], v[3], v[4]],
            [v[3], v[1], v[5]],
            [v[4], v[5], v[2]],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class RawSensorFrame:
    """Long-format raw IMU observations for an arbitrary 2-sensor subset."""

    t_us: IntArray
    t_s: FloatArray
    sensor: IntArray
    accel: FloatArray  # shape (M, 3), m/s^2
    gyro: FloatArray  # shape (M, 3), rad/s
    sensor_ids: tuple[int, int]
    anchor_sensor_id: int
    secondary_sensor_id: int
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UniformGridFrame:
    """Synchronized two-sensor IMU stream resampled onto a uniform time grid."""

    t_s: FloatArray  # shape (N,), monotonic relative seconds
    dt_s: float
    accel_0: FloatArray  # shape (N, 3), anchor sensor m/s^2
    gyro_0: FloatArray  # shape (N, 3), anchor sensor rad/s
    accel_1: FloatArray  # shape (N, 3), secondary sensor m/s^2
    gyro_1: FloatArray  # shape (N, 3), secondary sensor rad/s
    anchor_sensor_id: int
    secondary_sensor_id: int
    t0_us: int
    overlap_start_s: float
    overlap_end_s: float
    dropped_duplicates: int = 0
    interpolated_fraction_0: float = 0.0
    interpolated_fraction_1: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FlightSegment:
    """Detected motion regime interval over a ``UniformGridFrame``."""

    regime: RegimeName
    start_idx: int
    end_idx: int  # exclusive
    start_s: float
    end_s: float
    duration_s: float
    mean_accel_norm: float
    mean_gyro_norm: float
    confidence: float = 1.0


@dataclass(frozen=True)
class ArtifactFlags:
    """Per-sample and summary data-quality flags for a synchronized stream."""

    accel_clipping_0: NDArray[np.bool_]
    accel_clipping_1: NDArray[np.bool_]
    gyro_clipping_0: NDArray[np.bool_]
    gyro_clipping_1: NDArray[np.bool_]
    time_gap_mask: NDArray[np.bool_]
    accel_spike_mask: NDArray[np.bool_]
    gyro_spike_mask: NDArray[np.bool_]
    any_artifact: NDArray[np.bool_]
    gap_count: int
    clip_count: int
    spike_count: int
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelativePoseEstimate:
    """Estimated rigid rotation and lever-arm offset between sensor 0 and sensor 1.

    Convention:
        ``v_1 = C_1 @ v_0`` and ``v_0 = R_10 @ v_1`` with ``R_10 = C_1.T``.
        ``r_01_m`` is the position of sensor 1 relative to sensor 0 expressed in
        sensor 0's body frame.
    """

    C_1: FloatArray  # shape (3, 3), SO(3): frame 0 -> frame 1
    R_10: FloatArray  # shape (3, 3), SO(3): frame 1 -> frame 0
    q_1: FloatArray  # shape (4,), scalar-first quaternion for C_1
    r_01_m: FloatArray  # shape (3,), estimated lever arm in body frame 0
    gyro_residual_rmse_rad_s: float
    accel_residual_rmse_m_s2: float
    lever_arm_condition_number: float
    lever_arm_identifiable: bool
    num_samples: int
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class IdentifiabilityScore:
    """Linear-algebraic observability diagnostics for Euler inertia regression."""

    design_rank: int
    max_rank: int
    condition_number: float
    singular_values: FloatArray
    spin_degeneracy_ratio: float
    is_identifiable: bool
    is_pure_spin: bool
    eigenvalue_spread_ratio: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoxDimensions:
    """Equivalent solid rectangular box edge lengths derived from principal moments."""

    a: float
    b: float
    c: float
    principal_moments: FloatArray  # sorted ascending (I1, I2, I3)
    principal_axes: FloatArray  # columns are unit eigenvectors, det = +1
    is_feasible: bool
    is_degenerate: bool
    violated_inequalities: tuple[str, ...]
    projected_moments: FloatArray
    projection_residual: float
    scale_mode: ScaleMode
    scale_factor: float
    mass_kg: float | None
    scale_caveat: str


@dataclass(frozen=True)
class StaticInertiaEstimate:
    """Static symmetric inertia tensor estimate anchored to body frame 0."""

    inertia: FloatArray  # shape (3, 3), symmetric
    theta: FloatArray  # shape (6,), [Ixx, Iyy, Izz, Ixy, Ixz, Iyz]
    principal_moments: FloatArray  # ascending (I1, I2, I3)
    principal_axes: FloatArray  # shape (3, 3), proper orthogonal
    residual_rmse: float
    residual_max: float
    relative_residual: float
    scale_mode: ScaleMode
    mass_kg: float | None
    scale_factor: float
    relative_pose: RelativePoseEstimate | None
    identifiability: IdentifiabilityScore
    box: BoxDimensions
    backend: str = "modeling.native_weak_form"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class WindowInertiaEstimate:
    """Single sliding-window inertia tensor estimate."""

    window_index: int
    t_center_s: float
    t_start_s: float
    t_end_s: float
    start_idx: int
    end_idx: int
    inertia: FloatArray  # shape (3, 3), symmetric, trace-normalized
    theta: FloatArray  # shape (6,)
    principal_moments: FloatArray  # ascending
    principal_axes: FloatArray  # sign-aligned columns, det=+1
    residual_rmse: float
    identifiability: IdentifiabilityScore
    valid: bool
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class InertiaDecomposition:
    """Explicit separation between principal-axis rotation and dimension morphing."""

    t_s: FloatArray
    principal_moments: FloatArray  # shape (N, 3), ascending
    principal_axes: FloatArray  # shape (N, 3, 3), sign-continuous SO(3)
    box_dims: FloatArray  # shape (N, 3), (a, b, c)
    axis_rotation_angles_rad: FloatArray  # shape (N,), step angle from k-1 to k
    cumulative_axis_rotation_rad: FloatArray  # shape (N,)
    dimension_variation_norm: float
    axis_rotation_total_rad: float
    degeneracy_mask: NDArray[np.bool_]  # True where principal moments are nearly equal


@dataclass(frozen=True)
class MorphScore:
    """Diagnostic score distinguishing genuine I(t) morphing from noise/bias/axis spin."""

    morph_score: float  # [0, 1], higher indicates stronger genuine morphing
    is_morphing_likely: bool
    residual_improvement_ratio: float
    dimension_change_fraction: float
    axis_rotation_fraction: float
    noise_floor_ratio: float
    identifiability_penalty: float
    verdict: Literal["rigid_consistent", "ambiguous", "morphing_supported"]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TimeVaryingInertiaEstimate:
    """Regularized time-varying inertia trajectory I(t) over a flight segment."""

    t_s: FloatArray  # shape (N,)
    tensors: FloatArray  # shape (N, 3, 3), symmetric
    thetas: FloatArray  # shape (N, 6)
    omega_body: FloatArray  # shape (N, 3), rad/s
    residuals: FloatArray  # shape (N,), momentum-balance residual norm
    residual_mse: float
    residual_rmse: float
    const_residual_mse: float
    const_residual_rmse: float
    regularization_smooth: float
    regularization_tv: float
    regularization_prior: float
    psd_clamped_frames: int
    decomposition: InertiaDecomposition
    morph_score: MorphScore
    identifiability: IdentifiabilityScore
    box_dims: FloatArray  # shape (N, 3), feasible (a, b, c)
    feasibility_mask: NDArray[np.bool_]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiagnosticReport:
    """Combined quality, identifiability, and morphing diagnostic summary."""

    identifiability: IdentifiabilityScore
    morph_score: MorphScore
    artifacts: ArtifactFlags | None
    const_vs_tv_rmse_ratio: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoxTrajectory:
    """Smoothly interpolated equivalent-box trajectory and reconstructed tensors."""

    t_s: FloatArray  # shape (M,)
    dims: FloatArray  # shape (M, 3), (a, b, c)
    principal_axes: FloatArray  # shape (M, 3, 3)
    tensors: FloatArray  # shape (M, 3, 3), symmetric reconstructed I(t)
    feasible_mask: NDArray[np.bool_]
    scale_mode: ScaleMode
    mass_kg: float | None
    scale_caveat: str


@dataclass(frozen=True)
class SensorModelConfig:
    """Synthetic IMU corruption parameters for simulation and residual scoring."""

    accel_bias_m_s2: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    gyro_bias_rad_s: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    accel_noise_std: float = 0.0
    gyro_noise_std: float = 0.0
    accel_clip_m_s2: float | None = None
    gyro_clip_rad_s: float | None = None
    seed: int = 0


@dataclass(frozen=True)
class SimulationTrajectory:
    """Full rigid or morphing flight trajectory with predicted two-sensor IMU streams."""

    t_s: FloatArray  # shape (N,)
    quaternions: FloatArray  # shape (N, 4), body -> world, scalar-first
    omega_body: FloatArray  # shape (N, 3), rad/s
    alpha_body: FloatArray  # shape (N, 3), rad/s^2
    position_world: FloatArray  # shape (N, 3), m
    velocity_world: FloatArray  # shape (N, 3), m/s
    inertia_body: FloatArray  # shape (N, 3, 3), symmetric
    inertia_dot_body: FloatArray  # shape (N, 3, 3), symmetric dI/dt
    angular_momentum_world: FloatArray  # shape (N, 3)
    accel_0: FloatArray  # shape (N, 3), ideal specific force at sensor 0
    gyro_0: FloatArray  # shape (N, 3), ideal gyro at sensor 0
    accel_1: FloatArray  # shape (N, 3), ideal specific force at sensor 1
    gyro_1: FloatArray  # shape (N, 3), ideal gyro at sensor 1
    C_1: FloatArray  # shape (3, 3)
    r_01_m: FloatArray  # shape (3,)
    mode: Literal["rigid", "morphing", "hybrid"]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FlightScene:
    """Unified 3D playback scene combining mesh frames, sensors, and synchronized signals."""

    t_s: FloatArray  # shape (N,)
    vertices: FloatArray  # shape (N, 8, 3), world-frame box vertices
    faces: NDArray[np.int64]  # shape (12, 3), triangle indices
    edges: NDArray[np.int64]  # shape (12, 2), wireframe edge indices
    principal_axes_world: FloatArray  # shape (N, 3, 3)
    sensor_0_pos_world: FloatArray  # shape (N, 3)
    sensor_1_pos_world: FloatArray  # shape (N, 3)
    box_dims: FloatArray  # shape (N, 3), (a, b, c)
    omega_body: FloatArray  # shape (N, 3)
    accel_0: FloatArray  # shape (N, 3)
    const_residuals: FloatArray  # shape (N,)
    tv_residuals: FloatArray  # shape (N,)
    is_feasible: NDArray[np.bool_]
    axis_rotation_angles_rad: FloatArray  # shape (N,)
    scale_mode: ScaleMode
    scale_caveat: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ComparisonReport:
    """Structured const_I vs var_I(t) benchmark and equivalent-box summary."""

    const_mse: float
    const_rmse: float
    var_mse: float
    var_rmse: float
    mse_reduction_pct: float
    rmse_reduction_pct: float
    box_min: tuple[float, float, float]
    box_mean: tuple[float, float, float]
    box_max: tuple[float, float, float]
    scale_mode: ScaleMode
    scale_caveat: str
    mass_kg: float | None
    anchor_sensor_id: int
    secondary_sensor_id: int
    relative_pose_residual_gyro: float
    relative_pose_residual_accel: float
    morph_score: MorphScore
    identifiability: IdentifiabilityScore
    axis_rotation_total_rad: float
    dimension_variation_norm: float
    degenerate_frame_count: int
    infeasible_box_frame_count: int
    flight_duration_s: float
    sample_count: int
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThrowSegment:
    """Single throw cycle extracted from a multi-throw synchronized stream."""

    throw_id: str
    throw_index: int
    t_start: float
    t_launch: float
    t_impact: float
    t_end: float
    start_idx: int
    launch_idx: int
    impact_idx: int
    end_idx: int
    flight_slice: slice
    clipped: bool
    has_time_gap: bool
    spike_count: int
    status: ThrowStatus = "ok"
    quality_flags: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThrowWindowBundle:
    """Non-mutating window slices for one throw's pre-launch, flight, and settle phases."""

    segment: ThrowSegment
    pre_launch: UniformGridFrame | None
    flight: UniformGridFrame
    post_impact: UniformGridFrame | None


@dataclass(frozen=True)
class LaunchConditions:
    """Estimated launch initial state and translation observability diagnostics."""

    v0: FloatArray  # shape (3,), m/s in world frame
    r0: FloatArray  # shape (3,), m in world frame
    omega0: FloatArray  # shape (3,), rad/s in body frame
    q0: FloatArray  # shape (4,), scalar-first unit quaternion
    t_launch_s: float
    t_impact_s: float
    flight_duration_s: float
    speed0_m_s: float
    anchor_mode: LaunchAnchorMode
    translation_observable: bool
    uncertainty_v0_m_s: FloatArray  # shape (3,), 1-sigma estimate or heuristic bound
    drag_coeff: float = 0.0
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImpactEvent:
    """Detected landing/impact event and impulse characterization for a single throw."""

    detected: bool
    t_impact_s: float
    sample_idx: int
    r_impact: FloatArray  # shape (3,), m in world frame
    v_impact: FloatArray  # shape (3,), m/s in world frame
    impact_dv_m_s: float
    peak_accel_m_s2: float
    clipped: bool
    duration_s: float
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrajectoryState:
    """Single-sample full 6-DoF rigid/morphing throw state."""

    t_s: float
    r_world: FloatArray  # shape (3,)
    v_world: FloatArray  # shape (3,)
    q_wb: FloatArray  # shape (4,)
    R_wb: FloatArray  # shape (3, 3)
    omega_body: FloatArray  # shape (3,)


@dataclass(frozen=True)
class ThrowReconstruction:
    """Complete translational + rotational + inertia reconstruction for one throw."""

    segment: ThrowSegment
    launch: LaunchConditions
    t_s: FloatArray  # shape (N,)
    r_world: FloatArray  # shape (N, 3)
    v_world: FloatArray  # shape (N, 3)
    q_wb: FloatArray  # shape (N, 4)
    R_wb: FloatArray  # shape (N, 3, 3)
    omega_body: FloatArray  # shape (N, 3)
    states: list[TrajectoryState]
    impact: ImpactEvent
    static_inertia: StaticInertiaEstimate | None
    tv_inertia: TimeVaryingInertiaEstimate | None
    const_sim: SimulationTrajectory | None
    var_sim: SimulationTrajectory | None
    residuals: dict[str, float]
    status: ThrowStatus = "ok"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiThrowCampaign:
    """Aggregated multi-throw reconstructions and cross-throw statistical spreads."""

    throws: list[ThrowReconstruction]
    throw_count: int
    ok_count: int
    degraded_count: int
    v0_mean_m_s: FloatArray  # shape (3,)
    v0_std_m_s: FloatArray  # shape (3,)
    speed0_min_m_s: float
    speed0_mean_m_s: float
    speed0_max_m_s: float
    t_impact_mean_s: float
    t_impact_std_s: float
    const_rmse_mean: float
    var_rmse_mean: float
    rmse_reduction_mean_pct: float
    origin_mode: Literal["world", "common_origin"] = "world"
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CampaignScene:
    """Multi-arc 3D scene overlaying all throws, impact markers, and per-throw playback scenes."""

    throw_ids: tuple[str, ...]
    throw_scenes: list[FlightScene]
    arcs_world: list[FloatArray]  # each shape (N_k, 3)
    r0_markers: FloatArray  # shape (K, 3)
    v0_vectors: FloatArray  # shape (K, 3)
    impact_markers: FloatArray  # shape (K, 3)
    statuses: tuple[ThrowStatus, ...]
    origin_mode: Literal["world", "common_origin"]
    metadata: dict[str, Any] = field(default_factory=dict)

