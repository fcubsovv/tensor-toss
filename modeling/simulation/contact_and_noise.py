"""Sensor bias, noise, clipping corruption model and raw-grid residual scoring."""

from __future__ import annotations

import numpy as np

from ..schemas import (
    SensorModelConfig,
    SimulationTrajectory,
    UniformGridFrame,
)


def _corrupt_stream(
    sig: np.ndarray,
    bias: np.ndarray,
    noise_std: float,
    clip_limit: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    out = sig + bias[None, :]
    if noise_std > 0.0:
        out = out + rng.normal(loc=0.0, scale=noise_std, size=out.shape)
    if clip_limit is not None and clip_limit > 0.0:
        out = np.clip(out, -clip_limit, clip_limit)
    return out.astype(np.float64)


def apply_sensor_model(
    trajectory: SimulationTrajectory,
    config: SensorModelConfig | None = None,
    *,
    anchor_sensor_id: int = 0,
    secondary_sensor_id: int = 1,
    t0_us: int = 0,
) -> UniformGridFrame:
    """Apply bias, Gaussian noise, and saturation clipping to simulated dual-IMU outputs."""
    cfg = SensorModelConfig() if config is None else config
    rng = np.random.default_rng(cfg.seed)

    a0 = _corrupt_stream(
        trajectory.accel_0,
        np.asarray(cfg.accel_bias_m_s2, dtype=np.float64),
        cfg.accel_noise_std,
        cfg.accel_clip_m_s2,
        rng,
    )
    g0 = _corrupt_stream(
        trajectory.gyro_0,
        np.asarray(cfg.gyro_bias_rad_s, dtype=np.float64),
        cfg.gyro_noise_std,
        cfg.gyro_clip_rad_s,
        rng,
    )
    a1 = _corrupt_stream(
        trajectory.accel_1,
        np.asarray(cfg.accel_bias_m_s2, dtype=np.float64),
        cfg.accel_noise_std,
        cfg.accel_clip_m_s2,
        rng,
    )
    g1 = _corrupt_stream(
        trajectory.gyro_1,
        np.asarray(cfg.gyro_bias_rad_s, dtype=np.float64),
        cfg.gyro_noise_std,
        cfg.gyro_clip_rad_s,
        rng,
    )
    dt = float(np.median(np.diff(trajectory.t_s))) if trajectory.t_s.size > 1 else 0.005

    return UniformGridFrame(
        t_s=trajectory.t_s.copy(),
        dt_s=dt,
        accel_0=a0,
        gyro_0=g0,
        accel_1=a1,
        gyro_1=g1,
        anchor_sensor_id=anchor_sensor_id,
        secondary_sensor_id=secondary_sensor_id,
        t0_us=t0_us,
        overlap_start_s=float(trajectory.t_s[0]),
        overlap_end_s=float(trajectory.t_s[-1]),
        metadata={
            "source": "simulation",
            "mode": trajectory.mode,
            "accel_noise_std": cfg.accel_noise_std,
            "gyro_noise_std": cfg.gyro_noise_std,
        },
    )


def score_against_raw_grid(
    predicted: UniformGridFrame,
    observed: UniformGridFrame,
) -> dict[str, float]:
    """Compute per-sensor RMSE and bias residuals between predicted and observed IMU streams."""
    t_common = observed.t_s

    def _resample(src_t: np.ndarray, src_y: np.ndarray) -> np.ndarray:
        out = np.empty((t_common.size, 3), dtype=np.float64)
        for col in range(3):
            out[:, col] = np.interp(t_common, src_t, src_y[:, col])
        return out

    da0 = _resample(predicted.t_s, predicted.accel_0) - observed.accel_0
    dg0 = _resample(predicted.t_s, predicted.gyro_0) - observed.gyro_0
    da1 = _resample(predicted.t_s, predicted.accel_1) - observed.accel_1
    dg1 = _resample(predicted.t_s, predicted.gyro_1) - observed.gyro_1

    def _rmse(arr: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.sum(arr ** 2, axis=1))))

    return {
        "accel_0_rmse_m_s2": _rmse(da0),
        "gyro_0_rmse_rad_s": _rmse(dg0),
        "accel_1_rmse_m_s2": _rmse(da1),
        "gyro_1_rmse_rad_s": _rmse(dg1),
        "gyro_0_bias_norm_rad_s": float(np.linalg.norm(np.mean(dg0, axis=0))),
        "gyro_1_bias_norm_rad_s": float(np.linalg.norm(np.mean(dg1, axis=0))),
    }
