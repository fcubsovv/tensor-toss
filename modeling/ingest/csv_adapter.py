"""Long-format CSV adapter for arbitrary two-sensor IMU subsets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from ..schemas import (
    DegenerateDataError,
    ModelingError,
    RawSensorFrame,
    UniformGridFrame,
)

EXPECTED_COLUMNS: tuple[str, ...] = (
    "t_us",
    "sensor",
    "ax_m_s2",
    "ay_m_s2",
    "az_m_s2",
    "gx_rad_s",
    "gy_rad_s",
    "gz_rad_s",
)


def load_two_sensor_csv(
    path: str | Path,
    *,
    sensor_ids: Sequence[int] | None = None,
    anchor_sensor_id: int | None = None,
) -> RawSensorFrame:
    """Load a long-format IMU CSV containing an arbitrary 2-sensor subset.

    Never hardcodes ``sensor == 2``. If the CSV has more than two sensors, pass
    ``sensor_ids`` to select an explicit pair; otherwise exactly two distinct
    active sensors must be present.

    Args:
        path: Path to CSV file with schema ``t_us,sensor,ax_m_s2,ay_m_s2,az_m_s2,gx_rad_s,gy_rad_s,gz_rad_s``.
        sensor_ids: Optional explicit pair of sensor IDs to keep.
        anchor_sensor_id: Optional body-frame anchor sensor ID. Defaults to ``0``
            if present in the active pair, otherwise the smaller sensor ID.

    Returns:
        Sorted ``RawSensorFrame`` with SI arrays.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows_t: list[int] = []
    rows_s: list[int] = []
    rows_a: list[tuple[float, float, float]] = []
    rows_g: list[tuple[float, float, float]] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ModelingError(f"CSV file {csv_path} is empty or missing a header row.")
        normalized_fields = [name.strip() for name in reader.fieldnames]
        missing = [col for col in EXPECTED_COLUMNS if col not in normalized_fields]
        if missing:
            raise ModelingError(
                f"CSV schema mismatch in {csv_path}: missing columns {missing}. "
                f"Expected {list(EXPECTED_COLUMNS)}."
            )

        for line_no, raw_row in enumerate(reader, start=2):
            row = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items()}
            if not any(row.values()):
                continue
            try:
                t_us = int(float(row["t_us"]))
                sensor = int(float(row["sensor"]))
                ax = float(row["ax_m_s2"])
                ay = float(row["ay_m_s2"])
                az = float(row["az_m_s2"])
                gx = float(row["gx_rad_s"])
                gy = float(row["gy_rad_s"])
                gz = float(row["gz_rad_s"])
            except ValueError as exc:
                raise ModelingError(
                    f"Malformed numeric value at {csv_path}:{line_no}: {exc}"
                ) from exc

            if not np.all(np.isfinite([ax, ay, az, gx, gy, gz])):
                continue
            rows_t.append(t_us)
            rows_s.append(sensor)
            rows_a.append((ax, ay, az))
            rows_g.append((gx, gy, gz))

    if not rows_t:
        raise DegenerateDataError(f"No valid finite IMU rows found in {csv_path}.")

    t_us_arr = np.asarray(rows_t, dtype=np.int64)
    sensor_arr = np.asarray(rows_s, dtype=np.int64)
    accel_arr = np.asarray(rows_a, dtype=np.float64)
    gyro_arr = np.asarray(rows_g, dtype=np.float64)

    unique_sensors = sorted(int(s) for s in np.unique(sensor_arr))
    if sensor_ids is not None:
        selected = tuple(sorted(set(int(s) for s in sensor_ids)))
        if len(selected) != 2:
            raise ModelingError(f"sensor_ids must contain exactly 2 distinct IDs, got {sensor_ids}.")
        missing_sensors = [s for s in selected if s not in unique_sensors]
        if missing_sensors:
            raise ModelingError(
                f"Requested sensor IDs {missing_sensors} not found in CSV. "
                f"Available sensors: {unique_sensors}."
            )
        keep = np.isin(sensor_arr, selected)
        t_us_arr = t_us_arr[keep]
        sensor_arr = sensor_arr[keep]
        accel_arr = accel_arr[keep]
        gyro_arr = gyro_arr[keep]
        active_pair = selected
    else:
        if len(unique_sensors) != 2:
            raise ModelingError(
                f"Expected exactly 2 active sensors in {csv_path}, found {unique_sensors}. "
                "Specify sensor_ids explicitly to select a 2-sensor subset."
            )
        active_pair = (unique_sensors[0], unique_sensors[1])

    if anchor_sensor_id is not None:
        if anchor_sensor_id not in active_pair:
            raise ModelingError(
                f"anchor_sensor_id={anchor_sensor_id} is not in active sensor pair {active_pair}."
            )
        anchor = int(anchor_sensor_id)
    else:
        anchor = 0 if 0 in active_pair else active_pair[0]
    secondary = active_pair[1] if active_pair[0] == anchor else active_pair[0]

    # Sort stably by (t_us, sensor)
    order = np.lexsort((sensor_arr, t_us_arr))
    t_us_arr = t_us_arr[order]
    sensor_arr = sensor_arr[order]
    accel_arr = accel_arr[order]
    gyro_arr = gyro_arr[order]

    t0_us = int(t_us_arr[0])
    t_s_arr = (t_us_arr - t0_us).astype(np.float64) * 1e-6

    return RawSensorFrame(
        t_us=t_us_arr,
        t_s=t_s_arr,
        sensor=sensor_arr,
        accel=accel_arr,
        gyro=gyro_arr,
        sensor_ids=active_pair,
        anchor_sensor_id=anchor,
        secondary_sensor_id=secondary,
        source_path=str(csv_path),
        metadata={
            "available_sensors_in_file": unique_sensors,
            "total_rows": int(t_us_arr.shape[0]),
            "t0_us": t0_us,
        },
    )


def _deduplicate_stream(
    t_s: np.ndarray,
    accel: np.ndarray,
    gyro: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Sort and average duplicate timestamps within a single sensor stream."""
    if t_s.size == 0:
        return t_s, accel, gyro, 0
    order = np.argsort(t_s, kind="mergesort")
    t_sorted = t_s[order]
    a_sorted = accel[order]
    g_sorted = gyro[order]

    unique_t, inverse, counts = np.unique(t_sorted, return_inverse=True, return_counts=True)
    duplicates = int(t_sorted.size - unique_t.size)
    if duplicates == 0:
        return t_sorted, a_sorted, g_sorted, 0

    a_out = np.zeros((unique_t.size, 3), dtype=np.float64)
    g_out = np.zeros((unique_t.size, 3), dtype=np.float64)
    np.add.at(a_out, inverse, a_sorted)
    np.add.at(g_out, inverse, g_sorted)
    denom = counts[:, None].astype(np.float64)
    a_out /= denom
    g_out /= denom
    return unique_t, a_out, g_out, duplicates


def _interp_matrix(t_src: np.ndarray, y_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Linearly interpolate an ``(M, 3)`` signal onto ``t_dst``."""
    out = np.empty((t_dst.size, y_src.shape[1]), dtype=np.float64)
    for col in range(y_src.shape[1]):
        out[:, col] = np.interp(t_dst, t_src, y_src[:, col])
    return out


def _interpolated_fraction(t_src: np.ndarray, t_dst: np.ndarray, tol_s: float) -> float:
    """Fraction of grid points that do not align closely with a native sample."""
    if t_src.size == 0 or t_dst.size == 0:
        return 1.0
    idx = np.searchsorted(t_src, t_dst)
    idx_left = np.clip(idx - 1, 0, t_src.size - 1)
    idx_right = np.clip(idx, 0, t_src.size - 1)
    dist = np.minimum(np.abs(t_dst - t_src[idx_left]), np.abs(t_dst - t_src[idx_right]))
    return float(np.mean(dist > tol_s))


def _is_fifo_burst_timestamps(
    t_s: np.ndarray,
    gyro: np.ndarray,
) -> tuple[bool, str]:
    """Detect FIFO/polling burst timestamps where ``t_us`` clusters while samples are uniform.

    True dropped packets make ``||delta_gyro||`` scale linearly with ``dt``.
    FIFO/polling burst timestamps instead show huge ``dt`` jumps (e.g. >100x burst spacing)
    while ``||delta_gyro||`` between adjacent moving samples barely changes (<=4x).
    """
    if t_s.size < 40:
        return False, ""
    dts = np.diff(t_s)
    pos = dts[dts > 0.0]
    if pos.size < 20:
        return False, ""
    med_dt = float(np.median(pos))
    avg_dt = float(t_s[-1] - t_s[0]) / max(float(t_s.size - 1), 1.0)
    if med_dt <= 0.0 or avg_dt / med_dt < 2.5:
        return False, ""

    g_norm = np.linalg.norm(gyro[1:], axis=1)
    dg_norm = np.linalg.norm(np.diff(gyro, axis=0), axis=1)
    moving = (g_norm > 1.5) & (dts > 0.0)
    small_mask = moving & (dts <= 2.5 * med_dt)
    big_mask = moving & (dts >= 5.0 * med_dt)
    if int(np.sum(small_mask)) >= 15 and int(np.sum(big_mask)) >= 5:
        med_s_dt = float(np.median(dts[small_mask]))
        med_b_dt = float(np.median(dts[big_mask]))
        med_s_dw = float(np.median(dg_norm[small_mask]))
        med_b_dw = float(np.median(dg_norm[big_mask]))
        dt_ratio = med_b_dt / max(med_s_dt, 1e-12)
        dw_ratio = med_b_dw / max(med_s_dw, 1e-9)
        if dt_ratio >= 8.0 and dw_ratio <= 4.0:
            return (
                True,
                f"FIFO/burst timestamps detected (dt_gap/dt_burst={dt_ratio:.1f}x "
                f"vs dw_gap/dw_burst={dw_ratio:.2f}x; median dt={med_dt*1e6:.0f}us "
                f"vs true avg dt={avg_dt*1e3:.3f}ms / {1.0/avg_dt:.1f}Hz).",
            )
    return False, ""


def build_uniform_grid(
    raw: RawSensorFrame,
    *,
    dt_s: float | None = None,
    min_samples: int = 8,
    max_gap_factor: float = 10.0,
    timestamp_mode: Literal["auto", "native", "uniform_index"] = "auto",
) -> UniformGridFrame:
    """Sort, deduplicate, intersect time ranges, and interpolate both sensors onto one grid.

    Args:
        raw: ``RawSensorFrame`` containing two active sensors.
        dt_s: Optional grid spacing in seconds. Defaults to the median of combined
            positive intra-sensor intervals (or effective average rate when burst-logged).
        min_samples: Minimum number of synchronized samples required.
        max_gap_factor: Recorded in metadata as a warning threshold for large gaps.
        timestamp_mode: ``"auto"`` detects FIFO/polling burst timestamps (where ``dt`` jumps
            dramatically while gyro increments remain uniform) and redistributes sample
            timestamps uniformly between ``t[0]`` and ``t[-1]``. Pass ``"native"`` to force
            raw CSV timestamps or ``"uniform_index"`` to always assume uniform sampling.

    Returns:
        ``UniformGridFrame`` synchronized on the overlapping interval.
    """
    m0 = raw.sensor == raw.anchor_sensor_id
    m1 = raw.sensor == raw.secondary_sensor_id

    if not np.any(m0) or not np.any(m1):
        raise DegenerateDataError(
            f"Both sensors ({raw.anchor_sensor_id}, {raw.secondary_sensor_id}) must have samples."
        )

    t0, a0, g0, dup0 = _deduplicate_stream(raw.t_s[m0], raw.accel[m0], raw.gyro[m0])
    t1, a1, g1, dup1 = _deduplicate_stream(raw.t_s[m1], raw.accel[m1], raw.gyro[m1])

    if t0.size < 2 or t1.size < 2:
        raise DegenerateDataError("Each sensor must contain at least 2 unique timestamps.")

    notes: list[str] = []
    max_gap_0 = float(np.max(np.diff(t0))) if t0.size > 1 else 0.0
    max_gap_1 = float(np.max(np.diff(t1))) if t1.size > 1 else 0.0

    use_uniform_index = False
    if timestamp_mode == "uniform_index":
        use_uniform_index = True
        notes.append("timestamp_mode='uniform_index': reassigned sensor timestamps uniformly over span.")
    elif timestamp_mode == "auto":
        burst0, msg0 = _is_fifo_burst_timestamps(t0, g0)
        burst1, msg1 = _is_fifo_burst_timestamps(t1, g1)
        if burst0 or burst1:
            use_uniform_index = True
            detail = msg0 or msg1
            notes.append(
                f"{detail} Reassigned timestamps uniformly over each sensor's native span."
            )

    if use_uniform_index:
        t0 = np.linspace(float(t0[0]), float(t0[-1]), t0.size, dtype=np.float64)
        t1 = np.linspace(float(t1[0]), float(t1[-1]), t1.size, dtype=np.float64)
        timestamp_mode_used = "uniform_index"
    else:
        timestamp_mode_used = "native"

    overlap_start = float(max(t0[0], t1[0]))
    overlap_end = float(min(t0[-1], t1[-1]))
    if overlap_end <= overlap_start:
        raise DegenerateDataError(
            f"No temporal overlap between sensor {raw.anchor_sensor_id} "
            f"[{t0[0]:.6f}, {t0[-1]:.6f}] and sensor {raw.secondary_sensor_id} "
            f"[{t1[0]:.6f}, {t1[-1]:.6f}]."
        )

    if dt_s is None:
        d0 = np.diff(t0)
        d1 = np.diff(t1)
        pos_diffs = np.concatenate([d0[d0 > 0], d1[d1 > 0]])
        if pos_diffs.size == 0:
            raise DegenerateDataError("Unable to infer positive sampling interval dt_s.")
        med_step = float(np.median(pos_diffs))
        avg_dt_0 = float(t0[-1] - t0[0]) / max(float(t0.size - 1), 1.0)
        avg_dt_1 = float(t1[-1] - t1[0]) / max(float(t1.size - 1), 1.0)
        avg_step = 0.5 * (avg_dt_0 + avg_dt_1)
        if not use_uniform_index and avg_step > 2.5 * med_step:
            notes.append(
                f"Large gap ratio detected (median dt={med_step:.6f}s vs avg dt={avg_step:.6f}s); "
                "using average effective sample interval to avoid excessive upsampling."
            )
            step = avg_step
        else:
            step = med_step
    else:
        step = float(dt_s)
        if not np.isfinite(step) or step <= 0.0:
            raise ModelingError(f"dt_s must be finite and positive, got {dt_s}.")

    n_steps = int(np.floor((overlap_end - overlap_start) / step)) + 1
    if n_steps < min_samples:
        raise DegenerateDataError(
            f"Overlapping window has only {n_steps} samples at dt={step:.6f}s "
            f"(minimum required: {min_samples})."
        )

    t_grid = overlap_start + np.arange(n_steps, dtype=np.float64) * step
    # Guard floating-point overshoot beyond overlap_end
    t_grid = t_grid[t_grid <= overlap_end + 1e-12]
    if t_grid.size < min_samples:
        raise DegenerateDataError(
            f"Uniform grid has only {t_grid.size} samples (minimum required: {min_samples})."
        )

    a0_g = _interp_matrix(t0, a0, t_grid)
    g0_g = _interp_matrix(t0, g0, t_grid)
    a1_g = _interp_matrix(t1, a1, t_grid)
    g1_g = _interp_matrix(t1, g1, t_grid)

    if not use_uniform_index and max(max_gap_0, max_gap_1) > max_gap_factor * step:
        notes.append(
            f"Large native timestamp gap detected (sensor {raw.anchor_sensor_id}: "
            f"{max_gap_0:.4f}s, sensor {raw.secondary_sensor_id}: {max_gap_1:.4f}s vs dt={step:.4f}s)."
        )

    tol_s = 0.05 * step
    t0_us = int(raw.metadata.get("t0_us", raw.t_us[0]))

    return UniformGridFrame(
        t_s=t_grid - overlap_start,
        dt_s=step,
        accel_0=a0_g,
        gyro_0=g0_g,
        accel_1=a1_g,
        gyro_1=g1_g,
        anchor_sensor_id=raw.anchor_sensor_id,
        secondary_sensor_id=raw.secondary_sensor_id,
        t0_us=t0_us + int(round(overlap_start * 1e6)),
        overlap_start_s=overlap_start,
        overlap_end_s=overlap_end,
        dropped_duplicates=dup0 + dup1,
        interpolated_fraction_0=_interpolated_fraction(t0, t_grid, tol_s),
        interpolated_fraction_1=_interpolated_fraction(t1, t_grid, tol_s),
        metadata={
            "max_native_gap_s_0": max_gap_0,
            "max_native_gap_s_1": max_gap_1,
            "raw_samples_0": int(t0.size),
            "raw_samples_1": int(t1.size),
            "timestamp_mode_used": timestamp_mode_used,
            "notes": tuple(notes),
        },
    )
