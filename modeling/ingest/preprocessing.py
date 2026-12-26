"""Flight-regime segmentation and IMU artifact flagging."""

from __future__ import annotations

import numpy as np

from ..schemas import ArtifactFlags, FlightSegment, RegimeName, UniformGridFrame

GRAVITY_M_S2 = 9.80665


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Centered edge-padded moving average."""
    if window <= 1 or x.size <= 2:
        return x.copy()
    w = min(int(window), x.size)
    if w % 2 == 0:
        w = max(1, w - 1)
    pad = w // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def detect_flight_regime(
    grid: UniformGridFrame,
    *,
    flight_accel_threshold_m_s2: float = 3.2,
    impulse_accel_threshold_m_s2: float = 14.5,
    rest_gyro_threshold_rad_s: float = 0.6,
    smooth_window_s: float = 0.03,
    min_segment_samples: int = 3,
) -> list[FlightSegment]:
    """Classify each sample into ``rest``, ``launch``, ``flight``, ``impact``, or ``settle``.

    Heuristic physics logic on anchor sensor specific force ``||a_0||`` and ``||omega_0||``:
    - Free-fall flight exhibits low specific force (``||a_0|| < flight_accel_threshold``).
    - High acceleration before flight is tagged ``launch``; high acceleration after flight
      is tagged ``impact`` (followed by ``settle`` before returning to ``rest``).
    """
    n = grid.t_s.size
    if n == 0:
        return []

    a_norm = np.linalg.norm(grid.accel_0, axis=1)
    g_norm = np.linalg.norm(grid.gyro_0, axis=1)
    win = max(1, int(round(smooth_window_s / max(grid.dt_s, 1e-6))))
    a_s = _moving_average(a_norm, win)
    g_s = _moving_average(g_norm, win)

    is_flight = a_s < flight_accel_threshold_m_s2
    is_impulse = a_s > impulse_accel_threshold_m_s2
    is_rest = (np.abs(a_s - GRAVITY_M_S2) < 2.0) & (g_s < rest_gyro_threshold_rad_s)

    labels: list[RegimeName] = ["settle"] * n

    if np.any(is_flight):
        first_flight = int(np.argmax(is_flight))
        last_flight = int(n - 1 - np.argmax(is_flight[::-1]))
    else:
        first_flight = n
        last_flight = -1

    for i in range(n):
        if is_flight[i]:
            labels[i] = "flight"
        elif is_impulse[i]:
            labels[i] = "launch" if i < first_flight else "impact"
        elif is_rest[i]:
            labels[i] = "rest"
        elif i < first_flight:
            labels[i] = "launch" if g_s[i] > rest_gyro_threshold_rad_s else "rest"
        elif last_flight >= 0 and i > last_flight:
            labels[i] = "impact" if (a_s[i] > GRAVITY_M_S2 + 3.0 and i - last_flight < max(5, win * 4)) else "settle"
        else:
            labels[i] = "flight"

    # Merge contiguous runs and absorb tiny chatter spikes into neighbors.
    runs: list[list[object]] = []
    for i, lbl in enumerate(labels):
        if not runs or runs[-1][0] != lbl:
            runs.append([lbl, i, i + 1])
        else:
            runs[-1][2] = i + 1

    if len(runs) > 1:
        cleaned: list[list[object]] = []
        for run in runs:
            length = int(run[2]) - int(run[1])
            if length < min_segment_samples and cleaned:
                cleaned[-1][2] = run[2]
            else:
                cleaned.append(run)
        if len(cleaned) > 1 and (int(cleaned[0][2]) - int(cleaned[0][1])) < min_segment_samples:
            cleaned[1][1] = cleaned[0][1]
            cleaned.pop(0)
        runs = cleaned

    segments: list[FlightSegment] = []
    for lbl, s_idx_obj, e_idx_obj in runs:
        s_idx = int(s_idx_obj)
        e_idx = int(e_idx_obj)
        regime: RegimeName = lbl  # type: ignore[assignment]
        t_start = float(grid.t_s[s_idx])
        t_end = float(grid.t_s[e_idx - 1])
        duration = max(0.0, t_end - t_start)
        seg_a = float(np.mean(a_norm[s_idx:e_idx]))
        seg_g = float(np.mean(g_norm[s_idx:e_idx]))
        if regime == "flight":
            conf = float(np.clip(1.0 - seg_a / max(flight_accel_threshold_m_s2 * 1.5, 1e-6), 0.1, 1.0))
        elif regime == "rest":
            conf = float(np.clip(1.0 - abs(seg_a - GRAVITY_M_S2) / 4.0, 0.1, 1.0))
        else:
            conf = 0.8
        segments.append(
            FlightSegment(
                regime=regime,
                start_idx=s_idx,
                end_idx=e_idx,
                start_s=t_start,
                end_s=t_end,
                duration_s=duration,
                mean_accel_norm=seg_a,
                mean_gyro_norm=seg_g,
                confidence=conf,
            )
        )
    return segments


def get_primary_flight_segment(
    segments: list[FlightSegment],
    total_samples: int,
    *,
    min_samples: int = 8,
) -> tuple[int, int]:
    """Return ``(start_idx, end_idx)`` of the longest flight segment or full span fallback."""
    flight_segs = [s for s in segments if s.regime == "flight" and (s.end_idx - s.start_idx) >= min_samples]
    if flight_segs:
        best = max(flight_segs, key=lambda s: s.end_idx - s.start_idx)
        return best.start_idx, best.end_idx
    return 0, int(total_samples)


def flag_artifacts(
    grid: UniformGridFrame,
    *,
    accel_clip_limit_m_s2: float = 155.0,
    gyro_clip_limit_rad_s: float = 34.5,
    spike_z_threshold: float = 6.0,
    gap_factor: float = 5.0,
) -> ArtifactFlags:
    """Flag clipping, native time gaps, and robust-MAD derivative spikes.

    Default clip limits correspond approximately to +/-16g and +/-2000 deg/s.
    """
    n = grid.t_s.size
    a0_clip = np.any(np.abs(grid.accel_0) >= accel_clip_limit_m_s2, axis=1)
    a1_clip = np.any(np.abs(grid.accel_1) >= accel_clip_limit_m_s2, axis=1)
    g0_clip = np.any(np.abs(grid.gyro_0) >= gyro_clip_limit_rad_s, axis=1)
    g1_clip = np.any(np.abs(grid.gyro_1) >= gyro_clip_limit_rad_s, axis=1)

    time_gap_mask = np.zeros(n, dtype=bool)
    if n > 1:
        dt_arr = np.diff(grid.t_s)
        gap_edges = dt_arr > (gap_factor * max(grid.dt_s, 1e-9))
        time_gap_mask[1:] |= gap_edges
        time_gap_mask[:-1] |= gap_edges

    def _detect_spikes(sig: np.ndarray) -> np.ndarray:
        mask = np.zeros(sig.shape[0], dtype=bool)
        if sig.shape[0] < 4:
            return mask
        diffs = np.linalg.norm(np.diff(sig, axis=0), axis=1)
        med = float(np.median(diffs))
        mad = float(np.median(np.abs(diffs - med)))
        scale = max(1.4826 * mad, 1e-6)
        flagged = (diffs - med) > (spike_z_threshold * scale)
        mask[1:] |= flagged
        return mask

    accel_spike = _detect_spikes(grid.accel_0) | _detect_spikes(grid.accel_1)
    gyro_spike = _detect_spikes(grid.gyro_0) | _detect_spikes(grid.gyro_1)

    any_art = a0_clip | a1_clip | g0_clip | g1_clip | time_gap_mask | accel_spike | gyro_spike

    notes: list[str] = []
    max_native_gap = max(
        float(grid.metadata.get("max_native_gap_s_0", 0.0)),
        float(grid.metadata.get("max_native_gap_s_1", 0.0)),
    )
    if max_native_gap > gap_factor * grid.dt_s:
        notes.append(
            f"Native recording gap {max_native_gap:.4f}s exceeds {gap_factor:.1f}x dt ({grid.dt_s:.4f}s)."
        )
    clip_count = int(np.sum(a0_clip | a1_clip | g0_clip | g1_clip))
    if clip_count > 0:
        notes.append(f"Detected {clip_count} clipped IMU sample(s).")
    spike_count = int(np.sum(accel_spike | gyro_spike))
    if spike_count > 0:
        notes.append(f"Detected {spike_count} robust-MAD spike sample(s).")

    return ArtifactFlags(
        accel_clipping_0=a0_clip,
        accel_clipping_1=a1_clip,
        gyro_clipping_0=g0_clip,
        gyro_clipping_1=g1_clip,
        time_gap_mask=time_gap_mask,
        accel_spike_mask=accel_spike,
        gyro_spike_mask=gyro_spike,
        any_artifact=any_art,
        gap_count=int(np.sum(time_gap_mask)),
        clip_count=clip_count,
        spike_count=spike_count,
        notes=tuple(notes),
    )
