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


def _skew_matrix(v: np.ndarray) -> np.ndarray:
    """Return the 3x3 skew-symmetric cross-product matrix ``[v]_x``."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _detect_off_com_flight_mask(
    grid: UniformGridFrame,
    a_s: np.ndarray,
    g_s: np.ndarray,
    *,
    min_spin_rad_s: float = 5.0,
    max_accel_m_s2: float = 18.0,
    min_duration_s: float = 0.12,
    max_lever_arm_m: float = 0.35,
    max_residual_m_s2: float = 4.0,
    max_relative_residual: float = 0.45,
) -> np.ndarray:
    """Detect high-spin free-fall windows where IMU lever-arm acceleration exceeds low-g threshold.

    When an IMU sits distance ``r`` from the center of mass during torque-free tumbling,
    its accelerometer reads ``a = alpha x r + omega x (omega x r)``. At 15-20 rad/s and
    r = 4-6 cm, ``||a||`` is 5-13 m/s^2, causing plain ``||a|| < 3.2`` detection to miss
    the flight arc completely. This helper fits a constant 3D lever arm ``r`` per candidate
    high-spin run (2-pass robust trim) and flags the core low-residual interval as flight.
    """
    n = grid.t_s.size
    mask = np.zeros(n, dtype=bool)
    dt = max(float(grid.dt_s), 1e-6)
    min_samples = max(8, int(round(min_duration_s / dt)))
    if n < min_samples:
        return mask

    cand = (g_s > min_spin_rad_s) & (a_s < max_accel_m_s2)
    if int(np.sum(cand)) < min_samples:
        return mask

    # Gently smooth gyro for stable angular acceleration estimate.
    hw = max(1, int(round(0.008 / dt)))
    w_sm = np.empty_like(grid.gyro_0)
    for col in range(3):
        w_sm[:, col] = _moving_average(grid.gyro_0[:, col], 2 * hw + 1)

    ha = max(1, int(round(0.015 / dt)))
    alpha = np.empty_like(w_sm)
    for i in range(n):
        lo = max(0, i - ha)
        hi = min(n - 1, i + ha)
        denom = max(float(grid.t_s[hi] - grid.t_s[lo]), 1e-6)
        alpha[i] = (w_sm[hi] - w_sm[lo]) / denom

    # Precompute 3x3 design matrix M_i s.t. M_i @ r = alpha_i x r + omega_i x (omega_i x r).
    def _build_M_block(indices: np.ndarray) -> np.ndarray:
        m = indices.size
        M = np.empty((m, 3, 3), dtype=np.float64)
        for k, idx in enumerate(indices):
            wx = _skew_matrix(w_sm[idx])
            ax = _skew_matrix(alpha[idx])
            M[k] = ax + wx @ wx
        return M

    def _fit_lever_arm(M: np.ndarray, a_obs: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
        A_flat = M.reshape(-1, 3)
        b_flat = a_obs.reshape(-1)
        ATA = A_flat.T @ A_flat + 1e-3 * np.eye(3, dtype=np.float64)
        ATb = A_flat.T @ b_flat
        try:
            r = np.linalg.solve(ATA, ATb)
        except np.linalg.LinAlgError:
            return None, np.full(M.shape[0], np.inf, dtype=np.float64)
        pred = np.einsum("kij,j->ki", M, r)
        res = np.linalg.norm(a_obs - pred, axis=1)
        return r, res

    # Scan contiguous candidate runs.
    i = 0
    smooth_res_win = max(1, int(round(0.02 / dt)))
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j < n and cand[j]:
            j += 1
        if j - i >= min_samples:
            idxs = np.arange(i, j, dtype=int)
            M_all = _build_M_block(idxs)
            a_all = grid.accel_0[idxs]
            r1, res1 = _fit_lever_arm(M_all, a_all)
            if r1 is not None:
                inliers = res1 < max_residual_m_s2 * 1.15
                if int(np.sum(inliers)) >= min_samples:
                    r2, res2_in = _fit_lever_arm(M_all[inliers], a_all[inliers])
                    if r2 is not None and float(np.linalg.norm(r2)) <= max_lever_arm_m:
                        med_w = float(np.median(g_s[idxs[inliers]]))
                        rms_res = float(np.sqrt(np.mean(res2_in ** 2)))
                        rms_a = float(np.sqrt(np.mean(np.sum(a_all[inliers] ** 2, axis=1))))
                        if (
                            med_w >= 6.0
                            and rms_res < 3.5
                            and rms_a > 1.0
                            and (rms_res / rms_a) < max_relative_residual
                        ):
                            pred_all = np.einsum("kij,j->ki", M_all, r2)
                            res_all = np.linalg.norm(a_all - pred_all, axis=1)
                            res_s = _moving_average(res_all, smooth_res_win)
                            core = res_s < max_residual_m_s2
                            # Keep only contiguous core runs of at least min_samples.
                            p = 0
                            while p < core.size:
                                if not core[p]:
                                    p += 1
                                    continue
                                q = p
                                while q < core.size and core[q]:
                                    q += 1
                                if q - p >= min_samples:
                                    mask[i + p : i + q] = True
                                p = q
        i = j
    return mask


def detect_flight_regime(
    grid: UniformGridFrame,
    *,
    flight_accel_threshold_m_s2: float = 3.2,
    impulse_accel_threshold_m_s2: float = 14.5,
    rest_gyro_threshold_rad_s: float = 0.6,
    smooth_window_s: float = 0.03,
    min_segment_samples: int = 3,
    allow_off_com_flight: bool = True,
) -> list[FlightSegment]:
    """Classify each sample into ``rest``, ``launch``, ``flight``, ``impact``, or ``settle``.

    Heuristic physics logic on anchor sensor specific force ``||a_0||`` and ``||omega_0||``:
    - Free-fall flight exhibits low specific force (``||a_0|| < flight_accel_threshold``),
      OR (when ``allow_off_com_flight=True``) high-spin tumbling whose acceleration is
      accurately explained by a constant IMU lever arm ``alpha x r + omega x (omega x r)``.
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
    if allow_off_com_flight:
        off_com_flight = _detect_off_com_flight_mask(grid, a_s, g_s)
        is_flight = is_flight | off_com_flight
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
