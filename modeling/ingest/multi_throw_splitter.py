"""Multi-throw campaign splitter built on preprocessing and optional body.experiment.segment."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from ..schemas import (
    ArtifactFlags,
    FloatArray,
    ThrowSegment,
    ThrowStatus,
    ThrowWindowBundle,
    UniformGridFrame,
)
from .preprocessing import GRAVITY_M_S2, detect_flight_regime, flag_artifacts


def _try_body_search_flight(
    grid: UniformGridFrame,
    *,
    flight_accel_threshold_m_s2: float,
    min_flight_duration_s: float,
) -> list[tuple[int, int]] | None:
    """Optionally reuse ``body.experiment.segment.search_flight`` if available."""
    try:
        seg_mod = importlib.import_module("body.experiment.segment")
    except ModuleNotFoundError:
        return None

    fn: Any = getattr(seg_mod, "search_flight", None)
    if not callable(fn):
        return None

    try:
        res = fn(
            grid.t_s,
            grid.accel_0,
            accel_threshold=flight_accel_threshold_m_s2,
            min_duration_s=min_flight_duration_s,
        )
        pairs: list[tuple[int, int]] = []
        for item in res:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                pairs.append((int(item[0]), int(item[1])))
            elif hasattr(item, "start_idx") and hasattr(item, "end_idx"):
                pairs.append((int(item.start_idx), int(item.end_idx)))
        return pairs if pairs else None
    except Exception:
        return None


def _ensure_monotonic_grid(grid: UniformGridFrame) -> tuple[UniformGridFrame, bool]:
    """Return a monotonically sorted grid copy if timestamps are out of order."""
    n = grid.t_s.size
    if n < 2:
        return grid, False
    diffs = np.diff(grid.t_s)
    has_non_mono = bool(np.any(diffs < 0.0))
    if not has_non_mono:
        return grid, False

    order = np.argsort(grid.t_s, kind="mergesort")
    t_sorted = grid.t_s[order].copy()
    # Deduplicate identical timestamps after sorting by keeping first occurrence
    _, uniq_idx = np.unique(t_sorted, return_index=True)
    idx = order[uniq_idx]
    pos_diffs = np.diff(grid.t_s[idx])
    pos_diffs = pos_diffs[pos_diffs > 0.0]
    dt = float(np.median(pos_diffs)) if pos_diffs.size > 0 else grid.dt_s
    notes = list(grid.metadata.get("notes", ()))
    notes.append("Non-monotonic timestamps detected and stably sorted before throw splitting.")
    meta = dict(grid.metadata)
    meta["notes"] = tuple(notes)
    sorted_grid = UniformGridFrame(
        t_s=grid.t_s[idx].copy(),
        dt_s=dt,
        accel_0=grid.accel_0[idx].copy(),
        gyro_0=grid.gyro_0[idx].copy(),
        accel_1=grid.accel_1[idx].copy(),
        gyro_1=grid.gyro_1[idx].copy(),
        anchor_sensor_id=grid.anchor_sensor_id,
        secondary_sensor_id=grid.secondary_sensor_id,
        t0_us=grid.t0_us,
        overlap_start_s=float(grid.t_s[idx[0]]),
        overlap_end_s=float(grid.t_s[idx[-1]]),
        dropped_duplicates=grid.dropped_duplicates + int(n - idx.size),
        interpolated_fraction_0=grid.interpolated_fraction_0,
        interpolated_fraction_1=grid.interpolated_fraction_1,
        metadata=meta,
    )
    return sorted_grid, True


def _slice_grid(grid: UniformGridFrame, lo: int, hi: int) -> UniformGridFrame:
    """Create a non-mutating copied slice of a ``UniformGridFrame``."""
    s = max(0, int(lo))
    e = min(grid.t_s.size, int(hi))
    t_sub = grid.t_s[s:e].copy()
    return UniformGridFrame(
        t_s=t_sub,
        dt_s=float(grid.dt_s),
        accel_0=grid.accel_0[s:e].copy(),
        gyro_0=grid.gyro_0[s:e].copy(),
        accel_1=grid.accel_1[s:e].copy(),
        gyro_1=grid.gyro_1[s:e].copy(),
        anchor_sensor_id=grid.anchor_sensor_id,
        secondary_sensor_id=grid.secondary_sensor_id,
        t0_us=grid.t0_us,
        overlap_start_s=float(t_sub[0]) if t_sub.size else 0.0,
        overlap_end_s=float(t_sub[-1]) if t_sub.size else 0.0,
        dropped_duplicates=0,
        interpolated_fraction_0=grid.interpolated_fraction_0,
        interpolated_fraction_1=grid.interpolated_fraction_1,
        metadata=dict(grid.metadata),
    )


def _find_launch_onset(
    a_norm: FloatArray,
    flight_start: int,
    prev_end: int,
    dt_s: float,
    pre_launch_window_s: float,
    impulse_threshold_m_s2: float,
) -> tuple[int, int]:
    """Locate ``(start_idx, launch_idx)`` immediately preceding a flight arc."""
    n = a_norm.size
    if n == 0:
        return 0, 0
    lookback = max(3, int(round(pre_launch_window_s / max(dt_s, 1e-6))))
    search_lo = max(prev_end, flight_start - lookback)
    if search_lo >= flight_start:
        return flight_start, flight_start

    seg = a_norm[search_lo:flight_start]
    # Launch onset is the start of the last impulse burst above gravity/threshold before free fall.
    elevated = seg > min(impulse_threshold_m_s2, GRAVITY_M_S2 + 3.0)
    if np.any(elevated):
        last_peak_rel = int(np.argmax(seg))
        # Walk backwards from the launch peak while acceleration remains above resting gravity
        onset_rel = last_peak_rel
        while onset_rel > 0 and seg[onset_rel - 1] > GRAVITY_M_S2 + 1.5:
            onset_rel -= 1
        launch_idx = search_lo + onset_rel
    else:
        launch_idx = max(prev_end, flight_start - 1)

    start_idx = max(prev_end, launch_idx - lookback)
    return start_idx, launch_idx


def _find_impact_and_settle(
    a_norm: FloatArray,
    g_norm: FloatArray,
    flight_end: int,
    next_launch_bound: int,
    dt_s: float,
    post_impact_window_s: float,
    impulse_threshold_m_s2: float,
    rest_gyro_threshold_rad_s: float,
) -> tuple[int, int]:
    """Locate ``(impact_idx, end_idx)`` following a flight arc."""
    n = a_norm.size
    if flight_end >= n:
        return max(0, n - 1), n

    lookahead = max(4, int(round(post_impact_window_s / max(dt_s, 1e-6))))
    search_hi = min(next_launch_bound, n, flight_end + lookahead)
    if search_hi <= flight_end:
        return flight_end, search_hi

    seg_a = a_norm[flight_end:search_hi]
    seg_g = g_norm[flight_end:search_hi]
    impact_hits = np.where(seg_a > min(impulse_threshold_m_s2, GRAVITY_M_S2 + 3.0))[0]
    if impact_hits.size > 0:
        # Take the peak acceleration within the early impact cluster.
        first_hit = int(impact_hits[0])
        cluster_end = min(seg_a.size, first_hit + max(3, int(round(0.15 / max(dt_s, 1e-6)))))
        peak_rel = first_hit + int(np.argmax(seg_a[first_hit:cluster_end]))
        impact_idx = flight_end + peak_rel
    else:
        impact_idx = flight_end

    # Advance until settled back near gravity and low gyro, or window ends.
    end_idx = search_hi
    settle_start = min(seg_a.size, (impact_idx - flight_end) + 2)
    rest_mask = (np.abs(seg_a[settle_start:] - GRAVITY_M_S2) < 2.2) & (
        seg_g[settle_start:] < rest_gyro_threshold_rad_s
    )
    if rest_mask.size >= 3:
        run_len = 0
        for off, is_r in enumerate(rest_mask):
            run_len = run_len + 1 if is_r else 0
            if run_len >= 3:
                end_idx = flight_end + settle_start + off + 1
                break
    return impact_idx, min(end_idx, next_launch_bound, n)


def split_throws_from_grid(
    grid: UniformGridFrame,
    *,
    flight_accel_threshold_m_s2: float = 3.2,
    impulse_accel_threshold_m_s2: float = 14.5,
    rest_gyro_threshold_rad_s: float = 0.8,
    min_flight_duration_s: float = 0.15,
    merge_gap_s: float = 0.08,
    min_inter_throw_gap_s: float = 0.12,
    pre_launch_window_s: float = 0.25,
    post_impact_window_s: float = 0.45,
    keep_short_degraded: bool = False,
    prefer_body_segment: bool = True,
) -> list[ThrowSegment]:
    """Scan a synchronized 2-sensor grid for repeated throw cycles and return ``ThrowSegment`` objects.

    Builds on ``body.experiment.segment.search_flight`` when available and otherwise
    uses ``modeling.ingest.preprocessing.detect_flight_regime``. Guards against false
    triggers, back-to-back throws, non-monotonic timestamps, clipping, and time gaps.
    """
    work_grid, was_reordered = _ensure_monotonic_grid(grid)
    n = work_grid.t_s.size
    if n < 6:
        return []

    dt = max(float(work_grid.dt_s), 1e-6)
    a_norm = np.linalg.norm(work_grid.accel_0, axis=1)
    g_norm = np.linalg.norm(work_grid.gyro_0, axis=1)
    artifacts: ArtifactFlags = flag_artifacts(work_grid)

    raw_flights: list[tuple[int, int]] | None = None
    if prefer_body_segment:
        raw_flights = _try_body_search_flight(
            work_grid,
            flight_accel_threshold_m_s2=flight_accel_threshold_m_s2,
            min_flight_duration_s=min_flight_duration_s * 0.5,
        )

    if raw_flights is None:
        regime_segs = detect_flight_regime(
            work_grid,
            flight_accel_threshold_m_s2=flight_accel_threshold_m_s2,
            impulse_accel_threshold_m_s2=impulse_accel_threshold_m_s2,
            rest_gyro_threshold_rad_s=rest_gyro_threshold_rad_s,
        )
        raw_flights = [(s.start_idx, s.end_idx) for s in regime_segs if s.regime == "flight"]

    if not raw_flights:
        return []

    # Step 1: Merge brief chatter gaps inside the same flight arc.
    raw_flights = sorted(raw_flights, key=lambda p: p[0])
    merged: list[list[int]] = [[raw_flights[0][0], raw_flights[0][1]]]
    for s_idx, e_idx in raw_flights[1:]:
        gap_s = float(work_grid.t_s[min(s_idx, n - 1)] - work_grid.t_s[max(0, merged[-1][1] - 1)])
        if gap_s <= merge_gap_s:
            merged[-1][1] = max(merged[-1][1], e_idx)
        else:
            merged.append([s_idx, e_idx])

    # Step 2: Enforce minimum inter-throw gap (merge back-to-back arcs lacking rest/impact).
    spaced: list[list[int]] = []
    for s_idx, e_idx in merged:
        if not spaced:
            spaced.append([s_idx, e_idx])
            continue
        prev_e = spaced[-1][1]
        gap_s = float(work_grid.t_s[min(s_idx, n - 1)] - work_grid.t_s[max(0, prev_e - 1)])
        has_impact_between = bool(
            np.any(a_norm[prev_e:s_idx] > min(impulse_accel_threshold_m_s2, GRAVITY_M_S2 + 3.0))
        )
        if gap_s < min_inter_throw_gap_s and not has_impact_between:
            spaced[-1][1] = max(spaced[-1][1], e_idx)
        else:
            spaced.append([s_idx, e_idx])

    # Step 3: Filter or flag short false-trigger arcs.
    filtered: list[tuple[int, int, bool]] = []
    for s_idx, e_idx in spaced:
        if e_idx - s_idx < 2:
            continue
        dur_s = float(work_grid.t_s[min(e_idx - 1, n - 1)] - work_grid.t_s[max(0, s_idx)])
        is_short = dur_s < min_flight_duration_s
        if is_short and not keep_short_degraded:
            continue
        filtered.append((s_idx, e_idx, is_short))

    if not filtered:
        return []

    # Step 4: Build ordered ThrowSegment objects with non-overlapping bounds.
    segments: list[ThrowSegment] = []
    prev_end = 0
    for idx, (f_start, f_end, is_short) in enumerate(filtered):
        next_start = filtered[idx + 1][0] if idx + 1 < len(filtered) else n
        mid_bound = f_end + max(0, (next_start - f_end) // 2) if idx + 1 < len(filtered) else n

        start_idx, launch_idx = _find_launch_onset(
            a_norm, f_start, prev_end, dt, pre_launch_window_s, impulse_accel_threshold_m_s2
        )
        impact_idx, end_idx = _find_impact_and_settle(
            a_norm,
            g_norm,
            f_end,
            mid_bound,
            dt,
            post_impact_window_s,
            impulse_accel_threshold_m_s2,
            rest_gyro_threshold_rad_s,
        )
        prev_end = end_idx

        sl = slice(start_idx, end_idx)
        clipped = bool(
            np.any(
                artifacts.accel_clipping_0[sl]
                | artifacts.accel_clipping_1[sl]
                | artifacts.gyro_clipping_0[sl]
                | artifacts.gyro_clipping_1[sl]
            )
        )
        has_gap = bool(np.any(artifacts.time_gap_mask[sl]))
        spikes = int(
            np.sum(artifacts.accel_spike_mask[sl] | artifacts.gyro_spike_mask[sl])
        )

        # Also check for large internal dt jumps inside this throw window
        if end_idx - start_idx > 2:
            local_dt = np.diff(work_grid.t_s[start_idx:end_idx])
            if float(np.max(local_dt)) > 5.0 * dt:
                has_gap = True

        flags: list[str] = []
        notes: list[str] = []
        status: ThrowStatus = "ok"

        if was_reordered:
            flags.append("non_monotonic_t_us_sorted")
            notes.append("Source grid contained non-monotonic timestamps and was stably sorted.")
        if is_short:
            flags.append("short_flight")
            status = "degraded"
            notes.append(f"Flight arc shorter than min_flight_duration_s={min_flight_duration_s:.3f}s.")
        if clipped:
            flags.append("sensor_clipping")
            status = "degraded"
            notes.append("IMU saturation/clipping detected within throw window.")
        if has_gap:
            flags.append("time_gap")
            status = "degraded"
            notes.append("Timestamp gap detected within throw window.")
        if spikes > 0:
            flags.append("mad_spikes")
            notes.append(f"Detected {spikes} robust-MAD spike sample(s) in throw window.")
        if f_end >= n:
            flags.append("partial_flight_truncated")
            status = "degraded"
            notes.append("Throw arc reaches end of recording before clear impact/settle.")

        t_start = float(work_grid.t_s[start_idx])
        t_launch = float(work_grid.t_s[min(launch_idx, n - 1)])
        t_impact = float(work_grid.t_s[min(impact_idx, n - 1)])
        t_end = float(work_grid.t_s[max(start_idx, end_idx - 1)])

        # Guard edge ordering when truncated
        if t_impact <= t_launch:
            t_impact = float(work_grid.t_s[min(max(f_end - 1, launch_idx), n - 1)])

        segments.append(
            ThrowSegment(
                throw_id=f"throw_{idx}",
                throw_index=idx,
                t_start=t_start,
                t_launch=t_launch,
                t_impact=t_impact,
                t_end=t_end,
                start_idx=start_idx,
                launch_idx=launch_idx,
                impact_idx=impact_idx,
                end_idx=end_idx,
                flight_slice=slice(f_start, f_end),
                clipped=clipped,
                has_time_gap=has_gap,
                spike_count=spikes,
                status=status,
                quality_flags=tuple(flags),
                notes=tuple(notes),
            )
        )

    return segments


def extract_throw_windows(
    grid: UniformGridFrame,
    segment: ThrowSegment,
) -> ThrowWindowBundle:
    """Slice pre-launch, flight arc, and post-impact settle windows without mutating ``grid``."""
    work_grid, _ = _ensure_monotonic_grid(grid)
    f_lo = max(0, int(segment.flight_slice.start))
    f_hi = min(work_grid.t_s.size, int(segment.flight_slice.stop))

    pre_lo = max(0, int(segment.start_idx))
    pre_hi = max(pre_lo, f_lo)
    pre_win = _slice_grid(work_grid, pre_lo, pre_hi) if pre_hi - pre_lo >= 1 else None

    flight_win = _slice_grid(work_grid, f_lo, max(f_lo + 1, f_hi))

    post_lo = min(work_grid.t_s.size, f_hi)
    post_hi = min(work_grid.t_s.size, max(post_lo, int(segment.end_idx)))
    post_win = _slice_grid(work_grid, post_lo, post_hi) if post_hi - post_lo >= 1 else None

    return ThrowWindowBundle(
        segment=segment,
        pre_launch=pre_win,
        flight=flight_win,
        post_impact=post_win,
    )
