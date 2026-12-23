"""Автоматическое выделение окон свободного полёта и колебаний.

Здесь только численная логика по уже синхронизированному Flight: никаких
serial, GUI и файлов. Все пороги вынесены в конфигурационные dataclass-ы,
чтобы их можно было обосновать и изменить без правки алгоритма.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.constants import STANDARD_GRAVITY
from ..core.flight import Flight

MIN_SEARCH_SAMPLES = 2


@dataclass(frozen=True)
class FlightSegmentConfig:
    """Пороги выделения броска: покой -> толчок -> свободный полёт -> удар -> покой."""

    rest_acc_tolerance_g: float = 0.15
    rest_gyro_max_rad_s: float = 0.10
    rest_window_s: float = 0.20
    flight_acc_max_g: float = 0.65
    flight_confirm_s: float = 0.04
    min_flight_s: float = 0.15
    # above the rest band 1 ± rest_acc_tolerance_g
    landing_acc_min_g: float = 1.25
    landing_confirm_s: float = 0.05
    settle_window_s: float = 0.25
    max_capture_s: float = 6.0
    trim_start_s: float = 0.02
    trim_end_s: float = 0.02
    min_samples: int = 5


@dataclass(frozen=True)
class OscillationSegmentConfig:
    """Пороги выделения колебаний маятника: движение -> затухание -> покой."""

    motion_gyro_min_rad_s: float = 0.05
    rest_gyro_max_rad_s: float = 0.02
    rest_acc_tolerance_g: float = 0.15
    rest_window_s: float = 0.25
    motion_confirm_s: float = 0.05
    min_oscillation_s: float = 1.00
    max_capture_s: float = 15.0
    trim_start_s: float = 0.0
    trim_end_s: float = 0.0
    min_samples: int = 10


@dataclass(frozen=True)
class Segment:
    """Найденное окно в индексах исходного Flight и отметки событий."""

    start: int
    end: int
    markers: dict[str, int] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    def slice(self, flight: Flight) -> Flight:
        """Вырезать окно [start, end) как самостоятельный Flight."""
        return Flight(
            flight.t[self.start:self.end],
            flight.gyro[:, self.start:self.end, :],
            flight.acc[:, self.start:self.end, :],
            flight.sensor_ids,
        )


@dataclass(frozen=True)
class SegmentSearch:
    """Результат поиска окна: pending, done или failed."""

    state: str
    segment: Segment | None = None
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.state == "done" and self.segment is not None

    @property
    def failed(self) -> bool:
        return self.state == "failed"


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Полуинтервалы [start, end) непрерывных True-серий."""
    mask = np.asarray(mask, bool)
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


def _duration_samples(seconds: float, dt: float, *, minimum: int = 1) -> int:
    if seconds <= 0:
        return 0
    return max(minimum, int(round(seconds / dt)))


def _median_norm(vectors: np.ndarray) -> np.ndarray:
    """Медиана по датчикам от модуля вектора в каждый момент времени."""
    return np.median(np.linalg.norm(vectors, axis=2), axis=0)


def _find_run(
    mask: np.ndarray,
    min_length: int,
    *,
    start: int = 0,
    stop: int | None = None,
) -> tuple[int, int] | None:
    """Первая True-серия длины >= min_length в полуинтервале [start, stop)."""
    if stop is None:
        stop = len(mask)
    for a, b in _runs(mask):
        if b <= start or a >= stop:
            continue
        a = max(a, start)
        b = min(b, stop)
        if b - a >= min_length:
            return a, b
    return None


def _time_from_index(t: np.ndarray, index: int) -> float:
    return float(t[index] - t[0])


def search_flight(
    flight: Flight,
    config: FlightSegmentConfig | None = None,
) -> SegmentSearch:
    """Найти окно свободного полёта и вернуть его или состояние ожидания."""
    cfg = config or FlightSegmentConfig()
    t = np.asarray(flight.t, float)
    if len(t) < MIN_SEARCH_SAMPLES:
        return SegmentSearch("pending", reason="not enough samples")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return SegmentSearch("failed", reason="non-positive time step")
    g = STANDARD_GRAVITY

    acc_mag = _median_norm(flight.acc)
    gyro_mag = _median_norm(flight.gyro)
    rest_mask = (
        (np.abs(acc_mag - g) <= cfg.rest_acc_tolerance_g * g)
        & (gyro_mag <= cfg.rest_gyro_max_rad_s)
    )
    low_acc_mask = acc_mag < cfg.flight_acc_max_g * g
    high_acc_mask = acc_mag > cfg.landing_acc_min_g * g

    rest_samples = _duration_samples(cfg.rest_window_s, dt)
    confirm_samples = _duration_samples(cfg.flight_confirm_s, dt)
    min_flight_samples = _duration_samples(cfg.min_flight_s, dt)
    landing_confirm_samples = _duration_samples(cfg.landing_confirm_s, dt)
    settle_samples = _duration_samples(cfg.settle_window_s, dt)
    trim_start = _duration_samples(cfg.trim_start_s, dt, minimum=0)
    trim_end = _duration_samples(cfg.trim_end_s, dt, minimum=0)
    min_window = max(
        cfg.min_samples,
        min_flight_samples - trim_start - trim_end,
    )

    rest_run = _find_run(rest_mask, rest_samples)
    if rest_run is None:
        if _time_from_index(t, len(t) - 1) >= cfg.max_capture_s:
            return SegmentSearch("failed", reason="no initial rest detected")
        return SegmentSearch("pending", reason="waiting for initial rest")
    rest_start, rest_end = rest_run

    launch_run = _find_run(low_acc_mask, confirm_samples, start=rest_end)
    if launch_run is None:
        if _time_from_index(t, len(t) - 1) >= cfg.max_capture_s:
            return SegmentSearch("failed", reason="no free flight detected")
        return SegmentSearch("pending", reason="waiting for release")
    launch, _ = launch_run

    settle_search_start = launch + min_flight_samples
    settle_run = _find_run(
        rest_mask, settle_samples, start=settle_search_start,
    )
    if settle_run is None:
        if _time_from_index(t, len(t) - 1) >= cfg.max_capture_s:
            return SegmentSearch("failed", reason="no rest after landing")
        return SegmentSearch("pending", reason="in flight")
    settle_start, _ = settle_run
    settled = settle_start + settle_samples

    # Удар — первая высокоускоренная серия после старта полёта, после которой
    # низкоускоренный свободный полёт уже не возобновляется до покоя.
    impact: int | None = None
    for a, b in _runs(high_acc_mask):
        if b <= settle_search_start or a >= settle_start:
            continue
        a = max(a, settle_search_start)
        b = min(b, settle_start)
        if b - a < landing_confirm_samples:
            continue
        resumed = _find_run(
            low_acc_mask, confirm_samples, start=b, stop=settle_start,
        )
        if resumed is None:
            impact = a
            break
    if impact is None:
        # Мягкая посадка без выраженного пика > landing_acc_min_g:
        # конец последнего низкоускоренного участка перед покоем.
        low_runs = [
            (max(a, settle_search_start), min(b, settle_start))
            for a, b in _runs(low_acc_mask)
            if b > settle_search_start and a < settle_start
        ]
        if low_runs and low_runs[-1][1] > launch + min_flight_samples:
            impact = low_runs[-1][1]
        else:
            impact = settle_start

    start = launch + trim_start
    end = impact - trim_end
    if end - start < min_window:
        return SegmentSearch(
            "failed",
            reason="free-flight window is too short",
            diagnostics={
                "launch_s": _time_from_index(t, launch),
                "impact_s": _time_from_index(t, impact),
            },
        )

    diagnostics = {
        "rest_start_s": _time_from_index(t, rest_start),
        "rest_end_s": _time_from_index(t, rest_end),
        "launch_s": _time_from_index(t, launch),
        "impact_s": _time_from_index(t, impact),
        "settled_s": _time_from_index(t, settled - 1),
        "flight_start_s": _time_from_index(t, start),
        "flight_end_s": _time_from_index(t, end - 1),
        "flight_duration_s": float(t[end - 1] - t[start]),
        "median_acc_min_g": float(np.min(acc_mag[start:end]) / g),
        "median_acc_max_g": float(np.max(acc_mag[start:end]) / g),
    }
    segment = Segment(
        start=start,
        end=end,
        markers={
            "rest_start": rest_start,
            "rest_end": rest_end,
            "launch": launch,
            "impact": impact,
            "settled": settled,
        },
        diagnostics=diagnostics,
    )
    return SegmentSearch("done", segment=segment, diagnostics=diagnostics)


def search_oscillation(
    flight: Flight,
    config: OscillationSegmentConfig | None = None,
) -> SegmentSearch:
    """Найти окно колебаний маятника и дождаться затухания/покоя."""
    cfg = config or OscillationSegmentConfig()
    t = np.asarray(flight.t, float)
    if len(t) < MIN_SEARCH_SAMPLES:
        return SegmentSearch("pending", reason="not enough samples")
    dt = float(np.median(np.diff(t)))
    if dt <= 0:
        return SegmentSearch("failed", reason="non-positive time step")
    g = STANDARD_GRAVITY

    acc_mag = _median_norm(flight.acc)
    gyro_mag = _median_norm(flight.gyro)
    rest_mask = (
        (np.abs(acc_mag - g) <= cfg.rest_acc_tolerance_g * g)
        & (gyro_mag <= cfg.rest_gyro_max_rad_s)
    )
    motion_mask = gyro_mag > cfg.motion_gyro_min_rad_s

    motion_confirm = _duration_samples(cfg.motion_confirm_s, dt)
    rest_samples = _duration_samples(cfg.rest_window_s, dt)
    min_oscillation_samples = _duration_samples(cfg.min_oscillation_s, dt)
    trim_start = _duration_samples(cfg.trim_start_s, dt, minimum=0)
    trim_end = _duration_samples(cfg.trim_end_s, dt, minimum=0)
    min_window = max(
        cfg.min_samples,
        min_oscillation_samples - trim_start - trim_end,
    )

    motion_run = _find_run(motion_mask, motion_confirm)
    if motion_run is None:
        if _time_from_index(t, len(t) - 1) >= cfg.max_capture_s:
            return SegmentSearch("failed", reason="no oscillation detected")
        return SegmentSearch("pending", reason="waiting for oscillation")
    motion_start, _ = motion_run

    rest_run = _find_run(
        rest_mask, rest_samples, start=motion_start + min_oscillation_samples,
    )
    if rest_run is None:
        if _time_from_index(t, motion_start) < cfg.max_capture_s:
            return SegmentSearch("pending", reason="oscillating")
        osc_end = len(t)
        settled = None
    else:
        rest_start, _ = rest_run
        osc_end = rest_start
        settled = rest_start + rest_samples

    start = motion_start + trim_start
    end = osc_end - trim_end
    if end - start < min_window:
        return SegmentSearch("failed", reason="oscillation window is too short")

    markers = {"motion_start": motion_start}
    if settled is not None:
        markers["settled"] = settled
    diagnostics = {
        "motion_start_s": _time_from_index(t, motion_start),
        "oscillation_end_s": _time_from_index(t, end - 1),
        "oscillation_duration_s": float(t[end - 1] - t[start]),
        "settled": settled is not None,
        "gyro_max_rad_s": float(np.max(gyro_mag[start:end])),
    }
    segment = Segment(start=start, end=end, markers=markers, diagnostics=diagnostics)
    return SegmentSearch("done", segment=segment, diagnostics=diagnostics)
