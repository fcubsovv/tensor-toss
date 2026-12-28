"""Сегментация опытов, накопление кампании и отчёты."""

from .campaign import Campaign, PendulumRecord
from .replay import (
    AnalyticThrow,
    ReplayFrames,
    ReplayOrientation,
    ReplayTimeline,
    analytic_throw,
    replay_frames,
    replay_timeline,
    window_orientation,
)
from .report import build_report, format_markdown, jsonable
from .segment import (
    FlightSegmentConfig,
    OscillationSegmentConfig,
    Segment,
    SegmentSearch,
    search_flight,
    search_oscillation,
)
from .windows import (
    DetectConfig,
    DetectedFlights,
    DetectedWindow,
    detect_flights,
    window_shape_residual,
)

__all__ = [
    "AnalyticThrow",
    "Campaign",
    "DetectConfig",
    "DetectedFlights",
    "DetectedWindow",
    "FlightSegmentConfig",
    "OscillationSegmentConfig",
    "PendulumRecord",
    "ReplayFrames",
    "ReplayOrientation",
    "ReplayTimeline",
    "Segment",
    "SegmentSearch",
    "analytic_throw",
    "build_report",
    "detect_flights",
    "format_markdown",
    "jsonable",
    "replay_frames",
    "replay_timeline",
    "search_flight",
    "search_oscillation",
    "window_orientation",
    "window_shape_residual",
]
