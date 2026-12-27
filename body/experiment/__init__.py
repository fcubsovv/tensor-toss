"""Сегментация опытов, накопление кампании и отчёты."""

from .campaign import Campaign, PendulumRecord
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
    "Campaign",
    "DetectConfig",
    "DetectedFlights",
    "DetectedWindow",
    "FlightSegmentConfig",
    "OscillationSegmentConfig",
    "PendulumRecord",
    "Segment",
    "SegmentSearch",
    "build_report",
    "detect_flights",
    "format_markdown",
    "jsonable",
    "search_flight",
    "search_oscillation",
    "window_shape_residual",
]
