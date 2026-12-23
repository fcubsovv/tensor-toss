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

__all__ = [
    "Campaign",
    "FlightSegmentConfig",
    "OscillationSegmentConfig",
    "PendulumRecord",
    "Segment",
    "SegmentSearch",
    "build_report",
    "format_markdown",
    "jsonable",
    "search_flight",
    "search_oscillation",
]
