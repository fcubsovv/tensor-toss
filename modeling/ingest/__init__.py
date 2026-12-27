"""CSV ingestion, multi-throw splitting, and flight-regime preprocessing."""

from .csv_adapter import EXPECTED_COLUMNS, build_uniform_grid, load_two_sensor_csv
from .multi_throw_splitter import extract_throw_windows, split_throws_from_grid
from .preprocessing import detect_flight_regime, flag_artifacts, get_primary_flight_segment

__all__ = [
    "EXPECTED_COLUMNS",
    "build_uniform_grid",
    "detect_flight_regime",
    "extract_throw_windows",
    "flag_artifacts",
    "get_primary_flight_segment",
    "load_two_sensor_csv",
    "split_throws_from_grid",
]
