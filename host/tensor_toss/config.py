"""Host-side defaults that are not device wiring or transport settings."""

DEFAULT_REPORTS_DIR = "reports"
DEFAULT_BODY_ID = "body"
DEFAULT_STATIC_WINDOW_S = 1.0
DEFAULT_SEARCH_INTERVAL_S = 0.1
DEFAULT_RAW_FLUSH_S = 0.5
# A sensor that stops delivering samples for this long is dropped from the session.
DEFAULT_SENSOR_LOST_S = 1.0
# CLI local flash recording (firmware accepts 1..30 s; Ctrl-C stops earlier).
DEFAULT_FLASH_RECORD_S = 30
MAX_FLASH_RECORD_S = 30
FLASH_STATUS_POLL_S = 0.25
FLASH_STATUS_MAX_ERRORS = 8
