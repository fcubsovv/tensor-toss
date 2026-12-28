"""Диспетчер `--view`: выбор плеера по схеме сохранённого JSON-отчёта."""
from __future__ import annotations

import json
from pathlib import Path

from . import playback as playback_ui
from .passport_view import load_passport_report, run_passport_viewer
from .pendulum_view import load_pendulum_report, run_pendulum_viewer


def load_view_report(path: str | Path) -> dict:
    """Прочитать JSON и проверить его известную схему."""
    source = Path(path)
    report = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    schema = report.get("schema")
    if schema == "vpv.body_passport.v1":
        return load_passport_report(source)
    if schema == "vpv.pendulum_demo.v1":
        return load_pendulum_report(source)
    if schema in ("vpv.window_analysis.v1", "vpv.replay.v1"):
        return playback_ui.load_playback_report(source)
    raise ValueError(f"unsupported report schema: {schema}")


def run_report_viewer(report: dict) -> None:
    """Открыть подходящий Tkinter-просмотрщик для отчёта."""
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    schema = report.get("schema")
    if schema == "vpv.body_passport.v1":
        run_passport_viewer(report)
    elif schema == "vpv.pendulum_demo.v1":
        run_pendulum_viewer(report)
    elif schema in ("vpv.window_analysis.v1", "vpv.replay.v1"):
        playback_ui.run_playback(report)
    else:
        raise ValueError(f"unsupported report schema: {schema}")
