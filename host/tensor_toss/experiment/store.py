"""Local persistence for an experiment session.

Every GUI run gets its own directory under `<reports>/<body_id>/<session>/`
containing the continuous raw stream, event log, calibration, attempt files
and the accumulated report. All writes stay in the GUI thread; files are
flushed periodically so an abrupt close loses as little as possible.
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from ..io.csv import CSV_HEADER, sample_row, write_rows

_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_name(value: str) -> str:
    name = _SAFE_ID.sub("_", str(value).strip())
    return name or "body"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class ExperimentStore:
    """Files and directories belonging to one live GUI session."""

    def __init__(
        self,
        reports_root: str | Path,
        body_id: str,
        *,
        device_info: dict | None = None,
        raw_flush_s: float = 0.5,
    ):
        self.body_id = _safe_name(body_id)
        self.raw_flush_s = float(raw_flush_s)
        root = Path(reports_root) / self.body_id
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        session = root / stamp
        suffix = 1
        while session.exists():
            session = root / f"{stamp}_{suffix:02d}"
            suffix += 1
        self.directory = session
        self.attempts = session / "attempts"
        self.attempts.mkdir(parents=True)

        self._raw_file = (session / "raw.csv").open("w", newline="", encoding="utf-8")
        self._raw_writer = csv.writer(self._raw_file)
        self._raw_writer.writerow(CSV_HEADER)
        self._last_flush = time.monotonic()

        self._events = (session / "events.jsonl").open("a", encoding="utf-8")
        self._session = {
            "schema": "vpv.experiment_session.v1",
            "body_id": self.body_id,
            "started_at": utc_now(),
            "device": device_info or {},
            "raw_csv": "raw.csv",
            "events": "events.jsonl",
        }
        self.write_json("session.json", self._session)
        self.event("session_started", device=device_info or {})

    def event(self, event_name: str, **payload) -> None:
        record = {"time": utc_now(), "event": event_name, **payload}
        self._events.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._events.flush()

    def annotate_session(self, **fields) -> None:
        """Attach source/import metadata to session.json."""
        self._session.update(fields)
        self.write_json("session.json", self._session)

    def write_raw(self, sid: int, t_us: float, acc, gyro) -> None:
        self._raw_writer.writerow(sample_row(t_us, sid, acc, gyro))

    def maybe_flush(self) -> None:
        now = time.monotonic()
        if now - self._last_flush >= self.raw_flush_s:
            self._raw_file.flush()
            self._last_flush = now

    def write_json(self, name: str, payload: dict) -> Path:
        path = self.directory / name
        _atomic_write_text(
            path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.directory / name
        _atomic_write_text(path, text)
        return path

    def save_capture(self, name: str, rows) -> Path:
        path = self.attempts / f"{name}_capture.csv"
        write_rows(path, rows)
        return path

    def save_window(self, name: str, rows) -> Path:
        path = self.attempts / f"{name}_window.csv"
        write_rows(path, rows)
        return path

    def save_attempt_json(self, name: str, payload: dict) -> Path:
        path = self.attempts / f"{name}.json"
        _atomic_write_text(
            path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )
        return path

    def close(self) -> None:
        if self._raw_file.closed:
            return
        self._raw_file.flush()
        self._raw_file.close()
        self.event("session_closed")
        self._events.close()
        self._session["finished_at"] = utc_now()
        self.write_json("session.json", self._session)
