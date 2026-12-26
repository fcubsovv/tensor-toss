"""Import a locally recorded binary packet stream into an experiment session."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from ..device import protocol
from ..device.offline import RecordingState, iter_recording
from .controller import Experiment, ExperimentConfig


@dataclass(frozen=True)
class ImportResult:
    session_dir: Path
    info: protocol.StartInfo
    stop_info: protocol.StopInfo | None
    stats: protocol.StreamStats
    samples: int
    packets: int
    duration_s: float


def import_recording(
    source: str | Path,
    *,
    reports_dir: str | Path,
    body_id: str,
    source_kind: str = "file",
    source_name: str | None = None,
) -> ImportResult:
    """Decode a recorded .bin through the live pipeline and save a session.

    Produces the same `raw.csv`, `session.json`, `events.jsonl`, `summary.json`
    and `summary.md` as a live GUI run, and keeps the original binary as
    `source.bin` inside the session directory.
    """
    source = Path(source)
    display_name = source_name or source.name
    state = RecordingState()
    events = iter_recording(source, state)
    exp: Experiment | None = None
    samples = 0
    t_min: float | None = None
    t_max: float | None = None
    try:
        try:
            event, info = next(events)
        except StopIteration as exc:
            raise ValueError("recording is empty") from exc
        if event != "start":
            raise ValueError("recording does not start with a START packet")
        exp = Experiment(info, ExperimentConfig(
            reports_dir=str(reports_dir), body_id=body_id,
        ))
        source_copy = exp.store.directory / "source.bin"
        shutil.copyfile(source, source_copy)
        exp.store.annotate_session(source={
            "kind": source_kind,
            "name": display_name,
            "file": source_copy.name,
            "bytes": source_copy.stat().st_size,
        })
        exp.store.event(
            "recording_imported",
            kind=source_kind,
            name=display_name,
            bytes=source_copy.stat().st_size,
        )
        for event in events:
            if event[0] != "batch":
                continue
            _, sid, batch = event
            exp.feed(sid, [(t_us, s.acc, s.gyro) for t_us, s in batch])
            samples += len(batch)
            if batch:
                t_min = batch[0][0] if t_min is None else min(t_min, batch[0][0])
                t_max = batch[-1][0] if t_max is None else max(t_max, batch[-1][0])
        if state.info is None:
            raise ValueError("recording has no START packet")
        duration_s = (
            state.stop_info.duration_us * 1e-6
            if state.stop_info is not None
            else 0.0 if t_min is None or t_max is None
            else max(0.0, (t_max - t_min) * 1e-6)
        )
        exp.store.event(
            "recording_decoded",
            samples=samples,
            packets=state.packets,
            duration_s=duration_s,
            crc_errors=state.stats.crc_errors,
            malformed=state.stats.malformed,
            lost=state.stats.lost,
            duplicates=state.stats.duplicates,
        )
        session_dir = exp.store.directory
        exp.close()
        return ImportResult(
            session_dir=session_dir,
            info=state.info,
            stop_info=state.stop_info,
            stats=state.stats,
            samples=samples,
            packets=state.packets,
            duration_s=duration_s,
        )
    finally:
        events.close()
        if exp is not None:
            exp.close()
