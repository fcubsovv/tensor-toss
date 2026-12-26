"""Offline replay of a locally recorded START/DATA/STOP packet stream.

The file is decoded by the same `Stream` (`FifoParser` + `SensorClock`) and
`SequenceFilter` as the live link, so imports use the exact same timing and
sample conversion path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from . import protocol
from .link import SequenceFilter, Stream


@dataclass
class RecordingState:
    info: protocol.StartInfo | None = None
    stop_info: protocol.StopInfo | None = None
    stats: protocol.StreamStats = field(default_factory=protocol.StreamStats)
    packets: int = 0


def iter_recording(path: str | Path, state: RecordingState | None = None):
    """Yield ("start", info), ("batch", sid, samples), ("stop", stop_info).

    `state` is filled in place; batches have the same shape as `Stream.samples`.
    """
    state = state or RecordingState()
    buf = bytearray(Path(path).read_bytes())
    stream: Stream | None = None
    seq: SequenceFilter | None = None
    saw_start = False

    while buf:
        pkt = protocol.take_packet(buf, state.stats)
        if pkt is None:
            break
        state.packets += 1
        if pkt.type == protocol.PKT_START:
            info = protocol.parse_start(pkt.payload)
            state.info = info
            stream = Stream.from_info(info)
            seq = SequenceFilter(state.stats)
            seq.reset(pkt.seq)
            saw_start = True
            yield ("start", info)
            continue
        if stream is None or seq is None:
            continue
        if pkt.type == protocol.PKT_DATA:
            if not seq.accept(pkt):
                continue
            samples = stream.samples(pkt)
            if samples:
                yield ("batch", pkt.sensor, samples)
        elif pkt.type == protocol.PKT_STOP:
            if not seq.accept(pkt):
                continue
            state.stop_info = protocol.parse_stop(pkt.payload)
            yield ("stop", state.stop_info)
            break

    if not saw_start:
        raise ValueError("recording has no START packet")
