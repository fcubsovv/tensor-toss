"""Device link: text commands and binary packet stream over a transport."""

import time
from collections import deque
from dataclasses import dataclass, field

from . import protocol
from .bmi160 import FifoParser, Sample
from .timing import SensorClock
from .transport import (
    LinkError,
    LinkTimeout,
    SerialTransport,
    Transport,
    UdpTransport,
)

_RESEND_INTERVAL_S = 1.0
_STALL_S = 0.5
_RECOVER_INTERVAL_S = 0.5
# How many old sequence numbers we still accept as late (non-duplicate) packets.
_LATE_WINDOW = 4096
_SEQ_HALF_RANGE = 1 << 31


@dataclass
class Stream:
    info: protocol.StartInfo
    parsers: dict[int, FifoParser]
    clocks: dict[int, SensorClock] = field(default_factory=dict)

    def __post_init__(self):
        if not self.clocks:
            self.clocks = {
                sid: SensorClock(
                    self.info.odr_hz,
                    start_sensor_time=self.info.start_sensor_time[sid],
                )
                for sid in self.parsers
            }

    def samples(self, pkt: protocol.Packet) -> list[tuple[float, Sample]]:
        """Decode one DATA packet into (timestamp_us, Sample) pairs."""
        parser = self.parsers.get(pkt.sensor)
        clock = self.clocks.get(pkt.sensor)
        if parser is None or clock is None:
            return []
        samples = parser.feed(pkt.payload)
        if not samples:
            return []
        times = clock.sample_times_us(
            pkt.sensor_time, len(samples), pkt.t_start_us,
        )
        return list(zip(times, samples))


class Link:
    def __init__(self, transport: Transport):
        self.transport = transport
        self.description = transport.description
        self._buf = bytearray()
        self._expected_seq: int | None = None
        self._accepted: deque[int] = deque()
        self._accepted_set: set[int] = set()
        self.stats = protocol.StreamStats()
        self.stop_info: protocol.StopInfo | None = None

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "Link":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def recover(self) -> bool:
        """Best-effort recovery after missing data (UDP re-discovery)."""
        return self.transport.recover()

    def _pump(self, timeout: float = 0.05) -> None:
        try:
            chunk = self.transport.read(timeout)
        except OSError:
            time.sleep(min(max(timeout, 0.0), 0.02))
            return
        if chunk:
            self._buf.extend(chunk)

    def _pump_until(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            self._pump(min(0.05, remaining))

    def _write_line(self, text: str) -> None:
        try:
            self.transport.write((text + "\n").encode())
        except OSError:
            pass

    def _read_line_until(self, deadline: float) -> str:
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                raw = bytes(self._buf[:idx])
                del self._buf[:idx + 1]
                return raw.decode("utf-8", "replace").strip()
            if time.monotonic() >= deadline:
                raise LinkTimeout("timeout waiting for device response")
            self._pump_until(deadline)

    def _handle_text(self, deadline: float) -> str | None:
        """Consume one text line if the buffer starts with a text response."""
        if not self._buf or self._buf[0] not in b"#OE":
            return None
        line = self._read_line_until(deadline)
        if line.startswith("ERR"):
            raise LinkError(line[3:].strip() or "device error")
        return line

    def command(self, cmd: str, timeout: float = 2.0) -> str:
        deadline = time.monotonic() + timeout
        next_send = 0.0
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise LinkTimeout("timeout waiting for device response")
            if now >= next_send:
                self._write_line(cmd)
                next_send = now + _RESEND_INTERVAL_S
            line = self._handle_text(deadline)
            if line is None:
                self._pump_until(deadline)
                continue
            if line.startswith("OK"):
                return line[2:].strip()

    def stop(self, timeout: float = 4.0) -> protocol.StopInfo | None:
        """Stop recording; works both when idle and when streaming."""
        deadline = time.monotonic() + timeout
        next_send = 0.0
        saw_binary = False
        while True:
            now = time.monotonic()
            if now >= next_send:
                self._write_line("stop")
                next_send = now + _RESEND_INTERVAL_S
            line = self._handle_text(deadline)
            if line is not None:
                if line.startswith("OK"):
                    return None
                if line.startswith("# ready"):
                    # The port may have reset the board; resend stop after it boots.
                    self._write_line("stop")
                    next_send = time.monotonic() + _RESEND_INTERVAL_S
                continue
            if self._buf and self._buf[0] == protocol.MAGIC_BYTES[0]:
                pkt = protocol.take_packet(self._buf, self.stats)
                if pkt is not None:
                    saw_binary = True
                    if pkt.type == protocol.PKT_STOP:
                        line = self._read_line_until(deadline)
                        if line.startswith("ERR"):
                            raise LinkError(line[3:].strip() or "device error")
                        self.stop_info = protocol.parse_stop(pkt.payload)
                        return self.stop_info
                    continue
            if self._buf and self._buf[0] not in b"#OE" and (
                self._buf[0] != protocol.MAGIC_BYTES[0]
            ):
                protocol.take_packet(self._buf, self.stats)
            if time.monotonic() >= deadline:
                hint = (
                    "old firmware?"
                    if saw_binary
                    else f"check connection to {self.description}"
                )
                raise LinkTimeout(f"timeout waiting for stop ({hint})")
            self._pump_until(deadline)

    def start_stream(self, timeout: float = 3.0) -> Stream:
        deadline = time.monotonic() + timeout
        next_send = 0.0
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise LinkTimeout("timeout waiting for START packet")
            if now >= next_send:
                self._write_line("start")
                next_send = now + _RESEND_INTERVAL_S
            try:
                line = self._handle_text(deadline)
            except LinkError as e:
                if str(e).strip() == "busy":
                    try:
                        self.stop(
                            timeout=min(1.0, max(0.1, deadline - time.monotonic()))
                        )
                    except LinkError:
                        pass
                    next_send = 0.0
                    continue
                raise
            if line is not None:
                continue
            pkt = protocol.take_packet(self._buf, self.stats)
            if pkt is not None:
                if pkt.type == protocol.PKT_START:
                    info = protocol.parse_start(pkt.payload)
                    self._reset_sequence(pkt.seq)
                    self.stop_info = None
                    parsers = {}
                    clocks = {}
                    for sid in protocol.active_sensor_ids(info):
                        parsers[sid] = FifoParser(
                            info.acc_lsb_per_g, info.gyr_lsb_per_dps,
                        )
                        start_raw = info.start_sensor_time[sid]
                        clocks[sid] = SensorClock(
                            info.odr_hz, start_sensor_time=start_raw,
                        )
                    return Stream(info=info, parsers=parsers, clocks=clocks)
                continue
            self._pump_until(deadline)

    def read_packet(self, timeout: float = 2.0) -> protocol.Packet:
        deadline = time.monotonic() + timeout
        while True:
            pkt = protocol.take_packet(self._buf, self.stats)
            if pkt is not None:
                return pkt
            if time.monotonic() >= deadline:
                raise LinkTimeout("timeout waiting for data packet")
            self._pump_until(deadline)

    def _reset_sequence(self, start_seq: int) -> None:
        self._expected_seq = (start_seq + 1) & 0xFFFFFFFF
        self._accepted.clear()
        self._accepted_set.clear()
        self._accepted.append(start_seq)
        self._accepted_set.add(start_seq)

    def _remember_seq(self, seq: int) -> None:
        self._accepted.append(seq)
        self._accepted_set.add(seq)
        while len(self._accepted) > _LATE_WINDOW:
            old = self._accepted.popleft()
            self._accepted_set.discard(old)

    def _accept_seq(self, pkt: protocol.Packet) -> bool:
        """Filter duplicate packets and update lost/late counters."""
        if pkt.seq in self._accepted_set:
            self.stats.duplicates += 1
            return False
        if self._expected_seq is None:
            self._expected_seq = (pkt.seq + 1) & 0xFFFFFFFF
            self._remember_seq(pkt.seq)
            return True
        gap = (pkt.seq - self._expected_seq) & 0xFFFFFFFF
        if gap < _SEQ_HALF_RANGE:
            if gap:
                self.stats.lost += gap
            self._expected_seq = (pkt.seq + 1) & 0xFFFFFFFF
        else:
            # Опоздавший пакет из уже пройденного окна: принимаем, чтобы
            # не потерять данные; дубликаты отсечены выше.
            behind = (self._expected_seq - pkt.seq) & 0xFFFFFFFF
            if behind > _LATE_WINDOW:
                self.stats.duplicates += 1
                return False
            if self.stats.lost:
                self.stats.lost -= 1
        self._remember_seq(pkt.seq)
        return True

    def packets(self, timeout: float = 0.05, on_stall=None):
        """Yield packets (None on idle timeout), recovering after stalls."""
        last_packet = last_recover = time.monotonic()
        stalled = False
        while True:
            try:
                pkt = self.read_packet(timeout)
            except LinkTimeout:
                now = time.monotonic()
                if not stalled and now - last_packet > _STALL_S:
                    stalled = True
                    if on_stall is not None:
                        on_stall(True)
                if stalled and now - last_recover >= _RECOVER_INTERVAL_S:
                    self.recover()
                    last_recover = now
                yield None
                continue
            last_packet = time.monotonic()
            if stalled:
                stalled = False
                if on_stall is not None:
                    on_stall(False)
            if not self._accept_seq(pkt):
                continue
            if pkt.type == protocol.PKT_STOP:
                self.stop_info = protocol.parse_stop(pkt.payload)
                return
            yield pkt


def open_link(args) -> Link:
    """Create the selected link (USB serial by default, WiFi UDP with --wifi)."""
    if args.wifi:
        transport = UdpTransport(args.host, args.wifi_port)
    else:
        transport = SerialTransport(args.port, args.baud)
    return Link(transport)
