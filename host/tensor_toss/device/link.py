"""Device link: text commands and binary packet stream over a transport."""

import struct
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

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
_DUMP_RETRY_S = 0.25
_DUMP_TIMEOUT_S = 8.0
# How many old sequence numbers we still accept as late (non-duplicate) packets.
_LATE_WINDOW = 4096
_SEQ_HALF_RANGE = 1 << 31


@dataclass(frozen=True)
class SaveStarted:
    """Отчёт ESP32 о старте локальной записи во flash."""

    file: str
    seconds: int


@dataclass(frozen=True)
class SaveStatus:
    """Состояние локальной записи во flash; elapsed_ms — текущее или последнее."""

    saving: bool
    file: str
    bytes: int
    elapsed_ms: int
    dropped: int | None = None
    failed: bool = False


@dataclass(frozen=True)
class SaveResult:
    """Итог завершённой локальной записи (по stop или авто-остановке)."""

    file: str
    bytes: int
    duration_ms: int
    dropped: int | None = None
    enqueued: int | None = None


def _parse_reply_fields(reply: str) -> dict[str, str]:
    """Разобрать ответ вида `prefix key=value ...` в словарь key -> value."""
    fields: dict[str, str] = {}
    for token in reply.split():
        key, sep, value = token.partition("=")
        if sep:
            fields[key] = value
    return fields


def _parse_int(fields: dict[str, str], key: str, *, required: bool = True) -> int | None:
    text = fields.get(key)
    if text is None or text == "":
        if required:
            raise LinkError(f"missing {key} in device reply")
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise LinkError(f"bad {key}={text!r} in device reply") from exc


@dataclass
class Stream:
    info: protocol.StartInfo
    parsers: dict[int, FifoParser]
    clocks: dict[int, SensorClock] = field(default_factory=dict)

    @classmethod
    def from_info(cls, info: protocol.StartInfo) -> "Stream":
        """Create parsers/clock state for one START packet."""
        parsers = {
            sid: FifoParser(info.acc_lsb_per_g, info.gyr_lsb_per_dps)
            for sid in protocol.active_sensor_ids(info)
        }
        return cls(info=info, parsers=parsers)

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


class SequenceFilter:
    """Filter duplicate packets and count losses/late arrivals by seq."""

    def __init__(self, stats: protocol.StreamStats):
        self.stats = stats
        self._expected_seq: int | None = None
        self._accepted: deque[int] = deque()
        self._accepted_set: set[int] = set()

    def reset(self, start_seq: int) -> None:
        self._expected_seq = (start_seq + 1) & 0xFFFFFFFF
        self._accepted.clear()
        self._accepted_set.clear()
        self._accepted.append(start_seq)
        self._accepted_set.add(start_seq)

    def _remember(self, seq: int) -> None:
        self._accepted.append(seq)
        self._accepted_set.add(seq)
        while len(self._accepted) > _LATE_WINDOW:
            old = self._accepted.popleft()
            self._accepted_set.discard(old)

    def accept(self, pkt: protocol.Packet) -> bool:
        if pkt.seq in self._accepted_set:
            self.stats.duplicates += 1
            return False
        if self._expected_seq is None:
            self._expected_seq = (pkt.seq + 1) & 0xFFFFFFFF
            self._remember(pkt.seq)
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
        self._remember(pkt.seq)
        return True


class Link:
    def __init__(self, transport: Transport):
        self.transport = transport
        self.description = transport.description
        self._buf = bytearray()
        self.stats = protocol.StreamStats()
        self._seq = SequenceFilter(self.stats)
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
                if self._buf and self._buf[0] not in b"#OE":
                    # Discard stray binary packets/noise while waiting for text.
                    protocol.take_packet(self._buf, self.stats)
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
                    self._seq.reset(pkt.seq)
                    self.stop_info = None
                    return Stream.from_info(info)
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
            if not self._seq.accept(pkt):
                continue
            if pkt.type == protocol.PKT_STOP:
                self.stop_info = protocol.parse_stop(pkt.payload)
                return
            yield pkt

    def save_start(self, seconds: int | None = None, *,
                   timeout: float = 3.0) -> SaveStarted:
        """Trigger a local flash recording over the current link (USB or WiFi)."""
        cmd = "save start" if seconds is None else f"save start {int(seconds)}"
        reply = self.command(cmd, timeout)
        fields = _parse_reply_fields(reply)
        file = fields.get("file", "")
        sec = _parse_int(fields, "seconds")
        if not file or sec is None:
            raise LinkError(f"bad save start reply: {reply}")
        return SaveStarted(file=file, seconds=sec)

    def save_stop(self, *, timeout: float = 4.0) -> SaveResult:
        """Stop the active local flash recording and parse its summary."""
        reply = self.command("save stop", timeout)
        fields = _parse_reply_fields(reply)
        file = fields.get("file", "")
        size = _parse_int(fields, "bytes")
        duration = _parse_int(fields, "duration_ms")
        if not file or size is None or duration is None:
            raise LinkError(f"bad save stop reply: {reply}")
        return SaveResult(
            file=file,
            bytes=size,
            duration_ms=duration,
            dropped=_parse_int(fields, "dropped", required=False),
            enqueued=_parse_int(fields, "enqueued", required=False),
        )

    def save_status(self, *, timeout: float = 2.0) -> SaveStatus:
        """Read local flash recording state while keeping the link open."""
        reply = self.command("save status", timeout)
        fields = _parse_reply_fields(reply)
        saving_text = fields.get("saving")
        failed_text = fields.get("failed", "0")
        if saving_text not in ("0", "1") or failed_text not in ("0", "1"):
            raise LinkError(f"bad save status reply: {reply}")
        size = _parse_int(fields, "bytes")
        elapsed = _parse_int(fields, "elapsed_ms")
        if size is None or elapsed is None:
            raise LinkError(f"bad save status reply: {reply}")
        return SaveStatus(
            saving=saving_text == "1",
            file=fields.get("file", ""),
            bytes=size,
            elapsed_ms=elapsed,
            dropped=_parse_int(fields, "dropped", required=False),
            failed=failed_text == "1",
        )

    def files(self, timeout: float = 2.0) -> tuple[int, dict[str, int]]:
        """Return (free_bytes, {name: size}) for recordings stored on ESP32."""
        reply = self.command("files", timeout)
        free = 0
        files: dict[str, int] = {}
        for token in reply.split():
            if token.startswith("free="):
                try:
                    free = int(token[5:])
                except ValueError:
                    pass
            elif token.startswith("files="):
                for item in token[6:].split(","):
                    if not item:
                        continue
                    name, sep, size = item.rpartition(":")
                    if sep and name and size.isdigit():
                        files[name] = int(size)
        return free, files

    def remove(self, name: str, timeout: float = 2.0) -> None:
        """Delete one stored flash recording on the device."""
        self.command(f"remove {name}", timeout)

    def _dump_chunk(self, name: str, offset: int, length: int,
                    timeout: float) -> bytes:
        cmd = f"dump {name} {offset} {length}"
        deadline = time.monotonic() + timeout
        next_send = 0.0
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise LinkTimeout(f"timeout downloading {name} at {offset}")
            if now >= next_send:
                self._write_line(cmd)
                next_send = now + _DUMP_RETRY_S
            while self._buf and self._buf[0] in b"#OE":
                line = self._read_line_until(deadline)
                if line.startswith("ERR"):
                    raise LinkError(line[3:].strip() or "device error")
            if self._buf:
                pkt = protocol.take_packet(self._buf, self.stats)
                if pkt is not None:
                    if pkt.type != protocol.PKT_FILE_DUMP:
                        continue
                    if len(pkt.payload) < 4:
                        continue
                    got_offset = struct.unpack_from("<I", pkt.payload, 0)[0]
                    if got_offset != (offset & 0xFFFFFFFF) or pkt.seq != got_offset:
                        continue
                    return pkt.payload[4:]
            self._pump_until(min(deadline, next_send))

    def download(self, name: str, dest: str | Path, *,
                 timeout: float = _DUMP_TIMEOUT_S, progress=None) -> int:
        """Download one flash recording (chunked FILE_DUMP packets) to dest."""
        _, files = self.files()
        if name not in files:
            raise LinkError(f"no such recording on device: {name}")
        size = files[name]
        dest = Path(dest)
        written = 0
        with dest.open("wb") as out:
            while written < size:
                length = min(protocol.DUMP_MAX_CHUNK, size - written)
                data = self._dump_chunk(name, written, length, timeout)
                if not (1 <= len(data) <= length):
                    raise LinkError(
                        f"bad chunk length {len(data)} at {written}/{size}"
                    )
                if len(data) != length and written + len(data) != size:
                    raise LinkError(
                        f"short chunk {len(data)}/{length} at {written}/{size}"
                    )
                out.write(data)
                written += len(data)
                if progress is not None:
                    progress(written, size)
        return size


def open_link(args) -> Link:
    """Create the selected link (USB serial by default, WiFi UDP with --wifi)."""
    if args.wifi:
        transport = UdpTransport(args.host, args.wifi_port)
    else:
        transport = SerialTransport(args.port, args.baud)
    return Link(transport)
