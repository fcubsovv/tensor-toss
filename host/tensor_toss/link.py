"""Serial link: port detection, text commands and binary packet stream."""

import time
from dataclasses import dataclass

import serial
import serial.tools.list_ports

from . import protocol
from .bmi160 import FifoParser, Sample

DEFAULT_BAUD = 921600
CH340_VID = 0x1A86


class LinkError(RuntimeError):
    pass


def find_port() -> str:
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        raise LinkError("no serial ports found")
    if len(ports) == 1:
        return ports[0].device
    ch340 = [p for p in ports if p.vid == CH340_VID]
    if len(ch340) == 1:
        return ch340[0].device
    listing = ", ".join(f"{p.device} ({p.description})" for p in ports)
    raise LinkError(f"multiple serial ports: {listing}; specify --port")


@dataclass
class Stream:
    info: protocol.StartInfo
    parsers: dict[int, FifoParser]

    def samples(self, pkt: protocol.Packet) -> list[tuple[float, Sample]]:
        """Decode one DATA packet into (timestamp_us, Sample) pairs."""
        parser = self.parsers.get(pkt.sensor)
        if parser is None:
            return []
        samples = parser.feed(pkt.payload)
        if not samples:
            return []
        dt_us = 1e6 / self.info.odr_hz
        n = len(samples)
        return [(pkt.t_end_us - (n - 1 - j) * dt_us, s) for j, s in enumerate(samples)]


class Link:
    def __init__(self, port: str | None = None, baud: int = DEFAULT_BAUD):
        self.port = port or find_port()
        self.ser = serial.Serial(self.port, baud, timeout=0.05)
        # ESP32 auto-reset boards hold the chip in reset while DTR/RTS are asserted.
        try:
            self.ser.dtr = False
            self.ser.rts = False
        except OSError:
            pass
        self._buf = bytearray()
        self.stats = protocol.StreamStats()

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()

    def __enter__(self) -> "Link":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _pump(self) -> None:
        n = self.ser.in_waiting
        if n:
            self._buf.extend(self.ser.read(n))
        else:
            chunk = self.ser.read(1)
            if chunk:
                self._buf.extend(chunk)

    def _write_line(self, text: str) -> None:
        self.ser.write((text + "\n").encode())

    def _read_line_until(self, deadline: float) -> str:
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                raw = bytes(self._buf[:idx])
                del self._buf[:idx + 1]
                return raw.decode("utf-8", "replace").strip()
            if time.monotonic() >= deadline:
                raise LinkError("timeout waiting for device response")
            self._pump()

    def _handle_text(self, deadline: float) -> str | None:
        """Consume one text line if the buffer starts with a text response."""
        if not self._buf or self._buf[0] not in b"#OE":
            return None
        line = self._read_line_until(deadline)
        if line.startswith("ERR"):
            raise LinkError(line[3:].strip() or "device error")
        return line

    def command(self, cmd: str, timeout: float = 2.0) -> str:
        self._write_line(cmd)
        deadline = time.monotonic() + timeout
        while True:
            line = self._handle_text(deadline)
            if line is None:
                if time.monotonic() >= deadline:
                    raise LinkError("timeout waiting for device response")
                self._pump()
                continue
            if line.startswith("OK"):
                return line[2:].strip()

    def stop(self, timeout: float = 4.0) -> protocol.StopInfo | None:
        """Stop recording; works both when idle and when streaming."""
        self._write_line("stop")
        deadline = time.monotonic() + timeout
        saw_binary = False
        while True:
            line = self._handle_text(deadline)
            if line is not None:
                if line.startswith("OK"):
                    return None
                if line.startswith("# ready"):
                    # The port may have reset the board; resend stop after it boots.
                    self._write_line("stop")
                continue
            if self._buf and self._buf[0] == protocol.MAGIC_BYTES[0]:
                pkt = protocol.take_packet(self._buf, self.stats)
                if pkt is not None:
                    saw_binary = True
                    if pkt.type == protocol.PKT_STOP:
                        line = self._read_line_until(deadline)
                        if line.startswith("ERR"):
                            raise LinkError(line[3:].strip() or "device error")
                        return protocol.parse_stop(pkt.payload)
                    continue
            if self._buf and self._buf[0] not in b"#OE" and self._buf[0] != protocol.MAGIC_BYTES[0]:
                protocol.take_packet(self._buf, self.stats)
            if time.monotonic() >= deadline:
                hint = "old firmware?" if saw_binary else "check port, baud and that firmware is flashed"
                raise LinkError(f"timeout waiting for stop ({hint})")
            self._pump()

    def start_stream(self, timeout: float = 3.0) -> Stream:
        self._write_line("start")
        deadline = time.monotonic() + timeout
        while True:
            line = self._handle_text(deadline)
            if line is not None:
                continue
            pkt = protocol.take_packet(self._buf, self.stats)
            if pkt is not None:
                if pkt.type == protocol.PKT_START:
                    info = protocol.parse_start(pkt.payload)
                    parsers = {
                        i: FifoParser(i, info.acc_lsb_per_g, info.gyr_lsb_per_dps)
                        for i in range(info.sensor_count)
                    }
                    return Stream(info=info, parsers=parsers)
                continue
            if time.monotonic() >= deadline:
                raise LinkError("timeout waiting for START packet")
            self._pump()

    def read_packet(self, timeout: float = 2.0) -> protocol.Packet:
        deadline = time.monotonic() + timeout
        while True:
            pkt = protocol.take_packet(self._buf, self.stats)
            if pkt is not None:
                return pkt
            if time.monotonic() >= deadline:
                raise LinkError("timeout waiting for data packet")
            self._pump()
