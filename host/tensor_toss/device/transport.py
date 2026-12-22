"""Raw transports for the device link: USB serial or WiFi UDP."""

import select
import socket
import time

import serial
import serial.tools.list_ports

DEFAULT_BAUD = 921600
DEFAULT_UDP_PORT = 44444
CH340_VID = 0x1A86
_DISCOVER_REPLY = b"OK tensor-toss"
_DISCOVER_INTERVAL_S = 0.5


class LinkError(RuntimeError):
    pass


class LinkTimeout(LinkError):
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


class Transport:
    description = ""

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read(self, timeout: float) -> bytes:
        raise NotImplementedError

    def recover(self) -> bool:
        """Best-effort transport recovery after missing data; True if attempted."""
        return False

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class SerialTransport(Transport):
    def __init__(self, port: str | None = None, baud: int = DEFAULT_BAUD):
        self.port = port or find_port()
        self.baud = baud
        self.ser = serial.Serial(self.port, baud, timeout=0.05)
        # ESP32 auto-reset boards hold the chip in reset while DTR/RTS are asserted.
        try:
            self.ser.dtr = False
            self.ser.rts = False
        except OSError:
            pass
        self.description = f"{self.port} @ {self.baud}"

    def write(self, data: bytes) -> None:
        self.ser.write(data)

    def read(self, timeout: float) -> bytes:
        n = self.ser.in_waiting
        if n:
            return self.ser.read(n)
        self.ser.timeout = max(0.0, timeout)
        return self.ser.read(1)

    def flush(self) -> None:
        self.ser.flush()

    def close(self) -> None:
        if self.ser.is_open:
            self.ser.close()


class UdpTransport(Transport):
    def __init__(self, host: str | None = None, port: int = DEFAULT_UDP_PORT,
                 discovery_timeout: float = 2.0):
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.sock.bind(("", 0))
        try:
            if host:
                self._set_peer(socket.gethostbyname(host))
            else:
                self._discover(port, discovery_timeout)
        except Exception:
            self.sock.close()
            raise

    def _set_peer(self, ip: str) -> None:
        self.peer = (ip, self.port)
        self.description = f"udp {self.peer[0]}:{self.peer[1]}"

    def _discover(self, port: int, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        next_send = 0.0
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise LinkError("no ESP32 found on WiFi (use --host IP)")
            if now >= next_send:
                try:
                    self.sock.sendto(b"discover\n", ("255.255.255.255", port))
                except OSError as e:
                    raise LinkError(f"cannot send WiFi discovery: {e}")
                next_send = now + _DISCOVER_INTERVAL_S
            wait = min(0.1, max(0.0, deadline - now))
            ready, _, _ = select.select([self.sock], [], [], wait)
            if not ready:
                continue
            data, addr = self.sock.recvfrom(2048)
            if data.startswith(_DISCOVER_REPLY):
                self._set_peer(addr[0])
                return

    def recover(self) -> bool:
        """Ask the ESP32 to refresh its peer address and update ours on reply."""
        sent = False
        for addr in (("255.255.255.255", self.port), self.peer):
            try:
                self.sock.sendto(b"discover\n", addr)
                sent = True
            except OSError:
                pass
        return sent

    def write(self, data: bytes) -> None:
        self.sock.sendto(data, self.peer)

    def read(self, timeout: float) -> bytes:
        ready, _, _ = select.select([self.sock], [], [], max(0.0, timeout))
        if not ready:
            return b""
        data, addr = self.sock.recvfrom(65535)
        if addr[1] != self.port:
            return b""
        if data.startswith(_DISCOVER_REPLY):
            if addr[0] != self.peer[0]:
                self._set_peer(addr[0])
            return b""
        # The ESP32 may get a new DHCP address after reconnecting.
        if addr[0] != self.peer[0]:
            self._set_peer(addr[0])
        return data

    def close(self) -> None:
        self.sock.close()
