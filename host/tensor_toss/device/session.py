"""One device recording session, shared by the CLI and GUI."""

from . import protocol
from .link import Link, open_link
from .transport import LinkError


class Session:
    """Context manager: open a link, start a stream, stop it on exit."""

    def __init__(self, args, set_cmd: str | None = None,
                 stop_timeout: float = 4.0):
        self.args = args
        self.set_cmd = set_cmd
        self.stop_timeout = stop_timeout
        self.link: Link | None = None
        self.stream = None
        self.stop_info: protocol.StopInfo | None = None
        self.stop_error: Exception | None = None

    def __enter__(self) -> "Session":
        link = self.link = open_link(self.args)
        try:
            link.stop()
            if self.set_cmd is not None:
                link.command(self.set_cmd)
            self.stream = link.start_stream()
        except BaseException:
            link.close()
            self.link = None
            raise
        return self

    def __exit__(self, *exc) -> None:
        if self.link is None:
            return
        try:
            if self.stream is not None and self.link.stop_info is None:
                try:
                    self.stop_info = self.link.stop(self.stop_timeout)
                except (LinkError, OSError) as e:
                    self.stop_error = e
            self.stop_info = self.stop_info or self.link.stop_info
        finally:
            self.link.close()

    def batches(self, timeout: float = 0.05, on_stall=None):
        """Yield (sensor, samples) batches, or None on idle timeouts."""
        for pkt in self.link.packets(timeout, on_stall):
            if pkt is None:
                yield None
            elif pkt.type == protocol.PKT_DATA:
                samples = self.stream.samples(pkt)
                if samples:
                    yield pkt.sensor, samples
