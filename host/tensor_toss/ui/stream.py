"""Background worker: link commands and decoded sample batches for the GUI."""

import time

from ..device import protocol
from ..device.link import LinkError, LinkTimeout, open_link

_NO_DATA_TIMEOUT_S = 2.0
_STOP_TIMEOUT_S = 1.5


def stream_worker(args, set_cmd, out_queue, stop_event):
    try:
        with open_link(args) as link:
            link.stop()
            if set_cmd is not None:
                link.command(set_cmd)
            stream = link.start_stream()
            out_queue.put(("info", stream.info))
            last_data = time.monotonic()
            try:
                while not stop_event.is_set():
                    try:
                        pkt = link.read_packet(timeout=0.2)
                    except LinkTimeout:
                        if stop_event.is_set():
                            break
                        if time.monotonic() - last_data > _NO_DATA_TIMEOUT_S:
                            raise LinkError("no data from device")
                        continue
                    last_data = time.monotonic()
                    if pkt.type == protocol.PKT_DATA:
                        samples = stream.samples(pkt)
                        if samples:
                            out_queue.put((
                                "batch",
                                pkt.sensor,
                                [(t_us, s.acc, s.gyro) for t_us, s in samples
                                 if s.acc is not None and s.gyro is not None],
                            ))
                    elif pkt.type == protocol.PKT_STOP:
                        break
            finally:
                try:
                    link.stop(timeout=_STOP_TIMEOUT_S)
                except Exception:
                    pass
    except Exception as e:
        out_queue.put(("error", str(e)))
    finally:
        out_queue.put(("done", None))
