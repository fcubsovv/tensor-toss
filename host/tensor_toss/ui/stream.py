"""Background worker: link commands and decoded sample batches for the GUI."""

import time

from ..device import protocol
from ..device.link import LinkTimeout, open_link

_READ_TIMEOUT_S = 0.1
_WAIT_STATUS_S = 0.5
_RECOVER_INTERVAL_S = 0.5
_STOP_TIMEOUT_S = 0.3


def stream_worker(args, set_cmd, out_queue, stop_event):
    link = None
    try:
        link = open_link(args)
        if stop_event.is_set():
            return
        link.stop()
        if stop_event.is_set():
            return
        if set_cmd is not None:
            link.command(set_cmd)
        if stop_event.is_set():
            return
        stream = link.start_stream()
        out_queue.put(("info", stream.info))
        last_data = time.monotonic()
        last_recover = last_data
        waiting = False
        try:
            while not stop_event.is_set():
                try:
                    pkt = link.read_packet(timeout=_READ_TIMEOUT_S)
                except LinkTimeout:
                    now = time.monotonic()
                    if not waiting and now - last_data > _WAIT_STATUS_S:
                        out_queue.put(("status", "no data; reconnecting..."))
                        waiting = True
                    if waiting and now - last_recover >= _RECOVER_INTERVAL_S:
                        link.recover()
                        last_recover = now
                    continue
                last_data = time.monotonic()
                if waiting:
                    out_queue.put(("status", None))
                    waiting = False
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
        if link is not None:
            try:
                link.close()
            except Exception:
                pass
        out_queue.put(("done", None))
