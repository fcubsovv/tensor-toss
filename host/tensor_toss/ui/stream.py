"""Background worker: device session and decoded sample batches for the GUI."""

from ..device.session import Session

_READ_TIMEOUT_S = 0.1
_STOP_TIMEOUT_S = 0.3


def stream_worker(args, set_cmd, out_queue, stop_event):
    try:
        with Session(args, set_cmd, stop_timeout=_STOP_TIMEOUT_S) as session:
            out_queue.put(("info", session.stream.info))

            def on_stall(stalled):
                out_queue.put((
                    "status",
                    "no data; reconnecting..." if stalled else None,
                ))

            for batch in session.batches(timeout=_READ_TIMEOUT_S, on_stall=on_stall):
                if stop_event.is_set():
                    break
                if batch is None:
                    continue
                sid, samples = batch
                samples = [
                    (t_us, s.acc, s.gyro) for t_us, s in samples
                    if s.acc is not None and s.gyro is not None
                ]
                if samples:
                    out_queue.put(("batch", sid, samples))
    except Exception as e:
        out_queue.put(("error", str(e)))
    finally:
        out_queue.put(("done", None))
