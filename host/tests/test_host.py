"""Host-layer checks: wire format, timing, sequence filtering, experiment flow.

Run from repository root:
    PYTHONPATH=host:. python3 host/tests/test_host.py
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body import Flight, load_host_csv, simulate_flight, write_host_csv
from body.core.constants import STANDARD_GRAVITY
from tensor_toss import live
from tensor_toss.device import protocol
from tensor_toss.device.bmi160 import FifoParser
from tensor_toss.device.link import Link, SequenceFilter, Stream
from tensor_toss.device.offline import RecordingState, iter_recording
from tensor_toss.device.timing import SENSOR_TIME_TICK_US, SensorClock
from tensor_toss.device.transport import LinkError, Transport
from tensor_toss.experiment import Experiment, ExperimentConfig
from tensor_toss.experiment.importer import import_recording
from tensor_toss.experiment.replay_report import (
    build_replay_report,
    write_replay_report,
)
from tensor_toss.experiment.window_report import (
    build_window_report,
    load_window_config,
    write_window_report,
)
from tensor_toss.model.attitude import AttitudeEstimator
from tensor_toss.ui.passport_view import passport_summary_lines
from tensor_toss.ui.pendulum_view import PendulumData, pendulum_summary_lines
from tensor_toss.ui.playback import (
    PlaybackData,
    analytic_offset,
    ellipsoid_semi_axes,
    trajectory_window_indices,
)
from tensor_toss.ui.report_view import load_view_report
from tensor_toss.ui.viewer3d import Camera


class _DummyTransport(Transport):
    description = "dummy"

    def write(self, data: bytes) -> None:
        pass

    def read(self, timeout: float) -> bytes:
        return b""

    def close(self) -> None:
        pass


def _start_info(mask: int, count: int) -> protocol.StartInfo:
    return protocol.StartInfo(
        sensor_count=count,
        sensor_mask=mask,
        acc_range=0x0C,
        gyr_range=0x00,
        acc_filter=0x02,
        gyr_filter=0x02,
        fifo_time=False,
        acc_lsb_per_g=2048.0,
        gyr_lsb_per_dps=16.4,
        odr_hz=800.0,
        start_sensor_time=(0, 0, 0),
    )


def test_protocol_mask():
    payload = struct.pack(
        protocol.START_FMT,
        2, 0x0A, 0x0C, 0x00, 0x02, 0x02, 0, 0b101,
        2048.0, 16.4, 800.0, 10, 20, 30,
    )
    info = protocol.parse_start(payload)
    assert info.sensor_count == 2
    assert info.sensor_mask == 0b101
    assert protocol.active_sensor_ids(info) == (0, 2)
    assert info.start_sensor_time == (10, 20, 30)
    # Old firmware with reserved=0 falls back to contiguous ids.
    old = struct.pack(
        protocol.START_FMT,
        2, 0x0A, 0x0C, 0x00, 0x02, 0x02, 0, 0,
        2048.0, 16.4, 800.0, 0, 0, 0,
    )
    assert protocol.active_sensor_ids(protocol.parse_start(old)) == (0, 1)


def test_sensor_clock():
    clock = SensorClock(800.0)
    raw = 0
    anchor = 1_000_000.0
    previous_last = None
    for _ in range(5):
        raw += 512
        anchor += 20_000.0
        times = clock.sample_times_us(raw, 16, anchor)
        assert len(times) == 16
        assert np.all(np.diff(times) > 0)
        assert abs(times[-1] - anchor) < 1e-6
        if previous_last is not None:
            assert abs((times[-1] - previous_last) - 20_000.0) < 1.0
        previous_last = times[-1]

    # Late packet must not corrupt unwrapped state.
    late = clock.sample_times_us(raw - 512, 16, anchor - 20_000.0)
    assert abs(late[-1] - (anchor - 20_000.0)) < 1.0
    forward = clock.sample_times_us(raw + 512, 16, anchor + 20_000.0)
    assert abs(forward[-1] - (anchor + 20_000.0)) < 1.0

    # 24-bit wrap.
    wrapped = SensorClock(800.0)
    wrapped.sample_times_us((1 << 24) - 100, 4, 1_000_000.0)
    after = wrapped.sample_times_us(100, 4, 1_010_000.0)
    assert abs(after[-1] - 1_010_000.0) < 1.0
    assert after[0] > 1_000_000.0


def test_sensor_clock_outliers():
    clock = SensorClock(800.0)
    raw = 10_000
    anchor = 1_000_000.0
    last_anchor = anchor
    for _ in range(40):
        raw = (raw + 512) & 0xFFFFFF
        anchor += 20_000.0
        last_anchor = clock.sample_times_us(raw, 16, anchor)[-1]
    assert abs(clock._slope - SENSOR_TIME_TICK_US) < 1e-6

    # Torn SENSORTIME read (+65536 ticks) must not poison slope or timestamps.
    true_raw = (raw + 512) & 0xFFFFFF
    anchor += 20_000.0
    bad = (true_raw + 65536) & 0xFFFFFF
    times = clock.sample_times_us(bad, 16, anchor)
    assert abs(times[-1] - anchor) < 1e-6
    assert clock.outliers == 1
    raw = true_raw

    # Next valid packet re-locks and keeps the nominal slope.
    raw = (raw + 512) & 0xFFFFFF
    anchor += 20_000.0
    times = clock.sample_times_us(raw, 16, anchor)
    assert abs(times[-1] - anchor) < 1.0
    assert abs(clock._slope - SENSOR_TIME_TICK_US) < 1e-3
    assert abs((times[-1] - last_anchor) - 40_000.0) < 2.0
    last_anchor = times[-1]

    # Stale/duplicate timestamp falls back to esp_timer, next good advances.
    anchor += 20_000.0
    stale = clock.sample_times_us(raw, 16, anchor)
    assert abs(stale[-1] - anchor) < 1e-6
    assert clock.outliers == 2
    raw = (raw + 512) & 0xFFFFFF
    anchor += 20_000.0
    good = clock.sample_times_us(raw, 16, anchor)
    assert abs(good[-1] - anchor) < 1.0

    # A real counter reset (consistent new scale) resynchronizes.
    raw = 2_000_000
    for k in range(3):
        anchor += 20_000.0
        raw += 512
        times = clock.sample_times_us(raw, 16, anchor)
    assert abs(times[-1] - anchor) < 1e-6
    anchor += 20_000.0
    raw += 512
    resynced = clock.sample_times_us(raw, 16, anchor)
    assert abs(resynced[-1] - anchor) < 1.0
    assert abs((resynced[-1] - times[-1]) - 20_000.0) < 2.0


def test_sensor_clock_real_torn_pattern():
    """Every 17th packet has SENSORTIME read 256 ticks early (as in real logs)."""
    clock = SensorClock(800.0)
    raw = 5_000_000
    anchor = 2_000_000.0
    previous = None
    outliers = 0
    for k in range(17 * 20):
        true_raw = (raw + k * 512) & 0xFFFFFF
        t_anchor = anchor + k * 20_000.0
        if k % 17 == 16:
            reported = (true_raw - 256) & 0xFFFFFF
            outliers += 1
        else:
            reported = true_raw
        times = clock.sample_times_us(reported, 16, t_anchor)
        assert np.all(np.diff(times) > 0)
        latest = times[-1]
        if k % 17 == 16:
            assert abs(latest - t_anchor) < 1e-6
        else:
            assert abs(latest - t_anchor) < 1.0
        if previous is not None:
            assert 19000.0 < latest - previous < 21000.0, (k, latest - previous)
        previous = latest
    assert clock.outliers == outliers
    assert abs(clock._slope - SENSOR_TIME_TICK_US) < 1e-3


def test_sensor_clock_backward_reset():
    clock = SensorClock(800.0)
    raw = 5_000_000
    anchor = 1_000_000.0
    for k in range(100):
        anchor += 20_000.0
        clock.sample_times_us((raw + k * 512) & 0xFFFFFF, 16, anchor)
    # Sensor SENSORTIME restarted low and keeps advancing at the same ODR.
    clock_base = 100_000
    previous = anchor
    for k in range(8):
        anchor += 20_000.0
        times = clock.sample_times_us(
            (clock_base + k * 512) & 0xFFFFFF, 16, anchor,
        )
        latest = times[-1]
        assert abs(latest - anchor) < 1.0, k
        assert 19000.0 < latest - previous < 21000.0, k
        previous = latest
    assert clock.outliers >= 3


def test_attitude_time_guard():
    est = AttitudeEstimator(800.0)
    acc = (0.0, 0.0, 9.80665)
    gyro = (0.0, 0.0, 0.0)
    t = 0
    for _ in range(600):
        est.update(t, acc, gyro)
        t += 1250
    assert est.calibrate()

    # One huge forward timestamp jump must not rotate the quaternion.
    t_big = t + 100_000_000
    est.update(t_big, acc, (0.0, 0.0, 1.0))
    q = est.q
    norm = (q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z) ** 0.5
    assert abs(norm - 1.0) < 1e-9
    assert abs(q.w) > 0.999999
    # Returning to the normal timeline must recover instead of freezing.
    est.update(t, acc, gyro)
    t += 1250
    est.update(t, acc, gyro)
    assert est._prev_t_us == float(t)


def _packet_bytes(ptype: int, sensor: int, seq: int, t0: int, t1: int,
                  sensor_time: int, payload: bytes = b"") -> bytes:
    header = struct.pack(
        protocol.HEADER_FMT, protocol.MAGIC, ptype, sensor, seq, t0, t1,
        sensor_time, len(payload), 0,
    )
    body = header + payload
    return body + struct.pack("<H", protocol.crc16(body))


def _make_recording(n_packets: int = 5) -> bytes:
    info = protocol.StartInfo(
        sensor_count=2, sensor_mask=0b101, acc_range=0x0C, gyr_range=0x00,
        acc_filter=0x02, gyr_filter=0x02, fifo_time=False,
        acc_lsb_per_g=2048.0, gyr_lsb_per_dps=16.4, odr_hz=800.0,
        start_sensor_time=(0, 0, 0),
    )
    start_payload = struct.pack(
        protocol.START_FMT, 2, 0x0B, 0x0C, 0x00, 0x02, 0x02, 0, 0b101,
        2048.0, 16.4, 800.0, 0, 0, 0,
    )
    frame = struct.pack("<B6h", 0x8C, 0, 0, 0, 0, 0, 2048) * 16
    chunks = [_packet_bytes(protocol.PKT_START, protocol.SENSOR_NONE, 0,
                            0, 0, 0, start_payload)]
    seq = 1
    raw0 = 50_000
    raw2 = 70_000
    for k in range(n_packets):
        anchor = 1_000_000 + k * 20_000
        for sid, raw in ((0, raw0), (2, raw2)):
            chunks.append(_packet_bytes(
                protocol.PKT_DATA, sid, seq, anchor, anchor + 100,
                (raw + k * 512) & 0xFFFFFF, frame,
            ))
            seq += 1
    stop_payload = struct.pack(
        protocol.STOP_FMT, seq, 0, n_packets * 20_000,
    )
    chunks.append(_packet_bytes(
        protocol.PKT_STOP, protocol.SENSOR_NONE, seq,
        n_packets * 20_000, n_packets * 20_000, 0, stop_payload,
    ))
    return b"".join(chunks)


def test_recording_import():
    data = _make_recording()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        binary = tmp_path / "rec_001.bin"
        binary.write_bytes(data)
        state = RecordingState()
        events = list(iter_recording(binary, state))
        assert state.info is not None
        assert state.stop_info is not None
        assert protocol.active_sensor_ids(state.info) == (0, 2)
        assert state.packets == 2 * 5 + 2
        batches = [e for e in events if e[0] == "batch"]
        assert len(batches) == 10
        assert sum(len(e[2]) for e in batches) == 160
        times = [t for e in batches if e[1] == 0 for t, _ in e[2]]
        assert len(times) == 80
        assert np.all(np.diff(times) > 0)
        assert abs(np.median(np.diff(times)) - 1250.0) < 2.0

        result = import_recording(
            binary, reports_dir=tmp_path / "reports", body_id="B",
            source_kind="flash", source_name="rec_001.bin",
        )
        assert result.samples == 160
        assert abs(result.duration_s - 0.1) < 1e-9
        session = result.session_dir
        for name in ("raw.csv", "events.jsonl", "session.json",
                     "summary.json", "summary.md", "source.bin"):
            assert (session / name).is_file(), name
        assert (session / "source.bin").read_bytes() == data
        raw_rows = (session / "raw.csv").read_text().strip().splitlines()
        assert len(raw_rows) == 161
        import json
        meta = json.loads((session / "session.json").read_text())
        assert meta["source"]["kind"] == "flash"
        assert meta["source"]["name"] == "rec_001.bin"
        flight = load_host_csv(str(session / "raw.csv"))
        assert flight.n_sensors == 2
        assert flight.sensor_ids == (0, 2)


def test_flash_download():
    class FlashTransport(Transport):
        description = "fake-flash"

        def __init__(self, files):
            self.files = files
            self.rx = bytearray()
            self.cmd = bytearray()
            self.dropped = False

        def write(self, data: bytes) -> None:
            self.cmd.extend(data)
            while b"\n" in self.cmd:
                idx = self.cmd.index(b"\n")
                line = bytes(self.cmd[:idx]).decode().strip()
                del self.cmd[:idx + 1]
                if line == "files":
                    body = ",".join(f"{n}:{len(d)}" for n, d in self.files.items())
                    self.rx.extend(f"OK free=1234 files={body}\n".encode())
                elif line.startswith("dump "):
                    _, name, off, length = line.split()
                    offset, length = int(off), int(length)
                    file = self.files[name]
                    if offset == 0 and not self.dropped:
                        self.dropped = True  # simulate one lost response
                        continue
                    chunk = file[offset:offset + length]
                    payload = struct.pack("<I", offset) + chunk
                    self.rx.extend(_packet_bytes(
                        protocol.PKT_FILE_DUMP, protocol.SENSOR_NONE, offset,
                        0, 0, 0, payload,
                    ))
                elif line == "stop":
                    self.rx.extend(b"OK\n")

        def read(self, timeout: float) -> bytes:
            if not self.rx:
                time.sleep(min(max(timeout, 0.0), 0.001))
                return b""
            data = bytes(self.rx)
            self.rx.clear()
            return data

    payload = _make_recording(2)
    link = Link(FlashTransport({"rec_001.bin": payload}))
    free, files = link.files()
    assert free == 1234
    assert files == {"rec_001.bin": len(payload)}
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "download.bin"
        got = link.download("rec_001.bin", dest)
        assert got == len(payload)
        assert dest.read_bytes() == payload
    try:
        link.download("missing.bin", Path(tempfile.gettempdir()) / "unused.bin")
        assert False, "missing file should fail"
    except LinkError:
        pass


class _FlashDeviceTransport(Transport):
    """Stateful fake ESP32 for save/files/remove/dump and live start/stop."""

    description = "fake-device"

    def __init__(self, files=None):
        self.files = dict(files or {})
        self.rx = bytearray()
        self.cmd = bytearray()
        self.streaming = False
        self.saving = False
        self.failed = False
        self.current = ""
        self.nbytes = 0
        self.auto_finish_polls = None
        self.status_polls = 0
        self.next_id = 1 + max(
            (int(n[4:7]) for n in self.files if n.startswith("rec_")),
            default=0,
        )

    def _ok(self, text=""):
        self.rx.extend(f"OK {text}\n".encode())

    def _err(self, text):
        self.rx.extend(f"ERR {text}\n".encode())

    def _start_payload(self):
        return struct.pack(
            protocol.START_FMT, 2, 0x0B, 0x0C, 0x00, 0x02, 0x02, 0,
            0b11, 2048.0, 16.4, 800.0, 0, 0, 0,
        )

    def write(self, data: bytes) -> None:
        self.cmd.extend(data)
        while b"\n" in self.cmd:
            idx = self.cmd.index(b"\n")
            line = bytes(self.cmd[:idx]).decode().strip()
            del self.cmd[:idx + 1]
            self._handle(line)

    def _handle(self, line: str) -> None:
        if line == "start":
            if self.saving or self.streaming:
                self._err("busy")
                return
            self.streaming = True
            self.rx.extend(_packet_bytes(
                protocol.PKT_START, protocol.SENSOR_NONE, 0, 0, 0, 0,
                self._start_payload(),
            ))
        elif line == "stop":
            if self.streaming:
                self.streaming = False
                stop = struct.pack(protocol.STOP_FMT, 0, 0, 0)
                self.rx.extend(_packet_bytes(
                    protocol.PKT_STOP, protocol.SENSOR_NONE, 1, 0, 0, 0, stop,
                ))
            if self.saving:
                self._finish_save()
            self._ok()
        elif line.startswith("save start"):
            if self.saving or self.streaming:
                self._err("busy")
                return
            seconds = int(line.split()[2]) if len(line.split()) > 2 else 30
            self.saving = True
            self.failed = False
            self.status_polls = 0
            self.current = f"rec_{self.next_id:03d}.bin"
            self.next_id += 1
            self.nbytes = 0
            self._ok(f"save started file={self.current} seconds={seconds}")
        elif line == "save status":
            if self.saving and self.auto_finish_polls is not None:
                self.status_polls += 1
                if self.status_polls >= self.auto_finish_polls:
                    self._finish_save()
            state = "1" if self.saving else "0"
            elapsed = 500 if self.saving else 1000
            self._ok(
                f"saving={state} file={self.current} bytes={self.nbytes} "
                f"elapsed_ms={elapsed} failed={int(self.failed)} dropped=0"
            )
        elif line == "save stop":
            if not self.saving:
                self._err("not saving")
                return
            self._finish_save()
            self._ok(
                f"saved file={self.current} bytes={self.nbytes} "
                f"duration_ms=1000 dropped=0 enqueued=7"
            )
        elif line == "files":
            body = ",".join(
                f"{name}:{len(data)}" for name, data in self.files.items()
            )
            self._ok(f"free=4096 files={body}")
        elif line.startswith("remove "):
            name = line.split()[1]
            if name not in self.files:
                self._err("not found")
                return
            del self.files[name]
            self._ok()
        elif line.startswith("dump "):
            _, name, off, length = line.split()
            offset, length = int(off), int(length)
            if self.streaming or self.saving:
                self._err("busy")
                return
            if name not in self.files:
                self._err("not found")
                return
            payload = struct.pack("<I", offset) + \
                self.files[name][offset:offset + length]
            self.rx.extend(_packet_bytes(
                protocol.PKT_FILE_DUMP, protocol.SENSOR_NONE, offset,
                0, 0, 0, payload,
            ))
        else:
            self._err("unknown command")

    def _finish_save(self) -> None:
        self.saving = False
        self.nbytes = 900
        self.files[self.current] = b"x" * self.nbytes

    def finish_save(self) -> None:
        self._finish_save()

    def read(self, timeout: float) -> bytes:
        if not self.rx:
            time.sleep(min(max(timeout, 0.0), 0.01))
            return b""
        data = bytes(self.rx)
        self.rx.clear()
        return data

    def close(self) -> None:
        pass


def test_flash_link_commands():
    transport = _FlashDeviceTransport()
    link = Link(transport)
    started = link.save_start(5)
    assert started.file == "rec_001.bin" and started.seconds == 5
    status = link.save_status()
    assert status.saving and status.file == "rec_001.bin"
    assert not status.failed
    transport.finish_save()
    status = link.save_status()
    assert not status.saving
    assert status.file == "rec_001.bin" and status.bytes == 900
    assert status.elapsed_ms == 1000 and not status.failed

    started = link.save_start(3)
    assert started.file == "rec_002.bin" and started.seconds == 3
    result = link.save_stop()
    assert result.file == "rec_002.bin" and result.bytes == 900
    assert result.duration_ms == 1000 and result.dropped == 0
    assert result.enqueued == 7
    assert set(transport.files) == {"rec_001.bin", "rec_002.bin"}

    link.save_start(2)
    transport.finish_save()
    transport.failed = True
    assert link.save_status().failed
    link.remove("rec_001.bin")
    assert "rec_001.bin" not in transport.files


def test_flash_record_cli():
    transport = _FlashDeviceTransport()
    original_open_link = live.open_link
    live.open_link = lambda args: Link(transport)
    try:
        transport.auto_finish_polls = 2
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert live.main(["--flash-record", "5"]) == 0
        text = out.getvalue()
        assert "recording rec_001.bin (max 5 s)" in text
        assert "# saved file=rec_001.bin" in text
        assert "rec_001.bin" in transport.files

        # A second run reuses the same ESP32 session and takes rec_002.bin.
        transport.auto_finish_polls = 1
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert live.main(["--flash-record"]) == 0
        text = out.getvalue()
        assert "recording rec_002.bin (max 30 s)" in text
        assert "# saved file=rec_002.bin" in text
        assert {"rec_001.bin", "rec_002.bin"} <= set(transport.files)

        # Ctrl-C stops an active recording and saves it.
        transport.auto_finish_polls = None
        original_sleep = time.sleep
        def interrupt(_seconds):
            raise KeyboardInterrupt
        live.time.sleep = interrupt
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                assert live.main(["--flash-record"]) == 0
        finally:
            live.time.sleep = original_sleep
        text = out.getvalue()
        assert "stopping flash recording" in text
        assert "# saved file=rec_003.bin" in text
        assert not transport.saving
        assert "rec_003.bin" in transport.files

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert live.main(["--flash-remove", "rec_001.bin"]) == 0
        assert "# removed rec_001.bin" in out.getvalue()
        assert "rec_001.bin" not in transport.files

        with contextlib.redirect_stderr(io.StringIO()):
            assert live.main(["--flash-record", "0"]) == 2
            assert live.main(["--flash-record", "31"]) == 2
            assert live.main(["--flash-record", "--gui"]) == 2
            assert live.main(["--flash-record", "--csv", "x.csv"]) == 2
            assert live.main(["--flash-remove", "rec_002.bin", "--gui"]) == 2
    finally:
        live.open_link = original_open_link


def _packet(seq: int, ptype: int = protocol.PKT_DATA) -> protocol.Packet:
    return protocol.Packet(ptype, 0, seq, 0, 0, 0, 0, b"")


def test_link_command_diagnostics():
    class DiagTransport(Transport):
        description = "diag"

        def __init__(self):
            self.rx = bytearray()
            self.commands = []

        def write(self, data: bytes) -> None:
            line = data.decode().strip()
            self.commands.append(line)
            if line == "test":
                self.rx.extend(
                    b"# test: sck=18 miso=19 mosi=23\n"
                    b"# sensor 0 (cs=16): chip_id=0x00 slow=0x00\n"
                    b"#   spi mode0 @ 1000000 Hz: chip_id=0x00 FAIL\n"
                    b"#   -> no response: every read is 0x00\n"
                    b"OK\n"
                )

        def read(self, timeout: float) -> bytes:
            # Split replies mid-line to exercise stream reassembly.
            chunk = bytes(self.rx[:11])
            del self.rx[:11]
            return chunk

        def close(self) -> None:
            pass

    link = Link(DiagTransport())
    assert link.command("test", timeout=1.0) == ""
    assert link.transport.commands == ["test"]


def test_link_sequence_filter():
    stats = protocol.StreamStats()
    seq = SequenceFilter(stats)
    seq.reset(0)
    assert seq.accept(_packet(1))
    assert seq.accept(_packet(2))
    assert not seq.accept(_packet(2))  # duplicate
    assert stats.duplicates == 1
    assert seq.accept(_packet(4))  # gap of 3
    assert stats.lost == 1
    assert seq.accept(_packet(3))  # late packet accepted
    assert stats.lost == 0
    assert not seq.accept(_packet(3))  # duplicate late packet


def test_stream_decoding():
    info = _start_info(0b101, 2)
    stream = Stream(
        info,
        parsers={
            0: FifoParser(2048.0, 16.4),
            2: FifoParser(2048.0, 16.4),
        },
        clocks={0: SensorClock(800.0), 2: SensorClock(800.0)},
    )
    # BMI160 combined frame: header 0x8C, gyro xyz = 0, acc xyz = (0, 0, 2048).
    payload = struct.pack("<B6h", 0x8C, 0, 0, 0, 0, 0, 2048)
    pkt = protocol.Packet(
        protocol.PKT_DATA, 0, 1, 1_000_000, 1_000_100, 1000, 0, payload,
    )
    decoded = stream.samples(pkt)
    assert len(decoded) == 1
    t_us, sample = decoded[0]
    assert abs(t_us - 1_000_000.0) < 1e-6
    assert sample.gyro == (0.0, 0.0, 0.0)
    assert abs(sample.acc[2] - 9.80665) < 1e-4
    # Sensor not present in mask is ignored.
    other = protocol.Packet(protocol.PKT_DATA, 1, 2, 0, 0, 0, 0, payload)
    assert stream.samples(other) == []


def test_experiment_workflow():
    rng = np.random.default_rng(7)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    Q = Rotation.random(random_state=rng).as_matrix()
    I_box = np.diag([
        mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[1] ** 2) / 12,
    ])
    I_true = Q @ I_box @ Q.T
    I_true = 0.5 * (I_true + I_true.T)
    rho = np.array([[0.04, 0.01, -0.02], [-0.03, 0.04, 0.02]])
    rotations = np.array([np.eye(3), Rotation.random(random_state=rng).as_matrix()])
    gyro_bias = np.array([[0.001, -0.002, 0.0015], [-0.001, 0.001, 0.0005]])
    g = 9.80665
    g_B = np.array([0.0, 0.0, g])
    acc_bias = np.array([0.04 * (rotations[i] @ g_B) / g for i in range(2)])
    sensor_ids = (1, 2)
    info = _start_info(0b110, 2)
    fs = 800.0
    dt_us = 1e6 / fs

    with tempfile.TemporaryDirectory() as tmp:
        exp = Experiment(info, ExperimentConfig(
            reports_dir=tmp, body_id="test_body",
        ))

        def feed_all(t0_us, n, make):
            for k in range(n):
                t_us = t0_us + k * dt_us
                for row, sid in enumerate(sensor_ids):
                    acc, gyro = make(row, k, t_us)
                    exp.feed(sid, [(t_us, tuple(acc), tuple(gyro))])

        def rest(row, k, t_us):
            return (rotations[row] @ g_B + acc_bias[row], gyro_bias[row])

        exp.start_calibration()
        feed_all(1_000_000.0, int(1.2 * fs), rest)
        assert "calibrated" in exp.status
        for row, sid in enumerate(sensor_ids):
            assert np.allclose(exp.gyro_bias[sid], gyro_bias[row], atol=1e-9)

        # Throw: rest -> free flight -> stopping push on cushion -> rest.
        exp.start_throw()
        t = 2_000_000.0
        n_rest = int(0.6 * fs)
        feed_all(t, n_rest, rest)
        flight = simulate_flight(
            I_true, np.array([6.0, -8.0, 5.0]), rho, duration=0.6, fs=fs,
            rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
        )
        t += n_rest * dt_us
        feed_all(t, len(flight.t), lambda row, k, t_us: (
            flight.acc[row, k], flight.gyro[row, k],
        ))
        t += len(flight.t) * dt_us
        n_impact = int(0.1 * fs)
        feed_all(t, n_impact, lambda row, k, t_us: (
            2.5 * (rotations[row] @ g_B) + acc_bias[row], gyro_bias[row],
        ))
        t += n_impact * dt_us
        feed_all(t, int(0.5 * fs), rest)
        assert len(exp.throws) == 1
        assert exp.shape_error is None
        assert exp.shape_fit is not None
        true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
        assert np.max(np.abs(
            exp.shape_fit.body.principal().moments - true_norm
        )) < 1e-3

        # Pendulum about a known axis.
        axis = np.array([1.0, 2.0, 3.0])
        axis /= np.linalg.norm(axis)
        distance = 0.12
        moment = float(axis @ I_true @ axis)
        w0 = np.sqrt(mass * g * distance / (moment + mass * distance ** 2))
        gamma = 0.1
        exp.start_pendulum(mass, distance)
        t = 5_000_000.0
        feed_all(t, int(0.5 * fs), rest)
        t += int(0.5 * fs) * dt_us
        n_osc = int(4.0 * fs)
        tt = np.arange(n_osc) / fs
        signal = 0.5 * np.exp(-gamma * tt) * np.cos(
            np.sqrt(w0 * w0 - gamma * gamma) * tt
        )
        feed_all(t, n_osc, lambda row, k, t_us: (
            rotations[row] @ g_B + acc_bias[row],
            gyro_bias[row] + rotations[row] @ (axis * signal[k]),
        ))
        t += n_osc * dt_us
        feed_all(t, int(0.5 * fs), rest)
        assert len(exp.pendulums) == 1
        assert exp.scale_error is None
        assert exp.scale_result is not None
        assert np.allclose(exp.scale_result.body.inertia, I_true,
                           rtol=5e-3, atol=5e-5)
        assert exp.report is not None
        assert exp.report["sensor_ids"] == [1, 2]
        exp.close()

        session = exp.store.directory
        for name in (
            "raw.csv", "events.jsonl", "session.json", "calibration.json",
            "summary.json", "summary.md",
        ):
            assert (session / name).is_file(), name
        assert (session / "attempts" / "throw_001.json").is_file()
        assert (session / "attempts" / "pendulum_001_window.csv").is_file()


def test_two_sensors_with_missing_third():
    """Advertised third sensor is silent: session drops it and keeps working."""
    rng = np.random.default_rng(9)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    Q = Rotation.random(random_state=rng).as_matrix()
    I_box = np.diag([
        mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[1] ** 2) / 12,
    ])
    I_true = 0.5 * (Q @ I_box @ Q.T + (Q @ I_box @ Q.T).T)
    rho = np.array([[0.04, 0.01, -0.02], [-0.03, 0.04, 0.02]])
    rotations = np.array([np.eye(3), Rotation.random(random_state=rng).as_matrix()])
    g = 9.80665
    g_B = np.array([0.0, 0.0, g])
    sensors = (0, 1)
    info = _start_info(0b111, 3)  # firmware advertised 3, but only S0/S1 send
    fs = 800.0
    dt_us = 1e6 / fs

    with tempfile.TemporaryDirectory() as tmp:
        exp = Experiment(info, ExperimentConfig(
            reports_dir=tmp, body_id="two_sensors",
        ))
        assert exp.sensor_ids == (0, 1, 2)

        def feed_all(t0_us, n, make):
            for k in range(n):
                t_us = t0_us + k * dt_us
                for row, sid in enumerate(sensors):
                    acc, gyro = make(row)
                    exp.feed(sid, [(t_us, tuple(acc), tuple(gyro))])

        def rest(row):
            return rotations[row] @ g_B, (0.0, 0.0, 0.0)

        exp.start_calibration()
        feed_all(1_000_000.0, int(1.2 * fs), rest)
        assert "calibrated 2 sensor(s)" in exp.status, exp.status
        assert exp.sensor_ids == (0, 1)
        assert exp.lost_sensor_ids == [2]
        assert exp.calibration_meta["sensor_ids"] == [0, 1]

        exp.start_throw()
        t = 3_000_000.0
        n_rest = int(0.6 * fs)
        feed_all(t, n_rest, rest)
        flight = simulate_flight(
            I_true, np.array([6.0, -8.0, 5.0]), rho, duration=0.6, fs=fs,
            rotations=rotations,
        )
        t += n_rest * dt_us
        for k in range(len(flight.t)):
            t_us = t + k * dt_us
            for row, sid in enumerate(sensors):
                exp.feed(sid, [(t_us, tuple(flight.acc[row, k]),
                                tuple(flight.gyro[row, k]))])
        t += len(flight.t) * dt_us
        n_impact = int(0.1 * fs)
        feed_all(t, n_impact, lambda row: (
            2.5 * (rotations[row] @ g_B), (0.0, 0.0, 0.0),
        ))
        t += n_impact * dt_us
        feed_all(t, int(0.5 * fs), rest)
        assert len(exp.throws) == 1, exp.status
        assert exp.shape_error is None, exp.shape_error
        assert exp.shape_fit is not None
        true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
        assert np.max(np.abs(
            exp.shape_fit.body.principal().moments - true_norm
        )) < 1e-3
        assert exp.report is not None
        assert exp.report["sensor_ids"] == [0, 1]
        exp.close()

        events = [
            line for line in (exp.store.directory / "events.jsonl")
            .read_text(encoding="utf-8").splitlines()
            if '"sensor_lost"' in line
        ]
        assert events


def test_calibration_warning():
    with tempfile.TemporaryDirectory() as tmp:
        info = _start_info(0b1, 1)
        exp = Experiment(info, ExperimentConfig(reports_dir=tmp, body_id="B"))
        exp.start_calibration()
        for k in range(900):
            exp.feed(0, [(k * 1250.0, (0.0, 0.0, 10.21), (0.0, 0.0, 0.0))])
        assert "calibrated" in exp.status
        assert "warning" in exp.status
        assert exp.calibration_meta["warnings"]
        assert abs(exp.calibration_meta["raw_acc_norm_m_s2"]["0"] - 10.21) < 1e-6
        exp.close()


def test_window_report_export():
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    I_true = np.diag([
        mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[1] ** 2) / 12,
    ])
    cm_true = np.array([0.03, -0.01, 0.02])
    p_true = np.array([[0.0, 0.0, 0.0], [0.06, 0.02, -0.03]])
    rho = p_true - cm_true
    rotations = np.array([
        np.eye(3),
        Rotation.from_euler("xyz", [70.0, -25.0, 40.0], degrees=True).as_matrix(),
    ])
    flights = [
        simulate_flight(
            I_true, np.array([6.0, -5.0, 4.0]), rho, duration=0.5,
            fs=800.0, rotations=rotations, gyro_noise=0.001, acc_noise=0.01,
            seed=1,
        ),
        simulate_flight(
            I_true, np.array([-4.0, 7.0, -6.0]), rho, duration=0.5,
            fs=800.0, rotations=rotations, gyro_noise=0.001, acc_noise=0.01,
            seed=2,
        ),
    ]
    rows = []
    for shift, fl in [(0.0, flights[0]), (1.0, flights[1])]:
        for k in range(len(fl.t)):
            t_us = (shift + fl.t[k]) * 1e6
            for row, sid in enumerate((0, 1)):
                rows.append((
                    t_us, sid, tuple(fl.acc[row, k]), tuple(fl.gyro[row, k]),
                ))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root / "capture.csv"
        write_host_csv(str(csv_path), rows)
        config_path = root / "windows.json"
        config_path.write_text(json.dumps({
            "title": "Synthetic <windows>",
            "rest_windows_s": [],
            "windows": [
                {"label": "A", "start_s": 0.05, "end_s": 0.45},
                {"label": "B", "start_s": 1.05, "end_s": 1.45},
            ],
        }), encoding="utf-8")
        out = root / "out"
        report, paths = write_window_report(csv_path, config_path, out)
        assert report["schema"] == "vpv.window_analysis.v1"
        assert report["fit"]["included_labels"] == ["A", "B"]
        assert len(report["windows"]) == 2
        assert all(w["included"] for w in report["windows"])
        assert report["fit"]["diagnostics"]["shape_residual"] < 0.02
        true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
        got = np.array(report["fit"]["body"]["principal_moments_trace1"])
        assert np.max(np.abs(got - true_norm)) < 0.01, (got, true_norm)
        for key in ("config", "passport", "markdown"):
            assert paths[key].is_file() and paths[key].stat().st_size > 0
        assert "viewer" not in paths
        assert not (out / "viewer.html").exists()
        assert paths["config"].read_text(encoding="utf-8") == config_path.read_text(encoding="utf-8")
        assert json.loads(paths["passport"].read_text(encoding="utf-8")) == report
        replay = report["replay"]
        assert replay["max_frames"] == 600
        assert len(replay["windows"]) == 2
        for frame in replay["windows"]:
            n = len(frame["t"])
            assert 0 < n <= replay["max_frames"]
            assert len(frame["q"]) == n and len(frame["omega"]) == n
            q = np.asarray(frame["q"], float)
            assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
        playback = PlaybackData(report)
        assert not playback.auto
        assert not playback.has_analytic
        assert playback.analytic_frame_at(0.2) is None
        assert playback.window_at(0.2) == 0
        assert playback.window_at(2.0) == -1
        frame = playback.frame_at(0.2, 0)
        assert np.isfinite((
            frame.q.w, frame.q.x, frame.q.y, frame.q.z, frame.omega.x,
        )).all()

        # Excluded windows remain in the report without entering the fit.
        bad_config = root / "bad.json"
        bad_config.write_text(json.dumps({
            "rest_windows_s": [],
            "windows": [
                {"label": "A", "start_s": 0.05, "end_s": 0.45},
                {"label": "B", "start_s": 1.05, "end_s": 1.45},
                {"label": "drop", "start_s": 0.46, "end_s": 0.6,
                 "include": False, "note": "gap"},
            ],
        }), encoding="utf-8")
        report2, _ = build_window_report(csv_path, bad_config)
        assert report2["fit"]["included_labels"] == ["A", "B"]
        assert [w["included"] for w in report2["windows"]] == [True, True, False]
        assert report2["windows"][2]["note"] == "gap"

        invalid = root / "invalid.json"
        invalid.write_text(json.dumps({
            "windows": [{"label": "x", "start_s": 1, "end_s": 0.5}],
        }), encoding="utf-8")
        try:
            load_window_config(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid window span must fail")
        with contextlib.redirect_stderr(io.StringIO()):
            assert live.main(["--analyze-windows", str(csv_path)]) == 2


def _synthetic_replay_flight(fs: float = 800.0):
    """Две серии покой → толчок → полёт → покой для авто-реплея."""
    rng = np.random.default_rng(321)
    g = 9.80665
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    I_true = np.diag([
        mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[1] ** 2) / 12,
    ])
    p_true = np.array([[0.0, 0.0, 0.0], [0.06, 0.02, -0.03]])
    cm_true = np.array([0.03, -0.01, 0.02])
    rho = p_true - cm_true
    rotations = np.array([
        np.eye(3),
        Rotation.from_euler("xyz", [70.0, -25.0, 40.0], degrees=True).as_matrix(),
    ])
    gyro_bias = np.array([[0.002, -0.001, 0.0015], [-0.001, 0.002, 0.0005]])
    acc_bias = np.array([[0.01, -0.02, 0.015], [-0.01, 0.015, -0.02]])

    def static(seconds: float):
        n = int(round(seconds * fs))
        t = np.arange(n) / fs
        gyro = np.broadcast_to(gyro_bias[:, None, :], (2, n, 3)).copy()
        gyro += rng.normal(0.0, 0.002, gyro.shape)
        acc = np.empty((2, n, 3))
        for i in range(2):
            acc[i] = (
                np.array([0.0, 0.0, g]) @ rotations[i].T
                + acc_bias[i] + rng.normal(0.0, 0.02, (n, 3))
            )
        return t, gyro, acc

    def push(seconds: float):
        n = int(round(seconds * fs))
        t = np.arange(n) / fs
        gyro = np.empty((2, n, 3))
        acc = np.empty((2, n, 3))
        for i in range(2):
            acc[i] = (
                np.array([0.0, 0.0, 3.0 * g]) @ rotations[i].T
                + acc_bias[i] + rng.normal(0.0, 0.02, (n, 3))
            )
            gyro[i] = gyro_bias[i] + rng.normal(0.0, 0.002, (n, 3))
        return t, gyro, acc

    def free(omega0, seed: int):
        fl = simulate_flight(
            I_true, np.asarray(omega0, float), rho, duration=0.45, fs=fs,
            rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
            gyro_noise=0.002, acc_noise=0.02, seed=seed,
        )
        return fl.t, fl.gyro, fl.acc

    parts = [
        static(0.35), push(0.10), free([8.0, -6.0, 5.0], 7),
        static(0.35), push(0.10), free([-5.0, 7.0, 4.0], 8),
        static(0.35),
    ]
    times, gyros, accs = [], [], []
    offset = 0.0
    for t, gyro, acc in parts:
        times.append(t + offset)
        gyros.append(gyro)
        accs.append(acc)
        offset += float(t[-1]) + 1.0 / fs
    flight = Flight(
        np.concatenate(times), np.concatenate(gyros, axis=1),
        np.concatenate(accs, axis=1), (0, 1),
    )
    return flight, I_true, rotations, p_true, cm_true


def test_replay_report_export():
    flight, I_true, rotations, p_true, cm_true = _synthetic_replay_flight()
    rows = []
    for k in range(len(flight.t)):
        for sid in range(flight.n_sensors):
            rows.append((
                flight.t[k] * 1e6, sid,
                tuple(flight.acc[sid, k]), tuple(flight.gyro[sid, k]),
            ))
    true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        csv_path = root / "capture.csv"
        write_host_csv(str(csv_path), rows)

        report, payload = build_replay_report(csv_path)
        assert report["schema"] == "vpv.replay.v1"
        assert "passport" not in report
        assert report["title"] == "3D-реплей бросков · capture.csv"
        assert report["fit"]["included_labels"] == ["Бросок 1", "Бросок 2"]
        assert report["fit"]["shape_valid"] is True
        assert report["processing"]["geometry_source"] == "fit_from_windows"
        assert report["processing"]["acc_calibration"]["applied"] is False
        got = np.array(report["fit"]["body"]["principal_moments_trace1"])
        assert np.max(np.abs(got - true_norm)) < 0.01, (got, true_norm)
        assert len(report["windows"]) == 2
        for index, window in enumerate(report["windows"]):
            assert window["index"] == index and window["label"] == f"Бросок {index + 1}"
            assert window["included"] and window["quality"] == "ok"
            assert window["anchor_kind"] == "rest"
            assert window["anchor_span_s"] is not None
            assert window["release_velocity_m_s"][2] > 1.0
            assert window["shape_residual"] < 0.02
            assert np.isclose(
                np.prod(window["box_sides_median"]), 1.0, atol=2e-3,
            )
            assert abs(max(window["moment_ratios_median"]) - 1.0) < 1e-6

        assert payload["replay"]["mode"] == "auto"
        assert payload["replay"]["box_scale_m"] == 0.12
        assert report["processing"]["inertia_tracking"]["window_s"] == 0.2
        frames = payload["replay"]["windows"]
        assert len(frames) == 2
        for frame in frames:
            n = len(frame["t"])
            assert 0 < n <= payload["replay"]["max_frames"]
            for key in ("q", "omega", "position", "box_q",
                        "box_sides", "ratios", "residual"):
                assert len(frame[key]) == n
            assert frame["t"][0] == 0.0
            assert all(b > a for a, b in zip(frame["t"], frame["t"][1:]))
            q = np.asarray(frame["q"], float)
            assert np.all(np.isfinite(q))
            assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
            bq = np.asarray(frame["box_q"], float)
            # Бокс вращается вместе с датчиками: box_q совпадает с q.
            assert frame["box_q"] == frame["q"]
            assert np.all(
                np.abs(np.sum(q * bq, axis=1)) > 0.99999,
            )
            assert np.all(np.isfinite(np.asarray(frame["position"], float)))
            sides = np.asarray(frame["box_sides"], float)
            assert np.all(sides > 0.0)
            assert np.allclose(np.prod(sides, axis=1), 1.0, atol=2e-3)

        timeline = payload["replay"]["timeline"]
        assert len(timeline["inertia"]) == len(timeline["t"])
        assert all(
            len(matrix) == 3 and all(len(row) == 3 for row in matrix)
            for matrix in timeline["inertia"]
        )
        inertia_arr = np.asarray(timeline["inertia"], float)
        assert np.allclose(
            np.trace(inertia_arr, axis1=1, axis2=2), 1.0, atol=2e-5,
        )
        assert np.all(np.linalg.eigvalsh(inertia_arr) > 0.0)
        for frame in frames:
            inertia_frames = np.asarray(frame["inertia"], float)
            assert inertia_frames.shape == (len(frame["t"]), 3, 3)
            assert np.allclose(
                np.trace(inertia_frames, axis1=1, axis2=2), 1.0, atol=2e-5,
            )
        assert timeline["t_start_s"] == report["source"]["t_start_s"]
        assert timeline["t_end_s"] == report["source"]["t_end_s"]
        assert 0.0 < timeline["fps"] <= 60.0
        nt = len(timeline["t"])
        assert 2 < nt <= timeline["max_frames"]
        assert abs(timeline["t"][0] - report["source"]["t_start_s"]) < 1e-4
        assert abs(timeline["t"][-1] - report["source"]["t_end_s"]) < 1e-4
        assert all(b > a for a, b in zip(timeline["t"], timeline["t"][1:]))
        for key in ("q", "omega", "position", "box_q",
                    "box_sides", "ratios", "residual", "window_index"):
            assert len(timeline[key]) == nt
        tq = np.asarray(timeline["q"], float)
        assert np.allclose(np.linalg.norm(tq, axis=1), 1.0, atol=1e-5)
        bq = np.asarray(timeline["box_q"], float)
        assert np.allclose(np.linalg.norm(bq, axis=1), 1.0, atol=1e-5)
        assert timeline["box_q"] == timeline["q"]
        assert np.all(
            np.abs(np.sum(tq * bq, axis=1)) > 0.9999,
        )
        assert np.all(np.isfinite(np.asarray(timeline["omega"], float)))
        assert np.all(np.isfinite(np.asarray(timeline["position"], float)))
        assert np.all(np.asarray(timeline["box_sides"], float) > 0.0)
        indices = set(timeline["window_index"])
        assert {-1, 0, 1}.issubset(indices)
        t_arr = np.asarray(timeline["t"], float)
        for wi, frame in enumerate(frames):
            w = report["windows"][wi]
            k = int(np.argmin(np.abs(t_arr - w["start_s"])))
            assert abs(t_arr[k] - w["start_s"]) < 1e-3
            assert timeline["window_index"][k] == wi
            assert abs(float(np.dot(
                timeline["q"][k], frame["q"][0],
            ))) > 0.999
            assert np.allclose(
                timeline["position"][k], frame["position"][0], atol=2e-3,
            )

        # Меньшее/настраиваемое окно формы не меняет траектории бросков.
        report_small, payload_small = build_replay_report(
            csv_path, track_window_s=0.12,
        )
        assert report_small["processing"]["inertia_tracking"]["window_s"] == 0.12
        for f0, f1 in zip(frames, payload_small["replay"]["windows"]):
            for key in ("t", "q", "omega", "position"):
                assert f0[key] == f1[key]
        for bad_window in (0.0, -0.1, float("inf"), float("nan")):
            try:
                build_replay_report(csv_path, track_window_s=bad_window)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid inertia window must fail")

        out = root / "auto"
        report2, paths = write_replay_report(csv_path, out)
        assert report2["schema"] == "vpv.replay.v1"
        for key in ("report", "markdown"):
            assert paths[key].is_file() and paths[key].stat().st_size > 0
        assert "viewer" not in paths
        assert not (out / "viewer.html").exists()
        assert json.loads(paths["report"].read_text(encoding="utf-8")) == report2
        assert report2["replay"]["mode"] == "auto"
        assert len(report2["replay"]["windows"]) == 2
        assert len(report2["replay"]["timeline"]["t"]) == nt
        markdown = paths["markdown"].read_text(encoding="utf-8")
        assert "3D-реплей" in markdown and "capture.csv" in markdown
        assert "| 2 |" in markdown and "покой" in markdown
        playback = PlaybackData(report2)
        assert playback.auto and playback.timeline is not None
        assert len(playback.window_paths) == 2
        assert not playback.ellipsoid_metric
        assert playback.ellipsoid_scale_source == "условный"
        first_start = report2["windows"][0]["start_s"]
        state2 = playback.ellipsoid_at(first_start)
        assert state2 is not None
        approx0, approx_axes = state2
        assert np.max(np.abs(approx0)) <= playback.ellipsoid_fallback_radius + 1e-9
        assert np.allclose(approx_axes.T @ approx_axes, np.eye(3), atol=1e-6)
        assert playback.timeline.shape_at(first_start) is not None
        assert playback.analytic_ellipsoid() is not None
        assert playback.window_at(first_start + 0.01) == 0
        frame = playback.frame_at(first_start, 0)
        assert np.isfinite((
            frame.q.w, frame.q.x, frame.q.y, frame.q.z, frame.omega.x,
        )).all()

        # Аналитическая модель: старт со сдвигом, парабола ЦМ и свободное
        # вращение по тензору из отчёта (без паспорта — форма фита).
        assert playback.has_analytic
        assert playback.analytic_inertia_source.startswith("форма из фита")
        assert len(playback.analytic_tracks) == len(report2["windows"])
        for wi, window in enumerate(report2["windows"]):
            track = playback.analytic_tracks[wi]
            assert track is not None
            assert track.t[0] == 0.0
            assert abs(track.t[-1] - window["duration_s"]) < 1e-6
            offset = playback.analytic_offsets[wi]
            assert offset.shape == (3,) and np.linalg.norm(offset) > 0.0
            assert abs(offset[2]) < 1e-12
            start = playback.timeline.at(float(window["start_s"]))
            assert track.t.size <= 600
            assert np.linalg.norm(track.q[0]) > 0.999
            expected_p0 = np.asarray(start.position) + offset
            assert np.allclose(track.position[0], expected_p0, atol=1e-9)
            v0 = np.asarray(window["release_velocity_m_s"], float)
            t_rel = track.t
            parabola = (
                expected_p0 + v0 * t_rel[:, None]
                + 0.5 * np.array([0.0, 0.0, -STANDARD_GRAVITY])
                * (t_rel ** 2)[:, None]
            )
            assert np.allclose(track.position, parabola, atol=1e-9)
            analytic = playback.analytic_frame_at(
                float(window["start_s"]) + 0.25 * window["duration_s"],
            )
            assert analytic is not None
            assert np.linalg.norm(np.asarray(analytic.q)) > 0.999
        assert playback.analytic_frame_at(first_start - 0.5) is None

        # Паспорт подставляет acc-калибровку, геометрию и масштаб бокса.
        passport = root / "passport.json"
        passport.write_text(json.dumps({
            "schema": "vpv.body_passport.v1",
            "body_id": "T",
            "name": "Test <body>",
            "mass_kg": 0.35,
            "cm_in_A_m": cm_true.tolist(),
            "sensor_mounting": {
                "rotations_A_to_sensor": rotations.tolist(),
                "positions_m_in_A": p_true.tolist(),
            },
            "equivalent_box_m": {"a": 0.20, "b": 0.12, "c": 0.08},
            "absolute_inertia_kg_m2": I_true.tolist(),
            "calibration": {
                "accel_scale_bias": {
                    "applied": True,
                    "scale_s": [1.0, 1.0],
                    "bias_sensor_m_s2": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    "limitation": "synthetic calibration",
                },
            },
        }), encoding="utf-8")
        report3, payload3 = build_replay_report(
            csv_path, passport_path=passport,
        )
        assert report3["title"] == "Test <body> · 3D-реплей бросков"
        assert report3["processing"]["geometry_source"] == "passport"
        assert report3["passport"]["body_id"] == "T"
        assert report3["passport"]["mass_kg"] == 0.35
        assert report3["passport"]["source_file"] == "passport.json"
        cal = report3["processing"]["acc_calibration"]
        assert cal["applied"] is True and cal["source"] == "passport.json"
        assert cal["scale_s"] == [1.0, 1.0]
        assert cal["note"] == "synthetic calibration"
        assert np.allclose(report3["fit"]["body"]["cm_m"], cm_true, atol=1e-3)
        assert np.isclose(
            payload3["replay"]["box_scale_m"],
            np.cbrt(0.20 * 0.12 * 0.08),
        )
        assert len(payload3["replay"]["windows"]) == 2
        playback3 = PlaybackData(report3)
        assert playback3.analytic_inertia_source == "паспорт"
        assert np.allclose(playback3.analytic_inertia, I_true)
        assert playback3.ellipsoid_metric is True
        assert playback3.ellipsoid_scale_source == "паспорт"
        assert np.isclose(playback3.mass_kg, 0.35)
        assert np.isclose(
            playback3.absolute_inertia_trace, float(np.trace(I_true)),
        )
        state3 = playback3.ellipsoid_at(first_start, 0)
        assert state3 is not None
        semi3, axes3 = state3
        abs_semi = ellipsoid_semi_axes(np.linalg.eigvalsh(I_true), 0.35)
        assert semi3.shape == (3,) and axes3.shape == (3, 3)
        assert np.all(np.isfinite(semi3)) and np.all(semi3 > 0.0)
        assert np.isclose(
            np.prod(semi3), np.prod(abs_semi), rtol=2e-2,
        )
        assert np.allclose(axes3.T @ axes3, np.eye(3), atol=1e-6)
        assert np.linalg.det(axes3) > 0.0
        analytic_state3 = playback3.analytic_ellipsoid()
        assert analytic_state3 is not None
        assert np.allclose(analytic_state3[0], abs_semi)
        # Демо-артефакты с паспортом: полный I(t) в timeline даёт
        # физический масштаб (радиусы инерции ≈ 4–7 см у тела A).

        cli_out = root / "cli"
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = live.main([
                "--replay", str(csv_path), "--out-dir", str(cli_out),
                "--passport", str(passport),
            ])
        assert code == 0
        assert "replay windows=2 included=2" in stdout.getvalue()
        assert (cli_out / "replay.json").is_file()
        assert not (cli_out / "viewer.html").exists()

        from tensor_toss.ui import playback as playback_ui
        original_run = playback_ui.run_playback
        opened = []
        playback_ui.run_playback = opened.append
        try:
            assert live.main(["--view", str(cli_out / "replay.json")]) == 0
            assert opened and opened[0]["schema"] == "vpv.replay.v1"
            assert len(opened[0]["replay"]["timeline"]["t"]) == nt
        finally:
            playback_ui.run_playback = original_run
        empty_report = root / "empty.json"
        empty_report.write_text("{}", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            assert live.main(["--view", str(root / "missing.json")]) == 1
            assert live.main(["--view", str(empty_report)]) == 1
            assert live.main([
                "--view", str(cli_out / "replay.json"),
                "--replay", str(csv_path), "--out-dir", str(root / "x"),
            ]) == 2

        cli_small = root / "cli_small"
        with contextlib.redirect_stdout(io.StringIO()):
            code = live.main([
                "--replay", str(csv_path), "--out-dir", str(cli_small),
                "--inertia-window", "0.12",
            ])
        assert code == 0
        cli_report = json.loads(
            (cli_small / "replay.json").read_text(encoding="utf-8"),
        )
        assert cli_report["processing"]["inertia_tracking"]["window_s"] == 0.12

        with contextlib.redirect_stderr(io.StringIO()):
            assert live.main(["--replay", str(csv_path)]) == 2
            assert live.main(["--passport", str(passport)]) == 2
            assert live.main([
                "--replay", str(csv_path), "--out-dir", str(cli_out),
                "--inertia-window", "0",
            ]) == 2
            assert live.main([
                "--replay", str(csv_path), "--out-dir", str(cli_out),
                "--inertia-window", "nan",
            ]) == 2
            assert live.main(["--inertia-window", "0.2"]) == 2

        bad_passport = root / "bad_passport.json"
        bad_passport.write_text('{"schema": "unknown"}', encoding="utf-8")
        try:
            build_replay_report(csv_path, passport_path=bad_passport)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid passport schema must fail")


def test_playback_camera_and_trajectory_window():
    camera = Camera(0.0, 0.0, 1.12)
    for _ in range(200):
        camera.zoom_by(1.2)
    assert abs(camera.zoom - 12.0) < 1e-12
    for _ in range(200):
        camera.zoom_by(0.8)
    assert abs(camera.zoom - 0.55) < 1e-12

    windows = [
        {"start_s": 0.0, "end_s": 1.0},
        {"start_s": 1.5, "end_s": 2.5},
        {"start_s": 3.0, "end_s": 4.0},
    ]
    assert trajectory_window_indices(windows, -0.5) == [(0, "next")]
    assert trajectory_window_indices(windows, 0.5) == [
        (0, "current"), (1, "next"),
    ]
    assert trajectory_window_indices(windows, 1.0) == [
        (0, "current"), (1, "next"),
    ]
    assert trajectory_window_indices(windows, 1.25) == [
        (0, "prev"), (1, "next"),
    ]
    assert trajectory_window_indices(windows, 2.0) == [
        (0, "prev"), (1, "current"), (2, "next"),
    ]
    assert trajectory_window_indices(windows, 3.5) == [
        (1, "prev"), (2, "current"),
    ]
    assert trajectory_window_indices(windows, 4.5) == [(2, "prev")]
    assert trajectory_window_indices([], 0.0) == []

    positions = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.6],
    ])
    offset = analytic_offset([1.0, 0.0, 3.0], positions, box_scale_m=0.12)
    assert offset.shape == (3,) and abs(offset[2]) < 1e-12
    assert abs(float(np.dot(offset[:2], [1.0, 0.0]))) < 1e-12
    assert 0.15 <= float(np.linalg.norm(offset)) <= 0.45
    assert offset[1] < 0.0
    offset0 = analytic_offset([0.0, 0.0, 3.0], positions, box_scale_m=0.12)
    assert abs(offset0[2]) < 1e-12 and np.linalg.norm(offset0) > 0.0


def test_demo_artifacts_and_views():
    semi = ellipsoid_semi_axes([0.25, 1.0, 0.5], radius=0.08)
    assert abs(semi[0] - 0.08) < 1e-12
    assert abs(semi[1] - 0.04) < 1e-12
    assert abs(semi[2] - 0.04 * math.sqrt(2.0)) < 1e-12
    masses = 0.5
    metric = ellipsoid_semi_axes([0.25, 1.0, 0.5], masses)
    k = np.sqrt(np.array([0.25, 1.0, 0.5]) / masses)
    k_g = float(np.prod(k) ** (1.0 / 3.0))
    assert np.allclose(metric, k_g ** 2 / k)
    assert np.allclose(metric * np.sqrt([0.25, 1.0, 0.5]), metric[0] * 0.5)
    try:
        ellipsoid_semi_axes([1.0, 0.0, 1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("ellipsoid needs positive moments")

    root = Path(__file__).resolve().parents[2]
    demo_sh = root / "demo.sh"
    assert demo_sh.is_file() and (demo_sh.stat().st_mode & 0o111)
    index = json.loads(
        (root / "reports/A/demo/index.json").read_text(encoding="utf-8"),
    )
    assert index["schema"] == "vpv.demo_index.v1"
    tags = {item["tag"] for item in index["items"]}
    assert tags == {"t1", "t2", "s1", "s2", "s3", "s4", "s5",
                    "p1", "p2", "passport"}
    for item in index["items"]:
        path = (root / "reports/A/demo" / item["file"]).resolve()
        report = load_view_report(path)
        assert report["schema"] in (
            "vpv.replay.v1", "vpv.pendulum_demo.v1",
            "vpv.body_passport.v1",
        )
        if item["kind"] == "replay":
            playback = PlaybackData(report)
            assert playback.auto
            assert report["replay"]["mode"] == "auto"
            assert report["passport"]["body_id"] == "A"
            assert report["passport"]["source_file"] == "passport.json"
            assert "λ =" in passport_summary_lines(report["passport"])
            assert len(playback.windows) >= 1
            assert playback.timeline is not None
            assert len(playback.timeline.t) > 1
            first = report["windows"][0]["start_s"]
            frame = playback.frame_at(first, 0)
            assert np.all(np.isfinite(frame.ratios))
            assert np.all(np.asarray(frame.ratios) > 0.0)
            assert playback.has_analytic
            assert playback.analytic_inertia_source == "паспорт"
            assert playback.ellipsoid_metric
            assert playback.mass_kg is not None
            assert playback.absolute_inertia_trace is not None
            assert playback.timeline is not None
            assert playback.timeline.inertia is not None
            state = playback.ellipsoid_at(first)
            assert state is not None
            semi, axes = state
            # Полуоси — радиусы инерции тела A (метры), а не условный
            # нормированный радиус: порядка 4–7 см.
            assert np.all((semi > 0.02) & (semi < 0.12)), semi
            assert np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
            assert playback.analytic_ellipsoid() is not None
            assert len(playback.analytic_tracks) == len(playback.windows)
            assert all(track is not None for track in playback.analytic_tracks)
            ghost = playback.analytic_frame_at(
                first + 0.5 * report["windows"][0]["duration_s"],
            )
            assert ghost is not None
            assert abs(np.linalg.norm(np.asarray(ghost.q)) - 1.0) < 1e-3
            assert abs(ghost.position.z - frame.position.z) < 2.0
        elif item["kind"] == "pendulum":
            data = PendulumData(report)
            assert len(data.t) > 100
            assert np.all(np.isfinite(data.model))
            assert "Паспорт тела" in pendulum_summary_lines(report)
            assert "λ_оси" in pendulum_summary_lines(report)
            assert report["moment"]["I_C_kg_m2"] > 0.0
            assert report["dynamic_arm"]["d_perp_m"] > 0.1
        else:
            assert report["body_id"] == "A"
            text = passport_summary_lines(report)
            assert "λ =" in text and "Маятники:" in text

    # --view dispatches по схеме, не открывая реальные Tk-окна.
    from tensor_toss.ui import playback as playback_ui
    from tensor_toss.ui import report_view
    opened = []
    originals = (
        playback_ui.run_playback,
        report_view.run_passport_viewer,
        report_view.run_pendulum_viewer,
    )
    playback_ui.run_playback = opened.append
    report_view.run_passport_viewer = opened.append
    report_view.run_pendulum_viewer = opened.append
    try:
        for rel in (
            "reports/A/demo/series_5_throw_501.json",
            "reports/A/demo/pendulum_161mm.json",
            "reports/A/passport/passport.json",
        ):
            assert live.main(["--view", str(root / rel)]) == 0
        assert [item["schema"] for item in opened] == [
            "vpv.replay.v1", "vpv.pendulum_demo.v1",
            "vpv.body_passport.v1",
        ]
    finally:
        (
            playback_ui.run_playback,
            report_view.run_passport_viewer,
            report_view.run_pendulum_viewer,
        ) = originals


if __name__ == "__main__":
    tests = [
        test_protocol_mask,
        test_sensor_clock,
        test_sensor_clock_outliers,
        test_sensor_clock_real_torn_pattern,
        test_sensor_clock_backward_reset,
        test_attitude_time_guard,
        test_link_command_diagnostics,
        test_link_sequence_filter,
        test_stream_decoding,
        test_experiment_workflow,
        test_two_sensors_with_missing_third,
        test_calibration_warning,
        test_recording_import,
        test_flash_download,
        test_flash_link_commands,
        test_flash_record_cli,
        test_window_report_export,
        test_replay_report_export,
        test_playback_camera_and_trajectory_window,
        test_demo_artifacts_and_views,
    ]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL HOST TESTS PASSED")
