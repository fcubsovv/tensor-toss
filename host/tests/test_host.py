"""Host-layer checks: wire format, timing, sequence filtering, experiment flow.

Run from repository root:
    PYTHONPATH=host:. python3 host/tests/test_host.py
"""
from __future__ import annotations

import struct
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body import simulate_flight
from tensor_toss.device import protocol
from tensor_toss.device.bmi160 import FifoParser
from tensor_toss.device.link import Link, Stream
from tensor_toss.device.timing import SensorClock
from tensor_toss.device.transport import Transport
from tensor_toss.experiment import Experiment, ExperimentConfig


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


def _packet(seq: int, ptype: int = protocol.PKT_DATA) -> protocol.Packet:
    return protocol.Packet(ptype, 0, seq, 0, 0, 0, 0, b"")


def test_link_sequence_filter():
    link = Link(_DummyTransport())
    link._reset_sequence(0)
    assert link._accept_seq(_packet(1))
    assert link._accept_seq(_packet(2))
    assert not link._accept_seq(_packet(2))  # duplicate
    assert link.stats.duplicates == 1
    assert link._accept_seq(_packet(4))  # gap of 3
    assert link.stats.lost == 1
    assert link._accept_seq(_packet(3))  # late packet accepted
    assert link.stats.lost == 0
    assert not link._accept_seq(_packet(3))  # duplicate late packet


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


if __name__ == "__main__":
    tests = [
        test_protocol_mask,
        test_sensor_clock,
        test_link_sequence_filter,
        test_stream_decoding,
        test_experiment_workflow,
    ]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL HOST TESTS PASSED")
