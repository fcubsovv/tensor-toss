"""Automatic GUI experiment workflow on top of the live stream and `body`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from body import (
    Campaign,
    Flight,
    FlightSegmentConfig,
    OscillationSegmentConfig,
    PendulumRecord,
    build_report,
    fit_oscillation,
    flight_from_channels,
    format_markdown,
    search_flight,
    search_oscillation,
)

from ..config import (
    DEFAULT_BODY_ID,
    DEFAULT_RAW_FLUSH_S,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SEARCH_INTERVAL_S,
    DEFAULT_SENSOR_LOST_S,
    DEFAULT_STATIC_WINDOW_S,
)
from ..device import protocol
from .store import ExperimentStore, utc_now
from ..model.calibration import RAW_GRAVITY_WARN_M_S2, static_bias
from ..model.math3d import Vec3
from ..model.noise import G0, limits_for_odr

MIN_CALIBRATION_SAMPLES = 5


@dataclass(frozen=True)
class ExperimentConfig:
    """All tunable workflow parameters in one place."""

    reports_dir: str = DEFAULT_REPORTS_DIR
    body_id: str = DEFAULT_BODY_ID
    static_window_s: float = DEFAULT_STATIC_WINDOW_S
    search_interval_s: float = DEFAULT_SEARCH_INTERVAL_S
    raw_flush_s: float = DEFAULT_RAW_FLUSH_S
    sensor_lost_s: float = DEFAULT_SENSOR_LOST_S
    throw_segment: FlightSegmentConfig = field(default_factory=FlightSegmentConfig)
    oscillation_segment: OscillationSegmentConfig = field(
        default_factory=OscillationSegmentConfig
    )


class CaptureBuffer:
    """Per-sensor raw samples collected for one armed experiment."""

    def __init__(self):
        self._channels: dict[int, list[tuple[float, tuple | None, tuple | None]]] = {}
        self.t0_us: float | None = None
        self.t1_us: float | None = None

    def add(self, sid: int, t_us: float, acc, gyro) -> None:
        t_us = float(t_us)
        self._channels.setdefault(int(sid), []).append((t_us, acc, gyro))
        if self.t0_us is None or t_us < self.t0_us:
            self.t0_us = t_us
        if self.t1_us is None or t_us > self.t1_us:
            self.t1_us = t_us

    @property
    def duration_s(self) -> float:
        if self.t0_us is None or self.t1_us is None:
            return 0.0
        return max(0.0, (self.t1_us - self.t0_us) * 1e-6)

    def samples(self, sid: int):
        return list(self._channels.get(int(sid), ()))

    def rows(
        self,
        start_us: float | None = None,
        end_us: float | None = None,
    ) -> list[tuple[float, int, tuple | None, tuple | None]]:
        out = []
        for sid, items in self._channels.items():
            for t_us, acc, gyro in items:
                if start_us is not None and t_us < start_us:
                    continue
                if end_us is not None and t_us > end_us:
                    continue
                out.append((t_us, sid, acc, gyro))
        out.sort(key=lambda row: (row[0], row[1]))
        return out

    def flight(self, required_ids: Iterable[int] | None = None):
        if self.t0_us is None:
            raise ValueError("capture is empty")
        required = None if required_ids is None else tuple(int(x) for x in required_ids)
        if required is not None and not required:
            raise ValueError("no active sensors")
        channels = {}
        for sid, items in self._channels.items():
            if required is not None and int(sid) not in required:
                continue
            acc_items = [(t, acc) for t, acc, _ in items if acc is not None]
            gyro_items = [(t, gyro) for t, _, gyro in items if gyro is not None]
            if len(acc_items) < 2 or len(gyro_items) < 2:
                continue
            t_acc, a_acc = _sorted_unique(
                [x[0] for x in acc_items], [x[1] for x in acc_items],
            )
            t_gyr, a_gyr = _sorted_unique(
                [x[0] for x in gyro_items], [x[1] for x in gyro_items],
            )
            # BMI160 may put acc and gyro into separate FIFO frames; align them
            # on the union of their timestamps before common resampling.
            t = np.unique(np.concatenate([t_acc, t_gyr]))
            acc = np.column_stack([
                np.interp(t, t_acc, a_acc[:, j]) for j in range(3)
            ])
            gyro = np.column_stack([
                np.interp(t, t_gyr, a_gyr[:, j]) for j in range(3)
            ])
            channels[int(sid)] = ((t - self.t0_us) * 1e-6, acc, gyro)
        if required is not None:
            missing = [sid for sid in required if sid not in channels]
            if missing:
                raise ValueError(f"missing complete samples for sensors {missing}")
        if not channels:
            raise ValueError("capture has no complete sensor channels")
        return flight_from_channels(channels)


def _sorted_unique(times, values):
    t = np.asarray(times, float)
    v = np.asarray(values, float)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    _, index = np.unique(t, return_index=True)
    return t[index], v[index]


def _apply_biases(
    flight: Flight,
    gyro_bias: dict[int, np.ndarray],
    acc_bias: dict[int, np.ndarray],
) -> Flight:
    gyro = flight.gyro.copy()
    acc = flight.acc.copy()
    ids = flight.sensor_ids or tuple(range(flight.n_sensors))
    for row, sid in enumerate(ids):
        if sid in gyro_bias:
            gyro[row] -= gyro_bias[sid]
        if sid in acc_bias:
            acc[row] -= acc_bias[sid]
    return Flight(flight.t, gyro, acc, flight.sensor_ids)


def _json_vector(value) -> list[float]:
    return [float(x) for x in np.asarray(value, float).ravel()]


class Experiment:
    """Stateful experiment controller; feed it decoded live batches."""

    def __init__(self, info: protocol.StartInfo, config: ExperimentConfig | None = None):
        self.info = info
        self.config = config or ExperimentConfig()
        self.sensor_ids = protocol.active_sensor_ids(info)
        self.lost_sensor_ids: list[int] = []
        self._last_seen_us: dict[int, float] = {}
        self._stream_first_us: float | None = None
        self._stream_last_us: float | None = None
        device_info = {
            "sensor_ids": list(self.sensor_ids),
            "sensor_count": info.sensor_count,
            "sensor_mask": info.sensor_mask,
            "odr_hz": info.odr_hz,
            "acc_range": info.acc_range,
            "gyr_range": info.gyr_range,
            "acc_filter": info.acc_filter,
            "gyr_filter": info.gyr_filter,
            "fifo_time": info.fifo_time,
        }
        self.store = ExperimentStore(
            self.config.reports_dir,
            self.config.body_id,
            device_info=device_info,
            raw_flush_s=self.config.raw_flush_s,
        )
        self.campaign = Campaign()
        self.gyro_bias: dict[int, np.ndarray] = {}
        self.acc_bias: dict[int, np.ndarray] = {}
        self.calibration_meta: dict | None = None
        self.shape_fit = None
        self.shape_error: str | None = None
        self.scale_result = None
        self.scale_error: str | None = None
        self.throws: list[dict] = []
        self.pendulums: list[dict] = []
        self.report: dict | None = None
        self.status = "ready"
        self._capture: CaptureBuffer | None = None
        self._capture_kind: str | None = None
        self._capture_meta: dict = {}
        self._capture_started_at: str | None = None
        self._next_check_us = 0.0
        self._n_throw = 0
        self._n_pendulum = 0
        self._n_calibration = 0
        self._closed = False
        self._save_summary()

    # ---- public controls -------------------------------------------------
    def start_calibration(self) -> None:
        self._arm("calibration", {})
        self.status = "calibrating: keep the body still"

    def start_throw(self) -> None:
        self._arm("throw", {})
        self.status = "throw armed: hold still, then push and land on cushion"

    def start_pendulum(self, mass_kg: float, distance_m: float) -> None:
        if mass_kg <= 0 or distance_m <= 0:
            raise ValueError("mass and pendulum arm length must be positive")
        self.campaign.mass_kg = float(mass_kg)
        self._arm("pendulum", {
            "mass_kg": float(mass_kg),
            "distance_m": float(distance_m),
        })
        self.status = "pendulum armed: deflect and release the body"

    def reset_campaign(self) -> None:
        """Drop accumulated measurements and calibration, keep raw files."""
        self._cancel_capture("reset")
        self.campaign = Campaign(mass_kg=self.campaign.mass_kg)
        self.gyro_bias.clear()
        self.acc_bias.clear()
        self.calibration_meta = None
        self.shape_fit = None
        self.shape_error = None
        self.scale_result = None
        self.scale_error = None
        self.throws.clear()
        self.pendulums.clear()
        self.store.event("campaign_reset")
        self.status = "campaign reset"
        self._save_summary()

    def feed(self, sid: int, samples) -> None:
        """Consume one batch of (t_us, acc, gyro) samples for sensor sid."""
        if self._closed:
            return
        sid = int(sid)
        batch_last = None
        for t_us, acc, gyro in samples:
            t_us = float(t_us)
            self.store.write_raw(sid, t_us, acc, gyro)
            if self._capture is not None:
                self._capture.add(sid, t_us, acc, gyro)
            if batch_last is None or t_us > batch_last:
                batch_last = t_us
        if batch_last is not None:
            timeout_us = float(self.config.sensor_lost_s) * 1e6
            if (self._stream_last_us is not None and timeout_us > 0
                    and batch_last - self._stream_last_us > timeout_us):
                # Global pause in the stream: shift liveness clocks so a pause
                # is not mistaken for one particular sensor dying.
                gap = batch_last - self._stream_last_us
                if self._stream_first_us is not None:
                    self._stream_first_us += gap
                for key, value in list(self._last_seen_us.items()):
                    self._last_seen_us[key] = value + gap
            if self._stream_first_us is None:
                self._stream_first_us = batch_last
            self._stream_last_us = (
                batch_last if self._stream_last_us is None
                else max(self._stream_last_us, batch_last)
            )
            if sid in self.sensor_ids:
                previous = self._last_seen_us.get(sid)
                self._last_seen_us[sid] = (
                    batch_last if previous is None else max(previous, batch_last)
                )
            self._update_sensor_liveness()
        self.store.maybe_flush()
        if self._capture is not None:
            self._process_capture()

    def close(self) -> None:
        if self._closed:
            return
        if self._capture is not None:
            self._cancel_capture("session closed")
        self._save_summary()
        self.store.close()
        self._closed = True

    # ---- capture state machine ------------------------------------------
    def _update_sensor_liveness(self) -> None:
        """Drop sensors that stopped delivering data (e.g. a dead IMU)."""
        timeout_us = float(self.config.sensor_lost_s) * 1e6
        if timeout_us <= 0 or self._stream_last_us is None or not self.sensor_ids:
            return
        lost = []
        for sid in self.sensor_ids:
            last = self._last_seen_us.get(sid)
            age = (
                self._stream_last_us - self._stream_first_us
                if last is None
                else self._stream_last_us - last
            )
            if age >= timeout_us:
                lost.append(sid)
        if lost:
            self._mark_sensors_lost(lost, reason="timeout")

    def _mark_sensors_lost(self, lost: Iterable[int], *, reason: str) -> None:
        wanted = {int(sid) for sid in lost}
        lost = [sid for sid in self.sensor_ids if sid in wanted]
        if not lost:
            return
        self.sensor_ids = tuple(sid for sid in self.sensor_ids if sid not in lost)
        self.lost_sensor_ids.extend(lost)
        self.store.event(
            "sensor_lost",
            sensors=lost,
            remaining=list(self.sensor_ids),
            reason=reason,
            stream_time_us=self._stream_last_us,
        )
        remaining = ", ".join(f"S{sid}" for sid in self.sensor_ids) or "none"
        self.status = f"sensor(s) {lost} lost; active: {remaining}"
        self._save_summary()

    def _arm(self, kind: str, meta: dict) -> None:
        if self._capture is not None:
            self._cancel_capture("re-armed")
        self._capture = CaptureBuffer()
        self._capture_kind = kind
        self._capture_meta = dict(meta)
        self._capture_started_at = utc_now()
        self._next_check_us = 0.0
        self.store.event(
            "capture_armed", kind=kind, meta=meta,
            sensor_ids=list(self.sensor_ids),
        )

    def _cancel_capture(self, reason: str) -> None:
        if self._capture is None:
            return
        self.store.event(
            "capture_cancelled",
            kind=self._capture_kind,
            reason=reason,
            duration_s=self._capture.duration_s,
        )
        self._capture = None
        self._capture_kind = None
        self._capture_meta = {}

    def _process_capture(self) -> None:
        capture = self._capture
        kind = self._capture_kind
        if capture is None or kind is None or capture.t1_us is None:
            return
        if kind == "calibration":
            if capture.duration_s >= self.config.static_window_s:
                self._finish_calibration(capture)
            return
        if not self.sensor_ids:
            self._fail_capture("no active sensors")
            return
        if capture.t1_us < self._next_check_us:
            return
        self._next_check_us = capture.t1_us + self.config.search_interval_s * 1e6

        max_capture = (
            self.config.throw_segment.max_capture_s
            if kind == "throw"
            else self.config.oscillation_segment.max_capture_s
        )
        try:
            raw_flight = capture.flight(required_ids=self.sensor_ids)
        except ValueError as exc:
            if capture.duration_s >= max_capture:
                self._fail_capture(f"cannot build synchronized flight: {exc}")
            else:
                self.status = f"{kind}: collecting ({exc})"
            return
        calibrated = _apply_biases(raw_flight, self.gyro_bias, self.acc_bias)
        if kind == "throw":
            result = search_flight(calibrated, self.config.throw_segment)
        else:
            result = search_oscillation(calibrated, self.config.oscillation_segment)
        if result.state == "pending":
            self.status = f"{kind}: {result.reason}"
            return
        if result.failed:
            self._fail_capture(result.reason, result.diagnostics)
            return
        if kind == "throw":
            self._finish_throw(capture, raw_flight, result.segment)
        else:
            self._finish_pendulum(capture, raw_flight, calibrated, result.segment)

    def _fail_capture(self, reason: str, diagnostics: dict | None = None) -> None:
        capture = self._capture
        self.store.event(
            "capture_failed",
            kind=self._capture_kind,
            reason=reason,
            duration_s=None if capture is None else capture.duration_s,
            diagnostics=diagnostics or {},
        )
        self.status = f"{self._capture_kind or 'capture'} failed: {reason}"
        self._capture = None
        self._capture_kind = None
        self._capture_meta = {}

    def _save_rows(self, name: str, rows) -> dict[str, str]:
        capture_path = self.store.save_capture(name, rows)
        return {"capture": capture_path.relative_to(self.store.directory).as_posix()}

    def _finish_calibration(self, capture: CaptureBuffer) -> None:
        gyro_bias: dict[int, np.ndarray] = {}
        acc_bias: dict[int, np.ndarray] = {}
        raw_gravity: dict[int, float] = {}
        warnings: list[str] = []
        limits = limits_for_odr(self.info.odr_hz)
        usable = []
        for sid in self.sensor_ids:
            samples = capture.samples(sid)
            acc = np.array([a for _, a, _ in samples if a is not None], float)
            gyro = np.array([g for _, _, g in samples if g is not None], float)
            if (len(acc) < MIN_CALIBRATION_SAMPLES
                    or len(gyro) < MIN_CALIBRATION_SAMPLES):
                continue
            usable.append(sid)
        if not usable:
            self._fail_capture("no sensor data in static window")
            return
        missing = [sid for sid in self.sensor_ids if sid not in usable]
        if missing:
            self._mark_sensors_lost(missing, reason="no static data")
        for sid in usable:
            samples = capture.samples(sid)
            acc = np.array([a for _, a, _ in samples if a is not None], float)
            gyro = np.array([g for _, _, g in samples if g is not None], float)
            if (np.max(np.std(acc, axis=0)) > limits.rest_acc_std
                    or np.max(np.std(gyro, axis=0)) > limits.rest_gyro_std):
                self._fail_capture(f"sensor {sid}: body is not still")
                return
            bias = static_bias(Vec3(*acc.mean(axis=0)), Vec3(*gyro.mean(axis=0)))
            if bias is None:
                self._fail_capture(f"sensor {sid}: implausible gravity magnitude")
                return
            gb, ab = bias
            gyro_bias[sid] = np.array(gb, float)
            acc_bias[sid] = np.array(ab, float)
            mean_norm = float(abs(Vec3(*acc.mean(axis=0))))
            raw_gravity[sid] = mean_norm
            if abs(mean_norm - G0) > RAW_GRAVITY_WARN_M_S2:
                warnings.append(
                    f"sensor {sid}: raw |a|={mean_norm:.3f} m/s^2 "
                    f"(g={G0:.3f})"
                )
        self.gyro_bias = gyro_bias
        self.acc_bias = acc_bias
        self.campaign.set_calibration(self.gyro_bias, self.acc_bias)
        self._n_calibration += 1
        name = f"calibration_{self._n_calibration:03d}"
        files = self._save_rows(name, capture.rows())
        meta = {
            "captured_at": self._capture_started_at,
            "finished_at": utc_now(),
            "window_s": capture.duration_s,
            "sensor_ids": list(usable),
            "gyro_bias_rad_s": {
                str(sid): _json_vector(vec) for sid, vec in self.gyro_bias.items()
            },
            "acc_bias_m_s2": {
                str(sid): _json_vector(vec) for sid, vec in self.acc_bias.items()
            },
            "raw_acc_norm_m_s2": {
                str(sid): float(value) for sid, value in raw_gravity.items()
            },
            "warnings": warnings,
            "files": files,
        }
        self.calibration_meta = meta
        self.store.write_json("calibration.json", meta)
        self.store.event("calibration_done", **meta)
        self.status = f"calibrated {len(usable)} sensor(s)"
        if warnings:
            self.status += f"; warning: {warnings[0]}"
        self._capture = None
        self._capture_kind = None
        self._capture_meta = {}
        self._save_summary()

    def _markers_s(self, raw_flight: Flight, segment) -> dict[str, float]:
        base = float(raw_flight.t[0])
        return {
            key: float(raw_flight.t[idx] - base)
            for key, idx in segment.markers.items()
        }

    def _window_rows(self, capture: CaptureBuffer, raw_flight: Flight, segment):
        start_us = capture.t0_us + raw_flight.t[segment.start] * 1e6
        end_us = capture.t0_us + raw_flight.t[segment.end - 1] * 1e6
        return capture.rows(start_us, end_us)

    def _finish_throw(self, capture: CaptureBuffer, raw_flight: Flight, segment) -> None:
        raw_window = segment.slice(raw_flight)
        self.campaign.add_flight(raw_window)
        self._n_throw += 1
        name = f"throw_{self._n_throw:03d}"
        files = self._save_rows(name, capture.rows())
        files["window"] = self.store.save_window(
            name, self._window_rows(capture, raw_flight, segment),
        ).relative_to(self.store.directory).as_posix()
        self._refit_shape()
        entry = {
            "index": self._n_throw,
            "label": name,
            "captured_at": self._capture_started_at,
            "finished_at": utc_now(),
            "sensor_ids": list(raw_flight.sensor_ids or self.sensor_ids),
            "markers_s": self._markers_s(raw_flight, segment),
            "diagnostics": segment.diagnostics,
            "shape_diagnostics": (
                None if self.shape_fit is None else self.shape_fit.diagnostics
            ),
            "files": files,
        }
        self.throws.append(entry)
        self.store.save_attempt_json(name, entry)
        self.store.event(
            "throw_done",
            label=name,
            diagnostics=segment.diagnostics,
            shape_error=self.shape_error,
        )
        if self.shape_fit is not None:
            moments = self.shape_fit.body.principal().moments
            self.status = (
                f"{name}: shape I/tr = "
                f"{moments[0]:.3f}, {moments[1]:.3f}, {moments[2]:.3f}"
            )
        else:
            self.status = f"{name}: saved; shape error: {self.shape_error}"
        self._capture = None
        self._capture_kind = None
        self._capture_meta = {}
        self._save_summary()

    def _finish_pendulum(
        self,
        capture: CaptureBuffer,
        raw_flight: Flight,
        calibrated: Flight,
        segment,
    ) -> None:
        mass = float(self._capture_meta["mass_kg"])
        distance = float(self._capture_meta["distance_m"])
        cal_window = segment.slice(calibrated)
        try:
            fit = fit_oscillation(cal_window.t, cal_window.gyro[0])
        except Exception as exc:
            self._fail_capture(f"oscillation fit failed: {exc}")
            return
        self._n_pendulum += 1
        name = f"pendulum_{self._n_pendulum:03d}"
        axis_ids = cal_window.sensor_ids or raw_flight.sensor_ids
        sensor_id = None if axis_ids is None else int(axis_ids[0])
        record = PendulumRecord(
            name, fit, mass, distance, sensor_id=sensor_id,
        )
        try:
            moment = record.moment()
        except Exception as exc:
            self._fail_capture(f"pendulum moment failed: {exc}")
            return
        self.campaign.mass_kg = mass
        self.campaign.add_pendulum(record)
        self._refit_absolute()
        files = self._save_rows(name, capture.rows())
        files["window"] = self.store.save_window(
            name, self._window_rows(capture, raw_flight, segment),
        ).relative_to(self.store.directory).as_posix()
        entry = {
            "index": self._n_pendulum,
            "label": name,
            "captured_at": self._capture_started_at,
            "finished_at": utc_now(),
            "mass_kg": mass,
            "distance_m": distance,
            "omega0_rad_s": float(fit.omega0),
            "omega0_error_rad_s": float(fit.omega0_error),
            "gamma_rad_s": float(fit.gamma),
            "period_s": float(fit.period),
            "fit_rms": float(fit.rms),
            "axis_in_B": _json_vector(fit.axis),
            "moment_kg_m2": float(moment.moment),
            "sigma_kg_m2": float(moment.sigma),
            "markers_s": self._markers_s(raw_flight, segment),
            "diagnostics": segment.diagnostics,
            "files": files,
        }
        self.pendulums.append(entry)
        self.store.save_attempt_json(name, entry)
        self.store.event(
            "pendulum_done",
            label=name,
            moment_kg_m2=float(moment.moment),
            scale_error=self.scale_error,
        )
        if self.scale_result is not None:
            moments = self.scale_result.body.principal().moments
            self.status = (
                f"{name}: I = {moments[0]:.6f}, {moments[1]:.6f}, "
                f"{moments[2]:.6f} kg*m^2"
            )
        else:
            self.status = f"{name}: moment {moment.moment:.6f} kg*m^2 saved"
        self._capture = None
        self._capture_kind = None
        self._capture_meta = {}
        self._save_summary()

    # ---- fitting and reports -------------------------------------------
    def _refit_shape(self) -> None:
        try:
            self.shape_fit = self.campaign.fit_shape()
            self.shape_error = None
        except Exception as exc:
            self.shape_fit = None
            self.shape_error = str(exc)
        self._refit_absolute()

    def _refit_absolute(self) -> None:
        if self.shape_fit is None or not self.campaign.pendulums:
            self.scale_result = None
            self.scale_error = None
            return
        try:
            self.scale_result = self.campaign.fit_absolute(self.shape_fit.body)
            self.scale_error = None
        except Exception as exc:
            self.scale_result = None
            self.scale_error = str(exc)

    def _save_summary(self) -> None:
        report = build_report(
            updated_at=utc_now(),
            mass_kg=self.campaign.effective_mass(),
            calibration=self.calibration_meta,
            sensor_ids=tuple(self.sensor_ids),
            shape_fit=self.shape_fit,
            shape_error=self.shape_error,
            scale_result=self.scale_result,
            scale_error=self.scale_error,
            throws=self.throws,
            pendulums=self.pendulums,
        )
        self.report = report
        self.store.write_json("summary.json", report)
        self.store.write_text("summary.md", format_markdown(report))
