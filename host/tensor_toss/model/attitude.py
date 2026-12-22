"""Mahony attitude filter, linear acceleration and high-level estimator.

Conventions:
  sensor frame = BMI160 axes
  world frame  = Z up; at rest accelerometer reads +g along +Z, gravity is -Z
  quaternion   = (w, x, y, z), maps sensor vectors to world vectors
  body frame   = model frame, calibrated by calibrate_body_flat()

Noise thresholds and filter gains are in noise.py; stationary-window checks
are in rest.py; calibration state and procedures are in calibration.py.
"""

from .calibration import Calibration
from .math3d import (
    Quat,
    Vec3,
    add,
    cross,
    norm,
    normalize,
    quat_conj,
    quat_integrate,
    quat_rotate,
    scale,
    sub,
)
from .noise import G0, KI, KP, limits_for_odr
from .rest import MAX_GAP_S, RestDetector

_WORLD_UP = (0.0, 0.0, 1.0)


class MahonyFilter:
    """One-step explicit complementary filter on SO(3).

    The accelerometer supplies the measured gravity direction when its
    magnitude is within acc_gate of g. The corrected angular rate is
    omega = gyro - bias + kp * e, with integral bias term -ki * e.
    """

    def __init__(self, acc_gate: float, kp: float = KP, ki: float = KI):
        self.acc_gate = acc_gate
        self._kp = kp
        self._ki = ki

    def gravity_error(self, q: Quat, acc: Vec3) -> Vec3:
        """Tilt innovation e = v_meas x v_est (zero outside the gate)."""
        if abs(norm(acc) - G0) > self.acc_gate:
            return (0.0, 0.0, 0.0)
        v_meas = normalize(acc)
        v_est = quat_rotate(quat_conj(q), _WORLD_UP)
        return cross(v_meas, v_est)

    def update(
        self,
        q: Quat,
        gyro_bias: Vec3,
        gyro: Vec3,
        acc: Vec3,
        dt: float,
    ) -> tuple[Quat, Vec3]:
        """Return (q_new, gyro_bias_new) for bias-corrected acc and gyro."""
        e = self.gravity_error(q, acc)
        bias = sub(gyro_bias, scale(e, self._ki * dt))
        omega = add(sub(gyro, bias), scale(e, self._kp))
        return quat_integrate(q, omega, dt), bias


def linear_acceleration_world(q: Quat, acc_corrected: Vec3) -> Vec3:
    """World-frame linear acceleration: R(q) * (a - acc_bias) - g * e_z."""
    return sub(quat_rotate(q, acc_corrected), scale(_WORLD_UP, G0))


class AttitudeEstimator:
    """Composition of rest detector, calibration and Mahony filter."""

    def __init__(self, odr_hz: float):
        limits = limits_for_odr(odr_hz)
        self._rest = RestDetector(odr_hz, limits)
        self._filter = MahonyFilter(limits.acc_gate)
        self._calibration = Calibration()

        self.acc_gate = limits.acc_gate
        self.q: Quat = (1.0, 0.0, 0.0, 0.0)
        self.acc_body: Vec3 = (0.0, 0.0, 0.0)
        self.gyro_body: Vec3 = (0.0, 0.0, 0.0)
        self.linear_acc_world: Vec3 = (0.0, 0.0, 0.0)
        self._prev_t_us: int | None = None

    @property
    def calibration(self) -> Calibration:
        return self._calibration

    @property
    def calibrated(self) -> bool:
        return self._calibration.calibrated

    @property
    def body_calibrated(self) -> bool:
        return self._calibration.body_calibrated

    @property
    def gyro_bias(self) -> Vec3:
        return self._calibration.gyro_bias

    @property
    def acc_bias(self) -> Vec3:
        return self._calibration.acc_bias

    @property
    def body_offset(self) -> Quat:
        return self._calibration.body_offset

    @property
    def has_samples(self) -> bool:
        return self._rest.has_samples

    @property
    def is_resting(self) -> bool:
        return self._rest.is_resting(
            self._calibration.gyro_bias,
            self._calibration.acc_bias,
        )

    @property
    def q_body(self) -> Quat:
        return self._calibration.q_body(self.q)

    def calibrate(self) -> bool:
        """Align the quiet window mean up vector with +Z (gravity -Z)."""
        if not self._rest.steady:
            return False
        q = self._calibration.calibrate_gravity(
            self._rest.mean_acc,
            self._rest.mean_gyro,
        )
        if q is None:
            return False
        self.q = q
        self.linear_acc_world = (0.0, 0.0, 0.0)
        return True

    def calibrate_body_flat(self) -> bool:
        """Use the current rest pose as the body's flat-on-table reference."""
        if not self.calibrate():
            return False
        self._calibration.calibrate_body_flat(self.q)
        return True

    def update(self, t_us, acc, gyro) -> None:
        if acc is None or gyro is None:
            return
        self.acc_body = acc
        self.gyro_body = gyro

        dt = None
        if self._prev_t_us is not None:
            dt = (t_us - self._prev_t_us) * 1e-6
            if dt > MAX_GAP_S:
                self._rest.clear()
        self._prev_t_us = t_us
        self._rest.add(acc, gyro)

        if not self._calibration.calibrated or dt is None or dt <= 0.0:
            return

        # Stationary zero-rate update: at rest the gyro measures only its
        # bias. Pull the bias smoothly towards the window mean, all axes.
        if self.is_resting:
            self._calibration.update_gyro_bias(self._rest.mean_gyro, dt)

        acc_corrected = sub(acc, self._calibration.acc_bias)
        self.q, self._calibration.gyro_bias = self._filter.update(
            self.q,
            self._calibration.gyro_bias,
            gyro,
            acc_corrected,
            dt,
        )
        self.linear_acc_world = linear_acceleration_world(
            self.q,
            acc_corrected,
        )
