"""Attitude and linear acceleration from gyroscope + accelerometer.

Mahony explicit complementary filter on SO(3). Gains are derived from the
BMI160 datasheet noise densities and critical damping:

  gyro noise density   0.008 deg/s/sqrt(Hz) = 1.396e-4 rad/s/sqrt(Hz)
  accel noise density  180 ug/sqrt(Hz)      = 180e-6 rad/sqrt(Hz) in tilt

  kp = gyro_noise / tilt_noise = 0.7757 1/s
       (steady-state Kalman-Bucy gain of a 1-D tilt complementary filter)
  ki = kp^2 / 4 = 0.1504 1/s^2
       (critically damped gyro-bias observer: s^2 + kp*s + ki = 0)

Conventions:
  sensor frame = BMI160 axes
  world frame  = Z up; at rest accelerometer reads +g along +Z, gravity is -Z
  quaternion   = (w, x, y, z), maps sensor vectors to world vectors
  body frame   = model frame, calibrated by calibrate_body_flat()
"""

import math

from .math3d import (
    add,
    cross,
    norm,
    normalize,
    quat_conj,
    quat_from_axis_angle,
    quat_from_two_vectors,
    quat_mul,
    quat_normalize,
    quat_rotate,
    scale,
    sub,
)

G0 = 9.80665
_WORLD_UP = (0.0, 0.0, 1.0)

# Bosch BMI160 datasheet typical noise densities.
_ACC_NOISE_G = 180e-6                    # g / sqrt(Hz)
_GYRO_NOISE_RAD_S = math.radians(0.008)  # rad/s / sqrt(Hz)

KP = _GYRO_NOISE_RAD_S / _ACC_NOISE_G  # 1/s
KI = KP * KP / 4.0                     # 1/s^2

# The accelerometer is trusted as a gravity direction only within this many
# standard deviations of |a| = g; sigma follows from the datasheet noise
# density and the Nyquist bandwidth (ODR / 2).
_GATE_SIGMAS = 3.0


class AttitudeEstimator:
    """Mahony attitude filter plus world-frame linear acceleration."""

    def __init__(self, odr_hz):
        sigma_acc = _ACC_NOISE_G * G0 * math.sqrt(odr_hz / 2.0)
        self.acc_gate = _GATE_SIGMAS * sigma_acc

        self.q = (1.0, 0.0, 0.0, 0.0)
        self.body_offset = (1.0, 0.0, 0.0, 0.0)
        self.body_calibrated = False
        self.gyro_bias = (0.0, 0.0, 0.0)
        self.acc_bias = (0.0, 0.0, 0.0)
        self.acc_body = (0.0, 0.0, 0.0)
        self.gyro_body = (0.0, 0.0, 0.0)
        self.linear_acc_world = (0.0, 0.0, 0.0)
        self.calibrated = False

        self._latest_acc = None
        self._latest_gyro = None
        self._prev_t_us = None

    def calibrate(self):
        """Take the latest rest sample: align measured up with +Z, gravity -Z."""
        if self._latest_acc is None or self._latest_gyro is None:
            return False
        n = norm(self._latest_acc)
        if n == 0.0:
            return False
        u = scale(self._latest_acc, 1.0 / n)
        self.q = quat_from_two_vectors(u, _WORLD_UP)
        self.body_offset = (1.0, 0.0, 0.0, 0.0)
        self.body_calibrated = False
        self.acc_bias = sub(self._latest_acc, scale(u, G0))
        self.gyro_bias = self._latest_gyro
        self.linear_acc_world = (0.0, 0.0, 0.0)
        self.calibrated = True
        return True

    def calibrate_body_flat(self):
        """Use the current rest pose as the body's flat-on-table reference.

        The model's flat face is treated as lying on the table at calibration;
        from then on the body model rotates relative to that reference pose.
        """
        if not self.calibrate():
            return False
        self.body_offset = quat_conj(self.q)
        self.body_calibrated = True
        return True

    @property
    def q_body(self):
        """Body/model orientation in world; equals q until body-calibrated."""
        return quat_mul(self.q, self.body_offset)

    def update(self, t_us, acc, gyro):
        if acc is None or gyro is None:
            return
        self.acc_body = acc
        self.gyro_body = gyro
        self._latest_acc = acc
        self._latest_gyro = gyro

        if self._prev_t_us is None:
            self._prev_t_us = t_us
            return
        dt = (t_us - self._prev_t_us) * 1e-6
        self._prev_t_us = t_us
        if not self.calibrated or dt <= 0.0:
            return

        a = sub(acc, self.acc_bias)

        # Mahony innovation from the gravity direction, only when the
        # accelerometer magnitude is consistent with |g|.
        e = (0.0, 0.0, 0.0)
        if abs(norm(a) - G0) <= self.acc_gate:
            v_meas = normalize(a)
            v_est = quat_rotate(quat_conj(self.q), _WORLD_UP)
            e = cross(v_meas, v_est)
            self.gyro_bias = sub(self.gyro_bias, scale(e, KI * dt))

        omega = add(sub(gyro, self.gyro_bias), scale(e, KP))
        wn = norm(omega)
        if wn > 1e-12:
            dq = quat_from_axis_angle(scale(omega, 1.0 / wn), wn * dt)
            self.q = quat_normalize(quat_mul(self.q, dq))

        self.linear_acc_world = sub(
            quat_rotate(self.q, a), scale(_WORLD_UP, G0)
        )
