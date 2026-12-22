"""Attitude and linear acceleration from gyroscope + accelerometer.

Mahony explicit complementary filter on SO(3). Gains are derived from the
BMI160 datasheet noise densities and critical damping:

  gyro noise density   0.008 deg/s/sqrt(Hz) = 1.396e-4 rad/s/sqrt(Hz)
  accel noise density  180 ug/sqrt(Hz)      = 180e-6 rad/sqrt(Hz) in tilt

  kp = gyro_noise / tilt_noise = 0.7757 1/s
       (steady-state Kalman-Bucy gain of a 1-D tilt complementary filter)
  ki = kp^2 / 4 = 0.1504 1/s^2
       (critically damped gyro-bias observer: s^2 + kp*s + ki = 0)

At rest the gyroscope directly measures its own bias (zero angular rate
update, ZARU). A stationary window gives the mean rate and its spread; when
the body is at rest the bias is pulled smoothly towards that mean. Calibration
uses the same window mean: it only requires a quiet window (low spread), not
a zero gyro mean or |a| = g, because the window mean becomes the bias and the
accelerometer offset.

Conventions:
  sensor frame = BMI160 axes
  world frame  = Z up; at rest accelerometer reads +g along +Z, gravity is -Z
  quaternion   = (w, x, y, z), maps sensor vectors to world vectors
  body frame   = model frame, calibrated by calibrate_body_flat()
"""

import math
from collections import deque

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
# density and the Nyquist bandwidth (ODR / 2). Real sensors also have a
# zero-g offset that single-pose calibration cannot fully remove, so the
# gate never becomes tighter than 10% of g.
_GATE_SIGMAS = 3.0
_ACC_GATE_FRACTION = 0.10

# Calibration means and rest statistics use the last half second of samples.
_WINDOW_S = 0.5
# At rest the mean angular rate must stay within this distance of the current
# bias estimate. Slower rotations are indistinguishable from bias drift.
_REST_GYRO_MAX_RAD_S = math.radians(0.5)
_REST_STD_SIGMAS = 5.0
# Reject obviously broken accelerometer readings during calibration.
_CALIB_ACC_MIN_G = 0.5
_CALIB_ACC_MAX_G = 1.5
# First-order time constant of the stationary gyro-bias update.
_BIAS_TAU_S = 1.0
# A gap longer than this starts a fresh window (e.g. after a dropped link).
_MAX_DT_S = 0.25


class _SampleWindow:
    """Fixed-duration window with O(1) means and standard deviations."""

    def __init__(self, maxlen):
        self.maxlen = max(1, maxlen)
        self._items = deque()
        self._sum_a = [0.0, 0.0, 0.0]
        self._sum_g = [0.0, 0.0, 0.0]
        self._sum_aa = [0.0, 0.0, 0.0]
        self._sum_gg = [0.0, 0.0, 0.0]

    def clear(self):
        self._items.clear()
        for i in range(3):
            self._sum_a[i] = self._sum_aa[i] = 0.0
            self._sum_g[i] = self._sum_gg[i] = 0.0

    def _accumulate(self, item, sign):
        for i in range(3):
            a = item[i]
            g = item[3 + i]
            self._sum_a[i] += sign * a
            self._sum_aa[i] += sign * a * a
            self._sum_g[i] += sign * g
            self._sum_gg[i] += sign * g * g

    def add(self, acc, gyro):
        if len(self._items) == self.maxlen:
            self._accumulate(self._items.popleft(), -1.0)
        item = (acc[0], acc[1], acc[2], gyro[0], gyro[1], gyro[2])
        self._items.append(item)
        self._accumulate(item, 1.0)

    @property
    def count(self):
        return len(self._items)

    @property
    def full(self):
        return len(self._items) >= self.maxlen

    def mean_acc(self):
        n = len(self._items)
        return tuple(s / n for s in self._sum_a)

    def mean_gyro(self):
        n = len(self._items)
        return tuple(s / n for s in self._sum_g)

    def _max_std(self, sums, sumsq):
        n = len(self._items)
        best = 0.0
        for i in range(3):
            mean = sums[i] / n
            var = max(0.0, sumsq[i] / n - mean * mean)
            best = max(best, math.sqrt(var))
        return best

    def std_acc(self):
        return self._max_std(self._sum_a, self._sum_aa)

    def std_gyro(self):
        return self._max_std(self._sum_g, self._sum_gg)


class AttitudeEstimator:
    """Mahony attitude filter plus world-frame linear acceleration."""

    def __init__(self, odr_hz):
        sigma_acc = _ACC_NOISE_G * G0 * math.sqrt(odr_hz / 2.0)
        self.acc_gate = max(
            _GATE_SIGMAS * sigma_acc,
            _ACC_GATE_FRACTION * G0,
        )
        self._rest_acc_std = _REST_STD_SIGMAS * sigma_acc
        self._rest_gyro_std = (
            _REST_STD_SIGMAS * _GYRO_NOISE_RAD_S * math.sqrt(odr_hz / 2.0)
        )
        self._window = _SampleWindow(int(round(odr_hz * _WINDOW_S)))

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

    @property
    def has_samples(self):
        return self._window.count > 0

    def _window_steady(self):
        """True when sample spread is consistent with sensor noise."""
        w = self._window
        if w.count < 2:
            return False
        return (
            w.std_gyro() <= self._rest_gyro_std
            and w.std_acc() <= self._rest_acc_std
        )

    @property
    def is_resting(self):
        w = self._window
        if not w.full or not self._window_steady():
            return False
        gyro_delta = sub(w.mean_gyro(), self.gyro_bias)
        if norm(gyro_delta) > _REST_GYRO_MAX_RAD_S:
            return False
        a = sub(w.mean_acc(), self.acc_bias)
        return abs(norm(a) - G0) <= self.acc_gate

    def calibrate(self):
        """Align the window-averaged up vector with +Z, gravity -Z.

        The window mean gyro rate becomes the bias and the mean accelerometer
        vector defines up; its magnitude offset is stored in acc_bias.
        """
        if not self._window_steady():
            return False
        acc = self._window.mean_acc()
        n = norm(acc)
        if not (_CALIB_ACC_MIN_G * G0 <= n <= _CALIB_ACC_MAX_G * G0):
            return False
        u = scale(acc, 1.0 / n)
        self.q = quat_from_two_vectors(u, _WORLD_UP)
        self.body_offset = (1.0, 0.0, 0.0, 0.0)
        self.body_calibrated = False
        self.acc_bias = sub(acc, scale(u, G0))
        self.gyro_bias = self._window.mean_gyro()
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

        dt = None
        if self._prev_t_us is not None:
            dt = (t_us - self._prev_t_us) * 1e-6
            if dt > _MAX_DT_S:
                self._window.clear()
        self._prev_t_us = t_us
        self._window.add(acc, gyro)

        if not self.calibrated or dt is None or dt <= 0.0:
            return

        # Stationary zero-rate update: at rest the gyro measures only its
        # bias. Pull the bias smoothly towards the window mean, all axes.
        if self.is_resting:
            gyro_mean = self._window.mean_gyro()
            alpha = 1.0 - math.exp(-dt / _BIAS_TAU_S)
            self.gyro_bias = add(
                self.gyro_bias,
                scale(sub(gyro_mean, self.gyro_bias), alpha),
            )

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
