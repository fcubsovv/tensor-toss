"""Bias, gravity-reference and body-frame calibration."""

import math
from dataclasses import dataclass

from .math3d import Quat, Vec3
from .noise import G0

_WORLD_UP = Vec3(0.0, 0.0, 1.0)
# Reject obviously broken accelerometer readings during calibration.
_ACC_MIN_G = 0.5
_ACC_MAX_G = 1.5
# First-order time constant of the stationary gyro-bias update.
_BIAS_TAU_S = 1.0


@dataclass
class Calibration:
    """Mutable calibration state for one sensor.

    gyro_bias   zero-rate offset, tracked by ZARU and Mahony integral term
    acc_bias    accelerometer offset along the calibrated gravity direction
    body_offset q_body = q * body_offset, maps sensor attitude to body pose
    """

    gyro_bias: Vec3 = Vec3(0.0, 0.0, 0.0)
    acc_bias: Vec3 = Vec3(0.0, 0.0, 0.0)
    body_offset: Quat = Quat.identity()
    calibrated: bool = False
    body_calibrated: bool = False

    def calibrate_gravity(self, mean_acc: Vec3, mean_gyro: Vec3) -> Quat | None:
        """Set biases and initial attitude from a quiet window mean.

        The mean accelerometer vector defines up (+Z world) and its offset
        from g becomes acc_bias; the mean gyro rate becomes gyro_bias.
        Returns initial orientation q, or None if |acc| is implausible.
        """
        n = abs(mean_acc)
        if not (_ACC_MIN_G * G0 <= n <= _ACC_MAX_G * G0):
            return None
        up = mean_acc / n
        q = Quat.from_two_vectors(up, _WORLD_UP)
        self.gyro_bias = mean_gyro
        self.acc_bias = mean_acc - up * G0
        self.body_offset = Quat.identity()
        self.body_calibrated = False
        self.calibrated = True
        return q

    def calibrate_body_flat(self, q: Quat) -> None:
        """Use orientation q as the body's flat-on-table reference pose."""
        self.body_offset = q.conjugate()
        self.body_calibrated = True

    def q_body(self, q: Quat) -> Quat:
        """Orientation of the body model relative to its flat reference."""
        return q * self.body_offset

    def update_gyro_bias(self, gyro_mean: Vec3, dt: float) -> None:
        """Exponential ZARU update of gyro_bias towards the stationary mean."""
        alpha = 1.0 - math.exp(-dt / _BIAS_TAU_S)
        self.gyro_bias = self.gyro_bias + (gyro_mean - self.gyro_bias) * alpha
