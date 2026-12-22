"""BMI160 noise model, Mahony gains and derived thresholds.

Datasheet typical noise densities:
  gyro   0.008 deg/s/sqrt(Hz) = 1.396e-4 rad/s/sqrt(Hz)
  accel  180 ug/sqrt(Hz)      = 180e-6 g/sqrt(Hz)

Mahony explicit complementary filter on SO(3):
  kp = gyro_noise / tilt_noise = 0.7757 1/s
       (steady-state Kalman-Bucy gain of a 1-D tilt complementary filter)
  ki = kp^2 / 4 = 0.1504 1/s^2
       (critically damped gyro-bias observer: s^2 + kp*s + ki = 0)
"""

import math
from dataclasses import dataclass

G0 = 9.80665

_ACC_NOISE_G = 180e-6
_GYRO_NOISE_RAD_S = math.radians(0.008)

KP = _GYRO_NOISE_RAD_S / _ACC_NOISE_G
KI = KP * KP / 4.0

# The accelerometer is trusted as a gravity direction only within this many
# standard deviations of |a| = g; sigma follows from the datasheet noise
# density and the Nyquist bandwidth (ODR / 2). Real sensors also have a
# zero-g offset that single-pose calibration cannot fully remove, so the
# gate never becomes tighter than 10% of g.
_GATE_SIGMAS = 3.0
_ACC_GATE_FRACTION = 0.10

# Rest statistics use 5 sigma of the same sensor noise model.
_REST_STD_SIGMAS = 5.0
# At rest the mean angular rate must stay within this distance of the current
# bias estimate. Slower rotations are indistinguishable from bias drift.
REST_GYRO_MAX_RAD_S = math.radians(0.5)


@dataclass(frozen=True)
class NoiseLimits:
    """Noise-derived thresholds for one sampling rate."""

    sigma_acc: float
    sigma_gyro: float
    acc_gate: float
    rest_acc_std: float
    rest_gyro_std: float


def limits_for_odr(odr_hz: float) -> NoiseLimits:
    """Derive gate and rest thresholds from ODR and datasheet noise."""
    bandwidth = math.sqrt(odr_hz / 2.0)
    sigma_acc = _ACC_NOISE_G * G0 * bandwidth
    sigma_gyro = _GYRO_NOISE_RAD_S * bandwidth
    return NoiseLimits(
        sigma_acc=sigma_acc,
        sigma_gyro=sigma_gyro,
        acc_gate=max(_GATE_SIGMAS * sigma_acc, _ACC_GATE_FRACTION * G0),
        rest_acc_std=_REST_STD_SIGMAS * sigma_acc,
        rest_gyro_std=_REST_STD_SIGMAS * sigma_gyro,
    )
