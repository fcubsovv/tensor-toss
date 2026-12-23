"""Шумовая модель BMI160, коэффициенты Махони и производные пороги.

Типичные плотности шума из даташита:
  гироскоп     0.008 град/с/sqrt(Гц) = 1.396e-4 рад/с/sqrt(Гц)
  акселерометр 180 ug/sqrt(Гц)       = 180e-6 g/sqrt(Гц)

Явный комплементарный фильтр Махони на SO(3):
  kp = gyro_noise / tilt_noise = 0.7757 1/с
       (стационарный коэффициент Калмана-Бьюси одномерного фильтра наклона)
  ki = kp^2 / 4 = 0.1504 1/с^2
       (критически демпфированный наблюдатель смещения гироскопа:
        s^2 + kp*s + ki = 0)
"""

import math
from dataclasses import dataclass

G0 = 9.80665

_ACC_NOISE_G = 180e-6
_GYRO_NOISE_RAD_S = math.radians(0.008)

KP = _GYRO_NOISE_RAD_S / _ACC_NOISE_G
KI = KP * KP / 4.0

# Акселерометру доверяем как направлению гравитации только в пределах
# стольких стандартных отклонений |a| = g; sigma следует из плотности шума
# даташита и полосы Найквиста (ODR / 2). У реальных датчиков есть ещё
# смещение нуля, которое одноточечная калибровка не убирает полностью,
# поэтому допуск никогда не становится уже 10% от g.
_GATE_SIGMAS = 3.0
_ACC_GATE_FRACTION = 0.10

# Статистика покоя использует 5 sigma той же шумовой модели датчика.
_REST_STD_SIGMAS = 5.0
# В покое средняя угловая скорость должна быть в этих пределах от текущей
# оценки смещения. Более медленные вращения неотличимы от дрейфа смещения.
REST_GYRO_MAX_RAD_S = math.radians(0.5)


@dataclass(frozen=True)
class NoiseLimits:
    """Пороги, полученные из шума для одной частоты дискретизации."""

    acc_gate: float
    rest_acc_std: float
    rest_gyro_std: float


def limits_for_odr(odr_hz: float) -> NoiseLimits:
    """Получить допуск по гравитации и пороги покоя из ODR и шума даташита."""
    bandwidth = math.sqrt(odr_hz / 2.0)
    sigma_acc = _ACC_NOISE_G * G0 * bandwidth
    sigma_gyro = _GYRO_NOISE_RAD_S * bandwidth
    return NoiseLimits(
        acc_gate=max(_GATE_SIGMAS * sigma_acc, _ACC_GATE_FRACTION * G0),
        rest_acc_std=_REST_STD_SIGMAS * sigma_acc,
        rest_gyro_std=_REST_STD_SIGMAS * sigma_gyro,
    )
