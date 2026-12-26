"""Калибровка смещений, опорного направления гравитации и системы тела."""

import math
from dataclasses import dataclass

from .math3d import Quat, Vec3
from .noise import G0

_WORLD_UP = Vec3(0.0, 0.0, 1.0)
# Отбрасываем явно некорректные показания акселерометра при калибровке.
_ACC_MIN_G = 0.5
_ACC_MAX_G = 1.5
# Постоянная времени первого порядка обновления смещения гироскопа в покое.
_BIAS_TAU_S = 1.0
# Предупреждаем, если сырой |a| в покое далёк от g: одной позы для полной
# калибровки смещения/масштаба недостаточно.
RAW_GRAVITY_WARN_M_S2 = 0.20


def static_bias(mean_acc: Vec3, mean_gyro: Vec3) -> tuple[Vec3, Vec3] | None:
    """Оценить смещения гироскопа и акселерометра по одному окну покоя.

    Средний вектор акселерометра задаёт направление верха (+Z мира); его
    отклонение от g вдоль этого направления становится acc_bias. Полный
    3D-вектор смещения акселерометра по одной позе не наблюдается.
    """
    n = abs(mean_acc)
    if not (_ACC_MIN_G * G0 <= n <= _ACC_MAX_G * G0):
        return None
    up = mean_acc / n
    return mean_gyro, mean_acc - up * G0


@dataclass
class Calibration:
    """Изменяемое состояние калибровки одного датчика.

    gyro_bias   смещение нулевой угловой скорости (ZARU и интегральный член Махони)
    acc_bias    смещение акселерометра вдоль откалиброванного направления гравитации
    body_offset q_body = q * body_offset, переводит ориентацию датчика в позу тела
    """

    gyro_bias: Vec3 = Vec3(0.0, 0.0, 0.0)
    acc_bias: Vec3 = Vec3(0.0, 0.0, 0.0)
    body_offset: Quat = Quat.identity()
    calibrated: bool = False
    body_calibrated: bool = False

    def calibrate_gravity(self, mean_acc: Vec3, mean_gyro: Vec3) -> Quat | None:
        """Задать смещения и начальную ориентацию по среднему окна покоя.

        Средний вектор акселерометра задаёт верх (+Z мира), его отклонение от g
        становится acc_bias; средняя угловая скорость — gyro_bias.
        Возвращает начальный кватернион q или None, если |acc| неправдоподобно.
        """
        bias = static_bias(mean_acc, mean_gyro)
        if bias is None:
            return None
        gyro_bias, acc_bias = bias
        up = mean_acc / abs(mean_acc)
        q = Quat.from_two_vectors(up, _WORLD_UP)
        self.gyro_bias = gyro_bias
        self.acc_bias = acc_bias
        self.body_offset = Quat.identity()
        self.body_calibrated = False
        self.calibrated = True
        return q

    def calibrate_body_flat(self, q: Quat) -> None:
        """Использовать ориентацию q как плоскую опорную позу тела."""
        self.body_offset = q.conjugate()
        self.body_calibrated = True

    def q_body(self, q: Quat) -> Quat:
        """Ориентация модели тела относительно плоской опорной позы."""
        return q * self.body_offset

    def update_gyro_bias(self, gyro_mean: Vec3, dt: float) -> None:
        """Экспоненциальное ZARU-обновление gyro_bias к среднему в покое."""
        alpha = 1.0 - math.exp(-dt / _BIAS_TAU_S)
        self.gyro_bias = self.gyro_bias + (gyro_mean - self.gyro_bias) * alpha
