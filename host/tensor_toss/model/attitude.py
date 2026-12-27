"""Фильтр ориентации Махони, линейное ускорение и оценка состояния.

Соглашения:
  система датчика = оси BMI160
  мировая система = Z вверх; в покое акселерометр видит +g вдоль +Z,
                    гравитация направлена вдоль -Z
  кватернион      = (w, x, y, z), переводит векторы датчика в мировые
  система тела    = система модели, калибруется через calibrate_body_flat()

Пороги шума и коэффициенты фильтра — в noise.py; проверка покоя —
в rest.py; состояние и процедуры калибровки — в calibration.py.
"""

import math

from .calibration import Calibration
from .math3d import Quat, Vec3
from .noise import G0, KI, KP, limits_for_odr
from .rest import MAX_GAP_S, SampleWindow

_WORLD_UP = Vec3(0.0, 0.0, 1.0)


class MahonyFilter:
    """Одношаговый явный комплементарный фильтр на SO(3).

    Акселерометр задаёт измеренное направление гравитации, когда модуль
    ускорения отличается от g не более чем на acc_gate. Скорректированная
    угловая скорость: omega = gyro - bias + kp * e, интегральный член
    смещения: -ki * e.
    """

    def __init__(self, acc_gate: float, kp: float = KP, ki: float = KI):
        self.acc_gate = acc_gate
        self._kp = kp
        self._ki = ki

    def gravity_error(self, q: Quat, acc: Vec3) -> Vec3:
        """Инновация наклона e = v_meas x v_est (ноль вне допуска по |a|-g)."""
        if abs(abs(acc) - G0) > self.acc_gate:
            return Vec3(0.0, 0.0, 0.0)
        v_meas = acc.normalized()
        v_est = q.conjugate().rotate(_WORLD_UP)
        return v_meas.cross(v_est)

    def update(
        self,
        q: Quat,
        gyro_bias: Vec3,
        gyro: Vec3,
        acc: Vec3,
        dt: float,
    ) -> tuple[Quat, Vec3]:
        """Вернуть (q_new, gyro_bias_new) по скорректированным acc и gyro."""
        if not math.isfinite(dt) or dt <= 0.0:
            return q, gyro_bias
        # Защита от больших разрывов времени: один шаг не должен
        # домножать малую угловую скорость на десятки секунд.
        dt = min(dt, MAX_GAP_S)
        e = self.gravity_error(q, acc)
        bias = gyro_bias - e * (self._ki * dt)
        omega = gyro - bias + e * self._kp
        return q.integrate(omega, dt), bias


def linear_acceleration_world(q: Quat, acc_corrected: Vec3) -> Vec3:
    """Линейное ускорение в мировой системе: R(q) * (a - acc_bias) - g * e_z."""
    return q.rotate(acc_corrected) - _WORLD_UP * G0


class AttitudeEstimator:
    """Связка окна покоя, калибровки и фильтра Махони."""

    def __init__(self, odr_hz: float):
        limits = limits_for_odr(odr_hz)
        self._window = SampleWindow(odr_hz, limits)
        self._filter = MahonyFilter(limits.acc_gate)
        self.calibration = Calibration()

        self.q = Quat.identity()
        self.acc_body = Vec3(0.0, 0.0, 0.0)
        self.gyro_body = Vec3(0.0, 0.0, 0.0)
        self.linear_acc_world = Vec3(0.0, 0.0, 0.0)
        self._prev_t_us: int | None = None

    @property
    def has_samples(self) -> bool:
        return self._window.count > 0

    @property
    def is_resting(self) -> bool:
        return self._window.is_resting(
            self.calibration.gyro_bias,
            self.calibration.acc_bias,
        )

    @property
    def q_body(self) -> Quat:
        return self.calibration.q_body(self.q)

    def calibrate(self) -> bool:
        """Совместить средний вектор верха окна покоя с +Z (гравитация -Z)."""
        if not self._window.steady:
            return False
        q = self.calibration.calibrate_gravity(
            self._window.mean_acc(),
            self._window.mean_gyro(),
        )
        if q is None:
            return False
        self.q = q
        self.linear_acc_world = Vec3(0.0, 0.0, 0.0)
        return True

    def calibrate_body_flat(self) -> bool:
        """Использовать текущую позу покоя как плоскую опорную позу тела."""
        if not self.calibrate():
            return False
        self.calibration.calibrate_body_flat(self.q)
        return True

    def update(self, t_us, acc, gyro) -> None:
        if acc is None or gyro is None:
            return
        acc = acc if isinstance(acc, Vec3) else Vec3(*acc)
        gyro = gyro if isinstance(gyro, Vec3) else Vec3(*gyro)
        self.acc_body = acc
        self.gyro_body = gyro

        dt = None
        if self._prev_t_us is not None:
            dt = (float(t_us) - self._prev_t_us) * 1e-6
            if not math.isfinite(dt):
                return
            if dt > MAX_GAP_S or dt < -MAX_GAP_S:
                # Разрыв/скачок времени: начинаем окно покоя заново и не
                # интегрируем через пропуск. Иначе один выброс t_us
                # раскручивает кватернион или навсегда замораживает модель.
                self._window.clear()
                self._prev_t_us = float(t_us)
                return
            if dt <= 0.0:
                # Опоздавший/повторный отсчёт: не двигаем опорное время.
                return
        self._prev_t_us = float(t_us)
        self._window.add(acc, gyro)

        if not self.calibration.calibrated or dt is None:
            return

        # Стационарное обновление нулевой скорости: в покое гироскоп
        # измеряет только смещение. Плавно тянем bias к среднему окна по всем осям.
        if self.is_resting:
            self.calibration.update_gyro_bias(self._window.mean_gyro(), dt)

        acc_corrected = acc - self.calibration.acc_bias
        self.q, self.calibration.gyro_bias = self._filter.update(
            self.q,
            self.calibration.gyro_bias,
            gyro,
            acc_corrected,
            dt,
        )
        self.linear_acc_world = linear_acceleration_world(
            self.q,
            acc_corrected,
        )
