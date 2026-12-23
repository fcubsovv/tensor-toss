"""Привязка SENSORTIME BMI160 к общему времени esp_timer.

SENSORTIME — 24-битный счётчик с частотой 25.6 кГц (тик 39.0625 мкс).
В каждом DATA-пакете прошивка кладёт его значение, прочитанное рядом с
t_start_us, а также сырые кадры FIFO. Последняя выборка пакета привязана
к t_start_us; более ранние выборки отстоят от неё на период ODR. Наклон
пересчёта тиков в микросекунды оценивается онлайн по парам
(SENSORTIME, t_start_us), чтобы компенсировать уход часов датчика.
"""
from __future__ import annotations

SENSOR_TIME_HZ = 25600.0
SENSOR_TIME_TICK_US = 1e6 / SENSOR_TIME_HZ
SENSOR_TIME_MOD = 1 << 24
SENSOR_TIME_MASK = SENSOR_TIME_MOD - 1
HALF_RANGE = SENSOR_TIME_MOD // 2

# Допустимый наклон: часы датчика не могут уйти от номинала сильнее чем в 2 раза.
MIN_SLOPE_RATIO = 0.5
MAX_SLOPE_RATIO = 2.0


class SensorClock:
    """Перевод тиков SENSORTIME одного датчика в микросекунды общего времени."""

    def __init__(self, odr_hz: float, *, start_sensor_time: int = 0):
        if odr_hz <= 0:
            raise ValueError("odr_hz must be positive")
        self.sample_period_us = 1e6 / float(odr_hz)
        self.ticks_per_sample = SENSOR_TIME_HZ / float(odr_hz)
        self._last_raw: int | None = None
        self._unwrapped = 0
        if start_sensor_time:
            raw = int(start_sensor_time) & SENSOR_TIME_MASK
            self._last_raw = raw
            self._unwrapped = raw

        self._x0: int | None = None
        self._y0: float | None = None
        self._n = 0
        self._sum_dx = 0.0
        self._sum_dy = 0.0
        self._sum_dx2 = 0.0
        self._sum_dxdy = 0.0
        self._slope = SENSOR_TIME_TICK_US
        self._intercept = 0.0

    def _unwrap(self, raw: int) -> tuple[int, bool]:
        """Развернуть 24-битный счётчик; False для опоздавшего пакета."""
        raw = int(raw) & SENSOR_TIME_MASK
        if self._last_raw is None:
            self._last_raw = raw
            self._unwrapped = raw
            return self._unwrapped, True
        delta = (raw - self._last_raw) & SENSOR_TIME_MASK
        if delta >= HALF_RANGE:
            # Пакет пришёл не по порядку: не меняем состояние развёртки.
            back = (self._last_raw - raw) & SENSOR_TIME_MASK
            return self._unwrapped - back, False
        self._last_raw = raw
        self._unwrapped += delta
        return self._unwrapped, True

    def _update_fit(self, x: int, y: float) -> None:
        if self._x0 is None:
            self._x0 = x
            self._y0 = y
        dx = float(x - self._x0)
        dy = float(y - self._y0)
        self._n += 1
        self._sum_dx += dx
        self._sum_dy += dy
        self._sum_dx2 += dx * dx
        self._sum_dxdy += dx * dy

        nominal = SENSOR_TIME_TICK_US
        if self._sum_dx2 > 0.0:
            slope = self._sum_dxdy / self._sum_dx2
            lo = nominal * MIN_SLOPE_RATIO
            hi = nominal * MAX_SLOPE_RATIO
            self._slope = min(max(slope, lo), hi)
        mean_dx = self._sum_dx / self._n
        mean_dy = self._sum_dy / self._n
        self._intercept = mean_dy - self._slope * mean_dx

    def _map_unwrapped(self, x: int) -> float:
        if self._x0 is None or self._y0 is None:
            return float(x) * SENSOR_TIME_TICK_US
        return self._y0 + self._intercept + self._slope * float(x - self._x0)

    def sample_times_us(
        self,
        sensor_time_raw: int,
        count: int,
        anchor_us: float,
    ) -> list[float]:
        """Времена count выборок из одного FIFO-пакета в микросекундах."""
        if count <= 0:
            return []
        if int(sensor_time_raw) == 0:
            step_us = self.sample_period_us
            return [
                anchor_us - (count - 1 - j) * step_us for j in range(count)
            ]

        unwrapped, fresh = self._unwrap(int(sensor_time_raw))
        if fresh:
            self._update_fit(unwrapped, anchor_us)
        last_us = self._map_unwrapped(unwrapped)
        step_us = self.ticks_per_sample * self._slope
        return [
            last_us - (count - 1 - j) * step_us for j in range(count)
        ]
