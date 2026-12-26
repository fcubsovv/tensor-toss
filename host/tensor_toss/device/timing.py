"""Привязка SENSORTIME BMI160 к общему времени esp_timer.

SENSORTIME — 24-битный счётчик с частотой 25.6 кГц (тик 39.0625 мкс).
В каждом DATA-пакете прошивка кладёт его значение, прочитанное рядом с
t_start_us, а также сырые кадры FIFO. Последняя выборка пакета привязана
к t_start_us; более ранние выборки отстоят от неё на период ODR. Наклон
пересчёта тиков в микросекунды оценивается онлайн по скользящему окну пар
(SENSORTIME, t_start_us), чтобы компенсировать уход часов датчика.

Чтение 24-битного SENSORTIME по SPI неатомарно: если счётчик успевает
перенестись между байтами, получается выброс на ±256 или ±65536 тиков
(10 мс или 2.56 с). Поэтому точки с большим остатком от текущей модели
отбрасываются и не портят наклон; для такого пакета время берётся по
esp_timer (anchor), а не по испорченному SENSORTIME.
"""
from __future__ import annotations

from collections import deque

SENSOR_TIME_HZ = 25600.0
SENSOR_TIME_TICK_US = 1e6 / SENSOR_TIME_HZ
SENSOR_TIME_MOD = 1 << 24
SENSOR_TIME_MASK = SENSOR_TIME_MOD - 1
HALF_RANGE = SENSOR_TIME_MOD // 2

# Допустимый наклон: часы датчика не могут уйти от номинала сильнее чем в 2 раза.
MIN_SLOPE_RATIO = 0.5
MAX_SLOPE_RATIO = 2.0
# Сколько последних хороших пакетов участвует в линейной оценке часов.
FIT_WINDOW = 64
# Допустимое расхождение anchor_us с моделью SENSORTIME, мкс. Штатная
# задержка чтения SENSORTIME после t_start_us — доли миллисекунды; выброс
# от переноса 8-битного байта составляет не меньше 256 тиков = 10 мс.
MAX_RESIDUAL_US = 5000.0
# Если счётчик действительно «прыгнул» (например, сброс датчика), после
# нескольких согласованных выбросов подряд перестраиваем модель на новую
# шкалу. Одиночный выброс так не перестроит.
RESYNC_CONSECUTIVE = 3


class SensorClock:
    """Перевод тиков SENSORTIME одного датчика в микросекунды общего времени."""

    def __init__(self, odr_hz: float, *, start_sensor_time: int = 0):
        if odr_hz <= 0:
            raise ValueError("odr_hz must be positive")
        self.sample_period_us = 1e6 / float(odr_hz)
        self.ticks_per_sample = SENSOR_TIME_HZ / float(odr_hz)
        self.outliers = 0
        self._last_raw: int | None = None
        self._unwrapped = 0
        if start_sensor_time:
            raw = int(start_sensor_time) & SENSOR_TIME_MASK
            self._last_raw = raw
            self._unwrapped = raw

        self._points: deque[tuple[int, float]] = deque(maxlen=FIT_WINDOW)
        self._slope = SENSOR_TIME_TICK_US
        self._intercept = 0.0
        self._pending: tuple[int, float] | None = None
        self._pending_count = 0

    def _peek_unwrapped(self, raw: int) -> tuple[int, bool, bool]:
        """Вернуть (unwrapped, fresh, stale), не меняя состояние развёртки.

        fresh=False — пакет пришёл не по порядку (опоздал); stale=True —
        SENSORTIME не изменился (повтор/застывшее значение).
        """
        raw = int(raw) & SENSOR_TIME_MASK
        if self._last_raw is None:
            return raw, True, False
        delta = (raw - self._last_raw) & SENSOR_TIME_MASK
        if delta == 0:
            return self._unwrapped, False, True
        if delta >= HALF_RANGE:
            back = (self._last_raw - raw) & SENSOR_TIME_MASK
            return self._unwrapped - back, False, False
        return self._unwrapped + delta, True, False

    def _commit_unwrapped(self, raw: int, unwrapped: int) -> None:
        self._last_raw = int(raw) & SENSOR_TIME_MASK
        self._unwrapped = int(unwrapped)

    def _refit(self) -> None:
        points = self._points
        if not points:
            self._slope = SENSOR_TIME_TICK_US
            self._intercept = 0.0
            return
        n = len(points)
        mean_x = sum(x for x, _ in points) / n
        mean_y = sum(y for _, y in points) / n
        sxx = sum((x - mean_x) ** 2 for x, _ in points)
        if n >= 2 and sxx > 0.0:
            sxy = sum((x - mean_x) * (y - mean_y) for x, y in points)
            slope = sxy / sxx
            nominal = SENSOR_TIME_TICK_US
            self._slope = min(
                max(slope, nominal * MIN_SLOPE_RATIO),
                nominal * MAX_SLOPE_RATIO,
            )
        self._intercept = mean_y - self._slope * mean_x

    def _add_point(self, x: int, y: float) -> None:
        self._points.append((int(x), float(y)))
        self._refit()

    def _map_unwrapped(self, x: int) -> float:
        if not self._points:
            return float(x) * SENSOR_TIME_TICK_US
        return self._slope * float(x) + self._intercept

    def _fallback_times(self, count: int, anchor_us: float) -> list[float]:
        step_us = self.ticks_per_sample * self._slope
        return [anchor_us - (count - 1 - j) * step_us for j in range(count)]

    def _track_jump(self, unwrapped: int, anchor_us: float) -> bool:
        """Запомнить согласованные выбросы; True при перестройке шкалы."""
        pending = self._pending
        if pending is not None:
            dx = unwrapped - pending[0]
            dy = anchor_us - pending[1]
            if dx > 0 and abs(dy - dx * self._slope) <= MAX_RESIDUAL_US:
                self._pending_count += 1
            else:
                self._pending_count = 1
        else:
            self._pending_count = 1
        self._pending = (unwrapped, anchor_us)
        if self._pending_count >= RESYNC_CONSECUTIVE:
            self._pending = None
            self._pending_count = 0
            return True
        return False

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
            return self._fallback_times(count, float(anchor_us))

        raw = int(sensor_time_raw) & SENSOR_TIME_MASK
        if not self._points:
            # Первая точка задаёт начало линейной шкалы; start_sensor_time
            # мог быть прочитан с переносом, поэтому не доверяем ему.
            self._commit_unwrapped(raw, raw)
            self._add_point(raw, float(anchor_us))
            last_us = float(anchor_us)
            return [
                last_us - (count - 1 - j) * self.ticks_per_sample * self._slope
                for j in range(count)
            ]

        unwrapped, fresh, stale = self._peek_unwrapped(raw)
        if fresh:
            predicted = self._map_unwrapped(unwrapped)
            if abs(float(anchor_us) - predicted) <= MAX_RESIDUAL_US:
                self._commit_unwrapped(raw, unwrapped)
                self._add_point(unwrapped, float(anchor_us))
                self._pending = None
                self._pending_count = 0
                last_us = self._map_unwrapped(unwrapped)
            else:
                # Положительный выброс SENSORTIME (например, перенос старшего
                # байта): не портим модель, время берём по esp_timer.
                self.outliers += 1
                last_us = float(anchor_us)
                if self._track_jump(unwrapped, float(anchor_us)):
                    # Счётчик действительно перешёл на новую шкалу.
                    self._points.clear()
                    self._commit_unwrapped(raw, unwrapped)
                    self._add_point(unwrapped, float(anchor_us))
                    last_us = float(anchor_us)
        elif stale:
            self.outliers += 1
            last_us = float(anchor_us)
        else:
            # SENSORTIME меньше последнего принятого: это либо действительно
            # опоздавший пакет (t_start тоже старый), либо выброс/сброс
            # счётчика (t_start текущий).
            mapped = self._map_unwrapped(unwrapped)
            if abs(float(anchor_us) - mapped) <= MAX_RESIDUAL_US:
                last_us = mapped
            else:
                self.outliers += 1
                last_us = float(anchor_us)
                if self._track_jump(unwrapped, float(anchor_us)):
                    self._points.clear()
                    self._commit_unwrapped(raw, unwrapped)
                    self._add_point(unwrapped, float(anchor_us))
                    last_us = float(anchor_us)

        step_us = self.ticks_per_sample * self._slope
        return [last_us - (count - 1 - j) * step_us for j in range(count)]
