"""Time-weighted mean over one display frame."""

from ..model.math3d import Vec3


class FrameAverage:
    """Time-weighted mean over samples since the previous take().

    The integration window is the actual time between display frames, so no
    fixed frame rate is assumed.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self._sum = Vec3(0.0, 0.0, 0.0)
        self._time = 0.0
        self._last_t_us = None
        self._last_value = None

    def add(self, t_us, value):
        if not isinstance(value, Vec3):
            value = Vec3(*value)
        if self._last_t_us is not None:
            dt = (t_us - self._last_t_us) * 1e-6
            if dt > 0.0:
                mid = (self._last_value + value) * 0.5
                self._sum = self._sum + mid * dt
                self._time += dt
        self._last_t_us = t_us
        self._last_value = value

    def take(self):
        if self._time <= 0.0:
            return None
        avg = self._sum / self._time
        self._sum = Vec3(0.0, 0.0, 0.0)
        self._time = 0.0
        return avg
