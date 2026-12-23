"""Накопление серии опытов: броски и маятник -> форма и абсолютный тензор."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.flight import Flight
from ..core.model import Body
from ..identification.fit import FlightFit, fit_flights
from ..scaling.inertia import ScaleResult, scale_inertia
from ..scaling.oscillation import AxisMoment, Oscillation, physical_pendulum


@dataclass(frozen=True)
class PendulumRecord:
    """Один опыт с физическим маятником: колебание, масса и плечо."""

    label: str
    fit: Oscillation
    mass_kg: float
    distance_m: float

    def moment(self) -> AxisMoment:
        """Момент относительно ЦМ вдоль оси колебания."""
        measured = physical_pendulum(
            self.fit,
            self.mass_kg,
            self.distance_m,
        )
        return AxisMoment(
            measured.axis,
            measured.moment,
            measured.sigma,
            self.label,
        )


def _bias_map(
    value: Mapping[int, np.ndarray] | None,
) -> dict[int, np.ndarray]:
    if value is None:
        return {}
    return {
        int(sid): np.asarray(vec, float).copy()
        for sid, vec in value.items()
    }


class Campaign:
    """Накопитель экспериментов над одним телом в текущей сессии."""

    def __init__(self, *, mass_kg: float | None = None):
        self.mass_kg = mass_kg
        self.flights: list[Flight] = []
        self.pendulums: list[PendulumRecord] = []
        self.gyro_bias: dict[int, np.ndarray] = {}
        self.acc_bias: dict[int, np.ndarray] = {}

    def set_calibration(
        self,
        gyro_bias: Mapping[int, np.ndarray] | None,
        acc_bias: Mapping[int, np.ndarray] | None,
    ) -> None:
        """Запомнить статические смещения в осях физических датчиков."""
        self.gyro_bias = _bias_map(gyro_bias)
        self.acc_bias = _bias_map(acc_bias)

    def add_flight(self, flight: Flight) -> None:
        """Добавить обрезанное окно свободного полёта."""
        self.flights.append(flight)

    def add_pendulum(self, record: PendulumRecord) -> None:
        """Добавить измерение маятника."""
        self.pendulums.append(record)

    @staticmethod
    def _sensor_ids(flights: list[Flight]) -> tuple[int, ...]:
        ids = flights[0].sensor_ids
        if ids is None:
            ids = tuple(range(flights[0].n_sensors))
        for flight in flights:
            other = flight.sensor_ids
            if other is None:
                other = tuple(range(flight.n_sensors))
            if other != ids:
                raise ValueError("all flights must use the same sensor_ids")
        return ids

    @staticmethod
    def _bias_array(
        biases: dict[int, np.ndarray],
        sensor_ids: tuple[int, ...],
    ) -> np.ndarray:
        out = np.zeros((len(sensor_ids), 3))
        for row, sid in enumerate(sensor_ids):
            if sid in biases:
                vec = biases[sid]
                if vec.shape != (3,):
                    raise ValueError("bias vectors must have shape (3,)")
                out[row] = vec
        return out

    def fit_shape(self, *, rotations: np.ndarray | None = None) -> FlightFit | None:
        """Пересчитать общую форму I_C по всем накопленным броскам."""
        if not self.flights:
            return None
        ids = self._sensor_ids(self.flights)
        return fit_flights(
            self.flights,
            rotations=rotations,
            gyro_bias=self._bias_array(self.gyro_bias, ids),
            acc_bias=self._bias_array(self.acc_bias, ids),
        )

    def fit_absolute(self, shape: Body | None = None) -> ScaleResult | None:
        """Привязать абсолютный масштаб по накопленным измерениям маятника."""
        if shape is None:
            shape_fit = self.fit_shape()
            if shape_fit is None:
                return None
            shape = shape_fit.body
        if not self.pendulums:
            return None
        moments = [record.moment() for record in self.pendulums]
        return scale_inertia(shape, moments, mass=self.effective_mass())

    def effective_mass(self) -> float | None:
        """Масса для паспорта: заданная явно или из последнего маятника."""
        if self.mass_kg is not None:
            return self.mass_kg
        if self.pendulums:
            return self.pendulums[-1].mass_kg
        return None
