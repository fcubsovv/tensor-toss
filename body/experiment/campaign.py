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
    """Один опыт с физическим маятником: колебание, масса и плечо.

    sensor_id — физический датчик, в осях которого записана ось колебания;
    None означает, что ось уже задана в осях тела B.
    """

    label: str
    fit: Oscillation
    mass_kg: float
    distance_m: float
    sensor_id: int | None = None

    def moment(self) -> AxisMoment:
        """Момент относительно ЦМ вдоль оси колебания (в осях датчика)."""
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
    def _flight_ids(flight: Flight) -> tuple[int, ...]:
        ids = flight.sensor_ids
        return tuple(range(flight.n_sensors)) if ids is None else ids

    @classmethod
    def _common_sensor_ids(cls, flights: list[Flight]) -> tuple[int, ...]:
        """Общие датчики всех бросков в порядке первого окна.

        Если один из датчиков отказал посреди кампании, старые и новые окна
        приводятся к общему подмножеству — форма и ЦМ считаются по оставшимся.
        """
        if not flights:
            return ()
        common = cls._flight_ids(flights[0])
        for flight in flights[1:]:
            other = set(cls._flight_ids(flight))
            common = tuple(sid for sid in common if sid in other)
        if not common:
            raise ValueError("flights have no common sensors")
        return common

    @classmethod
    def _subset_flight(cls, flight: Flight, ids: tuple[int, ...]) -> Flight:
        own = cls._flight_ids(flight)
        if own == ids:
            return flight
        rows = [own.index(sid) for sid in ids]
        return Flight(
            flight.t,
            flight.gyro[rows],
            flight.acc[rows],
            ids,
        )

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
        ids = self._common_sensor_ids(self.flights)
        flights = [self._subset_flight(f, ids) for f in self.flights]
        return fit_flights(
            flights,
            rotations=rotations,
            gyro_bias=self._bias_array(self.gyro_bias, ids),
            acc_bias=self._bias_array(self.acc_bias, ids),
        )

    def _moment_in_body(
        self,
        record: PendulumRecord,
        shape: Body,
        common_ids: tuple[int, ...],
    ) -> AxisMoment:
        moment = record.moment()
        if record.sensor_id is None:
            return moment
        if shape.sensors is None or record.sensor_id not in common_ids:
            raise ValueError(
                f"pendulum sensor {record.sensor_id} is not in shape sensors "
                f"{common_ids}"
            )
        row = common_ids.index(record.sensor_id)
        rotation = shape.sensors.rotations[row]
        axis = np.asarray(moment.axis, float) @ rotation
        norm = float(np.linalg.norm(axis))
        if norm > 0:
            axis = axis / norm
        return AxisMoment(axis, moment.moment, moment.sigma, moment.label)

    def fit_absolute(self, shape: Body | None = None) -> ScaleResult | None:
        """Привязать абсолютный масштаб по накопленным измерениям маятника."""
        if shape is None:
            shape_fit = self.fit_shape()
            if shape_fit is None:
                return None
            shape = shape_fit.body
        if not self.pendulums:
            return None
        common_ids = self._common_sensor_ids(self.flights)
        moments = [
            self._moment_in_body(record, shape, common_ids)
            for record in self.pendulums
        ]
        return scale_inertia(shape, moments, mass=self.effective_mass())

    def effective_mass(self) -> float | None:
        """Масса для паспорта: заданная явно или из последнего маятника."""
        if self.mass_kg is not None:
            return self.mass_kg
        if self.pendulums:
            return self.pendulums[-1].mass_kg
        return None
