"""Физическое тело и крепление датчиков в системе тела B.

C_i переводит оси тела B в оси датчика S_i: v_Si = C_i v_B.
p_i — положение датчика i в B; p_0 = 0, если начало B совпадает с датчиком A.
rho_i = p_i - c — вектор от центра масс к датчику i.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tensor import Principal, principal, rotate, shift


@dataclass(frozen=True)
class SensorArray:
    """Датчики на теле: повороты C_i (B -> S_i) и положения p_i в B."""

    rotations: np.ndarray
    positions: np.ndarray

    def __post_init__(self):
        rotations = np.asarray(self.rotations, float)
        positions = np.asarray(self.positions, float)
        if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
            raise ValueError("rotations must have shape (M, 3, 3)")
        if positions.shape != (rotations.shape[0], 3):
            raise ValueError("positions must have shape (M, 3)")
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "positions", positions)

    def to_body(self, vectors: np.ndarray, sensor: int) -> np.ndarray:
        """Перевести строки векторов из осей датчика i в оси тела B."""
        return np.asarray(vectors, float) @ self.rotations[sensor]

    def to_sensor(self, vectors: np.ndarray, sensor: int) -> np.ndarray:
        """Перевести строки векторов из осей тела B в оси датчика i."""
        return np.asarray(vectors, float) @ self.rotations[sensor].T

    def offsets_from_cm(self, cm: np.ndarray) -> np.ndarray:
        """Векторы от ЦМ к датчикам rho_i = p_i - c."""
        return self.positions - np.asarray(cm, float)


@dataclass(frozen=True)
class Body:
    """Твёрдое тело в осях B; тензор инерции задан относительно ЦМ."""

    inertia: np.ndarray
    mass: float | None = None
    cm: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sensors: SensorArray | None = None

    def __post_init__(self):
        inertia = np.asarray(self.inertia, float)
        cm = np.asarray(self.cm, float)
        if inertia.shape != (3, 3) or cm.shape != (3,):
            raise ValueError("inertia must be (3, 3) and cm must be (3,)")
        object.__setattr__(self, "inertia", 0.5 * (inertia + inertia.T))
        object.__setattr__(self, "cm", cm)

    def principal(self) -> Principal:
        """Главные моменты и оси тензора относительно ЦМ."""
        return principal(self.inertia)

    def inertia_about(self, point: np.ndarray) -> np.ndarray:
        """Тензор относительно точки point по теореме Штейнера."""
        if self.mass is None:
            raise ValueError("mass is required for a parallel-axis shift")
        return shift(self.inertia, self.mass, np.asarray(point, float) - self.cm)

    def offsets_from_cm(self) -> np.ndarray:
        """Положения датчиков относительно ЦМ."""
        if self.sensors is None:
            raise ValueError("sensor mounting is unknown")
        return self.sensors.offsets_from_cm(self.cm)

    def scaled(self, factor: float) -> "Body":
        """Тот же объект с тензором, умноженным на factor."""
        return Body(self.inertia * factor, self.mass, self.cm, self.sensors)

    def rotated(self, R: np.ndarray) -> "Body":
        """Выразить тело в повёрнутых осях B' = R B."""
        R = np.asarray(R, float)
        sensors = None
        if self.sensors is not None:
            sensors = SensorArray(
                rotations=np.einsum("mij,jk->mik", self.sensors.rotations, R.T),
                positions=self.sensors.positions @ R.T,
            )
        return Body(rotate(self.inertia, R), self.mass, R @ self.cm, sensors)
