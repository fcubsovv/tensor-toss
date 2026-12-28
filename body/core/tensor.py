"""Алгебра тензора инерции и эквивалентная геометрия.

Система координат B правая; векторы — трёхмерные столбцы в B.
I — симметричный положительно определённый тензор относительно центра масс C.
Поворот R переводит B -> B' (v' = R v): I' = R I R^T.
Перенос начала из C в точку O, r = O - C:
    I_O = I_C + m (|r|^2 E - r r^T).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Базис симметричных матриц 3x3; координаты (Ixx, Iyy, Izz, Ixy, Ixz, Iyz).
INERTIA_BASIS = np.array([
    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
])


@dataclass(frozen=True)
class Principal:
    """Главные моменты (по возрастанию) и оси (столбцы) в исходных осях."""

    moments: np.ndarray
    axes: np.ndarray

    def tensor(self) -> np.ndarray:
        """Собрать тензор из главных моментов и осей."""
        return (self.axes * self.moments) @ self.axes.T


def from_components(components: np.ndarray) -> np.ndarray:
    """Тензор I = sum_a c_a E_a по шести компонентам в базисе INERTIA_BASIS."""
    return np.tensordot(np.asarray(components, float), INERTIA_BASIS, axes=1)


def to_components(I: np.ndarray) -> np.ndarray:
    """Шесть независимых компонент симметричного тензора I."""
    I = np.asarray(I, float)
    I = 0.5 * (I + I.T)
    return np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])


def principal(I: np.ndarray) -> Principal:
    """Диагонализовать тензор инерции с детерминированным выбором знаков осей."""
    I = np.asarray(I, float)
    I = 0.5 * (I + I.T)
    moments, axes = np.linalg.eigh(I)
    for j in range(3):
        k = int(np.argmax(np.abs(axes[:, j])))
        if axes[k, j] < 0:
            axes[:, j] *= -1
    return Principal(moments, axes)


def rotate(I: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Выразить I в осях, повёрнутых на R (v_new = R v_old)."""
    R = np.asarray(R, float)
    return R @ np.asarray(I, float) @ R.T


def shift(I: np.ndarray, mass: float, r: np.ndarray) -> np.ndarray:
    """Теорема Штейнера: перенос из ЦМ в точку r = point - cm."""
    r = np.asarray(r, float)
    return np.asarray(I, float) + mass * (r @ r * np.eye(3) - np.outer(r, r))


def radii_of_gyration(mass: float, moments: np.ndarray) -> np.ndarray:
    """Радиусы инерции по главным моментам."""
    return np.sqrt(np.asarray(moments, float) / mass)


def equivalent_box(mass: float, moments: np.ndarray) -> dict[str, float]:
    """Однородный прямоугольный параллелепипед с осями вдоль главных."""
    I1, I2, I3 = np.asarray(moments, float)
    values = np.array([6 * (I2 + I3 - I1), 6 * (I1 + I3 - I2),
                       6 * (I1 + I2 - I3)]) / mass
    if np.any(values <= 0):
        raise ValueError("principal moments violate the triangle inequalities")
    return dict(zip("abc", np.sqrt(values)))


def equivalent_ellipsoid(mass: float, moments: np.ndarray) -> dict[str, float]:
    """Однородный эллипсоид с полуосями вдоль главных осей."""
    I1, I2, I3 = np.asarray(moments, float)
    values = np.array([5 * (I2 + I3 - I1), 5 * (I1 + I3 - I2),
                       5 * (I1 + I2 - I3)]) / (2 * mass)
    if np.any(values <= 0):
        raise ValueError("principal moments violate the triangle inequalities")
    return dict(zip("abc", np.sqrt(values)))


def inertia_ellipsoid_semiaxes(moments: np.ndarray) -> np.ndarray:
    """Полуоси индикатрисы x^T I x = 1: 1/sqrt(I_i).

    В отличие от `equivalent_ellipsoid`, это геометрический эллипсоид
    тензора (для любого положительно определённого I), а не модель
    однородного тела с той же массой. Это безразмерная форма в обратном
    масштабе; метрический эллипсоид инерции в метрах с полуосями-радиусами
    инерции даёт `metric_inertia_ellipsoid_semiaxes`.
    """
    m = np.asarray(moments, float)
    if (m.shape != (3,) or not np.all(np.isfinite(m))
            or np.any(m <= 0.0)):
        raise ValueError("principal moments must be positive and finite")
    return 1.0 / np.sqrt(m)


def metric_inertia_ellipsoid_semiaxes(
    moments: np.ndarray,
    mass: float,
) -> np.ndarray:
    """Полуоси метрического эллипсоида инерции в метрах: sqrt(I_i / m).

    Это эллипсоид r^T (I/m)^{-1} r = 1 с центром в ЦМ. В главных осях его
    полуоси равны радиусам инерции k_i = sqrt(I_i/m); для абсолютного
    тензора I (кг·м²) и массы m (кг) они имеют физический масштаб длины (м).
    В отличие от `inertia_ellipsoid_semiaxes` (индикатриса x^T I x = 1 с
    полуосями 1/sqrt(I_i)) и `equivalent_ellipsoid` (однородное тело с той
    же массой и моментами), это метрика тела в пространстве координат.
    """
    m = np.asarray(moments, float)
    if (m.shape != (3,) or not np.all(np.isfinite(m))
            or np.any(m <= 0.0)):
        raise ValueError("principal moments must be positive and finite")
    mass_value = float(mass)
    if not np.isfinite(mass_value) or mass_value <= 0.0:
        raise ValueError("mass must be positive and finite")
    return np.sqrt(m / mass_value)
