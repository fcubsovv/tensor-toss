"""Эквивалентная геометрия по массе и главным моментам инерции.

Важно: тензор инерции задаёт только вторые моменты распределения массы.
Много разных тел имеют одинаковые (m, I); «эквивалентный бокс/эллипсоид» —
это модельная аппроксимация, а не восстановление реальной формы.
"""
from __future__ import annotations

import numpy as np


def equivalent_box(mass: float, I_eig: np.ndarray) -> dict:
    """Однородный прямоугольный параллелепипед с осями вдоль главных осей.

    I_x = m(b^2+c^2)/12 и т.д. => a^2 = 6(I_y+I_z-I_x)/m.
    Требует строгих треугольных неравенств; для плоского тела даёт 0.
    """
    I1, I2, I3 = np.asarray(I_eig, float)
    vals = {
        'a': 6.0 * (I2 + I3 - I1) / mass,
        'b': 6.0 * (I1 + I3 - I2) / mass,
        'c': 6.0 * (I1 + I2 - I3) / mass,
    }
    dims = {k: float(np.sqrt(max(v, 0.0))) for k, v in vals.items()}
    valid = all(v > 0 for v in vals.values())
    return {'dims_m': dims, 'valid': bool(valid),
            'volume_m3': float(dims['a'] * dims['b'] * dims['c']),
            'effective_density': float(mass / (dims['a'] * dims['b'] * dims['c']))
            if valid and dims['a'] * dims['b'] * dims['c'] > 0 else None}


def equivalent_ellipsoid(mass: float, I_eig: np.ndarray) -> dict:
    """Однородный эллипсоид с полуосями a,b,c вдоль главных осей.

    I_x = m(b^2+c^2)/5 => a^2 = 5(I_y+I_z-I_x)/(2m).
    """
    I1, I2, I3 = np.asarray(I_eig, float)
    vals = {
        'a': 5.0 * (I2 + I3 - I1) / (2 * mass),
        'b': 5.0 * (I1 + I3 - I2) / (2 * mass),
        'c': 5.0 * (I1 + I2 - I3) / (2 * mass),
    }
    dims = {k: float(np.sqrt(max(v, 0.0))) for k, v in vals.items()}
    valid = all(v > 0 for v in vals.values())
    return {'semi_axes_m': dims, 'valid': bool(valid),
            'full_axes_m': {k: 2 * v for k, v in dims.items()},
            'volume_m3': float(4 / 3 * np.pi * dims['a'] * dims['b'] * dims['c'])
            if valid else None}


def radii_of_gyration(mass: float, I_eig: np.ndarray) -> np.ndarray:
    return np.sqrt(np.asarray(I_eig, float) / mass)


def inertia_ellipsoid_quadric(I: np.ndarray) -> dict:
    """Эллипсоид инерции x^T I x = 1: полуоси 1/sqrt(eigenvalues)."""
    w, V = np.linalg.eigh(np.asarray(I, float))
    return {'semi_axes': 1.0 / np.sqrt(np.maximum(w, 1e-30)),
            'axes': V.T, 'eigenvalues': w}
