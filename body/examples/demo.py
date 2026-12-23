"""Демо: синтетический свободный полёт -> форма тела -> абсолютный паспорт.

Запуск:
    PYTHONPATH=. python3 body/examples/demo.py
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from body import (
    AxisMoment,
    equivalent_box,
    fit_flights,
    scale_inertia,
    simulate_flight,
)


def main() -> None:
    rng = np.random.default_rng(42)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    Q = Rotation.from_rotvec([0.4, -0.7, 0.9]).as_matrix()
    I_box = np.diag([mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
                     mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
                     mass * (dims[0] ** 2 + dims[1] ** 2) / 12])
    I_true = Q @ I_box @ Q.T
    I_true = 0.5 * (I_true + I_true.T)

    p_true = np.array([[0.0, 0.0, 0.0],
                       [0.07, -0.03, -0.04],
                       [0.03, 0.06, -0.05]])
    cm_true = np.array([0.04, 0.01, -0.02])
    rho = p_true - cm_true
    rotations = np.array([np.eye(3),
                          Rotation.random(random_state=rng).as_matrix(),
                          Rotation.random(random_state=rng).as_matrix()])

    flight = simulate_flight(
        I_true, np.array([6.0, -8.0, 5.0]), rho,
        duration=0.6, fs=800.0, rotations=rotations,
        gyro_noise=0.002, acc_noise=0.02, seed=42,
    )
    fit = fit_flights(flight)
    print("Главные моменты (tr=1):",
          np.round(fit.body.principal().moments, 4))
    print("ЦМ в B, м:", np.round(fit.body.cm, 4))
    print("Датчики в B, м:\n", np.round(fit.body.sensors.positions, 4))
    print("Диагностика:", {k: round(v, 5) if isinstance(v, float) else v
                           for k, v in fit.diagnostics.items()})

    axis = np.array([0.0, 1.0, 0.0])
    measured = AxisMoment(axis, float(axis @ I_true @ axis))
    scale = scale_inertia(fit.body, [measured], mass=mass)
    print("Абсолютные моменты, кг*м^2:",
          np.round(scale.body.principal().moments, 6))
    print("Эквивалентный бокс, м:",
          {k: round(float(v), 4)
           for k, v in equivalent_box(mass, scale.body.principal().moments).items()})


if __name__ == "__main__":
    main()
