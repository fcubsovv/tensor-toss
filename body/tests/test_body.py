"""Синтетические проверки ядра body. Запуск:
    PYTHONPATH=. python3 body/tests/test_body.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body import (
    AxisMoment,
    Body,
    PendulumAxis,
    SensorArray,
    equivalent_box,
    equivalent_ellipsoid,
    fit_flights,
    fit_oscillation,
    load_host_csv,
    pendulum_scale,
    physical_pendulum,
    principal,
    radii_of_gyration,
    scale_inertia,
    shift,
    simulate_flight,
    torsion_constant,
    torsion_moment,
    trifilar_moment,
)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    return Rotation.random(random_state=rng).as_matrix()


def _rotation(axis, angle: float) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()


def test_tensor_algebra():
    I = np.diag([1.0, 2.0, 3.0])
    mass = 0.5
    cm = np.array([0.1, -0.2, 0.3])
    point = np.array([0.4, 0.1, -0.1])
    r = point - cm

    shifted = shift(I, mass, r)
    body = Body(I, mass=mass, cm=cm)
    assert np.allclose(body.inertia_about(point), shifted)
    assert np.allclose(shift(shifted, -mass, r), I)

    p = principal(I)
    assert np.allclose(p.moments, [1.0, 2.0, 3.0])
    assert np.allclose(p.tensor(), I)

    Q = _random_rotation(np.random.default_rng(11))
    sensors = SensorArray([np.eye(3), Q], [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    full = Body(I, mass=mass, cm=cm, sensors=sensors)
    rotated = full.rotated(Q)
    assert np.allclose(np.linalg.eigvalsh(rotated.inertia), [1.0, 2.0, 3.0])
    assert np.allclose(rotated.cm, Q @ cm)
    assert np.allclose(rotated.sensors.positions, sensors.positions @ Q.T)
    assert np.allclose(rotated.inertia_about(Q @ point), Q @ shifted @ Q.T)
    assert np.allclose(full.scaled(2.0).inertia, 2.0 * I)

    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(sensors.to_body(sensors.to_sensor(v, 1), 1), v)

    a, b, c = 0.12, 0.08, 0.05
    box_I = np.array([mass * (b * b + c * c) / 12,
                      mass * (a * a + c * c) / 12,
                      mass * (a * a + b * b) / 12])
    box = equivalent_box(mass, box_I)
    assert np.allclose([box["a"], box["b"], box["c"]], [a, b, c])
    ell = equivalent_ellipsoid(mass, box_I)
    assert ell["a"] > ell["b"] > ell["c"] > 0
    assert np.allclose(radii_of_gyration(mass, box_I),
                       np.sqrt(box_I / mass))
    try:
        equivalent_box(1.0, np.array([1.0, 1.0, 3.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("triangle inequality must be checked")


def test_flight_fit():
    rng = np.random.default_rng(12)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    Q = _random_rotation(rng)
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
    rotations = np.array([np.eye(3), _random_rotation(rng), _random_rotation(rng)])
    gyro_bias = np.array([[0.001, -0.002, 0.0015], [0, 0, 0],
                          [0.002, 0.001, -0.001]])
    acc_bias = np.array([[0.01, -0.02, 0.015], [0, 0, 0],
                         [-0.01, 0.015, -0.02]])

    flights = []
    for k, omega0 in enumerate([np.array([6.0, -8.0, 5.0]),
                                np.array([-5.0, 7.0, 9.0]),
                                np.array([8.0, 4.0, -7.0])]):
        flights.append(simulate_flight(
            I_true, omega0, rho, duration=0.6, fs=800.0,
            rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
            gyro_noise=0.002, acc_noise=0.02, seed=30 + k))

    fit = fit_flights(flights, rotations=rotations,
                      gyro_bias=gyro_bias, acc_bias=acc_bias)
    true_norm = np.sort(np.linalg.eigvalsh(I_true)) / np.trace(I_true)
    got = fit.body.principal()
    assert np.max(np.abs(got.moments - true_norm)) < 1e-3
    assert np.max(np.abs(fit.body.sensors.positions - p_true)) < 2e-3
    assert np.max(np.abs(fit.body.cm - cm_true)) < 2e-3
    assert np.max(np.abs(fit.body.offsets_from_cm() - rho)) < 2e-3
    assert fit.diagnostics["shape_rank"] == 5
    assert fit.diagnostics["shape_condition"] < 1e4
    assert fit.diagnostics["cm_residual"] < 0.05
    assert fit.diagnostics["rotation_residual"] < 0.01

    # Без известных поворотов они оцениваются по общей угловой скорости.
    auto = fit_flights(flights, gyro_bias=gyro_bias, acc_bias=acc_bias)
    assert np.max(np.abs(auto.body.sensors.positions - p_true)) < 2e-3
    assert np.max(np.abs(auto.body.cm - cm_true)) < 2e-3
    assert auto.diagnostics["rotation_residual"] < 0.01

    # Общее поступательное ускорение не портит относительные положения.
    t = flights[0].t
    drag = 1.0 * np.sin(2 * np.pi * 2.3 * t)[:, None] * np.array([1.0, -0.5, 0.3])
    dragged = simulate_flight(
        I_true, np.array([6.0, -8.0, 5.0]), rho, duration=0.6, fs=800.0,
        rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
        gyro_noise=0.002, acc_noise=0.02, external_acc=drag, seed=40)
    fit_drag = fit_flights(dragged, rotations=rotations,
                           gyro_bias=gyro_bias, acc_bias=acc_bias)
    assert np.max(np.abs(fit_drag.body.sensors.positions - p_true)) < 2e-3

    # Чистое вращение вокруг одной оси не определяет тензор.
    spin = simulate_flight(np.diag([0.002, 0.004, 0.007]),
                           np.array([0.0, 0.0, 10.0]), rho,
                           duration=0.4, fs=800.0)
    spin_fit = fit_flights(spin)
    assert spin_fit.diagnostics["shape_rank"] < 4


def test_scale_methods():
    t = np.arange(0.0, 8.0, 1 / 400)
    wd = 2 * np.pi / 1.2
    gamma = 0.08
    signal = np.exp(-gamma * t) * (1.3 * np.cos(wd * t) - 0.4 * np.sin(wd * t))
    fit = fit_oscillation(t, signal)
    assert abs(fit.omega0 - np.hypot(wd, gamma)) / np.hypot(wd, gamma) < 1e-3
    assert abs(fit.gamma - gamma) < 5e-3
    assert abs(fit.period - 2 * np.pi / np.hypot(wd, gamma)) < 1e-6
    assert fit.axis is None

    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    fit_axis = fit_oscillation(t, np.outer(signal, axis))
    assert fit_axis.axis is not None
    assert abs(fit_axis.axis @ axis) > 0.999
    assert abs(fit_axis.omega0 - fit.omega0) < 1e-4

    mass = 0.35
    distance = 0.12
    I_cm = 0.0042
    omega0 = np.sqrt(mass * 9.80665 * distance / (I_cm + mass * distance ** 2))
    pend_signal = np.exp(-0.05 * t) * np.cos(omega0 * t)
    pend_fit = fit_oscillation(t, np.outer(pend_signal, axis))
    measured = physical_pendulum(pend_fit, mass, distance)
    assert abs(measured.moment - I_cm) < 1e-5
    assert measured.axis @ axis > 0.999
    assert np.isfinite(measured.sigma)

    R, L = 0.08, 0.60
    body_period, platform_period = 1.8, 1.4
    body_mass, platform_mass = 0.35, 0.20
    offset = 0.01
    expected = (
        (body_mass + platform_mass) * 9.80665 * R ** 2 * body_period ** 2
        / (4 * np.pi ** 2 * L)
        - platform_mass * 9.80665 * R ** 2 * platform_period ** 2
        / (4 * np.pi ** 2 * L)
        - body_mass * offset ** 2
    )
    assert np.isclose(trifilar_moment(body_period, body_mass, platform_period,
                                      platform_mass, R, L, offset=offset),
                      expected)

    I_ref, T_ref = 0.0040, 1.5
    kappa = torsion_constant(T_ref, I_ref)
    assert np.isclose(torsion_moment(2.0, kappa), I_ref * (2.0 / T_ref) ** 2)

    I_true = np.diag([0.0020, 0.0042, 0.0075])
    shape = Body(I_true / np.trace(I_true))
    axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]), np.array([1.0, 1.0, 1.0]) / np.sqrt(3)]
    measurements = [AxisMoment(n, float(n @ I_true @ n), sigma=1e-6) for n in axes]
    result = scale_inertia(shape, measurements, mass=mass)
    assert np.allclose(result.body.inertia, I_true, rtol=1e-6)
    assert np.isclose(result.factor, np.trace(I_true))
    assert result.consistency < 1e-6
    assert result.relative_error is not None and result.relative_error > 0
    assert np.allclose(result.body.inertia_about(np.zeros(3)), I_true)

    cm_true = np.array([0.03, -0.02, 0.015])
    pivots = [np.array([0.15, 0.0, 0.0]), np.array([0.0, 0.12, 0.0]),
              np.array([0.0, 0.0, 0.10]), np.array([0.10, 0.10, 0.08]),
              np.array([0.12, -0.08, 0.06]), np.array([0.05, 0.10, -0.08])]
    pend_axes = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                 np.array([0.0, 0.0, 1.0]),
                 np.array([1.0, 1.0, 1.0]) / np.sqrt(3),
                 np.array([1.0, -1.0, 0.5]) / np.sqrt(2.25),
                 np.array([0.2, 0.5, -1.0]) / np.sqrt(1.29)]
    pend_measurements = []
    for n, pivot in zip(pend_axes, pivots):
        r = pivot - cm_true
        d = np.linalg.norm(r - n * (n @ r))
        w0 = np.sqrt(mass * 9.80665 * d / (n @ I_true @ n + mass * d * d))
        pend_measurements.append(PendulumAxis(n, pivot, w0))
    joint = pendulum_scale(shape, mass, pend_measurements)
    assert np.allclose(joint.body.inertia, I_true, rtol=1e-6)
    assert np.allclose(joint.body.cm, cm_true, atol=1e-6)
    assert joint.consistency < 1e-8
    try:
        pendulum_scale(shape, mass, pend_measurements[:3])
    except ValueError:
        pass
    else:
        raise AssertionError("joint scale needs at least 4 axes")


def test_csv_and_full_passport():
    rng = np.random.default_rng(21)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    Q = _random_rotation(rng)
    I_box = np.diag([mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
                     mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
                     mass * (dims[0] ** 2 + dims[1] ** 2) / 12])
    I_true = Q @ I_box @ Q.T
    rho = np.array([[0.04, 0.01, -0.02], [-0.03, 0.04, 0.02]])
    rotations = np.array([np.eye(3), _random_rotation(rng)])
    flight = simulate_flight(I_true, np.array([6.0, -8.0, 5.0]), rho,
                             duration=0.5, fs=800.0, rotations=rotations,
                             gyro_noise=0.002, acc_noise=0.02, seed=22)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "capture.csv"
        with path.open("w", encoding="utf-8") as f:
            f.write("t_us,sensor,ax_m_s2,ay_m_s2,az_m_s2,gx_rad_s,gy_rad_s,gz_rad_s\n")
            for i in range(flight.n_sensors):
                for k in range(len(flight.t)):
                    a = flight.acc[i, k]
                    g = flight.gyro[i, k]
                    f.write(f"{flight.t[k] * 1e6:.0f},{i},"
                            f"{a[0]:.6f},{a[1]:.6f},{a[2]:.6f},"
                            f"{g[0]:.6f},{g[1]:.6f},{g[2]:.6f}\n")
        loaded = load_host_csv(str(path))
        assert loaded.n_sensors == 2
        assert np.allclose(loaded.t, flight.t, atol=2e-6)
        assert np.allclose(loaded.acc, flight.acc, atol=1e-5)
        assert np.allclose(loaded.gyro, flight.gyro, atol=1e-5)
        down = load_host_csv(str(path), fs=400.0)
        assert len(down.t) < len(loaded.t)

        fit = fit_flights(loaded, rotations=rotations)
        axis = np.array([0.0, 1.0, 0.0])
        moment = float(axis @ I_true @ axis)
        scaled = scale_inertia(fit.body, [AxisMoment(axis, moment)], mass=mass)
        assert np.allclose(scaled.body.inertia, I_true, rtol=5e-3, atol=5e-5)
        assert np.allclose(scaled.body.sensors.positions, rho - rho[0], atol=5e-3)

        box = equivalent_box(mass, scaled.body.principal().moments)
        assert np.allclose(sorted(box.values()), sorted(dims), atol=2e-3)


if __name__ == "__main__":
    tests = [test_tensor_algebra, test_flight_fit, test_scale_methods,
             test_csv_and_full_passport]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL TESTS PASSED")
