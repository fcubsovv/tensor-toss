"""Синтетические проверки ядра body. Запуск:
    PYTHONPATH=. python3 body/tests/test_body.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from body.core.constants import STANDARD_GRAVITY
from body import (
    AnalyticThrow,
    AxisMoment,
    Body,
    Campaign,
    DetectConfig,
    Flight,
    FlightSegmentConfig,
    OscillationSegmentConfig,
    PendulumAxis,
    PendulumRecord,
    SensorArray,
    analytic_throw,
    box_sides_from_axis_moments,
    box_sides_from_ratios,
    build_report,
    detect_flights,
    equivalent_box,
    equivalent_ellipsoid,
    fit_flights,
    fit_oscillation,
    format_markdown,
    inertia_ellipsoid_semiaxes,
    integrate_motion,
    metric_inertia_ellipsoid_semiaxes,
    load_host_csv,
    pendulum_scale,
    physical_pendulum,
    prepare_motion,
    principal,
    radii_of_gyration,
    replay_frames,
    replay_timeline,
    scale_inertia,
    search_flight,
    search_oscillation,
    shift,
    simulate_flight,
    torsion_constant,
    torsion_moment,
    track_flight_inertia,
    trajectory_window,
    trifilar_moment,
    window_orientation,
    write_host_csv,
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
    assert np.allclose(
        inertia_ellipsoid_semiaxes([1.0, 4.0, 16.0]),
        [1.0, 0.5, 0.25],
    )
    for bad in ([1.0, 0.0, 1.0], [1.0, -1.0, 1.0], [1.0, np.nan, 1.0]):
        try:
            inertia_ellipsoid_semiaxes(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("inertia ellipsoid needs positive moments")
    assert np.allclose(radii_of_gyration(mass, box_I),
                       np.sqrt(box_I / mass))
    metric = metric_inertia_ellipsoid_semiaxes(box_I, mass)
    k = radii_of_gyration(mass, box_I)
    k_g = float(np.prod(k) ** (1.0 / 3.0))
    assert np.allclose(metric, k_g ** 2 / k)
    # Полуоси пропорциональны I_i^{-1/2}, а объём как у эллипсоида k_i.
    scaled = metric * np.sqrt(box_I)
    assert np.allclose(scaled, scaled[0])
    assert np.isclose(np.prod(metric), np.prod(k))
    # Для однородного шара k = sqrt(2/5) R, а не R эквивалентного тела.
    sphere_I = (2.0 / 5.0) * 0.4 * 0.1 ** 2 * np.eye(3)
    assert np.allclose(
        metric_inertia_ellipsoid_semiaxes(np.diag(sphere_I), 0.4),
        np.sqrt(2.0 / 5.0) * 0.1,
    )
    for bad_moments, bad_mass in [
        ([1.0, 0.0, 1.0], 1.0), ([1.0, -1.0, 1.0], 1.0),
        ([1.0, np.nan, 1.0], 1.0), ([1.0, 2.0, 3.0], 0.0),
        ([1.0, 2.0, 3.0], -1.0), ([1.0, 2.0, 3.0], np.nan),
    ]:
        try:
            metric_inertia_ellipsoid_semiaxes(bad_moments, bad_mass)
        except ValueError:
            pass
        else:
            raise AssertionError("metric inertia ellipsoid input must be valid")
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




def _synthetic_throw(fs: float = 800.0):
    g = 9.80665
    t = np.arange(0.0, 2.0, 1.0 / fs)
    acc = np.zeros((2, len(t), 3))
    gyro = np.zeros((2, len(t), 3))
    rest = t < 0.5
    push = (t >= 0.5) & (t < 0.52)
    flight = (t >= 0.52) & (t < 1.2)
    impact = (t >= 1.2) & (t < 1.3)
    settle = t >= 1.3
    acc[:, rest, 2] = g
    acc[:, settle, 2] = g
    acc[:, push, :] = np.array([0.0, 0.0, 3.0 * g])
    acc[:, flight, :] = np.array([0.1 * g, 0.0, 0.1 * g])
    acc[:, impact, :] = np.array([0.0, 0.0, 2.5 * g])
    gyro[:, push, :] = np.array([4.0, 2.0, 1.0])
    gyro[:, flight, :] = np.array([5.0, -3.0, 2.0])
    gyro[:, impact, :] = np.array([1.0, 0.0, 0.0])
    return Flight(t, gyro, acc, (0, 1))


def test_segmentation():
    flight = _synthetic_throw()
    result = search_flight(flight)
    assert result.done
    seg = result.segment
    assert seg is not None
    assert seg.markers["launch"] == int(round(0.52 * 800))
    assert seg.markers["impact"] == int(round(1.2 * 800))
    assert seg.start > seg.markers["launch"]
    assert seg.end < seg.markers["impact"]
    assert 0.55 < seg.diagnostics["flight_duration_s"] < 0.7
    sliced = seg.slice(flight)
    assert sliced.n_sensors == 2
    assert sliced.sensor_ids == (0, 1)

    only_rest = Flight(
        flight.t[:400], flight.gyro[:, :400], flight.acc[:, :400], (0, 1),
    )
    assert search_flight(only_rest).state == "pending"
    never_rest = Flight(
        flight.t[:1000],
        np.zeros((2, 1000, 3)),
        np.zeros((2, 1000, 3)),
        (0, 1),
    )
    assert search_flight(
        never_rest, FlightSegmentConfig(max_capture_s=1.0)
    ).failed

    t = np.arange(0.0, 4.5, 1.0 / 400)
    omega = 2 * np.pi / 1.1
    gyro = np.zeros((2, len(t), 3))
    acc = np.zeros((2, len(t), 3))
    acc[:, :, 2] = 9.80665
    moving = (t >= 0.5) & (t < 3.5)
    tt = t[moving] - 0.5
    signal = 1.5 * np.exp(-0.25 * tt) * np.cos(omega * tt)
    gyro[:, moving, :] = np.array([1.0, -2.0, 0.5])[None, :] * signal[:, None]
    osc = search_oscillation(
        Flight(t, gyro, acc, (0, 1)),
        OscillationSegmentConfig(min_oscillation_s=0.5),
    )
    assert osc.done
    assert osc.segment.markers["motion_start"] == int(round(0.5 * 400))
    assert osc.segment.diagnostics["settled"] is True
    assert osc.segment.end < len(t)


def test_campaign_and_report():
    mass = 0.4
    I_true = np.diag([0.0015, 0.0032, 0.0048])
    rho = np.array([[0.04, 0.01, -0.02], [-0.03, 0.04, 0.02]])
    rotations = np.array([np.eye(3), _random_rotation(np.random.default_rng(31))])
    gyro_bias = np.array([[0.001, -0.001, 0.0005], [0.0002, 0.001, -0.0004]])
    acc_bias = np.array([[0.01, -0.02, 0.015], [-0.01, 0.015, -0.02]])
    flights = []
    for k, omega0 in enumerate([np.array([5.0, -7.0, 4.0]),
                                np.array([-4.0, 6.0, 8.0])]):
        raw = simulate_flight(
            I_true, omega0, rho, duration=0.5, fs=800.0,
            rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
            gyro_noise=0.001, acc_noise=0.01, seed=50 + k,
        )
        flights.append(Flight(raw.t, raw.gyro, raw.acc, (1, 2)))

    campaign = Campaign(mass_kg=mass)
    campaign.set_calibration({1: gyro_bias[0], 2: gyro_bias[1]},
                             {1: acc_bias[0], 2: acc_bias[1]})
    for item in flights:
        campaign.add_flight(item)
    shape = campaign.fit_shape()
    assert shape is not None
    true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
    assert np.max(np.abs(shape.body.principal().moments - true_norm)) < 1e-3

    t = np.arange(0.0, 5.0, 1 / 400)
    axis = np.array([1.0, 2.0, 3.0])
    axis /= np.linalg.norm(axis)
    distance = 0.12
    moment_true = float(axis @ I_true @ axis)
    w0 = np.sqrt(mass * 9.80665 * distance / (moment_true + mass * distance ** 2))
    signal = np.exp(-0.05 * t) * np.cos(w0 * t)
    fit = fit_oscillation(t, np.outer(signal, axis))
    record = PendulumRecord("p1", fit, mass, distance)
    campaign.add_pendulum(record)
    scale = campaign.fit_absolute(shape.body)
    assert scale is not None
    assert np.allclose(scale.body.inertia, I_true, rtol=5e-3, atol=5e-5)
    report = build_report(
        updated_at="2026-01-01T00:00:00+00:00",
        mass_kg=mass,
        calibration={"window_s": 1.0},
        sensor_ids=(1, 2),
        shape_fit=shape,
        shape_error=None,
        scale_result=scale,
        scale_error=None,
        throws=[{"label": "throw_001", "diagnostics": {"flight_duration_s": 0.5},
                 "files": {"window": "attempts/throw_001_window.csv"}}],
        pendulums=[{"label": "p1", "moment_kg_m2": moment_true,
                    "sigma_kg_m2": 1e-5, "period_s": fit.period,
                    "axis_in_B": axis.tolist()}],
    )
    text = format_markdown(report)
    assert "throw_001" in text and "p1" in text
    assert report["absolute"]["principal_moments"] is not None


def test_two_sensor_campaign_and_axis_frame():
    """Два датчика: форма, ЦМ, геометрия, масштаб и ось маятника в чужой СК."""
    rng = np.random.default_rng(41)
    mass = 0.4
    I_true = np.diag([0.0015, 0.0032, 0.0048])
    p_true = np.array([
        [0.0, 0.0, 0.0],
        [0.07, -0.03, -0.04],
        [0.03, 0.06, -0.05],
    ])
    cm_true = np.array([0.04, 0.01, -0.02])
    rho = p_true - cm_true
    rotations = np.array([
        np.eye(3),
        _random_rotation(rng),
        _random_rotation(rng),
    ])

    # Первый бросок был на трёх датчиках, второй — после отказа третьего.
    three = simulate_flight(
        I_true, np.array([5.0, -7.0, 4.0]), rho, duration=0.5, fs=800.0,
        rotations=rotations, gyro_noise=0.001, acc_noise=0.01, seed=61,
    )
    three = Flight(three.t, three.gyro, three.acc, (0, 1, 2))
    two = simulate_flight(
        I_true, np.array([-4.0, 6.0, 8.0]), rho[:2], duration=0.5, fs=800.0,
        rotations=rotations[:2], gyro_noise=0.001, acc_noise=0.01, seed=62,
    )
    two = Flight(two.t, two.gyro, two.acc, (0, 1))

    campaign = Campaign(mass_kg=mass)
    campaign.add_flight(three)
    campaign.add_flight(two)
    shape = campaign.fit_shape()
    assert shape is not None
    true_norm = np.linalg.eigvalsh(I_true) / np.trace(I_true)
    assert np.max(np.abs(shape.body.principal().moments - true_norm)) < 1e-3
    assert np.allclose(shape.body.cm, cm_true, atol=2e-3)
    assert np.allclose(
        shape.body.sensors.positions[1], p_true[1] - p_true[0], atol=2e-3,
    )
    assert shape.diagnostics["rotation_residual"] < 0.02

    # Маятник измерен вторым датчиком: ось задана в S1, не в B.
    axis_b = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    moment_true = float(axis_b @ I_true @ axis_b)
    distance = 0.12
    w0 = np.sqrt(
        mass * 9.80665 * distance / (moment_true + mass * distance ** 2)
    )
    t = np.arange(0.0, 5.0, 1 / 400)
    signal = np.exp(-0.05 * t) * np.cos(w0 * t)
    axis_s1 = axis_b @ rotations[1].T
    fit = fit_oscillation(t, np.outer(signal, axis_s1))
    campaign.add_pendulum(PendulumRecord("p_s1", fit, mass, distance, sensor_id=1))
    scale = campaign.fit_absolute(shape.body)
    assert scale is not None
    assert np.allclose(scale.body.inertia, I_true, rtol=5e-3, atol=5e-5)


def test_host_csv_writer_roundtrip():
    flight = _synthetic_throw()
    rows = []
    for sid in range(flight.n_sensors):
        for k in range(len(flight.t)):
            rows.append((flight.t[k] * 1e6, sid, tuple(flight.acc[sid, k]),
                         tuple(flight.gyro[sid, k])))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "capture.csv"
        write_host_csv(str(path), rows)
        loaded = load_host_csv(str(path))
        assert loaded.n_sensors == 2
        assert loaded.sensor_ids == (0, 1)
        assert np.allclose(loaded.t, flight.t, atol=2e-6)
        assert np.allclose(loaded.acc, flight.acc, atol=1e-5)
        assert np.allclose(loaded.gyro, flight.gyro, atol=1e-5)


def _synthetic_detection_record(fs: float = 800.0):
    """Запись покой → толчок → свободный полёт → покой для авторазбора."""
    rng = np.random.default_rng(123)
    mass = 0.35
    dims = np.array([0.20, 0.12, 0.08])
    g = 9.80665
    I_true = np.diag([
        mass * (dims[1] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[2] ** 2) / 12,
        mass * (dims[0] ** 2 + dims[1] ** 2) / 12,
    ])
    p_true = np.array([[0.0, 0.0, 0.0], [0.06, 0.02, -0.03]])
    cm_true = np.array([0.03, -0.01, 0.02])
    rho = p_true - cm_true
    rotations = np.array([
        np.eye(3),
        Rotation.from_euler("xyz", [70.0, -25.0, 40.0], degrees=True).as_matrix(),
    ])
    gyro_bias = np.array([[0.002, -0.001, 0.0015], [-0.001, 0.002, 0.0005]])
    acc_bias = np.array([[0.01, -0.02, 0.015], [-0.01, 0.015, -0.02]])

    def static(seconds: float):
        n = int(round(seconds * fs))
        t = np.arange(n) / fs
        gyro = np.broadcast_to(gyro_bias[:, None, :], (2, n, 3)).copy()
        gyro += rng.normal(0.0, 0.002, gyro.shape)
        acc = np.empty((2, n, 3))
        for i in range(2):
            acc[i] = (
                np.array([0.0, 0.0, g]) @ rotations[i].T
                + acc_bias[i] + rng.normal(0.0, 0.02, (n, 3))
            )
        return t, gyro, acc

    def push(seconds: float):
        n = int(round(seconds * fs))
        t = np.arange(n) / fs
        gyro = np.empty((2, n, 3))
        acc = np.empty((2, n, 3))
        for i in range(2):
            acc[i] = (
                np.array([0.0, 0.0, 3.0 * g]) @ rotations[i].T
                + acc_bias[i] + rng.normal(0.0, 0.02, (n, 3))
            )
            gyro[i] = (
                gyro_bias[i] + rng.normal(0.0, 0.002, (n, 3))
            )
        return t, gyro, acc

    rest1 = static(0.40)
    kick = push(0.12)
    free = simulate_flight(
        I_true, np.array([8.0, -6.0, 5.0]), rho, duration=0.60, fs=fs,
        rotations=rotations, gyro_bias=gyro_bias, acc_bias=acc_bias,
        gyro_noise=0.002, acc_noise=0.02, seed=7,
    )
    rest2 = static(0.40)
    times, gyros, accs = [], [], []
    offset = 0.0
    for t, gyro, acc in [
        rest1, kick, (free.t, free.gyro, free.acc), rest2,
    ]:
        times.append(t + offset)
        gyros.append(gyro)
        accs.append(acc)
        offset += float(t[-1]) + 1.0 / fs
    flight = Flight(
        np.concatenate(times), np.concatenate(gyros, axis=1),
        np.concatenate(accs, axis=1), (0, 1),
    )
    truth = {
        "inertia": I_true,
        "rotations": rotations,
        "positions": p_true,
        "cm": cm_true,
        "gyro_bias": gyro_bias,
        "acc_bias": acc_bias,
        "release_s": 0.52,
    }
    return flight, truth


def test_auto_detect_track_trajectory():
    flight, truth = _synthetic_detection_record()
    detected = detect_flights(
        flight, DetectConfig(), rotations=truth["rotations"],
    )
    assert len(detected.windows) == 1
    window = detected.windows[0]
    assert window.included and window.quality == "ok"
    assert 0.50 < window.start_s < 0.58
    assert 1.06 < window.end_s < 1.14
    assert window.shape_residual < 0.01
    assert len(detected.rest_windows_s) >= 2

    fit = detected.fit
    assert np.max(np.abs(detected.gyro_bias - truth["gyro_bias"])) < 5e-4
    true_norm = np.linalg.eigvalsh(truth["inertia"]) / np.trace(
        truth["inertia"],
    )
    assert np.max(np.abs(fit.body.principal().moments - true_norm)) < 2e-3
    assert np.allclose(fit.body.cm, truth["cm"], atol=1e-3)
    assert np.allclose(
        fit.body.sensors.positions[1], truth["positions"][1], atol=1e-3,
    )

    motion = prepare_motion(flight, fit.body, detected.gyro_bias)
    traj = trajectory_window(
        motion,
        start_s=window.start_s,
        end_s=window.end_s,
        rest_windows_s=detected.rest_windows_s,
    )
    assert traj.anchor_kind == "rest"
    assert traj.release_velocity[2] > 1.0
    assert traj.position[:, 2].max() > 0.1
    assert traj.position[-1, 2] < 0.0
    assert len(traj.t) == len(traj.position) == len(traj.orientation)
    quasi = trajectory_window(
        motion,
        start_s=window.start_s,
        end_s=window.end_s,
        rest_windows_s=(),
    )
    assert quasi.anchor_kind in ("quasi", "none")
    assert np.all(np.isfinite(quasi.position))

    track = track_flight_inertia(
        flight.between(window.start_s, window.end_s),
        fit.body,
        detected.gyro_bias,
    )
    assert track.valid.all()
    assert track.box_sides.shape == (len(traj.t), 3)
    assert np.all(track.box_sides > 0.0)
    assert np.allclose(
        np.prod(track.box_sides, axis=1), 1.0, atol=1e-6,
    )
    expected_sides = box_sides_from_axis_moments(np.diag(fit.body.inertia))
    assert np.allclose(
        np.median(track.box_sides, axis=0), expected_sides, atol=0.03,
    )
    assert np.allclose(track.axes, np.eye(3))
    assert np.allclose(track.ratios.max(axis=1), 1.0)
    assert track.inertia.shape == (len(traj.t), 3, 3)
    assert np.allclose(track.inertia, np.swapaxes(track.inertia, 1, 2))
    assert np.allclose(np.trace(track.inertia, axis1=1, axis2=2), 1.0)
    assert np.all(np.linalg.eigvalsh(track.inertia) > 0.0)
    assert np.all(np.isfinite(track.inertia))
    assert np.all(track.residual < 0.02)

    release = int(traj.diagnostics["release_index"])
    frames = replay_frames(
        track, traj, motion, start_time=float(flight.t[release]),
    )
    assert len(frames.t) == len(traj.t)
    assert frames.inertia.shape == (len(traj.t), 3, 3)
    assert np.allclose(frames.inertia, track.inertia)
    assert np.array_equal(frames.box_q, frames.q)
    assert np.allclose(np.linalg.norm(frames.q, axis=1), 1.0, atol=1e-6)
    sparse = replay_frames(
        track, traj, motion,
        start_time=float(flight.t[release]), max_frames=12,
    )
    assert len(sparse.t) == 12
    timeline = replay_timeline(
        motion,
        fit.body,
        t_start=float(flight.t[0]),
        t_end=float(flight.t[-1]),
        windows=[(window.start_s, window.end_s)],
        frames=[frames],
        velocities=[(traj.velocity[0], traj.velocity[-1])],
        rest_windows_s=detected.rest_windows_s,
        track_window_s=0.2,
        prior_weight=0.05,
    )
    assert timeline.t[0] == flight.t[0]
    assert timeline.t[-1] == flight.t[-1]
    assert set(timeline.window_index) == {-1, 0}
    assert timeline.inertia.shape == (len(timeline.t), 3, 3)
    assert np.allclose(
        np.trace(timeline.inertia, axis1=1, axis2=2), 1.0, atol=1e-6,
    )
    assert np.all(np.linalg.eigvalsh(timeline.inertia) > 0.0)
    assert np.array_equal(timeline.box_q, timeline.q)
    assert np.allclose(np.linalg.norm(timeline.q, axis=1), 1.0, atol=1e-6)
    assert np.all(np.isfinite(timeline.position))
    orientation = window_orientation(
        traj.t, frames.omega, max_frames=10,
    )
    assert len(orientation.t) == 10
    assert np.allclose(orientation.q[0], [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(np.linalg.norm(orientation.q, axis=1), 1.0, atol=1e-6)
    ordered = box_sides_from_axis_moments(
        np.array([0.30, 0.45, 0.25]),
    )
    assert np.allclose(np.prod(ordered), 1.0)
    assert ordered[2] > ordered[0] > ordered[1]

    # Окно скользящей формы настраивается и проверяется.
    from body.identification.tracking import DEFAULT_WINDOW_S
    assert 0.0 < DEFAULT_WINDOW_S < 0.3
    track_small = track_flight_inertia(
        flight.between(window.start_s, window.end_s),
        fit.body,
        detected.gyro_bias,
        window_s=0.12,
    )
    assert track_small.valid.all()
    assert np.allclose(
        np.prod(track_small.box_sides, axis=1), 1.0, atol=1e-6,
    )
    for bad_window in (0.0, -0.1, float("inf"), float("nan")):
        try:
            track_flight_inertia(
                flight.between(window.start_s, window.end_s),
                fit.body,
                detected.gyro_bias,
                window_s=bad_window,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid inertia window must fail")

    # Некорректные моменты проецируются в допустимый бокс единичного объёма.
    fallback = np.array([0.46, 0.75, 1.0])
    for raw in (np.array([-0.1, 0.2, 1.0]), np.array([0.05, 0.05, 5.0])):
        sides = box_sides_from_ratios(raw, fallback)
        assert sides.shape == (3,)
        assert np.all(np.isfinite(sides)) and np.all(sides > 0.0)
        assert np.isclose(np.prod(sides), 1.0)
        moments = np.sort([
            sides[1] ** 2 + sides[2] ** 2,
            sides[0] ** 2 + sides[2] ** 2,
            sides[0] ** 2 + sides[1] ** 2,
        ])
        assert moments[0] > 0.0
        assert moments[2] <= moments[0] + moments[1]
    assert np.allclose(
        box_sides_from_ratios(np.array([-0.1, 0.2, 1.0])),
        [1.0, 1.0, 1.0],
    )


def test_analytic_throw():
    I = np.diag([0.2, 0.45, 0.7])
    q0 = np.array([0.9, -0.2, 0.3, 0.1])
    q0 = q0 / np.linalg.norm(q0)
    w0 = np.array([7.0, -5.0, 9.0])
    v0 = np.array([0.6, -0.4, 3.2])
    p0 = np.array([0.1, 0.2, 0.3])
    out = analytic_throw(
        0.8, q0=q0, omega0=w0, velocity0=v0, inertia=I,
        position0=p0, fps=80,
    )
    assert isinstance(out, AnalyticThrow)
    assert len(out.t) == 65
    assert out.t[0] == 0.0 and abs(out.t[-1] - 0.8) < 1e-12
    assert np.allclose(out.q[0], q0)
    assert np.allclose(out.omega[0], w0)
    assert np.allclose(np.linalg.norm(out.q, axis=1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(out.position))
    assert np.all(np.isfinite(out.velocity))

    t = out.t
    expected_p = (
        p0 + v0 * t[:, None]
        + 0.5 * np.array([0.0, 0.0, -STANDARD_GRAVITY]) * (t ** 2)[:, None]
    )
    expected_v = v0 + np.array([0.0, 0.0, -STANDARD_GRAVITY]) * t[:, None]
    assert np.allclose(out.position, expected_p, atol=1e-12)
    assert np.allclose(out.velocity, expected_v, atol=1e-12)

    # Свободное вращение сохраняет энергию и мировой момент импульса.
    L0 = None
    E0 = None
    for q, w in zip(out.q, out.omega):
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        L = R @ I @ w
        energy = 0.5 * float(w @ I @ w)
        if L0 is None:
            L0, E0 = L, energy
        assert np.linalg.norm(L - L0) < 1e-5
        assert abs(energy - E0) < 1e-7 * max(1.0, abs(E0))

    # Изотропное тело: omega постоянна, поворот на |w| t.
    iso = analytic_throw(
        0.5, q0=[1.0, 0.0, 0.0, 0.0], omega0=[0.0, 0.0, 4.0],
        velocity0=[1.0, 2.0, 3.0], inertia=np.eye(3),
        position0=[0.0, 0.0, 1.0], fps=20,
    )
    assert np.allclose(iso.omega, [0.0, 0.0, 4.0])
    assert np.allclose(iso.q[-1], [np.cos(1.0), 0.0, 0.0, np.sin(1.0)])
    assert np.allclose(iso.position[0], [0.0, 0.0, 1.0])

    # Масштаб I не влияет на вращение; ограничение числа кадров сохраняет
    # конечные моменты и точность интегрирования.
    scaled = analytic_throw(
        0.8, q0=q0, omega0=w0, velocity0=v0, inertia=10.0 * I,
        position0=p0, fps=80,
    )
    assert np.allclose(scaled.omega, out.omega, atol=1e-10)
    assert np.allclose(scaled.q, out.q, atol=1e-10)
    capped = analytic_throw(
        0.8, q0=q0, omega0=w0, velocity0=v0, inertia=I,
        position0=p0, max_frames=2,
    )
    assert len(capped.t) == 2
    assert capped.t[0] == 0.0 and abs(capped.t[-1] - 0.8) < 1e-12
    assert np.allclose(capped.omega[-1], out.omega[-1], atol=1e-5)
    assert abs(np.dot(capped.q[-1], out.q[-1])) > 1.0 - 1e-8

    bad_calls = [
        dict(duration_s=0.0, q0=q0, omega0=w0, velocity0=v0, inertia=I),
        dict(duration_s=-1.0, q0=q0, omega0=w0, velocity0=v0, inertia=I),
        dict(duration_s=float("nan"), q0=q0, omega0=w0, velocity0=v0,
             inertia=I),
        dict(duration_s=0.5, q0=q0, omega0=w0, velocity0=v0, inertia=I,
             fps=0.0),
        dict(duration_s=0.5, q0=q0, omega0=w0, velocity0=v0, inertia=I,
             max_frames=1),
        dict(duration_s=0.5, q0=[0.0, 0.0, 0.0, 0.0], omega0=w0,
             velocity0=v0, inertia=I),
        dict(duration_s=0.5, q0=q0, omega0=[1.0, 2.0], velocity0=v0,
             inertia=I),
        dict(duration_s=0.5, q0=q0, omega0=w0, velocity0=v0,
             inertia=np.diag([1.0, 0.0, 1.0])),
        dict(duration_s=0.5, q0=q0, omega0=w0, velocity0=v0,
             inertia=np.eye(3), gravity=float("inf")),
    ]
    for kwargs in bad_calls:
        try:
            analytic_throw(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid analytic input must fail: {kwargs}")


def test_integrate_motion():
    t = np.linspace(0.0, 1.2, 121)
    acc = np.array([0.4, -0.8, 1.5])
    a = np.tile(acc, (len(t), 1))
    p0 = np.array([0.1, -0.2, 0.3])
    v0 = np.array([0.5, 0.0, -1.0])
    pos, vel = integrate_motion(
        t, a, start_position=p0, start_velocity=v0,
    )
    expected = (
        p0 + v0 * t[:, None]
        + 0.5 * acc * (t ** 2)[:, None]
    )
    assert np.allclose(pos, expected, atol=1e-10)
    assert np.allclose(vel, v0 + t[:, None] * acc, atol=1e-10)

    p1 = np.array([0.0, 0.4, -0.2])
    v1 = np.array([-0.3, 0.2, 0.7])
    pos_c, vel_c = integrate_motion(
        t, a,
        start_position=p0, start_velocity=v0,
        end_position=p1, end_velocity=v1,
    )
    assert np.allclose(pos_c[0], p0) and np.allclose(vel_c[0], v0)
    assert np.allclose(pos_c[-1], p1, atol=1e-9)
    assert np.allclose(vel_c[-1], v1, atol=1e-9)

    pos_back, vel_back = integrate_motion(
        t, a, end_position=p1, end_velocity=v1,
    )
    t_rel = t - t[-1]
    assert np.allclose(
        pos_back,
        p1 + v1 * t_rel[:, None] + 0.5 * acc * (t_rel ** 2)[:, None],
        atol=1e-9,
    )
    assert np.allclose(
        vel_back, v1 + t_rel[:, None] * acc, atol=1e-9,
    )

    pos_stop, vel_stop = integrate_motion(
        t, a,
        start_position=p0, start_velocity=v0,
        end_velocity=np.zeros(3),
    )
    assert np.allclose(pos_stop[0], p0)
    assert np.allclose(vel_stop[0], v0)
    assert np.allclose(vel_stop[-1], 0.0, atol=1e-9)
    for bad in (float("inf"), float("nan")):
        try:
            integrate_motion(
                t, a, start_position=p0, start_velocity=v0,
                end_velocity=np.array([bad, 0.0, 0.0]),
            )
        except ValueError:
            pass
        else:
            raise AssertionError("non-finite boundary state must fail")


if __name__ == "__main__":
    tests = [test_tensor_algebra, test_flight_fit, test_scale_methods,
             test_csv_and_full_passport, test_segmentation,
             test_campaign_and_report, test_two_sensor_campaign_and_axis_frame,
             test_host_csv_writer_roundtrip, test_auto_detect_track_trajectory,
             test_analytic_throw, test_integrate_motion]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL TESTS PASSED")
