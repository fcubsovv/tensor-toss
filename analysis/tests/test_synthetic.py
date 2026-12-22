"""Проверка ядра на синтетике (без железа). Запуск:
    PYTHONPATH=analysis python3 analysis/tests/test_synthetic.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vpv.simulate import simulate_rigid_flight
from vpv.inertia_id import (identify_inertia_momentum, identify_inertia_euler,
                            compare_inertias, excitation_metric, inertia_matrix)
from vpv.cm_location import identify_cm_offsets
from vpv.calibration import estimate_relative_rotation, estimate_static_bias
from vpv.rigid_check import self_calibrate_pair, rigid_residual
from vpv.pendulum import (fit_damped_oscillation, inertia_from_physical_pendulum,
                          absolute_inertia_scale)
from vpv.geometrize import equivalent_box, equivalent_ellipsoid
from vpv.impact import contact_line_from_impulse, angular_momentum_jump
from vpv.mathutils import quat_to_rotmat


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return quat_to_rotmat(q)


def test_inertia_identification():
    rng = np.random.default_rng(1)
    # произвольный симметричный положительно определённый тензор (не диагональный)
    Q = _random_rotation(rng)
    I_true = Q @ np.diag([0.0020, 0.0045, 0.0075]) @ Q.T
    rho = np.array([[0.04, 0.01, -0.02], [-0.03, 0.04, 0.02], [0.01, -0.05, 0.03]])
    w0 = np.array([6.0, -11.0, 4.0])  # рад/с, не вдоль главной оси
    sim = simulate_rigid_flight(I_true, w0, rho, duration=0.6, fs=800.0,
                                gyro_noise=0.005, acc_noise=0.03, seed=2)
    res_m = identify_inertia_momentum(sim['t'], sim['gyro'][0])
    res_e = identify_inertia_euler(sim['t'], sim['gyro'][0], window=31)
    w_true = np.sort(np.linalg.eigvalsh(I_true))
    w_true_n = w_true / np.sum(w_true)
    w_m = np.sort(res_m['eigenvalues'])
    w_e = np.sort(res_e['eigenvalues'])
    err_m = np.max(np.abs(w_m - w_true_n))
    err_e = np.max(np.abs(w_e - w_true_n))
    print('inertia momentum ratios:', np.round(w_m, 4), 'err', err_m,
          'resid', res_m['relative_residual'], 'cond', res_m['condition_number'])
    print('inertia euler    ratios:', np.round(w_e, 4), 'err', err_e,
          'resid', res_e['relative_residual'])
    assert err_m < 5e-3, err_m
    assert err_e < 1e-2, err_e
    assert compare_inertias(res_m, res_e) < 1e-2
    assert res_m['positive_definite']
    # собственные векторы с точностью до знака/перестановки
    Vt = np.linalg.eigh(I_true)[1]
    Vm = res_m['eigenvectors']
    overlap = np.abs(Vm.T @ Vt)
    print('min eigenvector overlap:', overlap.max(axis=1).min())
    assert overlap.max(axis=1).min() > 0.99


def test_pure_spin_is_unidentifiable():
    rng = np.random.default_rng(3)
    I_true = np.diag([0.002, 0.004, 0.007])
    # чистое вращение вокруг третьей главной оси -> омега постоянна
    sim = simulate_rigid_flight(I_true, np.array([0.0, 0.0, 10.0]),
                                np.zeros((1, 3)), duration=0.4, fs=800.0)
    exc = excitation_metric(sim['t'], sim['gyro'][0])
    print('pure spin excitation rank_ratio=', exc['rank_ratio'], 'eff_rank=', exc['effective_rank'])
    assert exc['effective_rank'] < 4.0


def test_cm_location_and_relative_rotations():
    rng = np.random.default_rng(4)
    I_true = np.array([[0.0030, 0.0004, -0.0002],
                       [0.0004, 0.0045, 0.0003],
                       [-0.0002, 0.0003, 0.0065]])
    rho = np.array([[0.05, 0.02, -0.01], [-0.04, 0.05, 0.02], [0.02, -0.04, 0.04]])
    Cs = [_random_rotation(rng) for _ in range(3)]
    Cs[0] = np.eye(3)
    sim = simulate_rigid_flight(I_true, np.array([5.0, -9.0, 6.0]), rho,
                                duration=0.7, fs=800.0, sensor_rotations=Cs,
                                gyro_noise=0.003, acc_noise=0.02, seed=5)
    # CM offsets
    cm = identify_cm_offsets(sim['t'], sim['gyro'][0], list(sim['acc']),
                             sensor_rotations=Cs, window=31)
    err = np.max(np.abs(cm['rho'] - rho))
    print('CM offsets true:\n', rho, '\nrec:\n', cm['rho'], '\nerr', err,
          'resid', cm['residual_rms'], 'cond', cm['condition_number'])
    assert err < 5e-3, err
    # взаимные повороты
    for i in range(1, 3):
        cal = estimate_relative_rotation(sim['gyro'][0], sim['gyro'][i])
        # C_i: B->sensor_i; omega_i = C_i omega_B; R_0->i = C_i C_0^T = C_i
        R_err = cal['R'] @ Cs[i].T
        ang = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1)))
        print(f'rotation sensor 0->{i} error deg:', ang, 'rel resid', cal['relative_residual'])
        assert ang < 1.0
    # взаимная калибровка пары + расстояние
    pair = self_calibrate_pair(sim['t'], sim['gyro'][0], sim['gyro'][1],
                               sim['acc'][0], sim['acc'][1])
    # d_ij в осях i; проверим расстояние
    d_true = rho[1] - rho[0]
    print('pair d:', pair['d_ij'], 'true d (B coords):', d_true,
          'norm err', abs(np.linalg.norm(pair['d_ij']) - np.linalg.norm(d_true)),
          'acc resid', pair['acc_residual']['rms'])
    assert abs(np.linalg.norm(pair['d_ij']) - np.linalg.norm(d_true)) < 3e-3


def test_rigid_residual_detects_nonrigidity():
    rng = np.random.default_rng(6)
    I_true = np.diag([0.002, 0.004, 0.007])
    rho = np.array([[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]])
    Cs = [np.eye(3), np.eye(3)]
    sim = simulate_rigid_flight(I_true, np.array([4.0, 7.0, -5.0]), rho,
                                duration=0.5, fs=800.0, sensor_rotations=Cs,
                                gyro_noise=0.002, acc_noise=0.01, seed=7)
    d = rho[1] - rho[0]
    rr = rigid_residual(sim['t'], sim['gyro'][0], sim['acc'][0], sim['acc'][1],
                        np.eye(3), d)
    print('rigid residual rms (rigid):', rr['rms'])
    assert rr['rms'] < 0.1
    # Внесём нежёсткость: добавим к acc второго датчика колебание 2 см/с^2
    acc2 = sim['acc'][1].copy()
    tt = sim['t']
    acc2[:, 0] += 1.0 * np.sin(2 * np.pi * 7 * tt)
    rr2 = rigid_residual(tt, sim['gyro'][0], sim['acc'][0], acc2, np.eye(3), d)
    print('residual with flex:', rr2['rms'])
    assert rr2['rms'] > 5 * rr['rms']


def test_pendulum_and_absolute_scale():
    t = np.arange(0, 8.0, 1 / 400)
    wd = 2 * np.pi / 1.2
    gamma = 0.08
    omega_t = np.exp(-gamma * t) * (1.3 * np.cos(wd * t) - 0.4 * np.sin(wd * t))
    fit = fit_damped_oscillation(t, omega_t)
    print('pendulum fit:', {k: fit[k] for k in ('omega0', 'gamma', 'period_s', 'damping_ratio')})
    assert abs(fit['omega0'] - np.hypot(wd, gamma)) / np.hypot(wd, gamma) < 1e-3
    assert abs(fit['gamma'] - gamma) < 5e-3
    m, d = 0.35, 0.12
    I_cm_true = 0.0042
    I_piv = I_cm_true + m * d * d
    T = 2 * np.pi * np.sqrt(I_piv / (m * 9.80665 * d))
    pend = inertia_from_physical_pendulum(T, m, d)
    assert abs(pend['I_cm_axis'] - I_cm_true) < 1e-6
    # привязка масштаба: I_reg_norm = I_true/tr
    I_true = np.diag([0.0020, 0.0042, 0.0075])
    I_norm = I_true / np.trace(I_true)
    out = absolute_inertia_scale(I_norm, np.array([0.0, 1.0, 0.0]), I_cm_true)
    print('absolute scale recovered:', np.diag(out['I_abs']))
    assert np.allclose(out['I_abs'], I_true, rtol=1e-9)


def test_equivalent_geometry_and_impact():
    m = 0.30
    a, b, c = 0.12, 0.08, 0.05
    I = np.array([m * (b * b + c * c) / 12,
                  m * (a * a + c * c) / 12,
                  m * (a * a + b * b) / 12])
    box = equivalent_box(m, I)
    print('box dims:', box['dims_m'])
    assert abs(box['dims_m']['a'] - a) < 1e-9
    assert abs(box['dims_m']['b'] - b) < 1e-9
    assert abs(box['dims_m']['c'] - c) < 1e-9
    ell = equivalent_ellipsoid(m, I)
    assert ell['valid']
    # контактная точка
    J = np.array([0.0, 0.0, 2.0])
    r_true = np.array([0.05, 0.0, 0.0])
    tau = np.cross(r_true, J)
    cl = contact_line_from_impulse(tau, J)
    print('contact line r_perp:', cl['r_perp'])
    assert np.allclose(cl['r_perp'], r_true, atol=1e-9)
    assert cl['residual_norm'] < 1e-12


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            print('\n===', name)
            fn()
    print('\nALL TESTS PASSED')
