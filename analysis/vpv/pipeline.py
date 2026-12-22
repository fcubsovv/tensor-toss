"""Основной конвейер: из записи в паспорт тела и проверку модели."""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from .calibration import estimate_static_bias
from .cm_location import identify_cm_offsets
from .geometrize import (equivalent_box, equivalent_ellipsoid, radii_of_gyration,
                         inertia_ellipsoid_quadric)
from .inertia_id import (identify_inertia_momentum, identify_inertia_euler,
                         compare_inertias, excitation_metric, inertia_matrix,
                         inertia_vector)
from .io_log import load_firmware_csv
from .mathutils import integrate_orientation, quat_to_rotmat, smooth
from .pendulum import absolute_inertia_scale, inertia_from_physical_pendulum
from .rigid_check import self_calibrate_pair


def process_throw(t, omega_ref, acc_list, *,
                  sensor_rotations=None,
                  mass: float | None = None,
                  trim_edges_s: float = 0.03,
                  savgol_window: int = 31,
                  i_axis_measured: float | None = None,
                  axis_unit=None,
                  i_axis_err: float = 0.0,
                  do_euler_method: bool = True) -> dict:
    """Полный разбор одного окна свободного полёта.

    omega_ref: (N,3) опорного датчика A (в его осях).
    acc_list: список (N,3) всех датчиков в их осях.
    sensor_rotations: список C_i (оси A -> оси i) для приведения ускорений к A;
    если None — считается, что оси совпадают.
    """
    t = np.asarray(t, float)
    omega_ref = np.asarray(omega_ref, float)
    acc_list = [np.asarray(a, float) for a in acc_list]
    n = len(t)
    mask = (t >= t[0] + trim_edges_s) & (t <= t[-1] - trim_edges_s)
    if np.count_nonzero(mask) < 20:
        mask = np.ones(n, bool)
    tw = t[mask]
    ww = omega_ref[mask]
    accl = [a[mask] for a in acc_list]

    exc = excitation_metric(tw, ww)
    inertia_m = identify_inertia_momentum(tw, ww, exclude_edges_s=0.0)
    out = {
        'n_samples': int(len(tw)),
        'duration_s': float(tw[-1] - tw[0]),
        'excitation': {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in exc.items()},
        'inertia_momentum': _jsonable_inertia(inertia_m),
    }
    if do_euler_method:
        inertia_e = identify_inertia_euler(tw, ww, window=savgol_window)
        out['inertia_euler'] = _jsonable_inertia(inertia_e)
        out['methods_agreement_max_eig_diff'] = compare_inertias(inertia_m, inertia_e)

    cm = identify_cm_offsets(tw, ww, accl, sensor_rotations=sensor_rotations,
                             window=savgol_window, exclude_edges_s=0.0)
    out['sensor_offsets_from_cm'] = cm['rho'].tolist()
    out['cm_fit'] = {
        'sigma_m': cm['sigma'].tolist(),
        'residual_rms_m_s2': cm['residual_rms'],
        'condition_number': cm['condition_number'],
        'singular_values': cm['singular_values'].tolist(),
    }
    out['I_shape_norm'] = inertia_m['I_norm'].tolist()
    out['principal_moments_ratio'] = inertia_m['ratios'].tolist()
    out['principal_axes_in_A'] = inertia_m['eigenvectors'].tolist()

    if i_axis_measured is not None:
        ax = np.array([1.0, 0.0, 0.0]) if axis_unit is None else np.asarray(axis_unit, float)
        scaled = absolute_inertia_scale(inertia_m['I_norm'], ax, i_axis_measured,
                                        I_axis_err=i_axis_err)
        out['absolute_inertia'] = {
            'I_abs': scaled['I_abs'].tolist(),
            'I_axis_measured': float(i_axis_measured),
            'axis_unit_in_A': (ax / np.linalg.norm(ax)).tolist(),
            'scale_lambda': scaled['scale_lambda'],
            'relative_scale_err': scaled['relative_scale_err'],
        }
        I_abs = scaled['I_abs']
        eig = np.linalg.eigvalsh(I_abs)
        out['absolute_principal_moments'] = eig.tolist()
        out['inertia_ellipsoid'] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in inertia_ellipsoid_quadric(I_abs).items()
        }
        if mass is not None and mass > 0:
            out['radii_of_gyration_m'] = radii_of_gyration(mass, eig).tolist()
            out['equivalent_box'] = equivalent_box(mass, eig)
            out['equivalent_ellipsoid'] = equivalent_ellipsoid(mass, eig)
    return out


def predict_omega_validation(t, omega, I, split_time: float, horizon_s: float | None = None) -> dict:
    """Проверка предсказания: берём состояние в момент split_time и интегрируем
    свободное вращение с тензором I, сравниваем с измеренной omega на горизонте.
    I может быть нормирован на любой масштаб (уравнение Эйлера однородно)."""
    from .simulate import predict_torque_free
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    i_split = int(np.argmin(np.abs(t - split_time)))
    t0 = t[i_split]
    if horizon_s is None:
        horizon_s = float(t[-1] - t0)
    # равномерная сетка прогноза, интерполяция измерения
    from scipy.interpolate import interp1d
    f = interp1d(t, omega, axis=0, bounds_error=False, fill_value='extrapolate')
    pred = predict_torque_free(np.asarray(I, float), omega[i_split], horizon_s,
                               fs=1.0 / np.median(np.diff(t)))
    tp = t0 + pred['t']
    meas = f(tp)
    err = pred['omega'] - meas
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rel = float(rmse / max(np.sqrt(np.mean(meas ** 2)), 1e-12))
    return {
        'split_time': float(t0),
        'horizon_s': float(horizon_s),
        'omega_rmse_rad_s': rmse,
        'omega_rel_rmse': rel,
        't': tp.tolist(),
        'omega_pred': pred['omega'].tolist(),
        'omega_meas': meas.tolist(),
    }


def _jsonable_inertia(res: dict) -> dict:
    out = {}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        elif isinstance(v, dict):
            out[k] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def multisensor_calibration(t, gyro_list, acc_list, *, fs_resample: float | None = None) -> dict:
    """Взаимная калибровка датчиков: ориентации R_iA (A -> i), позиции d_iA."""
    t = np.asarray(t, float)
    out = {'pairs': {}}
    wA = gyro_list[0]
    for i in range(1, len(gyro_list)):
        cal = self_calibrate_pair(t, wA, gyro_list[i], acc_list[0], acc_list[i])
        out['pairs'][f'0-{i}'] = {
            'R_0toi': cal['R_ji'].tolist(),
            'd_0toi_m': cal['d_ij'].tolist(),
            'gyro_rel_residual': cal['gyro_residual']['normalized_rms'],
            'acc_residual_rms_m_s2': cal['acc_residual']['rms'],
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description='VPV: разбор записи свободного полёта')
    ap.add_argument('csv', help='CSV из прошивки (t_us, s0_ax, ..., s2_gz)')
    ap.add_argument('--acc-range', default='8g', choices=['2g', '4g', '8g', '16g'])
    ap.add_argument('--gyro-range', default='2000dps',
                    choices=['125dps', '250dps', '500dps', '1000dps', '2000dps'])
    ap.add_argument('--mass', type=float, default=None, help='масса тела, кг')
    ap.add_argument('--trim', type=float, default=0.03, help='отступить от краёв окна, с')
    ap.add_argument('--out', default=None, help='куда сохранить JSON')
    args = ap.parse_args(argv)
    rec = load_firmware_csv(args.csv, acc_range=args.acc_range, gyro_range=args.gyro_range)
    # по умолчанию считаем оси датчиков совпадающими; для реальной сборки
    # нужно передать калиброванные повороты (см. multisenor_calibration)
    result = process_throw(rec.t, rec.gyro[0], rec.acc, mass=args.mass, trim_edges_s=args.trim)
    result['meta'] = rec.meta
    txt = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(txt, encoding='utf-8')
    else:
        print(txt)


if __name__ == '__main__':
    main()
