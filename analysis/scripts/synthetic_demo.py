"""Демо: синтетический бросок -> CSV как из прошивки -> JSON-паспорт.

Запуск:
    PYTHONPATH=analysis python3 analysis/scripts/synthetic_demo.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vpv.simulate import simulate_rigid_flight
from vpv.io_log import Recording, save_firmware_csv, load_firmware_csv
from vpv.pipeline import process_throw, predict_omega_validation

I = np.array([[0.0030, 0.0003, -0.0001],
              [0.0003, 0.0050, 0.0002],
              [-0.0001, 0.0002, 0.0070]])
rho = np.array([[0.04, 0.01, -0.02],
                [-0.03, 0.04, 0.02],
                [0.01, -0.05, 0.03]])
sim = simulate_rigid_flight(I, np.array([6.0, -8.0, 5.0]), rho,
                            duration=0.6, fs=800.0,
                            gyro_noise=0.003, acc_noise=0.02, seed=42)
rec = Recording(t=sim['t'], acc=list(sim['acc']), gyro=list(sim['gyro']), meta={})
out_csv = Path('/tmp/opencode/vpv_demo_throw.csv')
save_firmware_csv(out_csv, rec)
rec2 = load_firmware_csv(out_csv)
res = process_throw(rec2.t, rec2.gyro[0], rec2.acc, mass=0.35,
                    i_axis_measured=0.005, axis_unit=[0, 1, 0])
val = predict_omega_validation(rec2.t, rec2.gyro[0], res['inertia_momentum']['I_norm'],
                               split_time=0.15)
print('Файл:', out_csv)
print('Главные отношения:', np.round(res['principal_moments_ratio'], 4))
print('Абсолютные моменты:', np.round(res['absolute_principal_moments'], 5))
print('ЦМ-смещения датчиков:', np.round(res['sensor_offsets_from_cm'], 4))
print('Предсказание omega на 0.45 с: rel RMSE =', round(val['omega_rel_rmse'], 4))
Path('/tmp/opencode/vpv_demo_passport.json').write_text(
    json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
print('JSON:', '/tmp/opencode/vpv_demo_passport.json')
