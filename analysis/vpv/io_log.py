"""Ввод/вывод логов ESP32 (CSV/бинарный формат) и подготовка данных."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Масштабы BMI160 (LSB -> физические единицы) для выбранных диапазонов.
# Акселерометр: ±2g=16384, ±4g=8192, ±8g=4096, ±16g=2048 LSB/g.
ACC_LSB_PER_G = {'2g': 16384.0, '4g': 8192.0, '8g': 4096.0, '16g': 2048.0}
# Гироскоп: ±125=262.144, ±250=131.072, ±500=65.536, ±1000=32.768, ±2000=16.384 LSB/(deg/s)
GYRO_LSB_PER_DPS = {'125dps': 262.144, '250dps': 131.072, '500dps': 65.536,
                    '1000dps': 32.768, '2000dps': 16.384}
G0 = 9.80665


@dataclass
class Recording:
    t: np.ndarray                      # (N,) секунды
    acc: list[np.ndarray]              # M массивов (N,3) м/с^2 в осях датчиков
    gyro: list[np.ndarray]             # M массивов (N,3) рад/с в осях датчиков
    meta: dict = field(default_factory=dict)

    @property
    def n_sensors(self) -> int:
        return len(self.acc)


def load_firmware_csv(path: str, *, acc_range: str = '8g',
                      gyro_range: str = '2000dps') -> Recording:
    """Читает CSV из прошивки: строка заголовка с t_us и s{i}{ax,ay,az,gx,gy,gz},
    далее целочисленные отсчёты АЦП. Метаданные можно передать аргументами
    (должны совпадать с настройками прошивки). Если в комментарии есть
    `sensor_status=101`, отсутствующие датчики помечаются в meta['active']."""
    status = None
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        raw_lines = f.readlines()
    lines = []
    for ln in raw_lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith('#'):
            if 'sensor_status=' in s:
                val = s.split('sensor_status=', 1)[1].split()[0].strip()
                status = [c == '1' for c in val]
            continue
        lines.append(s)
    header = [h.strip() for h in lines[0].split(',')]
    data = np.loadtxt(lines[1:], delimiter=',')
    if data.ndim == 1:
        data = data[None, :]
    idx = {name: i for i, name in enumerate(header)}
    t_us = data[:, idx.get('t_us', 0)]
    t = (t_us - t_us[0]) * 1e-6
    acc_scale = G0 / ACC_LSB_PER_G[acc_range]
    gyro_scale = (np.pi / 180.0) / GYRO_LSB_PER_DPS[gyro_range]
    sensors = sorted({h[:h.find('_')] for h in header if h.startswith('s') and '_' in h})
    acc, gyro = [], []
    for s in sensors:
        a = np.column_stack([data[:, idx[f'{s}_ax']], data[:, idx[f'{s}_ay']], data[:, idx[f'{s}_az']]]) * acc_scale
        g = np.column_stack([data[:, idx[f'{s}_gx']], data[:, idx[f'{s}_gy']], data[:, idx[f'{s}_gz']]]) * gyro_scale
        acc.append(a)
        gyro.append(g)
    meta = {'source': path, 'acc_range': acc_range, 'gyro_range': gyro_range,
            'sensors': sensors, 'active': status if status is not None else [True] * len(sensors)}
    return Recording(t=t, acc=acc, gyro=gyro, meta=meta)


def active_indices(rec: Recording) -> list[int]:
    """Индексы реально присутствующих датчиков (если прошивка сообщила статус)."""
    active = rec.meta.get('active')
    if active is None:
        return list(range(rec.n_sensors))
    return [i for i, ok in enumerate(active) if ok]


def save_firmware_csv(path: str, rec: Recording, *,
                      acc_range: str = '8g', gyro_range: str = '2000dps') -> None:
    """Запись в том же формате (удобно для синтетики/тестов и обмена)."""
    m = rec.n_sensors
    header = ['t_us']
    for i in range(m):
        header += [f's{i}_ax', f's{i}_ay', f's{i}_az', f's{i}_gx', f's{i}_gy', f's{i}_gz']
    t_us = np.round(rec.t * 1e6).astype(np.int64)
    acc_lsb = 1.0 / (G0 / ACC_LSB_PER_G[acc_range])
    gyro_lsb = 1.0 / ((np.pi / 180.0) / GYRO_LSB_PER_DPS[gyro_range])
    cols = [t_us]
    for i in range(m):
        cols += [np.round(rec.acc[i][:, j] * acc_lsb).astype(np.int64) for j in range(3)]
        cols += [np.round(rec.gyro[i][:, j] * gyro_lsb).astype(np.int64) for j in range(3)]
    arr = np.column_stack(cols)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(','.join(header) + '\n')
        np.savetxt(f, arr, fmt='%d', delimiter=',')


# Бинарный формат потоковой передачи/логирования:
# [uint32 t_us][18 * int16 raw] = 40 байт на отсчёт.
def pack_binary_packet(t_us: int, raw18: np.ndarray) -> bytes:
    import struct
    vals = [int(np.clip(v, -32768, 32767)) for v in np.asarray(raw18).reshape(-1)]
    assert len(vals) == 18
    return struct.pack('<I18h', int(t_us) & 0xFFFFFFFF, *vals)


def unpack_binary_packets(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (t_us, raw[N,18]). Размер записи 40 байт."""
    import struct
    size = 40
    n = len(data) // size
    t_us = np.empty(n, np.uint32)
    raw = np.empty((n, 18), np.int16)
    for k in range(n):
        vals = struct.unpack_from('<I18h', data, k * size)
        t_us[k] = vals[0]
        raw[k] = vals[1:]
    return t_us, raw


def recording_from_raw(t_us: np.ndarray, raw: np.ndarray, *, acc_range: str = '8g',
                       gyro_range: str = '2000dps', n_sensors: int = 3) -> Recording:
    """Преобразование сырых 18 int16 (3 датчика * (a xyz, g xyz)) в Recording."""
    t = (np.asarray(t_us, float) - float(t_us[0])) * 1e-6
    acc_scale = G0 / ACC_LSB_PER_G[acc_range]
    gyro_scale = (np.pi / 180.0) / GYRO_LSB_PER_DPS[gyro_range]
    acc, gyro = [], []
    for i in range(n_sensors):
        base = 6 * i
        acc.append(np.asarray(raw[:, base:base + 3], float) * acc_scale)
        gyro.append(np.asarray(raw[:, base + 3:base + 6], float) * gyro_scale)
    return Recording(t=t, acc=acc, gyro=gyro,
                     meta={'acc_range': acc_range, 'gyro_range': gyro_range,
                           'n_sensors': n_sensors})
