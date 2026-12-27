#!/usr/bin/env python3
"""Конвертер всех .bin из папки bin/ в .csv в папку csv/ по protocol.h."""

import csv
import math
import struct
from pathlib import Path

INPUT_DIR = Path("bin")   # папка с .bin файлами
OUTPUT_DIR = Path("csv")  # папка для .csv файлов

PKT_MAGIC = 0x5AA5
PKT_TYPE_START = 1
PKT_TYPE_DATA = 2
PKT_TYPE_STOP = 3
PKT_MAX_PAYLOAD = 1024
PKT_CRC_SIZE = 2

HEADER_STRUCT = struct.Struct("<HBBIIIIHH")      # 24 байта
START_STRUCT = struct.Struct("<BBBBBBBBfffIII")  # 32 байта
STOP_STRUCT = struct.Struct("<III")              # 12 байт
CRC_STRUCT = struct.Struct("<H")

G_STD = 9.80665
DEG2RAD = math.pi / 180.0


def crc16_ccitt_false(buf: memoryview | bytes) -> int:
    crc = 0xFFFF
    for b in buf:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def parse_fifo(buf: bytearray, acc_lsb: float, gyr_lsb: float):
    idx, n = 0, len(buf)
    samples = []
    while idx < n:
        hdr = buf[idx]
        if hdr == 0x8C:  # gyro + acc (1 + 12)
            if idx + 13 > n:
                break
            gx, gy, gz, ax, ay, az = struct.unpack_from("<6h", buf, idx + 1)
            samples.append((
                ax * G_STD / acc_lsb, ay * G_STD / acc_lsb, az * G_STD / acc_lsb,
                gx * DEG2RAD / gyr_lsb, gy * DEG2RAD / gyr_lsb, gz * DEG2RAD / gyr_lsb,
            ))
            idx += 13
        elif hdr == 0x84:  # acc only (1 + 6)
            if idx + 7 > n:
                break
            ax, ay, az = struct.unpack_from("<3h", buf, idx + 1)
            samples.append((
                ax * G_STD / acc_lsb, ay * G_STD / acc_lsb, az * G_STD / acc_lsb,
                "", "", "",
            ))
            idx += 7
        elif hdr == 0x88:  # gyro only (1 + 6)
            if idx + 7 > n:
                break
            gx, gy, gz = struct.unpack_from("<3h", buf, idx + 1)
            samples.append((
                "", "", "",
                gx * DEG2RAD / gyr_lsb, gy * DEG2RAD / gyr_lsb, gz * DEG2RAD / gyr_lsb,
            ))
            idx += 7
        elif hdr == 0x44:  # SENSORTIME (1 + 3)
            if idx + 4 > n:
                break
            idx += 4
        elif hdr in (0x40, 0x48):  # skip / config (1 + 1)
            if idx + 2 > n:
                break
            idx += 2
        else:
            idx += 1
    del buf[:idx]
    return samples


def convert_file(bin_path: Path, csv_path: Path) -> None:
    raw = bin_path.read_bytes()
    pos, total = 0, len(raw)
    hdr_size = HEADER_STRUCT.size

    acc_lsb, gyr_lsb, odr_hz = 2048.0, 16.4, 800.0
    streams: dict[int, bytearray] = {}
    rows = 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_us", "sensor", "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_rad_s", "gy_rad_s", "gz_rad_s"])

        while pos + hdr_size + PKT_CRC_SIZE <= total:
            magic, ptype, sensor, seq, t_start, t_end, sensor_time, plen, flags = HEADER_STRUCT.unpack_from(raw, pos)
            if magic != PKT_MAGIC or plen > PKT_MAX_PAYLOAD or pos + hdr_size + plen + PKT_CRC_SIZE > total:
                pos += 1
                continue

            pkt_end = pos + hdr_size + plen
            (crc_file,) = CRC_STRUCT.unpack_from(raw, pkt_end)
            if crc16_ccitt_false(memoryview(raw)[pos:pkt_end]) != crc_file:
                pos += 1
                continue

            payload = raw[pos + hdr_size : pkt_end]
            pos = pkt_end + PKT_CRC_SIZE

            if ptype == PKT_TYPE_START and len(payload) == START_STRUCT.size:
                vals = START_STRUCT.unpack_from(payload, 0)
                acc_lsb, gyr_lsb, odr_hz = vals[8], vals[9], vals[10] if vals[10] > 0 else 800.0
            elif ptype == PKT_TYPE_DATA:
                buf = streams.setdefault(sensor, bytearray())
                buf.extend(payload)
                samples = parse_fifo(buf, acc_lsb, gyr_lsb)
                k = len(samples)
                if k == 0:
                    continue
                dt = (t_end - t_start) / (k - 1) if (t_end > t_start and k > 1) else (1_000_000.0 / odr_hz)
                for i, s in enumerate(samples):
                    t_us = int(round(t_start + (i - (k - 1)) * dt)) if k > 1 else int(t_start)
                    w.writerow([t_us, sensor, *s])
                    rows += 1

    print(f"[OK] {bin_path.name} -> {csv_path.name} ({rows} строк)")


def main() -> None:
    if not INPUT_DIR.is_dir():
        print(f"Нет папки: {INPUT_DIR.resolve()}")
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INPUT_DIR.glob("*.bin"))
    if not files:
        print(f"В {INPUT_DIR}/ нет .bin файлов")
        return
    for p in files:
        convert_file(p, OUTPUT_DIR / f"{p.stem}.csv")


if __name__ == "__main__":
    main()