"""Legacy parser for the microcontroller/ prototype binary stream.

Kept as a reference for the early protocol. The current host implementation
lives in host/tensor_toss/.
"""
import struct
import time
import serial
import numpy as np

PKT_MAGIC = 0x5AA5
PKT_TYPE_START, PKT_TYPE_DATA, PKT_TYPE_STOP = 1, 2, 3
PKT_FLAG_FIFO_NEAR_FULL = 1 << 0

HDR_FMT = "<HBBIIIHH"          # 20 байт (PacketHeader)
HDR_SIZE = struct.calcsize(HDR_FMT)
START_FMT = "<BBBBffQ"         # 20 байт (StartPayload)
STOP_FMT = "<III"              # 12 байт (StopPayload)

ODR_MAP = {0x06: 25, 0x07: 50, 0x08: 100, 0x09: 200,
           0x0A: 400, 0x0B: 800, 0x0C: 1600, 0x0D: 3200}
SENSOR_TICK_US = 39.0625       # 1 / 25600 с


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


class Bmi160FifoParser:
    """Склеивает байты одного датчика и разбирает кадры FIFO в header mode."""
    def __init__(self, sensor_id: int, odr_hz: float, acc_lsb: float, gyr_lsb: float):
        self.sensor_id = sensor_id
        self.odr_hz = odr_hz
        self.acc_lsb = acc_lsb
        self.gyr_lsb = gyr_lsb
        self.buf = bytearray()

        # Для оценки времени
        self.st_prev_raw = None
        self.st_unwrapped = 0
        self.samples = []      # (t_esp_est_us, gx, gy, gz, ax, ay, az)
        self.sync_pts = []     # (sensortime_unwrapped, t_esp_us)
        self.skipped_frames = 0
        self.pending_count = 0

    def feed(self, chunk: bytes, t_end_us: int):
        self.buf.extend(chunk)
        i = 0
        n = len(self.buf)
        parsed_in_chunk = []

        while i < n:
            hdr = self.buf[i]

            if hdr == 0x80:  # пустой/invalid кадр (маркер конца overread)
                i += 1
                break
            elif hdr == 0x8C:  # GYR (6) + ACC (6)
                if i + 13 > n:
                    break
                gx, gy, gz, ax, ay, az = struct.unpack_from("<hhhhhh", self.buf, i + 1)
                parsed_in_chunk.append((
                    gx / self.gyr_lsb, gy / self.gyr_lsb, gz / self.gyr_lsb,
                    ax / self.acc_lsb, ay / self.acc_lsb, az / self.acc_lsb,
                ))
                i += 13
            elif hdr == 0x88:  # только GYR
                if i + 7 > n:
                    break
                gx, gy, gz = struct.unpack_from("<hhh", self.buf, i + 1)
                parsed_in_chunk.append((
                    gx / self.gyr_lsb, gy / self.gyr_lsb, gz / self.gyr_lsb,
                    np.nan, np.nan, np.nan,
                ))
                i += 7
            elif hdr == 0x84:  # только ACC
                if i + 7 > n:
                    break
                ax, ay, az = struct.unpack_from("<hhh", self.buf, i + 1)
                parsed_in_chunk.append((
                    np.nan, np.nan, np.nan,
                    ax / self.acc_lsb, ay / self.acc_lsb, az / self.acc_lsb,
                ))
                i += 7
            elif hdr == 0x44:  # SENSORTIME (3 байта)
                if i + 4 > n:
                    break
                raw_st = self.buf[i + 1] | (self.buf[i + 2] << 8) | (self.buf[i + 3] << 16)
                if self.st_prev_raw is not None:
                    delta = (raw_st - self.st_prev_raw) & 0xFFFFFF
                    self.st_unwrapped += delta
                else:
                    self.st_unwrapped = raw_st
                self.st_prev_raw = raw_st
                self.sync_pts.append((self.st_unwrapped, t_end_us))
                i += 4
            elif hdr == 0x40:  # SKIP_FRAME (1 байт)
                if i + 2 > n:
                    break
                self.skipped_frames += self.buf[i + 1]
                i += 2
            elif hdr == 0x48:  # FIFO_CONFIG_CHANGE (1 байт)
                if i + 2 > n:
                    break
                i += 2
            else:
                # Неизвестный байт — сдвигаемся на 1 и ищем следующий заголовок
                i += 1

        del self.buf[:i]

        # Привязываем пакет отсчётов по времени (уточнится регрессией после записи)
        dt_us = 1e6 / self.odr_hz
        k = len(parsed_in_chunk)
        for idx, vals in enumerate(parsed_in_chunk):
            t_approx = t_end_us - (k - 1 - idx) * dt_us
            self.samples.append((t_approx, *vals))

    def calibrate_timestamps(self) -> tuple[float, float]:
        """Возвращает (a, b) для t_esp_us = a * sample_idx + b и обновляет реальную частоту."""
        n = len(self.samples)
        if n < 20:
            return 1e6 / self.odr_hz, 0.0

        # Если есть кадры sensortime (0x44), калибруем через них;
        # иначе — напрямую по t_end_us (индекс конца каждой пачки).
        t_arr = np.array([s[0] for s in self.samples], dtype=np.float64)
        idx = np.arange(n, dtype=np.float64)
        a, b = np.polyfit(idx, t_arr, 1)  # лучше заменить на квантильную/RANSAC регрессию по нижней границе
        real_hz = 1e6 / a
        print(f"Датчик {self.sensor_id}: номинал {self.odr_hz} Гц, факт ≈ {real_hz:.3f} Гц")
        for j in range(n):
            _, *vals = self.samples[j]
            self.samples[j] = (a * j + b, *vals)
        return a, b


def read_stream(port: str, baud: int = 921600):
    ser = serial.Serial(port, baud, timeout=0.5)
    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"s")  # запускает новую 10-секундную запись (не забудьте import time)
    print(f"Подключено к {port} @ {baud}, отправил 's', жду START...")
    rx = bytearray()
    parsers = {}
    expected_seq = 0
    lost_packets = 0

    try:
        chunk = ser.read(4096)    
        while True:
            rx.extend(ser.read(4096))
            if not chunk:
                print("...нет байт с ESP32")
                continue
            rx.extend(chunk)
            while True:
                # 1. Ищем magic 0x5AA5 (little-endian: A5 5A)
                pos = rx.find(b"\xA5\x5A")
                if pos < 0:
                    rx.clear()
                    break
                if pos > 0:
                    del rx[:pos]

                if len(rx) < HDR_SIZE + 2:
                    break

                magic, ptype, sensor, seq, t0, t1, plen, flags = struct.unpack_from(HDR_FMT, rx, 0)
                total = HDR_SIZE + plen + 2
                if len(rx) < total:
                    break

                frame = bytes(rx[:total])
                del rx[:total]

                calc_crc = crc16_ccitt_false(frame[:-2])
                recv_crc = struct.unpack_from("<H", frame, total - 2)[0]
                if calc_crc != recv_crc:
                    print(f"CRC ошибка на seq={seq}")
                    continue

                if seq != expected_seq:
                    lost_packets += (seq - expected_seq)
                    print(f"Потеря пакетов: ожидался {expected_seq}, пришёл {seq}")
                expected_seq = seq + 1

                payload = frame[HDR_SIZE:HDR_SIZE + plen]

                if ptype == PKT_TYPE_START:
                    scount, odr_code, acc_r, gyr_r, acc_lsb, gyr_lsb, t_abs = struct.unpack(START_FMT, payload)
                    odr_hz = ODR_MAP[odr_code]
                    parsers = {
                        i: Bmi160FifoParser(i, odr_hz, acc_lsb, gyr_lsb)
                        for i in range(scount)
                    }
                    print(f"START: {scount} датчиков, ODR={odr_hz} Гц")

                elif ptype == PKT_TYPE_DATA and sensor in parsers:
                    if flags & PKT_FLAG_FIFO_NEAR_FULL:
                        print(f"Внимание: FIFO датчика {sensor} был почти полон (seq={seq})")
                    parsers[sensor].feed(payload, t1)

                elif ptype == PKT_TYPE_STOP:
                    enq, dropped, dur_us = struct.unpack(STOP_FMT, payload)
                    print(f"STOP: отправлено={enq}, дроп ESP={dropped}, потеря USB={lost_packets}, длит={dur_us/1e6:.2f} с")
                    return parsers
    finally:
        ser.close()


def align_to_common_grid(parsers: dict, target_hz: float = 400.0):
    """Приводит все датчики (даже с разными ODR) к общей временной сетке."""
    arrays = {}
    for sid, p in parsers.items():
        p.calibrate_timestamps()
        arrays[sid] = np.array(p.samples, dtype=np.float64)

    t_start = max(a[0, 0] for a in arrays.values())
    t_end = min(a[-1, 0] for a in arrays.values())
    t_grid = np.arange(t_start, t_end, 1e6 / target_hz)

    synced = {}
    for sid, a in arrays.items():
        # Интерполируем каждый из 6 каналов (gx, gy, gz, ax, ay, az) на общую сетку
        cols = [np.interp(t_grid, a[:, 0], a[:, c]) for c in range(1, 7)]
        synced[sid] = np.column_stack(cols)
    return t_grid, synced


if __name__ == "__main__":
    parsers = read_stream("/dev/cu.usbserial-110", baud=921600)  # на Linux/macOS: /dev/ttyUSB0
    t_grid, synced = align_to_common_grid(parsers, target_hz=400.0)
    print(f"Синхронизировано точек: {len(t_grid)}")