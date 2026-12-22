"""BMI160 configuration values and FIFO frame decoding to SI units."""

import math
import struct
from dataclasses import dataclass

G0 = 9.80665
DPS_TO_RAD_S = math.pi / 180.0

# Register codes (see firmware/src/bmi160_regs.h) with their text names.
ACC_RANGES = {"2g": 0x03, "4g": 0x05, "8g": 0x08, "16g": 0x0C}
GYR_RANGES = {
    "125dps": 0x04,
    "250dps": 0x03,
    "500dps": 0x02,
    "1000dps": 0x01,
    "2000dps": 0x00,
}
ODR_CODES = {
    "25": 0x06,
    "50": 0x07,
    "100": 0x08,
    "200": 0x09,
    "400": 0x0A,
    "800": 0x0B,
    "1600": 0x0C,
}
FILTERS = {"osr4": 0x00, "osr2": 0x01, "normal": 0x02}

ACC_LSB_PER_G = {0x03: 16384.0, 0x05: 8192.0, 0x08: 4096.0, 0x0C: 2048.0}
GYR_LSB_PER_DPS = {0x00: 16.4, 0x01: 32.8, 0x02: 65.6, 0x03: 131.2, 0x04: 262.4}
ODR_HZ = {code: float(hz) for hz, code in ODR_CODES.items()}

_ACC_NAMES = {code: name for name, code in ACC_RANGES.items()}
_GYR_NAMES = {code: name for name, code in GYR_RANGES.items()}
_FILTER_NAMES = {code: name for name, code in FILTERS.items()}


def describe_config(info) -> str:
    """Human-readable description of a protocol.StartInfo."""
    return (
        f"odr={info.odr_hz:g}Hz acc=±{_ACC_NAMES.get(info.acc_range, '?')} "
        f"gyr=±{_GYR_NAMES.get(info.gyr_range, '?')} "
        f"acc_filter={_FILTER_NAMES.get(info.acc_filter, '?')} "
        f"gyr_filter={_FILTER_NAMES.get(info.gyr_filter, '?')} "
        f"fifo_time={int(info.fifo_time)}"
    )


@dataclass(frozen=True)
class Sample:
    sensor: int
    acc: tuple[float, float, float] | None   # m/s^2
    gyro: tuple[float, float, float] | None  # rad/s
    sensortime: int | None = None            # raw 24-bit ticks if present


class FifoParser:
    """Parses raw BMI160 FIFO bytes (header mode) into physical samples."""

    def __init__(
        self, sensor: int, acc_lsb_per_g: float, gyr_lsb_per_dps: float
    ):
        self.sensor = sensor
        self._acc_scale = G0 / acc_lsb_per_g
        self._gyr_scale = DPS_TO_RAD_S / gyr_lsb_per_dps
        self._buf = bytearray()
        self.last_sensortime: int | None = None
        self.skipped_frames = 0
        self.malformed = 0

    def feed(self, data: bytes) -> list[Sample]:
        buf = self._buf
        buf.extend(data)
        out: list[Sample] = []
        i = 0
        n = len(buf)
        while i < n:
            hdr = buf[i]
            if hdr in (0x8C, 0x84, 0x88):
                count = 6 if hdr == 0x8C else 3
                size = 1 + 2 * count
                if i + size > n:
                    break
                vals = struct.unpack_from(f"<{count}h", buf, i + 1)
                i += size
                if hdr == 0x8C:
                    gyro = tuple(v * self._gyr_scale for v in vals[:3])
                    acc = tuple(v * self._acc_scale for v in vals[3:])
                elif hdr == 0x84:
                    acc = tuple(v * self._acc_scale for v in vals)
                    gyro = None
                else:
                    acc = None
                    gyro = tuple(v * self._gyr_scale for v in vals)
                out.append(Sample(self.sensor, acc, gyro, self.last_sensortime))
            elif hdr == 0x44:  # SENSORTIME frame
                if i + 4 > n:
                    break
                self.last_sensortime = (
                    buf[i + 1] | (buf[i + 2] << 8) | (buf[i + 3] << 16)
                )
                i += 4
            elif hdr == 0x40:  # skip frame
                if i + 2 > n:
                    break
                self.skipped_frames += buf[i + 1]
                i += 2
            elif hdr == 0x48:  # FIFO config change frame
                if i + 2 > n:
                    break
                i += 2
            else:
                self.malformed += 1
                i += 1
        if i:
            del buf[:i]
        return out
