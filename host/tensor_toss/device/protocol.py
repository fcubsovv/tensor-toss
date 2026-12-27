"""Wire format shared with firmware/src/protocol.h (little-endian)."""

import binascii
import struct
from dataclasses import dataclass

MAGIC = 0x5AA5
MAGIC_BYTES = struct.pack("<H", MAGIC)

PKT_START = 1
PKT_DATA = 2
PKT_STOP = 3
PKT_FILE_DUMP = 4
SENSOR_NONE = 0xFF

FLAG_FIFO_NEAR_FULL = 1 << 0

MAX_SENSORS = 3
MAX_PAYLOAD = 1024
CRC_SIZE = 2
DUMP_MAX_CHUNK = 960

HEADER_FMT = "<HBBIIIIHH"   # magic, type, sensor, seq, t0, t1, sensor_time, len, flags
START_FMT = "<8Bfff3I"      # 8 config bytes, 3 floats, 3 start sensor times
STOP_FMT = "<III"

HEADER_SIZE = struct.calcsize(HEADER_FMT)
START_SIZE = struct.calcsize(START_FMT)
STOP_SIZE = struct.calcsize(STOP_FMT)

assert HEADER_SIZE == 24
assert START_SIZE == 32
assert STOP_SIZE == 12


@dataclass(frozen=True)
class Packet:
    type: int
    sensor: int
    seq: int
    t_start_us: int
    t_end_us: int
    sensor_time: int
    flags: int
    payload: bytes


@dataclass(frozen=True)
class StartInfo:
    sensor_count: int
    sensor_mask: int
    acc_range: int
    gyr_range: int
    acc_filter: int
    gyr_filter: int
    fifo_time: bool
    acc_lsb_per_g: float
    gyr_lsb_per_dps: float
    odr_hz: float
    start_sensor_time: tuple[int, int, int]


@dataclass(frozen=True)
class StopInfo:
    packets_enqueued: int
    packets_dropped: int
    duration_us: int


@dataclass
class StreamStats:
    crc_errors: int = 0
    malformed: int = 0
    lost: int = 0
    duplicates: int = 0


def crc16(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF)


def parse_start(payload: bytes) -> StartInfo:
    v = struct.unpack(START_FMT, payload)
    sensor_count = int(v[0])
    sensor_mask = int(v[7]) or ((1 << sensor_count) - 1)
    return StartInfo(
        sensor_count=sensor_count,
        sensor_mask=sensor_mask,
        acc_range=v[2],
        gyr_range=v[3],
        acc_filter=v[4],
        gyr_filter=v[5],
        fifo_time=bool(v[6]),
        acc_lsb_per_g=v[8],
        gyr_lsb_per_dps=v[9],
        odr_hz=v[10],
        start_sensor_time=(int(v[11]), int(v[12]), int(v[13])),
    )


def active_sensor_ids(info: StartInfo) -> tuple[int, ...]:
    """Физические номера активных датчиков из маски START-пакета."""
    ids = tuple(
        i for i in range(MAX_SENSORS) if info.sensor_mask & (1 << i)
    )
    if not ids:
        return tuple(range(info.sensor_count))
    return ids


def parse_stop(payload: bytes) -> StopInfo:
    return StopInfo(*struct.unpack(STOP_FMT, payload))


def take_packet(buf: bytearray, stats: StreamStats | None = None) -> Packet | None:
    """Extract one valid packet from the front of buf, discarding noise.

    Returns None when more bytes are needed (or when only noise was dropped).
    """
    while True:
        pos = buf.find(MAGIC_BYTES)
        if pos < 0:
            if buf and buf[-1] == MAGIC_BYTES[0]:
                del buf[:-1]
            else:
                buf.clear()
            return None
        if pos:
            del buf[:pos]
        if len(buf) < HEADER_SIZE + CRC_SIZE:
            return None

        (
            magic,
            ptype,
            sensor,
            seq,
            t0,
            t1,
            sensor_time,
            plen,
            flags,
        ) = struct.unpack_from(HEADER_FMT, buf, 0)
        if magic != MAGIC or plen > MAX_PAYLOAD:
            if stats is not None:
                stats.malformed += 1
            del buf[:2]
            continue

        total = HEADER_SIZE + plen + CRC_SIZE
        if len(buf) < total:
            return None

        frame = bytes(buf[:total])
        expected_crc = struct.unpack_from("<H", frame, total - CRC_SIZE)[0]
        if crc16(frame[:-CRC_SIZE]) != expected_crc:
            if stats is not None:
                stats.crc_errors += 1
            del buf[:2]
            continue

        del buf[:total]
        return Packet(
            type=ptype,
            sensor=sensor,
            seq=seq,
            t_start_us=t0,
            t_end_us=t1,
            sensor_time=sensor_time,
            flags=flags,
            payload=frame[HEADER_SIZE:HEADER_SIZE + plen],
        )
