"""Единый длинный CSV-формат для live-потока и файлов опытов."""

import csv

CSV_HEADER = [
    "t_us", "sensor",
    "ax_m_s2", "ay_m_s2", "az_m_s2",
    "gx_rad_s", "gy_rad_s", "gz_rad_s",
]


def sample_row(t_us, sid, acc, gyro) -> list:
    a = acc if acc is not None else ("", "", "")
    g = gyro if gyro is not None else ("", "", "")
    return [f"{float(t_us):.0f}", int(sid), *a, *g]


def write_rows(path, rows) -> None:
    """Write rows produced by `sample_row` to a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for t_us, sid, acc, gyro in rows:
            writer.writerow(sample_row(t_us, sid, acc, gyro))
