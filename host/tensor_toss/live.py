"""Live command-line receiver: raw sensor readings in SI units."""

import argparse
import csv
import sys
import time

from .device import bmi160, protocol
from .device.link import Link, LinkError, LinkTimeout, open_link
from .device.transport import DEFAULT_BAUD, DEFAULT_UDP_PORT

CSV_HEADER = [
    "t_us", "sensor",
    "ax_m_s2", "ay_m_s2", "az_m_s2",
    "gx_rad_s", "gy_rad_s", "gz_rad_s",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tensor_toss",
        description="Receive raw BMI160 data from the ESP32 over USB or WiFi UDP "
                    "in SI units.",
    )
    p.add_argument("--port", help="serial port (auto-detected if omitted)")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--wifi", action="store_true",
                   help="use WiFi UDP instead of USB serial")
    p.add_argument("--host",
                   help="ESP32 IP/host for --wifi (default: UDP broadcast discovery)")
    p.add_argument("--wifi-port", type=int, default=DEFAULT_UDP_PORT,
                   help=f"ESP32 UDP port (default: {DEFAULT_UDP_PORT})")
    p.add_argument("--acc-range", choices=list(bmi160.ACC_RANGES))
    p.add_argument("--gyro-range", choices=list(bmi160.GYR_RANGES))
    p.add_argument("--odr", choices=list(bmi160.ODR_CODES))
    p.add_argument("--acc-filter", choices=list(bmi160.FILTERS))
    p.add_argument("--gyr-filter", choices=list(bmi160.FILTERS))
    p.add_argument("--fifo-time", action="store_true",
                   help="enable BMI160 FIFO SENSORTIME frames")
    p.add_argument("--csv", metavar="PATH", help="write all samples to a CSV file")
    p.add_argument("--refresh", type=float, default=5.0,
                   help="live display refresh rate in Hz (default: 5)")
    p.add_argument("--gui", action="store_true",
                   help="open real-time 3D window instead of terminal output")
    return p


def build_set_command(args: argparse.Namespace) -> str | None:
    parts = []
    if args.acc_range:
        parts.append(f"acc={args.acc_range}")
    if args.gyro_range:
        parts.append(f"gyr={args.gyro_range}")
    if args.odr:
        parts.append(f"odr={args.odr}")
    if args.acc_filter:
        parts.append(f"acc_filter={args.acc_filter}")
    if args.gyr_filter:
        parts.append(f"gyr_filter={args.gyr_filter}")
    if args.fifo_time:
        parts.append("fifo_time=1")
    return "set " + " ".join(parts) if parts else None


def fmt_vec(v: tuple[float, float, float] | None) -> str:
    if v is None:
        return "[     --      --      --   ]"
    return "[" + " ".join(f"{x:8.3f}" for x in v) + "]"


def run_live(link: Link, stream, args, stats: dict, csv_writer, csv_file) -> None:
    info = stream.info
    count = info.sensor_count
    latest_acc: list[tuple[float, float, float] | None] = [None] * count
    latest_gyro: list[tuple[float, float, float] | None] = [None] * count
    counts = [0] * count
    prev_counts = [0] * count
    last_t_us = 0
    expected_seq: int | None = None
    display_period = 1.0 / args.refresh
    now = time.monotonic()
    last_display = now
    next_display = now + display_period
    last_packet = now
    last_recover = now
    waiting = False

    while True:
        try:
            pkt = link.read_packet(timeout=0.2)
        except LinkTimeout:
            pkt = None
            now = time.monotonic()
            if not waiting and now - last_packet > 0.5:
                print("# no data; reconnecting...", flush=True)
                waiting = True
            if waiting and now - last_recover >= 0.5:
                link.recover()
                last_recover = now
        if pkt is not None:
            last_packet = time.monotonic()
            if waiting:
                print("# stream resumed", flush=True)
                waiting = False
            if expected_seq is not None and pkt.seq != expected_seq:
                gap = (pkt.seq - expected_seq) & 0xFFFFFFFF
                if gap < 0x80000000:
                    stats["lost"] += gap
            expected_seq = (pkt.seq + 1) & 0xFFFFFFFF

            if pkt.type == protocol.PKT_DATA:
                samples = stream.samples(pkt)
                if samples:
                    count_n = len(samples)
                    counts[pkt.sensor] += count_n
                    last_t_us = pkt.t_end_us
                    for t_us, s in samples:
                        if s.acc is not None:
                            latest_acc[pkt.sensor] = s.acc
                        if s.gyro is not None:
                            latest_gyro[pkt.sensor] = s.gyro
                        if csv_writer is not None:
                            a = s.acc or ("", "", "")
                            g = s.gyro or ("", "", "")
                            csv_writer.writerow([f"{t_us:.0f}", pkt.sensor, *a, *g])
            elif pkt.type == protocol.PKT_STOP:
                return

        now = time.monotonic()
        if now < next_display:
            continue
        elapsed = max(now - last_display, 1e-9)
        rates = "  ".join(
            f"S{i}:{(counts[i] - prev_counts[i]) / elapsed:6.1f}Hz"
            for i in range(count)
        )
        print(
            f"t={last_t_us / 1e6:8.3f}s  {rates}  "
            f"lost={stats['lost']}  crc={link.stats.crc_errors}"
        )
        for i in range(count):
            print(
                f"  S{i}  a={fmt_vec(latest_acc[i])} m/s^2   "
                f"w={fmt_vec(latest_gyro[i])} rad/s"
            )
        if csv_file is not None:
            csv_file.flush()
        prev_counts = counts.copy()
        last_display = now
        next_display = now + display_period


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.refresh <= 0:
        print("error: --refresh must be positive", file=sys.stderr)
        return 2
    if not 0 < args.wifi_port < 65536:
        print("error: --wifi-port must be in 1..65535", file=sys.stderr)
        return 2
    if args.host and not args.wifi:
        print("error: --host requires --wifi", file=sys.stderr)
        return 2
    set_cmd = build_set_command(args)
    if args.gui:
        try:
            from .ui.gui import run_gui
        except ImportError as e:
            print(f"error: GUI requires tkinter ({e})", file=sys.stderr)
            return 1
        return run_gui(args, set_cmd)
    csv_file = open(args.csv, "w", newline="") if args.csv else None
    csv_writer = csv.writer(csv_file) if csv_file is not None else None
    if csv_writer is not None:
        csv_writer.writerow(CSV_HEADER)

    stats = {"lost": 0}
    try:
        with open_link(args) as link:
            stop_info = None
            need_stop = False
            try:
                link.stop()  # make sure the firmware is idle
                if set_cmd is not None:
                    link.command(set_cmd)
                need_stop = True
                stream = link.start_stream()
                print(f"# {link.description}: {bmi160.describe_config(stream.info)}")
                try:
                    run_live(link, stream, args, stats, csv_writer, csv_file)
                except KeyboardInterrupt:
                    pass
            finally:
                if need_stop:
                    try:
                        stop_info = link.stop()
                    except (LinkError, OSError) as e:
                        print(f"# stop failed: {e}", file=sys.stderr)
            if stop_info is not None:
                print(
                    f"# stop: packets={stop_info.packets_enqueued} "
                    f"dropped={stop_info.packets_dropped} "
                    f"duration={stop_info.duration_us / 1e6:.2f}s "
                    f"seq_lost={stats['lost']} crc={link.stats.crc_errors}"
                )
        return 0
    except (LinkError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if csv_file is not None:
            csv_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
