"""Live command-line receiver: raw sensor readings in SI units."""

import argparse
import csv
import sys
import time

from .config import DEFAULT_BODY_ID, DEFAULT_REPORTS_DIR
from .io.csv import CSV_HEADER, sample_row
from .device import bmi160, protocol
from .device.session import Session
from .device.transport import DEFAULT_BAUD, DEFAULT_UDP_PORT, LinkError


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
    p.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR,
                   help=f"experiment reports root (default: {DEFAULT_REPORTS_DIR})")
    p.add_argument("--body-id", default=DEFAULT_BODY_ID,
                   help=f"body identifier for reports (default: {DEFAULT_BODY_ID})")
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


def run_live(session: Session, args, csv_writer, csv_file) -> None:
    info = session.stream.info
    ids = protocol.active_sensor_ids(info)
    latest_acc: dict[int, tuple[float, float, float] | None] = {
        sid: None for sid in ids
    }
    latest_gyro: dict[int, tuple[float, float, float] | None] = {
        sid: None for sid in ids
    }
    counts = {sid: 0 for sid in ids}
    prev_counts = {sid: 0 for sid in ids}
    last_t_us = 0.0
    display_period = 1.0 / args.refresh
    now = time.monotonic()
    last_display = now
    next_display = now + display_period

    def on_stall(stalled):
        print("# no data; reconnecting..." if stalled else "# stream resumed",
              flush=True)

    for batch in session.batches(timeout=0.2, on_stall=on_stall):
        if batch is not None:
            sid, samples = batch
            if sid not in counts:
                counts[sid] = 0
                prev_counts[sid] = 0
                latest_acc[sid] = None
                latest_gyro[sid] = None
                ids = tuple(sorted(counts))
            counts[sid] += len(samples)
            last_t_us = samples[-1][0]
            for t_us, s in samples:
                if s.acc is not None:
                    latest_acc[sid] = s.acc
                if s.gyro is not None:
                    latest_gyro[sid] = s.gyro
                if csv_writer is not None:
                    csv_writer.writerow(sample_row(t_us, sid, s.acc, s.gyro))

        now = time.monotonic()
        if now < next_display:
            continue
        elapsed = max(now - last_display, 1e-9)
        rates = "  ".join(
            f"S{sid}:{(counts[sid] - prev_counts[sid]) / elapsed:6.1f}Hz"
            for sid in ids
        )
        print(
            f"t={last_t_us / 1e6:8.3f}s  {rates}  "
            f"lost={session.link.stats.lost}  crc={session.link.stats.crc_errors}"
        )
        for sid in ids:
            print(
                f"  S{sid}  a={fmt_vec(latest_acc[sid])} m/s^2   "
                f"w={fmt_vec(latest_gyro[sid])} rad/s"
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

    try:
        with Session(args, set_cmd) as session:
            print(
                f"# {session.link.description}: "
                f"{bmi160.describe_config(session.stream.info)}"
            )
            try:
                run_live(session, args, csv_writer, csv_file)
            except KeyboardInterrupt:
                pass
        if session.stop_error is not None:
            print(f"# stop failed: {session.stop_error}", file=sys.stderr)
        if session.stop_info is not None:
            info = session.stop_info
            print(
                f"# stop: packets={info.packets_enqueued} "
                f"dropped={info.packets_dropped} "
                f"duration={info.duration_us / 1e6:.2f}s "
                f"seq_lost={session.link.stats.lost} "
                f"crc={session.link.stats.crc_errors}"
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
