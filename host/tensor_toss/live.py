"""Live command-line receiver: raw sensor readings in SI units."""

import argparse
import csv
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

from body.identification.tracking import DEFAULT_WINDOW_S
from body.identification.tracking_smooth import (
    DEFAULT_DEVIATION_WEIGHT,
    DEFAULT_KNOT_SPACING_S,
)

from .config import (
    DEFAULT_BODY_ID,
    DEFAULT_FLASH_RECORD_S,
    DEFAULT_REPORTS_DIR,
    FLASH_STATUS_MAX_ERRORS,
    FLASH_STATUS_POLL_S,
    MAX_FLASH_RECORD_S,
)
from .io.csv import CSV_HEADER, sample_row
from .device import bmi160, protocol
from .device.link import SaveResult, SaveStatus, open_link
from .device.session import Session
from .device.transport import DEFAULT_BAUD, DEFAULT_UDP_PORT, LinkError
from .experiment.importer import ImportResult, import_recording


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
    p.add_argument(
        "--flash-record", nargs="?", const=DEFAULT_FLASH_RECORD_S, type=int,
        metavar="SECONDS",
        help="record to ESP32 flash while this CLI runs (Ctrl-C stops), or "
             f"auto-stop after SECONDS (1..{MAX_FLASH_RECORD_S}, "
             f"default {DEFAULT_FLASH_RECORD_S})",
    )
    p.add_argument("--reports-dir", default=DEFAULT_REPORTS_DIR,
                   help=f"experiment reports root (default: {DEFAULT_REPORTS_DIR})")
    p.add_argument("--body-id", default=DEFAULT_BODY_ID,
                   help=f"body identifier for reports (default: {DEFAULT_BODY_ID})")
    p.add_argument("--flash-list", action="store_true",
                   help="list recordings saved in ESP32 flash and exit")
    p.add_argument("--flash-get", metavar="NAME",
                   help="download a flash recording, import it into reports and exit")
    p.add_argument("--flash-remove", metavar="NAME",
                   help="delete a flash recording from ESP32 and exit")
    p.add_argument("--raw-out", metavar="PATH",
                   help="also save the downloaded raw .bin to PATH (with --flash-get)")
    p.add_argument("--import", dest="import_file", metavar="PATH",
                   help="import an existing recording .bin into reports and exit")
    p.add_argument("--analyze-windows", metavar="CSV",
                   help="fit marked flight windows from CSV and build JSON/MD/HTML report")
    p.add_argument("--windows-config", metavar="JSON",
                   help="window/rest configuration for --analyze-windows")
    p.add_argument("--out-dir", metavar="DIR",
                   help="output directory for --analyze-windows/--replay")
    p.add_argument("--replay", metavar="CSV|BIN",
                   help="auto-detect flights in CSV or .bin recording and "
                        "build JSON/MD/HTML replay")
    p.add_argument("--passport", metavar="JSON",
                   help="optional body passport for --replay (acc calibration, geometry)")
    p.add_argument(
        "--inertia-window", type=float, metavar="SECONDS",
        help="sliding inertia-shape approximation window for --replay "
             f"(default: {DEFAULT_WINDOW_S:g} s)",
    )
    p.add_argument(
        "--inertia-method", choices=("sliding", "smooth"),
        help="inertia I(t) estimator for --replay (default: sliding)",
    )
    p.add_argument(
        "--smooth-knot-s", type=float, metavar="SECONDS",
        help="spline knot spacing for --inertia-method smooth in --replay "
             f"(default: {DEFAULT_KNOT_SPACING_S:g} s)",
    )
    p.add_argument(
        "--smooth-prior-weight", type=float, metavar="W",
        help="deviation prior weight around reference for "
             "--inertia-method smooth in --replay "
             f"(default: {DEFAULT_DEVIATION_WEIGHT:g})",
    )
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


def _print_import(result: ImportResult, *, raw_path: Path | None = None) -> None:
    info = result.info
    ids = " ".join(str(sid) for sid in protocol.active_sensor_ids(info))
    print(
        f"# imported: sensors=[{ids}] samples={result.samples} "
        f"duration={result.duration_s:.2f}s lost={result.stats.lost} "
        f"duplicates={result.stats.duplicates} crc={result.stats.crc_errors}"
    )
    print(f"# session: {result.session_dir}")
    print(f"# source: {result.session_dir / 'source.bin'}")
    if raw_path is not None:
        print(f"# raw binary: {raw_path}")


def _print_saved(result: SaveResult) -> None:
    parts = [
        f"file={result.file}",
        f"bytes={result.bytes}",
        f"duration={result.duration_ms / 1000:.1f}s",
    ]
    if result.dropped is not None:
        parts.append(f"dropped={result.dropped}")
    if result.enqueued is not None:
        parts.append(f"enqueued={result.enqueued}")
    print("# saved " + " ".join(parts), flush=True)
    print(
        f"# download: python -m tensor_toss --flash-get {result.file} "
        f"--raw-out {result.file}",
        flush=True,
    )


def _result_from_status(status: SaveStatus,
                        fallback_file: str) -> SaveResult | None:
    file = status.file or fallback_file
    if status.failed:
        print(f"# save failed: {file} ({status.bytes} B)", file=sys.stderr)
        return None
    return SaveResult(
        file=file,
        bytes=status.bytes,
        duration_ms=status.elapsed_ms,
        dropped=status.dropped,
    )


def _run_flash_record(args, set_cmd: str | None) -> int:
    try:
        with open_link(args) as link:
            link.stop()
            if set_cmd is not None:
                link.command(set_cmd)
            started = link.save_start(args.flash_record)
            print(
                f"# {link.description}: recording {started.file} "
                f"(max {started.seconds} s) to ESP32 flash; Ctrl-C stops",
                flush=True,
            )
            next_poll = time.monotonic() + FLASH_STATUS_POLL_S
            errors = 0
            last_second = -1
            try:
                while True:
                    now = time.monotonic()
                    if now < next_poll:
                        time.sleep(min(0.05, next_poll - now))
                        continue
                    next_poll = now + FLASH_STATUS_POLL_S
                    try:
                        status = link.save_status()
                    except (LinkError, OSError):
                        errors += 1
                        if errors >= FLASH_STATUS_MAX_ERRORS:
                            raise
                        continue
                    errors = 0
                    second = status.elapsed_ms // 1000
                    if status.saving and second != last_second:
                        last_second = second
                        dropped = (
                            f" dropped={status.dropped}"
                            if status.dropped else ""
                        )
                        print(
                            f"#   {second:3d} s  {status.bytes} B{dropped}",
                            flush=True,
                        )
                    if not status.saving:
                        result = _result_from_status(status, started.file)
                        if result is None:
                            return 1
                        _print_saved(result)
                        return 0
            except KeyboardInterrupt:
                print("\n# stopping flash recording...", flush=True)
                try:
                    status = link.save_status()
                except (LinkError, OSError):
                    status = None
                if status is not None and not status.saving:
                    result = _result_from_status(status, started.file)
                    if result is None:
                        return 1
                    _print_saved(result)
                    return 0
                result = link.save_stop()
                _print_saved(result)
                return 0
    except (LinkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n# cancelled", file=sys.stderr)
        return 1


def _run_flash_list(args) -> int:
    try:
        with open_link(args) as link:
            free, files = link.files()
    except (LinkError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"# free={free} bytes")
    if not files:
        print("# no recordings")
    for name, size in sorted(files.items()):
        print(f"{name}\t{size}")
    return 0


def _run_flash_remove(args) -> int:
    try:
        with open_link(args) as link:
            link.stop()
            link.remove(args.flash_remove)
    except (LinkError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"# removed {args.flash_remove}")
    return 0


def _run_flash_get(args) -> int:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="tensor_toss_", suffix=".bin", delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        with open_link(args) as link:
            link.stop()
            _, files = link.files()
            if args.flash_get not in files:
                raise LinkError(f"no such recording on device: {args.flash_get}")
            size = files[args.flash_get]
            print(f"# downloading {args.flash_get} ({size} bytes)", flush=True)
            last_mark = -1

            def progress(done: int, total: int) -> None:
                nonlocal last_mark
                mark = int(done * 4 / total) if total else 4
                if mark != last_mark:
                    last_mark = mark
                    print(f"#   {min(100, mark * 25)}%", flush=True)

            link.download(args.flash_get, tmp_path, progress=progress)
        raw_path = None
        if args.raw_out:
            raw_path = Path(args.raw_out)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp_path, raw_path)
        result = import_recording(
            tmp_path,
            reports_dir=args.reports_dir,
            body_id=args.body_id,
            source_kind="flash",
            source_name=args.flash_get,
        )
        _print_import(result, raw_path=raw_path)
        return 0
    except (LinkError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _run_import(args) -> int:
    try:
        result = import_recording(
            args.import_file,
            reports_dir=args.reports_dir,
            body_id=args.body_id,
            source_kind="file",
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    _print_import(result)
    return 0


def _run_analyze_windows(args) -> int:
    from .experiment.window_report import write_window_report

    try:
        report, paths = write_window_report(
            args.analyze_windows,
            args.windows_config,
            args.out_dir,
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    diag = report["fit"]["diagnostics"]
    print(
        f"# windows={len(report['windows'])} "
        f"included={len(report['fit']['included_labels'])} "
        f"shape_residual={100 * diag['shape_residual']:.2f}%"
    )
    for name, path in paths.items():
        print(f"# {name}: {path}")
    return 0


def _run_replay(args) -> int:
    from .experiment.replay_report import write_replay_report

    try:
        report, paths = write_replay_report(
            args.replay, args.out_dir, passport_path=args.passport,
            track_window_s=(
                DEFAULT_WINDOW_S if args.inertia_window is None
                else args.inertia_window
            ),
            inertia_method=(
                "sliding" if args.inertia_method is None
                else args.inertia_method
            ),
            smooth_knot_s=(
                DEFAULT_KNOT_SPACING_S if args.smooth_knot_s is None
                else args.smooth_knot_s
            ),
            smooth_prior_weight=(
                DEFAULT_DEVIATION_WEIGHT
                if args.smooth_prior_weight is None
                else args.smooth_prior_weight
            ),
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    diag = report["fit"]["diagnostics"]
    print(
        f"# replay windows={len(report['windows'])} "
        f"included={len(report['fit']['included_labels'])} "
        f"shape_residual={100 * diag['shape_residual']:.2f}%"
    )
    for name, path in paths.items():
        print(f"# {name}: {path}")
    return 0


def _validate_args(args) -> str | None:
    if args.refresh <= 0:
        return "--refresh must be positive"
    if not 0 < args.wifi_port < 65536:
        return "--wifi-port must be in 1..65535"
    if args.host and not args.wifi:
        return "--host requires --wifi"
    if args.flash_record is not None and not (
        1 <= args.flash_record <= MAX_FLASH_RECORD_S
    ):
        return f"--flash-record must be 1..{MAX_FLASH_RECORD_S}"
    if args.raw_out and not args.flash_get:
        return "--raw-out requires --flash-get"
    if args.passport and not args.replay:
        return "--passport requires --replay"
    if args.inertia_window is not None and not args.replay:
        return "--inertia-window requires --replay"
    if args.inertia_window is not None and (
        not math.isfinite(args.inertia_window) or args.inertia_window <= 0.0
    ):
        return "--inertia-window must be positive and finite"
    if args.inertia_method is not None and not args.replay:
        return "--inertia-method requires --replay"
    if args.smooth_knot_s is not None and not args.replay:
        return "--smooth-knot-s requires --replay"
    if args.smooth_knot_s is not None and (
        not math.isfinite(args.smooth_knot_s) or args.smooth_knot_s <= 0.0
    ):
        return "--smooth-knot-s must be positive and finite"
    if args.smooth_prior_weight is not None and not args.replay:
        return "--smooth-prior-weight requires --replay"
    if args.smooth_prior_weight is not None and (
        not math.isfinite(args.smooth_prior_weight)
        or args.smooth_prior_weight < 0.0
    ):
        return "--smooth-prior-weight must be finite and non-negative"
    if args.windows_config and not args.analyze_windows:
        return "--windows-config requires --analyze-windows"
    if args.out_dir and not (args.analyze_windows or args.replay):
        return "--out-dir requires --analyze-windows or --replay"
    if args.analyze_windows and not (args.windows_config and args.out_dir):
        return "--analyze-windows requires --windows-config and --out-dir"
    if args.replay and not args.out_dir:
        return "--replay requires --out-dir"
    modes = [
        name for enabled, name in (
            (args.gui, "--gui"),
            (args.csv, "--csv"),
            (args.flash_record is not None, "--flash-record"),
            (args.flash_list, "--flash-list"),
            (args.flash_get, "--flash-get"),
            (args.flash_remove is not None, "--flash-remove"),
            (args.import_file, "--import"),
            (args.analyze_windows, "--analyze-windows"),
            (args.replay, "--replay"),
        ) if enabled
    ]
    if len(modes) > 1:
        return "cannot combine " + ", ".join(modes)
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    problem = _validate_args(args)
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    if args.analyze_windows:
        return _run_analyze_windows(args)
    if args.replay:
        return _run_replay(args)
    if args.flash_list:
        return _run_flash_list(args)
    if args.flash_get:
        return _run_flash_get(args)
    if args.flash_remove is not None:
        return _run_flash_remove(args)
    if args.import_file:
        return _run_import(args)
    set_cmd = build_set_command(args)
    if args.flash_record is not None:
        return _run_flash_record(args, set_cmd)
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
