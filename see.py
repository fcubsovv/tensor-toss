"""Thin CLI for 3D replay visualization of a .bin/.csv throw recording.

No physics lives here: the host replay pipeline builds the report/payload and
``modeling.visualization.throw_replay`` renders it.  Run from the repository
root (Python puts the script directory on ``sys.path``, so ``PYTHONPATH`` is
not required for ``from host.tensor_toss...``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from body.identification.tracking_smooth import DEFAULT_DEVIATION_WEIGHT

_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = _REPO_ROOT / "measurements" / "A" / "throw_001.bin"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="3D replay visualization for a .bin or .csv throw recording.",
    )
    parser.add_argument(
        "source", nargs="?", default=None,
        help=f"recording to replay (.bin or .csv; default {DEFAULT_SOURCE.name})",
    )
    parser.add_argument(
        "--passport", default=None, metavar="JSON",
        help="optional body passport JSON (sensor geometry, box scale, acc cal)",
    )
    parser.add_argument(
        "--window", type=int, default=None, metavar="N",
        help="window index to show (default: first included window)",
    )
    parser.add_argument(
        "--list-windows", action="store_true",
        help="list detected replay windows and exit",
    )
    parser.add_argument(
        "--out", default=None, metavar="FILE.gif|mp4",
        help="save the animation (.gif via pillow, .mp4 via ffmpeg)",
    )
    parser.add_argument(
        "--still", default=None, metavar="FILE.png",
        help="save a single frame image instead of an animation",
    )
    parser.add_argument(
        "--frame", type=int, default=0, metavar="K",
        help="frame index for --still (default 0)",
    )
    parser.add_argument(
        "--fps", type=int, default=30, metavar="N",
        help="animation frames per second (default 30)",
    )
    parser.add_argument(
        "--stride", type=int, default=1, metavar="N",
        help="use every Nth replay frame (default 1)",
    )
    parser.add_argument(
        "--track-window-s", type=float, default=None, metavar="S",
        help="sliding inertia window in seconds (host default if omitted)",
    )
    parser.add_argument(
        "--prior-weight", type=float, default=None, metavar="W",
        help="inertia prior regularization weight (host default if omitted)",
    )
    parser.add_argument(
        "--inertia-method", choices=("sliding", "smooth"), default="sliding",
        help="inertia I(t) estimator: sliding (default) or smooth joint spline",
    )
    parser.add_argument(
        "--smooth-knot-s", type=float, default=0.10, metavar="S",
        help="spline knot spacing in seconds for --inertia-method smooth "
             "(default 0.10)",
    )
    parser.add_argument(
        "--smooth-prior-weight", type=float,
        default=DEFAULT_DEVIATION_WEIGHT, metavar="W",
        help="deviation prior weight around reference for "
             f"--inertia-method smooth (default {DEFAULT_DEVIATION_WEIGHT:g})",
    )
    parser.add_argument(
        "--show", action="store_true",
        help="open an interactive window (default when no --out/--still)",
    )
    return parser


def _list_windows(payload: dict) -> int:
    from modeling.visualization.throw_replay import (
        default_window_index,
        list_replay_windows,
    )

    entries = list_replay_windows(payload)
    if not entries:
        print("no replay windows found", file=sys.stderr)
        return 2
    default_index = default_window_index(payload)
    for entry in entries:
        marker = "*" if entry["index"] == default_index else " "
        v0 = entry.get("release_velocity_m_s")
        v0_text = (
            f"{sum(float(x) ** 2 for x in v0) ** 0.5:.3f} m/s"
            if isinstance(v0, (list, tuple)) and len(v0) == 3 else "n/a"
        )
        span = entry.get("anchor_span_s")
        anchor = str(entry.get("anchor_kind") or "unknown")
        if isinstance(span, (list, tuple)) and len(span) == 2:
            anchor += f" {float(span[0]):.2f}–{float(span[1]):.2f}s"
        start = entry.get("start_s")
        end = entry.get("end_s")
        t_text = (
            f"{float(start):.2f}–{float(end):.2f}s"
            if start is not None and end is not None else "n/a"
        )
        print(
            f"[{entry['index']}{marker}] {entry['label']}: t={t_text}, "
            f"frames={entry['n_frames']}, included={'yes' if entry['included'] else 'no'}, "
            f"quality={entry.get('quality') or 'n/a'}, anchor={anchor}, |v0|={v0_text}",
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.still is not None and args.out is not None:
            raise ValueError("--still cannot be combined with --out")
        if args.still is not None and args.show:
            raise ValueError("--still cannot be combined with --show")
        from host.tensor_toss.experiment.replay_report import build_replay_report
        from modeling.visualization.throw_replay import (
            render_throw_replay,
            save_throw_still,
        )

        source = DEFAULT_SOURCE if args.source is None else Path(args.source)
        if not source.is_file():
            raise FileNotFoundError(f"source recording not found: {source}")

        kwargs = {
            "inertia_method": args.inertia_method,
            "smooth_knot_s": args.smooth_knot_s,
            "smooth_prior_weight": args.smooth_prior_weight,
        }
        if args.track_window_s is not None:
            kwargs["track_window_s"] = args.track_window_s
        if args.prior_weight is not None:
            kwargs["prior_weight"] = args.prior_weight
        report, payload = build_replay_report(
            source,
            passport_path=args.passport,
            **kwargs,
        )
        payload.setdefault("report", report)

        if args.list_windows:
            return _list_windows(payload)

        if args.still is not None:
            out = save_throw_still(
                payload,
                args.frame,
                args.still,
                window_index=args.window,
            )
            print(f"wrote still: {out}")
            return 0

        save_show = args.show or args.out is None
        render_throw_replay(
            payload,
            window_index=args.window,
            output_path=args.out,
            fps=args.fps,
            stride=args.stride,
            show=save_show,
        )
        if args.out is not None:
            print(f"wrote animation: {Path(args.out)}")
        return 0
    except (FileNotFoundError, ValueError, ImportError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
