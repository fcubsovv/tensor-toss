"""Tkinter application: live 3D attitude + automatic experiment capture."""

import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

from ..config import DEFAULT_BODY_ID, DEFAULT_REPORTS_DIR
from ..device import bmi160, protocol
from ..experiment import Experiment, ExperimentConfig
from ..experiment.importer import import_recording
from ..model.attitude import AttitudeEstimator
from ..model.math3d import Quat, Vec3
from .frame_average import FrameAverage
from .stream import stream_worker
from .viewer3d import Viewer3D

_BG = "#161f27"
_PANEL = "#10161c"
_FG = "#d8e0e8"
_MUTED = "#9fb3c8"
_BUTTON = dict(
    bg="#2a3a48", fg="#ffffff", activebackground="#3a5062",
    activeforeground="#ffffff", relief=tk.FLAT, padx=10,
)
_ENTRY = dict(
    bg="#0b1014", fg=_FG, insertbackground=_FG, relief=tk.FLAT, width=9,
)
_UI_FRAME_INTERVAL_S = 1.0 / 60.0
_WINDOW_GEOMETRY = "1180x720"


def _vec(v):
    return " ".join(f"{x:+8.3f}" for x in v)


class App:
    def __init__(self, root, args, set_cmd):
        self.root = root
        self.root.title("tensor-toss 3D")
        self.root.geometry(_WINDOW_GEOMETRY)
        self.root.configure(bg=_BG)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.args = args

        self.sensor = 0
        self.sensor_ids: tuple[int, ...] = ()
        self.estimators: dict[int, AttitudeEstimator] = {}
        self.acc_accum: dict[int, FrameAverage] = {}
        self.display_acc: dict[int, Vec3] = {}
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.connected_status = "connecting..."
        self.experiment: Experiment | None = None

        top = tk.Frame(root, bg=_BG, padx=8, pady=6)
        top.pack(side=tk.TOP, fill=tk.X)
        tk.Label(top, text="Sensor:", bg=_BG, fg=_FG).pack(side=tk.LEFT)
        self.sensor_var = tk.IntVar(value=0)
        self.radio_buttons = []
        for i in range(protocol.MAX_SENSORS):
            rb = tk.Radiobutton(
                top, text=f"S{i}", variable=self.sensor_var, value=i,
                command=self._select_sensor, state=tk.DISABLED,
                bg=_BG, fg=_FG, selectcolor="#2a3a48",
                activebackground=_BG, activeforeground="#ffffff",
            )
            rb.pack(side=tk.LEFT, padx=(4, 0))
            self.radio_buttons.append(rb)
        tk.Button(
            top, text="Calibrate (gravity down)", command=self._calibrate,
            **_BUTTON,
        ).pack(side=tk.LEFT, padx=(16, 8))
        tk.Button(
            top, text="Calibrate body (flat)", command=self._calibrate_body,
            **_BUTTON,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.status_var = tk.StringVar(value="connecting...")
        tk.Label(top, textvariable=self.status_var, bg=_BG, fg=_MUTED,
                 anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        exp = tk.Frame(root, bg=_BG, padx=8, pady=4)
        exp.pack(side=tk.TOP, fill=tk.X)
        tk.Label(exp, text="Mass, kg:", bg=_BG, fg=_FG).pack(side=tk.LEFT)
        self.mass_var = tk.StringVar()
        tk.Entry(exp, textvariable=self.mass_var, **_ENTRY).pack(
            side=tk.LEFT, padx=(4, 12)
        )
        tk.Label(exp, text="Pendulum arm d, m:", bg=_BG, fg=_FG).pack(side=tk.LEFT)
        self.distance_var = tk.StringVar()
        tk.Entry(exp, textvariable=self.distance_var, **_ENTRY).pack(
            side=tk.LEFT, padx=(4, 12)
        )
        for text, command in (
            ("Calibrate static", self._calibrate_static),
            ("Throw", self._start_throw),
            ("Pendulum", self._start_pendulum),
            ("Reset campaign", self._reset_campaign),
            ("Import .bin", self._import_recording),
        ):
            tk.Button(exp, text=text, command=command, **_BUTTON).pack(
                side=tk.LEFT, padx=(0, 6)
            )
        self.exp_status_var = tk.StringVar(value="experiment: waiting for stream")
        tk.Label(exp, textvariable=self.exp_status_var, bg=_BG, fg=_MUTED,
                 anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        body = tk.Frame(root, bg=_PANEL)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.viewer = Viewer3D(body)
        self.viewer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.info_var = tk.StringVar(value="connecting...")
        tk.Label(
            body, textvariable=self.info_var, justify=tk.LEFT, anchor=tk.NW,
            font=("TkFixedFont", 10), bg=_PANEL, fg=_FG,
            padx=12, pady=12, width=36,
        ).pack(side=tk.RIGHT, fill=tk.Y)

        self.worker = threading.Thread(
            target=stream_worker,
            args=(args, set_cmd, self.queue, self.stop_event),
            daemon=True,
        )
        self.worker.start()
        self.root.after(0, self._pump)

    def _select_sensor(self):
        self.sensor = self.sensor_var.get()

    def _calibrate_selected(self, body_flat):
        est = self.estimators.get(self.sensor)
        if est is None:
            self.status_var.set("no data yet")
            return
        if not (est.calibrate_body_flat() if body_flat else est.calibrate()):
            reason = "hold still to calibrate" if est.has_samples else "no samples yet"
            self.status_var.set(f"S{self.sensor}: {reason}")
            return
        accum = self.acc_accum.get(self.sensor)
        if accum is not None:
            accum.reset()
        self.display_acc[self.sensor] = Vec3(0.0, 0.0, 0.0)
        mode = "body flat on table" if body_flat else "gravity down"
        self.status_var.set(f"S{self.sensor}: calibrated ({mode})")

    def _calibrate(self):
        self._calibrate_selected(False)

    def _calibrate_body(self):
        self._calibrate_selected(True)

    def _refresh_exp_status(self):
        if self.experiment is not None:
            self.exp_status_var.set(self.experiment.status)
            self._sync_sensor_choices()

    def _sync_sensor_choices(self):
        active = set(self.experiment.sensor_ids) if self.experiment else set()
        for i, rb in enumerate(self.radio_buttons):
            rb.configure(state=tk.NORMAL if i in active else tk.DISABLED)
        if not active:
            self.sensor_ids = ()
            return
        self.sensor_ids = tuple(sid for sid in self.sensor_ids if sid in active)
        if self.sensor not in active:
            self.sensor = min(active)
            self.sensor_var.set(self.sensor)

    def _calibrate_static(self):
        if self.experiment is None:
            self.exp_status_var.set("experiment: no stream yet")
            return
        self.experiment.start_calibration()
        self._refresh_exp_status()

    def _start_throw(self):
        if self.experiment is None:
            self.exp_status_var.set("experiment: no stream yet")
            return
        self.experiment.start_throw()
        self._refresh_exp_status()

    def _start_pendulum(self):
        if self.experiment is None:
            self.exp_status_var.set("experiment: no stream yet")
            return
        try:
            mass = float(self.mass_var.get().replace(",", "."))
            distance = float(self.distance_var.get().replace(",", "."))
            self.experiment.start_pendulum(mass, distance)
        except ValueError as exc:
            self.exp_status_var.set(f"pendulum: {exc}")
            return
        self._refresh_exp_status()

    def _reset_campaign(self):
        if self.experiment is None:
            self.exp_status_var.set("experiment: no stream yet")
            return
        self.experiment.reset_campaign()
        self._refresh_exp_status()

    def _import_recording(self):
        """Import a downloaded .bin into reports using the same pipeline."""
        path = filedialog.askopenfilename(
            title="Import tensor-toss recording",
            filetypes=[("tensor-toss recording", "*.bin"), ("All files", "*")],
        )
        if not path:
            return
        try:
            result = import_recording(
                path,
                reports_dir=getattr(self.args, "reports_dir", DEFAULT_REPORTS_DIR),
                body_id=getattr(self.args, "body_id", DEFAULT_BODY_ID),
                source_kind="file",
            )
        except (OSError, ValueError) as exc:
            self.status_var.set(f"import failed: {exc}")
            return
        self.status_var.set(
            f"imported {Path(path).name}: {result.samples} samples, "
            f"{result.duration_s:.2f}s -> {result.session_dir}"
        )

    def _close_experiment(self):
        if self.experiment is not None:
            self.experiment.close()
            self.experiment = None

    def _format_info(self, est, linear_acc):
        q = est.q_body
        cal = est.calibration
        lines = [
            f"Sensor S{self.sensor}",
            f"calibrated: {'yes' if cal.calibrated else 'no'}",
            f"frame: {'body (flat)' if cal.body_calibrated else 'sensor'}",
            f"rest: {'yes' if est.is_resting else 'no'}",
            "",
            "acc body [m/s^2]",
            "  " + _vec(est.acc_body),
            "gyro body [rad/s]",
            "  " + _vec(est.gyro_body),
        ]
        if cal.calibrated:
            roll, pitch, yaw = q.to_euler_deg()
            lines += [
                "",
                "linear acc world (frame avg)",
                "  " + _vec(linear_acc) + " m/s^2",
                "",
                "roll pitch yaw [deg]",
                f"  {roll:+8.2f} {pitch:+8.2f} {yaw:+8.2f}",
                "",
                "quaternion w x y z",
                f"  {q[0]:+.4f} {q[1]:+.4f} {q[2]:+.4f} {q[3]:+.4f}",
            ]
        else:
            lines += ["", "press Calibrate", "(board at rest)"]
        lines += ["", "drag mouse to orbit view"]
        return "\n".join(lines)

    def _init_stream(self, info):
        self.sensor_ids = protocol.active_sensor_ids(info)
        self.estimators = {
            sid: AttitudeEstimator(info.odr_hz) for sid in self.sensor_ids
        }
        self.acc_accum = {sid: FrameAverage() for sid in self.sensor_ids}
        self.display_acc = {
            sid: Vec3(0.0, 0.0, 0.0) for sid in self.sensor_ids
        }
        active = set(self.sensor_ids)
        for i, rb in enumerate(self.radio_buttons):
            rb.configure(state=tk.NORMAL if i in active else tk.DISABLED)
        if self.sensor_ids:
            self.sensor = self.sensor_ids[0]
            self.sensor_var.set(self.sensor)
        self.connected_status = f"connected: {bmi160.describe_config(info)}"
        self.status_var.set(self.connected_status)
        cfg = ExperimentConfig(
            reports_dir=getattr(self.args, "reports_dir", DEFAULT_REPORTS_DIR),
            body_id=getattr(self.args, "body_id", DEFAULT_BODY_ID),
        )
        try:
            self.experiment = Experiment(info, cfg)
        except Exception as exc:
            self.experiment = None
            self.exp_status_var.set(f"experiment init failed: {exc}")
            print(f"error: experiment init failed: {exc}", file=sys.stderr)
        else:
            self._refresh_exp_status()

    def _pump(self):
        frame_start = time.monotonic()
        error = None
        done = False
        while True:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "info":
                self._init_stream(msg[1])
            elif kind == "status":
                if msg[1] is None:
                    self.status_var.set(self.connected_status)
                else:
                    self.status_var.set(msg[1])
            elif kind == "batch":
                _, sid, samples = msg
                if self.experiment is not None:
                    self.experiment.feed(sid, samples)
                est = self.estimators.get(sid)
                accum = self.acc_accum.get(sid)
                if est is not None:
                    for t_us, acc, gyro in samples:
                        if acc is None or gyro is None:
                            continue
                        est.update(t_us, acc, gyro)
                        if accum is not None:
                            accum.add(t_us, est.linear_acc_world)
            elif kind == "error":
                error = msg[1]
            elif kind == "done":
                done = True

        self._refresh_exp_status()
        if error is not None:
            self.status_var.set(f"error: {error}")
            print(f"error: {error}", file=sys.stderr)
            self._close_experiment()
            return
        if done:
            self.status_var.set("stream ended")
            self._close_experiment()

        active = (
            set(self.experiment.sensor_ids)
            if self.experiment is not None else set(self.sensor_ids)
        )
        if self.sensor in self.estimators and self.sensor in active:
            for sid, accum in self.acc_accum.items():
                avg = accum.take()
                if avg is not None:
                    self.display_acc[sid] = avg
            est = self.estimators[self.sensor]
            acc = self.display_acc.get(self.sensor, Vec3(0.0, 0.0, 0.0))
            self.viewer.render(est.q_body, acc)
            self.info_var.set(self._format_info(est, acc))
        else:
            self.viewer.render(Quat.identity(), Vec3(0.0, 0.0, 0.0))
        if not done:
            elapsed = time.monotonic() - frame_start
            delay_ms = max(
                0, int(round((_UI_FRAME_INTERVAL_S - elapsed) * 1000.0)),
            )
            self.root.after(delay_ms, self._pump)

    def _on_close(self):
        self.stop_event.set()
        self._close_experiment()
        self.root.destroy()

    def shutdown(self):
        self.worker.join(timeout=2.5)
        self._close_experiment()


def run_gui(args, set_cmd):
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"error: cannot open GUI display: {e}", file=sys.stderr)
        return 1
    app = App(root, args, set_cmd)
    root.mainloop()
    app.shutdown()
    return 0
