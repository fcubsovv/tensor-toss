"""Tkinter application: live 3D attitude + linear acceleration view."""

import queue
import sys
import threading
import tkinter as tk

from ..device import bmi160, protocol
from ..model.attitude import AttitudeEstimator
from ..model.math3d import Quat, Vec3
from .frame_average import FrameAverage
from .stream import stream_worker
from .viewer3d import Viewer3D


def _vec(v):
    return f"{v[0]:+8.3f} {v[1]:+8.3f} {v[2]:+8.3f}"


class App:
    def __init__(self, root, args, set_cmd):
        self.root = root
        self.root.title("tensor-toss 3D")
        self.root.geometry("1100x700")
        self.root.configure(bg="#161f27")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.sensor = 0
        self.estimators = []
        self.acc_accum = []
        self.display_acc = []
        self.queue = queue.Queue()
        self.stop_event = threading.Event()
        self.connected_status = "connecting..."

        top = tk.Frame(root, bg="#161f27", padx=8, pady=6)
        top.pack(side=tk.TOP, fill=tk.X)
        tk.Label(top, text="Sensor:", bg="#161f27", fg="#d8e0e8").pack(side=tk.LEFT)
        self.sensor_var = tk.IntVar(value=0)
        self.radio_buttons = []
        for i in range(protocol.MAX_SENSORS):
            rb = tk.Radiobutton(
                top, text=f"S{i}", variable=self.sensor_var, value=i,
                command=self._select_sensor, state=tk.DISABLED,
                bg="#161f27", fg="#d8e0e8", selectcolor="#2a3a48",
                activebackground="#161f27", activeforeground="#ffffff",
            )
            rb.pack(side=tk.LEFT, padx=(4, 0))
            self.radio_buttons.append(rb)
        tk.Button(
            top, text="Calibrate (gravity down)", command=self._calibrate,
            bg="#2a3a48", fg="#ffffff", activebackground="#3a5062",
            activeforeground="#ffffff", relief=tk.FLAT, padx=10,
        ).pack(side=tk.LEFT, padx=(16, 8))
        tk.Button(
            top, text="Calibrate body (flat)", command=self._calibrate_body,
            bg="#2a3a48", fg="#ffffff", activebackground="#3a5062",
            activeforeground="#ffffff", relief=tk.FLAT, padx=10,
        ).pack(side=tk.LEFT, padx=(0, 8))
        self.status_var = tk.StringVar(value="connecting...")
        tk.Label(top, textvariable=self.status_var, bg="#161f27", fg="#9fb3c8",
                 anchor=tk.W).pack(side=tk.LEFT, fill=tk.X, expand=True)

        body = tk.Frame(root, bg="#10161c")
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.viewer = Viewer3D(body)
        self.viewer.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.info_var = tk.StringVar(value="connecting...")
        tk.Label(
            body, textvariable=self.info_var, justify=tk.LEFT, anchor=tk.NW,
            font=("TkFixedFont", 10), bg="#10161c", fg="#d8e0e8",
            padx=12, pady=12, width=36,
        ).pack(side=tk.RIGHT, fill=tk.Y)

        self.worker = threading.Thread(
            target=stream_worker,
            args=(args, set_cmd, self.queue, self.stop_event),
            daemon=True,
        )
        self.worker.start()
        self.root.after(30, self._pump)

    def _select_sensor(self):
        self.sensor = self.sensor_var.get()

    def _calibrate_selected(self, body_flat):
        if self.sensor >= len(self.estimators):
            self.status_var.set("no data yet")
            return
        est = self.estimators[self.sensor]
        ok = est.calibrate_body_flat() if body_flat else est.calibrate()
        if ok:
            self.acc_accum[self.sensor].reset()
            self.display_acc[self.sensor] = Vec3(0.0, 0.0, 0.0)
            if body_flat:
                self.status_var.set(
                    f"S{self.sensor}: calibrated (body flat on table)"
                )
            else:
                self.status_var.set(f"S{self.sensor}: calibrated (gravity down)")
        else:
            if est.has_samples:
                self.status_var.set(f"S{self.sensor}: hold still to calibrate")
            else:
                self.status_var.set(f"S{self.sensor}: no samples yet")

    def _calibrate(self):
        self._calibrate_selected(False)

    def _calibrate_body(self):
        self._calibrate_selected(True)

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

    def _pump(self):
        error = None
        done = False
        while True:
            try:
                msg = self.queue.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "info":
                info = msg[1]
                self.estimators = [
                    AttitudeEstimator(info.odr_hz) for _ in range(info.sensor_count)
                ]
                self.acc_accum = [FrameAverage() for _ in range(info.sensor_count)]
                self.display_acc = [
                    Vec3(0.0, 0.0, 0.0) for _ in range(info.sensor_count)
                ]
                for i, rb in enumerate(self.radio_buttons):
                    rb.configure(
                        state=tk.NORMAL if i < info.sensor_count else tk.DISABLED
                    )
                self.connected_status = f"connected: {bmi160.describe_config(info)}"
                self.status_var.set(self.connected_status)
            elif kind == "status":
                if msg[1] is None:
                    self.status_var.set(self.connected_status)
                else:
                    self.status_var.set(msg[1])
            elif kind == "batch":
                _, sid, samples = msg
                if 0 <= sid < len(self.estimators):
                    est = self.estimators[sid]
                    accum = self.acc_accum[sid]
                    for t_us, acc, gyro in samples:
                        est.update(t_us, acc, gyro)
                        accum.add(t_us, est.linear_acc_world)
            elif kind == "error":
                error = msg[1]
            elif kind == "done":
                done = True

        if error is not None:
            self.status_var.set(f"error: {error}")
            print(f"error: {error}", file=sys.stderr)
            return
        if done:
            self.status_var.set("stream ended")

        if self.sensor < len(self.estimators):
            for i, accum in enumerate(self.acc_accum):
                avg = accum.take()
                if avg is not None:
                    self.display_acc[i] = avg
            est = self.estimators[self.sensor]
            acc = self.display_acc[self.sensor]
            self.viewer.render(est.q_body, acc)
            self.info_var.set(self._format_info(est, acc))
        else:
            self.viewer.render(Quat.identity(), Vec3(0.0, 0.0, 0.0))
        if not done:
            self.root.after(30, self._pump)

    def _on_close(self):
        self.stop_event.set()
        self.root.destroy()

    def shutdown(self):
        self.worker.join(timeout=0.5)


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
