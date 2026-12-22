"""Tkinter application: live 3D attitude + linear acceleration view."""

import queue
import sys
import threading
import time
import tkinter as tk

from . import bmi160, protocol
from .attitude import AttitudeEstimator
from .link import Link, LinkError
from .math3d import quat_to_euler_deg
from .viewer3d import Viewer3D

_NO_DATA_TIMEOUT_S = 2.0
_STOP_TIMEOUT_S = 1.5


def _stream_worker(port, baud, set_cmd, out_queue, stop_event):
    try:
        with Link(port, baud) as link:
            link.stop()
            if set_cmd is not None:
                link.command(set_cmd)
            stream = link.start_stream()
            out_queue.put(("info", stream.info))
            last_data = time.monotonic()
            try:
                while not stop_event.is_set():
                    try:
                        pkt = link.read_packet(timeout=0.2)
                    except LinkError as e:
                        if stop_event.is_set():
                            break
                        if "timeout waiting for data packet" in str(e):
                            if time.monotonic() - last_data > _NO_DATA_TIMEOUT_S:
                                raise LinkError("no data from device")
                            continue
                        raise
                    last_data = time.monotonic()
                    if pkt.type == protocol.PKT_DATA:
                        samples = stream.samples(pkt)
                        if samples:
                            out_queue.put((
                                "batch",
                                pkt.sensor,
                                [(t_us, s.acc, s.gyro) for t_us, s in samples
                                 if s.acc is not None and s.gyro is not None],
                            ))
                    elif pkt.type == protocol.PKT_STOP:
                        break
            finally:
                try:
                    link.stop(timeout=_STOP_TIMEOUT_S)
                except Exception:
                    pass
    except Exception as e:
        out_queue.put(("error", str(e)))
    finally:
        out_queue.put(("done", None))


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
        self.queue = queue.Queue()
        self.stop_event = threading.Event()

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
            target=_stream_worker,
            args=(args.port, args.baud, set_cmd, self.queue, self.stop_event),
            daemon=True,
        )
        self.worker.start()
        self.root.after(30, self._pump)

    def _select_sensor(self):
        self.sensor = self.sensor_var.get()

    def _calibrate(self):
        if self.sensor >= len(self.estimators):
            self.status_var.set("no data yet")
            return
        est = self.estimators[self.sensor]
        if est.calibrate():
            self.status_var.set(f"S{self.sensor}: calibrated (gravity down)")
        else:
            self.status_var.set(f"S{self.sensor}: no samples yet")

    def _format_info(self, est):
        lines = [
            f"Sensor S{self.sensor}",
            f"calibrated: {'yes' if est.calibrated else 'no'}",
            "",
            "acc body [m/s^2]",
            "  " + _vec(est.acc_body),
            "gyro body [rad/s]",
            "  " + _vec(est.gyro_body),
        ]
        if est.calibrated:
            roll, pitch, yaw = quat_to_euler_deg(est.q)
            q = est.q
            lines += [
                "",
                "linear acc world [m/s^2]",
                "  " + _vec(est.linear_acc_world),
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
                for i, rb in enumerate(self.radio_buttons):
                    rb.configure(
                        state=tk.NORMAL if i < info.sensor_count else tk.DISABLED
                    )
                self.status_var.set(f"connected: {bmi160.describe_config(info)}")
            elif kind == "batch":
                _, sid, samples = msg
                if 0 <= sid < len(self.estimators):
                    est = self.estimators[sid]
                    for t_us, acc, gyro in samples:
                        est.update(t_us, acc, gyro)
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
            est = self.estimators[self.sensor]
            self.viewer.render(est.q, est.linear_acc_world)
            self.info_var.set(self._format_info(est))
        else:
            self.viewer.render((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if not done:
            self.root.after(30, self._pump)

    def _on_close(self):
        self.stop_event.set()
        self.worker.join(timeout=2.0)
        self.root.destroy()


def run_gui(args, set_cmd):
    try:
        root = tk.Tk()
    except tk.TclError as e:
        print(f"error: cannot open GUI display: {e}", file=sys.stderr)
        return 1
    App(root, args, set_cmd)
    root.mainloop()
    return 0
