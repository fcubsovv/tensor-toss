"""2D-просмотр демо-реплея маятника: график ω(t) и результаты паспорта."""
from __future__ import annotations

import json
import math
import tkinter as tk
from pathlib import Path

import numpy as np

from .passport_view import passport_summary_lines

SCHEMA = "vpv.pendulum_demo.v1"
_BG = "#0b1117"
_PANEL = "#10171e"
_PANEL2 = "#141e27"
_FG = "#dbe4ec"
_MUTED = "#8ea2b4"
_DIM = "#607486"
_TEAL = "#2a9d8f"
_GRID = "#1c2a33"
_AXIS = "#30465a"
_MEASURED = "#ffb347"
_MODEL = "#66a9ff"
_ENVELOPE = "#3b5870"


def _fmt(value, digits: int = 4) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(x):
        return "—"
    return f"{x:.{digits}f}"


def _sci(value, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{x:.{digits}e}" if math.isfinite(x) else "—"


def _vec(values, digits: int = 4) -> str:
    try:
        return "(" + ", ".join(
            _fmt(x, digits) for x in np.asarray(values, float).ravel()
        ) + ")"
    except (TypeError, ValueError):
        return "—"


class PendulumData:
    """Разбор и валидация сохранённого JSON маятника."""

    def __init__(self, report: dict):
        if not isinstance(report, dict):
            raise ValueError("pendulum report must be a JSON object")
        if report.get("schema") != SCHEMA:
            raise ValueError(
                f"unsupported pendulum report schema: {report.get('schema')}",
            )
        plot = report.get("plot")
        if not isinstance(plot, dict):
            raise ValueError("pendulum report has no plot data")
        self.t = np.asarray(plot.get("t_s"), float)
        self.measured = np.asarray(plot.get("measured_rad_s"), float)
        self.model = np.asarray(plot.get("model_rad_s"), float)
        if (self.t.ndim != 1 or len(self.t) < 2
                or self.measured.shape != self.t.shape
                or self.model.shape != self.t.shape):
            raise ValueError("pendulum plot arrays have invalid shapes")
        if (not np.all(np.isfinite(self.t))
                or not np.all(np.isfinite(self.measured))
                or not np.all(np.isfinite(self.model))):
            raise ValueError("pendulum plot data must be finite")
        if np.any(np.diff(self.t) <= 0.0):
            raise ValueError("pendulum plot time must increase")
        self.envelope_hi = np.asarray(
            plot.get("envelope_hi_rad_s", []), float,
        )
        self.envelope_lo = np.asarray(
            plot.get("envelope_lo_rad_s", []), float,
        )
        if (self.envelope_hi.size
                and self.envelope_hi.shape != self.t.shape):
            raise ValueError("pendulum envelope shape mismatch")
        if (self.envelope_lo.size
                and self.envelope_lo.shape != self.t.shape):
            raise ValueError("pendulum envelope shape mismatch")
        passport = report.get("passport")
        if not isinstance(passport, dict):
            raise ValueError("pendulum report has no passport summary")


def _pendulum_lines(report: dict) -> str:
    source = report.get("source") or {}
    fit = report.get("fit") or {}
    arm = report.get("dynamic_arm") or {}
    moment = report.get("moment") or {}
    windows = report.get("windows_s") or {}
    osc = windows.get("osc") or windows.get("oscillation")
    rest = windows.get("rest")
    lines = [
        "Маятник",
        str(report.get("title") or report.get("label") or "—"),
        f"файл: {source.get('csv', '—')} · "
        f"{_fmt(source.get('duration_s'), 2)} с · "
        f"{_fmt(source.get('sample_rate_hz'), 1)} Гц",
    ]
    if isinstance(osc, (list, tuple)) and len(osc) == 2:
        line = f"окно колебаний: {_fmt(osc[0], 2)}–{_fmt(osc[1], 2)} с"
        if isinstance(rest, (list, tuple)) and len(rest) == 2:
            line += f" · покой: {_fmt(rest[0], 2)}–{_fmt(rest[1], 2)} с"
        lines.append(line)
    if fit.get("axis_in_A") is not None:
        lines.append("ось n в A: " + _vec(fit["axis_in_A"], 4))
    if fit.get("omega0_rad_s") is not None:
        lines.append(
            f"ω0 = {_fmt(fit['omega0_rad_s'], 5)} рад/с · "
            f"T = {_fmt(fit.get('period_s'), 4)} с"
        )
    if fit.get("gamma_1_s") is not None:
        gamma = float(fit["gamma_1_s"])
        line = f"γ = {_fmt(gamma, 5)} 1/с"
        if gamma > 0:
            line += f" · τ = 1/γ = {_fmt(1.0 / gamma, 2)} с"
        lines.append(line)
    if fit.get("theta0_rad") is not None:
        line = f"θ0 = {_fmt(fit['theta0_rad'], 4)} рад"
        theta_deg = math.degrees(float(fit["theta0_rad"]))
        line += f" ({_fmt(theta_deg, 1)}°)"
        if fit.get("omega_small_amplitude_rad_s") is not None:
            line += (
                f" · ω_lin = "
                f"{_fmt(fit['omega_small_amplitude_rad_s'], 5)} рад/с"
            )
        lines.append(line)
    if fit.get("rms_rad_s") is not None:
        lines.append(f"RMS varpro: {_fmt(fit['rms_rad_s'], 4)} рад/с")
    if fit.get("plot_rms_rad_s") is not None:
        lines.append(
            f"RMS графика (фильтр {_fmt(fit.get('plot_filter_cutoff_hz'), 1)} Гц): "
            f"{_fmt(fit['plot_rms_rad_s'], 4)} рад/с"
        )
    if arm:
        lines.append("")
        if arm.get("d_perp_m") is not None:
            line = f"плечо d = {_fmt(1000 * float(arm['d_perp_m']), 2)} мм"
            if arm.get("sigma_m") is not None:
                line += f" ± {_fmt(1000 * float(arm['sigma_m']), 2)} мм"
            lines.append(line)
        if arm.get("d_s0_m") is not None or arm.get("d_s1_m") is not None:
            lines.append(
                "d по датчикам: "
                f"S0 {_fmt(1000 * (arm.get('d_s0_m') or 0), 2)} мм · "
                f"S1 {_fmt(1000 * (arm.get('d_s1_m') or 0), 2)} мм"
            )
        if arm.get("rms_dynamic_m_s2") is not None:
            lines.append(
                "RMS динамической невязки: "
                f"{_fmt(arm['rms_dynamic_m_s2'], 4)} м/с²"
            )
    if moment:
        lines.append("")
        lines.append(
            f"I_C = {_sci(moment.get('I_C_kg_m2'))} ± "
            f"{_sci(moment.get('sigma_kg_m2'))} кг·м²"
        )
        if moment.get("projection_axis_shape") is not None:
            lines.append(
                "nᵀ I_shape n = "
                f"{_fmt(moment['projection_axis_shape'], 4)}"
            )
        if moment.get("lambda_kg_m2") is not None:
            lines.append(
                f"λ_оси = {_sci(moment['lambda_kg_m2'])} кг·м²"
            )
        if moment.get("I_C_without_nonlinear_kg_m2") is not None:
            lines.append(
                "без нелинейной поправки: I_C = "
                f"{_sci(moment['I_C_without_nonlinear_kg_m2'])} · "
                f"λ = {_sci(moment.get('lambda_without_nonlinear_kg_m2'))}"
            )
    if report.get("mass_kg") is not None:
        lines.append(
            f"масса m = {_fmt(report['mass_kg'], 4)} кг · "
            f"g = {_fmt(report.get('gravity_m_s2'), 5)} м/с²"
        )
    note = report.get("note")
    if note:
        lines += ["", str(note)]
    return "\n".join(lines)


def pendulum_summary_lines(report: dict) -> str:
    """Текст результатов маятника и встроенного паспорта."""
    passport = report.get("passport")
    return (
        _pendulum_lines(report)
        + "\n\n"
        + passport_summary_lines(
            passport if isinstance(passport, dict) else {},
        )
    )


class PendulumViewer(tk.Frame):
    """Tkinter-окно: слева график ω(t), справа результаты и паспорт."""

    def __init__(self, master, report: dict):
        super().__init__(master, bg=_BG)
        self.report = report
        self.data = PendulumData(report)
        source = report.get("source") or {}
        osc = (report.get("windows_s") or {}).get("osc") or [0.0, 0.0]
        top = tk.Frame(self, bg=_BG, padx=12, pady=8)
        top.pack(side=tk.TOP, fill=tk.X)
        tk.Label(
            top, text=report.get("title") or report.get("label") or "Маятник",
            bg=_BG, fg=_FG, font=("Helvetica", 13, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            top,
            text=(
                f"   {source.get('csv', '')} · "
                f"окно {_fmt(osc[0], 2)}–{_fmt(osc[1], 2)} с · "
                "измерение и модель"
            ),
            bg=_BG, fg=_MUTED, font=("Helvetica", 9),
        ).pack(side=tk.LEFT)

        main = tk.Frame(self, bg=_PANEL)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left = tk.Frame(main, bg=_BG)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(
            left, bg=_BG, highlightthickness=0, bd=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _e: self._draw_plot())

        right = tk.Frame(main, bg=_PANEL, width=460, padx=10, pady=8)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        tk.Label(
            right, text="Результаты маятника и паспорт", bg=_PANEL,
            fg=_MUTED, font=("Helvetica", 9, "bold"), anchor="w",
        ).pack(fill=tk.X)
        text_body = tk.Frame(right, bg=_PANEL)
        text_body.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.text = tk.Text(
            text_body, wrap=tk.WORD, bg=_PANEL2, fg=_FG, relief=tk.FLAT,
            padx=8, pady=6, font=("TkFixedFont", 8),
        )
        scroll = tk.Scrollbar(
            text_body, command=self.text.yview, bg="#1a2834",
            troughcolor=_BG, activebackground=_TEAL,
            highlightthickness=0, bd=0,
        )
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.text.insert(tk.END, pendulum_summary_lines(report))
        self.text.configure(state=tk.DISABLED)
        self.after(30, self._draw_plot)

    def _draw_plot(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 200)
        margin_l, margin_r, margin_t, margin_b = 68, 22, 40, 52
        plot_w = max(width - margin_l - margin_r, 10)
        plot_h = max(height - margin_t - margin_b, 10)
        t = self.data.t
        t_min, t_max = float(t[0]), float(t[-1])
        if t_max <= t_min:
            t_max = t_min + 1.0
        arrays = [self.data.measured, self.data.model]
        if self.data.envelope_hi.size:
            arrays.extend([self.data.envelope_hi, self.data.envelope_lo])
        finite = np.concatenate([np.ravel(x) for x in arrays])
        lo, hi = float(np.min(finite)), float(np.max(finite))
        pad = max(0.08 * (hi - lo), 0.05)
        lo -= pad
        hi += pad

        def xpix(value: float) -> float:
            return margin_l + (float(value) - t_min) / (t_max - t_min) * plot_w

        def ypix(value: float) -> float:
            return margin_t + (hi - float(value)) / (hi - lo) * plot_h

        # Сетка и подписи осей.
        for i in range(6):
            frac = i / 5.0
            tv = t_min + frac * (t_max - t_min)
            x = margin_l + frac * plot_w
            canvas.create_line(x, margin_t, x, margin_t + plot_h, fill=_GRID)
            canvas.create_text(
                x, margin_t + plot_h + 14, text=f"{tv:.2f}",
                fill=_DIM, font=("Helvetica", 8),
            )
            yv = lo + frac * (hi - lo)
            y = margin_t + (1.0 - frac) * plot_h
            canvas.create_line(margin_l, y, margin_l + plot_w, y, fill=_GRID)
            canvas.create_text(
                margin_l - 8, y, text=f"{yv:.2f}", fill=_DIM,
                font=("Helvetica", 8), anchor="e",
            )
        canvas.create_rectangle(
            margin_l, margin_t, margin_l + plot_w, margin_t + plot_h,
            outline=_AXIS,
        )
        if lo < 0.0 < hi:
            canvas.create_line(
                margin_l, ypix(0.0), margin_l + plot_w, ypix(0.0),
                fill="#3b5368", dash=(4, 4),
            )
        canvas.create_text(
            margin_l + plot_w * 0.5, margin_t + plot_h + 34,
            text="t − t₀ окна колебаний, с", fill=_MUTED,
            font=("Helvetica", 9),
        )
        canvas.create_text(
            16, margin_t + plot_h * 0.5, text="ω по оси n, рад/с",
            fill=_MUTED, font=("Helvetica", 9), angle=90,
        )
        canvas.create_text(
            margin_l, 18, text="Осциллограмма маятника: измерение и модель",
            fill=_FG, font=("Helvetica", 11, "bold"), anchor="w",
        )

        def draw_series(ts, values, color, line_width, dash=None):
            coords = []
            for tt, vv in zip(ts, values):
                coords.extend((xpix(tt), ypix(vv)))
            if len(coords) >= 4:
                canvas.create_line(
                    *coords, fill=color, width=line_width, dash=dash,
                )

        if self.data.envelope_hi.size:
            draw_series(t, self.data.envelope_hi, _ENVELOPE, 1, dash=(3, 4))
            draw_series(t, self.data.envelope_lo, _ENVELOPE, 1, dash=(3, 4))
        draw_series(t, self.data.measured, _MEASURED, 1.6)
        draw_series(t, self.data.model, _MODEL, 2.0, dash=(6, 3))

        # Легенда.
        legend_x = margin_l + plot_w - 178
        legend_y = margin_t + 12
        for idx, (label, color, dash) in enumerate((
            ("измерение (ФНЧ)", _MEASURED, None),
            ("модель (ω0, γ)", _MODEL, (6, 3)),
            ("огибающая", _ENVELOPE, (3, 4)),
        )):
            y = legend_y + idx * 16
            canvas.create_line(
                legend_x, y, legend_x + 26, y,
                fill=color, width=2, dash=dash,
            )
            canvas.create_text(
                legend_x + 32, y, text=label, fill=_MUTED,
                font=("Helvetica", 8), anchor="w",
            )


def load_pendulum_report(path: str | Path) -> dict:
    """Прочитать и проверить JSON маятника."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    PendulumData(report)
    return report


def run_pendulum_viewer(report: dict) -> None:
    """Открыть 2D-окно маятника."""
    PendulumData(report)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"cannot open pendulum viewer: {exc}") from exc
    root.title(f"{report.get('title', 'Маятник')} · VPV")
    root.geometry("1260x760")
    root.configure(bg=_BG)
    PendulumViewer(root, report).pack(fill=tk.BOTH, expand=True)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.mainloop()
