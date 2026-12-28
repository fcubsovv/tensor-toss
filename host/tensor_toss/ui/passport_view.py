"""Tkinter-окно паспорта тела и общий текстовый блок результатов паспорта.

Используется CLI `--view` для `vpv.body_passport.v1` и встроен в боковую
панель 3D-плеера (`ui/playback.py`) для отчётов с блоком `passport`.
"""
from __future__ import annotations

import json
import math
import tkinter as tk
from pathlib import Path

import numpy as np

_BG = "#0b1117"
_PANEL = "#10171e"
_PANEL2 = "#141e27"
_FG = "#dbe4ec"
_MUTED = "#8ea2b4"
_TEAL = "#2a9d8f"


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
    if not math.isfinite(x):
        return "—"
    return f"{x:.{digits}e}"


def _vec(values, digits: int = 4) -> str:
    try:
        return "(" + ", ".join(
            _fmt(x, digits) for x in np.asarray(values, float).ravel()
        ) + ")"
    except (TypeError, ValueError):
        return "—"


def _matrix_lines(matrix, digits: int = 5) -> list[str]:
    try:
        arr = np.asarray(matrix, float)
        if arr.shape != (3, 3):
            return []
    except (TypeError, ValueError):
        return []
    return [
        "  [" + ", ".join(f"{x:+.{digits}f}" for x in row) + "]"
        for row in arr
    ]


def _geometry_dict(value, digits: int = 4) -> str:
    if not isinstance(value, dict):
        return "—"
    parts = []
    for key in ("a", "b", "c"):
        if key in value:
            parts.append(f"{key}={_fmt(value[key], digits)}")
    return ", ".join(parts) if parts else "—"


def _norm(values) -> float:
    try:
        return float(np.linalg.norm(np.asarray(values, float)))
    except (TypeError, ValueError):
        return 0.0


def _shape_moments(data: dict):
    matrix = data.get("inertia_shape_trace1", data.get("inertia_trace1"))
    if matrix is None:
        return None, None
    try:
        arr = np.asarray(matrix, float)
        if arr.shape != (3, 3):
            return None, None
        moments = data.get("principal_moments_trace1")
        if moments is None:
            moments = np.linalg.eigvalsh(0.5 * (arr + arr.T))
        return arr, np.asarray(moments, float)
    except (TypeError, ValueError):
        return None, None


def passport_summary_lines(
    data: dict,
    *,
    heading: str = "Паспорт тела",
) -> str:
    """Краткий, но полный текстовый блок результатов паспорта."""
    if not isinstance(data, dict):
        return heading
    lines = [heading]
    title = " · ".join(
        str(x) for x in (
            f"тело {data['body_id']}" if data.get("body_id") else None,
            data.get("name"),
            data.get("date"),
        ) if x
    )
    if title:
        lines.append(title)
    if data.get("mass_kg") is not None:
        mass = f"масса {_fmt(data['mass_kg'], 4)} кг"
        if data.get("mass_err_kg") is not None:
            mass += f" ± {_fmt(data['mass_err_kg'], 4)} кг"
        lines.append(mass)

    shape, moments = _shape_moments(data)
    if shape is not None:
        lines += [
            "форма I / tr I =",
            *_matrix_lines(shape, 5),
            f"главные моменты (tr=1): {_vec(moments, 5)}",
        ]
        ratios = data.get("principal_moments_ratio")
        if ratios is None and moments is not None and moments.size == 3:
            ratios = moments / max(float(moments.max()), 1e-30)
        if ratios is not None:
            lines.append("отношения к max: " + _vec(ratios, 4))
        axes = data.get(
            "principal_axes_in_A", data.get("principal_axes_in_B"),
        )
        if axes is not None:
            lines.append("главные оси (столбцы):")
            lines += _matrix_lines(axes, 4)

    cm = data.get("cm_in_A_m", data.get("cm_m"))
    if cm is not None:
        line = f"ЦМ в A: {_vec(cm, 4)} м · |c| = {_fmt(_norm(cm), 4)} м"
        if data.get("cm_fit_uncertainty_m") is not None:
            line += f" · σ = {_vec(data['cm_fit_uncertainty_m'], 4)} м"
        lines.append(line)

    mounting = data.get("sensor_mounting")
    if isinstance(mounting, dict):
        positions = mounting.get("positions_m_in_A")
        if isinstance(positions, list) and len(positions) > 1:
            p1 = positions[1]
            lines.append(
                f"S1 в A: {_vec(p1, 4)} м · |p1| = {_fmt(_norm(p1), 4)} м"
            )
        rotations = mounting.get("rotations_A_to_sensor")
        if isinstance(rotations, list) and len(rotations) > 1:
            try:
                rotation = np.asarray(rotations[1], float)
                angle = math.degrees(math.acos(max(
                    -1.0, min(1.0, (float(np.trace(rotation)) - 1.0) / 2.0),
                )))
                lines.append(f"поворот A→S1: {_fmt(angle, 2)}°")
            except (TypeError, ValueError):
                pass

    abs_matrix = data.get("absolute_inertia_kg_m2")
    scale = data.get("absolute_scale_factor_kg_m2")
    if scale is None and abs_matrix is not None:
        try:
            scale = float(np.trace(np.asarray(abs_matrix, float)))
        except (TypeError, ValueError):
            scale = None
    if scale is not None or abs_matrix is not None:
        lines += ["", "Абсолютный масштаб и моменты (кг·м²):"]
        if scale is not None:
            line = f"λ = {_sci(scale)} кг·м²"
            if data.get("absolute_scale_rel_err") is not None:
                line += (
                    f" · погрешность "
                    f"{100.0 * float(data['absolute_scale_rel_err']):.2f}%"
                )
            lines.append(line)
        absolute_moments = data.get("absolute_principal_moments_kg_m2")
        if absolute_moments is None and abs_matrix is not None:
            try:
                absolute_moments = np.linalg.eigvalsh(
                    0.5 * (np.asarray(abs_matrix, float)
                           + np.asarray(abs_matrix, float).T)
                )
            except (TypeError, ValueError):
                absolute_moments = None
        if absolute_moments is not None:
            lines.append(
                "главные моменты: "
                + "(" + ", ".join(_sci(x) for x in absolute_moments) + ")"
            )
        if data.get("equivalent_box_m") is not None:
            lines.append(
                "эквивалентный бокс, м: "
                + _geometry_dict(data["equivalent_box_m"])
            )
        if data.get("equivalent_ellipsoid_semi_axes_m") is not None:
            lines.append(
                "эквивалентный эллипсоид, м: "
                + _geometry_dict(data["equivalent_ellipsoid_semi_axes_m"])
            )
        if isinstance(abs_matrix, (list, tuple)):
            lines.append("I_C (оси A):")
            lines += _matrix_lines(abs_matrix, 6)
        method = data.get("absolute_inertia_method")
        if method:
            lines.append(f"метод масштаба: {method}")

    measurements = data.get("scale_measurements")
    if isinstance(measurements, list) and measurements:
        lines += ["", "Маятники:"]
        for item in measurements:
            if not isinstance(item, dict):
                continue
            label = item.get("label") or item.get("name") or "—"
            line = f"{label}: I_C = {_sci(item.get('moment_kg_m2'))}"
            if item.get("sigma_kg_m2") is not None:
                line += f" ± {_sci(item['sigma_kg_m2'])}"
            lines.append(line)
            detail = []
            if item.get("distance_m") is not None:
                text = f"d = {_fmt(1000 * float(item['distance_m']), 2)} мм"
                if item.get("distance_fit_sigma_m") is not None:
                    text += (
                        f" ± {_fmt(1000 * float(item['distance_fit_sigma_m']), 2)}"
                    )
                detail.append(text)
            if item.get("omega_measured_rad_s") is not None:
                detail.append(
                    f"ω0 = {_fmt(item['omega_measured_rad_s'], 4)} рад/с"
                )
            if item.get("theta0_rad") is not None:
                detail.append(f"θ0 = {_fmt(item['theta0_rad'], 4)} рад")
            if detail:
                lines.append("  " + " · ".join(detail))
            axis = item.get("axis_in_A")
            if axis is not None:
                line_axis = "  ось n = " + _vec(axis, 4)
                if shape is not None:
                    try:
                        vector = np.asarray(axis, float)
                        projection = float(
                            vector @ shape @ vector
                        )
                        if projection > 0:
                            line_axis += (
                                f" · nᵀI n = {_fmt(projection, 4)} · "
                                f"λ_оси = "
                                f"{_sci(float(item['moment_kg_m2']) / projection)}"
                            )
                    except (TypeError, ValueError, KeyError):
                        pass
                lines.append(line_axis)

    validation = data.get("validation")
    if isinstance(validation, dict) and validation:
        lines += ["", "Валидация:"]
        if validation.get("omega_pred_rmse") is not None:
            text = (
                f"RMSE ω на горизонте "
                f"{_fmt(validation.get('prediction_horizon_s', 0), 2)} с: "
                f"{_fmt(validation['omega_pred_rmse'], 3)} рад/с"
            )
            if validation.get("const_omega_rmse_mean") is not None:
                text += (
                    f" (постоянная ω: "
                    f"{_fmt(validation['const_omega_rmse_mean'], 3)})"
                )
            lines.append(text)
    rigidity = data.get("rigidity")
    if isinstance(rigidity, dict) and rigidity:
        parts = []
        if rigidity.get("flag") is not None:
            parts.append(f"flag={rigidity['flag']}")
        if rigidity.get("gyro_inconsistency_rms") is not None:
            parts.append(
                f"gyro {_fmt(rigidity['gyro_inconsistency_rms'], 4)} рад/с"
            )
        if rigidity.get("acc_residual_rms") is not None:
            parts.append(
                f"acc {_fmt(rigidity['acc_residual_rms'], 4)} м/с²"
            )
        if rigidity.get("position_residual_rms_m_s2") is not None:
            parts.append(
                "position "
                f"{_fmt(rigidity['position_residual_rms_m_s2'], 4)} м/с²"
            )
        if parts:
            lines.append("Жёсткость: " + ", ".join(parts))

    dissipation = data.get("dissipation")
    if isinstance(dissipation, dict) and dissipation.get("euler_residual") is not None:
        lines.append(
            "Диссипация: euler_residual = "
            f"{_fmt(dissipation['euler_residual'], 5)}"
        )
    calibration = data.get("calibration")
    if isinstance(calibration, dict):
        acc_cal = calibration.get("accel_scale_bias") or {}
        limitation = acc_cal.get("limitation")
        if limitation:
            lines.append("Калибровка acc: " + str(limitation))
    return "\n".join(lines)


class PassportViewer(tk.Frame):
    """Окно с полным текстовым отчётом паспорта тела."""

    def __init__(self, master, report: dict):
        super().__init__(master, bg=_BG)
        self.report = report
        header = tk.Frame(self, bg=_BG, padx=14, pady=10)
        header.pack(side=tk.TOP, fill=tk.X)
        title = report.get("name") or f"Паспорт тела {report.get('body_id', '')}"
        tk.Label(
            header, text=title, bg=_BG, fg=_FG,
            font=("Helvetica", 14, "bold"), anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            header,
            text=(
                f"body_id={report.get('body_id', '—')} · "
                f"масса {_fmt(report.get('mass_kg'), 4)} кг · "
                f"дата {report.get('date', '—')}"
            ),
            bg=_BG, fg=_MUTED, font=("Helvetica", 9), anchor="w",
        ).pack(fill=tk.X)

        body = tk.Frame(self, bg=_PANEL, padx=12, pady=10)
        body.pack(fill=tk.BOTH, expand=True)
        text = tk.Text(
            body, wrap=tk.WORD, bg=_PANEL2, fg=_FG, relief=tk.FLAT,
            padx=12, pady=10, font=("TkFixedFont", 9),
            insertbackground=_FG,
        )
        scroll = tk.Scrollbar(
            body, command=text.yview, bg="#1a2834", troughcolor=_BG,
            activebackground=_TEAL, highlightthickness=0, bd=0,
        )
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        text.insert(tk.END, passport_summary_lines(
            report, heading="Результаты паспорта",
        ))
        text.configure(state=tk.DISABLED)


def load_passport_report(path: str | Path) -> dict:
    """Прочитать и проверить `vpv.body_passport.v1`."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("passport must be a JSON object")
    if report.get("schema") != "vpv.body_passport.v1":
        raise ValueError(
            f"unsupported passport schema: {report.get('schema')}",
        )
    return report


def run_passport_viewer(report: dict) -> None:
    """Открыть окно паспорта тела."""
    if not isinstance(report, dict) or report.get("schema") != "vpv.body_passport.v1":
        raise ValueError("unsupported passport report")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"cannot open passport viewer: {exc}") from exc
    root.title(f"Паспорт тела {report.get('body_id', '')} · VPV")
    root.geometry("980x780")
    root.configure(bg=_BG)
    PassportViewer(root, report).pack(fill=tk.BOTH, expand=True)
    root.bind("<Escape>", lambda _e: root.destroy())
    root.mainloop()
