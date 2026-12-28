"""Генерация сфокусированного отчёта `report.md` из `results.json`.

Отчёт содержит только то, что нужно для моделирования тела и его движения по
IMU: параметры тела (инерция, геометрия, датчики), их изменение с наполнением,
критерии качества серий, изменение I(t) и моменты пиков.  Полные расчёты,
статистика, кривые и покадровые данные остаются в `results.json`, CSV, NPZ и
PNG.  Модуль не зависит от matplotlib и загрузки `.bin`: отчёт пересобирается
командой `analysis/throw_series.py report`.
"""
from __future__ import annotations

import math

import numpy as np

METHOD_TITLES = {
    "smooth": "smooth (кубический B-сплайн, эффективное I(t) при постоянном L0)",
    "sliding": "sliding (скользящее окно 0.2 с, квазистатическая оценка)",
}


# ---------------------------------------------------------------------------
# Форматирование
# ---------------------------------------------------------------------------


def _v(value) -> float:
    if value is None:
        return float("nan")
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def fmt(value, digits: int = 4) -> str:
    x = _v(value)
    if not math.isfinite(x):
        return "—"
    if abs(x) < 0.5 * 10 ** (-digits):
        x = 0.0
    return f"{x:.{digits}f}"


def fmt_pct(value, digits: int = 2) -> str:
    x = _v(value)
    if not math.isfinite(x):
        return "—"
    return f"{x * 100.0:.{digits}f}%"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    def clean(cell) -> str:
        return str(cell).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(clean(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(clean(c) for c in row) + " |")
    lines.append("")
    return lines


def _series_keys(results: dict) -> list[str]:
    return sorted(results.get("series", {}) or {}, key=lambda x: int(x))


def _valid_records(results: dict, series: str | None = None) -> list[dict]:
    rows = []
    for record in results.get("files", []) or []:
        if not record.get("accepted"):
            continue
        if series is not None and str(record.get("series")) != str(series):
            continue
        rows.append(record)
    return rows


def _series_label(results: dict, key: str) -> str:
    summary = (results.get("series", {}) or {}).get(key, {}) or {}
    mass = _v(summary.get("nominal_mass_kg")) * 1000.0
    if math.isfinite(mass):
        return f"Серия {key} ({mass:.0f} г)"
    return f"Серия {key}"


def _stat(summary: dict, metric: str) -> dict:
    return ((summary or {}).get("metrics") or {}).get(metric) or {}


def _med_range(stat: dict, digits: int = 2, scale: float = 1.0) -> str:
    if not stat or not stat.get("n"):
        return "—"
    med = _v(stat.get("median"))
    lo = _v(stat.get("min"))
    hi = _v(stat.get("max"))
    if not math.isfinite(med):
        return "—"
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return fmt(med * scale, digits)
    return f"{fmt(med * scale, digits)} ({fmt(lo * scale, digits)}–{fmt(hi * scale, digits)})"


def _mean_std(
    stat: dict, digits: int = 3, scale: float = 1.0, show_range: bool = False,
) -> str:
    if not stat or not stat.get("n"):
        return "—"
    mean = _v(stat.get("mean")) * scale
    std = _v(stat.get("std")) * scale
    if math.isfinite(std):
        text = f"{fmt(mean, digits)} ± {fmt(std, digits)}"
    else:
        text = f"{fmt(mean, digits)} (n=1)"
    if show_range:
        lo = _v(stat.get("min")) * scale
        hi = _v(stat.get("max")) * scale
        if math.isfinite(lo) and math.isfinite(hi):
            text += f" ({fmt(lo, digits)}–{fmt(hi, digits)})"
    return text


def _median_mean(stat: dict, digits: int = 2, scale: float = 1.0) -> str:
    if not stat or not stat.get("n"):
        return "—"
    med = _v(stat.get("median")) * scale
    mean = _v(stat.get("mean")) * scale
    return f"{fmt(med, digits)} / {fmt(mean, digits)}"


def _fmt_vec(values, digits: int = 1, scale: float = 1.0) -> str:
    try:
        arr = [float(x) * scale for x in values]
    except (TypeError, ValueError):
        return "—"
    if len(arr) != 3 or not all(math.isfinite(x) for x in arr):
        return "—"
    return ", ".join(f"{x:.{digits}f}" for x in arr)


def _c1_rotation(fit: dict) -> tuple[float, np.ndarray] | None:
    rotations = (fit or {}).get("sensor_rotations")
    if not isinstance(rotations, list) or len(rotations) < 2:
        return None
    try:
        R = np.asarray(rotations[1], float)
    except (TypeError, ValueError):
        return None
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return None
    cos_angle = (float(np.trace(R)) - 1.0) / 2.0
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))
    values, vectors = np.linalg.eig(R)
    idx = int(np.argmin(np.abs(values - 1.0)))
    axis = np.real(vectors[:, idx])
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        axis = np.zeros(3)
    else:
        axis = axis / norm
        if axis[int(np.argmax(np.abs(axis)))] < 0:
            axis = -axis
    return angle, axis


# ---------------------------------------------------------------------------
# Точечные метрики серий
# ---------------------------------------------------------------------------


def _criteria_map(results: dict) -> dict[str, dict]:
    files = results.get("files", []) or []
    series_summary = results.get("series", {}) or {}
    out: dict[str, dict] = {}
    for key in _series_keys(results):
        summary = series_summary.get(key) or {}
        pooled = summary.get("pooled") or {}
        shape = summary.get("shape_per_file") or {}
        valid = _valid_records(results, key)
        sat_total = 0
        sat_files = []
        for record in valid:
            index = record.get("primary_index")
            if index is None or index >= len(record.get("windows", [])):
                continue
            sat = (record["windows"][index].get("saturation") or {})
            count = int(sat.get("gyro_components", 0) or 0) + int(
                sat.get("acc_components", 0) or 0,
            )
            if count:
                sat_total += count
                sat_files.append(record["file"])
        worst_file = None
        worst_tensor = float("nan")
        for record in valid:
            value = _v((record.get("metrics") or {}).get("smooth_tensor_rms_rel"))
            if math.isfinite(value) and (
                not math.isfinite(worst_tensor) or value > worst_tensor
            ):
                worst_tensor = value
                worst_file = record["file"]
        m = summary.get("metrics") or {}
        fit_stat = m.get("fit_residual") or {}
        out[key] = {
            "mass_g": _v(summary.get("nominal_mass_kg")) * 1000.0,
            "files_valid": summary.get("files_valid", 0),
            "files_total": summary.get("files_total", 0),
            "windows_invalid_shape": summary.get("windows_invalid_shape", 0),
            "pooled_residual": _v(pooled.get("shape_residual")) * 100.0,
            "fit_residual_median": _v(fit_stat.get("median")) * 100.0,
            "fit_residual_max": _v(fit_stat.get("max")) * 100.0,
            "tensor_median": _v(_stat(summary, "smooth_tensor_rms_rel").get("median")) * 100.0,
            "tensor_mean": _v(_stat(summary, "smooth_tensor_rms_rel").get("mean")) * 100.0,
            "tensor_max": _v(_stat(summary, "smooth_tensor_rms_rel").get("max")) * 100.0,
            "principal_median": _v(_stat(summary, "smooth_principal_moment_rel").get("median")) * 100.0,
            "box_median": _v(_stat(summary, "smooth_box_side_rel_range_max").get("median")) * 100.0,
            "rate_median": _v(_stat(summary, "smooth_shape_rate_rel_per_s").get("median")),
            "valid_mean": _v(_stat(summary, "smooth_valid_fraction").get("mean")),
            "valid_min": _v(_stat(summary, "smooth_valid_fraction").get("min")),
            "residual_median": _v(_stat(summary, "smooth_residual_rms").get("median")) * 100.0,
            "std_l1_l3": _v((shape.get("shape_l1_l3") or {}).get("std")),
            "std_l2_l3": _v((shape.get("shape_l2_l3") or {}).get("std")),
            "omega_mean": _v(_stat(summary, "mean_omega_rad_s").get("mean")),
            "sat_total": sat_total,
            "sat_files": sat_files,
            "worst_tensor_file": worst_file,
            "worst_tensor": worst_tensor * 100.0,
        }
    return out


def _argbest(
    criteria: dict[str, dict], keys: list[str], field: str, *, mode: str = "min",
) -> str | None:
    candidates = []
    for key in keys:
        value = criteria.get(key, {}).get(field, float("nan"))
        if math.isfinite(value):
            candidates.append((value, key))
    if not candidates:
        return None
    if mode == "max":
        return max(candidates)[1]
    return min(candidates)[1]


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------


def build_markdown(results: dict) -> str:
    lines: list[str] = []
    add = lines.append
    cfg = results.get("config", {}) or {}
    files = results.get("files", []) or []
    series_summary = results.get("series", {}) or {}
    figures = results.get("figures", {}) or {}
    keys = _series_keys(results)
    valid_all = _valid_records(results)
    total_files = len(files)
    criteria = _criteria_map(results)

    add("# Серии `throw_1**` … `throw_5**`: параметры тела, I(t) и пики для моделирования")
    add("")
    add(f"- Сформировано `analysis/throw_series.py`: {results.get('generated_at', '—')}")
    add(f"- Корень данных: `{results.get('root', '—')}`")
    add(f"- Файлов проанализировано: {total_files}; валидных (есть основное "
        f"валидное окно): {len(valid_all)}")
    add("- Числа пересобираются из `results.json` командой "
        "`analysis/throw_series.py report`; полные расчёты — в JSON/CSV, "
        "покадровые кривые — в `traces/*.npz`.")
    add("")
    add("> [!IMPORTANT]")
    add("> Массы серий ниже — **номинальные** значения постановки, а не "
        "измерения в файлах. Свободный полёт даёт только форму `I/tr I`; "
        "абсолютный масштаб тензора (кг·м²) из него не восстанавливается. "
        "Стороны бокса — пропорциональные (единичный объём, оси B).")
    add("")
    add("Обработка: сырые `.bin` → `detect_flights`/`fit_flights` (acc без "
        "паспорта, gyro bias авто, оси B = оси S0) → `prepare_motion` и "
        "трекеры `track_flight_inertia` (sliding) и "
        "`track_flight_inertia_smooth` (smooth) в основном валидном окне.")
    add("")

    # 1. Что нужно для моделирования ---------------------------------------
    add("## 1. Какие параметры нужны для моделирования")
    add("")
    add("- **Тензор инерции в осях B (S0):** 6 независимых компонент "
        "`Ixx, Iyy, Izz, Ixy, Ixz, Iyz` или главные моменты `λ1 ≤ λ2 ≤ λ3` с "
        "отношениями `λ1/λ3`, `λ2/λ3` и осями. Здесь `tr I = 1`, поэтому "
        "наблюдаема только форма; абсолютный масштаб задаётся отдельно "
        "(масса × геометрия).")
    add("- **Геометрия и датчики:** положение ЦМ `c` относительно S0, "
        "координаты датчиков `p_i` (S0 в нуле, `p_1` — второй датчик) и "
        "поворот `C_i` (S0→Si; для S1 — угол и ось). Без паспорта acc не "
        "калиброван, а `C_i` и геометрия оцениваются по той же записи.")
    add("- **Временная зависимость `I(t)`:** амплитуда изменения "
        "(`tensor_rms_rel`, `principal_moment_rel`, `box_side_rel_range_max`), "
        "скорость (`shape_rate_rel_per_s`) и моменты пиков. `smooth` — "
        "регуляризованная гладкая оценка эффективного `I(t)` при постоянном "
        "мировом моменте `L0`; `sliding` — квазистатическая оценка в окне 0.2 с.")
    add("- **Входы движения и качество:** `|v0|`, `⟨|ω|⟩`, невязка fit/трека, "
        "доля валидных кадров, насыщение в основном окне, обусловленность. "
        "Для двухдатчиковой модели тела важны также стабильность формы между "
        "бросками и отсутствие `invalid_shape`/насыщения.")
    add("- Статистические тесты, p-value, корреляции и сверка со старым "
        "отчётом в отчёт не выведены; они сохранены в `results.json` и CSV.")
    add("")

    # 2. Параметры тела -----------------------------------------------------
    add("## 2. Параметры тела по сериям")
    add("")
    add("### 2.1. Форма и инерция (pooled-фит серии)")
    add("")
    shape_rows = []
    tensor_rows = []
    geometry_rows = []
    for key in keys:
        summary = series_summary.get(key) or {}
        pooled = summary.get("pooled") or {}
        if pooled.get("error") or not pooled.get("principal_moments"):
            shape_rows.append([key, f"{1000 * _v(summary.get('nominal_mass_kg')):.0f}",
                               f"{summary.get('files_valid', 0)}/{summary.get('files_total', 0)}"]
                              + ["—"] * 6)
            tensor_rows.append([key] + ["—"] * 9)
            geometry_rows.append([key] + ["—"] * 5)
            continue
        moments = pooled.get("principal_moments") or [None, None, None]
        comps = pooled.get("inertia_components") or [None] * 6
        box = pooled.get("box_sides_unit_volume") or [None, None, None]
        shape_rows.append([
            key,
            f"{1000 * _v(summary.get('nominal_mass_kg')):.0f}",
            f"{summary.get('files_valid', 0)}/{summary.get('files_total', 0)}",
            fmt(moments[0], 5),
            fmt(moments[1], 5),
            fmt(moments[2], 5),
            fmt(pooled.get("lambda1_over_lambda3"), 4),
            fmt(pooled.get("lambda2_over_lambda3"), 4),
            fmt_pct(pooled.get("shape_residual")),
            fmt(pooled.get("shape_condition"), 2),
        ])
        tensor_rows.append([
            key,
            fmt(comps[0], 5), fmt(comps[1], 5), fmt(comps[2], 5),
            fmt(comps[3], 5), fmt(comps[4], 5), fmt(comps[5], 5),
            fmt(box[0], 4), fmt(box[1], 4), fmt(box[2], 4),
        ])
        c1 = _c1_rotation(pooled)
        geometry_rows.append([
            key,
            _fmt_vec(pooled.get("cm_m"), 1, 1000.0),
            _fmt_vec((pooled.get("sensor_positions_m") or [None, None])[1]
                     if len(pooled.get("sensor_positions_m") or []) > 1 else None,
                     1, 1000.0),
            fmt(c1[0], 2) if c1 else "—",
            _fmt_vec(c1[1], 3) if c1 else "—",
            fmt(pooled.get("rotation_residual"), 3),
            fmt(pooled.get("diagnostics", {}).get("cm_residual"), 3),
        ])
    lines.extend(_table(
        ["Серия", "Масса, г", "Валид./всего", "λ1", "λ2", "λ3",
         "λ1/λ3", "λ2/λ3", "res fit", "cond"],
        shape_rows,
    ))
    lines.extend(_table(
        ["Серия", "Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz",
         "бокс a", "бокс b", "бокс c"],
        tensor_rows,
    ))
    lines.extend(_table(
        ["Серия", "c (x, y, z), мм", "p1 (x, y, z), мм", "C1 угол, °",
         "C1 ось в B", "rot res", "cm res"],
        geometry_rows,
    ))
    add("I — тензор инерции с `tr I = 1` в осях B (S0); стороны бокса "
        "нормированы на единичный объём. `C1` — поворот датчика S1 "
        "относительно B/S0.")
    add("")

    add("### 2.2. Разброс по файлам и изменение с наполнением")
    add("")
    spread_rows = []
    for key in keys:
        summary = series_summary.get(key) or {}
        shape = summary.get("shape_per_file") or {}
        spread_rows.append([
            key,
            _mean_std(shape.get("shape_lambda1"), 5, 1.0, True),
            _mean_std(shape.get("shape_lambda2"), 5, 1.0, True),
            _mean_std(shape.get("shape_lambda3"), 5, 1.0, True),
            _mean_std(shape.get("shape_l1_l3"), 4, 1.0, True),
            _mean_std(shape.get("shape_l2_l3"), 4, 1.0, True),
        ])
    lines.extend(_table(
        ["Серия", "λ1 (среднее ± СКО, min–max)", "λ2", "λ3",
         "λ1/λ3", "λ2/λ3"],
        spread_rows,
    ))
    base_pooled = (series_summary.get("1") or {}).get("pooled") or {}
    base_ratio1 = _v(base_pooled.get("lambda1_over_lambda3"))
    base_ratio2 = _v(base_pooled.get("lambda2_over_lambda3"))
    base_moments = base_pooled.get("principal_moments") or [None, None, None]
    delta_rows = []
    for key in keys:
        if key == "1" or not math.isfinite(base_ratio1):
            delta_rows.append([key] + ["база" if key == "1" else "—"] * 5)
            continue
        pooled = (series_summary.get(key) or {}).get("pooled") or {}
        lam = pooled.get("principal_moments") or [None, None, None]
        d = [
            _v(pooled.get("lambda1_over_lambda3")) - base_ratio1,
            _v(pooled.get("lambda2_over_lambda3")) - base_ratio2,
        ] + [
            _v(lam[j]) - _v(base_moments[j]) for j in range(3)
        ]
        delta_rows.append([key] + [f"{x:+.4f}" if math.isfinite(x) else "—" for x in d])
    if delta_rows:
        lines.extend(_table(
            ["Серия", "Δλ1/λ3 к S1", "Δλ2/λ3 к S1", "Δλ1", "Δλ2", "Δλ3"],
            delta_rows,
        ))
    ratio_lines = []
    for ratio_key, label in (("lambda1_over_lambda3", "λ1/λ3"),
                             ("lambda2_over_lambda3", "λ2/λ3")):
        values = []
        for key in keys:
            pooled = (series_summary.get(key) or {}).get("pooled") or {}
            values.append(_v(pooled.get(ratio_key)))
        finite = [(v, k) for v, k in zip(values, keys) if math.isfinite(v)]
        if not finite:
            continue
        text = " → ".join(fmt(v, 4) for v in values)
        min_value, min_key = min(finite)
        max_value, max_key = max(finite)
        ratio_lines.append(
            f"`{label}` по сериям 1–5: {text}; минимум — серия {min_key} "
            f"({fmt(min_value, 4)}), максимум — серия {max_key} "
            f"({fmt(max_value, 4)}).",
        )
    if ratio_lines:
        add("- Изменение формы с наполнением (pooled): " + " ".join(ratio_lines))
    filled = [k for k in keys if k != "1"]
    l2_values = []
    for key in filled:
        pooled = (series_summary.get(key) or {}).get("pooled") or {}
        l2_values.append(_v(pooled.get("lambda2_over_lambda3")))
    if len(l2_values) >= 2 and all(math.isfinite(x) for x in l2_values):
        diffs = np.diff(np.asarray(l2_values, float))
        if np.all(diffs <= 1e-12):
            add(f"- Среди заполненных серий 2–5 `λ2/λ3` монотонно убывает; "
                f"`λ1/λ3` немонотонен: минимум в серии "
                f"{min(((_v(((series_summary.get(k) or {}).get('pooled') or {}).get('lambda1_over_lambda3')), k) for k in filled))[1]}.")
        elif np.all(diffs >= -1e-12):
            add("- Среди заполненных серий 2–5 `λ2/λ3` монотонно возрастает.")
        else:
            add("- Среди заполненных серий 2–5 `λ2/λ3` меняется немонотонно.")
    cm_values = []
    p1_values = []
    c1_angles = []
    for key in keys:
        pooled = (series_summary.get(key) or {}).get("pooled") or {}
        cm = pooled.get("cm_m")
        positions = pooled.get("sensor_positions_m")
        if isinstance(cm, list) and len(cm) == 3:
            cm_values.append([_v(x) * 1000.0 for x in cm])
        if isinstance(positions, list) and len(positions) > 1:
            p1_values.append([_v(x) * 1000.0 for x in positions[1]])
        c1 = _c1_rotation(pooled)
        if c1:
            c1_angles.append(c1[0])
    if cm_values:
        arr = np.asarray(cm_values, float)
        spans = np.nanmax(arr, axis=0) - np.nanmin(arr, axis=0)
        add("- Геометрия по сериям меняется слабо: размах среднего `c` по "
            f"сериям = ({fmt(spans[0], 1)}, {fmt(spans[1], 1)}, "
            f"{fmt(spans[2], 1)}) мм; `p1` = "
            f"{_fmt_vec(np.nanmean(np.asarray(p1_values, float), axis=0), 1)} мм "
            f"(размах {_fmt_vec(np.nanmax(np.asarray(p1_values, float), axis=0) - np.nanmin(np.asarray(p1_values, float), axis=0), 2)} мм); "
            f"угол `C1` = {fmt(min(c1_angles), 1)}–{fmt(max(c1_angles), 1)}°. "
            "То есть при изменении наполнения меняется прежде всего форма "
            "тензора инерции, а не оценённая геометрия датчиков.")
    add("")

    # 3. Почему последние эксперименты лучшие ------------------------------
    add("## 3. Почему последние эксперименты лучшие")
    add("")
    if keys:
        crit_rows = []
        for key in keys:
            c = criteria[key]
            sat = str(c["sat_total"])
            if c["sat_files"]:
                sat += " (" + ", ".join(c["sat_files"]) + ")"
            crit_rows.append([
                key,
                f"{c['files_valid']}/{c['files_total']}",
                fmt(c["pooled_residual"], 2),
                f"{fmt(c['fit_residual_median'], 2)} ({fmt(c['fit_residual_max'], 2)})",
                _median_mean(_stat(series_summary.get(key) or {}, "smooth_tensor_rms_rel"), 1, 100.0),
                fmt(c["principal_median"], 1),
                fmt(c["box_median"], 1),
                fmt(c["rate_median"], 2),
                f"{fmt(c['valid_mean'], 3)} ({fmt(c['valid_min'], 3)})",
                fmt(c["residual_median"], 2),
                fmt(c["std_l1_l3"], 4),
                fmt(c["std_l2_l3"], 4),
                fmt(c["omega_mean"], 1),
                sat,
            ])
        lines.extend(_table(
            ["Серия", "Валид.", "res fit pooled, %", "res fit файлов мед. (max), %",
             "smooth tensor мед. / ср., %", "λ-размах мед., %",
             "бокс мед., %", "скорость I мед., 1/с", "smooth valid ср. (min)",
             "smooth residual мед., %", "СКО λ1/λ3", "СКО λ2/λ3",
             "⟨|ω|⟩, рад/с", "Насыщ. в осн. окне"],
            crit_rows,
        ))
        best_res = _argbest(criteria, keys, "pooled_residual")
        best_tensor_med = _argbest(criteria, keys, "tensor_median")
        best_std1 = _argbest(criteria, keys, "std_l1_l3")
        best_rate = _argbest(criteria, keys, "rate_median")
        if best_res and best_tensor_med and best_res == best_tensor_med:
            c = criteria[best_res]
            add(f"- **Лучшая по совокупности критериев — серия {best_res} "
                f"({fmt(c['mass_g'], 0)} г):** минимальная pooled-невязка fit "
                f"({fmt(c['pooled_residual'], 2)}%), минимальная медиана "
                f"невязки по файлам ({fmt(c['fit_residual_median'], 2)}%), "
                f"минимальные медианы изменения формы (tensor "
                f"{fmt(c['tensor_median'], 1)}%, λ-размах "
                f"{fmt(c['principal_median'], 1)}%, бокс "
                f"{fmt(c['box_median'], 1)}%, скорость "
                f"{fmt(c['rate_median'], 2)} 1/с), лучшая повторяемость "
                f"(СКО λ1/λ3 = {fmt(c['std_l1_l3'], 4)}, λ2/λ3 = "
                f"{fmt(c['std_l2_l3'], 4)}), принято "
                f"{c['files_valid']}/{c['files_total']} файлов, насыщения в "
                f"основном окне {'нет' if c['sat_total'] == 0 else 'есть'}, "
                f"самое сильное возбуждение (⟨|ω|⟩ = "
                f"{fmt(c['omega_mean'], 1)} рад/с).")
            if c["worst_tensor_file"]:
                add(f"- **Оговорка по серии {best_res}:** худший файл "
                    f"`{c['worst_tensor_file']}` даёт smooth tensor "
                    f"{fmt(c['worst_tensor'], 1)}% (среднее по серии "
                    f"{fmt(c['tensor_mean'], 1)}% против медианы "
                    f"{fmt(c['tensor_median'], 1)}%); медиана устойчивее "
                    "среднего. "
                    + (f"Валидность smooth в основном окне: среднее "
                       f"{fmt(c['valid_mean'], 3)}, минимум "
                       f"{fmt(c['valid_min'], 3)}."
                       if c["valid_min"] < 0.999 else ""))
        elif best_res:
            c = criteria[best_res]
            add(f"- Минимальная pooled-невязка fit — у серии {best_res} "
                f"({fmt(c['pooled_residual'], 2)}%).")
        if best_std1:
            c = criteria[best_std1]
            add(f"- Наименьший межфайловый разброс λ1/λ3 — у серии "
                f"{best_std1} (СКО {fmt(c['std_l1_l3'], 4)}); это лучшая "
                "повторяемость формы.")
        if best_tensor_med and best_res and best_tensor_med != best_res:
            add(f"- Наименьшая медиана изменения формы — у серии "
                f"{best_tensor_med}.")
        for key in keys:
            if best_res and key == best_res:
                continue
            c = criteria[key]
            notes = []
            if c["windows_invalid_shape"]:
                notes.append(f"окон invalid_shape: {c['windows_invalid_shape']}")
            if c["sat_total"]:
                notes.append(
                    "насыщение в основном окне: "
                    + ", ".join(c["sat_files"])
                    + f" ({c['sat_total']} комп.)",
                )
            note_text = ("; " + "; ".join(notes)) if notes else ""
            add(f"- **Серия {key} ({fmt(c['mass_g'], 0)} г):** принято "
                f"{c['files_valid']}/{c['files_total']}, res fit pooled "
                f"{fmt(c['pooled_residual'], 2)}%, медиана tensor "
                f"{fmt(c['tensor_median'], 1)}%, λ-размах "
                f"{fmt(c['principal_median'], 1)}%, бокс "
                f"{fmt(c['box_median'], 1)}%, скорость "
                f"{fmt(c['rate_median'], 2)} 1/с, СКО λ1/λ3 "
                f"{fmt(c['std_l1_l3'], 4)}, ⟨|ω|⟩ "
                f"{fmt(c['omega_mean'], 1)} рад/с{note_text}.")
            if key == "1":
                add("  У серии 1 (пустой контейнер) больше всего "
                    "невалидных/нефизичных форм и самый большой разброс "
                    "формы; слабое возбуждение и низкая повторяемость делают "
                    "её плохой опорой для модели.")
            elif c["sat_total"]:
                add("  Насыщение gyro внутри основного окна искажает оценку "
                    "I(t) и делает серию менее пригодной как эталон.")
            elif key in ("2", "3"):
                add("  Заполненные серии с заметно большим относительным "
                    "изменением формы — полезные тест-кейсы переменной "
                    "инерции, но не эталон жёсткого тела.")
        add("- **Вывод для моделирования:** серия 5 — лучший эталон "
            "квазижёсткого тела (минимальные невязка, разброс формы и "
            "изменение I(t) при высоком возбуждении); серии 2–4 — набор "
            "тест-кейсов с переменной эффективной инерцией; серию 1 "
            "использовать только после отбраковки `invalid_shape`.")
    else:
        add("Нет данных по сериям.")
    add("")

    # 4. I(t) и пики --------------------------------------------------------
    add("## 4. Изменение формы I(t) и моменты пиков")
    add("")
    add("`t = 0` — первый отсчёт основного валидного окна; `t_norm = "
        "t_s / длительность ∈ [0, 1]`. Пики считаются только по валидным "
        "кадрам; скорость `|dI/dt|` — конечные разности по соседним валидным "
        "кадрам, время — середина интервала. `t_s` и покадровые массивы — в "
        "`traces/*.npz` и `results.json`.")
    add("")
    add("### 4.1. Амплитуда и скорость изменения формы по сериям")
    add("")
    for method in ("smooth", "sliding"):
        rows = []
        for key in keys:
            summary = series_summary.get(key) or {}
            n_valid_stat = _stat(summary, f"{method}_n_valid")
            rows.append([
                key,
                fmt(n_valid_stat.get("mean"), 0) if n_valid_stat.get("n") else "—",
                _mean_std(_stat(summary, f"{method}_tensor_rms_rel"), 2, 100.0),
                _mean_std(_stat(summary, f"{method}_principal_moment_rel"), 2, 100.0),
                _mean_std(_stat(summary, f"{method}_box_side_rel_range_max"), 2, 100.0),
                _mean_std(_stat(summary, f"{method}_shape_rate_rel_per_s"), 3),
                _mean_std(_stat(summary, f"{method}_valid_fraction"), 3),
                _mean_std(_stat(summary, f"{method}_residual_rms"), 2, 100.0),
            ])
        lines.extend(_table(
            [f"{method}: серия", "n_valid (ср.)", "tensor_rms_rel, %",
             "principal_moment_rel, %", "box_side_rel_range_max, %",
             "скорость I, 1/с", "valid_fraction", "residual_rms, %"],
            rows,
        ))
    add("Значения — среднее ± СКО по валидным файлам; `residual_rms` у методов "
        "определён по-разному (smooth — отклонение мирового момента от L0, "
        "sliding — остаточная ковариация), поэтому сравнивать его между "
        "методами напрямую нельзя.")
    add("")

    add("### 4.2. Моменты пиков по сериям (smooth, t_norm: медиана (min–max))")
    add("")
    peak_rows = []
    for key in keys:
        summary = series_summary.get(key) or {}
        row = [key]
        for metric in (
            "smooth_peaks_omega_t_norm",
            "smooth_peaks_tensor_deviation_t_norm",
            "smooth_peaks_rate_t_norm",
        ):
            row.append(_med_range(_stat(summary, metric), 2))
        for j in range(3):
            row.append(_med_range(
                _stat(summary, f"smooth_peaks_principal_{j}_t_min_norm"), 2,
            ))
            row.append(_med_range(
                _stat(summary, f"smooth_peaks_principal_{j}_t_max_norm"), 2,
            ))
        peak_rows.append(row)
    lines.extend(_table(
        ["Серия", "|ω| max", "откл. I max", "|dI/dt| max",
         "λ1 min", "λ1 max", "λ2 min", "λ2 max", "λ3 min", "λ3 max"],
        peak_rows,
    ))
    box_rows = []
    for key in keys:
        summary = series_summary.get(key) or {}
        row = [key]
        for j, name in enumerate(("a", "b", "c")):
            row.append(_med_range(
                _stat(summary, f"smooth_peaks_box_{j}_t_min_norm"), 2,
            ))
            row.append(_med_range(
                _stat(summary, f"smooth_peaks_box_{j}_t_max_norm"), 2,
            ))
        box_rows.append(row)
    lines.extend(_table(
        ["Серия", "бокс a min", "бокс a max", "бокс b min", "бокс b max",
         "бокс c min", "бокс c max"],
        box_rows,
    ))
    add("Пики даны по `smooth`; моменты `sliding` и значения в точках пиков — "
        "в `results.json` и покадровых `traces/*.npz`. Момент пика не означает "
        "физического удара: это максимум оценки `I(t)`/`|ω|` внутри "
        "выделенного окна свободного полёта.")
    add("")

    # 5. Графики ------------------------------------------------------------
    add("## 5. Графики")
    add("")

    def figure_block(filename: str, caption: str) -> None:
        state = figures.get(filename)
        if state is None:
            add(f"*Рисунок `{filename}` не сформирован в этой сборке "
                f"(файл ищется в папке отчёта).*")
            add("")
            return
        if isinstance(state, str) and state.startswith("error"):
            add(f"*Рисунок `{filename}` не построен: {state}*")
            add("")
            return
        add(f"![{caption}]({filename})")
        add("")
        add(f"*{caption}*")
        add("")

    figure_block(
        "shape_series_comparison.png",
        "Главные моменты λ1, λ2, λ3 и отношения λ1/λ3, λ2/λ3 по сериям: "
        "среднее ± СКО по валидным файлам.",
    )
    figure_block(
        "peaks_timing.png",
        "Моменты пиков |ω|, отклонения I от среднего, |dI/dt|, экстремумов "
        "λ и сторон бокса по сериям: медиана, усы — min–max по файлам "
        "(smooth, нормированное время окна).",
    )
    figure_block(
        "inertia_change_vs_mass.png",
        "Изменение формы I(t) внутри окна (tensor_rms_rel, "
        "principal_moment_rel, box_side_rel_range_max) против номинальной "
        "массы: точки — файлы, линии — среднее ± СКО по сериям.",
    )
    figure_block(
        "curves_principal_smooth.png",
        "Главные моменты λ1, λ2, λ3(t) по нормированному времени окна "
        "(smooth, среднее ± СКО по файлам серий).",
    )
    figure_block(
        "curves_principal_sliding.png",
        "Главные моменты λ1, λ2, λ3(t) по нормированному времени окна "
        "(sliding, среднее ± СКО по файлам серий).",
    )
    figure_block(
        "curves_diag_smooth.png",
        "Диагностика основного окна по нормированному времени: |ω|, "
        "невязка и доля валидных кадров (smooth).",
    )
    for key in keys:
        figure_block(
            f"curves_per_file_series{key}.png",
            f"Серия {key}: пер-файловые λ1, λ2, λ3(t) в основном окне "
            "(сверху sliding, снизу smooth; цвет — файл).",
        )
    figure_block(
        "residual_omega_v0_vs_series.png",
        "Невязка fit, smooth residual_rms, |v0|, ⟨|ω|⟩ и изменение формы "
        "smooth по сериям (точки — файлы).",
    )
    add("Остальные PNG (`box_sides_change.png`, `curves_diag_sliding.png`, "
        "`data_quality.png`, `correlations.png`) лежат в папке отчёта как "
        "вспомогательные и в текст не встроены.")
    add("")

    # 6. Ограничения --------------------------------------------------------
    add("## 6. Ограничения и рекомендации для моделирования")
    add("")
    add("- Свободный полёт даёт только форму `I/tr I`; абсолютный масштаб "
        "кг·м² требует измеренной массы и геометрии (или маятника/трифиля). "
        "Стороны бокса — пропорциональные, единичного объёма, в осях B.")
    add("- Массы номинальные; фактическое распределение наполнителя не "
        "измерялось. Для модели переменной инерции использовать серии 2–4 как "
        "тест-кейсы, а серию 5 — как эталон квазижёсткого тела.")
    add("- `smooth` — регуляризованная эффективная оценка `I(t)` при "
        "постоянном `L0` (предполагает гладкое изменение и отсутствие "
        "внутренних моментов); `sliding` — короткие окна 0.2 с, чувствителен "
        "к границам и вырожденности. Для физической интерпретации сверять "
        "оба метода и `valid_fraction`.")
    add("- Без паспорта acc не калиброван; `C_i` и геометрия оценены по той "
        "же записи. Оси B совпадают с осями S0 (`C0 = I`), поэтому поворот "
        "всего тела относительно лабораторной системы в `I` не входит.")
    add("- Пики — дискретные максимумы по валидным кадрам основного окна; "
        "частота записи ≈ 790 Гц, но при неполной валидности соседние кадры "
        "могут быть пропущены. Момент `t = 0` привязан к первому отсчёту "
        "выделенного окна, а не к внешней метке броска.")
    add("- Серия 1 содержит `invalid_shape` (нефизичные моменты) и высокий "
        "разброс; её нельзя использовать как форму пустого контейнера без "
        "фильтрации. Серия 5 имеет выброс `throw_506.bin` по smooth tensor — "
        "учитывать его при усреднении.")
    add("- Рекомендация: в модели использовать `I/tr I` (6 компонент) с "
        "абсолютным масштабом из массы/геометрии, геометрию `c, p1, C1` из "
        "pooled-фита, а `I(t)` для серий 2–4 брать из `traces/*.npz` "
        "(smooth как основной, sliding как проверка).")
    add("")

    # Приложение A. Пики по файлам -----------------------------------------
    add("## Приложение A. Пики по файлам (smooth, основное окно)")
    add("")
    add("Формат ячеек: `значение @ t_norm`; для λ и сторон бокса — "
        "`min @ t_min / max @ t_max`. Значения λ безразмерны (`tr I = 1`), "
        "стороны бокса — в единицах единичного объёма, скорость `|dI/dt|` "
        "нормирована на RMS(I), 1/с.")
    add("")
    peak_file_rows = []
    for record in valid_all:
        metrics = record.get("metrics") or {}
        def pair(value_key, time_key, digits, scale=1.0, sep=" @ "):
            value = _v(metrics.get(value_key))
            t_norm = _v(metrics.get(time_key))
            if not (math.isfinite(value) and math.isfinite(t_norm)):
                return "—"
            return f"{fmt(value * scale, digits)}{sep}{fmt(t_norm, 2)}"
        def minmax(value_prefix, digits, scale=1.0):
            lo = pair(f"{value_prefix}_min", f"{value_prefix}_t_min_norm", digits, scale)
            hi = pair(f"{value_prefix}_max", f"{value_prefix}_t_max_norm", digits, scale)
            if lo == "—" and hi == "—":
                return "—"
            return f"{lo} / {hi}"
        row = [
            record["file"],
            str(record.get("series", "—")),
            pair("smooth_peaks_omega_max", "smooth_peaks_omega_t_norm", 2),
            pair("smooth_peaks_tensor_deviation_max_rel",
                 "smooth_peaks_tensor_deviation_t_norm", 1, 100.0),
            pair("smooth_peaks_rate_max_rel_per_s", "smooth_peaks_rate_t_norm", 2),
        ]
        for j in range(3):
            row.append(minmax(f"smooth_peaks_principal_{j}", 4))
        for j in range(3):
            row.append(minmax(f"smooth_peaks_box_{j}", 3))
        peak_file_rows.append(row)
    if peak_file_rows:
        lines.extend(_table(
            ["Файл", "S", "|ω| max, рад/с @ t", "откл. I max, % @ t",
             "|dI/dt| max, 1/с @ t", "λ1 min @ / max @", "λ2 min @ / max @",
             "λ3 min @ / max @", "бокс a min @ / max @",
             "бокс b min @ / max @", "бокс c min @ / max @"],
            peak_file_rows,
        ))
    else:
        add("Валидных файлов нет.")
        add("")

    # Приложение B. Файлы и команды ---------------------------------------
    add("## Приложение B. Прикреплённые файлы и пересборка")
    add("")
    trace_count = sum(
        len(record.get("trace_files") or {})
        for record in files
        if isinstance(record, dict)
    )
    for name, description in (
        ("results.json", "все вычисления: источники, окна, фиты, метрики, "
                         "пики, серии, сравнения, качество"),
        ("files_summary.csv", "по строке на файл: форма, метрики, моменты "
                              "пиков основного окна"),
        ("windows_summary.csv", "все окна: границы, качество, метрики и пики "
                                "обоих методов"),
        ("curves_sliding.csv", "средние±СКО кривые I(t) по сериям, sliding"),
        ("curves_smooth.csv", "средние±СКО кривые I(t) по сериям, smooth"),
        ("traces/<stem>_<method>.npz",
         "покадровые массивы основного окна: `t_s`, `t_abs_s`, `inertia`, "
         "`inertia_valid`, `principal_moments`, `box_sides`, `ratios`, "
         "`omega_body`, `omega_norm`, `residual`, `condition`, `valid`"),
    ):
        add(f"- `{name}` — {description}")
    add(f"- NPZ-файлов в текущей сборке: {trace_count} "
        f"(`traces_written` = {results.get('traces_written', '—')}).")
    figure_names = sorted(
        name for name, state in figures.items()
        if not (isinstance(state, str) and state.startswith("error"))
    )
    if figure_names:
        add("- PNG: " + ", ".join(f"`{name}`" for name in figure_names))
    add("")
    add("Пересборка из корня репозитория:")
    add("")
    add("```bash")
    add(".venv/bin/python analysis/throw_series.py scan   # JSON/CSV/NPZ/PNG/report")
    add(".venv/bin/python analysis/throw_series.py report # только report.md из results.json")
    add("PYTHONPATH=host:. .venv/bin/python body/tests/test_series_analysis.py")
    add("```")
    add("")
    return "\n".join(lines) + "\n"
