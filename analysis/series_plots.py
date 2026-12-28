"""PNG-графики анализа серий бросков (Matplotlib, backend Agg)."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES_COLORS = {
    1: "#1f77b4",
    2: "#ff7f0e",
    3: "#2ca02c",
    4: "#d62728",
    5: "#9467bd",
}
METHOD_COLORS = {"sliding": "#1f77b4", "smooth": "#d62728"}
METHOD_LABELS = {"sliding": "sliding (окно 0.2 с)", "smooth": "smooth (сплайн 0.10 с)"}

METRIC_LABELS_RU = {
    "shape_lambda1": "λ1 (fit)",
    "shape_lambda2": "λ2 (fit)",
    "shape_lambda3": "λ3 (fit)",
    "shape_l1_l3": "λ1/λ3 (fit)",
    "shape_l2_l3": "λ2/λ3 (fit)",
    "fit_residual": "невязка fit",
    "fit_condition": "обусловленность fit",
    "window_duration_s": "длительность окна",
    "window_shape_residual": "невязка окна",
    "mean_omega_rad_s": "⟨|ω|⟩",
    "max_omega_rad_s": "max |ω|",
    "release_speed_m_s": "|v0|",
    "path_extent_m": "размах пути",
    "smooth_tensor_rms_rel": "smooth: tensor_rms_rel",
    "sliding_tensor_rms_rel": "sliding: tensor_rms_rel",
    "smooth_principal_moment_rel": "smooth: principal_moment_rel",
    "sliding_principal_moment_rel": "sliding: principal_moment_rel",
    "smooth_box_side_rel_range_max": "smooth: max_box_side_rel",
    "sliding_box_side_rel_range_max": "sliding: max_box_side_rel",
    "smooth_residual_rms": "smooth: residual_rms",
    "sliding_residual_rms": "sliding: residual_rms",
    "smooth_shape_rate_rel_per_s": "smooth: скорость изменения I",
    "sliding_shape_rate_rel_per_s": "sliding: скорость изменения I",
    "smooth_valid_fraction": "smooth: доля валидных кадров",
    "sliding_valid_fraction": "sliding: доля валидных кадров",
    "smooth_world_momentum_rel_std": "smooth: разброс |L|",
    "smooth_axes_max_step_deg": "smooth: скачок главных осей",
    "smooth_principal_slope_rel_max_per_s": "smooth: наклон λ",
    "primary_gyro_sat_components": "насыщение gyro в окне",
    "primary_acc_sat_components": "насыщение acc в окне",
}


def _setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.unicode_minus": True,
    })


def _v(value) -> float:
    if value is None:
        return float("nan")
    try:
        x = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def _series_mass_label(results: dict, series: str) -> str:
    summary = results.get("series", {}).get(str(series), {})
    mass = _v(summary.get("nominal_mass_kg")) * 1000.0
    if math.isfinite(mass):
        return f"{series} ({mass:.0f} г)"
    return str(series)


def _series_keys(results: dict) -> list[str]:
    return sorted(results.get("series", {}), key=lambda x: int(x))


def _valid_records(results: dict, series: str | None = None) -> list[dict]:
    rows = []
    for record in results.get("files", []):
        if not record.get("accepted"):
            continue
        if series is not None and str(record.get("series")) != str(series):
            continue
        rows.append(record)
    return rows


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _stat_from_summary(summary: dict, key: str) -> tuple[float, float]:
    stat = (summary.get("metrics") or {}).get(key) or {}
    return _v(stat.get("mean")), _v(stat.get("std"))


def plot_shape_series_comparison(results: dict, out: Path) -> str:
    keys = _series_keys(results)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    series_summary = results.get("series", {})

    ax = axes[0]
    width = 0.22
    for offset, (moment_key, color, label) in enumerate([
        ("shape_lambda1", "#1f77b4", "λ1"),
        ("shape_lambda2", "#ff7f0e", "λ2"),
        ("shape_lambda3", "#2ca02c", "λ3"),
    ]):
        means = []
        stds = []
        for key in keys:
            mean, std = _stat_from_summary(
                series_summary.get(key, {}), moment_key,
            )
            means.append(mean)
            stds.append(std if math.isfinite(std) else 0.0)
        positions = x + (offset - 1) * width
        ax.bar(
            positions, means, width=width, color=color, alpha=0.75,
            label=label, yerr=stds, capsize=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([_series_mass_label(results, k) for k in keys])
    ax.set_xlabel("серия (номинальная масса)")
    ax.set_ylabel("главные моменты λ (tr I = 1)")
    ax.set_title("Главные моменты формы по сериям: среднее ± СКО (файлы)")
    ax.legend(loc="upper right")

    ax = axes[1]
    for offset, (metric_key, color, label) in enumerate([
        ("shape_l1_l3", "#1f77b4", "λ1/λ3"),
        ("shape_l2_l3", "#ff7f0e", "λ2/λ3"),
    ]):
        means = []
        stds = []
        for key in keys:
            mean, std = _stat_from_summary(
                series_summary.get(key, {}), metric_key,
            )
            means.append(mean)
            stds.append(std if math.isfinite(std) else 0.0)
        positions = x + (offset - 0.5) * width * 1.4
        ax.bar(
            positions, means, width=width * 1.3, color=color, alpha=0.75,
            label=label, yerr=stds, capsize=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([_series_mass_label(results, k) for k in keys])
    ax.set_xlabel("серия (номинальная масса)")
    ax.set_ylabel("отношение к λ3")
    ax.set_title("Отношения главных моментов по сериям")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _save(fig, out / "shape_series_comparison.png")


def plot_inertia_change_vs_mass(results: dict, out: Path) -> str:
    metrics = [
        ("tensor_rms_rel", 100.0, "tensor_rms_rel, %"),
        ("principal_moment_rel", 100.0, "principal_moment_rel, %"),
        ("box_side_rel_range_max", 100.0, "max_box_side_rel, %"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (suffix, scale, ylabel) in zip(axes, metrics):
        for method in ("sliding", "smooth"):
            key = f"{method}_{suffix}"
            xs = []
            ys = []
            for record in _valid_records(results):
                mass = _v(record.get("nominal_mass_kg")) * 1000.0
                value = _v((record.get("metrics") or {}).get(key)) * scale
                if math.isfinite(mass) and math.isfinite(value):
                    xs.append(mass)
                    ys.append(value)
            color = METHOD_COLORS[method]
            ax.scatter(
                xs, ys, s=16, alpha=0.35, color=color,
                label=f"{method}: файлы",
            )
            # средние ± СКО по сериям
            mean_x = []
            mean_y = []
            std_y = []
            for series in _series_keys(results):
                stat = (
                    results.get("series", {}).get(series, {})
                    .get("metrics", {}).get(key) or {}
                )
                mass = _v(
                    results.get("series", {}).get(series, {})
                    .get("nominal_mass_kg"),
                ) * 1000.0
                mean = _v(stat.get("mean")) * scale
                std = _v(stat.get("std")) * scale
                if math.isfinite(mass) and math.isfinite(mean):
                    mean_x.append(mass)
                    mean_y.append(mean)
                    std_y.append(std if math.isfinite(std) else 0.0)
            if mean_x:
                ax.errorbar(
                    mean_x, mean_y, yerr=std_y, color=color, marker="o",
                    capsize=3, linewidth=1.5,
                    label=f"{method}: среднее ± СКО",
                )
        ax.set_xlabel("номинальная масса, г")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.replace(", %", ""))
        ax.legend(fontsize=7)
    fig.suptitle(
        "Изменение формы I(t) в окне против номинальной массы "
        "(smooth и sliding)",
    )
    fig.tight_layout()
    return _save(fig, out / "inertia_change_vs_mass.png")


def plot_curves_diag(results: dict, curves: dict, method: str, out: Path) -> str:
    series_map = curves.get(method, {})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    panels = [
        ("omega_norm", "", "|ω|, рад/с", 1.0),
        ("residual", "", "невязка, %", 100.0),
        ("valid", "", "доля валидных кадров", 1.0),
    ]
    for ax, (metric, comp, ylabel, scale) in zip(axes, panels):
        for key in sorted(series_map, key=lambda x: int(x)):
            entry = (series_map[key].get(metric) or {}).get(comp)
            if not entry:
                continue
            t = np.asarray(entry["normalized_t"], float)
            mean = np.asarray(entry["mean"], float) * scale
            std = np.asarray(entry["std"], float) * scale
            color = SERIES_COLORS.get(int(key), None)
            ax.plot(t, mean, color=color, label=f"серия {key}")
            ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_xlabel("нормированное время окна")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{metric} ({comp or 'скаляр'})")
        ax.set_xlim(0.0, 1.0)
        if metric == "residual":
            ax.set_ylim(bottom=0.0)
    axes[0].legend(ncol=2, fontsize=7)
    fig.suptitle(f"Диагностические кривые: {METHOD_LABELS[method]}")
    fig.tight_layout()
    return _save(fig, out / f"curves_diag_{method}.png")


def plot_curves_principal(
    results: dict, curves: dict, method: str, out: Path,
) -> str:
    series_map = curves.get(method, {})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, comp in zip(axes, ("lambda1", "lambda2", "lambda3")):
        for key in sorted(series_map, key=lambda x: int(x)):
            entry = (series_map[key].get("principal_moment") or {}).get(comp)
            if not entry:
                continue
            t = np.asarray(entry["normalized_t"], float)
            mean = np.asarray(entry["mean"], float)
            std = np.asarray(entry["std"], float)
            color = SERIES_COLORS.get(int(key), None)
            ax.plot(t, mean, color=color, label=f"серия {key}")
            ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_xlabel("нормированное время окна")
        ax.set_ylabel(f"{comp} (tr I = 1)")
        ax.set_title(f"Главный момент {comp}")
        ax.set_xlim(0.0, 1.0)
    axes[0].legend(ncol=2, fontsize=7)
    fig.suptitle(
        f"Главные моменты I(t) по нормированному времени: {METHOD_LABELS[method]}",
    )
    fig.tight_layout()
    return _save(fig, out / f"curves_principal_{method}.png")


def plot_curves_per_file(
    results: dict, curves_by_file: dict, series: str, out: Path,
) -> str | None:
    records = [
        record for record in _valid_records(results, series)
        if curves_by_file.get(record["file"])
    ]
    if not records:
        return None
    name_to_record = {r["file"]: r for r in records}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    base_colors = plt.cm.tab10(np.linspace(0, 1, max(len(records), 2)))
    for row, method in enumerate(("sliding", "smooth")):
        for col, comp in enumerate(("lambda1", "lambda2", "lambda3")):
            ax = axes[row, col]
            for i, record in enumerate(records):
                payload = curves_by_file[record["file"]].get(method)
                if not payload:
                    continue
                values = (
                    payload["channels"].get("principal_moment", {})
                    .get(comp)
                )
                if values is None:
                    continue
                ax.plot(
                    payload["t_rel_s"], values, color=base_colors[i],
                    linewidth=1.0, alpha=0.9, label=record["file"],
                )
            ax.set_title(f"{method}: {comp}")
            if col == 0:
                ax.set_ylabel(f"{comp} (tr I = 1)")
            if row == 1:
                ax.set_xlabel("время от начала окна, с")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="lower center", ncol=min(len(labels), 5),
            fontsize=7, frameon=False,
        )
    fig.suptitle(
        f"Серия {series}: пер-файловые главные моменты I(t) "
        f"({_series_mass_label(results, series)})",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, out / f"curves_per_file_series{series}.png")


def plot_residual_omega_v0_vs_series(results: dict, out: Path) -> str:
    panels = [
        ("fit_residual", 100.0, "невязка fit, %"),
        ("smooth_residual_rms", 100.0, "smooth residual_rms, %"),
        ("release_speed_m_s", 1.0, "|v0|, м/с"),
        ("mean_omega_rad_s", 1.0, "⟨|ω|⟩, рад/с"),
        ("smooth_tensor_rms_rel", 100.0, "smooth tensor_rms_rel, %"),
        ("smooth_principal_moment_rel", 100.0, "smooth principal_moment_rel, %"),
    ]
    keys = _series_keys(results)
    x_positions = {key: i for i, key in enumerate(keys)}
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, (metric, scale, ylabel) in zip(axes.flat, panels):
        means = []
        stds = []
        xs = []
        for key in keys:
            values = []
            for record in _valid_records(results, key):
                value = _v((record.get("metrics") or {}).get(metric))
                if math.isfinite(value):
                    values.append(value * scale)
            x0 = x_positions[key]
            if values:
                jitter = np.linspace(-0.12, 0.12, len(values))
                ax.scatter(
                    x0 + jitter, values, s=20, alpha=0.6,
                    color=SERIES_COLORS.get(int(key)),
                )
                means.append(float(np.mean(values)))
                stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            else:
                means.append(float("nan"))
                stds.append(0.0)
            xs.append(x0)
        ax.errorbar(
            xs, means, yerr=stds, color="black", marker="o",
            linewidth=1.2, capsize=3, label="среднее ± СКО",
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(keys)
        ax.set_xlabel("серия")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(",")[0])
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Невязки, |v0|, угловая скорость и изменение формы по сериям",
    )
    fig.tight_layout()
    return _save(fig, out / "residual_omega_v0_vs_series.png")


def plot_peaks_timing(results: dict, out: Path) -> str:
    """Нормированные моменты пиков (медиана и min–max по файлам серии)."""
    keys = _series_keys(results)
    panels = [
        (
            "Общие пики окна",
            [
                ("smooth_peaks_omega_t_norm", "|ω| max"),
                ("smooth_peaks_tensor_deviation_t_norm", "отклонение I от среднего max"),
                ("smooth_peaks_rate_t_norm", "|dI/dt| max"),
            ],
        ),
        (
            "Экстремумы главных моментов",
            [
                (f"smooth_peaks_principal_{j}_t_{extremum}_norm",
                 f"λ{j + 1} {'min' if extremum == 'min' else 'max'}")
                for j in range(3) for extremum in ("min", "max")
            ],
        ),
        (
            "Экстремумы сторон бокса (оси B)",
            [
                (f"smooth_peaks_box_{j}_t_{extremum}_norm",
                 f"{'abc'[j]} {'min' if extremum == 'min' else 'max'}")
                for j in range(3) for extremum in ("min", "max")
            ],
        ),
    ]
    palette = plt.cm.tab20(np.linspace(0, 1, 8))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(keys))
    for ax, (title, events) in zip(axes, panels):
        count = len(events)
        offsets = np.linspace(-0.28, 0.28, count) if count > 1 else [0.0]
        for i, (metric_key, label) in enumerate(events):
            xs, med, lo, hi = [], [], [], []
            for xi, key in zip(x, keys):
                stat = (
                    results.get("series", {}).get(key, {})
                    .get("metrics", {}).get(metric_key) or {}
                )
                if not stat.get("n"):
                    continue
                median = _v(stat.get("median"))
                vmin = _v(stat.get("min"))
                vmax = _v(stat.get("max"))
                if not (math.isfinite(median) and math.isfinite(vmin) and math.isfinite(vmax)):
                    continue
                xs.append(xi + offsets[i])
                med.append(median)
                lo.append(max(median - vmin, 0.0))
                hi.append(max(vmax - median, 0.0))
            if not xs:
                continue
            ax.errorbar(
                xs, med, yerr=[lo, hi], marker="o", markersize=3.5,
                linewidth=1.1, capsize=2, color=palette[i % len(palette)],
                label=label,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_xlabel("серия")
        ax.set_ylabel("нормированное время окна t∈[0,1]")
        ax.set_ylim(0.0, 1.02)
        ax.set_title(title)
        ax.legend(fontsize=6.5, loc="best")
    fig.suptitle(
        "Моменты пиков I(t) и |ω| по сериям: медиана, усы — min–max по файлам "
        "(smooth, t=0 — первый отсчёт основного окна)",
    )
    fig.tight_layout()
    return _save(fig, out / "peaks_timing.png")


def plot_box_sides_change(results: dict, out: Path) -> str:
    keys = _series_keys(results)
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    width = 0.22
    for offset, (side, color) in enumerate(zip(("a", "b", "c"), ("#1f77b4", "#ff7f0e", "#2ca02c"))):
        means = []
        stds = []
        for key in keys:
            stat = (
                results.get("series", {}).get(key, {})
                .get("metrics", {}).get(f"smooth_box_sides_mean_{offset}") or {}
            )
            means.append(_v(stat.get("mean")))
            std = _v(stat.get("std"))
            stds.append(std if math.isfinite(std) else 0.0)
        ax.bar(
            x + (offset - 1) * width, means, width=width, color=color,
            alpha=0.75, label=f"сторона {side}", yerr=stds, capsize=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([_series_mass_label(results, k) for k in keys])
    ax.set_xlabel("серия (номинальная масса)")
    ax.set_ylabel("сторона бокса (V = 1)")
    ax.set_title("Средние стороны бокса (smooth, оси B)")
    ax.legend(fontsize=7)

    ax = axes[1]
    for method in ("sliding", "smooth"):
        key = f"{method}_box_side_rel_range_max"
        means = []
        stds = []
        for series in keys:
            stat = (
                results.get("series", {}).get(series, {})
                .get("metrics", {}).get(key) or {}
            )
            means.append(_v(stat.get("mean")) * 100.0)
            std = _v(stat.get("std")) * 100.0
            stds.append(std if math.isfinite(std) else 0.0)
        ax.errorbar(
            x, means, yerr=stds, marker="o", capsize=3,
            color=METHOD_COLORS[method], label=method,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([_series_mass_label(results, k) for k in keys])
    ax.set_xlabel("серия (номинальная масса)")
    ax.set_ylabel("max относительный размах стороны, %")
    ax.set_title("Размах сторон бокса внутри окна")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, out / "box_sides_change.png")


def plot_correlations(results: dict, out: Path) -> str:
    correlations = results.get("comparisons", {}).get(
        "correlations_vs_nominal_mass", {},
    )
    keys = [k for k in METRIC_LABELS_RU if k in correlations]
    for key in correlations:
        if key not in keys:
            keys.append(key)
    if not keys:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "нет данных корреляций", ha="center", va="center")
        ax.set_axis_off()
        return _save(fig, out / "correlations.png")
    keys = sorted(
        keys,
        key=lambda k: _v(correlations[k].get("pearson_r")),
    )
    y = np.arange(len(keys))
    pearson = [_v(correlations[k].get("pearson_r")) for k in keys]
    spearman = [_v(correlations[k].get("spearman_rho")) for k in keys]
    fig, ax = plt.subplots(figsize=(9.5, max(4.0, 0.32 * len(keys) + 1.5)))
    height = 0.38
    ax.barh(
        y - height / 2, pearson, height=height, color="#1f77b4",
        label="Pearson r",
    )
    ax.barh(
        y + height / 2, spearman, height=height, color="#d62728",
        label="Spearman ρ",
    )
    ax.set_yticks(y)
    ax.set_yticklabels([METRIC_LABELS_RU.get(k, k) for k in keys], fontsize=7)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("коэффициент корреляции с номинальной массой")
    n_values = [int(_v(correlations[k].get("n"))) for k in keys if math.isfinite(_v(correlations[k].get("n")))]
    n_note = f", n={max(n_values)}" if n_values else ""
    ax.set_title(f"Корреляции метрик с номинальной массой (валидные файлы{n_note})")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return _save(fig, out / "correlations.png")


def plot_data_quality(results: dict, out: Path) -> str:
    records = results.get("files", [])
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))

    # (a) насыщение по файлам.
    ax = axes[0, 0]
    labels = [r["file"].replace("throw_", "").replace(".bin", "") for r in records]
    gyro = [
        _v(((r.get("source") or {}).get("saturation") or {}).get("gyro_components"))
        for r in records
    ]
    acc = [
        _v(((r.get("source") or {}).get("saturation") or {}).get("acc_components"))
        for r in records
    ]
    positions = np.arange(len(records))
    ax.bar(positions - 0.2, gyro, width=0.4, color="#1f77b4", label="gyro ≥ 34.5 рад/с")
    ax.bar(positions + 0.2, acc, width=0.4, color="#d62728", label="acc ≥ 150 м/с²")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("число компонент (M·N·3)")
    ax.set_title("Насыщение датчиков по файлам")
    ax.legend(fontsize=7)

    # (b) длительность основного окна.
    ax = axes[0, 1]
    for key in _series_keys(results):
        times = []
        for record in _valid_records(results, key):
            value = _v((record.get("metrics") or {}).get("window_duration_s"))
            if math.isfinite(value):
                times.append(value)
        if times:
            jitter = np.linspace(-0.12, 0.12, len(times))
            ax.scatter(
                np.full(len(times), float(key)) + jitter, times, s=22,
                color=SERIES_COLORS.get(int(key)), alpha=0.75,
                label=f"серия {key}",
            )
    ax.axhline(0.10, color="black", linestyle="--", linewidth=1,
               label="min_flight_s = 0.10 с")
    ax.set_xticks([int(k) for k in _series_keys(results)])
    ax.set_xlabel("серия")
    ax.set_ylabel("длительность окна, с")
    ax.set_title("Длительность основного валидного окна")
    ax.legend(fontsize=7, ncol=2)

    # (c) доля валидных кадров smooth.
    ax = axes[1, 0]
    for key in _series_keys(results):
        fractions = []
        for record in _valid_records(results, key):
            value = _v((record.get("metrics") or {}).get("smooth_valid_fraction"))
            if math.isfinite(value):
                fractions.append(value)
        if fractions:
            jitter = np.linspace(-0.12, 0.12, len(fractions))
            ax.scatter(
                np.full(len(fractions), float(key)) + jitter, fractions,
                s=22, color=SERIES_COLORS.get(int(key)), alpha=0.75,
            )
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks([int(k) for k in _series_keys(results)])
    ax.set_xlabel("серия")
    ax.set_ylabel("n_valid / n_samples")
    ax.set_ylim(0.85, 1.01)
    ax.set_title("Доля валидных кадров smooth в основном окне")

    # (d) окна по сериям.
    ax = axes[1, 1]
    keys = _series_keys(results)
    x = np.arange(len(keys))
    valid_inc = []
    invalid_inc = []
    excluded = []
    for key in keys:
        summary = results.get("series", {}).get(key, {})
        included = int(summary.get("windows_included", 0) or 0)
        invalid = int(summary.get("windows_invalid_shape", 0) or 0)
        valid_inc.append(max(included - invalid, 0))
        invalid_inc.append(invalid)
        excluded.append(int(summary.get("windows_excluded", 0) or 0))
    ax.bar(x, valid_inc, color="#2ca02c", label="included, valid_shape")
    ax.bar(x, invalid_inc, bottom=valid_inc, color="#ff7f0e",
           label="included, invalid_shape")
    ax.bar(
        x, excluded,
        bottom=np.asarray(valid_inc) + np.asarray(invalid_inc),
        color="#7f7f7f", label="excluded (low_shape_consistency)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_xlabel("серия")
    ax.set_ylabel("число окон")
    ax.set_title("Окна автопоиска по качеству")
    ax.legend(fontsize=7)

    fig.suptitle("Качество данных и окон")
    fig.tight_layout()
    return _save(fig, out / "data_quality.png")


def make_all_figures(
    results: dict,
    curves: dict,
    records: list[dict],
    curves_by_file: dict,
    out_dir: Path,
) -> dict:
    """Построить все PNG; вернуть словарь имя -> путь (или ошибка)."""
    _setup()
    out_dir = Path(out_dir)
    figures: dict = {}
    builders = [
        ("shape_series_comparison.png", lambda: plot_shape_series_comparison(results, out_dir)),
        ("peaks_timing.png", lambda: plot_peaks_timing(results, out_dir)),
        ("inertia_change_vs_mass.png", lambda: plot_inertia_change_vs_mass(results, out_dir)),
        ("curves_diag_sliding.png", lambda: plot_curves_diag(results, curves, "sliding", out_dir)),
        ("curves_diag_smooth.png", lambda: plot_curves_diag(results, curves, "smooth", out_dir)),
        ("curves_principal_sliding.png", lambda: plot_curves_principal(results, curves, "sliding", out_dir)),
        ("curves_principal_smooth.png", lambda: plot_curves_principal(results, curves, "smooth", out_dir)),
        ("residual_omega_v0_vs_series.png", lambda: plot_residual_omega_v0_vs_series(results, out_dir)),
        ("box_sides_change.png", lambda: plot_box_sides_change(results, out_dir)),
        ("correlations.png", lambda: plot_correlations(results, out_dir)),
        ("data_quality.png", lambda: plot_data_quality(results, out_dir)),
    ]
    for series in _series_keys(results):
        builders.append((
            f"curves_per_file_series{series}.png",
            lambda s=series: plot_curves_per_file(results, curves_by_file, s, out_dir),
        ))
    for name, builder in builders:
        try:
            path = builder()
            if path is not None:
                figures[name] = Path(path).name
        except Exception as exc:  # noqa: BLE001
            figures[name] = f"error: {type(exc).__name__}: {exc}"
    return figures
