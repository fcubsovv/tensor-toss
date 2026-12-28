"""Синтетические проверки метрик серий и анализа `throw_*.bin`.

Запуск из корня репозитория:
    PYTHONPATH=host:. .venv/bin/python body/tests/test_series_analysis.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "host") not in sys.path:
    sys.path.insert(0, str(_ROOT / "host"))

from body import Flight, jsonable  # noqa: E402
from body.experiment.series import (  # noqa: E402
    curve_channels,
    describe,
    discover_recordings,
    nominal_mass_kg,
    parse_series_number,
    resample_normalized,
    saturation_metrics,
    shape_moments_valid,
    track_metrics,
    track_trace,
)


def _track(
    t: np.ndarray,
    inertia: np.ndarray,
    *,
    valid: np.ndarray | None = None,
    residual: np.ndarray | None = None,
    sides: np.ndarray | None = None,
):
    n = len(t)
    if valid is None:
        valid = np.ones(n, dtype=bool)
    if residual is None:
        residual = np.full(n, 0.01)
    if sides is None:
        sides = np.tile(np.array([0.7, 0.9, 1.1]), (n, 1))
    return SimpleNamespace(
        t=t,
        inertia=inertia,
        valid=valid,
        box_sides=sides,
        residual=residual,
        condition=np.ones(n),
    )


def test_series_parsing_and_discovery():
    assert parse_series_number("throw_101.bin") == 1
    assert parse_series_number("throw_205.bin") == 2
    assert parse_series_number("throw_507.bin") == 5
    assert parse_series_number("/tmp/throw_303.bin") == 3
    assert parse_series_number("other_101.bin") is None
    assert nominal_mass_kg(1) == 0.093
    assert nominal_mass_kg(5) == 0.446
    assert nominal_mass_kg(None) is None

    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for name in ("throw_201.bin", "throw_102.bin", "throw_305.bin", "x.txt"):
            (base / name).write_bytes(b"")
        found = [p.name for p in discover_recordings(base)]
        assert found == ["throw_102.bin", "throw_201.bin", "throw_305.bin"]


def test_shape_validity_and_saturation():
    assert shape_moments_valid([0.2, 0.35, 0.45])
    assert not shape_moments_valid([0.2, 0.3, 0.5])  # равенство не проходит
    assert not shape_moments_valid([-0.1, 0.4, 0.7])
    assert not shape_moments_valid([0.2, float("nan"), 0.5])

    t = np.array([0.0, 0.001, 0.002])
    gyro = np.zeros((2, 3, 3))
    acc = np.zeros((2, 3, 3))
    gyro[0, 1, 0] = 40.0
    acc[1, 2, 1] = -200.0
    flight = Flight(t, gyro, acc, (0, 1))
    sat = saturation_metrics(flight)
    assert sat["gyro_components"] == 1
    assert sat["gyro_samples"] == 1
    assert sat["acc_components"] == 1
    assert sat["acc_samples"] == 1
    assert sat["samples"] == 3
    assert sat["thresholds"]["gyro_rad_s"] == 34.5
    assert sat["thresholds"]["acc_m_s2"] == 150.0


def test_track_metrics_constant_and_time_varying():
    t = np.linspace(0.0, 0.5, 101)
    inertia = np.tile(np.diag([0.2, 0.35, 0.45]), (len(t), 1, 1))
    omega = np.tile(np.array([1.0, -2.0, 0.5]), (len(t), 1))
    constant = track_metrics(_track(t, inertia), omega)
    assert constant["n_valid"] == len(t)
    assert constant["valid_fraction"] == 1.0
    assert abs(constant["tensor_rms_rel"]) < 1e-12
    assert abs(constant["principal_moment_rel"]) < 1e-12
    assert abs(constant["shape_rate_rel_per_s"]) < 1e-12
    assert abs(constant["box_side_rel_range_max"]) < 1e-12
    assert abs(constant["residual_rms"] - 0.01) < 1e-12
    assert constant["world_momentum_rel_std"] < 1e-9
    assert abs(constant["box_sides_mean"][0] - 0.7) < 1e-12
    peaks = constant["peaks"]
    assert abs(peaks["omega"]["max"] - math.sqrt(5.25)) < 1e-12
    assert peaks["omega"]["t_s"] == 0.0 and peaks["omega"]["t_norm"] == 0.0
    assert abs(peaks["principal"][0]["min"] - 0.2) < 1e-12
    assert abs(peaks["principal"][2]["max"] - 0.45) < 1e-12
    assert abs(peaks["diag"][0]["max"] - 0.2) < 1e-12
    assert abs(peaks["box"][1]["max"] - 0.9) < 1e-12
    assert peaks["tensor_deviation"]["max"] < 1e-12
    assert peaks["rate"]["max"] < 1e-12

    a = 0.2 + 0.05 * t
    c = 0.45 - 0.05 * t
    varying_inertia = np.zeros((len(t), 3, 3))
    varying_inertia[:, 0, 0] = a
    varying_inertia[:, 1, 1] = 0.35
    varying_inertia[:, 2, 2] = c
    varying = track_metrics(_track(t, varying_inertia), omega)
    assert varying["tensor_rms_rel"] > 0.0
    assert varying["principal_moment_rel"] > 0.0
    assert varying["shape_rate_rel_per_s"] > 0.0
    assert varying["principal_slope_rel_max_per_s"] > 0.0
    assert varying["component_range_rel_max"] > 0.0
    assert math.isfinite(varying["axes_max_step_deg"])
    vpeaks = varying["peaks"]
    # λ1 = a(t) растёт к концу окна, λ3 = c(t) убывает к концу окна.
    assert abs(vpeaks["principal"][0]["t_max_s"] - 0.5) < 1e-12
    assert abs(vpeaks["principal"][0]["t_max_norm"] - 1.0) < 1e-12
    assert abs(vpeaks["principal"][2]["t_min_s"] - 0.5) < 1e-12
    assert abs(vpeaks["principal"][2]["t_max_s"] - 0.0) < 1e-12
    assert abs(vpeaks["diag"][0]["t_max_s"] - 0.5) < 1e-12
    assert abs(vpeaks["diag"][2]["t_min_s"] - 0.5) < 1e-12
    assert vpeaks["tensor_deviation"]["max"] > 0.0
    assert 0.0 <= vpeaks["tensor_deviation"]["t_norm"] <= 1.0
    assert vpeaks["rate"]["max"] > 0.0
    assert 0.0 <= vpeaks["rate"]["t_norm"] <= 1.0
    json.dumps(jsonable(varying), allow_nan=False)

    # Невалидные кадры не участвуют в статистике и в выборе пиков.
    valid = np.ones(len(t), dtype=bool)
    valid[-20:] = False
    partial = track_metrics(_track(t, varying_inertia, valid=valid), omega)
    assert partial["n_valid"] == len(t) - 20
    assert abs(partial["valid_fraction"] - (len(t) - 20) / len(t)) < 1e-12
    assert abs(partial["peaks"]["principal"][0]["t_max_s"] - 0.4) < 1e-12
    assert abs(partial["peaks"]["principal"][0]["t_max_norm"] - 0.8) < 1e-12

    empty = track_metrics(
        _track(t, varying_inertia, valid=np.zeros(len(t), dtype=bool)), omega,
    )
    assert empty["n_valid"] == 0
    assert empty["valid_fraction"] == 0.0
    assert math.isnan(empty["tensor_rms_rel"])
    assert math.isnan(empty["peaks"]["omega"]["max"])
    assert math.isnan(empty["peaks"]["principal"][0]["t_min_norm"])
    assert empty["n_samples"] == len(t)


def test_track_trace_arrays():
    t = np.linspace(10.0, 11.0, 11)
    inertia = np.tile(np.diag([0.2, 0.35, 0.45]), (len(t), 1, 1))
    valid = np.ones(len(t), dtype=bool)
    valid[3] = False
    omega = np.tile(np.array([3.0, 4.0, 0.0]), (len(t), 1))
    track = _track(t, inertia, valid=valid)
    trace = track_trace(track, omega)
    for key in (
        "t_s", "t_abs_s", "inertia", "inertia_valid", "principal_moments",
        "box_sides", "ratios", "omega_body", "omega_norm", "residual",
        "condition", "valid",
    ):
        assert key in trace
    assert np.allclose(trace["t_s"], t - t[0])
    assert np.allclose(trace["t_abs_s"], t)
    assert trace["inertia"].shape == (len(t), 3, 3)
    assert trace["principal_moments"].shape == (len(t), 3)
    assert np.allclose(trace["principal_moments"][:, 0], 0.2)
    assert np.allclose(trace["box_sides"][:, 1], 0.9)
    assert np.allclose(trace["omega_norm"], 5.0)
    assert trace["inertia_valid"].dtype == bool
    assert trace["inertia_valid"][3] == False  # noqa: E712
    assert trace["valid"][3] == False  # noqa: E712
    assert trace["omega_body"].shape == (len(t), 3)


def test_curve_channels_and_resampling():
    t = np.linspace(0.0, 2.0, 5)
    inertia = np.tile(np.diag([0.2, 0.35, 0.45]), (len(t), 1, 1))
    track = _track(t, inertia)
    omega = np.tile(np.array([3.0, 4.0, 0.0]), (len(t), 1))
    channels = curve_channels(track, omega)
    assert set(channels["inertia"]) == {"Ixx", "Iyy", "Izz", "Ixy", "Ixz", "Iyz"}
    assert np.allclose(channels["principal_moment"]["lambda1"], 0.2)
    assert np.allclose(channels["principal_moment"]["lambda3"], 0.45)
    assert np.allclose(channels["omega_norm"][""], 5.0)
    assert np.allclose(channels["box_side"]["a"], 0.7)

    grid = np.array([0.0, 0.25, 0.5, 1.0])
    line = resample_normalized(t, 5.0 * t, grid)
    assert np.allclose(line, [0.0, 2.5, 5.0, 10.0])
    matrix = np.stack([t, 2.0 * t + 1.0], axis=1)
    resampled = resample_normalized(t, matrix, grid)
    assert resampled.shape == (len(grid), 2)
    assert np.allclose(resampled[:, 0], [0.0, 0.5, 1.0, 2.0])
    assert np.allclose(resampled[:, 1], [1.0, 2.0, 3.0, 5.0])
    degenerate = resample_normalized(
        np.array([1.0, 1.0]), np.array([2.0, 3.0]), grid,
    )
    assert np.allclose(degenerate, 2.0)


def test_describe_and_jsonable_nan():
    stats = describe([1.0, None, 3.0, float("nan")])
    assert stats["n"] == 2
    assert stats["mean"] == 2.0
    assert stats["min"] == 1.0
    assert stats["max"] == 3.0
    assert abs(stats["std"] - math.sqrt(2.0)) < 1e-12
    empty = describe([None, float("nan")])
    assert empty["n"] == 0 and math.isnan(empty["mean"])
    payload = jsonable({"a": float("nan"), "b": np.float64(2.5), "c": [1, 2]})
    text = json.dumps(payload, allow_nan=False)
    assert json.loads(text) == {"a": None, "b": 2.5, "c": [1, 2]}


def test_markdown_minimal_and_real_smoke():
    from analysis.series_markdown import build_markdown

    minimal = {
        "schema": "vpv.throw_series_analysis.v1",
        "generated_at": "2026-01-01T00:00:00+00:00",
        "root": ".",
        "config": {},
        "runtime_s": 0.0,
        "files": [],
        "series": {},
        "comparisons": {},
        "old_report": {},
        "quality": {},
        "figures": {},
        "outputs": {},
    }
    text = build_markdown(minimal)
    assert "# Серии" in text
    assert "номинальные" in text
    for heading in (
        "## 1. Какие параметры нужны для моделирования",
        "## 2. Параметры тела по сериям",
        "## 3. Почему последние эксперименты лучшие",
        "## 4. Изменение формы I(t) и моменты пиков",
        "## 6. Ограничения и рекомендации для моделирования",
        "## Приложение A. Пики по файлам",
        "## Приложение B. Прикреплённые файлы и пересборка",
    ):
        assert heading in text, heading
    assert "Kruskal" not in text and "Spearman" not in text

    sample = _ROOT / "throw_101.bin"
    if not sample.is_file():
        return
    from analysis.throw_series import (
        analyze_file,
        files_summary_rows,
        windows_summary_rows,
    )

    record, ephemeral = analyze_file(sample)
    assert record["status"] == "ok"
    assert record["series"] == 1
    assert record["accepted"] is True
    assert record["valid_shape"] is True
    assert record["primary_index"] == 0
    assert record["source"]["sensor_ids"] == [0, 1]
    assert record["source"]["samples"] > 0
    assert record["fit"]["shape_valid"] is True
    metrics = record["metrics"]
    assert metrics["smooth_tensor_rms_rel"] > 0.0
    assert metrics["smooth_valid_fraction"] > 0.9
    assert math.isfinite(metrics["release_speed_m_s"])
    assert ephemeral["curves"]["smooth"]["channels"]["inertia"]["Ixx"].shape[0] > 0
    assert "smooth" in ephemeral["traces"]
    assert ephemeral["traces"]["smooth"]["inertia"].shape[1:] == (3, 3)
    json_text = json.dumps(
        jsonable({"rows": files_summary_rows([record]),
                  "windows": windows_summary_rows([record])}),
        allow_nan=False,
    )
    rows = json.loads(json_text)["rows"]
    assert rows[0]["file"] == "throw_101.bin"
    assert "smooth_omega_peak_t_norm" in rows[0]
    assert "smooth_shape_peak_t_norm" in rows[0]

    from analysis.throw_series import scan

    with tempfile.TemporaryDirectory() as tmp:
        results = scan(
            root=_ROOT,
            out_dir=tmp,
            files_filter=["throw_101.bin"],
            write_figures=False,
        )
        trace_path = Path(tmp) / "traces" / "throw_101_smooth.npz"
        assert trace_path.is_file()
        with np.load(trace_path) as data:
            for key in (
                "t_s", "t_abs_s", "inertia", "inertia_valid",
                "principal_moments", "box_sides", "ratios", "omega_body",
                "omega_norm", "residual", "valid",
            ):
                assert key in data, key
            assert data["inertia"].ndim == 3
            assert np.allclose(data["t_s"][0], 0.0)
        assert results["outputs"]["traces_dir"].endswith("traces")
        assert results["traces_written"] == 2
        assert (Path(tmp) / "report.md").is_file()
        report = (Path(tmp) / "report.md").read_text(encoding="utf-8")
        assert "## 2. Параметры тела по сериям" in report
        assert "throw_101.bin" in report


if __name__ == "__main__":
    tests = [
        test_series_parsing_and_discovery,
        test_shape_validity_and_saturation,
        test_track_metrics_constant_and_time_varying,
        test_track_trace_arrays,
        test_curve_channels_and_resampling,
        test_describe_and_jsonable_nan,
        test_markdown_minimal_and_real_smoke,
    ]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL TESTS PASSED")
