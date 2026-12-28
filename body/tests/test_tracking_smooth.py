"""Синтетические проверки гладкой совместной оценки I(t). Запуск:
    PYTHONPATH=. python3 body/tests/test_tracking_smooth.py
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from body import (
    Body,
    Flight,
    SensorArray,
    SmoothInertiaTrack,
    track_flight_inertia_smooth,
    track_inertia_smooth,
)
from body.core.kinematics import orientations
from body.core.tensor import from_components
from body.identification.tracking import (
    _project_axis_moments,
    _sides_from_projected,
)
from body.identification.tracking_smooth import (
    DEFAULT_DEVIATION_WEIGHT,
    _deviation_prior_rows,
)


def _generate_flight(t: np.ndarray, inertia_at, L0: np.ndarray):
    """Самосогласованные omega/R с R_k I_k omega_k = L0 на сетке t.

    Шаг ориентации совпадает с `orientations` (среднее omega на шаге),
    поэтому R, восстановленная `orientations(t-t[0], omega)`, совпадает с
    порождённой, а мировой момент постоянен.
    """
    n = len(t)
    inertias = np.stack([inertia_at(tk) for tk in t])
    rotations = np.empty((n, 3, 3))
    rotations[0] = np.eye(3)
    omega = np.empty((n, 3))
    omega[0] = np.linalg.solve(inertias[0], rotations[0].T @ L0)
    for k in range(n - 1):
        dt = float(t[k + 1] - t[k])
        guess = rotations[k] @ Rotation.from_rotvec(
            omega[k] * dt,
        ).as_matrix()
        for _ in range(100):
            next_omega = np.linalg.solve(inertias[k + 1], guess.T @ L0)
            step = 0.5 * (omega[k] + next_omega) * dt
            updated = rotations[k] @ Rotation.from_rotvec(step).as_matrix()
            if np.max(np.abs(updated - guess)) < 1e-14:
                guess = updated
                break
            guess = updated
        rotations[k + 1] = guess
        omega[k + 1] = np.linalg.solve(inertias[k + 1], guess.T @ L0)
    return omega, rotations, inertias


def _inertias() -> tuple[np.ndarray, np.ndarray]:
    I0 = from_components([0.42, 0.33, 0.25, 0.06, -0.03, 0.04])
    I1 = from_components([0.28, 0.38, 0.34, -0.08, 0.05, -0.03])
    return I0, I1


def _check_contract(track: SmoothInertiaTrack, n: int) -> None:
    assert isinstance(track, SmoothInertiaTrack)
    assert track.inertia is not None
    assert track.inertia.shape == (n, 3, 3)
    assert track.ratios.shape == (n, 3)
    assert track.box_sides.shape == (n, 3)
    assert track.axes.shape == (n, 3, 3)
    assert track.valid.shape == (n,)
    assert track.residual.shape == (n,)
    assert track.condition.shape == (n,)
    assert np.all(track.valid)
    assert np.all(np.isfinite(track.inertia))
    assert np.all(np.isfinite(track.box_sides))
    assert np.all(track.box_sides > 0.0)
    assert np.allclose(
        np.prod(track.box_sides, axis=1), 1.0, atol=1e-6,
    )
    assert np.allclose(track.axes, np.eye(3), atol=1e-12)
    assert np.allclose(track.ratios.max(axis=1), 1.0, atol=1e-12)
    assert np.allclose(
        track.inertia, np.swapaxes(track.inertia, 1, 2), atol=1e-12,
    )
    assert np.allclose(
        np.trace(track.inertia, axis1=1, axis2=2), 1.0, atol=1e-12,
    )
    assert np.all(np.isfinite(track.residual))
    assert np.all(track.residual >= 0.0)
    assert np.all(np.isfinite(track.condition))
    diag = track.diagnostics
    for key in (
        "max_box_side_rel", "tensor_rms_rel", "principal_moment_rel",
        "residual_rms", "n_knots", "knot_spacing_s", "deviation_weight",
        "ridge", "n_valid", "n_invalid",
    ):
        assert key in diag
    assert diag["n_knots"] == diag["n_basis"] == diag["n_intervals"] + 3
    assert diag["n_valid"] + diag["n_invalid"] == n


def test_smooth_deviation_prior_matrix_order():
    phi = np.arange(12.0).reshape(4, 3)
    rows = _deviation_prior_rows(phi)
    assert rows.shape == (4 * 5, 3 * 5)
    for n in range(4):
        for p in range(5):
            expected = np.zeros(3 * 5)
            expected[p::5] = phi[n]
            assert np.allclose(rows[n * 5 + p], expected)


def test_smooth_constant_inertia():
    I0, _ = _inertias()
    t = np.arange(801, dtype=float) / 800.0
    L0 = np.array([8.0, -5.0, 6.0])
    omega, rotations, _ = _generate_flight(t, lambda _: I0, L0)
    assert np.max(np.abs(
        rotations - orientations(t - t[0], omega),
    )) < 1e-9

    track = track_inertia_smooth(t, omega, I0)
    _check_contract(track, len(t))
    assert track.diagnostics["n_knots"] == 13
    assert track.diagnostics["knot_spacing_s"] == 0.10
    assert track.diagnostics["deviation_weight"] == DEFAULT_DEVIATION_WEIGHT
    assert track.diagnostics["ridge"] == 1e-6
    assert track.diagnostics["n_valid"] == len(t)
    assert track.diagnostics["n_invalid"] == 0

    rel_err = np.max(np.abs(track.inertia - I0)) / np.linalg.norm(I0)
    assert rel_err < 1e-2, rel_err
    # Опорный тензор нормируется на след 1, масштаб не влияет.
    scaled = track_inertia_smooth(t, omega, 2.0 * I0)
    assert np.allclose(scaled.inertia, track.inertia, atol=1e-12)
    diag = track.diagnostics
    assert diag["tensor_rms_rel"] < 1e-3, diag
    assert diag["max_box_side_rel"] < 1e-3, diag
    assert diag["principal_moment_rel"] < 1e-3, diag
    assert diag["residual_rms"] < 1e-3, diag


def test_smooth_time_varying_inertia():
    I0, I1 = _inertias()
    t = np.arange(801, dtype=float) / 800.0
    duration = float(t[-1] - t[0])
    # Достаточная вращательная возбудимость, чтобы приор отклонения веса по
    # умолчанию не давал заметного смещения на синтетике без шума.
    L0 = 2.5 * np.array([8.0, -5.0, 6.0])

    def inertia_at(tau: float) -> np.ndarray:
        u = tau / duration
        s = u * u * (3.0 - 2.0 * u)
        return I0 + s * (I1 - I0)

    omega, _, truth = _generate_flight(t, inertia_at, L0)
    track = track_inertia_smooth(t, omega, I0)
    _check_contract(track, len(t))
    assert track.inertia is not None

    rms_true = float(np.sqrt(np.mean(np.sum(truth * truth, axis=(1, 2)))))
    rms_err = float(np.sqrt(np.mean(np.sum(
        (track.inertia - truth) ** 2, axis=(1, 2),
    ))))
    rms_ref = float(np.sqrt(np.mean(np.sum(
        (I0 - truth) ** 2, axis=(1, 2),
    ))))
    assert rms_err / rms_true < 1e-2, (rms_err / rms_true, rms_ref / rms_true)
    assert rms_err < 0.1 * rms_ref, (rms_err, rms_ref)

    # Внедиагональные компоненты восстанавливаются вместе с диагональю.
    off_err = np.max(np.abs(
        track.inertia[:, 0, 1] - truth[:, 0, 1],
    ))
    assert off_err < 5e-3, off_err
    rec_moments = np.linalg.eigvalsh(track.inertia)
    true_moments = np.linalg.eigvalsh(truth)
    assert np.max(np.abs(rec_moments - true_moments)) < 1e-2

    diag = track.diagnostics
    assert diag["tensor_rms_rel"] > 0.05, diag
    assert diag["max_box_side_rel"] > 0.1, diag
    assert diag["principal_moment_rel"] > 0.05, diag
    assert diag["residual_rms"] < 1e-3, diag


def test_smooth_invalid_frames_fallback_to_reference():
    I0, _ = _inertias()
    t = np.arange(801, dtype=float) / 800.0
    L0 = np.array([8.0, -5.0, 6.0])
    # Тензор со следом 1, но с отрицательными главными моментами: все кадры
    # должны быть помечены невалидными и заменены опорным тензором.
    I_bad = np.diag([1.5, -0.3, -0.2])
    omega, _, _ = _generate_flight(t, lambda _: I_bad, L0)
    track = track_inertia_smooth(t, omega, I0)
    n = len(t)
    assert track.inertia is not None
    assert not np.any(track.valid)
    assert np.allclose(track.inertia, np.tile(I0, (n, 1, 1)), atol=1e-12)
    assert np.allclose(track.residual, 1.0)
    assert np.allclose(track.condition, 0.0)
    assert np.allclose(track.axes, np.eye(3), atol=1e-12)
    ref_axis = np.diag(I0)
    ref_projected = _project_axis_moments(ref_axis, ref_axis)
    ref_sides = _sides_from_projected(ref_projected)
    ref_ratios = ref_projected / max(float(ref_projected.max()), 1e-30)
    assert np.allclose(track.box_sides, np.tile(ref_sides, (n, 1)))
    assert np.allclose(track.ratios, np.tile(ref_ratios, (n, 1)))
    assert track.diagnostics["residual_rms"] == 1.0
    assert track.diagnostics["n_valid"] == 0
    assert track.diagnostics["n_invalid"] == n
    assert track.diagnostics["deviation_weight"] == DEFAULT_DEVIATION_WEIGHT


def test_smooth_wrapper_and_validation():
    I0, _ = _inertias()
    t = np.arange(801, dtype=float) / 800.0
    L0 = np.array([8.0, -5.0, 6.0])
    omega, _, _ = _generate_flight(t, lambda _: I0, L0)
    body = Body(
        I0,
        sensors=SensorArray(np.eye(3)[None, :, :], np.zeros((1, 3))),
    )
    flight = Flight(
        t,
        omega[None, :, :],
        np.zeros((1, len(t), 3)),
        (0,),
    )
    wrapped = track_flight_inertia_smooth(flight, body)
    direct = track_inertia_smooth(t, omega, I0)
    assert wrapped.inertia is not None and direct.inertia is not None
    assert np.allclose(wrapped.inertia, direct.inertia, atol=1e-12)
    assert wrapped.diagnostics == direct.diagnostics

    for bad_call in (
        lambda: track_inertia_smooth(t[:7], omega[:7], I0),
        lambda: track_inertia_smooth(
            np.zeros(10), np.zeros((10, 3)), I0,
        ),
        lambda: track_inertia_smooth(t, omega, np.zeros((3, 3))),
        lambda: track_inertia_smooth(t, omega, I0, knot_spacing_s=0.0),
        lambda: track_inertia_smooth(t, omega, I0, knot_spacing_s=float("nan")),
        lambda: track_inertia_smooth(t, omega, I0, ridge=-1.0),
        lambda: track_inertia_smooth(t, omega, I0, ridge=float("inf")),
        lambda: track_inertia_smooth(
            t, omega, I0, deviation_weight=-0.01,
        ),
        lambda: track_inertia_smooth(
            t, omega, I0, deviation_weight=float("nan"),
        ),
        lambda: track_inertia_smooth(
            t, omega, I0, deviation_weight=float("inf"),
        ),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid smooth tracking input must fail")


if __name__ == "__main__":
    tests = [
        test_smooth_constant_inertia,
        test_smooth_deviation_prior_matrix_order,
        test_smooth_time_varying_inertia,
        test_smooth_invalid_frames_fallback_to_reference,
        test_smooth_wrapper_and_validation,
    ]
    for test in tests:
        test()
        print("ok", test.__name__)
    print("ALL TESTS PASSED")
