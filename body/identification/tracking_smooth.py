"""Совместная гладкая оценка меняющейся формы тензора инерции I(t).

В отличие от скользящей оценки `tracking.track_inertia_shape` (короткие окна
~0.2 с с мягким тяготением к постоянному общему тензору), здесь форма
ищется сразу по всему окну полёта как гладкая функция времени:

    R(t) I(t) omega(t) = L0 = const.

Внешний момент в свободном полёте отсутствует, поэтому мировой угловой
момент L0 постоянен. Базой служит нормированный `reference_inertia` с
единичным следом (`c_ref = to_components(reference)`); неизвестны гладкие
trace-free отклонения `u(t)` от опоры:

    c = c_ref + T u,   u = [d0, d1, Ixy, Ixz, Iyz],
    diag = diag(c_ref) + [d0, d1, -d0-d1],

где `T` — отображение 5 -> 6 в порядке `INERTIA_BASIS`
(Ixx, Iyy, Izz, Ixy, Ixz, Iyz). След при этом равен 1 тождественно.

Зависимость от времени — кубические B-сплайны по нормированному времени
[0, 1] с зажатыми узлами на концах:

    u(t) = sum_k phi_k(t) U_k,   U — (n_basis, 5),

    n_intervals = max(2, round(duration / knot_spacing_s)),
    n_basis = n_intervals + 3.

Уравнения R_n (A(omega_n)(c_ref + T u(t_n))) - L0 = 0 записываются
совместно для всех кадров. Кроме того, действует покоординатный по кадрам
приор амплитуды отклонения `weight * sum_n ||u(t_n)||^2` (weight =
`deviation_weight`), тянущий форму к опоре без жёсткой постоянной формы, и
крошечная ridge-стабилизация коэффициентов и L0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline

from ..core.flight import Flight
from ..core.kinematics import orientations
from ..core.tensor import INERTIA_BASIS, to_components
from .motion import body_kinematics
from .tracking import _project_axis_moments, _sides_from_projected

MIN_SMOOTH_SAMPLES = 8
DEFAULT_KNOT_SPACING_S = 0.10
DEFAULT_DEVIATION_WEIGHT = 0.02
DEFAULT_RIDGE = 1e-6
B_SPLINE_DEGREE = 3

# c = c_ref + TRACE_FREE_MAP @ u; порядок c — как в INERTIA_BASIS.
TRACE_FREE_MAP = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [-1.0, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0],
])


@dataclass(frozen=True)
class SmoothInertiaTrack:
    """Гладкая совместная оценка I(t)/tr(I) по всему окну полёта.

    Поля совпадают по смыслу с `InertiaTrack`:
    `t` — времена кадров; `ratios` — отношения спроецированной диагонали
    I_B к максимуму; `axes` — единичная матрица (фиксированные оси B);
    `box_sides` — стороны бокса единичного объёма вдоль осей B; `valid` —
    признак симметричного положительно определённого кадра (невалидные
    заполнены ближайшим валидным, кроме самого флага); `residual` —
    относительная невязка мирового момента; `condition` — глобальное число
    обусловленности расширенной матрицы МНК, повторённое по кадрам;
    `inertia` — симметричный тензор I/tr(I) в B (след 1).

    `diagnostics` содержит статистику изменения формы по валидным кадрам:
    `max_box_side_rel` — максимум по трём сторонам (max-min)/mean;
    `tensor_rms_rel` = RMS(I - mean I)/RMS(I) по элементам;
    `principal_moment_rel` — максимальный размах главных моментов,
    делённый на средний главный момент; `residual_rms` — RMS невязки;
    `n_knots` (он же `n_basis`) — число базисных функций сплайна;
    `knot_spacing_s`, `deviation_weight`, `ridge` — параметры решателя;
    а также `n_intervals`, `n_samples`, `n_valid`, `n_invalid`,
    `duration_s`, `condition_global`.
    """

    t: np.ndarray
    ratios: np.ndarray
    axes: np.ndarray
    box_sides: np.ndarray
    valid: np.ndarray
    residual: np.ndarray
    condition: np.ndarray
    inertia: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)


def _normalize_reference(reference_inertia: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference_inertia, float)
    if reference.shape != (3, 3):
        raise ValueError("reference_inertia must be (3, 3)")
    if not np.all(np.isfinite(reference)):
        raise ValueError("reference_inertia must be finite")
    reference = 0.5 * (reference + reference.T)
    ref_trace = float(np.trace(reference))
    if ref_trace < 0.0:
        reference = -reference
        ref_trace = -ref_trace
    if ref_trace <= 0.0:
        raise ValueError("reference inertia must have positive trace")
    return reference / ref_trace


def _deviation_prior_rows(phi: np.ndarray) -> np.ndarray:
    """Матрица (Phi ⊗ I5): строки (n, p) -> коэффициенты (k, p) для u_n,p."""
    return np.kron(phi, np.eye(5))


def _fallback_track(
    t: np.ndarray,
    reference: np.ndarray,
    n_basis: int,
    n_intervals: int,
    knot_spacing_s: float,
    deviation_weight: float,
    ridge: float,
    condition_global: float,
) -> SmoothInertiaTrack:
    n = len(t)
    ref_axis = np.diag(reference).copy()
    ref_projected = _project_axis_moments(ref_axis, ref_axis)
    ref_sides = _sides_from_projected(ref_projected)
    ref_ratios = ref_projected / max(float(ref_projected.max()), 1e-30)
    diagnostics = {
        "max_box_side_rel": 0.0,
        "tensor_rms_rel": 0.0,
        "principal_moment_rel": 0.0,
        "residual_rms": 1.0,
        "n_knots": int(n_basis),
        "n_basis": int(n_basis),
        "n_intervals": int(n_intervals),
        "knot_spacing_s": float(knot_spacing_s),
        "deviation_weight": float(deviation_weight),
        "ridge": float(ridge),
        "n_samples": int(n),
        "n_valid": 0,
        "n_invalid": int(n),
        "duration_s": float(t[-1] - t[0]),
        "condition_global": float(condition_global),
    }
    return SmoothInertiaTrack(
        t=t.copy(),
        ratios=np.tile(ref_ratios, (n, 1)),
        axes=np.tile(np.eye(3), (n, 1, 1)),
        box_sides=np.tile(ref_sides, (n, 1)),
        valid=np.zeros(n, dtype=bool),
        residual=np.ones(n),
        condition=np.zeros(n),
        inertia=np.tile(reference, (n, 1, 1)),
        diagnostics=diagnostics,
    )


def track_inertia_smooth(
    t: np.ndarray,
    omega: np.ndarray,
    reference_inertia: np.ndarray,
    *,
    knot_spacing_s: float = DEFAULT_KNOT_SPACING_S,
    deviation_weight: float = DEFAULT_DEVIATION_WEIGHT,
    ridge: float = DEFAULT_RIDGE,
) -> SmoothInertiaTrack:
    """Совместная гладкая форма I(t) по всему окну относительно опоры.

    Нормированный `reference_inertia` — базовая форма (`c_ref`), а
    неизвестные — гладкие trace-free отклонения `u(t)` от неё; сплайн
    кубический, с зажатыми узлами на всём окне, шаг `knot_spacing_s` ≈ 0.10 с.
    `deviation_weight` (по умолчанию 0.02) — приор амплитуды покадрового
    отклонения `weight * sum_n ||u(t_n)||^2`: он лишь стабилизирует оценку и
    тянет её к опоре, но, в отличие от жёсткого постоянного приора
    скользящего метода, допускает гладкое изменение формы. `ridge` ≈ 1e-6 —
    дополнительная малая стабилизация коэффициентов сплайна и L0.

    Ограничения: предполагается постоянный мировой угловой момент L0 (нет
    внешних моментов и внутреннего углового момента, например вращающихся
    частей); свободный полёт даёт только форму tr(I)=1; для разделения всех
    компонент нужна вращательная возбудимость по нескольким осям.
    """
    t = np.asarray(t, float)
    omega = np.asarray(omega, float)
    if t.ndim != 1 or omega.shape != (len(t), 3):
        raise ValueError("t and omega shapes are invalid")
    if len(t) < MIN_SMOOTH_SAMPLES:
        raise ValueError("at least 8 samples are required for inertia tracking")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(omega)):
        raise ValueError("t and omega must be finite")
    if not np.isfinite(knot_spacing_s) or knot_spacing_s <= 0.0:
        raise ValueError("knot_spacing_s must be positive and finite")
    if not np.isfinite(deviation_weight) or deviation_weight < 0.0:
        raise ValueError("deviation_weight must be finite and non-negative")
    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError("ridge must be finite and non-negative")
    reference = _normalize_reference(reference_inertia)

    duration = float(t[-1] - t[0])
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("time span must have positive duration")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("t must be strictly increasing")

    n = len(t)
    n_intervals = max(2, int(round(duration / knot_spacing_s)))
    degree = B_SPLINE_DEGREE
    n_basis = n_intervals + degree
    interior = np.linspace(0.0, 1.0, n_intervals + 1)[1:-1]
    knots = np.concatenate([
        np.zeros(degree + 1), interior, np.ones(degree + 1),
    ])
    normalized = (t - t[0]) / duration
    phi = BSpline.design_matrix(
        normalized, knots, degree, extrapolate=False,
    ).toarray()

    c_ref = to_components(reference)
    rotations = orientations(t - t[0], omega)
    basis_momentum = np.einsum("aij,nj->nai", INERTIA_BASIS, omega)
    columns = np.einsum("nij,naj->nia", rotations, basis_momentum)
    data_blocks = columns @ TRACE_FREE_MAP  # (n, 3, 5)
    data_u = np.einsum(
        "nk,naj->nakj", phi, data_blocks,
    ).reshape(n, 3, n_basis * 5).reshape(3 * n, n_basis * 5)
    l0_block = np.tile(-np.eye(3), (n, 1))
    rows = np.hstack([data_u, l0_block])
    rhs = -np.einsum(
        "nia,a->ni", columns, c_ref,
    ).reshape(3 * n)

    n_unknowns = 5 * n_basis + 3
    blocks = [rows]
    rhs_blocks = [rhs]
    if deviation_weight > 0.0:
        deviation_rows = (
            math.sqrt(deviation_weight) * _deviation_prior_rows(phi)
        )
        blocks.append(np.hstack([
            deviation_rows, np.zeros((deviation_rows.shape[0], 3)),
        ]))
        rhs_blocks.append(np.zeros(deviation_rows.shape[0]))
    if ridge > 0.0:
        blocks.append(math.sqrt(ridge) * np.eye(n_unknowns))
        rhs_blocks.append(np.zeros(n_unknowns))
    augmented = np.vstack(blocks)
    augmented_rhs = np.concatenate(rhs_blocks)
    try:
        solution, _, _, singular = np.linalg.lstsq(
            augmented, augmented_rhs, rcond=None,
        )
    except np.linalg.LinAlgError as exc:
        raise ValueError("smooth inertia least-squares solve failed") from exc
    if not np.all(np.isfinite(solution)):
        raise ValueError("smooth inertia solution is not finite")
    if len(singular) > 0 and singular[-1] > 0.0:
        condition_global = float(singular[0] / singular[-1])
        if not np.isfinite(condition_global):
            condition_global = 0.0
    else:
        condition_global = 0.0

    U = solution[:5 * n_basis].reshape(n_basis, 5)
    L0 = solution[5 * n_basis:]
    u = phi @ U
    components = c_ref[None, :] + u @ TRACE_FREE_MAP.T
    inertias = np.einsum("na,aij->nij", components, INERTIA_BASIS)
    inertias = 0.5 * (inertias + np.swapaxes(inertias, 1, 2))
    traces = np.einsum("nii->n", inertias)
    positive_trace = np.isfinite(traces) & (traces > 0.0)
    inertias[positive_trace] /= traces[positive_trace, None, None]

    finite_mask = np.all(np.isfinite(inertias), axis=(1, 2))
    eigenvalues = np.full((n, 3), np.nan)
    if finite_mask.any():
        eigenvalues[finite_mask] = np.linalg.eigvalsh(inertias[finite_mask])
    valid = finite_mask & (eigenvalues[:, 0] > 0.0)

    ref_eigenvalues = np.linalg.eigvalsh(reference)
    tau = float(np.exp(np.mean(np.log(np.maximum(ref_eigenvalues, 1e-12)))))
    body_momentum = np.einsum("nij,nj->ni", inertias, omega)
    world_momentum = np.einsum("nij,nj->ni", rotations, body_momentum)
    norm_body = np.linalg.norm(body_momentum, axis=1)
    residual = np.ones(n)
    residual_ok = (
        finite_mask
        & np.all(np.isfinite(world_momentum), axis=1)
        & np.isfinite(norm_body)
    )
    mismatch = np.linalg.norm(world_momentum - L0[None, :], axis=1)
    residual[residual_ok] = mismatch[residual_ok] / np.maximum(
        tau * norm_body[residual_ok], 1e-12,
    )
    condition = np.zeros(n)

    ref_axis = np.diag(reference).copy()
    ref_projected = _project_axis_moments(ref_axis, ref_axis)
    ref_sides = _sides_from_projected(ref_projected)
    ref_ratios = ref_projected / max(float(ref_projected.max()), 1e-30)
    ratios = np.tile(ref_ratios, (n, 1))
    sides = np.tile(ref_sides, (n, 1))
    axes = np.tile(np.eye(3), (n, 1, 1))

    for k in np.flatnonzero(valid):
        projected = _project_axis_moments(np.diag(inertias[k]), ref_axis)
        if not np.all(np.isfinite(projected)) or np.any(projected <= 0.0):
            valid[k] = False
            continue
        ratios[k] = projected / max(float(projected.max()), 1e-30)
        sides[k] = _sides_from_projected(projected)
        axes[k] = np.eye(3)
        condition[k] = condition_global

    if not valid.any():
        return _fallback_track(
            t, reference, n_basis, n_intervals,
            knot_spacing_s, deviation_weight, ridge, condition_global,
        )

    valid_indices = np.flatnonzero(valid)
    for k in np.flatnonzero(~valid):
        nearest = valid_indices[np.argmin(np.abs(valid_indices - k))]
        ratios[k] = ratios[nearest]
        sides[k] = sides[nearest]
        axes[k] = axes[nearest]
        inertias[k] = inertias[nearest]
        residual[k] = residual[nearest]
        condition[k] = condition[nearest]

    inertias_valid = inertias[valid]
    mean_inertia = inertias_valid.mean(axis=0)
    rms_inertia = float(
        np.sqrt(np.mean(np.sum(inertias_valid * inertias_valid, axis=(1, 2)))),
    )
    rms_delta = float(
        np.sqrt(np.mean(np.sum(
            (inertias_valid - mean_inertia) ** 2, axis=(1, 2),
        ))),
    )
    tensor_rms_rel = rms_delta / max(rms_inertia, 1e-30)
    moments = np.linalg.eigvalsh(inertias_valid)
    ranges = moments.max(axis=0) - moments.min(axis=0)
    principal_moment_rel = float(
        np.max(ranges) / max(float(np.mean(moments)), 1e-30),
    )
    sides_valid = sides[valid]
    side_mean = sides_valid.mean(axis=0)
    side_range = sides_valid.max(axis=0) - sides_valid.min(axis=0)
    max_box_side_rel = float(
        np.max(side_range / np.maximum(side_mean, 1e-30)),
    )
    residual_rms = float(np.sqrt(np.mean(residual[valid] ** 2)))

    diagnostics = {
        "max_box_side_rel": max_box_side_rel,
        "tensor_rms_rel": tensor_rms_rel,
        "principal_moment_rel": principal_moment_rel,
        "residual_rms": residual_rms,
        "n_knots": int(n_basis),
        "n_basis": int(n_basis),
        "n_intervals": int(n_intervals),
        "knot_spacing_s": float(knot_spacing_s),
        "deviation_weight": float(deviation_weight),
        "ridge": float(ridge),
        "n_samples": int(n),
        "n_valid": int(valid.sum()),
        "n_invalid": int(n - int(valid.sum())),
        "duration_s": duration,
        "condition_global": float(condition_global),
    }
    return SmoothInertiaTrack(
        t=t.copy(),
        ratios=ratios,
        axes=axes,
        box_sides=sides,
        valid=valid,
        residual=residual,
        condition=condition,
        inertia=inertias,
        diagnostics=diagnostics,
    )


def track_flight_inertia_smooth(
    flight: Flight,
    body,
    gyro_bias: np.ndarray | None = None,
    *,
    knot_spacing_s: float = DEFAULT_KNOT_SPACING_S,
    deviation_weight: float = DEFAULT_DEVIATION_WEIGHT,
    ridge: float = DEFAULT_RIDGE,
) -> SmoothInertiaTrack:
    """Удобная обёртка: Flight окна -> omega_B -> гладкая совместная форма."""
    omega, _ = body_kinematics(flight, body, gyro_bias)
    return track_inertia_smooth(
        flight.t, omega, body.inertia,
        knot_spacing_s=knot_spacing_s,
        deviation_weight=deviation_weight,
        ridge=ridge,
    )
