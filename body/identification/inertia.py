"""Форма тензора инерции по свободному полёту.

В инерциальных осях момент импульса сохраняется:
    R(t) I_C omega(t) = L0 = const.
Неизвестный постоянный L0 исключается центрированием по времени.
Оставшаяся однородная система на шесть компонент I_C решается SVD;
общий множитель устраняется нормировкой tr(I_C) = 1.
"""
from __future__ import annotations

import numpy as np

from ..core.kinematics import orientations
from ..core.tensor import INERTIA_BASIS, from_components, to_components

SHAPE_RANK_REL_TOL = 1e-3
CONDITION_FLOOR = 1e-15
MIN_FLIGHT_SAMPLES = 5


def shape_system(t: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Центрированная система R(t) I omega(t) = L0 для одного окна полёта.

    Столбцы отвечают шести компонентам I в базисе INERTIA_BASIS, строки —
    компонентам вектора R(t) (E_a omega(t)).
    """
    R = orientations(t, omega)
    basis_momentum = np.einsum("aij,nj->nai", INERTIA_BASIS, omega)
    columns = np.einsum("nij,naj->nia", R, basis_momentum)
    centered = columns - columns.mean(axis=0)
    return centered.reshape(-1, 6)


def shape_residual(
    t: np.ndarray,
    omega: np.ndarray,
    inertia: np.ndarray,
    *,
    zero: float | None = 1.0,
) -> float | None:
    """Относительная невязка окна против заданного тензора I (tr не важен)."""
    system = shape_system(t, omega)
    norm = float(np.linalg.norm(system))
    if norm <= 0.0:
        return zero
    components = to_components(np.asarray(inertia, float))
    return float(np.linalg.norm(system @ components) / norm)


def identify_shape(
    flights: list[tuple[np.ndarray, np.ndarray]],
    *,
    rank_rel_tol: float = SHAPE_RANK_REL_TOL,
) -> tuple[np.ndarray, dict]:
    """Форма I_C (tr=1) по нескольким окнам полёта."""
    if not flights:
        raise ValueError("at least one flight is required")
    blocks = []
    for t, omega in flights:
        if len(t) < MIN_FLIGHT_SAMPLES:
            raise ValueError("flight has too few samples for shape identification")
        A = shape_system(t, omega)
        norm = float(np.linalg.norm(A))
        if norm == 0.0:
            raise ValueError("flight has no rotational excitation")
        blocks.append(A / norm)
    system = np.vstack(blocks)

    _, s, Vt = np.linalg.svd(system, full_matrices=False)
    components = Vt[-1]
    I = from_components(components)
    trace = float(np.trace(I))
    if trace < 0:
        I = -I
        trace = -trace
    if trace <= 0:
        raise ValueError("inertia shape is degenerate")
    I /= trace

    # s[-1] — нулевое направление общего масштаба; условие — по пяти
    # компонентам формы.
    shape_condition = float(s[0] / max(s[-2], CONDITION_FLOOR))
    shape_residual = float(np.linalg.norm(system @ components)
                           / max(np.linalg.norm(system), CONDITION_FLOOR))
    shape_rank = int(np.sum(s > rank_rel_tol * s[0])) if s[0] > 0 else 0
    diagnostics = {
        "shape_condition": shape_condition,
        "shape_residual": shape_residual,
        "shape_rank": shape_rank,
    }
    return I, diagnostics
