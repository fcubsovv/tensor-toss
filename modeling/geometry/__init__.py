"""Geometry conversion, morph interpolation, and 3D box mesh generation."""

from .box_equivalent import inertia_to_box_dims, validate_box_feasibility
from .mesh_builder import build_morphing_box_frames
from .morph_interpolator import interpolate_box_trajectory, reconstruct_tensor_from_box

__all__ = [
    "build_morphing_box_frames",
    "inertia_to_box_dims",
    "interpolate_box_trajectory",
    "reconstruct_tensor_from_box",
    "validate_box_feasibility",
]
