"""Unified 3D scene assembly and optional matplotlib / interactive visualization backends."""

from .playback_mpl import (
    render_campaign_adventure_animation,
    render_campaign_overlay,
    render_morph_animation,
)
from .scene_builder import assemble_campaign_scene, assemble_flight_scene
from .viewer_3d import InteractiveBoxViewer

__all__ = [
    "InteractiveBoxViewer",
    "assemble_campaign_scene",
    "assemble_flight_scene",
    "render_campaign_adventure_animation",
    "render_campaign_overlay",
    "render_morph_animation",
]
