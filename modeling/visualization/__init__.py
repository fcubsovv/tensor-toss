"""Unified 3D scene assembly and optional matplotlib / interactive visualization backends.

Exports are lazy (PEP 562) so importing a light submodule such as
``modeling.visualization.throw_replay`` does not pull in the legacy
``scene_builder`` / ``playback_mpl`` stack or simulation/estimation/ingest.
"""
from importlib import import_module

_EXPORTS = {
    "InteractiveBoxViewer": ("viewer_3d", "InteractiveBoxViewer"),
    "ReplayWindowScene": ("throw_replay", "ReplayWindowScene"),
    "SensorPose": ("throw_replay", "SensorPose"),
    "assemble_campaign_scene": ("scene_builder", "assemble_campaign_scene"),
    "assemble_flight_scene": ("scene_builder", "assemble_flight_scene"),
    "build_replay_scene": ("throw_replay", "build_replay_scene"),
    "default_window_index": ("throw_replay", "default_window_index"),
    "list_replay_windows": ("throw_replay", "list_replay_windows"),
    "render_campaign_adventure_animation": (
        "playback_mpl",
        "render_campaign_adventure_animation",
    ),
    "render_campaign_overlay": ("playback_mpl", "render_campaign_overlay"),
    "render_full_stream_animation": (
        "playback_mpl",
        "render_full_stream_animation",
    ),
    "render_morph_animation": ("playback_mpl", "render_morph_animation"),
    "render_throw_replay": ("throw_replay", "render_throw_replay"),
    "save_throw_still": ("throw_replay", "save_throw_still"),
}

__all__ = [
    "InteractiveBoxViewer",
    "ReplayWindowScene",
    "SensorPose",
    "assemble_campaign_scene",
    "assemble_flight_scene",
    "build_replay_scene",
    "default_window_index",
    "list_replay_windows",
    "render_campaign_adventure_animation",
    "render_campaign_overlay",
    "render_full_stream_animation",
    "render_morph_animation",
    "render_throw_replay",
    "save_throw_still",
]


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}",
        ) from None
    module = import_module(f".{module_name}", __name__)
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
