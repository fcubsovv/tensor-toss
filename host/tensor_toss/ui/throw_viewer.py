"""Self-contained HTML renderer for offline throw-window replay."""
from __future__ import annotations

import json
from pathlib import Path

_TEMPLATE_PATH = Path(__file__).with_name("throw_viewer.html")
_DATA_MARKER = "__THROW_DATA__"


def render_html(payload: dict) -> str:
    """Inject the report/replay payload into the static viewer template."""
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Escape '<' so user-provided labels cannot close the JSON script tag.
    data = data.replace("<", "\\u003c")
    return template.replace(_DATA_MARKER, data)
