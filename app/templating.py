"""Shared Jinja2 templates and template helpers."""
from __future__ import annotations

from pathlib import Path

import markdown as md
from fastapi.templating import Jinja2Templates

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def render_markdown(text: str | None) -> str:
    if not text:
        return ""
    return md.markdown(text, extensions=["tables", "fenced_code"])


templates.env.globals["render_markdown"] = render_markdown
