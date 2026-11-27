"""Safe file serving restricted to OUTPUT_DIR and DATA_DIR."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.core import config

router = APIRouter(tags=["files"])


def _allowed_roots() -> list[Path]:
    return [config.OUTPUT_DIR.resolve(), config.DATA_DIR.resolve()]


def resolve_safe_path(rel: str) -> Path:
    """Resolve a relative path under OUTPUT_DIR or DATA_DIR; reject traversal."""
    raw = Path(rel)
    # Disallow absolute / drive-rooted paths from clients
    if raw.is_absolute() or ".." in raw.parts:
        raise HTTPException(status_code=400, detail="Invalid path")

    candidates = [
        (config.OUTPUT_DIR / rel).resolve(),
        (config.DATA_DIR / rel).resolve(),
    ]
    for candidate in candidates:
        for root in _allowed_roots():
            try:
                candidate.relative_to(root)
            except ValueError:
                continue
            if candidate.exists() and candidate.is_file():
                return candidate
    raise HTTPException(status_code=404, detail="File not found")


def public_file_url(path: Path | None) -> str | None:
    """Build a /files/... URL for a path under OUTPUT_DIR or DATA_DIR."""
    if path is None:
        return None
    path = Path(path).resolve()
    for root, prefix in (
        (config.OUTPUT_DIR.resolve(), "outputs"),
        (config.DATA_DIR.resolve(), "data"),
    ):
        try:
            rel = path.relative_to(root)
            return f"/files/{prefix}/{rel.as_posix()}"
        except ValueError:
            continue
    return None


@router.get("/files/{file_path:path}")
def serve_file(file_path: str):
    # Accept URLs like /files/outputs/foo/bar.csv or /files/data/x.jsonl
    # Strip the outputs/ or data/ prefix for resolve_safe_path.
    parts = Path(file_path).parts
    if not parts:
        raise HTTPException(status_code=400, detail="Invalid path")
    if parts[0] in {"outputs", "data"}:
        rel = Path(*parts[1:]).as_posix() if len(parts) > 1 else ""
    else:
        rel = file_path
    if not rel:
        raise HTTPException(status_code=400, detail="Invalid path")
    path = resolve_safe_path(rel)
    return FileResponse(path)
