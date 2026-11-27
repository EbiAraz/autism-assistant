"""FastAPI application factory for the Autism Assistant MVC UI."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.controllers import (
    compare,
    files,
    home,
    jobs,
    pipeline,
    quick_label,
    results,
    translate,
)


def create_app() -> FastAPI:
    app = FastAPI(title="Autism Assistant", version="2.0.0")

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    app.include_router(home.router)
    app.include_router(quick_label.router)
    app.include_router(pipeline.router)
    app.include_router(compare.router)
    app.include_router(results.router)
    app.include_router(translate.router)
    app.include_router(jobs.router)
    app.include_router(files.router)

    return app


app = create_app()
