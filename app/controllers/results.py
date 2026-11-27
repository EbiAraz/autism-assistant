"""Results browsing controllers."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.core import config
from app.controllers.files import public_file_url
from app.services.results_service import (
    list_single_run_dirs,
    load_comparison_bundle,
    load_run_bundle,
)
from app.templating import render_markdown, templates

router = APIRouter(tags=["results"])


@router.get("/results")
def results_index(request: Request):
    runs = []
    for p in list_single_run_dirs():
        try:
            rel = str(p.relative_to(config.ROOT))
        except ValueError:
            rel = str(p)
        runs.append({"name": p.name if p != config.OUTPUT_DIR else "_root", "relative": rel, "path": p})
    return templates.TemplateResponse(
        request,
        "results.html",
        {"tab": "single", "runs": runs},
    )


@router.get("/results/runs/{name}")
def results_run(request: Request, name: str):
    if name == "_root":
        folder = config.OUTPUT_DIR
    else:
        # Prefer direct child of OUTPUT_DIR
        folder = config.OUTPUT_DIR / name
        if not folder.exists() or not folder.is_dir():
            # Fallback: search listed runs
            match = None
            for p in list_single_run_dirs():
                if p.name == name:
                    match = p
                    break
            if match is None:
                raise HTTPException(status_code=404, detail="Run not found")
            folder = match

    raw = load_run_bundle(folder)
    labeled_columns: list[str] = []
    if raw["labeled_preview"]:
        labeled_columns = list(raw["labeled_preview"][0].keys())

    bundle = {
        "relative": raw["relative"],
        "meta": raw["meta"],
        "report": raw["report"],
        "labeled_preview": raw["labeled_preview"],
        "labeled_columns": labeled_columns,
        "chart_url": public_file_url(raw["chart_path"]),
        "download_url": public_file_url(raw["labeled_path"]),
        "md_html": render_markdown(raw["md_text"]),
    }
    return templates.TemplateResponse(
        request,
        "results_run.html",
        {"name": name, "bundle": bundle},
    )


@router.get("/results/comparison")
def results_comparison(request: Request):
    raw = load_comparison_bundle()
    bundle = None
    if raw:
        table = raw["table"] or []
        columns = list(table[0].keys()) if table else []
        bundle = {
            "table": table,
            "table_columns": columns,
            "chart_url": public_file_url(raw["chart_path"]),
            "md_html": render_markdown(raw["md_text"]),
            "sub_runs": raw["sub_runs"],
        }
    return templates.TemplateResponse(
        request,
        "results_comparison.html",
        {"tab": "compare", "bundle": bundle},
    )
