"""Run Pipeline page — submits a background job."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Form, Request
from fastapi.responses import RedirectResponse

from app.core import config
from app.services.jobs import job_manager
from app.services.pipeline_service import run_pipeline
from app.services.results_service import persian_dataset_ready, resolve_dataset_selection
from app.templating import templates

router = APIRouter(tags=["pipeline"])


def _default_out_name(model_key: str, fact_lang: str, dataset: str, path: str | None) -> str:
    stem = Path(path or dataset).stem
    return f"{model_key}_{fact_lang}_{stem}"


@router.get("/pipeline")
def pipeline_get(request: Request):
    model_key = config.EMBED_MODEL_KEY
    fact_lang = "en"
    dataset_source = "en"
    dataset, path = resolve_dataset_selection(dataset_source, None)
    out_name = _default_out_name(model_key, fact_lang, dataset, path)
    out_dir = config.OUTPUT_DIR / out_name
    form = {
        "model_key": model_key,
        "fact_lang": fact_lang,
        "dataset_source": dataset_source,
        "dataset_path": str(config.PERSIAN_DATASET_PATH),
        "limit": 100,
        "out_name": out_name,
    }
    warning = None
    if dataset != "en" and path and not persian_dataset_ready(path):
        warning = (
            f"Persian dataset missing: `{path}`. "
            "Use Translate / Export or pick the tiny sample fixture."
        )
    return templates.TemplateResponse(
        request,
        "pipeline.html",
        {
            "form": form,
            "embed_models": config.EMBED_MODELS,
            "out_dir": str(out_dir),
            "warning": warning,
            "error": None,
        },
    )


@router.post("/pipeline")
def pipeline_post(
    request: Request,
    model_key: str = Form(config.EMBED_MODEL_KEY),
    fact_lang: str = Form("en"),
    dataset_source: str = Form("en"),
    dataset_path: str | None = Form(None),
    limit: int = Form(100),
    out_name: str = Form("run"),
):
    dataset, path = resolve_dataset_selection(dataset_source, dataset_path)
    out_name = (out_name or "").strip() or _default_out_name(
        model_key, fact_lang, dataset, path
    )
    out_dir = config.OUTPUT_DIR / out_name

    warning = None
    if dataset != "en" and path and not persian_dataset_ready(path):
        warning = (
            f"Persian dataset missing: `{path}`. "
            "Use Translate / Export or pick the tiny sample fixture."
        )
        form = {
            "model_key": model_key,
            "fact_lang": fact_lang,
            "dataset_source": dataset_source,
            "dataset_path": dataset_path or str(config.PERSIAN_DATASET_PATH),
            "limit": limit,
            "out_name": out_name,
        }
        return templates.TemplateResponse(
            request,
            "pipeline.html",
            {
                "form": form,
                "embed_models": config.EMBED_MODELS,
                "out_dir": str(out_dir),
                "warning": warning,
                "error": None,
            },
        )

    def _work(**_kwargs):
        report = run_pipeline(
            limit=int(limit),
            model_key=model_key,
            fact_lang=fact_lang,
            dataset=dataset if dataset == "en" else "fa",
            dataset_path=path,
            output_dir=out_dir,
            run_meta={"source": "fastapi"},
        )
        return {
            "report": report,
            "output_dir": str(out_dir),
            "redirect": f"/results/runs/{out_name}",
        }

    job = job_manager.submit("pipeline", _work)
    return RedirectResponse(url=f"/jobs/{job.id}", status_code=303)
