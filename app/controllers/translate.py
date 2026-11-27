"""Translate / Export page controller."""
from __future__ import annotations

from fastapi import APIRouter, Form, Request

from app.core import config
from app.services.export_service import export_for_translation
from app.services.results_service import persian_dataset_ready
from app.templating import templates

router = APIRouter(tags=["translate"])


def _page_context(
    *,
    limit: int = 500,
    out_path: str | None = None,
    message: str | None = None,
    error: str | None = None,
) -> dict:
    prompt_path = config.PROMPTS_DIR / "semantic_persian_translation.txt"
    prompt_text = (
        prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else None
    )
    sample = config.ROOT / "tests" / "fixtures" / "mentalchat16k_fa.sample.jsonl"
    return {
        "prompt_path": str(prompt_path),
        "prompt_text": prompt_text,
        "limit": limit,
        "out_path": out_path
        or str(config.DATA_DIR / "mentalchat16k_en_for_translation.jsonl"),
        "persian_path": str(config.PERSIAN_DATASET_PATH),
        "fa_ready": persian_dataset_ready(),
        "sample_fixture": str(sample) if sample.exists() else None,
        "message": message,
        "error": error,
    }


@router.get("/translate")
def translate_get(request: Request):
    return templates.TemplateResponse(
        request, "translate.html", _page_context()
    )


@router.post("/translate/export")
def translate_export(
    request: Request,
    limit: int = Form(500),
    out_path: str = Form(...),
):
    try:
        result = export_for_translation(limit=int(limit), out_path=out_path)
        message = f"Wrote {result['count']} records → `{result['path']}`"
        return templates.TemplateResponse(
            request,
            "translate.html",
            _page_context(limit=limit, out_path=out_path, message=message),
        )
    except Exception as e:
        return templates.TemplateResponse(
            request,
            "translate.html",
            _page_context(limit=limit, out_path=out_path, error=str(e)),
            status_code=500,
        )
