"""Home page controller."""
from __future__ import annotations

from fastapi import APIRouter, Request

from app.core import config
from app.models.facts import category_titles_bilingual
from app.services.results_service import persian_dataset_ready
from app.templating import templates

router = APIRouter(tags=["home"])


@router.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request,
        "home.html",
        {
            "defaults": {
                "model_key": config.EMBED_MODEL_KEY,
                "model_name": config.EMBED_MODEL_NAME,
                "threshold": config.LABEL_THRESHOLD,
                "output_dir": str(config.OUTPUT_DIR),
                "fa_ready": persian_dataset_ready(),
            },
            "titles": category_titles_bilingual(),
        },
    )
