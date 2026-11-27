"""Quick Label page — interactive single-text scoring."""
from __future__ import annotations

from fastapi import APIRouter, Form, Request

from app.core import config
from app.models.facts import CATEGORIES
from app.services.labeler_cache import get_labeler, get_samples
from app.services.results_service import resolve_dataset_selection
from app.templating import templates

router = APIRouter(tags=["quick-label"])


def _score_rows(score_vector: dict[str, float]) -> list[dict]:
    rows = []
    for cat, score in sorted(score_vector.items(), key=lambda x: x[1], reverse=True):
        title = CATEGORIES.get(cat, {}).get("title_en", cat)
        rows.append({"Category": cat, "Title": title, "Score": float(score)})
    return rows


def _sample_previews(samples) -> list[dict]:
    out = []
    for s in samples:
        preview = s.text[:100].replace("\n", " ") + ("…" if len(s.text) > 100 else "")
        out.append({"idx": s.idx, "text": s.text, "preview": preview, "meta": s.meta})
    return out


@router.get("/quick-label")
def quick_label_get(request: Request):
    form = {
        "model_key": config.EMBED_MODEL_KEY,
        "fact_lang": "both",
        "dataset_source": "en",
        "dataset_path": str(config.PERSIAN_DATASET_PATH),
        "limit": 50,
        "use_samples": True,
        "sample_idx": 0,
        "text": "",
    }
    samples = []
    warning = None
    error = None
    try:
        dataset, path = resolve_dataset_selection("en", None)
        raw = get_samples(dataset, 50, path)
        samples = _sample_previews(raw)
        if samples:
            form["text"] = samples[0]["text"]
    except Exception as e:
        warning = str(e)

    return templates.TemplateResponse(
        request,
        "quick_label.html",
        {
            "form": form,
            "embed_models": config.EMBED_MODELS,
            "samples": samples,
            "result": None,
            "score_rows": [],
            "categories": CATEGORIES,
            "sample_meta": None,
            "error": error,
            "warning": warning,
        },
    )


@router.post("/quick-label")
def quick_label_post(
    request: Request,
    model_key: str = Form(config.EMBED_MODEL_KEY),
    fact_lang: str = Form("both"),
    dataset_source: str = Form("en"),
    dataset_path: str | None = Form(None),
    limit: int = Form(50),
    use_samples: str | None = Form(None),
    sample_idx: int = Form(0),
    text: str = Form(""),
):
    use_samples_flag = use_samples is not None
    form = {
        "model_key": model_key,
        "fact_lang": fact_lang,
        "dataset_source": dataset_source,
        "dataset_path": dataset_path or str(config.PERSIAN_DATASET_PATH),
        "limit": limit,
        "use_samples": use_samples_flag,
        "sample_idx": sample_idx,
        "text": text,
    }

    samples = []
    sample_meta = None
    warning = None
    error = None
    result = None
    score_rows: list[dict] = []

    dataset, path = resolve_dataset_selection(dataset_source, dataset_path)
    try:
        raw = get_samples(dataset, int(limit) or 50, path)
        samples = _sample_previews(raw)
    except FileNotFoundError as e:
        warning = str(e)
    except Exception as e:
        error = f"Dataset load failed: {e}"

    if not text.strip():
        warning = (warning + " " if warning else "") + "Enter or select text first."
    else:
        try:
            labeler = get_labeler(model_key, fact_lang)
            emb = labeler.embed_samples([text])
            scores = labeler.score_samples(emb)
            result = labeler.assign_labels(scores)[0]
            score_rows = _score_rows(result["score_vector"])
            if use_samples_flag and samples and 0 <= sample_idx < len(samples):
                sample_meta = samples[sample_idx]["meta"]
        except Exception as e:
            error = f"Could not analyze: {e}"

    return templates.TemplateResponse(
        request,
        "quick_label.html",
        {
            "form": form,
            "embed_models": config.EMBED_MODELS,
            "samples": samples,
            "result": result,
            "score_rows": score_rows,
            "categories": CATEGORIES,
            "sample_meta": sample_meta,
            "error": error,
            "warning": warning,
        },
    )
