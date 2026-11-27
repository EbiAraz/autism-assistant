"""Compare Models page — submits a background comparison job."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse

from app.core import config
from app.services.comparison_service import run_comparison
from app.services.jobs import job_manager
from app.services.results_service import persian_dataset_ready, resolve_fa_path
from app.templating import templates

router = APIRouter(tags=["compare"])


@router.get("/compare")
def compare_get(request: Request):
    form = {
        "limit": 50,
        "fa_path_choice": "production",
        "fa_custom_path": str(config.PERSIAN_DATASET_PATH),
        "only": list(range(1, len(config.COMPARISON_RUNS) + 1)),
        "skip_existing": False,
    }
    return templates.TemplateResponse(
        request,
        "compare.html",
        {
            "form": form,
            "comparison_runs": config.COMPARISON_RUNS,
            "error": None,
        },
    )


@router.post("/compare")
async def compare_post(request: Request):
    form_data = await request.form()
    limit = int(form_data.get("limit") or 50)
    fa_path_choice = str(form_data.get("fa_path_choice") or "production")
    fa_custom_path = form_data.get("fa_custom_path")
    fa_custom_path = str(fa_custom_path) if fa_custom_path else None
    only_raw = form_data.getlist("only")
    only = [int(x) for x in only_raw if str(x).strip().isdigit()]
    skip_existing = form_data.get("skip_existing") is not None

    form = {
        "limit": limit,
        "fa_path_choice": fa_path_choice,
        "fa_custom_path": fa_custom_path or str(config.PERSIAN_DATASET_PATH),
        "only": only,
        "skip_existing": skip_existing,
    }

    if not only:
        return templates.TemplateResponse(
            request,
            "compare.html",
            {
                "form": form,
                "comparison_runs": config.COMPARISON_RUNS,
                "error": "Select at least one run.",
            },
        )

    fa_path = resolve_fa_path(fa_path_choice, fa_custom_path)
    selected_set = {str(i) for i in only}
    if not persian_dataset_ready(fa_path) and (selected_set & {"4", "5"}):
        return templates.TemplateResponse(
            request,
            "compare.html",
            {
                "form": form,
                "comparison_runs": config.COMPARISON_RUNS,
                "error": (
                    f"Persian dataset not found: `{fa_path}`. "
                    "Runs 4–5 need it. Export + translate first, "
                    "or choose the tiny sample fixture, or run only 1–3."
                ),
            },
        )

    only_str = ",".join(str(i) for i in only)

    def _work(progress_callback=None):
        result = run_comparison(
            limit=limit,
            dataset_path=fa_path,
            only=only_str,
            skip_existing=skip_existing,
            progress_callback=progress_callback,
        )
        result["redirect"] = "/results/comparison"
        return result

    job = job_manager.submit("compare", _work)
    return RedirectResponse(url=f"/jobs/{job.id}", status_code=303)
