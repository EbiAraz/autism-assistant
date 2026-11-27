"""Job status page and JSON API."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.services.jobs import job_manager
from app.templating import render_markdown, templates

router = APIRouter(tags=["jobs"])


@router.get("/jobs/{job_id}")
def job_page(request: Request, job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    data = job_manager.to_dict(job)
    # Enrich done pipeline jobs with markdown HTML if present on disk via result
    if data.get("result") and data["result"].get("md_path"):
        try:
            from pathlib import Path

            md_text = Path(data["result"]["md_path"]).read_text(encoding="utf-8")
            data["result"]["md_html"] = render_markdown(md_text)
        except Exception:
            pass
    return templates.TemplateResponse(request, "job.html", {"job": data})


@router.get("/api/jobs/{job_id}")
def job_api(job_id: str):
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_manager.to_dict(job)
