"""Pydantic schemas for form and API payloads."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LabelRequest(BaseModel):
    text: str = Field(min_length=1)
    model_key: str = "minilm"
    fact_lang: Literal["en", "fa", "both"] = "both"


class PipelineForm(BaseModel):
    model_key: str = "minilm"
    fact_lang: Literal["en", "fa", "both"] = "en"
    dataset_source: Literal["en", "fa", "sample", "custom"] = "en"
    dataset_path: str | None = None
    limit: int = 100
    out_name: str = "run"


class CompareForm(BaseModel):
    limit: int = 50
    fa_path_choice: Literal["production", "sample", "custom"] = "production"
    fa_custom_path: str | None = None
    only: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5])
    skip_existing: bool = False


class ExportForm(BaseModel):
    limit: int = 500
    out_path: str


class JobStatus(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "done", "error"]
    progress: float = 0.0
    message: str = ""
    result: dict[str, Any] | None = None
    error: str | None = None
