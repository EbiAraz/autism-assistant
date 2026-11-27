"""LRU caches for embedding labelers and dataset samples."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from app.models.dataset import Sample, load_samples
from app.models.labeler import SemanticLabeler


@lru_cache(maxsize=8)
def get_labeler(model_key: str, fact_lang: str) -> SemanticLabeler:
    return SemanticLabeler(model_key=model_key, fact_lang=fact_lang)


@lru_cache(maxsize=32)
def get_samples(
    dataset: str,
    limit: int,
    dataset_path: str | None = None,
) -> tuple[Sample, ...]:
    path = Path(dataset_path) if dataset_path else None
    return tuple(load_samples(limit=limit, dataset=dataset, path=path))


def clear_caches() -> None:
    get_labeler.cache_clear()
    get_samples.cache_clear()
