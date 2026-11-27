"""Export English MentalChat16K records for Persian translation."""
from __future__ import annotations

import json
from pathlib import Path

from app.core import config
from app.models.dataset import load_samples_en


def export_for_translation(
    limit: int | None = None,
    out_path: str | Path | None = None,
) -> dict:
    """Write EN records as JSONL. Returns count and output path."""
    if limit is None:
        limit = config.SAMPLE_LIMIT
    if limit is not None and limit <= 0:
        limit = None

    path = Path(out_path) if out_path else (
        config.DATA_DIR / "mentalchat16k_en_for_translation.jsonl"
    )
    samples = load_samples_en(limit=limit)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for s in samples:
            rec = {"idx": s.idx, "text": s.text, **s.meta}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"count": len(samples), "path": str(path)}
