"""Single-configuration labeling + gap analysis orchestrator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.core import config
from app.models.dataset import load_samples
from app.models.gap_report import run as run_gap_analysis
from app.models.labeler import SemanticLabeler, resolve_model


def run_pipeline(
    limit: int | None = None,
    model_key: str = config.EMBED_MODEL_KEY,
    fact_lang: str = config.FACT_LANG,
    dataset: str = "en",
    dataset_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    run_meta: dict | None = None,
) -> dict:
    """Run one full configuration; return the gap analysis report."""
    if limit is None:
        limit = config.SAMPLE_LIMIT
    if limit is not None and limit <= 0:
        limit = None

    out_dir = Path(output_dir) if output_dir else config.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    labeled_path = out_dir / "labeled.csv"
    scores_path = out_dir / "scores.npy"
    meta_path = out_dir / "run_meta.json"

    model_key, model_name, prefix = resolve_model(model_key=model_key)
    meta = {
        "model_key": model_key,
        "model_name": model_name,
        "prefix": prefix,
        "fact_lang": fact_lang,
        "dataset": dataset,
        "dataset_path": str(dataset_path) if dataset_path else None,
        "limit": limit,
        **(run_meta or {}),
    }

    samples = load_samples(limit=limit, dataset=dataset, path=dataset_path)
    if not samples:
        raise RuntimeError("No samples loaded.")

    texts = [s.text for s in samples]

    labeler = SemanticLabeler(model_key=model_key, fact_lang=fact_lang)
    embs = labeler.embed_samples(texts)
    scores = labeler.score_samples(embs)
    results = labeler.assign_labels(scores)

    rows = []
    for s, r in zip(samples, results):
        rows.append(
            {
                "idx": s.idx,
                "text": s.text,
                "top_label": r["top_label"],
                "top_score": r["top_score"],
                "labels": "|".join(r["labels"]),
                "confident": r["confident"],
                **{f"score_{k}": r["score_vector"][k] for k in r["score_vector"]},
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(labeled_path, index=False, encoding="utf-8-sig")
    np.save(scores_path, scores)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pipeline] Labeled data saved -> {labeled_path}")
    print(f"[pipeline] Score matrix saved -> {scores_path} (shape={scores.shape})")

    report = run_gap_analysis(df, scores, output_dir=out_dir, run_meta=meta)

    print("\n" + "=" * 60)
    print("SUMMARY / خلاصه")
    print("=" * 60)
    print(f"Model: {model_name} | fact_lang={fact_lang} | dataset={dataset}")
    print(
        f"Samples: {report['n_samples']} | "
        f"Confident: {report['n_confident']} ({report['confident_rate']:.1%})"
    )
    from app.models.facts import CATEGORY_KEYS

    print("\nCategory distribution (top-1):")
    for c in CATEGORY_KEYS:
        d = report["per_category"][c]
        print(
            f"  {c}. {d['title']:32s} count={d['count']:5d} "
            f"share={d['share']:.1%} mean={d['mean_score']}"
        )
    print(f"\nWeak  → Strong: {' > '.join(report['ranking_weak_to_strong'])}")
    print(f"\nOutputs: {out_dir}")
    return report
