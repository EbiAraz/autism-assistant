"""Five-way embedding comparison orchestration."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from app.core import config
from app.models.comparison import (
    build_comparison_table,
    plot_comparison,
    render_comparison_markdown,
    selected_runs,
    summarize_run,
)
from app.services.pipeline_service import run_pipeline

ProgressCallback = Callable[[float, str], None]


def run_comparison(
    limit: int | None = None,
    dataset_path: str | Path | None = None,
    only: str | None = None,
    skip_existing: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> dict:
    """Run selected comparison configs and write aggregate reports.

    Returns a dict with ``summaries``, ``table_records``, and output paths.
    """
    if limit is None:
        limit = config.SAMPLE_LIMIT

    runs = selected_runs(only)
    fa_path = Path(dataset_path) if dataset_path else config.PERSIAN_DATASET_PATH
    needs_fa = any(r["dataset"] == "fa" for r in runs)
    if needs_fa and not fa_path.exists():
        raise FileNotFoundError(
            f"Persian dataset missing: {fa_path}. "
            "Runs 4–5 need it. Export + translate first, "
            "or choose the tiny sample fixture, or run only 1–3."
        )

    config.COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    per_run_reports: list[dict] = []

    for i, run_cfg in enumerate(runs):
        if progress_callback:
            progress_callback(
                i / max(len(runs), 1),
                f"Running {run_cfg['id']} ({run_cfg['title']})",
            )
        run_dir = config.COMPARISON_DIR / run_cfg["id"]
        report_path = run_dir / "gap_analysis.json"

        if skip_existing and report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            ds = run_cfg["dataset"]
            ds_path = fa_path if ds == "fa" else None
            report = run_pipeline(
                limit=limit,
                model_key=run_cfg["model_key"],
                fact_lang=run_cfg["fact_lang"],
                dataset=ds,
                dataset_path=ds_path,
                output_dir=run_dir,
                run_meta={"id": run_cfg["id"], "title": run_cfg["title"]},
            )
        summaries.append(summarize_run(report, run_cfg))
        per_run_reports.append({"id": run_cfg["id"], "report": report})

    if progress_callback:
        progress_callback(1.0, "Writing comparison report…")

    table = build_comparison_table(summaries)
    csv_path = config.COMPARISON_DIR / "comparison_summary.csv"
    json_path = config.COMPARISON_DIR / "comparison_summary.json"
    md_path = config.COMPARISON_DIR / "comparison_report.md"
    chart_path = config.COMPARISON_DIR / "comparison_shares.png"

    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(
        render_comparison_markdown(summaries, table), encoding="utf-8"
    )
    plot_comparison(summaries, chart_path)

    return {
        "summaries": summaries,
        "per_run_reports": per_run_reports,
        "table_records": table.to_dict(orient="records"),
        "comparison_dir": str(config.COMPARISON_DIR),
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "md_path": str(md_path),
        "chart_path": str(chart_path),
    }
