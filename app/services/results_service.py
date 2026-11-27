"""Browse saved pipeline and comparison outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.core import config


def list_output_runs(base: Path | None = None) -> list[Path]:
    root = base if base is not None else config.OUTPUT_DIR
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir()]
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def list_single_run_dirs() -> list[Path]:
    runs = list_output_runs(config.OUTPUT_DIR)
    run_dirs = [p for p in runs if p.name != "comparison"]
    if not run_dirs and (config.OUTPUT_DIR / "gap_analysis.json").exists():
        return [config.OUTPUT_DIR]
    return run_dirs


def load_run_bundle(folder: Path) -> dict:
    """Load meta, gap report, labeled preview, and file paths for a run folder."""
    folder = Path(folder)
    meta_path = folder / "run_meta.json"
    gap_json = folder / "gap_analysis.json"
    gap_md = folder / "gap_analysis.md"
    labeled = folder / "labeled.csv"
    chart = folder / "gap_distribution.png"

    meta = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    report = None
    if gap_json.exists():
        report = json.loads(gap_json.read_text(encoding="utf-8"))

    labeled_preview = None
    if labeled.exists():
        df = pd.read_csv(labeled)
        labeled_preview = df.head(100).to_dict(orient="records")

    md_text = gap_md.read_text(encoding="utf-8") if gap_md.exists() else None

    return {
        "folder": folder,
        "relative": str(folder.relative_to(config.ROOT)),
        "meta": meta,
        "report": report,
        "labeled_preview": labeled_preview,
        "labeled_path": labeled if labeled.exists() else None,
        "chart_path": chart if chart.exists() else None,
        "md_text": md_text,
        "md_path": gap_md if gap_md.exists() else None,
    }


def load_comparison_bundle() -> dict | None:
    cmp_dir = config.COMPARISON_DIR
    if not cmp_dir.exists():
        return None

    summary_csv = cmp_dir / "comparison_summary.csv"
    summary_md = cmp_dir / "comparison_report.md"
    summary_png = cmp_dir / "comparison_shares.png"

    table = None
    if summary_csv.exists():
        table = pd.read_csv(summary_csv).to_dict(orient="records")

    md_text = None
    if summary_md.exists():
        md_text = summary_md.read_text(encoding="utf-8")

    sub = list_output_runs(cmp_dir)

    return {
        "comparison_dir": cmp_dir,
        "table": table,
        "md_text": md_text,
        "chart_path": summary_png if summary_png.exists() else None,
        "csv_path": summary_csv if summary_csv.exists() else None,
        "sub_runs": [p.name for p in sub],
    }


def persian_dataset_ready(path: str | Path | None = None) -> bool:
    p = Path(path) if path else config.PERSIAN_DATASET_PATH
    return p.exists()


def resolve_dataset_selection(
    source: str,
    custom_path: str | None = None,
) -> tuple[str, str | None]:
    """Map UI dataset source to (dataset key, path)."""
    if source == "en":
        return "en", None
    if source == "fa":
        return "fa", str(config.PERSIAN_DATASET_PATH)
    if source == "sample":
        path = config.ROOT / "tests" / "fixtures" / "mentalchat16k_fa.sample.jsonl"
        return "fa", str(path)
    custom = (custom_path or "").strip() or str(config.PERSIAN_DATASET_PATH)
    return "fa", custom


def resolve_fa_path(
    choice: str,
    custom_path: str | None = None,
) -> str:
    if choice == "production":
        return str(config.PERSIAN_DATASET_PATH)
    if choice == "sample":
        return str(
            config.ROOT / "tests" / "fixtures" / "mentalchat16k_fa.sample.jsonl"
        )
    return (custom_path or "").strip() or str(config.PERSIAN_DATASET_PATH)
