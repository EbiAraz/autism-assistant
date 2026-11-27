"""Comparison matrix helpers: summarize runs, tables, markdown, charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.core import config
from app.models.facts import CATEGORY_KEYS


def selected_runs(only: str | None) -> list[dict]:
    """Parse ``1,2,3`` into comparison run configs."""
    runs = list(config.COMPARISON_RUNS)
    if not only:
        return runs
    wanted = {int(x.strip()) for x in only.split(",") if x.strip()}
    selected = []
    for i, run in enumerate(runs, start=1):
        if i in wanted:
            selected.append(run)
    if not selected:
        raise ValueError(f"No runs matched --only={only!r}")
    return selected


def summarize_run(report: dict, run_cfg: dict) -> dict:
    pc = report["per_category"]
    return {
        "id": run_cfg["id"],
        "title": run_cfg["title"],
        "model_key": run_cfg["model_key"],
        "fact_lang": run_cfg["fact_lang"],
        "dataset": run_cfg["dataset"],
        "n_samples": report["n_samples"],
        "confident_rate": report["confident_rate"],
        "mean_top_score": round(
            float(
                np.mean(
                    [pc[c]["mean_score"] for c in CATEGORY_KEYS if pc[c]["count"] > 0]
                    or [0.0]
                )
            ),
            4,
        ),
        "ranking_weak_to_strong": report["ranking_weak_to_strong"],
        "counts": {c: pc[c]["count"] for c in CATEGORY_KEYS},
        "shares": {c: pc[c]["share"] for c in CATEGORY_KEYS},
        "mean_scores": {c: pc[c]["mean_score"] for c in CATEGORY_KEYS},
        "global_mean_score_per_category": report["global_mean_score_per_category"],
    }


def build_comparison_table(summaries: list[dict]) -> pd.DataFrame:
    rows = []
    for s in summaries:
        row = {
            "run": s["id"],
            "title": s["title"],
            "model": s["model_key"],
            "fact_lang": s["fact_lang"],
            "n_samples": s["n_samples"],
            "confident_rate": s["confident_rate"],
            "mean_top_score": s["mean_top_score"],
            "weakest": " > ".join(s["ranking_weak_to_strong"][:2]),
            "strongest": " > ".join(s["ranking_weak_to_strong"][-2:]),
        }
        for c in CATEGORY_KEYS:
            row[f"count_{c}"] = s["counts"][c]
            row[f"share_{c}"] = s["shares"][c]
            row[f"mean_{c}"] = s["mean_scores"][c]
        rows.append(row)
    return pd.DataFrame(rows)


def render_comparison_markdown(summaries: list[dict], table: pd.DataFrame) -> str:
    lines = [
        "# Five-way embedding comparison",
        "",
        "Persian MentalChat16K × autism facts (A–G).",
        "",
        "## Runs",
        "",
        "| # | ID | Facts | Dataset | Model | Confident% | Mean top-score | Weak→Strong |",
        "|---|----|-------|---------|-------|------------|----------------|-------------|",
    ]
    for i, s in enumerate(summaries, start=1):
        lines.append(
            f"| {i} | `{s['id']}` | {s['fact_lang']} | {s['dataset']} | "
            f"{s['model_key']} | {s['confident_rate']:.1%} | {s['mean_top_score']} | "
            f"{' → '.join(s['ranking_weak_to_strong'])} |"
        )

    lines += [
        "",
        "## Category share (top-1 %)",
        "",
        "| Run | " + " | ".join(CATEGORY_KEYS) + " |",
        "|-----|" + "|".join(["------"] * len(CATEGORY_KEYS)) + "|",
    ]
    for s in summaries:
        shares = " | ".join(f"{s['shares'][c]:.1%}" for c in CATEGORY_KEYS)
        lines.append(f"| `{s['id']}` | {shares} |")

    lines += [
        "",
        "## Category mean top-1 score",
        "",
        "| Run | " + " | ".join(CATEGORY_KEYS) + " |",
        "|-----|" + "|".join(["------"] * len(CATEGORY_KEYS)) + "|",
    ]
    for s in summaries:
        means = " | ".join(str(s["mean_scores"][c]) for c in CATEGORY_KEYS)
        lines.append(f"| `{s['id']}` | {means} |")

    lines += [
        "",
        "## Notes for interpretation",
        "",
        "- Runs 1–3 use **Persian facts × English dataset** to compare three encoders "
        "on the original MentalChat16K (task 1 rerun + two stronger multilingual models).",
        "- Runs 4–5 use **Persian facts × Persian dataset** after GPT-4+ translation "
        "(matched-language condition).",
        "- Prefer models whose category ranking is stable and whose confident_rate "
        "is not dominated by a single category unless that matches domain priors.",
        "",
        f"Full numeric table also saved as `comparison_summary.csv` "
        f"({len(table)} rows).",
        "",
    ]
    return "\n".join(lines)


def plot_comparison(summaries: list[dict], out_path: Path) -> None:
    if not summaries:
        return
    n_runs = len(summaries)
    n_cats = len(CATEGORY_KEYS)
    x = np.arange(n_cats)
    width = 0.8 / max(n_runs, 1)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, s in enumerate(summaries):
        shares = [s["shares"][c] * 100 for c in CATEGORY_KEYS]
        ax.bar(x + i * width, shares, width=width, label=s["id"])
    ax.set_xticks(x + width * (n_runs - 1) / 2)
    ax.set_xticklabels(CATEGORY_KEYS)
    ax.set_ylabel("Top-1 share (%)")
    ax.set_title("Category distribution across comparison runs")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[compare] Chart saved -> {out_path}")
