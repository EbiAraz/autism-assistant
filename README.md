# Autism Assistant — Semantic Labeling & Gap Analysis on MentalChat16K

A project to develop an LLM (using RAG or fine-tuning) for **autistic patients with language delay**.
This repository implements the data preparation stage: loading the **MentalChat16K** dataset (mental health group),
semantically labeling samples (via semantic similarity) based on 7 autism fact categories (A through G), and performing a **gap analysis**
to identify strong and weak categories before training the final model.

See [README_en.md](README_en.md) for the full English guide (FastAPI MVC UI, comparison matrix, CLI).

## Pipeline

1. `app.models.dataset` — Downloads `ShenLab/MentalChat16K` from Hugging Face and merges fields into a single utterance.
2. `app.models.facts` — 7 categories (A–G), each with several reference facts serving as semantic **prototypes**.
3. `app.models.labeler` — Multilingual embeddings, cosine similarity labeling (top-1 + optional multi-label).
4. `app.models.gap_report` — Category distribution, mean/variance of scores, strong/weak categories, chart.
5. `main.py` — CLI orchestrator for a single configuration.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run

```bash
# Web UI (recommended)
.\launch_ui.ps1
# or: uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# CLI — first 500 samples (default config)
python main.py

# Full dataset
python main.py --limit 0

# Smoke test
python main.py --limit 100
```

Outputs are written to the `outputs/` folder: `labeled.csv`, `gap_analysis.md`,
`gap_analysis.json`, `gap_distribution.png`.

## Categories (A–G)

| Key | Title | #facts |
|-----|-------|--------|
| A | Social Communication | 6 |
| B | Sensory Processing | 3 |
| C | Emotional Regulation & Stress | 4 |
| D | Routine & Predictability | 3 |
| E | Special Interests & Strengths | 7 |
| F | Diagnosis & Support | 6 |
| G | Autism Knowledge & Awareness | 14 |

(Full facts are defined in `app/models/facts.py`.)

## Notes

- The embedding model is **multilingual** so that Persian/English facts and the English dataset texts are compared in a shared semantic space — matching by meaning, not by word.
- **Multi-prototype** strategy: the score for each category = maximum similarity across that category's prototypes.
- The gap analysis output identifies which autism categories have weak coverage and need supplementary data (medical/ASD datasets) added in the after-tuning/RAG phase.
