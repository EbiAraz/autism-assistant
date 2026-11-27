"""CLI orchestrator for a single labeling + gap-analysis run.

    python main.py
    python main.py --limit 100 --model minilm --fact-lang both --dataset en
    python main.py --model bge-m3 --fact-lang en --dataset fa
    python main.py --model e5-large --fact-lang fa --dataset fa --out outputs/run5
"""
from __future__ import annotations

import argparse
import sys

from app.core import config
from app.services.pipeline_service import run_pipeline


def _reconfigure_stdio_utf8() -> None:
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_reconfigure_stdio_utf8()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Semantic labeling + gap analysis.")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Sample count. 0 = full dataset. default = config.SAMPLE_LIMIT",
    )
    p.add_argument(
        "--model",
        type=str,
        default=config.EMBED_MODEL_KEY,
        choices=sorted(config.EMBED_MODELS.keys()),
        help="Embedding model key: minilm | bge-m3 | e5-large",
    )
    p.add_argument(
        "--fact-lang",
        type=str,
        default=config.FACT_LANG,
        choices=["en", "fa", "both"],
        help="Fact prototype language",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default="en",
        help="en | fa | or path to Persian JSONL/CSV",
    )
    p.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Explicit Persian dataset path (optional)",
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output folder (default: outputs/)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_pipeline(
            limit=args.limit,
            model_key=args.model,
            fact_lang=args.fact_lang,
            dataset=args.dataset,
            dataset_path=args.dataset_path,
            output_dir=args.out,
        )
    except FileNotFoundError as e:
        print(f"[main] ERROR: {e}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"[main] ERROR: {e}", file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
