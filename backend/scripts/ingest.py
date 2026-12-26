"""Explicit CLI entrypoint for ingesting candidate datasets into SQLite.

Usage:
    python -m backend.scripts.ingest --mode SAMPLE
    python -m backend.scripts.ingest --mode FULL
    python -m backend.scripts.ingest --mode FULL --input data/raw/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from backend.core.logging import configure_logging
from backend.core.settings import DatasetMode, get_settings
from backend.data.ingestion import ingest_dataset


def main() -> None:
    configure_logging()
    settings = get_settings()

    parser = argparse.ArgumentParser(
        description="Ingest TalentGraph candidate dataset (FULL or SAMPLE mode)."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[m.value for m in DatasetMode],
        default=settings.dataset_mode.value,
        help="Explicit dataset mode: FULL or SAMPLE (never silently falls back).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional explicit input JSONL/JSON path override.",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Optional output SQLite database path override.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="SQLite insert batch size.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip 384-d embedding computation during ingestion.",
    )
    args = parser.parse_args()

    try:
        summary = ingest_dataset(
            mode=args.mode,
            db_path=args.db,
            input_path=args.input,
            batch_size=args.batch_size,
            compute_embeddings=not args.skip_embeddings,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
