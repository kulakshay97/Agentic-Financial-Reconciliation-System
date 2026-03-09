"""Data ingestion utilities for the reconciliation pipeline.

Supports loading financial records from JSON and CSV files into
validated Transaction objects.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Union

from agentic_reconciliation.state import Transaction

logger = logging.getLogger(__name__)


def load_records(path: Union[str, Path]) -> list[Transaction]:
    """Load financial records from a JSON or CSV file.

    Args:
        path: Path to the data file (must end in .json or .csv).

    Returns:
        A list of validated ``Transaction`` objects.

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        return _load_json(path)
    elif suffix == ".csv":
        return _load_csv(path)
    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Use .json or .csv."
        )


def load_datasets(
    source_path: Union[str, Path],
    internal_path: Union[str, Path],
) -> tuple[list[Transaction], list[Transaction]]:
    """Load both source and internal record sets.

    Args:
        source_path: Path to the source records file.
        internal_path: Path to the internal records file.

    Returns:
        A tuple of (source_records, internal_records).
    """
    logger.info("Loading source records from %s", source_path)
    source = load_records(source_path)
    logger.info("Loaded %d source records", len(source))

    logger.info("Loading internal records from %s", internal_path)
    internal = load_records(internal_path)
    logger.info("Loaded %d internal records", len(internal))

    return source, internal


# ─── Private helpers ────────────────────────


def _load_json(path: Path) -> list[Transaction]:
    """Parse a JSON array of transaction objects."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if not isinstance(raw, list):
        raise ValueError("JSON file must contain a top-level array.")

    records: list[Transaction] = []
    for idx, item in enumerate(raw):
        try:
            records.append(Transaction(**item))
        except Exception as exc:
            logger.warning("Skipping invalid record at index %d: %s", idx, exc)

    return records


def _load_csv(path: Path) -> list[Transaction]:
    """Parse a CSV file with header row matching Transaction fields."""
    records: list[Transaction] = []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            try:
                # CSV amounts come in as strings; cast to float
                row["amount"] = float(row["amount"])
                records.append(Transaction(**row))
            except Exception as exc:
                logger.warning(
                    "Skipping invalid CSV row at index %d: %s", idx, exc
                )

    return records
