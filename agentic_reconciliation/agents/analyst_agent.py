"""Analyst Agent — Mismatch detection and classification.

This agent compares source and internal financial records, using LLM
reasoning to detect and classify mismatches into four categories:
  • amount_discrepancy
  • missing_transaction
  • duplicate_entry
  • date_mismatch

It produces a structured list of ``Mismatch`` objects with confidence scores.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_reconciliation.state import (
    Mismatch,
    MismatchCategory,
    ReconciliationState,
    Transaction,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# System prompt for the Analyst LLM
# ─────────────────────────────────────────────
ANALYST_SYSTEM_PROMPT = """You are a senior financial reconciliation analyst.
You are given two datasets:
  1. SOURCE RECORDS — the authoritative external data.
  2. INTERNAL RECORDS — the company's own ledger.

Your job is to compare them and find every mismatch. Classify each into
exactly one of these categories:
  • amount_discrepancy — same transaction exists in both but amounts differ.
  • missing_transaction — a transaction exists in one dataset but not the other.
  • duplicate_entry — a transaction appears more than once in a dataset.
  • date_mismatch — same transaction but dates differ.

For each mismatch, produce a JSON object with these fields:
  - mismatch_id: a unique string (e.g. "MM-001")
  - category: one of the four categories above
  - description: a concise explanation
  - source_record: the source-side transaction object (or null)
  - internal_record: the internal-side transaction object (or null)
  - confidence: a float 0.0–1.0
  - details: extra context

Return ONLY a JSON array of mismatch objects. No markdown fences, no commentary.
If there are no mismatches, return an empty array: []
"""


def _build_analyst_prompt(
    source_records: list[dict], internal_records: list[dict]
) -> str:
    """Build the human-message content for the analyst LLM call.

    Args:
        source_records: Raw source transaction dicts.
        internal_records: Raw internal transaction dicts.

    Returns:
        Formatted string with both datasets for LLM analysis.
    """
    return (
        "=== SOURCE RECORDS ===\n"
        f"{json.dumps(source_records, indent=2)}\n\n"
        "=== INTERNAL RECORDS ===\n"
        f"{json.dumps(internal_records, indent=2)}\n\n"
        "Analyze these datasets and return the JSON array of mismatches."
    )


def _parse_mismatches(raw_response: str) -> list[Mismatch]:
    """Parse the LLM's JSON response into validated Mismatch objects.

    Args:
        raw_response: Raw text from the LLM (expected to be a JSON array).

    Returns:
        List of Mismatch objects.
    """
    # Strip markdown fences if the LLM wraps the output
    text = raw_response.strip()
    if text.startswith("```"):
        # Remove opening fence (possibly ```json)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3].strip()

    parsed = json.loads(text)
    if not isinstance(parsed, list):
        parsed = [parsed]

    mismatches: list[Mismatch] = []
    for idx, item in enumerate(parsed):
        try:
            # Normalise category string to enum value
            cat_raw = item.get("category", "")
            item["category"] = MismatchCategory(cat_raw)

            # Wrap nested records into Transaction if present
            for key in ("source_record", "internal_record"):
                rec = item.get(key)
                if isinstance(rec, dict):
                    item[key] = Transaction(**rec)

            mismatches.append(Mismatch(**item))
        except Exception as exc:
            logger.warning(
                "Skipping malformed mismatch at index %d: %s", idx, exc
            )

    return mismatches


# ─────────────────────────────────────────────
# LangGraph node function
# ─────────────────────────────────────────────

def run_analyst(state: ReconciliationState, llm: Any) -> dict:
    """LangGraph node: Analyst Agent.

    Compares source and internal records using the LLM and produces
    a classified mismatch list.

    Args:
        state: Current graph state containing source and internal records.
        llm: Configured LangChain LLM instance.

    Returns:
        Dict update for the graph state with ``mismatches`` and
        ``has_mismatches`` keys.
    """
    logger.info("Analyst Agent: starting mismatch detection …")

    source_records = state["source_records"]
    internal_records = state["internal_records"]

    # Build LLM messages
    messages = [
        SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        HumanMessage(
            content=_build_analyst_prompt(source_records, internal_records)
        ),
    ]

    try:
        response = llm.invoke(messages)
        raw_text = response.content
        logger.debug("Analyst raw LLM response:\n%s", raw_text)

        mismatches = _parse_mismatches(raw_text)
        logger.info(
            "Analyst Agent: detected %d mismatch(es).", len(mismatches)
        )

        return {
            "mismatches": [m.model_dump() for m in mismatches],
            "has_mismatches": len(mismatches) > 0,
        }

    except Exception as exc:
        logger.error("Analyst Agent failed: %s", exc, exc_info=True)
        return {
            "mismatches": [],
            "has_mismatches": False,
            "error": f"Analyst Agent error: {exc}",
        }
