"""Risk Scoring Agent — Severity assessment and auto-resolution using LCEL.

This agent receives classified mismatches from the Analyst Agent and uses
an LCEL chain (ChatPromptTemplate | LLM | StrOutputParser) to:
  1. Score each mismatch on severity (Low / Medium / High).
  2. Auto-resolve Low severity mismatches.
  3. Flag Medium and High severity items for the Reporter Agent.

Scoring rules encoded in the prompt:
  • Transaction value > $10,000  → weight towards High
  • Duplicate entries            → base Medium
  • Missing transactions         → base Medium, High if high value
  • Amount discrepancies < $100  → Low
  • Date mismatches ≤ 1 day      → Low
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agentic_reconciliation.state import (
    Mismatch,
    ReconciliationState,
    ResolutionStatus,
    ScoredMismatch,
    Severity,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LCEL prompt template for the Risk Scorer
# ─────────────────────────────────────────────
RISK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a financial risk scoring specialist.
You receive a list of reconciliation mismatches. For each mismatch, assign:

1. severity: "Low", "Medium", or "High"
2. risk_score: a numeric score 0–100
3. resolution_status: "auto_resolved" (for Low), "escalated" (for Medium/High), or "pending"
4. reasoning: a brief explanation

Apply these rules:
  • Amount discrepancy > $10,000 → High (score 80-100)
  • Amount discrepancy $1,000-$10,000 → Medium (score 40-70)
  • Amount discrepancy < $1,000 → Low (score 10-30)
  • Missing transaction with amount > $10,000 → High (score 75-100)
  • Missing transaction with amount ≤ $10,000 → Medium (score 40-65)
  • Duplicate entry → Medium (score 45-60)
  • Date mismatch ≤ 1 day → Low (score 5-20)
  • Date mismatch > 1 day → Medium (score 35-55)

Low severity items should be auto_resolved.
Medium and High severity items should be escalated.

Return ONLY a JSON array where each element has:
  - mismatch_id: (string, matching the input mismatch_id)
  - severity: "Low" | "Medium" | "High"
  - risk_score: (number 0-100)
  - resolution_status: "auto_resolved" | "escalated"
  - reasoning: (string)

No markdown fences, no extra commentary."""
    ),
    (
        "human",
        "=== MISMATCHES TO SCORE ===\n{mismatches}\n\n"
        "Score each mismatch and return the JSON array."
    ),
])


def _merge_scores(
    mismatches: list[dict], score_list: list[dict]
) -> list[ScoredMismatch]:
    """Merge LLM-produced scores with original mismatch data.

    Args:
        mismatches: Original mismatch dicts from the Analyst Agent.
        score_list: LLM-produced scoring dicts keyed by mismatch_id.

    Returns:
        List of fully-formed ScoredMismatch objects.
    """
    # Index scores by mismatch_id for O(1) lookup
    score_map: dict[str, dict] = {
        s.get("mismatch_id", ""): s for s in score_list
    }

    scored: list[ScoredMismatch] = []
    for mm_dict in mismatches:
        mismatch = Mismatch(**mm_dict)
        score_info = score_map.get(mismatch.mismatch_id, {})

        # Parse severity
        severity_raw = score_info.get("severity", "Medium")
        try:
            severity = Severity(severity_raw)
        except ValueError:
            severity = Severity.MEDIUM

        risk_score = float(score_info.get("risk_score", 50))

        # Parse resolution status
        resolution_raw = score_info.get("resolution_status", "pending")
        try:
            resolution = ResolutionStatus(resolution_raw)
        except ValueError:
            resolution = (
                ResolutionStatus.AUTO_RESOLVED
                if severity == Severity.LOW
                else ResolutionStatus.ESCALATED
            )

        reasoning = score_info.get("reasoning", "No reasoning provided.")

        scored.append(
            ScoredMismatch(
                mismatch=mismatch,
                severity=severity,
                risk_score=risk_score,
                resolution_status=resolution,
                reasoning=reasoning,
            )
        )

    return scored


# ─────────────────────────────────────────────
# LangGraph node function
# ─────────────────────────────────────────────

def run_risk_scorer(state: ReconciliationState, llm: Any) -> dict:
    """LangGraph node: Risk Scoring Agent (LCEL chain).

    Scores mismatches by severity using an LCEL chain
    (prompt | llm | StrOutputParser), auto-resolves low-risk items,
    and flags medium/high-risk items for escalation.

    Args:
        state: Current graph state with ``mismatches``.
        llm: Configured LangChain chat model instance.

    Returns:
        Dict update with ``scored_mismatches`` and ``has_high_risk`` keys.
    """
    logger.info("Risk Scoring Agent: scoring %d mismatch(es) …",
                len(state["mismatches"]))

    mismatches = state["mismatches"]

    # ── Build and invoke the LCEL chain ──────
    # ChatPromptTemplate | ChatModel | StrOutputParser
    chain = RISK_PROMPT | llm | StrOutputParser()

    try:
        raw_text = chain.invoke({
            "mismatches": json.dumps(mismatches, indent=2),
        })
        logger.debug("Risk Scorer raw LLM response:\n%s", raw_text)

        # Strip markdown fences if present
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3].strip()

        score_list = json.loads(text)
        if not isinstance(score_list, list):
            score_list = [score_list]

        scored = _merge_scores(mismatches, score_list)

        # Determine if any High-severity items exist
        has_high = any(s.severity == Severity.HIGH for s in scored)

        logger.info(
            "Risk Scoring Agent: %d scored — %d High, %d Medium, %d Low",
            len(scored),
            sum(1 for s in scored if s.severity == Severity.HIGH),
            sum(1 for s in scored if s.severity == Severity.MEDIUM),
            sum(1 for s in scored if s.severity == Severity.LOW),
        )

        return {
            "scored_mismatches": [s.model_dump() for s in scored],
            "has_high_risk": has_high,
        }

    except Exception as exc:
        logger.error("Risk Scoring Agent failed: %s", exc, exc_info=True)
        return {
            "scored_mismatches": [],
            "has_high_risk": False,
            "error": f"Risk Scoring Agent error: {exc}",
        }
