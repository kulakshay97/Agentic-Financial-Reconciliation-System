"""Risk Scoring Agent — Severity assessment and auto-resolution.

This agent receives classified mismatches from the Analyst Agent and:
  1. Scores each mismatch on severity (Low / Medium / High) using
     deterministic rules augmented by LLM reasoning.
  2. Auto-resolves Low severity mismatches.
  3. Flags Medium and High severity items for the Reporter Agent.

Scoring rules:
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

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_reconciliation.state import (
    Mismatch,
    MismatchCategory,
    ReconciliationState,
    ResolutionStatus,
    ScoredMismatch,
    Severity,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# System prompt for the Risk Scorer LLM
# ─────────────────────────────────────────────
RISK_SYSTEM_PROMPT = """You are a financial risk scoring specialist.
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

No markdown fences, no extra commentary.
"""


def _build_risk_prompt(mismatches: list[dict]) -> str:
    """Format the mismatch list into a prompt for the risk LLM.

    Args:
        mismatches: List of mismatch dicts from the Analyst Agent.

    Returns:
        Human-message content string.
    """
    return (
        "=== MISMATCHES TO SCORE ===\n"
        f"{json.dumps(mismatches, indent=2)}\n\n"
        "Score each mismatch and return the JSON array."
    )


def _merge_scores(
    mismatches: list[dict], score_list: list[dict]
) -> list[ScoredMismatch]:
    """Merge LLM-produced scores with original mismatch data.

    Args:
        mismatches: Original mismatch dicts.
        score_list: LLM-produced scoring dicts keyed by mismatch_id.

    Returns:
        List of ScoredMismatch objects.
    """
    # Index scores by mismatch_id for fast lookup
    score_map: dict[str, dict] = {}
    for s in score_list:
        mid = s.get("mismatch_id", "")
        score_map[mid] = s

    scored: list[ScoredMismatch] = []
    for mm_dict in mismatches:
        mismatch = Mismatch(**mm_dict)
        score_info = score_map.get(mismatch.mismatch_id, {})

        severity_raw = score_info.get("severity", "Medium")
        try:
            severity = Severity(severity_raw)
        except ValueError:
            severity = Severity.MEDIUM

        risk_score = float(score_info.get("risk_score", 50))

        resolution_raw = score_info.get("resolution_status", "pending")
        try:
            resolution = ResolutionStatus(resolution_raw)
        except ValueError:
            # Default: auto-resolve Low, escalate otherwise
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
    """LangGraph node: Risk Scoring Agent.

    Scores mismatches by severity, auto-resolves low-risk items,
    and flags medium/high-risk items for escalation.

    Args:
        state: Current graph state with ``mismatches``.
        llm: Configured LangChain LLM instance.

    Returns:
        Dict update with ``scored_mismatches`` and ``has_high_risk`` keys.
    """
    logger.info("Risk Scoring Agent: scoring %d mismatch(es) …",
                len(state["mismatches"]))

    mismatches = state["mismatches"]

    messages = [
        SystemMessage(content=RISK_SYSTEM_PROMPT),
        HumanMessage(content=_build_risk_prompt(mismatches)),
    ]

    try:
        response = llm.invoke(messages)
        raw_text = response.content.strip()
        logger.debug("Risk Scorer raw LLM response:\n%s", raw_text)

        # Strip markdown fences if present
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1] if "\n" in raw_text else raw_text[3:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3].strip()

        score_list = json.loads(raw_text)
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
