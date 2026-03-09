"""Reporter Agent — Natural language audit report generation.

This agent receives the scored mismatches and produces a comprehensive
markdown reconciliation report with:
  • Summary statistics
  • Category breakdown
  • Risk distribution
  • Auto-resolved vs escalated items
  • Detailed audit trail
  • Recommended actions
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_reconciliation.state import ReconciliationState

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# System prompt for the Reporter LLM
# ─────────────────────────────────────────────
REPORTER_SYSTEM_PROMPT = """You are a financial audit report writer.
You must produce a well-structured markdown report for a reconciliation review.

The report MUST have exactly these sections in order:

# Financial Reconciliation Report

## Summary
- Total source records processed
- Total internal records processed
- Total mismatches found
- Reconciliation date

## Mismatch Breakdown by Category
A table showing count per category (amount_discrepancy, missing_transaction,
duplicate_entry, date_mismatch).

## Risk Distribution
A table showing count per severity level (High, Medium, Low).

## Auto-Resolved Items
List all Low-severity items that were auto-resolved, with brief explanation.
If none, state "No items were auto-resolved."

## Escalated Items (Requires Human Review)
List all Medium and High severity items with full details. For each:
  - Mismatch ID
  - Category
  - Severity and risk score
  - Description
  - Reasoning for escalation
If none, state "No items require human review."

## Audit Trail
For every mismatch (resolved or escalated), provide:
  - Mismatch ID
  - Category
  - Confidence score
  - Source record details
  - Internal record details
  - Resolution status
  - Reasoning

## Recommended Actions
Specific, actionable recommendations based on the findings.
Number each recommendation.

Write in a professional, concise tone suitable for a CFO review.
Return ONLY the markdown report. No additional commentary.
"""


def _build_reporter_prompt(state: ReconciliationState) -> str:
    """Build the human-message content for the reporter LLM call.

    Args:
        state: Current graph state with all reconciliation results.

    Returns:
        Formatted string with context for report generation.
    """
    # Gather record counts
    source_count = len(state.get("source_records", []))
    internal_count = len(state.get("internal_records", []))

    # Determine which mismatch data to use
    scored = state.get("scored_mismatches", [])
    raw_mismatches = state.get("mismatches", [])
    has_high_risk = state.get("has_high_risk", False)

    prompt_parts = [
        f"Source records count: {source_count}",
        f"Internal records count: {internal_count}",
        f"Total mismatches found: {len(raw_mismatches)}",
        f"High-risk items present: {has_high_risk}",
        "",
        "=== RAW MISMATCHES ===",
        json.dumps(raw_mismatches, indent=2, default=str),
        "",
        "=== SCORED MISMATCHES ===",
        json.dumps(scored, indent=2, default=str),
        "",
        "Generate the full markdown reconciliation report now.",
    ]

    return "\n".join(prompt_parts)


def _save_report(report: str, output_dir: str | Path | None = None) -> Path:
    """Save the generated report to disk.

    Args:
        report: Markdown report text.
        output_dir: Directory to save into (defaults to ``outputs/``).

    Returns:
        Path to the saved report file.
    """
    if output_dir is None:
        # Default to outputs/ relative to this package
        output_dir = (
            Path(__file__).resolve().parent.parent / "outputs"
        )
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "reconciliation_report.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Report saved to %s", report_path)
    return report_path


# ─────────────────────────────────────────────
# LangGraph node function
# ─────────────────────────────────────────────

def run_reporter(state: ReconciliationState, llm: Any) -> dict:
    """LangGraph node: Reporter Agent.

    Generates a comprehensive markdown reconciliation report and saves
    it to the ``outputs/`` directory.

    Args:
        state: Current graph state with all reconciliation data.
        llm: Configured LangChain LLM instance.

    Returns:
        Dict update with the ``report`` key containing the markdown text.
    """
    logger.info("Reporter Agent: generating reconciliation report …")

    messages = [
        SystemMessage(content=REPORTER_SYSTEM_PROMPT),
        HumanMessage(content=_build_reporter_prompt(state)),
    ]

    try:
        response = llm.invoke(messages)
        report_text = response.content.strip()

        # Strip outer markdown fences if LLM wraps the whole report
        if report_text.startswith("```"):
            report_text = (
                report_text.split("\n", 1)[1]
                if "\n" in report_text
                else report_text[3:]
            )
        if report_text.endswith("```"):
            report_text = report_text[:-3].strip()

        # Save to file
        report_path = _save_report(report_text)

        logger.info("Reporter Agent: report generated successfully.")
        return {"report": report_text}

    except Exception as exc:
        logger.error("Reporter Agent failed: %s", exc, exc_info=True)
        fallback = _generate_fallback_report(state)
        _save_report(fallback)
        return {
            "report": fallback,
            "error": f"Reporter Agent error: {exc}",
        }


def _generate_fallback_report(state: ReconciliationState) -> str:
    """Generate a bare-bones report without LLM if the call fails.

    Args:
        state: Current graph state.

    Returns:
        Minimal markdown report string.
    """
    source_count = len(state.get("source_records", []))
    internal_count = len(state.get("internal_records", []))
    mismatches = state.get("mismatches", [])
    scored = state.get("scored_mismatches", [])

    lines = [
        "# Financial Reconciliation Report",
        "",
        "## Summary",
        f"- **Source records processed:** {source_count}",
        f"- **Internal records processed:** {internal_count}",
        f"- **Total mismatches found:** {len(mismatches)}",
        "",
        "## Mismatch Breakdown by Category",
        "",
    ]

    # Count categories
    from collections import Counter

    cat_counts = Counter()
    for m in mismatches:
        cat = m.get("category", "unknown")
        if isinstance(cat, dict):
            cat = cat.get("value", "unknown")
        cat_counts[cat] += 1

    lines.append("| Category | Count |")
    lines.append("|----------|-------|")
    for cat, count in cat_counts.items():
        lines.append(f"| {cat} | {count} |")

    lines.extend([
        "",
        "## Risk Distribution",
        "",
    ])

    sev_counts = Counter()
    for s in scored:
        sev = s.get("severity", "Unknown")
        if isinstance(sev, dict):
            sev = sev.get("value", "Unknown")
        sev_counts[sev] += 1

    lines.append("| Severity | Count |")
    lines.append("|----------|-------|")
    for sev, count in sev_counts.items():
        lines.append(f"| {sev} | {count} |")

    lines.extend([
        "",
        "## Auto-Resolved Items",
        "",
    ])

    auto_resolved = [
        s for s in scored
        if (s.get("resolution_status") == "auto_resolved"
            or (isinstance(s.get("resolution_status"), dict)
                and s["resolution_status"].get("value") == "auto_resolved"))
    ]
    if auto_resolved:
        for item in auto_resolved:
            mm = item.get("mismatch", {})
            lines.append(f"- **{mm.get('mismatch_id', 'N/A')}**: "
                         f"{mm.get('description', 'No description')}")
    else:
        lines.append("No items were auto-resolved.")

    lines.extend([
        "",
        "## Escalated Items (Requires Human Review)",
        "",
    ])

    escalated = [
        s for s in scored
        if (s.get("resolution_status") == "escalated"
            or (isinstance(s.get("resolution_status"), dict)
                and s["resolution_status"].get("value") == "escalated"))
    ]
    if escalated:
        for item in escalated:
            mm = item.get("mismatch", {})
            lines.append(
                f"- **{mm.get('mismatch_id', 'N/A')}** "
                f"[{item.get('severity', 'N/A')}] — "
                f"{mm.get('description', 'No description')}"
            )
    else:
        lines.append("No items require human review.")

    lines.extend([
        "",
        "## Audit Trail",
        "*Detailed audit trail could not be generated (LLM fallback).*",
        "",
        "## Recommended Actions",
        "1. Review all escalated items manually.",
        "2. Investigate root causes for recurring mismatch categories.",
        "3. Strengthen data entry validation controls.",
    ])

    return "\n".join(lines)
