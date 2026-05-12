"""Reporter Agent — Natural language audit report generation using LCEL.

This agent receives the scored mismatches and uses an LCEL chain
(ChatPromptTemplate | LLM | StrOutputParser) to produce a comprehensive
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
from collections import Counter
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from agentic_reconciliation.state import ReconciliationState

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# LCEL prompt template for the Reporter
# ─────────────────────────────────────────────
REPORTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a financial audit report writer.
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
Return ONLY the markdown report. No additional commentary."""
    ),
    (
        "human",
        "Source records count: {source_count}\n"
        "Internal records count: {internal_count}\n"
        "Total mismatches found: {mismatch_count}\n"
        "High-risk items present: {has_high_risk}\n\n"
        "=== RAW MISMATCHES ===\n{raw_mismatches}\n\n"
        "=== SCORED MISMATCHES ===\n{scored_mismatches}\n\n"
        "Generate the full markdown reconciliation report now."
    ),
])


def _save_report(report: str, output_dir: str | Path | None = None) -> Path:
    """Save the generated report to disk.

    Args:
        report: Markdown report text.
        output_dir: Directory to save into (defaults to ``outputs/``).

    Returns:
        Path to the saved report file.
    """
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent / "outputs"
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
    """LangGraph node: Reporter Agent (LCEL chain).

    Generates a comprehensive markdown reconciliation report using an LCEL
    chain (prompt | llm | StrOutputParser) and saves it to ``outputs/``.

    Args:
        state: Current graph state with all reconciliation data.
        llm: Configured LangChain chat model instance.

    Returns:
        Dict update with the ``report`` key containing the markdown text.
    """
    logger.info("Reporter Agent: generating reconciliation report …")

    # Gather context from state
    source_count = len(state.get("source_records", []))
    internal_count = len(state.get("internal_records", []))
    raw_mismatches = state.get("mismatches", [])
    scored_mismatches = state.get("scored_mismatches", [])
    has_high_risk = state.get("has_high_risk", False)

    # ── Build and invoke the LCEL chain ──────
    # ChatPromptTemplate | ChatModel | StrOutputParser
    chain = REPORTER_PROMPT | llm | StrOutputParser()

    try:
        report_text = chain.invoke({
            "source_count": source_count,
            "internal_count": internal_count,
            "mismatch_count": len(raw_mismatches),
            "has_high_risk": has_high_risk,
            "raw_mismatches": json.dumps(raw_mismatches, indent=2, default=str),
            "scored_mismatches": json.dumps(scored_mismatches, indent=2, default=str),
        })

        # Strip outer markdown fences if LLM wraps the whole report
        report_text = report_text.strip()
        if report_text.startswith("```"):
            report_text = (
                report_text.split("\n", 1)[1]
                if "\n" in report_text
                else report_text[3:]
            )
        if report_text.endswith("```"):
            report_text = report_text[:-3].strip()

        # Save to file
        _save_report(report_text)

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
    """Generate a bare-bones report without LLM if the chain fails.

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
    cat_counts: Counter = Counter()
    for m in mismatches:
        cat = m.get("category", "unknown")
        if isinstance(cat, dict):
            cat = cat.get("value", "unknown")
        cat_counts[cat] += 1

    lines.append("| Category | Count |")
    lines.append("|----------|-------|")
    for cat, count in cat_counts.items():
        lines.append(f"| {cat} | {count} |")

    lines.extend(["", "## Risk Distribution", ""])

    sev_counts: Counter = Counter()
    for s in scored:
        sev = s.get("severity", "Unknown")
        if isinstance(sev, dict):
            sev = sev.get("value", "Unknown")
        sev_counts[sev] += 1

    lines.append("| Severity | Count |")
    lines.append("|----------|-------|")
    for sev, count in sev_counts.items():
        lines.append(f"| {sev} | {count} |")

    lines.extend(["", "## Auto-Resolved Items", ""])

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

    lines.extend(["", "## Escalated Items (Requires Human Review)", ""])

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
