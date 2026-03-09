"""LangGraph StateGraph definition for the reconciliation pipeline.

Graph topology::

    START ──► analyst ──► check_mismatches ─┬─ (no mismatches) ──► reporter ──► END
                                            │
                                            └─ (has mismatches) ──► risk_scorer
                                                                      │
                                                                      ▼
                                                                check_risk ─┬─ (high risk) ──► human_review ──► reporter ──► END
                                                                            │
                                                                            └─ (no high risk) ──► reporter ──► END

Conditional edges:
  • If no mismatches → skip Risk Scoring, go to Reporter.
  • If High risk mismatches exist → route through human-in-the-loop review.
  • If all mismatches Low/Medium → go directly to Reporter.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from agentic_reconciliation.agents.analyst_agent import run_analyst
from agentic_reconciliation.agents.reporter_agent import run_reporter
from agentic_reconciliation.agents.risk_agent import run_risk_scorer
from agentic_reconciliation.state import ReconciliationState

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Conditional edge functions
# ─────────────────────────────────────────────

def check_mismatches(state: ReconciliationState) -> Literal["risk_scorer", "reporter"]:
    """Route after the Analyst Agent.

    If mismatches were found, proceed to risk scoring.
    Otherwise, skip directly to the Reporter.
    """
    if state.get("has_mismatches", False):
        logger.info("Router: mismatches found → risk_scorer")
        return "risk_scorer"
    else:
        logger.info("Router: no mismatches → reporter (skip risk scoring)")
        return "reporter"


def check_risk(state: ReconciliationState) -> Literal["human_review", "reporter"]:
    """Route after the Risk Scoring Agent.

    If any High-severity mismatches exist, go through human review.
    Otherwise, proceed directly to report generation.
    """
    if state.get("has_high_risk", False):
        logger.info("Router: high-risk items found → human_review")
        return "human_review"
    else:
        logger.info("Router: no high-risk items → reporter")
        return "reporter"


# ─────────────────────────────────────────────
# Human-in-the-loop review node
# ─────────────────────────────────────────────

def human_review_node(state: ReconciliationState) -> dict:
    """Simulated human-in-the-loop review node.

    In a production system this would pause execution and await
    human approval.  For this implementation it logs the flagged
    items and passes through unchanged.

    Args:
        state: Current graph state.

    Returns:
        Empty dict (state passes through unchanged).
    """
    scored = state.get("scored_mismatches", [])
    high_risk_items = [
        s for s in scored
        if (s.get("severity") == "High"
            or (isinstance(s.get("severity"), dict)
                and s["severity"].get("value") == "High"))
    ]

    logger.warning(
        "⚠️  HUMAN REVIEW REQUIRED: %d high-risk item(s) flagged.",
        len(high_risk_items),
    )
    for item in high_risk_items:
        mm = item.get("mismatch", {})
        logger.warning(
            "  → %s | %s | Risk Score: %s",
            mm.get("mismatch_id", "N/A"),
            mm.get("description", "N/A"),
            item.get("risk_score", "N/A"),
        )

    # In a real system, you'd integrate with a ticketing/approval system.
    # Here we just pass through so the pipeline continues to the reporter.
    return {}


# ─────────────────────────────────────────────
# Graph builder
# ─────────────────────────────────────────────

def build_graph(llm: Any) -> StateGraph:
    """Build and compile the LangGraph reconciliation pipeline.

    Args:
        llm: A configured LangChain chat model instance (e.g. ChatOpenAI).

    Returns:
        A compiled LangGraph ``StateGraph`` ready for invocation.
    """
    # Create partial-applied node functions that close over the LLM
    analyst_node = partial(run_analyst, llm=llm)
    risk_node = partial(run_risk_scorer, llm=llm)
    reporter_node = partial(run_reporter, llm=llm)

    # ── Build the graph ──────────────────────
    graph = StateGraph(ReconciliationState)

    # Add nodes
    graph.add_node("analyst", analyst_node)
    graph.add_node("risk_scorer", risk_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("reporter", reporter_node)

    # ── Wire edges ───────────────────────────

    # START → analyst
    graph.add_edge(START, "analyst")

    # analyst → conditional: check if mismatches found
    graph.add_conditional_edges(
        "analyst",
        check_mismatches,
        {
            "risk_scorer": "risk_scorer",
            "reporter": "reporter",
        },
    )

    # risk_scorer → conditional: check if high-risk items exist
    graph.add_conditional_edges(
        "risk_scorer",
        check_risk,
        {
            "human_review": "human_review",
            "reporter": "reporter",
        },
    )

    # human_review → reporter
    graph.add_edge("human_review", "reporter")

    # reporter → END
    graph.add_edge("reporter", END)

    # ── Compile and return ───────────────────
    compiled = graph.compile()
    logger.info("Reconciliation graph compiled successfully.")
    return compiled
