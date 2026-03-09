"""Shared state schema for the Agentic Financial Reconciliation System.

This module defines all Pydantic models used as inter-agent data contracts
and the LangGraph typed state that flows through the reconciliation pipeline.
"""

from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class MismatchCategory(str, Enum):
    """Categories of reconciliation mismatches."""

    AMOUNT_DISCREPANCY = "amount_discrepancy"
    MISSING_TRANSACTION = "missing_transaction"
    DUPLICATE_ENTRY = "duplicate_entry"
    DATE_MISMATCH = "date_mismatch"


class Severity(str, Enum):
    """Risk severity levels for scored mismatches."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ResolutionStatus(str, Enum):
    """Resolution status of a scored mismatch."""

    AUTO_RESOLVED = "auto_resolved"
    ESCALATED = "escalated"
    PENDING = "pending"


# ─────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────

class Transaction(BaseModel):
    """A single financial transaction record.

    Attributes:
        id: Unique transaction identifier.
        date: Transaction date in YYYY-MM-DD format.
        description: Human-readable description of the transaction.
        amount: Monetary value of the transaction.
        category: Transaction category (e.g. "payment", "refund").
        reference: External reference number for cross-matching.
    """

    id: str = Field(..., description="Unique transaction identifier")
    date: str = Field(..., description="Transaction date (YYYY-MM-DD)")
    description: str = Field(..., description="Transaction description")
    amount: float = Field(..., description="Transaction amount in USD")
    category: str = Field(..., description="Transaction category")
    reference: str = Field(..., description="External reference number")


class Mismatch(BaseModel):
    """A detected mismatch between source and internal records.

    Produced by the Analyst Agent after comparing datasets.

    Attributes:
        mismatch_id: Unique identifier for this mismatch.
        category: Type of mismatch detected.
        description: Human-readable explanation of the mismatch.
        source_record: The source-side transaction (None if missing from source).
        internal_record: The internal-side transaction (None if missing internally).
        confidence: Confidence score (0.0–1.0) that this is a true mismatch.
        details: Additional detail string from the LLM analysis.
    """

    mismatch_id: str = Field(..., description="Unique mismatch identifier")
    category: MismatchCategory = Field(..., description="Mismatch category")
    description: str = Field(..., description="What the mismatch is about")
    source_record: Optional[Transaction] = Field(
        None, description="Source-side transaction"
    )
    internal_record: Optional[Transaction] = Field(
        None, description="Internal-side transaction"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score (0–1)"
    )
    details: str = Field("", description="Extra analysis detail")


class ScoredMismatch(BaseModel):
    """A mismatch enriched with risk-scoring metadata.

    Produced by the Risk Scoring Agent.

    Attributes:
        mismatch: The original mismatch record.
        severity: Risk severity level.
        risk_score: Numeric risk score (0–100).
        resolution_status: Current resolution status.
        reasoning: Explanation for the assigned severity and resolution.
    """

    mismatch: Mismatch = Field(..., description="Original mismatch")
    severity: Severity = Field(..., description="Risk severity level")
    risk_score: float = Field(
        ..., ge=0.0, le=100.0, description="Numeric risk score"
    )
    resolution_status: ResolutionStatus = Field(
        ..., description="Resolution status"
    )
    reasoning: str = Field("", description="Why this severity was assigned")


# ─────────────────────────────────────────────
# LangGraph State
# ─────────────────────────────────────────────

class ReconciliationState(TypedDict):
    """Typed state that flows through the LangGraph reconciliation pipeline.

    Each key corresponds to a data slot populated or consumed by an agent
    node in the graph.  The ``Annotated[..., operator.add]`` pattern lets
    list-valued slots accumulate items across nodes rather than overwrite.

    Keys:
        source_records: Financial records from the external source.
        internal_records: Financial records from the internal system.
        mismatches: Mismatches detected by the Analyst Agent.
        scored_mismatches: Mismatches after risk scoring.
        report: Final markdown report produced by the Reporter Agent.
        has_mismatches: Flag indicating whether any mismatches were found.
        has_high_risk: Flag indicating whether any High-severity items exist.
        error: Error message, if any node fails.
    """

    source_records: list[dict]
    internal_records: list[dict]
    mismatches: list[dict]
    scored_mismatches: list[dict]
    report: str
    has_mismatches: bool
    has_high_risk: bool
    error: str
