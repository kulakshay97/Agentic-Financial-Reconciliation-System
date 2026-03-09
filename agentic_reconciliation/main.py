"""CLI entrypoint for the Agentic Financial Reconciliation System.

Usage::

    python -m agentic_reconciliation.main [--source PATH] [--internal PATH]
                                          [--provider openai|google]
                                          [--model MODEL_NAME]

Environment variables (or .env file):
    OPENAI_API_KEY   — required if provider is openai
    GOOGLE_API_KEY   — required if provider is google
    LLM_PROVIDER     — "openai" or "google" (default: openai)
    LLM_MODEL        — model name override
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# ─── Load .env if present ────────────────────
load_dotenv()


def _configure_logging(verbose: bool = False) -> None:
    """Set up root logging for the pipeline.

    Args:
        verbose: If True, use DEBUG level; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _get_llm(provider: str, model: str | None):
    """Instantiate the appropriate LangChain chat model.

    Args:
        provider: "openai" or "google".
        model: Optional model name override.

    Returns:
        A LangChain chat model instance.

    Raises:
        ValueError: If the provider is not supported.
        EnvironmentError: If the required API key is missing.
    """
    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not set. Add it to .env or export it."
            )
        from langchain_openai import ChatOpenAI

        model_name = model or os.getenv("LLM_MODEL") or "gpt-4o"
        return ChatOpenAI(model=model_name, temperature=0, api_key=api_key)

    elif provider == "google":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY not set. Add it to .env or export it."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        model_name = model or os.getenv("LLM_MODEL") or "gemini-2.0-flash"
        return ChatGoogleGenerativeAI(
            model=model_name, temperature=0, google_api_key=api_key
        )

    else:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Use 'openai' or 'google'."
        )


def main() -> None:
    """Parse arguments and run the reconciliation pipeline."""
    # ── Default data paths (relative to this package) ──
    pkg_dir = Path(__file__).resolve().parent
    default_source = pkg_dir / "data" / "source_records.json"
    default_internal = pkg_dir / "data" / "internal_records.json"

    parser = argparse.ArgumentParser(
        description="Agentic Financial Reconciliation System",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(default_source),
        help="Path to source records file (JSON or CSV).",
    )
    parser.add_argument(
        "--internal",
        type=str,
        default=str(default_internal),
        help="Path to internal records file (JSON or CSV).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=os.getenv("LLM_PROVIDER", "openai"),
        choices=["openai", "google"],
        help="LLM provider to use (default: openai).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the LLM model name.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable debug-level logging.",
    )

    args = parser.parse_args()

    # ── Setup ────────────────────────────────
    _configure_logging(args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("  Agentic Financial Reconciliation System")
    logger.info("=" * 60)
    logger.info("Provider : %s", args.provider)
    logger.info("Source   : %s", args.source)
    logger.info("Internal : %s", args.internal)

    # ── Load data ────────────────────────────
    from agentic_reconciliation.tools.data_loader import load_datasets

    source_records, internal_records = load_datasets(
        args.source, args.internal
    )

    # ── Build LLM ────────────────────────────
    llm = _get_llm(args.provider, args.model)
    logger.info("LLM initialised: %s", llm.model_name if hasattr(llm, 'model_name') else args.model)

    # ── Build and run graph ──────────────────
    from agentic_reconciliation.graph import build_graph

    graph = build_graph(llm)

    initial_state = {
        "source_records": [r.model_dump() for r in source_records],
        "internal_records": [r.model_dump() for r in internal_records],
        "mismatches": [],
        "scored_mismatches": [],
        "report": "",
        "has_mismatches": False,
        "has_high_risk": False,
        "error": "",
    }

    logger.info("Running reconciliation pipeline …")
    final_state = graph.invoke(initial_state)

    # ── Output ───────────────────────────────
    if final_state.get("error"):
        logger.error("Pipeline completed with error: %s", final_state["error"])

    report = final_state.get("report", "")
    if report:
        print("\n" + "=" * 60)
        print("  RECONCILIATION REPORT")
        print("=" * 60 + "\n")
        print(report)
        print("\n" + "=" * 60)
        print(f"  Report also saved to: {pkg_dir / 'outputs' / 'reconciliation_report.md'}")
        print("=" * 60)
    else:
        logger.warning("No report was generated.")

    # Summary stats
    mismatches = final_state.get("mismatches", [])
    scored = final_state.get("scored_mismatches", [])
    logger.info(
        "Pipeline complete — %d mismatches detected, %d scored.",
        len(mismatches),
        len(scored),
    )


if __name__ == "__main__":
    main()
