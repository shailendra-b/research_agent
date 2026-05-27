"""
Merge / Reduce Node — collect all sub-agent outputs and handle partial failures.
"""

import logging

from graph.state import GraphState

logger = logging.getLogger(__name__)

PLACEHOLDER = "Data unavailable — the sub-agent did not return results."


def merge_node(state: GraphState) -> dict:
    """
    LangGraph node: validate and normalize all sub-agent outputs.

    Runs after all five parallel branches complete.
    Substitutes 'Data unavailable' placeholders for failed agents.
    Aborts if BOTH yfinance_data and edgar_data are missing.

    Reads:  edgar_data, yfinance_data, news_data, wiki_data, valuation_data, errors
    Writes: (same fields, normalized) | may raise RuntimeError
    """
    updates: dict = {}
    errors: list[str] = list(state.get("errors", []))

    # ── Validate and normalize each sub-agent output ──────────────────────────
    for field, agent_name in [
        ("edgar_data", "EDGAR"),
        ("yfinance_data", "yFinance"),
        ("news_data", "News/GDELT"),
        ("wiki_data", "Wikipedia"),
        ("valuation_data", "Valuation"),
    ]:
        value = state.get(field)
        if value is None:
            error_msg = f"[Merge] {agent_name} agent returned no data — using placeholder."
            logger.warning(error_msg)
            errors.append(error_msg)
            updates[field] = {"_unavailable": True, "message": PLACEHOLDER}
        else:
            logger.info("[Merge] %s data: OK (%d keys)", agent_name, len(value))

    # ── Hard abort condition ──────────────────────────────────────────────────
    if state.get("yfinance_data") is None and state.get("edgar_data") is None:
        raise RuntimeError(
            "Both yFinance and EDGAR sub-agents failed. "
            "Cannot generate a meaningful research brief. "
            "Please check your ticker symbol and network connectivity."
        )

    # ── Log summary ───────────────────────────────────────────────────────────
    available_agents = [
        name
        for field, name in [
            ("edgar_data", "EDGAR"),
            ("yfinance_data", "yFinance"),
            ("news_data", "News"),
            ("wiki_data", "Wikipedia"),
            ("valuation_data", "Valuation"),
        ]
        if state.get(field) is not None
    ]
    logger.info(
        "Merge complete: %d/%d agents successful: %s",
        len(available_agents),
        5,
        ", ".join(available_agents),
    )

    return {**updates, "errors": errors}
