"""
GraphState TypedDict — single shared state object that flows through all nodes.
"""

import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict


class GraphState(TypedDict):
    """
    Shared state for the Company Deep-Dive Agent graph.
    All nodes read from and write to this typed dictionary.
    """

    # ── Input ─────────────────────────────────────────────────────────────────
    ticker: str              # Uppercase ticker symbol, e.g. "MSFT"
    company_name: str        # Resolved full name, e.g. "Microsoft Corporation"
    cik: str                 # SEC EDGAR Central Index Key (zero-padded to 10 digits)
    sector: str              # e.g. "Technology"
    industry: str            # e.g. "Software—Infrastructure"
    country: str             # e.g. "United States"

    # ── Sub-agent outputs (populated in parallel) ─────────────────────────────
    edgar_data: Optional[dict]       # Filing summaries, risk factors, insider activity
    yfinance_data: Optional[dict]    # Price, fundamentals, ratios
    news_data: Optional[dict]        # Headlines, sentiment scores
    wiki_data: Optional[dict]        # Business description, history
    valuation_data: Optional[dict]   # Peer comparables, EV/EBITDA, P/E

    # ── Synthesis ─────────────────────────────────────────────────────────────
    research_brief: Optional[str]    # Final LLM-written Markdown brief

    # ── Metadata ──────────────────────────────────────────────────────────────
    # Using operator.add so errors from parallel branches are all collected
    errors: Annotated[list[str], operator.add]
    cache_dir: str           # Path to run-specific cache directory
    run_timestamp: str       # ISO 8601 timestamp of the run
