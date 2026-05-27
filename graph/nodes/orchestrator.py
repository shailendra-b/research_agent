"""
Orchestrator Node — entry point.
Validates ticker, resolves company metadata, sets up cache directory.
"""

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

from graph.state import GraphState
from tools.edgar_tools import resolve_cik
from tools.yfinance_tools import _YF_SESSION  # shared SSL-safe session

logger = logging.getLogger(__name__)


def orchestrator_node(state: GraphState) -> dict:
    """
    LangGraph node: validate and enrich the ticker, create cache directory.

    Reads:  state["ticker"], state["cache_dir"] (optional override)
    Writes: company_name, cik, sector, industry, country, cache_dir, run_timestamp
    Exits:  On invalid ticker (sys.exit with clear message)
    """
    ticker = state["ticker"].upper().strip()
    logger.info("Orchestrator: resolving ticker '%s'", ticker)

    # ── Resolve company metadata via yFinance ──────────────────────────────────
    try:
        yf_ticker = yf.Ticker(ticker, session=_YF_SESSION)
        info = yf_ticker.info or {}
    except Exception as exc:
        _fatal(f"Failed to fetch yFinance data for '{ticker}': {exc}")

    company_name = info.get("longName") or info.get("shortName")
    if not company_name:
        _fatal(
            f"Ticker '{ticker}' could not be resolved to a company name. "
            "Please check the symbol and try again."
        )

    sector = info.get("sector", "Unknown")
    industry = info.get("industry", "Unknown")
    country = info.get("country", "Unknown")

    logger.info("Resolved: %s | Sector: %s | Industry: %s", company_name, sector, industry)

    # ── Resolve CIK from SEC EDGAR ─────────────────────────────────────────────
    cik = ""
    try:
        cik = resolve_cik(ticker) or ""
        if cik:
            logger.info("Resolved CIK: %s", cik)
        else:
            logger.warning(
                "CIK not found for ticker '%s' — EDGAR sub-agent will be limited.", ticker
            )
    except Exception as exc:
        logger.warning("CIK resolution error: %s", exc)

    # ── Set up run-specific cache directory ───────────────────────────────────
    run_date = datetime.now(timezone.utc).strftime("%Y%m%d")
    run_timestamp = datetime.now(timezone.utc).isoformat()

    # Respect an existing cache_dir if explicitly provided
    cache_dir_str = state.get("cache_dir", "")
    if not cache_dir_str:
        cache_dir_str = str(Path("cache") / f"{ticker}_{run_date}")

    cache_path = Path(cache_dir_str)
    cache_path.mkdir(parents=True, exist_ok=True)
    logger.info("Cache directory: %s", cache_path.resolve())

    return {
        "ticker": ticker,
        "company_name": company_name,
        "cik": cik,
        "sector": sector,
        "industry": industry,
        "country": country,
        "cache_dir": str(cache_path),
        "run_timestamp": run_timestamp,
        "errors": [],
    }


def _fatal(message: str) -> None:
    """Print a clear error and exit — used before any sub-agents are spawned."""
    from rich.console import Console  # noqa: PLC0415

    console = Console(stderr=True)
    console.print(f"\n[bold red]ERROR:[/bold red] {message}\n")
    sys.exit(1)
