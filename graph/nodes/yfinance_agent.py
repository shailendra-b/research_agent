"""
yFinance Sub-Agent Node — fetch price, fundamentals, and financial ratios.
"""

import json
import logging
from pathlib import Path

from graph.state import GraphState
from tools.yfinance_tools import (
    compute_derived_metrics,
    create_ticker,
    fetch_financials,
    fetch_price_history,
    fetch_ticker_info,
)

logger = logging.getLogger(__name__)


def yfinance_agent_node(state: GraphState) -> dict:
    """
    LangGraph node: fetch yFinance data and compute derived financial metrics.

    A single yf.Ticker object is created once and shared across all three
    fetch functions to avoid creating redundant HTTP sessions (which was the
    root cause of Yahoo Finance 429 / "Too Many Requests" errors).

    Reads:  ticker, cache_dir
    Writes: yfinance_data | errors
    """
    ticker = state["ticker"]
    cache_dir = Path(state["cache_dir"])
    cache_file = cache_dir / "yfinance_data.json"

    # ── Cache check ───────────────────────────────────────────────────────────
    if cache_file.exists():
        logger.info("yFinance: loading from cache %s", cache_file)
        try:
            return {"yfinance_data": json.loads(cache_file.read_text()), "errors": []}
        except Exception:
            pass  # Cache corrupted — re-fetch

    logger.info("yFinance: fetching data for %s", ticker)

    # ── Single Ticker object shared across all fetches ────────────────────────
    # Creating one yf.Ticker (and one underlying HTTP session) and reusing it
    # prevents the burst of parallel TCP connections that triggers rate limits.
    t = create_ticker(ticker)

    errors = []

    info = fetch_ticker_info(t)
    if not info:
        msg = f"[yFinance] Empty .info response for {ticker}"
        logger.warning(msg)
        errors.append(msg)

    financials = {}
    try:
        financials = fetch_financials(t)
    except Exception as exc:
        msg = f"[yFinance] Financials fetch failed: {exc}"
        logger.warning(msg)
        errors.append(msg)

    price_data = None
    try:
        price_data = fetch_price_history(t)
    except Exception as exc:
        msg = f"[yFinance] Price history fetch failed: {exc}"
        logger.warning(msg)
        errors.append(msg)

    # ── Compute metrics ───────────────────────────────────────────────────────
    try:
        yfinance_data = compute_derived_metrics(info, financials, price_data)
    except Exception as exc:
        msg = f"[yFinance] Metric computation failed: {exc}"
        logger.error(msg)
        return {"yfinance_data": None, "errors": errors + [msg]}

    if not yfinance_data.get("price") and not yfinance_data.get("market_cap"):
        msg = f"[yFinance] No meaningful data returned for {ticker}"
        logger.warning(msg)
        errors.append(msg)

    # ── Cache result ──────────────────────────────────────────────────────────
    try:
        cache_file.write_text(json.dumps(yfinance_data, default=str))
    except Exception as exc:
        logger.warning("Failed to cache yFinance data: %s", exc)

    logger.info("yFinance agent complete for %s", ticker)
    return {"yfinance_data": yfinance_data, "errors": errors}
