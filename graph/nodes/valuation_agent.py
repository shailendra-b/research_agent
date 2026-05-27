"""
Valuation Sub-Agent Node — peer comparison and relative valuation.
"""

import json
import logging
import statistics
from pathlib import Path
from typing import Optional

import yfinance as yf
from langchain_core.messages import HumanMessage

from graph.state import GraphState
from prompts.valuation_commentary import VALUATION_COMMENTARY_PROMPT
from tools.llm_loader import load_llm
from tools.yfinance_tools import _YF_SESSION, create_ticker, fetch_ticker_info

logger = logging.getLogger(__name__)

# Hardcoded peer map for common tickers / sectors
PEER_FALLBACK_MAP: dict[str, list[str]] = {
    # Mega-cap tech
    "AAPL": ["MSFT", "GOOGL", "AMZN", "META", "NVDA"],
    "MSFT": ["AAPL", "GOOGL", "AMZN", "META", "NVDA"],
    "GOOGL": ["META", "MSFT", "AAPL", "AMZN", "NFLX"],
    "GOOG": ["META", "MSFT", "AAPL", "AMZN", "NFLX"],
    "AMZN": ["MSFT", "GOOGL", "AAPL", "WMT", "JD"],
    "META": ["SNAP", "GOOGL", "PINS", "TWTR", "TTWO"],
    "NVDA": ["AMD", "INTC", "QCOM", "AVGO", "TSM"],
    "AMD": ["NVDA", "INTC", "QCOM", "AVGO", "MRVL"],
    "INTC": ["AMD", "NVDA", "QCOM", "TSM", "AVGO"],
    # EV / Auto
    "TSLA": ["GM", "F", "NIO", "RIVN", "LCID"],
    "RIVN": ["TSLA", "LCID", "NIO", "GM", "F"],
    # Fintech / Finance
    "JPM": ["BAC", "WFC", "GS", "MS", "C"],
    "BAC": ["JPM", "WFC", "GS", "MS", "C"],
    "V": ["MA", "PYPL", "AXP", "SQ", "FIS"],
    "MA": ["V", "PYPL", "AXP", "SQ", "FIS"],
    # Healthcare
    "JNJ": ["PFE", "MRK", "ABT", "BMY", "AMGN"],
    "PFE": ["JNJ", "MRK", "ABT", "BMY", "AMGN"],
    # Energy
    "XOM": ["CVX", "BP", "SHEL", "COP", "PXD"],
    "CVX": ["XOM", "BP", "SHEL", "COP", "PXD"],
    # Retail
    "WMT": ["TGT", "COST", "AMZN", "KR", "DG"],
    "TGT": ["WMT", "COST", "AMZN", "KR", "DG"],
}

PEER_METRICS = ["trailingPE", "forwardPE", "enterpriseToEbitda", "revenueGrowth", "grossMargins", "marketCap"]


def valuation_agent_node(state: GraphState) -> dict:
    """
    LangGraph node: build peer comparison table and generate valuation commentary.

    Reads:  ticker, company_name, cache_dir, industry (from state)
    Writes: valuation_data | errors
    """
    ticker = state["ticker"]
    company_name = state["company_name"]
    industry = state.get("industry", "")
    cache_dir = Path(state["cache_dir"])
    cache_file = cache_dir / "valuation_data.json"

    # ── Cache check ───────────────────────────────────────────────────────────
    if cache_file.exists():
        logger.info("Valuation: loading from cache")
        try:
            return {"valuation_data": json.loads(cache_file.read_text()), "errors": []}
        except Exception:
            pass

    llm = load_llm()
    errors = []

    # ── Identify peers ────────────────────────────────────────────────────────
    peers = _identify_peers(ticker, industry)
    logger.info("Valuation: comparing %s with peers %s", ticker, peers)

    # ── Fetch target company metrics ──────────────────────────────────────────
    # fetch_ticker_info expects a yf.Ticker object (uses shared session + retry)
    target_info = fetch_ticker_info(create_ticker(ticker))
    target_metrics = _extract_metrics(ticker, target_info)

    # ── Fetch peer metrics ────────────────────────────────────────────────────
    peers_data = []
    for peer_ticker in peers[:5]:
        try:
            peer_info = fetch_ticker_info(create_ticker(peer_ticker))
            peer_m = _extract_metrics(peer_ticker, peer_info)
            if peer_m:
                peers_data.append(peer_m)
        except Exception as exc:
            logger.warning("Failed to fetch peer data for %s: %s", peer_ticker, exc)

    # ── Compute sector medians ────────────────────────────────────────────────
    sector_medians = _compute_medians(peers_data)

    # ── Flag outliers ─────────────────────────────────────────────────────────
    relative_flags = _compute_flags(target_metrics, sector_medians)

    # ── Build comparison table text for LLM ──────────────────────────────────
    all_companies = [target_metrics] + peers_data
    table_text = _build_table_text(all_companies, target_ticker=ticker)
    medians_text = _format_medians(sector_medians)
    flags_text = "\n".join(relative_flags) if relative_flags else "No significant outliers detected."

    # ── LLM valuation commentary ──────────────────────────────────────────────
    prompt = VALUATION_COMMENTARY_PROMPT.format(
        company_name=company_name,
        ticker=ticker,
        table_text=table_text,
        medians_text=medians_text,
        flags_text=flags_text,
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        valuation_commentary = response.content.strip()
    except Exception as exc:
        msg = f"[Valuation] LLM commentary failed: {exc}"
        logger.error(msg)
        valuation_commentary = "Valuation commentary unavailable."
        errors.append(msg)

    valuation_data = {
        "target_metrics": target_metrics,
        "peers": peers_data,
        "sector_medians": sector_medians,
        "valuation_commentary": valuation_commentary,
        "relative_flags": relative_flags,
        "peer_tickers": peers,
    }

    # ── Cache result ──────────────────────────────────────────────────────────
    try:
        cache_file.write_text(json.dumps(valuation_data, default=str))
    except Exception:
        pass

    logger.info("Valuation agent complete for %s", ticker)
    return {"valuation_data": valuation_data, "errors": errors}


def _identify_peers(ticker: str, industry: str) -> list[str]:
    """Return list of peer tickers via fallback map or yFinance industry scan."""
    if ticker in PEER_FALLBACK_MAP:
        return PEER_FALLBACK_MAP[ticker]

    # Try yFinance recommendations (use shared SSL-safe session)
    try:
        recs = yf.Ticker(ticker, session=_YF_SESSION).recommendations
        if recs is not None and not recs.empty:
            # recommendations may contain peer analyst coverage info
            pass
    except Exception:
        pass

    # Generic fallback: look up peers in same industry via yFinance screener
    # (limited without premium API — use fallback map for common sectors)
    logger.warning("No peer map found for %s — using empty peer list", ticker)
    return []


def _extract_metrics(ticker: str, info: dict) -> Optional[dict]:
    """Extract valuation metrics from yFinance .info dict."""
    if not info:
        return None

    def _safe(key: str) -> Optional[float]:
        val = info.get(key)
        try:
            return float(val) if val is not None else None
        except (ValueError, TypeError):
            return None

    rev_growth = _safe("revenueGrowth")
    gross_margins = _safe("grossMargins")

    return {
        "ticker": ticker,
        "name": info.get("shortName") or info.get("longName") or ticker,
        "pe": _safe("trailingPE"),
        "fwd_pe": _safe("forwardPE"),
        "ev_ebitda": _safe("enterpriseToEbitda"),
        "rev_growth_pct": round(rev_growth * 100, 1) if rev_growth else None,
        "gross_margin_pct": round(gross_margins * 100, 1) if gross_margins else None,
        "market_cap": _safe("marketCap"),
    }


def _compute_medians(peers_data: list[dict]) -> dict:
    """Compute median of each numeric metric across peer group."""
    fields = ["pe", "fwd_pe", "ev_ebitda", "rev_growth_pct", "gross_margin_pct"]
    medians = {}
    for field in fields:
        vals = [p[field] for p in peers_data if p and p.get(field) is not None]
        medians[field] = round(statistics.median(vals), 2) if vals else None
    return medians


def _compute_flags(target: Optional[dict], medians: dict, threshold: float = 0.20) -> list[str]:
    """Flag metrics where target differs from sector median by more than threshold."""
    if not target:
        return []
    flags = []
    label_map = {
        "pe": "P/E",
        "fwd_pe": "Forward P/E",
        "ev_ebitda": "EV/EBITDA",
        "rev_growth_pct": "Revenue Growth",
        "gross_margin_pct": "Gross Margin",
    }
    for field, label in label_map.items():
        target_val = target.get(field)
        median_val = medians.get(field)
        if target_val is None or median_val is None or median_val == 0:
            continue
        diff = (target_val - median_val) / abs(median_val)
        if abs(diff) > threshold:
            direction = "above" if diff > 0 else "below"
            flags.append(
                f"{label} {abs(diff)*100:.0f}% {direction} sector median "
                f"({target_val:.1f}x vs {median_val:.1f}x median)"
            )
    return flags


def _build_table_text(companies: list[dict], target_ticker: str) -> str:
    """Build a plain-text comparison table for the LLM prompt."""
    header = (
        f"{'Ticker':<8} {'Name':<30} {'P/E':>8} {'Fwd P/E':>8} "
        f"{'EV/EBITDA':>10} {'Rev Gr%':>8} {'GM%':>8} {'Mkt Cap':>14}"
    )
    sep = "-" * len(header)
    rows = [header, sep]

    def _fmt(val, decimals=1):
        if val is None:
            return "N/A"
        return f"{val:.{decimals}f}"

    def _fmt_cap(val):
        if val is None:
            return "N/A"
        if val >= 1e12:
            return f"${val/1e12:.2f}T"
        elif val >= 1e9:
            return f"${val/1e9:.1f}B"
        return f"${val/1e6:.0f}M"

    for co in companies:
        if not co:
            continue
        marker = "★ " if co["ticker"] == target_ticker else "  "
        rows.append(
            f"{marker}{co['ticker']:<6} {co['name'][:28]:<30} "
            f"{_fmt(co['pe']):>8} {_fmt(co['fwd_pe']):>8} "
            f"{_fmt(co['ev_ebitda']):>10} {_fmt(co['rev_growth_pct']):>8} "
            f"{_fmt(co['gross_margin_pct']):>8} {_fmt_cap(co['market_cap']):>14}"
        )

    return "\n".join(rows)


def _format_medians(medians: dict) -> str:
    lines = []
    labels = {
        "pe": "P/E",
        "fwd_pe": "Forward P/E",
        "ev_ebitda": "EV/EBITDA",
        "rev_growth_pct": "Revenue Growth %",
        "gross_margin_pct": "Gross Margin %",
    }
    for k, label in labels.items():
        val = medians.get(k)
        lines.append(f"  {label}: {f'{val:.1f}' if val is not None else 'N/A'}")
    return "\n".join(lines)
