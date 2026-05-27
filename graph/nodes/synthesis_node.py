"""
Synthesis Node — use the LLM to write the final structured research brief.
"""

import json
import logging
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import GraphState
from prompts.synthesis_brief import SYNTHESIS_SYSTEM_PROMPT, SYNTHESIS_USER_PROMPT
from tools.llm_loader import classify_llm_error, load_config, load_llm

logger = logging.getLogger(__name__)


def synthesis_node(state: GraphState) -> dict:
    """
    LangGraph node: orchestrate LLM to produce the full Markdown research brief.

    Reads:  all sub-agent data fields + state metadata
    Writes: research_brief
    """
    ticker = state["ticker"]
    company_name = state["company_name"]
    run_timestamp = state["run_timestamp"]
    run_date = run_timestamp[:10]

    logger.info("Synthesis: writing research brief for %s", ticker)

    # Resolve the active provider name so we can give targeted error messages
    try:
        import os
        _cfg = load_config()
        _active_provider = (
            os.getenv("DEEP_DIVE_LLM_PROVIDER")
            or _cfg.get("llm", {}).get("provider", "openai")
        )
    except Exception:
        _active_provider = "unknown"

    try:
        llm = load_llm(temperature=0.3)
    except ValueError as exc:
        # Missing API key — raised by load_llm pre-flight check
        logger.error("LLM load failed: %s", exc)
        raise RuntimeError(str(exc)) from exc

    # ── Build structured data bundle ──────────────────────────────────────────
    yf = state.get("yfinance_data") or {}
    edgar = state.get("edgar_data") or {}
    news = state.get("news_data") or {}
    wiki = state.get("wiki_data") or {}
    valuation = state.get("valuation_data") or {}

    data_bundle = {
        "ticker": ticker,
        "company_name": company_name,
        "sector": state.get("sector", "Unknown"),
        "industry": state.get("industry", "Unknown"),
        "country": state.get("country", "Unknown"),
        "cik": state.get("cik", ""),
        "run_date": run_date,
        "yfinance": yf,
        "edgar": edgar,
        "news": news,
        "wiki": wiki,
        "valuation": valuation,
    }

    # ── Pre-format helper values for the prompt template ─────────────────────
    def fmt_currency(val):
        if val is None:
            return "N/A"
        try:
            v = float(val)
            if v >= 1e12:
                return f"${v/1e12:.2f}T"
            elif v >= 1e9:
                return f"${v/1e9:.1f}B"
            elif v >= 1e6:
                return f"${v/1e6:.0f}M"
            return f"${v:,.0f}"
        except (ValueError, TypeError):
            return str(val)

    def fmt_pct(val):
        if val is None:
            return "N/A"
        try:
            return f"{float(val):.1f}%"
        except (ValueError, TypeError):
            return str(val)

    def fmt_val(val, decimals=2):
        if val is None:
            return "N/A"
        try:
            return f"{float(val):.{decimals}f}"
        except (ValueError, TypeError):
            return str(val)

    sentiment_score = news.get("sentiment_score", "Neutral")
    valuation_commentary = valuation.get("valuation_commentary", "Valuation data unavailable.")

    # Build peer table markdown
    peer_table_md = _build_peer_table_markdown(ticker, valuation)

    # Build top headlines markdown
    top_headlines_md = _build_headlines_markdown(news.get("top_headlines", []))

    # Build risk factors list
    risk_factors = edgar.get("risk_factors", [])
    risk_factors_md = (
        "\n".join(f"- {rf}" for rf in risk_factors)
        if risk_factors
        else "- Risk factor data unavailable — see EDGAR filing for full details."
    )

    # Build insider transactions table
    insider_table_md = _build_insider_table_markdown(edgar.get("insider_transactions", []))

    prompt = SYNTHESIS_USER_PROMPT.format(
        company_name=company_name,
        ticker=ticker,
        run_date=run_date,
        sector=state.get("sector", "Unknown"),
        industry=state.get("industry", "Unknown"),
        country=state.get("country", "Unknown"),
        cik=state.get("cik", "N/A"),
        run_timestamp=run_timestamp,
        data_json=json.dumps(data_bundle, indent=2, default=str)[:12000],  # Token budget
        # yFinance metrics pre-formatted
        market_cap=fmt_currency(yf.get("market_cap")),
        revenue_ttm=fmt_currency(yf.get("revenue_ttm")),
        gross_margin_pct=fmt_pct(yf.get("gross_margin_pct")),
        net_margin_pct=fmt_pct(yf.get("net_margin_pct")),
        free_cash_flow=fmt_currency(yf.get("free_cash_flow")),
        ev_ebitda=fmt_val(yf.get("ev_ebitda")),
        pe_ratio=fmt_val(yf.get("pe_ratio")),
        forward_pe=fmt_val(yf.get("forward_pe")),
        beta=fmt_val(yf.get("beta")),
        ytd_return_pct=fmt_pct(yf.get("ytd_return_pct")),
        **{
            "52w_low": fmt_val(yf.get("52w_low")),
            "52w_high": fmt_val(yf.get("52w_high")),
        },
        # Synthesis helpers
        sentiment_score=sentiment_score,
        valuation_commentary_preview=valuation_commentary[:200],
        sentiment_summary=news.get("sentiment_summary", "News data unavailable."),
        valuation_commentary=valuation_commentary,
        peer_table_markdown=peer_table_md,
        top_headlines_markdown=top_headlines_md,
        risk_factors_list=risk_factors_md,
        insider_table_markdown=insider_table_md,
        insider_commentary=edgar.get("insider_commentary", "Insider data unavailable."),
        wikipedia_url=wiki.get("wikipedia_url", f"https://en.wikipedia.org/wiki/{company_name.replace(' ', '_')}"),
        edgar_filing_type=edgar.get("filing_type", "10-K"),
        edgar_filing_date=edgar.get("filing_date", "Unknown"),
    )

    # ── LLM invocation ────────────────────────────────────────────────────────
    try:
        response = llm.invoke(
            [
                SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        research_brief = response.content.strip()
        logger.info(
            "Synthesis complete: %d characters, %d lines",
            len(research_brief),
            research_brief.count("\n"),
        )
    except Exception as exc:
        human_msg = classify_llm_error(exc, _active_provider)
        logger.error("Synthesis LLM call failed:\n%s", human_msg)
        # Surface the friendly message all the way to the CLI
        raise RuntimeError(human_msg) from exc

    return {"research_brief": research_brief}


# ── Private helpers ────────────────────────────────────────────────────────────

def _build_peer_table_markdown(target_ticker: str, valuation: dict) -> str:
    """Format the peer comparison as a Markdown table."""
    if not valuation or valuation.get("_unavailable"):
        return "*Peer comparison data unavailable.*"

    target = valuation.get("target_metrics") or {}
    peers = valuation.get("peers") or []

    def _fmt(val, dec=1):
        if val is None:
            return "N/A"
        return f"{float(val):.{dec}f}"

    def _fmt_cap(val):
        if val is None:
            return "N/A"
        v = float(val)
        if v >= 1e12:
            return f"${v/1e12:.1f}T"
        elif v >= 1e9:
            return f"${v/1e9:.0f}B"
        return f"${v/1e6:.0f}M"

    header = "| Ticker | Name | P/E | Fwd P/E | EV/EBITDA | Rev Growth | Gross Margin | Mkt Cap |"
    separator = "|--------|------|-----|---------|-----------|------------|--------------|---------|"
    rows = [header, separator]

    all_rows = ([target] if target else []) + peers
    for co in all_rows:
        if not co:
            continue
        marker = "**" if co.get("ticker") == target_ticker else ""
        rows.append(
            f"| {marker}{co.get('ticker', 'N/A')}{marker} "
            f"| {co.get('name', 'N/A')[:25]} "
            f"| {_fmt(co.get('pe'))} "
            f"| {_fmt(co.get('fwd_pe'))} "
            f"| {_fmt(co.get('ev_ebitda'))} "
            f"| {_fmt(co.get('rev_growth_pct'))}% "
            f"| {_fmt(co.get('gross_margin_pct'))}% "
            f"| {_fmt_cap(co.get('market_cap'))} |"
        )

    # Append flags
    flags = valuation.get("relative_flags", [])
    if flags:
        rows.append("")
        rows.append("**Notable outliers vs. sector median:**")
        for flag in flags:
            rows.append(f"- {flag}")

    return "\n".join(rows)


def _build_headlines_markdown(headlines: list[dict]) -> str:
    """Format top headlines as a Markdown list."""
    if not headlines:
        return "*No recent headlines available.*"
    lines = []
    emoji_map = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "⚪"}
    for h in headlines[:5]:
        emoji = emoji_map.get(h.get("sentiment", "NEUTRAL").upper(), "⚪")
        title = h.get("title", "No title")
        url = h.get("url", "#")
        source = h.get("source", "")
        date = h.get("date", "")
        lines.append(f"{emoji} [{title}]({url}) — *{source}*, {date}")
    return "\n".join(lines)


def _build_insider_table_markdown(transactions: list[dict]) -> str:
    """Format insider transactions as a Markdown table."""
    if not transactions:
        return "*No Form 4 insider transactions found in the past 90 days.*"

    header = "| Officer | Title | Type | Shares | Price | Date |"
    separator = "|---------|-------|------|--------|-------|------|"
    rows = [header, separator]

    for t in transactions[:10]:
        price = t.get("price_per_share") or 0
        price_str = f"${price:.2f}" if price else "N/A"
        shares = t.get("shares") or 0
        shares_str = f"{shares:,}" if shares else "N/A"
        rows.append(
            f"| {t.get('officer_name', 'Unknown')} "
            f"| {t.get('title', '')} "
            f"| {t.get('transaction_type', 'Unknown')} "
            f"| {shares_str} "
            f"| {price_str} "
            f"| {t.get('date', '')} |"
        )
    return "\n".join(rows)
