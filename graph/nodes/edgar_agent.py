"""
EDGAR Sub-Agent Node — extract insights from SEC filings.
Fetches 10-K/10-Q, parses Item 1/1A/7, and Form 4 insider transactions.
"""

import logging
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import GraphState
from prompts.edgar_summarizer import (
    BUSINESS_SUMMARY_PROMPT,
    INSIDER_COMMENTARY_PROMPT,
    MDA_SUMMARY_PROMPT,
    RISK_FACTORS_PROMPT,
)
from tools.edgar_tools import (
    extract_section,
    fetch_filing_html,
    fetch_form4_filings,
    fetch_submissions,
    get_latest_filing_url,
    parse_form4_transactions,
)
from tools.llm_loader import load_llm

logger = logging.getLogger(__name__)


def edgar_agent_node(state: GraphState) -> dict:
    """
    LangGraph node: fetch and summarize SEC filings and insider transactions.

    Reads:  ticker, company_name, cik, cache_dir
    Writes: edgar_data | errors
    """
    ticker = state["ticker"]
    company_name = state["company_name"]
    cik = state.get("cik", "")
    cache_dir = Path(state["cache_dir"])

    if not cik:
        msg = f"[EDGAR] No CIK available for {ticker} — skipping EDGAR agent."
        logger.warning(msg)
        return {"edgar_data": None, "errors": [msg]}

    llm = load_llm()

    # ── Fetch submissions JSON ──────────────────────────────────────────────────
    try:
        submissions = fetch_submissions(cik)
    except Exception as exc:
        msg = f"[EDGAR] Failed to fetch submissions for CIK {cik}: {exc}"
        logger.error(msg)
        return {"edgar_data": None, "errors": [msg]}

    # ── Resolve latest 10-K or 10-Q URL ──────────────────────────────────────
    filing_info = get_latest_filing_url(submissions, ["10-K", "10-Q"])
    if not filing_info:
        msg = f"[EDGAR] No 10-K or 10-Q filing found for {ticker}."
        logger.warning(msg)
        return {"edgar_data": None, "errors": [msg]}

    logger.info(
        "EDGAR: found %s filing dated %s", filing_info["form"], filing_info["date"]
    )

    # ── Download filing HTML ──────────────────────────────────────────────────
    html = fetch_filing_html(filing_info, cache_dir)
    if not html:
        msg = f"[EDGAR] Failed to download {filing_info['form']} filing HTML."
        logger.warning(msg)
        return {"edgar_data": None, "errors": [msg]}

    # ── Extract and summarize sections ────────────────────────────────────────
    business_text = extract_section(html, ["item 1.", "item 1 ", "business"], max_chars=20000)
    risk_text = extract_section(html, ["item 1a.", "risk factors"], max_chars=20000)
    mda_text = extract_section(html, ["item 7.", "management", "discussion and analysis"], max_chars=20000)

    business_summary = _summarize(llm, BUSINESS_SUMMARY_PROMPT.format(text=business_text[:15000]))
    risk_factors_raw = _summarize(llm, RISK_FACTORS_PROMPT.format(text=risk_text[:15000]))
    mda_summary = _summarize(llm, MDA_SUMMARY_PROMPT.format(text=mda_text[:15000]))

    # Parse risk factors list
    risk_factors = _parse_numbered_list(risk_factors_raw)

    # ── Form 4 insider transactions ───────────────────────────────────────────
    raw_form4 = fetch_form4_filings(cik, days_back=90, cache_dir=cache_dir)
    insider_transactions = parse_form4_transactions(raw_form4)

    # Build text summary for commentary
    if insider_transactions:
        tx_lines = [
            f"- {t['officer_name']}: {t['transaction_type']} | "
            f"Date: {t['date']}"
            for t in insider_transactions[:15]
        ]
        transactions_text = "\n".join(tx_lines)
    else:
        transactions_text = "No Form 4 transactions found in the past 90 days."

    insider_commentary = _summarize(
        llm,
        INSIDER_COMMENTARY_PROMPT.format(
            company_name=company_name,
            ticker=ticker,
            transactions_text=transactions_text,
        ),
    )

    edgar_data = {
        "filing_type": filing_info["form"],
        "filing_date": filing_info["date"],
        "business_summary": business_summary,
        "risk_factors": risk_factors,
        "mda_summary": mda_summary,
        "insider_transactions": insider_transactions,
        "insider_commentary": insider_commentary,
        "filing_url": filing_info.get("index_url", ""),
    }

    logger.info("EDGAR agent complete for %s", ticker)
    return {"edgar_data": edgar_data, "errors": []}


def _summarize(llm, prompt_text: str) -> str:
    """Call LLM with a prompt and return the string response."""
    try:
        response = llm.invoke([HumanMessage(content=prompt_text)])
        return response.content.strip()
    except Exception as exc:
        logger.error("LLM summarization failed: %s", exc)
        return f"Summarization failed: {exc}"


def _parse_numbered_list(text: str) -> list[str]:
    """Parse a numbered list from LLM output into a Python list."""
    import re

    lines = text.strip().split("\n")
    items = []
    for line in lines:
        clean = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
        if clean and len(clean) > 10:
            items.append(clean)
    return items[:7]  # Cap at 7 risk factors
