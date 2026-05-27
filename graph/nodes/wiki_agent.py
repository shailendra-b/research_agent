"""
Wikipedia Sub-Agent Node — fetch company background and history.
"""

import json
import logging
from pathlib import Path

from langchain_core.messages import HumanMessage

from graph.state import GraphState
from prompts.wiki_summarizer import WIKI_SUMMARY_PROMPT
from tools.llm_loader import load_llm
from tools.wiki_tools import (
    extract_key_items,
    extract_relevant_sections,
    fetch_wikipedia_page,
    parse_founded_year,
    parse_headquarters,
    search_wikipedia,
)

logger = logging.getLogger(__name__)


def wiki_agent_node(state: GraphState) -> dict:
    """
    LangGraph node: fetch Wikipedia content and generate investment summary.

    Reads:  company_name, cache_dir
    Writes: wiki_data | errors
    """
    company_name = state["company_name"]
    ticker = state["ticker"]
    cache_dir = Path(state["cache_dir"])
    cache_file = cache_dir / "wiki_data.json"

    # ── Cache check ───────────────────────────────────────────────────────────
    if cache_file.exists():
        logger.info("Wiki: loading from cache")
        try:
            return {"wiki_data": json.loads(cache_file.read_text()), "errors": []}
        except Exception:
            pass

    llm = load_llm()
    errors = []

    # ── Search and fetch Wikipedia page ──────────────────────────────────────
    logger.info("Wiki: searching for '%s'", company_name)
    title = search_wikipedia(company_name)
    if not title:
        # Fallback: try ticker
        title = search_wikipedia(f"{company_name} company")

    if not title:
        msg = f"[Wiki] No Wikipedia page found for '{company_name}'"
        logger.warning(msg)
        return {"wiki_data": None, "errors": [msg]}

    page = fetch_wikipedia_page(title)
    if not page:
        msg = f"[Wiki] Failed to fetch Wikipedia page for '{title}'"
        logger.warning(msg)
        return {"wiki_data": None, "errors": [msg]}

    content = page.content
    page_url = page.url

    # ── Extract structured metadata ───────────────────────────────────────────
    founded_year = parse_founded_year(content)
    headquarters = parse_headquarters(content)
    key_products = extract_key_items(content, "products", max_items=8)
    key_subsidiaries = extract_key_items(content, "subsidiaries", max_items=6)

    # ── Extract relevant sections for LLM summarization ──────────────────────
    relevant_text = extract_relevant_sections(content, max_chars=8000)

    # ── LLM summary ──────────────────────────────────────────────────────────
    prompt = WIKI_SUMMARY_PROMPT.format(
        company_name=company_name,
        content=relevant_text,
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        business_summary = response.content.strip()
    except Exception as exc:
        msg = f"[Wiki] LLM summarization failed: {exc}"
        logger.error(msg)
        business_summary = relevant_text[:500]
        errors.append(msg)

    wiki_data = {
        "business_summary": business_summary,
        "founded_year": founded_year or "Unknown",
        "headquarters": headquarters or "Unknown",
        "key_products": key_products,
        "key_subsidiaries": key_subsidiaries,
        "wikipedia_url": page_url,
        "wikipedia_title": title,
    }

    # ── Cache result ──────────────────────────────────────────────────────────
    try:
        cache_file.write_text(json.dumps(wiki_data))
    except Exception:
        pass

    logger.info("Wiki agent complete for %s", company_name)
    return {"wiki_data": wiki_data, "errors": errors}
