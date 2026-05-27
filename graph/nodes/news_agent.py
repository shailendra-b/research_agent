"""
News / GDELT Sub-Agent Node — fetch headlines and compute sentiment.
"""

import json
import logging
import os
import re
from pathlib import Path

from langchain_core.messages import HumanMessage

from graph.state import GraphState
from prompts.news_sentiment import SENTIMENT_CLASSIFICATION_PROMPT
from tools.llm_loader import load_llm
from tools.news_tools import fetch_all_news

logger = logging.getLogger(__name__)


def news_agent_node(state: GraphState) -> dict:
    """
    LangGraph node: fetch news and classify sentiment via LLM.

    Reads:  ticker, company_name, cache_dir
    Writes: news_data | errors
    """
    ticker = state["ticker"]
    company_name = state["company_name"]
    cache_dir = Path(state["cache_dir"])
    cache_file = cache_dir / "news_data.json"

    # ── Cache check ───────────────────────────────────────────────────────────
    if cache_file.exists():
        logger.info("News: loading from cache")
        try:
            return {"news_data": json.loads(cache_file.read_text()), "errors": []}
        except Exception:
            pass

    llm = load_llm()
    errors = []

    # ── Fetch articles ────────────────────────────────────────────────────────
    logger.info("News: fetching articles for %s (%s)", company_name, ticker)
    try:
        articles = fetch_all_news(
            company_name=company_name,
            ticker=ticker,
            newsapi_key=os.getenv("NEWSAPI_KEY", ""),
        )
    except Exception as exc:
        msg = f"[News] Article fetch failed: {exc}"
        logger.error(msg)
        return {"news_data": None, "errors": [msg]}

    if not articles:
        msg = f"[News] No articles found for {company_name} ({ticker})"
        logger.warning(msg)
        errors.append(msg)
        return {
            "news_data": {
                "sentiment_summary": "No recent news found.",
                "sentiment_score": "Neutral",
                "positive_pct": 0.0,
                "negative_pct": 0.0,
                "neutral_pct": 100.0,
                "top_headlines": [],
            },
            "errors": errors,
        }

    # ── Build headlines text for LLM ──────────────────────────────────────────
    headlines_lines = []
    for idx, article in enumerate(articles[:25]):
        title = article.get("title", "")
        desc = article.get("description", "")
        source = article.get("source", "")
        line = f"{idx}. [{source}] {title}"
        if desc:
            line += f" — {desc[:120]}"
        headlines_lines.append(line)

    headlines_text = "\n".join(headlines_lines)

    # ── LLM sentiment classification ──────────────────────────────────────────
    prompt = SENTIMENT_CLASSIFICATION_PROMPT.format(
        company_name=company_name,
        ticker=ticker,
        headlines_text=headlines_text,
    )

    sentiment_result = _classify_sentiment(llm, prompt)

    # ── Build structured output ───────────────────────────────────────────────
    classifications = sentiment_result.get("classifications", [])
    sentiments = [c.get("sentiment", "NEUTRAL").upper() for c in classifications]
    total = len(sentiments) if sentiments else 1

    positive_pct = round(sentiments.count("POSITIVE") / total * 100, 1)
    negative_pct = round(sentiments.count("NEGATIVE") / total * 100, 1)
    neutral_pct = round(sentiments.count("NEUTRAL") / total * 100, 1)

    # Attach per-article sentiment
    top_headlines = []
    for idx, article in enumerate(articles[:20]):
        classification = next(
            (c for c in classifications if c.get("index") == idx), {}
        )
        top_headlines.append(
            {
                "title": article.get("title", ""),
                "source": article.get("source", ""),
                "url": article.get("url", ""),
                "date": article.get("date", ""),
                "sentiment": classification.get("sentiment", "NEUTRAL"),
            }
        )

    news_data = {
        "sentiment_summary": sentiment_result.get("narrative", ""),
        "sentiment_score": sentiment_result.get("overall_sentiment", "Neutral"),
        "positive_pct": positive_pct,
        "negative_pct": negative_pct,
        "neutral_pct": neutral_pct,
        "top_headlines": top_headlines[:10],  # Top 10 in report
    }

    # ── Cache result ──────────────────────────────────────────────────────────
    try:
        cache_file.write_text(json.dumps(news_data, default=str))
    except Exception:
        pass

    logger.info(
        "News agent complete: %d articles, sentiment=%s",
        len(articles),
        news_data["sentiment_score"],
    )
    return {"news_data": news_data, "errors": errors}


def _classify_sentiment(llm, prompt: str) -> dict:
    """
    Call LLM for sentiment classification.
    Returns parsed JSON dict or fallback dict on failure.
    """
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("Sentiment JSON parse failed: %s", exc)
        return {
            "classifications": [],
            "narrative": "Sentiment analysis could not be parsed.",
            "overall_sentiment": "Neutral",
        }
    except Exception as exc:
        logger.error("Sentiment LLM call failed: %s", exc)
        return {
            "classifications": [],
            "narrative": f"Sentiment analysis failed: {exc}",
            "overall_sentiment": "Neutral",
        }
