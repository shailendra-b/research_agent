"""
News fetching helpers — NewsAPI (primary) and GDELT (fallback / supplement).
"""

import logging
import os
from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import quote

import requests

logger = logging.getLogger(__name__)

NEWSAPI_BASE = "https://newsapi.org/v2/everything"
GDELT_BASE = "https://api.gdeltproject.org/api/v2/doc/doc"


def _safe_get(url: str, params: dict, timeout: int = 20) -> Optional[dict]:
    """GET helper that swallows exceptions and returns None on failure."""
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.warning("News fetch error for %s: %s", url, exc)
        return None


def fetch_newsapi(
    company_name: str,
    ticker: str,
    api_key: str,
    days_back: int = 30,
    max_articles: int = 20,
) -> list[dict]:
    """
    Fetch English headlines from NewsAPI for the past N days.
    Returns a list of article dicts with title, description, url, source, publishedAt.
    """
    if not api_key:
        logger.warning("NEWSAPI_KEY not set — skipping NewsAPI")
        return []

    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    query = f'"{company_name}" OR "{ticker}"'

    params = {
        "q": query,
        "from": from_date,
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": max_articles,
        "apiKey": api_key,
    }

    data = _safe_get(NEWSAPI_BASE, params)
    if not data:
        return []

    articles = data.get("articles", [])
    return [
        {
            "title": a.get("title", ""),
            "description": a.get("description", ""),
            "url": a.get("url", ""),
            "source": a.get("source", {}).get("name", "Unknown"),
            "date": a.get("publishedAt", "")[:10],
        }
        for a in articles
        if a.get("title") and "[Removed]" not in a.get("title", "")
    ]


def fetch_gdelt(
    company_name: str,
    ticker: str,
    days_back: int = 14,
    max_records: int = 15,
) -> list[dict]:
    """
    Fetch news articles from the GDELT DOC 2.0 API.
    No API key required — fully open.
    Returns list of article dicts.
    """
    query = f'"{company_name}" OR "{ticker}"'
    params = {
        "query": query,
        "mode": "artlist",
        "maxrecords": max_records,
        "timespan": f"{days_back}d",
        "format": "json",
        "sort": "ToneDesc",
    }

    data = _safe_get(GDELT_BASE, params, timeout=30)
    if not data:
        return []

    articles = data.get("articles", [])
    return [
        {
            "title": a.get("title", ""),
            "description": a.get("seendates", ""),
            "url": a.get("url", ""),
            "source": a.get("domain", "Unknown"),
            "date": a.get("seendate", "")[:8],  # GDELT uses YYYYMMDDTHHMMSSZ
        }
        for a in articles
        if a.get("title")
    ]


def deduplicate_articles(articles: list[dict]) -> list[dict]:
    """Remove duplicate articles by URL."""
    seen_urls: set[str] = set()
    unique = []
    for article in articles:
        url = article.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique.append(article)
    return unique


def fetch_all_news(
    company_name: str,
    ticker: str,
    newsapi_key: Optional[str] = None,
    newsapi_days: int = 30,
    gdelt_days: int = 14,
) -> list[dict]:
    """
    Fetch news from NewsAPI + GDELT, deduplicate, and return combined list.
    Falls back to GDELT only if NewsAPI key is not set.
    """
    api_key = newsapi_key or os.getenv("NEWSAPI_KEY", "")

    newsapi_articles = fetch_newsapi(company_name, ticker, api_key, days_back=newsapi_days)
    gdelt_articles = fetch_gdelt(company_name, ticker, days_back=gdelt_days)

    combined = newsapi_articles + gdelt_articles
    return deduplicate_articles(combined)
