"""
EDGAR API helper functions.
Wraps SEC REST endpoints for submissions, filings, and Form 4 insider data.
"""

import json
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# SEC requires a descriptive User-Agent header
HEADERS = {
    "User-Agent": "CompanyDeepDiveAgent/1.0 research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

BASE_SUBMISSIONS = "https://data.sec.gov/submissions"
BASE_EFTS = "https://efts.sec.gov/LATEST/search-index"
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar/full-index"


def _get(url: str, params: Optional[dict] = None, retries: int = 3) -> requests.Response:
    """Rate-limited GET with retry logic (SEC allows ~10 req/sec)."""
    for attempt in range(retries):
        try:
            time.sleep(0.12)  # ~8 req/sec — safely under SEC limit
            resp = requests.get(url, headers=HEADERS, params=params, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            if attempt == retries - 1:
                raise
            logger.warning("EDGAR request failed (attempt %d): %s", attempt + 1, exc)
            time.sleep(2 ** attempt)
    raise RuntimeError("Unreachable")


def fetch_submissions(cik: str) -> dict:
    """
    Fetch the submissions JSON for a given CIK.
    Returns raw JSON with company info and recent filings.
    """
    padded_cik = cik.zfill(10)
    url = f"{BASE_SUBMISSIONS}/CIK{padded_cik}.json"
    logger.info("Fetching EDGAR submissions: %s", url)
    resp = _get(url)
    return resp.json()


def resolve_cik(ticker: str) -> Optional[str]:
    """
    Resolve a ticker symbol to a CIK using the EDGAR full-text search API.
    Returns zero-padded 10-digit CIK or None if not found.
    """
    url = "https://efts.sec.gov/LATEST/search-index"
    params = {"q": f'"{ticker}"', "dateRange": "custom", "forms": "10-K"}
    try:
        resp = _get(url, params=params)
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        if hits:
            entity_id = hits[0].get("_source", {}).get("entity_id", "")
            if entity_id:
                return str(entity_id).zfill(10)
    except Exception as exc:
        logger.warning("CIK resolution via EFTS failed: %s", exc)

    # Fallback: company tickers JSON (more reliable)
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=HEADERS,
            timeout=20,
        )
        resp.raise_for_status()
        tickers_map = resp.json()
        for _idx, company in tickers_map.items():
            if company.get("ticker", "").upper() == ticker.upper():
                return str(company["cik_str"]).zfill(10)
    except Exception as exc:
        logger.warning("CIK resolution via company_tickers.json failed: %s", exc)

    return None


def get_latest_filing_url(submissions: dict, form_types: list[str] = None) -> Optional[dict]:
    """
    Find the most recent filing of the given type(s) from a submissions JSON.
    Returns a dict with keys: form, date, accession_number, primary_document.
    """
    if form_types is None:
        form_types = ["10-K", "10-Q"]

    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    primary_docs = recent.get("primaryDocument", [])

    for i, form in enumerate(forms):
        if form in form_types:
            accession_clean = accessions[i].replace("-", "")
            padded_cik = str(submissions.get("cik", "")).zfill(10)
            base_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(padded_cik)}/{accession_clean}/"
            )
            return {
                "form": form,
                "date": dates[i],
                "accession_number": accessions[i],
                "primary_document": primary_docs[i] if i < len(primary_docs) else "",
                "index_url": f"{base_url}{primary_docs[i]}" if i < len(primary_docs) else "",
                "base_url": base_url,
            }
    return None


def fetch_filing_html(filing_info: dict, cache_dir: Path) -> Optional[str]:
    """
    Download the HTML for a specific SEC filing.
    Caches the result to avoid re-downloading.
    Returns raw HTML string or None on failure.
    """
    cache_file = cache_dir / f"edgar_{filing_info['form']}_{filing_info['date']}.html"
    if cache_file.exists():
        logger.info("Loading EDGAR filing from cache: %s", cache_file)
        return cache_file.read_text(encoding="utf-8", errors="replace")

    url = filing_info.get("index_url", "")
    if not url:
        logger.warning("No filing URL resolved for %s", filing_info)
        return None

    logger.info("Downloading EDGAR filing: %s", url)
    try:
        resp = _get(url)
        html = resp.text
        cache_file.write_text(html, encoding="utf-8")
        return html
    except Exception as exc:
        logger.error("Failed to download EDGAR filing: %s", exc)
        return None


def extract_section(html: str, section_keywords: list[str], max_chars: int = 25000) -> str:
    """
    Extract text from an SEC filing HTML near the given section headings.
    Uses heuristic heading search, returns raw text truncated to max_chars.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Remove script / style tags
    for tag in soup(["script", "style"]):
        tag.decompose()

    full_text = soup.get_text(separator="\n")
    lines = [line.strip() for line in full_text.split("\n") if line.strip()]

    for keyword in section_keywords:
        kw_lower = keyword.lower()
        for idx, line in enumerate(lines):
            if kw_lower in line.lower() and len(line) < 120:
                # Found heading — grab content up to next major heading
                content_lines = []
                for subsequent_line in lines[idx + 1 : idx + 600]:
                    if any(
                        stop_kw in subsequent_line.lower()
                        for stop_kw in ["item 2", "item 3", "item 7a", "item 8", "item 9"]
                        if stop_kw not in kw_lower
                    ):
                        break
                    content_lines.append(subsequent_line)
                extracted = "\n".join(content_lines)
                if len(extracted) > 200:
                    return extracted[:max_chars]

    # Fallback: return first max_chars of the full text
    return full_text[:max_chars]


def fetch_form4_filings(cik: str, days_back: int = 90, cache_dir: Optional[Path] = None) -> list[dict]:
    """
    Fetch Form 4 (insider transaction) filings for the past N days.
    Returns a list of raw filing dicts.
    """
    cache_file = (cache_dir / "form4_raw.json") if cache_dir else None
    if cache_file and cache_file.exists():
        logger.info("Loading Form 4 data from cache")
        return json.loads(cache_file.read_text())

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=days_back)

    params = {
        "q": f'"{cik}"',
        "dateRange": "custom",
        "startdt": str(start_date),
        "enddt": str(end_date),
        "forms": "4",
        "_source": "period_of_report,entity_name,file_date,form_type",
    }

    try:
        url = "https://efts.sec.gov/LATEST/search-index"
        resp = _get(url, params=params)
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        result = [h.get("_source", {}) for h in hits]

        if cache_file:
            cache_file.write_text(json.dumps(result))
        return result
    except Exception as exc:
        logger.error("Form 4 fetch failed: %s", exc)
        return []


def parse_form4_transactions(raw_filings: list[dict]) -> list[dict]:
    """
    Parse raw EDGAR Form 4 search hits into structured insider transaction dicts.
    Note: The EFTS search index has limited fields; we parse what's available.
    """
    transactions = []
    for filing in raw_filings:
        transactions.append(
            {
                "officer_name": filing.get("display_names", ["Unknown"])[0]
                if isinstance(filing.get("display_names"), list)
                else filing.get("entity_name", "Unknown"),
                "title": filing.get("period_of_report", ""),
                "transaction_type": "Unknown",  # Full parse needs XML download
                "shares": 0,
                "price_per_share": 0.0,
                "date": filing.get("file_date", ""),
            }
        )
    return transactions
