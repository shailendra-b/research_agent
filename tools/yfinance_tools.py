"""
yFinance wrappers — fetch price, fundamentals, and historical data.

Key design choices
──────────────────
* A single yf.Ticker object is created once (in create_ticker()) and passed
  to every fetch function, avoiding redundant TCP sessions.
* _retry_call() wraps every Yahoo Finance attribute access with exponential
  backoff + jitter so transient 429 / "Too Many Requests" errors are retried
  automatically before surfacing as a failure.
* A small _sleep_between_calls() pause is inserted between sequential fetches
  to stay well below Yahoo Finance's undocumented ~2 req/s threshold.
"""

import logging
import random
import time
from datetime import datetime, timezone
from typing import Optional

import yfinance as yf

logger = logging.getLogger(__name__)

# ── Retry / throttle settings ────────────────────────────────────────────────
_MAX_RETRIES = 4          # total attempts (1 original + 3 retries)
_BASE_DELAY_S = 2.0       # seconds for first backoff
_INTER_CALL_DELAY_S = 0.5 # pause between successive Yahoo Finance calls


# ── Session factory ──────────────────────────────────────────────────────────

def _make_yf_session():
    """
    Build an HTTP session for yFinance that handles SSL gracefully on Windows /
    corporate networks where the system CA bundle is intercepted by a proxy.

    We use verify=False because:
      - Yahoo Finance data is public and not sensitive.
      - Corporate proxies often use self-signed root certs that aren't in
        any standard CA bundle, causing curl error 60 on Windows.
      - The alternative (adding the corp cert to the bundle) requires
        per-machine setup outside this project.

    Strategy:
      1. curl_cffi Session(verify=False)  — yfinance's preferred HTTP backend
      2. requests Session(verify=False)   — plain requests fallback
    """
    try:
        from curl_cffi import requests as curl_requests  # noqa: PLC0415

        logger.debug("yFinance session: curl_cffi with verify=False")
        return curl_requests.Session(verify=False)

    except ImportError:
        pass

    # Fallback: plain requests session
    import requests  # noqa: PLC0415

    logger.debug("yFinance session: requests with verify=False")
    session = requests.Session()
    session.verify = False
    return session


# Module-level shared session (created once, reused across all fetches)
_YF_SESSION = _make_yf_session()


# ── Retry helper ─────────────────────────────────────────────────────────────

def _retry_call(fn, label: str):
    """
    Call fn(), retrying on Yahoo Finance rate-limit errors with exponential
    backoff + random jitter.

    Retries on:
      - "Too Many Requests" / "429" / "rate limit" in the exception message
    Raises immediately on any other exception.
    """
    for attempt in range(_MAX_RETRIES):
        try:
            return fn()
        except Exception as exc:
            err_lower = str(exc).lower()
            is_rate_limit = any(
                kw in err_lower
                for kw in ("too many requests", "rate limit", "429", "ratelimit")
            )
            if is_rate_limit and attempt < _MAX_RETRIES - 1:
                delay = _BASE_DELAY_S * (2 ** attempt) + random.uniform(0.1, 1.0)
                logger.warning(
                    "%s: rate limited by Yahoo Finance — retrying in %.1fs "
                    "(attempt %d/%d)",
                    label,
                    delay,
                    attempt + 1,
                    _MAX_RETRIES,
                )
                time.sleep(delay)
                continue
            raise  # non-rate-limit error or final attempt — re-raise


def _sleep_between_calls():
    """Short pause to stay below Yahoo Finance's undocumented rate limit."""
    time.sleep(_INTER_CALL_DELAY_S + random.uniform(0, 0.3))


# ── Ticker factory ───────────────────────────────────────────────────────────

def create_ticker(ticker: str) -> yf.Ticker:
    """
    Create a single yf.Ticker object to be reused across all fetch functions.
    Sharing one object avoids creating redundant HTTP sessions.
    """
    return yf.Ticker(ticker, session=_YF_SESSION)


# ── Public fetch helpers ─────────────────────────────────────────────────────

def safe_get(d: dict, key: str, default=None):
    """Get a value from a dict, returning default on KeyError or None."""
    val = d.get(key)
    return val if val is not None else default


def fetch_ticker_info(t: yf.Ticker) -> dict:
    """Return .info dict from yFinance, with retry on rate-limit and safe fallback."""
    try:
        result = _retry_call(lambda: t.info, label="fetch_ticker_info")
        return result or {}
    except Exception as exc:
        logger.error("yFinance .info fetch failed: %s", exc)
        return {}


def fetch_financials(t: yf.Ticker) -> dict:
    """
    Fetch income statement, balance sheet, and cash flow from yFinance.
    Returns a dict with DataFrames converted to record-oriented dicts.
    Each attribute access is wrapped in retry logic.
    """
    result: dict = {}

    try:
        _sleep_between_calls()
        fin = _retry_call(lambda: t.financials, label="fetch_financials/income_statement")
        if fin is not None and not fin.empty:
            result["income_statement"] = fin.to_dict()
    except Exception as exc:
        logger.warning("Income statement fetch failed: %s", exc)

    try:
        _sleep_between_calls()
        bs = _retry_call(lambda: t.balance_sheet, label="fetch_financials/balance_sheet")
        if bs is not None and not bs.empty:
            result["balance_sheet"] = bs.to_dict()
    except Exception as exc:
        logger.warning("Balance sheet fetch failed: %s", exc)

    try:
        _sleep_between_calls()
        cf = _retry_call(lambda: t.cashflow, label="fetch_financials/cashflow")
        if cf is not None and not cf.empty:
            result["cashflow"] = cf.to_dict()
    except Exception as exc:
        logger.warning("Cash flow fetch failed: %s", exc)

    return result


def fetch_price_history(t: yf.Ticker, period: str = "2y") -> Optional[dict]:
    """Fetch OHLCV history and compute derived price metrics, with retry."""
    try:
        _sleep_between_calls()
        hist = _retry_call(
            lambda: t.history(period=period),
            label="fetch_price_history",
        )
        if hist is None or hist.empty:
            return None

        closes = hist["Close"].dropna()
        current_price = float(closes.iloc[-1])
        year_ago_price = float(closes.iloc[0]) if len(closes) > 1 else current_price

        # 52-week window
        last_52w = closes.iloc[-min(252, len(closes)):]
        high_52w = float(last_52w.max())
        low_52w = float(last_52w.min())

        # YTD return: from first trading day of this year
        now_year = datetime.now(timezone.utc).year
        ytd_closes = closes[closes.index.year == now_year]
        if len(ytd_closes) > 1:
            ytd_return = (float(ytd_closes.iloc[-1]) / float(ytd_closes.iloc[0]) - 1) * 100
        else:
            ytd_return = 0.0

        return {
            "current_price": current_price,
            "52w_high": high_52w,
            "52w_low": low_52w,
            "ytd_return_pct": round(ytd_return, 2),
            "price_1y_ago": year_ago_price,
        }
    except Exception as exc:
        logger.error("Price history fetch failed: %s", exc)
        return None


# ── Metric extraction helpers ─────────────────────────────────────────────────

def _get_income_metric(financials: dict, row_key: str, col_index: int = 0) -> Optional[float]:
    """Extract a single metric from the income statement dict."""
    try:
        col = financials.get("income_statement", {}).get(row_key, {})
        if not col:
            return None
        col_values = sorted(col.items(), key=lambda x: str(x[0]), reverse=True)
        val = col_values[col_index][1] if col_index < len(col_values) else None
        return float(val) if val is not None else None
    except Exception:
        return None


def _get_bs_metric(financials: dict, row_key: str) -> Optional[float]:
    """Extract a single metric from the balance sheet dict (most recent)."""
    try:
        col = financials.get("balance_sheet", {}).get(row_key, {})
        if not col:
            return None
        sorted_vals = sorted(col.items(), key=lambda x: str(x[0]), reverse=True)
        val = sorted_vals[0][1]
        return float(val) if val is not None else None
    except Exception:
        return None


def _get_cf_metric(financials: dict, row_key: str) -> Optional[float]:
    """Extract a single metric from the cash flow dict (most recent)."""
    try:
        col = financials.get("cashflow", {}).get(row_key, {})
        if not col:
            return None
        sorted_vals = sorted(col.items(), key=lambda x: str(x[0]), reverse=True)
        val = sorted_vals[0][1]
        return float(val) if val is not None else None
    except Exception:
        return None


def compute_derived_metrics(info: dict, financials: dict, price_data: Optional[dict]) -> dict:
    """
    Compute derived financial metrics from raw yFinance data.
    Returns a clean, flat dict suitable for the GraphState.
    """
    # Revenue
    revenue_ttm = safe_get(info, "totalRevenue")
    revenue_prev = _get_income_metric(financials, "Total Revenue", col_index=1)
    revenue_current = _get_income_metric(financials, "Total Revenue", col_index=0)

    # Growth
    if revenue_current and revenue_prev and revenue_prev != 0:
        revenue_growth = ((revenue_current - revenue_prev) / abs(revenue_prev)) * 100
    else:
        revenue_growth = None

    # Margins
    gross_profit = _get_income_metric(financials, "Gross Profit")
    net_income = _get_income_metric(financials, "Net Income")
    revenue_for_margin = revenue_current or revenue_ttm

    gross_margin = (
        (gross_profit / revenue_for_margin * 100)
        if gross_profit and revenue_for_margin
        else safe_get(info, "grossMargins", 0) * 100
    )
    net_margin = (
        (net_income / revenue_for_margin * 100)
        if net_income and revenue_for_margin
        else safe_get(info, "profitMargins", 0) * 100
    )

    # Cash flow
    operating_cf = (
        _get_cf_metric(financials, "Operating Cash Flow")
        or safe_get(info, "operatingCashflow")
    )
    free_cf = (
        _get_cf_metric(financials, "Free Cash Flow")
        or safe_get(info, "freeCashflow")
    )

    # Balance sheet
    total_debt = _get_bs_metric(financials, "Total Debt") or safe_get(info, "totalDebt")
    total_equity = _get_bs_metric(financials, "Stockholders Equity") or safe_get(info, "bookValue")
    cash = _get_bs_metric(financials, "Cash And Cash Equivalents") or safe_get(info, "totalCash")

    debt_to_equity = (
        (total_debt / total_equity) if total_debt and total_equity and total_equity != 0
        else safe_get(info, "debtToEquity")
    )

    return {
        "price": price_data.get("current_price") if price_data else safe_get(info, "currentPrice"),
        "market_cap": safe_get(info, "marketCap"),
        "pe_ratio": safe_get(info, "trailingPE"),
        "forward_pe": safe_get(info, "forwardPE"),
        "ev_ebitda": safe_get(info, "enterpriseToEbitda"),
        "peg_ratio": safe_get(info, "pegRatio"),
        "beta": safe_get(info, "beta"),
        "dividend_yield": safe_get(info, "dividendYield"),
        "52w_high": price_data.get("52w_high") if price_data else safe_get(info, "fiftyTwoWeekHigh"),
        "52w_low": price_data.get("52w_low") if price_data else safe_get(info, "fiftyTwoWeekLow"),
        "ytd_return_pct": price_data.get("ytd_return_pct") if price_data else None,
        "revenue_ttm": revenue_ttm or revenue_current,
        "revenue_growth_yoy": round(revenue_growth, 2) if revenue_growth else None,
        "gross_margin_pct": round(gross_margin, 2) if gross_margin else None,
        "net_margin_pct": round(net_margin, 2) if net_margin else None,
        "operating_cf": operating_cf,
        "free_cash_flow": free_cf,
        "debt_to_equity": round(debt_to_equity, 2) if debt_to_equity else None,
        "cash_on_hand": cash,
        # Extra context for synthesis
        "ebitda": safe_get(info, "ebitda"),
        "net_income": net_income,
    }
