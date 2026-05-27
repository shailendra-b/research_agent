"""
yFinance wrappers — fetch price, fundamentals, and historical data.
"""

import logging
import os
from datetime import datetime, timezone
from typing import Optional

import yfinance as yf

logger = logging.getLogger(__name__)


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


def safe_get(d: dict, key: str, default=None):
    """Get a value from a dict, returning default on KeyError or None."""
    val = d.get(key)
    return val if val is not None else default


def fetch_ticker_info(ticker: str) -> dict:
    """Return .info dict from yFinance, with safe fallback on failure."""
    try:
        return yf.Ticker(ticker, session=_YF_SESSION).info or {}
    except Exception as exc:
        logger.error("yFinance .info fetch failed for %s: %s", ticker, exc)
        return {}


def fetch_financials(ticker: str) -> dict:
    """
    Fetch income statement, balance sheet, and cash flow from yFinance.
    Returns a dict with DataFrames converted to record-oriented dicts.
    """
    t = yf.Ticker(ticker, session=_YF_SESSION)
    result: dict = {}

    try:
        fin = t.financials
        if fin is not None and not fin.empty:
            result["income_statement"] = fin.to_dict()
    except Exception as exc:
        logger.warning("Income statement fetch failed: %s", exc)

    try:
        bs = t.balance_sheet
        if bs is not None and not bs.empty:
            result["balance_sheet"] = bs.to_dict()
    except Exception as exc:
        logger.warning("Balance sheet fetch failed: %s", exc)

    try:
        cf = t.cashflow
        if cf is not None and not cf.empty:
            result["cashflow"] = cf.to_dict()
    except Exception as exc:
        logger.warning("Cash flow fetch failed: %s", exc)

    return result


def fetch_price_history(ticker: str, period: str = "2y") -> Optional[dict]:
    """Fetch OHLCV history and compute derived price metrics."""
    try:
        hist = yf.Ticker(ticker, session=_YF_SESSION).history(period=period)
        if hist.empty:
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
        logger.error("Price history fetch failed for %s: %s", ticker, exc)
        return None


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
