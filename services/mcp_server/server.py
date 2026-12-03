"""Exposes 3 tools for an AI assistant to fetch real financial data
step by step: which periods a company has actually filed, the real raw
statement data for whichever of those periods it needs, and the real
stock price (live, or on/near a real date). No variable matching or
analysis happens here - the calling agent reasons over the raw
candidates itself, using its own general intelligence instead of a
separately hosted model. Runs over streamable-http, so it's a normal
web server reachable over a URL, not just by clients that can launch a
local process.
"""
import os

import financial_data
import stock_price
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("financial-extraction", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))  # noqa: S104

VALID_STATEMENTS = {"income_statement", "balance_sheet", "cash_flow"}


@mcp.tool()
def search_company(name: str):
    """Finds a company's ticker from its name (or checks a ticker), for when the ticker
    isn't known, e.g. a small or newly listed company. Returns up to 10 companies whose
    name contains the words searched for, each with its name and ticker(s), and "total",
    the number of matches in all (if it's more than 10, search with more of the name).
    All other tools need the ticker.

    Real example: search_company("Skydance")."""
    result = financial_data.search_company(name)
    if not result["matches"]:
        return {"error": f"No company found for '{name}'. Try a shorter part of the name."}
    return result


@mcp.tool()
def find_report(ticker: str, year: int, period: str):
    """Finds the 10-K or 10-Q a company filed for one fiscal year and period, with the
    company's name and industry (as SEC records it, e.g. "National Commercial Banks",
    which tells what kind of statements to expect). period is FY (the annual 10-K),
    Q1, Q2 or Q3 (10-Qs; there's no Q4 report, the 10-K covers it), or "latest" for
    the company's most recent report (year is then ignored). The fiscal year is the
    company's own, which can differ from the calendar year. Returns each matching
    report's form, fiscal year and period, period_end (the date get_report and
    get_shares_outstanding need) and filing date; if two reports claim the same
    period, both are returned.

    Real example: find_report("AAPL", 2024, "FY")."""
    result = financial_data.find_report(ticker, year, period)
    if result is None:
        return {"error": f"Ticker '{ticker.upper()}' not found. Use search_company to find the ticker."}
    if not result["reports"]:
        hint = " There's no Q4 report: the 10-K (FY) covers it." if str(period).strip().upper() == "Q4" else ""
        return {"error": f"No 10-K or 10-Q of {ticker.upper()} for {period} {year}.{hint}"}
    return result


@mcp.tool()
def get_report(ticker: str, statement: str, annual_periods: list[str] | None = None, quarterly_periods: list[str] | None = None):
    """Real line items for one statement, across one or more real periods:
    each line is the XBRL tag the company used (e.g.
    RevenueFromContractWithCustomerExcludingAssessedTax) and its value. Use find_report first to get real period-end
    dates - annual_periods/quarterly_periods must be those exact dates,
    not years or quarter labels. statement must be exactly one of:
    income_statement, balance_sheet, cash_flow. Returns the raw data as
    reported, with no variable matching or analysis done here - that's
    for the calling agent to reason over directly, e.g. picking out
    which line item represents "Revenue" from the real candidates.

    Real example: get_report("AAPL", "income_statement", annual_periods=["2025-09-27"])."""
    if statement not in VALID_STATEMENTS:
        return {"error": f"statement must be one of {list(VALID_STATEMENTS)}"}
    if not annual_periods and not quarterly_periods:
        return {"error": "Provide at least one period, in annual_periods or quarterly_periods."}

    rows = financial_data.get_report(ticker, statement, annual_periods, quarterly_periods)
    if rows is None:
        return {"error": f"Ticker '{ticker.upper()}' not found."}
    if not rows:
        return {"error": f"No real filed data found for {ticker.upper()} for the requested period(s) - check find_report for the real dates this company actually filed."}
    return rows


@mcp.tool()
def get_shares_outstanding(ticker: str, period_end: str):
    """The company's own common shares outstanding, from the cover page of the 10-K
    or 10-Q for that period end (use a real period-end date from find_report), as
    of a date shortly before the report was filed ("as_of"). Each share class is
    listed on its own, never added up, with the ticker(s) that trade it; a class
    called "all common shares" is the whole count. Subsidiaries' shares are left out.
    Use it with the share price of each class for market capitalization.

    Real example: get_shares_outstanding("AAPL", "2024-09-28")."""
    result = financial_data.get_shares_outstanding(ticker, period_end)
    if result is None:
        return {"error": f"Ticker '{ticker.upper()}' not found."}
    if not result:
        return {"error": f"No 10-K or 10-Q for {ticker.upper()} ends on {period_end} - check find_report for the real dates."}
    if not result["shares"]:
        return {"error": f"The share count isn't on the cover page of {ticker.upper()}'s report for {period_end}."}
    return result


@mcp.tool()
def get_prices(ticker: str, start: str | None = None, end: str | None = None, interval: str = "day",
               report_filed: str | None = None):
    """Stock prices for any currently listed ticker (not only the companies get_report
    covers), in one of three ways:
    - no dates: the live price.
    - start only (YYYY-MM-DD): that day's close, or the last trading day before it.
      Two prices are returned. "price_on_report_basis" is the one to combine with a
      report's share count or earnings per share (market cap, P/E, P/B): pass the
      report's filing date from find_report as report_filed, since a report's
      per-share numbers are on the share basis of the day it was filed (without it,
      the price as traded on start). "adjusted_close" is rewritten for later stock
      splits and dividends, the one for comparing prices over time. "splits_undone"
      lists the splits that make them differ.
    - start and end: adjusted closing prices between the two dates, for returns,
      volatility, drawdown or beta (use "^GSPC" for the S&P 500). interval is "day",
      "week" or "month": use week or month for long periods, to keep the list short.

    Real examples: get_prices("AAPL"), get_prices("NVDA", "2023-01-29", report_filed="2023-02-24"),
    get_prices("AAPL", "2024-01-01", "2024-12-31", "week")."""
    if interval not in stock_price.INTERVALS:
        return {"error": "interval must be day, week or month."}
    result = stock_price.get_prices(ticker, start, end, interval, report_filed)
    if result is None:
        when = f" between {start} and {end}" if end else (f" near {start}" if start else "")
        return {"error": f"No price data found for '{ticker.upper()}'{when}. Check the date (no prices before a "
                         "stock was listed or in the future) and the ticker (only currently listed stocks have prices)."}
    return result


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
