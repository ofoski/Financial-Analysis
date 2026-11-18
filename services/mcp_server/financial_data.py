"""Business logic behind the MCP server's tools: resolving a ticker to
its real SEC CIK, listing which periods a company has actually filed,
and fetching one statement's raw real (label, value) candidates for
one or more of those periods. No MCP-specific code here at all -
server.py is just a thin layer of @mcp.tool() wrappers around these
functions, so the tool definitions and the real data-gathering work
stay separate.
"""
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "xbrl_pipeline"))
from collect_annual_xbrl import collect_annual_candidates
from collect_quarterly_xbrl import collect_quarterly_candidates
from edgar_helpers import HEADERS, get_cik_map

FIRST_YEAR = 2020   # older filings don't reliably use the XBRL structure get_report depends on
SEC_PAUSE = 0.15    # seconds before each SEC request; SEC allows about 10 requests a second

_cik_map = None


def _get_cik_map():
    """Downloads SEC's full ticker -> CIK list on first use only, then
    reuses it in memory for the rest of the server's lifetime, instead
    of re-downloading it on every call."""
    global _cik_map  # noqa: PLW0603
    if _cik_map is None:
        _cik_map = get_cik_map()
    return _cik_map


def resolve_ticker(ticker):
    """Looks up one ticker's real CIK and company name. Returns None if
    it isn't a real, known ticker.

    Real example: resolve_ticker("AAPL") returns
    {"cik": "0000320193", "name": "Apple Inc."}"""
    return _get_cik_map().get(ticker.strip().upper())


def sec_json(url):
    """One SEC JSON file, after a short pause to stay under SEC's request limit."""
    time.sleep(SEC_PAUSE)
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()


def filing_labels(cik):
    """Each 10-K and 10-Q filing's fiscal year and period, as the company
    declared them, from SEC's companyfacts file: {filing ID: (form, year, period)},
    e.g. {"0000320193-24-000123": ("10-K", 2024, "FY")}."""
    facts = sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").get("facts", {})
    labels = {}
    for concepts in facts.values():
        for concept in concepts.values():
            for unit in concept["units"].values():
                for fact in unit:
                    if fact.get("form") in ("10-K", "10-Q") and fact.get("fy"):
                        labels[fact["accn"]] = (fact["form"], fact["fy"], fact["fp"])
    return labels


def report_dates(cik):
    """Each 10-K and 10-Q filing's period-end date, from SEC's filing list:
    {filing ID: "2024-09-28"}. Older filings are in extra files; only those
    reaching FIRST_YEAR or later are read."""
    submissions = sec_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    blocks = [submissions["filings"]["recent"]]
    for extra in submissions["filings"].get("files", []):
        if extra.get("filingTo", "9999") >= str(FIRST_YEAR):
            blocks.append(sec_json("https://data.sec.gov/submissions/" + extra["name"]))
    dates = {}
    for block in blocks:
        for filing_id, form, report_date in zip(block["accessionNumber"], block["form"], block["reportDate"]):
            if form in ("10-K", "10-Q"):
                dates[filing_id] = report_date
    return dates


def list_periods(ticker):
    """Real fiscal years and quarters this company has actually filed
    with the SEC, each with its own real period-end date:
    {"2024": {"Q1": "2023-12-30", ..., "FY": "2024-09-28"}}. Returns None
    if the ticker isn't real/known.

    The labels are the ones each company declared in its filings, read
    from 2 SEC files (companyfacts and the filing list) instead of opening
    every report, which took about a minute per company; measured on AAPL,
    VVV and WEX, the result is the same. If two filings claim the same year
    and period (e.g. a fiscal year-end change), that slot becomes a list of
    both dates, so the caller can ask which one was meant."""
    entry = resolve_ticker(ticker)
    if not entry:
        return None
    dates = report_dates(entry["cik"])
    result = {}
    for filing_id, (form, year, fiscal_period) in filing_labels(entry["cik"]).items():
        if filing_id not in dates or int(year) < FIRST_YEAR:
            continue
        period = "FY" if form == "10-K" else fiscal_period
        bucket = result.setdefault(str(year), {})
        found = bucket.get(period)
        if found is None:
            bucket[period] = dates[filing_id]
        elif found != dates[filing_id]:
            bucket[period] = sorted({*(found if isinstance(found, list) else [found]), dates[filing_id]})
    return result


def get_report(ticker, statement, annual_periods=None, quarterly_periods=None):
    """Raw real (label, value) candidates for one statement, across one
    or more real periods. annual_periods/quarterly_periods are real
    period-end dates (e.g. from list_periods' output), not years or
    quarter labels. Returns None if the ticker isn't real/known,
    otherwise one row per period: {"period_end": ..., "candidates": [...]}."""
    entry = resolve_ticker(ticker)
    if not entry:
        return None
    cik_int = int(entry["cik"])
    ticker = ticker.strip().upper()

    rows = []
    if annual_periods:
        for row in collect_annual_candidates(
            ticker, cik_int, fiscal_year_ends=set(annual_periods), statements={statement},
        ):
            rows.append({"period_end": row["period_end"], "candidates": row[statement]})
    if quarterly_periods:
        for row in collect_quarterly_candidates(
            ticker, cik_int, quarter_ends=set(quarterly_periods), statements={statement},
        ):
            rows.append({"period_end": row["period_end"], "candidates": row[statement]})
    return rows
