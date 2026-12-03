"""Business logic behind the MCP server's tools: resolving a ticker to
its real SEC CIK, listing which periods a company has actually filed,
and fetching one statement's raw real (label, value) candidates for
one or more of those periods. No MCP-specific code here at all -
server.py is just a thin layer of @mcp.tool() wrappers around these
functions, so the tool definitions and the real data-gathering work
stay separate.
"""
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from bs4.filter import ElementFilter

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "xbrl_pipeline"))
from collect_annual_xbrl import collect_annual_candidates
from collect_quarterly_xbrl import collect_quarterly_candidates
from edgar_helpers import HEADERS, get_cik_map
from xbrl_method import _fact_value, build_context_map

SEC_PAUSE = 0.15    # seconds before each SEC request; SEC allows about 10 requests a second

_cik_map = None
_submissions = {}   # CIK -> the company's SEC filing list (submissions file), read once per server run

# a cover-page number with one of these labels belongs to another entity (a subsidiary), not the filer
SUBSIDIARY_AXES = ("dei:LegalEntityAxis", "srt:ConsolidatedEntitiesAxis")
CLASS_AXIS = "us-gaap:StatementClassOfStockAxis"   # which share class a number or ticker is for
NOT_COMMON_STOCK = ("preferred", "note", "debenture", "warrant", "debt", "bond")
COMMON = "all common shares"   # a number or ticker with no class, or a "Common Stock..." class: the ordinary shares
# labels that only say when a number was counted or where a ticker trades, not which security it is
NEUTRAL_AXES = ("us-gaap:SubsequentEventTypeAxis", "dei:EntityListingsExchangeAxis")


class CoverPage(ElementFilter):
    """Keeps only what get_shares_outstanding reads from a report: the share counts, the trading
    symbols and the contexts (dates and labels). The MCP server's own reader, so the shared
    xbrl_pipeline code used by the other solutions stays unchanged."""

    def allow_tag_creation(self, nsprefix, name, attrs):
        fact = (attrs or {}).get("name", "")
        return (name.endswith(":context") or fact == "dei:EntityCommonStockSharesOutstanding"
                or "tradingsymbol" in fact.lower())


def share_class(labels):
    """The share class a cover-page number or ticker is for, from its labels: "Common Class A", or
    COMMON for the ordinary shares; None for something that isn't the company's own common stock
    (a subsidiary, a bond or note, preferred stock)."""
    if any(axis not in (CLASS_AXIS, *NEUTRAL_AXES) for axis in labels):
        return None   # another entity (a subsidiary) or another kind of security (a bond)
    name = class_name(labels[CLASS_AXIS]) if CLASS_AXIS in labels else ""
    if any(word in name.lower() for word in NOT_COMMON_STOCK):
        return None
    return COMMON if name == "" or name.startswith("Common Stock") else name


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


# words that don't help tell companies apart: "Valvoline Inc." -> "valvoline" (as in the financial assistant)
LEGAL_ENDINGS = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
                 "plc", "llc", "lp", "the"}
SEARCH_LIMIT = 10   # most companies one search returns, to keep the answer short


def clean_name(text):
    """Lowercase, "'s" and punctuation removed, legal endings dropped: 'NIKE, Inc.' -> 'nike'."""
    text = text.lower().replace("'s", "").replace("\u2019s", "")
    for mark in [",", ".", "'", "\u2019", "(", ")", "/", "-", "&"]:
        text = text.replace(mark, " ")
    return " ".join(word for word in text.split() if word not in LEGAL_ENDINGS)


def search_company(text):
    """Companies whose name contains the text as whole words, or whose ticker is the text, from
    SEC's company list, in that list's own order (SEC lists larger companies first), no ranking
    and no model: {"matches": [{"name": "Skydance Corp", "tickers": ["SKYD"]}], "total": 1}.
    At most SEARCH_LIMIT matches are returned; "total" says how many there are in all, so a
    search that matches many companies can be made more specific. A company with several
    tickers is listed once."""
    # the name as typed and without apostrophes (SEC writes "McDonald's" as MCDONALDS)
    tries = {clean_name(text), clean_name(text.replace("'", "").replace("\u2019", ""))} - {""}
    # a ticker with a dot or a dash means the same (cover pages write BRK.B, SEC's list BRK-B)
    ticker_text = text.strip().upper().replace(".", "-")
    companies = {}   # CIK -> {"name", "tickers"}, in the SEC list's order
    for ticker, entry in _get_cik_map().items():
        name = clean_name(entry["name"])
        if ticker == ticker_text or any(name_matches(wanted, name) for wanted in tries):
            companies.setdefault(entry["cik"], {"name": entry["name"], "tickers": []})["tickers"].append(ticker)
    return {"matches": list(companies.values())[:SEARCH_LIMIT], "total": len(companies)}


def name_matches(wanted, name):
    """True when the searched words are in the name as whole words ("valvoline" in "valvoline"), or,
    for a search of 2 or more words, when they match whole words of the name with spaces removed
    ("jp morgan" = "jpmorgan"). Never part of a word: "ford" doesn't match "affordable", and
    "at t" (AT&T) doesn't match "hyatt"."""
    if f" {wanted} " in f" {name} ":
        return True
    if " " not in wanted:
        return False
    glued, words = wanted.replace(" ", ""), name.split()
    for start in range(len(words)):
        joined = ""
        for word in words[start:]:
            joined += word
            if joined == glued:
                return True
            if len(joined) >= len(glued):
                break
    return False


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


def submissions(cik):
    """The company's SEC filing list (name, industry, filings), downloaded once per server run."""
    if cik not in _submissions:
        _submissions[cik] = sec_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    return _submissions[cik]


def industry(cik):
    """The company's industry as SEC records it, e.g. "National Commercial Banks" (the SIC description)."""
    return submissions(cik).get("sicDescription", "")


def report_dates(cik, from_year=None):
    """Each 10-K and 10-Q filing's period-end date, main document and filing date, from SEC's
    filing list: {filing ID: ("2024-09-28", "aapl-20240928.htm", "2024-11-01")}. The list's
    recent part covers the last years; older filings are in extra files, read only when an
    earlier year (from_year) is asked for."""
    blocks = [submissions(cik)["filings"]["recent"]]
    if from_year:
        # a report for a fiscal year is filed during that year or the next: only the extra files
        # covering those dates are read (big filers like banks have many extra files)
        first, last = f"{from_year}-01-01", f"{int(from_year) + 2}-01-01"
        for extra in submissions(cik)["filings"].get("files", []):
            if extra.get("filingTo", "9999") >= first and extra.get("filingFrom", "0000") <= last:
                blocks.append(sec_json("https://data.sec.gov/submissions/" + extra["name"]))
    dates = {}
    for block in blocks:
        for filing_id, form, report_date, document, filed in zip(
                block["accessionNumber"], block["form"], block["reportDate"], block["primaryDocument"],
                block["filingDate"]):
            if form in ("10-K", "10-Q"):
                dates[filing_id] = (report_date, document, filed)
    return dates


def find_report(ticker, year, period):
    """The 10-K or 10-Q a company filed for one fiscal year and period (FY, Q1, Q2, Q3), or its
    latest report ("latest"), with the company's name and industry:
    {"company": "Apple Inc.", "industry": "Electronic Computers", "reports": [{"form": "10-K",
     "fiscal_year": 2024, "fiscal_period": "FY", "period_end": "2024-09-28", "filed": "2024-11-01"}]}.
    The fiscal year and period are the ones the company declared in its filings (SEC companyfacts),
    as the financial assistant's find_filing reads them. If two filings claim the same year and
    period, both are returned. Returns None if the ticker isn't known."""
    entry = resolve_ticker(ticker)
    if not entry:
        return None
    period = str(period).strip().upper()
    labels = filing_labels(entry["cik"])
    if period == "LATEST":
        dates = report_dates(entry["cik"])
        known = [filing_id for filing_id in labels if filing_id in dates]
        chosen = [max(known, key=lambda filing_id: dates[filing_id][0])] if known else []
    else:
        wanted = [filing_id for filing_id, (form, fiscal_year, fiscal_period) in labels.items()
                  if int(fiscal_year) == int(year)
                  and (form == "10-K" if period == "FY" else (form == "10-Q" and fiscal_period == period))]
        dates = report_dates(entry["cik"])
        if any(filing_id not in dates for filing_id in wanted):
            # an older report: its date is in SEC's extra filing files, read only now
            dates = report_dates(entry["cik"], from_year=year)
        chosen = [filing_id for filing_id in wanted if filing_id in dates]
    reports = [{"form": labels[filing_id][0], "fiscal_year": labels[filing_id][1],
                "fiscal_period": "FY" if labels[filing_id][0] == "10-K" else labels[filing_id][2],
                "period_end": dates[filing_id][0], "filed": dates[filing_id][2]} for filing_id in chosen]
    return {"company": entry["name"], "industry": industry(entry["cik"]),
            "reports": sorted(reports, key=lambda r: r["period_end"])}


def get_shares_outstanding(ticker, period_end):
    """The company's own common shares outstanding from the cover page of the 10-K or 10-Q for this
    period end, as reported: {"period_end", "as_of", "shares": [{"class", "shares", "tickers"}]}.
    - numbers labeled with another entity (a subsidiary) are left out: they aren't the filer's shares
    - entries that aren't common stock (preferred, notes, debentures, warrants) are left out
    - each share class is listed on its own and never added up, with the ticker(s) that trade it
      from the cover page; a number without a class is all the company's common shares
    - exact repeats are listed once
    The count is "as of" a date shortly before the filing was made, so that date is returned too.
    Returns None if the ticker isn't known, {} if no report has that period end."""
    entry = resolve_ticker(ticker)
    if not entry:
        return None
    reports = [(filing_id, document) for filing_id, (report_date, document, _filed)
               in report_dates(entry["cik"], from_year=period_end[:4]).items() if report_date == period_end]
    if not reports:
        return {}
    filing_id, document = reports[0]
    url = f"https://www.sec.gov/Archives/edgar/data/{int(entry['cik'])}/{filing_id.replace('-', '')}/{document}"
    time.sleep(SEC_PAUSE)
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser", parse_only=CoverPage())
    contexts = build_context_map(soup)

    tickers = {}   # share class -> the ticker(s) that trade it, from the cover page
    for fact in soup.find_all("ix:nonnumeric"):
        context = contexts.get(fact.get("contextref"))
        symbol = fact.get_text(strip=True).upper()
        found_class = share_class(context["dimensions"]) if context else None
        if found_class and symbol.replace(".", "").replace("-", "").isalnum():
            tickers.setdefault(found_class, set()).add(symbol)

    shares, as_of = [], None
    for fact in soup.find_all("ix:nonfraction"):
        context = contexts.get(fact.get("contextref"))
        value = _fact_value(fact)
        found_class = share_class(context["dimensions"]) if context else None
        if found_class is None or value is None:
            continue
        as_of = context["end"]
        entry = {"class": found_class, "shares": value, "tickers": sorted(tickers.get(found_class, []))}
        if entry not in shares:
            shares.append(entry)
    return {"period_end": period_end, "as_of": as_of, "shares": shares}


def class_name(member):
    """A readable share class name: 'us-gaap:CommonClassAMember' -> 'Common Class A'."""
    name = member.split(":")[-1].removesuffix("Member")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)


def get_report(ticker, statement, annual_periods=None, quarterly_periods=None):
    """Raw real (label, value) candidates for one statement, across one
    or more real periods. annual_periods/quarterly_periods are real
    period-end dates (e.g. from find_report's output), not years or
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
