"""Step 2 of the financial assistant: turns what the extractor found into
things the pipeline can look up.

find_company: a company name (or ticker) -> ticker and CIK, using SEC's
    current company list (downloaded, kept for a day; the saved
    variable_lookup/companies_cache.json only when SEC can't be reached).
ask_official_name: when find_company finds nothing, asks the model which
    company the user means ('Google' -> Alphabet Inc.), and the model confirms
    SEC's name for the ticker.
choose_company: when several companies match ('Apple'), asks the model which
    one is clearly meant. These two are the only parts that use a model.
find_filing: a CIK, year and period (FY, Q1, Q2, Q3, Q4) -> the filing (its
    ID, report date and main report file), using SEC companyfacts, about 0.7 s.

Both return a small dict with a "status", so the next step can tell the user
clearly when something isn't found.
"""
import json
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Literal

import requests
from pydantic import BaseModel

import cache
from errors import ask_for

REPO_ROOT = Path(__file__).parent.parent
COMPANY_LIST = REPO_ROOT / "variable_lookup" / "companies_cache.json"   # backup when SEC can't be reached
SEC_COMPANY_LIST = "https://www.sec.gov/files/company_tickers.json"     # every listed company, kept current by SEC
LIST_HOURS = 24                     # how long a downloaded company list is used before it's downloaded again
US_FORMS = {"10-K", "10-K/A", "10-Q", "10-Q/A"}   # the reports this assistant reads
_company_list = {"time": 0.0, "companies": None}
# the contact SEC asks every program to send: the SEC_USER_AGENT setting (name and email), never written in the code
HEADERS = {"User-Agent": os.environ.get("SEC_USER_AGENT", "financial-analysis research@example.com")}
SEC_PAUSE = 0.15  # seconds between SEC requests; SEC allows about 10 requests a second
_sec_lock = threading.Lock()  # shared by parallel lookups, so together they keep the pause
_next_request = 0.0           # the earliest time the next SEC request may start


def wait_for_sec():
    """Waits until SEC_PAUSE has passed since the last request started, also
    when several lookups run at the same time (graph.py runs them in parallel)."""
    global _next_request  # noqa: PLW0603
    with _sec_lock:
        start = max(time.time(), _next_request)
        _next_request = start + SEC_PAUSE
    time.sleep(max(0.0, start - time.time()))


def get_from_sec(url):
    """Downloads one SEC page. Waits a little first, so we stay under SEC's
    request limit. If SEC doesn't answer properly (for example when it is
    limiting requests), waits a second and tries once more. Returns None if
    both tries fail."""
    for _ in range(2):
        wait_for_sec()
        resp = requests.get(url, headers=HEADERS, timeout=60)
        if resp.status_code == 200:
            return resp
        time.sleep(1)
    return None

# words that don't help tell companies apart: "Valvoline Inc." -> "valvoline"
LEGAL_ENDINGS = ["inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
                 "plc", "llc", "lp", "the"]


def clean_name(text):
    """Lowercase, "'s" and punctuation removed, legal endings dropped:
    'NIKE, Inc.' -> 'nike', "Eastman Chemical's" -> 'eastman chemical'."""
    text = text.lower()
    text = text.replace("'s", "").replace("\u2019s", "")
    for mark in [",", ".", "'", "\u2019", "(", ")", "/", "-"]:
        text = text.replace(mark, " ")
    words = [w for w in text.split() if w not in LEGAL_ENDINGS]
    return " ".join(words)


def soft_name(name):
    """An ALL CAPS name in normal case for answers ('MICROSOFT CORP' -> 'Microsoft Corp');
    a name that already has mixed case ('AbbVie Inc.') stays as it is."""
    if not name.isupper():
        return name
    return " ".join(word.capitalize() for word in name.split(" "))


def load_companies():
    """SEC's company list: {ticker: {"cik", "name", "display_name"}}. Downloaded from SEC and
    kept for LIST_HOURS, so newly listed companies and new tickers are found. If SEC can't be
    reached, the last downloaded list is used, or else the saved list (COMPANY_LIST)."""
    if _company_list["companies"] and time.time() - _company_list["time"] < LIST_HOURS * 3600:
        return _company_list["companies"]
    response = get_from_sec(SEC_COMPANY_LIST)
    if response is not None:
        companies = {}
        for entry in response.json().values():
            name = entry.get("title", "")
            companies[entry["ticker"].upper()] = {"cik": str(entry["cik_str"]).zfill(10), "name": name,
                                                  "display_name": soft_name(name)}
        _company_list.update(time=time.time(), companies=companies)
        return companies
    if _company_list["companies"]:
        return _company_list["companies"]
    return json.loads(COMPANY_LIST.read_text(encoding="utf-8"))["kept"]


NOT_SUPPORTED = ("this company doesn't file 10-K or 10-Q reports (companies outside the US file 20-F or 40-F "
                 "reports instead), and this assistant only reads 10-K and 10-Q reports for now")


def files_us_reports(cik):
    """True when the company files 10-K or 10-Q reports, from its filing list on SEC. Companies
    outside the US mostly file 20-F, 40-F and 6-K instead, and funds and trusts none of these.
    Checked only for a company someone asks about, and saved in the cache. If SEC can't be
    reached, it counts as True, so the next steps still try (and say so if no report is found)."""
    saved = cache.get(f"us_filer:{cik}")
    if saved is not None:
        return saved
    response = get_from_sec(f"https://data.sec.gov/submissions/CIK{str(cik).zfill(10)}.json")
    if response is None:
        return True
    forms = response.json().get("filings", {}).get("recent", {}).get("form", [])
    return cache.put(f"us_filer:{cik}", any(form in US_FORMS for form in forms))


def company_result(text, ticker, name, cik):
    """A company that was found: 'found', or 'not_supported' when it files no 10-K or 10-Q."""
    if not files_us_reports(cik):
        return {"status": "not_supported", "text": text, "ticker": ticker, "message": NOT_SUPPORTED}
    return {"status": "found", "name": name, "ticker": ticker, "cik": cik}


def find_company(text):
    """Finds a company by its ticker ('NKE') or its name.

    The name matches any company whose name contains it as whole words:
    'Valvoline' matches 'VALVOLINE INC.', but 'Aware' does not match
    'Delaware'. The name is also tried with only the apostrophe removed, since
    SEC writes "McDonald's" as 'MCDONALDS'. If several companies match, they
    are all returned (choose_company asks the model which one is meant).

    Returns status 'found', 'choose' (with the matches) or 'not_found'."""
    companies = load_companies()

    # 1. is the text a ticker?
    ticker = text.strip().upper()
    if ticker in companies:
        entry = companies[ticker]
        return company_result(text, ticker, entry["name"], entry["cik"])

    # 2. which company names contain the text, as whole words?
    # the spaces around both stop 'aware' from matching inside 'delaware'
    matches = []
    seen_ciks = []
    tries = [clean_name(text), clean_name(text.replace("'", "").replace("\u2019", ""))]
    for wanted in dict.fromkeys(tries):
        if not wanted.strip():
            continue
        for ticker, entry in companies.items():
            name = " " + clean_name(entry["name"]) + " "
            if f" {wanted} " in name and entry["cik"] not in seen_ciks:
                matches.append({"name": entry["name"], "ticker": ticker, "cik": entry["cik"]})
                seen_ciks.append(entry["cik"])  # one company can have several tickers

    if len(matches) == 1:
        match = matches[0]
        return company_result(text, match["ticker"], match["name"], match["cik"])
    if len(matches) > 1:
        listed = ", ".join(f"{m['name']} ({m['ticker']})" for m in matches[:5])
        return {"status": "choose", "text": text, "matches": matches,
                "message": f"several companies match this name: {listed}. Ask the user which one they mean."}
    return {"status": "not_found", "text": text,
            "message": "this company wasn't found in the list of public companies. "
                       "Ask the user for its full name or ticker symbol."}


NAME_PROMPT = """The user asked: "{question}"
Which company listed on a US stock exchange does the user mean by "{name}"?
Answer only if you are sure. If you are not sure, or it could be more than one company, answer "unknown".

Answer with JSON only, in this format:
{{"name": "the company's official name", "ticker": "its stock ticker"}}
or, if you are not sure:
{{"name": "unknown", "ticker": "unknown"}}"""


CONFIRM_PROMPT = """The user asked: "{question}"
The user wrote the company name "{name}". SEC lists ticker {ticker} as "{sec_name}".
Is this the company the user means? Answer with JSON only: {{"same": "yes"}} or {{"same": "no"}}"""

CHOOSE_PROMPT = """The user asked: "{question}"
These companies listed on a US stock exchange match the name "{name}":
{matches}
If the user clearly means one of them, answer with its ticker. If it isn't clear which one is meant, answer "unclear".
Answer with JSON only: {{"ticker": "..."}}"""


class OfficialName(BaseModel):
    """The answer to NAME_PROMPT."""
    name: str
    ticker: str


class Same(BaseModel):
    """The answer to CONFIRM_PROMPT."""
    same: Literal["yes", "no"]


class Choice(BaseModel):
    """The answer to CHOOSE_PROMPT."""
    ticker: str


def reply_json(model, prompt, schema):
    """The model's answer in the schema's shape, as a dict, or {} if none came back."""
    try:
        return ask_for(model, prompt, schema).model_dump()
    except ValueError:
        return {}


def ask_official_name(model, question, text):
    """When find_company finds nothing: asks the model which company the user
    means ('Google' -> Alphabet Inc., GOOGL). The ticker must be in the SEC
    list, and the model then confirms that SEC's name for it is the company the
    user means, so renamed companies ('General Electric' -> GE Aerospace) and
    names written differently ('Charles Schwab' vs 'SCHWAB CHARLES CORP') are
    found, while a wrong ticker is caught. Returns the company like
    find_company does, or None."""
    answer = reply_json(model, NAME_PROMPT.format(question=question, name=text), OfficialName)
    ticker = str(answer.get("ticker", "")).strip().upper()
    companies = load_companies()
    if ticker not in companies:
        return None
    entry = companies[ticker]
    confirm = reply_json(model, CONFIRM_PROMPT.format(question=question, name=text, ticker=ticker,
                                                      sec_name=entry["name"]), Same)
    if str(confirm.get("same", "")).strip().lower() != "yes":
        return None
    # e.g. 'Taiwan Semiconductor' -> TSM, which files 20-F reports: not supported
    return company_result(text, ticker, entry["name"], entry["cik"])


def choose_company(model, question, text, matches):
    """When several companies match ('Apple'): asks the model which one the user
    clearly means. Returns that company, or None when it isn't clear (the user
    is then asked). Only a ticker from the matches is accepted."""
    listed = "\n".join(f"{i + 1}. {m['name']} ({m['ticker']})" for i, m in enumerate(matches[:10]))
    answer = reply_json(model, CHOOSE_PROMPT.format(question=question, name=text, matches=listed), Choice)
    ticker = str(answer.get("ticker", "")).strip().upper()
    for m in matches:
        if m["ticker"] == ticker:
            return company_result(text, ticker, m["name"], m["cik"])
    return None


def filing_labels(cik):
    """Step 1: from companyfacts, every 10-K and 10-Q filing's label:
    {filing ID: {"form", "fy", "fp"}}, e.g. {"0001674910-24-000152":
    {"form": "10-K", "fy": 2024, "fp": "FY"}}."""
    saved = cache.get(f"filing_labels:{cik}")
    if saved is not None:
        return saved
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{str(cik).zfill(10)}.json"
    resp = get_from_sec(url)
    if resp is None:
        return {}
    facts = resp.json().get("facts", {})
    labels = {}
    for concepts in facts.values():
        for concept in concepts.values():
            for unit in concept["units"].values():
                for fact in unit:
                    if fact.get("form") in ("10-K", "10-Q") and fact.get("fy"):
                        labels[fact["accn"]] = {"form": fact["form"], "fy": fact["fy"], "fp": fact["fp"]}
    return cache.put(f"filing_labels:{cik}", labels)


def report_date(cik, filing_id):
    """Step 2: the report date SEC records in the filing's small header file:
    the line '<PERIOD>20240930' -> '2024-09-30'."""
    saved = cache.get(f"report_date:{filing_id}")
    if saved is not None:
        return saved
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{filing_id.replace('-', '')}/{filing_id}.hdr.sgml"
    resp = get_from_sec(url)
    if resp is None:
        return None
    for line in resp.text.splitlines():
        if line.startswith("<PERIOD>"):
            digits = line.replace("<PERIOD>", "").strip()
            return cache.put(f"report_date:{filing_id}", f"{digits[:4]}-{digits[4:6]}-{digits[6:]}")
    return None


def filing_date(cik, filing_id):
    """The date the filing was sent to SEC, from the same small header file as report_date:
    the line '<FILING-DATE>20241101' -> '2024-11-01'. A report's per-share numbers (shares,
    EPS) are on the share basis of this day, which matters when a stock split came later."""
    saved = cache.get(f"filing_date:{filing_id}")
    if saved is not None:
        return saved
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{filing_id.replace('-', '')}/{filing_id}.hdr.sgml"
    resp = get_from_sec(url)
    if resp is None:
        return None
    for line in resp.text.splitlines():
        if line.startswith("<FILING-DATE>"):
            digits = line.replace("<FILING-DATE>", "").strip()
            return cache.put(f"filing_date:{filing_id}", f"{digits[:4]}-{digits[4:6]}-{digits[6:]}")
    return None


def main_report(cik, filing_id):
    """Step 3: the main report's file name, from the filing folder's file list.
    It is the file that also has an XBRL copy named '<name>_htm.xml'."""
    saved = cache.get(f"main_report:{filing_id}")
    if saved is not None:
        return saved
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{filing_id.replace('-', '')}/index.json"
    resp = get_from_sec(url)
    if resp is None:
        return None
    for file in resp.json()["directory"]["item"]:
        if file["name"].endswith("_htm.xml"):
            return cache.put(f"main_report:{filing_id}", file["name"].replace("_htm.xml", ".htm"))
    return None


def find_filing(cik, year, period):
    """Finds the filing for one year and period (FY, Q1, Q2, Q3).

    Q4 has no filing of its own (the 10-K covers the full year), so it is
    returned as 'no_q4' for the next step to handle.

    Returns status 'found' (with filing_id, report_date and document),
    'not_filed_yet', 'not_readable' (the report's file can't be found on SEC) or
    'not_found'. Two filings claiming the same period
    (a company labeling mistake) counts as 'not_found' too. Anything not
    found also has a plain "message" for the user."""
    if period == "Q4":
        return {"status": "no_q4", "year": year, "period": period,
                "message": "companies don't publish a separate report for the fourth quarter"}

    matches = filings_for(cik, year, period)
    if len(matches) == 1:
        filing_id = matches[0]
        document = main_report(cik, filing_id)
        if not document:
            # SEC didn't give the report's file list (a passing problem) or the filing has no data
            # file: this report is skipped with a message, and the rest of the question is still answered
            return {"status": "not_readable", "year": year, "period": period,
                    "message": "the report couldn't be read from SEC right now"}
        return {"status": "found", "year": year, "period": period, "filing_id": filing_id,
                "report_date": report_date(cik, filing_id), "document": document}
    if not matches and int(year) >= date.today().year:
        return {"status": "not_filed_yet", "year": year, "period": period,
                "message": "the report for this period isn't available yet"}
    if not matches:
        later = from_later_report(cik, year, period)
        if later:
            return later
    return {"status": "not_found", "year": year, "period": period, "message": "no report was found for this period"}


def filings_for(cik, year, period):
    """The IDs of the 10-K (FY) or 10-Q (Q1, Q2, Q3) filings labeled with this year and period."""
    form = "10-K" if period == "FY" else "10-Q"
    return [filing_id for filing_id, label in filing_labels(cik).items()
            if label["form"] == form and label["fy"] == int(year) and (period == "FY" or label["fp"] == period)]


def from_later_report(cik, year, period):
    """When a period has no report of its own (Snowflake's FY 2020, from before
    it went public), the next year's report for the same period, which shows
    this period in its comparison column. report_date is the wanted period's
    end date, read from that report, so every step picks the comparison column.
    Returns None if there is no single later report or the column isn't in it.

    A 10-Q only compares its balance sheet to the last year end, so a quarter's
    balance sheet can't be read this way (values.py says so)."""
    later = filings_for(cik, int(year) + 1, period)
    if len(later) != 1:
        return None
    filing_id = later[0]
    later_date, document = report_date(cik, filing_id), main_report(cik, filing_id)
    if not later_date or not document:
        return None
    wanted_date = earlier_column(cik, filing_id, document, later_date)
    if not wanted_date:
        return None
    return {"status": "found", "year": year, "period": period, "filing_id": filing_id,
            "report_date": wanted_date, "document": document,
            "source": f"{period} {int(year) + 1}", "source_report_date": later_date}


def earlier_column(cik, filing_id, document, later_date):
    """The end date of the comparison column one year before later_date, as the
    report itself writes it (52/53-week years don't end on the same day):
    the date in the report closest to one year earlier, within 10 days."""
    from values import build_context_map, fetch_xbrl_soup  # here, since values imports this file's helpers

    later = date.fromisoformat(later_date)
    target = later.replace(year=later.year - 1, day=min(later.day, 28) if later.month == 2 else later.day)
    contexts = build_context_map(fetch_xbrl_soup(int(cik), filing_id.replace("-", ""), document))
    ends = {c["end"] for c in contexts.values() if not c["dimensions"] and c.get("end")}
    close = [e for e in ends if abs((date.fromisoformat(e) - target).days) <= 10]
    return min(close, key=lambda e: abs((date.fromisoformat(e) - target).days)) if close else None
